"""
Standard Distillation Trainer - TRL Backend Implementation.

Simple wrapper: delegates model loading to build_model() and training to TRL.
"""

import dataclasses
import logging
import os
from typing import Dict, Any, Optional, List

from aligntune.core.distill.config import UnifiedDistillConfig, student_peft
from aligntune.core.distill.trainer_base import DistillTrainerBase, align_teacher_vocab_size
from aligntune.core.precision_handler import PrecisionHandler
from aligntune.core.callbacks import TrainerCallback
from aligntune.core.registry import TaskType
from aligntune.core.precision_handler import PrecisionHandler
from aligntune.utils.config_extractor import extract_extra_and_missing_params

logger = logging.getLogger(__name__)


def _distillation_trainer_classes():
    """Import TRL DistillationTrainer without requiring a working vLLM install.

    DistillationTrainer always imports VLLMGeneration. If a CUDA-13 vLLM wheel
    is present, that import fails and create_distill_trainer reports
    ``No available backend for TrainingType.DISTILL distillation``.
    """
    if os.environ.get("ALIGNTUNE_ENABLE_VLLM", "0") != "1":
        try:
            import trl.import_utils as _iu
            _iu.is_vllm_available = lambda *a, **k: False
        except Exception:
            pass
    try:
        # trl >= 1.9 promotes the trainer to the stable API (trl.trainer / top-level trl).
        from trl import DistillationConfig, DistillationTrainer
    except ImportError:
        # trl 1.7.x still ships it under trl.experimental.distillation.
        from trl.experimental.distillation import DistillationConfig, DistillationTrainer
    return DistillationConfig, DistillationTrainer


class TRLDistillationTrainer(DistillTrainerBase):
    """Standard Distillation Trainer for TRL."""

    TASK_TYPE = "distillation"
    KEEP_COLUMNS = False

    def __init__(self, config: UnifiedDistillConfig, callbacks: Optional[List[TrainerCallback]] = None):
        super().__init__(config, callbacks)
        self.config = config
        self.student_model = None
        self.teacher_model = None
        self.tokenizer = None
        self.trainer = None

        logger.info("=" * 80)
        logger.info("Standard Distillation Trainer (TRL)")
        logger.info(f"  Student: {config.model.student_model}")
        logger.info(f"  Teacher: {config.model.teacher_model}")
        logger.info("=" * 80)

    @classmethod
    def is_available(cls) -> bool:
        try:
            _distillation_trainer_classes()
            return True
        except ImportError:
            return False

    def setup_model(self) -> None:
        """Setup models using build_model()."""
        from aligntune.core.model_loader import build_model

        logger.info("Setting up models...")

        # Wrapper for build_model - convert student_model to name_or_path
        class StudentConfig:
            def __init__(self, orig):
                self.name_or_path = orig.student_model
                self.max_seq_length = orig.max_seq_length
                self.quantization = orig.quantization
                self.precision = orig.precision
                self.attn_implementation = orig.attn_implementation
                self.gradient_checkpointing = orig.gradient_checkpointing
                self.device_map = orig.device_map
                self.trust_remote_code = orig.trust_remote_code
                self.model_init_kwargs = orig.model_init_kwargs or {}
                self.use_unsloth = orig.use_unsloth
                self.peft = student_peft(orig)  # with the LoRA settings, not only `enabled`

        class MinimalConfig:
            def __init__(self, model_config):
                self.model = model_config
                self.dataset = type('obj', (object,), {'chat_template': None})()

        # Student
        logger.info(f"Loading student: {self.config.model.student_model}")
        apply_peft = self.config.model.use_peft
        self.student_model, self.tokenizer = build_model(
            config=MinimalConfig(StudentConfig(self.config.model)),
            task_type=TaskType.DISTILLATION,
            use_unsloth=self.config.model.use_unsloth,
            apply_peft=apply_peft,
            is_reference=False
        )
        logger.info("✓ Student loaded")

        # Teacher
        logger.info(f"Loading teacher: {self.config.model.teacher_model}")

        class TeacherConfig:
            def __init__(self, orig):
                self.name_or_path = orig.model.teacher_model
                self.max_seq_length = orig.model.max_seq_length
                self.quantization = orig.model.quantization
                self.precision = orig.model.precision
                self.attn_implementation = orig.model.attn_implementation
                self.gradient_checkpointing = False
                self.device_map = orig.model.device_map
                self.trust_remote_code = orig.model.trust_remote_code
                self.model_init_kwargs = orig.model.teacher_model_init_kwargs or {}
                self.use_unsloth = False
                self.peft = type('obj', (object,), {'enabled': False})()

        self.teacher_model, teacher_tokenizer = build_model(
            config=MinimalConfig(TeacherConfig(self.config)),
            task_type=TaskType.DISTILLATION,
            use_unsloth=False,
            apply_peft=False,
            is_reference=True
        )
        # A fine-tune and its base can differ only in unused embedding rows; TRL compares vocab_size.
        align_teacher_vocab_size(self.student_model, self.teacher_model, self.tokenizer, teacher_tokenizer)

        # Freeze teacher
        for param in self.teacher_model.parameters():
            param.requires_grad = False

        logger.info("✓ Teacher loaded and frozen")

    def _resolve_lmbda(self) -> float:
        """Resolve the public on_policy switch to TRL's lmbda.

        An explicit lmbda always wins; otherwise offline is 0.0 and online
        is 1.0 (the 1.7.1 DistillationConfig meaning of the two switches).
        """
        configured_lmbda = self.config.train.lmbda
        if configured_lmbda is None:
            on_policy = self.config.train.on_policy
            if isinstance(on_policy, str):
                on_policy = on_policy.strip().lower() in {"online", "true", "1", "yes"}
            configured_lmbda = 1.0 if on_policy else 0.0
        return configured_lmbda

    def _build_trl_config(
        self, optim_scheduler: Dict[str, Any], DistillationConfig, DistillationTrainer
    ):
        """Build the TRL config (and matching trainer class) for this run.

        Works on both trl 1.7.x (experimental DistillationTrainer, has
        `lmbda`) and trl >= 1.9 (stable DistillationTrainer, purely
        on-policy, no `lmbda`); every version-dependent decision is made
        from dataclasses.fields(DistillationConfig), never from a version
        string.

        Returns (config, trainer_class).
        """
        fields = {f.name for f in dataclasses.fields(DistillationConfig)}
        configured_lmbda = self._resolve_lmbda()

        if "lmbda" not in fields and configured_lmbda == 1.0:
            # trl >= 1.9's stable DistillationTrainer always computes its JSD
            # through trl.kernels.chunked_divergence, a Triton kernel that
            # ships with PyTorch on Linux only and needs CUDA tensors, so on
            # macOS or CPU-only machines it crashes at the first loss step.
            # GKD with lmbda=1.0 is fully on-policy and computes the same
            # generalized JSD (same beta) on full logits with plain torch ops.
            from aligntune.backends.trl.trl_compat import stable_distillation_kernel_available

            if not stable_distillation_kernel_available():
                try:
                    from trl.experimental.gkd import GKDConfig, GKDTrainer
                except ImportError:
                    raise ValueError(
                        "lmbda=1.0 resolves to the stable DistillationTrainer, but its "
                        "Triton JSD kernel (trl.kernels.chunked_divergence) is unavailable "
                        "on this machine (Triton ships with PyTorch on Linux only and needs "
                        "CUDA) and trl.experimental.gkd is not available either: there is "
                        "no on-policy distillation path on this trl version here. Install "
                        "Triton + CUDA, or a trl version that ships trl.experimental.gkd."
                    ) from None
                logger.warning(
                    "The stable DistillationTrainer's Triton JSD kernel "
                    "(trl.kernels.chunked_divergence) is unavailable on this machine "
                    "(no Triton/CUDA); falling back to trl.experimental.gkd GKDTrainer "
                    "with lmbda=1.0 (fully on-policy, same generalized JSD with beta). "
                    "The loss is computed on full logits, not trl's chunked kernel."
                )
                return self._gkd_config(optim_scheduler, GKDConfig, configured_lmbda), GKDTrainer

        if "lmbda" in fields or configured_lmbda == 1.0:
            return (
                self._distillation_config(optim_scheduler, DistillationConfig, fields, configured_lmbda),
                DistillationTrainer,
            )

        # trl >= 1.9's DistillationTrainer trains purely on-policy: the
        # student generates every completion itself. That is exactly
        # lmbda=1.0; any other on/off-policy mix falls back to
        # trl.experimental.gkd's GKDTrainer, which keeps the 1.7.1 lmbda
        # mix (same generalized-JSD-with-beta loss; see _gkd_config for
        # the exact differences).
        try:
            from trl.experimental.gkd import GKDConfig, GKDTrainer
        except ImportError:
            raise ValueError(
                f"lmbda={configured_lmbda} cannot be expressed by the installed trl's "
                "DistillationConfig (it has no `lmbda` field) and trl.experimental.gkd "
                "is not available either: this trl version's DistillationTrainer trains "
                "purely on-policy - the student generates every completion itself - and "
                "cannot mix in off-policy steps. Use lmbda=1.0, or pin trl==1.7.1 for "
                "off-policy/mixed distillation."
            ) from None
        return self._gkd_config(optim_scheduler, GKDConfig, configured_lmbda), GKDTrainer

    def _precision_kwargs(self) -> Dict[str, Any]:
        """bf16/fp16 from the model precision (auto: bf16 on bf16-capable CUDA, neither on CPU)."""
        return {
            **PrecisionHandler.cpu_only_training_args(),  # use_cpu when there is no GPU
            **PrecisionHandler.get_training_args_precision(
                PrecisionHandler.get_precision_from_config(self.config, default="auto")
            ),
        }

    def _distillation_config(
        self, optim_scheduler: Dict[str, Any], DistillationConfig, fields, configured_lmbda
    ):
        lmbda_kwargs: Dict[str, Any] = {}
        if "lmbda" in fields:
            lmbda_kwargs["lmbda"] = configured_lmbda

        # TRL config
        trl_config = DistillationConfig(
            output_dir=self.config.logging.output_dir,
            num_train_epochs=self.config.train.epochs or 1,
            max_steps=optim_scheduler['max_steps'],
            per_device_train_batch_size=self.config.train.per_device_batch_size,
            gradient_accumulation_steps=self.config.train.gradient_accumulation_steps,
            learning_rate=self.config.train.learning_rate,
            weight_decay=self.config.train.weight_decay,
            warmup_steps=optim_scheduler['warmup_steps'],
            logging_steps=self.config.train.logging_steps,
            save_steps=self.config.train.save_steps,
            seed=self.config.train.seed,
            optim=optim_scheduler['optimizer_name'],
            lr_scheduler_type=optim_scheduler['scheduler_name'],
            # trl defaults bf16=True, which fails on machines without bf16 (CPU-only Linux)
            **self._precision_kwargs(),
            # Distillation
            beta=self.config.train.beta if self.config.train.beta is not None else 1.0,
            **lmbda_kwargs,
            # Defaults that changed between trl 1.7.1 and newer trl; pass the
            # 1.7.1 values explicitly so results do not change silently.
            disable_dropout=True,
            remove_unused_columns=True,
            top_p=0.95,
            vllm_server_port=8001,
        )
        return trl_config

    def _gkd_config(self, optim_scheduler: Dict[str, Any], GKDConfig, configured_lmbda):
        """Build GKDConfig for a mixed/off-policy run on trl >= 1.9.

        trl >= 1.9's stable DistillationTrainer is purely on-policy, so a
        configured lmbda != 1.0 falls back to trl.experimental.gkd, which
        keeps the 1.7.1 lmbda mix. The loss matches in family: both are a
        temperature-scaled generalized Jensen-Shannon divergence with the
        same beta interpolation (1.7.1's DistillationTrainer._jsd_divergence
        vs GKDTrainer.generalized_jsd_loss), and the on-policy step choice
        is the same rule - a step is on-policy when random.random() <=
        lmbda. Differences: 1.7.1 evaluates the divergence on a top-k
        support (loss_top_k, default 1) while GKD uses the full
        vocabulary; 1.7.1 draws the on-policy flag once per buffered
        optimizer step while GKD draws it per training step; and GKD
        generates with HF generate() (no vLLM) and has no top_p /
        vllm_server_port fields, so those two 1.7.1 settings are dropped
        on this path only.
        """
        return GKDConfig(
            output_dir=self.config.logging.output_dir,
            num_train_epochs=self.config.train.epochs or 1,
            max_steps=optim_scheduler['max_steps'],
            per_device_train_batch_size=self.config.train.per_device_batch_size,
            gradient_accumulation_steps=self.config.train.gradient_accumulation_steps,
            learning_rate=self.config.train.learning_rate,
            weight_decay=self.config.train.weight_decay,
            warmup_steps=optim_scheduler['warmup_steps'],
            logging_steps=self.config.train.logging_steps,
            save_steps=self.config.train.save_steps,
            seed=self.config.train.seed,
            optim=optim_scheduler['optimizer_name'],
            lr_scheduler_type=optim_scheduler['scheduler_name'],
            # trl defaults bf16=True, which fails on machines without bf16 (CPU-only Linux)
            **self._precision_kwargs(),
            # Distillation: 1.7.1 DistillationConfig values kept explicitly
            # (GKD's own defaults differ: temperature 0.9, beta 0.5,
            # max_new_tokens 128).
            lmbda=configured_lmbda,
            beta=self.config.train.beta if self.config.train.beta is not None else 1.0,
            temperature=1.0,
            max_new_tokens=512,
            disable_dropout=True,
            remove_unused_columns=True,
        )

    def train(self) -> Dict[str, Any]:
        """Train using TRL DistillationTrainer."""
        DistillationConfig, DistillationTrainer = _distillation_trainer_classes()

        logger.info("Starting training...")

        # Setup
        if not self.student_model:
            self.setup_model()
        if not self.train_dataset:
            self.setup_data()

        # Optimizer/scheduler
        optim_scheduler = self._setup_optimizer_scheduler(dataset_for_estimation=self.train_dataset)

        trl_config, trainer_class = self._build_trl_config(
            optim_scheduler, DistillationConfig, DistillationTrainer
        )
        for key, value in extract_extra_and_missing_params(
            backend_config=trl_config, config=self.config, algorithm='distillation'
        ).items():
            setattr(trl_config, key, value)

        if self.eval_dataset is None:
            trl_config.eval_strategy = "no"
            trl_config.do_eval = False

        # TRL trainer
        self.trainer = trainer_class(
            model=self.student_model,
            teacher_model=self.teacher_model,
            args=trl_config,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            processing_class=self.tokenizer,
        )

        train_result = self.trainer.train()
        logger.info("✓ Training completed")
        return train_result

    def evaluate(self, *args, **kwargs) -> Dict[str, float]:
        return self.trainer.evaluate(*args, **kwargs) if self.trainer else {}
