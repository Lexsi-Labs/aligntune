"""
Standard Distillation Trainer - Unsloth Backend Implementation.

Simple wrapper: delegates model loading to build_model() (with Unsloth acceleration
for the student model) and training to TRL's DistillationTrainer.
"""

import dataclasses
import os
import logging
from typing import Dict, Any, Optional, List

import torch

from aligntune.core.distill.config import UnifiedDistillConfig, student_peft
from aligntune.core.distill.trainer_base import DistillTrainerBase, align_teacher_vocab_size
from aligntune.core.callbacks import TrainerCallback
from aligntune.core.registry import TaskType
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


class UnslothDistillationTrainer(DistillTrainerBase):
    """Standard Distillation Trainer for Unsloth."""

    TASK_TYPE = "distillation"

    def __init__(self, config: UnifiedDistillConfig, callbacks: Optional[List[TrainerCallback]] = None):
        super().__init__(config, callbacks)
        self.config = config
        self.student_model = None
        self.teacher_model = None
        self.tokenizer = None
        self.trainer = None

        logger.info("=" * 80)
        logger.info("Standard Distillation Trainer (Unsloth)")
        logger.info(f"  Student: {config.model.student_model}")
        logger.info(f"  Teacher: {config.model.teacher_model}")
        logger.info("=" * 80)

    @classmethod
    def is_available(cls) -> bool:
        try:
            import unsloth
            _, DistillationTrainer = _distillation_trainer_classes()
            return True
        except ImportError:
            return False

    @staticmethod
    def _same_architecture_family(student_name: str, teacher_name: str) -> bool:
        """Cheap same-vs-different-architecture check (config only, no weights)."""
        try:
            from transformers import AutoConfig
            student_type = AutoConfig.from_pretrained(student_name, trust_remote_code=True).model_type
            teacher_type = AutoConfig.from_pretrained(teacher_name, trust_remote_code=True).model_type
            return student_type == teacher_type
        except Exception as e:
            logger.warning(
                f"Could not determine student/teacher architecture family ({e}); "
                "defaulting teacher to plain HF loading (safer default)."
            )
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

        run_config = self.config

        class MinimalConfig:
            def __init__(self, model_config):
                self.model = model_config
                self.run_config = run_config  # allow_backend_fallback and the backend record live there
                self.dataset = type('obj', (object,), {'chat_template': None})()
                # core/peft/lora.py's apply_to_unsloth() reads
                # self.config.train.gradient_checkpointing / .seed - this
                # minimal config stub needs a matching .train shape or
                # get_peft_model() crashes with AttributeError.
                self.train = type('obj', (object,), {'gradient_checkpointing': 'unsloth', 'seed': 3407})()

        # Student - Unsloth-accelerated
        logger.info(f"Loading student: {self.config.model.student_model}")
        apply_peft = self.config.model.use_peft
        self.student_model, self.tokenizer = build_model(
            config=MinimalConfig(StudentConfig(self.config.model)),
            task_type=TaskType.DISTILLATION,
            use_unsloth=True,
            apply_peft=apply_peft,
            is_reference=False
        )
        logger.info("✓ Student loaded (Unsloth)")

        # Decide whether the teacher loads through Unsloth too.
        #
        # If student and teacher share an architecture family (e.g. this
        # notebook's Qwen2.5-0.5B student / Qwen2.5-1.5B teacher - the common
        # "standard distillation" case), loading the student via Unsloth
        # first monkey-patches that architecture's attention/norm classes
        # process-wide, so a plain-HF-loaded teacher of the same family
        # inherits those patches without the internal buffers Unsloth's own
        # loader sets up, crashing with "'Qwen2Attention' object has no
        # attribute 'apply_qkv'". Loading the teacher via Unsloth too avoids
        # that collision. Different-architecture-family pairs (e.g. GOLD's
        # phi-2 teacher / Qwen student) don't hit it and stay on plain HF,
        # matching prior behavior - explicit config.model.teacher_use_unsloth
        # overrides this auto-detection either way.
        teacher_use_unsloth = getattr(self.config.model, 'teacher_use_unsloth', None)
        if teacher_use_unsloth is None:
            teacher_use_unsloth = self._same_architecture_family(
                self.config.model.student_model, self.config.model.teacher_model
            )
            logger.info(
                f"Auto-detected teacher_use_unsloth={teacher_use_unsloth} "
                f"(student/teacher {'share' if teacher_use_unsloth else 'do not share'} an architecture family)"
            )

        logger.info(f"Loading teacher: {self.config.model.teacher_model} (use_unsloth={teacher_use_unsloth})")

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
                self.use_unsloth = teacher_use_unsloth
                self.peft = type('obj', (object,), {'enabled': False})()

        self.teacher_model, teacher_tokenizer = build_model(
            config=MinimalConfig(TeacherConfig(self.config)),
            task_type=TaskType.DISTILLATION,
            use_unsloth=teacher_use_unsloth,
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
        self,
        optim_scheduler: Dict[str, Any],
        precision_flags: Dict[str, bool],
        DistillationConfig,
        DistillationTrainer,
    ):
        """Build the TRL config (and matching trainer class) for this run.

        Works on both trl 1.7.x (experimental DistillationTrainer, has
        `lmbda` and `max_length`) and trl >= 1.9 (stable
        DistillationTrainer, purely on-policy, no `lmbda`/`max_length`);
        every version-dependent decision is made from
        dataclasses.fields(DistillationConfig), never from a version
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
                return (
                    self._gkd_config(optim_scheduler, precision_flags, GKDConfig, configured_lmbda),
                    GKDTrainer,
                )

        if "lmbda" in fields or configured_lmbda == 1.0:
            return (
                self._distillation_config(
                    optim_scheduler, precision_flags, DistillationConfig, fields, configured_lmbda
                ),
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
        return self._gkd_config(optim_scheduler, precision_flags, GKDConfig, configured_lmbda), GKDTrainer

    def _distillation_config(
        self, optim_scheduler, precision_flags, DistillationConfig, fields, configured_lmbda
    ):
        lmbda_kwargs: Dict[str, Any] = {}
        if "lmbda" in fields:
            lmbda_kwargs["lmbda"] = configured_lmbda

        # trl 1.7.1's DistillationConfig has a `max_length` field; trl >= 1.9's
        # stable config does not (its trainer applies no collator truncation
        # bound), so the desync guard below can only be set where the field
        # exists. max_completion_length still bounds the generated completions.
        length_kwargs: Dict[str, Any] = {}
        if "max_length" in fields:
            length_kwargs["max_length"] = self.config.model.max_seq_length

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
            fp16=precision_flags['fp16'],
            bf16=precision_flags['bf16'],
            # DistillationConfig's own max_length (default 1024) governs how
            # long TRL's collator lets an example get - decoupled from
            # config.model.max_seq_length (what we pass to
            # FastLanguageModel.from_pretrained on the Unsloth backend)
            # unless set explicitly. Any example landing between the two
            # sails through the collator untouched, then gets silently
            # truncated by Unsloth inside the model forward, desyncing the
            # logits length from the labels/completion_tokens length
            # DistillationTrainer computed from the untruncated input -
            # "Size does not match at dimension 1" deep inside its loss
            # computation. Keeping both bounds equal prevents that class of
            # desync regardless of which backend or teacher/student loading
            # combination is used.
            **length_kwargs,
            # DistillationConfig requires max_completion_length < max_length
            # (room for the prompt) - its own default (512) can easily
            # exceed a small max_seq_length, so cap it relative to max_length
            # rather than leaving it at a value that may not fit.
            max_completion_length=min(
                self.config.train.max_completion_length or 256,
                max(1, self.config.model.max_seq_length // 2),
            ),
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

    def _gkd_config(self, optim_scheduler, precision_flags, GKDConfig, configured_lmbda):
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
            fp16=precision_flags['fp16'],
            bf16=precision_flags['bf16'],
            # Distillation: 1.7.1 DistillationConfig values kept explicitly
            # (GKD's own defaults differ: temperature 0.9, beta 0.5,
            # max_new_tokens 128).
            lmbda=configured_lmbda,
            beta=self.config.train.beta if self.config.train.beta is not None else 1.0,
            temperature=1.0,
            # GKDConfig's max_new_tokens is the equivalent of the 1.7.1
            # max_completion_length (generation cap for on-policy steps).
            max_new_tokens=min(
                self.config.train.max_completion_length or 256,
                max(1, self.config.model.max_seq_length // 2),
            ),
            # SFTConfig keeps the 1.7.1 `max_length` meaning (tokenized
            # sequence truncation bound), so the Unsloth desync guard
            # carries over.
            max_length=self.config.model.max_seq_length,
            disable_dropout=True,
            remove_unused_columns=True,
        )

    def train(self) -> Dict[str, Any]:
        """Train using TRL DistillationTrainer with the Unsloth-accelerated student."""
        DistillationConfig, DistillationTrainer = _distillation_trainer_classes()

        logger.info("Starting training...")

        # Setup
        if not self.student_model:
            self.setup_model()
        if not self.train_dataset:
            self.setup_data()

        # Optimizer/scheduler
        optim_scheduler = self._setup_optimizer_scheduler(dataset_for_estimation=self.train_dataset)

        # DistillationConfig defaults bf16=True unless fp16 is set, regardless
        # of hardware support (same TrainingArguments-level default as
        # OnlineDPOConfig) - resolve the actual fp16/bf16 flags for the
        # detected GPU instead, so this doesn't crash on pre-Ampere GPUs.
        from aligntune.core.precision_handler import PrecisionHandler
        precision = PrecisionHandler.get_precision_from_config(self.config, default='auto')
        precision_flags = PrecisionHandler.get_training_args_precision(precision)

        trl_config, trainer_class = self._build_trl_config(
            optim_scheduler, precision_flags, DistillationConfig, DistillationTrainer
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

        # trl >= 1.9's stable DistillationConfig has no `lmbda` field; there
        # training is purely on-policy, i.e. the lmbda=1.0 case.
        if getattr(trl_config, "lmbda", 1.0) > 0.0:
            # On-policy/mixed distillation (lmbda>0) makes DistillationTrainer call
            # student_model.generate() mid-training. Unsloth's patched generate()
            # forces torch.inference_mode() internally for speed (see
            # unsloth.models.llama's _get_inference_mode_context_manager), so the
            # returned sequences come out as inference tensors - any later autograd
            # op that touches them (the student log-probs gather in TRL's on-policy
            # divergence loss) crashes with "Inference tensors cannot be saved for
            # backward". Unsloth's own RL integration (unsloth/models/rl.py) works
            # around this by cloning the generate() output before use;
            # DistillationTrainer isn't one of Unsloth's patched RL trainers, so
            # replicate the same fix here.
            original_generate = self.student_model.generate

            def _generate_with_clone(*args, **kwargs):
                out = original_generate(*args, **kwargs)
                if hasattr(out, "sequences"):
                    out.sequences = out.sequences.clone()
                elif isinstance(out, torch.Tensor):
                    out = out.clone()
                return out

            self.student_model.generate = _generate_with_clone

        train_result = self.trainer.train()
        logger.info("✓ Training completed")
        return train_result

    def evaluate(self, *args, **kwargs) -> Dict[str, float]:
        return self.trainer.evaluate(*args, **kwargs) if self.trainer else {}
