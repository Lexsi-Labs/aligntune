"""
SDFT (Self-Distillation Fine-Tuning) Trainer - Unsloth Backend Implementation.

Wrapper for TRL's SDFTTrainer: delegates model loading to build_model() (with Unsloth
acceleration for the student model) and training to TRL.
Supports self-distillation with base/live/ema teacher models.
"""

import logging
from typing import Dict, Any, Optional, List

from aligntune.core.distill.config import UnifiedDistillConfig, student_peft
from aligntune.core.distill.trainer_base import DistillTrainerBase
from aligntune.core.callbacks import TrainerCallback
from aligntune.core.registry import TaskType
from aligntune.utils.config_extractor import extract_extra_and_missing_params

logger = logging.getLogger(__name__)


class UnslothSDFTTrainer(DistillTrainerBase):
    """SDFT (Self-Distillation) Trainer for Unsloth."""

    TASK_TYPE = "distillation_sdft"

    def __init__(self, config: UnifiedDistillConfig, callbacks: Optional[List[TrainerCallback]] = None):
        super().__init__(config, callbacks)
        self.config = config
        self.student_model = None
        self.tokenizer = None
        self.trainer = None

        logger.info("=" * 80)
        logger.info("SDFT (Self-Distillation) Trainer (Unsloth)")
        logger.info(f"  Model: {config.model.student_model}")
        logger.info(f"  Teacher kind: {config.model.teacher_model_kind or 'base'}")
        logger.info(f"  Distillation mode: {config.train.distillation_mode or 'offline'}")
        logger.info("=" * 80)

    @classmethod
    def is_available(cls) -> bool:
        try:
            import unsloth
            from trl.experimental.sdft import SDFTTrainer
            return True
        except ImportError:
            return False

    def setup_model(self) -> None:
        """Setup model using build_model()."""
        from aligntune.core.model_loader import build_model

        logger.info("Setting up model...")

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

        # Load student (teacher is derived from student in SDFT) - Unsloth-accelerated
        logger.info(f"Loading model: {self.config.model.student_model}")
        apply_peft = self.config.model.use_peft
        self.student_model, self.tokenizer = build_model(
            config=MinimalConfig(StudentConfig(self.config.model)),
            task_type=TaskType.DISTILLATION,
            use_unsloth=True,
            apply_peft=apply_peft,
            is_reference=False
        )
        logger.info("✓ Model loaded (Unsloth)")

    def _resolve_distillation_mode_and_alpha(self) -> Dict[str, Any]:
        """Mode and alpha for TRL's SDFTConfig.

        TRL needs ``distillation_alpha == 1.0`` exactly when the mode is ``sampled_token`` (pure reverse KL)
        and ``0 < alpha < 1`` in the other modes. Force 1.0 for ``sampled_token`` so a user who left
        alpha at its default, or set 1.0, gets a run.
        """
        mode = self.config.train.distillation_mode or "topk_logits"
        alpha = 1.0 if mode == "sampled_token" else self.config.train.distillation_alpha
        return {"distillation_mode": mode, "distillation_alpha": alpha}

    def train(self) -> Dict[str, Any]:
        """Train using TRL SDFTTrainer with the Unsloth-accelerated student."""
        from trl.experimental.sdft import SDFTConfig, SDFTTrainer

        logger.info("Starting training...")

        # Setup
        if not self.student_model:
            self.setup_model()
        if not self.train_dataset:
            self.setup_data()

        # Optimizer/scheduler
        optim_scheduler = self._setup_optimizer_scheduler(dataset_for_estimation=self.train_dataset)

        # SDFTConfig defaults bf16=True unless fp16 is set, regardless of
        # hardware support (same TrainingArguments-level default as
        # OnlineDPOConfig/DistillationConfig) - resolve the actual fp16/bf16
        # flags for the detected GPU instead, so this doesn't crash on
        # pre-Ampere GPUs.
        from aligntune.core.precision_handler import PrecisionHandler
        precision = PrecisionHandler.get_precision_from_config(self.config, default='auto')
        precision_flags = PrecisionHandler.get_training_args_precision(precision)

        # TRL config
        trl_config = SDFTConfig(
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
            # SDFT-specific
            teacher_model_kind=self.config.model.teacher_model_kind or "base",
            **self._resolve_distillation_mode_and_alpha(),
            # SDFT generation parameters
            num_generations=self.config.train.num_generations if hasattr(self.config.train, 'num_generations') else 8,
            max_completion_length=self.config.train.max_completion_length if hasattr(self.config.train, 'max_completion_length') else 256,
        )
        for key, value in extract_extra_and_missing_params(
            backend_config=trl_config, config=self.config, algorithm='sdft'
        ).items():
            setattr(trl_config, key, value)

        # SDFTConfig defaults to no evaluation. Do not let the shared
        # distillation config request evaluation when no validation dataset
        # was supplied.
        if self.eval_dataset is None:
            trl_config.eval_strategy = "no"
            trl_config.do_eval = False

        # TRL trainer
        self.trainer = SDFTTrainer(
            model=self.student_model,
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
