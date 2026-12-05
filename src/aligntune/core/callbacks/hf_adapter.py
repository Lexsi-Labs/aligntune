"""
Hugging Face Callback Adapter for Aligntune.

This module provides a bridge between Hugging Face's internal `TrainerCallback`
system and our custom `aligntune` logging framework. By injecting this adapter
into Hugging Face trainers (like `SFTTrainer` or `DPOTrainer`), we can intercept
internal metrics (loss, learning rate, KLD, rewards) and route them to our custom
WandB and console loggers.
"""

import logging
from typing import Dict, Any, Optional
from transformers import TrainerCallback, TrainerState, TrainerControl, TrainingArguments

logger = logging.getLogger(__name__)


class HuggingFaceCallbackAdapter(TrainerCallback):
    """
    Adapter that intercepts Hugging Face Trainer events and pipes them to the
    aligntune callback handler and unified logger.
    """

    def __init__(self, callback_handler: Any, unified_logger: Any, aligntune_config: Any):
        """
        Initialize the adapter.

        Args:
            callback_handler: The aligntune CallbackHandler instance.
            unified_logger: The aligntune logger instance (SFTLogger or UnifiedLogger).
            aligntune_config: The aligntune UnifiedConfig/SFTConfig object.
        """
        self.callback_handler = callback_handler
        self.unified_logger = unified_logger
        self.aligntune_config = aligntune_config

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: Optional[Dict[str, float]] = None,
        **kwargs
    ):
        """Intercept metric logs from Hugging Face and route to aligntune logger."""
        if logs is None:
            return

        # Pass metrics to custom logger (e.g. WandB, console)
        if hasattr(self.unified_logger, "log_metrics"):
            # HuggingFace step is passed to keep x-axis aligned
            self.unified_logger.log_metrics(logs, step=state.global_step)
        
        # Also trigger the generic on_log hook in aligntune's callback handler
        if hasattr(self.callback_handler, "on_log"):
            # We pass dummy state/control objects since HF manages the real state natively
            # when using trainer.train()
            self.callback_handler.on_log(self.aligntune_config, None, None, logs=logs)

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: Optional[Dict[str, float]] = None,
        **kwargs
    ):
        """Intercept evaluation metrics."""
        if metrics is None:
            return

        if hasattr(self.unified_logger, "log_metrics"):
            self.unified_logger.log_metrics(metrics, step=state.global_step, prefix="eval/")

        if hasattr(self.callback_handler, "on_evaluate"):
            self.callback_handler.on_evaluate(self.aligntune_config, None, None, metrics=metrics)

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs
    ):
        """Intercept checkpoint saves."""
        _write_checkpoint_loop_card(args, state, kwargs.get("model"))
        if hasattr(self.callback_handler, "on_save"):
            self.callback_handler.on_save(self.aligntune_config, None, None)


def _write_checkpoint_loop_card(args: TrainingArguments, state: TrainerState, model: Any) -> None:
    """Write the loop settings card into the checkpoint-N folder the Trainer just saved."""
    from pathlib import Path

    from ..peft.loop_settings import loop_card_config, write_loop_card

    checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
    if model is None or not checkpoint.is_dir():
        return
    card = loop_card_config(model)
    if card is not None:
        write_loop_card(checkpoint, card)


class LoopCardCallback(TrainerCallback):
    """Writes ``aligntune_loop.json`` into every checkpoint-N, for trainers without the adapter above."""

    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        _write_checkpoint_loop_card(args, state, kwargs.get("model"))


def attach_loop_card_callback(trainer: Any) -> None:
    """Add ``LoopCardCallback`` to ``trainer.trainer`` unless a callback there already writes the card."""
    hf_trainer = getattr(trainer, "trainer", None)
    if not hasattr(hf_trainer, "add_callback"):
        return
    existing = getattr(getattr(hf_trainer, "callback_handler", None), "callbacks", [])
    if not any(isinstance(callback, (LoopCardCallback, HuggingFaceCallbackAdapter)) for callback in existing):
        hf_trainer.add_callback(LoopCardCallback())
