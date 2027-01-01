"""fp16 training needs float32 trainable weights.

The fp16 grad scaler cannot unscale half-precision gradients: ``_amp_foreach_non_finite_check_and_unscale_cuda not
implemented for 'BFloat16'`` for bfloat16 weights, ``Attempting to unscale FP16 gradients`` for float16 ones. A 4-bit run
with ``precision: fp16`` failed the first way even with the compute dtype set to float16, because TRL's trainers convert
the adapter weights of a quantized model to bfloat16 when they build the trainer, after the adapter was applied. A
full-weight run with ``precision: fp16`` failed the second way, because the model is loaded in float16 and every weight
is trainable. ``upcast_bf16_trainable`` casts every trainable bfloat16 or float16 weight to float32 (what peft's
``cast_training_params`` does, and what fp16 mixed precision expects: float32 master weights, float16 compute under
autocast) and returns how many it changed; ``fp16_trainable_callback`` runs it when training begins. Other precisions
are left alone.
"""
import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)


def upcast_bf16_trainable(model: Any, precision: str) -> int:
    if precision != "fp16":
        return 0
    n = 0
    for p in model.parameters():
        if p.requires_grad and p.dtype in (torch.bfloat16, torch.float16):
            p.data = p.data.to(torch.float32)
            n += 1
    return n


def fp16_trainable_callback():
    """A Hugging Face callback that runs ``upcast_bf16_trainable`` when training begins, for fp16 runs.

    The trainer is built (and, for a quantized model, the adapter weights turned into bfloat16) after the model
    loader, so the cast has to come at the start of training. Every trainer that takes ``get_hf_callbacks()`` gets
    it. The Parameter objects stay the same, so the optimizer is unaffected.
    """
    from transformers import TrainerCallback

    class _CastTrainableToFp32(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **kwargs):
            if getattr(args, "fp16", False) and model is not None:
                n = upcast_bf16_trainable(model, "fp16")
                if n:
                    logger.info("precision=fp16: cast %d trainable half-precision weights to float32 at the start of training", n)

    return _CastTrainableToFp32()
