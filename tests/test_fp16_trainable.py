"""fp16 runs get float32 trainable weights when training begins.

TRL turns the adapter weights of a quantized model into bfloat16 when it builds the trainer, and the fp16 grad
scaler cannot unscale bfloat16 gradients. CPU only: the training loop is not run, the callback is called directly.
"""
from types import SimpleNamespace

import torch

from aligntune.core.fp16_trainable import fp16_trainable_callback, upcast_bf16_trainable


def _model():
    m = torch.nn.Linear(4, 4)
    m.to(torch.bfloat16)
    m.bias.requires_grad = False
    return m


def test_fp16_casts_trainable_bf16_only():
    m = _model()
    assert upcast_bf16_trainable(m, "fp16") == 1
    assert m.weight.dtype == torch.float32 and m.bias.dtype == torch.bfloat16


def test_other_precisions_untouched():
    m = _model()
    assert upcast_bf16_trainable(m, "bf16") == 0 and m.weight.dtype == torch.bfloat16


def test_callback_casts_when_training_begins_with_fp16():
    m = _model()
    weight = m.weight
    fp16_trainable_callback().on_train_begin(SimpleNamespace(fp16=True), None, None, model=m)
    assert m.weight is weight  # same Parameter object, so an optimizer built earlier still holds it
    assert m.weight.dtype == torch.float32 and m.bias.dtype == torch.bfloat16


def test_callback_leaves_a_non_fp16_run_alone():
    m = _model()
    fp16_trainable_callback().on_train_begin(SimpleNamespace(fp16=False), None, None, model=m)
    assert m.weight.dtype == torch.bfloat16


def test_trainers_get_the_callback_from_get_hf_callbacks():
    from aligntune.core.trainer_base import UnifiedTrainerBase

    fake = SimpleNamespace(callback_handler=object(), logger=None, config=None)
    callbacks = UnifiedTrainerBase.get_hf_callbacks(fake)
    cast = [c for c in callbacks if type(c).__name__ == "_CastTrainableToFp32"]
    assert len(cast) == 1


def _fp16_model():
    m = torch.nn.Linear(4, 4)
    m.to(torch.float16)
    m.bias.requires_grad = False
    return m


def test_fp16_casts_trainable_float16_weights():
    """A full-weight fp16 run loads the model in float16; the grad scaler cannot unscale float16 gradients."""
    m = _fp16_model()
    assert upcast_bf16_trainable(m, "fp16") == 1
    assert m.weight.dtype == torch.float32 and m.bias.dtype == torch.float16  # the frozen bias is left alone


def test_callback_casts_float16_weights_when_training_begins_with_fp16():
    m = _fp16_model()
    weight = m.weight
    fp16_trainable_callback().on_train_begin(SimpleNamespace(fp16=True), None, None, model=m)
    assert m.weight is weight and m.weight.dtype == torch.float32


def test_float16_weights_are_left_alone_on_other_precisions():
    m = _fp16_model()
    assert upcast_bf16_trainable(m, "bf16") == 0 and upcast_bf16_trainable(m, "fp32") == 0
    assert m.weight.dtype == torch.float16

