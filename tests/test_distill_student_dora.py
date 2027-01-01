"""DoRA (and PiSSA / LoftQ) set for a distillation student reach the adapter.

``create_distill_trainer`` did not read ``dora_enabled``/``use_dora``, and ``student_peft`` did not pass it on, so
``dora_enabled=True`` trained a plain LoRA student without saying so.

Tiny random Llama built in the test, nothing downloaded.
Author: Pratinav Seth (Lexsi Labs, AI Safety).
"""
from types import SimpleNamespace

import pytest

from aligntune.core.distill.config import DistillModelConfig, student_peft


def _factory():
    pytest.importorskip("trl")
    import aligntune.core.backend_factory as factory

    return factory


def _trainer(tmp_path, **kwargs):
    return _factory().create_distill_trainer(
        student_model="s", teacher_model="t", backend="trl", output_dir=str(tmp_path), **kwargs
    )


@pytest.mark.parametrize("name", ["dora_enabled", "use_dora"])
def test_factory_carries_dora_to_the_student_config(tmp_path, name):
    made = _trainer(tmp_path, **{name: True})
    assert made.config.model.dora_enabled is True
    assert student_peft(made.config.model).use_dora is True


def test_factory_default_is_plain_lora(tmp_path):
    made = _trainer(tmp_path)
    peft = student_peft(made.config.model)
    assert (peft.use_dora, peft.pissa_init, peft.loftq_init) == (False, False, False)


def test_factory_carries_pissa_and_loftq(tmp_path):
    made = _trainer(tmp_path, pissa_init=True, loftq_init=True)
    peft = student_peft(made.config.model)
    assert peft.pissa_init is True and peft.loftq_init is True


def test_student_peft_reaches_the_lora_adapter():
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from transformers import LlamaConfig, LlamaForCausalLM

    from aligntune.core.peft.lora import LoraAdapter

    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2,
    ))
    peft = student_peft(DistillModelConfig(student_model="s", teacher_model="t", dora_enabled=True, lora_r=4, lora_alpha=8))
    config = SimpleNamespace(model=SimpleNamespace(peft=peft), train=SimpleNamespace(extra_params={}))
    adapted = LoraAdapter(config).apply_to_transformers(model)
    assert adapted.peft_config["default"].use_dora is True
