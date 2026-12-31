"""CPU test: use_dora / dora_enabled reach the adapter instead of being dropped.

Tiny random-weight Llama, no downloads.
"""
import sys
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from aligntune.core.peft.lora import LoraAdapter


def _model():
    cfg = transformers.LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2,
    )
    return transformers.LlamaForCausalLM(cfg)


def _config(**peft):
    return SimpleNamespace(
        model=SimpleNamespace(
            peft=SimpleNamespace(rank=2, alpha=4, dropout=0.0, target_modules=["q_proj"], **peft),
            train_embeddings=False,
        ),
        train=SimpleNamespace(extra_params={}),
    )


@pytest.mark.parametrize("option", ["use_dora", "dora_enabled"])
def test_dora_is_built_when_asked(option):
    peft_model = LoraAdapter(_config(**{option: True})).apply_to_transformers(_model())
    assert peft_model.peft_config["default"].use_dora is True
    assert any("lora_magnitude_vector" in name for name, _ in peft_model.named_parameters())


def test_dora_stays_off_by_default():
    peft_model = LoraAdapter(_config()).apply_to_transformers(_model())
    assert peft_model.peft_config["default"].use_dora is False


@pytest.mark.parametrize("option,expected", [("use_dora", True), ("dora_enabled", True), (None, False)])
def test_unsloth_adapter_forwards_dora(monkeypatch, option, expected):
    asked = {}

    class FastLanguageModel:
        @staticmethod
        def get_peft_model(model, **kwargs):
            asked.update(kwargs)
            return model

    monkeypatch.setitem(sys.modules, "unsloth", types.SimpleNamespace(FastLanguageModel=FastLanguageModel))
    model = _model()
    config = _config(**({option: True} if option else {}))
    LoraAdapter(config).apply_to_unsloth(model, "llama", [n for n, _ in model.named_modules()])
    assert asked["use_dora"] is expected
