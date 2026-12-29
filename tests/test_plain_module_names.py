"""A module-name string for target_modules becomes a list, not a run of characters.

CPU only; tiny random-weight Llama, no downloads.

Pratinav Seth, Lexsi Labs (AI Safety).
"""
from types import SimpleNamespace

import pytest

from aligntune.core.peft.lora import LoraAdapter, plain_module_names


def test_plain_names_become_a_list():
    assert plain_module_names("q_proj") == ["q_proj"]
    assert plain_module_names("q_proj, v_proj") == ["q_proj", "v_proj"]


def test_regex_all_linear_and_lists_are_kept():
    assert plain_module_names("all-linear") == "all-linear"
    assert plain_module_names(r".*\.q_proj") == r".*\.q_proj"
    assert plain_module_names(["q_proj"]) == ["q_proj"]
    assert plain_module_names(None) is None


@pytest.mark.parametrize("where", ["peft", "model"])
def test_string_target_modules_reach_peft_as_names(where):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2,
    ))
    model_config = SimpleNamespace(train_embeddings=False)
    if where == "peft":
        model_config.peft = SimpleNamespace(rank=2, alpha=4, dropout=0.0, target_modules="q_proj, v_proj")
    else:
        model_config.lora_target_modules = "q_proj, v_proj"
    config = SimpleNamespace(model=model_config, train=SimpleNamespace(extra_params={}))

    peft_model = LoraAdapter(config).apply_to_transformers(model)

    assert sorted(peft_model.peft_config["default"].target_modules) == ["q_proj", "v_proj"]
