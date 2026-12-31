"""A module-name string for target_modules becomes a list, not a run of characters.

CPU only; tiny random-weight Llama, no downloads.
"""
from types import SimpleNamespace

import pytest

from aligntune.core.peft.lora import LoraAdapter, plain_module_names


def test_plain_names_become_a_list():
    assert plain_module_names("q_proj") == ["q_proj"]
    assert plain_module_names("q_proj, v_proj") == ["q_proj", "v_proj"]


def test_regex_all_linear_and_lists_are_kept():
    assert plain_module_names("all-linear") == "all-linear"
    assert plain_module_names("All-Linear") == "All-Linear"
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


def _tiny_llama():
    transformers = pytest.importorskip("transformers")
    return transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2,
    ))


class _FakeSentenceTransformer:
    """Stands in for a SentenceTransformer: first module holds the encoder, add_adapter records the config."""

    def __init__(self, encoder):
        self._first = SimpleNamespace(auto_model=encoder)
        self.adapter_config = None

    def __getitem__(self, index):
        return self._first

    def add_adapter(self, peft_config):
        self.adapter_config = peft_config


@pytest.mark.parametrize("value,expected", [
    ("q_proj, v_proj", {"q_proj", "v_proj"}),
    ("q_proj", {"q_proj"}),
    ("All-Linear", {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}),
])
def test_sentence_encoder_reads_string_target_modules(value, expected):
    pytest.importorskip("peft")
    st = _FakeSentenceTransformer(_tiny_llama())
    config = SimpleNamespace(model=SimpleNamespace(lora_target_modules=value))

    LoraAdapter(config).apply_to_sentence_transformer(st)

    assert set(st.adapter_config.target_modules) == expected

