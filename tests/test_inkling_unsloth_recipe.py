"""Inkling 2 Mini QLoRA on the Unsloth backend.

Everything runs on the CPU with Unsloth, bitsandbytes and the model itself
monkeypatched - no download, no GPU.
"""
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from transformers import AutoConfig

from aligntune.core.model_loader import build_model, response_only_parts
from aligntune.core.registry import TaskType


@pytest.fixture(autouse=True)
def hub_config_without_remote_code(monkeypatch):
    """The fake Hub names here have no config to read; the remote-code pin check
    now fails closed on an unreadable one, so it reads a plain config instead."""
    import os

    from transformers import PretrainedConfig

    real = PretrainedConfig.get_config_dict

    def read(name, *args, **kwargs):
        if os.path.isdir(str(name)):
            return real(name, *args, **kwargs)
        return {}, {}

    monkeypatch.setattr(PretrainedConfig, "get_config_dict", read)

RECIPE = (
    Path(__file__).resolve().parents[1]
    / "src" / "aligntune" / "recipes" / "configs" / "sft" / "inkling2_mini_qlora.yaml"
)


def _config(path="m", **model_overrides):
    model = types.SimpleNamespace(
        name_or_path=str(path),
        tokenizer_name_or_path=None,
        max_seq_length=32,
        quantization={},
        precision="fp32",
        trust_remote_code=True,
        embedding_init_method=None,
        device_map="cpu",
        peft=types.SimpleNamespace(enabled=False),
        model_init_kwargs={},
        ref_model_init_kwargs={},
        loop={},
    )
    for key, value in model_overrides.items():
        setattr(model, key, value)
    return types.SimpleNamespace(model=model, dataset=None, datasets=None)


def _inkling_hub_config():
    text_config = types.SimpleNamespace(
        model_type="inkling2_loop_text", loop_num_passes=None
    )
    return types.SimpleNamespace(model_type="inkling2_loop", text_config=text_config)


def _fake_model():
    config = _inkling_hub_config()
    return types.SimpleNamespace(config=config, named_modules=lambda: [])


def _fake_tokenizer():
    # Enough of a tokenizer for setup_tokenizer(): a pad token so
    # ensure_pad_token does not raise, and a chat template so the SFT
    # fallback does not call add_special_tokens.
    return types.SimpleNamespace(
        pad_token="<pad>",
        eos_token=None,
        unk_token=None,
        chat_template="{% for message in messages %}{{ message['role'] }}: "
        "{{ message['content'] }}\n{% endfor %}",
        apply_chat_template=lambda *args, **kwargs: None,
    )


def _unsloth_stubs():
    calls = {"fast_model": 0, "fast_language_model": 0, "kwargs": None}

    def fast_model(**kwargs):
        calls["fast_model"] += 1
        calls["kwargs"] = kwargs
        return _fake_model(), _fake_tokenizer()

    def fast_language_model(**kwargs):
        calls["fast_language_model"] += 1
        return _fake_model(), _fake_tokenizer()

    # model_loader.py calls FastModel.from_pretrained(...) /
    # FastLanguageModel.from_pretrained(...), so each stub is a namespace
    # exposing from_pretrained, not a bare function.
    module = types.SimpleNamespace(
        FastModel=types.SimpleNamespace(from_pretrained=fast_model),
        FastLanguageModel=types.SimpleNamespace(from_pretrained=fast_language_model),
    )
    return module, calls


def test_recipe_targets_unsloth_with_response_masking():
    """The recipe resolves to the Unsloth backend, 4-bit, with response
    masking on and the loop-default LoRA targets (none set by hand)."""
    from aligntune.utils.config_utils import load_config

    config = load_config(str(RECIPE))["config"]
    assert config["backend"] == "unsloth"
    assert config["model"]["quantization"]["load_in_4bit"] is True
    assert config["model"]["lora_r"] == 8
    assert config["model"]["lora_alpha"] == 16
    assert "lora_target_modules" not in config["model"]
    assert config["train"]["assistant_only_loss"] is True
    assert config["train"]["max_steps"] == 60
    assert config["train"]["per_device_batch_size"] == 1
    assert config["train"]["gradient_accumulation_steps"] == 8
    assert config["train"]["learning_rate"] == 2.0e-4
    assert config["train"]["weight_decay"] == 0.0
    assert config["model"]["max_seq_length"] == 512


def test_inkling_loop_config_loads_through_fast_model(monkeypatch):
    """An inkling2_loop checkpoint routes to unsloth.FastModel, not
    FastLanguageModel."""
    module, calls = _unsloth_stubs()
    monkeypatch.setitem(sys.modules, "unsloth", module)
    monkeypatch.setattr(
        AutoConfig, "from_pretrained",
        staticmethod(lambda *args, **kwargs: _inkling_hub_config()),
    )
    model, _ = build_model(_config("inkling"), TaskType.SFT, use_unsloth=True)
    assert calls["fast_model"] == 1
    assert calls["fast_language_model"] == 0
    assert calls["kwargs"]["max_seq_length"] == 32
    assert model.config.model_type == "inkling2_loop"


def test_inkling_loop_settings_apply(monkeypatch):
    """model.loop with a fixed pass count is applied to the loaded config."""
    module, _ = _unsloth_stubs()
    monkeypatch.setitem(sys.modules, "unsloth", module)
    monkeypatch.setattr(
        AutoConfig, "from_pretrained",
        staticmethod(lambda *args, **kwargs: _inkling_hub_config()),
    )
    # model.loop marks the load looped: the pinned-revision guard reads the Hub
    # config JSON first; Inkling's ships with transformers (no auto_map).
    from transformers import PretrainedConfig
    monkeypatch.setattr(
        PretrainedConfig, "get_config_dict",
        staticmethod(lambda *args, **kwargs: ({"model_type": "inkling2_loop"}, {})),
    )
    model, _ = build_model(
        _config("inkling", loop={"num_passes": 3}), TaskType.SFT, use_unsloth=True
    )
    assert model.config.text_config.loop_num_passes == 3


def test_quantized_message_gate_raises(monkeypatch):
    """A message gate that came out of the load quantized is refused."""

    class Linear4bit:
        pass

    bnb = types.SimpleNamespace(
        nn=types.SimpleNamespace(
            Linear4bit=Linear4bit,
            Linear8bitLt=type("Linear8bitLt", (), {}),
        )
    )
    monkeypatch.setitem(sys.modules, "bitsandbytes", bnb)

    gate = Linear4bit()

    def fast_model(**kwargs):
        model = _fake_model()
        model.named_modules = lambda: [("model.layers.0.message_gate", gate)]
        return model, _fake_tokenizer()

    module = types.SimpleNamespace(
        FastModel=types.SimpleNamespace(from_pretrained=fast_model),
        FastLanguageModel=types.SimpleNamespace(from_pretrained=fast_model),
    )
    monkeypatch.setitem(sys.modules, "unsloth", module)
    monkeypatch.setattr(
        AutoConfig, "from_pretrained",
        staticmethod(lambda *args, **kwargs: _inkling_hub_config()),
    )
    with pytest.raises(ValueError, match=r"quantized the Inkling loop components"):
        build_model(_config("inkling"), TaskType.SFT, use_unsloth=True)


def test_unquantized_message_gate_passes(monkeypatch):
    """The measured A6000 behaviour - gates left unquantized - loads cleanly."""

    class Linear4bit:
        pass

    bnb = types.SimpleNamespace(
        nn=types.SimpleNamespace(
            Linear4bit=Linear4bit,
            Linear8bitLt=type("Linear8bitLt", (), {}),
        )
    )
    monkeypatch.setitem(sys.modules, "bitsandbytes", bnb)

    def fast_model(**kwargs):
        model = _fake_model()
        model.named_modules = lambda: [
            ("model.layers.0.message_gate", object()),
            ("lm_head", object()),
        ]
        return model, _fake_tokenizer()

    module = types.SimpleNamespace(
        FastModel=types.SimpleNamespace(from_pretrained=fast_model),
        FastLanguageModel=types.SimpleNamespace(from_pretrained=fast_model),
    )
    monkeypatch.setitem(sys.modules, "unsloth", module)
    monkeypatch.setattr(
        AutoConfig, "from_pretrained",
        staticmethod(lambda *args, **kwargs: _inkling_hub_config()),
    )
    build_model(_config("inkling"), TaskType.SFT, use_unsloth=True)


def test_dory_on_unsloth_is_refused(monkeypatch):
    """Dory is refused: its lm_head logit scale may be skipped by Unsloth's
    fused loss."""
    module, _ = _unsloth_stubs()
    monkeypatch.setitem(sys.modules, "unsloth", module)
    monkeypatch.setattr(
        AutoConfig, "from_pretrained",
        staticmethod(
            lambda *args, **kwargs: types.SimpleNamespace(model_type="dory")
        ),
    )
    with pytest.raises(ValueError, match=r"per-vocab logit scale"):
        build_model(_config("dory"), TaskType.SFT, use_unsloth=True)


def test_response_only_parts_for_inkling():
    """Inkling's template markers: <|message_user|> opens a turn,
    <|message_model|> opens the response."""
    assert response_only_parts(_fake_model()) == (
        "<|message_user|>", "<|message_model|>"
    )
    plain = types.SimpleNamespace(config=types.SimpleNamespace(model_type="gpt2"))
    assert response_only_parts(plain) is None
