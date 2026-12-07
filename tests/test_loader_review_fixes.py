"""Model loader fixes for looped models.

Each test goes through build_model (or the real gate check) on a tiny real
model; only Unsloth and bitsandbytes are stubbed, since neither loads on CPU.
"""
import sys
import types

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from transformers import AutoConfig, AutoModelForCausalLM, PretrainedConfig

from aligntune.core.model_loader import _check_loop_gates_not_quantized, build_model, resolve_model_init_kwargs
from aligntune.core.registry import TaskType
from test_loop_lora_targets import _inkling
from test_model_init_kwargs_and_loop import _config, _dory_dir, _tokenizer


PINNED = {"revision": "a" * 40}  # a commit pin: the remote-code check is satisfied without reading the config


class Linear4bit(torch.nn.Linear):
    """Stands in for bitsandbytes' Linear4bit."""


@pytest.fixture
def fake_bnb(monkeypatch):
    bnb = types.SimpleNamespace(nn=types.SimpleNamespace(Linear4bit=Linear4bit, Linear8bitLt=type("L8", (), {})))
    monkeypatch.setitem(sys.modules, "bitsandbytes", bnb)


def _quantize(model, gates):
    """Mark plain Linears 4-bit: those under a *_message_gate path when gates, else the others but lm_head."""
    marked = []
    for name, module in model.named_modules():
        if type(module) is torch.nn.Linear and (("message_gate" in name) == gates) and name != "lm_head":
            module.__class__ = Linear4bit
            marked.append(name)
    assert marked
    return marked


def test_quantized_gate_leaves_of_a_real_inkling_are_refused(fake_bnb):
    """the quantizable leaves are ...q_message_gate.down_proj, not ...message_gate."""
    model = _inkling()
    marked = _quantize(model, gates=True)
    assert not any(name.endswith("message_gate") for name in marked)
    with pytest.raises(ValueError, match=r"quantized the Inkling loop components"):
        _check_loop_gates_not_quantized(model)


def test_other_quantized_linears_of_a_real_inkling_pass(fake_bnb):
    model = _inkling()
    _quantize(model, gates=False)
    _check_loop_gates_not_quantized(model)


def _unsloth_returning(monkeypatch, model):
    load = types.SimpleNamespace(from_pretrained=lambda **kwargs: (model, _tokenizer()))
    monkeypatch.setitem(sys.modules, "unsloth", types.SimpleNamespace(FastModel=load, FastLanguageModel=load))


def _hub_config_raises(monkeypatch, error):
    def raise_(*args, **kwargs):
        raise error

    monkeypatch.setattr(AutoConfig, "from_pretrained", staticmethod(raise_))
    monkeypatch.setattr(PretrainedConfig, "get_config_dict", staticmethod(raise_))


def test_unsloth_refuses_dory_found_only_after_load(tmp_path, monkeypatch):
    """AutoConfig unreadable before the load (gated); the loaded config is checked."""
    _unsloth_returning(monkeypatch, AutoModelForCausalLM.from_pretrained(_dory_dir(tmp_path)))
    _hub_config_raises(monkeypatch, OSError("gated"))
    with pytest.raises(ValueError, match=r"per-vocab logit scale"):
        build_model(_config("org/gated-dory", model_init_kwargs=PINNED), TaskType.SFT, use_unsloth=True)


def test_unsloth_checks_inkling_gates_found_only_after_load(monkeypatch, fake_bnb):
    model = _inkling()
    _quantize(model, gates=True)
    _unsloth_returning(monkeypatch, model)
    _hub_config_raises(monkeypatch, OSError("gated"))
    with pytest.raises(ValueError, match=r"quantized the Inkling loop components"):
        build_model(_config("org/gated-inkling", model_init_kwargs=PINNED), TaskType.SFT, use_unsloth=True)


def test_unsloth_preload_config_error_is_not_swallowed(monkeypatch):
    _unsloth_returning(monkeypatch, _inkling())
    _hub_config_raises(monkeypatch, RuntimeError("repository code failed"))
    with pytest.raises(RuntimeError, match=r"repository code failed"):
        build_model(_config("org/model", model_init_kwargs=PINNED), TaskType.SFT, use_unsloth=True)


def _unregistered_looped_dir(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    directory = tmp_path / "looped"
    LlamaForCausalLM(LlamaConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, n_recurrent_loops=2,
    )).save_pretrained(directory)
    _tokenizer().save_pretrained(directory)
    return directory


@pytest.mark.parametrize("use_unsloth", [False, True])
def test_unregistered_looped_model_is_refused_at_load(tmp_path, monkeypatch, use_unsloth):
    """a loop-count attribute on an unregistered model_type."""
    directory = _unregistered_looped_dir(tmp_path)
    _unsloth_returning(monkeypatch, AutoModelForCausalLM.from_pretrained(directory))
    with pytest.raises(ValueError, match=r"unsupported looped model"):
        build_model(_config(directory), TaskType.SFT, use_unsloth=use_unsloth)


def test_init_kwargs_and_model_loop_load_together(tmp_path):
    """use_cache used to reach DoryForCausalLM.__init__ as a TypeError."""
    config = _config(_dory_dir(tmp_path), model_init_kwargs={"use_cache": False}, loop={"num_passes": 3})
    model, _ = build_model(config, TaskType.SFT)
    assert model.config.use_cache is False
    assert model.config.n_recurrent_loops == 3


@pytest.mark.parametrize("field", ["model_init_kwargs", "ref_model_init_kwargs"])
def test_loop_keys_in_init_kwargs_are_refused_without_model_loop(tmp_path, field):
    """loop keys belong in model.loop, which the reference also reads."""
    config = _config(_dory_dir(tmp_path), **{field: {"n_recurrent_loops": 4}})
    with pytest.raises(ValueError, match=r"n_recurrent_loops.*model\.loop"):
        build_model(config, TaskType.SFT, is_reference=field.startswith("ref"))
    # a non-loop key next to model.loop is no conflict
    plain = _config(model_init_kwargs={"use_cache": False}, loop={"num_passes": 3})
    assert resolve_model_init_kwargs(plain) == {"use_cache": False}


def test_unreadable_config_with_remote_code_fails_closed(monkeypatch):
    """A gated or offline config must not skip the remote-code pin check."""
    _unsloth_returning(monkeypatch, _inkling())
    _hub_config_raises(monkeypatch, OSError("gated"))
    for use_unsloth in (False, True):
        with pytest.raises(ValueError, match=r"could not be read"):
            build_model(_config("org/gated", model_init_kwargs={"token": "t"}), TaskType.SFT, use_unsloth=use_unsloth)
