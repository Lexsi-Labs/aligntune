"""model_init_kwargs reach from_pretrained, and loop settings are not silently dropped.

Covers: the loader passing model_init_kwargs (or ref_model_init_kwargs for a
reference model) on to from_pretrained and refusing loop keys there while
model.loop is also set; the Unsloth branch refusing model.loop on a
non-looped model (Inkling may set it); and the
factories putting the Python ``loop=`` kwarg on config.model.loop like the YAML
key does.
"""
import json
import sys
import types

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

from aligntune.core.model_loader import build_model, resolve_model_init_kwargs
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


def _tokenizer():
    vocab = {t: i for i, t in enumerate(["<PAD>", "<EOS>", "<UNK>"] + [chr(c) for c in range(32, 127)])}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<UNK>"))
    backend.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<PAD>", eos_token="<EOS>", pad_token="<PAD>", unk_token="<UNK>"
    )


def _model():
    return AutoModelForCausalLM.from_config(AutoConfig.for_model(
        "gpt2", vocab_size=128, n_embd=32, n_layer=1, n_head=2, n_positions=64,
        bos_token_id=0, eos_token_id=1, pad_token_id=0))


def _config(path="m", **model_overrides):
    model = types.SimpleNamespace(
        name_or_path=str(path), tokenizer_name_or_path=None, max_seq_length=32, quantization={}, precision="fp32",
        trust_remote_code=True, embedding_init_method=None, device_map="cpu", peft=types.SimpleNamespace(enabled=False),
        model_init_kwargs={}, ref_model_init_kwargs={}, loop={},
    )
    for key, value in model_overrides.items():
        setattr(model, key, value)
    return types.SimpleNamespace(model=model, dataset=None, datasets=None)


def test_kwargs_reach_from_pretrained(tmp_path, monkeypatch):
    """model_init_kwargs are passed on to AutoModelForCausalLM.from_pretrained."""
    _model().save_pretrained(tmp_path)
    _tokenizer().save_pretrained(tmp_path)
    seen = {}
    real = AutoModelForCausalLM.from_pretrained

    def spy(path, **kwargs):
        seen.update(kwargs)
        return real(path, **kwargs)

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", staticmethod(spy))
    config = _config(tmp_path, model_init_kwargs={"attn_implementation": "eager", "low_cpu_mem_usage": False})
    build_model(config, TaskType.SFT)
    assert seen["attn_implementation"] == "eager"
    assert seen["low_cpu_mem_usage"] is False


def test_reference_kwargs_reach_from_pretrained(tmp_path, monkeypatch):
    """A reference model loads with ref_model_init_kwargs, not model_init_kwargs."""
    _model().save_pretrained(tmp_path)
    _tokenizer().save_pretrained(tmp_path)
    seen = {}
    real = AutoModelForCausalLM.from_pretrained

    def spy(path, **kwargs):
        seen.update(kwargs)
        return real(path, **kwargs)

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", staticmethod(spy))
    config = _config(
        tmp_path,
        model_init_kwargs={"attn_implementation": "eager"},
        ref_model_init_kwargs={"low_cpu_mem_usage": False},
    )
    build_model(config, TaskType.SFT, is_reference=True)
    assert seen["low_cpu_mem_usage"] is False
    assert seen.get("attn_implementation") != "eager"  # the policy kwargs are not the reference's


def test_conflicting_loop_keys_raise():
    """Loop keys in the init kwargs and model.loop together name both."""
    config = _config(model_init_kwargs={"n_recurrent_loops": 2}, loop={"num_passes": 3})
    with pytest.raises(ValueError, match=r"n_recurrent_loops.*model\.loop"):
        resolve_model_init_kwargs(config)
    ref_config = _config(ref_model_init_kwargs={"recurrent_kv_cache_mode": "per_loop"}, loop={"num_passes": 3})
    with pytest.raises(ValueError, match=r"recurrent_kv_cache_mode.*model\.loop"):
        resolve_model_init_kwargs(ref_config, is_reference=True)
    # Refused without model.loop too: a trl-built reference reads only model.loop.
    plain = _config(model_init_kwargs={"n_recurrent_loops": 2})
    with pytest.raises(ValueError, match=r"n_recurrent_loops.*model\.loop"):
        resolve_model_init_kwargs(plain)


def test_unsloth_refuses_model_loop(monkeypatch):
    """The Unsloth branch raises before any model load when model.loop is set."""
    loader = types.SimpleNamespace(
        from_pretrained=lambda **kwargs: pytest.fail("the model must not be loaded")
    )
    monkeypatch.setitem(sys.modules, "unsloth", types.SimpleNamespace(FastLanguageModel=loader))
    monkeypatch.setattr(
        AutoConfig, "from_pretrained",
        staticmethod(lambda *args, **kwargs: AutoConfig.for_model("gpt2", vocab_size=128)),
    )
    # The pinned-revision guard reads the Hub config JSON first (no auto_map: passes).
    from transformers import PretrainedConfig
    monkeypatch.setattr(
        PretrainedConfig, "get_config_dict",
        staticmethod(lambda *args, **kwargs: ({"model_type": "gpt2"}, {})),
    )
    config = _config("gpt2", loop={"num_passes": 3})
    with pytest.raises(ValueError, match=r"not a looped model"):
        build_model(config, TaskType.SFT, use_unsloth=True)


def _dory_dir(tmp_path):
    """A tiny Dory checkpoint, built the way the looped-model tests do."""
    from transformers import DoryConfig, DoryForCausalLM

    model = DoryForCausalLM(DoryConfig(
        vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=6, n_input_layers=2,
        n_recurrent_layers=2, n_output_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        sliding_window=64, max_position_embeddings=128, pad_token_id=0, eos_token_id=1,
        layer_types=["sliding_attention", "mlp", "full_attention", "mlp", "full_attention", "mlp"],
        n_recurrent_loops=2, recurrent_kv_cache_mode="per_loop"))
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.dim() >= 2:
                parameter.normal_(0, 0.02)
    directory = tmp_path / "dory"
    directory.mkdir()
    model.save_pretrained(directory)
    _tokenizer().save_pretrained(directory)
    return directory


def _factory_dirs(tmp_path):
    """A tiny causal LM checkpoint and a tiny jsonl dataset for the factories."""
    from transformers import LlamaConfig, LlamaForCausalLM

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(
            vocab={t: i for i, t in enumerate(["<PAD>", "<EOS>", "<UNK>"] + [chr(c) for c in range(32, 127)])},
            unk_token="<UNK>")),
        bos_token="<PAD>", eos_token="<EOS>", pad_token="<PAD>", unk_token="<UNK>",
    ).save_pretrained(model_dir)
    LlamaForCausalLM(LlamaConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
        max_position_embeddings=64, pad_token_id=0, bos_token_id=0, eos_token_id=1,
    )).save_pretrained(model_dir)
    data = tmp_path / "train.jsonl"
    data.write_text("".join(json.dumps({"text": "row %d" % i}) + "\n" for i in range(8)))
    return model_dir, data


def test_create_sft_trainer_loop_kwarg_reaches_the_config(tmp_path):
    """create_sft_trainer(loop=...) lands on config.model.loop like the YAML key."""
    pytest.importorskip("trl")
    from aligntune.core.backend_factory import create_sft_trainer

    model_dir = _dory_dir(tmp_path)
    _, data = _factory_dirs(tmp_path)
    trainer = create_sft_trainer(
        model_name=str(model_dir), dataset_name=str(data), backend="trl",
        output_dir=str(tmp_path / "out"), max_seq_length=32, max_samples=4,
        loop={"num_passes": 3},
    )
    assert trainer.config.model.loop == {"num_passes": 3}


def test_create_rl_trainer_loop_kwarg_reaches_the_config(tmp_path):
    """create_rl_trainer(loop=...) lands on config.model.loop like the YAML key."""
    pytest.importorskip("trl")
    from aligntune.core.backend_factory import create_rl_trainer

    model_dir, data = _factory_dirs(tmp_path)
    trainer = create_rl_trainer(
        model_name=str(model_dir), dataset_name=str(data), backend="trl", algorithm="grpo",
        output_dir=str(tmp_path / "out"), max_seq_length=32, max_samples=4,
        num_generations=2, per_device_batch_size=2, max_steps=1,
        loop={"num_passes": 3},
    )
    assert trainer.config.model.loop == {"num_passes": 3}
