"""Tests for aligntune.core.model_classes.

CPU-only, tmp_path, no downloads: tiny Llama / Dory / multimodal Inkling
models are built locally and saved with save_pretrained.
"""

import copy
import json

import pytest
import torch

from aligntune.core.model_classes import auto_class_for, load_causal_lm

transformers = pytest.importorskip("transformers")
LlamaConfig = transformers.LlamaConfig
LlamaForCausalLM = transformers.LlamaForCausalLM
DoryConfig = transformers.DoryConfig
DoryForCausalLM = transformers.DoryForCausalLM
Inkling2LoopConfig = transformers.Inkling2LoopConfig
Inkling2LoopForConditionalGeneration = transformers.Inkling2LoopForConditionalGeneration
AutoModelForCausalLM = transformers.AutoModelForCausalLM
AutoModelForImageTextToText = transformers.AutoModelForImageTextToText

TEXT = dict(
    vocab_size=128,
    unpadded_vocab_size=128,
    hidden_size=64,
    num_hidden_layers=6,
    n_layers_per_attn_res_block=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    swa_num_attention_heads=4,
    swa_num_key_value_heads=2,
    swa_head_dim=16,
    sliding_window_size=8,
    d_rel=4,
    rel_extent=32,
    conv_kernel_size=4,
    moe_intermediate_size=32,
    n_routed_experts=4,
    num_experts_per_tok=2,
    pad_token_id=0,
    eos_token_id=1,
    layer_types=["hybrid_sliding", "hybrid"] * 3,
    loop_layer_index_start=2,
    loop_layer_index_end=4,
    loop_num_passes=3,
    loop_gate_rank=8,
)


def _init_weights(model):
    """Normal-init every parameter with dim() >= 2 so outputs are not degenerate."""
    torch.manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() >= 2:
                p.normal_(0, 0.02)
    return model


@pytest.fixture
def tiny_llama_path(tmp_path):
    """A saved tiny Llama checkpoint."""
    model = _init_weights(
        LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
            )
        )
    )
    model.save_pretrained(tmp_path)
    return tmp_path


@pytest.fixture
def tiny_dory_path(tmp_path):
    """A saved tiny Dory (looped causal-LM) checkpoint."""
    # Own subdirectory: pytest gives every fixture in one test the same
    # tmp_path, and a second fixture saving there would overwrite config.json.
    tmp_path = tmp_path / "dory"
    model = _init_weights(
        DoryForCausalLM(
            DoryConfig(
                vocab_size=128,
                hidden_size=64,
                intermediate_size=96,
                num_hidden_layers=6,
                n_input_layers=2,
                n_recurrent_layers=2,
                n_output_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                sliding_window=64,
                max_position_embeddings=128,
                pad_token_id=0,
                eos_token_id=1,
                layer_types=[
                    "sliding_attention",
                    "mlp",
                    "full_attention",
                    "mlp",
                    "full_attention",
                    "mlp",
                ],
                n_recurrent_loops=2,
                recurrent_kv_cache_mode="per_loop",
            )
        )
    )
    model.save_pretrained(tmp_path)
    return tmp_path


@pytest.fixture
def tiny_multimodal_inkling_path(tmp_path):
    """A saved tiny multimodal Inkling (image-text) checkpoint."""
    tmp_path = tmp_path / "inkling"
    vision = dict(
        model_type="inkling2_vision",
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        projection_hidden_dim=32,
        text_hidden_size=64,
        native_patch_size=4,
        posemb_grid_size=4,
    )
    config = Inkling2LoopConfig(
        text_config=copy.deepcopy(TEXT),
        vision_config=vision,
        image_token_id=100,
    )
    model = _init_weights(Inkling2LoopForConditionalGeneration(config))
    model.save_pretrained(tmp_path)
    return tmp_path


def test_auto_class_for_llama(tiny_llama_path):
    config = transformers.AutoConfig.from_pretrained(tiny_llama_path)
    assert auto_class_for(config) is AutoModelForCausalLM


def test_auto_class_for_multimodal_inkling(tiny_multimodal_inkling_path):
    config = transformers.AutoConfig.from_pretrained(tiny_multimodal_inkling_path)
    assert config.model_type == "inkling2_loop"
    assert auto_class_for(config) is AutoModelForImageTextToText


def test_auto_class_for_dory(tiny_dory_path):
    config = transformers.AutoConfig.from_pretrained(tiny_dory_path)
    assert config.model_type == "dory"
    assert auto_class_for(config) is AutoModelForCausalLM


def test_load_causal_lm_dory(tiny_dory_path):
    model = load_causal_lm(str(tiny_dory_path), torch_dtype=torch.float32)
    assert type(model).__name__ == "DoryForCausalLM"


def test_load_causal_lm_multimodal_inkling(tiny_multimodal_inkling_path):
    model = load_causal_lm(str(tiny_multimodal_inkling_path), torch_dtype=torch.float32)
    assert type(model).__name__ == "Inkling2LoopForConditionalGeneration"


def test_gguf_export_rejects_unsupported_model_types(tiny_dory_path, tiny_multimodal_inkling_path):
    from aligntune.core.export.gguf import GGUFExporter

    exporter = GGUFExporter()
    with pytest.raises(ValueError, match="GGUF export does not support model_type 'dory'"):
        exporter.prepare_model(tiny_dory_path)
    with pytest.raises(
        ValueError, match="GGUF export does not support model_type 'inkling2_loop'"
    ):
        exporter.prepare_model(tiny_multimodal_inkling_path)


def test_load_causal_lm_forwards_config_kwargs(monkeypatch):
    captured = {}

    def fake_auto_config_from_pretrained(name_or_path, **kwargs):
        captured["auto_config"] = (name_or_path, kwargs)
        # Valid architecture: strict config validation rejects hidden_size not
        # divisible by num_attention_heads.
        return LlamaConfig(
            vocab_size=128,
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=128,
            num_hidden_layers=2,
        )

    def fake_model_from_pretrained(name_or_path, **kwargs):
        captured["model"] = (name_or_path, kwargs)
        return "model"

    monkeypatch.setattr(
        transformers.AutoConfig, "from_pretrained", fake_auto_config_from_pretrained
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        fake_model_from_pretrained,
    )

    model = load_causal_lm(
        "org/name",
        subfolder="checkpoints/model",
        token="hf_token",
        cache_dir="/tmp/cache",
        local_files_only=True,
        trust_remote_code=True,
        revision="abc123",
    )

    assert model == "model"
    name, kwargs = captured["auto_config"]
    assert name == "org/name"
    assert kwargs == dict(
        subfolder="checkpoints/model",
        token="hf_token",
        cache_dir="/tmp/cache",
        local_files_only=True,
        trust_remote_code=True,
        revision="abc123",
    )
    # Every kwarg still reaches the model loader too.
    model_name, model_kwargs = captured["model"]
    assert model_name == "org/name"
    assert model_kwargs["subfolder"] == "checkpoints/model"
    assert model_kwargs["token"] == "hf_token"
    assert model_kwargs["cache_dir"] == "/tmp/cache"
    assert model_kwargs["local_files_only"] is True
    assert model_kwargs["trust_remote_code"] is True
    assert model_kwargs["revision"] == "abc123"


def test_load_causal_lm_config_kwarg_skips_autoconfig(monkeypatch):
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        num_hidden_layers=2,
    )

    def fail(*args, **kwargs):
        raise AssertionError("AutoConfig.from_pretrained must not be called")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", fail)
    captured = {}
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        lambda name, **kwargs: captured.update(name=name, kwargs=kwargs) or "model",
    )

    model = load_causal_lm("org/name", config=config, torch_dtype=torch.float32)

    assert model == "model"
    assert captured["kwargs"]["config"] is config


def test_load_causal_lm_reraises_when_config_unreadable(monkeypatch):
    original = OSError("config.json is not a valid JSON file")

    def boom(*args, **kwargs):
        raise original

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", boom)

    with pytest.raises(OSError) as excinfo:
        load_causal_lm("org/name")

    assert "org/name" in str(excinfo.value)
    assert excinfo.value.__cause__ is original


def test_load_causal_lm_adapter_folder_reads_base_config(tiny_llama_path, tmp_path, monkeypatch):
    """A PEFT adapter folder (adapter_config.json, no config.json) loads via its base.

    The class is picked from the base model's config — the adapter folder has no
    config of its own — and the model is loaded from the adapter folder without a
    ``config=`` so transformers' own adapter handling resolves base + adapter.
    """
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": str(tiny_llama_path)})
    )

    config_calls = []
    real_auto_config = transformers.AutoConfig.from_pretrained

    def spy_auto_config(name_or_path, **kwargs):
        config_calls.append(name_or_path)
        return real_auto_config(name_or_path, **kwargs)

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", spy_auto_config)

    captured = {}
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        lambda name_or_path, **kwargs: captured.update(
            name_or_path=name_or_path, kwargs=kwargs
        )
        or "model",
    )

    model = load_causal_lm(str(adapter_dir))

    assert model == "model"
    # The config is read from the base the adapter points at, not the folder.
    assert config_calls == [str(tiny_llama_path)]
    assert captured["name_or_path"] == str(adapter_dir)
    # No config= is passed: transformers resolves base + adapter itself.
    assert "config" not in captured["kwargs"]
