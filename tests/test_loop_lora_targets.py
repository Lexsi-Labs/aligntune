"""CPU test: LoRA targets and guards on the looped architectures (Inkling, Dory).

Tiny random-weight models, no downloads. Inkling's attention projections are
wrapper modules (the real ``nn.Linear`` sits at ``q_proj.linear``) and its loop
message gates are linears that must not be adapted by default; Dory keeps the
plain Llama-style names.
"""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from aligntune.core.peft.lora import LoraAdapter
from aligntune.core.peft.loop_targets import (
    apply_loop_skip_modules,
    check_loop_checkpointing,
    check_model_checkpointing,
    is_looped_config,
    loop_quantization_skip_modules,
)
from aligntune.core.sft.config import PeftConfigData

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


def _inkling():
    from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

    return Inkling2LoopForCausalLM(Inkling2LoopTextConfig(**TEXT))


def _dory():
    from transformers import DoryConfig, DoryForCausalLM

    return DoryForCausalLM(DoryConfig(
        vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=6,
        n_input_layers=2, n_recurrent_layers=2, n_output_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        sliding_window=64, max_position_embeddings=128, pad_token_id=0, eos_token_id=1,
        layer_types=["sliding_attention", "mlp", "full_attention", "mlp", "full_attention", "mlp"],
    ))


def _inkling_multimodal():
    from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

    vision_config = dict(
        model_type="inkling2_vision",
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        projection_hidden_dim=32,
        text_hidden_size=64,
        native_patch_size=4,
        posemb_grid_size=4,
    )
    return Inkling2LoopForConditionalGeneration(
        Inkling2LoopConfig(text_config=TEXT, vision_config=vision_config, image_token_id=100)
    )


def _linear_names(model):
    """Full names of every ``nn.Linear`` module in the model."""
    return [name for name, m in model.named_modules() if isinstance(m, torch.nn.Linear)]


def _apply(model, **peft_kwargs):
    config = SimpleNamespace(
        model=SimpleNamespace(
            peft=PeftConfigData(enabled=True, rank=2, alpha=4, dropout=0.0, **peft_kwargs),
            train_embeddings=False,
        ),
        train=SimpleNamespace(extra_params={}),
    )
    return LoraAdapter(config).apply_to_transformers(model)


def _adapted_modules(peft_model):
    """Full module names that carry LoRA weights."""
    return {
        n.rsplit(".lora_", 1)[0]
        for n, _ in peft_model.named_parameters()
        if ".lora_" in n
    }


def test_inkling_default_targets_are_attention_linears():
    torch.manual_seed(0)
    model = _inkling()
    peft_model = _apply(model)
    adapted = _adapted_modules(peft_model)
    assert adapted
    assert all(
        name.endswith((".q_proj.linear", ".k_proj.linear", ".v_proj.linear", ".o_proj.linear"))
        for name in adapted
    )
    assert all("message_gate" not in name and "gate_proj" not in name for name in adapted)
    input_ids = torch.randint(0, 128, (2, 8))
    peft_model(input_ids=input_ids, labels=input_ids).loss.backward()


def test_inkling_mlp_style_targets_raise():
    torch.manual_seed(0)
    with pytest.raises(ValueError) as excinfo:
        _apply(_inkling(), target_modules=["gate_proj", "up_proj", "down_proj"])
    message = str(excinfo.value)
    assert "message_gate" in message or "gate_proj" in message


def test_inkling_explicit_gate_target_is_allowed():
    torch.manual_seed(0)
    peft_model = _apply(_inkling(), target_modules=["q_message_gate.down_proj"])
    adapted = _adapted_modules(peft_model)
    assert adapted
    assert all(name.endswith("q_message_gate.down_proj") for name in adapted)


def test_skip_modules_helper():
    assert loop_quantization_skip_modules("inkling2_loop") == ["lm_head", r".*message_gate"]
    assert loop_quantization_skip_modules("inkling2_loop_text") == ["lm_head", r".*message_gate"]
    assert loop_quantization_skip_modules("dory") == []
    assert loop_quantization_skip_modules("llama") == []


def test_is_looped_config():
    from transformers import LlamaConfig

    assert is_looped_config(_dory().config)
    assert is_looped_config(_inkling().config)
    new_loop = SimpleNamespace(model_type="my_new_loop", n_recurrent_loops=2)
    assert is_looped_config(new_loop)
    assert is_looped_config(
        SimpleNamespace(model_type="wrapper", text_config=new_loop)
    )
    assert not is_looped_config(
        LlamaConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2,
                    num_attention_heads=2, intermediate_size=64)
    )
    assert not is_looped_config(None)
def test_skip_list_matches_message_gates_and_lm_head():
    """Every message-gate linear and lm_head must be skipped; the attention
    linears must not be."""
    from transformers.quantizers.quantizers_utils import should_convert_module

    skip_list = loop_quantization_skip_modules("inkling2_loop")
    for model in (_inkling(), _inkling_multimodal()):
        names = _linear_names(model)
        gates = [n for n in names if "message_gate" in n]
        assert gates, f"expected message_gate linears in {type(model).__name__}"
        for name in names:
            if "message_gate" in name or name == "lm_head":
                assert not should_convert_module(name, skip_list), name
        # Attention linears must still be converted.
        attention = [n for n in names if n.endswith((".q_proj.linear", ".k_proj.linear", ".v_proj.linear"))]
        assert attention, f"expected attention linears in {type(model).__name__}"
        for name in attention:
            assert should_convert_module(name, skip_list), name


def test_apply_loop_skip_modules_merges_existing_entries():
    class _Cfg:
        llm_int8_skip_modules = ["some_existing"]

    cfg = _Cfg()
    out = apply_loop_skip_modules(cfg, "inkling2_loop")
    assert out is cfg
    assert cfg.llm_int8_skip_modules == ["some_existing", "lm_head", r".*message_gate"]
    # Idempotent: applying again does not duplicate.
    apply_loop_skip_modules(cfg, "inkling2_loop")
    assert cfg.llm_int8_skip_modules == ["some_existing", "lm_head", r".*message_gate"]


def test_apply_loop_skip_modules_noop():
    class _Cfg:
        llm_int8_skip_modules = None

    cfg = _Cfg()
    assert apply_loop_skip_modules(cfg, "dory") is cfg
    assert cfg.llm_int8_skip_modules is None
    assert apply_loop_skip_modules(cfg, "llama") is cfg
    assert cfg.llm_int8_skip_modules is None
    assert apply_loop_skip_modules(None, "inkling2_loop") is None


def test_check_loop_checkpointing():
    for model_type in ("dory", "inkling2_loop"):
        with pytest.raises(ValueError):
            check_loop_checkpointing(model_type, {"use_reentrant": True}, world_size=2)
        check_loop_checkpointing(model_type, {"use_reentrant": False}, world_size=2)
        check_loop_checkpointing(model_type, {"use_reentrant": True}, world_size=1)
    check_loop_checkpointing("llama", {"use_reentrant": True}, world_size=2)


def test_check_model_checkpointing_reads_the_loaded_models_type(monkeypatch):
    model = _dory()
    train_cfg = SimpleNamespace(gradient_checkpointing_kwargs={"use_reentrant": True})
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError):
        check_model_checkpointing(model, train_cfg)
    monkeypatch.setenv("WORLD_SIZE", "1")
    check_model_checkpointing(model, train_cfg)
    monkeypatch.setenv("WORLD_SIZE", "2")
    check_model_checkpointing(model, SimpleNamespace(gradient_checkpointing_kwargs={"use_reentrant": False}))
    # No gradient_checkpointing_kwargs at all: nothing to refuse.
    check_model_checkpointing(model, SimpleNamespace())


def test_dory_default_targets_unchanged():
    torch.manual_seed(0)
    peft_model = _apply(_dory())
    adapted = {name.rsplit(".", 1)[-1] for name in _adapted_modules(peft_model)}
    assert adapted == {"q_proj", "k_proj", "v_proj", "o_proj"}
    assert all(
        "message_gate" not in name and not name.endswith("gate_proj")
        for name in _adapted_modules(peft_model)
    )
