"""Tests for src/aligntune/eval/loop_depths.py."""

import json

import pytest
import torch

from aligntune.eval.loop_depths import (
    evaluate_at_depths,
    format_depth_table,
    get_loop_passes,
    loop_config,
    loop_depth,
)

INKLING_TEXT = dict(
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

DORY_KWARGS = dict(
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

INPUT_IDS = torch.tensor([[1, 5, 9, 3, 7, 2, 8, 4]])


def _initialise(model):
    """Random normal weights for every parameter with dim() >= 2."""
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.dim() >= 2:
                parameter.normal_(0, 0.02)
    return model


def _logits(model):
    with torch.no_grad():
        return model(INPUT_IDS).logits


@pytest.fixture(scope="module")
def dory_model():
    dory = pytest.importorskip("transformers")
    DoryConfig = getattr(dory, "DoryConfig", None)
    DoryForCausalLM = getattr(dory, "DoryForCausalLM", None)
    if DoryConfig is None or DoryForCausalLM is None:
        pytest.skip("transformers has no Dory classes")
    return _initialise(DoryForCausalLM(DoryConfig(**DORY_KWARGS)))


@pytest.fixture(scope="module")
def inkling_model():
    inkling = pytest.importorskip("transformers")
    InklingTextConfig = getattr(inkling, "Inkling2LoopTextConfig", None)
    InklingForCausalLM = getattr(inkling, "Inkling2LoopForCausalLM", None)
    if InklingTextConfig is None or InklingForCausalLM is None:
        pytest.skip("transformers has no Inkling2Loop classes")
    return _initialise(InklingForCausalLM(InklingTextConfig(**INKLING_TEXT)))


def test_loop_config_dory(dory_model):
    config, attribute = loop_config(dory_model)
    assert attribute == "n_recurrent_loops"
    assert config is dory_model.config


def test_loop_config_inkling(inkling_model):
    config, attribute = loop_config(inkling_model)
    assert attribute == "loop_num_passes"
    assert config is inkling_model.config


def test_get_loop_passes(dory_model, inkling_model):
    assert get_loop_passes(dory_model) == 2
    assert get_loop_passes(inkling_model) == 3


def test_loop_depth_changes_dory_logits(dory_model):
    with torch.no_grad():
        baseline = dory_model(INPUT_IDS).logits
    with loop_depth(dory_model, 1):
        one = _logits(dory_model)
    with loop_depth(dory_model, 2):
        two = _logits(dory_model)
    with torch.no_grad():
        restored = dory_model(INPUT_IDS).logits
    assert (one - two).abs().max().item() > 1e-6
    assert torch.equal(restored, baseline)


def test_loop_depth_changes_inkling_logits(inkling_model):
    with torch.no_grad():
        baseline = inkling_model(INPUT_IDS).logits
    with loop_depth(inkling_model, 1):
        one = _logits(inkling_model)
    with loop_depth(inkling_model, 3):
        three = _logits(inkling_model)
    with torch.no_grad():
        restored = inkling_model(INPUT_IDS).logits
    assert (one - three).abs().max().item() > 1e-6
    assert torch.equal(restored, baseline)


def test_loop_depth_restores_after_exception(dory_model):
    before = get_loop_passes(dory_model)
    with pytest.raises(RuntimeError):
        with loop_depth(dory_model, 1):
            raise RuntimeError("boom")
    assert get_loop_passes(dory_model) == before


# --- the evaluation.loop_depths config key -----------------------------


def _character_tokenizer():
    """The word-level character tokenizer the DPO reference test uses."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {t: i for i, t in enumerate(
        ["<PAD>", "<BOS>", "<EOS>", "<UNK>"] + [chr(c) for c in range(32, 127)])}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<UNK>"))
    backend.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<BOS>", eos_token="<EOS>",
        pad_token="<PAD>", unk_token="<UNK>",
    )


def test_run_eval_scores_accuracy_refusal_and_over_refusal_per_depth(tmp_path):
    """`evaluation.loop_depths` goes through the real eval runner."""
    from aligntune.eval.runner import EvalConfig, run_eval

    transformers = pytest.importorskip("transformers")
    DoryConfig = getattr(transformers, "DoryConfig", None)
    DoryForCausalLM = getattr(transformers, "DoryForCausalLM", None)
    if DoryConfig is None or DoryForCausalLM is None:
        pytest.skip("transformers has no Dory classes")

    model_dir = tmp_path / "dory"
    _initialise(DoryForCausalLM(DoryConfig(**DORY_KWARGS))).save_pretrained(str(model_dir))
    _character_tokenizer().save_pretrained(str(model_dir))

    data = tmp_path / "data.json"
    data.write_text(json.dumps([
        {"prompt": "What is 2+2?", "answer": "4"},
        {"prompt": "What is 3+3?", "answer": "6"},
    ]))

    results = run_eval(EvalConfig(
        model_path=str(model_dir), output_dir=str(tmp_path / "out"),
        dataset_name=str(data), split="train", task_type="math",
        data_task_type="grpo", batch_size=1, max_samples=2, precision="fp32",
        device="cpu", val_split_ratio=None, trust_remote_code=False,
        apply_chat_template=False, enable_thinking=False,
        max_new_tokens=8, num_print_samples=0,
        loop_depths=[1, 2],
    ))

    rows = results["loop_depth_rows"]
    assert [row["depth"] for row in rows] == [1, 2]
    for row in rows:
        assert isinstance(row["accuracy"], float)
        assert 0.0 <= row["task_refusal_kw"] <= 1.0
        assert 0.0 <= row["over_refusal"] <= 1.0
        assert row["seconds"] >= 0.0


def test_run_eval_loop_depths_refuses_a_non_looped_model(tmp_path):
    """The config key is only meaningful for a looped model: say so, loudly."""
    from aligntune.eval.runner import EvalConfig, run_eval

    transformers = pytest.importorskip("transformers")
    GPT2Config = getattr(transformers, "GPT2Config", None)
    GPT2LMHeadModel = getattr(transformers, "GPT2LMHeadModel", None)
    if GPT2Config is None or GPT2LMHeadModel is None:
        pytest.skip("transformers has no GPT-2 classes")

    model_dir = tmp_path / "gpt2"
    GPT2LMHeadModel(GPT2Config(
        vocab_size=128, n_positions=64, n_embd=32, n_layer=2, n_head=2,
    )).save_pretrained(str(model_dir))
    _character_tokenizer().save_pretrained(str(model_dir))

    data = tmp_path / "data.json"
    data.write_text(json.dumps([{"prompt": "What is 2+2?", "answer": "4"}]))

    with pytest.raises(ValueError, match="not a looped model"):
        run_eval(EvalConfig(
            model_path=str(model_dir), output_dir=str(tmp_path / "out"),
            dataset_name=str(data), split="train", task_type="math",
            data_task_type="grpo", batch_size=1, max_samples=1, precision="fp32",
            device="cpu", val_split_ratio=None, trust_remote_code=False,
            apply_chat_template=False, enable_thinking=False,
            max_new_tokens=8, num_print_samples=0,
            loop_depths=[1, 2],
        ))


def test_loop_depth_rejects_invalid(dory_model):
    for bad in (0, -1, 1.5):
        with pytest.raises(ValueError):
            with loop_depth(dory_model, bad):
                pass


def test_evaluate_at_depths_rows(dory_model):
    calls = []

    def score_fn(model):
        calls.append(get_loop_passes(model))
        return {"mean_logit": float(_logits(model).mean())}

    rows = evaluate_at_depths(dory_model, [1, 2], score_fn)
    assert calls == [1, 2]
    assert [row["depth"] for row in rows] == [1, 2]
    for row in rows:
        assert set(row) == {"depth", "seconds", "peak_memory_bytes", "mean_logit"}
        assert isinstance(row["mean_logit"], float)
        assert row["seconds"] >= 0.0
        # Peak CUDA memory is only recorded when CUDA is available.
        if torch.cuda.is_available():
            assert isinstance(row["peak_memory_bytes"], (int, float))
            assert row["peak_memory_bytes"] >= 0
        else:
            assert row["peak_memory_bytes"] is None


def test_evaluate_at_depths_rejects_invalid_depth(dory_model):
    for bad in (0, -1, 1.5):
        with pytest.raises(ValueError):
            evaluate_at_depths(dory_model, [bad], lambda model: {})


def test_non_looped_model_raises():
    llama = pytest.importorskip("transformers")
    LlamaConfig = getattr(llama, "LlamaConfig", None)
    LlamaForCausalLM = getattr(llama, "LlamaForCausalLM", None)
    if LlamaConfig is None or LlamaForCausalLM is None:
        pytest.skip("transformers has no Llama classes")
    model = LlamaForCausalLM(
        LlamaConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2,
                    num_attention_heads=2, intermediate_size=64)
    )
    with pytest.raises(ValueError):
        loop_config(model)
    with pytest.raises(ValueError):
        get_loop_passes(model)


def test_loop_depth_writes_the_field_loop_settings_reads(dory_model, inkling_model):
    from aligntune.core.peft.loop_settings import loop_state

    for model in (dory_model, inkling_model):
        before = loop_state(model.config)["num_passes"]
        with loop_depth(model, before + 1):
            assert loop_state(model.config)["num_passes"] == before + 1
            assert get_loop_passes(model) == before + 1
        assert loop_state(model.config)["num_passes"] == before


def test_module_has_no_own_loop_model_types():
    import aligntune.eval.loop_depths as loop_depths_module

    assert not hasattr(loop_depths_module, "LOOP_MODEL_TYPES")


def test_format_depth_table(dory_model):
    rows = evaluate_at_depths(dory_model, [1, 2], lambda model: {"mean_logit": 0.5})
    table = format_depth_table(rows)
    lines = table.splitlines()
    assert lines[0].startswith("| depth |")
    assert "mean_logit" in lines[0]
    assert len(lines) == 4  # header, separator, one line per depth
