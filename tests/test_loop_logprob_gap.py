"""Numerics of the log-prob gap helpers and the last_loop KV-mode guard."""
import pytest
import torch

from aligntune.core.rl.logprob_gap import (
    LogProbGapMeter,
    check_kv_mode_for_rl,
    mean_abs_logprob_gap,
)

TEXT_KWARGS = dict(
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
    """Give every dim>=2 parameter small random values so outputs are not degenerate."""
    torch.manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() >= 2:
                p.normal_(0, 0.02)


# --- mean_abs_logprob_gap numerics -----------------------------------------


def test_identical_tensors_have_zero_gap():
    a = torch.tensor([[-1.0, -2.0], [-0.5, -3.0]])
    assert mean_abs_logprob_gap(a, a.clone()) == 0.0


def test_known_difference():
    rollout = torch.tensor([[1.0, 2.0, 3.0]])
    trainer = torch.tensor([[0.5, 2.5, 3.0]])
    # |0.5| + |0.5| + |0.0| -> mean 1/3
    assert mean_abs_logprob_gap(rollout, trainer) == pytest.approx(1.0 / 3.0)


def test_mask_excludes_a_bad_token():
    rollout = torch.tensor([[1.0, 100.0]])
    trainer = torch.tensor([[1.0, 0.0]])
    mask = torch.tensor([[True, False]])
    assert mean_abs_logprob_gap(rollout, trainer, mask=mask) == 0.0
    # A 0/1 mask works the same way.
    assert mean_abs_logprob_gap(rollout, trainer, mask=torch.tensor([[1, 0]])) == 0.0


def test_shape_mismatch_raises():
    a = torch.zeros(2, 3)
    b = torch.zeros(3, 2)
    with pytest.raises(ValueError):
        mean_abs_logprob_gap(a, b)


def test_non_tensor_inputs_raise():
    with pytest.raises(ValueError):
        mean_abs_logprob_gap([1.0, 2.0], torch.tensor([1.0, 2.0]))


def test_empty_mask_raises():
    a = torch.zeros(2, 3)
    with pytest.raises(ValueError):
        mean_abs_logprob_gap(a, a.clone(), mask=torch.zeros(2, 3, dtype=torch.bool))


def test_mask_shape_mismatch_raises():
    a = torch.zeros(2, 3)
    with pytest.raises(ValueError):
        mean_abs_logprob_gap(a, a.clone(), mask=torch.ones(3, 2, dtype=torch.bool))


# --- LogProbGapMeter --------------------------------------------------------


def test_meter_summary_empty():
    meter = LogProbGapMeter()
    assert meter.gaps == []
    assert meter.summary() == {"count": None, "mean": None, "last": None, "max": None}
    assert meter.is_healthy() is False


def test_meter_summary_after_updates():
    meter = LogProbGapMeter()
    a = torch.tensor([1.0, 2.0])
    for gap in (0.01, 0.03, 0.02):
        meter.update(a, a - gap)
    assert meter.gaps == pytest.approx([0.01, 0.03, 0.02])
    summary = meter.summary()
    assert summary["count"] == 3.0
    assert summary["mean"] == pytest.approx(0.02)
    assert summary["last"] == pytest.approx(0.02)
    assert summary["max"] == pytest.approx(0.03)


def test_meter_flat_series_is_healthy():
    meter = LogProbGapMeter()
    a = torch.tensor([1.0, 2.0, 3.0])
    for _ in range(8):
        meter.update(a, a - 0.01)
    assert meter.is_healthy() is True


def test_meter_rising_series_is_unhealthy():
    meter = LogProbGapMeter()
    a = torch.tensor([1.0, 2.0, 3.0])
    for gap in (0.001, 0.002, 0.003, 0.004, 0.05, 0.06, 0.07, 0.08):
        meter.update(a, a - gap)
    # Mean of all gaps is above max_gap, and the last quarter drifts up.
    assert meter.is_healthy() is False


def test_meter_rising_but_small_mean_is_unhealthy():
    meter = LogProbGapMeter()
    a = torch.tensor([1.0, 2.0, 3.0])
    for gap in (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.03):
        meter.update(a, a - gap)
    # Mean 0.00375 <= max_gap, but the last quarter (0.015) is more than
    # flat_tolerance (0.01) above the first quarter (0.0).
    assert meter.is_healthy() is False


def test_meter_single_update_only_checks_mean():
    meter = LogProbGapMeter()
    a = torch.tensor([1.0, 2.0])
    meter.update(a, a - 0.02)
    assert meter.is_healthy() is True
    meter.update(a, a - 0.03)
    assert meter.is_healthy() is False


def test_meter_update_applies_mask():
    meter = LogProbGapMeter()
    rollout = torch.tensor([[1.0, 100.0]])
    trainer = torch.tensor([[1.0, 0.0]])
    gap = meter.update(rollout, trainer, mask=torch.tensor([[True, False]]))
    assert gap == 0.0
    assert meter.gaps == [0.0]


# --- check_kv_mode_for_rl ---------------------------------------------------


def test_dory_last_loop_raises_on_model_and_config():
    pytest.importorskip("transformers", minversion="5.24")
    from transformers import DoryConfig, DoryForCausalLM

    config = DoryConfig(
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
        recurrent_kv_cache_mode="last_loop",
    )
    model = DoryForCausalLM(config)
    _init_weights(model)
    with pytest.raises(ValueError, match="per_loop"):
        check_kv_mode_for_rl(model)
    with pytest.raises(ValueError, match="per_loop"):
        check_kv_mode_for_rl(config)


def test_dory_per_loop_does_not_raise():
    pytest.importorskip("transformers", minversion="5.24")
    from transformers import DoryConfig, DoryForCausalLM

    config = DoryConfig(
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
    model = DoryForCausalLM(config)
    _init_weights(model)
    assert check_kv_mode_for_rl(model) is None
    assert check_kv_mode_for_rl(config) is None


def test_inkling_loop_model_does_not_raise():
    pytest.importorskip("transformers", minversion="5.24")
    from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

    model = Inkling2LoopForCausalLM(Inkling2LoopTextConfig(**TEXT_KWARGS))
    _init_weights(model)
    assert check_kv_mode_for_rl(model) is None
    assert check_kv_mode_for_rl(model.config) is None


def test_plain_llama_does_not_raise():
    pytest.importorskip("transformers")
    from transformers import LlamaConfig, LlamaForCausalLM

    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
        )
    )
    _init_weights(model)
    assert check_kv_mode_for_rl(model) is None
