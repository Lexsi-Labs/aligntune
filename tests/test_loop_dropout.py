"""CPU tests for Loop Dropout on a tiny Dory with a LoRA adapter (core/peft/loop_sampling.py)."""
import random

import pytest
import torch

from aligntune.core.peft.loop_sampling import LoopDropout, loop_dropout_gates
from aligntune.core.peft.loop_settings import apply_loop_settings, require_no_sampling

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from test_grpo_loop_wiring import DORY_KWARGS, _initialise  # noqa: E402



def _recurrent(inner):
    """Dory's recurrent decoder layers. Read from the built config: DoryConfig
    halves the layer counts when layer_types lists attention and mlp blocks
    separately (DORY_KWARGS does), so the raw kwargs would point elsewhere."""
    start = inner.config.n_input_layers
    return inner.layers[start:start + inner.config.n_recurrent_layers]

IDS = torch.tensor([[5, 9, 17, 33, 2, 64, 7, 11]])


@pytest.fixture
def dory_lora():
    """A tiny random Dory with a random (non-zero) LoRA on attention and MLP."""
    DoryConfig = getattr(transformers, "DoryConfig", None)
    DoryForCausalLM = getattr(transformers, "DoryForCausalLM", None)
    if DoryConfig is None or DoryForCausalLM is None:
        pytest.skip("transformers has no Dory classes")
    base = _initialise(DoryForCausalLM(DoryConfig(**DORY_KWARGS)))
    lora = peft.LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj", "o_proj", "up_proj", "down_proj"],
        init_lora_weights=False,  # lora_B != 0, so the delta is not zero
    )
    model = peft.get_peft_model(base, lora)
    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.normal_(0, 0.2)
    return model


def _logits(model):
    with torch.no_grad():
        return model(IDS).logits


def _seed_with_gates(want, drop_rate, num_passes=2):
    """A seed whose first draw is ``want``."""
    for seed in range(1000):
        if loop_dropout_gates(num_passes, drop_rate, random.Random(seed)) == want:
            return seed
    raise AssertionError(f"no seed draws {want}")


def _reference_logits(model, gates):
    """Logits with pass i's LoRA delta scaled by gates[i], by another route than
    LoopDropout: a call counter on the first recurrent layer's attention and peft's own
    ``scaling`` dict, set per pass. No gradient checkpointing here."""
    from peft.tuners.lora import LoraLayer

    inner = model.get_base_model().model
    recurrent = _recurrent(inner)
    lora_layers = [m for layer in recurrent for m in layer.modules() if isinstance(m, LoraLayer)]
    original = [dict(m.scaling) for m in lora_layers]
    passes = []

    def set_pass(module, args):
        gate = gates[len(passes)]
        passes.append(gate)
        for m, scaling in zip(lora_layers, original):
            for name in scaling:
                m.scaling[name] = scaling[name] * gate

    # Count passes on the attention module: Dory calls it once per pass, while
    # the decoder layer's own hooks do not fire on every pass.
    handle = recurrent[0].self_attn.register_forward_pre_hook(set_pass)
    try:
        logits = _logits(model)
    finally:
        handle.remove()
        for m, scaling in zip(lora_layers, original):
            m.scaling.update(scaling)
    assert len(passes) == len(gates)
    return logits


def test_zero_rate_is_an_exact_no_op(dory_lora):
    """(a) p=0: the same logits as without the hooks, in training mode."""
    dory_lora.train()
    before = _logits(dory_lora)
    LoopDropout(dory_lora, 0.0, seed=0)
    assert torch.equal(_logits(dory_lora), before)


def test_eval_mode_is_unchanged_whatever_the_rate(dory_lora):
    """(b) eval mode: every pass applies the adapter, unscaled."""
    dory_lora.eval()
    before = _logits(dory_lora)
    dropout = LoopDropout(dory_lora, 0.5, seed=0)
    for _ in range(3):
        assert torch.equal(_logits(dory_lora), before)
    assert dropout.gates is None


@pytest.mark.parametrize("want", [[0.0, 2.0], [2.0, 0.0], [2.0, 2.0]])
def test_gates_match_a_manual_computation(dory_lora, want):
    """(c) training, fixed seed: a pass with gate 0 runs without its LoRA delta,
    a kept pass runs with the delta times 1/(1-p); checked against a reference
    built by another route."""
    dory_lora.train()
    plain = _logits(dory_lora)
    dropout = LoopDropout(dory_lora, 0.5, seed=_seed_with_gates(want, 0.5))
    got = _logits(dory_lora)
    assert dropout.gates == want
    dropout.remove()
    torch.testing.assert_close(got, _reference_logits(dory_lora, want))
    assert not torch.allclose(got, plain)


def test_every_forward_keeps_at_least_the_last_pass(dory_lora):
    """(d) at a high rate no forward drops every pass: when the earlier passes
    are all dropped, the last pass keeps its adapter."""
    dory_lora.train()
    dropout = LoopDropout(dory_lora, 0.9, seed=0)
    draws = []
    for _ in range(60):
        _logits(dory_lora)
        draws.append(dropout.gates)
    assert all(gates[-1] != 0.0 for gates in draws if not any(gates[:-1]))
    assert any(gates[0] == 0.0 and gates[-1] != 0.0 for gates in draws)  # the case was exercised


def test_gradient_checkpointing_replays_the_same_gates(dory_lora):
    """The checkpointing replay must use each pass's own gate: LoRA gradients
    with and without checkpointing agree when pass 0 is dropped."""
    dory_lora.train()
    seed = _seed_with_gates([0.0, 2.0], 0.5)
    dropout = LoopDropout(dory_lora, 0.5, seed=seed)

    def lora_grads():
        dory_lora.zero_grad()
        dropout.rng = random.Random(seed)
        dory_lora(IDS).logits.float().pow(2).mean().backward()
        assert dropout.gates == [0.0, 2.0]
        return {n: p.grad.clone() for n, p in dory_lora.named_parameters() if "lora_" in n and p.grad is not None}

    plain = lora_grads()
    dory_lora.get_base_model().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    checkpointed = lora_grads()
    assert plain.keys() == checkpointed.keys() and plain
    for name in plain:
        torch.testing.assert_close(checkpointed[name], plain[name], msg=name)


def test_refuses_bad_setups(dory_lora):
    """No LoRA on the recurrent layers, a rate outside [0, 1), last_loop mode."""
    with pytest.raises(ValueError, match="none was found"):
        LoopDropout(transformers.DoryForCausalLM(transformers.DoryConfig(**DORY_KWARGS)), 0.1)
    with pytest.raises(ValueError, match="drop_rate must be in"):
        LoopDropout(dory_lora, 1.0)
    config = dory_lora.get_base_model().config
    config.recurrent_kv_cache_mode = "last_loop"
    with pytest.raises(ValueError, match="per_loop"):
        LoopDropout(dory_lora, 0.1)


def test_config_path(dory_lora):
    """(e) model.loop.adapter_dropout passes for Dory, is refused for
    non-looped models (and, in test_loop_settings, for Inkling), and every
    trainer other than TRL text SFT refuses it."""
    apply_loop_settings(dory_lora.get_base_model().config, {"adapter_dropout": 0.1})
    llama = transformers.LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2)
    with pytest.raises(ValueError, match="not a looped model"):
        apply_loop_settings(llama, {"adapter_dropout": 0.1})
    with pytest.raises(ValueError, match="loop.adapter_dropout is only supported by the TRL text SFT trainer"):
        require_no_sampling({"loop": {"adapter_dropout": 0.1}}, "TRL GRPO")
    require_no_sampling({"loop": {"adapter_dropout": 0.0}}, "TRL GRPO")  # 0 means off
