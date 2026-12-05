"""Tests for sampled loop counts and Loop Dropout (core/peft/loop_sampling.py)."""
import random

import pytest
import torch

from aligntune.core.peft.loop_settings import apply_loop_settings, require_no_sampling
from aligntune.core.peft.loop_sampling import (
    LoopDepthCallback,
    LoopDepthSampler,
    loop_dropout_gates,
    parse_sampling,
)

transformers = pytest.importorskip("transformers")


def _seed_weights(model):
    """Give every >=2-dim parameter a small random value, so outputs are not
    degenerate."""
    torch.manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() >= 2:
                p.normal_(0, 0.02)


# --- parse_sampling -------------------------------------------------------


def test_parse_sampling_accepts_valid_spec():
    values, probs = parse_sampling(
        {"values": [1, 2, 3], "probs": [0.2, 0.3, 0.5]}
    )
    assert values == [1, 2, 3]
    assert probs == [0.2, 0.3, 0.5]


@pytest.mark.parametrize(
    "spec",
    [
        {"probs": [1.0]},  # missing "values"
        {"values": [1]},  # missing "probs"
        {"values": [1, 2], "probs": [1.0]},  # lengths differ
        {"values": [0, 1], "probs": [0.5, 0.5]},  # value < 1
        {"values": [1.5, 1], "probs": [0.5, 0.5]},  # value not an int
        {"values": [True, 1], "probs": [0.5, 0.5]},  # bool is not an int here
        {"values": [1, 2], "probs": [-0.5, 1.5]},  # negative probability
        {"values": [1, 2], "probs": [0.5, 0.4]},  # sum != 1
        {"values": [1, 2], "probs": [0.5, 0.5, 0.0]},  # sum over 1
    ],
)
def test_parse_sampling_rejects_bad_specs(spec):
    with pytest.raises(ValueError):
        parse_sampling(spec)


def test_parse_sampling_tolerates_rounding_within_1e_6():
    values, probs = parse_sampling(
        {"values": [1, 2], "probs": [1 / 3, 2 / 3]}
    )
    assert values == [1, 2]
    assert probs == pytest.approx([1 / 3, 2 / 3])


# --- LoopDepthSampler -----------------------------------------------------


def test_sampler_is_reproducible_for_equal_seeds():
    spec = {"values": [1, 2, 3, 4], "probs": [0.25, 0.25, 0.25, 0.25]}
    a = LoopDepthSampler.from_spec(spec, seed=7)
    b = LoopDepthSampler.from_spec(spec, seed=7)
    draws_a = [a.sample() for _ in range(50)]
    draws_b = [b.sample() for _ in range(50)]
    assert draws_a == draws_b


def test_sampler_only_returns_listed_values_and_covers_them():
    spec = {"values": [1, 2, 3, 4], "probs": [0.25, 0.25, 0.25, 0.25]}
    sampler = LoopDepthSampler.from_spec(spec, seed=0)
    draws = [sampler.sample() for _ in range(200)]
    assert set(draws) <= {1, 2, 3, 4}
    assert set(draws) == {1, 2, 3, 4}


def test_sampler_honours_zero_probability_values():
    spec = {"values": [1, 2], "probs": [1.0, 0.0]}
    sampler = LoopDepthSampler.from_spec(spec, seed=3)
    assert set(sampler.sample() for _ in range(100)) == {1}


# --- loop_dropout_gates ---------------------------------------------------


def test_gates_are_zero_or_rescaled_one():
    rng = random.Random(0)
    gates = loop_dropout_gates(4, 0.3, rng)
    assert len(gates) == 4
    for gate in gates:
        assert gate in (0.0, pytest.approx(1 / 0.7))


def test_gates_are_never_all_zero():
    rng = random.Random(11)
    for _ in range(500):
        gates = loop_dropout_gates(3, 0.9, rng)
        assert any(gate != 0.0 for gate in gates)
        for gate in gates:
            assert gate in (0.0, pytest.approx(10.0))


def test_mean_gate_is_about_one():
    rng = random.Random(5)
    total = 0.0
    draws = 4000
    for _ in range(draws):
        total += sum(loop_dropout_gates(4, 0.5, rng))
    mean = total / (draws * 4)
    assert 0.95 <= mean <= 1.1


@pytest.mark.parametrize(
    "num_passes,drop_rate",
    [(0, 0.5), (-1, 0.5), (2, -0.1), (2, 1.0), (2, 1.5)],
)
def test_gates_reject_bad_arguments(num_passes, drop_rate):
    with pytest.raises(ValueError):
        loop_dropout_gates(num_passes, drop_rate, random.Random(0))


def test_gates_no_dropout_is_all_ones():
    gates = loop_dropout_gates(3, 0.0, random.Random(0))
    assert gates == [1.0, 1.0, 1.0]


# --- LoopDepthCallback ----------------------------------------------------


@pytest.fixture(scope="module")
def dory_model():
    DoryConfig = getattr(transformers, "DoryConfig", None)
    DoryForCausalLM = getattr(transformers, "DoryForCausalLM", None)
    if DoryConfig is None or DoryForCausalLM is None:
        pytest.skip("Dory classes not available in this transformers")
    model = DoryForCausalLM(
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
    _seed_weights(model)
    return model


def test_callback_samples_and_restores(dory_model):
    original = dory_model.config.n_recurrent_loops
    sampler = LoopDepthSampler.from_spec(
        {"values": [1, 2, 3], "probs": [1 / 3, 1 / 3, 1 / 3]}, seed=0
    )
    callback = LoopDepthCallback(dory_model, sampler)
    callback.on_train_begin(args=None, state=None, control=None)
    depths = []
    for _ in range(50):
        callback.on_step_begin(args=None, state=None, control=None)
        depths.append(dory_model.config.n_recurrent_loops)
    assert set(depths) <= {1, 2, 3}
    assert len(set(depths)) >= 2
    callback.on_train_end(args=None, state=None, control=None)
    assert dory_model.config.n_recurrent_loops == original


# --- real Trainer run: eval and checkpoints at the base depth --------------


def test_trainer_eval_and_checkpoints_use_base_depth():
    """A real transformers Trainer run on a tiny Dory: the callback samples a
    depth per step, but evaluation and mid-run checkpoints must see the base
    depth (2), not a sampled one."""
    DoryConfig = getattr(transformers, "DoryConfig", None)
    DoryForCausalLM = getattr(transformers, "DoryForCausalLM", None)
    if DoryConfig is None or DoryForCausalLM is None:
        pytest.skip("Dory classes not available in this transformers")
    TrainingArguments = getattr(transformers, "TrainingArguments", None)
    Trainer = getattr(transformers, "Trainer", None)
    if TrainingArguments is None or Trainer is None:
        pytest.skip("transformers Trainer not available")

    model = DoryForCausalLM(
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
    _seed_weights(model)
    base_depth = model.config.n_recurrent_loops
    assert base_depth == 2

    def make_dataset(rows):
        rows = [list(r) for r in rows]
        data = [
            {
                "input_ids": torch.tensor(row, dtype=torch.long),
                "labels": torch.tensor(row, dtype=torch.long),
            }
            for row in rows
        ]
        Dataset = getattr(transformers, "Dataset", None)
        if Dataset is not None:
            return Dataset.from_list(data)
        return data

    train_ds = make_dataset([[1, 5, 9, 3], [7, 2, 8, 4], [6, 1, 4, 3], [9, 5, 2, 7]])
    eval_ds = make_dataset([[1, 5, 9, 3], [7, 2, 8, 4]])

    import tempfile

    out_dir = tempfile.mkdtemp()
    if True:
        args = TrainingArguments(
            output_dir=out_dir,
            max_steps=4,
            eval_strategy="steps",
            eval_steps=1,
            save_strategy="steps",
            save_steps=2,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            logging_steps=10,
            report_to=[],
            seed=0,
            use_cpu=True,
        )
        sampler = LoopDepthSampler.from_spec(
            {"values": [1, 2, 3, 4], "probs": [0.25, 0.25, 0.25, 0.25]}, seed=0
        )
        callback = LoopDepthCallback(model, sampler)
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
        )
        trainer.add_callback(callback)

        eval_depths = []
        train_depths = []
        evaluating = {"on": False}
        hooks = []
        original_evaluate = trainer.evaluate

        def evaluate_and_flag(*args, **kwargs):
            evaluating["on"] = True
            try:
                return original_evaluate(*args, **kwargs)
            finally:
                evaluating["on"] = False

        trainer.evaluate = evaluate_and_flag

        def hook(module, input, output):
            (eval_depths if evaluating["on"] else train_depths).append(model.config.n_recurrent_loops)

        hooks.append(model.register_forward_hook(hook))

        try:
            trainer.train()
        finally:
            for h in hooks:
                h.remove()

    # Evaluation always runs at the base depth, because on_step_end restores it
    # before the Trainer evaluates or saves; training steps do see sampled depths.
    assert eval_depths, "no evaluation forward pass was recorded"
    assert all(d == base_depth for d in eval_depths), (
        f"evaluation saw a sampled depth, not the base: {sorted(set(eval_depths))}"
    )
    assert set(train_depths) - {base_depth}, "training never ran at a sampled depth"
    assert model.config.n_recurrent_loops == base_depth

    # Every mid-run checkpoint's config must record the base depth.
    import glob
    import json
    import os

    checkpoints = sorted(glob.glob(os.path.join(out_dir, "checkpoint-*")))
    assert checkpoints, f"no checkpoints saved in {out_dir}"
    for ckpt in checkpoints:
        with open(os.path.join(ckpt, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        assert cfg.get("n_recurrent_loops") == base_depth, (
            f"{ckpt}/config.json has n_recurrent_loops={cfg.get('n_recurrent_loops')}, "
            f"expected {base_depth}"
        )


# --- determinism: same (seed, step) gives the same depth --------------------


def test_same_seed_and_step_gives_same_depth():
    """Two fresh callbacks with the same seed draw the same depth for the same
    global_step, so a resumed run reproduces the same sequence."""
    DoryConfig = getattr(transformers, "DoryConfig", None)
    DoryForCausalLM = getattr(transformers, "DoryForCausalLM", None)
    if DoryConfig is None or DoryForCausalLM is None:
        pytest.skip("Dory classes not available in this transformers")

    model = DoryForCausalLM(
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
    _seed_weights(model)

    class _State:
        def __init__(self, global_step):
            self.global_step = global_step

    spec = {"values": [1, 2, 3, 4], "probs": [0.25, 0.25, 0.25, 0.25]}
    cb1 = LoopDepthCallback(model, LoopDepthSampler.from_spec(spec, seed=7))
    cb2 = LoopDepthCallback(model, LoopDepthSampler.from_spec(spec, seed=7))
    cb1.on_train_begin(args=None, state=None, control=None)
    cb2.on_train_begin(args=None, state=None, control=None)

    for step in range(20):
        cb1.on_step_begin(args=None, state=_State(step), control=None)
        depth1 = model.config.n_recurrent_loops
        cb1.on_step_end(args=None, state=None, control=None)
        cb2.on_step_begin(args=None, state=_State(step), control=None)
        depth2 = model.config.n_recurrent_loops
        cb2.on_step_end(args=None, state=None, control=None)
        assert depth1 == depth2, f"step {step}: {depth1} != {depth2}"

    # Different steps can draw different depths (the sampler is not constant).
    depths = set()
    for step in range(50):
        cb1.on_step_begin(args=None, state=_State(step), control=None)
        depths.add(model.config.n_recurrent_loops)
        cb1.on_step_end(args=None, state=None, control=None)
    assert len(depths) >= 2


# --- adapter_dropout through apply_loop_settings ----------------------------


def test_adapter_dropout_accepted_on_dory(dory_model):
    """Dory in per_loop mode accepts a Loop Dropout rate (applied by the SFT
    trainer, not written to the config); a bad rate or last_loop is refused."""
    apply_loop_settings(dory_model.config, {"adapter_dropout": 0.3})
    apply_loop_settings(dory_model.config, {"adapter_dropout": 0.0})
    for bad in (1.0, -0.1, True, "0.1"):
        with pytest.raises(ValueError, match="adapter_dropout must be in"):
            apply_loop_settings(dory_model.config, {"adapter_dropout": bad})
    try:
        with pytest.raises(ValueError, match="per_loop"):
            apply_loop_settings(
                dory_model.config, {"adapter_dropout": 0.3, "kv_cache_mode": "last_loop"}
            )
    finally:
        apply_loop_settings(dory_model.config, {"kv_cache_mode": "per_loop"})


# --- require_no_sampling ----------------------------------------------------


def test_require_no_sampling_raises_with_sampling():
    """require_no_sampling raises when model.loop.sampling is set, and passes
    when it is not."""
    from types import SimpleNamespace

    # Object form: a config.model with a loop dict that has sampling.
    model_with = SimpleNamespace(loop={"sampling": {"values": [1, 2], "probs": [0.5, 0.5]}})
    with pytest.raises(ValueError, match="only supported by the TRL text SFT trainer"):
        require_no_sampling(model_with, "vlm_sft")

    # Object form: no sampling -> no raise.
    model_without = SimpleNamespace(loop={"num_passes": 2})
    require_no_sampling(model_without, "vlm_sft")

    # Object form: no loop at all -> no raise.
    require_no_sampling(SimpleNamespace(), "vlm_sft")

    # Dict form: the loop dict itself.
    with pytest.raises(ValueError, match="only supported by the TRL text SFT trainer"):
        require_no_sampling({"sampling": {"values": [1], "probs": [1.0]}}, "Unsloth SFT")

    # Dict form: a model block with a loop that has no sampling -> no raise.
    require_no_sampling({"loop": {"num_passes": 2}}, "TRL DPO")
