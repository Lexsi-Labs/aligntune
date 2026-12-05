"""Tests for the DPO reference guard (core/peft/reference_guard.py).

CPU-only, tiny models: checks that ``trainable_outside_adapter`` reports
exactly the trainable parameters the adapter toggle does not cover, and that
``loop_settings_match`` compares the loop settings of a looped policy and
reference (and ignores non-looped models).
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from aligntune.core.peft.reference_guard import (
    loop_settings_match,
    trainable_outside_adapter,
)

from transformers import LlamaConfig, LlamaForCausalLM

try:  # Dory ships with transformers >= 5.24.0
    from transformers import DoryConfig, DoryForCausalLM
except ImportError:  # pragma: no cover
    DoryConfig = None
    DoryForCausalLM = None

pytest.importorskip("peft", reason="peft is required for the adapter tests")
from peft import LoraConfig, get_peft_model  # noqa: E402

LLAMA_KWARGS = dict(
    vocab_size=32,
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=1,
    num_attention_heads=2,
    num_key_value_heads=2,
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


def _init_small_weights(model):
    """Normal-initialise every >=2-dim parameter so outputs are not degenerate."""
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.dim() >= 2:
                parameter.normal_(0, 0.02)
    return model


def _lora_llama(**peft_kwargs):
    """A tiny Llama wrapped with LoRA on q_proj/v_proj."""
    model = LlamaForCausalLM(LlamaConfig(**LLAMA_KWARGS))
    _init_small_weights(model)
    return get_peft_model(model, LoraConfig(r=2, target_modules=["q_proj", "v_proj"], **peft_kwargs))


class TestTrainableOutsideAdapter:
    def test_pure_lora_returns_empty(self):
        peft_model = _lora_llama()
        assert trainable_outside_adapter(peft_model) == []

    def test_modules_to_save_returns_empty(self):
        peft_model = _lora_llama(modules_to_save=["lm_head"])
        assert trainable_outside_adapter(peft_model) == []

    def test_trainable_mlp_is_reported(self):
        peft_model = _lora_llama()
        mlp = None
        for name, module in peft_model.named_modules():
            if name.endswith("layers.0.mlp"):
                mlp = module
                break
        assert mlp is not None
        for parameter in mlp.parameters():
            parameter.requires_grad_(True)
        outside = trainable_outside_adapter(peft_model)
        assert outside
        assert any("mlp" in name for name in outside)

    def test_plain_model_reports_many(self):
        model = LlamaForCausalLM(LlamaConfig(**LLAMA_KWARGS))
        _init_small_weights(model)
        outside = trainable_outside_adapter(model)
        assert len(outside) > 10
        assert all("lora_" not in name for name in outside)


class TestLoopSettingsMatch:
    @pytest.mark.skipif(DoryConfig is None, reason="transformers lacks Dory")
    def test_dory_different_passes_raises(self):
        policy = DoryForCausalLM(DoryConfig(**DORY_KWARGS))
        other = dict(DORY_KWARGS, n_recurrent_loops=3)
        reference = DoryForCausalLM(DoryConfig(**other))
        with pytest.raises(ValueError, match="num_passes"):
            loop_settings_match(policy, reference)

    @pytest.mark.skipif(DoryConfig is None, reason="transformers lacks Dory")
    def test_dory_equal_returns_none(self):
        policy = DoryForCausalLM(DoryConfig(**DORY_KWARGS))
        reference = DoryForCausalLM(DoryConfig(**DORY_KWARGS))
        assert loop_settings_match(policy, reference) is None

    def test_non_looped_llama_returns_none(self):
        policy = LlamaForCausalLM(LlamaConfig(**LLAMA_KWARGS))
        reference = LlamaForCausalLM(LlamaConfig(**LLAMA_KWARGS))
        assert loop_settings_match(policy, reference) is None

    def test_non_looped_policy_skips_reference_check(self):
        # Both models are non-looped, so there is nothing to compare.
        policy = SimpleNamespace(config=LlamaConfig(**LLAMA_KWARGS))
        reference = SimpleNamespace(config=LlamaConfig(**LLAMA_KWARGS))
        assert loop_settings_match(policy, reference) is None


# --- Adapter variants --------------------------------------------------------


try:
    from peft import LoKrConfig, VeraConfig
except ImportError:  # an older peft without these tuners
    LoKrConfig = VeraConfig = None


def _variant_config(variant):
    """The PEFT config for one adapter variant, on the tiny Llama's q_proj."""
    if variant == "lora":
        return LoraConfig(r=2, target_modules=["q_proj"])
    if variant == "dora":
        return LoraConfig(r=2, target_modules=["q_proj"], use_dora=True)
    if variant == "vera":
        return VeraConfig(r=2, target_modules=["q_proj"])
    return LoKrConfig(r=2, target_modules=["q_proj"])


@pytest.mark.parametrize("variant", ["lora", "dora", "vera", "lokr"])
def test_adapter_variant_reports_nothing_outside(variant):
    """Every tuner variant's weights count as adapter-owned."""
    missing = {"vera": VeraConfig, "lokr": LoKrConfig}.get(variant, LoraConfig)
    if missing is None:
        pytest.skip(f"the installed peft has no {variant}")
    model = LlamaForCausalLM(LlamaConfig(**LLAMA_KWARGS))
    _init_small_weights(model)
    peft_model = get_peft_model(model, _variant_config(variant))
    assert trainable_outside_adapter(peft_model) == []


# --- End to end: the frozen reference does not move during DPO training ------


def _character_tokenizer():
    """The word-level character tokenizer the composition tests use."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {t: i for i, t in enumerate(
        ["<PAD>", "<BOS>", "<EOS>", "<UNK>"] + [chr(c) for c in range(32, 127)])}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<UNK>"))
    backend.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<BOS>", eos_token="<EOS>",
        pad_token="<PAD>", unk_token="<UNK>",
    )
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
        "{% if add_generation_prompt %}assistant:{% endif %}"
    )
    return tokenizer


def _dpo_trainer(tmp_path, monkeypatch, guard=True, **kwargs):
    """A TRL DPO trainer on a tiny Dory with LoRA plus one trainable non-adapter parameter.

    The parameter is made trainable through the same path the guard inspects
    (the policy ``build_model`` returns). ``guard=False`` makes the guard
    report nothing, so trl falls back to its adapter-toggle reference.
    Returns ``(trainer, run)``: ``run`` records the trainable parameter's
    name, every guard result and every ``build_model`` call.
    """
    pytest.importorskip("trl")

    model_dir = tmp_path / "dory"
    model_dir.mkdir()
    DoryForCausalLM(DoryConfig(**DORY_KWARGS)).save_pretrained(str(model_dir))
    _character_tokenizer().save_pretrained(str(model_dir))
    rows = [
        {"prompt": f"What is {i} plus {i}?", "chosen": f"It is {2 * i}.", "rejected": "No idea."}
        for i in range(8)
    ]
    data_path = tmp_path / "dpo.jsonl"
    data_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    import aligntune.backends.trl.rl.dpo.dpo as dpo_module
    from aligntune.core.backend_factory import create_rl_trainer

    run = SimpleNamespace(model_dir=model_dir, rows=rows, trainable=[], guard_calls=[], builds=[])
    real_build_model = dpo_module.build_model
    real_guard = dpo_module.trainable_outside_adapter

    def build_model_with_one_trainable_param(config, **build_kwargs):
        """The normal build, plus one trainable non-adapter 1-D parameter."""
        model, tokenizer = real_build_model(config, **build_kwargs)
        run.builds.append("reference" if build_kwargs.get("is_reference") else "policy")
        if not build_kwargs.get("is_reference"):
            for name, parameter in model.named_parameters():
                if parameter.dim() == 1 and "lora_" not in name:
                    parameter.requires_grad_(True)
                    run.trainable.append(name)
                    break
        return model, tokenizer

    def spy_guard(model):
        """Call the real guard (or report nothing) and record the result."""
        outside = real_guard(model) if guard else []
        run.guard_calls.append(outside)
        return outside

    monkeypatch.setattr(dpo_module, "build_model", build_model_with_one_trainable_param)
    monkeypatch.setattr(dpo_module, "trainable_outside_adapter", spy_guard)

    trainer = create_rl_trainer(
        model_name=str(model_dir),
        dataset_name=str(data_path),
        split="train",
        algorithm="dpo",
        backend="trl",
        output_dir=str(tmp_path / "out"),
        max_steps=3,
        batch_size=2,
        learning_rate=0.05,
        max_seq_length=128,
        device_map="cpu",
        use_peft=True,
        lora_r=4,
        lora_alpha=8,
        lora_target_modules=["q_proj", "v_proj"],
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        seed=42,
        **kwargs,
    )
    return trainer, run


def _trainable_param(trainer, run):
    """The policy's trainable non-adapter parameter, by the name recorded at build time."""
    return dict(trainer.model.named_parameters())[run.trainable[0]]


@pytest.mark.skipif(DoryForCausalLM is None, reason="transformers lacks Dory")
def test_dpo_training_leaves_the_frozen_reference_untouched(tmp_path, monkeypatch):
    """Three real DPO steps: the reference trl trains against is the frozen copy, unchanged.

    The reference is read from ``trainer.trainer.ref_model`` after ``train()``
    and compared with the weights on disk; ``setup_model`` must not reload
    the models when ``train()`` calls it again.
    """
    trainer, run = _dpo_trainer(tmp_path, monkeypatch)
    trainer.setup_model()

    # The guard saw the trainable parameter and built a frozen reference.
    assert run.trainable, "no non-adapter parameter was made trainable"
    suffix = run.trainable[0].split("base_model.model.")[-1]
    assert run.guard_calls and any(name.endswith(suffix) for name in run.guard_calls[0])
    assert trainer.reference_model is not None
    policy, reference = trainer.model, trainer.reference_model
    trainable_before = _trainable_param(trainer, run).detach().cpu().clone()

    trainer.train()

    # setup_model is idempotent: train() kept the models built above.
    assert run.builds == ["policy", "reference"], run.builds
    assert trainer.model is policy and trainer.reference_model is reference
    used_reference = trainer.trainer.accelerator.unwrap_model(trainer.trainer.ref_model)
    assert used_reference is reference

    on_disk = dict(DoryForCausalLM.from_pretrained(str(run.model_dir)).named_parameters())
    for name, parameter in used_reference.named_parameters():
        assert torch.equal(on_disk[name].to(parameter.dtype), parameter.detach().cpu()), name
    # Positive control: training moved the non-adapter parameter the guard flagged.
    assert not torch.equal(trainable_before, _trainable_param(trainer, run).detach().cpu())


@pytest.mark.skipif(DoryForCausalLM is None, reason="transformers lacks Dory")
def test_dpo_without_the_guard_the_adapter_toggle_reference_moves(tmp_path, monkeypatch):
    """No-guard control: with the adapter toggle as reference, training moves the reference.

    The adapter-off model is the reference trl uses here; its trainable
    non-adapter parameter changes during training, which is what the guard
    prevents.
    """
    trainer, run = _dpo_trainer(tmp_path, monkeypatch, guard=False)
    trainer.setup_model()
    assert trainer.reference_model is None
    before = _trainable_param(trainer, run).detach().cpu().clone()

    trainer.train()

    assert trainer.trainer.ref_model is None  # trl used the adapter toggle
    after = _trainable_param(trainer, run).detach().cpu()
    assert not torch.equal(before, after), "the adapter-off reference did not move"


@pytest.mark.skipif(DoryForCausalLM is None, reason="transformers lacks Dory")
def test_dpo_precompute_refuses_new_eval_dataset(tmp_path, monkeypatch):
    """Precomputed reference + trainable non-adapter params: evaluate(eval_dataset=X) is refused.

    trl would compute X's reference log-probs through the adapter toggle on
    the moved parameters. The init-time evaluation (no dataset passed) still runs.
    """
    from datasets import Dataset

    trainer, run = _dpo_trainer(tmp_path, monkeypatch, precompute_ref_log_probs=True)
    trainer.setup_model()
    assert trainer.reference_model is None
    trainer.setup_data()
    trainer.setup_trainer()

    with pytest.raises(ValueError, match="precomputed"):
        trainer.trainer.evaluate(eval_dataset=Dataset.from_list(run.rows))
