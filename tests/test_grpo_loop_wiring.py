"""CPU tests for the GRPO loop wiring.

- the reference TRL's ``GRPOTrainer`` loads itself gets the policy's
  loop settings (full fine-tune).
- the rollout-vs-trainer log-prob gap is appended to the GRPO metrics.
- ``warn_on_loop_mismatch`` fires when a saved adapter is loaded for
  further training or eval.
- every ``checkpoint-N`` folder carries the loop card.
"""

import json
import logging
import os
import types
from collections import defaultdict

import pytest
import torch

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from aligntune.core.peft.loop_settings import (
    LOOP_CARD_NAME,
    apply_loop_settings,
    write_loop_card,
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


def _initialise(model):
    """Random normal weights for every parameter with dim() >= 2."""
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.dim() >= 2:
                parameter.normal_(0, 0.02)
    return model


@pytest.fixture
def dory_model():  # per test: tests change its loop settings
    dory = pytest.importorskip("transformers")
    DoryConfig = getattr(dory, "DoryConfig", None)
    DoryForCausalLM = getattr(dory, "DoryForCausalLM", None)
    if DoryConfig is None or DoryForCausalLM is None:
        pytest.skip("transformers has no Dory classes")
    return _initialise(DoryForCausalLM(DoryConfig(**DORY_KWARGS)))


# --- the loop-settings reference reaches GRPOTrainer -----------------


def _word_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.WordLevel({"<unk>": 2, "<pad>": 0, "</s>": 1, "prompt": 3}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", pad_token="<pad>", eos_token="</s>")


def test_grpo_reference_gets_the_policy_loop_settings(dory_model, tmp_path):
    """trl's GRPOTrainer loads its own reference from the checkpoint; the policy's loop settings reach it."""
    trl = pytest.importorskip("trl")
    datasets = pytest.importorskip("datasets")
    from transformers import AutoModelForCausalLM

    from aligntune.core.peft.loop_settings import apply_loop_settings_to_reference

    dory_model.save_pretrained(tmp_path / "dory")
    policy = AutoModelForCausalLM.from_pretrained(tmp_path / "dory")
    apply_loop_settings(policy.config, {"num_passes": 3})
    trainer = trl.GRPOTrainer(
        model=policy,
        args=trl.GRPOConfig(
            output_dir=str(tmp_path / "out"), beta=0.04, per_device_train_batch_size=2, num_generations=2,
            max_completion_length=4, bf16=False, use_cpu=True, report_to=[],
        ),
        train_dataset=datasets.Dataset.from_dict({"prompt": ["prompt"] * 2}),
        processing_class=_word_tokenizer(),
        reward_funcs=[lambda completions, **kwargs: [0.0] * len(completions)],
    )
    reference = trainer.accelerator.unwrap_model(trainer.ref_model)
    assert reference.config.n_recurrent_loops == 2  # trl loaded the checkpoint's setting

    apply_loop_settings_to_reference(trainer, {"num_passes": 3})
    assert reference.config.n_recurrent_loops == 3
    apply_loop_settings_to_reference(trainer, None)  # no settings: unchanged
    assert reference.config.n_recurrent_loops == 3


# --- the rollout-vs-trainer gap lands in the GRPO metrics ------------


def test_logprob_gap_wiring_logs_metric():
    """The wiring appends the gap to _metrics through the real compute_loss path."""
    transformers = pytest.importorskip("transformers")
    from aligntune.core.rl.logprob_gap import DRIFT_METRIC_NAME, GAP_METRIC_NAME, wire_logprob_gap_logging

    name = "sshleifer/tiny-gpt2"
    model = transformers.AutoModelForCausalLM.from_pretrained(name)
    tokenizer = transformers.AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ids = tokenizer("hello world", return_tensors="pt").input_ids
    with torch.no_grad():
        logits = model(ids).logits
        token_logps = (
            torch.log_softmax(logits[:, :-1], dim=-1)
            .gather(-1, ids[:, 1:, None])
            .squeeze(-1)
        )

    class StubGRPOTrainer:
        def __init__(self):
            self.model = types.SimpleNamespace(training=True)
            self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}

        def _get_per_token_logps_and_entropies(self, *args, **kwargs):
            return token_logps, None, None

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            per_token, _, _ = self._get_per_token_logps_and_entropies()
            return per_token.sum()

    trainer = StubGRPOTrainer()
    wire_logprob_gap_logging(trainer)
    trainer.compute_loss(trainer.model, {"old_per_token_logps": token_logps})
    # old_per_token_logps come from the trainer's own forward: logged as drift,
    # never as the rollout gap
    assert trainer._metrics["train"][DRIFT_METRIC_NAME] == pytest.approx([0.0], abs=1e-6)
    assert GAP_METRIC_NAME not in trainer._metrics["train"]


def test_logprob_gap_probe_runs_when_trl_passes_old_logps(monkeypatch):
    """num_iterations > 1: the cached-generation probe still measures the rollout gap."""
    from aligntune.core.rl import logprob_gap
    from aligntune.core.rl.logprob_gap import DRIFT_METRIC_NAME, GAP_METRIC_NAME, wire_logprob_gap_logging

    token_logps = torch.zeros(1, 3)
    monkeypatch.setattr(logprob_gap, "_probe_gap", lambda trainer, model, inputs, logps: 0.25)

    class StubGRPOTrainer:
        def __init__(self):
            self.model = types.SimpleNamespace(training=True)
            self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}

        def _get_per_token_logps_and_entropies(self, *args, **kwargs):
            return token_logps, None, None

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            return self._get_per_token_logps_and_entropies()[0].sum()

    trainer = StubGRPOTrainer()
    wire_logprob_gap_logging(trainer, probe_every=1)
    trainer.compute_loss(trainer.model, {"old_per_token_logps": token_logps + 0.5})
    assert trainer._metrics["train"][GAP_METRIC_NAME] == [0.25]
    assert trainer._metrics["train"][DRIFT_METRIC_NAME] == pytest.approx([0.5])


def test_logprob_gap_says_once_when_it_cannot_be_computed(caplog):
    """Without old_per_token_logps and without prompt/completion ids to probe,
    the gap is not fabricated, and one INFO message per trainer says how it is
    measured instead."""
    from aligntune.core.rl.logprob_gap import GAP_METRIC_NAME, wire_logprob_gap_logging

    token_logps = torch.zeros(1, 3)

    class StubGRPOTrainer:
        def __init__(self):
            self.model = types.SimpleNamespace(training=True)
            self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}

        def _get_per_token_logps_and_entropies(self, *args, **kwargs):
            return token_logps, None, None

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            per_token, _, _ = self._get_per_token_logps_and_entropies()
            return per_token.sum()

    caplog.set_level(logging.INFO, logger="aligntune.core.rl.logprob_gap")
    trainers = [StubGRPOTrainer(), StubGRPOTrainer()]
    for trainer in trainers:
        wire_logprob_gap_logging(trainer)
        for _ in range(3):
            trainer.compute_loss(trainer.model, {"completion_mask": torch.ones(1, 3)})
        assert GAP_METRIC_NAME not in trainer._metrics["train"]
        assert GAP_METRIC_NAME not in trainer._metrics["eval"]

    messages = [r.getMessage() for r in caplog.records if GAP_METRIC_NAME in r.getMessage()]
    assert len(messages) == 2  # once per trainer
    assert all(r.levelno == logging.INFO for r in caplog.records if GAP_METRIC_NAME in r.getMessage())
    assert "cached decoding" in messages[0] and "probe_every" in messages[0]


def test_grpo_steps_log_near_zero_gap(tmp_path):
    """A few real GRPO steps on a tiny model log a gap near zero."""
    trl = pytest.importorskip("trl")
    datasets = pytest.importorskip("datasets")
    transformers = pytest.importorskip("transformers")
    from aligntune.core.rl.logprob_gap import GAP_METRIC_NAME, wire_logprob_gap_logging

    try:  # trl >= 1.15's fused head needs Triton and CUDA; AlignTune's fallback, when present
        from aligntune.backends.trl.fused_head import install

        install()
    except ImportError:
        pass
    name = "sshleifer/tiny-gpt2"
    tokenizer = transformers.AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained(name)

    train_dataset = datasets.Dataset.from_dict(
        {"prompt": [f"prompt {i}" for i in range(4)]}
    )
    trainer = trl.GRPOTrainer(
        model=model,
        args=trl.GRPOConfig(
            output_dir=str(tmp_path),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,
            steps_per_generation=2,
            num_generations=2,
            num_iterations=2,
            max_completion_length=8,
            max_steps=2,
            logging_steps=1,
            bf16=False,
            use_cpu=True,
            report_to=[],
        ),
        train_dataset=train_dataset,
        processing_class=tokenizer,
        reward_funcs=[lambda completions, **kwargs: [0.0] * len(completions)],
    )
    wire_logprob_gap_logging(trainer)
    trainer.train()

    # trl averages _metrics into each log entry and then clears them
    gaps = [entry[GAP_METRIC_NAME] for entry in trainer.state.log_history if GAP_METRIC_NAME in entry]
    assert gaps, "the gap metric was not logged during training"
    assert max(abs(g) for g in gaps) < 0.05


def test_grpo_default_settings_measure_the_gap(tmp_path):
    """trl's default GRPO settings pass no rollout log-probs; the cached-decoding
    probe measures the gap anyway, and it is near zero on a plain model."""
    trl = pytest.importorskip("trl")
    datasets = pytest.importorskip("datasets")
    transformers = pytest.importorskip("transformers")
    from aligntune.core.rl.logprob_gap import GAP_METRIC_NAME, wire_logprob_gap_logging

    try:
        from aligntune.backends.trl.fused_head import install

        install()
    except ImportError:
        pass
    name = "sshleifer/tiny-gpt2"
    tokenizer = transformers.AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    trainer = trl.GRPOTrainer(
        model=transformers.AutoModelForCausalLM.from_pretrained(name),
        args=trl.GRPOConfig(
            output_dir=str(tmp_path), per_device_train_batch_size=2, num_generations=2,
            max_completion_length=8, max_steps=2, logging_steps=1, bf16=False, use_cpu=True, report_to=[],
        ),
        train_dataset=datasets.Dataset.from_dict({"prompt": [f"prompt {i}" for i in range(4)]}),
        processing_class=tokenizer,
        reward_funcs=[lambda completions, **kwargs: [0.0] * len(completions)],
    )
    wire_logprob_gap_logging(trainer, probe_every=1)
    trainer.train()

    gaps = [entry[GAP_METRIC_NAME] for entry in trainer.state.log_history if GAP_METRIC_NAME in entry]
    assert gaps, "the probe logged no gap under default settings"
    assert max(abs(g) for g in gaps) < 0.05


def test_cached_decoding_probe_sees_the_last_loop_mismatch(dory_model):
    """The probe follows generate(): on a looped model, per_loop caching matches
    the full forward and last_loop caching does not."""
    from aligntune.core.rl.logprob_gap import cached_decoding_logps

    ids = torch.tensor([3, 7, 11, 19, 23, 29, 31, 37])
    prompt, completion = ids[:3], ids[3:]

    def gap(mode):
        dory_model.config.recurrent_kv_cache_mode = mode
        dory_model.double().eval()
        with torch.no_grad():
            full = torch.log_softmax(dory_model(input_ids=ids[None], use_cache=False).logits[0].double(), -1)
        full = full[2:-1].gather(-1, completion[:, None]).squeeze(-1)
        return float((cached_decoding_logps(dory_model, prompt, completion).double() - full).abs().max())

    per_loop, last_loop = gap("per_loop"), gap("last_loop")
    assert per_loop < 1e-6
    assert last_loop > 1e-6


# --- the mismatch warning fires at adapter load sites ----------------


def test_warn_on_loop_mismatch_warns_and_stays_quiet(dory_model, tmp_path, caplog):
    from aligntune.core.peft.loop_settings import warn_on_loop_mismatch

    apply_loop_settings(dory_model.config, {"num_passes": 3})
    write_loop_card(tmp_path, dory_model.config)
    apply_loop_settings(dory_model.config, {"num_passes": 2})

    with caplog.at_level(logging.WARNING):
        warn_on_loop_mismatch(tmp_path, dory_model.config)
    assert any("Loop settings differ" in r.message for r in caplog.records)

    caplog.clear()
    apply_loop_settings(dory_model.config, {"num_passes": 3})
    with caplog.at_level(logging.WARNING):
        warn_on_loop_mismatch(tmp_path, dory_model.config)
    assert not caplog.records


# --- the loop card is written at every checkpoint save ---------------


def test_save_checkpoint_writes_loop_card(dory_model, tmp_path):
    from aligntune.core.trainer_base import UnifiedTrainerBase

    class _Trainer(UnifiedTrainerBase):
        pass

    _Trainer.__abstractmethods__ = frozenset()  # only save_checkpoint is under test
    trainer = object.__new__(_Trainer)
    trainer.backend = types.SimpleNamespace(is_rank_0=lambda: True)
    trainer.config = types.SimpleNamespace(logging=types.SimpleNamespace(output_dir=str(tmp_path)))
    trainer.model = dory_model
    trainer.tokenizer = None
    trainer.state = types.SimpleNamespace(step=4, epoch=0, best_metric=None, get_elapsed_time=lambda: 0.0)
    trainer.callback_handler = None
    trainer.write_provenance = lambda path: None
    trainer.save_checkpoint()

    card = json.loads(
        (tmp_path / "checkpoint-4" / LOOP_CARD_NAME).read_text(encoding="utf-8")
    )
    assert card["num_passes"] == 2


def test_hf_checkpoint_callback_writes_loop_card(dory_model, tmp_path):
    from aligntune.core.callbacks.hf_adapter import HuggingFaceCallbackAdapter

    checkpoint = tmp_path / "checkpoint-7"
    checkpoint.mkdir(parents=True)
    adapter = HuggingFaceCallbackAdapter(
        types.SimpleNamespace(), None, types.SimpleNamespace(model=types.SimpleNamespace())
    )
    args = types.SimpleNamespace(output_dir=str(tmp_path))
    state = types.SimpleNamespace(global_step=7)
    adapter.on_save(args, state, None, model=dory_model)

    card = json.loads((checkpoint / LOOP_CARD_NAME).read_text(encoding="utf-8"))
    assert card["num_passes"] == 2


def test_loop_card_callback_writes_loop_card(dory_model, tmp_path):
    from aligntune.core.callbacks.hf_adapter import LoopCardCallback

    checkpoint = tmp_path / "checkpoint-3"
    checkpoint.mkdir(parents=True)
    args = types.SimpleNamespace(output_dir=str(tmp_path))
    LoopCardCallback().on_save(args, types.SimpleNamespace(global_step=3), None, model=dory_model)

    card = json.loads((checkpoint / LOOP_CARD_NAME).read_text(encoding="utf-8"))
    assert card["num_passes"] == 2


@pytest.mark.parametrize(
    "module, name",
    [
        ("aligntune.backends.trl.rl.orpo.orpo", "TRLORPOTrainer"),
    ],
)
def test_trainers_without_the_adapter_get_the_loop_card_callback(module, name):
    """ORPO never calls get_hf_callbacks(); its setup_trainer attaches LoopCardCallback."""
    import importlib

    from aligntune.core.callbacks.hf_adapter import LoopCardCallback
    cls = getattr(importlib.import_module(module), name)
    assert getattr(cls.setup_trainer, "_loop_card_wired", False)

    # The same wrapper on a stand-in whose setup_trainer only builds a fake HF trainer,
    # chained through super() the way subclasses do: one callback, not two.
    class FakeHFTrainer:
        def __init__(self):
            self.callback_handler = types.SimpleNamespace(callbacks=[])

        def add_callback(self, callback):
            self.callback_handler.callbacks.append(callback)

    def build(self):
        self.trainer = FakeHFTrainer()

    base = type(name, (cls,), {"setup_trainer": build})
    child = type(name, (base,), {"setup_trainer": lambda self: base.setup_trainer(self)})
    trainer = object.__new__(child)
    trainer.setup_trainer()
    assert [type(c) for c in trainer.trainer.callback_handler.callbacks] == [LoopCardCallback]


def test_trainers_with_the_adapter_get_no_second_loop_card_callback():
    from aligntune.backends.trl.rl.dpo.dpo import TRLDPOTrainer
    from aligntune.core.callbacks.hf_adapter import HuggingFaceCallbackAdapter

    def build(self):
        self.trainer = types.SimpleNamespace(
            callback_handler=types.SimpleNamespace(callbacks=[object.__new__(HuggingFaceCallbackAdapter)]),
            add_callback=lambda callback: pytest.fail("the adapter already writes the card"),
        )

    trainer = object.__new__(type("TRLDPOTrainer", (TRLDPOTrainer,), {"setup_trainer": build}))
    trainer.setup_trainer()
