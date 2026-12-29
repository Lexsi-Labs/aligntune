"""RAFT trainers settle load_best_model_at_end against the evaluation data and schedule.

transformers refuses load_best_model_at_end unless evaluation and saving run on one schedule, and RAFT's
defaults (evaluation off, save every N steps) broke that after the model had loaded. No model, no GPU, no
Unsloth: the model/trainer classes are replaced by recorders and the real TrainingArguments/SFTConfig is built.
"""
import warnings

import pytest

trl_raft = pytest.importorskip("aligntune.backends.trl.raft.raft_trainer")
unsloth_raft = pytest.importorskip("aligntune.backends.unsloth.raft.raft_trainer")


def val(x):
    return getattr(x, "value", x)  # IntervalStrategy member or plain string


class Recorder:
    def __init__(self, **kw):
        self.kw = kw


@pytest.fixture(params=["trl", "unsloth"])
def factory(request, monkeypatch):
    """Returns f(config, eval_dataset, **kwargs) -> the TrainingArguments the trainer would get."""
    if request.param == "trl":
        monkeypatch.setattr(trl_raft, "RaftTrainer", Recorder)

        def build(config, eval_dataset, **kwargs):
            return trl_raft.raft_trainer_from_config(
                config, model=object(), tokenizer=object(), train_dataset=[1],
                eval_dataset=eval_dataset, **kwargs).kw["args"]
    else:
        monkeypatch.setattr(unsloth_raft, "UnslothRaftTrainer", Recorder)

        def build(config, eval_dataset, **kwargs):
            return unsloth_raft.unsloth_raft_trainer_from_config(
                config, model=object(), tokenizer=object(), train_dataset=[1],
                eval_dataset=eval_dataset, **kwargs).kw["args"]
    return build


@pytest.fixture
def base(tmp_path):
    return dict(output_dir=str(tmp_path), save_steps=10)


KW = dict(load_best_model_at_end=True, eval_steps=10, report_to="none", use_cpu=True, bf16=False)


def test_no_eval_data_turns_load_best_off(factory, base):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        args = factory(dict(base), None, **KW)
    assert args.load_best_model_at_end is False
    assert val(args.eval_strategy) == "no"
    assert any("load_best_model_at_end" in str(x.message) for x in w)


def test_eval_on_keeps_load_best_and_ranks_by_eval_loss(factory, base):
    args = factory(dict(base, eval_strategy="steps"), [1], **KW)
    assert args.load_best_model_at_end is True
    assert val(args.eval_strategy) == "steps"
    assert val(args.save_strategy) == "steps"
    assert args.metric_for_best_model == "eval_loss"


def test_saving_follows_the_eval_schedule(factory, base):
    # the default save_strategy is "steps"; it must move to follow eval_strategy
    args = factory(dict(base, eval_strategy="epoch"), [1], **KW)
    assert val(args.save_strategy) == "epoch"
    assert args.load_best_model_at_end is True


def test_load_best_not_asked_leaves_the_defaults(factory, base):
    args = factory(dict(base), None, report_to="none", use_cpu=True, bf16=False)
    assert args.load_best_model_at_end is False
    assert val(args.eval_strategy) == "no"
    assert val(args.save_strategy) == "steps"


def test_unsloth_reads_load_best_and_eval_steps_from_the_config_dict(monkeypatch, base):
    # the config dict carries these; reading them only from **kwargs dropped them without a warning
    monkeypatch.setattr(unsloth_raft, "UnslothRaftTrainer", Recorder)
    cfg = dict(base, eval_strategy="steps", load_best_model_at_end=True, eval_steps=5)
    args = unsloth_raft.unsloth_raft_trainer_from_config(
        cfg, model=object(), tokenizer=object(), train_dataset=[1], eval_dataset=[1],
        report_to="none", use_cpu=True, bf16=False).kw["args"]
    assert args.load_best_model_at_end is True
    assert args.eval_steps == 5
    assert args.metric_for_best_model == "eval_loss"


def test_trl_reads_load_best_from_the_config_dict(monkeypatch, base):
    monkeypatch.setattr(trl_raft, "RaftTrainer", Recorder)
    cfg = dict(base, eval_strategy="steps", load_best_model_at_end=True)
    args = trl_raft.raft_trainer_from_config(
        cfg, model=object(), tokenizer=object(), train_dataset=[1], eval_dataset=[1],
        eval_steps=10, report_to="none", use_cpu=True, bf16=False).kw["args"]
    assert args.load_best_model_at_end is True
    assert args.metric_for_best_model == "eval_loss"
    kw_wins = trl_raft.raft_trainer_from_config(
        cfg, model=object(), tokenizer=object(), train_dataset=[1], eval_dataset=[1],
        load_best_model_at_end=False, report_to="none", use_cpu=True, bf16=False).kw["args"]
    assert kw_wins.load_best_model_at_end is False


def test_align_best_model_strategies():
    from aligntune.core.best_model_args import align_best_model_strategies as align

    with pytest.warns(UserWarning, match="turned off"):
        assert align(True, "no", "steps", True)[0] is False
    with pytest.warns(UserWarning, match="turned off"):
        assert align(True, "steps", "steps", False)[0] is False
    with pytest.warns(UserWarning, match="follows"):
        assert align(True, "epoch", "steps", True) == (True, "epoch", "epoch")
    assert align(True, "steps", "steps", True) == (True, "steps", "steps")
    assert align(False, "no", "steps", False) == (False, "no", "steps")
