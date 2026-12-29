"""load_best_model_at_end without a metric no longer fails after launch.

Pratinav Seth, Lexsi Labs (AI Safety).
"""
import warnings

import pytest

from aligntune.core.best_model_args import settle_best_model_args


class _Cfg:
    def __init__(self, **kw):
        self.load_best_model_at_end = True
        self.metric_for_best_model = None
        self.eval_strategy = "no"
        self.early_stopping_patience = None
        self.__dict__.update(kw)


def test_no_evaluation_turns_the_option_off_with_a_warning():
    cfg = _Cfg()
    with pytest.warns(UserWarning, match="eval_strategy='no'"):
        settle_best_model_args(cfg)
    assert cfg.load_best_model_at_end is False and cfg.metric_for_best_model is None


def test_evaluation_on_defaults_the_metric_to_eval_loss():
    cfg = _Cfg(eval_strategy="steps")
    settle_best_model_args(cfg)
    assert cfg.load_best_model_at_end is True and cfg.metric_for_best_model == "eval_loss"


def test_a_set_metric_and_early_stopping_are_left_alone():
    for cfg in (_Cfg(metric_for_best_model="eval_reward"), _Cfg(early_stopping_patience=3)):
        before = dict(cfg.__dict__)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            settle_best_model_args(cfg)
        assert cfg.__dict__ == before


def test_option_off_is_untouched():
    cfg = _Cfg(load_best_model_at_end=False)
    settle_best_model_args(cfg)
    assert cfg.metric_for_best_model is None


def test_rl_training_config_applies_it():
    from aligntune.core.rl.config import TrainingConfig

    with pytest.warns(UserWarning):
        off = TrainingConfig(max_steps=5, load_best_model_at_end=True)
    assert off.load_best_model_at_end is False
    on = TrainingConfig(max_steps=5, load_best_model_at_end=True, eval_strategy="steps")
    assert on.load_best_model_at_end is True and on.metric_for_best_model == "eval_loss"
