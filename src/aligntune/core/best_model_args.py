"""Settle ``load_best_model_at_end`` against the metric, the evaluation and the save schedule.

load_best_model_at_end needs a metric to rank checkpoints by and evaluations to measure it on.

transformers refuses ``load_best_model_at_end=True`` without ``metric_for_best_model``. A script or
form that sets the flag and leaves the metric empty used to fail after the GPU server was up.
``settle_best_model_args`` makes the pair consistent when the config is built:

- no evaluation (``eval_strategy: no``): there is nothing to rank by, so ``load_best_model_at_end``
  is turned off, with a warning;
- evaluation on: the metric defaults to ``eval_loss``.

A set ``metric_for_best_model`` is never touched, and neither is a config with
``early_stopping_patience`` (early stopping settles its own metric).

Pratinav Seth, Lexsi Labs (AI Safety).

``align_best_model_strategies`` does the same for the eval and save schedule: transformers refuses the option
unless evaluation and saving run on the same schedule.
"""
import warnings
from typing import Any


def settle_best_model_args(cfg: Any) -> None:
    if not getattr(cfg, "load_best_model_at_end", False) or getattr(cfg, "metric_for_best_model", None):
        return
    if getattr(cfg, "early_stopping_patience", None) is not None:
        return
    if str(getattr(cfg, "eval_strategy", "no")) == "no":
        cfg.load_best_model_at_end = False
        warnings.warn(
            "load_best_model_at_end was set without metric_for_best_model and evaluation is off "
            "(eval_strategy='no'), so there is no metric to pick the best checkpoint by; it is turned off. "
            "Set eval_strategy and metric_for_best_model to keep it.",
            stacklevel=3,
        )
    else:
        cfg.metric_for_best_model = "eval_loss"



def align_best_model_strategies(load_best, eval_strategy, save_strategy, has_eval_data):
    """Return (load_best, eval_strategy, save_strategy) that transformers accepts.

    transformers refuses load_best_model_at_end unless evaluation and saving run on the same schedule;
    RAFT's defaults (eval off, save every N steps) fail that after the model has loaded. With no evaluation
    to rank checkpoints by, the option is turned off with a warning; with evaluation on, saving follows it.
    """
    if not load_best:
        return load_best, eval_strategy, save_strategy
    if not has_eval_data or str(eval_strategy) == "no":
        warnings.warn(
            "load_best_model_at_end needs evaluation, but there is no evaluation set or eval_strategy is 'no'; "
            "it is turned off. Set an eval set and eval_strategy to keep it.",
            stacklevel=3,
        )
        return False, eval_strategy, save_strategy
    if str(save_strategy) not in (str(eval_strategy), "best"):
        warnings.warn(
            f"load_best_model_at_end needs save_strategy to match eval_strategy; saving now follows "
            f"eval_strategy ('{eval_strategy}').",
            stacklevel=3,
        )
        save_strategy = eval_strategy
    return load_best, eval_strategy, save_strategy
