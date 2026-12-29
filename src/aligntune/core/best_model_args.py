"""Settle ``load_best_model_at_end`` against the evaluation and save schedule."""
import warnings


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
