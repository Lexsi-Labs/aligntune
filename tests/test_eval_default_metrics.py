"""run_eval(task_type="math" or "code") scores with the metric for that task, whatever the data schema is."""

import pytest

from aligntune.eval.rl_evaluator import RLEvaluator


def names(**kwargs):
    return [type(metric).__name__ for metric in RLEvaluator(device="cpu", **kwargs).metrics]


@pytest.mark.parametrize("task_type, expected", [("math", "MathAccuracyMetric"), ("code", "PassAtKMetric")])
def test_math_and_code_keep_their_own_default_metric_on_sft_data(task_type, expected):
    assert names(task_type=task_type, data_task_type="sft") == [expected]


def test_text_generation_on_sft_data_still_uses_perplexity_rouge_bleu():
    assert names(task_type="text", data_task_type="sft") == ["PerplexityMetric", "RougeMetric", "BleuMetric"]
