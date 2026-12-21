"""PassAtKMetric counts each passing candidate once.

An execution result is a pass when both ``success`` and ``test_passed`` are
true. The metric incremented the per-problem correctness count in both the
logging and statistics branches, so a correct candidate counted twice: avg@k
could exceed 1.0, maj@k saw too many passes, and pass@k was clamped to 1.0.
No model is loaded.
"""

from aligntune.eval.metrics.code import PassAtKMetric


def test_correct_candidates_are_counted_once():
    metric = PassAtKMetric(k_list=[1, 2], timeout=5)
    good = "def add(a, b):\n    return a + b\n"
    bad = "def add(a, b):\n    return 0\n"
    tests = [[{"input": [1, 2], "expected_output": 3}]]

    result = metric.compute([[good, bad]], tests)

    assert result["avg@1"] == 0.5
    assert result["pass@1"] == 0.5
    assert result["avg@2"] == 0.5
    assert result["maj@2"] == 0.0
