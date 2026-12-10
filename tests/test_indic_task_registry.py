"""indic-eval: only tasks the installed lm-eval has are run, and a clear error otherwise."""
from unittest.mock import MagicMock

import pytest

from aligntune.eval import lm_eval_integration as m

REAL = {"belebele", "include", "arc", "xnli"}


def _names(prefixes):
    return sorted(t.lm_eval_task_name for k, t in m.INDIC_TASKS.items() if k.split("_")[0] in prefixes)


def test_real_benchmarks_name_tasks_lm_eval_ships():
    lm_eval_tasks = pytest.importorskip("lm_eval.tasks")
    known = set(lm_eval_tasks.TaskManager().all_tasks)
    assert set(_names(REAL)) <= known


def test_missing_tasks_are_skipped_and_the_rest_run(monkeypatch):
    runner = MagicMock()
    monkeypatch.setattr(m, "LMEvalRunner", lambda cfg: runner)
    phantom = {t.lm_eval_task_name for k, t in m.INDIC_TASKS.items() if k.split("_")[0] not in REAL}
    monkeypatch.setattr(m, "_missing_in_lm_eval", lambda names: [n for n in names if n in phantom])
    m.run_indic_benchmark("some/model", languages=["hi"])
    ran = [t.lm_eval_task_name for t in runner.evaluate_tasks.call_args[0][0]]
    assert ran and set(ran) <= set(_names(REAL))


def test_error_when_nothing_can_run(monkeypatch):
    monkeypatch.setattr(m, "LMEvalRunner", lambda cfg: MagicMock())
    monkeypatch.setattr(m, "_missing_in_lm_eval", lambda names: list(names))
    with pytest.raises(ValueError, match="belebele"):
        m.run_indic_benchmark("some/model", languages=["hi"], benchmarks=["milu"])
