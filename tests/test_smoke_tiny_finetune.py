"""Tests for scripts/smoke_tiny_finetune.py.

Always (CPU, no network): the gibberish checks on fixed strings, and that asking for the
Unsloth backend without Unsloth raises instead of training with TRL.

With ALIGNTUNE_SMOKE_RUN=1 (downloads SmolLM2-135M and a dataset slice): the whole script end to
end.
"""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "smoke_tiny_finetune.py"
spec = importlib.util.spec_from_file_location("smoke_tiny_finetune", SCRIPT)
smoke = importlib.util.module_from_spec(spec)
sys.modules["smoke_tiny_finetune"] = smoke
spec.loader.exec_module(smoke)


@pytest.mark.parametrize("text", [
    "The capital of France is Paris.",
    "1. Apple\n2. Banana\n3. Cherry",
    "The sky looks blue because air scatters short blue wavelengths of sunlight more than red ones.",
    "Short.",
])
def test_good_answers_pass(text):
    assert smoke.check_generation(text)["ok"], smoke.check_generation(text)


@pytest.mark.parametrize("text, expected", [
    ("", "empty"),
    ("   \n ", "empty"),
    ("!!!???...,,,", "no letter or digit"),
    ("the the the the the the the the the the", "word"),
    ("ok ok ok ok ok ok ok ok ok ok ok ok", "word"),
    ("a b c d e f a b c d e f a b c d e f a b c d e f a b c d e f", "6-word phrase"),
    ("fine " + "!" * 30, "character repeats"),
    ("hello �� world", "replacement"),
    ("你好 世界 今天 天气 很好 我们 去公园", "ASCII"),
])
def test_gibberish_answers_fail(text, expected):
    result = smoke.check_generation(text)
    assert not result["ok"]
    assert any(expected in p for p in result["problems"]), result


def test_non_ascii_allowed_when_asked():
    assert smoke.check_generation("भारत की राजधानी दिल्ली है", require_ascii=False)["ok"]


def test_markdown_rule_is_not_a_repeat():
    assert smoke.check_generation("Title\n" + "-" * 40 + "\nBody text here.")["ok"]


def test_evaluate_answers_threshold():
    good, bad = "The capital of France is Paris.", ""
    assert smoke.evaluate_answers([good] * 3 + [bad])["ok"]          # 1/4 = 25%, allowed
    assert not smoke.evaluate_answers([good] * 2 + [bad] * 2)["ok"]   # 50%
    assert not smoke.evaluate_answers([])["ok"]


def test_unsloth_backend_without_unsloth_raises_not_falls_back(monkeypatch):
    """backend='unsloth' with Unsloth unavailable is an error, never a TRL trainer."""
    pytest.importorskip("trl")
    import aligntune._imports as imports
    from aligntune.core import backend_factory as bf

    for name in ("PURE_TRL_MODE", "TRL_ONLY_MODE", "DISABLE_UNSLOTH_FOR_TRL", "DISABLE_UNSLOTH"):
        monkeypatch.setenv(name, "0")
    monkeypatch.setitem(sys.modules, "unsloth", None)
    monkeypatch.setattr(imports, "UNSLOTH_AVAILABLE", None)
    monkeypatch.setattr(imports, "UNSLOTH_ERROR_INFO", None)
    with pytest.raises(ImportError, match="Unsloth backend cannot be used"):
        bf.create_sft_trainer(model_name="x/y", dataset_name="z", backend="unsloth", output_dir="out_unused")


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("ALIGNTUNE_SMOKE_RUN") != "1",
                    reason="set ALIGNTUNE_SMOKE_RUN=1 to download the model and run the script")
def test_smoke_script_end_to_end(tmp_path):
    pytest.importorskip("trl")
    args = smoke.parse_args(["--out-dir", str(tmp_path), "--steps", "8", "--n-train", "20"])
    summary = smoke.run(args)
    assert summary["trainer"].lower().startswith("trl")
    assert summary["passed"], summary
