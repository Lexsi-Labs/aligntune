"""The reward-model trainers call transformers' Trainer with arguments it accepts (transformers 5 dropped ``tokenizer=``)."""

import ast
import inspect
from pathlib import Path

import pytest

transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1] / "src" / "aligntune"
FILES = ["rewards/training.py", "backends/trl/rewards/training.py", "backends/unsloth/rewards/training.py"]


@pytest.mark.parametrize("path", FILES)
def test_trainer_is_called_with_arguments_it_accepts(path):
    calls = [node for node in ast.walk(ast.parse((ROOT / path).read_text()))
             if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Trainer"]
    assert calls, f"no Trainer(...) call in {path}"
    signature = inspect.signature(transformers.Trainer.__init__)
    for call in calls:
        keywords = {keyword.arg: None for keyword in call.keywords if keyword.arg}
        signature.bind_partial(None, **keywords)  # TypeError on a keyword Trainer no longer takes
