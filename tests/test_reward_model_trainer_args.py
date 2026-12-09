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


def test_scalable_pipeline_does_not_pass_its_own_option_on_to_training(monkeypatch):
    from aligntune.rewards.training import RewardModelTrainer

    trainer = RewardModelTrainer("any-model")
    seen = {}
    monkeypatch.setattr(trainer, "generate_training_data", lambda **kwargs: seen.setdefault("data", kwargs) or "data")
    monkeypatch.setattr(trainer, "train_reward_model", lambda **kwargs: seen.setdefault("train", kwargs) and "path")
    trainer.create_scalable_pipeline(["a", "b"], "out", data_batch_size=7, num_epochs=1)
    assert seen["data"]["batch_size"] == 7
    assert "data_batch_size" not in seen["train"] and seen["train"]["num_epochs"] == 1
