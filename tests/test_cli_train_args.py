"""``aligntune train`` passes each config value once, even when it is also a named argument."""

import pytest
from typer.testing import CliRunner

from aligntune.cli import unified


@pytest.mark.parametrize("kind,factory", [("sft", "create_sft_trainer"), ("dpo", "create_rl_trainer")])
def test_max_samples_reaches_the_trainer_once(monkeypatch, kind, factory):
    seen = {}

    class Trainer:
        def train(self):
            return {"training_time": 0.0}

    def create(**kwargs):
        seen.update(kwargs)
        return Trainer()

    monkeypatch.setattr(f"aligntune.core.backend_factory.{factory}", create)
    if hasattr(unified, factory):
        monkeypatch.setattr(unified, factory, create)
    result = CliRunner().invoke(unified.app, ["train", "--model", "m", "--dataset", "d", "--backend", "trl",
                                              "--type", kind, "--max-samples", "5"])
    assert result.exit_code == 0, result.output
    assert seen["max_samples"] == 5
