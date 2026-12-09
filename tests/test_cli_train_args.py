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


def _run_with_config(monkeypatch, tmp_path, yaml_text, *flags):
    seen = {}

    class Trainer:
        def train(self):
            return {"training_time": 0.0}

    def create(**kwargs):
        seen.update(kwargs)
        return Trainer()

    for factory in ("create_sft_trainer", "create_rl_trainer"):
        monkeypatch.setattr(f"aligntune.core.backend_factory.{factory}", create)
        if hasattr(unified, factory):
            monkeypatch.setattr(unified, factory, create)
    path = tmp_path / "run.yaml"
    path.write_text(yaml_text)
    result = CliRunner().invoke(unified.app, ["train", "--config", str(path), "--backend", "trl", *flags])
    assert result.exit_code == 0, result.output
    return seen["config"]


CONFIG = """\
algo: sft
model:
  name_or_path: m
  use_peft: true
datasets:
  - name: d
train:
  learning_rate: 0.00001
  per_device_batch_size: 2
  epochs: 1
"""


def test_flags_typed_with_a_config_file_override_it(monkeypatch, tmp_path):
    config = _run_with_config(monkeypatch, tmp_path, CONFIG, "--lr", "0.0001", "--batch-size", "8", "--max-samples", "5")
    assert config["train"]["learning_rate"] == 0.0001 and config["train"]["per_device_batch_size"] == 8
    assert config["datasets"][0] == {"name": "d", "max_samples": 5}  # the file's dataset name is kept
    assert config["train"]["epochs"] == 1  # what was not typed is the file's


def test_a_config_file_alone_is_unchanged_and_keeps_use_peft(monkeypatch, tmp_path):
    config = _run_with_config(monkeypatch, tmp_path, CONFIG)
    assert config["train"] == {"learning_rate": 0.00001, "per_device_batch_size": 2, "epochs": 1}
    assert config["model"]["use_peft"] is True and config["datasets"] == [{"name": "d"}]
