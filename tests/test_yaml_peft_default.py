"""Regression tests: a YAML SFT config must use the documented ``use_peft`` default.

``parse_config_to_unified`` filled in ``use_peft=True`` for every task, so an SFT YAML
without ``model.use_peft`` trained a LoRA adapter while ``create_sft_trainer(...)`` from
Python (and ``docs/PARAMETERS.md``) train the full model. RL keeps ``True``.
``BackendFactory.create_trainer`` is stubbed, so no model is loaded.
"""

from unittest import mock

import pytest

from aligntune.core.backend_factory import BackendFactory, create_sft_trainer
from aligntune.utils.config_utils import parse_config_to_unified

CONFIG = {
    "model": {"name_or_path": "org/model"},
    "datasets": [{"name": "org/data"}],
    "train": {"epochs": 1},
}


def _stub(config, backend_config):
    return config


def test_yaml_and_python_sft_agree_on_use_peft():
    with mock.patch.object(BackendFactory, "create_trainer", new=_stub):
        from_yaml = create_sft_trainer(config=CONFIG, backend="trl")
        from_python = create_sft_trainer(
            model_name="org/model", dataset_name="org/data", num_epochs=1, backend="trl"
        )

    assert from_python.model.peft.enabled is False
    assert from_yaml.model.peft.enabled is False
    assert from_yaml.model.peft.dropout == from_python.model.peft.dropout == 0.1


def test_rl_keeps_lora_by_default():
    parsed = parse_config_to_unified(CONFIG, training_type="rl")

    assert parsed["use_peft"] is True
    assert parsed["lora_dropout"] == 0.05


@pytest.mark.parametrize("task", ["sft", "rl"])
@pytest.mark.parametrize("key", ["use_peft", "peft_enabled", "use_lora"])
@pytest.mark.parametrize("value", [True, False])
def test_explicit_setting_wins_under_every_accepted_name(task, key, value):
    config = {**CONFIG, "model": {"name_or_path": "org/model", key: value}}

    assert parse_config_to_unified(config, training_type=task)["use_peft"] is value


def test_explicit_use_peft_beats_the_aliases():
    model = {"name_or_path": "org/model", "use_peft": False, "use_lora": True}

    parsed = parse_config_to_unified({**CONFIG, "model": model}, training_type="sft")

    assert parsed["use_peft"] is False
