"""create_config_template builds a template for every config type instead of failing on imports."""
import json

import pytest
import yaml

from aligntune.utils.config_utils import create_config_template


@pytest.mark.parametrize(
    "config_type,task_type,expected_key,expected_val",
    [
        ("sft", "instruction", "task_type", "instruction_following"),
        ("sft", "classification", "task_type", "text_classification"),
        ("sft", "chat", "task_type", "chat_completion"),
        ("sft", "other", "task_type", "supervised_fine_tuning"),
        ("rl", "dpo", "algo", "dpo"),
        ("rl", "grpo", "algo", "grpo"),
        ("rl", "ppo", "algo", "ppo"),
        ("rl", "other", "algo", "dpo"),
    ],
)
def test_create_config_template_routes(config_type, task_type, expected_key, expected_val):
    tpl = create_config_template(config_type=config_type, task_type=task_type)
    assert isinstance(tpl, dict)
    json.dumps(tpl)
    yaml.safe_dump(tpl)
    if config_type == "sft":
        assert tpl["dataset"][expected_key] == expected_val
    else:
        assert tpl[expected_key] == expected_val


def test_create_config_template_unknown_raises():
    with pytest.raises(ValueError, match="Unknown config_type"):
        create_config_template(config_type="invalid")
