"""GRPO trains from `prompt`, so a system prompt given with string prompts must land there."""

from datasets import Dataset

from aligntune.data.processors import SystemPromptInjector
from aligntune.data.schemas import TaskType


def test_grpo_string_prompt_gets_the_system_prompt():
    injector = SystemPromptInjector(system_prompt="Be brief.", tokenizer=None, task_type=TaskType.GRPO)
    row = injector.process(Dataset.from_list([{"prompt": "2+2?"}]))[0]
    assert [(m["role"], m["content"]) for m in row["prompt"]] == [("system", "Be brief."), ("user", "2+2?")]
