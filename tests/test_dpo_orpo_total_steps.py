"""DPO and ORPO report the trainer's step count, not a metric TRL never sets."""

from pathlib import Path

import pytest

RL = Path(__file__).resolve().parents[1] / "src" / "aligntune" / "backends"


@pytest.mark.parametrize("path", ["trl/rl/dpo/dpo.py", "trl/rl/orpo/orpo.py",
                                  "unsloth/rl/dpo/dpo.py", "unsloth/rl/orpo/orpo.py"])
def test_total_steps_comes_from_global_step(path):
    source = (RL / path).read_text()
    assert '"total_steps": training_result.global_step' in source
