"""The Unsloth adapter takes gradient_checkpointing from the config section that holds it.

SFT configs keep the field on ``.train``; RL configs keep it on ``.model``. The
check runs in a child process with a stand-in ``unsloth`` module, so the real
Unsloth is never imported into the pytest process (it patches TRL on import).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

CHILD = """
import json, sys, types
from unittest import mock

from transformers import LlamaConfig, LlamaForCausalLM

from aligntune.core.backend_factory import BackendFactory, create_rl_trainer, create_sft_trainer
from aligntune.core.peft.factory import PEFTFactory

common = dict(model_name="m", dataset_name="d", backend="trl", output_dir=sys.argv[1], use_peft=True)
with mock.patch.object(BackendFactory, "create_trainer", new=lambda config, backend_config: config):
    rl_default = create_rl_trainer(algorithm="dpo", **common)
    rl_on = create_rl_trainer(algorithm="dpo", use_gradient_checkpointing=True, **common)
    sft = create_sft_trainer(**common)

seen = []
class FastLanguageModel:
    @staticmethod
    def get_peft_model(model, **kwargs):
        seen.append(kwargs["use_gradient_checkpointing"])
        return model
sys.modules["unsloth"] = types.SimpleNamespace(FastLanguageModel=FastLanguageModel)
model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32,
                                     num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2))
modules = [name for name, _ in model.named_modules()]
for config in (rl_default, rl_on, sft):
    PEFTFactory.get_adapter(config).apply_to_unsloth(model, "llama", modules)
print("SEEN " + json.dumps([seen, sft.train.gradient_checkpointing]))
"""

# The child imports aligntune from this tree's src/, like the test process (see conftest.py).
_CHILD_ENV = {**os.environ, "PYTHONPATH": os.pathsep.join(
    [str(Path(__file__).resolve().parent.parent / "src"), *filter(None, [os.environ.get("PYTHONPATH")])])}


def test_gradient_checkpointing_follows_the_config(tmp_path):
    done = subprocess.run([sys.executable, "-c", CHILD, str(tmp_path)], capture_output=True, text=True, env=_CHILD_ENV)
    lines = [line for line in done.stdout.splitlines() if line.startswith("SEEN ")]
    assert done.returncode == 0 and lines, done.stderr[-2000:]
    (rl_default, rl_on, sft), sft_value = json.loads(lines[-1][5:])
    assert rl_default is False  # the RL default; was always "unsloth"
    assert rl_on is True  # use_gradient_checkpointing=True; was "unsloth"
    assert sft == sft_value  # SFT keeps reading its training section
