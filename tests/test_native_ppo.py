"""PPO kept in AlignTune's own code (aligntune.backends.native.ppo).

- The in-tree classes import and are what the AlignTune PPO trainers use.
- On a TRL that still ships trl.experimental.ppo (TRL < 1.13) the in-tree copy has
  the same public methods and config fields, and a few PPO steps on a tiny
  random-weight model give the same metrics as TRL's own trainer.
- The helpers that decide PPO's numbers (get_reward, first_true_indices,
  selective_log_softmax) are the in-tree copies, not the installed TRL's.
- With ALIGNTUNE_TEST_TRL_DIRS set to folders that each hold another TRL version
  (os.pathsep-separated, each put first on PYTHONPATH in turn), the in-tree
  trainer gives the same metrics on every one of them.

Each PPO run happens in its own process because accelerate keeps process-wide state.
"""

import dataclasses
import importlib.util
import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
pytest.importorskip("trl")

SRC = Path(__file__).resolve().parents[1] / "src" / "aligntune"


def _trl_has_ppo() -> bool:
    try:
        return importlib.util.find_spec("trl.experimental.ppo") is not None
    except ModuleNotFoundError:
        return False


needs_trl_ppo = pytest.mark.skipif(not _trl_has_ppo(), reason="this TRL has no trl.experimental.ppo (removed in 1.13)")

# Runs a few PPO steps on CPU and prints the logged metrics as one JSON line.
RUN_PPO = r"""
import json, shutil, sys, tempfile, torch, trl
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2ForSequenceClassification, GPT2LMHeadModel, PreTrainedTokenizerFast, set_seed

if sys.argv[1] == "trl":
    from trl.experimental.ppo import PPOConfig, PPOTrainer
else:
    from aligntune.backends.native.ppo import PPOConfig, PPOTrainer

set_seed(0)
vocab = {"<pad>": 0, "<eos>": 1, **{f"w{i}": i + 2 for i in range(62)}}
tok = Tokenizer(models.WordLevel(vocab, unk_token="<pad>"))
tok.pre_tokenizer = pre_tokenizers.Whitespace()
tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>")
cfg = GPT2Config(vocab_size=64, n_positions=32, n_embd=16, n_layer=2, n_head=2, pad_token_id=0, eos_token_id=1, bos_token_id=1)
policy = GPT2LMHeadModel(cfg)
cls_cfg = GPT2Config(**{**cfg.to_dict(), "num_labels": 1})
reward, value = GPT2ForSequenceClassification(cls_cfg), GPT2ForSequenceClassification(cls_cfg)
g = torch.Generator().manual_seed(0)
data = Dataset.from_dict({"input_ids": torch.randint(2, 64, (8, 4), generator=g).tolist()})
out_dir = tempfile.mkdtemp()
args = PPOConfig(
    output_dir=out_dir, seed=0, use_cpu=True, bf16=False, report_to=[], save_strategy="no",
    per_device_train_batch_size=4, num_mini_batches=2, num_ppo_epochs=2, total_episodes=8,
    local_rollout_forward_batch_size=4, response_length=6, learning_rate=1e-3, num_sample_generations=0,
)
trainer = PPOTrainer(args=args, processing_class=tokenizer, model=policy, ref_model=None,
                     reward_model=reward, train_dataset=data, value_model=value)
trainer.train()
logs = [{k: v for k, v in row.items() if k != "eps"} for row in trainer.state.log_history]
shutil.rmtree(out_dir, ignore_errors=True)
print("PPO_LOGS " + json.dumps({"trl": trl.__version__, "logs": logs}))
"""


def _run_ppo_on(impl: str, trl_dir: str | None = None) -> dict:
    """Run RUN_PPO in a new process; with trl_dir, that folder's TRL is the one imported."""
    env = os.environ.copy()
    if trl_dir:
        env["PYTHONPATH"] = os.pathsep.join([trl_dir, env.get("PYTHONPATH", "")])
    out = subprocess.run([sys.executable, "-c", RUN_PPO, impl], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr[-3000:]
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("PPO_LOGS ")][-1]
    return json.loads(line[len("PPO_LOGS "):])


def _run_ppo(impl: str):
    return _run_ppo_on(impl)["logs"]


def _public_api(cls):
    return {
        # annotations name the config class by module path; make the two comparable
        name: str(inspect.signature(member)).replace("aligntune.backends.native.ppo", "trl.experimental.ppo")
        for name, member in inspect.getmembers(cls, callable)
        if not name.startswith("_") or name == "__init__"
    }


def test_native_ppo_imports():
    from aligntune.backends.native.ppo import PPOConfig, PPOTrainer
    from aligntune.backends.native.ppo.ppo_trainer import INVALID_LOGPROB, forward, generate, masked_mean, masked_whiten

    assert PPOTrainer.__module__ == "aligntune.backends.native.ppo.ppo_trainer"
    assert PPOConfig.__module__ == "aligntune.backends.native.ppo.ppo_config"
    assert INVALID_LOGPROB == 1.0 and all(callable(f) for f in (forward, generate, masked_mean, masked_whiten))


def test_ppo_maths_helpers_are_the_in_tree_copies():
    """The trainer must not take the helpers that decide its numbers from the installed TRL."""
    from aligntune.backends.native.ppo import ppo_trainer, utils

    for name in ("get_reward", "first_true_indices", "selective_log_softmax"):
        helper = getattr(ppo_trainer, name)
        assert helper is getattr(utils, name), name
        assert helper.__module__ == "aligntune.backends.native.ppo.utils", name


def test_no_aligntune_code_imports_ppo_from_trl():
    """PPO must come from the in-tree copy, so AlignTune's PPO works on TRL >= 1.13."""
    # The one import allowed is a block in the Unsloth PPO trainer that names a module
    # (trl.trainer.ppo_trainer) no TRL 1.x has; it sits in a try/except and never runs.
    # A subset check, so deleting that dead block does not fail this test.
    known_dead = {("backends/unsloth/rl/ppo/ppo.py", "trl.trainer.ppo_trainer")}
    pattern = re.compile(r"^\s*(?:from|import)\s+(trl\.(?:experimental\.ppo|trainer\.ppo_trainer)[\w.]*)|__import__\(\s*['\"](trl\.experimental\.ppo[\w.]*)", re.M)
    found = set()
    for path in SRC.rglob("*.py"):
        for m in pattern.finditer(path.read_text(encoding="utf-8")):
            found.add((path.relative_to(SRC).as_posix(), m.group(1) or m.group(2)))
    assert found <= known_dead, found - known_dead


def test_config_extractor_uses_native_ppo_config():
    from aligntune.backends.native.ppo import PPOConfig
    from aligntune.utils.config_extractor import ConfigExtractor

    assert ConfigExtractor._build_config_class_map()["PPOConfig"] is PPOConfig


@needs_trl_ppo
def test_same_public_api_as_trl():
    from trl.experimental.ppo import PPOConfig as TRLConfig, PPOTrainer as TRLTrainer
    from trl.experimental.ppo import ppo_trainer as trl_module

    from aligntune.backends.native.ppo import PPOConfig, PPOTrainer
    from aligntune.backends.native.ppo import ppo_trainer as native_module

    import trl

    if trl.__version__.startswith("1.7."):  # the version the copy was taken from: must match exactly
        assert _public_api(PPOTrainer) == _public_api(TRLTrainer)
        assert [(f.name, f.type, f.default) for f in dataclasses.fields(PPOConfig)] == [
            (f.name, f.type, f.default) for f in dataclasses.fields(TRLConfig)
        ]
        # the copied helpers are TRL 1.7.1's, line for line
        from trl.experimental import utils as trl_experimental_utils
        from trl.trainer import utils as trl_trainer_utils

        from aligntune.backends.native.ppo import utils as native_utils

        for name, upstream in (
            ("get_reward", trl_experimental_utils),
            ("first_true_indices", trl_experimental_utils),
            ("selective_log_softmax", trl_trainer_utils),
        ):
            assert inspect.getsource(getattr(native_utils, name)) == inspect.getsource(getattr(upstream, name)), name
    else:  # later TRL changed annotations (nn.Module -> PreTrainedModel); names must still match
        assert set(_public_api(PPOTrainer)) == set(_public_api(TRLTrainer))
        assert [f.name for f in dataclasses.fields(PPOConfig)] == [f.name for f in dataclasses.fields(TRLConfig)]
    for name in ("generate", "batch_generation", "truncate_response", "forward", "masked_mean", "masked_var", "masked_whiten"):
        assert str(inspect.signature(getattr(native_module, name))) == str(inspect.signature(getattr(trl_module, name)))


def test_native_ppo_runs_a_few_steps():
    logs = _run_ppo("native")
    assert len(logs) == 2  # 8 episodes / batch of 4
    assert all(isinstance(row["loss/policy_avg"], float) and row["loss/policy_avg"] == row["loss/policy_avg"] for row in logs)


@needs_trl_ppo
def test_same_losses_as_trl_with_same_seed():
    native, upstream = _run_ppo("native"), _run_ppo("trl")
    assert len(native) == len(upstream) == 2
    import trl

    # TRL 1.12 masks padding in objective/entropy (a logged metric only); the 1.7.1 copy does not.
    skip = set() if trl.__version__.startswith("1.7.") else {"objective/entropy"}
    for mine, theirs in zip(native, upstream):
        assert mine.keys() == theirs.keys()
        for key in mine.keys() - skip:
            assert mine[key] == pytest.approx(theirs[key], rel=1e-6, abs=1e-8), key


def test_same_losses_on_other_trl_versions():
    """The in-tree trainer logs the same values whichever TRL is installed."""
    dirs = [d for d in os.environ.get("ALIGNTUNE_TEST_TRL_DIRS", "").split(os.pathsep) if d]
    if not dirs:
        pytest.skip("set ALIGNTUNE_TEST_TRL_DIRS to folders holding other TRL versions")
    here = _run_ppo_on("native")
    seen = {here["trl"]}
    for trl_dir in dirs:
        other = _run_ppo_on("native", trl_dir)
        assert other["trl"] not in seen, f"{trl_dir} did not give a TRL version not already compared: {other['trl']}"
        seen.add(other["trl"])
        assert len(other["logs"]) == len(here["logs"]) == 2
        for mine, theirs in zip(here["logs"], other["logs"]):
            assert mine.keys() == theirs.keys()
            for key in mine:
                assert mine[key] == pytest.approx(theirs[key], rel=1e-6, abs=1e-8), (other["trl"], key)
