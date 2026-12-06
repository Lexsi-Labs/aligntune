"""Trainers that used to build their own LoRA adapter take the configured LoRA settings.

TRL trainers are built by their factory on a tiny random Llama saved to a temporary
folder (no downloads); only ``setup_model()`` runs, and the assertions are on the
real ``peft.LoraConfig`` of the adapter it put on the model. CPU only.

Unsloth trainers run in a child process with a stand-in ``unsloth`` module that
records what ``get_peft_model`` is asked for, so the real Unsloth is never
imported into the pytest process (it patches TRL on import).
"""
import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
from peft import PeftModel  # noqa: E402

os.environ.setdefault("WANDB_MODE", "disabled")

# given -> expected LoraConfig attributes; the first row is the defaults when nothing is given
ROWS = [
    ({}, {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "use_rslora": False, "init_lora_weights": True,
          "target_modules": {"q_proj", "k_proj", "v_proj", "o_proj"}}),
    ({"lora_r": 8}, {"r": 8}),
    ({"lora_dropout": 0.2}, {"lora_dropout": 0.2}),
    ({"lora_target_modules": ["q_proj"]}, {"target_modules": {"q_proj"}}),
    ({"use_rslora": True}, {"use_rslora": True}),
    ({"rslora_enabled": True}, {"use_rslora": True}),
    ({"init_lora_weights": False}, {"init_lora_weights": False}),
]
ROW_IDS = ["defaults", "lora_r", "lora_dropout", "lora_target_modules", "use_rslora", "rslora_enabled",
           "init_lora_weights"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    path = tmp_path_factory.mktemp("lora") / "tiny"
    vocab = {t: i for i, t in enumerate(["<PAD>", "<BOS>", "<EOS>", "<UNK>"] + [chr(c) for c in range(32, 127)])}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<UNK>"))
    tk.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<BOS>", eos_token="<EOS>", pad_token="<PAD>",
                                  unk_token="<UNK>")
    tok.chat_template = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}<EOS>{% endfor %}"
    tok.save_pretrained(path)
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
        max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )).save_pretrained(path)
    return str(path)


def _build(kind, name, tiny, tmp_path, **lora):
    from aligntune.core.backend_factory import create_distill_trainer, create_rl_trainer

    if kind == "rl":
        return create_rl_trainer(
            model_name=tiny, dataset_name="unused", algorithm=name, backend="trl", output_dir=str(tmp_path),
            use_peft=True, device_map="cpu", max_steps=1, loggers=[],
            rewards=[{"type": "length", "weight": 1.0}], **lora,
        )
    extra = {
        "distillation": {},
        "sdft": {"teacher_model": None, "teacher_model_kind": "base"},
    }[name]
    options = dict(
        student_model=tiny, teacher_model=tiny, dataset_name="unused", backend="trl", output_dir=str(tmp_path),
        use_peft=True, max_steps=1, loggers=["none"],
    )
    options.update(extra)
    return create_distill_trainer(**options, **lora)


def _adapter_config(trainer):
    for attr in ("model", "student_model", "policy_model"):
        model = getattr(trainer, attr, None)
        if isinstance(model, PeftModel):
            return model.peft_config["default"]
    raise AssertionError(f"{type(trainer).__name__}.setup_model() put no PEFT adapter on the model")


def _plain(value):
    return set(value) if isinstance(value, (set, list, tuple)) else value


# The distillation students share one helper on both backends; the TRL route is built here.
TRAINERS = [("rl", "counterfact_grpo"), ("distill", "distillation"), ("distill", "sdft")]


@pytest.mark.parametrize("given, expected", ROWS, ids=ROW_IDS)
@pytest.mark.parametrize("kind, name", TRAINERS, ids=[name for _, name in TRAINERS])
def test_lora_settings_reach_the_adapter(kind, name, given, expected, tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    trainer = _build(kind, name, tiny, tmp_path, **given)
    trainer.setup_model()
    config = _adapter_config(trainer)
    assert {key: _plain(getattr(config, key)) for key in expected} == expected


# --- Unsloth counterfactual GRPO and PACE, in a child process -------------------

UNSLOTH_RL_CHILD = """
import json, sys, types
from unittest import mock

from transformers import LlamaConfig, LlamaForCausalLM

from aligntune.core.backend_factory import BackendFactory, create_rl_trainer
from aligntune.backends.unsloth.rl.counterfact_grpo.counterfact_grpo import UnslothCounterFactGRPOTrainer
from aligntune.backends.unsloth.rl.pace.pace import UnslothPaceTrainer

folder = sys.argv[1]
llama = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                    num_attention_heads=2, num_key_value_heads=2)
llama.save_pretrained(folder)  # the Dory check reads config.json before loading

class Asked(Exception):
    pass

class FastLanguageModel:
    @staticmethod
    def from_pretrained(model_name, **kwargs):
        return LlamaForCausalLM(llama), types.SimpleNamespace(pad_token="<pad>", chat_template="{{ messages }}")

    @staticmethod
    def get_peft_model(model, **kwargs):
        raise Asked(kwargs)

sys.modules["unsloth"] = types.SimpleNamespace(FastLanguageModel=FastLanguageModel)
KEYS = ("r", "lora_alpha", "lora_dropout", "target_modules", "use_rslora", "use_gradient_checkpointing",
        "random_state")

def asked(cls, config):
    trainer = object.__new__(cls)
    trainer.config = config
    try:
        trainer.setup_model()
    except Asked as reached:
        return {key: reached.args[0][key] for key in KEYS}
    raise AssertionError(f"{cls.__name__}.setup_model() did not reach get_peft_model")

results = {}
for algorithm, cls in (("counterfact_grpo", UnslothCounterFactGRPOTrainer), ("pace", UnslothPaceTrainer)):
    with mock.patch.object(BackendFactory, "create_trainer", new=lambda config, backend_config: config):
        config = create_rl_trainer(
            model_name=folder, dataset_name="d", algorithm=algorithm, backend="trl", output_dir=folder,
            lora_r=8, lora_dropout=0.2, use_rslora=True, use_gradient_checkpointing=True, seed=7,
        )
    results[algorithm] = asked(cls, config)

# Unsloth counterfactual GRPO also takes the model config as a dict.
results["dict"] = asked(UnslothCounterFactGRPOTrainer, types.SimpleNamespace(
    model={"name_or_path": folder, "max_seq_length": 64, "lora_r": 8, "lora_dropout": 0.2,
           "lora_target_modules": ["q_proj"]},
    train=types.SimpleNamespace(seed=3407),
))
print("ASKED " + json.dumps(results))
"""


@pytest.fixture(scope="module")
def unsloth_rl_asked(tmp_path_factory):
    folder = tmp_path_factory.mktemp("unsloth_rl")
    done = subprocess.run([sys.executable, "-c", UNSLOTH_RL_CHILD, str(folder)], capture_output=True, text=True)
    lines = [line for line in done.stdout.splitlines() if line.startswith("ASKED ")]
    assert done.returncode == 0 and lines, done.stderr[-3000:]
    return json.loads(lines[-1][len("ASKED "):])


@pytest.mark.parametrize("name", ["counterfact_grpo", "pace"])
def test_unsloth_rl_trainer_takes_the_configured_lora_settings(unsloth_rl_asked, name):
    asked = unsloth_rl_asked[name]
    assert asked["r"] == 8 and asked["lora_alpha"] == 32 and asked["lora_dropout"] == 0.2
    assert set(asked["target_modules"]) == {"q_proj", "k_proj", "v_proj", "o_proj"}
    assert asked["use_rslora"] is True  # was always False
    assert asked["use_gradient_checkpointing"] is True  # was always "unsloth"
    assert asked["random_state"] == 7  # was always 3407


def test_unsloth_counterfact_dict_model_config_keeps_its_lora_values(unsloth_rl_asked):
    asked = unsloth_rl_asked["dict"]
    assert (asked["r"], asked["lora_dropout"], asked["target_modules"]) == (8, 0.2, ["q_proj"])
