"""Verify train.enable_thinking reaches GRPOConfig.chat_template_kwargs on all GRPO-family trainers."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

torch = pytest.importorskip("torch")
trl = pytest.importorskip("trl")
datasets = pytest.importorskip("datasets")
transformers = pytest.importorskip("transformers")

from aligntune.backends.trl.rl.counterfact_grpo.counterfact_grpo import TRLCounterFactGRPOTrainer  # noqa: E402
from aligntune.backends.trl.rl.grpo.grpo import TRLGRPOTrainer  # noqa: E402
from aligntune.backends.trl.rl.pace.pace import TRLPaceTrainer  # noqa: E402
from aligntune.backends.trl.trl_compat import chat_template_kwargs_default  # noqa: E402
from aligntune.backends.unsloth.rl.grpo.grpo import UnslothGRPOTrainer  # noqa: E402
from aligntune.core.rl.config import (  # noqa: E402
    AlgorithmType,
    DatasetConfig,
    LoggingConfig,
    ModelConfig,
    RewardConfig,
    TrainingConfig,
    UnifiedConfig,
)

REPO = Path(__file__).resolve().parents[1]

GRPO_CONFIG_SITES = [
    "trl/rl/grpo/grpo.py",
    "trl/rl/pace/pace.py",
    "trl/rl/counterfact_grpo/counterfact_grpo.py",
    "unsloth/rl/grpo/grpo.py",
    "unsloth/rl/pace/pace.py",
    "unsloth/rl/counterfact_grpo/counterfact_grpo.py",
]


def _make_dummy_tokenizer():
    tok = MagicMock(spec=transformers.PreTrainedTokenizerBase)
    tok.pad_token = "<pad>"
    tok.pad_token_id = 0
    tok.eos_token = "</s>"
    tok.eos_token_id = 1
    tok.__len__.return_value = 100
    tok.batch_decode = lambda ids, **kw: ["ans"] * len(ids)
    return tok


def _make_dummy_model():
    model = torch.nn.Linear(4, 4)
    model.config = SimpleNamespace(architectures=["LlamaForCausalLM"], model_type="llama", use_cache=True)
    model.generation_config = SimpleNamespace(pad_token_id=0, eos_token_id=1, bos_token_id=1)
    model.name_or_path = "dummy"
    return model


def _make_config(algo: AlgorithmType, enable_thinking: bool) -> UnifiedConfig:
    return UnifiedConfig(
        algo=algo,
        model=ModelConfig(name_or_path="dummy", precision="fp32"),
        datasets=[DatasetConfig(name="dummy", split="train")],
        rewards=[RewardConfig(type="length", weight=1.0)],
        train=TrainingConfig(
            enable_thinking=enable_thinking,
            max_steps=1,
            per_device_batch_size=2,
            num_generations=2,
        ),
        logging=LoggingConfig(output_dir="./out_tmp"),
    )


@pytest.mark.parametrize("enable_thinking", [False, True])
def test_helper_builds_chat_template_kwargs_for_supported_config(enable_thinking):
    out = chat_template_kwargs_default(trl.GRPOConfig, SimpleNamespace(enable_thinking=enable_thinking))
    assert out == {"chat_template_kwargs": {"enable_thinking": enable_thinking}}


def test_helper_without_the_field_returns_nothing_and_warns_only_for_thinking(caplog):
    class LegacyConfig:
        def __init__(self, output_dir="./out"):
            self.output_dir = output_dir

    with caplog.at_level("WARNING", logger="aligntune.backends.trl.trl_compat"):
        assert chat_template_kwargs_default(LegacyConfig, SimpleNamespace(enable_thinking=False)) == {}
        assert not caplog.records
        assert chat_template_kwargs_default(LegacyConfig, SimpleNamespace(enable_thinking=True)) == {}
    assert [r.getMessage() for r in caplog.records if "enable_thinking" in r.getMessage()]
    assert len(caplog.records) == 1


def test_helper_defaults_to_thinking_off_and_ignores_extra_params():
    assert chat_template_kwargs_default(trl.GRPOConfig, None) == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    train = SimpleNamespace(
        enable_thinking=True, extra_params={"chat_template_kwargs": {"reasoning_effort": "low"}}
    )
    # extra_params is applied to the config by the caller afterwards; the helper does not merge it.
    assert chat_template_kwargs_default(trl.GRPOConfig, train) == {
        "chat_template_kwargs": {"enable_thinking": True}
    }


@pytest.mark.parametrize("site", GRPO_CONFIG_SITES)
def test_all_grpo_config_sites_wire_chat_template_kwargs(site):
    source = (REPO / "src/aligntune/backends" / site).read_text(encoding="utf-8")
    assert "chat_template_kwargs_default(" in source


@pytest.mark.parametrize("enable_thinking", [False, True])
def test_trl_grpo_trainer_forwards_enable_thinking(enable_thinking, tmp_path):
    cfg = _make_config(AlgorithmType.GRPO, enable_thinking)
    cfg.logging.output_dir = str(tmp_path)
    trainer = TRLGRPOTrainer(cfg)
    trainer.model = _make_dummy_model()
    trainer.tokenizer = _make_dummy_tokenizer()
    trainer.train_dataset = datasets.Dataset.from_dict({"prompt": ["hello", "world"]})
    trainer.eval_dataset = None
    trainer.callbacks = []

    with patch("trl.GRPOTrainer") as mock_cls:
        trainer.setup_trainer()
        passed_args = mock_cls.call_args.kwargs.get("args") or mock_cls.call_args.args[1]
        assert passed_args.chat_template_kwargs == {"enable_thinking": enable_thinking}


def test_trl_grpo_trainer_extra_params_chat_template_kwargs_replace_enable_thinking(tmp_path):
    cfg = _make_config(AlgorithmType.GRPO, True)
    cfg.logging.output_dir = str(tmp_path)
    cfg.train.extra_params = {"chat_template_kwargs": {"reasoning_effort": "low"}}
    trainer = TRLGRPOTrainer(cfg)
    trainer.model = _make_dummy_model()
    trainer.tokenizer = _make_dummy_tokenizer()
    trainer.train_dataset = datasets.Dataset.from_dict({"prompt": ["hello", "world"]})
    trainer.eval_dataset = None
    trainer.callbacks = []

    with patch("trl.GRPOTrainer") as mock_cls:
        trainer.setup_trainer()
        passed_args = mock_cls.call_args.kwargs.get("args") or mock_cls.call_args.args[1]
        assert passed_args.chat_template_kwargs == {"reasoning_effort": "low"}


@pytest.mark.parametrize("enable_thinking", [False, True])
def test_trl_pace_trainer_forwards_enable_thinking(enable_thinking, tmp_path):
    cfg = _make_config(AlgorithmType.PACE, enable_thinking)
    cfg.logging.output_dir = str(tmp_path)
    trainer = TRLPaceTrainer(cfg)
    trainer.model = _make_dummy_model()
    trainer.tokenizer = _make_dummy_tokenizer()
    trainer.train_dataset = datasets.Dataset.from_dict({"prompt": ["hello", "world"]})
    trainer.eval_dataset = None
    trainer.callbacks = []

    with patch("aligntune.backends.trl.rl.pace.pace.PaceGRPOTrainer"), patch("trl.GRPOTrainer") as mock_cls:
        trainer.setup_trainer()
        passed_args = mock_cls.call_args.kwargs.get("args") or mock_cls.call_args.args[1]
        assert passed_args.chat_template_kwargs == {"enable_thinking": enable_thinking}


@pytest.mark.parametrize("enable_thinking", [False, True])
def test_trl_counterfact_grpo_trainer_forwards_enable_thinking(enable_thinking, tmp_path):
    cfg = _make_config(AlgorithmType.COUNTERFACT_GRPO, enable_thinking)
    cfg.logging.output_dir = str(tmp_path)
    trainer = TRLCounterFactGRPOTrainer(cfg)
    trainer.model = _make_dummy_model()
    trainer.tokenizer = _make_dummy_tokenizer()
    trainer.train_dataset = datasets.Dataset.from_dict({"prompt": ["hello", "world"]})
    trainer.eval_dataset = None
    trainer.callbacks = []
    trainer.reward_functions = [lambda prompts, completions, **kw: [1.0] * len(completions)]

    with (
        patch.object(trainer, "setup_model"),
        patch.object(trainer, "setup_rewards"),
        patch.object(trainer, "setup_data"),
        patch("aligntune.backends.trl.rl.counterfact_grpo.custom_trainer.CounterfactualGRPOTrainer") as mock_cls,
        patch.object(trainer, "_save_training_summary", create=True),
    ):
        mock_cls.return_value.train.return_value = SimpleNamespace(training_loss=0.0, metrics={})
        mock_cls.return_value.state = SimpleNamespace(global_step=1)
        try:
            trainer.train()
        except Exception:
            pass
        assert mock_cls.called
        passed_args = mock_cls.call_args.kwargs.get("args") or mock_cls.call_args.args[1]
        assert passed_args.chat_template_kwargs == {"enable_thinking": enable_thinking}


@pytest.mark.parametrize("enable_thinking", [False, True])
def test_unsloth_grpo_trainer_forwards_enable_thinking(enable_thinking, tmp_path):
    cfg = _make_config(AlgorithmType.GRPO, enable_thinking)
    cfg.logging.output_dir = str(tmp_path)
    dummy_model = _make_dummy_model()
    dummy_tok = _make_dummy_tokenizer()
    trainer = UnslothGRPOTrainer(cfg)
    trainer.train_dataset = datasets.Dataset.from_dict({"prompt": ["hello", "world"]})
    trainer.eval_dataset = None
    trainer.callbacks = []

    with (
        patch("aligntune.core.model_loader.build_model", return_value=(dummy_model, dummy_tok)),
        patch("trl.GRPOTrainer") as mock_cls,
    ):
        trainer.setup_model()
        trainer.setup_trainer()
        passed_args = mock_cls.call_args.kwargs.get("args") or mock_cls.call_args.args[1]
        assert passed_args.chat_template_kwargs == {"enable_thinking": enable_thinking}
