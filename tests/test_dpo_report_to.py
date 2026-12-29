"""The TRL DPO trainer passes the configured loggers to DPOConfig as report_to (it passed nothing before)."""
import pytest

trl = pytest.importorskip("trl")

from aligntune.backends.trl.rl.dpo.dpo import TRLDPOTrainer
from aligntune.core.rl.config import (
    AlgorithmType, DatasetConfig, LoggingConfig, ModelConfig, TrainingConfig, UnifiedConfig,
)


class Recorder:
    def __init__(self, **kw):
        self.kw = kw


def _dpo_args(monkeypatch, tmp_path, **logging):
    config = UnifiedConfig(
        algo=AlgorithmType.DPO,
        model=ModelConfig(name_or_path="m"),
        datasets=[DatasetConfig(name="d")],
        train=TrainingConfig(max_steps=1),
        logging=LoggingConfig(output_dir=str(tmp_path), **logging),
    )
    trainer = TRLDPOTrainer(config)
    monkeypatch.setattr(trl, "DPOTrainer", Recorder)
    trainer._setup_optimizer_scheduler = lambda dataset_for_estimation=None: dict(
        max_steps=1, num_epochs=1, learning_rate=1e-4, lr_scheduler_type="linear",
        warmup_steps=0, warmup_ratio=None, optimizer_type="adamw_torch",
    )
    trainer.train_dataset, trainer.eval_dataset = [1], None
    trainer.model = trainer.tokenizer = object()
    trainer.setup_trainer()
    return trainer.trainer.kw["args"]


def test_configured_loggers_reach_dpo_config(monkeypatch, tmp_path):
    # LoggingConfig.report_to defaults to the string "none" (truthy), so the loggers have to be read first
    args = _dpo_args(monkeypatch, tmp_path, loggers=["tensorboard"])
    assert list(args.report_to) == ["tensorboard"]


def test_no_loggers_means_no_reporting(monkeypatch, tmp_path):
    args = _dpo_args(monkeypatch, tmp_path, loggers=[])
    assert list(args.report_to) == []
