"""padding_free without packing must not keep max_length (TRL refuses it after launch).

Pratinav Seth, Lexsi Labs (AI Safety).
"""
import pytest
from datasets import Dataset

from aligntune.core.sft.config import DatasetConfig, ModelConfig, SFTConfig, TrainingConfig
from aligntune.core.sft.training_args_builder import build_sft_config


def _build(tmp_path, **train):
    config = SFTConfig(
        model=ModelConfig(name_or_path="tiny-model", max_seq_length=512),
        dataset=DatasetConfig(name="rows.jsonl"),
        train=TrainingConfig(per_device_batch_size=2, epochs=1, **train),
    )
    return build_sft_config(config, Dataset.from_dict({"text": ["a", "b"]}), output_dir=str(tmp_path))


def test_dropped_without_packing(tmp_path):
    assert _build(tmp_path, padding_free=True, packing=False).max_length is None


@pytest.mark.parametrize("train", [
    {"padding_free": True, "packing": True},
    {"padding_free": False, "packing": False},
    {"padding_free": False, "packing": True},
])
def test_kept_with_packing_or_without_padding_free(tmp_path, train):
    assert _build(tmp_path, **train).max_length == 512
