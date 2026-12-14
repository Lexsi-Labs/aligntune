"""use_gradient_checkpointing=False reaches the TRL training arguments."""

from types import SimpleNamespace

import pytest

from aligntune.core.sft.training_args_builder import build_sft_config


@pytest.mark.parametrize("flag", [True, False])
def test_gradient_checkpointing_flag_is_passed_through(flag, tmp_path):
    model = SimpleNamespace(use_gradient_checkpointing=flag, max_seq_length=128, device_map="cpu",
                            precision="fp32")
    config = SimpleNamespace(model=model, train=None, logging=None, dataset=None)
    args = build_sft_config(config, train_dataset=[], output_dir=str(tmp_path))
    assert args.gradient_checkpointing is flag
