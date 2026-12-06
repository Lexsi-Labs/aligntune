"""SFT checkpoint defaults, and out-of-memory errors raised from a trainer's train().

No model is loaded: the checkpoint tests only build the training arguments, and the
out-of-memory tests wrap a fake train().
"""
import logging

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")

from aligntune.core.sft.config import DatasetConfig, ModelConfig, SFTConfig, TrainingConfig
from aligntune.core.sft.training_args_builder import build_sft_config
from aligntune.core.trainer_base import _checked_train


def _args(tmp_path, **extra_params):
    config = SFTConfig(
        model=ModelConfig(name_or_path="tiny-model"),
        dataset=DatasetConfig(name="rows.jsonl"),
        train=TrainingConfig(max_steps=2, per_device_batch_size=2, extra_params=extra_params),
    )
    return build_sft_config(config, None, output_dir=str(tmp_path))


# Checkpoint defaults

def test_one_checkpoint_is_kept_by_default_and_the_caller_can_change_it(tmp_path):
    assert _args(tmp_path).save_total_limit == 1
    assert _args(tmp_path, save_total_limit=5).save_total_limit == 5
    assert _args(tmp_path, save_total_limit=None).save_total_limit == 1  # None means unset


def test_save_total_limit_from_the_factory_reaches_the_arguments(tmp_path, monkeypatch):
    from aligntune.core import backend_factory

    monkeypatch.setattr(backend_factory.BackendFactory, "create_trainer", lambda config, backend_config: config)
    for given, expected in (({}, 1), ({"save_total_limit": 3}, 3)):
        config = backend_factory.create_sft_trainer(
            model_name="tiny-model", dataset_name="rows.jsonl", backend="trl", output_dir=str(tmp_path),
            max_steps=2, **given)
        assert build_sft_config(config, None, output_dir=str(tmp_path)).save_total_limit == expected


# Out of memory

class _Fake:
    freed = 0

    def _free_accelerator_memory(self):
        self.freed += 1

    @_checked_train
    def train(self):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")


def test_out_of_memory_is_raised_unchanged_after_freeing_memory(caplog):
    fake = _Fake()
    with caplog.at_level(logging.ERROR), pytest.raises(torch.cuda.OutOfMemoryError):
        fake.train()
    assert fake.freed == 1
    assert "auto_find_batch_size" in caplog.text


def test_batch_size_finder_running_out_is_raised_as_out_of_memory():
    class Finder(_Fake):
        @_checked_train
        def train(self):
            raise RuntimeError("No executable batch size found, reached zero.")

    with pytest.raises(torch.cuda.OutOfMemoryError, match="out of memory") as info:
        Finder().train()
    assert isinstance(info.value.__cause__, RuntimeError)


def test_other_runtime_errors_pass_through_untouched():
    class Other(_Fake):
        @_checked_train
        def train(self):
            raise RuntimeError("shape mismatch")

    fake = Other()
    with pytest.raises(RuntimeError, match="shape mismatch") as info:
        fake.train()
    assert type(info.value) is RuntimeError and fake.freed == 0


def test_a_nested_train_handles_out_of_memory_once():
    class Child(_Fake):
        @_checked_train
        def train(self):
            return super().train()

    fake = Child()
    with pytest.raises(torch.cuda.OutOfMemoryError):
        fake.train()
    assert fake.freed == 1


def test_out_of_memory_drops_the_locals_of_the_failed_step():
    """The traceback must not keep the step's tensors alive, or emptying the cache returns nothing."""
    class Step(_Fake):
        @_checked_train
        def train(self):
            def step():
                activations = torch.ones(4)  # noqa: F841 - held by the frame
                raise torch.cuda.OutOfMemoryError("CUDA out of memory.")
            step()

    with pytest.raises(torch.cuda.OutOfMemoryError) as info:
        Step().train()
    tb = info.value.__traceback__
    while tb.tb_next is not None:
        tb = tb.tb_next
    assert "activations" not in tb.tb_frame.f_locals
