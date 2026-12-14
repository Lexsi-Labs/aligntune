"""ES path: HF rollout slicing, per-run adapter folders, save_checkpoint, evaluate."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from aligntune.backends.es.trainer import ESTrainerBackend
from aligntune.core.es.trainer_base import ESTrainerBase
from aligntune.core.rollout.hf_rollout import HFRolloutBackend


class _Tok:
    """Prompts are strings of digits; each digit is one token, 0 is the pad id."""
    pad_token_id = 0
    eos_token_id = 9
    padding_side = "left"

    def __call__(self, prompts, **kw):
        width = max(len(p) for p in prompts)
        rows = [[0] * (width - len(p)) + [int(c) for c in p] for p in prompts]  # left pad
        return {"input_ids": torch.tensor(rows), "attention_mask": torch.tensor(rows) > 0}

    def batch_decode(self, ids, skip_special_tokens=True):
        return ["".join(str(int(i)) for i in row if int(i) != 0) for row in ids]


class _Model:
    def generate(self, input_ids, attention_mask, num_return_sequences=1, **kw):
        rows = input_ids.repeat_interleave(num_return_sequences, dim=0)
        new = torch.tensor([[7, 8]] * rows.shape[0])
        return torch.cat([rows, new], dim=1)


def _backend():
    b = HFRolloutBackend.__new__(HFRolloutBackend)
    b.initialized, b.tokenizer, b.model = True, _Tok(), _Model()
    b.device, b.config = "auto", {}
    return b


def test_hf_rollout_returns_only_the_new_tokens_for_every_prompt_in_a_batch():
    out = _backend().generate(["12", "345"], max_new_tokens=2)
    assert out == [["78"], ["78"]]  # no prompt echo, none lost to padding


def test_hf_rollout_groups_return_sequences_per_prompt():
    out = _backend().generate(["12", "345"], max_new_tokens=2, num_return_sequences=2)
    assert out == [["78", "78"], ["78", "78"]]


def test_adapter_cache_dir_is_unique_per_run():
    stub = SimpleNamespace(config=SimpleNamespace(es=SimpleNamespace(population_size=2)))
    a = ESTrainerBase._setup_adapter_cache_dir(stub)
    b = ESTrainerBase._setup_adapter_cache_dir(stub)
    assert a != b and a.is_dir() and b.is_dir()


def test_save_checkpoint_writes_the_adapter(tmp_path):
    stub = SimpleNamespace(
        config=SimpleNamespace(output_dir=str(tmp_path)), model=MagicMock(), tokenizer=MagicMock()
    )
    path = ESTrainerBackend.save_checkpoint(stub, "iteration_5")
    assert path == tmp_path / "iteration_5" and path.is_dir()
    stub.model.save_pretrained.assert_called_once_with(str(path))


def test_evaluate_is_not_a_silent_zero():
    with pytest.raises(NotImplementedError):
        ESTrainerBackend.evaluate(SimpleNamespace())


def test_hf_rollout_stops_on_every_eos_id_the_model_declares():
    b = _backend()
    b.model.generation_config = SimpleNamespace(eos_token_id=[11, 12])
    assert b._stop_token_ids() == [9, 11, 12]
    b.model.generation_config = SimpleNamespace(eos_token_id=9)
    assert b._stop_token_ids() == [9]
    del b.model.generation_config
    assert b._stop_token_ids() == [9]


@pytest.mark.parametrize("fails", [False, True])
def test_train_removes_the_adapter_folder(tmp_path, fails):
    run_dir = tmp_path / "run_x"
    (run_dir / "adapter_iter0_member0").mkdir(parents=True)
    stub = SimpleNamespace(
        adapter_cache_dir=run_dir, _train=MagicMock(return_value={}, side_effect=RuntimeError() if fails else None)
    )
    if fails:
        with pytest.raises(RuntimeError):
            ESTrainerBackend.train(stub)
    else:
        assert ESTrainerBackend.train(stub) == {}
    assert not run_dir.exists()
