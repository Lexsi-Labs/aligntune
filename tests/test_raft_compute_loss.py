"""RAFT trainers leave compute_loss to SFTTrainer.

An override that forced return_outputs=True into SFTTrainer.compute_loss made it rebuild the logits with an
extra forward pass (and a FutureWarning) on every training step, only for the outputs to be thrown away.
"""
from types import SimpleNamespace

import pytest

pytest.importorskip("trl")
from trl import SFTTrainer

from aligntune.backends.trl.raft.raft_trainer import RaftTrainer
from aligntune.backends.unsloth.raft.raft_trainer import UnslothRaftTrainer


@pytest.mark.parametrize("trainer_cls", [RaftTrainer, UnslothRaftTrainer], ids=["trl", "unsloth"])
def test_compute_loss_is_passed_through_unchanged(trainer_cls, monkeypatch):
    seen = {}

    def parent_compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        seen.update(return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
        return "loss" if not return_outputs else ("loss", SimpleNamespace(loss="loss"))

    monkeypatch.setattr(SFTTrainer, "compute_loss", parent_compute_loss)
    trainer = object.__new__(trainer_cls)  # no model or dataset: only the call path is under test
    trainer.raft_config = SimpleNamespace(use_citation_loss=False, citation_loss_weight=0.0)

    trainer.compute_loss(None, {}, return_outputs=False, num_items_in_batch=7)
    assert seen == {"return_outputs": False, "num_items_in_batch": 7}
