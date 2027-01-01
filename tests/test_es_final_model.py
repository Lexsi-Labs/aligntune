"""ES writes its final adapter to ``output_dir`` and reports ``model_path``.

Before, the only write was ``save_checkpoint`` every ``save_freq`` iterations (default 100): a shorter run left
nothing on disk, and the iterations after the last multiple were lost.

A real two-iteration run on CPU with a tiny random Llama and a local dataset, so nothing is downloaded.
Author: Pratinav Seth (Lexsi Labs, AI Safety).
"""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from aligntune.backends.es.trainer import ESTrainerBackend
from tiny_local_llama import tiny_base


def test_save_model_writes_adapter_tokenizer_and_records(tmp_path):
    stub = SimpleNamespace(
        config=SimpleNamespace(output_dir=str(tmp_path / "run")), model=MagicMock(), tokenizer=MagicMock(),
        write_provenance=MagicMock(), save_loop_card=MagicMock(),
    )
    path = ESTrainerBackend.save_model(stub)
    assert path == tmp_path / "run" / "final" and path.is_dir()
    stub.model.save_pretrained.assert_called_once_with(str(path))
    stub.tokenizer.save_pretrained.assert_called_once_with(str(path))
    stub.write_provenance.assert_called_once_with(path)
    elsewhere = ESTrainerBackend.save_model(stub, str(tmp_path / "elsewhere"))
    assert elsewhere == tmp_path / "elsewhere"


@pytest.fixture
def trainer(tmp_path, monkeypatch):
    from aligntune.core.backend_factory import create_es_trainer

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data.jsonl"
    data.write_text("".join(json.dumps({"prompt": "open a new account", "answer": "bank"}) + "\n" for _ in range(4)))
    return create_es_trainer(
        model_name=str(tiny_base(tmp_path)), dataset_name=str(data), output_dir=str(tmp_path / "es"),
        population_size=2, num_iterations=3, save_freq=100, batch_size=2, max_new_tokens=4, max_seq_length=32,
        rollout_backend="hf", reward_type="length", dtype="fp32", device_map=None,
        max_flat_iterations=0,  # a tiny random model scores 0 for every member; this test is about saving
    )


def test_a_run_shorter_than_save_freq_still_leaves_the_final_adapter(tmp_path, trainer):
    result = trainer.train()

    folder = tmp_path / "es" / "final"
    assert (folder / "adapter_config.json").is_file()
    assert (folder / "adapter_model.safetensors").is_file()
    assert (folder / "tokenizer_config.json").is_file()
    assert result["model_path"] == str(folder)
    assert not (tmp_path / "output").exists()  # nothing lands outside output_dir


def test_the_returned_folder_holds_no_completion_log(tmp_path, trainer):
    """completions.log (every prompt and completion of the run) is written to output_dir. The folder that
    train() returns is the one users publish to the Hub, so the log must not be in it."""
    result = trainer.train()

    assert (tmp_path / "es" / "completions.log").is_file()  # the log is still written, next to the run
    folder = Path(result["model_path"])
    assert folder != tmp_path / "es"
    assert not list(folder.rglob("*.log"))
