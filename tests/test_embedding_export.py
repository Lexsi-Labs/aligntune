"""Offline CPU tests for embedding metric registration, monitoring and export."""

import json
import re
from pathlib import Path

import numpy as np
import pytest
from datasets import Dataset

from aligntune.core.embedding.monitoring import EmbeddingRunMonitor
from aligntune.eval.core import EvalRegistry as CoreEvalRegistry
from aligntune.eval.registry import EMBEDDING_METRICS, EvalRegistry
from aligntune.utils.checkpointing import CheckpointManager
from aligntune.utils.provenance import PROVENANCE_FILE, build_provenance, dataset_input

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "red", "blue", "apple", "sky"]


class FakeEmbeddingModel:
    vectors = {
        "q0": [1, 0], "d0": [1, 0], "q1": [0, 1], "d1": [0, 1],
        "a1": [1, 0], "a2": [0.9, 0.1], "b1": [0, 1], "b2": [0.1, 0.9],
    }

    def encode(self, texts, truncate_dim=None, **kwargs):
        vectors = np.stack([np.asarray(self.vectors[text], dtype=float) for text in texts])
        return vectors[:, :truncate_dim] if truncate_dim else vectors

    encode_query = encode
    encode_document = encode


TASK_DATASETS = {
    "retrieval": {"query": ["q0", "q1"], "positive": ["d0", "d1"]},
    "similarity": {"sentence1": ["a1", "a1", "a1"], "sentence2": ["a2", "b2", "b1"], "score": [1.0, 0.5, 0.0]},
    "duplicate": {"sentence1": ["a1", "a1"], "sentence2": ["a2", "b1"], "label": [1, 0]},
    "class_aware": {"text": ["a1", "a2", "b1", "b2"], "label": [0, 0, 1, 1]},
}


class FakeSaveModel:
    """Minimal in-memory model with the Sentence Transformers save surface."""

    prompts: dict = {}

    def save_pretrained(self, path):
        Path(path, "adapter_model.safetensors").write_bytes(b"weights")

    def save_pretrained_merged(self, path):
        Path(path, "model.safetensors").write_bytes(b"merged")


def _snapshot(folder):
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in sorted(folder.rglob("*")) if path.is_file()
    }


def _strings(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


# Item 1: registry contract.

@pytest.mark.parametrize("registry", [EvalRegistry, CoreEvalRegistry])
def test_listed_embedding_metrics_resolve_and_evaluate(registry):
    listed = [name for name in registry.list_metrics() if name.startswith("embedding_")]
    assert sorted(listed) == sorted(EMBEDDING_METRICS)
    for name in listed:
        task = EMBEDDING_METRICS[name]
        report = registry.get_metric(name)(
            FakeEmbeddingModel(), Dataset.from_dict(TASK_DATASETS[task]), knn_k=1
        ) if task == "class_aware" else registry.get_metric(name)(
            FakeEmbeddingModel(), Dataset.from_dict(TASK_DATASETS[task])
        )
        assert report["task"] == task
        assert report["dimensions"]["full"]
        assert registry.get_embedding_evaluator(task.replace("_", "-"))(
            FakeEmbeddingModel(), Dataset.from_dict(TASK_DATASETS[task]), knn_k=1
        )["task"] == task


def test_every_listed_metric_resolves_and_unknown_raises():
    for name in EvalRegistry.list_metrics():
        assert callable(EvalRegistry.get_metric(name))
    with pytest.raises(ValueError):
        EvalRegistry.get_metric("embedding_unknown")
    with pytest.raises(ValueError):
        EvalRegistry.get_embedding_evaluator("unknown")


# Item 2: monitoring.

def test_monitor_reports_none_peak_memory_without_cuda(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with EmbeddingRunMonitor() as monitor:
        pass
    metrics = monitor.metrics()
    assert metrics["training_time_seconds"] >= 0
    for key in ("peak_gpu_vram_bytes", "peak_gpu_vram_allocated_bytes", "peak_gpu_vram_reserved_bytes"):
        assert metrics[key] is None


def test_monitor_records_allocated_and_reserved_on_cuda(monkeypatch):
    import torch

    resets = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: resets.append(1))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 123)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 456)
    with EmbeddingRunMonitor() as monitor:
        pass
    metrics = monitor.metrics()
    assert resets == [1]
    assert metrics["peak_gpu_vram_allocated_bytes"] == 123
    assert metrics["peak_gpu_vram_reserved_bytes"] == 456
    assert metrics["peak_gpu_vram_bytes"] == 123


# Item 3: portable provenance.

def test_dataset_input_hash_is_content_based():
    rows = {"query": ["q0", "q1"], "positive": ["d0", "d1"]}
    first = dataset_input(Dataset.from_dict(rows), "train")
    second = dataset_input(Dataset.from_dict(rows), "train")
    changed = dataset_input(Dataset.from_dict({**rows, "positive": ["d1", "d0"]}), "train")
    assert first["sha256"] == second["sha256"] != changed["sha256"]
    assert first["rows"] == 2 and first["columns"] == ["query", "positive"]
    assert first["split"] == "train" and first["kind"] == "dataset"


def test_trainer_export_manifest_is_portable(tmp_path, monkeypatch):
    from aligntune.backends.unsloth.embedding.embedding import UnslothEmbeddingTrainer
    from aligntune.core.embedding import EmbeddingConfig

    local_base = tmp_path / "models" / "tiny-base"
    local_base.mkdir(parents=True)
    data_file = tmp_path / "data" / "train.jsonl"
    data_file.parent.mkdir()
    data_file.write_text('{"query": "q0", "positive": "d0"}\n', encoding="utf-8")
    config = EmbeddingConfig(
        model_id=str(local_base),
        output_dir=str(tmp_path / "runs" / "embedding"),
        load_in_4bit=True,
        lora_r=8,
    )
    trainer = UnslothEmbeddingTrainer(config, model=FakeSaveModel())
    trainer.prepare_data(
        Dataset.from_dict(TASK_DATASETS["retrieval"]),
        Dataset.from_dict({"query": ["q1"], "positive": ["d1"]}),
    )
    destination = tmp_path / "exports" / "adapter"
    trainer.export(str(destination))

    record = json.loads((destination / PROVENANCE_FILE).read_text(encoding="utf-8"))
    assert record["method"] == "embedding_finetune"
    assert record["base_model"] == "tiny-base"
    kinds = [entry["kind"] for entry in record["inputs"]]
    assert kinds == ["model", "dataset", "dataset"]
    model_entry, train_entry, eval_entry = record["inputs"]
    # The shared lexsi.provenance/1 schema allows no other key on an input:
    # what the embedding export adds per input is in params.input_details.
    model_detail, train_detail, eval_detail = record["params"]["input_details"]
    assert model_entry["ref"] == "tiny-base" and "revision" in model_detail
    assert (train_entry["split"], train_detail["rows"]) == ("train", 2)
    assert (eval_entry["split"], eval_detail["rows"]) == ("eval", 1)
    assert len(train_detail["sha256"]) == 64
    params = record["params"]
    assert params["task"] == "retrieval" and params["load_in_4bit"] is True
    assert params["use_lora"] is True and params["lora_r"] == 8
    assert params["output_dir"] == "embedding" and params["merged"] is False
    assert "torch" in params["dependencies"]

    temp_text = str(tmp_path)
    absolute = re.compile(r"^([A-Za-z]:[\\/]|/|\\)")
    for text in _strings(record):
        assert not absolute.match(text), text
        assert temp_text not in text and tmp_path.as_posix() not in text, text

    # A file-backed dataset is identified by basename and byte hash only.
    entry = dataset_input(data_file, "train", root=destination)
    assert entry["ref"] == "train.jsonl" and len(entry["sha256"]) == 64


def test_build_provenance_without_root_keeps_absolute_local_refs(tmp_path):
    record = build_provenance("embedding_finetune", base_model=str(tmp_path))
    assert record["base_model"] == str(tmp_path.resolve())
    assert "dependencies" not in record["params"]


def test_portable_ref_inside_export_dir_is_relative(tmp_path):
    destination = tmp_path / "export"
    record = build_provenance(
        "embedding_finetune",
        params={"logging_dir": str(destination / "logs"), "prompt": "query: "},
        root=destination,
    )
    assert {k: record["params"][k] for k in ("logging_dir", "prompt")} == {"logging_dir": "logs", "prompt": "query: "}


# Item 4: export destination safety.

def _write_checkpoint(manager, name="checkpoint-1"):
    from transformers import BertTokenizerFast, GPT2Config, GPT2LMHeadModel

    checkpoint = manager.checkpoint_dir / name
    (checkpoint / "tokenizer").mkdir(parents=True)
    vocab = checkpoint / "vocab.txt"
    vocab.write_text("\n".join(VOCAB) + "\n", encoding="utf-8")
    BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(checkpoint / "tokenizer")
    vocab.unlink()
    GPT2LMHeadModel(GPT2Config(
        vocab_size=len(VOCAB), n_positions=16, n_embd=8, n_layer=1, n_head=2,
    )).save_pretrained(checkpoint / "model")
    (checkpoint / "checkpoint_metadata.json").write_text('{"step": 1}', encoding="utf-8")
    (checkpoint / "training_config.json").write_text('{"lr": 1}', encoding="utf-8")
    return checkpoint


def test_export_checkpoint_without_model_copies_checkpoint(tmp_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    manager = CheckpointManager(tmp_path / "checkpoints")
    checkpoint = _write_checkpoint(manager)
    before = _snapshot(checkpoint)
    destination = tmp_path / "exported"

    exported = manager.export_checkpoint("checkpoint-1", destination)

    assert Path(exported) == destination
    assert (destination / "model.safetensors").exists()
    assert json.loads((destination / "checkpoint_metadata.json").read_text()) == {"step": 1}
    assert json.loads((destination / "training_config.json").read_text()) == {"lr": 1}
    assert AutoModelForCausalLM.from_pretrained(destination).config.n_embd == 8
    source_tokenizer = AutoTokenizer.from_pretrained(checkpoint / "tokenizer")
    assert AutoTokenizer.from_pretrained(destination).get_vocab() == source_tokenizer.get_vocab()
    assert _snapshot(checkpoint) == before


def test_supplied_model_export_never_touches_source_checkpoint(tmp_path):
    manager = CheckpointManager(tmp_path / "checkpoints")
    checkpoint = manager.checkpoint_dir / "checkpoint-1"
    checkpoint.mkdir()
    (checkpoint / "checkpoint_metadata.json").write_text('{"step": 1}', encoding="utf-8")
    before = _snapshot(checkpoint)

    for unsafe in (checkpoint, checkpoint / "export", manager.checkpoint_dir, tmp_path):
        with pytest.raises(ValueError):
            manager.export_checkpoint(
                "checkpoint-1", unsafe, model=FakeSaveModel(), overwrite=True
            )
    assert _snapshot(checkpoint) == before

    destination = tmp_path / "export"
    manager.export_checkpoint("checkpoint-1", destination, model=FakeSaveModel())
    assert (destination / "adapter_model.safetensors").exists()
    assert (destination / "checkpoint_metadata.json").exists()
    assert _snapshot(checkpoint) == before


def test_export_refuses_non_empty_destination_unless_overwrite(tmp_path):
    manager = CheckpointManager(tmp_path / "checkpoints")
    destination = tmp_path / "export"
    destination.mkdir()
    (destination / "stale.txt").write_text("old", encoding="utf-8")

    with pytest.raises(FileExistsError):
        manager.export_checkpoint(None, destination, model=FakeSaveModel())
    assert (destination / "stale.txt").exists()

    manager.export_checkpoint(
        None, destination, model=FakeSaveModel(), merged=True, overwrite=True
    )
    assert sorted(path.name for path in destination.iterdir()) == ["model.safetensors"]

    with pytest.raises(FileNotFoundError):
        manager.export_checkpoint("missing", tmp_path / "other")


def test_trainer_export_into_existing_export_requires_overwrite(tmp_path):
    from aligntune.backends.unsloth.embedding.embedding import UnslothEmbeddingTrainer
    from aligntune.core.embedding import EmbeddingConfig

    trainer = UnslothEmbeddingTrainer(
        EmbeddingConfig(output_dir=str(tmp_path / "run")), model=FakeSaveModel()
    )
    destination = tmp_path / "adapter"
    trainer.export(str(destination))
    with pytest.raises(FileExistsError):
        trainer.export(str(destination))
    trainer.export(str(destination), merged=True, overwrite=True)
    assert (destination / "model.safetensors").exists()
    assert not (destination / "adapter_model.safetensors").exists()
