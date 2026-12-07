"""Offline CPU tests for the shared Sentence Transformers trainer base."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from aligntune.backends.unsloth.embedding import embedding as dense_module
from aligntune.backends.unsloth.embedding.embedding import UnslothEmbeddingTrainer
from aligntune.core.embedding import EmbeddingConfig, EmbeddingTrainerBase
from aligntune.core.embedding import trainer_base
from aligntune.core.embedding.trainer_base import EXPORT_SETTINGS_FILE, STTrainerBase


class FakeModel(list):
    """Indexable stand-in for a SentenceTransformer."""

    device = "cpu"

    def __init__(self):
        super().__init__([SimpleNamespace(processing_kwargs={})])
        self.prompts = {"existing": "kept: "}
        self.max_seq_length = 2048
        self.encoded = []

    def encode_query(self, texts, **kwargs):
        self.encoded.append(("query", kwargs))
        return texts

    def encode_document(self, texts, **kwargs):
        self.encoded.append(("document", kwargs))
        return texts


class MinimalTrainer(STTrainerBase):
    """The smallest subclass: only the three required hooks."""

    loaded = 0

    def _load_model(self):
        type(self).loaded += 1
        return FakeModel()

    def _trainer_classes(self):
        return self.trainer_class, self.arguments_class

    def _report(self, model, dataset):
        return {"task": self.config.task, "rows": len(dataset["query"])}


def _data(rows=2):
    return {"query": [f"q{i}" for i in range(rows)], "positive": [f"d{i}" for i in range(rows)]}


class _Data(dict):
    column_names = ("query", "positive")


def test_dense_trainer_is_an_st_trainer_and_keeps_its_public_names():
    assert issubclass(UnslothEmbeddingTrainer, STTrainerBase)
    assert issubclass(STTrainerBase, EmbeddingTrainerBase)
    # Helpers moved to the base stay importable from the dense module.
    for name in ("resolve_device", "MpsEmptyCacheCallback", "EXPORT_SETTINGS_FILE",
                 "_set_pad_multiple", "_with_prompts"):
        assert getattr(dense_module, name) is getattr(trainer_base, name)
    assert dense_module.EXPORT_SETTINGS_FILE == "aligntune_embedding.json"
    assert UnslothEmbeddingTrainer.prompt_tasks == ("similarity", "duplicate", "class_aware")
    assert "unsloth" in UnslothEmbeddingTrainer.export_dependencies
    assert "unsloth" not in STTrainerBase.export_dependencies


def test_base_requires_the_three_hooks():
    class Incomplete(STTrainerBase):
        def _load_model(self):
            return FakeModel()

    with pytest.raises(TypeError, match="_report|_trainer_classes"):
        Incomplete(EmbeddingConfig())


def test_prepare_model_loads_once_and_registers_query_and_document_prompts():
    MinimalTrainer.loaded = 0
    trainer = MinimalTrainer(EmbeddingConfig(query_prompt="q: ", doc_prompt="d: "))
    model = trainer.prepare_model()
    assert trainer.prepare_model() is model and MinimalTrainer.loaded == 1
    # No symmetric task prompts unless the subclass lists them.
    assert model.prompts == {"existing": "kept: ", "query": "q: ", "document": "d: "}
    dense = UnslothEmbeddingTrainer(EmbeddingConfig(), model=FakeModel()).prepare_model()
    assert {"similarity", "duplicate", "class_aware"} <= set(dense.prompts)


def test_preloaded_model_gets_the_configured_sequence_length():
    model = FakeModel()
    MinimalTrainer(EmbeddingConfig(max_seq_length=64), model=model)
    assert model.max_seq_length == 64


def test_train_uses_the_subclass_trainer_classes_and_captures_the_baseline():
    trainer = MinimalTrainer(EmbeddingConfig(device="cpu", max_steps=1))
    seen = {}

    def build_trainer(**kwargs):
        seen.update(kwargs)
        fake = Mock()
        fake.train.return_value = "trained"
        return fake

    trainer.trainer_class = build_trainer
    trainer.arguments_class = lambda **options: SimpleNamespace(**options)
    trainer.prepare_data(_Data(_data(4)), _Data(_data(2)))
    loss = object()
    assert trainer.train(loss=loss) == "trained"
    assert seen["loss"] is loss
    assert seen["args"].use_cpu is True and seen["args"].max_steps == 1
    assert seen["args"].prompts == {"query": EmbeddingConfig().query_prompt,
                                    "positive": EmbeddingConfig().doc_prompt}
    assert trainer.baseline_report == {"task": "retrieval", "rows": 2, "split": "eval", "run": {}}
    assert "training_time_seconds" in trainer.run_metrics


def test_evaluate_guards_and_comparison_are_shared():
    trainer = MinimalTrainer(EmbeddingConfig())
    with pytest.raises(ValueError, match="Nothing to evaluate"):
        trainer.evaluate()
    train, held_out = _Data(_data(3)), _Data(_data(2))
    trainer.prepare_data(train, held_out)
    assert trainer.evaluate()["split"] == "eval"
    with pytest.raises(ValueError, match="allow_train_eval"):
        trainer.evaluate(dataset=train)
    with pytest.warns(UserWarning, match="training split"):
        assert trainer.evaluate(dataset=train, allow_train_eval=True)["split"] == "train"
    with pytest.raises(RuntimeError, match="No baseline report"):
        trainer.comparison_report()


def test_encode_passes_the_subclass_kwargs():
    trainer = UnslothEmbeddingTrainer(EmbeddingConfig(truncate_dim=128), model=FakeModel())
    trainer.encode_query(["a"])
    trainer.encode_document(["b"])
    assert trainer.model.encoded == [("query", {"truncate_dim": 128}),
                                     ("document", {"truncate_dim": 128})]
    plain = MinimalTrainer(EmbeddingConfig())
    plain.encode_query(["a"])
    assert plain.model.encoded == [("query", {})]


def test_export_settings_are_portable_and_dense_keeps_load_in_4bit(tmp_path):
    model = FakeModel()
    dense = UnslothEmbeddingTrainer(EmbeddingConfig(load_in_4bit=True), model=model)
    settings = dense._export_settings(dense.prepare_model(), merged=False)
    assert settings["load_in_4bit"] is True
    assert dense._export_settings(model, merged=True)["load_in_4bit"] is False
    base = MinimalTrainer(EmbeddingConfig())
    assert "load_in_4bit" not in base._export_settings(base.prepare_model(), merged=False)
    (tmp_path / EXPORT_SETTINGS_FILE).write_text(json.dumps({"task": "retrieval"}), encoding="utf-8")
    assert STTrainerBase.read_export_settings(str(tmp_path)) == {"task": "retrieval"}
    assert STTrainerBase.read_export_settings(str(tmp_path / "missing")) == {}
