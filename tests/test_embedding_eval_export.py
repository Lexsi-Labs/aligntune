"""Offline CPU tests for embedding evaluation and export."""

import json
import math
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
from datasets import Dataset

from aligntune.backends.unsloth.embedding.embedding import UnslothEmbeddingTrainer
from aligntune.core.embedding import EmbeddingConfig, EmbeddingRunMonitor
from aligntune.eval.core import EvalRegistry as CoreEvalRegistry
from aligntune.eval.metrics.embedding import (
    compare_embedding_models,
    evaluate_embedding,
    run_mteb,
)
from aligntune.eval.registry import EvalRegistry
from aligntune.utils.checkpointing import CheckpointManager
from aligntune.utils.provenance import build_provenance


class FakeEmbeddingModel:
    def __init__(self, vectors):
        self.vectors = {key: np.asarray(value, dtype=float) for key, value in vectors.items()}
        self.encoded = []

    def encode(self, texts, truncate_dim=None, **kwargs):
        self.encoded.append(list(texts))
        vectors = np.stack([self.vectors[text] for text in texts])
        return vectors[:, :truncate_dim] if truncate_dim else vectors

    def encode_query(self, texts, **kwargs):
        return self.encode(texts, **kwargs)

    def encode_document(self, texts, **kwargs):
        return self.encode(texts, **kwargs)


def _unit(cosine):
    """2-D unit vector with the given cosine to [1, 0]."""
    return [cosine, math.sqrt(1 - cosine**2)]


def _tiny_model(root, hidden=8):
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer import modules as models
    from transformers import BertConfig, BertModel, BertTokenizerFast

    base = root / "tiny-bert"
    base.mkdir(parents=True)
    vocab = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
        "red", "blue", "green", "apple", "fruit", "sky", "grass",
    ]
    (base / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    BertTokenizerFast(vocab_file=str(base / "vocab.txt")).save_pretrained(base)
    BertModel(BertConfig(
        vocab_size=len(vocab), hidden_size=hidden, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=2 * hidden,
    )).save_pretrained(base)
    return SentenceTransformer(
        modules=[models.Transformer(str(base), max_seq_length=8), models.Pooling(hidden)]
    )


# --- Task metrics -----------------------------------------------------------


def test_retrieval_metrics_at_each_dimension_and_registry():
    vectors = {}
    size = 12
    for index in range(size):
        unit = np.eye(size)[index]
        vectors[f"q{index}"] = unit
        vectors[f"d{index}"] = unit
    dataset = Dataset.from_dict({
        "query": [f"q{index}" for index in range(size)],
        "positive": [f"d{index}" for index in range(size)],
    })
    evaluator = EvalRegistry.get_embedding_evaluator("retrieval")
    report = evaluator(FakeEmbeddingModel(vectors), dataset, dimensions=(12, 4))
    assert report["dimensions"]["12"]["recall_at_1"] == 1.0
    assert report["dimensions"]["12"]["recall_at_10"] == 1.0
    assert report["dimensions"]["12"]["mrr_at_10"] == 1.0
    for dimension in ("12", "4"):
        assert "average_cosine_similarity" in report["dimensions"][dimension]
        assert "effective_rank" in report["dimensions"][dimension]
    core_report = CoreEvalRegistry.get_embedding_evaluator("retrieval")(
        FakeEmbeddingModel(vectors), dataset, dimensions=(12,)
    )
    assert core_report["dimensions"]["12"]["recall_at_1"] == 1.0


def test_retrieval_ranks_shared_positive_by_document_identity():
    model = FakeEmbeddingModel({
        "q0": [1, 0], "q1": [0.9, 0.1], "q2": [0, 1], "shared": [1, 0], "other": [0, 1],
    })
    dataset = Dataset.from_dict({
        "query": ["q0", "q1", "q2"],
        "positive": ["shared", "shared", "other"],
    })
    metrics = evaluate_embedding(model, dataset, "retrieval")["dimensions"]["full"]
    # Row-index ranking would put q1's "own" copy of "shared" second (recall 2/3).
    assert metrics["recall_at_1"] == 1.0
    assert metrics["mrr_at_10"] == 1.0
    assert model.encoded[1] == ["shared", "other"]  # deduplicated corpus


def test_retrieval_adds_negatives_as_distractors_and_handles_multiple_positives():
    model = FakeEmbeddingModel({
        "q": [1, 0], "pos_a": _unit(0.9), "pos_b": _unit(0.5), "hard": _unit(0.95),
        "p": [0, 1], "x": _unit(0.0),
    })
    dataset = Dataset.from_dict({
        "query": ["q", "q", "p"],
        "positive": ["pos_a", "pos_b", "x"],
        "negative": ["hard", "hard", "pos_a"],
    })
    metrics = evaluate_embedding(model, dataset, "retrieval")["dimensions"]["full"]
    # q ranks hard > pos_a > pos_b: recall@1 0/2, MRR 1/2; p finds x first.
    assert model.encoded[0] == ["q", "p"]
    assert model.encoded[1] == ["pos_a", "pos_b", "x", "hard"]
    assert metrics["recall_at_1"] == pytest.approx(0.5)
    assert metrics["recall_at_10"] == 1.0
    assert metrics["mrr_at_10"] == pytest.approx((0.5 + 1.0) / 2)


def test_similarity_duplicate_and_class_aware_metrics():
    vectors = {
        "x": [1, 0], "x2": [1, 0], "near": [0.8, 0.6], "far": [0, 1],
        "a1": [1, 0], "a2": [0.9, 0.1], "b1": [0, 1], "b2": [0.1, 0.9],
    }
    model = FakeEmbeddingModel(vectors)
    similarity = Dataset.from_dict({
        "sentence1": ["x", "x", "x"],
        "sentence2": ["x2", "near", "far"],
        "score": [1.0, 0.6, 0.0],
    })
    similarity_report = evaluate_embedding(model, similarity, "similarity")
    assert similarity_report["dimensions"]["full"]["spearman"] == pytest.approx(1.0)

    duplicate = Dataset.from_dict({
        "sentence1": ["x", "x"],
        "sentence2": ["x2", "far"],
        "label": [1, 0],
    })
    duplicate_report = evaluate_embedding(model, duplicate, "duplicate")
    assert duplicate_report["dimensions"]["full"]["f1"] == 1.0

    classes = Dataset.from_dict({
        "text": ["a1", "a2", "b1", "b2"],
        "label": [0, 0, 1, 1],
    })
    class_report = evaluate_embedding(model, classes, "class-aware", knn_k=1)
    assert class_report["dimensions"]["full"]["knn_accuracy"] == 1.0
    # With two rows per class, the default k=5 used to let the other class
    # outvote the single same-class neighbour, scoring 0 by construction.
    capped = evaluate_embedding(model, classes, "class-aware")["dimensions"]["full"]
    assert capped["knn_k"] == 1.0
    assert capped["knn_accuracy"] == 1.0


def _duplicate_fixture():
    cosines = {"p95": 0.95, "p70": 0.7, "n60": 0.6, "n20": 0.2}
    model = FakeEmbeddingModel({"x": [1, 0], **{k: _unit(v) for k, v in cosines.items()}})
    dataset = Dataset.from_dict({
        "sentence1": ["x"] * 4,
        "sentence2": list(cosines),
        "label": [1, 1, 0, 0],
    })
    return model, dataset


def test_duplicate_threshold_is_configurable_and_best_f1_is_reported():
    model, dataset = _duplicate_fixture()
    default = evaluate_embedding(model, dataset, "duplicate")["dimensions"]["full"]
    assert default["threshold"] == 0.5
    assert default["f1"] == pytest.approx(0.8)
    assert default["best_threshold"] == pytest.approx(0.7)
    assert default["best_f1"] == 1.0
    strict = evaluate_embedding(
        model, dataset, "duplicate", duplicate_threshold=0.9
    )["dimensions"]["full"]
    assert strict["f1"] == pytest.approx(2 / 3)

    trainer = UnslothEmbeddingTrainer(
        EmbeddingConfig(task="duplicate", duplicate_threshold=0.65), model=model
    )
    trainer.prepare_data(dataset, dataset.select(range(4)))
    report = trainer.evaluate()
    assert report["dimensions"]["full"]["threshold"] == 0.65
    assert report["dimensions"]["full"]["f1"] == 1.0
    with pytest.raises(ValueError, match="duplicate_threshold"):
        EmbeddingConfig(duplicate_threshold=1.5)


# --- Encoding ---------------------------------------------------------------


def test_encode_propagates_type_errors_raised_inside_the_model():
    class BrokenModel:
        def encode(self, texts, truncate_dim=None, **kwargs):
            raise TypeError("bug inside the model")

    dataset = Dataset.from_dict({"text": ["a", "b"], "label": [0, 1]})
    with pytest.raises(TypeError, match="bug inside the model"):
        evaluate_embedding(BrokenModel(), dataset, "class_aware", dimensions=(2,))


def test_encode_truncates_locally_only_when_truncate_dim_is_unsupported():
    calls = []

    class NoTruncateModel:
        def encode(self, texts, batch_size, convert_to_numpy, show_progress_bar):
            calls.append(len(texts))
            return np.eye(4)[: len(texts)]

    dataset = Dataset.from_dict({"text": ["a", "b", "c"], "label": [0, 1, 1]})
    report = evaluate_embedding(NoTruncateModel(), dataset, "class_aware", dimensions=(2,))
    assert set(report["dimensions"]) == {"2"}
    assert calls == [3]
    with pytest.raises(ValueError, match="exceeds embedding size"):
        evaluate_embedding(NoTruncateModel(), dataset, "class_aware", dimensions=(8,))


def test_collapse_average_cosine_matches_pairwise_definition():
    from aligntune.eval.metrics.embedding import collapse_metrics

    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(50, 16))
    vectors[7] = 0.0
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-300)
    pairwise = unit @ unit.T
    expected = (pairwise.sum() - np.trace(pairwise)) / (50 * 49)
    assert collapse_metrics(vectors)["average_cosine_similarity"] == pytest.approx(expected, abs=1e-12)
    assert collapse_metrics(np.ones((5, 4)))["average_cosine_similarity"] == pytest.approx(1.0)
    assert collapse_metrics(np.eye(4))["average_cosine_similarity"] == pytest.approx(0.0)


def test_symmetric_tasks_encode_with_the_registered_task_prompt():
    class PromptedModel:
        def __init__(self, prompts):
            self.prompts = prompts
            self.prompt_names = []

        def encode(self, texts, prompt_name=None, **kwargs):
            self.prompt_names.append(prompt_name)
            return np.eye(4)[: len(texts)] + 0.1

    pairs = Dataset.from_dict({
        "sentence1": ["a", "b"], "sentence2": ["c", "d"], "score": [1.0, 0.0], "label": [1, 0],
    })
    classes = Dataset.from_dict({"text": ["a", "b", "c"], "label": [0, 1, 1]})
    for task, data in (("similarity", pairs), ("duplicate", pairs), ("class_aware", classes)):
        model = PromptedModel({task: "task prompt: "})
        evaluate_embedding(model, data.select_columns(
            ["sentence1", "sentence2", "score" if task == "similarity" else "label"]
        ) if task != "class_aware" else data, task)
        assert set(model.prompt_names) == {task}
    # Models without a registered task prompt are encoded exactly as before.
    plain = PromptedModel({})
    evaluate_embedding(plain, classes, "class_aware")
    assert set(plain.prompt_names) == {None}


# --- Trainer evaluation flow -------------------------------------------------


def _retrieval_data():
    train = Dataset.from_dict({
        "query": ["red apple", "blue sky", "green grass", "apple fruit"],
        "positive": ["apple fruit", "sky blue", "grass green", "red apple"],
    })
    held_out = Dataset.from_dict({
        "query": ["red fruit", "blue grass", "green sky"],
        "positive": ["apple red", "grass blue", "sky green"],
    })
    return train, held_out


def test_evaluate_requires_eval_split_unless_train_eval_is_opted_in():
    vectors = {text: np.random.default_rng(len(text)).normal(size=4) for text in (
        "red apple", "blue sky", "green grass", "apple fruit",
        "sky blue", "grass green", "red fruit", "blue grass", "green sky",
        "apple red", "grass blue", "sky green",
    )}
    train, held_out = _retrieval_data()
    trainer = UnslothEmbeddingTrainer(EmbeddingConfig(), model=FakeEmbeddingModel(vectors))
    with pytest.raises(ValueError, match="Nothing to evaluate"):
        trainer.evaluate()

    trainer.prepare_data(train)
    with pytest.raises(ValueError, match="No eval dataset"):
        trainer.evaluate()
    with pytest.raises(ValueError, match="training split"):
        trainer.evaluate(dataset=train)
    with pytest.warns(UserWarning, match="training split"):
        assert trainer.evaluate(allow_train_eval=True)["split"] == "train"
    assert trainer.evaluate(dataset=held_out)["split"] == "custom"

    trainer.config.allow_train_eval = True
    with pytest.warns(UserWarning):
        assert trainer.evaluate()["split"] == "train"

    trainer.prepare_data(train, held_out)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert trainer.evaluate()["split"] == "eval"
    with pytest.raises(ValueError, match="missing columns"):
        trainer.evaluate(dataset=Dataset.from_dict({"query": ["red apple"]}))


def test_train_captures_baseline_and_comparison_report(tmp_path):
    train, held_out = _retrieval_data()
    config = EmbeddingConfig(
        model_id="local-tiny", output_dir=str(tmp_path / "output"),
        max_seq_length=8, batch_size=2, max_steps=1, use_lora=False,
        learning_rate=1e-2, matryoshka_dims=(8, 4),
        query_prompt="query: ", doc_prompt="document: ",
        extra_training_args={"use_cpu": True, "disable_tqdm": True},
    )
    trainer = UnslothEmbeddingTrainer(config, model=_tiny_model(tmp_path))
    trainer.prepare_data(train, held_out)
    trainer.train()

    baseline = trainer.baseline_report
    assert baseline["split"] == "eval"
    assert set(baseline["dimensions"]) == {"8", "4"}
    comparison = trainer.comparison_report()
    assert comparison["before"] is baseline
    assert comparison["split"] == "eval"
    assert comparison["run"]["training_time_seconds"] >= 0
    for dimension, metrics in comparison["delta"].items():
        for name, value in metrics.items():
            after = comparison["after"]["dimensions"][dimension][name]
            assert value == pytest.approx(after - baseline["dimensions"][dimension][name])

    config.eval_baseline = False
    skipped = UnslothEmbeddingTrainer(config, model=_tiny_model(tmp_path / "second"))
    skipped.prepare_data(train, held_out)
    skipped.train()
    assert skipped.baseline_report is None
    with pytest.raises(RuntimeError, match="No baseline report"):
        skipped.comparison_report()


def test_before_after_and_run_monitor():
    model = FakeEmbeddingModel({"x": [1, 0], "y": [1, 0]})
    dataset = Dataset.from_dict({
        "sentence1": ["x", "x"],
        "sentence2": ["x", "y"],
        "label": [1, 1],
    })
    comparison = compare_embedding_models(model, model, dataset, "duplicate")
    assert all(value == 0 for value in comparison["delta"]["full"].values())
    with EmbeddingRunMonitor() as monitor:
        sum(range(100))
    assert monitor.metrics()["training_time_seconds"] >= 0
    assert "peak_gpu_vram_bytes" in monitor.metrics()


def test_run_monitor_reports_none_unless_memory_was_measured(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for device in (None, "cpu"):
        with EmbeddingRunMonitor(device=device) as monitor:
            monitor.sample()  # no-op off MPS
        metrics = monitor.metrics()
        assert metrics["peak_gpu_vram_allocated_bytes"] is None
        assert metrics["peak_gpu_vram_reserved_bytes"] is None
        assert metrics["peak_gpu_vram_bytes"] is None

    readings = iter([(100, 1000), (300, 900), (200, 2000)])
    current = {}

    def advance():
        current["value"] = next(readings)

    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: current["value"][0])
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: current["value"][1])
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    with EmbeddingRunMonitor(device="mps:0") as monitor:
        advance(); monitor.sample()
        advance(); monitor.sample()
        advance()  # the exit sample sees the last reading
    metrics = monitor.metrics()
    assert metrics["peak_gpu_vram_allocated_bytes"] == 300
    assert metrics["peak_gpu_vram_reserved_bytes"] == 2000
    assert metrics["peak_gpu_vram_bytes"] == 300

    # An "mps" device string on a host without the MPS backend (Linux/Windows
    # CI) is not measurable: the monitor must report None, not raise.
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    def no_mps_backend():
        raise RuntimeError("Cannot execute getCurrentAllocatedMemory() without MPS backend.")

    monkeypatch.setattr(torch.mps, "current_allocated_memory", no_mps_backend)
    with EmbeddingRunMonitor(device="mps:0") as monitor:
        monitor.sample()
    assert monitor.metrics()["peak_gpu_vram_allocated_bytes"] is None


# --- Optional MTEB ------------------------------------------------------------


def test_run_mteb_uses_v2_api(monkeypatch):
    calls = {}
    fake = types.ModuleType("mteb")
    fake.get_tasks = lambda tasks: calls.setdefault("tasks", tasks) or tasks
    fake.ResultCache = lambda path: ("cache", path)

    def evaluate(model, tasks, **kwargs):
        calls["evaluate"] = (model, tasks, kwargs)
        return "results"

    fake.evaluate = evaluate
    fake.MTEB = lambda **kwargs: pytest.fail("deprecated mteb.MTEB used")
    monkeypatch.setitem(sys.modules, "mteb", fake)
    assert run_mteb("model", ("STSBenchmark",), output_folder="out") == "results"
    assert calls["tasks"] == ["STSBenchmark"]
    assert calls["evaluate"] == ("model", ["STSBenchmark"], {"cache": ("cache", "out")})


def test_run_mteb_legacy_api_and_missing_dependency(monkeypatch):
    class Benchmark:
        def __init__(self, tasks):
            self.tasks = tasks

        def run(self, model, output_folder=None):
            return (self.tasks, model, output_folder)

    legacy = types.ModuleType("mteb")
    legacy.MTEB = Benchmark
    monkeypatch.setitem(sys.modules, "mteb", legacy)
    assert run_mteb("model", ["Banking77"]) == (["Banking77"], "model", None)

    monkeypatch.setitem(sys.modules, "mteb", None)
    with pytest.raises(ImportError, match="pip install mteb"):
        run_mteb("model", ["Banking77"])


# --- Export -------------------------------------------------------------------


def test_checkpoint_export_reloads_and_embeds_with_provenance(tmp_path):
    from sentence_transformers import SentenceTransformer

    model = _tiny_model(tmp_path)
    destination = tmp_path / "export"
    manager = CheckpointManager(tmp_path / "checkpoints")
    provenance = build_provenance("embedding_finetune", base_model="local-tiny-model")
    exported = manager.export_checkpoint(
        "unused",
        destination,
        model=model,
        provenance=provenance,
    )
    reloaded = SentenceTransformer(exported)
    assert reloaded.encode(["red apple"]).shape == (1, 8)
    record = json.loads((Path(destination) / "lexsi_provenance.json").read_text(encoding="utf-8"))
    assert record["schema"] == "lexsi.provenance/1"
    assert record["method"] == "embedding_finetune"
