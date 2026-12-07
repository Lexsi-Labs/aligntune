"""Task metrics and collapse monitors for embedding models."""

from __future__ import annotations

import inspect
import math
from collections import Counter
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from aligntune.core.embedding.monitoring import EmbeddingRunMonitor  # noqa: F401 (re-export)


EMBEDDING_TASKS = ("retrieval", "similarity", "duplicate", "class_aware")

_REQUIRED_COLUMNS = {
    "retrieval": ("query", "positive"),
    "similarity": ("sentence1", "sentence2", "score"),
    "duplicate": ("sentence1", "sentence2", "label"),
    "class_aware": ("text", "label"),
}


def evaluate_embedding(
    model: Any,
    dataset: Any,
    task: str,
    *,
    dimensions: Sequence[int] | None = None,
    batch_size: int = 32,
    duplicate_threshold: float = 0.5,
    knn_k: int = 5,
) -> dict[str, Any]:
    """Evaluate one canonical embedding dataset at every requested dimension.

    Retrieval ranks each unique query against a deduplicated corpus built from
    the ``positive`` column plus any ``negative`` column documents, which act
    as distractors. A document's identity is its exact text, so queries that
    share a positive are all scored against the same corpus entry.
    """

    task = _normalize_task(task)
    if task not in EMBEDDING_TASKS:
        raise ValueError(f"Unknown embedding task {task!r}; expected {EMBEDDING_TASKS}")
    if _is_sparse_encoder(model):
        # Sparse vectors are scored by dot product without a dense copy of the
        # vocabulary-size matrix; cosine, truncation and SVD do not apply.
        if dimensions:
            raise ValueError("dimensions (Matryoshka truncation) do not apply to sparse encoders")
        from .sparse_embedding import evaluate_sparse_embedding

        return evaluate_sparse_embedding(model, dataset, task, batch_size=batch_size)
    if dataset is None or not len(dataset):
        raise ValueError("Embedding evaluation dataset is empty")
    columns = getattr(dataset, "column_names", None)
    if columns is not None:
        missing = [name for name in _REQUIRED_COLUMNS[task] if name not in columns]
        if missing:
            raise ValueError(f"{task} evaluation dataset is missing columns {missing}")
    if batch_size <= 0 or knn_k <= 0:
        raise ValueError("batch_size and knn_k must be positive")

    requested: Iterable[int | None] = dimensions or (None,)
    results: dict[str, dict[str, float]] = {}
    for dimension in requested:
        if dimension is not None and dimension <= 0:
            raise ValueError("Evaluation dimensions must be positive")
        if task == "retrieval":
            metrics, monitored = _retrieval(model, dataset, dimension, batch_size)
        elif task == "similarity":
            metrics, monitored = _similarity(model, dataset, dimension, batch_size)
        elif task == "duplicate":
            metrics, monitored = _duplicate(
                model, dataset, dimension, batch_size, duplicate_threshold
            )
        else:
            metrics, monitored = _class_aware(
                model, dataset, dimension, batch_size, knn_k
            )
        metrics.update(collapse_metrics(monitored))
        results["full" if dimension is None else str(dimension)] = metrics
    return {"task": task, "dimensions": results}


def compare_embedding_models(
    before_model: Any,
    after_model: Any,
    dataset: Any,
    task: str,
    **kwargs: Any,
) -> dict[str, Any]:
    """Return before, after, and numeric deltas using the same evaluation inputs."""

    before = evaluate_embedding(before_model, dataset, task, **kwargs)
    after = evaluate_embedding(after_model, dataset, task, **kwargs)
    return compare_reports(before, after)


def compare_reports(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Combine two ``evaluate_embedding`` reports into before/after/delta."""

    if before["task"] != after["task"]:
        raise ValueError("Cannot compare reports from different tasks")
    if set(before["dimensions"]) != set(after["dimensions"]):
        raise ValueError("Cannot compare reports evaluated at different dimensions")
    delta = {
        dimension: {
            name: after["dimensions"][dimension][name] - value
            for name, value in metrics.items()
        }
        for dimension, metrics in before["dimensions"].items()
    }
    return {"task": before["task"], "before": before, "after": after, "delta": delta}


def _is_sparse_encoder(model: Any) -> bool:
    try:
        from sentence_transformers import SparseEncoder
    except ImportError:  # sentence-transformers < 5 has no sparse encoders
        return False
    return isinstance(model, SparseEncoder)


def collapse_metrics(embeddings: Any) -> dict[str, float]:
    """Measure average pairwise cosine and effective matrix rank."""

    vectors = _normalize(np.asarray(embeddings, dtype=np.float64))
    if vectors.ndim != 2 or not len(vectors):
        raise ValueError("embeddings must be a nonempty 2D array")
    if len(vectors) == 1:
        average_cosine = 0.0
    else:
        # Sum of off-diagonal dot products without the n x n matrix:
        # ||sum_i v_i||^2 - sum_i ||v_i||^2, so memory stays O(n * d).
        total_vector = vectors.sum(axis=0)
        off_diagonal = float(total_vector @ total_vector) - float(np.einsum("ij,ij->", vectors, vectors))
        average_cosine = off_diagonal / (len(vectors) * (len(vectors) - 1))
    singular_values = np.linalg.svd(vectors, compute_uv=False)
    total = float(singular_values.sum())
    if total == 0:
        effective_rank = 0.0
    else:
        probabilities = singular_values[singular_values > 0] / total
        effective_rank = float(np.exp(-(probabilities * np.log(probabilities)).sum()))
    return {
        "average_cosine_similarity": average_cosine,
        "effective_rank": effective_rank,
    }


def compare_served_vectors(
    source: Any,
    served_vectors: Any,
    texts: Sequence[str] | None = None,
    *,
    role: str,
    dimension: int | None = None,
    threshold: float = 0.999,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Compare a server's vectors with the source model's for the same texts.

    ``source`` is the reference model (encoded here with ``encode_query`` /
    ``encode_document`` for ``role``, so its prompts apply) or an array of
    reference vectors. ``served_vectors`` came from the server for the same
    texts, with the caller's prompts. With ``dimension`` both sides are cut
    to the first ``dimension`` values (Matryoshka) and re-normalised.
    Returns min/mean cosine, the worst row and the max absolute difference
    of the normalised vectors; ``passed`` is ``min_cosine >= threshold``.
    """

    served = np.asarray(served_vectors, dtype=np.float64)
    if hasattr(source, "encode"):
        if texts is None:
            raise ValueError("texts are required when source is a model")
        reference = _encode(source, list(texts), role, None, batch_size)
    else:
        reference = np.asarray(source, dtype=np.float64)
    if served.ndim != 2 or reference.ndim != 2 or not len(served):
        raise ValueError("source and served vectors must be nonempty 2D arrays")
    if texts is not None and len(texts) != len(served):
        raise ValueError(f"{len(served)} served vectors for {len(texts)} texts")
    if reference.shape != served.shape:
        raise ValueError(
            f"Served vectors have shape {served.shape}, the source {reference.shape}"
        )
    if dimension is not None:
        if not 0 < dimension <= served.shape[1]:
            raise ValueError(f"dimension must be in 1..{served.shape[1]}")
        reference, served = reference[:, :dimension], served[:, :dimension]
    left, right = _normalize(reference), _normalize(served)
    cosines = (left * right).sum(axis=1)
    worst = int(np.argmin(cosines))
    return {
        "role": role,
        "count": int(len(cosines)),
        "dimension": int(served.shape[1]),
        "min_cosine": float(cosines[worst]),
        "mean_cosine": float(cosines.mean()),
        "worst_index": worst,
        "max_abs_diff": float(np.abs(left - right).max()),
        "threshold": float(threshold),
        "passed": bool(cosines[worst] >= threshold),
    }


def run_mteb(
    model: Any,
    tasks: Sequence[str],
    *,
    output_folder: str | None = None,
    **run_kwargs: Any,
) -> Any:
    """Run optional MTEB tasks without making MTEB a core dependency.

    Uses the MTEB 2.x ``get_tasks`` + ``evaluate`` API. Releases without
    ``mteb.evaluate`` (1.x) use the legacy ``MTEB(...).run`` entry point.
    """

    try:
        import mteb
    except ImportError as exc:
        raise ImportError("Optional MTEB evaluation requires `pip install mteb`") from exc
    if hasattr(mteb, "evaluate"):
        if output_folder is not None:
            run_kwargs["cache"] = mteb.ResultCache(output_folder)
        return mteb.evaluate(model, tasks=mteb.get_tasks(tasks=list(tasks)), **run_kwargs)
    benchmark = mteb.MTEB(tasks=list(tasks))
    return benchmark.run(model, output_folder=output_folder, **run_kwargs)


def _retrieval(model: Any, dataset: Any, dimension: int | None, batch_size: int):
    corpus: dict[str, int] = {}
    relevant: dict[str, set[int]] = {}
    for query, positive in zip(dataset["query"], dataset["positive"]):
        doc_id = corpus.setdefault(positive, len(corpus))
        relevant.setdefault(query, set()).add(doc_id)
    columns = getattr(dataset, "column_names", None) or ()
    if "negative" in columns:
        for negative in dataset["negative"]:
            for text in [negative] if isinstance(negative, str) else negative or ():
                corpus.setdefault(text, len(corpus))

    queries = list(relevant)
    query_vectors = _encode(model, queries, "query", dimension, batch_size)
    document_vectors = _encode(model, list(corpus), "document", dimension, batch_size)
    scores = _normalize(query_vectors) @ _normalize(document_vectors).T
    recall_1, recall_10, reciprocal_ranks = [], [], []
    for query, row in zip(queries, scores):
        order = np.argsort(-row, kind="stable")
        hits = np.isin(order, list(relevant[query]))
        first = int(np.argmax(hits)) + 1
        recall_1.append(hits[:1].sum() / len(relevant[query]))
        recall_10.append(hits[:10].sum() / len(relevant[query]))
        reciprocal_ranks.append(1.0 / first if first <= 10 else 0.0)
    metrics = {
        "recall_at_1": float(np.mean(recall_1)),
        "recall_at_10": float(np.mean(recall_10)),
        "mrr_at_10": float(np.mean(reciprocal_ranks)),
    }
    return metrics, np.concatenate([query_vectors, document_vectors])


def _similarity(model: Any, dataset: Any, dimension: int | None, batch_size: int):
    left = _encode(model, list(dataset["sentence1"]), "similarity", dimension, batch_size)
    right = _encode(model, list(dataset["sentence2"]), "similarity", dimension, batch_size)
    predicted = (_normalize(left) * _normalize(right)).sum(axis=1)
    metrics = {
        "spearman": _spearman(predicted, np.asarray(dataset["score"], dtype=float))
    }
    return metrics, np.concatenate([left, right])


def _duplicate(
    model: Any,
    dataset: Any,
    dimension: int | None,
    batch_size: int,
    threshold: float,
):
    left = _encode(model, list(dataset["sentence1"]), "duplicate", dimension, batch_size)
    right = _encode(model, list(dataset["sentence2"]), "duplicate", dimension, batch_size)
    scores = (_normalize(left) * _normalize(right)).sum(axis=1)
    labels = np.asarray(dataset["label"], dtype=int)
    precision, recall, f1 = _precision_recall_f1(scores >= threshold, labels)
    best_threshold, best_f1 = _best_f1_threshold(scores, labels)
    metrics = {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "best_threshold": best_threshold,
        "best_f1": best_f1,
    }
    return metrics, np.concatenate([left, right])


def _precision_recall_f1(predicted: np.ndarray, labels: np.ndarray):
    true_positive = int((predicted & (labels == 1)).sum())
    false_positive = int((predicted & (labels == 0)).sum())
    false_negative = int((~predicted & (labels == 1)).sum())
    precision = _safe_divide(true_positive, true_positive + false_positive)
    recall = _safe_divide(true_positive, true_positive + false_negative)
    return precision, recall, _safe_divide(2 * precision * recall, precision + recall)


def _best_f1_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Return the cosine cut-off (``score >= t``) that maximises F1 on this set."""

    order = np.argsort(-scores, kind="stable")
    ordered, hits = scores[order], labels[order] == 1
    true_positive = np.cumsum(hits)
    predicted = np.arange(1, len(hits) + 1)
    positives = max(int(hits.sum()), 1)
    f1 = 2 * true_positive / (predicted + positives)
    # Only a cut at the end of a tie group corresponds to a real threshold.
    valid = np.append(ordered[1:] != ordered[:-1], True)
    best = int(np.flatnonzero(valid)[np.argmax(f1[valid])])
    return float(ordered[best]), float(f1[best])


def _class_aware(
    model: Any,
    dataset: Any,
    dimension: int | None,
    batch_size: int,
    knn_k: int,
):
    vectors = _encode(model, list(dataset["text"]), "class_aware", dimension, batch_size)
    labels = np.asarray(dataset["label"], dtype=int)
    if len(vectors) < 2:
        raise ValueError("class-aware kNN evaluation requires at least two rows")
    similarities = _normalize(vectors) @ _normalize(vectors).T
    np.fill_diagonal(similarities, -math.inf)
    # Leave-one-out leaves each row only (class size - 1) same-class neighbours;
    # a larger k lets other classes win the vote by construction on small data.
    smallest_class = min(Counter(labels.tolist()).values())
    k = max(1, min(knn_k, len(vectors) - 1, smallest_class - 1))
    predictions = []
    for row in similarities:
        neighbors = np.argsort(-row, kind="stable")[:k]
        counts = Counter(int(labels[index]) for index in neighbors)
        predictions.append(min(counts, key=lambda label: (-counts[label], label)))
    accuracy = float(np.mean(np.asarray(predictions) == labels))
    return {"knn_accuracy": accuracy, "knn_k": float(k)}, vectors


def _encode(
    model: Any,
    texts: list[str],
    role: str,
    dimension: int | None,
    batch_size: int,
) -> np.ndarray:
    method = getattr(
        model,
        "encode_query" if role == "query" else "encode_document" if role == "document" else "encode",
        None,
    )
    if method is None:
        method = model.encode
    kwargs = {
        "batch_size": batch_size,
        "convert_to_numpy": True,
        "show_progress_bar": False,
    }
    # Symmetric tasks use the prompt registered under the task name (the trainer
    # registers the prompt it trained with), so evaluation matches training.
    prompts = getattr(model, "prompts", None)
    if (
        role not in ("query", "document")
        and isinstance(prompts, dict)
        and role in prompts
        and _accepts_keyword(method, "prompt_name")
    ):
        kwargs["prompt_name"] = role
    native_truncation = dimension is not None and _accepts_keyword(method, "truncate_dim")
    if native_truncation:
        kwargs["truncate_dim"] = dimension
    vectors = np.asarray(method(texts, **kwargs), dtype=np.float64)
    if dimension is not None:
        if vectors.shape[-1] < dimension:
            raise ValueError(
                f"Requested dimension {dimension} exceeds embedding size {vectors.shape[-1]}"
            )
        vectors = vectors[:, :dimension]
    return vectors


def _accepts_keyword(function: Callable[..., Any], name: str) -> bool:
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        # Uninspectable callables (C extensions) are assumed to follow the ST API.
        return True
    return any(
        parameter.name == name or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, np.finfo(np.float64).eps)


def _safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError(
            "Spearman correlation requires equally sized inputs with at least two rows"
        )
    left_rank = _rankdata(left)
    right_rank = _rankdata(right)
    if np.std(left_rank) == 0 or np.std(right_rank) == 0:
        return 0.0
    return float(np.corrcoef(left_rank, right_rank)[0, 1])


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0 + 1.0
        start = end
    return ranks


def _normalize_task(task: str) -> str:
    return task.lower().replace("-", "_")
