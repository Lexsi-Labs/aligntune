"""Retrieval metrics and sparsity monitors for sparse (SPLADE-style) encoders.

Sparse vectors live in vocabulary space (about 30k dimensions, a few hundred
non-zero), are scored with a dot product and are served from an inverted
index, so the dense helpers (cosine, Matryoshka truncation, SVD-based
effective rank) do not apply. The report has the same shape as
``evaluate_embedding`` (``{"task", "dimensions": {"full": {...}}}``), so
``compare_reports`` works on it unchanged, plus per-query scores so that a
paired significance test can be run on two reports of the same dataset.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Any, Sequence

import numpy as np

# int32 term id + float32 weight per posting, as in a plain inverted index.
POSTING_BYTES = 8
HEADLINE = "ndcg_at_10"
_QUERY_CHUNK = 64


def evaluate_sparse_embedding(
    model: Any,
    dataset: Any,
    task: str = "retrieval",
    *,
    batch_size: int = 32,
    max_active_dims: int | None = None,
) -> dict[str, Any]:
    """Pair-level retrieval metrics plus sparsity for a sparse encoder.

    The corpus is built exactly as in ``evaluate_embedding``: deduplicated
    ``positive`` texts plus any ``negative`` texts as distractors, and rows
    sharing a query are merged.
    """

    if task.lower().replace("-", "_") != "retrieval":
        raise ValueError("Sparse evaluation supports task='retrieval' only")
    if dataset is None or not len(dataset):
        raise ValueError("Embedding evaluation dataset is empty")
    columns = getattr(dataset, "column_names", None) or ()
    missing = [name for name in ("query", "positive") if name not in columns]
    if missing:
        raise ValueError(f"retrieval evaluation dataset is missing columns {missing}")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    corpus: dict[str, int] = {}
    relevant: dict[str, set[int]] = {}
    for query, positive in zip(dataset["query"], dataset["positive"]):
        relevant.setdefault(query, set()).add(corpus.setdefault(positive, len(corpus)))
    if "negative" in columns:
        for negative in dataset["negative"]:
            for text in [negative] if isinstance(negative, str) else negative or ():
                corpus.setdefault(text, len(corpus))

    queries = list(relevant)
    query_vectors = encode_sparse(model, queries, "query", batch_size, max_active_dims)
    document_vectors = encode_sparse(model, list(corpus), "document", batch_size, max_active_dims)
    per_query = sparse_retrieval_metrics(
        query_vectors, document_vectors, [relevant[query] for query in queries],
        similarity=getattr(model, "similarity_fn_name", None) or "dot",
    )
    metrics = {name: float(values.mean()) for name, values in per_query.items()}
    metrics.update(sparsity_metrics(query_vectors, document_vectors))
    if metrics["query_empty_vectors"]:
        warnings.warn(
            f"{int(metrics['query_empty_vectors'])} of {len(queries)} queries encode to an "
            "all-zero sparse vector, score every document 0 and rank their relevant documents "
            "last; the regularizer weights may be too high",
            UserWarning,
            stacklevel=2,
        )
    if metrics["document_empty_vectors"]:
        warnings.warn(
            f"{int(metrics['document_empty_vectors'])} of {len(corpus)} documents encode to an "
            "all-zero sparse vector and can never be retrieved; the regularizer weights may be "
            "too high",
            UserWarning,
            stacklevel=2,
        )
    return {
        "task": "retrieval",
        "modality": "sparse",
        "dimensions": {"full": metrics},
        "per_query": {"full": {name: values.tolist() for name, values in per_query.items()}},
    }


def encode_sparse(
    model: Any,
    texts: list[str],
    role: str,
    batch_size: int = 32,
    max_active_dims: int | None = None,
) -> Any:
    """Encode with ``encode_query``/``encode_document`` into a CPU torch tensor.

    SparseEncoder returns a sparse COO tensor; dense tensors or arrays (test
    doubles) are accepted as they are.
    """
    import torch

    method = getattr(model, "encode_query" if role == "query" else "encode_document", None)
    method = method or model.encode
    kwargs: dict[str, Any] = {"batch_size": batch_size, "show_progress_bar": False}
    optional = {"convert_to_tensor": True, "convert_to_sparse_tensor": True}
    if max_active_dims is not None:
        optional["max_active_dims"] = max_active_dims
    kwargs.update({name: value for name, value in optional.items() if _accepts(method, name)})
    vectors = method(texts, **kwargs)
    if not isinstance(vectors, torch.Tensor):
        vectors = torch.as_tensor(np.asarray(vectors, dtype=np.float32))
    vectors = vectors.detach().cpu()
    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise ValueError(f"Expected {len(texts)} sparse vectors, got shape {tuple(vectors.shape)}")
    return vectors.coalesce() if vectors.is_sparse else vectors


def sparse_retrieval_metrics(
    query_vectors: Any,
    document_vectors: Any,
    relevant: Sequence[set[int]],
    *,
    similarity: str = "dot",
) -> dict[str, np.ndarray]:
    """Per-query nDCG@10, MRR@10 and Recall@1/10/100 (binary relevance).

    ``relevant[i]`` holds the document indices relevant to query ``i``. Scores
    are computed against every document (no index pruning). On a tie a relevant
    document ranks below the irrelevant ones (the worst case), so ties never
    raise a score: the corpus is built in query order, and corpus order would
    rank the first queries' positives first whenever scores tie (e.g. an
    all-zero query vector). A document scoring 0 is not retrieved by an
    inverted index anyway.
    """
    import torch

    if similarity not in ("dot", "cosine"):
        raise ValueError(f"Sparse evaluation supports dot or cosine similarity, not {similarity!r}")
    if len(relevant) != query_vectors.shape[0]:
        raise ValueError("relevant must have one entry per query")
    documents = document_vectors.to(torch.float32)
    queries = query_vectors.to(torch.float32)
    if similarity == "cosine":
        documents, queries = _unit(documents), _unit(queries)
    out: dict[str, list[float]] = {
        "ndcg_at_10": [], "mrr_at_10": [], "recall_at_1": [], "recall_at_10": [], "recall_at_100": [],
    }
    for start in range(0, queries.shape[0], _QUERY_CHUNK):
        # Only a block of queries is made dense; (docs x vocab) @ (vocab x block)
        # keeps the document side sparse.
        chunk = _dense_rows(queries, start, start + _QUERY_CHUNK)
        scores = (torch.sparse.mm(documents, chunk.T) if documents.is_sparse else documents @ chunk.T).T
        for row, wanted in zip(scores.numpy().astype(np.float64), relevant[start:start + _QUERY_CHUNK]):
            if not wanted:
                raise ValueError("Every query needs at least one relevant document")
            is_relevant = np.zeros(len(row), dtype=bool)
            is_relevant[list(wanted)] = True
            # Sort by score, then irrelevant before relevant, then corpus order.
            order = np.lexsort((is_relevant, -row))[:100]
            hits = np.isin(order, list(wanted)).astype(float)
            gains = hits[:10] / np.log2(np.arange(2, 2 + len(hits[:10])))
            ideal = (1.0 / np.log2(np.arange(2, 2 + min(len(wanted), 10)))).sum()
            first = np.flatnonzero(hits[:10])
            out["ndcg_at_10"].append(gains.sum() / ideal)
            out["mrr_at_10"].append(1.0 / (first[0] + 1) if len(first) else 0.0)
            for k in (1, 10, 100):
                out[f"recall_at_{k}"].append(hits[:k].sum() / len(wanted))
    return {name: np.asarray(values) for name, values in out.items()}


def sparsity_metrics(query_vectors: Any, document_vectors: Any) -> dict[str, float]:
    """Average non-zero terms, sparsity ratio, all-zero vectors and index size.

    ``sparsity_ratio`` is the fraction of zero entries over every query and
    document vector together; the per-side ratios are reported as well.

    ``estimated_index_bytes`` is the posting payload of the evaluated
    documents (``POSTING_BYTES`` per non-zero term); real engines add
    compression and per-term overhead, so compare it across models rather
    than read it as an absolute size.
    """
    query_counts = _active_counts(query_vectors)
    document_counts = _active_counts(document_vectors)
    vocabulary = int(document_vectors.shape[1])
    postings = int(document_counts.sum())
    every = np.concatenate([query_counts, document_counts])
    return {
        "query_active_dims": float(query_counts.mean()),
        "document_active_dims": float(document_counts.mean()),
        "sparsity_ratio": 1.0 - float(every.mean()) / vocabulary,
        "query_sparsity_ratio": 1.0 - float(query_counts.mean()) / vocabulary,
        "document_sparsity_ratio": 1.0 - float(document_counts.mean()) / vocabulary,
        "query_empty_vectors": float((query_counts == 0).sum()),
        "document_empty_vectors": float((document_counts == 0).sum()),
        "query_empty_fraction": float((query_counts == 0).mean()),
        "document_empty_fraction": float((document_counts == 0).mean()),
        "estimated_index_bytes": float(postings * POSTING_BYTES),
        "index_bytes_per_document": float(postings * POSTING_BYTES / max(len(document_counts), 1)),
    }


def _active_counts(vectors: Any) -> np.ndarray:
    import torch

    if vectors.is_sparse:
        vectors = vectors.coalesce()
        rows = vectors.indices()[0][vectors.values() != 0]
        return torch.bincount(rows, minlength=vectors.shape[0]).numpy()
    return (vectors != 0).sum(dim=1).numpy()


def _dense_rows(vectors: Any, start: int, stop: int) -> Any:
    """Rows ``start:stop`` as a dense tensor (the rest stays sparse)."""
    import torch

    if not vectors.is_sparse:
        return vectors[start:stop]
    rows = torch.arange(start, min(stop, vectors.shape[0]))
    return vectors.index_select(0, rows).to_dense()


def _unit(vectors: Any) -> Any:
    """Rows scaled to unit length; a sparse input stays sparse."""
    import torch

    if not vectors.is_sparse:
        norms = torch.linalg.vector_norm(vectors, dim=1, keepdim=True).clamp_min(1e-12)
        return vectors / norms
    vectors = vectors.coalesce()
    rows, values = vectors.indices()[0], vectors.values()
    squares = torch.zeros(vectors.shape[0], dtype=values.dtype).index_add_(0, rows, values * values)
    norms = squares.sqrt().clamp_min(1e-12)
    return torch.sparse_coo_tensor(
        vectors.indices(), values / norms[rows], vectors.shape
    ).coalesce()


def _accepts(function: Any, name: str) -> bool:
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(
        parameter.name == name or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )
