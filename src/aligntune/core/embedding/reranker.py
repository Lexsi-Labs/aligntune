"""Reranker (cross-encoder) training: loss registration and data shapes.

A cross-encoder scores one (query, document) pair jointly and has one output.
Each loss wants its own row shape, so the trainer keeps one canonical
dataset and converts it here:

========== =========================================== =========================
loss       columns given to the loss                   label
========== =========================================== =========================
mnrl       query, positive, negative_1 .. negative_n   none
cached     query, positive, negative_1 .. negative_n   none
bce        query, document                             1 or 0
margin_mse query, positive, negative_1 .. negative_n   [teacher scores]
lambda     query, [documents]                          [1, 0, 0, ...]
========== =========================================== =========================

The canonical dataset is either listwise (``query``, ``positive``,
``negative_1`` .. ``negative_n``; a single ``negative`` column counts as
``negative_1``) or pairwise (``query``, ``document``, ``label``). Every loss is
a Sentence Transformers ``cross_encoder`` loss registered by name.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from .config import (
    DEFAULT_RERANKER_MODEL_ID,
    RERANKER_BACKEND,
    RERANKER_LOSSES,
    RERANKER_MODALITY,
    RERANKER_TASK,
    RerankerConfig,
)
from .losses import EmbeddingLossRegistry

__all__ = [
    "DEFAULT_RERANKER_MODEL_ID",
    "RERANKER_BACKEND",
    "RERANKER_LOSSES",
    "RERANKER_MODALITY",
    "RERANKER_TASK",
    "RerankerConfig",
    "check_single_label",
    "negative_columns",
    "register_reranker_losses",
    "shape_for_loss",
    "teacher_scores",
]

_NEGATIVE = re.compile(r"^negative_(\d+)$")


def _activation(name: str) -> Any:
    from torch import nn

    return nn.Sigmoid() if name == "sigmoid" else nn.Identity()


def _reranker_loss(model: Any, config: Any) -> Any:
    from sentence_transformers.cross_encoder import losses

    selected = config.loss or "mnrl"
    if selected == "mnrl":
        return losses.MultipleNegativesRankingLoss(
            model, num_negatives=config.num_negatives, scale=config.scale,
            activation_fn=_activation("sigmoid"),
        )
    if selected == "cached_mnrl":
        return losses.CachedMultipleNegativesRankingLoss(
            model, num_negatives=config.num_negatives, scale=config.scale,
            activation_fn=_activation("sigmoid"),
            mini_batch_size=config.cached_mini_batch_size,
        )
    if selected == "bce":
        import torch

        weight = config.bce_pos_weight
        return losses.BinaryCrossEntropyLoss(
            model, pos_weight=None if weight is None else torch.tensor(float(weight)),
        )
    if selected == "margin_mse":
        # Teacher margins are raw logits, so the student is compared on logits too.
        return losses.MarginMSELoss(model, activation_fn=_activation("identity"))
    if selected == "lambda":
        return losses.LambdaLoss(model)
    raise ValueError(f"reranker loss must be one of {', '.join(RERANKER_LOSSES)}")


def register_reranker_losses() -> None:
    """Register ``("reranker", "rerank")`` with the loss registry (idempotent).

    Called by the reranker trainer when it builds its loss, so importing this
    module leaves the registry as it is.
    """
    if (RERANKER_MODALITY, RERANKER_TASK) not in EmbeddingLossRegistry._builders:
        EmbeddingLossRegistry.register(RERANKER_MODALITY, RERANKER_TASK, _reranker_loss)


def check_single_label(model: Any, model_id: str) -> None:
    """Refuse a cross-encoder with more than one output label."""
    labels = getattr(model, "num_labels", None)
    if labels != 1:
        raise ValueError(
            f"{model_id} has num_labels={labels}; rerankers always have just 1 output label. "
            "A model with several labels (e.g. an NLI classifier) is not a reranker"
        )


# ----------------------------------------------------------------------- data


def negative_columns(columns: Any) -> list[str]:
    """``negative_1 .. negative_n`` (or a single ``negative``) in order."""
    numbered = sorted(
        (int(match.group(1)), name)
        for name in columns
        if (match := _NEGATIVE.match(name))
    )
    names = [name for _, name in numbered]
    if "negative" in columns:
        if names:
            raise ValueError("Use either a negative column or negative_1..negative_n, not both")
        names = ["negative"]
    return names


def is_pairwise(dataset: Any) -> bool:
    return {"query", "document", "label"}.issubset(dataset.column_names)


def shape_for_loss(
    dataset: Any,
    loss: str,
    *,
    teacher: Any = None,
    teacher_batch_size: int = 64,
) -> Any:
    """Convert a canonical reranker dataset to the columns ``loss`` expects.

    Listwise rows need ``query`` and ``positive`` (plus any negatives);
    pairwise rows need ``query``, ``document`` and ``label`` and suit ``bce``
    only. ``margin_mse`` uses an existing ``label`` column of teacher scores
    or scores the rows with ``teacher`` (a ``CrossEncoder``).
    """
    from datasets import Dataset

    columns = list(dataset.column_names)
    if is_pairwise(dataset):
        if loss != "bce":
            raise ValueError(
                f"(query, document, label) rows suit loss='bce' only; {loss!r} needs "
                "(query, positive, negative_1..negative_n) rows"
            )
        return dataset.select_columns(["query", "document", "label"])
    if not {"query", "positive"}.issubset(columns):
        raise ValueError(
            "reranker data needs (query, positive[, negative_1..negative_n]) or "
            f"(query, document, label) columns; found {columns}"
        )
    negatives = negative_columns(columns)
    text = ["query", "positive", *negatives]
    if loss in ("mnrl", "cached_mnrl"):
        return dataset.select_columns(text)
    if not negatives:
        raise ValueError(f"loss={loss!r} needs at least one negative column per row")
    rows = dataset.select_columns(text).to_dict()
    queries, positives = rows["query"], rows["positive"]
    negative_lists = list(zip(*(rows[name] for name in negatives)))
    if loss == "bce":
        pairs: dict[str, list] = {"query": [], "document": [], "label": []}
        for query, positive, negs in zip(queries, positives, negative_lists):
            for document, label in ((positive, 1), *((neg, 0) for neg in negs)):
                pairs["query"].append(query)
                pairs["document"].append(document)
                pairs["label"].append(label)
        return Dataset.from_dict(pairs)
    if loss == "lambda":
        return Dataset.from_dict({
            "query": queries,
            "docs": [[positive, *negs] for positive, negs in zip(positives, negative_lists)],
            "labels": [[1] + [0] * len(negs) for negs in negative_lists],
        })
    if loss == "margin_mse":
        shaped = dataset.select_columns(text)
        if "label" in columns:
            return shaped.add_column("label", list(dataset["label"]))
        if teacher is None:
            raise ValueError(
                "loss='margin_mse' needs teacher scores: a label column of "
                "[score(q, positive), score(q, negative_1), ...] or teacher_model_id"
            )
        scores = teacher_scores(teacher, queries, [
            [positive, *negs] for positive, negs in zip(positives, negative_lists)
        ], batch_size=teacher_batch_size)
        return shaped.add_column("label", scores)
    raise ValueError(f"reranker loss must be one of {', '.join(RERANKER_LOSSES)}")


def teacher_scores(
    teacher: Any, queries: list[str], documents: list[list[str]], *, batch_size: int = 64
) -> list[list[float]]:
    """Raw teacher logits (``Identity``, not Sigmoid) for every (query, document)."""
    from torch import nn

    flat = [(query, doc) for query, docs in zip(queries, documents) for doc in docs]
    scores = teacher.predict(
        flat, batch_size=batch_size, activation_fn=nn.Identity(),
        convert_to_numpy=True, show_progress_bar=False,
    )
    out, start = [], 0
    for docs in documents:
        out.append([float(value) for value in scores[start:start + len(docs)]])
        start += len(docs)
    return out


def load_cross_encoder(
    model_id: str,
    device: str,
    dtype: Any,
    max_seq_length: Optional[int],
    revision: Optional[str] = None,
    num_labels: Optional[int] = None,
) -> Any:
    """A Sentence Transformers ``CrossEncoder`` (no Unsloth on this path)."""
    from sentence_transformers import CrossEncoder

    kwargs: dict[str, Any] = {"device": device, "revision": revision, "model_kwargs": {"dtype": dtype}}
    if num_labels is not None:
        kwargs["num_labels"] = num_labels
    model = CrossEncoder(model_id, **kwargs)
    if max_seq_length:
        model.max_seq_length = max_seq_length
    return model
