"""Sparse (SPLADE-style) retrieval: loss registration and base-model checks.

A sparse model scores a query against a document with a dot product over the
vocabulary: each text becomes a few hundred weighted terms, so it can be served
from an inverted index. Training uses Sentence Transformers' ``SpladeLoss``
around ``SparseMultipleNegativesRankingLoss`` (or ``CSRLoss`` for
``sparse_head="csr"``); nothing here is a custom loss.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from .config import (
    DEFAULT_SPARSE_MODEL_ID,
    SPARSE_BACKEND,
    SPARSE_MODALITY,
    SparseEmbeddingConfig,
)
from .losses import EmbeddingLossRegistry, _normalize

__all__ = [
    "DEFAULT_SPARSE_MODEL_ID",
    "SPARSE_BACKEND",
    "SPARSE_MODALITY",
    "SparseEmbeddingConfig",
    "check_sparse_base",
    "register_sparse_losses",
]

_RANKING_LOSSES = {"mnrl", "multiple_negatives_ranking", "sparse_mnrl", "splade", "csr"}


def _ranking_loss(model: Any, config: Any) -> Any:
    from sentence_transformers.sparse_encoder import losses

    selected = _normalize(config.loss or "mnrl")
    if selected not in _RANKING_LOSSES:
        raise ValueError(
            "sparse retrieval loss must be mnrl (SparseMultipleNegativesRankingLoss inside "
            "SpladeLoss, or CSRLoss for sparse_head='csr')"
        )
    ranking = {"scale": 1.0 / config.temperature}
    if config.hardness_strength:
        ranking.update(
            hardness_mode=config.negative_sampling,
            hardness_strength=config.hardness_strength,
        )
    return losses.SparseMultipleNegativesRankingLoss(model, **ranking)


def _sparse_retrieval_loss(model: Any, config: Any) -> Any:
    from sentence_transformers.sparse_encoder import losses

    ranking = _ranking_loss(model, config)
    if getattr(config, "sparse_head", "splade") == "csr":
        return losses.CSRLoss(model, loss=ranking)
    return losses.SpladeLoss(
        model,
        ranking,
        document_regularizer_weight=config.document_regularizer_weight,
        query_regularizer_weight=config.query_regularizer_weight,
    )


def register_sparse_losses() -> None:
    """Register ``("sparse", "retrieval")`` with the loss registry (idempotent).

    Called by the sparse trainer when it builds its loss, so importing this
    module leaves the registry as it is.
    """
    if (SPARSE_MODALITY, "retrieval") not in EmbeddingLossRegistry.list_registered():
        EmbeddingLossRegistry.register(SPARSE_MODALITY, "retrieval", _sparse_retrieval_loss)


def base_architectures(model_id: str, revision: Optional[str] = None) -> Optional[list[str]]:
    """``architectures`` from the base's config.json, or None when it cannot be read
    (no config, offline, gated). Reads the config only, no weights."""
    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(model_id, revision=revision)
    except Exception:  # noqa: BLE001 - unreadable: the loaded modules are checked instead
        return None
    return list(getattr(config, "architectures", None) or [])


def check_sparse_base(
    model_id: str, sparse_head: str, architectures: Optional[Sequence[str]]
) -> None:
    """Refuse a SPLADE run on a base that Sentence Transformers would turn into CSR.

    Sentence Transformers builds SPLADE (fill-mask + SpladePooling) only when
    the architecture ends in ``ForMaskedLM``; anything else silently becomes
    mean pooling + ``SparseAutoEncoder`` (CSR), a different method.
    """
    if sparse_head != "splade" or architectures is None:
        return
    if any(name.endswith("ForMaskedLM") for name in architectures):
        return
    found = ", ".join(architectures) or "no architectures entry"
    raise ValueError(
        f"{model_id} has architecture {found}, which has no masked-LM head, so Sentence "
        "Transformers would silently build a CSR model (mean pooling + SparseAutoEncoder) "
        "instead of SPLADE. Use a masked-LM base (an architecture ending in ForMaskedLM), "
        f"for example {DEFAULT_SPARSE_MODEL_ID}, or set sparse_head='csr' to train CSR."
    )


def check_sparse_modules(model: Any, model_id: str, sparse_head: str) -> None:
    """The loaded model must be a SparseEncoder with the head that was asked for."""
    from sentence_transformers import SparseEncoder

    if not isinstance(model, SparseEncoder):
        raise TypeError(
            f"Sparse training needs a SparseEncoder, got {type(model).__name__}; "
            "dense models use modality='text'"
        )
    names = [type(module).__name__ for module in model]
    if sparse_head == "splade" and "SpladePooling" not in names:
        architecture = _module_architecture(model)
        raise ValueError(
            f"{model_id} loaded as {' + '.join(names)} ({architecture}), not SPLADE "
            "(masked-LM transformer + SpladePooling). Use a masked-LM base, for example "
            f"{DEFAULT_SPARSE_MODEL_ID}, or set sparse_head='csr' to train CSR."
        )
    if sparse_head == "csr" and "SparseAutoEncoder" not in names:
        raise ValueError(
            f"sparse_head='csr' needs a SparseAutoEncoder module; {model_id} loaded as "
            f"{' + '.join(names)}. Use sparse_head='splade' for this model."
        )


def _module_architecture(model: Any) -> str:
    try:
        config = model[0].auto_model.config
    except (AttributeError, IndexError, KeyError, TypeError):
        return "architecture unknown"
    names = getattr(config, "architectures", None) or [type(model[0].auto_model).__name__]
    return "architecture " + ", ".join(names)
