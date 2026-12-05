"""Task-aware Sentence Transformers loss selection for embedding training."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


LossBuilder = Callable[[Any, Any], Any]


class EmbeddingLossRegistry:
    """Resolve loss builders by modality and task without hard-coding backends."""

    _builders: dict[tuple[str, str], LossBuilder] = {}

    @classmethod
    def register(cls, modality: str, task: str, builder: LossBuilder) -> None:
        key = (_normalize(modality), _normalize(task))
        if key in cls._builders:
            raise ValueError(f"Embedding loss already registered for {key}")
        cls._builders[key] = builder

    @classmethod
    def build(cls, model: Any, config: Any) -> Any:
        key = (_normalize(config.modality), _normalize(config.task))
        builder = cls._builders.get(key)
        if builder is None:
            available = ", ".join(f"{modality}/{task}" for modality, task in sorted(cls._builders))
            raise ValueError(f"No embedding loss for {key}; available: {available}")
        loss = builder(model, config)

        return wrap_matryoshka_loss(
            model, loss, config.matryoshka_dims, getattr(config, "truncate_dim", None)
        )

    @classmethod
    def list_registered(cls) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(cls._builders))


def _normalize(value: str) -> str:
    return value.lower().replace("-", "_")


def _retrieval_loss(model: Any, config: Any) -> Any:
    from sentence_transformers.sentence_transformer import losses

    from .distill import build_distill_loss, distill_loss_name

    if distill_loss_name(config.loss):
        # Built here without the training set's score bounds, the contrastive
        # mask clips each batch at its own percentiles; STTrainerBase.build_loss
        # passes the bounds it measured in prepare_data.
        return build_distill_loss(model, config)
    selected = _normalize(config.loss or "mnrl")
    common = {
        "scale": 1.0 / config.temperature,
    }
    if config.hardness_strength:
        common.update(
            hardness_mode=config.negative_sampling,
            hardness_strength=config.hardness_strength,
        )
    if selected in {"mnrl", "multiple_negatives_ranking", "infonce"}:
        return losses.MultipleNegativesRankingLoss(model, **common)
    if selected in {"cached_mnrl", "cached_multiple_negatives_ranking", "gradcache"}:
        return losses.CachedMultipleNegativesRankingLoss(
            model,
            mini_batch_size=config.cached_mini_batch_size,
            mini_batch_num_tokens=config.cached_mini_batch_num_tokens,
            **common,
        )
    raise ValueError(
        "retrieval loss must be mnrl, cached_mnrl, distill_kl, margin_mse or distill_combined"
    )


def _similarity_loss(model: Any, config: Any) -> Any:
    from sentence_transformers.sentence_transformer import losses

    selected = _normalize(config.loss or "cosent")
    if selected != "cosent":
        raise ValueError("similarity loss must be cosent")
    return losses.CoSENTLoss(model, scale=1.0 / config.temperature)


def _duplicate_loss(model: Any, config: Any) -> Any:
    from sentence_transformers.sentence_transformer import losses

    selected = _normalize(config.loss or "online_contrastive")
    if selected != "online_contrastive":
        raise ValueError("duplicate loss must be online_contrastive")
    return losses.OnlineContrastiveLoss(model, margin=config.margin)


def _class_aware_loss(model: Any, config: Any) -> Any:
    from sentence_transformers.sentence_transformer import losses

    selected = _normalize(config.loss or "batch_hard_triplet")
    if selected != "batch_hard_triplet":
        raise ValueError("class-aware loss must be batch_hard_triplet")
    if config.triplet_margin >= 2 and _normalizes(model):
        raise ValueError(
            f"triplet_margin {config.triplet_margin} can never be met: this model "
            "L2-normalises its embeddings, so Euclidean distances are at most 2"
        )
    return losses.BatchHardTripletLoss(model, margin=config.triplet_margin)


def _normalizes(model: Any) -> bool:
    try:
        return type(model[-1]).__name__ == "Normalize"
    except (TypeError, IndexError, KeyError):
        return False


EmbeddingLossRegistry.register("text", "retrieval", _retrieval_loss)
EmbeddingLossRegistry.register("text", "similarity", _similarity_loss)
EmbeddingLossRegistry.register("text", "duplicate", _duplicate_loss)
EmbeddingLossRegistry.register("text", "class_aware", _class_aware_loss)


def build_embedding_loss(model: Any, config: Any) -> Any:
    """Build the registered loss for ``config`` and apply Matryoshka if requested."""

    return EmbeddingLossRegistry.build(model, config)


def wrap_matryoshka_loss(
    model: Any, loss: Any, dimensions: Any, truncate_dim: Any = None
) -> Any:
    """Wrap a selected or caller-provided loss when dimensions are configured."""

    dims = validate_embedding_dims(model, dimensions, truncate_dim)
    if not dims:
        return loss
    from sentence_transformers.sentence_transformer import losses

    return losses.MatryoshkaLoss(model, loss, dims)


def validate_embedding_dims(model: Any, dimensions: Any, truncate_dim: Any = None) -> list[int]:
    """Return Matryoshka dims sorted descending after checking them against ``model``.

    Dims must be positive and unique and must include the model's full dimension;
    ``truncate_dim`` must not exceed it and must be one of the trained dims.
    """

    dims = sorted(dimensions or (), reverse=True)
    if any(dim <= 0 for dim in dims) or len(set(dims)) != len(dims):
        raise ValueError(f"matryoshka_dims must be positive and unique, got {list(dimensions)}")
    if truncate_dim is not None and truncate_dim <= 0:
        raise ValueError("truncate_dim must be positive")
    getter = getattr(model, "get_embedding_dimension", None) or getattr(
        model, "get_sentence_embedding_dimension", None
    )
    full = getter() if getter else None
    if full:
        if dims and dims[0] != full:
            raise ValueError(
                f"matryoshka_dims {dims} must start at the model dimension {full} "
                "and not exceed it"
            )
        if truncate_dim is not None and truncate_dim > full:
            raise ValueError(f"truncate_dim {truncate_dim} exceeds the model dimension {full}")
    if dims and truncate_dim is not None and truncate_dim not in dims:
        raise ValueError(f"truncate_dim {truncate_dim} must be one of matryoshka_dims {dims}")
    return dims
