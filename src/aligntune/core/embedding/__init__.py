"""Embedding training contracts and configuration."""

from .config import EmbeddingConfig, RerankerConfig, SparseEmbeddingConfig
from .losses import EmbeddingLossRegistry, build_embedding_loss, wrap_matryoshka_loss
from .monitoring import EmbeddingRunMonitor
from .trainer_base import EmbeddingTrainerBase, STTrainerBase

__all__ = [
    "EmbeddingConfig",
    "EmbeddingLossRegistry",
    "EmbeddingRunMonitor",
    "EmbeddingTrainerBase",
    "RerankerConfig",
    "STTrainerBase",
    "SparseEmbeddingConfig",
    "build_embedding_loss",
    "wrap_matryoshka_loss",
]
