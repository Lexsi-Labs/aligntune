"""Distillation from teacher scores for dense retrieval.

Rows are ``query, positive, negative_1 .. negative_K`` with a ``label`` of
``K + 1`` raw teacher scores ``[T(q, positive), T(q, negative_1), ...]`` (see
``aligntune.data.embedding.score_with_teacher``). Three losses, all built on
Sentence Transformers' own:

``distill_kl``
    ``DistillKLDivLoss`` with separate student and teacher temperatures,
    times ``kd_weight``.
``margin_mse``
    ``MarginMSELoss`` on cosine margins against the teacher's score margins.
``distill_combined``
    Tamber et al. (arXiv 2505.19274, Eq. 2 and 3):
    ``kd_weight * KL + contrastive_weight * InfoNCE``. The KL term is
    ``DistillKLDivLoss``; the InfoNCE term is MNRL's softmax over the
    positive, the row's own negatives and every other row's documents, except
    that a row's own negatives the teacher scores above ``teacher_mask_ratio``
    of its positive are left out (they are probably relevant too). Scores are
    min-max normalised for that comparison, clipped at the 1st and 99th
    percentile of the whole training set's scores.

Sentence Transformers multiplies the KL loss by ``student_temperature ** 2``
(0.0025 at 0.05), so beside the contrastive term it would all but vanish.
``kd_weight=None`` resolves to ``1 / student_temperature ** 2``, which undoes
that factor and gives the published balance. The two terms are logged
separately as ``distill_kl`` and ``distill_infonce``.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Optional, Sequence

import torch
from torch import Tensor, nn
from transformers import TrainerCallback

logger = logging.getLogger(__name__)

DISTILL_LOSSES = ("distill_kl", "margin_mse", "distill_combined")
_ALIASES = {
    "distill_kl": "distill_kl", "kl": "distill_kl", "distill_kl_div": "distill_kl",
    "margin_mse": "margin_mse", "marginmse": "margin_mse",
    "distill_combined": "distill_combined", "combined": "distill_combined",
}
# A float32 softmax underflows once a row's spread / temperature exceeds about this.
UNDERFLOW_SPREAD = 100.0


def distill_loss_name(loss: Optional[str]) -> Optional[str]:
    """Canonical distillation loss name, or None for any other loss."""
    if not loss:
        return None
    return _ALIASES.get(loss.lower().replace("-", "_"))


def resolve_kd_weight(config: Any) -> float:
    """``config.kd_weight``, or ``1 / student_temperature ** 2`` when it is None."""
    if config.kd_weight is not None:
        return float(config.kd_weight)
    return 1.0 / config.student_temperature ** 2


# ------------------------------------------------------------------ validation


def check_teacher_scores(
    labels: Sequence[Sequence[float]],
    num_documents: int,
    teacher_temperature: float,
) -> dict[str, Any]:
    """Validate every row of teacher scores before training; return their statistics.

    Raises when a row is not ``num_documents`` wide or holds NaN or inf (Sentence
    Transformers checks only the first batch). Warns when rows would underflow a
    float32 softmax at ``teacher_temperature``. The returned ``p1``/``p99`` are the
    clip bounds for the contrastive mask.
    """
    import numpy as np

    rows = list(labels)
    if not rows:
        raise ValueError("No teacher scores to check")
    widths = {len(row) if isinstance(row, (list, tuple)) else -1 for row in rows}
    bad_width = next(
        (index for index, row in enumerate(rows)
         if not isinstance(row, (list, tuple)) or len(row) != num_documents),
        None,
    )
    if bad_width is not None:
        raise ValueError(
            f"Row {bad_width}: the label holds {_width(rows[bad_width])} teacher scores, but the row "
            f"has {num_documents} documents (positive + negatives); widths seen: {sorted(widths)}"
        )
    scores = np.asarray(rows, dtype=np.float64)
    finite = np.isfinite(scores)
    if not finite.all():
        row, column = map(int, np.argwhere(~finite)[0])
        raise ValueError(
            f"Row {row}: teacher score {column} is {scores[row, column]}; every score must be finite"
        )
    spread = scores.max(axis=1) - scores.min(axis=1)
    underflow = int((spread / teacher_temperature > UNDERFLOW_SPREAD).sum())
    if underflow:
        logger.warning(
            "%d of %d rows have a teacher-score spread above %.0f x teacher_temperature (%.3g); "
            "a float32 softmax underflows their weakest candidates to zero. Raise "
            "teacher_temperature above %.3g to keep them.",
            underflow, len(rows), UNDERFLOW_SPREAD, teacher_temperature,
            float(spread.max()) / UNDERFLOW_SPREAD,
        )
    return {
        "rows": len(rows),
        "num_documents": num_documents,
        "min": float(scores.min()),
        "max": float(scores.max()),
        "mean": float(scores.mean()),
        "p1": float(np.percentile(scores, 1)),
        "p99": float(np.percentile(scores, 99)),
        "max_row_spread": float(spread.max()),
        "underflow_rows": underflow,
    }


def _width(row: Any) -> str:
    return str(len(row)) if isinstance(row, (list, tuple)) else f"a {type(row).__name__}, not a list of"


# ----------------------------------------------------------------------- losses


class WeightedLoss(nn.Module):
    """``weight * loss``; keeps ``model`` so the ST trainer and Matryoshka see it."""

    def __init__(self, loss: nn.Module, weight: float, name: str) -> None:
        super().__init__()
        self.loss = loss
        self.model = loss.model
        self.weight = weight
        self.name = name
        self.components = ComponentTracker()

    def forward(self, sentence_features: Any, labels: Tensor) -> Tensor:
        value = self.weight * self.loss(sentence_features, labels)
        self.components.add(**{self.name: value})
        return value

    def get_config_dict(self) -> dict[str, Any]:
        return {"weight": self.weight, **self.loss.get_config_dict()}


class DistillCombinedLoss(nn.Module):
    """``kd_weight * KL(p_T || p_S) + contrastive_weight * masked InfoNCE`` (Tamber et al.)."""

    def __init__(
        self,
        model: Any,
        *,
        student_temperature: float = 0.05,
        teacher_temperature: float = 0.3,
        contrastive_temperature: float = 0.01,
        contrastive_weight: float = 0.1,
        kd_weight: Optional[float] = None,
        teacher_mask_ratio: Optional[float] = 0.6,
        score_bounds: Optional[tuple[float, float]] = None,
    ) -> None:
        super().__init__()
        from sentence_transformers.sentence_transformer.losses import DistillKLDivLoss
        from sentence_transformers.util import pairwise_cos_sim

        for name, value in (
            ("student_temperature", student_temperature),
            ("teacher_temperature", teacher_temperature),
            ("contrastive_temperature", contrastive_temperature),
        ):
            if not 0 < value < math.inf:
                raise ValueError(f"{name} must be positive and finite, got {value}")
        if contrastive_weight < 0:
            raise ValueError("contrastive_weight must be >= 0")
        if teacher_mask_ratio is not None and not 0 <= teacher_mask_ratio <= 1:
            raise ValueError("teacher_mask_ratio must be in [0, 1], or None to mask nothing")
        self.model = model
        self.kl = DistillKLDivLoss(
            model,
            similarity_fct=pairwise_cos_sim,
            student_temperature=student_temperature,
            teacher_temperature=teacher_temperature,
        )
        self.contrastive_temperature = contrastive_temperature
        self.contrastive_weight = contrastive_weight
        self.kd_weight = 1.0 / student_temperature ** 2 if kd_weight is None else float(kd_weight)
        self.teacher_mask_ratio = teacher_mask_ratio
        self.score_bounds = score_bounds
        self.components = ComponentTracker()

    def forward(self, sentence_features: Any, labels: Tensor) -> Tensor:
        from sentence_transformers.base.losses.merged_forward import embed_columns

        embeddings = embed_columns(self.model, sentence_features)
        return self.compute_loss_from_embeddings(embeddings, labels)

    def compute_loss_from_embeddings(self, embeddings: list[Tensor], labels: Tensor) -> Tensor:
        kl = self.kd_weight * self.kl.compute_loss_from_embeddings(embeddings, labels)
        if self.contrastive_weight:
            nce = self.contrastive_weight * self.masked_infonce(embeddings, labels)
        else:
            nce = kl.new_zeros(())
        self.components.add(distill_kl=kl, distill_infonce=nce)
        return kl + nce

    def negative_mask(self, labels: Tensor) -> Tensor:
        """``(batch, K)``: True where a row's own negative is left out of InfoNCE."""
        negatives = labels.shape[1] - 1
        if self.teacher_mask_ratio is None:
            return torch.zeros(labels.shape[0], negatives, dtype=torch.bool, device=labels.device)
        scores = labels.detach().float()
        if self.score_bounds is None:
            low = torch.quantile(scores.flatten(), 0.01)
            high = torch.quantile(scores.flatten(), 0.99)
        else:
            low, high = (torch.tensor(value, device=scores.device) for value in self.score_bounds)
        width = (high - low).clamp_min(1e-12)
        normalised = ((scores - low) / width).clamp(0.0, 1.0)
        return normalised[:, 1:] > self.teacher_mask_ratio * normalised[:, :1]

    def masked_infonce(self, embeddings: list[Tensor], labels: Tensor) -> Tensor:
        """MNRL (query to document, cosine, scale ``1/contrastive_temperature``) with the mask."""
        from sentence_transformers.util import cos_sim

        queries = embeddings[0]
        batch = queries.size(0)
        documents = torch.cat(embeddings[1:], dim=0)  # positives, then negative_1, ... column by column
        logits = cos_sim(queries, documents) / self.contrastive_temperature
        mask = self.negative_mask(labels)
        if mask.any():
            rows, negative = mask.nonzero(as_tuple=True)
            # Row i's negative_j sits in column block j (block 0 holds the positives).
            excluded = torch.zeros_like(logits, dtype=torch.bool)
            excluded[rows, (negative + 1) * batch + rows] = True
            logits = logits.masked_fill(excluded, float("-inf"))
        target = torch.arange(batch, device=queries.device)
        return nn.functional.cross_entropy(logits, target)

    def get_config_dict(self) -> dict[str, Any]:
        return {
            "student_temperature": self.kl.student_temperature,
            "teacher_temperature": self.kl.teacher_temperature,
            "contrastive_temperature": self.contrastive_temperature,
            "contrastive_weight": self.contrastive_weight,
            "kd_weight": self.kd_weight,
            "teacher_mask_ratio": self.teacher_mask_ratio,
            "score_bounds": list(self.score_bounds) if self.score_bounds else None,
        }


def build_distill_loss(
    model: Any, config: Any, score_bounds: Optional[tuple[float, float]] = None
) -> nn.Module:
    """The distillation loss ``config.loss`` names (before any Matryoshka wrap)."""
    from sentence_transformers.sentence_transformer import losses
    from sentence_transformers.util import pairwise_cos_sim

    name = distill_loss_name(config.loss)
    if name == "distill_kl":
        kl = losses.DistillKLDivLoss(
            model,
            similarity_fct=pairwise_cos_sim,
            student_temperature=config.student_temperature,
            teacher_temperature=config.teacher_temperature,
        )
        return WeightedLoss(kl, resolve_kd_weight(config), "distill_kl")
    if name == "margin_mse":
        logger.warning(
            "margin_mse fits cosine margins (at most 2) to raw teacher logit margins (up to ~20) "
            "with no student-side scale, and collapsed in the distillation runs (nDCG@10 0.13-0.66); "
            "prefer distill_combined or mnrl"
        )
        return WeightedLoss(
            losses.MarginMSELoss(model, similarity_fct=pairwise_cos_sim), 1.0, "margin_mse"
        )
    if name == "distill_combined":
        return DistillCombinedLoss(
            model,
            student_temperature=config.student_temperature,
            teacher_temperature=config.teacher_temperature,
            contrastive_temperature=config.contrastive_temperature,
            contrastive_weight=config.contrastive_weight,
            kd_weight=resolve_kd_weight(config),
            teacher_mask_ratio=config.teacher_mask_ratio,
            score_bounds=score_bounds,
        )
    raise ValueError(f"Not a distillation loss: {config.loss!r}; expected one of {DISTILL_LOSSES}")


# ---------------------------------------------------------------------- logging


class ComponentTracker:
    """Running sums of named loss terms between two log events."""

    def __init__(self) -> None:
        self.sums: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    def add(self, **values: Tensor) -> None:
        if not torch.is_grad_enabled():  # evaluation loss: not part of the training log
            return
        for name, value in values.items():
            self.sums[name] = self.sums.get(name, 0.0) + float(value.detach())
            self.counts[name] = self.counts.get(name, 0) + 1

    def pop_means(self) -> dict[str, float]:
        means = {name: self.sums[name] / self.counts[name] for name in self.sums}
        self.sums.clear()
        self.counts.clear()
        return means


def find_tracker(loss: Any) -> Optional[ComponentTracker]:
    """The ``ComponentTracker`` of a distillation loss, also inside a Matryoshka wrap."""
    for candidate in (loss, getattr(loss, "loss", None)):
        tracker = getattr(candidate, "components", None)
        if isinstance(tracker, ComponentTracker):
            return tracker
    return None


class DistillComponentsCallback(TrainerCallback):
    """Write the mean of each loss term since the last log into that log entry.

    Under Matryoshka the terms are summed over the trained dimensions, as the
    total loss is, so they still add up to it.
    """

    def __init__(self, tracker: ComponentTracker, matryoshka_dims: int = 1) -> None:
        self.tracker = tracker
        self.per_step = max(1, matryoshka_dims)

    def on_log(self, args: Any, state: Any, control: Any, logs: Optional[dict] = None, **kwargs: Any) -> None:
        if logs is None or "loss" not in logs:
            return
        means = {name: value * self.per_step for name, value in self.tracker.pop_means().items()}
        logs.update(means)
        if state.log_history:
            state.log_history[-1].update(means)
