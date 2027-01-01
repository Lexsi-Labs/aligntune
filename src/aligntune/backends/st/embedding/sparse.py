"""Sparse (SPLADE-style) retrieval trainer on plain Sentence Transformers.

Loads a ``SparseEncoder`` (masked-LM transformer + ``SpladePooling("max")``,
or CSR when asked for), trains it with ``SparseEncoderTrainer`` and the
registered ``SpladeLoss``, scores it by dot product without converting the
vocabulary-size vectors to dense, and exports it with provenance. Nothing on
this path imports Unsloth.
"""

import logging
from pathlib import Path
from typing import Any, Optional

from aligntune.core.embedding.config import SPARSE_MODALITY, SparseEmbeddingConfig
from aligntune.core.embedding.trainer_base import (
    STTrainerBase,
    _with_prompts,
    resolve_device,
)

logger = logging.getLogger(__name__)


class SparseEmbeddingTrainer(STTrainerBase):
    """SPLADE retrieval trainer with the dense trainer's API.

    ``comparison_report()`` returns deltas, as the dense trainer does, and
    keeps per-query scores in each report (``per_query``) for a paired test.
    """

    export_dependencies = (
        "torch", "transformers", "sentence-transformers", "peft", "datasets",
    )
    # export_serving refuses this type for every target before writing anything.
    serving_model_type = "sparse"

    def __init__(self, config: SparseEmbeddingConfig, *, model: Any = None) -> None:
        if not isinstance(config, SparseEmbeddingConfig):
            raise TypeError(
                "SparseEmbeddingTrainer needs a sparse config: "
                "EmbeddingConfig(modality='sparse', ...) or SparseEmbeddingConfig"
            )
        if model is not None:
            from aligntune.core.embedding.sparse import check_sparse_modules

            check_sparse_modules(model, config.model_id, config.sparse_head)
        super().__init__(config, model=model)

    # ------------------------------------------------------------------ model

    def _load_model(self) -> Any:
        import torch

        from aligntune.core.embedding.sparse import (
            base_architectures,
            check_sparse_base,
            check_sparse_modules,
        )

        config = self.config
        # Read config.json first, so a base that would become CSR is refused
        # before any weights are downloaded.
        check_sparse_base(
            config.model_id, config.sparse_head,
            base_architectures(config.model_id, config.revision),
        )
        device = resolve_device(config.device)
        if config.bf16 and device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("bf16 was requested but this GPU does not support it")
        dtype = torch.bfloat16 if config.bf16 else torch.float32
        model = load_sparse_encoder(
            config.model_id, device, dtype, config.max_seq_length, config.revision,
        )
        check_sparse_modules(model, config.model_id, config.sparse_head)
        if config.sparse_head == "csr":
            _fit_csr_latents(model, config.max_active_dims)
        return model

    def prepare_model(self) -> Any:
        model = super().prepare_model()
        if self.config.max_active_dims is not None:
            model.max_active_dims = self.config.max_active_dims
        return model

    def _trainer_classes(self) -> tuple[type, type]:
        from sentence_transformers.sparse_encoder import (
            SparseEncoderTrainer,
            SparseEncoderTrainingArguments,
        )

        return SparseEncoderTrainer, SparseEncoderTrainingArguments

    # ------------------------------------------------------------------- loss

    def build_loss(self, loss: Any = None) -> Any:
        from aligntune.core.embedding.sparse import register_sparse_losses

        register_sparse_losses()
        return super().build_loss(loss)

    def _training_prompts(self) -> dict[str, str]:
        # Empty prompts (the sparse default) are left out, so training text is
        # exactly the input text.
        prompts = super()._training_prompts()
        return {column: prompt for column, prompt in prompts.items() if prompt}

    def _training_options(self, model: Any) -> dict[str, Any]:
        options = super()._training_options(model)
        if not options.get("prompts"):
            options.pop("prompts", None)
        return options

    def _training_callbacks(self, loss: Any) -> list[Any]:
        from sentence_transformers.sparse_encoder.callbacks import (
            SpladeRegularizerWeightSchedulerCallback,
        )
        from sentence_transformers.sparse_encoder.losses import SpladeLoss

        if not isinstance(loss, SpladeLoss):
            return []
        return [SpladeRegularizerWeightSchedulerCallback(
            loss, warmup_ratio=self.config.regularizer_warmup_ratio,
        )]

    # ------------------------------------------------------------- evaluation

    def _report(self, model: Any, dataset: Any) -> dict[str, Any]:
        from aligntune.eval.metrics.sparse_embedding import evaluate_sparse_embedding

        return evaluate_sparse_embedding(
            model,
            dataset,
            batch_size=self.config.batch_size,
            max_active_dims=self.config.max_active_dims,
        )

    def _compare(self, before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
        from aligntune.eval.metrics.embedding import compare_reports

        def strip(report: dict[str, Any]) -> dict[str, Any]:
            return {key: value for key, value in report.items() if key != "per_query"}

        comparison = compare_reports(strip(before), strip(after))
        comparison["per_query"] = {"before": before.get("per_query"), "after": after.get("per_query")}
        return comparison

    def _encode_kwargs(self) -> dict[str, Any]:
        return {"max_active_dims": self.config.max_active_dims}

    # ----------------------------------------------------------------- export

    def _export_settings(self, model: Any, merged: bool) -> dict[str, Any]:
        return {
            **super()._export_settings(model, merged),
            "modality": SPARSE_MODALITY,
            "sparse_head": self.config.sparse_head,
            "max_active_dims": self.config.max_active_dims,
            "base_revision": self.config.revision,
        }

    def export(
        self, output_dir: str, *, merged: bool = False, overwrite: bool = False
    ) -> str:
        """Save the full model with provenance. Sparse training is a full
        fine-tune, so the export is already standalone; ``merged=True`` is
        refused rather than ignored, since there is no adapter to merge."""
        if merged:
            raise ValueError(
                "merged=True does not apply to sparse exports: sparse training is a full "
                "fine-tune (LoRA is not supported), so export() already writes a standalone "
                "model. Call export() without merged"
            )
        return super().export(output_dir, merged=False, overwrite=overwrite)

    @staticmethod
    def load_export(
        path: str,
        *,
        device: Optional[str] = None,
        **load_kwargs: Any,
    ) -> Any:
        """Reload an exported sparse model for inference.

        dtype, max_seq_length, prompts and max_active_dims come from the
        export's settings file; ``load_kwargs`` override them.
        """
        import torch

        device = resolve_device(device)
        saved = STTrainerBase.read_export_settings(path)
        # A dense export's settings carry no modality; a folder without settings
        # (e.g. a published SPLADE checkpoint) is loaded as it is.
        if saved and saved.get("modality") != SPARSE_MODALITY:
            raise ValueError(
                f"{path} is not a sparse export (modality {saved.get('modality', 'text')!r}); "
                "use UnslothEmbeddingTrainer.load_export"
            )
        settings = {**saved, **load_kwargs}
        dtype = settings.get("dtype") or "float32"
        dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        max_seq_length = settings.get("max_seq_length")

        if (Path(path) / "adapter_config.json").is_file():
            raise ValueError(
                f"{path} holds a LoRA adapter; sparse exports are full models (LoRA is not "
                "supported for sparse training)"
            )
        model = load_sparse_encoder(str(path), device, dtype, max_seq_length)
        if saved.get("sparse_head"):
            from aligntune.core.embedding.sparse import check_sparse_modules

            check_sparse_modules(model, Path(path).name, saved["sparse_head"])
        if settings.get("max_active_dims") is not None:
            model.max_active_dims = settings["max_active_dims"]
        return _with_prompts(model.eval(), settings.get("prompts") or {})


def _fit_csr_latents(model: Any, max_active_dims: Optional[int]) -> None:
    """Train CSR with ``max_active_dims`` active latents (Sentence Transformers
    uses 256 and 512 auxiliary), capped at the autoencoder's width."""
    for module in model:
        if type(module).__name__ != "SparseAutoEncoder":
            continue
        if max_active_dims is not None:
            module.k = max_active_dims
        module.k = min(module.k, module.hidden_dim)
        module.k_aux = min(module.k_aux, module.hidden_dim)


def load_sparse_encoder(
    model_id: str,
    device: str,
    dtype: Any,
    max_seq_length: Optional[int],
    revision: Optional[str] = None,
) -> Any:
    """SparseEncoder from a sparse checkpoint, or the modules Sentence
    Transformers builds from a bare base (SPLADE for a masked LM)."""
    from sentence_transformers import SparseEncoder

    model = SparseEncoder(
        model_id, device=device, revision=revision, model_kwargs={"dtype": dtype}
    )
    if max_seq_length:
        model.max_seq_length = max_seq_length
    return model
