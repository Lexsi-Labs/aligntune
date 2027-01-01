"""Reranker (cross-encoder) trainer on plain Sentence Transformers.

Loads a ``CrossEncoder`` with one output label, trains it with
``CrossEncoderTrainer`` and a loss registered by name, evaluates it the way
it runs in production (first stage top-k, then rerank), and exports it with
provenance. Nothing on this path imports Unsloth: Unsloth's loader turns a
cross-encoder checkpoint into a bi-encoder and drops the score head.
"""

import json
import logging
from pathlib import Path
from typing import Any, Optional

from aligntune.core.embedding.config import RERANKER_MODALITY, RerankerConfig
from aligntune.core.embedding.trainer_base import STTrainerBase, resolve_device

logger = logging.getLogger(__name__)

_UNSET = object()


class RerankerTrainer(STTrainerBase):
    """Cross-encoder trainer with the embedding trainers' API.

    ``evaluate(first_stage=..., at_k=10, top_k=100)`` reranks the first
    stage's top ``top_k`` candidates and reports nDCG@at_k, MRR@at_k and MAP
    with ``always_rerank_positives=False`` (headline) and ``True`` (upper
    bound), the first stage's own scores, the first-stage name and ``top_k``,
    the share of truncated pairs and the latency per candidate set.
    ``comparison_report()`` returns before/after/delta and keeps per-query
    scores in each report for a paired test.
    """

    export_dependencies = (
        "torch", "transformers", "sentence-transformers", "peft", "datasets",
    )
    # export_serving refuses this type for every target before writing anything.
    serving_model_type = "reranker"

    def __init__(
        self,
        config: RerankerConfig,
        *,
        model: Any = None,
        first_stage: Any = None,
        first_stage_name: Optional[str] = None,
    ) -> None:
        if not isinstance(config, RerankerConfig):
            raise TypeError(
                "RerankerTrainer needs a reranker config: "
                "EmbeddingConfig(modality='reranker', ...) or RerankerConfig"
            )
        if model is not None:
            from aligntune.core.embedding.reranker import check_single_label

            check_single_label(model, config.model_id)
        super().__init__(config, model=model)
        self.first_stage = first_stage
        self.first_stage_name = first_stage_name
        self.at_k = config.at_k
        self.top_k = config.rerank_top_k
        self._stages: dict[int, Any] = {}

    # ------------------------------------------------------------------ model

    def _load_model(self) -> Any:
        import torch

        from aligntune.core.embedding.reranker import check_single_label, load_cross_encoder

        config = self.config
        device = resolve_device(config.device)
        if config.bf16 and device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("bf16 was requested but this GPU does not support it")
        # Weights stay float32; bf16 is mixed precision during training only,
        # so the trained model and its reload score identically.
        model = load_cross_encoder(
            config.model_id, device, torch.float32, config.max_seq_length, config.revision,
        )
        check_single_label(model, config.model_id)
        if config.use_lora:
            from types import SimpleNamespace

            from aligntune.core.peft.factory import PEFTFactory

            adapter = PEFTFactory.get_adapter(SimpleNamespace(model=config))
            model = adapter.apply_to_cross_encoder(model)
        return model

    def _register_prompts(self) -> Any:
        # A cross-encoder reads the raw (query, document) pair.
        return self.model

    def _trainer_classes(self) -> tuple[type, type]:
        from sentence_transformers.cross_encoder import (
            CrossEncoderTrainer,
            CrossEncoderTrainingArguments,
        )

        return CrossEncoderTrainer, CrossEncoderTrainingArguments

    # ------------------------------------------------------------------- data

    def prepare_data(
        self,
        train_dataset: Any,
        eval_dataset: Any = None,
        *,
        first_stage: Any = _UNSET,
        first_stage_name: Optional[str] = None,
    ) -> None:
        """Attach training rows and an evaluation set.

        ``train_dataset``: (query, positive, negative_1..negative_n) rows, or
        (query, document, label) rows for ``bce``. ``eval_dataset``: a
        :class:`~aligntune.eval.metrics.reranking.RerankingEvalSet` or
        (query, positive[, negative...]) rows. ``first_stage`` (see
        ``evaluate``) is used for every evaluation, including the baseline.
        """
        if train_dataset is None:
            raise ValueError("train_dataset is required")
        from aligntune.core.embedding.reranker import is_pairwise, negative_columns

        columns = getattr(train_dataset, "column_names", None)
        if not columns:
            raise ValueError("train_dataset must expose column_names")
        if not is_pairwise(train_dataset):
            if not {"query", "positive"}.issubset(columns):
                raise ValueError(
                    "reranker data needs (query, positive[, negative_1..negative_n]) or "
                    f"(query, document, label) columns; found {list(columns)}"
                )
            negative_columns(columns)
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        if first_stage is not _UNSET:
            self._set_first_stage(first_stage, first_stage_name)

    def _set_first_stage(self, first_stage: Any, name: Optional[str]) -> None:
        self.first_stage = first_stage
        self.first_stage_name = name
        self._stages.clear()

    def _shaped_train_dataset(self) -> Any:
        from aligntune.core.embedding.reranker import shape_for_loss

        teacher = None
        if (
            self.config.loss == "margin_mse"
            and "label" not in self.train_dataset.column_names
            and self.config.teacher_model_id
        ):
            from aligntune.core.embedding.reranker import check_single_label, load_cross_encoder
            import torch

            teacher = load_cross_encoder(
                self.config.teacher_model_id, resolve_device(self.config.device),
                torch.float32, self.config.max_seq_length,
            )
            check_single_label(teacher, self.config.teacher_model_id)
        try:
            return shape_for_loss(
                self.train_dataset, self.config.loss, teacher=teacher,
                teacher_batch_size=self.config.teacher_batch_size,
            )
        finally:
            del teacher
            _empty_cuda_cache()

    # ------------------------------------------------------------------- loss

    def build_loss(self, loss: Any = None) -> Any:
        from aligntune.core.embedding.reranker import register_reranker_losses

        register_reranker_losses()
        return super().build_loss(loss)

    # --------------------------------------------------------------- training

    def _training_options(self, model: Any) -> dict[str, Any]:
        from sentence_transformers.sentence_transformer.training_args import BatchSamplers

        config = self.config
        options = {
            "output_dir": config.output_dir,
            "per_device_train_batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "num_train_epochs": config.num_train_epochs,
            "max_steps": config.max_steps,
            "bf16": config.bf16,
            "seed": config.seed,
            "report_to": config.report_to,
            "save_strategy": "no",
        }
        if config.device == "cpu":
            options["use_cpu"] = True
        if config.gradient_checkpointing:
            options["gradient_checkpointing"] = True
        if config.loss in ("mnrl", "cached_mnrl"):
            # In-batch negatives must not repeat a row's query or positive.
            options["batch_sampler"] = BatchSamplers.NO_DUPLICATES
        options.update(config.extra_training_args)
        return options

    def train(
        self,
        *,
        loss: Any = None,
        evaluator: Any = None,
        callbacks: Optional[list[Any]] = None,
    ) -> Any:
        """Train on rows shaped for the configured loss (see ``shape_for_loss``)."""
        if self.train_dataset is None:
            raise ValueError("Call prepare_data before train")
        if (
            self.config.eval_baseline
            and self.eval_dataset is not None
            and self.baseline_report is None
        ):
            self.baseline_report = self._evaluation_report(self.eval_dataset, "eval")
        original, eval_set = self.train_dataset, self.eval_dataset
        self.train_dataset = self._shaped_train_dataset()
        # The two-stage evaluation runs outside the HF Trainer (it needs the
        # first stage), so the Trainer gets no eval dataset.
        self.eval_dataset = None
        try:
            return super().train(loss=loss, evaluator=evaluator, callbacks=callbacks)
        finally:
            self.train_dataset, self.eval_dataset = original, eval_set

    # ------------------------------------------------------------- evaluation

    def evaluate(
        self,
        evaluator: Any = None,
        *,
        dataset: Any = None,
        first_stage: Any = _UNSET,
        first_stage_name: Optional[str] = None,
        at_k: Optional[int] = None,
        top_k: Optional[int] = None,
        allow_train_eval: Optional[bool] = None,
    ) -> Any:
        """Two-stage evaluation on the eval split, or on ``dataset``.

        ``first_stage``: a mapping of query id to ranked doc ids (with
        ``first_stage_name``), a bi-encoder, a retriever with ``top_k(query,
        k)``, a ``FirstStage``, or ``None`` to rerank every corpus document.
        ``at_k`` and ``top_k`` default to the config's ``at_k`` and
        ``rerank_top_k``; values given here are kept for later evaluations.
        """
        if first_stage is not _UNSET:
            self._set_first_stage(first_stage, first_stage_name)
        if at_k is not None:
            if at_k <= 0:
                raise ValueError("at_k must be positive")
            self.at_k = at_k
        if top_k is not None:
            if top_k <= 0:
                raise ValueError("top_k must be positive")
            if top_k != self.top_k:
                self._stages.clear()
            self.top_k = top_k
        return super().evaluate(evaluator, dataset=dataset, allow_train_eval=allow_train_eval)

    def eval_set(self, dataset: Any) -> Any:
        from aligntune.eval.metrics.reranking import RerankingEvalSet

        if isinstance(dataset, RerankingEvalSet):
            return dataset
        return RerankingEvalSet.from_dataset(dataset)

    def first_stage_for(self, eval_set: Any) -> Any:
        """The first stage's candidates for ``eval_set`` (computed once per set)."""
        from aligntune.eval.metrics.reranking import first_stage_candidates

        key = id(eval_set)
        if key not in self._stages:
            self._stages[key] = (eval_set, first_stage_candidates(
                self.first_stage, eval_set, top_k=self.top_k,
                name=self.first_stage_name, batch_size=self.config.batch_size,
                seed=self.config.seed,
            ))
        return self._stages[key][1]

    def _report(self, model: Any, dataset: Any) -> dict[str, Any]:
        from aligntune.eval.metrics.reranking import evaluate_reranker

        eval_set = self.eval_set(dataset)
        if eval_set is not dataset:
            # Rows are converted once and reused, so the first stage is too.
            cached = getattr(self, "_converted", {})
            eval_set = cached.setdefault(id(dataset), (dataset, eval_set))[1]
            self._converted = cached
        return evaluate_reranker(
            model, eval_set, self.first_stage_for(eval_set),
            at_k=self.at_k, batch_size=max(self.config.batch_size, 32),
        )

    def _compare(self, before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
        from aligntune.eval.metrics.reranking import compare_reranker_reports

        return compare_reranker_reports(before, after)

    # ----------------------------------------------------------------- scoring

    def predict(self, pairs: Any, **kwargs: Any) -> Any:
        """``CrossEncoder.predict`` on the trained model."""
        return self.prepare_model().predict(pairs, **kwargs)

    def rank(self, query: str, documents: list[str], **kwargs: Any) -> Any:
        """``CrossEncoder.rank`` on the trained model."""
        return self.prepare_model().rank(query, documents, **kwargs)

    def encode_query(self, texts: Any) -> Any:
        raise TypeError("A reranker scores (query, document) pairs; use predict or rank")

    encode_document = encode_query

    # ----------------------------------------------------------------- export

    def _export_settings(self, model: Any, merged: bool) -> dict[str, Any]:
        activation = getattr(model, "activation_fn", None)
        return {
            "modality": RERANKER_MODALITY,
            "task": self.config.task,
            "dtype": "float32",
            "max_seq_length": self.config.max_seq_length,
            "num_labels": 1,
            "activation_fn": None if activation is None else
            f"{type(activation).__module__}.{type(activation).__name__}",
            "lora": _is_peft(model) and not merged,
            "base_revision": self.config.revision,
        }

    def export(
        self, output_dir: str, *, merged: bool = False, overwrite: bool = False
    ) -> str:
        """Save the model with provenance.

        A full fine-tune is saved as a standalone ``CrossEncoder``. A LoRA
        model is saved as the adapter plus the score head (PEFT
        ``modules_to_save``), or with ``merged=True`` as a standalone model
        with the adapter merged in (the trained model is left unchanged).
        """
        model = self.prepare_model()
        if not _is_peft(model):
            return super().export(output_dir, merged=False, overwrite=overwrite)
        if not merged:
            return super().export(output_dir, merged=False, overwrite=overwrite)

        def save_merged(path: str) -> None:
            import copy

            clone = copy.deepcopy(model)
            module, attr = _hf_module(clone)
            setattr(module, attr, getattr(module, attr).merge_and_unload())
            clone.save_pretrained(path)

        object.__setattr__(model, "save_pretrained_merged", save_merged)
        try:
            return super().export(output_dir, merged=True, overwrite=overwrite)
        finally:
            object.__delattr__(model, "save_pretrained_merged")

    @staticmethod
    def load_export(
        path: str,
        *,
        device: Optional[str] = None,
        base_model_id: Optional[str] = None,
        max_seq_length: Optional[int] = None,
    ) -> Any:
        """Reload an exported reranker as a float32 ``CrossEncoder``.

        A LoRA export is applied to its base model (``base_model_id``, or the
        adapter config's base) and its saved score head is restored.
        """
        import torch

        from aligntune.core.embedding.reranker import check_single_label, load_cross_encoder

        device = resolve_device(device)
        settings = STTrainerBase.read_export_settings(path)
        if settings.get("modality", RERANKER_MODALITY) != RERANKER_MODALITY:
            raise ValueError(f"{path} is not a reranker export")
        max_seq_length = max_seq_length or settings.get("max_seq_length")
        adapter_config = Path(path) / "adapter_config.json"
        if adapter_config.is_file():
            from peft import PeftModel

            base = base_model_id or json.loads(
                adapter_config.read_text(encoding="utf-8")
            ).get("base_model_name_or_path")
            if not base:
                raise ValueError(f"{path} holds an adapter without a base model; pass base_model_id")
            model = load_cross_encoder(
                base, device, torch.float32, max_seq_length, settings.get("base_revision"),
            )
            module, attr = _hf_module(model)
            setattr(module, attr, PeftModel.from_pretrained(getattr(module, attr), str(path)).eval())
        else:
            model = load_cross_encoder(str(path), device, torch.float32, max_seq_length)
        check_single_label(model, str(Path(path).name))
        return model.eval()


def _hf_module(model: Any) -> tuple[Any, str]:
    """The Sentence Transformers module holding the HF model, and its attribute."""
    module = model[0]
    for attr in ("model", "auto_model"):
        if attr in getattr(module, "_modules", {}):
            return module, attr
    raise ValueError("Could not find the transformer inside this CrossEncoder")


def _is_peft(model: Any) -> bool:
    try:
        module, attr = _hf_module(model)
    except (TypeError, IndexError, KeyError, ValueError):
        return False
    return "peft" in type(getattr(module, attr)).__module__


def _empty_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - best effort
        pass
