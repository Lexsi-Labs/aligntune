"""Stable contract for text, VLM, and future embedding trainers.

``EmbeddingTrainerBase`` is the interface the factory checks. ``STTrainerBase``
holds what every Sentence Transformers-based trainer shares: the prompts
mapping, data checks, the training loop around a Sentence Transformers trainer,
the run monitor, the pre-training baseline, evaluation guards and export with
provenance. A subclass supplies only ``_load_model`` (the model),
``_trainer_classes`` (the Sentence Transformers trainer and its arguments) and
``_report`` (how that kind of model is scored).
"""

import json
import logging
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional, Sequence

from transformers import TrainerCallback

from .config import EmbeddingConfig

logger = logging.getLogger(__name__)

# Load settings written beside an export so load_export can reproduce training.
EXPORT_SETTINGS_FILE = "aligntune_embedding.json"


class EmbeddingTrainerBase(ABC):
    """Embedding trainers plug into the factory through this interface."""

    def __init__(self, config: EmbeddingConfig) -> None:
        self.config = config

    @abstractmethod
    def prepare_data(self, train_dataset: Any, eval_dataset: Any = None) -> None:
        """Attach validated datasets to the trainer."""

    @abstractmethod
    def build_loss(self, loss: Any = None) -> Any:
        """Construct or accept a Sentence Transformers loss."""

    @abstractmethod
    def train(self, **kwargs: Any) -> Any:
        """Run training and return its result."""

    @abstractmethod
    def evaluate(self, evaluator: Any = None) -> Any:
        """Run an evaluator against the trained model."""

    @abstractmethod
    def export(self, output_dir: str, *, merged: bool = False, overwrite: bool = False) -> str:
        """Write an adapter or merged model to disk."""

    # What export_serving checks before writing anything (see SERVING_SUPPORT
    # in aligntune.core.export.embedding); sparse trainers override it.
    serving_model_type: str = "dense"

    def export_serving(
        self,
        output_dir: str,
        target: str = "vllm",
        *,
        quantization: Optional[str] = None,
        llama_cpp_ref: Optional[str] = None,
        ollama_model_name: Optional[str] = None,
        verify: bool = True,
        verify_texts: Optional[Sequence[str]] = None,
        verify_endpoint: Optional[str] = None,
        overwrite: bool = False,
    ) -> str:
        """Export for a serving target (``vllm``, ``gguf``, ``ollama``) and check it.

        Writes the trainer's export to ``output_dir/source`` (the immediate
        parent in provenance), then the served artefact, ``serving.json`` and
        provenance to ``output_dir/<target>``; with ``verify`` the real server
        is started and its vectors compared with the source. A model type the
        target cannot serve (e.g. sparse) is refused before anything is
        written. See ``aligntune.core.export.embedding.export_serving``.
        """
        from aligntune.core.export.embedding import export_serving, require_serving_support

        require_serving_support(self.serving_model_type, target)
        root = Path(output_dir)
        source = self.export(str(root / "source"), merged=False, overwrite=overwrite)
        return export_serving(
            source,
            root / target,
            target,
            quantization=quantization,
            llama_cpp_ref=llama_cpp_ref,
            ollama_model_name=ollama_model_name,
            verify=verify,
            verify_texts=verify_texts,
            verify_endpoint=verify_endpoint,
            overwrite=overwrite,
        )


class STTrainerBase(EmbeddingTrainerBase):
    """Shared training, evaluation and export for Sentence Transformers models.

    Subclasses implement:

    * ``_load_model()``: build the model (and any adapter) when none was given;
    * ``_trainer_classes()``: ``(TrainerClass, TrainingArgumentsClass)``;
    * ``_report(model, dataset)``: the evaluation report for ``dataset``.

    Optional hooks keep the remaining differences in the subclass:
    ``prompt_tasks`` (symmetric tasks whose prompts are registered on the
    model), ``export_dependencies``, ``_accept_loss``,
    ``_supports_trainer_gradient_checkpointing``, ``_compare``,
    ``_encode_kwargs`` and ``_export_settings``.
    """

    # Symmetric tasks whose prompts are registered on the model under the task name.
    prompt_tasks: tuple[str, ...] = ()
    # Packages whose versions go into the export's provenance record.
    export_dependencies: tuple[str, ...] = (
        "torch", "transformers", "sentence-transformers", "peft", "datasets",
    )

    def __init__(self, config: EmbeddingConfig, *, model: Any = None) -> None:
        super().__init__(config)
        self.model = model
        if model is not None and hasattr(model, "max_seq_length"):
            # A pre-loaded model keeps its own limit (2048 for EmbeddingGemma)
            # unless we apply the configured one, as the loaders do.
            model.max_seq_length = config.max_seq_length
        self.train_dataset: Any = None
        self.eval_dataset: Any = None
        self.trainer: Any = None
        self.run_metrics: dict[str, float | int | None] = {}
        self.baseline_report: Optional[dict[str, Any]] = None
        # Set by prepare_data for a distillation loss.
        self.teacher_record: Optional[dict[str, Any]] = None
        self.teacher_stats: Optional[dict[str, Any]] = None

    # ------------------------------------------------------------ subclass API

    @abstractmethod
    def _load_model(self) -> Any:
        """Build the model for ``self.config`` (called once, when none was given)."""

    @abstractmethod
    def _trainer_classes(self) -> tuple[type, type]:
        """The Sentence Transformers trainer class and its training-arguments class."""

    @abstractmethod
    def _report(self, model: Any, dataset: Any) -> dict[str, Any]:
        """Score ``model`` on ``dataset`` and return the evaluation report."""

    # ------------------------------------------------------------------ model

    def prepare_model(self) -> Any:
        if self.model is None:
            self.model = self._load_model()
        return self._register_prompts()

    def _register_prompts(self) -> Any:
        # encode_query/encode_document use the model's registered prompts; symmetric
        # tasks are registered under their task name (encode(..., prompt_name=task)).
        if hasattr(self.model, "prompts"):
            self.model.prompts = {
                **self.model.prompts,
                "query": self.config.query_prompt,
                "document": self.config.doc_prompt,
                **{task: self.config.task_prompt(task) for task in self.prompt_tasks},
            }
        return self.model

    # ------------------------------------------------------------------- data

    def prepare_data(self, train_dataset: Any, eval_dataset: Any = None) -> None:
        if train_dataset is None:
            raise ValueError("train_dataset is required")
        self._check_hard_negative_columns(train_dataset)
        self.teacher_record = None
        self.teacher_stats = None
        if getattr(self.config, "distill_loss", None):
            self.teacher_record, self.teacher_stats = self._check_teacher_scores(train_dataset)
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset

    def _check_teacher_scores(self, dataset: Any) -> tuple[Optional[dict], dict]:
        """Validate a teacher-scored training set for a distillation loss.

        Checks, over every row: column order (query, positive, negative_1..K,
        label), label width, finite scores and softmax underflow at
        ``teacher_temperature``; and that the dataset's teacher is
        ``config.teacher_model``.
        """
        from aligntune.data.embedding import _numbered_negatives, teacher_metadata

        from .distill import check_teacher_scores

        columns = list(getattr(dataset, "column_names", ()))
        loss = self.config.distill_loss
        if "label" not in columns:
            raise ValueError(
                f"loss={loss!r} needs a label column of teacher scores per row; score the rows "
                "with aligntune.data.score_with_teacher (or load them with teacher_scores=True)"
            )
        negatives = _numbered_negatives(columns) or [name for name in columns if name == "negative"]
        text = [name for name in columns if name != "label"]
        expected = [self.config.query_column, "positive", *negatives]
        if text != expected:
            raise ValueError(
                f"loss={loss!r} reads the text columns in order {expected} (the label's score "
                f"order); found {text}. Reorder with dataset.select_columns({expected + ['label']})"
            )
        if not negatives:
            raise ValueError(f"loss={loss!r} needs at least one negative column per row")
        stats = check_teacher_scores(
            dataset["label"], len(negatives) + 1, self.config.teacher_temperature
        )
        record = teacher_metadata(dataset)
        if record is None:
            if not getattr(self.config, "allow_unrecorded_teacher", False):
                raise ValueError(
                    "The training set carries no teacher record, so its scores cannot be checked "
                    f"against teacher_model={self.config.teacher_model!r}. Score it with "
                    "score_with_teacher (or load its scored.jsonl with teacher_scores=True); "
                    "rebuilding a Dataset (from_list, from_pandas) drops the record. Pass "
                    "allow_unrecorded_teacher=True to train on it anyway"
                )
            logger.warning(
                "The training set carries no teacher record; training on it unchecked "
                "(allow_unrecorded_teacher=True), teacher_model=%r",
                self.config.teacher_model,
            )
        else:
            if record.get("teacher") != self.config.teacher_model:
                raise ValueError(
                    f"The training set was scored by {record.get('teacher')!r}, but "
                    f"teacher_model={self.config.teacher_model!r}"
                )
            wanted = getattr(self.config, "teacher_revision", None)
            if wanted and record.get("revision") and record["revision"] != wanted:
                raise ValueError(
                    f"The training set was scored at teacher revision {record['revision']!r}, "
                    f"but teacher_revision={wanted!r}"
                )
            if record.get("activation") not in (None, "identity"):
                raise ValueError(
                    f"Teacher scores must be raw logits (activation identity), not {record['activation']!r}"
                )
        return record, stats

    def _check_hard_negative_columns(self, dataset: Any) -> None:
        if self.config.task != "retrieval" or self.config.negative_sampling == "in_batch_negatives":
            return
        negatives = self.config.document_columns[1:]
        if not set(negatives) & set(getattr(dataset, "column_names", ())):
            raise ValueError(
                f"negative_sampling={self.config.negative_sampling!r} needs a hard-negative "
                f"column ({', '.join(negatives) or 'none configured'}) in train_dataset"
            )

    def _training_prompts(self) -> dict[str, str]:
        columns = set(getattr(self.train_dataset, "column_names", ()))
        if not columns:
            raise ValueError("train_dataset must expose column_names")
        if self.config.task == "retrieval":
            query = self.config.query_column
            docs = self.config.document_columns
            if query not in columns or not any(name in columns for name in docs):
                raise ValueError("retrieval data needs query and document columns")
            from aligntune.data.embedding import _numbered_negatives

            documents = [name for name in docs if name in columns]
            documents += [name for name in _numbered_negatives(columns) if name not in documents]
            return {
                query: self.config.query_prompt,
                **{name: self.config.doc_prompt for name in documents},
            }
        if self.config.task in {"similarity", "duplicate"}:
            required = {"sentence1", "sentence2"}
            if not required.issubset(columns):
                raise ValueError(f"{self.config.task} data needs sentence1 and sentence2 columns")
            # Symmetric pairs: both sides get the same task prompt.
            prompt = self.config.task_prompt()
            return {"sentence1": prompt, "sentence2": prompt}
        if self.config.task == "class_aware":
            if "text" not in columns:
                raise ValueError("class_aware data needs a text column")
            return {"text": self.config.task_prompt()}
        raise ValueError(f"Unsupported embedding task: {self.config.task!r}")

    # ------------------------------------------------------------------- loss

    def build_loss(self, loss: Any = None) -> Any:
        if loss is not None:
            return self._accept_loss(self.prepare_model(), loss)
        if getattr(self.config, "distill_loss", None):
            from .distill import build_distill_loss

            # The contrastive mask clips scores at the training set's 1st/99th percentiles.
            stats = getattr(self, "teacher_stats", None)
            bounds = (stats["p1"], stats["p99"]) if stats else None
            model = self.prepare_model()
            return self._accept_loss(model, build_distill_loss(model, self.config, bounds))
        from .losses import build_embedding_loss

        return build_embedding_loss(self.prepare_model(), self.config)

    def _accept_loss(self, model: Any, loss: Any) -> Any:
        """A caller-provided loss, as it will be trained (default: unchanged)."""
        return loss

    # --------------------------------------------------------------- training

    def _supports_trainer_gradient_checkpointing(self, model: Any) -> bool:
        return True

    def _training_options(self, model: Any) -> dict[str, Any]:
        from sentence_transformers.sentence_transformer.training_args import BatchSamplers

        options = {
            "output_dir": self.config.output_dir,
            "per_device_train_batch_size": self.config.batch_size,
            "learning_rate": self.config.learning_rate,
            "num_train_epochs": self.config.num_train_epochs,
            "max_steps": self.config.max_steps,
            "bf16": self.config.bf16,
            "seed": self.config.seed,
            "report_to": self.config.report_to,
            "save_strategy": "no",
            "prompts": self._training_prompts(),
        }
        if self.config.device == "cpu":
            # Otherwise the HF Trainer moves the model to mps/cuda when present.
            options["use_cpu"] = True
        if self.config.gradient_checkpointing and self._supports_trainer_gradient_checkpointing(model):
            options["gradient_checkpointing"] = True
        if self.config.task == "retrieval":
            options["batch_sampler"] = BatchSamplers.NO_DUPLICATES
        elif self.config.task == "class_aware":
            options["batch_sampler"] = BatchSamplers.GROUP_BY_LABEL
        options.update(self.config.extra_training_args)
        return options

    def _training_callbacks(self, loss: Any) -> list[Any]:
        """Callbacks the method itself needs (added before the caller's).

        Distillation losses log each term (``distill_kl``, ``distill_infonce``,
        ``margin_mse``) beside the total loss.
        """
        from .distill import DistillComponentsCallback, find_tracker

        tracker = find_tracker(loss)
        if tracker is None:
            return []
        dims = len(getattr(loss, "matryoshka_dims", None) or ()) or 1
        return [DistillComponentsCallback(tracker, dims)]

    def train(
        self,
        *,
        loss: Any = None,
        evaluator: Any = None,
        callbacks: Optional[list[Any]] = None,
    ) -> Any:
        if self.train_dataset is None:
            raise ValueError("Call prepare_data before train")
        trainer_class, arguments_class = self._trainer_classes()

        model = self.prepare_model()
        options = self._training_options(model)
        device = "cpu" if options.get("use_cpu") else str(getattr(model, "device", ""))
        from .monitoring import EmbeddingRunMonitor

        monitor = EmbeddingRunMonitor(device=device)
        callbacks = list(callbacks or [])
        restore_padding = None
        if device.startswith("mps"):
            restore_padding = self._mps_setup(model, callbacks, monitor.sample)
        elif self.config.pad_to_multiple_of:
            restore_padding = _set_pad_multiple(model, self.config.pad_to_multiple_of)
        args = arguments_class(**options)
        if (
            self.config.eval_baseline
            and self.eval_dataset is not None
            and self.baseline_report is None
        ):
            self.baseline_report = self._evaluation_report(self.eval_dataset, "eval")
        training_loss = self.build_loss(loss)
        own = self._training_callbacks(training_loss)
        self.trainer = trainer_class(
            model=model,
            args=args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            loss=training_loss,
            evaluator=evaluator,
            # Passed to the constructor, so trainers that add a default callback only
            # when none was given (SparseEncoderTrainer's SPLADE scheduler) see ours.
            callbacks=own + callbacks,
        )
        # Then moved first in the handler, so the terms they add to a log reach report_to sinks.
        handler = self.trainer.callback_handler.callbacks
        for callback in reversed(own):
            handler.remove(callback)
            handler.insert(0, callback)
        try:
            with monitor:
                result = self.trainer.train()
        finally:
            # The Trainer wraps model.forward in mixed-precision autocast and leaves
            # it in place; remove it so encode() after training matches a reload.
            self.trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)
            if restore_padding is not None:
                restore_padding()
        self.run_metrics = monitor.metrics()
        from aligntune.core.backend_choice import remind

        remind(self.config)  # repeat a backend-fallback warning at the end of training
        return result

    def _mps_setup(self, model: Any, callbacks: list, sample: Any = None) -> Any:
        """Bound MPS memory: bucket batch shapes and free cached blocks.

        MPS keeps driver memory for every new padded batch shape and
        ``empty_cache`` does not return it, so variable-length batches grow
        memory until every length has been seen. Padding to a multiple caps
        the number of shapes.
        """
        length = self.config.max_seq_length
        # The tokenizer needs max_length to be a multiple; default to 4 buckets.
        multiple = self.config.pad_to_multiple_of or (length // 4 if length % 4 == 0 else length)
        callbacks.append(MpsEmptyCacheCallback(self.config.mps_empty_cache_steps, sample))
        logger.info(
            "MPS: padding batches to a multiple of %d tokens; empty_cache every %s steps",
            multiple, self.config.mps_empty_cache_steps or "no",
        )
        return _set_pad_multiple(model, multiple)

    # ------------------------------------------------------------- evaluation

    def evaluate(
        self,
        evaluator: Any = None,
        *,
        dataset: Any = None,
        allow_train_eval: Optional[bool] = None,
    ) -> Any:
        """Evaluate on the eval split, or on ``dataset`` when given.

        Scoring the training split needs ``allow_train_eval`` (argument or
        config) and is labelled ``split="train"`` in the report.
        """
        if evaluator is not None:
            return evaluator(self.prepare_model())
        if allow_train_eval is None:
            allow_train_eval = self.config.allow_train_eval
        if dataset is None:
            dataset, split = self.eval_dataset, "eval"
            if dataset is None:
                if self.train_dataset is None:
                    raise ValueError(
                        "Nothing to evaluate: call prepare_data, pass dataset=, "
                        "or supply an evaluator"
                    )
                if not allow_train_eval:
                    raise ValueError(
                        "No eval dataset: pass eval_dataset to prepare_data or "
                        "dataset= to evaluate; use allow_train_eval=True to score "
                        "the training split"
                    )
                dataset = self.train_dataset
        else:
            split = "eval" if dataset is self.eval_dataset else "custom"
        if dataset is self.train_dataset:
            if not allow_train_eval:
                raise ValueError(
                    "dataset is the training split; pass allow_train_eval=True "
                    "to evaluate on it"
                )
            split = "train"
            warnings.warn(
                "Evaluating on the training split; metrics are not held-out",
                UserWarning,
                stacklevel=2,
            )
        return self._evaluation_report(dataset, split)

    def comparison_report(self) -> dict[str, Any]:
        """Baseline (pre-training) vs current model on the eval split."""
        if self.baseline_report is None:
            raise RuntimeError(
                "No baseline report: train with an eval dataset and "
                "config.eval_baseline=True"
            )
        after = self._evaluation_report(self.eval_dataset, "eval")
        comparison = self._compare(self.baseline_report, after)
        comparison["split"] = "eval"
        comparison["run"] = dict(self.run_metrics)
        return comparison

    def _compare(self, before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
        from aligntune.eval.metrics.embedding import compare_reports

        return compare_reports(before, after)

    def _evaluation_report(self, dataset: Any, split: str) -> dict[str, Any]:
        report = self._report(self.prepare_model(), dataset)
        report["split"] = split
        report["run"] = dict(self.run_metrics)
        return report

    # --------------------------------------------------------------- encoding

    def _encode_kwargs(self) -> dict[str, Any]:
        return {}

    def encode_query(self, texts: Any) -> Any:
        return self.prepare_model().encode_query(texts, **self._encode_kwargs())

    def encode_document(self, texts: Any) -> Any:
        return self.prepare_model().encode_document(texts, **self._encode_kwargs())

    # ----------------------------------------------------------------- export

    def _export_settings(self, model: Any, merged: bool) -> dict[str, Any]:
        """Load settings written to ``EXPORT_SETTINGS_FILE`` (no paths)."""
        prompts = getattr(model, "prompts", None)
        return {
            "dtype": "bfloat16" if self.config.bf16 else "float32",
            "max_seq_length": self.config.max_seq_length,
            "pooling_mode": self.config.pooling,
            "task": self.config.task,
            "prompts": dict(prompts) if isinstance(prompts, dict) else {},
        }

    def export(
        self, output_dir: str, *, merged: bool = False, overwrite: bool = False
    ) -> str:
        """Save the adapter (or merged encoder) with portable provenance.

        A non-empty ``output_dir`` is refused unless ``overwrite`` is true.
        """
        from dataclasses import asdict

        from aligntune.utils.checkpointing import CheckpointManager
        from aligntune.utils.provenance import (
            build_provenance,
            dataset_input,
            is_hub_id,
            named_input,
            provenance_input,
        )

        model = self.prepare_model()
        destination = Path(output_dir)
        base = provenance_input(self.config.model_id, "model", root=destination)
        card = getattr(model, "model_card_data", None)
        revision = getattr(card, "base_model_revision", None)
        base["revision"] = revision if isinstance(revision, str) else None
        inputs = [base] + [
            dataset_input(dataset, split, root=destination)
            for split, dataset in (("train", self.train_dataset), ("eval", self.eval_dataset))
            if dataset is not None
        ]
        loss = getattr(self.trainer, "loss", None)
        distillation = {}
        if getattr(self.config, "distill_loss", None):
            from .distill import resolve_kd_weight

            record = getattr(self, "teacher_record", None) or {}
            if is_hub_id(self.config.teacher_model):
                teacher = named_input(self.config.teacher_model, "teacher_model")
            else:
                teacher = provenance_input(self.config.teacher_model, "teacher_model", root=destination)
            teacher["revision"] = record.get("revision") or self.config.teacher_revision
            inputs.append(teacher)
            used = {
                "distill_kl": ("student_temperature", "teacher_temperature"),
                "margin_mse": (),
                "distill_combined": ("student_temperature", "teacher_temperature",
                                     "contrastive_temperature", "contrastive_weight",
                                     "teacher_mask_ratio"),
            }[self.config.distill_loss]
            distillation = {
                "distillation": {
                    "loss": self.config.distill_loss,
                    "teacher": self.config.teacher_model,
                    "teacher_revision": teacher["revision"],
                    "teacher_revision_verified": bool(record.get("revision")),
                    "teacher_record": record or None,
                    "teacher_score_stats": getattr(self, "teacher_stats", None),
                    **{name: getattr(self.config, name) for name in used},
                    "kd_weight": 1.0 if self.config.distill_loss == "margin_mse"
                    else resolve_kd_weight(self.config),
                }
            }
        from aligntune.core.backend_choice import backend_record

        provenance = build_provenance(
            "embedding_finetune",
            base_model=self.config.model_id,
            inputs=inputs,
            params={
                **asdict(self.config),
                "merged": merged,
                "loss_class": type(loss).__name__ if loss is not None else None,
                **distillation,
                **backend_record(self.config),
            },
            root=destination,
            dependencies=self.export_dependencies,
        )
        # The in-memory model is the source; no saved checkpoint is copied.
        exported = CheckpointManager(destination.parent).export_checkpoint(
            None,
            destination,
            model=model,
            merged=merged,
            provenance=provenance,
            overwrite=overwrite,
        )
        # No paths here: the adapter's own config records the base model.
        settings = self._export_settings(model, merged)
        (Path(exported) / EXPORT_SETTINGS_FILE).write_text(
            json.dumps(settings, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return exported

    @staticmethod
    def read_export_settings(path: str) -> dict[str, Any]:
        """The ``EXPORT_SETTINGS_FILE`` of an export, or ``{}`` when it has none."""
        settings_file = Path(path) / EXPORT_SETTINGS_FILE
        if not settings_file.is_file():
            return {}
        return json.loads(settings_file.read_text(encoding="utf-8"))


def resolve_device(device: Optional[str] = None) -> str:
    """``device`` if given, else cuda, then mps, then cpu."""
    if device:
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _set_pad_multiple(model: Any, multiple: int) -> Any:
    """Pad text batches to a multiple of ``multiple``; return an undo function
    so the setting is not saved into an export's config."""
    try:
        module = model[0]
    except (TypeError, IndexError, KeyError):
        return None
    if not isinstance(getattr(module, "processing_kwargs", None), dict):
        logger.warning("This sentence-transformers version cannot pad to a multiple; skipped")
        return None
    previous = module.processing_kwargs
    text = {**previous.get("text", {}), "pad_to_multiple_of": multiple}
    module.processing_kwargs = {**previous, "text": text}

    def restore() -> None:
        module.processing_kwargs = previous

    return restore


def _with_prompts(model: Any, prompts: dict) -> Any:
    """Restore the training prompts on a reloaded model (the base has its own)."""
    if prompts and isinstance(getattr(model, "prompts", None), dict):
        model.prompts = {**model.prompts, **prompts}
    return model


class MpsEmptyCacheCallback(TrainerCallback):
    """Return cached MPS blocks to the driver every ``every`` optimizer steps
    (0: never). ``sample`` (e.g. ``EmbeddingRunMonitor.sample``) is called
    each step first, so memory peaks are read before the cache is emptied."""

    def __init__(self, every: int, sample: Any = None) -> None:
        self.every = every
        self.sample = sample

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if self.sample is not None:
            self.sample()
        if self.every and state.global_step % self.every == 0:
            import torch

            torch.mps.empty_cache()
