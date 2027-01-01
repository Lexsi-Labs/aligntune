"""FastSentenceTransformer model loading with Sentence Transformers training."""

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from aligntune.core.embedding import EmbeddingConfig
from aligntune.core.embedding.trainer_base import (  # noqa: F401 - re-exported
    EXPORT_SETTINGS_FILE,
    MpsEmptyCacheCallback,
    STTrainerBase,
    _set_pad_multiple,
    _with_prompts,
    resolve_device,
)

logger = logging.getLogger(__name__)

_SYMMETRIC_TASKS = ("similarity", "duplicate", "class_aware")


class UnslothEmbeddingTrainer(STTrainerBase):
    """Text embedding trainer using Unsloth for the model and ST for training."""

    prompt_tasks = _SYMMETRIC_TASKS
    export_dependencies = (
        "torch", "transformers", "sentence-transformers", "peft",
        "unsloth", "datasets",
    )
    # False: always load a plain SentenceTransformer (the "st" backend).
    use_unsloth = True

    def __init__(self, config: EmbeddingConfig, *, model: Any = None) -> None:
        super().__init__(config, model=model)

    def _load_model(self) -> Any:
        import torch

        device = resolve_device(self.config.device)
        if self.config.bf16 and device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("bf16 was requested but this GPU does not support it")
        dtype = torch.bfloat16 if self.config.bf16 else torch.float32
        fast = self._unsloth_loader(device) if self.use_unsloth else None
        if self.config.load_in_4bit and fast is None:
            raise ValueError(
                f"load_in_4bit needs Unsloth and bitsandbytes on CUDA (device: {device})"
            )
        if fast is None:
            model = _load_plain(
                self.config.model_id, device, dtype,
                self.config.max_seq_length, self.config.pooling,
            )
        else:
            from aligntune.backends.unsloth.patches import keep_modules_without_files

            try:
                with keep_modules_without_files():
                    model = fast.from_pretrained(
                        model_name=self.config.model_id,
                        max_seq_length=self.config.max_seq_length,
                        pooling_mode=self.config.pooling,
                        load_in_4bit=self.config.load_in_4bit,
                        load_in_16bit=not self.config.load_in_4bit,
                        full_finetuning=not self.config.use_lora,
                        dtype=dtype,
                    )
            except (AssertionError, ValueError, NotImplementedError) as exc:
                # Unsloth has no support for this architecture. A plain SentenceTransformer cannot do 4-bit.
                text = str(exc).lower()
                unsupported = "not supported" in text or "unsloth does not support" in text or "architecture" in text
                named = getattr(self.config, "backend_explicit", False)
                if not unsupported or self.config.load_in_4bit or (named and not self.config.allow_backend_fallback):
                    raise
                from aligntune.core.backend_choice import announce_switch

                announce_switch(
                    self.config, "st", f"Unsloth could not load '{self.config.model_id}': {exc}.",
                    requested="unsloth" if named else "unsloth (default)",
                )
                fast = None
                model = _load_plain(
                    self.config.model_id, device, dtype,
                    self.config.max_seq_length, self.config.pooling,
                )
        if self.config.use_lora:
            from aligntune.core.peft.factory import PEFTFactory

            adapter = PEFTFactory.get_adapter(SimpleNamespace(model=self.config))
            model = adapter.apply_to_sentence_transformer(model, fast)
        return model

    def _unsloth_loader(self, device: str) -> Any:
        """Unsloth's loader, or None for a plain SentenceTransformer.

        A named ``backend="unsloth"`` that cannot run is an error (unless ``allow_backend_fallback``);
        the default backend falls back with a warning.
        """
        from aligntune.core.backend_choice import backend_fallback, record_backend

        named = getattr(self.config, "backend_explicit", False)
        record_backend(self.config, "unsloth" if named else "unsloth (default)", "unsloth")
        if device == "cuda":
            return _fast_sentence_transformer(self.config.allow_backend_fallback or not named, self.config)
        if named:
            backend_fallback(
                self.config,
                f"backend='unsloth' was requested on {device}, but Unsloth needs a CUDA GPU.",
                "st",
                fix="Pass backend='st' (or leave backend unset) to train a plain SentenceTransformer here.",
            )
        else:
            logger.warning(
                "backend='unsloth' (the default) on %s: Unsloth needs CUDA, so this run trains a plain "
                "SentenceTransformer (backend 'st'). Pass backend='st' to say so explicitly.", device)
            record_backend(self.config, "unsloth (default)", "st")
        return None

    def _trainer_classes(self) -> tuple[type, type]:
        from sentence_transformers import (
            SentenceTransformerTrainer,
            SentenceTransformerTrainingArguments,
        )

        return SentenceTransformerTrainer, SentenceTransformerTrainingArguments

    def _accept_loss(self, model: Any, loss: Any) -> Any:
        from aligntune.core.embedding.losses import wrap_matryoshka_loss

        return wrap_matryoshka_loss(
            model, loss, self.config.matryoshka_dims, self.config.truncate_dim,
        )

    def _supports_trainer_gradient_checkpointing(self, model: Any) -> bool:
        return not _is_unsloth_model(model)

    def _report(self, model: Any, dataset: Any) -> dict[str, Any]:
        from aligntune.eval.metrics.embedding import evaluate_embedding

        dimensions = self.config.matryoshka_dims or (
            (self.config.truncate_dim,) if self.config.truncate_dim else None
        )
        return evaluate_embedding(
            model,
            dataset,
            self.config.task,
            dimensions=dimensions,
            batch_size=self.config.batch_size,
            duplicate_threshold=self.config.duplicate_threshold,
        )

    def _encode_kwargs(self) -> dict[str, Any]:
        return {"truncate_dim": self.config.truncate_dim} if self.config.truncate_dim else {}

    def _export_settings(self, model: Any, merged: bool) -> dict[str, Any]:
        return {
            "load_in_4bit": self.config.load_in_4bit and not merged,
            **super()._export_settings(model, merged),
        }

    @staticmethod
    def load_export(
        path: str,
        *,
        base_model_id: Optional[str] = None,
        device: Optional[str] = None,
        **load_kwargs: Any,
    ) -> Any:
        """Reload an exported adapter or merged model for inference.

        ``load_kwargs`` (e.g. ``load_in_4bit``, ``max_seq_length``, ``dtype``) go to
        ``FastSentenceTransformer.from_pretrained``. Defaults come from the
        ``aligntune_embedding.json`` written by ``export``; explicit kwargs win.
        On mps/cpu, or when Unsloth cannot be imported, a plain
        SentenceTransformer (plus the PEFT adapter) is loaded with the same
        dtype and max_seq_length; 4-bit is refused there.
        """
        device = resolve_device(device)
        # Loading is not training: without Unsloth it always falls back, with a warning.
        FastSentenceTransformer = _fast_sentence_transformer(True) if device == "cuda" else None

        settings_file = Path(path) / EXPORT_SETTINGS_FILE
        saved = json.loads(settings_file.read_text(encoding="utf-8")) if settings_file.is_file() else {}
        saved_prompts = saved.pop("prompts", None) or {}
        saved.pop("task", None)
        if isinstance(saved.get("dtype"), str):
            import torch

            saved["dtype"] = getattr(torch, saved["dtype"])
        load_kwargs = {**saved, **load_kwargs}
        if FastSentenceTransformer is None:
            if load_kwargs.get("load_in_4bit"):
                raise ValueError(
                    f"This export was trained in 4-bit, which needs Unsloth on CUDA (device: {device}); "
                    "pass load_in_4bit=False to load it in full precision"
                )

            import torch

            def load(name: str) -> Any:
                return _load_plain(
                    name, device, load_kwargs.get("dtype") or torch.float32,
                    load_kwargs.get("max_seq_length"), None,
                )
        else:
            from aligntune.backends.unsloth.patches import keep_modules_without_files

            def load(name: str) -> Any:
                with keep_modules_without_files():
                    return FastSentenceTransformer.from_pretrained(name, **load_kwargs)

        # Load exactly as prepare_model did for training. Unsloth's for_inference
        # path ignores load_in_4bit and resets max_seq_length, which changes the
        # embeddings of longer inputs.
        quantized = bool(load_kwargs.get("load_in_4bit"))
        load_kwargs.setdefault("for_inference", False)
        load_kwargs.setdefault("load_in_16bit", not quantized)
        destination = Path(path)
        adapter_config = destination / "adapter_config.json"
        if not adapter_config.is_file():
            return _with_prompts(load(path), saved_prompts)

        metadata = json.loads(adapter_config.read_text(encoding="utf-8"))
        base_model = base_model_id or metadata.get("base_model_name_or_path")
        if not base_model:
            raise ValueError(
                "Adapter export does not identify its base model; pass base_model_id explicitly"
            )
        from peft import PeftModel
        from safetensors.torch import load_file

        model = load(base_model)
        # ST's load_adapter can miss PEFT's "base_model.model." prefix on headless encoders.
        module = model[0]
        attr = "model" if isinstance(getattr(type(module), "auto_model", None), property) else "auto_model"
        encoder = PeftModel.from_pretrained(getattr(module, attr), str(destination))
        setattr(module, attr, encoder.eval())
        # Trainable head modules (e.g. Dense) are saved beside the adapter, not in it.
        modules = destination / "modules.json"
        for entry in json.loads(modules.read_text(encoding="utf-8")) if modules.is_file() else []:
            weights = destination / entry["path"] / "model.safetensors"
            if entry["path"] and weights.is_file():
                model[int(entry["idx"])].load_state_dict(load_file(str(weights)))
        return _with_prompts(model.eval(), saved_prompts)



def _fast_sentence_transformer(allow_backend_fallback: bool = False, config: Any = None) -> Any:
    """Unsloth's loader. When it cannot be imported (Unsloth raises NotImplementedError, not
    ImportError, on machines without a supported GPU): an ImportError, or with
    ``allow_backend_fallback`` a WARNING (recorded for ``config``) and None, which means a plain
    SentenceTransformer."""
    try:
        from unsloth import FastSentenceTransformer
    except Exception as exc:  # noqa: BLE001 - any import failure means "no Unsloth"
        from aligntune._imports import UNSLOTH_INSTALL_HINT

        failed = f"Unsloth cannot be imported ({exc})."
        if not allow_backend_fallback:
            raise ImportError(
                f"backend='unsloth' was requested, but {failed} {UNSLOTH_INSTALL_HINT} Pass backend='st' to train "
                "a plain SentenceTransformer, or allow_backend_fallback=True to fall back to it with a warning."
            ) from exc
        if config is not None:  # training: recorded and repeated when training ends
            from aligntune.core.backend_choice import announce_switch

            announce_switch(config, "st", failed)
        else:  # loading an export
            logger.warning("BACKEND FALLBACK: %s Loading a plain SentenceTransformer.", failed)
        return None
    return FastSentenceTransformer


def _is_unsloth_model(model: Any) -> bool:
    return "unsloth" in type(model).__module__.lower()


def _load_plain(
    model_id: str, device: str, dtype: Any, max_seq_length: Optional[int], pooling: Optional[str]
) -> Any:
    """Plain SentenceTransformer loader mirroring the Unsloth path: the repo's
    own modules when it has a modules.json, else Transformer + ``pooling`` +
    Normalize (Unsloth's fallback)."""
    from sentence_transformers import SentenceTransformer

    model_kwargs = {"dtype": dtype}
    if pooling and not _has_sentence_transformers_config(model_id):
        from sentence_transformers.sentence_transformer import modules

        encoder = modules.Transformer(
            model_id, max_seq_length=max_seq_length, model_kwargs=model_kwargs
        )
        width = encoder.get_word_embedding_dimension()
        return SentenceTransformer(
            modules=[encoder, modules.Pooling(width, pooling_mode=pooling), modules.Normalize()],
            device=device,
        )
    model = SentenceTransformer(model_id, device=device, model_kwargs=model_kwargs)
    if max_seq_length:
        model.max_seq_length = max_seq_length
    return model


def _has_sentence_transformers_config(model_id: str) -> bool:
    if Path(model_id).is_dir():
        return (Path(model_id) / "modules.json").is_file()
    try:
        from huggingface_hub import file_exists

        return file_exists(model_id, "modules.json")
    except Exception:  # noqa: BLE001 - offline: let SentenceTransformer decide
        return True
