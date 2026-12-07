"""Auto-class selection for causal-LM loading.

Several call sites load a model with ``AutoModelForCausalLM.from_pretrained``,
which refuses a multimodal checkpoint (config ``model_type`` in the image-text
auto mapping, e.g. ``inkling2_loop``). ``core/model_loader.py`` already picks
``AutoModelForImageTextToText`` for those; this module exposes that same
decision as a shared helper so the other loaders can use it.
"""

import json
import logging
from pathlib import Path

from transformers.models.auto.modeling_auto import (
    MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
    MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES,
)

logger = logging.getLogger(__name__)


def auto_class_for(config):
    """Return the auto class that loads ``config``: CausalLM or ImageTextToText.

    Mirrors the decision in ``core/model_loader.py``: a ``model_type`` that is
    not a causal-LM type but is in the image-text-to-text mapping loads with
    ``AutoModelForImageTextToText``; everything else (including a type in
    neither mapping) loads with ``AutoModelForCausalLM``.
    """
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    model_type = getattr(config, "model_type", None)
    if (
        model_type not in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
        and model_type in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
    ):
        return AutoModelForImageTextToText
    return AutoModelForCausalLM


def _refuse_unsloth_prequantized(config, name_or_path) -> None:
    """Fail early on a pre-quantized (bitsandbytes) Inkling checkpoint.

    Unsloth saves Inkling's 3-D expert weights nf4-packed; plain transformers cannot
    read that layout (shape mismatch, then out of memory while it tries). Standard
    architectures with a bitsandbytes ``quantization_config`` still load normally.
    """
    from .peft.loop_targets import INKLING_MODEL_TYPES

    quant = getattr(config, "quantization_config", None)
    method = quant.get("quant_method") if isinstance(quant, dict) else getattr(quant, "quant_method", None)
    types = {getattr(config, "model_type", None), getattr(getattr(config, "text_config", None), "model_type", None)}
    if str(getattr(method, "value", method)) == "bitsandbytes" and types & set(INKLING_MODEL_TYPES):
        raise ValueError(
            f"{name_or_path} is a pre-quantized (bitsandbytes 4-bit) Inkling checkpoint, which transformers "
            "cannot load: Unsloth packs its 3-D expert weights as nf4. Merge the adapter onto the bf16 base "
            "model instead, or load and merge through Unsloth's FastModel."
        )


def load_causal_lm(name_or_path, **kwargs):
    """Load a causal-LM (or image-text-to-text) model from ``name_or_path``.

    Reads the config first to pick the right auto class, then loads with the
    same keyword arguments. A ``config=`` kwarg is used as-is instead of
    reading a config from ``name_or_path``. If the config cannot be read at
    all, the original error is re-raised (chained) so the real cause is
    visible instead of being hidden behind a wrong-class load error.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    config = kwargs.pop("config", None)
    adapter_folder = None
    if config is None:
        config_kwargs = {
            key: kwargs[key]
            for key in (
                "subfolder",
                "token",
                "cache_dir",
                "local_files_only",
                "trust_remote_code",
                "revision",
            )
            if key in kwargs
        }
        # A PEFT adapter (local folder or Hub repo) has an adapter_config.json
        # but no config.json. transformers' own loading resolves the base model
        # from it, so read the config from base_model_name_or_path to pick the
        # class; the model itself is still loaded from the adapter without a
        # config= so that adapter handling stays intact.
        from transformers.utils import find_adapter_config_file

        hub_kwargs = {
            key: config_kwargs[key]
            for key in ("subfolder", "token", "cache_dir", "local_files_only", "revision")
            if key in config_kwargs
        }
        try:
            adapter_file = find_adapter_config_file(str(name_or_path), **hub_kwargs)
        except Exception:
            adapter_file = None  # not an adapter; the AutoConfig read below reports the real error
        if adapter_file is not None and not (Path(name_or_path) / "config.json").exists():
            adapter_folder = name_or_path
            with open(adapter_file, encoding="utf-8") as f:
                adapter_config = json.load(f)
            base = adapter_config.get("base_model_name_or_path")
            if base is None:
                raise OSError(
                    f"Could not read the config of {name_or_path}: "
                    "adapter_config.json has no base_model_name_or_path"
                )
            logger.info(
                "Loading PEFT adapter %s from base %s", name_or_path, base
            )
            # subfolder/revision name a place in the adapter repo, not the base.
            base_kwargs = {
                key: value
                for key, value in config_kwargs.items()
                if key not in ("subfolder", "revision")
            }
            try:
                config = AutoConfig.from_pretrained(base, **base_kwargs)
            except Exception as exc:
                raise OSError(
                    f"Could not read the config of {name_or_path}: {exc}"
                ) from exc
        else:
            try:
                config = AutoConfig.from_pretrained(name_or_path, **config_kwargs)
            except Exception as exc:
                raise OSError(
                    f"Could not read the config of {name_or_path}: {exc}"
                ) from exc
    _refuse_unsloth_prequantized(config, name_or_path)
    model_cls = auto_class_for(config)
    if model_cls is not AutoModelForCausalLM:
        logger.info(
            "Loading %s with %s",
            getattr(config, "model_type", "?"),
            model_cls.__name__,
        )
    if adapter_folder is not None:
        # The adapter's subfolder/revision go to the adapter lookup only;
        # transformers would otherwise apply them to the base repo as well.
        adapter_kwargs = dict(kwargs.pop("adapter_kwargs", None) or {})
        for key in ("subfolder", "revision"):
            if key in kwargs:
                adapter_kwargs[key] = kwargs.pop(key)
        if adapter_kwargs:
            kwargs["adapter_kwargs"] = adapter_kwargs
        return model_cls.from_pretrained(name_or_path, **kwargs)
    return model_cls.from_pretrained(name_or_path, config=config, **kwargs)
