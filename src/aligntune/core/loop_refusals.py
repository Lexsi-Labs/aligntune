"""Refusals shared by the load sites that bypass ``core/model_loader.py``."""

import logging

logger = logging.getLogger(__name__)

DORY_UNSLOTH_MESSAGE = (
    "Dory's lm_head applies a per-vocab logit scale that Unsloth's fused "
    "loss may skip; use backend='trl'."
)

DORY2_UNSLOTH_MESSAGE = (
    "Dory2 mixes gated delta product (linear-attention) layers with a looped block, and Unsloth has no "
    "patched path for that hybrid; use backend='trl'."
)

_UNSLOTH_MESSAGES = {"dory": DORY_UNSLOTH_MESSAGE, "dory2": DORY2_UNSLOTH_MESSAGE}


def refuse_dory_on_unsloth(model_name, **hub_kwargs):
    """Raise before ``FastLanguageModel.from_pretrained`` loads a Dory or Dory2 checkpoint.

    Call it before any try/except that falls back to another loader.
    """
    kind = dory_checkpoint_type(model_name, **hub_kwargs)
    if kind:
        raise ValueError(_UNSLOTH_MESSAGES[kind])


def is_dory_checkpoint(model_name, **hub_kwargs) -> bool:
    """Whether the checkpoint's ``config.json`` says it is a Dory or Dory2 model."""
    return dory_checkpoint_type(model_name, **hub_kwargs) is not None


def dory_checkpoint_type(model_name, **hub_kwargs):
    """``"dory"`` or ``"dory2"`` when the checkpoint's ``config.json`` says so, else None.

    Reads ``config.json`` as plain JSON (local folder, or the Hub file with
    ``hub_kwargs`` such as revision/token), so no repository code runs. An unreadable
    config (``OSError``, e.g. a gated mirror without a token) counts as not Dory;
    Unsloth then reports its own error when it reads the same config.
    """
    import json
    import os

    try:
        path = os.path.join(str(model_name), "config.json")
        if not os.path.isfile(path):
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(str(model_name), "config.json", **hub_kwargs)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        # ponytail: unreadable config is not checked; add a post-load check on model.config if gated Dory mirrors appear
        logger.warning("Could not read the config of %s to check for Dory: %s", model_name, exc)
        return False
    text_config = data.get("text_config")
    types = {
        data.get("model_type"),
        text_config.get("model_type") if isinstance(text_config, dict) else None,
    }
    return next((kind for kind in ("dory", "dory2") if kind in types), None)

