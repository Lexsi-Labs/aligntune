"""Loop settings for the looped architectures (Inkling, Dory, Dory2).

The looped models read a few config attributes at every forward pass
(``loop_num_passes`` on Inkling, ``n_recurrent_loops`` and
``recurrent_kv_cache_mode`` on Dory and Dory2). This module holds the pure helpers that
read, validate, apply and persist those settings, so every backend can share
them. ``sampling`` and ``adapter_dropout`` (Loop Dropout, Dory only) are used
by the TRL text SFT trainer (see ``loop_sampling``).
"""
import json
import logging
import os
import re
from typing import Any, Dict, Optional

from .loop_targets import LOOP_MODEL_TYPES

_COMMIT_HASH_RE = re.compile(r"[0-9a-f]{40}")

logger = logging.getLogger(__name__)

LOOP_CARD_NAME = "aligntune_loop.json"

# Per model_type: the config attribute names for the number of passes and the
# kv-cache mode. ``kv_attr`` is None when the model has no such setting (the
# Inklings loop a fixed number of times and keep no mode switch).
LOOP_FIELDS: Dict[str, Dict[str, Optional[str]]] = {
    "inkling2_loop_text": {
        "passes_attr": "loop_num_passes",
        "kv_attr": None,
    },
    "inkling2_loop": {
        # The multimodal wrapper keeps the text model's settings on text_config.
        "passes_attr": "loop_num_passes",
        "kv_attr": None,
        "sub_config": "text_config",
    },
    "dory": {
        "passes_attr": "n_recurrent_loops",
        "kv_attr": "recurrent_kv_cache_mode",
    },
    "dory2": {
        "passes_attr": "n_recurrent_loops",
        "kv_attr": "recurrent_kv_cache_mode",
    },
}

# Dory2's PyTorch model keeps one KV cache per loop only; "last_loop" exists in vLLM and llama.cpp serving.
DORY2_LAST_LOOP_MESSAGE = (
    "kv_cache_mode='last_loop' is not available for dory2 on the Hugging Face / TRL path: the PyTorch model keeps "
    "one cache per loop ('per_loop'). 'last_loop' is a vLLM and llama.cpp serving mode; set kv_cache_mode to "
    "'per_loop' (or leave it out)."
)


def _fields_for(config: Any) -> Dict[str, Optional[str]]:
    """The LOOP_FIELDS entry for ``config``, or None when not a looped model."""
    model_type = getattr(config, "model_type", None)
    return LOOP_FIELDS.get(model_type)


def _sub_config(config: Any, fields: Dict[str, Optional[str]]) -> Any:
    """The config object that actually carries the loop attributes.

    The multimodal Inkling wrapper keeps them on ``text_config``; every other
    looped model carries them on the config itself.
    """
    sub = fields.get("sub_config")
    if sub:
        return getattr(config, sub)
    return config


def loop_state(config: Any) -> Dict[str, Any]:
    """The loop settings of ``config`` as a plain dict.

    Returns ``{"model_type", "num_passes", "kv_cache_mode"}``; ``kv_cache_mode``
    is None for the Inklings. Raises ValueError when ``config`` is not a looped
    model.
    """
    fields = _fields_for(config)
    if fields is None:
        raise ValueError(
            f"not a looped model: model_type "
            f"{getattr(config, 'model_type', None)!r} is not one of "
            f"{list(LOOP_MODEL_TYPES)}"
        )
    sub = _sub_config(config, fields)
    state: Dict[str, Any] = {
        "model_type": config.model_type,
        "num_passes": getattr(sub, fields["passes_attr"]),
        "kv_cache_mode": None,
    }
    if fields["kv_attr"] is not None:
        state["kv_cache_mode"] = getattr(sub, fields["kv_attr"])
    return state


def apply_loop_settings(config: Any, settings: Optional[Dict[str, Any]]) -> Any:
    """Apply a settings dict to a looped model's config, in place.

    ``settings`` may contain:

    - ``num_passes``: an int >= 1, written to the model's passes attribute.
    - ``kv_cache_mode``: "per_loop" or "last_loop", Dory only; dory2 accepts
      "per_loop" only (a ValueError names the serving engines that have
      "last_loop").
    - ``sampling``: the per-step depth sampling spec; accepted here and used
      by the TRL text SFT trainer (see ``loop_sampling``).
    - ``adapter_dropout``: the Loop Dropout rate, a float in [0, 1); accepted
      here and applied by the TRL text SFT trainer (see ``LoopDropout``). A
      non-zero value is a ValueError on a model other than Dory, or on Dory in
      ``last_loop`` mode.

    Any other key is a ValueError naming it. An empty or None ``settings``
    returns ``config`` unchanged. A non-looped config with non-empty settings
    is a ValueError. Mutates and returns the same config.
    """
    if not settings:
        return config
    fields = _fields_for(config)
    if fields is None:
        raise ValueError(
            f"not a looped model: model_type "
            f"{getattr(config, 'model_type', None)!r} is not one of "
            f"{list(LOOP_MODEL_TYPES)}"
        )
    for key in settings:
        if key not in ("num_passes", "kv_cache_mode", "sampling", "adapter_dropout"):
            raise ValueError(f"unknown loop setting: {key!r}")

    adapter_dropout = settings.get("adapter_dropout")
    if adapter_dropout is not None:
        if (
            not isinstance(adapter_dropout, (int, float))
            or isinstance(adapter_dropout, bool)
            or not 0 <= adapter_dropout < 1
        ):
            raise ValueError(f"adapter_dropout must be in [0, 1), got {adapter_dropout!r}")
        if adapter_dropout and config.model_type == "dory2":
            raise ValueError(
                "Loop Dropout (adapter_dropout) is not implemented for dory2 (it is written for Dory's "
                "recurrent layers); set adapter_dropout to null or 0."
            )
        if adapter_dropout and config.model_type != "dory":
            raise ValueError(
                f"Loop Dropout (adapter_dropout) is implemented for Dory only, not "
                f"for {config.model_type!r}; set adapter_dropout to null or 0."
            )

    sub = _sub_config(config, fields)
    num_passes = settings.get("num_passes")
    if num_passes is not None:
        if not isinstance(num_passes, int) or isinstance(num_passes, bool) or num_passes < 1:
            raise ValueError(f"num_passes must be an int >= 1, got {num_passes!r}")
        setattr(sub, fields["passes_attr"], num_passes)

    kv_mode = settings.get("kv_cache_mode")
    if kv_mode is not None:
        if fields["kv_attr"] is None:
            raise ValueError(
                f"kv_cache_mode applies to Dory only, not to "
                f"{config.model_type!r}"
            )
        if kv_mode not in ("per_loop", "last_loop"):
            raise ValueError(
                f"kv_cache_mode must be 'per_loop' or 'last_loop', got {kv_mode!r}"
            )
        if kv_mode == "last_loop" and config.model_type == "dory2":
            raise ValueError(DORY2_LAST_LOOP_MESSAGE)
        setattr(sub, fields["kv_attr"], kv_mode)

    if adapter_dropout and getattr(sub, "recurrent_kv_cache_mode", None) != "per_loop":
        raise ValueError(
            "Loop Dropout (adapter_dropout) needs model.loop.kv_cache_mode: per_loop "
            "(recurrent_kv_cache_mode='per_loop')."
        )

    return config


def apply_loop_settings_to_reference(trainer: Any, settings: Optional[Dict[str, Any]]) -> None:
    """Apply ``model.loop`` settings to the reference model a trl trainer built itself.

    trl's GRPOTrainer has no ``ref_model`` argument: for a full fine-tune it loads
    the reference from the checkpoint path, so it gets the checkpoint's loop
    settings, not the policy's. No-op without settings or a reference (PEFT,
    beta=0).
    """
    ref = getattr(trainer, "ref_model", None)
    if not settings or ref is None:
        return
    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is not None:
        ref = accelerator.unwrap_model(ref)
    apply_loop_settings(ref.config, settings)


def require_no_sampling(config_or_loop_dict: Any, trainer_name: str) -> None:
    """Raise when a non-SFT trainer is set up with ``model.loop.sampling`` or
    a non-zero ``model.loop.adapter_dropout``.

    ``config_or_loop_dict`` is either the model block of a config (an object
    with a ``loop`` attribute) or the ``loop`` dict itself. Both settings are
    only honoured by the TRL text SFT trainer, so every other trainer must
    refuse them rather than silently ignore them.
    """
    loop = getattr(config_or_loop_dict, "loop", None)
    if loop is None and isinstance(config_or_loop_dict, dict):
        loop = config_or_loop_dict.get("loop")
    if loop is None and isinstance(config_or_loop_dict, dict):
        loop = config_or_loop_dict
    if not loop:
        return
    for key in ("sampling", "adapter_dropout"):
        value = loop.get(key) if isinstance(loop, dict) else getattr(loop, key, None)
        if value:
            raise ValueError(
                f"loop.{key} is only supported by the TRL text SFT trainer; "
                f"{trainer_name} would ignore it"
            )


def require_registered_loop_model(config: Any) -> Optional[str]:
    """Return the registered loop model_type of ``config`` (or its ``text_config``),
    None for a model that is not looped.

    Raises when ``config`` looks looped (``is_looped_config``: a loop-count
    attribute) but no model_type is in ``LOOP_MODEL_TYPES``: every loop helper
    keys on the registered type, so such a model would pass them silently.
    """
    from .loop_targets import is_looped_config

    for candidate in (config, getattr(config, "text_config", None)):
        model_type = getattr(candidate, "model_type", None)
        if model_type in LOOP_MODEL_TYPES:
            return model_type
    if is_looped_config(config):
        raise ValueError(
            f"unsupported looped model (model_type={getattr(config, 'model_type', None)!r}): it has a "
            f"loop-count attribute but is not one of {LOOP_MODEL_TYPES}; add it to LOOP_MODEL_TYPES "
            "in core/peft/loop_targets.py with its LoRA targets and quantization skip-list first."
        )
    return None


def require_pinned_revision(
    name_or_path: Any,
    trust_remote_code: Any,
    revision: Any = None,
    looped: bool = False,
    config_dict: Optional[Dict[str, Any]] = None,
    token: Any = None,
) -> None:
    """Refuse an unpinned Hub load of a looped model whose code comes from the repository.

    Raises ValueError when ``trust_remote_code`` is on, ``name_or_path`` is not a
    local folder, ``revision`` is not a 40-character commit hash, and the Hub
    config (``config_dict``, else read as JSON without running any code) has an
    ``auto_map`` (repository code would run) and is looped (``looped``, or a loop
    model_type / loop-count key in it or its ``text_config``). Models whose class
    ships with transformers (Dory, Inkling) have no ``auto_map`` and pass.
    """
    if not trust_remote_code or os.path.isdir(str(name_or_path)):
        return
    if isinstance(revision, str) and _COMMIT_HASH_RE.fullmatch(revision):
        return
    if config_dict is None:
        try:
            from transformers import PretrainedConfig

            config_dict, _ = PretrainedConfig.get_config_dict(
                str(name_or_path), revision=revision, **({"token": token} if token else {})
            )
        except Exception as e:
            # fail closed: an unreadable (e.g. gated) config must not skip the
            # check and then run repository code with the token
            raise ValueError(
                f"trust_remote_code=True but the config of '{name_or_path}' could not be read "
                f"({type(e).__name__}: {e}), so it cannot be checked for repository code. Pass a "
                "token with access, pin model_init_kwargs: {'revision': <40-character commit hash>}, "
                "load from a local folder, or set trust_remote_code=False."
            ) from e
    if "auto_map" not in config_dict:
        return
    looped = looped or any(
        part.get("model_type") in LOOP_MODEL_TYPES or "loop_num_passes" in part or "n_recurrent_loops" in part
        for part in (config_dict, config_dict.get("text_config") or {})
    )
    if not looped:
        return
    raise ValueError(
        "trust_remote_code=True runs repository code from the Hub (its config has an "
        "auto_map); a looped model must be pinned to a commit: set model_init_kwargs: "
        "{'revision': <40-character commit hash>} for '"
        + str(name_or_path)
        + "'"
        + (f" (got revision {revision!r})" if revision else "")
        + ", or load from a local folder."
    )


def write_loop_card(
    folder: Any, config: Any, sampling: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """Write ``aligntune_loop.json`` with the config's loop state into folder.

    ``sampling`` is the per-step depth sampling spec (``values``, ``probs`` and
    ``seed``) when sampling was used, else None; it is recorded in the card.
    A no-op (returns None) for non-looped configs; otherwise returns the state
    written.
    """
    try:
        state = loop_state(config)
    except ValueError:
        return None
    state["sampling"] = sampling
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(str(folder), LOOP_CARD_NAME)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    return state


def read_loop_card(folder: Any) -> Optional[Dict[str, Any]]:
    """The loop card saved in ``folder``, or None when there is none."""
    path = os.path.join(str(folder), LOOP_CARD_NAME)
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def loop_mismatch(folder: Any, config: Any) -> Optional[str]:
    """A message when the saved card and the current config disagree.

    Compares ``num_passes`` and ``kv_cache_mode``. Returns None when there is
    no card, the config is not looped, or the two agree.
    """
    saved = read_loop_card(folder)
    if saved is None:
        return None
    try:
        current = loop_state(config)
    except ValueError:
        return None
    diffs = []
    for key in ("num_passes", "kv_cache_mode"):
        if saved.get(key) != current.get(key):
            diffs.append(f"{key}: card has {saved.get(key)!r}, config has {current.get(key)!r}")
    if not diffs:
        return None
    return f"Loop settings differ from the saved card in {folder}: " + "; ".join(diffs)


def warn_on_loop_mismatch(folder: Any, config: Any) -> None:
    """Log ``loop_mismatch`` as a warning, when there is one."""
    message = loop_mismatch(folder, config)
    if message:
        logger.warning(message)


def apply_loop_card(folder: Any, config: Any) -> bool:
    """Apply the loop card saved in ``folder`` to ``config``, in place.

    When ``folder`` holds a loop card and ``config`` is a looped model, the
    card's ``num_passes`` (and ``kv_cache_mode``, Dory only, skipped when the
    card has none) are applied to the config and True is returned. Anything
    else -- no card, a non-looped config -- is a no-op returning False.
    """
    card = read_loop_card(folder)
    if card is None:
        return False
    if _fields_for(config) is None:
        return False
    settings: Dict[str, Any] = {"num_passes": card.get("num_passes")}
    kv_mode = card.get("kv_cache_mode")
    if kv_mode is not None:
        settings["kv_cache_mode"] = kv_mode
    apply_loop_settings(config, settings)
    return True


def copy_loop_card(src_folder: Any, dst_folder: Any) -> bool:
    """Copy the loop card from ``src_folder`` to ``dst_folder``.

    Returns True when a card existed and was copied, False otherwise.
    """
    card = read_loop_card(src_folder)
    if card is None:
        return False
    os.makedirs(dst_folder, exist_ok=True)
    with open(os.path.join(str(dst_folder), LOOP_CARD_NAME), "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2, sort_keys=True)
    return True


def loop_card_config(model: Any) -> Any:
    """The config a saved model's loop card should be written from.

    Unwraps a PEFT model to its base model via ``get_base_model()`` when the
    callable exists; anything else is returned unchanged. Returns the base
    model's ``config``, or None when the model has no config at all.
    """
    base = model
    if callable(getattr(base, "get_base_model", None)):
        base = base.get_base_model()
    return getattr(base, "config", None)


def check_kv_mode_for_rl(model_or_config: Any, offline: bool = False) -> None:
    """Refuse RL on a Dory model or config whose kv-cache mode is ``last_loop``.

    Accepts a model (PEFT-wrapped or not) or a config. Cached generation under
    ``last_loop`` differs from the full forward, so rollout and trainer
    log-probs would not match; raises ValueError telling the user to use
    ``per_loop``. No-op otherwise, including for non-looped models.
    """
    model = model_or_config
    if hasattr(model, "get_base_model"):
        model = model.get_base_model()
    config = getattr(model, "config", model)
    mode = getattr(config, "recurrent_kv_cache_mode", None)
    if mode is None:
        text_config = getattr(config, "text_config", None)
        mode = getattr(text_config, "recurrent_kv_cache_mode", None)
    if mode == "last_loop" and offline:
        # Offline preference trainers (DPO, ORPO) never generate.
        raise ValueError(
            "recurrent_kv_cache_mode='last_loop' is not supported for preference "
            "training: the trainer scores responses with the full forward, but the "
            "model would generate through a last_loop cache that differs from it. "
            "Use recurrent_kv_cache_mode='per_loop'."
        )
    if mode == "last_loop":
        raise ValueError(
            "recurrent_kv_cache_mode='last_loop' cannot be used for RL: cached "
            "generation under last_loop differs from the full forward, so "
            "rollout and trainer log-probs would not match. Use "
            "recurrent_kv_cache_mode='per_loop'."
        )
