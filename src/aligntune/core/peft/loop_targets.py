"""
Default LoRA targets and guards for the looped architectures (Inkling, Dory, Dory2).

Inkling's attention projections are wrapper modules: ``q_proj`` is an
``Inkling2LoopQueryProjection`` whose real ``nn.Linear`` sits at ``q_proj.linear``.
PEFT rejects the wrapper, so the dotted names are the targets. The loop message
gates (``*_message_gate``) and the attention output gates (Inkling's
``o_proj.gate_proj``, Dory's ``self_attn.gate_proj``) are also linears, but adapting them is only useful when asked for by name.

Dory2 keeps its mixers under ``layers.N.mixer`` (GDP ``q/k/v/z/out_proj``, attention ``q/k/v/o_proj``, MLP
``up/down_proj``). Its small, zero-initialised loop modules (``loop_conditioning`` in every recurrent and output layer,
``loop_seam``, ``loop_conditioner``, ``state_update``) are linears too, and ``loop_conditioning`` has its own
``up_proj`` and ``down_proj``: a bare ``up_proj`` or ``all-linear`` would reach them, so they count as gates and are
adapted only when named with their full module path.
"""
import os
from typing import Any, Dict, List, Optional, Sequence

# Every model_type that is a looped architecture. One place, so a new looped
# model is added once.
LOOP_MODEL_TYPES = ("inkling2_loop", "inkling2_loop_text", "dory", "dory2")

# Inkling only: the attention projections are wrappers around a real nn.Linear.
INKLING_MODEL_TYPES = ("inkling2_loop", "inkling2_loop_text")

# Models with loop message gates (Inkling): keep these out of 4-bit/8-bit.
MESSAGE_GATE_MODEL_TYPES = INKLING_MODEL_TYPES

ATTENTION_LINEAR_TARGETS = ("q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear")

# Dory2's loop modules (name shapes: layers.N.loop_conditioning.*, loop_seam.*, loop_conditioner.mlp.*, state_update.proj).
DORY2_LOOP_MODULE_PATTERNS = ("loop_conditioning", "loop_seam", "loop_conditioner", "state_update")

GATE_PATTERNS = ("message_gate", "o_proj.gate_proj", "self_attn.gate_proj") + DORY2_LOOP_MODULE_PATTERNS

# Default LoRA targets of Dory2: the mixer projections of the GDP and attention layers (the MLP is not adapted unless asked for).
DORY2_DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "out_proj")


def is_loop_model(model_type: Optional[str]) -> bool:
    """Whether ``model_type`` (a config's ``model_type``) is a looped architecture."""
    return model_type in LOOP_MODEL_TYPES


def is_looped_config(config: Any) -> bool:
    """Whether a config object belongs to a looped architecture.

    True when the config's ``model_type`` (or a multimodal wrapper's
    ``text_config.model_type``) is one of ``LOOP_MODEL_TYPES``, or when the
    config (or its ``text_config``) carries a loop-count attribute
    (``loop_num_passes`` on the Inklings, ``n_recurrent_loops`` on Dory).
    The attribute check keeps a new looped model, not yet in
    ``LOOP_MODEL_TYPES``, from passing silently.
    """
    if config is None:
        return False
    configs = [config, getattr(config, "text_config", None)]
    for candidate in configs:
        if candidate is None:
            continue
        if getattr(candidate, "model_type", None) in LOOP_MODEL_TYPES:
            return True
        if getattr(candidate, "loop_num_passes", None) is not None:
            return True
        if getattr(candidate, "n_recurrent_loops", None) is not None:
            return True
    return False


def is_message_gate_model(model_type: Optional[str]) -> bool:
    """Whether ``model_type`` is a looped architecture with message gates (Inkling)."""
    return model_type in MESSAGE_GATE_MODEL_TYPES


def is_gate_name(name: str) -> bool:
    """Whether a module name is a loop or attention-output gate."""
    return any(pattern in name for pattern in GATE_PATTERNS)


def loop_attention_targets(available_modules: Sequence[str]) -> List[str]:
    """
    The Inkling attention projections, as the dotted names PEFT accepts.

    ``q_proj`` itself is a wrapper module PEFT refuses, so the target is the
    ``nn.Linear`` inside it (``q_proj.linear``). Only names that exist on the
    model are returned; empty for a model without them.
    """
    available = set(available_modules)
    return [
        name for name in ATTENTION_LINEAR_TARGETS
        if any(n == name or n.endswith("." + name) for n in available)
    ]


def _linear_suffixes(chosen: Sequence[str], all_modules: Sequence[str]) -> List[str]:
    """
    The shortest dotted suffix of each chosen linear that PEFT's suffix match
    (``name == key or name.endswith("." + key)``) sends to chosen linears only.

    ``gate_proj`` on Dory also names the attention gate, so it becomes
    ``mlp.gate_proj``; ``q_proj`` on Inkling names the wrapper, so its linear
    becomes ``q_proj.linear``. Names that are already unambiguous stay short.
    """
    chosen_set = set(chosen)
    out: List[str] = []
    for name in chosen:
        parts = name.split(".")
        for i in range(len(parts) - 1, -1, -1):
            suffix = ".".join(parts[i:])
            hits = [m for m in all_modules if m == suffix or m.endswith("." + suffix)]
            if all(m in chosen_set for m in hits):
                break
        if suffix not in out:
            out.append(suffix)
    return out


def with_loop_targets(
    target_modules: List[str],
    available_modules: Sequence[str],
    model_type: Optional[str],
    default_targets: bool,
    model: Any = None,
) -> List[str]:
    """
    Resolve LoRA targets on a looped model to real ``nn.Linear`` modules, with
    the gates left out.

    Default targets on Inkling become the attention linears (``q_proj.linear``
    and friends); Dory keeps the plain names it already works with. A target the
    caller chose (``q_proj``, ``down_proj``, the leaves of ``all-linear``) is
    resolved against the model's linears: a wrapper name such as Inkling's
    ``q_proj`` reaches the ``nn.Linear`` inside it, and gates (the loop message
    gates, Inkling's ``o_proj.gate_proj``, Dory's ``self_attn.gate_proj``) are
    dropped, so ``gate_proj`` means the MLP gate. A gate is adapted only when
    the caller names it with its gate part (``q_message_gate``,
    ``o_proj.gate_proj``, ``self_attn.gate_proj``); those names pass unchanged.
    If nothing but gates matches and no gate was named, raise.
    """
    if not is_loop_model(model_type):
        return target_modules

    if default_targets:
        if model_type == "dory2":
            available = list(available_modules)
            return [
                name for name in DORY2_DEFAULT_TARGETS
                if any(n == name or n.endswith("." + name) for n in available)
            ] or target_modules
        loop_targets = loop_attention_targets(available_modules)
        return loop_targets or target_modules

    requested = [str(name) for name in target_modules]
    gate_names = [name for name in requested if is_gate_name(name)]
    others = [name for name in requested if not is_gate_name(name)]
    if model is None:
        return target_modules

    import torch.nn as nn

    all_modules = [name for name, _ in model.named_modules()]
    linears = [name for name, module in model.named_modules() if isinstance(module, nn.Linear)]

    def matches(name: str, key: str) -> bool:
        return any(
            name == k or name.endswith("." + k) for k in (key, key + ".linear")
        )

    matched = [name for name in linears if any(matches(name, key) for key in others)]
    chosen = [name for name in matched if not is_gate_name(name)]
    resolved = gate_names + _linear_suffixes(chosen, all_modules)

    if others and not chosen and not gate_names:
        examples = ", ".join(sorted(matched)[:5]) or "none"
        raise ValueError(
            f"LoRA target modules {requested} match no adaptable linear on this "
            f"looped model (model_type={model_type}); only loop gates match, for "
            f"example: {examples}. Gates are adapted only when named with their "
            "gate part (a name containing 'message_gate', 'o_proj.gate_proj', "
            "'self_attn.gate_proj', or on Dory2 'loop_conditioning', 'loop_seam', "
            "'loop_conditioner' or 'state_update'). The Inkling experts are fused 3-D "
            "parameters and are not adapted. Otherwise name the "
            "attention projections, for example q_proj, k_proj, v_proj, o_proj."
        )
    return resolved


def loop_quantization_skip_modules(model_type: Optional[str]) -> List[str]:
    """
    ``llm_int8_skip_modules`` entries for a looped model.

    Two entries, each for a different reason:

    * ``"lm_head"`` — transformers only adds its default skips (``lm_head``)
      when ``llm_int8_skip_modules`` is ``None``. Setting any list disables
      that default, so we must include ``lm_head`` explicitly.
    * ``r".*message_gate"`` — the loop message gates (``q_message_gate``,
      ``k_message_gate``, ``v_message_gate``) are linears that must stay
      unquantized. ``should_convert_module`` matches a skip pattern from
      the *start* of the module name up to a module boundary (as a regex),
      or as a suffix; a bare ``"message_gate"`` matches neither
      ``"model.layers.2.q_message_gate.down_proj"`` nor any other gate,
      so the pattern must be a regex that reaches the gate from the start.

    Dory2 gets ``lm_head`` plus one regex per loop module family (see
    ``DORY2_LOOP_MODULE_PATTERNS``): the loop-conditioning heads and adapter,
    the loop seam, the conditioner and the state update are small, start at
    zero and set how each loop behaves, so they stay in the compute dtype
    instead of 4-bit. The regexes reach the module from the start of its name
    (``model.layers.7.loop_conditioning.up_proj``).

    Empty for every other architecture (Dory has no message gates; its
    attention output gate is a plain ``gate_proj`` the caller already
    controls).
    """
    if is_message_gate_model(model_type):
        return ["lm_head", r".*message_gate"]
    if model_type == "dory2":
        return ["lm_head"] + [rf".*{name}" for name in DORY2_LOOP_MODULE_PATTERNS]
    return []


def config_model_type(name_or_path: Any, **kwargs: Any) -> Optional[str]:
    """``model_type`` from a checkpoint's config JSON, read without running repository code.

    None when the config cannot be read (the real load reports that).
    """
    try:
        from transformers import PretrainedConfig

        config_dict, _ = PretrainedConfig.get_config_dict(str(name_or_path), **kwargs)
    except Exception:
        return None
    return config_dict.get("model_type")


def apply_loop_skip_modules(
    quantization_config: Optional[Any], model_type: Optional[str]
) -> Optional[Any]:
    """
    Merge the loop skip-list into ``quantization_config.llm_int8_skip_modules``.

    If the model has loop skips (Inkling), the union of any entries already
    on the config and the loop list is set, preserving order and removing
    duplicates. No-op for other models and for a ``None`` config. Returns
    the config.
    """
    if quantization_config is None:
        return quantization_config
    skip_modules = loop_quantization_skip_modules(model_type)
    if not skip_modules:
        return quantization_config
    existing = quantization_config.llm_int8_skip_modules or []
    merged = list(existing)
    for entry in skip_modules:
        if entry not in merged:
            merged.append(entry)
    quantization_config.llm_int8_skip_modules = merged
    return quantization_config


def check_loop_checkpointing(
    model_type: Optional[str],
    gradient_checkpointing_kwargs: Optional[Dict[str, Any]],
    world_size: int = 1,
) -> None:
    """
    Refuse ``use_reentrant=True`` gradient checkpointing for a looped model
    under DDP: with more than one loop pass the reentrant checkpoint crashes.
    Non-looped models and single-process runs are left alone.
    """
    if not is_loop_model(model_type) or world_size <= 1:
        return
    kwargs = gradient_checkpointing_kwargs or {}
    if kwargs.get("use_reentrant") is True:
        raise ValueError(
            f"use_reentrant=True crashes looped models (model_type={model_type}) "
            f"under DDP (world_size={world_size}); set use_reentrant: false in "
            "gradient_checkpointing_kwargs."
        )


def check_model_checkpointing(model: Any, train_cfg: Any) -> None:
    """
    Refuse reentrant gradient checkpointing for a looped model under DDP,
    reading everything from the objects a trainer already holds: the loaded
    model (its ``config.model_type``, or ``config.text_config.model_type``
    for a multimodal wrapper) and the training config. Returns ``None``.
    """
    config = getattr(model, "config", None)
    if not is_looped_config(config):
        return
    model_type = getattr(config, "model_type", None)
    if model_type not in LOOP_MODEL_TYPES:
        text_config = getattr(config, "text_config", None)
        model_type = getattr(text_config, "model_type", None)
    check_loop_checkpointing(
        model_type,
        getattr(train_cfg, "gradient_checkpointing_kwargs", None),
        world_size_from_env(),
    )


def world_size_from_env() -> int:
    """The DDP world size from the environment, 1 outside distributed training."""
    try:
        return max(1, int(os.environ.get("WORLD_SIZE", "1")))
    except ValueError:
        return 1
