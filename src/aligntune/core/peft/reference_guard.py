"""Guards for the DPO reference model under PEFT.

With PEFT, TRL's DPO trainer uses the policy model with the adapter switched
off as the reference. That is exact only while every trainable parameter lives
in the adapter (LoRA weights, or ``modules_to_save`` copies -- the toggle
switches those back to the frozen originals). This module holds the checks
that tell the two apart, so a reference that would silently move during
training is caught and a frozen reference model is built instead.
"""
import logging
from typing import Any, List

from .loop_settings import loop_state

logger = logging.getLogger(__name__)


def _adapter_param_names(module: Any) -> set:
    """Local names of the adapter-owned attributes of one PEFT layer.

    ``BaseTunerLayer`` lists the attribute names that hold the adapter
    weights (``adapter_layer_names``, e.g. ``lora_A``/``lora_B``/``vera_A``/
    ``vera_lambda_``/``lokr_w1``) and the extra trainable tensors PEFT keeps
    next to them (``other_param_names``, e.g. ``lora_embedding_A``). A
    parameter whose local name starts with one of these is switched by the
    adapter toggle; everything else is not.
    """
    names = set()
    for attr in list(getattr(module, "adapter_layer_names", [])) + list(
        getattr(module, "other_param_names", [])
    ):
        names.add(attr)
    return names


def trainable_outside_adapter(model: Any) -> List[str]:
    """Names of trainable parameters that the adapter toggle does not cover.

    Membership is decided from PEFT's own metadata, not from name
    substrings: a trainable parameter is adapter-owned when it sits inside a
    ``ModulesToSaveWrapper`` (the toggle switches back to the frozen
    ``original_module``), or in a ``BaseTunerLayer`` whose local name is one
    of that layer's ``adapter_layer_names``/``other_param_names`` entries
    (this covers LoRA, DoRA, VeRA, LoKr and the other PEFT methods, whose
    weight names differ). Everything else trainable is reported. An empty
    list means the adapter toggle is a valid reference model.
    """
    owned = _adapter_owned_names(model)
    return [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and name not in owned
    ]


def _adapter_owned_names(model: Any) -> set:
    """Full parameter names that the adapter toggle switches.

    Walks the model once: every ``ModulesToSaveWrapper`` owns all of its
    parameters (the toggle switches back to the frozen ``original_module``),
    and every ``BaseTunerLayer`` owns the parameters whose local name starts
    with one of its ``adapter_layer_names``/``other_param_names`` entries
    (e.g. ``lora_A.default.weight``, ``vera_lambda_0``, ``lokr_w1``).
    """
    try:
        from peft.tuners.tuners_utils import BaseTunerLayer
        from peft.utils.other import ModulesToSaveWrapper
    except ImportError:  # pragma: no cover - peft is a hard dependency of PEFT runs
        BaseTunerLayer = ()
        ModulesToSaveWrapper = ()

    owned = set()
    for module_name, module in model.named_modules():
        if isinstance(module, ModulesToSaveWrapper):
            for local_name, _ in module.named_parameters():
                owned.add(f"{module_name}.{local_name}" if module_name else local_name)
        elif isinstance(module, BaseTunerLayer):
            prefixes = tuple(_adapter_param_names(module))
            for local_name, _ in module.named_parameters():
                if local_name.startswith(prefixes):
                    owned.add(
                        f"{module_name}.{local_name}" if module_name else local_name
                    )
    return owned


def loop_settings_match(policy: Any, reference: Any) -> None:
    """Check that a looped policy and its reference agree on the loop settings.

    When ``policy.config`` is not a looped model (``loop_state`` raises
    ``ValueError``) there is nothing to compare and None is returned.
    Otherwise the two configs' ``num_passes`` and ``kv_cache_mode`` are
    compared and a ``ValueError`` naming both is raised when they differ.
    """
    try:
        policy_state = loop_state(policy.config)
    except ValueError:
        return None
    reference_state = loop_state(reference.config)
    differing = [
        key
        for key in ("num_passes", "kv_cache_mode")
        if policy_state[key] != reference_state[key]
    ]
    if differing:
        details = "; ".join(
            f"{key}: policy has {policy_state[key]!r}, "
            f"reference has {reference_state[key]!r}"
            for key in differing
        )
        raise ValueError(
            "Loop settings differ between the policy and the reference model: "
            f"{details}"
        )
    return None
