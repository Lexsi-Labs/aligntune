"""Compatibility helpers for running against different trl versions.

Some trl config defaults and loss normalizers changed between 1.7.1 and
1.15.0. ``legacy_defaults`` pins the 1.7.1 values for changed config
defaults where AlignTune does not pass the field itself, and
``parent_dapo_rescales`` reports what the installed parent's
``GRPOTrainer._compute_loss`` does, so behaviour does not drift silently
with the installed trl.
"""

import dataclasses
import inspect
import logging

logger = logging.getLogger(__name__)

# trl 1.7.1 defaults for fields whose defaults changed in later trl
# (max_completion_length 256 -> 512 and use_bias_correction_kl False -> True
# by 1.12.0). router_aux_loss_coef (0.001 -> None by 1.14.2) is not pinned
# here: trl >= 1.14 raises ValueError for a non-None value on a dense model,
# so it is pinned per model by ``moe_aux_loss_default`` instead.
LEGACY_DEFAULTS = {
    "max_completion_length": 256,
    "use_bias_correction_kl": False,
}


def parent_dapo_rescales(trainer_cls) -> bool:
    """Whether ``trainer_cls._compute_loss`` rescales the DAPO normalizer to
    one accumulation window.

    trl >= 1.15 computes ``num_items_in_batch`` over the whole generation
    batch and rescales it back to one accumulation window in training; 1.7.1
    does not. Detected from the parent's source, not a version string: the
    1.7.1 ``_compute_loss`` also mentions ``steps_per_generation`` (in a
    comment about skipping old-logp computation), so the rescale expression
    is checked as well.
    """
    try:
        source = inspect.getsource(trainer_cls._compute_loss)
    except (OSError, TypeError):
        return False
    # Whitespace-insensitive so line-wrapped source still matches.
    source = "".join(source.split())
    return "steps_per_generation" in source and (
        ".clamp(min=1.0)/self.accelerator.num_processes" in source
    )


def _config_field_names(config_cls) -> set:
    try:
        return {f.name for f in dataclasses.fields(config_cls)}
    except TypeError:
        try:
            return set(inspect.signature(config_cls.__init__).parameters)
        except (TypeError, ValueError):
            return set()


def legacy_defaults(config_cls, given_kwargs) -> dict:
    """Return the trl 1.7.1 values for changed-default fields.

    Only fields that (a) exist on ``config_cls`` and (b) were not already
    given in ``given_kwargs`` (a mapping, or an iterable of field names) are
    returned, so the result can be splatted into the constructor call:
    ``Config(**kwargs, **legacy_defaults(Config, kwargs))``.
    """
    given = set(given_kwargs)
    field_names = _config_field_names(config_cls)
    return {
        name: value
        for name, value in LEGACY_DEFAULTS.items()
        if name in field_names and name not in given
    }


def chat_template_kwargs_default(config_cls, train_config) -> dict:
    """Return ``{"chat_template_kwargs": {"enable_thinking": ...}}`` when supported.

    TRL's ``GRPOTrainer`` ignores per-row ``chat_template_kwargs`` in the dataset
    and reads ``args.chat_template_kwargs`` instead, so ``train.enable_thinking``
    must be passed on ``GRPOConfig`` when the config class exposes that field.
    Returns ``{}`` (and warns if thinking was asked for) when ``config_cls`` lacks
    ``chat_template_kwargs`` (older TRL). ``train.extra_params`` is applied to the
    config afterwards by the caller and replaces the value built here.
    """
    if hasattr(train_config, "get"):
        raw = train_config.get("enable_thinking", False)
    else:
        raw = getattr(train_config, "enable_thinking", False)
    enable_thinking = bool(False if raw is None else raw)
    if "chat_template_kwargs" not in _config_field_names(config_cls):
        if enable_thinking:
            logger.warning(
                "enable_thinking=True is ignored: the installed TRL's %s has no "
                "chat_template_kwargs field. Upgrade TRL to use it.",
                getattr(config_cls, "__name__", config_cls),
            )
        return {}
    return {"chat_template_kwargs": {"enable_thinking": enable_thinking}}


MOE_ROUTER_AUX_LOSS_COEF = 0.001  # trl 1.7.1's default


def moe_aux_loss_default(model, given_kwargs=()) -> dict:
    """``{"router_aux_loss_coef": 0.001}`` for a Mixture-of-Experts model, else ``{}``.

    trl >= 1.14 defaults the coefficient to None, which means each model's own
    value (Mixtral 0.02, OLMoE 0.01, GPT-OSS 0.9) instead of 1.7.1's 0.001.
    A dense model gets nothing, because trl refuses a non-None value there.
    MoE is trl's own test: the text config has ``output_router_logits``. A
    model whose own coefficient is 0 gets nothing, so the loss trl would leave
    off stays off. Nothing is returned when ``router_aux_loss_coef`` is already
    in ``given_kwargs``.
    """
    if model is None or "router_aux_loss_coef" in set(given_kwargs):
        return {}
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    config = getattr(base, "config", None)
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    if text_config is None or not hasattr(text_config, "output_router_logits"):
        return {}
    if not getattr(text_config, "router_aux_loss_coef", 0.0):
        return {}
    return {"router_aux_loss_coef": MOE_ROUTER_AUX_LOSS_COEF}


# The reimplemented GRPO ``_compute_loss`` methods implement grpo/bnpo/dr_grpo/dapo only.
_UNPORTED_LOSS_TYPES = ("cispo", "sapo", "vespo", "luspo")


def refuse_unported_grpo_features(trainer, inputs) -> None:
    """Raise NotImplementedError for trl 1.15 GRPO features the reimplemented losses lack.

    Called at the top of each ``_compute_loss`` override, which would otherwise
    train or evaluate silently differently from trl's own ``_compute_loss``.
    """
    unsupported = []
    loss_type = getattr(trainer, "loss_type", None)
    if loss_type in _UNPORTED_LOSS_TYPES:
        unsupported.append(f"loss_type={loss_type!r}")
    if getattr(trainer, "off_policy_mask_threshold", None) is not None:
        unsupported.append("off_policy_mask_threshold")
    if isinstance(inputs, dict) and inputs.get("tool_mask") is not None:
        unsupported.append("tool_mask (tool calls / environments)")
    # trl 1.15 divides the loss by the accumulation steps in training only; the
    # overrides divide in eval too, so their eval loss differs when steps > 1.
    model = getattr(trainer, "model", None)
    if (
        model is not None
        and not getattr(model, "training", True)
        and getattr(trainer, "current_gradient_accumulation_steps", 1) != 1
    ):
        unsupported.append("eval loss with gradient accumulation > 1 (trl 1.15 eval normalization)")
    if unsupported:
        raise NotImplementedError(
            f"{type(trainer).__name__}._compute_loss is based on trl 1.7.1 and does not "
            f"implement: {', '.join(unsupported)}. Use the plain GRPO trainer for these."
        )


def stable_distillation_kernel_available() -> bool:
    """Whether trl >= 1.9's stable DistillationTrainer can run its loss here.

    The stable trainer's ``_compute_loss`` always routes the JSD through
    ``trl.kernels.chunked_divergence``, a Triton kernel: Triton ships with
    PyTorch on Linux only and the kernel needs CUDA tensors, so on macOS or
    CPU-only machines the trainer crashes at the first loss step
    (``ModuleNotFoundError: No module named 'triton'``). True only when that
    module imports *and* CUDA is available, so callers can fall back to
    trl.experimental.gkd's GKDTrainer, which computes the same generalized
    JSD on full logits with plain torch ops.
    """
    try:
        import trl.kernels.chunked_divergence  # noqa: F401
    except Exception:  # ImportError and anything the kernel import raises
        return False
    import torch

    return torch.cuda.is_available()


def _router_of(model, stack_name):
    parent = model.get_submodule(stack_name.rsplit(".", 1)[0]) if "." in stack_name else model
    for attr in ("gate", "router"):
        router = getattr(parent, attr, None)
        if hasattr(router, "parameters"):
            return router
    return None


def trains_a_router(model) -> bool:
    """True if a router (``gate`` or ``router``) next to an ``experts`` module has a trainable parameter.

    False for dense models, for hybrids with no MoE layer and for the usual LoRA run,
    where the router stays frozen. A router under another name is not seen.
    """
    stacks = (name for name, _ in model.named_modules() if name.split(".")[-1] == "experts")
    routers = (_router_of(model, name) for name in stacks)
    return any(p.requires_grad for router in routers if router is not None for p in router.parameters())
