"""Full-logits fallback for trl's fused LM head.

trl 1.15's ``add_fused_lm_head`` (``trl/trainer/utils.py``) replaces
``model.forward`` so ``model(..., fused_lm_head=True)`` runs the backbone and
multiplies the hidden states by ``lm_head.weight`` directly. That skips any
custom ``lm_head.forward``: a head that does more than a matmul + bias — Dory
1.0's ``DoryLMHead`` multiplies the logits by a learned per-vocab
``logit_scale`` — then trains against the wrong logits (SFT loss stuck at
ln(vocab), DPO flat).

``install()`` wraps ``add_fused_lm_head`` in ``trl.trainer.utils`` and in every
trl trainer module that bound the name, so models whose head overrides
``Linear.forward`` get :func:`add_full_logits_head` instead, which computes the
per-token log-probabilities from the model's own forward. Unlike the fused
head, that materialises the full ``(batch, seq_len, vocab)`` logits — the
memory the fused head saves is paid, for those models only.
"""

from __future__ import annotations

import functools
import logging
import sys
import types
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)

# trl modules that bind `add_fused_lm_head` by name at import time. Only the
# ones already in sys.modules are rebound, so aligntune.backends.trl's lazy
# trainer imports stay lazy.
_TRL_MODULES = (
    "trl.trainer",
    "trl.trainer.sft_trainer",
    "trl.trainer.dpo_trainer",
    "trl.trainer.grpo_trainer",
    "trl.trainer.kto_trainer",
    "trl.trainer.rloo_trainer",
    "trl.experimental.async_grpo.async_grpo_trainer",
)

_WRAPPER_FLAG = "_aligntune_full_logits_head"
_logged: set = set()  # the reasons already logged in this process: a run logs each once, not once per model


def _warn_once(reason: str, message: str, *args) -> None:
    """Log the fallback once per run (the policy and the reference model share it), on rank 0 only."""
    if reason in _logged:
        return
    _logged.add(reason)
    from ...utils.rank import is_rank_zero

    if is_rank_zero():
        logger.warning(message, *args)


def head_needs_full_logits(model) -> bool:
    """Whether the model's LM head does more than a matmul + bias.

    True when ``type(model.get_output_embeddings()).forward`` is not
    ``torch.nn.Linear.forward`` — a head whose ``forward`` the fused head would
    skip. Accepts a PEFT-wrapped model (unwrapped with ``get_base_model()``).
    False when there is no output embedding.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    get_embeddings = getattr(base, "get_output_embeddings", None)
    if get_embeddings is None:
        return False
    head = get_embeddings()
    if head is None:
        return False
    return type(head).forward is not torch.nn.Linear.forward


@dataclass
class _FullLogitsLMOutput:
    """Fallback output when trl has no ``FusedCausalLMOutput`` (pre-1.15)."""

    loss: torch.Tensor | None = None
    log_probs: torch.Tensor | None = None
    entropy: torch.Tensor | None = None
    log_sum_sq_probs: torch.Tensor | None = None
    mean_logits: torch.Tensor | None = None
    is_top1: torch.Tensor | None = None
    label_mask: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None


_fused_output_cls = None


def _get_output_cls():
    global _fused_output_cls
    if _fused_output_cls is None:
        try:
            from trl.trainer.utils import FusedCausalLMOutput as cls
        except ImportError:
            cls = _FullLogitsLMOutput
        _fused_output_cls = cls
    return _fused_output_cls


def add_full_logits_head(
    model,
    temperature: float = 1.0,
    cast_lm_head_to_fp32: bool = False,
    outputs: tuple[str, ...] = ("log_probs",),
) -> None:
    """Patch ``model.forward`` so ``model(..., fused_lm_head=True)`` returns
    per-token log-probabilities computed from the model's own forward —
    including any custom ``lm_head.forward``.

    Same contract as trl's ``add_fused_lm_head``: the same keyword arguments,
    the same ``fused_lm_head`` / ``labels`` / ``shift_labels`` /
    ``num_items_in_batch`` handling, and a ``FusedCausalLMOutput`` with
    ``log_probs``, the requested extra fields, ``label_mask`` and ``aux_loss``.
    The original forward is called without labels, its ``.logits`` are shifted
    exactly as trl shifts (``labels[:, 1:]`` against ``logits[:, :-1]``, or
    ``shift_labels`` unshifted), divided by ``temperature``, and run through a
    float32 log-softmax. ``entropy`` is differentiable;
    ``log_sum_sq_probs``, ``mean_logits`` and ``is_top1`` are not, matching
    trl's kernel.

    Not fused: this materialises the full ``(batch, seq_len, vocab)`` logits —
    the memory the fused head saves is paid here. Use it only for models whose
    LM head overrides ``Linear.forward`` (see :func:`head_needs_full_logits`).
    """
    original_forward = model.forward
    text_config = model.config.get_text_config()

    # Keep the original signature: `generate` validates its model kwargs against it
    @functools.wraps(type(model).forward)
    def _full_logits_forward(
        self, *args, fused_lm_head=False, labels=None, shift_labels=None, num_items_in_batch=None, **kwargs
    ):
        if not fused_lm_head:
            if labels is not None:
                kwargs["labels"] = labels
            if shift_labels is not None:
                kwargs["shift_labels"] = shift_labels
            if num_items_in_batch is not None:
                kwargs["num_items_in_batch"] = num_items_in_batch
            return original_forward(*args, **kwargs)
        if labels is None and shift_labels is None:
            return original_forward(*args, **kwargs)

        kwargs["use_cache"] = False
        # MoE models: like the model's own forward, request router logits when
        # the config asks for them, so `aux_loss` can be picked up below.
        if getattr(text_config, "output_router_logits", False):
            kwargs.setdefault("output_router_logits", True)
        if cast_lm_head_to_fp32:
            # The head projection runs inside the model's own forward here, so
            # the whole forward is taken out of autocast (heavier than trl's
            # head-only cast, but the projection still lands in float32).
            with torch.autocast(self.device.type, enabled=False):
                original_output = original_forward(*args, **kwargs)
        else:
            original_output = original_forward(*args, **kwargs)

        logits = original_output.logits
        if shift_labels is None:
            logits = logits[:, :-1]
            labels = labels[:, 1:]
        else:
            labels = shift_labels
        mask = labels != -100
        # float32 for the log-probability math, like the fused head's kernel
        z = logits.float() / temperature
        flat_z = z[mask]
        flat_labels = labels[mask]
        flat_log_probs = torch.log_softmax(flat_z, dim=-1)
        log_probs = flat_log_probs.gather(-1, flat_labels.unsqueeze(-1)).squeeze(-1)

        entropy = None
        if "entropy" in outputs:
            # H = -sum_v p_v log p_v over the temperature-scaled distribution
            entropy = -(flat_log_probs.exp() * flat_log_probs).sum(-1)
        log_sum_sq_probs = None
        if "log_sum_sq_probs" in outputs:
            # log(sum_v p_v^2) = logsumexp(2z) - 2 logsumexp(z), no gradient
            log_sum_sq_probs = (torch.logsumexp(2 * flat_z, -1) - 2 * torch.logsumexp(flat_z, -1)).detach()
        mean_logits = None
        if "mean_logits" in outputs:
            mean_logits = flat_z.mean(-1).detach()
        is_top1 = None
        if "is_top1" in outputs:
            # the label is the argmax of the logits, like trl's kernel
            is_top1 = flat_z.argmax(-1) == flat_labels

        # `masked_scatter` keeps the output connected to the model even when no
        # label is valid, so an all-masked microbatch still backpropagates.
        log_probs = log_probs.new_zeros(mask.shape).masked_scatter(mask, log_probs)
        if entropy is not None:
            entropy = entropy.new_zeros(mask.shape).masked_scatter(mask, entropy)
        if log_sum_sq_probs is not None:
            full = log_sum_sq_probs.new_zeros(mask.shape)
            full[mask] = log_sum_sq_probs
            log_sum_sq_probs = full
        if mean_logits is not None:
            full = mean_logits.new_zeros(mask.shape)
            full[mask] = mean_logits
            mean_logits = full
        if is_top1 is not None:
            full_top1 = torch.zeros(mask.shape, dtype=torch.bool, device=is_top1.device)
            full_top1[mask] = is_top1
            is_top1 = full_top1

        loss = -log_probs.sum() / (mask.sum().clamp(min=1) if num_items_in_batch is None else num_items_in_batch)
        aux_loss = getattr(original_output, "aux_loss", None)
        if aux_loss is not None:
            # Same weighting as the fused head's MoE branch
            loss = loss + getattr(text_config, "router_aux_loss_coef", 0.0) * aux_loss

        return _get_output_cls()(
            loss=loss,
            log_probs=log_probs,
            entropy=entropy,
            log_sum_sq_probs=log_sum_sq_probs,
            mean_logits=mean_logits,
            is_top1=is_top1,
            label_mask=mask,
            aux_loss=aux_loss,
        )

    # MethodType, like trl's own patching: a plain function on the instance would
    # not receive `self` when nn.Module.__call__ looks the attribute up
    model.forward = types.MethodType(_full_logits_forward, model)


def install() -> bool:
    """Wrap trl's ``add_fused_lm_head`` so heads that override
    ``Linear.forward`` get :func:`add_full_logits_head` instead.

    Replaces the name in ``trl.trainer.utils`` and in every already-imported trl
    module that bound it by name (a module imported later picks the wrapper up
    from ``trl.trainer.utils``). Does nothing (returns False)
    when trl has no ``add_fused_lm_head`` (1.7.1) or no trl at all. Idempotent.
    """
    try:
        import trl.trainer.utils as trl_utils
    except ImportError:
        return False
    except Exception:
        logger.warning("fused-head fallback not installed: trl.trainer.utils failed to import", exc_info=True)
        return False
    original = getattr(trl_utils, "add_fused_lm_head", None)
    if original is None:
        return False
    if getattr(original, _WRAPPER_FLAG, False):
        return True

    @functools.wraps(original)
    def add_fused_lm_head_or_full_logits(
        model, temperature: float = 1.0, cast_lm_head_to_fp32: bool = False, outputs: tuple[str, ...] = ("log_probs",)
    ):
        # trl 1.15's fused head runs a Triton kernel: on a machine without Triton
        # `_ChunkedLogProbFunction` is None (its `_fused_forward` would crash with
        # AttributeError) and on CUDA-less Linux it fails on CPU tensors. trl's own
        # trainers (GRPO, DPO and others) call `add_fused_lm_head` unguarded, so the
        # fallback covers those too.
        reason = None
        if getattr(trl_utils, "_ChunkedLogProbFunction", None) is None:
            reason = "trl's fused-head kernel needs Triton and CUDA"
        if head_needs_full_logits(model):
            base = model.get_base_model() if hasattr(model, "get_base_model") else model
            reason = (
                f"lm_head {type(base.get_output_embeddings()).__name__} overrides forward, "
                "so trl's fused head would skip it"
            )
        if reason is not None:
            _warn_once(
                reason,
                "%s: %s; using a full-logits head instead (memory cost of full logits)",
                type(model).__name__,
                reason,
            )
            add_full_logits_head(
                model, temperature=temperature, cast_lm_head_to_fp32=cast_lm_head_to_fp32, outputs=outputs
            )
            return
        _add_per_call_dispatch(model, original, temperature, cast_lm_head_to_fp32, outputs)

    setattr(add_fused_lm_head_or_full_logits, _WRAPPER_FLAG, True)
    try:
        trl_utils.add_fused_lm_head = add_fused_lm_head_or_full_logits
        _rebind(add_fused_lm_head_or_full_logits)
    except Exception:
        logger.warning("fused-head fallback not installed; trl's fused head is used as is", exc_info=True)
        return False
    return True


def _add_per_call_dispatch(model, original, temperature, cast_lm_head_to_fp32, outputs) -> None:
    """Patch both heads and pick one on each call.

    trl patches the reference model before accelerate moves it to the GPU,
    and under DeepSpeed/FSDP the policy is still on CPU then, so the device
    is read per call: trl moves the hidden states to ``lm_head.weight.device``
    before its kernel, so a CUDA head gets the fused kernel and any other
    gets the full-logits head.
    """
    plain_forward = model.forward
    add_full_logits_head(model, temperature=temperature, cast_lm_head_to_fp32=cast_lm_head_to_fp32, outputs=outputs)
    full_forward = model.forward
    model.forward = plain_forward
    original(model, temperature=temperature, cast_lm_head_to_fp32=cast_lm_head_to_fp32, outputs=outputs)
    fused_forward = model.forward

    @functools.wraps(type(model).forward)
    def _dispatch(self, *args, **kwargs):
        if kwargs.get("fused_lm_head") and self.get_output_embeddings().weight.device.type != "cuda":
            _warn_once(
                "lm_head is not on a CUDA device",
                "%s: lm_head is not on a CUDA device; trl's fused-head kernel needs Triton and CUDA; "
                "using a full-logits head instead (memory cost of full logits)",
                type(self).__name__,
            )
            return full_forward(*args, **kwargs)
        return fused_forward(*args, **kwargs)

    model.forward = types.MethodType(_dispatch, model)


def _rebind(wrapper) -> None:
    """Point every already-imported trl module that bound `add_fused_lm_head` by name at `wrapper`.

    Modules not yet imported are left alone: aligntune.backends.trl imports its
    trainers lazily, and a trl module imported later does
    `from .utils import add_fused_lm_head`, which already yields the wrapper.
    """
    for name in _TRL_MODULES:
        module = sys.modules.get(name)
        if module is not None and hasattr(module, "add_fused_lm_head"):
            setattr(module, "add_fused_lm_head", wrapper)
