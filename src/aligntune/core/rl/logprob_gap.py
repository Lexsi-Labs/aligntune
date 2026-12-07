"""Log-probability gap checks for GRPO on looped models.

Under ``recurrent_kv_cache_mode="last_loop"`` a looped model's cached
generation path differs from its full forward pass, so the log-probabilities
TRL's rollout computes and the ones the trainer's forward computes would not
match. The helpers here measure that gap and fail fast when a model is
configured in a mode that makes GRPO's importance ratios meaningless.
"""

import logging

import torch

from aligntune.core.peft.loop_settings import check_kv_mode_for_rl  # noqa: F401

GAP_METRIC_NAME = "rollout/trainer_logprob_gap"
# trl's `old_per_token_logps` come from the trainer's own forward at generation
# time (num_iterations > 1 or steps_per_generation > accumulation steps), not
# from the rollout: their gap to the current forward is policy drift.
DRIFT_METRIC_NAME = "policy_drift_logprob"

logger = logging.getLogger(__name__)


def wire_logprob_gap_logging(trainer, probe_every: int = 10) -> None:
    """Append the rollout-vs-trainer log-prob gap to the trainer's metrics.

    The wrapper captures the trainer-side log-probs computed inside
    ``compute_loss`` through ``_get_per_token_logps_and_entropies`` (the only
    such call there) and appends to the trainer's ``_metrics`` dict, so the
    values are logged with the rest of the GRPO metrics.

    When trl passes ``inputs["old_per_token_logps"]`` (``num_iterations > 1``,
    or vLLM), those come from the trainer's own forward at generation time, not
    from the rollout, so their gap to the current forward is logged as
    ``policy_drift_logprob`` (``DRIFT_METRIC_NAME``), not as the rollout gap.

    The rollout gap: every ``probe_every``-th call re-scores one completion of the batch through
    ``generate()``, forced to emit that completion (the cached generation
    path), and compares it with the trainer's full-forward log-probs of the
    same tokens (``cached_decoding_logps``). That is the mismatch a looped
    model's KV-cache mode can cause. ``probe_every=0`` turns the probe off; a
    batch without ``prompt_ids``/``completion_ids`` is skipped.
    """
    if getattr(trainer, "_logprob_gap_wired", False):
        return
    needed = ("compute_loss", "_get_per_token_logps_and_entropies", "_metrics", "model")
    if not all(hasattr(trainer, name) for name in needed):
        return
    compute_loss = trainer.compute_loss
    get_logps = trainer._get_per_token_logps_and_entropies
    told_absent = []
    calls = []

    def compute_loss_with_gap(model, inputs, *args, **kwargs):
        captured = {}

        def capturing_logps(*a, **k):
            out = get_logps(*a, **k)
            captured["logps"] = out[0] if isinstance(out, tuple) else out
            return out

        trainer._get_per_token_logps_and_entropies = capturing_logps
        try:
            loss = compute_loss(model, inputs, *args, **kwargs)
        finally:
            trainer._get_per_token_logps_and_entropies = get_logps

        rollout_logps = inputs.get("old_per_token_logps")  # trainer forward, see DRIFT_METRIC_NAME if isinstance(inputs, dict) else None
        trainer_logps = captured.get("logps")
        calls.append(1)
        if rollout_logps is None and not told_absent:
            told_absent.append(True)
            logger.info(
                "%s: trl passes no rollout log-probs (old_per_token_logps) in this "
                "setup, so the gap is measured by re-scoring one completion with "
                "cached decoding every %s steps (probe_every=0: off).",
                GAP_METRIC_NAME, probe_every,
            )
        # The probe runs whether or not trl passes old_per_token_logps: those
        # come from the trainer's forward too, so they never show the gap.
        if probe_every and (len(calls) - 1) % probe_every == 0 and torch.is_tensor(trainer_logps):
            gap = _probe_gap(trainer, model, inputs, trainer_logps)
            if gap is not None:
                mode = "train" if trainer.model.training else "eval"
                trainer._metrics[mode][GAP_METRIC_NAME].append(gap)
        if rollout_logps is not None and torch.is_tensor(trainer_logps):
            if (
                trainer_logps.shape != rollout_logps.shape
                and trainer_logps.shape[-1] == rollout_logps.shape[-1] + 1
            ):
                trainer_logps = trainer_logps[:, :-1]
            if trainer_logps.shape == rollout_logps.shape:
                mask = inputs.get("completion_mask")
                if not (torch.is_tensor(mask) and mask.shape == rollout_logps.shape):
                    mask = None
                mode = "train" if trainer.model.training else "eval"
                trainer._metrics[mode][DRIFT_METRIC_NAME].append(
                    mean_abs_logprob_gap(rollout_logps, trainer_logps, mask)
                )
        return loss

    trainer.compute_loss = compute_loss_with_gap
    trainer._logprob_gap_wired = True


def cached_decoding_logps(model, prompt_ids, completion_ids, temperature: float = 1.0):
    """Log-probs of ``completion_ids`` given ``prompt_ids`` through ``generate()``.

    1-D tensors without padding. Greedy ``generate()`` is forced to emit the
    given completion (``prefix_allowed_tokens_fn`` allows only the next token),
    so every log-prob comes from the model's own cached generation path,
    whatever cache handling the model does there. The raw logits
    (``output_logits``) are divided by ``temperature`` as trl does before its
    log-softmax.
    """
    n_prompt = len(prompt_ids)
    completion = completion_ids.tolist()

    def only_next(batch_id, ids):
        step = len(ids) - n_prompt
        return [completion[min(step, len(completion) - 1)]]

    with torch.no_grad():
        out = model.generate(
            prompt_ids[None],
            attention_mask=torch.ones_like(prompt_ids)[None],
            max_new_tokens=len(completion),
            do_sample=False,
            prefix_allowed_tokens_fn=only_next,
            output_logits=True,
            return_dict_in_generate=True,
            pad_token_id=int(completion[-1]),
        )
    logps = [
        torch.log_softmax(step_logits[0].float() / temperature, dim=-1)[token]
        for step_logits, token in zip(out.logits, completion)
    ]
    return torch.stack(logps)


def _probe_gap(trainer, model, inputs, trainer_logps):
    """Gap for the first completion of the batch: cached decoding vs the trainer's forward."""
    if not isinstance(inputs, dict):
        return None
    needed = ("prompt_ids", "prompt_mask", "completion_ids", "completion_mask")
    if not all(torch.is_tensor(inputs.get(k)) for k in needed):
        return None
    keep = inputs["completion_mask"][0].bool()
    if trainer_logps.shape[-1] == keep.shape[-1] + 1:
        trainer_logps = trainer_logps[:, :-1]
    if trainer_logps.shape[-1] != keep.shape[-1] or not keep.any():
        return None
    prompt = inputs["prompt_ids"][0][inputs["prompt_mask"][0].bool()]
    completion = inputs["completion_ids"][0][keep]
    unwrap = getattr(getattr(trainer, "accelerator", None), "unwrap_model", None)
    net = unwrap(model) if callable(unwrap) else model
    was_training = net.training
    net.eval()  # gradient checkpointing turns the cache off in training mode
    try:
        cached = cached_decoding_logps(net, prompt, completion, float(getattr(trainer, "temperature", 1.0) or 1.0))
    except Exception as error:  # a probe must never stop training
        logger.warning("%s probe skipped: %s", GAP_METRIC_NAME, error)
        return None
    finally:
        net.train(was_training)
    full = trainer_logps[0][keep].detach().float().to(cached.device)[: len(cached)]  # generate stops at EOS
    return float((cached - full).abs().mean())


def _as_same_shape_tensors(rollout_logps, trainer_logps):
    """Validate the two log-probability tensors and return them.

    Both must be torch tensors of the same shape; otherwise ValueError.
    """
    if not isinstance(rollout_logps, torch.Tensor) or not isinstance(
        trainer_logps, torch.Tensor
    ):
        raise ValueError(
            "rollout_logps and trainer_logps must both be torch tensors of "
            "per-token log-probabilities."
        )
    if rollout_logps.shape != trainer_logps.shape:
        raise ValueError(
            "rollout_logps and trainer_logps must have the same shape, got "
            f"{tuple(rollout_logps.shape)} and {tuple(trainer_logps.shape)}."
        )
    return rollout_logps, trainer_logps


def _validated_mask(mask, shape):
    """Validate the optional mask and return it as a bool tensor (or None)."""
    if mask is None:
        return None
    if not isinstance(mask, torch.Tensor):
        raise ValueError("mask must be a torch tensor or None.")
    if mask.shape != shape:
        raise ValueError(
            f"mask must have shape {tuple(shape)}, got {tuple(mask.shape)}."
        )
    return mask.to(torch.bool)


def mean_abs_logprob_gap(rollout_logps, trainer_logps, mask=None) -> float:
    """Mean absolute difference between two per-token log-probability tensors.

    ``rollout_logps`` and ``trainer_logps`` are torch tensors of the same
    shape. ``mask`` is an optional bool or 0/1 tensor of that shape; only the
    tokens it selects contribute. Returns a Python float. Raises ValueError
    on a shape mismatch or when no token is selected.
    """
    rollout_logps, trainer_logps = _as_same_shape_tensors(rollout_logps, trainer_logps)
    mask = _validated_mask(mask, rollout_logps.shape)
    if mask is None:
        selected = rollout_logps.numel()
    else:
        selected = int(mask.sum())
    if selected == 0:
        raise ValueError("No token is selected: the mask is empty.")
    gap = (rollout_logps - trainer_logps).abs()
    if mask is not None:
        gap = gap[mask]
    return float(gap.mean())


class LogProbGapMeter:
    """Accumulates rollout-vs-trainer log-probability gaps, one per update."""

    def __init__(self):
        self.gaps = []

    def update(self, rollout_logps, trainer_logps, mask=None) -> float:
        """Record one gap and return it."""
        gap = mean_abs_logprob_gap(rollout_logps, trainer_logps, mask=mask)
        self.gaps.append(gap)
        return gap

    def summary(self) -> dict:
        """Count, mean, last and max of the recorded gaps (floats; all None if empty)."""
        if not self.gaps:
            return {"count": None, "mean": None, "last": None, "max": None}
        return {
            "count": float(len(self.gaps)),
            "mean": float(sum(self.gaps) / len(self.gaps)),
            "last": float(self.gaps[-1]),
            "max": float(max(self.gaps)),
        }

    def is_healthy(self, max_gap=0.02, flat_tolerance=0.01) -> bool:
        """Whether the recorded gaps look acceptable for GRPO.

        Healthy when the mean of all gaps is <= ``max_gap`` and, with at
        least two gaps, the mean of the last quarter of them is not more than
        ``flat_tolerance`` above the mean of the first quarter (the gap is
        not drifting upwards). With fewer than two gaps only the first
        condition applies; with no gaps this is False.
        """
        if not self.gaps:
            return False
        mean_all = sum(self.gaps) / len(self.gaps)
        if mean_all > max_gap:
            return False
        if len(self.gaps) < 2:
            return True
        quarter = max(1, len(self.gaps) // 4)
        first = self.gaps[:quarter]
        last = self.gaps[-quarter:]
        return (sum(last) / len(last)) <= (sum(first) / len(first)) + flat_tolerance



