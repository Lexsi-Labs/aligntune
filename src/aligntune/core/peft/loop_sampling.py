"""Sampled loop counts and Loop Dropout for the looped architectures.

Instead of a fixed loop depth, a run may sample the number of passes per
optimizer step from a spec (``{"values": [...], "probs": [...]}``). The
sampled depth for a step is a pure function of ``(seed, global_step)``, so a
resumed run draws the same depth for the same step.

``loop_dropout_gates`` computes one Loop Dropout gate per pass
(``1 / (1 - drop_rate)`` for a kept pass, ``0`` for a dropped pass);
``LoopDropout`` applies them to the LoRA layers of Dory's recurrent block.

The pure helpers here are shared by every backend; ``LoopDepthCallback`` wires
the per-step sampling into a transformers trainer.
"""
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from transformers import TrainerCallback

from .loop_settings import apply_loop_settings, loop_state

__all__ = [
    "LoopDepthCallback",
    "LoopDepthSampler",
    "LoopDropout",
    "loop_dropout_gates",
    "parse_sampling",
    "sampling_spec",
]


def parse_sampling(spec: Any) -> Tuple[List[int], List[float]]:
    """Validate a sampling spec and return ``(values, probs)``.

    ``spec`` is ``{"values": [ints >= 1], "probs": [floats]}``. Raises
    ``ValueError`` when a key is missing, the lengths differ, a value is not an
    int >= 1, a probability is negative, or the probabilities do not sum to 1
    (within 1e-6).
    """
    if not isinstance(spec, dict):
        raise ValueError(f"sampling spec must be a dict, got {type(spec).__name__}")
    missing = [key for key in ("values", "probs") if key not in spec]
    if missing:
        raise ValueError(f"sampling spec is missing {missing}")
    values = spec["values"]
    probs = spec["probs"]
    if not isinstance(values, (list, tuple)) or not isinstance(probs, (list, tuple)):
        raise ValueError("sampling spec 'values' and 'probs' must be lists")
    if len(values) != len(probs):
        raise ValueError(
            f"sampling spec: {len(values)} values but {len(probs)} probabilities"
        )
    for value in values:
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"loop depth values must be ints >= 1, got {value!r}")
    for prob in probs:
        if not isinstance(prob, (int, float)) or isinstance(prob, bool) or prob < 0:
            raise ValueError(f"loop depth probabilities must be >= 0, got {prob!r}")
    total = float(sum(float(p) for p in probs))
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"sampling probabilities must sum to 1, got {total!r}")
    return list(values), [float(p) for p in probs]


class LoopDepthSampler:
    """Draws a loop depth from a fixed spec, reproducibly for a given seed.

    The depth for a step is a pure function of ``(seed, step)``: each step
    draws from a fresh ``random.Random(f"{seed}:{step}")``, so a resumed run
    reproduces the same depth for the same step instead of continuing a
    per-run random stream.
    """

    def __init__(self, values: Sequence[int], probs: Sequence[float], seed: int = 0):
        self.values, self.probs = parse_sampling({"values": values, "probs": probs})
        self.seed = seed
        self._step = 0

    @classmethod
    def from_spec(cls, spec: Dict[str, Any], seed: int = 0) -> "LoopDepthSampler":
        """Build a sampler from a ``{"values": [...], "probs": [...]}`` spec."""
        values, probs = parse_sampling(spec)
        return cls(values, probs, seed=seed)

    def sample_step(self, step: int) -> int:
        """The loop depth for ``step``, a pure function of ``(seed, step)``."""
        rng = random.Random(f"{self.seed}:{step}")
        return rng.choices(self.values, weights=self.probs, k=1)[0]

    def sample(self) -> int:
        """One loop depth, in the support of the spec.

        Uses an internal step counter so successive calls draw different
        depths; each depth is still a pure function of ``(seed, step)``.
        """
        step = self._step
        self._step += 1
        return self.sample_step(step)


def loop_dropout_gates(
    num_passes: int, drop_rate: float, rng: random.Random
) -> List[float]:
    """One Loop Dropout gate per pass: ``b / (1 - drop_rate)``.

    ``b`` is 1 with probability ``1 - drop_rate`` else 0, drawn from ``rng``.
    Raises ``ValueError`` unless ``0 <= drop_rate < 1`` and ``num_passes >= 1``.
    When every gate would be 0, the last pass keeps its gate
    (``1 / (1 - drop_rate)``), because the loss is taken at the final pass.
    """
    if not isinstance(num_passes, int) or isinstance(num_passes, bool) or num_passes < 1:
        raise ValueError(f"num_passes must be an int >= 1, got {num_passes!r}")
    if (
        not isinstance(drop_rate, (int, float))
        or isinstance(drop_rate, bool)
        or not 0 <= drop_rate < 1
    ):
        raise ValueError(f"drop_rate must be in [0, 1), got {drop_rate!r}")
    keep = 1.0 - drop_rate
    gates = []
    for _ in range(num_passes):
        kept = 1.0 if rng.random() < keep else 0.0
        gates.append(kept / keep)
    if all(gate == 0.0 for gate in gates):
        gates[-1] = 1.0 / keep
    return gates


class LoopDepthCallback(TrainerCallback):
    """Samples a loop depth per optimizer step and applies it to the config.

    The looped models read their pass count from the config at every forward,
    so rewriting it between steps is all the sampling needs: every
    micro-batch of a step and the gradient-checkpointing recomputation see the
    same depth. ``on_train_begin`` remembers the model's current loop state;
    the depth sampled in ``on_step_begin`` is restored in ``on_step_end``, which
    the Trainer calls before it evaluates or saves (``on_evaluate``/``on_save``
    fire after those, too late to guard anything), and ``on_train_end``
    restores it again as a final guard.
    """

    def __init__(self, model: Any, sampler: LoopDepthSampler):
        self.model = model
        self.sampler = sampler
        self._saved: Optional[Dict[str, Any]] = None
        self._sampled_active = False

    def on_train_begin(self, args, state, control, **kwargs):
        """Remember the model's current loop settings."""
        try:
            self._saved = loop_state(self.model.config)
        except ValueError:
            # Not a looped model: sampling cannot apply, leave the config alone.
            self._saved = None

    def on_step_begin(self, args, state, control, **kwargs):
        """Sample one depth and write it to the model's config.

        The depth is a pure function of ``(seed, global_step)``: the same step
        always draws the same depth, so a resumed run reproduces the same
        depths. When ``state`` is absent (unit tests), the sampler's internal
        step counter is used instead.
        """
        if self._saved is None:
            return
        if state is not None:
            depth = self.sampler.sample_step(state.global_step)
        else:
            depth = self.sampler.sample()
        apply_loop_settings(self.model.config, {"num_passes": depth})
        self._sampled_active = True

    def on_step_end(self, args, state, control, **kwargs):
        """Restore the base depth before the Trainer evaluates or saves."""
        if self._saved is None:
            return
        if not self._sampled_active:
            return
        apply_loop_settings(
            self.model.config,
            {
                "num_passes": self._saved["num_passes"],
                "kv_cache_mode": self._saved["kv_cache_mode"],
            },
        )
        self._sampled_active = False

    @property
    def spec(self) -> Dict[str, Any]:
        """The sampling spec recorded in the loop card: values, probs and seed."""
        return {"values": list(self.sampler.values), "probs": list(self.sampler.probs), "seed": self.sampler.seed}

    def on_save(self, args, state, control, **kwargs):
        """Write checkpoint-N's loop card at the base depth, with the sampling spec.

        ``on_save`` fires after the checkpoint is written and after
        ``on_step_end`` restored the base depth; this callback is added after
        the card-writing adapter, so its card (with ``sampling``) is the one kept.
        """
        import os

        from .loop_settings import write_loop_card

        checkpoint = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if self._saved is None or not os.path.isdir(checkpoint):
            return
        write_loop_card(checkpoint, self.model.config, sampling=self.spec)

    def on_train_end(self, args, state, control, **kwargs):
        """Restore the loop settings remembered at ``on_train_begin``."""
        if self._saved is None:
            return
        apply_loop_settings(
            self.model.config,
            {
                "num_passes": self._saved["num_passes"],
                "kv_cache_mode": self._saved["kv_cache_mode"],
            },
        )
        self._saved = None
        self._sampled_active = False


def sampling_spec(hf_trainer: Any) -> Optional[Dict[str, Any]]:
    """The spec of the ``LoopDepthCallback`` on ``hf_trainer``, or None without one."""
    callbacks = getattr(getattr(hf_trainer, "callback_handler", None), "callbacks", None) or []
    for callback in callbacks:
        if isinstance(callback, LoopDepthCallback):
            return callback.spec
    return None


class LoopDropout:
    """Loop Dropout (arXiv 2609.34218) on a Dory model with a PEFT LoRA adapter.

    In training mode every forward draws one gate per pass of the recurrent
    block (``loop_dropout_gates``) and multiplies the LoRA delta (the
    ``lora_B`` output) of the recurrent layers by that pass's gate: 0 drops the
    adapter for that pass, ``1 / (1 - drop_rate)`` keeps it, rescaled. The
    backbone runs every pass; LoRA layers outside the recurrent block are left
    alone. Eval mode and ``drop_rate == 0`` change nothing.

    ponytail: one draw per forward, shared by every row of the batch and every
    LoRA module of the pass; the paper draws per example. Gates come from
    ``random.Random(seed)``, so a resumed run does not replay the same gates.

    The pass is read from the ``cache_offset`` Dory passes to each recurrent
    layer's attention. Gradient checkpointing replays the layer with the same
    arguments, so the replay gets the same gate (a counter in a decoder-layer
    hook would not: those hooks do not run on the replay). This needs
    ``recurrent_kv_cache_mode="per_loop"``. Plain LoRA only: DoRA and other
    LoRA variants are refused.
    """

    def __init__(self, model: Any, drop_rate: float, seed: int = 0):
        from peft.tuners.lora import LoraLayer

        loop_dropout_gates(1, drop_rate, random.Random(0))  # validates drop_rate
        base = model.get_base_model() if callable(getattr(model, "get_base_model", None)) else model
        config = base.config
        if getattr(config, "model_type", None) == "dory2":
            raise ValueError(
                "Loop Dropout (adapter_dropout) is not implemented for dory2 (it is written for Dory's "
                "recurrent layers); set adapter_dropout to null or 0."
            )
        if getattr(config, "model_type", None) != "dory":
            raise ValueError(
                f"Loop Dropout (adapter_dropout) is implemented for Dory only, not "
                f"for {getattr(config, 'model_type', None)!r}"
            )
        _require_per_loop(config)
        inner = base.model
        start, n_recurrent = config.n_input_layers, config.n_recurrent_layers
        recurrent = inner.layers[start:start + n_recurrent]
        # As in DoryModel.forward: loop i > 0 runs with cache_offset = offset + i * n_recurrent.
        self._offset = len(inner.layers) - start - n_recurrent
        self._n_recurrent = n_recurrent
        self.drop_rate = float(drop_rate)
        self.rng = random.Random(seed)
        self.gates: Optional[List[float]] = None
        self._gate = 1.0

        lora_layers = [m for layer in recurrent for m in layer.modules() if isinstance(m, LoraLayer)]
        if not lora_layers:
            raise ValueError(
                f"adapter_dropout needs a LoRA adapter on Dory's recurrent layers "
                f"(layers {start}..{start + n_recurrent - 1}); none was found"
            )
        if any(getattr(m, "lora_variant", None) for m in lora_layers):
            raise ValueError("adapter_dropout supports plain LoRA only, not DoRA or other LoRA variants")

        self._handles = [inner.register_forward_pre_hook(self._draw)]
        for layer in recurrent:
            self._handles.append(
                layer.self_attn.register_forward_pre_hook(self._enter_pass, with_kwargs=True)
            )
        for m in lora_layers:
            for lora_B in m.lora_B.values():
                self._handles.append(lora_B.register_forward_hook(self._scale))

    def _draw(self, module, args):
        """New gates for this forward in training mode; none otherwise."""
        self.gates = None
        if module.training and self.drop_rate > 0:
            _require_per_loop(module.config)
            self.gates = loop_dropout_gates(module.config.n_recurrent_loops, self.drop_rate, self.rng)

    def _enter_pass(self, module, args, kwargs):
        """Select the gate of the pass this recurrent layer call belongs to."""
        if self.gates is not None:
            offset = kwargs.get("cache_offset", 0)
            self._gate = self.gates[(offset - self._offset) // self._n_recurrent if offset else 0]

    def _scale(self, module, args, output):
        """Scale a recurrent LoRA delta by the current pass's gate."""
        if self.gates is not None:
            return output * self._gate
        return None

    def remove(self) -> None:
        """Remove the hooks; the model runs as without Loop Dropout."""
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self.gates = None


def _require_per_loop(config: Any) -> None:
    if config.recurrent_kv_cache_mode != "per_loop":
        raise ValueError(
            "Loop Dropout (adapter_dropout) needs model.loop.kv_cache_mode: per_loop "
            "(recurrent_kv_cache_mode='per_loop'); "
            f"got {config.recurrent_kv_cache_mode!r}"
        )
