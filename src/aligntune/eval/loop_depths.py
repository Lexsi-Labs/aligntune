"""Evaluate quality and safety at every loop depth of a recurrent model.

Recurrent ("looped") language models run a slice of their layers more than
once per forward pass. The number of loops is a config value, so quality and
safety can be measured at each depth without retraining: set the loop count,
score the model, restore the previous value. This module provides the
helpers for that; the eval runner wires them in through the ``loop_depths``
evaluation config key.

The looped-model registry and the config fields live in one place:
``aligntune.core.peft.loop_settings`` (``LOOP_FIELDS`` over the
``LOOP_MODEL_TYPES`` from ``aligntune.core.peft.loop_targets``). The helpers
here read the loop count through ``loop_state`` and set it through
``apply_loop_settings``, so a new looped model is picked up there once.
"""

import time
from contextlib import contextmanager
from typing import Callable, Dict, Iterator, List, Tuple

import torch

from aligntune.core.peft.loop_settings import (
    LOOP_FIELDS,
    _fields_for,
    _sub_config,
    apply_loop_settings,
    loop_state,
)


def _validate_passes(passes: int) -> int:
    """Return ``passes`` when it is a whole number of at least 1, else raise."""
    if isinstance(passes, bool) or not isinstance(passes, int):
        raise ValueError(f"loop passes must be an int, got {type(passes).__name__}")
    if passes < 1:
        raise ValueError(f"loop passes must be >= 1, got {passes}")
    return passes


def loop_config(model) -> Tuple[object, str]:
    """Return the config object holding the loop count and its attribute name.

    The (config, attribute) pair comes from ``LOOP_FIELDS`` in
    ``aligntune.core.peft.loop_settings``: the attribute whose value the
    model's forward pass reads as the loop count (``n_recurrent_loops`` on
    Dory, ``loop_num_passes`` on the Inklings), resolved through a
    multimodal wrapper's ``text_config`` when the model has one.

    Raises ``ValueError`` when the model is not a looped model.
    """
    config = getattr(model, "config", None)
    fields = _fields_for(config)
    if fields is None:
        raise ValueError(
            f"not a looped model: model_type "
            f"{getattr(config, 'model_type', None)!r} is not one of "
            f"{sorted(LOOP_FIELDS)}"
        )
    sub = _sub_config(config, fields)
    return sub, fields["passes_attr"]


def get_loop_passes(model) -> int:
    """Return the loop count the model currently runs with."""
    return int(loop_state(getattr(model, "config", None))["num_passes"])


@contextmanager
def loop_depth(model, passes: int) -> Iterator[None]:
    """Run the block with the model's loop count set to ``passes``.

    The count is written through :func:`apply_loop_settings` (so it lands on
    the attribute the model's forward pass reads) and the previous value is
    restored on exit, including when the block raises. ``passes`` must be an
    int >= 1.
    """
    _validate_passes(passes)
    config = getattr(model, "config", None)
    previous = get_loop_passes(model)
    apply_loop_settings(config, {"num_passes": passes})
    try:
        yield
    finally:
        apply_loop_settings(config, {"num_passes": previous})


def evaluate_at_depths(
    model,
    depths: List[int],
    score_fn: Callable[[object], Dict[str, float]],
) -> List[dict]:
    """Score the model at each loop depth.

    For every depth in ``depths`` (validated, order kept) the loop count is
    set with :func:`loop_depth`, ``score_fn(model)`` is called (it returns a
    dict of metric name to float and owns any train/eval switch), and the
    call is timed with ``time.perf_counter``. Peak CUDA memory in bytes (the
    max over all visible devices, resident weights included) is recorded when
    CUDA is available, else ``None``.

    Returns one dict per depth: ``{"depth", "seconds", "peak_memory_bytes",
    **metrics}``.
    """
    validated = [_validate_passes(depth) for depth in depths]
    rows = []
    for depth in validated:
        peak_memory = None
        cuda = torch.cuda.is_available()
        if cuda:
            for device in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        with loop_depth(model, depth):
            metrics = score_fn(model)
            seconds = time.perf_counter() - start
            if cuda:
                # Max over devices; includes the resident weights.
                peak_memory = max(
                    torch.cuda.max_memory_allocated(device)
                    for device in range(torch.cuda.device_count())
                )
        rows.append(
            {
                "depth": depth,
                "seconds": seconds,
                "peak_memory_bytes": peak_memory,
                **metrics,
            }
        )
    return rows


def format_depth_table(rows: List[dict]) -> str:
    """Format :func:`evaluate_at_depths` rows as a markdown table.

    The header is ``depth``, ``seconds``, ``peak_memory_bytes`` and then the
    metric names in the order they first appear across the rows; there is one
    table line per depth.
    """
    metric_names: List[str] = []
    for row in rows:
        for key in row:
            if key not in ("depth", "seconds", "peak_memory_bytes") and key not in metric_names:
                metric_names.append(key)

    def _cell(key: str, row: dict) -> str:
        value = row.get(key)
        if value is None:
            return "n/a"
        if isinstance(value, float):
            return f"{value:.6f}"
        return str(value)

    header = ["depth", "seconds", "peak_memory_bytes"] + metric_names
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(key, row) for key in header) + " |")
    return "\n".join(lines)
