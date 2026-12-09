"""Which backend a run asked for, which one it used, and why they differ.

A backend asked for by name is the one that runs. When Unsloth was asked for and cannot be used
(not installed, no CUDA GPU, a model it cannot load), the run stops with an error that says what
failed and how to fix it. ``allow_backend_fallback=True`` (a training setting, default False) lets
the run go on with TRL or plain transformers instead: a WARNING at setup, the same reminder when
training ends, and ``backend_requested``, ``backend_used`` and ``fallback_reason`` in the run's
provenance record (``lexsi_provenance.json``). ``backend="auto"`` records its choice and the reason
for it (``auto_reason``) the same way, and does not stop for an Unsloth incompatibility (the GRPO-based
trainers stop when Unsloth refuses a model at load time, see the backend selection guide): nobody asked
for Unsloth, so the run goes on without it, with the same WARNING, reminder and record.

The record is kept per config object (the factory, the model loaders and the trainer share the run's
config), not as an attribute on it, so saved configs are unchanged.

Author: Pratinav Seth (Lexsi Labs, AI Safety).
"""

import logging
import weakref
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_RECORDS: Dict[int, Dict[str, Any]] = {}  # id(config) -> record, dropped with the config
_MAX_TEXT = 500  # keeps the record small enough for the provenance file


def _run_config(config: Any) -> Any:
    """The run's config behind a per-model stub (the distillation loaders pass one that names it)."""
    return getattr(config, "run_config", None) or config


def fallback_allowed(config: Any) -> bool:
    """``allow_backend_fallback`` from the training config, its extra params, or the config itself."""
    config = _run_config(config)
    train = getattr(config, "train", None)
    for value in (
        getattr(train, "allow_backend_fallback", None),
        (getattr(train, "extra_params", None) or {}).get("allow_backend_fallback"),
        getattr(config, "allow_backend_fallback", None),
    ):
        if value is not None:
            return bool(value)
    return False


def _record(config: Any) -> Dict[str, Any]:
    config = _run_config(config)
    key = id(config)
    record = _RECORDS.get(key)
    if record is None:
        record = {}
        try:
            weakref.finalize(config, _RECORDS.pop, key, None)
            _RECORDS[key] = record
        except TypeError:  # no weak references (e.g. a SimpleNamespace): nothing is kept
            pass
    return record


def backend_record(config: Any) -> Dict[str, Any]:
    """The record as flat fields for the provenance params (empty when there is none)."""
    return dict(_RECORDS.get(id(_run_config(config)), {}))


def record_backend(config: Any, requested: str, used: str, auto_reason: Optional[str] = None) -> None:
    """Start the record: the backend a run asked for and the one it uses."""
    record = _record(config)
    record.clear()
    record.update(backend_requested=requested, backend_used=used, fallback_reason=None)
    if auto_reason:
        record["auto_reason"] = auto_reason[:_MAX_TEXT]


def announce_switch(config: Any, used: str, reason: str, requested: Optional[str] = None,
                    label: str = "BACKEND SWITCH") -> None:
    """The run continues on ``used``: a WARNING now, the record, and a reminder when training ends."""
    record = _record(config)
    record.update(
        backend_requested=requested or record.get("backend_requested") or "unsloth",
        backend_used=used,
        fallback_reason=reason[:_MAX_TEXT],
    )
    logger.warning(f"{label}: {reason} This run uses {used}.")


def backend_fallback(config: Any, failed: str, used: str, fix: str = "", error: type = RuntimeError,
                     named: bool = False) -> None:
    """Unsloth ``failed``. Raise ``error``, unless ``backend="auto"`` chose it or ``allow_backend_fallback`` is on.

    ``named``: a setting of its own asked for Unsloth here, so ``backend="auto"`` does not excuse it.
    """
    if not named and backend_record(config).get("backend_requested") == "auto":
        announce_switch(config, used, failed, label="BACKEND FALLBACK (backend='auto')")
        return
    if not fallback_allowed(config):
        raise error(
            " ".join(part for part in (failed, fix) if part)
            + f" AlignTune does not switch backends on its own: set allow_backend_fallback=True to "
              f"continue with {used} instead (recorded in lexsi_provenance.json)."
        )
    announce_switch(config, used, failed, label="BACKEND FALLBACK (allow_backend_fallback=True)")


def remind(config: Any) -> None:
    """At the end of training: repeat the warning when the run did not use what was asked for."""
    record = backend_record(config)
    if record.get("fallback_reason"):
        logger.warning(
            f"BACKEND FALLBACK reminder: backend '{record['backend_requested']}' was asked for, but this run "
            f"used {record['backend_used']} ({record['fallback_reason']})"
        )
