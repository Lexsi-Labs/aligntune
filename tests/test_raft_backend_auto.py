"""backend="auto" works for RAFT (it means TRL), as it does for the other trainers."""
import pytest

from aligntune.core.backend_factory import BackendType, _trl_or_named_backend


def test_auto_means_trl():
    assert _trl_or_named_backend("auto") is BackendType.TRL
    assert _trl_or_named_backend("AUTO") is BackendType.TRL


def test_named_backends_and_enums_are_unchanged():
    assert _trl_or_named_backend("unsloth") is BackendType.UNSLOTH
    assert _trl_or_named_backend("trl") is BackendType.TRL
    assert _trl_or_named_backend(BackendType.UNSLOTH) is BackendType.UNSLOTH


def test_an_unknown_name_still_fails():
    with pytest.raises(ValueError):
        _trl_or_named_backend("nope")
