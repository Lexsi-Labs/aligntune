"""``precision: auto`` must not pick bf16 on a GPU that only emulates it.

``torch.cuda.is_bf16_supported()`` answers True on a card of compute capability below 8 (a T4 is 7.5) because a bf16
tensor can still be created there. Training then fails in the first matmul: "gemm input type at::BFloat16 and output
type float is only supported for CUDA devices with compute capability 8.0 or higher". CPU only: the check is faked
the way torch answers it, True when emulation counts and False when it does not.
"""
import logging

import pytest
import torch

from aligntune.core.precision_handler import PrecisionHandler


@pytest.fixture
def emulating_gpu(monkeypatch):
    """A CUDA device without native bf16: torch's default answer is True (emulation), the strict one is False."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: bool(including_emulation))


@pytest.fixture
def native_bf16_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)


def test_auto_dtype_is_fp16_without_native_bf16(emulating_gpu):
    assert PrecisionHandler.get_torch_dtype("auto") == torch.float16


def test_auto_training_flags_are_fp16_without_native_bf16(emulating_gpu):
    assert PrecisionHandler.get_training_args_precision("auto") == {"fp16": True, "bf16": False}


def test_explicit_bf16_falls_back_to_fp16_without_native_bf16(emulating_gpu, caplog):
    with caplog.at_level(logging.WARNING):
        assert PrecisionHandler.validate_precision("bf16") == "fp16"
    assert "bf16 requested but not supported" in caplog.text


def test_auto_still_picks_bf16_with_native_support(native_bf16_gpu):
    assert PrecisionHandler.get_torch_dtype("auto") == torch.bfloat16
    assert PrecisionHandler.get_training_args_precision("auto") == {"fp16": False, "bf16": True}
    assert PrecisionHandler.validate_precision("bf16") == "bf16"


def test_explicit_settings_are_untouched(emulating_gpu):
    assert PrecisionHandler.get_torch_dtype("fp16") == torch.float16
    assert PrecisionHandler.get_torch_dtype("fp32") == torch.float32
    assert PrecisionHandler.get_training_args_precision("fp32") == {"fp16": False, "bf16": False}


def test_no_call_site_asks_torch_with_emulation():
    """Every bf16 check in the package passes ``including_emulation=False``."""
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parents[1] / "src" / "aligntune"
    bad = [
        f"{p.relative_to(root)}:{i}"
        for p in root.rglob("*.py")
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1)
        if re.search(r"is_bf16_supported\(\s*\)", line)
    ]
    assert not bad, bad
