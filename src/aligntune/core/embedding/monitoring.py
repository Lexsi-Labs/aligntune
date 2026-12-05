"""Resource monitoring shared by embedding trainers and evaluation reports."""

from __future__ import annotations

import time
from typing import Any, Optional


class EmbeddingRunMonitor:
    """Context manager for training wall time and peak accelerator memory.

    CUDA: ``torch.cuda.max_memory_allocated`` / ``max_memory_reserved``.
    MPS (``device="mps"``): the largest ``torch.mps.current_allocated_memory``
    (tensors) and ``torch.mps.driver_allocated_memory`` (everything Metal
    holds, including cached blocks) seen by :meth:`sample` and at exit, under
    the same allocated/reserved names. Without CUDA or MPS, or when nothing
    was measured, every peak-memory value is ``None``.
    ``peak_gpu_vram_bytes`` is kept as an alias of
    ``peak_gpu_vram_allocated_bytes`` for older reports.
    """

    def __init__(self, device: Optional[str] = None) -> None:
        self.device = device or ""
        self._peaks: Optional[tuple[int, int]] = None

    def __enter__(self) -> "EmbeddingRunMonitor":
        self.started_at = time.perf_counter()
        mps_device = self.device.startswith("mps")
        try:
            import torch

            # MPS memory is only measurable when the backend exists (not on
            # Linux/Windows hosts); unmeasured peaks stay None.
            self._mps = mps_device and bool(torch.backends.mps.is_available())
            on_cpu = self.device.startswith("cpu")
            self._cuda = not (mps_device or on_cpu) and bool(torch.cuda.is_available())
            if self._cuda:
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            self._cuda = self._mps = False
        return self

    def sample(self) -> None:
        """Record current MPS memory; a no-op elsewhere."""
        if not getattr(self, "_mps", False):
            return
        import torch

        current = (
            int(torch.mps.current_allocated_memory()),
            int(torch.mps.driver_allocated_memory()),
        )
        if self._peaks is None:
            self._peaks = current
        else:
            self._peaks = tuple(max(a, b) for a, b in zip(self._peaks, current))

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.training_time_seconds = time.perf_counter() - self.started_at
        self.peak_gpu_vram_allocated_bytes: Optional[int] = None
        self.peak_gpu_vram_reserved_bytes: Optional[int] = None
        if self._cuda:
            import torch

            self.peak_gpu_vram_allocated_bytes = int(torch.cuda.max_memory_allocated())
            self.peak_gpu_vram_reserved_bytes = int(torch.cuda.max_memory_reserved())
        elif self._mps:
            self.sample()
            self.peak_gpu_vram_allocated_bytes, self.peak_gpu_vram_reserved_bytes = self._peaks

    def metrics(self) -> dict[str, float | int | None]:
        if not hasattr(self, "training_time_seconds"):
            raise RuntimeError("EmbeddingRunMonitor has not completed")
        return {
            "training_time_seconds": self.training_time_seconds,
            "peak_gpu_vram_allocated_bytes": self.peak_gpu_vram_allocated_bytes,
            "peak_gpu_vram_reserved_bytes": self.peak_gpu_vram_reserved_bytes,
            "peak_gpu_vram_bytes": self.peak_gpu_vram_allocated_bytes,
        }
