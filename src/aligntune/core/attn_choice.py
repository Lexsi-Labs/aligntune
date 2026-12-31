"""Attention choices that cannot work as asked, settled before the model loads.

- ``flash_attention_2`` on an install with neither a usable ``flash-attn`` package nor the ``kernels`` fallback
  used to be accepted and then fail inside ``from_pretrained``, after the server was up. It falls back
  to ``sdpa`` with a warning instead (same results, no FlashAttention speed-up).
- ``swa`` (sliding-window attention) with no ``sliding_window`` anywhere used to fail with "Model
  config must have 'sliding_window' attribute set" at the first attention mask. A 4096-token window
  is used, which is the value the module's own documentation gives, and the choice is logged.
"""
from typing import Optional, Tuple

DEFAULT_SLIDING_WINDOW = 4096


def flash_attention_available() -> bool:
    """True when transformers can load FlashAttention 2: the flash-attn package, or the ``kernels``
    package, which transformers uses to fetch a prebuilt flash-attn2 kernel when flash-attn is absent."""
    from transformers.utils import is_flash_attn_2_available, is_kernels_available

    return bool(is_flash_attn_2_available() or is_kernels_available())


def settle_attention(
    attn: Optional[str], flash_available: bool, sliding_window_known: bool = True
) -> Tuple[Optional[str], Optional[int], Optional[str]]:
    """Return ``(attn_implementation, sliding_window to set or None, note to log or None)``."""
    if attn == "flash_attention_2" and not flash_available:
        return "sdpa", None, (
            "attn_implementation='flash_attention_2' needs the flash-attn package with CUDA, which is not usable here; "
            "using 'sdpa' instead."
        )
    if attn == "swa" and not sliding_window_known:
        return attn, DEFAULT_SLIDING_WINDOW, (
            f"attn_implementation='swa' needs a sliding window and none is set (model.sliding_window or the model's "
            f"own config); using {DEFAULT_SLIDING_WINDOW}."
        )
    return attn, None, None
