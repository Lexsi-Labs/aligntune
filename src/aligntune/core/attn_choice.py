"""Attention choices that cannot work as asked, settled before the model loads.

``flash_attention_2`` on an install without a usable ``flash-attn`` package used to be accepted and
then fail inside ``from_pretrained``, after the server was up. It falls back to ``sdpa`` with a
warning instead (same results, no FlashAttention speed-up).

Pratinav Seth, Lexsi Labs (AI Safety).
"""
from typing import Optional, Tuple


def settle_attention(attn: Optional[str], flash_available: bool) -> Tuple[Optional[str], Optional[int], Optional[str]]:
    """Return ``(attn_implementation, sliding_window to set or None, note to log or None)``."""
    if attn == "flash_attention_2" and not flash_available:
        return "sdpa", None, (
            "attn_implementation='flash_attention_2' needs the flash-attn package with CUDA, which is not usable here; "
            "using 'sdpa' instead."
        )
    return attn, None, None
