"""
TRL Backend implementations for AlignTune.


This module provides pure TRL backend implementations for reliable
and battle-tested training across all supported algorithms.
"""

import importlib.util
import logging


def _install_fused_head_fallback() -> None:
    """Put the full-logits fallback over trl's ``add_fused_lm_head`` as soon as this package is imported.

    Trainers built directly on trl's classes (RAFT, for one)
    never go through ``UnifiedTrainerBase``, which used to be the only caller. Does
    nothing when trl is not installed; a failure is logged as a warning, since the
    trainer would then crash without Triton or drop a custom ``lm_head.forward``.
    """
    if importlib.util.find_spec("trl") is None:
        return
    try:
        from .fused_head import install

        install()
    except Exception:
        logging.getLogger(__name__).warning("fused-head fallback not installed", exc_info=True)


_install_fused_head_fallback()

try:
    from .sft.sft import TRLSFTTrainer
    SFT_AVAILABLE = True
except ImportError:
    SFT_AVAILABLE = False
    TRLSFTTrainer = None

try:
    from .rl.dpo.dpo import TRLDPOTrainer
    DPO_AVAILABLE = True
except ImportError:
    DPO_AVAILABLE = False
    TRLDPOTrainer = None

try:
    from .rl.ppo.ppo import TRLPPOTrainer
    PPO_AVAILABLE = True
except ImportError:
    PPO_AVAILABLE = False
    TRLPPOTrainer = None

try:
    from .rl.grpo.grpo import TRLGRPOTrainer
    GRPO_AVAILABLE = True
except ImportError:
    GRPO_AVAILABLE = False
    TRLGRPOTrainer = None

try:
    from .rl.gspo.gspo import TRLGSPOTrainer
    GSPO_AVAILABLE = True
except ImportError:
    GSPO_AVAILABLE = False
    TRLGSPOTrainer = None

__all__ = [
    "TRLSFTTrainer",
    "TRLDPOTrainer",
    "TRLPPOTrainer",
    "TRLGRPOTrainer",
    "TRLGSPOTrainer",
    "SFT_AVAILABLE",
    "DPO_AVAILABLE",
    "PPO_AVAILABLE",
    "GRPO_AVAILABLE",
    "GSPO_AVAILABLE",
]
