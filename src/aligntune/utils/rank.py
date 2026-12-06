"""Which process of a distributed launch this is."""
import os


def is_rank_zero() -> bool:
    """False in every process of a torchrun / accelerate launch but the first (they set RANK); True otherwise."""
    try:
        return int(os.environ.get("RANK", "0") or 0) == 0
    except ValueError:
        return True
