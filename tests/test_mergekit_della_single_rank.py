"""della_magprune on a weight whose rank dimension has length 1. Pratinav Seth, Lexsi Labs AI Safety."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mergekit")
from mergekit.sparsify import della_magprune


def test_single_element_rows_do_not_give_nan_probabilities():
    conv = torch.randn(16, 1, 4)  # depthwise conv weight: dim 1 has one element
    out = della_magprune(conv, density=0.5, epsilon=0.15)
    assert out.shape == conv.shape and torch.isfinite(out).all()
