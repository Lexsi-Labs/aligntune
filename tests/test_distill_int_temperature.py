"""A whole-number temperature reaches generation as a float, which transformers requires."""
import pytest

from aligntune.core.distill.config import DistillTrainingConfig


def test_whole_number_temperature_becomes_a_float():
    cfg = DistillTrainingConfig(max_steps=1, temperature=3, alpha=1 / 2)
    assert cfg.temperature == 3.0 and isinstance(cfg.temperature, float)


@pytest.mark.parametrize("name,value", [("lmbda", 1), ("temperature_generation", 1), ("learning_rate", 1)])
def test_other_float_settings_given_as_ints_become_floats(name, value):
    cfg = DistillTrainingConfig(max_steps=1, **{name: value})
    assert isinstance(getattr(cfg, name), float) and getattr(cfg, name) == float(value)


def test_non_positive_temperature_is_still_refused():
    with pytest.raises(ValueError, match="temperature must be positive"):
        DistillTrainingConfig(max_steps=1, temperature=0)
