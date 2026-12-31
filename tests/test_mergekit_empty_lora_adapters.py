"""An empty lora_adapters list means no adapters, the same as None."""
import pytest

from aligntune.core.merge.mergekit_merger import MergekitMerger


@pytest.fixture
def merger():
    return MergekitMerger()


@pytest.mark.parametrize("method", ["linear", "slerp", "ties"])
def test_empty_adapter_list_is_the_same_as_none(merger, method):
    kwargs = dict(models=["model1", "model2"], method=method, base_model="model1" if method != "linear" else None)
    assert merger.build_config(lora_adapters=[], **kwargs) == merger.build_config(lora_adapters=None, **kwargs)


def test_adapter_list_of_the_wrong_length_is_still_refused(merger):
    with pytest.raises(ValueError, match="must match"):
        merger.build_config(models=["model1", "model2"], method="linear", lora_adapters=["a"])
