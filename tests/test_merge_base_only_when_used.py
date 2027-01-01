"""The base model goes into the mergekit config only for a method that uses one.

mergekit takes a base that is not among the inputs as one more input, so a linear merge of two tuned models
with a base named stopped with "Missing required parameter weight".
"""
import pytest
import yaml

from aligntune.core.merge.mergekit_merger import METHODS_WITHOUT_BASE, MergekitMerger


@pytest.mark.parametrize("method", METHODS_WITHOUT_BASE)
def test_a_method_without_a_base_does_not_name_one(method):
    models = ["org/a", "org/b"]
    cfg = MergekitMerger().build_config(models=models, method=method, base_model="org/base")
    assert "base_model" not in cfg
    assert [m["model"] for m in cfg["models"]] == models


@pytest.mark.parametrize("method", ["ties", "task_arithmetic", "slerp", "dare_ties", "della"])
def test_a_method_with_a_base_keeps_it(method):
    cfg = MergekitMerger().build_config(models=["org/a", "org/b"], method=method, base_model="org/base")
    assert cfg["base_model"] == "org/base"


def test_tokenizer_source_is_a_model_when_the_method_has_no_base(monkeypatch):
    merger = MergekitMerger()
    monkeypatch.setattr(merger, "_vocab_sizes", lambda models: [10 + i for i, _ in enumerate(models)])
    models = ["org/a", "org/b"]
    linear = merger.generate_yaml(models=models, method="linear", base_model="org/base")
    assert yaml.safe_load(merger._with_tokenizer_source(linear, models, "org/base"))["tokenizer_source"] == "org/a"
    ties = merger.generate_yaml(models=models, method="ties", base_model="org/base")
    assert yaml.safe_load(merger._with_tokenizer_source(ties, models, "org/base"))["tokenizer_source"] == "base"
