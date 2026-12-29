"""Models with different vocabulary sizes are merged with a tokenizer source."""
import yaml

from aligntune.core.merge.mergekit_merger import MergekitMerger


def _yaml(merger, models, base="base"):
    return merger.generate_yaml(models=models, method="task_arithmetic", base_model=base, weights=[0.5, 0.5])


def test_different_vocab_sizes_add_tokenizer_source(monkeypatch):
    merger = MergekitMerger()
    monkeypatch.setattr(MergekitMerger, "_vocab_sizes", staticmethod(lambda models: [248077, 248320, 248320]))
    out = merger._with_tokenizer_source(_yaml(merger, ["tuned", "other"]), ["tuned", "other"], "base")
    assert yaml.safe_load(out)["tokenizer_source"] == "base"


def test_without_a_base_the_first_model_is_the_source(monkeypatch):
    merger = MergekitMerger()
    monkeypatch.setattr(MergekitMerger, "_vocab_sizes", staticmethod(lambda models: [248077, 248320]))
    out = merger._with_tokenizer_source(merger.generate_yaml(models=["a", "b"], method="linear"), ["a", "b"], None)
    assert yaml.safe_load(out)["tokenizer_source"] == "a"


def test_equal_sizes_leave_the_yaml_alone(monkeypatch):
    merger = MergekitMerger()
    monkeypatch.setattr(MergekitMerger, "_vocab_sizes", staticmethod(lambda models: [248320, 248320, 248320]))
    text = _yaml(merger, ["tuned", "other"])
    assert merger._with_tokenizer_source(text, ["tuned", "other"], "base") == text


def test_unreadable_sizes_leave_the_yaml_alone(monkeypatch):
    merger = MergekitMerger()
    monkeypatch.setattr(MergekitMerger, "_vocab_sizes", staticmethod(lambda models: [None, 248320, None]))
    text = _yaml(merger, ["tuned", "other"])
    assert merger._with_tokenizer_source(text, ["tuned", "other"], "base") == text


def test_sizes_come_from_config_json_without_remote_code(monkeypatch):
    from transformers import PretrainedConfig

    cfgs = {"a": {"vocab_size": 10}, "b": {"text_config": {"vocab_size": 12}}, "c": {}}
    monkeypatch.setattr(PretrainedConfig, "get_config_dict", classmethod(lambda cls, m, **kw: (cfgs[m], {})))
    assert MergekitMerger._vocab_sizes(["a", "b", "c"]) == [10, 12, None]
