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


def test_merge_writes_the_tokenizer_source_into_the_yaml_mergekit_runs(tmp_path, monkeypatch):
    from aligntune.core.merge import mergekit_merger as mm

    seen = {}

    def fake_run(cmd, **kw):
        seen["yaml"] = yaml.safe_load(open(cmd[1]).read())
        return mm.subprocess.CompletedProcess(cmd, 0, "", "")

    dirs = [tmp_path / n for n in ("base", "tuned", "other")]
    for d in dirs:
        d.mkdir()
    base, tuned, other = map(str, dirs)
    monkeypatch.setattr(mm, "_require_mergekit", lambda: None)
    monkeypatch.setattr(mm, "restore_chat_template", lambda *a: False)
    monkeypatch.setattr(mm, "restore_processor_files", lambda *a: [])
    monkeypatch.setattr(mm.subprocess, "run", fake_run)
    monkeypatch.setattr(MergekitMerger, "_vocab_sizes", staticmethod(lambda models: [248077, 248320, 248320]))
    MergekitMerger().merge(models=[tuned, other], output_path=str(tmp_path / "out"), method="task_arithmetic", base_model=base)
    assert seen["yaml"]["tokenizer_source"] == "base"
