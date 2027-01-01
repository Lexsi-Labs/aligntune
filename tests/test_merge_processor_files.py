"""A merged model gets the processor files mergekit leaves out (vLLM could not serve Qwen3.5 merges without them)."""
from aligntune.core.merge.mergekit_merger import restore_processor_files


def test_copies_missing_processor_files_from_the_first_source_that_has_them(tmp_path):
    base, other, out = tmp_path / "base", tmp_path / "other", tmp_path / "out"
    for d in (base, other, out):
        d.mkdir()
    (other / "preprocessor_config.json").write_text('{"a": 1}')
    (other / "video_preprocessor_config.json").write_text('{"v": 1}')
    got = restore_processor_files([base, other], out)
    assert sorted(got) == ["preprocessor_config.json", "video_preprocessor_config.json"]
    assert (out / "preprocessor_config.json").read_text() == '{"a": 1}'


def test_does_not_overwrite_and_never_raises(tmp_path, monkeypatch):
    import huggingface_hub

    def offline(*a, **k):
        raise OSError("no network in tests")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir(); out.mkdir()
    (src / "preprocessor_config.json").write_text("new")
    (out / "preprocessor_config.json").write_text("kept")
    assert restore_processor_files(src, out) == []
    assert (out / "preprocessor_config.json").read_text() == "kept"
    assert restore_processor_files(["no/such-repo-or-dir"], out) == []


def test_a_local_folder_is_never_looked_up_on_the_hub(tmp_path, monkeypatch):
    import huggingface_hub

    def boom(*a, **k):
        raise AssertionError("hub lookup for a local folder")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", boom)
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir(); out.mkdir()
    assert restore_processor_files(src, out) == []


def test_merge_from_yaml_restores_the_files_too(tmp_path, monkeypatch):
    from aligntune.core.merge import mergekit_merger as mm

    base, out = tmp_path / "base", tmp_path / "out"
    base.mkdir()
    (base / "preprocessor_config.json").write_text("{}")
    cfg = tmp_path / "m.yaml"
    cfg.write_text(f"merge_method: linear\nbase_model: {base}+some/lora\nmodels:\n  - model: {base}\n")
    monkeypatch.setattr(mm, "_require_mergekit", lambda: None)
    monkeypatch.setattr(mm, "restore_chat_template", lambda *a: False)
    monkeypatch.setattr(mm.subprocess, "run", lambda *a, **k: mm.subprocess.CompletedProcess(a, 0, "", ""))
    mm.MergekitMerger().merge_from_yaml(str(cfg), str(out))
    assert (out / "preprocessor_config.json").exists()
    for odd in ("- not a mapping", ": bad: yaml: [", "slices: [1]", "models: 3"):
        assert mm._models_named_in(odd) == []
    assert mm._models_named_in("slices:\n  - sources:\n      - model: a\n      - model: b+l\n") == ["a", "b"]


def test_merge_restores_the_files_too(tmp_path, monkeypatch):
    from aligntune.core.merge import mergekit_merger as mm

    base, other, out = tmp_path / "base", tmp_path / "other", tmp_path / "out"
    base.mkdir(); other.mkdir()
    (base / "preprocessor_config.json").write_text("{}")
    monkeypatch.setattr(mm, "_require_mergekit", lambda: None)
    monkeypatch.setattr(mm, "restore_chat_template", lambda *a: False)
    monkeypatch.setattr(mm.subprocess, "run", lambda *a, **k: mm.subprocess.CompletedProcess(a, 0, "", ""))
    mm.MergekitMerger().merge(models=[str(base), str(other)], output_path=str(out), method="linear")
    assert (out / "preprocessor_config.json").exists()


def test_models_named_in_reads_the_nested_lora_form():
    from aligntune.core.merge.mergekit_merger import MergekitMerger, _models_named_in

    text = MergekitMerger().generate_yaml(models=["a", "b"], method="task_arithmetic", base_model="base", lora_adapters=["la", None])
    assert _models_named_in(text) == ["base", "a", "b"]
