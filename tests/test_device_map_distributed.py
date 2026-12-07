"""The model loader's placement under distributed launchers (torchrun sets WORLD_SIZE/LOCAL_RANK only)."""
import pytest

from aligntune.core.model_loader import resolve_device_map


@pytest.fixture
def clean_env(monkeypatch):
    for k in ("WORLD_SIZE", "LOCAL_RANK", "RANK", "ACCELERATE_USE_DDP", "ACCELERATE_USE_FSDP"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_single_process_keeps_auto(clean_env):
    assert resolve_device_map("auto", cuda_available=True) == "auto"


def test_auto_without_cuda_is_none(clean_env):
    assert resolve_device_map("auto", cuda_available=False) is None


def test_torchrun_gets_one_gpu_per_process(clean_env):
    clean_env.setenv("WORLD_SIZE", "2"); clean_env.setenv("LOCAL_RANK", "1"); clean_env.setenv("RANK", "1")
    placed = resolve_device_map("auto", cuda_available=True)
    assert placed == {"": 1}  # the process's own GPU for the whole model, never "auto"


def test_explicit_map_is_left_alone_under_torchrun(clean_env):
    clean_env.setenv("WORLD_SIZE", "2"); clean_env.setenv("LOCAL_RANK", "0")
    assert resolve_device_map({"": "cpu"}, cuda_available=True) == {"": "cpu"}


def test_torchrun_on_a_cpu_machine_places_nothing(clean_env):
    # A gloo/CPU launch has WORLD_SIZE > 1 and no CUDA: asking for GPU 1 would fail.
    clean_env.setenv("WORLD_SIZE", "2"); clean_env.setenv("LOCAL_RANK", "1")
    assert resolve_device_map("auto", cuda_available=False) is None


@pytest.mark.parametrize("value", ["", "two", " "])
def test_an_empty_or_non_numeric_world_size_is_a_single_process(clean_env, value):
    clean_env.setenv("WORLD_SIZE", value)
    assert resolve_device_map("auto", cuda_available=True) == "auto"


@pytest.mark.parametrize("value", ["", "one"])
def test_an_empty_or_non_numeric_local_rank_does_not_raise(clean_env, value):
    clean_env.setenv("ACCELERATE_USE_DDP", "true"); clean_env.setenv("LOCAL_RANK", value)
    assert resolve_device_map("auto", cuda_available=True) == "auto"


def test_explicit_ddp_flags_are_unchanged_without_cuda(clean_env):
    clean_env.setenv("ACCELERATE_USE_DDP", "true"); clean_env.setenv("LOCAL_RANK", "1")
    assert resolve_device_map("auto", cuda_available=False) == {"": 1}  # Accelerate's own flags are honoured without CUDA


def test_build_model_places_the_model_through_resolve_device_map(tmp_path, monkeypatch):
    # The pure function is tested above; this checks the loader asks it and uses its answer.
    from test_model_init_kwargs_and_loop import _config, _model, _tokenizer

    import aligntune.core.model_loader as model_loader
    from aligntune.core.registry import TaskType

    _model().save_pretrained(tmp_path)
    _tokenizer().save_pretrained(tmp_path)
    from transformers import AutoModelForCausalLM

    asked, loaded_with = [], {}
    real = AutoModelForCausalLM.from_pretrained

    def spy(device_map, cuda_available):
        asked.append(device_map)
        return {"": "cpu"}

    def load(path, **kwargs):
        loaded_with.update(kwargs)
        return real(path, **{**kwargs, "device_map": None})

    monkeypatch.setattr(model_loader, "resolve_device_map", spy)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", staticmethod(load))
    model_loader.build_model(_config(tmp_path, device_map="auto"), TaskType.SFT)
    assert asked == ["auto"]
    assert loaded_with["device_map"] == {"": "cpu"}  # what resolve_device_map answered reached from_pretrained
