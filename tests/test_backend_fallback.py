"""A requested Unsloth backend never silently becomes TRL or transformers (aligntune.core.backend_choice).

Unsloth is made unimportable; nothing here needs a GPU or the network.
"""
import importlib
import logging
import sys
from types import SimpleNamespace

import pytest

from aligntune.core import backend_choice


@pytest.fixture
def no_unsloth(monkeypatch):
    """`import unsloth` fails, whether or not it is installed, and no earlier run's choice is cached."""
    import aligntune._imports as imports

    for name in ("PURE_TRL_MODE", "TRL_ONLY_MODE", "DISABLE_UNSLOTH_FOR_TRL", "DISABLE_UNSLOTH"):
        monkeypatch.setenv(name, "0")  # restored afterwards, also when the factory sets them
    monkeypatch.setitem(sys.modules, "unsloth", None)
    monkeypatch.setattr(imports, "UNSLOTH_AVAILABLE", None)
    monkeypatch.setattr(imports, "UNSLOTH_ERROR_INFO", None)


class _Config:
    def __init__(self, **attributes):
        self.__dict__.update(attributes)


def _config(**train):
    return _Config(train=SimpleNamespace(**train), model=SimpleNamespace(name_or_path="m"))


def _factory():
    pytest.importorskip("trl")
    import aligntune.core.backend_factory as factory

    return factory


def test_requested_unsloth_errors_by_default(no_unsloth, tmp_path):
    f = _factory()
    with pytest.raises(ImportError) as error:
        f.create_sft_trainer(model_name="tiny", dataset_name="rows", backend="unsloth", output_dir=str(tmp_path))
    message = str(error.value)
    assert message.startswith("The Unsloth backend cannot be used:")
    assert 'pip install "aligntune[unsloth]"' in message and "allow_backend_fallback=True" in message


def test_unsloth_after_a_trl_run_says_to_start_a_fresh_process(no_unsloth, monkeypatch, tmp_path):
    import aligntune._imports as imports

    monkeypatch.setattr(imports, "UNSLOTH_AVAILABLE", False)
    monkeypatch.setattr(imports, "UNSLOTH_ERROR_INFO", {"error_type": "disabled_for_compatibility", "error": "x"})
    with pytest.raises(ImportError, match="fresh Python process") as error:
        _factory().create_sft_trainer(model_name="tiny", dataset_name="rows", backend="unsloth",
                                      output_dir=str(tmp_path))
    assert "pip install" not in str(error.value)


@pytest.mark.parametrize("factory, kwargs, trainer", [
    ("create_sft_trainer", {}, "TRLSFTTrainer"),
    ("create_sft_trainer", {"task_type": "text_classification"}, "TextClassificationTrainer"),
    ("create_rl_trainer", {"algorithm": "dpo"}, "TRLDPOTrainer"),
])
def test_allowed_fallback_warns_and_is_recorded(no_unsloth, tmp_path, caplog, factory, kwargs, trainer):
    from aligntune.utils.provenance import build_provenance

    caplog.set_level(logging.WARNING)
    made = getattr(_factory(), factory)(model_name="tiny", dataset_name="rows", backend="unsloth",
                                        output_dir=str(tmp_path), allow_backend_fallback=True, **kwargs)
    assert type(made).__name__ == trainer
    assert "BACKEND FALLBACK (allow_backend_fallback=True)" in caplog.text
    record = backend_choice.backend_record(made.config)
    assert record["backend_requested"] == "unsloth" and record["backend_used"] == "trl"
    assert "cannot be used" in record["fallback_reason"]
    params = build_provenance(method="x", params=record)["params"]
    assert params["backend_used"] == "trl" and params["fallback_reason"] == record["fallback_reason"]
    assert made.provenance(inputs=[])["params"]["backend_used"] == "trl"
    assert "backend_used" not in str(made.config.to_dict())  # the record is not saved with the config


def test_distill_factory_and_unknown_backend(no_unsloth, tmp_path):
    f = _factory()
    args = dict(student_model="s", teacher_model="t", backend="unsloth", output_dir=str(tmp_path))
    with pytest.raises(ImportError, match="allow_backend_fallback=True"):
        f.create_distill_trainer(**args)
    made = f.create_distill_trainer(**args, allow_backend_fallback=True)
    assert backend_choice.backend_record(made.config)["backend_used"] == "trl"

    from aligntune.core.distill.trainer_factory import TrainerFactory

    made.config.model.backend = "unslot"
    with pytest.raises(ValueError, match="Unknown backend 'unslot'"):
        TrainerFactory.create_trainer(made.config)


def test_auto_records_its_choice_and_why(no_unsloth, tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    made = _factory().create_sft_trainer(model_name="tiny", dataset_name="rows", output_dir=str(tmp_path))
    record = backend_choice.backend_record(made.config)
    assert record["backend_requested"] == "auto" and record["backend_used"] == "trl"
    assert record["fallback_reason"] is None and "Unsloth cannot be used" in record["auto_reason"]
    assert "backend='auto' chose trl" in caplog.text


def test_the_end_of_train_repeats_the_warning_once(caplog):
    from aligntune.core.trainer_base import UnifiedTrainerBase, _checked_train

    config = _config(allow_backend_fallback=True)
    backend_choice.backend_fallback(config, "Unsloth was missing.", "trl")

    class Done:
        SAMPLE_CHECK = False
        _after_training = UnifiedTrainerBase._after_training
        train = _checked_train(lambda self: "trained")

    class Nested(Done):  # a subclass whose train() calls its parent's
        train = _checked_train(lambda self: Done.train(self))

    for trainer_class in (Done, Nested):
        caplog.clear()
        trainer = trainer_class()
        trainer.config = config
        caplog.set_level(logging.WARNING)
        assert trainer.train() == "trained"
        assert caplog.text.count("BACKEND FALLBACK reminder: backend 'unsloth' was asked for, but this run used trl") == 1


def test_a_model_unsloth_cannot_load(monkeypatch, tmp_path):
    """The architecture refusal inside build_model is an error unless the run allows the fallback."""
    from aligntune.core import model_loader
    from aligntune.core.sft.config import DatasetConfig, ModelConfig, SFTConfig, TaskType

    def refuse(*args, **kwargs):
        raise ValueError("this architecture is not supported")

    monkeypatch.setitem(sys.modules, "unsloth", SimpleNamespace(
        FastLanguageModel=SimpleNamespace(from_pretrained=refuse),
        FastModel=SimpleNamespace(from_pretrained=refuse),
    ))
    monkeypatch.setattr(model_loader, "_unsloth_loop_model_type", lambda config: None)
    config = SFTConfig(model=ModelConfig(name_or_path=str(tmp_path)), dataset=DatasetConfig(name="rows"))
    with pytest.raises(RuntimeError, match="Unsloth could not load .*not supported.*allow_backend_fallback=True"):
        model_loader.build_model(config, TaskType.SFT, use_unsloth=True)


def test_a_loader_stub_uses_the_run_config():
    """Distillation loads each model through a small stub config that names the run's config."""
    run = _config(allow_backend_fallback=True)
    stub = _Config(run_config=run, train=SimpleNamespace())
    backend_choice.backend_fallback(stub, "Unsloth could not load 'm'.", "transformers")
    assert backend_choice.backend_record(run)["backend_used"] == "transformers"


def test_model_loader_utilities_need_unsloth_when_asked(no_unsloth, monkeypatch):
    from aligntune.utils.model_loader import ModelLoader

    loader = ModelLoader()
    monkeypatch.setattr(loader, "_load_with_transformers", lambda *a, **k: "transformers")
    with pytest.raises(ImportError, match="allow_backend_fallback=True"):
        loader._load_from_hub("some/model", use_unsloth=True)
    assert loader._load_from_hub("some/model", use_unsloth=True, allow_backend_fallback=True) == "transformers"
    assert loader._load_from_hub("some/model") == "transformers"


@pytest.mark.parametrize("module, name, task", [
    ("sft_classification", "UnslothTextClassificationTrainer", "text_classification"),
    ("sft_token_classification", "UnslothTokenClassificationTrainer", "token_classification"),
])
def test_unsloth_classification_trainer_warns_twice(monkeypatch, caplog, module, name, task):
    torch = pytest.importorskip("torch")
    from aligntune.core import model_loader
    from aligntune.core.sft.config import DatasetConfig, ModelConfig, SFTConfig

    trainer_class = getattr(importlib.import_module(f"aligntune.backends.unsloth.sft.{module}"), name)
    config = SFTConfig(model=ModelConfig(name_or_path="tiny"), dataset=DatasetConfig(name="rows", task_type=task))
    monkeypatch.setattr(model_loader, "build_model", lambda **kwargs: (torch.nn.Linear(2, 2), None))
    trainer = trainer_class(config)
    caplog.set_level(logging.WARNING)
    trainer.setup_model()
    trainer._after_training()  # what train() runs when it returns
    assert caplog.text.count("BACKEND SWITCH") == 1 and caplog.text.count("BACKEND FALLBACK reminder") == 1
    record = backend_choice.backend_record(config)
    assert record["backend_requested"] == "unsloth" and record["backend_used"] == "transformers"


# --- text embeddings ------------------------------------------------------------------------------

def _embedding_config(**options):
    from aligntune.core.embedding import EmbeddingConfig

    return EmbeddingConfig(model_id="tiny", device="cpu", use_lora=False, **options)


@pytest.fixture
def plain(monkeypatch):
    from aligntune.backends.unsloth.embedding import embedding

    monkeypatch.setattr(embedding, "_load_plain", lambda *args, **kwargs: "plain model")
    return embedding


def test_default_embedding_backend_on_cpu_trains_plain_sentence_transformers(plain, caplog):
    config = _embedding_config()
    assert config.backend == "unsloth" and config.backend_explicit is False
    caplog.set_level(logging.WARNING)
    assert plain.UnslothEmbeddingTrainer(config)._load_model() == "plain model"
    assert "backend='unsloth' (the default) on cpu" in caplog.text
    record = backend_choice.backend_record(config)
    assert record["backend_used"] == "st" and record["fallback_reason"] is None


def test_named_unsloth_embedding_on_cpu_errors_unless_allowed(plain, caplog):
    with pytest.raises(RuntimeError, match="needs a CUDA GPU.*backend='st'.*allow_backend_fallback=True"):
        plain.UnslothEmbeddingTrainer(_embedding_config(backend="unsloth"))._load_model()

    allowed = _embedding_config(backend="unsloth", allow_backend_fallback=True)
    caplog.set_level(logging.WARNING)
    assert plain.UnslothEmbeddingTrainer(allowed)._load_model() == "plain model"
    assert "BACKEND FALLBACK (allow_backend_fallback=True)" in caplog.text
    record = backend_choice.backend_record(allowed)
    assert record["backend_used"] == "st" and "needs a CUDA GPU" in record["fallback_reason"]


def test_embedding_on_cuda_without_unsloth(no_unsloth, plain, monkeypatch, caplog):
    monkeypatch.setattr(plain, "resolve_device", lambda device: "cuda")
    caplog.set_level(logging.WARNING)
    default = _embedding_config()
    assert plain.UnslothEmbeddingTrainer(default)._load_model() == "plain model"
    assert "BACKEND SWITCH" in caplog.text
    assert backend_choice.backend_record(default)["backend_requested"] == "unsloth (default)"
    with pytest.raises(ImportError, match="allow_backend_fallback=True"):
        plain.UnslothEmbeddingTrainer(_embedding_config(backend="unsloth"))._load_model()


def test_loading_an_export_without_unsloth_warns_instead_of_failing(no_unsloth, plain, monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(plain, "resolve_device", lambda device: "cuda")
    monkeypatch.setattr(plain, "_with_prompts", lambda model, prompts: model)
    caplog.set_level(logging.WARNING)
    assert plain.UnslothEmbeddingTrainer.load_export(str(tmp_path)) == "plain model"
    assert "BACKEND FALLBACK" in caplog.text


def test_create_embedding_trainer_tells_a_named_backend_from_the_default():
    from aligntune.core.backend_factory import create_embedding_trainer

    default = create_embedding_trainer(model_id="tiny", device="cpu")
    assert default.config.backend == "unsloth" and default.config.backend_explicit is False
    assert create_embedding_trainer(model_id="tiny", device="cpu", backend="unsloth").config.backend_explicit
    named = create_embedding_trainer(config={"model_id": "tiny", "device": "cpu", "backend": "unsloth"})
    assert named.config.backend_explicit


# --- backend="auto": an Unsloth incompatibility is never an error ---------------------------------

@pytest.fixture
def unsloth_installed(monkeypatch):
    """As on a GPU machine with Unsloth: auto would pick it. Nothing imports it."""
    f = _factory()
    monkeypatch.setattr(f, "_unsloth_could_run", lambda: True)
    monkeypatch.setattr(f, "_unsloth_refuses_tokenizer", lambda *args: False)
    monkeypatch.setattr(f, "_enable_unsloth_backend", lambda: None)
    monkeypatch.setattr(f.BackendFactory, "get_recommended_backend",
                        lambda training_type, algorithm=None: f.BackendConfig(
                            training_type, f.BackendType.UNSLOTH, algorithm, reason="Unsloth is available"))
    return f


@pytest.fixture
def dory(tmp_path):
    folder = tmp_path / "dory"
    folder.mkdir()
    (folder / "config.json").write_text('{"model_type": "dory"}')
    return str(folder)


def _assert_auto_used_trl(made, caplog, reason):
    record = backend_choice.backend_record(made.config)
    assert record["backend_requested"] == "auto" and record["backend_used"] == "trl"
    assert reason in record["auto_reason"]
    assert reason in caplog.text and "so using TRL" in caplog.text


@pytest.mark.parametrize("factory, kwargs, trainer", [
    ("create_sft_trainer", {}, "TRLSFTTrainer"),
    ("create_rl_trainer", {"algorithm": "dpo"}, "TRLDPOTrainer"),
    ("create_rl_trainer", {"algorithm": "grpo"}, "TRLGRPOTrainer"),
])
def test_auto_uses_trl_for_dory(unsloth_installed, dory, tmp_path, caplog, factory, kwargs, trainer):
    caplog.set_level(logging.WARNING)
    made = getattr(unsloth_installed, factory)(model_name=dory, dataset_name="rows",
                                              output_dir=str(tmp_path), **kwargs)
    assert type(made).__name__ == trainer
    _assert_auto_used_trl(made, caplog, "Dory model")


def test_auto_from_a_yaml_file_and_distill_use_trl_for_dory(unsloth_installed, dory, tmp_path, caplog):
    config = tmp_path / "run.yaml"
    config.write_text(f"model:\n  name_or_path: {dory}\ndatasets:\n  - name: rows\n"
                      f"logging:\n  output_dir: {tmp_path}\n")
    caplog.set_level(logging.WARNING)
    _assert_auto_used_trl(unsloth_installed.create_sft_trainer(config=str(config)), caplog, "Dory model")
    made = unsloth_installed.create_distill_trainer(student_model=dory, teacher_model="t", backend="auto",
                                                    output_dir=str(tmp_path))
    _assert_auto_used_trl(made, caplog, "Dory model")


@pytest.mark.parametrize("kwargs, reason", [
    ({"loop": {"sampling": {"min_passes": 1, "max_passes": 2}}}, "model.loop.sampling"),
    ({"resume_from_checkpoint": True}, "resumes from a checkpoint"),
    ({"task_type": "chat_completion"}, "chat_completion"),
    ({"task_type": "text_classification"}, "text_classification"),
])
def test_auto_uses_trl_for_what_only_trl_trains(unsloth_installed, tmp_path, caplog, kwargs, reason):
    caplog.set_level(logging.WARNING)
    made = unsloth_installed.create_sft_trainer(model_name="tiny", dataset_name="rows",
                                                output_dir=str(tmp_path), **kwargs)
    _assert_auto_used_trl(made, caplog, reason)


def test_auto_picked_unsloth_that_then_fails_to_import(unsloth_installed, no_unsloth, tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    made = unsloth_installed.create_sft_trainer(model_name="tiny", dataset_name="rows", output_dir=str(tmp_path))
    assert type(made).__name__ == "TRLSFTTrainer"
    assert "BACKEND FALLBACK (backend='auto')" in caplog.text
    record = backend_choice.backend_record(made.config)
    assert record["backend_requested"] == "auto" and record["backend_used"] == "trl"


def test_auto_distill_without_unsloth(no_unsloth, tmp_path):
    made = _factory().create_distill_trainer(student_model="s", teacher_model="t", backend="auto",
                                             output_dir=str(tmp_path))
    assert backend_choice.backend_record(made.config)["backend_used"] == "trl"

    from aligntune.core.distill.trainer_factory import TrainerFactory

    made.config.model.backend = "auto"
    again = TrainerFactory.create_trainer(made.config)
    assert backend_choice.backend_record(again.config)["backend_requested"] == "auto"


@pytest.mark.parametrize("error", [ValueError, NotImplementedError])  # the second is a RuntimeError
def test_a_model_unsloth_cannot_load_under_auto(monkeypatch, tmp_path, caplog, error):
    from aligntune.core import model_loader
    from aligntune.core.sft.config import DatasetConfig, ModelConfig, SFTConfig, TaskType

    def refuse(*args, **kwargs):
        raise error("this architecture is not supported")

    monkeypatch.setitem(sys.modules, "unsloth", SimpleNamespace(
        FastLanguageModel=SimpleNamespace(from_pretrained=refuse)))
    monkeypatch.setattr(model_loader, "_unsloth_loop_model_type", lambda config: None)
    load = model_loader.build_model
    monkeypatch.setattr(model_loader, "build_model", lambda *a, **k: ("loaded", k["use_unsloth"]))
    config = SFTConfig(model=ModelConfig(name_or_path=str(tmp_path)), dataset=DatasetConfig(name="rows"))
    backend_choice.record_backend(config, "auto", "unsloth", "Unsloth is available")
    caplog.set_level(logging.WARNING)
    assert load(config, TaskType.SFT, use_unsloth=True) == ("loaded", False)
    assert "BACKEND FALLBACK (backend='auto')" in caplog.text
    record = backend_choice.backend_record(config)
    assert record["backend_used"].startswith("transformers") and "not supported" in record["fallback_reason"]


def test_a_reward_model_set_to_unsloth_still_errors_under_auto(no_unsloth):
    from aligntune.core import model_loader

    config = _config()
    config.model.reward_value_loading_type = "unsloth"
    backend_choice.record_backend(config, "auto", "unsloth", "Unsloth is available")
    with pytest.raises(ImportError, match="reward_value_loading_type='unsloth'"):
        model_loader.build_reward_model(config)


@pytest.mark.parametrize("in_file, flags, expected", [
    (False, [], "auto"),
    (False, ["--backend", "unsloth"], "unsloth"),
    (True, [], "auto"),
    (True, ["--backend", "unsloth"], "unsloth"),
])
def test_cli_train_passes_the_backend_on(tmp_path, monkeypatch, in_file, flags, expected):
    testing = pytest.importorskip("typer.testing")
    from aligntune.cli import unified

    seen = {}

    def fake(**kwargs):
        seen.update(kwargs.get("config") or kwargs)
        return SimpleNamespace(train=lambda: {"training_time": 0.0, "model_path": "out"})

    monkeypatch.setattr(unified, "create_sft_trainer", fake)
    args = ["--model", "m", "--dataset", "d"]
    if in_file:
        (tmp_path / "run.yaml").write_text("model:\n  name_or_path: m\ndatasets:\n  - name: d\n")
        args = ["--config", str(tmp_path / "run.yaml")]
    result = testing.CliRunner().invoke(unified.app, ["train", *args, *flags])
    assert result.exit_code == 0, result.output
    assert seen["backend"] == expected


@pytest.mark.parametrize("factory, kwargs, trainer", [
    ("create_sft_trainer", {}, "TRLSFTTrainer"),
    ("create_rl_trainer", {"algorithm": "dpo"}, "TRLDPOTrainer"),
])
def test_named_unsloth_on_dory_with_the_fallback_allowed_uses_trl(
        unsloth_installed, dory, tmp_path, caplog, factory, kwargs, trainer):
    caplog.set_level(logging.WARNING)
    made = getattr(unsloth_installed, factory)(model_name=dory, dataset_name="rows", backend="unsloth",
                                              output_dir=str(tmp_path), allow_backend_fallback=True, **kwargs)
    assert type(made).__name__ == trainer
    assert "BACKEND FALLBACK (allow_backend_fallback=True)" in caplog.text
    record = backend_choice.backend_record(made.config)
    assert record["backend_requested"] == "unsloth" and record["backend_used"] == "trl"
    assert "Dory model" in record["fallback_reason"]


def test_named_unsloth_on_dory_still_errors(dory):
    from aligntune.core import model_loader
    from aligntune.core.sft.config import DatasetConfig, ModelConfig, SFTConfig, TaskType

    config = SFTConfig(model=ModelConfig(name_or_path=dory), dataset=DatasetConfig(name="rows"))
    backend_choice.record_backend(config, "unsloth", "unsloth")
    with pytest.raises(ValueError, match="use backend='trl'"):
        model_loader.build_model(config, TaskType.SFT, use_unsloth=True)


def test_embedding_model_unsloth_cannot_load_falls_back_unless_named(monkeypatch, caplog):
    from aligntune.backends.unsloth.embedding import embedding
    from aligntune.core.embedding import EmbeddingConfig

    class Refuses:
        @staticmethod
        def from_pretrained(**kwargs):
            raise ValueError("this architecture is not supported")

    def config(**options):
        return EmbeddingConfig(model_id="tiny", device="cpu", use_lora=False, **options)

    monkeypatch.setattr(embedding, "resolve_device", lambda device: "cuda")
    monkeypatch.setattr(embedding, "_fast_sentence_transformer", lambda *args, **kwargs: Refuses)
    monkeypatch.setattr(embedding, "_load_plain", lambda *args, **kwargs: "plain model")
    default = config()
    caplog.set_level(logging.WARNING)
    assert embedding.UnslothEmbeddingTrainer(default)._load_model() == "plain model"
    assert "BACKEND SWITCH" in caplog.text
    assert backend_choice.backend_record(default)["backend_used"] == "st"
    with pytest.raises(ValueError, match="not supported"):  # named: Unsloth's error
        embedding.UnslothEmbeddingTrainer(config(backend="unsloth"))._load_model()


# --- trainers that call Unsloth's loader themselves (PPO, PACE, counterfactual GRPO) -----------------

def _refusing_unsloth(monkeypatch, message="OpenAIGPTLMHeadModel does not support this architecture yet"):
    def refuse(*args, **kwargs):
        raise ValueError(message)

    loader = SimpleNamespace(from_pretrained=refuse)
    monkeypatch.setitem(sys.modules, "unsloth", SimpleNamespace(FastLanguageModel=loader, FastModel=loader))
    return loader


@pytest.mark.parametrize("requested, allow, named, outcome", [
    ("auto", False, False, "falls back"),
    ("unsloth", True, False, "falls back"),
    ("unsloth", False, False, "errors"),
    ("auto", False, True, "errors"),  # reward_value_loading_type='unsloth' names it
])
def test_load_with_unsloth_goes_on_without_it_only_where_allowed(monkeypatch, requested, allow, named, outcome):
    from aligntune.core.model_loader import load_with_unsloth

    loader = _refusing_unsloth(monkeypatch)
    config = _config(allow_backend_fallback=allow)
    backend_choice.record_backend(config, requested, "unsloth")
    if outcome == "errors":
        with pytest.raises(RuntimeError, match="Unsloth could not load 'm'.*allow_backend_fallback=True"):
            load_with_unsloth(config, "m", loader=loader, named=named)
    else:
        assert load_with_unsloth(config, "m", loader=loader, named=named) is None
        assert backend_choice.backend_record(config)["backend_used"].startswith("transformers")


def test_load_with_unsloth_returns_what_loads_and_raises_other_errors(monkeypatch):
    from aligntune.core.model_loader import load_with_unsloth

    config = _config()
    got = load_with_unsloth(config, "m", loader=SimpleNamespace(from_pretrained=lambda **k: ("model", k)), x=1)
    assert got == ("model", {"model_name": "m", "x": 1})
    backend_choice.record_backend(config, "auto", "unsloth")
    loader = _refusing_unsloth(monkeypatch, "the gate is not yet open")  # "not yet", not a refusal of the model
    with pytest.raises(ValueError, match="gate"):
        load_with_unsloth(config, "m", loader=loader)


def _ppo_trainer(monkeypatch, backend_requested):
    """An Unsloth PPO trainer shell whose Unsloth refuses every model (no GPU, nothing loads)."""
    _refusing_unsloth(monkeypatch)
    try:
        ppo = importlib.import_module("aligntune.backends.unsloth.rl.ppo.ppo")
    except ImportError as e:
        pytest.skip(f"needs the trainer's own imports: {e}")
    config = _Config(model=SimpleNamespace(reward_value_loading_type=None), train=SimpleNamespace())
    backend_choice.record_backend(config, backend_requested, "unsloth")
    trainer = object.__new__(ppo.UnslothPPOTrainer)
    trainer.config = config
    seen = []
    monkeypatch.setattr(trainer, "_load_value_model_standard", lambda name: seen.append(name), raising=False)
    return trainer, seen


def test_ppo_loads_its_value_model_without_unsloth_under_auto(monkeypatch):
    trainer, seen = _ppo_trainer(monkeypatch, "auto")
    trainer._load_value_model_unsloth("m", 64, {})
    assert seen == ["m"]


def test_ppo_value_model_still_errors_for_a_named_backend_or_loading_type(monkeypatch):
    trainer, seen = _ppo_trainer(monkeypatch, "unsloth")
    with pytest.raises(RuntimeError, match="Unsloth could not load 'm'"):
        trainer._load_value_model_unsloth("m", 64, {})
    trainer, seen = _ppo_trainer(monkeypatch, "auto")
    trainer.config.model.reward_value_loading_type = "unsloth"  # names Unsloth for this model
    with pytest.raises(RuntimeError, match="Unsloth could not load 'm'"):
        trainer._load_value_model_unsloth("m", 64, {})
    assert seen == []


@pytest.fixture
def no_checkpointing(tmp_path):
    """A model folder whose architecture (OpenAI-GPT) has no gradient checkpointing, as Unsloth refuses."""
    transformers = pytest.importorskip("transformers")
    folder = tmp_path / "openai-gpt"
    transformers.OpenAIGPTConfig(n_layer=1, n_head=1, n_embd=8).save_pretrained(folder)
    return str(folder)


@pytest.mark.parametrize("factory, kwargs, trainer", [
    ("create_sft_trainer", {}, "TRLSFTTrainer"),
    ("create_rl_trainer", {"algorithm": "grpo"}, "TRLGRPOTrainer"),
    ("create_rl_trainer", {"algorithm": "pace"}, "TRLPaceTrainer"),
])
def test_auto_uses_trl_for_a_model_without_gradient_checkpointing(
        unsloth_installed, no_checkpointing, tmp_path, caplog, factory, kwargs, trainer):
    """Unsloth refuses such a model at load time, too late for trainers that go on only with Unsloth's patched TRL."""
    caplog.set_level(logging.WARNING)
    made = getattr(unsloth_installed, factory)(model_name=no_checkpointing, dataset_name="rows",
                                              output_dir=str(tmp_path), **kwargs)
    assert type(made).__name__ == trainer
    _assert_auto_used_trl(made, caplog, "does not support gradient checkpointing")


def test_a_model_with_gradient_checkpointing_is_not_held_back(tmp_path):
    transformers = pytest.importorskip("transformers")
    f = _factory()
    folder = tmp_path / "gpt2"
    transformers.GPT2Config(n_layer=1, n_head=1, n_embd=8).save_pretrained(folder)
    assert not f._cannot_checkpoint(str(folder))
    assert not f._cannot_checkpoint(None) and not f._cannot_checkpoint(str(tmp_path / "missing"))  # can't tell



def test_the_checkpointing_check_looks_at_the_model_not_the_tokenizer_repository(unsloth_installed, no_checkpointing, tmp_path):
    transformers = pytest.importorskip("transformers")
    gpt2 = tmp_path / "gpt2"
    transformers.GPT2Config(n_layer=1, n_head=1, n_embd=8).save_pretrained(gpt2)
    config = _Config(model=SimpleNamespace(name_or_path=no_checkpointing, model_init_kwargs={}), train=SimpleNamespace())
    reason = unsloth_installed._unsloth_incompatibility(unsloth_installed.TrainingType.RL, config, str(gpt2), False)
    assert reason and "does not support gradient checkpointing" in reason and no_checkpointing in reason
