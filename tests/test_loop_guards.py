"""The looped-model guards.

Covers, without loading any model: require_pinned_revision (a looped Hub model
whose config needs repository code, auto_map, must be pinned to a 40-hex
commit; local folders and models whose class ships with transformers pass) and
require_no_sampling wired through the shared setup_model wrappers of the RL
and distillation trainer bases. The skip-list and reentrant-checkpointing
helpers themselves are covered in test_loop_lora_targets.py.
"""
import types

import pytest

from aligntune.core.peft.loop_settings import require_no_sampling, require_pinned_revision


# --- require_pinned_revision -------------------------------------------------

HUB_NAME = "inkling/inkling2-loop-text"
COMMIT = "a" * 40
REMOTE_LOOPED = {"model_type": "custom_loop", "loop_num_passes": 3, "auto_map": {"AutoConfig": "x.Config"}}


def test_pinned_revision_allows_pinned_hub_load():
    require_pinned_revision(HUB_NAME, True, COMMIT)  # no raise
    require_pinned_revision(HUB_NAME, True, "b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0")


def test_pinned_revision_refuses_unpinned_hub_load():
    with pytest.raises(ValueError, match="pinned to a commit"):
        require_pinned_revision(HUB_NAME, True, None, config_dict=REMOTE_LOOPED)
    with pytest.raises(ValueError, match="pinned to a commit"):
        require_pinned_revision(HUB_NAME, True, "main", config_dict=REMOTE_LOOPED)
    with pytest.raises(ValueError, match="pinned to a commit"):
        require_pinned_revision(HUB_NAME, True, "A" * 40, config_dict=REMOTE_LOOPED)  # not lowercase hex
    with pytest.raises(ValueError, match="pinned to a commit"):
        require_pinned_revision(HUB_NAME, True, "a" * 39, config_dict=REMOTE_LOOPED)


def test_pinned_revision_allows_local_folder_and_no_trust(tmp_path):
    require_pinned_revision(str(tmp_path), True, None)  # local folder: no pin needed
    require_pinned_revision(HUB_NAME, False, None)  # trust_remote_code off
    require_pinned_revision(HUB_NAME, None, None)  # falsy counts as off


def test_unsloth_load_refuses_unpinned_remote_code_looped_model(monkeypatch):
    """build_model(use_unsloth=True) runs the same guard before any config probe or load."""
    import sys

    from transformers import AutoConfig, PretrainedConfig

    from aligntune.core.model_loader import build_model
    from aligntune.core.registry import TaskType

    calls = []

    def must_not_run(name):
        def record(*args, **kwargs):
            calls.append(name)  # recorded, not raised: build_model swallows some load errors
            raise RuntimeError(name)
        return record

    loader = types.SimpleNamespace(from_pretrained=must_not_run("unsloth"))
    monkeypatch.setitem(sys.modules, "unsloth", types.SimpleNamespace(FastLanguageModel=loader, FastModel=loader))
    monkeypatch.setattr(AutoConfig, "from_pretrained", staticmethod(must_not_run("AutoConfig")))
    monkeypatch.setattr(PretrainedConfig, "get_config_dict", staticmethod(lambda *a, **k: (dict(REMOTE_LOOPED), {})))
    model = types.SimpleNamespace(
        name_or_path=HUB_NAME, tokenizer_name_or_path=None, max_seq_length=32, quantization={}, precision="fp32",
        trust_remote_code=True, embedding_init_method=None, device_map="cpu",
        peft=types.SimpleNamespace(enabled=False), model_init_kwargs={}, ref_model_init_kwargs={}, loop={},
    )
    config = types.SimpleNamespace(model=model, dataset=None, datasets=None)
    with pytest.raises(ValueError, match="pinned to a commit"):
        build_model(config, TaskType.SFT, use_unsloth=True)
    assert calls == []


# --- require_no_sampling through the shared setup_model wrappers -------------

def _looped_model_block(sampling=None):
    loop = {"num_passes": 2}
    if sampling is not None:
        loop["sampling"] = sampling
    return types.SimpleNamespace(loop=loop)


def test_rl_trainer_base_wrapper_refuses_sampling():
    """RLTrainerBase.__init_subclass__ wraps setup_model with require_no_sampling."""
    from aligntune.core.rl.trainer_base import RLTrainerBase

    calls = []

    class _Trainer(RLTrainerBase):
        def setup_model(self):
            calls.append("setup")

    _Trainer.__abstractmethods__ = frozenset()  # only setup_model is under test
    trainer = _Trainer.__new__(_Trainer)
    trainer.config = types.SimpleNamespace(model=_looped_model_block({"values": [1], "probs": [1.0]}))
    with pytest.raises(ValueError, match="loop.sampling"):
        trainer.setup_model()
    assert calls == []  # refused before setup ran


def test_rl_trainer_base_wrapper_passes_without_sampling():
    from aligntune.core.rl.trainer_base import RLTrainerBase

    calls = []

    class _Trainer(RLTrainerBase):
        def setup_model(self):
            calls.append("setup")
            self.model = types.SimpleNamespace(config=types.SimpleNamespace())

    _Trainer.__abstractmethods__ = frozenset()  # only setup_model is under test
    trainer = _Trainer.__new__(_Trainer)
    trainer.config = types.SimpleNamespace(model=_looped_model_block())
    trainer.setup_model()
    assert calls == ["setup"]


def test_distill_trainer_base_wrapper_refuses_sampling():
    from aligntune.core.distill.trainer_base import DistillTrainerBase

    calls = []

    class _Trainer(DistillTrainerBase):
        def setup_model(self):
            calls.append("setup")

    _Trainer.__abstractmethods__ = frozenset()  # only setup_model is under test
    trainer = _Trainer.__new__(_Trainer)
    trainer.config = types.SimpleNamespace(model=_looped_model_block({"values": [1], "probs": [1.0]}))
    with pytest.raises(ValueError, match="loop.sampling"):
        trainer.setup_model()
    assert calls == []


def test_distill_trainer_base_wrapper_passes_without_sampling():
    from aligntune.core.distill.trainer_base import DistillTrainerBase

    calls = []

    class _Trainer(DistillTrainerBase):
        def setup_model(self):
            calls.append("setup")
            self.model = types.SimpleNamespace(config=types.SimpleNamespace())

    _Trainer.__abstractmethods__ = frozenset()  # only setup_model is under test
    trainer = _Trainer.__new__(_Trainer)
    trainer.config = types.SimpleNamespace(model=_looped_model_block())
    trainer.setup_model()
    assert calls == ["setup"]


# --- require_no_sampling itself (message shape used by the wrappers) ---------

def test_require_no_sampling_message_names_the_trainer():
    with pytest.raises(ValueError, match="TRL DPO"):
        require_no_sampling(_looped_model_block({"values": [1], "probs": [1.0]}), "TRL DPO")
    require_no_sampling(_looped_model_block(), "TRL DPO")  # no sampling: ok
    require_no_sampling(types.SimpleNamespace(), "TRL DPO")  # no loop at all: ok


def test_pinned_revision_allows_native_or_non_looped_configs():
    # Dory/Inkling ship with transformers: their Hub configs have no auto_map.
    require_pinned_revision(HUB_NAME, True, None, config_dict={"model_type": "dory", "n_recurrent_loops": 2})
    # Remote code but not a looped model: out of this guard's scope.
    require_pinned_revision(HUB_NAME, True, None, config_dict={"model_type": "x", "auto_map": {}})
    # The caller's model.loop marks it looped even without a loop key in the config.
    with pytest.raises(ValueError, match="pinned to a commit"):
        require_pinned_revision(HUB_NAME, True, None, looped=True, config_dict={"model_type": "x", "auto_map": {}})
    # Multimodal wrapper: the loop key sits in text_config.
    with pytest.raises(ValueError, match="pinned to a commit"):
        require_pinned_revision(
            HUB_NAME, True, None, config_dict={"auto_map": {}, "text_config": {"model_type": "inkling2_loop_text"}}
        )


def test_pinned_revision_fails_closed_when_looped_config_is_unreadable(monkeypatch):
    from transformers import PretrainedConfig

    def unreadable(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(PretrainedConfig, "get_config_dict", unreadable)
    # Fails closed whether or not the model is known to be looped: an unreadable
    # (e.g. gated) config must not skip the check and then run repository code.
    for looped in (False, True):
        with pytest.raises(ValueError, match="could not be read"):
            require_pinned_revision(HUB_NAME, True, None, looped=looped)
