"""Load sites, refusals, rollout depth.

CPU-only, tmp_path, no downloads. Tiny models come from test_model_classes.
"""

import json
import os
import subprocess
import sys
import textwrap
import types

import pytest
import torch

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from test_model_classes import (  # noqa: E402,F401 - fixtures
    TEXT,
    tiny_dory_path,
    tiny_llama_path,
    tiny_multimodal_inkling_path,
)

SHA = "0123456789abcdef0123456789abcdef01234567"


def _hub_repo(hf_home, repo_id, files_from, refs=("main",)):
    """Put the files of a local folder into an offline Hub cache as repo_id."""
    root = hf_home / "hub" / ("models--" + repo_id.replace("/", "--"))
    snapshot = root / "snapshots" / SHA
    snapshot.mkdir(parents=True)
    for f in files_from.iterdir():
        if f.is_file():  # tiny_llama_path is tmp_path itself, which also holds hf/
            (snapshot / f.name).write_bytes(f.read_bytes())
    (root / "refs").mkdir()
    for ref in refs:
        (root / "refs" / ref).write_text(SHA)


@pytest.fixture
def hub_adapter(tmp_path, tiny_llama_path):
    """org/base (main only) and org/adapter (main and v1) in an offline cache."""
    hf_home = tmp_path / "hf"
    _hub_repo(hf_home, "org/base", tiny_llama_path)
    base = transformers.AutoModelForCausalLM.from_pretrained(tiny_llama_path)
    lora = peft.get_peft_model(base, peft.LoraConfig(r=2, target_modules=["q_proj"]))
    adapter_dir = tmp_path / "adapter_local"
    lora.save_pretrained(adapter_dir)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    cfg["base_model_name_or_path"] = "org/base"
    (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg))
    _hub_repo(hf_home, "org/adapter", adapter_dir, refs=("main", "v1"))
    return hf_home


def _load_offline(hf_home, kwargs):
    """load_causal_lm('org/adapter') in a fresh process: HF_HUB_OFFLINE is read at import."""
    script = textwrap.dedent(
        """
        import json, sys
        from aligntune.core.model_classes import load_causal_lm
        model = load_causal_lm("org/adapter", **json.loads(sys.argv[1]))
        print(type(model).__name__, bool(getattr(model, "_hf_peft_config_loaded", False)))
        """
    )
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HOME=str(hf_home))
    env.pop("HF_HUB_CACHE", None)
    env.pop("TRANSFORMERS_CACHE", None)
    result = subprocess.run(
        [sys.executable, "-c", script, json.dumps(kwargs)],
        env=env, capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout.strip().splitlines()[-1]


def test_hub_adapter_repo_loads(hub_adapter):
    assert _load_offline(hub_adapter, {}) == "LlamaForCausalLM True"


def test_hub_adapter_revision_not_sent_to_base(hub_adapter):
    # org/base has no v1: a revision forwarded to the base would fail offline.
    assert _load_offline(hub_adapter, {"revision": "v1"}) == "LlamaForCausalLM True"


def test_gguf_export_refuses_before_the_converter(tiny_dory_path, monkeypatch):
    from aligntune.core.export.gguf import GGUFExporter

    called = []
    exporter = GGUFExporter(output_dir=tiny_dory_path.parent / "out", converter="llama-cpp")
    for name in ("_download_llama_cpp_converter", "_export_via_llama_cpp", "_export_via_unsloth"):
        monkeypatch.setattr(exporter, name, lambda *a, _n=name, **k: called.append(_n))
    with pytest.raises(ValueError, match="GGUF export does not support model_type 'dory'"):
        exporter.export(tiny_dory_path)
    assert called == []


class _StubTokenizer:
    """The tiny checkpoints have no tokenizer files."""

    pad_token = "<pad>"
    pad_token_id = 0
    eos_token = "<eos>"
    eos_token_id = 1

    def __len__(self):
        return 128


def _stub_tokenizer(monkeypatch):
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **k: _StubTokenizer())
    )


def test_trl_register_trainer_loads_multimodal_inkling(tiny_multimodal_inkling_path, monkeypatch):
    from aligntune.backends.trl.sft import register_trainer as module

    _stub_tokenizer(monkeypatch)
    trainer = object.__new__(module.RegisterTrainer)
    trainer.config = types.SimpleNamespace(model_name=str(tiny_multimodal_inkling_path))
    trainer.load_model_and_tokenizer()
    assert type(trainer.model).__name__ == "Inkling2LoopForConditionalGeneration"


def test_utils_model_loader_loads_multimodal_inkling(tiny_multimodal_inkling_path, monkeypatch):
    from aligntune.utils.model_loader import ModelLoader

    _stub_tokenizer(monkeypatch)
    model, _ = ModelLoader()._load_with_transformers(
        str(tiny_multimodal_inkling_path), str(tiny_multimodal_inkling_path),
        device_map=None, torch_dtype=torch.float32, trust_remote_code=False, load_in_4bit=False,
    )
    assert type(model).__name__ == "Inkling2LoopForConditionalGeneration"


def test_hf_rollout_applies_loop_settings(tiny_dory_path):
    from aligntune.core.peft.loop_settings import loop_state
    from aligntune.core.rollout.hf_rollout import HFRolloutBackend

    backend = HFRolloutBackend(str(tiny_dory_path), device="cpu", dtype="float32", loop={"num_passes": 3})
    model = backend._load_model(str(tiny_dory_path))
    assert loop_state(model.config)["num_passes"] == 3


def test_hf_rollout_applies_loop_card(tiny_dory_path):
    from aligntune.core.peft.loop_settings import apply_loop_settings, loop_state, write_loop_card
    from aligntune.core.rollout.hf_rollout import HFRolloutBackend

    config = transformers.AutoConfig.from_pretrained(tiny_dory_path)
    write_loop_card(tiny_dory_path, apply_loop_settings(config, {"num_passes": 3}))
    backend = HFRolloutBackend(str(tiny_dory_path), device="cpu", dtype="float32")
    model = backend._load_model(str(tiny_dory_path))
    assert loop_state(model.config)["num_passes"] == 3


def test_value_model_on_multimodal_inkling(tiny_multimodal_inkling_path):
    from aligntune.core.rl.config import ModelConfig
    from aligntune.core.rl.models import ValueModel

    model = ValueModel(ModelConfig(name_or_path=str(tiny_multimodal_inkling_path))).load_model()
    assert model.value_head.in_features == TEXT["hidden_size"]


def _inkling_adapter(model, path, base_path):
    lora = peft.get_peft_model(model, peft.LoraConfig(r=2, target_modules=["q_proj.linear"]))
    lora.save_pretrained(path)
    cfg = json.loads((path / "adapter_config.json").read_text())
    cfg["base_model_name_or_path"] = str(base_path)
    (path / "adapter_config.json").write_text(json.dumps(cfg))
    return path


def test_text_class_adapter_on_multimodal_base_refused(tiny_multimodal_inkling_path, tmp_path):
    from aligntune.core.merge.peft_merger import PEFTMerger

    text_model = transformers.Inkling2LoopForCausalLM(transformers.Inkling2LoopTextConfig(**TEXT))
    adapter = _inkling_adapter(text_model, tmp_path / "text_adapter", tiny_multimodal_inkling_path)
    with pytest.raises(RuntimeError, match="Error\\(s\\) in loading adapter"):
        PEFTMerger().merge_lora(
            base_model=str(tiny_multimodal_inkling_path),
            adapter_path=str(adapter),
            output_path=str(tmp_path / "merged"),
            torch_dtype="float32",
        )


def test_multimodal_adapter_on_multimodal_base_still_merges(tiny_multimodal_inkling_path, tmp_path):
    from aligntune.core.merge.peft_merger import PEFTMerger

    base = transformers.AutoModelForImageTextToText.from_pretrained(tiny_multimodal_inkling_path)
    adapter = _inkling_adapter(base, tmp_path / "mm_adapter", tiny_multimodal_inkling_path)
    PEFTMerger().merge_lora(
        base_model=str(tiny_multimodal_inkling_path),
        adapter_path=str(adapter),
        output_path=str(tmp_path / "merged"),
        torch_dtype="float32",
    )
    assert (tmp_path / "merged" / "config.json").exists()


@pytest.mark.parametrize("module_path,cls_name", [
    ("aligntune.backends.unsloth.sft.register_trainer", "UnslothRegisterTrainer"),
    ("aligntune.backends.unsloth.sft.extraction_trainer", "UnslothExtractionTrainer"),
])
def test_unsloth_direct_sites_refuse_dory(tiny_dory_path, monkeypatch, module_path, cls_name):
    import importlib

    # The refusal runs before Unsloth is imported, so this passes on CPU too
    # (importing Unsloth without a GPU raises NotImplementedError).
    module = importlib.import_module(module_path)
    trainer = object.__new__(getattr(module, cls_name))
    trainer.config = types.SimpleNamespace(
        model_name=str(tiny_dory_path), max_seq_length=64, dtype=None, load_in_4bit=False,
    )
    with pytest.raises(ValueError, match="Dory's lm_head applies a per-vocab logit scale"):
        trainer.load_model_and_tokenizer()


def test_dory_refusal_runs_no_repository_code(tiny_dory_path, tiny_llama_path, monkeypatch):
    from aligntune.core.loop_refusals import refuse_dory_on_unsloth

    def no_config_class(*a, **k):
        raise AssertionError("AutoConfig.from_pretrained must not be called")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", no_config_class)
    with pytest.raises(ValueError, match="Dory's lm_head applies a per-vocab logit scale"):
        refuse_dory_on_unsloth(str(tiny_dory_path))
    refuse_dory_on_unsloth(str(tiny_llama_path))  # not Dory: no error


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ppo.py imports Unsloth at module level, which needs a GPU")
def test_unsloth_ppo_forward_patch_accepts_cache_kwarg():
    pytest.importorskip("unsloth")
    from aligntune.backends.unsloth.rl.ppo import ppo as module

    cls = next(
        c for c in vars(module).values()
        if isinstance(c, type) and "_patch_model_forward_for_compatibility" in vars(c)
    )
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2,
    ))
    seen = {}
    model.model.forward = lambda *a, **k: seen.update(k)
    cls._patch_model_forward_for_compatibility(object.__new__(cls), model)
    model.model.forward(input_ids=None, position_ids="kept", cache="c")
    assert seen.get("position_ids") == "kept"
