"""Merging a trained LoRA model: in place for a full-precision model, via a CPU reload for a quantized one.

A tiny random Llama (no download) on the CPU. The GPU case is the same code path
as the in-place CPU case here: the model is merged on whatever device holds it.
"""

import json
import shutil
from pathlib import Path
from unittest import mock

import pytest
import torch

peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from aligntune.core.merge import peft_merger
from aligntune.core.merge.peft_merger import PEFTMerger


def tiny_lora(tmp_path):
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64,
    )
    base_dir = tmp_path / "base"
    transformers.LlamaForCausalLM(config).save_pretrained(base_dir)
    base = transformers.AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.float32)
    model = peft.get_peft_model(base, peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
    with torch.no_grad():  # lora_B starts at zero; make the merge change the weights
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.5)
    return model, base_dir


def weights(path):
    from safetensors.torch import load_file

    out = {}
    for f in sorted(Path(path).glob("*.safetensors")):
        out.update(load_file(str(f)))
    return out


def spy_loads(monkeypatch):
    """Record every base model the merger loads from storage."""
    calls = []
    original = peft_merger.load_causal_lm

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(peft_merger, "load_causal_lm", spy)
    return calls


def _saved(model, tmp_path):
    path = tmp_path / "adapter_ref"
    model.save_pretrained(path)
    return str(path)


def test_loaded_model_is_merged_in_place_and_matches_a_reload_merge(tmp_path, monkeypatch):
    model, base_dir = tiny_lora(tmp_path)
    adapter_dir = tmp_path / "adapter"
    model.save_pretrained(adapter_dir)

    calls = spy_loads(monkeypatch)
    in_place = PEFTMerger().merge_lora(base_model=model, output_path=str(tmp_path / "in_place"))
    assert calls == []  # nothing is read from storage again

    reloaded = PEFTMerger().merge_lora(
        base_model=str(base_dir), adapter_path=str(adapter_dir), output_path=str(tmp_path / "reload"),
        torch_dtype="float32",
    )
    a, b = weights(in_place), weights(reloaded)
    assert a.keys() == b.keys()
    base_q = weights(base_dir)["model.layers.0.self_attn.q_proj.weight"]
    assert not torch.equal(a["model.layers.0.self_attn.q_proj.weight"], base_q)  # the adapter was merged
    for key in a:
        torch.testing.assert_close(a[key], b[key])


def test_quantized_model_is_merged_into_a_base_reloaded_on_the_cpu(tmp_path, monkeypatch):
    model, base_dir = tiny_lora(tmp_path)
    expected = weights(PEFTMerger().merge_lora(
        base_model=str(base_dir), adapter_path=_saved(model, tmp_path), output_path=str(tmp_path / "ref"),
        torch_dtype="float32",
    ))
    model.get_base_model().is_loaded_in_4bit = True  # stands in for bitsandbytes; read through the PeftModel

    calls = spy_loads(monkeypatch)
    out = PEFTMerger().merge_lora(base_model=model, output_path=str(tmp_path / "q"), torch_dtype="float32")

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert str(args[0]) == str(base_dir)
    assert "device_map" not in kwargs  # loaded on the CPU
    assert any("lora_A" in n for n, _ in model.named_parameters())  # the training model is left as it was
    got = weights(out)
    for key in expected:
        torch.testing.assert_close(got[key], expected[key])


def test_quantized_reload_can_be_switched_off(tmp_path, monkeypatch):
    model, _ = tiny_lora(tmp_path)
    model.get_base_model().is_loaded_in_4bit = True
    calls = spy_loads(monkeypatch)
    PEFTMerger().merge_lora(base_model=model, output_path=str(tmp_path / "out"), reload_quantized_base=False)
    assert calls == []


def quantize_config(model_dir):
    """Give a saved base the config of a pre-quantized repo (e.g. an Unsloth ``*-bnb-4bit`` one)."""
    path = Path(model_dir) / "config.json"
    config = json.loads(path.read_text())
    config["quantization_config"] = {
        "quant_method": "bitsandbytes", "load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": "float16",
    }
    path.write_text(json.dumps(config))


def test_pre_quantized_base_is_not_reloaded_and_the_model_is_merged_in_place(tmp_path, monkeypatch):
    # The training model's 4-bit flag is faked (no GPU or bitsandbytes needed); its base's config
    # carries a bitsandbytes quantization_config, as a *-bnb-4bit repo does.
    model, base_dir = tiny_lora(tmp_path)
    model.get_base_model().is_loaded_in_4bit = True
    quantize_config(base_dir)

    calls = spy_loads(monkeypatch)
    out = PEFTMerger().merge_lora(base_model=model, output_path=str(tmp_path / "out"), torch_dtype="float32")

    assert calls == []  # the quantized base is not loaded again
    q = weights(out)["model.layers.0.self_attn.q_proj.weight"]
    assert not torch.equal(q, weights(base_dir)["model.layers.0.self_attn.q_proj.weight"])  # merged in place


def test_pre_quantized_base_can_be_replaced_by_an_unquantized_one(tmp_path, monkeypatch):
    model, base_dir = tiny_lora(tmp_path)
    model.get_base_model().is_loaded_in_4bit = True
    full_dir = tmp_path / "full"
    shutil.copytree(base_dir, full_dir)
    quantize_config(base_dir)

    calls = spy_loads(monkeypatch)
    PEFTMerger().merge_lora(base_model=model, output_path=str(tmp_path / "out"), torch_dtype="float32",
                            reload_quantized_base=str(full_dir))
    assert [str(args[0]) for args, _ in calls] == [str(full_dir)]


def test_quantized_merge_does_not_record_the_deleted_temporary_adapter(tmp_path):
    model, _ = tiny_lora(tmp_path)
    model.get_base_model().is_loaded_in_4bit = True
    out = PEFTMerger().merge_lora(base_model=model, output_path=str(tmp_path / "q"), torch_dtype="float32")
    record = json.loads((Path(out) / "lexsi_provenance.json").read_text())
    refs = [i.get("ref") for i in record.get("inputs", [])] + [record.get("base_model")]
    assert not [r for r in refs if r and Path(r).is_absolute() and not Path(r).exists()]


def test_save_options_reach_save_pretrained(tmp_path):
    model, _ = tiny_lora(tmp_path)
    out = Path(PEFTMerger().merge_lora(base_model=model, output_path=str(tmp_path / "out"), max_shard_size=20_000))
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert len(set(index["weight_map"].values())) > 1  # sharded at the given size
    assert not list(out.glob("*.bin"))


def _sft_trainer(base_dir, tmp_path, **kwargs):
    from aligntune.core.backend_factory import create_sft_trainer

    return create_sft_trainer(
        model_name=str(base_dir), dataset_name="unused", backend="trl", output_dir=str(tmp_path / "run"),
        precision="fp32", device_map="cpu", **kwargs,
    )


@pytest.mark.parametrize("merge_base", [True, False], ids=["merge_base_model", "unset"])
def test_export_merge_of_a_pre_quantized_run_takes_merge_base_model(tmp_path, monkeypatch, merge_base):
    # The path behind push_merged_to_hub / push_quantized_to_hub / push_gguf_to_hub, with the same
    # simulated 4-bit model and *-bnb-4bit base config as above.
    model, base_dir = tiny_lora(tmp_path)
    model.get_base_model().is_loaded_in_4bit = True
    full_dir = tmp_path / "full"
    shutil.copytree(base_dir, full_dir)
    quantize_config(base_dir)

    trainer = _sft_trainer(base_dir, tmp_path, **({"merge_base_model": str(full_dir)} if merge_base else {}))
    trainer.model, trainer.tokenizer = model, None
    calls = spy_loads(monkeypatch)
    trainer._merged_checkpoint()

    # Set: that base is reloaded on the CPU. Unset: the quantized base is not reloaded.
    assert [str(args[0]) for args, _ in calls] == ([str(full_dir)] if merge_base else [])


def test_merge_base_model_is_read_from_config_files_and_factories(tmp_path):
    from aligntune.core.backend_factory import BackendFactory, create_rl_trainer, create_sft_trainer
    from aligntune.core.distill.config import DistillTrainingConfig
    from aligntune.core.sft.config_loader import SFTConfigLoader
    from aligntune.utils.config_utils import parse_config_to_unified

    yaml_like = {"model": {"name_or_path": "org/model"}, "datasets": [{"name": "unused"}],
                 "train": {"max_steps": 1, "merge_base_model": "org/full-model"},
                 "logging": {"output_dir": str(tmp_path / "run")}}
    for kind in ("sft", "rl"):
        assert parse_config_to_unified(yaml_like, training_type=kind)["merge_base_model"] == "org/full-model"
    assert SFTConfigLoader.load_from_dict(
        {**yaml_like, "dataset": {"name": "unused"}}).train.merge_base_model == "org/full-model"

    # The factories return their assembled config instead of building a trainer.
    with mock.patch.object(BackendFactory, "create_trainer", new=lambda config, backend_config: config):
        sft = create_sft_trainer(model_name="org/model", dataset_name="unused", backend="trl",
                                 output_dir=str(tmp_path / "sft"), merge_base_model="org/full-model")
        rl = create_rl_trainer(model_name="org/model", dataset_name="unused", algorithm="dpo", backend="trl",
                               output_dir=str(tmp_path / "rl"), merge_base_model="org/full-model")
        from_file = create_sft_trainer(config=yaml_like, backend="trl")
    assert sft.train.merge_base_model == "org/full-model"
    assert rl.train.merge_base_model == "org/full-model"
    assert from_file.train.merge_base_model == "org/full-model"
    assert DistillTrainingConfig().merge_base_model is None
