"""CPU test: the looped-model guards on Dory2 (tiny random weights, no downloads).

LoRA targets must reach the mixer projections and never the small zero-initialised loop modules, whose
``loop_conditioning`` linears are also called ``up_proj`` and ``down_proj``. 4-bit loading must skip those modules. Loop
settings, the loop card, the depth sampler and the Unsloth refusal are covered too.
"""
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from dory2_tiny import tiny_dory2, tiny_dory2_config

from aligntune.core.peft.lora import LoraAdapter
from aligntune.core.peft.loop_sampling import LoopDepthCallback, LoopDepthSampler, LoopDropout
from aligntune.core.peft.loop_settings import (
    DORY2_LAST_LOOP_MESSAGE,
    LOOP_CARD_NAME,
    apply_loop_card,
    apply_loop_settings,
    copy_loop_card,
    loop_state,
    read_loop_card,
    require_registered_loop_model,
    write_loop_card,
)
from aligntune.core.peft.loop_targets import (
    DORY2_LOOP_MODULE_PATTERNS,
    apply_loop_skip_modules,
    is_gate_name,
    is_loop_model,
    is_looped_config,
    loop_quantization_skip_modules,
)
from aligntune.core.sft.config import PeftConfigData

LOOP_MODULE_NAMES = ("loop_conditioning", "loop_seam", "loop_conditioner", "state_update")


def _linear_names(model):
    return [name for name, m in model.named_modules() if isinstance(m, torch.nn.Linear)]


def _apply(model, target_modules=None, **peft_kwargs):
    peft = PeftConfigData(enabled=True, rank=2, alpha=4, dropout=0.0, target_modules=target_modules, **peft_kwargs)
    config = SimpleNamespace(model=SimpleNamespace(peft=peft, train_embeddings=False), train=SimpleNamespace(extra_params={}))
    return LoraAdapter(config).apply_to_transformers(model)


def _adapted(peft_model):
    return {n.rsplit(".lora_", 1)[0].removeprefix("base_model.model.") for n, _ in peft_model.named_parameters() if ".lora_" in n}


def _touches_loop_modules(names):
    return [n for n in names if any(part in n for part in LOOP_MODULE_NAMES)]


# --- registration of the type -------------------------------------------------------------------------------------


def test_dory2_is_a_looped_model():
    config = tiny_dory2_config()
    assert is_loop_model("dory2") and is_looped_config(config)
    assert require_registered_loop_model(config) == "dory2"
    assert loop_state(config) == {"model_type": "dory2", "num_passes": 4, "kv_cache_mode": "per_loop"}


# --- LoRA targets --------------------------------------------------------------------------------------------------


def test_default_targets_are_the_gdp_and_attention_projections():
    model = tiny_dory2()
    adapted = _adapted(_apply(model))
    assert adapted
    assert {n.rsplit(".", 1)[-1] for n in adapted} == {"q_proj", "k_proj", "v_proj", "o_proj", "out_proj"}
    assert all(".mixer." in n for n in adapted)
    assert not _touches_loop_modules(adapted)
    ids = torch.randint(3, 64, (2, 6))
    model_out = _apply(tiny_dory2())(input_ids=ids, labels=ids)
    model_out.loss.backward()


@pytest.mark.parametrize("targets", [["up_proj", "down_proj"], ["up_proj"], ["down_proj"]])
def test_up_and_down_proj_reach_the_mlp_only(targets):
    adapted = _adapted(_apply(tiny_dory2(), target_modules=targets))
    assert adapted == {f"model.layers.3.mixer.{name}" for name in targets}


def test_all_linear_never_reaches_the_loop_modules():
    model = tiny_dory2()
    # every mixer linear: GDP z/v/k/q/b/a/out, attention q/k/v/o, MLP up/down (listed before PEFT wraps the model)
    mixer_linears = {n for n in _linear_names(model) if ".mixer." in n}
    adapted = _adapted(_apply(model, target_modules="all-linear"))
    assert adapted
    assert not _touches_loop_modules(adapted)
    assert "lm_head" not in adapted
    assert adapted == mixer_linears


def test_a_loop_module_is_adapted_only_when_named_by_its_full_path():
    adapted = _adapted(_apply(tiny_dory2(), target_modules=["loop_conditioning.down_proj"]))
    assert adapted and all(n.endswith("loop_conditioning.down_proj") for n in adapted)
    adapted = _adapted(_apply(tiny_dory2(), target_modules=["state_update.proj"]))
    assert adapted == {"model.state_update.proj"}


def test_loop_module_leaf_names_alone_match_nothing_and_say_why():
    with pytest.raises(ValueError, match="loop_conditioning"):
        _apply(tiny_dory2(), target_modules=["gamma_head", "beta_head"])


def test_loop_module_names_count_as_gates():
    for name in ("model.layers.3.loop_conditioning.up_proj", "model.loop_seam.entry_gamma", "model.state_update.proj",
                 "model.loop_conditioner.mlp.0"):
        assert is_gate_name(name), name
    assert not is_gate_name("model.layers.3.mixer.up_proj")


# --- 4-bit skip list -----------------------------------------------------------------------------------------------


def test_skip_list_keeps_loop_modules_and_lm_head_out_of_quantization():
    from transformers.quantizers.quantizers_utils import should_convert_module

    skip = loop_quantization_skip_modules("dory2")
    assert skip[0] == "lm_head" and len(skip) == 1 + len(DORY2_LOOP_MODULE_PATTERNS)
    model = tiny_dory2()
    for name in _linear_names(model):
        loop_or_head = name == "lm_head" or any(part in name for part in LOOP_MODULE_NAMES)
        assert should_convert_module(name, skip) is (not loop_or_head), name
    assert any(".mixer.up_proj" in n for n in _linear_names(model))


def test_skip_list_covers_the_real_checkpoints_loop_linears():
    from transformers.quantizers.quantizers_utils import should_convert_module

    fixture = json.loads((__import__("pathlib").Path(__file__).parent / "fixtures" / "dory2_4b_tensor_shapes.json").read_text())
    skip = loop_quantization_skip_modules("dory2")
    names = [n.removesuffix(".weight") for n, (_, shape) in fixture["tensors"].items() if n.endswith(".weight") and len(shape) == 2]
    loop_linears = [n for n in names if any(part in n for part in LOOP_MODULE_NAMES)]
    assert len(loop_linears) > 100
    assert not any(should_convert_module(n, skip) for n in loop_linears)
    assert all(should_convert_module(n, skip) for n in names if ".mixer." in n)


def test_apply_loop_skip_modules_merges_for_dory2():
    class Cfg:
        llm_int8_skip_modules = ["keep_me"]

    cfg = apply_loop_skip_modules(Cfg(), "dory2")
    assert cfg.llm_int8_skip_modules[0] == "keep_me"
    assert set(loop_quantization_skip_modules("dory2")) <= set(cfg.llm_int8_skip_modules)
    assert loop_quantization_skip_modules("dory") == []


# --- loop settings -------------------------------------------------------------------------------------------------


def test_last_loop_is_refused_with_a_clear_message():
    config = tiny_dory2_config()
    with pytest.raises(ValueError, match="last_loop.*vLLM and llama.cpp"):
        apply_loop_settings(config, {"kv_cache_mode": "last_loop"})
    assert DORY2_LAST_LOOP_MESSAGE.startswith("kv_cache_mode='last_loop' is not available for dory2")
    assert config.recurrent_kv_cache_mode == "per_loop"
    apply_loop_settings(config, {"kv_cache_mode": "per_loop", "num_passes": 2})
    assert config.n_recurrent_loops == 2


def test_adapter_dropout_is_refused_on_dory2():
    config = tiny_dory2_config()
    with pytest.raises(ValueError, match="not implemented for dory2"):
        apply_loop_settings(config, {"adapter_dropout": 0.1})
    apply_loop_settings(config, {"adapter_dropout": 0})
    with pytest.raises(ValueError, match="not implemented for dory2"):
        LoopDropout(_apply(tiny_dory2()), 0.1)


def test_loop_depth_callback_samples_the_depth_and_restores_it():
    model = tiny_dory2()
    model.config.n_recurrent_loops = 4
    callback = LoopDepthCallback(model, LoopDepthSampler([1, 2, 3, 4], [0.25] * 4, seed=0))
    callback.on_train_begin(None, None, None)
    ids = torch.randint(3, 64, (1, 6))
    seen, outputs = [], {}
    for step in range(12):
        callback.on_step_begin(None, SimpleNamespace(global_step=step), None)
        depth = model.config.n_recurrent_loops
        seen.append(depth)
        with torch.no_grad():
            outputs.setdefault(depth, model(ids).logits)
            assert torch.allclose(outputs[depth], model(ids, num_loops=depth).logits)  # the forward really ran that depth
        callback.on_step_end(None, None, None)
        assert model.config.n_recurrent_loops == 4
    assert set(seen) == {1, 2, 3, 4}
    assert not torch.allclose(outputs[1], outputs[4], atol=1e-4)
    callback.on_train_end(None, None, None)
    assert model.config.n_recurrent_loops == 4


# --- loop card -----------------------------------------------------------------------------------------------------


def test_loop_card_saves_reloads_and_applies(tmp_path):
    config = tiny_dory2_config(n_recurrent_loops=3)
    state = write_loop_card(tmp_path, config, sampling={"values": [1, 2], "probs": [0.5, 0.5], "seed": 0})
    assert state["model_type"] == "dory2" and (tmp_path / LOOP_CARD_NAME).is_file()
    card = read_loop_card(tmp_path)
    assert card["num_passes"] == 3 and card["kv_cache_mode"] == "per_loop" and card["sampling"]["values"] == [1, 2]
    fresh = tiny_dory2_config(n_recurrent_loops=1)
    assert apply_loop_card(tmp_path, fresh) is True
    assert fresh.n_recurrent_loops == 3
    other = tmp_path / "copy"
    assert copy_loop_card(tmp_path, other) and read_loop_card(other) == card


def test_merged_model_keeps_the_trained_depth_and_reloads(tmp_path):
    """A LoRA merge writes the loop depth into config.json and the card, and the merged model loads through Auto."""
    from transformers import AutoModelForCausalLM

    from aligntune.core.merge.peft_merger import _apply_adapter_loop_card, _save_merged_loop_card

    base = tiny_dory2()
    base.config.n_recurrent_loops = 4
    peft_model = _apply(base, target_modules=["q_proj", "out_proj"])
    peft_model.base_model.model.config.n_recurrent_loops = 2  # the depth the adapter was trained at
    adapter_dir = tmp_path / "adapter"
    peft_model.save_pretrained(adapter_dir)
    write_loop_card(adapter_dir, peft_model.base_model.model.config)

    fresh_base = tiny_dory2()
    fresh_base.config.n_recurrent_loops = 4
    _apply_adapter_loop_card(str(adapter_dir), fresh_base)
    assert fresh_base.config.n_recurrent_loops == 2

    merged = peft_model.merge_and_unload()
    out = tmp_path / "merged"
    merged.save_pretrained(out)
    _save_merged_loop_card(str(adapter_dir), out, merged)
    assert json.loads((out / "config.json").read_text())["n_recurrent_loops"] == 2
    assert read_loop_card(out)["num_passes"] == 2
    reloaded = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    ids = torch.randint(3, 64, (1, 6))
    with torch.no_grad():
        assert torch.allclose(merged.eval()(ids).logits, reloaded(ids).logits, atol=1e-5)


# --- Unsloth ---------------------------------------------------------------------------------------------------------


def _save_config(tmp_path, model_type="dory2"):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    return str(tmp_path)


def test_dory2_checkpoint_is_refused_on_unsloth(tmp_path):
    from aligntune.core.loop_refusals import (
        DORY2_UNSLOTH_MESSAGE,
        dory_checkpoint_type,
        is_dory_checkpoint,
        refuse_dory_on_unsloth,
    )

    path = _save_config(tmp_path)
    assert dory_checkpoint_type(path) == "dory2" and is_dory_checkpoint(path)
    with pytest.raises(ValueError, match="gated delta product.*backend='trl'") as err:
        refuse_dory_on_unsloth(path)
    assert str(err.value) == DORY2_UNSLOTH_MESSAGE


def test_dory_and_other_checkpoints_keep_their_unsloth_behaviour(tmp_path):
    from aligntune.core.loop_refusals import DORY_UNSLOTH_MESSAGE, dory_checkpoint_type, refuse_dory_on_unsloth

    dory = tmp_path / "dory"
    dory.mkdir()
    with pytest.raises(ValueError) as err:
        refuse_dory_on_unsloth(_save_config(dory, "dory"))
    assert str(err.value) == DORY_UNSLOTH_MESSAGE
    llama = tmp_path / "llama"
    llama.mkdir()
    assert dory_checkpoint_type(_save_config(llama, "llama")) is None
    refuse_dory_on_unsloth(str(llama))


def test_unsloth_model_loader_path_refuses_a_dory2_config():
    from aligntune.core.loop_refusals import DORY2_UNSLOTH_MESSAGE
    from aligntune.core.model_loader import _unsloth_loop_model_type

    with pytest.raises(ValueError) as err:
        _unsloth_loop_model_type(tiny_dory2_config())
    assert str(err.value) == DORY2_UNSLOTH_MESSAGE


def test_auto_backend_explains_why_unsloth_cannot_run_dory2(tmp_path, monkeypatch):
    from aligntune.core import backend_factory

    monkeypatch.setattr(backend_factory, "_unsloth_could_run", lambda: True)
    config = SimpleNamespace(model=SimpleNamespace(name_or_path=_save_config(tmp_path), model_init_kwargs=None))
    reason = backend_factory._unsloth_incompatibility(None, config, str(tmp_path), False)
    assert "Dory2" in reason and "gated delta product" in reason


def test_gguf_export_lists_dory2_as_unsupported(tmp_path):
    from aligntune.core.export.gguf import _refuse_unsupported_model_type

    with pytest.raises(ValueError, match="dory2"):
        _refuse_unsupported_model_type(_save_config(tmp_path))


def test_eval_loop_depths_sets_and_restores_the_dory2_depth():
    from aligntune.eval.loop_depths import evaluate_at_depths, get_loop_passes, loop_config

    model = tiny_dory2()
    model.config.n_recurrent_loops = 3
    assert loop_config(model) == (model.config, "n_recurrent_loops")
    ids = torch.randint(3, 64, (1, 6))
    rows = evaluate_at_depths(
        model, [1, 2, 4], lambda m: {"mean_logit": float(m(ids).logits.mean()), "depth": float(m.config.n_recurrent_loops)}
    )
    assert [r["depth"] for r in rows] == [1.0, 2.0, 4.0]
    assert len({round(r["mean_logit"], 6) for r in rows}) == 3
    assert get_loop_passes(model) == 3


def test_an_unreadable_checkpoint_config_is_not_a_dory_checkpoint(tmp_path):
    from aligntune.core.loop_refusals import dory_checkpoint_type, is_dory_checkpoint

    (tmp_path / "config.json").write_text("{not json")
    assert dory_checkpoint_type(str(tmp_path)) is None
    assert is_dory_checkpoint(str(tmp_path)) is False
