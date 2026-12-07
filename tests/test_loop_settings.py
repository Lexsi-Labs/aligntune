"""Tests for the loop settings helpers (core/peft/loop_settings.py)."""
import json
from pathlib import Path

import pytest
import torch

from aligntune.core.peft.loop_settings import (
    LOOP_CARD_NAME,
    apply_loop_card,
    apply_loop_settings,
    check_kv_mode_for_rl,
    copy_loop_card,
    loop_mismatch,
    loop_state,
    read_loop_card,
    warn_on_loop_mismatch,
    write_loop_card,
)

transformers = pytest.importorskip("transformers")


INKLING_TEXT = dict(
    vocab_size=128,
    unpadded_vocab_size=128,
    hidden_size=64,
    num_hidden_layers=6,
    n_layers_per_attn_res_block=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    swa_num_attention_heads=4,
    swa_num_key_value_heads=2,
    swa_head_dim=16,
    sliding_window_size=8,
    d_rel=4,
    rel_extent=32,
    conv_kernel_size=4,
    moe_intermediate_size=32,
    n_routed_experts=4,
    num_experts_per_tok=2,
    pad_token_id=0,
    eos_token_id=1,
    layer_types=["hybrid_sliding", "hybrid"] * 3,
    loop_layer_index_start=2,
    loop_layer_index_end=4,
    loop_num_passes=3,
    loop_gate_rank=8,
)

DORY = dict(
    vocab_size=128,
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=6,
    n_input_layers=2,
    n_recurrent_layers=2,
    n_output_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    sliding_window=64,
    max_position_embeddings=128,
    pad_token_id=0,
    eos_token_id=1,
    layer_types=[
        "sliding_attention",
        "mlp",
        "full_attention",
        "mlp",
        "full_attention",
        "mlp",
    ],
    n_recurrent_loops=2,
    recurrent_kv_cache_mode="per_loop",
)


def _seed_weights(model):
    """Give every >=2-dim parameter a small random value, so outputs are not
    degenerate."""
    torch.manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() >= 2:
                p.normal_(0, 0.02)


@pytest.fixture(scope="module")
def inkling_model():
    Inkling2LoopTextConfig = getattr(
        transformers, "Inkling2LoopTextConfig", None
    )
    Inkling2LoopForCausalLM = getattr(
        transformers, "Inkling2LoopForCausalLM", None
    )
    if Inkling2LoopTextConfig is None or Inkling2LoopForCausalLM is None:
        pytest.skip("Inkling classes not available in this transformers")
    model = Inkling2LoopForCausalLM(Inkling2LoopTextConfig(**INKLING_TEXT))
    _seed_weights(model)
    return model


@pytest.fixture(scope="module")
def dory_model():
    DoryConfig = getattr(transformers, "DoryConfig", None)
    DoryForCausalLM = getattr(transformers, "DoryForCausalLM", None)
    if DoryConfig is None or DoryForCausalLM is None:
        pytest.skip("Dory classes not available in this transformers")
    model = DoryForCausalLM(DoryConfig(**DORY))
    _seed_weights(model)
    return model


def _input_ids(model):
    vocab = model.config.vocab_size
    return torch.randint(0, vocab, (1, 8))


def _llama_config():
    """A valid tiny non-looped config (hidden_size must divide num heads)."""
    LlamaConfig = getattr(transformers, "LlamaConfig", None)
    if LlamaConfig is None:
        pytest.skip("LlamaConfig not available")
    return LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )


# --- loop_state -------------------------------------------------------------


def test_loop_state_inkling(inkling_model):
    state = loop_state(inkling_model.config)
    assert state["model_type"] == "inkling2_loop_text"
    assert state["num_passes"] == 3
    assert state["kv_cache_mode"] is None


def test_loop_state_dory(dory_model):
    state = loop_state(dory_model.config)
    assert state["model_type"] == "dory"
    assert state["num_passes"] == 2
    assert state["kv_cache_mode"] == "per_loop"


def test_loop_state_rejects_non_looped():
    config = _llama_config()
    with pytest.raises(ValueError):
        loop_state(config)


# --- apply_loop_settings: the passes actually change the forward ------------


def test_apply_loop_settings_inkling_changes_forward(inkling_model):
    input_ids = _input_ids(inkling_model)
    with torch.no_grad():
        before = inkling_model(input_ids).logits
    apply_loop_settings(inkling_model.config, {"num_passes": 1})
    with torch.no_grad():
        one = inkling_model(input_ids).logits
    apply_loop_settings(inkling_model.config, {"num_passes": 3})
    with torch.no_grad():
        three = inkling_model(input_ids).logits
    assert (one - before).abs().max() > 1e-6
    assert (three - one).abs().max() > 1e-6
    assert loop_state(inkling_model.config)["num_passes"] == 3


def test_apply_loop_settings_dory_changes_forward(dory_model):
    input_ids = _input_ids(dory_model)
    with torch.no_grad():
        before = dory_model(input_ids).logits
    apply_loop_settings(dory_model.config, {"num_passes": 1})
    with torch.no_grad():
        one = dory_model(input_ids).logits
    apply_loop_settings(dory_model.config, {"num_passes": 2})
    with torch.no_grad():
        two = dory_model(input_ids).logits
    assert (one - before).abs().max() > 1e-6
    assert (two - one).abs().max() > 1e-6
    assert loop_state(dory_model.config)["num_passes"] == 2


def test_apply_loop_settings_dory_kv_mode(dory_model):
    apply_loop_settings(dory_model.config, {"kv_cache_mode": "last_loop"})
    assert loop_state(dory_model.config)["kv_cache_mode"] == "last_loop"
    apply_loop_settings(dory_model.config, {"kv_cache_mode": "per_loop"})
    assert loop_state(dory_model.config)["kv_cache_mode"] == "per_loop"


def test_apply_loop_settings_empty_and_none(inkling_model):
    before = loop_state(inkling_model.config)
    assert apply_loop_settings(inkling_model.config, {}) is inkling_model.config
    assert apply_loop_settings(inkling_model.config, None) is inkling_model.config
    assert loop_state(inkling_model.config) == before


def test_apply_loop_settings_accepts_sampling_and_refuses_adapter_dropout(inkling_model):
    before = loop_state(inkling_model.config)
    apply_loop_settings(inkling_model.config, {"sampling": {"values": [1, 2], "probs": [0.5, 0.5]}})
    assert loop_state(inkling_model.config) == before
    with pytest.raises(ValueError, match="Dory only"):
        apply_loop_settings(inkling_model.config, {"adapter_dropout": 0.1})
    apply_loop_settings(inkling_model.config, {"adapter_dropout": 0})  # 0 means off


def test_apply_loop_settings_unknown_key(inkling_model):
    with pytest.raises(ValueError, match="bogus"):
        apply_loop_settings(inkling_model.config, {"bogus": 1})


def test_apply_loop_settings_bad_num_passes(inkling_model):
    with pytest.raises(ValueError, match="num_passes"):
        apply_loop_settings(inkling_model.config, {"num_passes": 0})


def test_apply_loop_settings_bad_kv_mode(dory_model):
    with pytest.raises(ValueError, match="per_loop.*last_loop|last_loop.*per_loop"):
        apply_loop_settings(dory_model.config, {"kv_cache_mode": "sometimes"})


def test_apply_loop_settings_kv_mode_on_inkling(inkling_model):
    with pytest.raises(ValueError, match="Dory"):
        apply_loop_settings(inkling_model.config, {"kv_cache_mode": "per_loop"})


def test_apply_loop_settings_non_looped():
    config = _llama_config()
    with pytest.raises(ValueError, match="not a looped model"):
        apply_loop_settings(config, {"num_passes": 2})


# --- loop card round trip ---------------------------------------------------


def test_loop_card_round_trip(tmp_path, dory_model):
    assert write_loop_card(tmp_path, dory_model.config) == {
        "model_type": "dory",
        "num_passes": 2,
        "kv_cache_mode": "per_loop",
        "sampling": None,
    }
    assert (tmp_path / LOOP_CARD_NAME).is_file()
    assert read_loop_card(tmp_path) == {**loop_state(dory_model.config), "sampling": None}


def test_write_loop_card_noop_for_non_looped(tmp_path):
    config = _llama_config()
    assert write_loop_card(tmp_path, config) is None
    assert read_loop_card(tmp_path) is None


def test_read_loop_card_missing(tmp_path):
    assert read_loop_card(tmp_path) is None


# --- mismatch ---------------------------------------------------------------


def test_loop_mismatch_present(tmp_path, dory_model):
    write_loop_card(tmp_path, dory_model.config)
    apply_loop_settings(dory_model.config, {"num_passes": 1})
    message = loop_mismatch(tmp_path, dory_model.config)
    assert message is not None
    assert "num_passes" in message
    apply_loop_settings(dory_model.config, {"num_passes": 2})


def test_loop_mismatch_absent_when_equal(tmp_path, dory_model):
    write_loop_card(tmp_path, dory_model.config)
    assert loop_mismatch(tmp_path, dory_model.config) is None


def test_loop_mismatch_absent_without_card(tmp_path, dory_model):
    assert loop_mismatch(tmp_path, dory_model.config) is None


def test_loop_mismatch_absent_for_non_looped(tmp_path):
    config = _llama_config()
    assert loop_mismatch(tmp_path, config) is None


def test_warn_on_loop_mismatch_logs(tmp_path, dory_model, caplog):
    write_loop_card(tmp_path, dory_model.config)
    apply_loop_settings(dory_model.config, {"num_passes": 1})
    with caplog.at_level("WARNING"):
        warn_on_loop_mismatch(tmp_path, dory_model.config)
    assert any("num_passes" in r.message for r in caplog.records)
    apply_loop_settings(dory_model.config, {"num_passes": 2})


def test_warn_on_loop_mismatch_silent_when_equal(tmp_path, dory_model, caplog):
    write_loop_card(tmp_path, dory_model.config)
    with caplog.at_level("WARNING"):
        warn_on_loop_mismatch(tmp_path, dory_model.config)
    assert not any("num_passes" in r.message for r in caplog.records)


def test_warn_on_loop_mismatch_names_both_pass_counts(tmp_path, dory_model, caplog):
    apply_loop_settings(dory_model.config, {"num_passes": 3})
    write_loop_card(tmp_path, dory_model.config)
    apply_loop_settings(dory_model.config, {"num_passes": 2})
    with caplog.at_level("WARNING"):
        warn_on_loop_mismatch(tmp_path, dory_model.config)
    messages = [r.message for r in caplog.records]
    assert any("3" in m and "2" in m for m in messages)


def test_warn_on_loop_mismatch_silent_without_card(tmp_path, dory_model, caplog):
    with caplog.at_level("WARNING"):
        warn_on_loop_mismatch(tmp_path, dory_model.config)
    assert not caplog.records


# --- RL guard ---------------------------------------------------------------


def test_check_kv_mode_for_rl_allows_per_loop(dory_model):
    check_kv_mode_for_rl(dory_model.config)


def test_check_kv_mode_for_rl_rejects_last_loop(dory_model):
    apply_loop_settings(dory_model.config, {"kv_cache_mode": "last_loop"})
    with pytest.raises(ValueError, match="log-probs"):
        check_kv_mode_for_rl(dory_model.config)
    apply_loop_settings(dory_model.config, {"kv_cache_mode": "per_loop"})


def test_check_kv_mode_for_rl_allows_non_looped_and_inkling(inkling_model):
    check_kv_mode_for_rl(inkling_model.config)


# --- apply_loop_card / copy_loop_card ---------------------------------------


def _write_raw_card(folder, card):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / LOOP_CARD_NAME).write_text(json.dumps(card))
    return folder


def test_apply_loop_card_applies_card(tmp_path, dory_model):
    _write_raw_card(tmp_path, {"model_type": "dory", "num_passes": 4, "kv_cache_mode": "per_loop"})
    apply_loop_settings(dory_model.config, {"num_passes": 2})
    assert apply_loop_card(tmp_path, dory_model.config) is True
    assert loop_state(dory_model.config)["num_passes"] == 4
    apply_loop_settings(dory_model.config, {"num_passes": 2})


def test_apply_loop_card_skips_missing_kv_mode(tmp_path, inkling_model):
    _write_raw_card(tmp_path, {"model_type": "inkling2_loop_text", "num_passes": 1})
    assert apply_loop_card(tmp_path, inkling_model.config) is True
    state = loop_state(inkling_model.config)
    assert state["num_passes"] == 1
    assert state["kv_cache_mode"] is None
    apply_loop_settings(inkling_model.config, {"num_passes": 3})


def test_apply_loop_card_noop_for_non_looped(tmp_path, dory_model):
    write_loop_card(tmp_path, dory_model.config)
    config = _llama_config()
    assert apply_loop_card(tmp_path, config) is False


def test_apply_loop_card_noop_without_card(tmp_path, dory_model):
    assert apply_loop_card(tmp_path, dory_model.config) is False


def test_copy_loop_card(tmp_path, dory_model):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    write_loop_card(src, dory_model.config)
    assert copy_loop_card(src, dst) is True
    assert read_loop_card(dst) == {**loop_state(dory_model.config), "sampling": None}
    assert copy_loop_card(tmp_path / "empty", dst) is False


# --- trainer-base save path writes the card ---------------------------------


def test_sft_save_path_writes_loop_card(tmp_path, dory_model):
    from aligntune.core.sft.trainer_base import SFTTrainerBase

    class _Stub:
        def __init__(self, model):
            self.model = model

    SFTTrainerBase.write_loop_card(_Stub(dory_model), tmp_path)
    assert read_loop_card(tmp_path) == {**loop_state(dory_model.config), "sampling": None}


def test_sft_save_path_unwraps_peft(tmp_path, dory_model):
    from aligntune.core.sft.trainer_base import SFTTrainerBase

    class _PeftStub:
        def __init__(self, base):
            self._base = base

        def get_base_model(self):
            return self._base

    SFTTrainerBase.write_loop_card(_PeftStub(dory_model), tmp_path)
    assert read_loop_card(tmp_path)["num_passes"] == 2


def test_rl_save_path_writes_loop_card(tmp_path, dory_model):
    from aligntune.core.rl.trainer_base import _write_loop_card

    _write_loop_card(dory_model, tmp_path)
    assert read_loop_card(tmp_path) == {**loop_state(dory_model.config), "sampling": None}


# --- merging keeps the trained loop depth -----------------------------------


def _tiny_tokenizer(vocab_size=128):
    """A small offline tokenizer whose ids fit the tiny models' vocabulary."""
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<eos>": 1}
    for i in range(2, vocab_size):
        vocab[f"tok{i}"] = i
    obj = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="tok2"))
    obj.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=obj, pad_token="<pad>", eos_token="<eos>"
    )


def test_merge_adapter_keeps_trained_loop_depth(tmp_path):
    peft = pytest.importorskip("peft")
    DoryConfig = getattr(transformers, "DoryConfig", None)
    DoryForCausalLM = getattr(transformers, "DoryForCausalLM", None)
    if DoryConfig is None or DoryForCausalLM is None:
        pytest.skip("Dory classes not available in this transformers")

    # Base saved at depth 2 (the DORY default).
    base = DoryForCausalLM(DoryConfig(**DORY))
    _seed_weights(base)
    base_dir = tmp_path / "base"
    base.save_pretrained(base_dir)

    # Adapter trained at depth 4; its card records that depth.
    adapter_model = peft.get_peft_model(
        DoryForCausalLM(DoryConfig(**DORY)),
        peft.LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", lora_dropout=0.0),
    )
    adapter_dir = tmp_path / "adapter"
    adapter_model.save_pretrained(adapter_dir)
    adapter_config_path = adapter_dir / "adapter_config.json"
    adapter_config = json.loads(adapter_config_path.read_text())
    adapter_config["base_model_name_or_path"] = str(base_dir)
    adapter_config_path.write_text(json.dumps(adapter_config))
    card = {"model_type": "dory", "num_passes": 4, "kv_cache_mode": "per_loop"}
    _write_raw_card(adapter_dir, card)
    _tiny_tokenizer().save_pretrained(adapter_dir)

    from aligntune.core.export.merge_adapter import MergeAdapterExporter

    out = tmp_path / "merged"
    MergeAdapterExporter(output_dir=tmp_path).export(adapter_dir, out)

    saved = json.loads((Path(out) / "config.json").read_text())
    assert saved["n_recurrent_loops"] == 4
    assert read_loop_card(out) == card


# --- RL guard: models, PEFT wrapping and the trainer hook --------------------


def _fresh_dory(kv_mode):
    """A tiny Dory model built with the given kv-cache mode (not shared)."""
    DoryConfig = getattr(transformers, "DoryConfig", None)
    DoryForCausalLM = getattr(transformers, "DoryForCausalLM", None)
    if DoryConfig is None or DoryForCausalLM is None:
        pytest.skip("Dory classes not available in this transformers")

    model = DoryForCausalLM(DoryConfig(**{**DORY, "recurrent_kv_cache_mode": kv_mode}))
    _seed_weights(model)
    return model


def test_check_kv_mode_for_rl_rejects_last_loop_model(dory_model):
    apply_loop_settings(dory_model.config, {"kv_cache_mode": "last_loop"})
    with pytest.raises(ValueError, match="per_loop"):
        check_kv_mode_for_rl(dory_model)
    apply_loop_settings(dory_model.config, {"kv_cache_mode": "per_loop"})


def test_check_kv_mode_for_rl_rejects_last_loop_peft_model():
    peft = pytest.importorskip("peft")
    model = _fresh_dory("last_loop")
    wrapped = peft.get_peft_model(
        model, peft.LoraConfig(r=4, target_modules=["q_proj"])
    )
    with pytest.raises(ValueError, match="per_loop"):
        check_kv_mode_for_rl(wrapped)


def test_check_kv_mode_for_rl_rejects_last_loop_bare_config():
    DoryConfig = getattr(transformers, "DoryConfig", None)
    if DoryConfig is None:
        pytest.skip("Dory classes not available in this transformers")
    with pytest.raises(ValueError, match="per_loop"):
        check_kv_mode_for_rl(DoryConfig(**{**DORY, "recurrent_kv_cache_mode": "last_loop"}))


def test_check_kv_mode_for_rl_allows_per_loop_model(dory_model):
    check_kv_mode_for_rl(dory_model)


def test_check_kv_mode_for_rl_allows_inkling_config(inkling_model):
    check_kv_mode_for_rl(inkling_model.config)


def test_check_kv_mode_for_rl_allows_llama_config():
    check_kv_mode_for_rl(_llama_config())


def _tiny_rl_trainer_class(model):
    """A minimal RLTrainerBase subclass whose setup_model loads ``model``.

    ``__init__`` skips the heavy base initialiser; only ``self.model`` is
    needed for the setup_model hook under test.
    """
    from aligntune.core.rl.trainer_base import RLTrainerBase

    class TinyRLTrainer(RLTrainerBase):
        def __init__(self):
            self.model = None

        def setup_model(self):
            self.model = model
            return "ok"

        def setup_data(self):
            pass

        def train(self):
            pass

        def train_step(self, batch):
            return {}

        def evaluate(self, *args, **kwargs):
            return {}

    return TinyRLTrainer


def test_rl_trainer_base_hook_refuses_last_loop(dory_model):
    trainer_cls = _tiny_rl_trainer_class(dory_model)
    apply_loop_settings(dory_model.config, {"kv_cache_mode": "last_loop"})
    trainer = trainer_cls()
    with pytest.raises(ValueError, match="per_loop"):
        trainer.setup_model()
    apply_loop_settings(dory_model.config, {"kv_cache_mode": "per_loop"})


def test_rl_trainer_base_hook_allows_per_loop_and_returns(dory_model):
    trainer = _tiny_rl_trainer_class(dory_model)()
    assert trainer.setup_model() == "ok"


def test_rl_trainer_base_hook_sub_subclass_still_checked(dory_model):
    base = _tiny_rl_trainer_class(dory_model)

    class Middle(base):
        pass

    class Leaf(Middle):
        def setup_model(self):
            return super().setup_model()

    apply_loop_settings(dory_model.config, {"kv_cache_mode": "last_loop"})
    trainer = Leaf()
    with pytest.raises(ValueError, match="per_loop"):
        trainer.setup_model()
    apply_loop_settings(dory_model.config, {"kv_cache_mode": "per_loop"})


def test_logprob_gap_reexports_check_kv_mode_for_rl():
    from aligntune.core.peft import loop_settings
    from aligntune.core.rl import logprob_gap

    assert logprob_gap.check_kv_mode_for_rl is loop_settings.check_kv_mode_for_rl


# --- SystemPromptInjector keeps a row's own kwargs --------------------------


def test_system_prompt_injector_keeps_reasoning_effort():
    datasets = pytest.importorskip("datasets")
    processors = pytest.importorskip("aligntune.data.processors")
    TaskType = pytest.importorskip("aligntune.data.schemas").TaskType

    injector = processors.SystemPromptInjector(
        system_prompt=None, task_type=TaskType.SFT
    )
    row = {
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }
    dataset = datasets.Dataset.from_list([row])
    out = injector.process(dataset)
    kwargs = out[0]["chat_template_kwargs"]
    assert kwargs["reasoning_effort"] == "low"
    assert "enable_thinking" in kwargs


# --- the RL trainers' final folder gets the loop card -------------------------


def test_grpo_final_save_writes_loop_card(tmp_path, dory_model, monkeypatch):
    """GRPO's final folder had no aligntune_loop.json.

    Runs TRLGRPOTrainer.train's save path with the TRL trainer stubbed: the
    final save goes through the HF trainer's save_model(), which knows no card.
    """
    from types import SimpleNamespace

    from aligntune.backends.trl.rl.grpo.grpo import TRLGRPOTrainer
    from aligntune.core.trainer_base import UnifiedTrainerBase

    monkeypatch.setattr(UnifiedTrainerBase, "write_provenance", lambda self, output_dir, **kwargs: None)
    saved = []
    hf_trainer = SimpleNamespace(
        train=lambda resume_from_checkpoint=None: SimpleNamespace(metrics={}, training_loss=0.5),
        save_model=saved.append,
        add_callback=lambda callback: None,
    )
    trainer = object.__new__(TRLGRPOTrainer)
    for step in ("setup_model", "setup_data", "setup_rewards", "setup_trainer"):
        setattr(trainer, step, lambda: None)
    trainer.config = SimpleNamespace(logging=SimpleNamespace(output_dir=str(tmp_path)), train=SimpleNamespace())
    trainer.backend = None
    trainer.trainer = hf_trainer
    trainer.model = dory_model
    trainer.tokenizer = SimpleNamespace(save_pretrained=lambda path: None)
    trainer.train_dataset = []
    trainer.reward_functions = []
    trainer.get_hf_callbacks = lambda: []

    trainer.train()
    assert saved == [str(tmp_path)]
    assert read_loop_card(tmp_path) == {**loop_state(dory_model.config), "sampling": None}


def _rl_trainer(cls, model, monkeypatch, rank_zero=True):
    from types import SimpleNamespace

    from aligntune.core.trainer_base import UnifiedTrainerBase

    monkeypatch.setattr(UnifiedTrainerBase, "write_provenance", lambda self, output_dir, **kwargs: None)
    trainer = object.__new__(cls)
    trainer.backend = SimpleNamespace(is_rank_0=lambda: rank_zero)
    trainer.model = model
    return trainer


_RL_TRAINERS = [
    "aligntune.backends.trl.rl.grpo.grpo:TRLGRPOTrainer",
    "aligntune.backends.trl.rl.gbmpo.gbmpo:TRLGBMPOTrainer",
    "aligntune.backends.trl.rl.pace.pace:TRLPaceTrainer",
    "aligntune.backends.trl.rl.ppo.ppo:TRLPPOTrainer",
    "aligntune.backends.trl.rl.online_dpo.online_dpo:TRLOnlineDPOTrainer",
    "aligntune.backends.unsloth.rl.grpo.grpo:UnslothGRPOTrainer",
    "aligntune.backends.unsloth.rl.gbmpo.gbmpo:UnslothGBMPOTrainer",
    "aligntune.backends.unsloth.rl.pace.pace:UnslothPaceTrainer",
    "aligntune.backends.unsloth.rl.ppo.ppo:UnslothPPOTrainer",
    "aligntune.backends.unsloth.rl.online_dpo.online_dpo:UnslothOnlineDPOTrainer",
]


@pytest.mark.parametrize("path", _RL_TRAINERS, ids=[p.split(":")[1] for p in _RL_TRAINERS])
def test_rl_trainers_write_the_loop_card_with_provenance(path, dory_model, tmp_path, monkeypatch):
    import importlib

    from aligntune.core.rl.trainer_base import RLTrainerBase

    module, name = path.split(":")
    try:
        cls = getattr(importlib.import_module(module), name)
    except ModuleNotFoundError as error:  # Unsloth's trainers need unsloth installed
        pytest.skip(f"{module} needs {error.name}")
    assert cls.write_provenance is RLTrainerBase.write_provenance  # one writer, on both backends
    _rl_trainer(cls, dory_model, monkeypatch).write_provenance(tmp_path)
    assert read_loop_card(tmp_path) is not None


def test_no_loop_card_from_another_rank_or_without_a_model(dory_model, tmp_path, monkeypatch):
    from aligntune.backends.trl.rl.grpo.grpo import TRLGRPOTrainer

    other_rank = tmp_path / "other_rank"
    other_rank.mkdir()
    _rl_trainer(TRLGRPOTrainer, dory_model, monkeypatch, rank_zero=False).write_provenance(other_rank)
    assert read_loop_card(other_rank) is None

    no_model = tmp_path / "no_model"
    no_model.mkdir()
    trainer = _rl_trainer(TRLGRPOTrainer, dory_model, monkeypatch)
    del trainer.model  # the attribute is missing altogether, not just None
    trainer.write_provenance(no_model)  # no crash, no card
    assert read_loop_card(no_model) is None
