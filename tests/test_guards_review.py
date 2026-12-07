"""Loop guards checked through real trainers on a tiny Dory.

Each test builds a trainer the way users do (``create_sft_trainer`` /
``create_rl_trainer``) and expects the refusal.
"""
import json
from types import SimpleNamespace

import pytest

transformers = pytest.importorskip("transformers")
DoryConfig = getattr(transformers, "DoryConfig", None)
DoryForCausalLM = getattr(transformers, "DoryForCausalLM", None)
pytestmark = pytest.mark.skipif(DoryConfig is None, reason="transformers lacks Dory")

# Same tiny Dory as tests/test_reference_guard.py.
DORY_KWARGS = dict(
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
    layer_types=["sliding_attention", "mlp", "full_attention", "mlp", "full_attention", "mlp"],
    n_recurrent_loops=2,
    recurrent_kv_cache_mode="per_loop",
)


def _character_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {t: i for i, t in enumerate(
        ["<PAD>", "<BOS>", "<EOS>", "<UNK>"] + [chr(c) for c in range(32, 127)])}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<UNK>"))
    backend.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<BOS>", eos_token="<EOS>",
        pad_token="<PAD>", unk_token="<UNK>",
    )
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
        "{% if add_generation_prompt %}assistant:{% endif %}"
    )
    return tokenizer


def _dory_dir(tmp_path, **overrides):
    model_dir = tmp_path / "dory"
    DoryForCausalLM(DoryConfig(**{**DORY_KWARGS, **overrides})).save_pretrained(str(model_dir))
    _character_tokenizer().save_pretrained(str(model_dir))
    return str(model_dir)


def _sft(tmp_path, model_dir, backend, **kwargs):
    from aligntune.core.backend_factory import create_sft_trainer

    return create_sft_trainer(
        model_name=model_dir, dataset_name="dummy", backend=backend, output_dir=str(tmp_path / "out"),
        precision="fp32", device_map="cpu", max_steps=1, batch_size=2, max_seq_length=64,
        report_to="none", **kwargs,
    )


@pytest.mark.parametrize("backend", ["trl"])
def test_sft_refuses_reentrant_checkpointing_under_ddp(tmp_path, monkeypatch, backend):
    """the refusal runs after the model is built inside train()."""
    model_dir = _dory_dir(tmp_path)
    monkeypatch.setenv("WORLD_SIZE", "2")
    trainer = _sft(tmp_path, model_dir, backend, use_peft=False, gradient_checkpointing=True,
                   gradient_checkpointing_kwargs={"use_reentrant": True})
    with pytest.raises(ValueError, match="use_reentrant=True crashes looped models"):
        trainer.train()


def test_sft_refuses_looped_peft_under_zero3(tmp_path, monkeypatch):
    """trl forces use_reentrant=True for PEFT under ZeRO-3."""
    model_dir = _dory_dir(tmp_path)
    monkeypatch.setenv("ACCELERATE_DEEPSPEED_ZERO_STAGE", "3")
    trainer = _sft(tmp_path, model_dir, "trl", use_peft=True, lora_r=4, lora_alpha=8,
                   lora_target_modules=["q_proj", "v_proj"])
    with pytest.raises(ValueError, match="ZeRO-3"):
        trainer.setup_model()


def _rl(tmp_path, model_dir, algorithm, rows, **kwargs):
    from aligntune.core.backend_factory import create_rl_trainer

    data = tmp_path / "data.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return create_rl_trainer(
        model_name=model_dir, dataset_name=str(data), split="train", algorithm=algorithm, backend="trl",
        output_dir=str(tmp_path / "out"), max_steps=1, batch_size=2, max_seq_length=64,
        device_map="cpu", use_peft=False, report_to="none", **kwargs,
    )


def test_ppo_refuses_last_loop_before_loading(tmp_path):
    """the last_loop message comes before the value-model load error."""
    model_dir = _dory_dir(tmp_path, recurrent_kv_cache_mode="last_loop")
    trainer = _rl(tmp_path, model_dir, "ppo", [{"prompt": f"Say {i}."} for i in range(4)],
                  rewards=[{"type": "length_reward", "weight": 1.0, "params": {}}])
    with pytest.raises(ValueError, match="recurrent_kv_cache_mode='last_loop' cannot be used for RL"):
        trainer.setup_model()


def test_dpo_last_loop_message_is_for_preference_training(tmp_path):
    """offline trainers get a message that does not talk about rollouts."""
    model_dir = _dory_dir(tmp_path, recurrent_kv_cache_mode="last_loop")
    rows = [{"prompt": f"{i}+{i}?", "chosen": str(2 * i), "rejected": "no"} for i in range(4)]
    trainer = _rl(tmp_path, model_dir, "dpo", rows)
    with pytest.raises(ValueError, match="not supported for preference training"):
        trainer.setup_model()
