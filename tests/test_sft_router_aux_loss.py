"""CPU test: the TRL SFT trainer and the router load-balancing loss.

TRL turns that loss on for every config with ``output_router_logits``. A hybrid
checkpoint without MoE layers (granite-4.0-h-micro has ``num_local_experts=0``,
AI21-Jamba-Reasoning-3B has ``num_experts=1``) returns no router logits, and the
first training step failed. Tiny random-weight models, no downloads.
"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("trl")

from aligntune.backends.trl.trl_compat import trains_a_router
from aligntune.backends.trl.sft.sft_generation import TRLSFTTrainer
from aligntune.core.peft.lora import LoraAdapter
from aligntune.core.sft.config import DatasetConfig, LoggingConfig, ModelConfig, PeftConfigData, SFTConfig, TrainingConfig


def _jamba(experts):
    from transformers import JambaConfig, JambaForCausalLM

    return JambaForCausalLM(JambaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, num_experts=experts, num_experts_per_tok=min(2, experts), expert_layer_period=2,
        expert_layer_offset=1, attn_layer_period=2, attn_layer_offset=1, mamba_d_state=8, mamba_d_conv=4,
        mamba_expand=2, max_position_embeddings=64,
    ))


def _granite_hybrid(experts):
    from transformers import GraniteMoeHybridConfig, GraniteMoeHybridForCausalLM

    return GraniteMoeHybridForCausalLM(GraniteMoeHybridConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=64, num_local_experts=experts, num_experts_per_tok=2,
        shared_intermediate_size=64, layer_types=["mamba", "attention", "mamba", "attention"],
        mamba_n_heads=8, mamba_d_state=8, mamba_d_head=8, mamba_expand=2, mamba_chunk_size=8,
    ))


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {f"t{i}": i for i in range(62)} | {"[PAD]": 62, "[UNK]": 63}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]", eos_token="[PAD]")


def _trainer(model, tmp_path, use_peft=True, **extra_params):
    """An AlignTune TRL SFT trainer around ``model``, with the loss type create_sft_trainer passes ("nll")."""
    from datasets import Dataset

    config = SFTConfig(
        model=ModelConfig(name_or_path="tiny-random", max_seq_length=32, precision="fp32",
                          peft=PeftConfigData(enabled=use_peft, rank=2, alpha=4, dropout=0.0)),
        dataset=DatasetConfig(name="in-memory"),
        train=TrainingConfig(max_steps=1, epochs=1, per_device_batch_size=2, extra_params=extra_params),
        logging=LoggingConfig(output_dir=str(tmp_path), loggers=[]),
    )
    trainer = TRLSFTTrainer(config)
    trainer.model = LoraAdapter(config).apply_to_transformers(model) if use_peft else model
    trainer.tokenizer = _tokenizer()
    trainer.dataset = Dataset.from_dict({"prompt": ["t1 t2 t3"] * 4, "completion": ["t4 t5 t6"] * 4})
    return trainer


@pytest.mark.parametrize("build", [lambda: _jamba(1), lambda: _granite_hybrid(0)], ids=["jamba", "granite_hybrid"])
def test_a_hybrid_without_moe_layers_trains(build, tmp_path):
    model = build()
    assert model.config.output_router_logits is False and not trains_a_router(model)
    trainer = _trainer(model, tmp_path)
    trainer.train()  # IndexError: tuple index out of range, before the fix
    assert trainer.trainer.args.router_aux_loss_coef == 0.0
    assert model.config.output_router_logits is False


def test_the_loss_stays_on_when_the_router_is_trained(tmp_path):
    model = _jamba(4)
    trainer = _trainer(model, tmp_path, use_peft=False)  # full fine-tuning trains the router
    assert trains_a_router(trainer.model)
    trainer.train()
    # trl 1.15's SFTConfig default for router_aux_loss_coef is None; the trainer then
    # falls back to the model config's own coefficient (Jamba's is 0.001).
    coef = trainer.trainer.args.router_aux_loss_coef
    if coef is None:
        coef = trainer.trainer.router_aux_loss_coef
    assert coef == 0.001
    assert model.config.output_router_logits is True


def test_the_loss_is_off_for_lora_with_a_frozen_router_and_a_passed_coefficient_wins(tmp_path):
    model = _jamba(4)
    trainer = _trainer(model, tmp_path / "frozen")
    assert not trains_a_router(trainer.model)
    trainer.train()
    assert trainer.trainer.args.router_aux_loss_coef == 0.0

    model = _jamba(4)
    trainer = _trainer(model, tmp_path / "asked", router_aux_loss_coef=0.01)
    trainer.train()
    assert trainer.trainer.args.router_aux_loss_coef == 0.01


def test_trains_a_router_sees_a_router_made_trainable():
    model = _granite_hybrid(4)
    model.requires_grad_(False)
    assert not trains_a_router(model)
    next(p for n, p in model.named_parameters() if ".router." in n).requires_grad_(True)
    assert trains_a_router(model)


def test_a_trained_router_gets_trl_1_7_1_coefficient_not_the_model_own(tmp_path):
    """trl >= 1.14 would weight the aux loss by the model's own coefficient (0.02 here)."""
    model = _jamba(4)
    model.config.router_aux_loss_coef = 0.02
    trainer = _trainer(model, tmp_path, use_peft=False)
    assert trains_a_router(trainer.model)
    trainer.train()
    assert trainer.trainer.args.router_aux_loss_coef == 0.001
    assert trainer.trainer.router_aux_loss_coef == 0.001
