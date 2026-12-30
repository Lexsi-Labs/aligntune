"""A tiny random-weight Dory2 for CPU tests (no downloads): 4 layers, 32 hidden, vocabulary 64.

Layer 0 is the input block, layers 1-2 the recurrent block, layer 3 the output block. It holds a GDP mixer in the input
and recurrent blocks, one attention layer and one MLP, and the loop-conditioning modules in layers 1-3, so every
module family of the real model is present.
"""
import torch

from aligntune.third_party.dory2 import Dory2Config, Dory2ForCausalLM


def tiny_dory2_config(**overrides) -> Dory2Config:
    values = dict(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=4,
        layer_types=["linear_attention", "linear_attention", "full_attention", "mlp"],
        n_input_layers=1,
        n_recurrent_layers=2,
        n_output_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        linear_num_value_heads=4,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        loop_conditioning_hidden_size=16,
        loop_adapter_rank=8,
        max_position_embeddings=128,
        bos_token_id=2,
        eos_token_id=1,
        pad_token_id=0,
        gdp_kernel="torch",
    )
    values.update(overrides)
    return Dory2Config(**values)


def tiny_dory2(seed: int = 0, **overrides) -> Dory2ForCausalLM:
    """A tiny model whose zero-initialised loop modules get small random values, so the loop depth changes the output."""
    torch.manual_seed(seed)
    model = Dory2ForCausalLM(tiny_dory2_config(**overrides)).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            if not parameter.abs().any():
                parameter.normal_(0.0, 0.05)
    return model
