# Vendored and patched Dory2 (Hugging Face transformers port)

Source: https://github.com/NVIDIA-NeMo/Automodel, `nemo_automodel/components/models/dory2/` at commit
`81f606b9b12523c33e7aa56cebc2d3c95ca8c0c4` (30 Dec 2026), plus the `DoryCache` class from
`nemo_automodel/components/models/dory/model.py` of the same commit.

Licence: Apache License 2.0 (`LICENSE` in this folder is NeMo Automodel's own `LICENSE`, and every vendored file keeps its
"Copyright (c) 2026, NVIDIA CORPORATION" header). The forward follows NVIDIA's Dory2.0 model in vLLM
(vllm-project/vllm#69214, Apache-2.0); the provenance note in `layers.py` and `model.py` is kept as it is upstream.
The model weights are not part of this code and have their own licence (OpenMDW-1.1, see `docs/compatibility/looped-models.md`).

## Why it is vendored

transformers (checked up to 5.27.1) has no `dory2` model, and the checkpoint
`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` ships no modelling file, so `trust_remote_code` cannot load it. Automodel
is the only implementation with parameter names that match the checkpoint, but it pins a different transformers and
imports its own distributed stack. This copy depends on `torch` and `transformers` only.

## Files

| File here | Upstream file | Change |
|---|---|---|
| `config.py` | `dory2/config.py` | adds `gdp_kernel`; `to_dict` leaves it out while it is `"auto"` |
| `gdp.py` | `dory2/gdp.py` | see below |
| `layers.py` | `dory2/layers.py` | see below |
| `streams.py` | `dory2/streams.py`, `DoryCache` | see below |
| `model.py` | `dory2/model.py` | see below |
| `__init__.py` | `dory2/__init__.py` | exports only what exists here |
| not copied | `dory2/parallelization.py`, `dory2/mixed_depth.py` | tensor/context/FSDP2 plans and packed per-document loop depths |

## Changes

All files:

1. Imports of `nemo_automodel.*` replaced by relative imports of this package or by transformers/torch.
2. Every distributed, Transformer Engine, FP8, context-parallel and tensor-parallel path removed (`FSDPModule`,
   `DTensor`, `FLACPContext`, `te_autocast`, `DotProductAttention`, `wait_for_collective`, `_te_project`, `_project`,
   `_make_linear`, `BackendConfig`). Projections are plain `nn.Linear`, so PEFT wraps them.

`config.py`

3. New field `gdp_kernel` (`"auto"`, `"fla"` or `"torch"`). It replaces upstream's `BackendConfig.gated_delta_product`.

`gdp.py`

4. `resolve_kernel(setting, device)` and `fla_available()` added: `"auto"` is `fla` on a CUDA tensor when
   flash-linear-attention >= 0.6.2 is installed, the PyTorch reference otherwise, with a one-line warning on CUDA without fla.
5. `safe_import_from` replaced by a local `_import_from`. `cp_context`, `cu_seqlens_cpu` and the `compiled`
   (torch.compile) variants of `gdp_gates` and `gated_group_rms_norm` removed; the eager functions are kept as they are.
6. Install hints in error messages point at `pip install 'aligntune[dory2]'`.

`layers.py`

7. `Dory2DecoderLayer` subclasses transformers' `GradientCheckpointingLayer`, so `gradient_checkpointing_enable()` works.
8. The GDP mixer picks its kernel per call from `config.gdp_kernel` and the activation device (`gdp.resolve_kernel`), so a
   model loaded on the CPU and moved to CUDA gets fla, and changing `config.gdp_kernel` takes effect at the next forward.
9. `squared_relu` (a Transformer Engine kernel with an eager fallback) replaced by `F.relu(x).square()`, the same values.
10. `_varlen_sdpa` takes the boundaries as a Python list (`_Stream.host_cu_seqlens`, read once per forward) instead of calling
    `.tolist()` in every attention layer.
11. The grouped-conditioning branch of `Dory2DecoderLayer` (several loop budgets in one stream) removed with `mixed_depth.py`.

`streams.py`

12. `Dory2Cache` subclasses `DynamicCache` directly and carries the two methods it took from upstream's `DoryCache`
    (`update` creating missing slots, `get_seq_length`). THD, context-parallel and GDP-partition layouts removed; only the
    padded and document-id layouts remain.

`model.py`

13. `HFCheckpointingMixin`, `LoopScheduled`, `LoopSchedule`, `document_num_loops`, activation-checkpoint groups, pinned input
    offload, `prepare_model_inputs_for_cp`, `ModelCapabilities` and the `PARALLELIZER` hook removed. `LMHead` is a plain `nn.Linear`.
14. `forward` and `prepare_inputs_for_generation` use the `cache` argument that transformers 5.24 passes to models
    (`past_key_values` before that); `past_key_values` is still accepted as an alias. The output carries `cache=`.
15. `_supports_default_dynamic_cache` is a classmethod, as in transformers 5.24.
16. `Dory2Model.forward` takes `input_ids`, `attention_mask`, `inputs_embeds` and `cache` and returns a
    `BaseModelOutputWithPast`, the calling convention of a Hugging Face base model, which trl's fused LM head uses
    (`model.base_model(...).last_hidden_state`). Upstream's forward over a flat token stream is `Dory2Model.run`.

Verified against the checkpoint: a model built from the released `config.json` has the same 774 tensor names and shapes as
the safetensors headers (4,116,202,816 parameters). See `tests/test_dory2_model.py`.
