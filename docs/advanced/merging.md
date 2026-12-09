# Model Merging

AlignTune's `core/merge/` module merges multiple trained models or LoRA adapters into a single
checkpoint, without any additional training. It provides two thin wrappers:

- **`MergekitMerger`**, routes to [mergekit](https://github.com/arcee-ai/mergekit) for
  `linear`, `slerp`, `task_arithmetic`, `ties`, `dare_ties` and `della`
  (`ram` and `ramplus_tl` are accepted names but are not implemented, see below).
- **`PEFTMerger`**, a direct `peft.PeftModel.merge_and_unload()` wrapper for folding a single
  LoRA adapter into its base model, with no mergekit YAML pipeline involved.

This module can be combined with [tokenization and multilingual vocabulary adaptation](tokenization.md).
The mergekit-backed methods need `mergekit`, which is **vendored** under
[`third_party/mergekit`](https://github.com/Lexsi-Labs/aligntune/tree/main/third_party/mergekit) rather than installed from PyPI, upstream
mergekit hard-pins `pydantic`/`safetensors`/`accelerate`/etc. in a way that would downgrade this
project's own versions and break `vllm`/`unsloth`/`mcp`. It's built into the `aligntune` package
itself (not installed as a second distribution), so both

```bash
pip install -e .
# or
uv pip install -e .
```

already include it, no separate step needed.

See [`third_party/mergekit/PATCH_NOTES.md`](https://github.com/Lexsi-Labs/aligntune/blob/main/third_party/mergekit/PATCH_NOTES.md) for the two
small compatibility patches applied on top of vendored mergekit `v0.1.4`.

## Which method for which job

| Method | Mechanism | Best use case |
|---|---|---|
| `linear` | Simple weighted average | Quick merge of near-identical checkpoints (e.g. different SFT seeds) |
| `task_arithmetic` | Subtract base weights → task vectors → add/scale | Simplest multi-task merge |
| `slerp`, `ties`, `dare_ties`, `della` | Spherical interpolation (two models only); task vectors with sparsification and sign consensus; random-prune variants | Pass `method=` to `merge_models()`; `density` is forwarded to the methods that use it |
| `ram` | Reinforced Agent Merging, separates shared vs. task-unique updates from **RL-trained** task vectors | Merging multiple RL-fine-tuned agents (GRPO/PPO adapters) without diluting specialization |

**`ram` is not implemented**: the vendored mergekit (`v0.1.4`) does not register `ram` or
`ramplus_tl`, and aligntune has no implementation of its own.
`merge_models(..., method="ram")` raises `ValueError: Merge method 'ram' is not implemented by the
installed mergekit`. Use `della`, `ties` or `dare_ties` instead.

## `merge_models()`

```python
from aligntune.core.backend_factory import merge_models

# Linear merge of three per-language LoRAs onto a shared base
merged_path = merge_models(
    models=["base_model", "base_model", "base_model"],
    lora_adapters=["./lora_en", "./lora_hi", "./lora_zh"],
    method="linear",
    weights=[0.33, 0.33, 0.34],
    output_path="./multilingual_merged",
)
```

Key parameters:

- `models`: model paths/HF IDs to merge. If `lora_adapters` is given, these are the **base**
  models the adapters get applied to before merging.
- `base_model`: the pretrained base for every method except `linear`. If you leave it out, the
  first model is used as the base and a warning is logged.
- `weights`: per-model weights (defaults to equal weights).

For merges that need per-layer weight gradients, filters, or layer ranges beyond what
`merge_models()` exposes, drop down to `merge_models_from_yaml(yaml_path, output_path)` with a
raw mergekit config.

## Direct LoRA merge (no mergekit)

When there's only **one** adapter to fold into its base, no cross-model interference to
manage, skip mergekit entirely:

```python
from aligntune.core.merge import PEFTMerger

merger = PEFTMerger()
merged_path = merger.merge_lora(
    base_model="Qwen/Qwen2.5-0.5B-Instruct",
    adapter_path="./my_lora_checkpoint",
    output_path="./merged",
)
```

### Serving with transformers 4.x (SGLang, older vLLM)

AlignTune saves with transformers 5, which moves `rope_theta` / `rope_scaling` into
`rope_parameters` and writes `dtype` instead of `torch_dtype`. Loaders still on
transformers 4.x don't read the new keys and silently fall back to `rope_theta=10000`.
`merge_lora` therefore also writes the legacy top-level fields (same values, so
transformers 5 reads the config unchanged), and saves the tokenizer's extra special tokens as
`additional_special_tokens`, since 4.x can't load transformers 5's list-valued
`extra_special_tokens`, and writes the tokenizer class `TokenizersBackend` (used for e.g. Llama 3)
as `PreTrainedTokenizerFast`. To ship the base model's original
`config.json` instead, pass `keep_base_config=True`; `vocab_size` and the dtype are still
taken from the merged model. Set `legacy_config_fields=False` to keep the plain
transformers 5 config.

## Notebooks

- [`notebooks/35_merge_models.ipynb`](https://github.com/Lexsi-Labs/aligntune/blob/main/notebooks/35_merge_models.ipynb) — linear / SLERP / TIES / DARE-TIES / task-arithmetic via Mergekit
- [`notebooks/42_merge_peft_direct_lora.ipynb`](https://github.com/Lexsi-Labs/aligntune/blob/main/notebooks/42_merge_peft_direct_lora.ipynb) — direct LoRA-adapter merge (no Mergekit)
