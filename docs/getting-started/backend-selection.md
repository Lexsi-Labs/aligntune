# Backend Selection

AlignTune supports multiple backends for training. Choose the one that best fits your needs.

## Available Backends

### TRL Backend

- **Reliability**: the reference implementation; runs on CPU or GPU, no extra setup
- **Performance**: standard `transformers`/`peft` training speed
- **Use Case**: production, or any environment without a compatible GPU

### Unsloth Backend

- **Speed**: 2x faster training, ~60% lower memory use, via custom kernels
- **Compatibility**: requires a CUDA-compatible GPU
- **Use Case**: fast iteration, research, large models on limited VRAM

## Backend Support Matrix

| Algorithm | TRL Backend | Unsloth Backend |
|-----------|-------------|-----------------|
| **SFT** | Yes | Yes |
| **DPO** | Yes | Yes |
| **PPO** | Yes | Yes |
| **GRPO** | Yes | Yes |
| **GSPO** | Yes | Yes |
| **DAPO** | Yes | Yes |
| **Dr. GRPO** | Yes | Yes |

## Automatic Backend Selection

AlignTune can select the backend for you:

```python
from aligntune.core.backend_factory import create_sft_trainer

# Auto-select backend (recommended)
trainer = create_sft_trainer(
 model_name="microsoft/DialoGPT-small",
 dataset_name="tatsu-lab/alpaca",
 backend="auto" # Automatically chooses best backend
)
```

When `backend="auto"`, AlignTune:

1. Checks if Unsloth is available
2. Checks, before loading anything, whether Unsloth can train this run
3. Uses TRL if Unsloth is unavailable or incompatible, with a warning
4. Logs the selected backend and the reason, and records `backend_requested`, `backend_used` and `auto_reason` in `lexsi_provenance.json`

`auto` is the default of `create_sft_trainer` and `create_rl_trainer`, of YAML configs and of the CLI (the distillation and RAFT factories default to `trl`, the ES factory to `es`). It uses TRL for a Dory model, a tokenizer Unsloth cannot pad, and, in SFT, for `model.loop.sampling` or `adapter_dropout`, `resume_from_checkpoint` and the task types the Unsloth trainer does not take (anything but `sft`, `pretraining` and `instruction_following`).

Some models only show at load time that Unsloth cannot load them. `auto` then warns, records `fallback_reason` and loads the model with plain transformers; the trainer class stays the Unsloth one, which trains it through TRL.

## Selecting a Backend Explicitly

```python
from aligntune.core.backend_factory import create_sft_trainer

trainer = create_sft_trainer(
 model_name="microsoft/DialoGPT-small",
 dataset_name="tatsu-lab/alpaca",
 backend="trl", # or "unsloth"
 num_epochs=3,
 batch_size=4,
)
```

The tests and examples in this repository run standard Hub checkpoints such as `Qwen/Qwen2.5-0.5B-Instruct` on both backends; pre-quantized `unsloth/...` checkpoints (for example `unsloth/Llama-3.2-1B-Instruct-bnb-4bit`) are optional. No other config changes are needed to switch backends.

## Checking Backend Status

```python
from aligntune.core.backend_factory import get_backend_status

status = get_backend_status()
print(f"TRL available: {status['trl_available']}")
print(f"Unsloth available: {status['unsloth_available']}")
```

## When to Use Each Backend

### Use TRL Backend When:

- You're in production and need the most reliable path
- You don't have a GPU, or don't have Unsloth set up

### Use Unsloth Backend When:

- You want faster training and lower VRAM use
- You have a CUDA-compatible GPU
- You're doing research or fast iteration
- You're fine-tuning a large model on limited hardware

## Troubleshooting

### Unsloth Not Available

A backend you ask for by name is the one that runs. `backend="unsloth"` raises an error that says what is missing and how to install it:

```python
trainer = create_sft_trainer(
 model_name="microsoft/DialoGPT-small",
 dataset_name="tatsu-lab/alpaca",
 backend="unsloth",
 allow_backend_fallback=True, # optional: continue on TRL instead of raising
)
```

With `allow_backend_fallback=True` (default `False`) the run continues on TRL or plain transformers, warns at setup and again when training ends, and records `backend_requested`, `backend_used` and `fallback_reason` in `lexsi_provenance.json`. The same applies to a model Unsloth cannot load. None of this is needed with `backend="auto"`, which switches by itself. `auto` also uses TRL, before anything loads, for a model whose architecture has no gradient checkpointing (such as OpenAI-GPT, CTRL or XLNet), which Unsloth refuses. For any other model Unsloth refuses, the SFT, preference and PPO trainers go on with plain transformers, but the GRPO-based trainers (GRPO, PACE, counterfactual GRPO) stop: Unsloth's trainer cannot train a model that was loaded without it. Pass `backend="trl"` for those. A setting that names Unsloth itself, such as `reward_value_loading_type="unsloth"`, still needs Unsloth under `auto`.

The Unsloth classification trainers have no Unsloth classification heads: they load with plain transformers and warn at the start and end. For dense text embeddings, `backend="unsloth"` on CPU or MPS raises only when you name it; left unset, it trains a plain Sentence Transformers model with a warning, and loading an exported model always falls back with a warning.

### Force TRL Backend

```python
# Explicitly force TRL
trainer = create_sft_trainer(
 model_name="microsoft/DialoGPT-small",
 dataset_name="tatsu-lab/alpaca",
 backend="trl" # Always uses TRL
)
```

## Next Steps

- [SFT Guide](../user-guide/sft.md) - SFT training details
- [RL Guide](../user-guide/rl.md) - RL training details
- [Unsloth Compatibility](../unsloth_compatibility.md) - Unsloth setup and troubleshooting
