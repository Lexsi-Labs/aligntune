# Backend Support Matrix

Complete compatibility matrix for AlignTune backends and algorithms.

## Algorithm Support

| Algorithm | TRL Backend | Unsloth Backend | Notes |
|-----------|-------------|-----------------|-------|
| **SFT** | Yes | Yes | Both backends fully supported |
| **DPO** | Yes | Yes | Both backends fully supported |
| **Online-DPO** | Yes | Yes | Both backends fully supported |
| **PPO** | Yes | Yes | Both backends fully supported |
| **GRPO** | Yes | Yes | Both backends fully supported |
| **GSPO** | Yes | Yes | Both backends fully supported |
| **DAPO** | Yes | Yes | Both backends fully supported |
| **Dr. GRPO** | Yes | Yes | Both backends fully supported |
| **GBMPO** | Yes | Yes | Both backends fully supported |
| **Counterfactual GRPO** | Yes | Yes | Both backends fully supported |
| **PACE** | Yes | Yes | Both backends fully supported |
| **ORPO** | Yes | Yes | Both backends fully supported |
| **SPIN** | Yes | Yes | Both backends fully supported |
| **RAFT** | Yes | Yes | Both backends fully supported |

See [Algorithms Overview](../algorithms/overview.md) for what each algorithm does.

## Backend Comparison

### TRL Backend

**Advantages:**
- Maximum compatibility
- Supports all registered algorithms
- Battle-tested reliability
- Works on CPU and GPU
- No special requirements

**Use When:**
- Maximum compatibility required
- Working with standard models
- CPU-only environments

### Unsloth Backend

**Advantages:**
- faster training
- Memory efficient
- Optimized kernels
- Automatic optimizations

**Limitations:**
- Requires GPU
- CUDA compatibility needed

**Use When:**
- Need faster training
- Working with large models
- Memory constraints
- GPU available

## Model Compatibility

Text generation is built on causal language models (`AutoModelForCausalLM`); the code has no
sequence-to-sequence or encoder-decoder trainers. Text and token classification load a
sequence- or token-classification head (for example BERT or RoBERTa).

| Model type | TRL | Unsloth |
|------------|-----|---------|
| Causal LM (SFT, RL, distillation) | Yes | Yes |
| Text and token classification | Yes | Loaded with plain transformers, with a warning at the start and end of the run |
| Sequence-to-sequence, encoder-decoder | No | No |

## Task Type Support

### SFT Tasks

| Task Type | TRL | Unsloth | Notes |
|-----------|-----|---------|-------|
| Instruction Following | Yes | Yes | Both supported |
| Supervised Fine-Tuning | Yes | Yes | Both supported |
| Text Classification | Yes | Plain transformers | The Unsloth trainer loads without Unsloth and says so |
| Token Classification | Yes | Plain transformers | The Unsloth trainer loads without Unsloth and says so |
| Text Generation | Yes | Yes | Both supported |
| Chat Completion | Yes | Yes | Both supported |

## Requirements

### TRL Backend

- Python 3.11+
- `transformers==5.24.1`
- `trl==1.15.0`
- CPU or GPU

### Unsloth Backend

- Python 3.11+
- `unsloth` / `unsloth_zoo`: not shipped with AlignTune; install `aligntune[unsloth]`, then `pip install --no-deps unsloth==2026.11.13 unsloth_zoo==2026.11.13`; see [Unsloth Compatibility](../unsloth_compatibility.md)
- GPU required (CUDA)

## Performance

AlignTune does not ship speed or memory benchmarks for the backends. Unsloth's speed and memory savings
depend on the model, the sequence length and the GPU; measure them on your own run, or see Unsloth's
own benchmarks. [Backend Comparison](../backends/comparison.md) lists what each backend supports.

## Migration Guide

### From TRL to Unsloth

```python
# TRL
trainer = create_sft_trainer(
 model_name="model",
 backend="trl"
)

# Unsloth (if compatible)
trainer = create_sft_trainer(
 model_name="unsloth/model-bnb-4bit", # Use Unsloth model
 backend="unsloth"
)
```

### From Unsloth to TRL

```python
# Unsloth
trainer = create_sft_trainer(
 model_name="unsloth/model",
 backend="unsloth"
)

# TRL (always works)
trainer = create_sft_trainer(
 model_name="model", # Standard model
 backend="trl"
)
```

## Troubleshooting

### Unsloth Not Available

```python
# backend="unsloth" raises here; "auto" picks TRL
trainer = create_sft_trainer(
 model_name="model",
 backend="auto" # Uses TRL if Unsloth is unavailable
)
```

## Next Steps

- [Backend Selection](../getting-started/backend-selection.md) - Choosing backends
- [Unsloth Compatibility](../unsloth_compatibility.md) - Unsloth setup
- [Backend Comparison](../backends/comparison.md) - What each backend supports