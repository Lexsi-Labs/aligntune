# Model Management

Learn how to save, load, and share your trained models with AlignTune.

## Saving Models

### Basic Save

```python
from aligntune.core.backend_factory import create_sft_trainer

trainer = create_sft_trainer(...)
trainer.train()

# Save model
path = trainer.save_model()
print(f"Model saved to: {path}")
```

### Custom Save Path

```python
# Save to custom directory
path = trainer.save_model(output_dir="./my_models/experiment_1")
```

Without an argument the model goes to the run's `output_dir`. SFT and distillation trainers
take `output_dir=`; RL trainers take the same value as `path=`.

### What Gets Saved

When you call `save_model()`, AlignTune saves:

- Model weights through `save_pretrained`: `model.safetensors` for a full model, or
  `adapter_model.safetensors` and `adapter_config.json` for a LoRA run
- Tokenizer files (`tokenizer.json`, `tokenizer_config.json`, etc.)
- Model configuration (`config.json`, full models)
- `lexsi_provenance.json`, which records how the model was produced
- `aligntune_loop.json`, for looped models only
- `training_config.yaml` (SFT only), which holds just the task type and the model name, not the full
  training configuration

## Loading Models

### Load Saved Model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load model and tokenizer
model = AutoModelForCausalLM.from_pretrained("./output/my_model")
tokenizer = AutoTokenizer.from_pretrained("./output/my_model")
```

### Load with AlignTune

```python
from aligntune.core.backend_factory import create_sft_trainer

# Start a new run from the saved weights
trainer = create_sft_trainer(
 model_name="./output/my_model", # Path to saved model
 dataset_name="tatsu-lab/alpaca"
)

# The model loads when training starts
trainer.train()
```

## Pushing to HuggingFace Hub

### Basic Push

```python
trainer = create_sft_trainer(...)
trainer.train()
trainer.save_model()

# Push to Hub
url = trainer.push_to_hub(
 repo_id="username/my-model",
 private=False
)
print(f"Model available at: {url}")
```

### Merged pushes of a 4-bit or 8-bit run

`push_merged_to_hub`, `push_quantized_to_hub` and `push_gguf_to_hub` merge the LoRA adapter first.
A full-precision run is merged where it is. A 4-bit or 8-bit run cannot be merged exactly in place,
so its adapter is merged into a full-precision copy of the base, loaded on the CPU. That base is the
adapter's own (`base_model_name_or_path`) unless you name one:

```python
trainer = create_sft_trainer(
 model_name="unsloth/Qwen3-4B-bnb-4bit",
 merge_base_model="Qwen/Qwen3-4B", # or `train: {merge_base_model: ...}` in a config file
 ...
)
```

When the adapter's base is itself pre-quantized (an Unsloth or other `*-bnb-4bit` repo) and
`merge_base_model` is not set, reloading it would load it quantized again, so the model is merged in
place and a warning names the base. `trainer.merge_adapters(reload_quantized_base=...)` takes the
same value for a single merge. `export_format` auto-export merges from the saved checkpoint
instead and does not use this setting. Merged weights are saved as safetensors in shards of at most
5GB (`trainer.merge_adapters(max_shard_size=...)` changes it).

### Private Repository

```python
url = trainer.push_to_hub(
 repo_id="username/my-private-model",
 private=True,
 token="hf_..." # Your HuggingFace token
)
```

### Custom Commit Message

```python
url = trainer.push_to_hub(
 repo_id="username/my-model",
 commit_message="Trained on Alpaca dataset with 3 epochs"
)
```

### Pushing with an Auto-Generated Model Card

`trainer.push_to_hub()` above works on a live trainer instance right after training. If instead
you're publishing a checkpoint from disk (in a separate script, notebook, or after reloading a
run), use `load_finetuned_model` and `push_model_to_hf` from `aligntune.utils`. They work with
any checkpoint — full model or LoRA adapter, from any AlignTune backend/algorithm — and
auto-generate a branded model card (base model, algorithm, backend, build date) instead of
leaving `README.md` untouched.

```python
from aligntune.utils import load_finetuned_model, push_model_to_hf

# Loads the checkpoint, merging a LoRA adapter into the base model if present
model, tokenizer = load_finetuned_model(
 output_dir="output_txgemma_trialbench_evalconfig",
 base_model="google/txgemma-2b-predict",
)

url = push_model_to_hf(
 model=model,
 tokenizer=tokenizer,
 repo_id="username/my-model",
 base_model="google/txgemma-2b-predict",
 algorithm="SFT", # or DPO, GRPO, PPO, DAPO, GSPO, ORPO, Distillation, ...
 backend="TRL", # or Unsloth, ES, ...
 private=False,
)
print(f"Model available at: {url}")
```

## Generating Text

Trainers have no `predict()` method. After training, an SFT trainer can generate from your own
prompts with `generate_samples`, which returns a list of dicts with `prompt`, `response` and
`task_type`:

```python
samples = trainer.generate_samples(
 num_samples=2,
 custom_prompts=["What is machine learning?", "What is NLP?"],
)
for sample in samples:
 print(sample["response"])
```

For full control over the generation settings, load the saved model with `transformers`:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("./output/my_model")
tokenizer = AutoTokenizer.from_pretrained("./output/my_model")

inputs = tokenizer("What is machine learning?", return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=200, do_sample=True, temperature=0.7, top_p=0.9)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

A LoRA run saves only the adapter. Merge it first (`trainer.merge_adapters()`) or load the folder with
`load_finetuned_model`, shown above.

## Model Evaluation

### Basic Evaluation

```python
# Evaluate on default validation set
metrics = trainer.evaluate()
print(metrics)
```

For SFT, call it after `train()`: before that there is no underlying trainer and it returns `{}`.
Without a validation split it returns only `task_type` and `qualitative_samples`.

### Custom Evaluation Dataset

```python
from datasets import load_dataset

# Load custom evaluation dataset
eval_dataset = load_dataset("tatsu-lab/alpaca", split="train[:100]")

# Evaluate
metrics = trainer.evaluate(eval_dataset=eval_dataset)
print(metrics)
```

On an SFT trainer, `eval_dataset` is the data for the generation quality metrics and the sample
outputs. `eval_loss` and `eval_perplexity` still come from the validation split the trainer built
for training.

## Checkpointing

### Save Checkpoints

Checkpoints are automatically saved during training:

```python
trainer = create_sft_trainer(
 ...,
 save_interval=500 # Save every 500 steps
)
trainer.train()
```

Text-generation SFT keeps one checkpoint on disk by default (`save_total_limit=1`; pass a larger number to keep more).

### Resume From a Checkpoint

An interrupted TRL SFT run continues from a saved checkpoint: the weights, optimizer,
learning-rate scheduler, RNG state and step count are restored, and training runs the
remaining steps.

```python
trainer = create_sft_trainer(
 ...,
 backend="trl",
 output_dir="./output",
 resume_from_checkpoint=True, # latest checkpoint-* folder in output_dir
 # or a folder: resume_from_checkpoint="./output/checkpoint-1000"
)
trainer.train()
```

In a config file, set `train.resume_from_checkpoint`. From the command line, add
`--resume latest` (or `--resume ./output/checkpoint-1000`) to `aligntune train`
or `python -m aligntune.cli.finetune`. Keep the other training settings
(`max_steps` or `epochs`, batch size, learning rate) the same as in the interrupted run.
A missing folder, or `True` with no checkpoint in `output_dir`, stops with a `ValueError`
before the model loads. Other backends and the classification tasks do not support it yet
and raise a `ValueError`.

## Model Information

### Get Model Path

```python
# After saving
path = trainer.save_model()
print(f"Model path: {path}")
```

### Check Model Status

```python
# Check if model is loaded
if trainer.model is not None:
 print("Model is loaded")
 print(f"Device: {next(trainer.model.parameters()).device}")
```

## Best Practices

### 1. Save Regularly

```python
# Save after training
trainer.train()
trainer.save_model()

# Also save checkpoints during training
# (automatic with save_interval)
```

### 2. Version Your Models

```python
import datetime

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
path = trainer.save_model(output_dir=f"./models/experiment_{timestamp}")
```

### 3. Push Important Models

```python
# Push production models to Hub
if is_production_model:
 trainer.push_to_hub(
 repo_id="username/production-model",
 private=False
 )
```

### 4. Document Your Models

```python
# Save with metadata
trainer.save_model()
# Edit training_config.yaml to add notes
```

## Troubleshooting

### Model Not Found

```python
# Check if model exists
from pathlib import Path

model_path = Path("./output/my_model")
if not model_path.exists():
 print("Model not found!")
```

### Push to Hub Fails

```python
# Ensure you're logged in
from huggingface_hub import login

login(token="hf_...")

# Then push
trainer.push_to_hub("username/my-model")
```

### Memory Issues

```python
# Generate fewer tokens, one prompt at a time
output = model.generate(**inputs, max_new_tokens=50) # Reduce if needed
```

## Next Steps

- [Evaluation Guide](evaluation.md) - Learn about evaluation metrics
- [SFT Guide](sft.md) - SFT-specific model management
- [RL Guide](rl.md) - RL-specific model management