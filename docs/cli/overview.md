# CLI Overview

AlignTune provides a comprehensive command-line interface for training and managing models without writing Python code.

## Quick Start

```bash
# Show system information
aligntune info

# Train a model
aligntune train --model "microsoft/DialoGPT-small" --dataset "tatsu-lab/alpaca"
```

## Main Commands

### `aligntune info`

Display AlignTune and dependency status.

```bash
aligntune info
```

**Output includes:**
- AlignTune version and author
- Available trainers
- Dependency check
- Backend status
- Unsloth diagnostics (when Unsloth is unavailable, or with `--verbose`)

### `aligntune list-backends-cmd`

List all available backends and their current status.

```bash
aligntune list-backends-cmd
```

**Shows** each backend with the training types and algorithms it provides.


### `aligntune train`

Train models with comprehensive options.

```bash
aligntune train --help # To get all parameters
```
```bash
# SFT Training
aligntune train --model "microsoft/DialoGPT-small" --dataset "tatsu-lab/alpaca" --type sft

# DPO Training
aligntune train --model "microsoft/DialoGPT-small" --dataset "Anthropic/hh-rlhf" --type dpo --backend trl --max-samples 100

# PPO Training
aligntune train --model "Qwen/Qwen3-0.6B" --dataset "Anthropic/hh-rlhf" --type ppo --backend unsloth --max-samples 100
```

`--type` defaults to `sft`. When you pass `--config`, the file alone configures the run: only `--backend`, `--resume` and `--accelerate-config` are read from the command line, and every other option is ignored.

**Common Options:**

| Option | Description | Example |
|--------|-------------|---------|
| `--model`, `-m` | Model name or path | `--model "microsoft/DialoGPT-small"` |
| `--dataset`, `-d` | Dataset name | `--dataset "tatsu-lab/alpaca"` |
| `--type`, `-t` | Training type (sft, dpo, ppo, etc.); default `sft` | `--type dpo` |
| `--backend`, `-b` | Backend (trl, unsloth, auto); default `auto` | `--backend auto` |
| `--epochs`, `-e` | Number of epochs | `--epochs 3` |
| `--batch-size` | Batch size | `--batch-size 4` |
| `--lr` | Learning rate | `--lr 5e-5` |
| `--max-length` | Maximum sequence length | `--max-length 512` |
| `--output`, `-o` | Output directory | `--output ./output` |
| `--4bit` | Load model in 4-bit quantization | `--4bit` |
| `--8bit` | Load model in 8-bit quantization | `--8bit` |
| `--wandb-project` | Weights & Biases project name | `--wandb-project my-project` |


## Configuration Files

The CLI supports YAML configuration files for complex setups. See [Configuration Files](configuration.md) for detailed format documentation.

**Example configuration:**

```yaml
algo: dpo
model:
  name_or_path: "microsoft/DialoGPT-small"
  max_seq_length: 512
datasets:
  - name: "Anthropic/hh-rlhf"
    max_samples: 1000
train:
  max_steps: 1000
  learning_rate: 5.0e-5
  per_device_batch_size: 4
logging:
  output_dir: "./output"
  run_name: "my_experiment"
```

**Using configuration files:**

```bash
# Train with config file
aligntune train --config my_config.yaml

```

## Examples

### Quick SFT Training

```bash
aligntune train --config src/aligntune/recipes/configs/sft/qwen_instruct_ultrachat.yaml
```

### Quick RL Training

```bash
aligntune train --config src/aligntune/recipes/configs/grpo/llama3_gsm8k.yaml
```


## All Command Groups

`train`, `evaluate`, `info`, and `list-backends-cmd` are only part of the CLI. AlignTune also ships these command groups (full reference: [CLI Commands](commands.md)):

| Command | Purpose |
|---------|---------|
| `aligntune recipes` | Browse and run the built-in library of pre-tuned training recipes |
| `aligntune validate` | Validate configs, model/dataset access, and estimate memory usage |
| `aligntune diagnose` | System/config/training diagnostics and live monitoring |
| `aligntune advise` | VRAM/time/cost/carbon estimation and algorithm recommendations |
| `aligntune merge` | Merge models via SLERP, TIES, DARE-TIES, linear, task arithmetic, or LoRA merge |
| `aligntune aligner` | Interactive training session with live metric inspection |
| `aligntune export` | Export checkpoints to GGUF, Ollama, vLLM, or the HuggingFace Hub, or merge a LoRA adapter |
| `aligntune verify-export` | Regression-test exported artifacts against a baseline |
| `aligntune adapters` | Inspect and generate (Text2LoRA/Doc2LoRA) LoRA adapters |
| `aligntune compose` | Run and inspect multi-stage training compositions |
| `aligntune indic-eval` | Evaluate models on Indic-language benchmarks |

## Advanced Usage

For detailed command reference, see:
- [CLI Commands](commands.md) - Complete command reference
- [CLI Configuration](configuration.md) - Configuration file format

## See Also

- [Getting Started](../getting-started/installation.md) - Installation and setup
- [User Guide](../user-guide/overview.md) - Detailed usage guides
- [API Reference](../api-reference/overview.md) - Python API reference
- [Examples](../examples/overview.md) - Code examples