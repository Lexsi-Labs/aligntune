# Unified RLHF API Documentation

This document describes the unified RLHF training system that provides a consistent interface for training with PPO, DPO, GRPO, GSPO, DAPO, Dr. GRPO, GBMPO, and Counterfactual GRPO algorithms.

## Overview

The unified system provides:
- **Consistent API**: Same interface for all RLHF algorithms
- **No Interactive Prompts**: Everything is configuration-driven
- **Required Fields**: `algo`, `model` and `datasets` are required; `ConfigLoader.validate_config` also needs exactly one of `max_steps` or `epochs`
- **Distributed Training**: Support for DDP, FSDP, and DeepSpeed
- **Logging**: TensorBoard, WandB and the other loggers listed under [Logging](#logging)
- **Dataset Cache Class**: `DatasetCache` keys cached datasets by a hash of their settings (see [Caching](#caching) for where it is used)
- **Extensible**: Easy to add new algorithms, datasets, and rewards

## Quick Start

### Python Library Usage

```python
from aligntune import (
 UnifiedConfig, AlgorithmType, UnifiedModelConfig, UnifiedDatasetConfig,
 UnifiedTrainingConfig, ConfigLoader, TrainerFactory
)

# Create configuration
config = UnifiedConfig(
 algo=AlgorithmType.PPO,
 model=UnifiedModelConfig(name_or_path="microsoft/DialoGPT-small"),
 datasets=[UnifiedDatasetConfig(name="Anthropic/hh-rlhf", percent=1)],
 train=UnifiedTrainingConfig(max_steps=100)
)

# Create and run trainer
trainer = TrainerFactory.create_trainer(config)
trainer.train()
```

!!! note
    `TrainerFactory.create_trainer` passes only part of the config to `create_rl_trainer`: the model name,
    the name of the **first** dataset, the algorithm, the backend, `output_dir`, `epochs`, `max_steps`,
    batch size, learning rate, `max_seq_length`, gradient accumulation, the evaluation and save intervals,
    `reward_model_name` and the seed. Other dataset entries, and fields such as `percent`, `split` and
    `rewards`, are not forwarded. To set those, call `create_rl_trainer` or pass a config file to it
    (`create_rl_trainer(config="config.yaml")`).

!!! note
    The top-level `aligntune` package exports these as `UnifiedModelConfig`,
    `UnifiedDatasetConfig`, and `UnifiedTrainingConfig` (aliased on import from
    `aligntune.core.rl.config`, where the classes are actually named
    `ModelConfig`, `DatasetConfig`, and `TrainingConfig`). Bare `ModelConfig`
    / `DatasetConfig` / `TrainingConfig` are **not** exported from the
    top-level `aligntune` package -- the reference tables below use the
    unaliased source names since that's how they appear in
    `aligntune.core.rl.config`.

### CLI Usage

```bash
# Train with YAML config (a flat config file, with algo, model and datasets at the top level)
aligntune train --config src/aligntune/recipes/configs/examples/config_grpo_gsm8k.yaml

# Train with CLI arguments
aligntune train \
 --type ppo \
 --model microsoft/DialoGPT-small \
 --dataset Anthropic/hh-rlhf \
 --split train \
 --percent 1 \
 --max-steps 100
```

The `aligntune` (and shorthand `at`) console script is installed by the
package (`aligntune.cli:main`); there is no `aligntune.cli.train_unified`
module to invoke with `python -m`. Run `aligntune train --help` for the full
list of flags. `--dataset` takes a dataset name only; the `name:split#percent=N` form under
[Dataset Specifications](#dataset-specifications) is parsed by `ConfigLoader.parse_dataset_spec`, not by the
CLI.

## Configuration

### UnifiedConfig

The main configuration class that contains all training parameters:

```python
@dataclass
class UnifiedConfig:
 algo: AlgorithmType # Algorithm to use
 model: ModelConfig # Model configuration
 datasets: List[DatasetConfig] # Dataset configurations
 tasks: List[Dict[str, Any]] # Task definitions
 rewards: List[RewardConfig] # Reward functions
 train: TrainingConfig # Training parameters
 distributed: DistributedConfig # Distributed training
 logging: LoggingConfig # Logging configuration
 chat_template: Optional[str] # Chat template
 caching: Dict[str, Any] # Caching configuration
```

### Algorithm Types

AlignTune's `AlgorithmType` enum (`aligntune.core.rl.config.AlgorithmType`) supports
12 algorithms. A few of the most commonly used:

```python
class AlgorithmType(Enum):
 PPO = "ppo" # Proximal Policy Optimization
 DPO = "dpo" # Direct Preference Optimization
 GRPO = "grpo" # Group Relative Policy Optimization
 GSPO = "gspo" # Group Sequence Policy Optimization
 # ...and 8 more (DAPO, DRGRPO, GBMPO, COUNTERFACT_GRPO, ONLINE_DPO,
 # PACE, ORPO, SPIN)
```

See [Algorithms Overview](../algorithms/overview.md) for the complete,
maintained list of supported algorithms and their descriptions.

### Model Configuration

```python
@dataclass
class ModelConfig:
 name_or_path: str # Model name or path (required)
 sft_path: Optional[str] # SFT checkpoint path
 reward_path: Optional[str] # Reward model path
 precision: PrecisionType # Model precision
 quantization: Dict[str, Any] # Quantization settings
 attn_implementation: str # Attention implementation
 gradient_checkpointing: bool # Enable gradient checkpointing
 max_memory: Optional[Dict[str, str]] # Memory limits per device
```

### Dataset Configuration

```python
@dataclass
class DatasetConfig:
 name: str # Dataset name (required)
 split: str # Dataset split
 percent: Optional[float] # Percentage of dataset to use
 max_samples: Optional[int] # Maximum number of samples
 column_mapping: Dict[str, str] # Column mapping
 task_type: str # Task type
 weight: float # Dataset weight
 chat_template: Optional[str] # Chat template
```

### Training Configuration

```python
@dataclass
class TrainingConfig:
 per_device_batch_size: int # Batch size per device
 gradient_accumulation_steps: int # Gradient accumulation steps
 max_steps: Optional[int] # Maximum training steps
 epochs: Optional[int] # Number of epochs
 eval_interval: int # Evaluation interval
 save_interval: int # Save interval
 rollout_batch_size: int # Rollout batch size
 kl_coef: float # KL coefficient
 cliprange: float # PPO clip range
 num_ppo_epochs: Optional[int] # PPO epochs
 learning_rate: float # Learning rate
```

## Dataset Specifications

### Format

```
name[:split][#percent=N|max=N][?map.key=value]
```

### Examples

```bash
# Basic dataset
Anthropic/hh-rlhf:train#percent=25

# With column mapping
HuggingFaceH4/ultrafeedback_binarized:train?map.prompt=prompt&map.chosen=chosen&map.rejected=rejected

# With max samples
gsm8k:train#max=1000
```

## Reward Specifications

### Format

```
type[:weight=W][:param1=value1][:param2=value2]
```

The weight is given as `weight=W` (default 1.0). `type` is the name of a registered reward, for example
`length`, `math_correctness` or `code_quality`; see the
[Reward Functions Reference](reward-functions-reference.md).

### Examples

```bash
# Length reward
length:weight=1.0:min_length=10:max_length=200

# Math reward
math_correctness:weight=0.8

# Safety reward
safety:weight=0.5
```

## Built-in Components

### Dataset Loaders

- `huggingface`: Load from HuggingFace Hub
- `local`: Load from local files

### Schema Adapters

- `chat`: Chat format (messages)
- `hh-rlhf`: Anthropic HH-RLHF format
- `ultrafeedback`: UltraFeedback format
- `alpaca`: Alpaca format
- `qa`: Question-answer format

### Reward Functions

- `length`: Text length reward
- `sentiment`: Sentiment analysis reward
- `coherence`: Text coherence reward
- `math_correctness`: Mathematical correctness reward
- `code_quality`: Code quality reward
- `safety`: Safety check reward

These are a few of the registered names; the [Reward Functions Reference](reward-functions-reference.md) lists them all.

### Tasks

Registered in `TaskRegistry`:

- `conversation`: Conversational AI
- `classification`: Text classification
- `summarization`: Text summarization

Entries in the `tasks:` list of a config are matched by name by `UnifiedEvaluator`, which adds extra metrics
for `conversation`, `math` and `code`.

## Distributed Training

### Backends

- `single`: Single GPU/CPU training
- `ddp`: DistributedDataParallel via accelerate
- `fsdp`: FullyShardedDataParallel
- `deepspeed`: DeepSpeed ZeRO-2/3

### Example Configuration

```yaml
distributed:
  backend: ddp
  nodes: 1
  gpus_per_node: 2
  seed: 42
```

## Logging

### Supported Loggers

- `tensorboard`: TensorBoard logging
- `wandb`: Weights & Biases logging

`LoggingConfig` accepts these names in `loggers`: `azure_ml`, `clearml`, `codecarbon`, `comet_ml`, `dagshub`,
`dvclive`, `flyte`, `mlflow`, `neptune`, `swanlab`, `tensorboard`, `trackio`, `wandb`, `all` and `none`.

### Example Configuration

```yaml
logging:
  loggers: ["tensorboard", "wandb"]
  output_dir: "./output"
  run_name: "my_training_run"
```

## Caching

### Configuration

```yaml
caching:
  root: "./cache"
  enabled: true
```

### Where it applies

`aligntune.core.rl.caching.DatasetCache` builds a hash-based key from the dataset name, split, tokenizer,
maximum length, chat template, column mapping and sampling settings. It also has methods to list, validate,
repair and clean up cached datasets.

The SFT dataset builder reads `caching.root` (default `./cache`). RL trainers do not use the cache, so for
RL training the `caching` section is stored in `UnifiedConfig` but not acted on, and nothing reads
`caching.enabled`.

## Examples

### Minimal PPO Training

```yaml
algo: ppo
model:
  name_or_path: "microsoft/DialoGPT-small"
  precision: bf16
datasets:
  - name: "Anthropic/hh-rlhf"
    split: "train"
    percent: 1
train:
  per_device_batch_size: 1
  max_steps: 100
  eval_interval: 50
distributed:
  backend: single
logging:
  output_dir: "./output"
```

### Multi-task Training

This file loads with `ConfigLoader.load_from_yaml`. Training reads only the first entry of `datasets` (here
`gsm8k`): the other datasets and the `weight` values are not mixed in. The `tasks` entries only add
evaluation metrics (`math`, `code` and `conversation` are the names `UnifiedEvaluator` recognises).

```yaml
algo: ppo
model:
  name_or_path: "microsoft/DialoGPT-medium"
  precision: bf16
datasets:
  - name: "gsm8k"
    split: "train"
    max_samples: 5000
    task_type: "math"
    weight: 0.4
  - name: "sahil2801/CodeAlpaca-20k"
    split: "train"
    percent: 20
    task_type: "code"
    weight: 0.3
  - name: "Anthropic/hh-rlhf"
    split: "train"
    percent: 10
    task_type: "conversation"
    weight: 0.3
tasks:
  - name: "math"
    weight: 0.4
  - name: "code"
    weight: 0.3
  - name: "conversation"
    weight: 0.3
rewards:
  - type: "math_correctness"
    weight: 0.4
  - type: "code_quality"
    weight: 0.3
  - type: "length"
    weight: 0.2
  - type: "safety"
    weight: 0.1
train:
  max_steps: 1000
```

## Migration Guide

### From Old API

1. **Replace interactive prompts**: Use YAML configuration files
2. **Update imports**: Use unified system imports
3. **Update configuration**: Use `UnifiedConfig` instead of algorithm-specific configs
4. **Update training**: Use `TrainerFactory.create_trainer()`

### Example Migration

**Old (Interactive)**:
```python
from aligntune import PPOTrainer

trainer = PPOTrainer()
trainer.setup_interactive() # Interactive prompts
trainer.train()
```

**New (Unified)**:
```python
from aligntune import (
 UnifiedConfig, AlgorithmType, UnifiedModelConfig, UnifiedDatasetConfig,
 UnifiedTrainingConfig, TrainerFactory
)

config = UnifiedConfig(
 algo=AlgorithmType.PPO,
 model=UnifiedModelConfig(name_or_path="model_name"),
 datasets=[UnifiedDatasetConfig(name="dataset_name")],
 train=UnifiedTrainingConfig(max_steps=1000)
)

trainer = TrainerFactory.create_trainer(config)
trainer.train()
```

## Troubleshooting

### Common Issues

1. **Missing required fields**: `algo`, `model` and `datasets` must be present; set one of `train.max_steps` or `train.epochs`
2. **Invalid dataset specs**: Check dataset specification format
3. **Invalid reward specs**: Check reward specification format
4. **Import errors**: Ensure all dependencies are installed

### Debug Mode

Enable debug logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Validation

Validate configuration before training:

```python
from aligntune import ConfigLoader

ConfigLoader.validate_config(config)
```

## API Reference

### Core Classes

- `UnifiedConfig`: Main configuration class
- `ConfigLoader`: Configuration loading and validation
- `TrainerFactory`: Trainer creation factory
- `TrainerBase`: Abstract base trainer class

### Registries

- `DatasetRegistry`: Dataset loader registry
- `RewardRegistry`: Reward function registry
- `TaskRegistry`: Task definition registry

### Utilities

- `UnifiedLogger`: Logging system
- `UnifiedEvaluator`: Evaluation system
- `DatasetCache`: Dataset caching system (`aligntune.core.rl.caching`)
- `RolloutEngine`: Rollout generation engine

### Model Wrappers

- `PolicyModel`: Policy model wrapper
- `ReferenceModel`: Reference model wrapper
- `ValueModel`: Value model wrapper