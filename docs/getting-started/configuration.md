# Configuration

AlignTune supports flexible configuration through Python code, YAML files, or CLI arguments.

## Configuration Methods

### 1. Python Code (Recommended for Development)

```python
from aligntune.core.backend_factory import create_sft_trainer

trainer = create_sft_trainer(
 model_name="microsoft/DialoGPT-small",
 dataset_name="tatsu-lab/alpaca",
 num_epochs=3,
 batch_size=4,
 learning_rate=5e-5,
 output_dir="./output"
)
```

### 2. YAML Files (Recommended for Production)

```yaml
# config.yaml
model:
  name_or_path: "microsoft/DialoGPT-small"
  precision: fp32

datasets:
  - name: "tatsu-lab/alpaca"
    split: "train"
    max_samples: 1000

train:
  per_device_batch_size: 4
  epochs: 3
  learning_rate: 5.0e-5

logging:
  output_dir: "./output"
  run_name: "my_experiment"
```

Write floats such as the learning rate as `5.0e-5`: YAML reads `5e-5` as a string.
Pass the file with `create_sft_trainer(config="config.yaml")` or `aligntune train --config config.yaml`.

### 3. CLI Arguments

```bash
aligntune train \
 --model microsoft/DialoGPT-small \
 --dataset tatsu-lab/alpaca \
 --epochs 3 \
 --batch-size 4 \
 --lr 5e-5
```

## Configuration Structure

### Model Configuration

```python
model_config = {
 "name_or_path": "microsoft/DialoGPT-small", # Required
 "precision": "fp32", # fp32, fp16, bf16
 "max_seq_length": 2048,
 "gradient_checkpointing": True,
 "use_unsloth": False
}
```

### Dataset Configuration

```python
dataset_config = {
 "name": "tatsu-lab/alpaca", # Required
 "split": "train",
 "max_samples": 1000
}
```

### Training Configuration

```python
training_config = {
 "per_device_batch_size": 4,
 "epochs": 3,
 "learning_rate": 5e-5,
 "gradient_accumulation_steps": 1,
 "max_steps": None,
 "warmup_steps": 100,
 "weight_decay": 0.01,
 "save_steps": 500,
 "eval_steps": 100
}
```

### Logging Configuration

```python
logging_config = {
 "output_dir": "./output",
 "run_name": "my_experiment",
 "loggers": ["tensorboard"]
}
```

## Complete Example

### YAML Configuration

```yaml
# Complete SFT configuration
model:
  name_or_path: "microsoft/DialoGPT-small"
  precision: fp32
  max_seq_length: 2048
  gradient_checkpointing: true

datasets:
  - name: "tatsu-lab/alpaca"
    split: "train"
    max_samples: 1000

train:
  per_device_batch_size: 4
  gradient_accumulation_steps: 1
  epochs: 3
  learning_rate: 5.0e-5
  warmup_steps: 100
  weight_decay: 0.01
  max_steps: null
  eval_interval: 100
  save_interval: 500
  save_steps: 500
  eval_steps: 100

logging:
  output_dir: "./output"
  run_name: "sft_experiment"
  loggers: ["tensorboard"]
```

### Python Code

```python
from aligntune.core.backend_factory import create_sft_trainer

# Create the trainer from the YAML file; keyword arguments override the file
trainer = create_sft_trainer(config="config.yaml")

# Train
trainer.train()
```

## Configuration Validation

Check a YAML file before training:

```bash
aligntune validate config config.yaml
```

## Next Steps

- [Backend Selection](backend-selection.md) - Choose the right backend
- [SFT Guide](../user-guide/sft.md) - SFT-specific configuration
- [RL Guide](../user-guide/rl.md) - RL-specific configuration