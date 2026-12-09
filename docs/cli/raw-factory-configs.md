# Factory Arguments Without the CLI

`aligntune train` reads two things: command-line flags, or a nested YAML file with `model`, `datasets`, `train` and `logging` blocks (see [Configuration Files](configuration.md)). It does not accept a flat file of factory argument names such as `model_name` or `dataset_name`, and it has no `--type distill`, `--type es` or `--type tokenization`. `--type` takes `sft` or an RL algorithm name (`dpo`, `grpo`, ...).

The other trainers are reached from Python. Each factory takes its settings as arguments.

## SFT and RL

```python
from aligntune.core.backend_factory import create_sft_trainer, create_rl_trainer

sft = create_sft_trainer(
    model_name="gpt2",
    dataset_name="tatsu-lab/alpaca",
    backend="trl",
    output_dir="./outputs/sft",
    num_epochs=1,
    batch_size=4,
    learning_rate=0.00002,
    max_seq_length=512,
)

rl = create_rl_trainer(
    algorithm="grpo",
    model_name="Qwen/Qwen2.5-0.5B-Instruct",
    dataset_name="openai/gsm8k",
    backend="trl",
    output_dir="./outputs/grpo",
    num_epochs=1,
    batch_size=4,
    num_generations=4,
    max_seq_length=512,
    max_completion_length=128,
    learning_rate=0.000005,
)
```

The CLI equivalents are `aligntune train --type sft ...` and `aligntune train --type grpo ...`.

## Distillation, evolution strategies and tokenization

```python
from aligntune.core.backend_factory import (
    create_distill_trainer,
    create_es_trainer,
    create_tokenization_trainer,
)

distill = create_distill_trainer(
    student_model="Qwen/Qwen2.5-0.5B",
    teacher_model="Qwen/Qwen2.5-1.5B",
    dataset_name="tatsu-lab/alpaca",
    backend="trl",
    output_dir="./outputs/distill",
    batch_size=2,
    num_epochs=1,
    temperature=3.0,
    alpha=0.5,
)

es = create_es_trainer(
    model_name="gpt2",
    dataset_name="openai/gsm8k",
    output_dir="./outputs/es",
    population_size=8,
    sigma=0.1,
    num_iterations=10,
    learning_rate=0.01,
    max_seq_length=512,
)

tokenization = create_tokenization_trainer(
    base_model="gpt2",
    target_languages=["ar"],
    dataset_name="wikimedia/wikipedia",
    config_name="20231101.ar",
    split="train",
    output_dir="./outputs/tokenization",
    num_new_tokens=1000,
    extension_method="continued_bpe",
)
```

Their parameters are listed in [Parameters](../PARAMETERS.md) and the [API reference](../api-reference/backend-factory.md).
