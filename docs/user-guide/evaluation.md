# Evaluation Guide

Complete guide to evaluating fine-tuned models with AlignTune, covering training evaluation, standalone evaluation, benchmarks, and custom evaluation tasks.

## Overview

AlignTune provides comprehensive evaluation capabilities:

1. **Training Evaluation** - Evaluate during training
2. **Standalone Evaluation** - Evaluate saved models
3. **Benchmark Evaluation** - Standard benchmarks (lm-eval)
4. **Custom Evaluation** - Task-specific evaluation
5. **RL Evaluation** - DPO, PPO, GRPO evaluation

## Quick Start

### Basic Training Evaluation

```python
from aligntune.core.backend_factory import create_sft_trainer

trainer = create_sft_trainer(
    model_name="microsoft/DialoGPT-medium",
    dataset_name="tatsu-lab/alpaca",
    backend="trl",
    num_epochs=3,
    val_split_ratio=0.1  # hold out 10% as the validation split
)

# Train; the validation split is scored during training
trainer.train()

# Evaluate on the validation split (without one there is no eval_loss)
metrics = trainer.evaluate()
print(metrics)
```

### Standalone Model Evaluation

```python
from datasets import load_dataset

# Load evaluation dataset
eval_dataset = load_dataset("tatsu-lab/alpaca", split="train[:100]")

# Evaluate. The dataset you pass is used for the quality metrics (eval_rouge1, eval_bleu and so on);
# eval_loss and eval_perplexity still come from the trainer's own validation split.
metrics = trainer.evaluate(eval_dataset=eval_dataset)
print(f"Loss: {metrics['eval_loss']}")
print(f"Perplexity: {metrics.get('eval_perplexity', 'N/A')}")
```

### RL Model Evaluation

!!! note "Two `EvalConfig` classes"
    `aligntune.eval` has two different classes named `EvalConfig`: one in
    `aligntune.eval.core` (fields: `eval_type`, `task_categories`, ...; used
    with `EvalRunner`) and one in `aligntune.eval.runner` (fields:
    `model_path`, `dataset_name`, `task_type`, ...; used with `run_eval()`).
    `run_eval` itself is only defined in `aligntune.eval.runner` -- the
    examples below that call `run_eval()` import `EvalConfig` from
    `aligntune.eval.runner`, while the "Standalone Evaluation Config"
    example further down (which uses `EvalRunner`/`EvalTask` instead)
    correctly imports its `EvalConfig` from `aligntune.eval.core`.

```python
from aligntune.eval.runner import EvalConfig, run_eval

# Evaluate DPO model
config = EvalConfig(
    model_path="./output/dpo_model",
    output_dir="./eval_results",
    task_type="dpo",
    data_task_type="dpo",
    metrics=["reward_margin", "preference_accuracy", "win_rate"],
    dataset_name="Anthropic/hh-rlhf",
    split="test",
    max_samples=100,
    use_lora=True,
    base_model="microsoft/phi-2"
)

results = run_eval(config)
print(f"Win Rate: {results.get('win_rate', 0.0):.2%}")
```

## Post-training sample check

When `train()` returns, the TRL and Unsloth SFT, DPO and GRPO trainers generate a few answers, flag
broken ones and write `sample_check.jsonl` to the output directory. On looped models it fails the run when more than 25% are broken (with fewer than 8 prompts it only warns),
and on other models it only warns. Turn it off with `sample_check={"enabled": False}` or
`ALIGNTUNE_SAMPLE_CHECK=0`; all settings are on the [Looped Models](../compatibility/looped-models.md) page.

## Evaluation Types

### 1. Training Evaluation

Automatic evaluation during training:

```python
trainer = create_sft_trainer(
    model_name="microsoft/DialoGPT-medium",
    dataset_name="tatsu-lab/alpaca",
    backend="trl",
    num_epochs=3,
    val_split_ratio=0.1,  # Hold out 10% as the validation split
    eval_interval=100,    # Evaluate every 100 steps
    save_interval=500     # Save every 500 steps
)

trainer.train()  # Evaluation runs automatically on the validation split
```

### 2. Standalone Evaluation

Evaluate after training:

```python
# After training
metrics = trainer.evaluate()

# With custom dataset
from datasets import load_dataset
eval_dataset = load_dataset("tatsu-lab/alpaca", split="train[:100]")
metrics = trainer.evaluate(eval_dataset=eval_dataset)
```

### 3. Zero-Shot Evaluation

Generate responses for test prompts (call `trainer.train()` or `trainer.setup_model()` first):

```python
# Single prompt
result = trainer.generate_samples(custom_prompts=["What is machine learning?"])[0]
print(result["response"])

# Several prompts: num_samples (default 3) caps how many are used
prompts = [
    "What is AI?",
    "Explain deep learning",
    "What is NLP?"
]

results = trainer.generate_samples(num_samples=len(prompts), custom_prompts=prompts)
for result in results:
    print(f"Q: {result['prompt']}")
    print(f"A: {result['response']}\n")
```

### 4. Benchmark Evaluation

Run standard benchmarks with lm-eval (install it with `pip install "aligntune[eval]"`):

```python
from aligntune.eval.evaluator import BaseEvaluator

evaluator = BaseEvaluator(batch_size=1)

# Run standard benchmarks
results = evaluator.evaluate_benchmark(
    "your-model-name",
    tasks=["hellaswag", "arc_challenge", "mmlu"]
)

print(results)  # {"hellaswag/acc": ..., "hellaswag/acc_norm": ..., ...}
```

### 5. Custom Evaluation

Create custom evaluation tasks:

```python
from aligntune.eval.core import (
    EvalConfig, EvalRegistry, EvalRunner, EvalTask, EvalType, TaskCategory
)

# EvalRunner computes the metrics registered in aligntune.eval.core.EvalRegistry
# (only the embedding_* metrics are registered by default).
# A metric is a function of (predictions, targets) that returns a number.
def exact_match(predictions, targets):
    return sum(p == t for p, t in zip(predictions, targets)) / len(targets)

EvalRegistry.register_metric("exact_match", exact_match)

# Create custom task. The dataset is read from its "test" split when
# dataset_config is set, and from its "validation" split otherwise.
task = EvalTask(
    name="custom_sentiment",
    category=TaskCategory.SENTIMENT_ANALYSIS,
    description="Custom sentiment analysis task",
    dataset_name="imdb",
    dataset_config="plain_text",
    input_column="text",
    target_column="label",
    metrics=["exact_match"]
)

# Run evaluation (model and tokenizer are already loaded)
runner = EvalRunner(EvalConfig(
    eval_type=EvalType.CUSTOM,
    task_categories=[TaskCategory.SENTIMENT_ANALYSIS]
))
result = runner.evaluate_task(task, model, tokenizer)
print(result.metrics)
```

### 6. RL Evaluation

Evaluate RL-trained models (DPO, PPO, GRPO):

#### DPO Evaluation

```python
from aligntune.eval.runner import EvalConfig, run_eval

# Evaluate DPO model
config = EvalConfig(
    model_path="./output/dpo_model",
    output_dir="./eval_results/dpo",
    device="cuda",
    
    # Task configuration
    task_type="dpo",
    data_task_type="dpo",
    
    # DPO metrics
    metrics=["reward_margin", "preference_accuracy", "win_rate"],
    reference_model_path="microsoft/phi-2",  # For KL divergence
    
    # Dataset
    dataset_name="Anthropic/hh-rlhf",
    split="test",
    max_samples=100,
    
    # Generation
    max_length=1536,
    temperature=0.0,
    batch_size=2,
    
    # Model loading
    use_lora=True,
    base_model="microsoft/phi-2",
    use_unsloth=True
)

results = run_eval(config)
print(f"Win Rate: {results.get('win_rate', 0.0):.2%}")
```

#### PPO Evaluation

```python
config = EvalConfig(
    model_path="./output/ppo_model",
    output_dir="./eval_results/ppo",
    
    # Task configuration
    task_type="text",
    data_task_type="sft",
    
    # Metrics
    metrics=["perplexity", "reward_accuracy"],
    
    # Dataset
    dataset_name="HuggingFaceH4/ultrachat_200k",
    split="test_sft",
    max_samples=100,
    
    # Generation
    max_length=512,
    temperature=0.7,
    batch_size=8
)

results = run_eval(config)
print(f"Perplexity: {results.get('perplexity', 0.0):.4f}")
```

#### Before/After Comparison

```python
from aligntune.core.backend_factory import create_rl_trainer

# Train DPO model
trainer = create_rl_trainer(
    model_name="microsoft/phi-2",
    dataset_name="Anthropic/hh-rlhf",
    algorithm="dpo",
    backend="trl",
    num_epochs=1,
    use_lora=True
)
trainer.train()
trained_path = trainer.save_model()

# Evaluate base model
base_config = EvalConfig(
    model_path="microsoft/phi-2",
    task_type="dpo",
    data_task_type="dpo",
    metrics=["reward_margin", "win_rate"],
    dataset_name="Anthropic/hh-rlhf",
    split="test",
    use_lora=False,
    output_dir="./eval_results/base"
)
base_results = run_eval(base_config, trainer.dataset_dict)

# Evaluate trained model
trained_config = EvalConfig(
    model_path=trained_path,
    task_type="dpo",
    data_task_type="dpo",
    metrics=["reward_margin", "win_rate"],
    reference_model_path="microsoft/phi-2",
    dataset_name="Anthropic/hh-rlhf",
    split="test",
    use_lora=True,
    base_model="microsoft/phi-2",
    output_dir="./eval_results/trained"
)
trained_results = run_eval(trained_config, trainer.dataset_dict)

# Compare
print(f"Base: {base_results['win_rate']:.2%}")
print(f"Trained: {trained_results['win_rate']:.2%}")
print(f"Improvement: {trained_results['win_rate'] - base_results['win_rate']:.2%}")
```

## Evaluation Metrics

### Classification Metrics

```python
# For text and token classification (evaluate() takes no arguments here)
metrics = trainer.evaluate()
# Returns: eval_loss, eval_perplexity, eval_accuracy, eval_f1, eval_precision, eval_recall
```

### Generation Metrics

```python
# For text generation
metrics = trainer.evaluate(eval_dataset=eval_dataset)
# Returns: eval_loss, eval_perplexity, task_type, qualitative_samples and, for the
# sft task type, quality metrics such as eval_rouge1, eval_rouge2, eval_rougeL and eval_bleu
```

### RL Metrics

#### DPO Metrics

```python
metrics = [
    "reward_margin",       # Difference between chosen/rejected rewards
    "preference_accuracy", # How often model prefers chosen
    "win_rate",           # % matching human preferences
    "kl_divergence",      # KL from reference (needs reference_model_path)
    "log_ratio",          # Log probability ratio
    "implicit_reward",    # Implicit reward signal
    "calibration"         # Calibration score
]
```

#### PPO Metrics

```python
metrics = [
    "perplexity",        # Language modeling quality
    "reward_accuracy",   # Alignment with reward model
    "policy_entropy"     # Policy output diversity
]
```

#### RL Metrics

```python
metrics = [
    "kl_divergence",     # KL divergence from reference
    "reward_accuracy",   # Reward model alignment
    "policy_entropy"     # Output diversity
]
```

### Custom Metrics

```python
from aligntune.eval.core import EvalTask, TaskCategory

task = EvalTask(
    name="custom_task",
    category=TaskCategory.TEXT_GENERATION,
    description="My custom task",
    dataset_name="your/dataset",
    metrics=[],  # names registered with EvalRegistry.register_metric
    # Each function takes (predictions, targets); its score is reported as
    # custom_<function name>
    custom_metrics=[your_custom_metric_function]
)
```

## Evaluation Configuration

### Training Evaluation Config

```python
trainer = create_sft_trainer(
    model_name="microsoft/DialoGPT-medium",
    dataset_name="tatsu-lab/alpaca",
    # Evaluation settings
    val_split_ratio=0.1,            # Hold out a validation split to evaluate on
    eval_interval=100,              # Evaluate every N steps
    save_interval=500,              # Save every N steps
    load_best_model_at_end=True,   # Load best model
    metric_for_best_model="eval_loss",  # Metric to track
    greater_is_better=False         # Lower is better for loss
)
```

### Standalone Evaluation Config

```python
from aligntune.eval.core import EvalConfig, EvalType, TaskCategory

config = EvalConfig(
    eval_type=EvalType.STANDALONE,
    task_categories=[TaskCategory.TEXT_GENERATION],
    metrics=["accuracy", "f1", "bleu", "rouge"],
    batch_size=32,
    max_samples=1000,
    device="auto",
    precision="bf16",
    output_dir="./eval_results",
    save_predictions=True,
    save_metrics=True
)
```

### RL Evaluation Config

```python
from aligntune.eval.runner import EvalConfig, run_eval

config = EvalConfig(
    # Model configuration
    model_path="./model",
    output_dir="./eval_results",
    device="cuda",
    
    # Task configuration
    task_type="dpo",              # Evaluation task: dpo, ppo, grpo, text, math, code
    data_task_type="dpo",         # Data schema: dpo, sft, grpo
    
    # Metrics
    metrics=["reward_margin", "win_rate"],
    reference_model_path=None,    # Reference model (for KL)
    reward_model=None,            # Reward model (optional)
    
    # Dataset
    dataset_name="dataset_name",
    dataset_config=None,
    split="test",
    max_samples=100,
    
    # Generation
    max_length=2048,              # Context window
    max_new_tokens=512,           # Generation length
    temperature=0.0,              # Sampling temperature
    batch_size=8,
    
    # Model loading
    use_lora=False,
    base_model=None,
    use_unsloth=False,
    use_vllm=False,
    precision="bf16",
    
    # Advanced
    column_mapping=None,
    trust_remote_code=True
)

results = run_eval(config)
```

## Task Type Reference

Supported `task_type` values for evaluation:

| Task Type | Description | Default Metrics | Data Schema |
|-----------|-------------|----------------|-------------|
| `"text"` | Text generation | perplexity, rouge, bleu | sft |
| `"math"` | Math problems | perplexity, rouge, bleu | sft |
| `"code"` | Code generation | pass_at_k, kl_divergence, reward_accuracy, policy_entropy | code |
| `"dpo"` | DPO models | perplexity, accuracy, kl_divergence, reward_accuracy, policy_entropy | dpo |
| `"ppo"` | PPO models | perplexity, accuracy, kl_divergence, reward_accuracy, policy_entropy | grpo |
| `"grpo"` | GRPO models | perplexity, accuracy, kl_divergence, reward_accuracy, policy_entropy | grpo |
| `"generic"` | Generic evaluation | perplexity, rouge, bleu | sft |

The default metrics apply when `metrics` is not set. The Data Schema column is what `data_task_type`
is inferred as when it is not set. The default metrics also depend on the data schema: an `sft`
schema always gives perplexity, rouge and bleu. Name the metrics you want in `metrics`: `math_accuracy`
and the DPO metrics (`reward_margin`, `preference_accuracy`, `win_rate`) are not in any default set.

**Note**: `task_type` picks the default metrics and `data_task_type` the data schema, and they are
separate settings. DPO metrics need the preference pairs (`chosen` and `rejected`), so set
`data_task_type="dpo"` to evaluate a DPO model.

## Complete Examples

### SFT Evaluation

```python
from aligntune.core.backend_factory import create_sft_trainer
from datasets import load_dataset

# Create trainer
trainer = create_sft_trainer(
    model_name="microsoft/DialoGPT-medium",
    dataset_name="tatsu-lab/alpaca",
    backend="trl",
    num_epochs=3,
    val_split_ratio=0.1,
    eval_interval=100
)

# Train
trainer.train()

# Evaluate on a dataset of your own (used for the quality metrics)
test_dataset = load_dataset("tatsu-lab/alpaca", split="train[:100]")
metrics = trainer.evaluate(eval_dataset=test_dataset)
print(f"Test metrics: {metrics}")

# Zero-shot evaluation
prompts = ["What is AI?", "Explain machine learning"]
results = trainer.generate_samples(custom_prompts=prompts)
for result in results:
    print(f"Q: {result['prompt']}\nA: {result['response']}\n")
```

### RL Evaluation

```python
from aligntune.core.backend_factory import create_rl_trainer
from aligntune.eval.runner import EvalConfig, run_eval

MODEL_NAME = "microsoft/phi-2"
DATASET = "Anthropic/hh-rlhf"
OUTPUT_DIR = "./output/dpo_phi2"

# Train DPO model
trainer = create_rl_trainer(
    model_name=MODEL_NAME,
    dataset_name=DATASET,
    algorithm="dpo",
    backend="trl",
    output_dir=OUTPUT_DIR,
    num_epochs=1,
    use_lora=True
)
trainer.train()
trained_path = trainer.save_model()

# Evaluate base model
base_config = EvalConfig(
    model_path=MODEL_NAME,
    output_dir=f"{OUTPUT_DIR}/eval_base",
    task_type="dpo",
    data_task_type="dpo",
    metrics=["reward_margin", "preference_accuracy", "win_rate"],
    dataset_name=DATASET,
    split="test",
    max_samples=100,
    use_lora=False,
    use_unsloth=True
)
base_results = run_eval(base_config, trainer.dataset_dict)

# Evaluate trained model
trained_config = EvalConfig(
    model_path=trained_path,
    output_dir=f"{OUTPUT_DIR}/eval_trained",
    task_type="dpo",
    data_task_type="dpo",
    metrics=["reward_margin", "preference_accuracy", "win_rate"],
    reference_model_path=MODEL_NAME,
    dataset_name=DATASET,
    split="test",
    max_samples=100,
    use_lora=True,
    base_model=MODEL_NAME,
    use_unsloth=True
)
trained_results = run_eval(trained_config, trainer.dataset_dict)

# Print comparison
print(f"\nBase Model:")
print(f"  Win Rate: {base_results.get('win_rate', 0.0):.2%}")
print(f"\nTrained Model:")
print(f"  Win Rate: {trained_results.get('win_rate', 0.0):.2%}")
print(f"\nImprovement: {trained_results['win_rate'] - base_results['win_rate']:.2%}")
```

### Benchmark Evaluation

```python
from aligntune.eval.lm_eval_integration import LMEvalConfig, LMEvalRunner, get_lm_eval_task

runner = LMEvalRunner(LMEvalConfig(
    model_name="your-model-name",
    batch_size=1,
    limit=100  # Limit samples per task
))

# Run multiple benchmarks
tasks = [get_lm_eval_task(name) for name in [
    "hellaswag",       # Commonsense reasoning
    "arc_challenge",   # Science questions
    "mmlu",            # Multitask language understanding
    "truthfulqa"       # Truthful question answering
]]
results = runner.evaluate_tasks(tasks)

# Print results
for result in results:
    print(f"{result.task_name}: {result.metrics}")
```

### Custom Task Evaluation

```python
from aligntune.eval.core import (
    EvalConfig, EvalRegistry, EvalRunner, EvalTask, EvalType, TaskCategory
)

# A metric is a function of (predictions, targets) that returns a number
def exact_match(predictions, targets):
    return sum(p == t for p, t in zip(predictions, targets)) / len(targets)

EvalRegistry.register_metric("exact_match", exact_match)

# Create custom tasks (the split is "test" when dataset_config is set, else "validation")
tasks = [
    EvalTask(
        name="sentiment_analysis",
        category=TaskCategory.SENTIMENT_ANALYSIS,
        description="IMDB sentiment analysis",
        dataset_name="imdb",
        dataset_config="plain_text",
        input_column="text",
        target_column="label",
        metrics=["exact_match"]
    )
]

# Run evaluation (model and tokenizer are already loaded)
runner = EvalRunner(EvalConfig(
    eval_type=EvalType.CUSTOM,
    task_categories=[TaskCategory.SENTIMENT_ANALYSIS]
))

# Print results
for task in tasks:
    result = runner.evaluate_task(task, model, tokenizer)
    print(f"{result.task_name}: {result.metrics}")
```

## Best Practices

### 1. Evaluation During Training

- Set appropriate `eval_interval` (100-500 steps)
- Use validation split for evaluation
- Track best model with `load_best_model_at_end`

### 2. Comprehensive Evaluation

- Evaluate on multiple metrics
- Use both automatic and manual evaluation
- Test on diverse datasets

### 3. Zero-Shot Evaluation

- Test on unseen prompts
- Evaluate qualitative samples
- Check for common failure modes

### 4. Benchmark Evaluation

- Use standard benchmarks for comparison
- Run multiple benchmarks
- Document results for reproducibility

### 5. Custom Evaluation

- Create task-specific evaluation
- Use domain-specific metrics
- Validate on real-world data

### 6. RL Evaluation

- Always compare base and trained models
- Use consistent evaluation settings
- Use greedy decoding (temperature=0.0) for deterministic results
- Reuse dataset_dict when possible
- Set data_task_type="dpo" when evaluating DPO models

## Troubleshooting

### Evaluation Too Slow

```python
# evaluate() takes no batch size or sample limit: set them when creating the trainer
trainer = create_sft_trainer(
    model_name="microsoft/DialoGPT-medium",
    dataset_name="tatsu-lab/alpaca",
    eval_batch_size=4,                    # Per-device batch size for evaluation
    max_samples_for_quality_metrics=20,   # Quality metrics on fewer samples (default 50)
    compute_rouge=False                   # Or skip a metric
)
```

### Out of Memory

```python
# Use smaller batch size
config = EvalConfig(
    model_path="./output/model",
    output_dir="./eval_results",
    batch_size=8,      # Smaller batch
    max_samples=100,   # Limit samples
    precision="fp16"   # Lower precision
)
```

### Missing Metrics

```python
# EvalRunner computes only the metrics registered with EvalRegistry.register_metric;
# any other name is skipped with an "Unknown metric" warning
EvalRegistry.register_metric("exact_match", exact_match)
task = EvalTask(
    name="my_task",
    category=TaskCategory.TEXT_CLASSIFICATION,
    description="My task",
    dataset_name="your/dataset",
    metrics=["exact_match"]
)
```

### RL Evaluation Issues

```python
# Missing required columns for DPO
# Fix: set the data schema to dpo, so the rows carry chosen and rejected
config = EvalConfig(
    model_path="./model",
    output_dir="./eval_results",
    task_type="dpo",
    data_task_type="dpo"
)

# KL divergence requires reference model
config = EvalConfig(
    model_path="./model",
    output_dir="./eval_results",
    metrics=["kl_divergence"],
    reference_model_path="microsoft/phi-2"
)

# LoRA adapter not loading
config = EvalConfig(
    model_path="./lora_adapter",
    output_dir="./eval_results",
    use_lora=True,
    base_model="microsoft/phi-2"
)
```

## Next Steps

- [SFT Guide](sft.md) - SFT training and evaluation
- [RL Guide](rl.md) - RL training and evaluation
- [Model Management](model-management.md) - Model saving and loading

## Additional Resources

- [API Reference](../api-reference/core.md) - API documentation
- [Examples](../examples/sft.md) - Code examples
- [Evaluation System](../api-reference/core.md) - Detailed system docs