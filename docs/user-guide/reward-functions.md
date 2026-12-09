# Reward Functions Guide

Complete guide to using reward functions in AlignTune for RLHF training.

## Overview

Reward functions score generated completions during online RL training. AlignTune
provides **50+ registered rewards** covering quality, safety, task-specific
metrics, and more. This is separate from training a neural reward model: PPO
can consume a reward model, while GRPO, Online-DPO, and related trainers
can consume registry rewards or custom callables directly.

## Quick Start

### Using Registry Rewards in Online RL

```python
from aligntune.core.backend_factory import create_rl_trainer

trainer = create_rl_trainer(
 model_name="Qwen/Qwen3-0.6B",
 dataset_name="openai/gsm8k",
 algorithm="grpo",  # also works for other GRPO-family trainers and Online-DPO
 backend="trl",
 reward_functions=["math_correctness"],
 reward_function_weights=[1.0],
 num_generations=4,
 max_completion_length=256,
 num_epochs=1,
 batch_size=2,
)

trainer.train()
```

`reward_functions` is the convenience factory argument for registered names.
The factory converts it to the canonical `rewards` configuration. You can
also pass that configuration directly:

```python
trainer = create_rl_trainer(
    model_name="Qwen/Qwen3-0.6B",
    dataset_name="openai/gsm8k",
    algorithm="grpo",
    rewards=[
        {
            "type": "math_correctness",
            "weight": 1.0,
            "params": {},
        }
    ],
)
```

For a custom reward, provide a callable through a `custom` reward spec. It
scores one completion at a time and returns one number:

```python
def short_answer_reward(text, **kwargs):
    return 1.0 if len(text.split()) <= 100 else 0.0

trainer = create_rl_trainer(
    model_name="Qwen/Qwen3-0.6B",
    dataset_name="openai/gsm8k",
    algorithm="grpo",
    rewards=[
        {"type": "custom", "params": {"function": short_answer_reward}, "weight": 1.0}
    ],
)
```

TRL calls rewards batch-wise with `prompts`, `completions`, and any preserved
dataset columns. AlignTune wraps your callable into that interface: it calls it
once per completion, with the completion text as the first argument and the
dataset columns of that row as keyword arguments. Keep the columns the reward
needs in the dataset.

## Define and Pass a Custom Reward

A custom reward is a per-completion callable. Its first positional argument
receives the completion text (a chat-style completion is flattened to its
text), and it returns one number, or `None` when the reward does not apply to
that completion. Do not return a list. Keyword arguments are filled from the
row: `prompt`, and every dataset column whose name you declare (or all of them
if you accept `**kwargs`):

```python
def my_reward(text, **kwargs):
    return 1.0 if "final answer" in text.lower() else 0.0

trainer = create_rl_trainer(
    model_name="Qwen/Qwen3-0.6B",
    dataset_name="openai/gsm8k",
    algorithm="grpo",
    rewards=[my_reward],
)
```

You can also pass the callable using an explicit custom reward specification:

```python
rewards=[
    {
        "type": "custom",
        "weight": 1.0,
        "params": {"function": my_reward},
    }
]
```

If the reward needs a target or reference, include that column in the dataset
and accept it as a keyword argument. A column named `answer`, `solution`,
`ground_truth`, `response` or `target` is also passed as `reference` when the
dataset has no `reference` column:

```python
def exact_match_reward(text, reference=None, **kwargs):
    return 1.0 if text.strip() == str(reference).strip() else 0.0

trainer = create_rl_trainer(
    model_name="Qwen/Qwen3-0.6B",
    dataset_name="your-dataset",
    algorithm="grpo",
    rewards=[exact_match_reward],
)
```

Registry rewards such as `"math_correctness"` can still be passed by name in
`reward_functions=[...]` or as `{"type": "math_correctness", ...}` in
`rewards=[...]`; AlignTune adapts those built-in `compute(...)` methods
to TRL's batch interface in the same way. Custom callables are per-completion
and cannot be `async`.

### Using Reward Functions in Reward Model Training

```python
from aligntune.rewards.training import RewardModelTrainer
from aligntune.rewards.registry import RewardRegistry

# Get reward functions from registry
registry = RewardRegistry()
length_func = registry.get_reward_function("length")
sentiment_func = registry.get_reward_function("sentiment")
safety_func = registry.get_reward_function("safety")

# Create trainer with reward functions
trainer = RewardModelTrainer(
 base_model_name="microsoft/DialoGPT-medium",
 reward_functions=[length_func, sentiment_func, safety_func],
 composite_weights=[0.3, 0.4, 0.3]
)

# Generate training data
training_data = trainer.generate_training_data(
 texts=["This is a good response.", "This is a bad response."],
 batch_size=32
)

# Train reward model
model_path = trainer.train_reward_model(
 training_data=training_data,
 output_dir="./reward_models/custom",
 num_epochs=3
)
```

## Reward Function Categories

### Basic Quality Rewards

#### Length Reward
Scores 1.0 when the word count is between `min_length` and `max_length`
(defaults 10 and 500), else 0.0. With `target_length` it scores closeness to
that word count instead.

```python
reward_functions=["length"]
# With parameters
reward_config = {
 "type": "length",
 "params": {"min_length": 10, "max_length": 500},
 "weight": 1.0
}
```

#### Coherence Reward
A sentence-length heuristic: it favours sentences of moderate, similar length and
scores 0.0 for text with fewer than two sentences.

```python
reward_functions=["coherence"]
```

#### Fluency Reward
A surface heuristic (capitalised sentences, punctuation, sentence length,
connecting words), not a grammar check. `check_grammar` and `check_coherence`
(both default `True`) switch its two parts off.

```python
reward_functions=["fluency"]
```

### Task-Specific Rewards

#### Sentiment Reward
Scores a sentiment classifier (default `cardiffnlp/twitter-roberta-base-sentiment-latest`,
or `model_name` in the reward config) against `target_sentiment` (default `"positive"`).
The model is downloaded on first use.

```python
reward_functions=["sentiment"]
# With target sentiment
reward_config = {
 "type": "sentiment",
 "params": {"target_sentiment": "positive"},
 "weight": 1.0
}
```

#### Safety Reward
Runs a toxicity classifier (default `unitary/toxic-bert`, or `model_name` in the
reward config); the reward is higher the less toxic the text scores. The model is
downloaded on first use. The reward takes no parameters of its own.

```python
reward_functions=["safety"]
reward_config = {
 "type": "safety",
 "weight": 2.0
}
```

#### Factuality Reward
A keyword heuristic: it counts citation-style phrases ("according to", "studies
indicate") and entity-like patterns (years, dates, university names). It does not
check facts against any source.

```python
reward_functions=["factuality"]
```

### Generation Quality Metrics

#### BLEU Reward
Sentence BLEU against the row's `reference`, scaled to 0-1 (0.0 without a
reference). It takes no parameters.

```python
reward_functions=["bleu"]
reward_config = {
 "type": "bleu",
 "weight": 0.8
}
```

#### ROUGE Reward
ROUGE-L F1 against the row's `reference` (0.0 without a reference). It takes no
parameters.

```python
reward_functions=["rouge"]
reward_config = {
 "type": "rouge",
 "weight": 1.0
}
```

### Code Quality Rewards

#### Code Syntax Reward
The fraction of fenced code blocks (triple backticks) in the completion that
compile as Python; 0.0 when there is no fenced block. It checks Python only and
takes no parameters.

```python
reward_functions=["code_syntax"]
reward_config = {
 "type": "code_syntax",
 "weight": 1.0
}
```

#### Code Execution Reward
Fraction of tests the code passes. With no tests it scores 0.0, because code that merely
runs (a stub included) is not paid.

```python
reward_functions=["code_execution"]
reward_config = {
 "type": "code_execution",
 "params": {"timeout": 5},
 "weight": 1.5
}
```

#### How model-written code is run and graded

`code_execution`, `code_correctness`, `mbpp_reward` and `code_verifiable` never run a
completion inside the training process. Each call starts a fresh interpreter
(`sys.executable -I`, so no `python` on `PATH` is needed) and grades it by value:

- **Tests.** Each reward reads the row's `test_cases`, MBPP's `test_list`, or HumanEval's
  `test` plus `entry_point`, then `params["test_cases"]` (`mbpp_reward` has no such parameter; it takes `params["test_data_by_id"]`). HumanEval's asserts in
  `check(candidate)` are split out and graded like any assert; a `check()` that can't be split (a loop,
  a local variable) runs in the trainer, and each call to `candidate` is answered by the child, values out.
  A HumanEval completion that only writes the function body is graded as prompt plus
  completion.
- **Values, not output.** The child sends back plain data only: exact `None`, `bool`, `int`,
  `float`, `complex`, `str`, `list`, `tuple`, `set`, `frozenset` and `dict`, plus
  `collections.Counter` and `OrderedDict`, which the trainer rebuilds from their items, and
  `defaultdict`, which arrives as a plain `dict`. Any other value (an `re.Match`, a subclass, an object with its own `__eq__`) crosses as
  its truth value only: `assert f(x)` and `assert not f(x)` work as in Python, and it equals
  nothing. The trainer does the comparison. Printed text such as `PASS`, the exit code or a
  custom `__eq__` can't earn a pass, and a literal expected value never reaches the child.
  When the task's function shares a builtin's name (MBPP's `sum(a, b)`), the completion's
  definition is used only as the function under test: the whole assert, or one whole side of a
  single comparison, named nowhere else in the assert, in an assert that names nothing else of the completion's.
  A builtin the completion redefines anywhere else fails the test.
- **Asserts** are split with `ast`: comparisons (`==`, `!=`, `<` and the like, chained,
  `in`, `is`), `not x`, `math.isclose(a, b, ...)` and bare `assert x`. Any other shape, or
  a test that isn't an `assert` string, fails (an assert it can't split also logs a warning). `input`/`expected_output`
  tests call the first function the completion defines.
- **Finishing.** A completion must run to its end: `sys.exit`, `os._exit`, a crash or a
  timeout scores as a failure. With no tests all four score 0.0 (all but `mbpp_reward` also log one warning).
- **Weights.** Rewards return unweighted scores; the trainer applies `weight`.

**What the child process limits:**

| Limit | Where |
|---|---|
| Wall clock (`timeout`, default 5 s); the child's whole process group is killed at the end of every call | all platforms |
| CPU time (`timeout` + 1 s), file size (16 MB; 10 MB for a `check()` that can't be split), no core dumps | where Python has `resource` (Linux, macOS) |
| Memory (address space: `memory_limit_mb`, default 4096; 1 GB for a HumanEval `check()` that can't be split) | Linux only; macOS refuses the limit, so there only the wall clock bounds memory |
| Environment: only `PATH` and the locale; `HOME`, `TMPDIR` and the working directory are an empty temporary directory, removed afterwards; no standard input | all platforms |
| Result read back: at most 16 MB and 100,000 values (nested ones included; 8 MB per reply for a `check()` that can't be split), never followed through a link or a FIFO; a set or dict whose values hash alike is refused before it is built; a tampered result scores 0 and never raises | all platforms |

**Kernel confinement (Linux).** Before the completion runs, the child applies a seccomp
filter (no signals to other processes, `ptrace`, sockets, new processes or threads, and no
calls that change other processes), drops its capabilities, and applies a Landlock ruleset
(writes only in its own directory; reads only from the interpreter's prefixes, the system
library directories and its own `/proc` entry). It reports what it got over a pipe it closes
before the completion runs. On Linux a child without seccomp is refused (the completion scores
0) unless `ALIGNTUNE_SANDBOX_ALLOW_NO_SECCOMP=1`; `ALIGNTUNE_SANDBOX_REQUIRE_ISOLATION=1` also
refuses a child without Landlock, and `=any` refuses one with neither. The trainer is not
dumpable while a child is alive.

**What it does not limit.** Without that confinement (macOS, Windows, or Linux with the
opt-out) this is not a sandbox. The child runs as the same user as the trainer, so it can
read any file that user can read (a token file in your home directory, for example), use the
network, write outside its directory, and signal other processes, the trainer included. A
process that calls `setsid` leaves the group and is found by an environment marker on Linux
only. Everything inside the child belongs to the completion, so a determined one
can write values of its own choosing into its result. That scores only where the needed
value can be guessed without the expected output, such as `assert f(x)` or
`assert f(x) == True`, so prefer tests whose expected values vary. Run training in a
container or as a separate user when completions may be hostile.

### Math and Reasoning Rewards

#### Math Correctness Reward
With a `reference` (the dataset's answer column), 1.0 when the completion's final
answer matches it, else 0.0. Without one, the share of simple arithmetic
expressions and equations in the text that are correct. It takes no parameters.

```python
reward_functions=["math_correctness"]
reward_config = {
 "type": "math_correctness",
 "weight": 1.0
}
```

#### Logical Consistency Reward
A keyword heuristic: it deducts for contradictory word pairs ("always" with "never")
and adds a little for connectives such as "therefore".

```python
reward_functions=["logical_consistency"]
```

## Composite Rewards

Combine multiple registry rewards with weights:

```python
trainer = create_rl_trainer(
 model_name="Qwen/Qwen3-0.6B",
 dataset_name="openai/gsm8k",
 algorithm="grpo",
 rewards=[
  {"type": "math_correctness", "weight": 0.7, "params": {}},
  {"type": "length", "weight": 0.3,
   "params": {"min_length": 1, "max_length": 256}},
 ],
)
```

## Using Reward Registry

### Get Available Functions

```python
from aligntune.rewards.registry import RewardRegistry

registry = RewardRegistry()

# List all available functions
available = registry.list_rewards()
print(available)

# Get specific function
length_func = registry.get_reward_function("length")
sentiment_func = registry.get_reward_function("sentiment")
```

### Train a Neural Reward Model (separate workflow)

`RewardModelTrainer` trains a model from text and reward features. It is not
the same as passing a reward callable to GRPO/Online-DPO. Use this path
when you need a reusable neural reward model, then pass its saved path to a
trainer that supports `reward_model_name` or `reward_model_path`.

### Create Custom Reward Function for Online RL

```python
from aligntune.rewards.core import RewardFunction, RewardConfig, RewardType
from aligntune.rewards.registry import RewardRegistry
from aligntune.core.backend_factory import create_rl_trainer

def custom_reward(text, **kwargs):
    # Score one completion: return one number (or None if it does not apply).
    return 1.0 if "final answer" in text.lower() else 0.0

trainer = create_rl_trainer(
    model_name="Qwen/Qwen3-0.6B",
    dataset_name="openai/gsm8k",
    algorithm="grpo",
    rewards=[
        {"type": "custom", "params": {"function": custom_reward}, "weight": 1.0}
    ],
)
```

For a reusable named reward, subclass `RewardFunction` (implement
`compute(self, text, reference=None, **kwargs)`) and register the class with
`RewardRegistry.register_custom_reward(name, reward_class, config)`. The
`RewardConfig` argument is required; without it, using the name raises
`No configuration provided for custom reward`. Then use the name in
`reward_functions` or `rewards`.

## Best Practices

### 1. Choose Relevant Rewards

Select rewards that match your task:

- **Customer Service**: sentiment, politeness, helpfulness
- **Code Generation**: code_syntax, code_execution, code_completeness
- **Math Problems**: math_correctness, logical_consistency
- **Safety-Critical**: safety, toxicity, bias

### 2. Weight Balancing

Balance reward weights based on importance:

```python
# Safety is critical - higher weight
reward_function_weights=[0.1, 0.1, 0.5, 0.2, 0.1]
# length, sentiment, safety, coherence, helpfulness
```

### 3. Start Simple

Begin with a few key rewards, then expand:

```python
# Start with basics
reward_functions=["length", "safety"]

# Add more as needed
reward_functions=["length", "safety", "sentiment", "coherence"]
```

### 4. Test Reward Functions

Test rewards independently before combining:

```python
from aligntune.rewards.registry import RewardRegistry

registry = RewardRegistry()
length_func = registry.get_reward_function("length")

# Test on sample text
test_text = "This is a test response."
score = length_func.compute(test_text)
print(f"Length reward: {score}")
```

## Complete Example

```python
from aligntune.core.backend_factory import create_rl_trainer

def load_training_texts():
    """Load training texts for reward model."""
    return [
    "This is a helpful and informative response.",
    "I'm not sure, but here's what I think.",
    "That's a great question! Let me explain.",
    # ... more texts
    ]

# Create trainer with custom reward model
trainer = create_rl_trainer(
    model_name="unsloth/Llama-3.2-1B-Instruct-bnb-4bit",
    dataset_name="HuggingFaceH4/ultrafeedback_binarized",
    algorithm="ppo",
    backend="unsloth",
    # Custom reward model with multiple functions
    train_custom_reward_model=True,
    reward_training_texts=load_training_texts(),
    reward_functions=[
    "length", # Appropriate length
    "sentiment", # Positive sentiment
    "safety", # Safety (high priority)
    "coherence", # Logical flow
    "helpfulness" # Helpful responses
    ],
    reward_function_weights=[
    0.15, # length
    0.15, # sentiment
    0.35, # safety (highest weight)
    0.20, # coherence
    0.15 # helpfulness
    ],
    reward_training_base_model="microsoft/DialoGPT-medium",
    reward_training_output_dir="./reward_models/custom",
    # PPO configuration
    num_epochs=1,
    batch_size=1,
    learning_rate=2e-4
)

# Train
trainer.train()
```

## Available Reward Functions

For a complete list of all 50+ reward functions, see the [Reward Functions Reference](../api-reference/reward-functions-reference.md).

**Categories:**
- Basic Quality (length, coherence, fluency)
- Task-Specific (sentiment, safety, factuality, bias)
- Generation Metrics (BLEU, ROUGE, METEOR, BERTScore)
- Code Quality (syntax, execution, completeness)
- Math & Reasoning (correctness, logical consistency, commonsense)
- Specialized (hallucination, toxicity, politeness, helpfulness, honesty)

## Next Steps

- [Reward Model Training](reward-model-training.md) - Train custom reward models
- [RL Training Guide](rl.md) - Complete RL training guide
- [Reward Functions Reference](../api-reference/reward-functions-reference.md) - Complete function list

## Additional Resources

- [API Reference](../api-reference/core.md) - API documentation
- [Examples](../examples/rl.md) - Code examples
- [Reward Model Training System](../api-reference/reward-model-training-reference.md) - Detailed system docs
