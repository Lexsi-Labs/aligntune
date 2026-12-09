# PACE (Baseline-Optimized Learning Technique)

PACE (Baseline-Optimized Learning Technique) is GRPO with an optional persistent per-prompt baseline and optional curriculum sampling.

## Overview

With `use_baseline_advantages=True`, PACE keeps a running estimate v̂(x) of the success probability of each prompt and uses the advantage `A = r - v̂(x)` in place of GRPO's `A = r - mean(r_group)`. The advantages are then normalized across the batch and clamped to [-5, 5]. After each step the estimates are updated from the rewards of that step. The estimate is a Beta-Bernoulli tracker with exponential forgetting; a reward above 0.5 counts as a success, so the baseline is meant for rewards in [0, 1]. The forgetting rate adapts to how far the batch mean has moved from the estimate (a proxy for how much the policy changed).

### When to use PACE?
- When you want an advantage baseline that persists across steps for each prompt, instead of one recomputed from the current group only.
- When your rewards are in [0, 1] and can be read as success or failure.

## Configuration

To use PACE, pass `algorithm="pace"` to the factory method:

```python
from aligntune.core.backend_factory import create_rl_trainer

trainer = create_rl_trainer(
    model_name="Qwen/Qwen3-0.6B",
    dataset_name="openai/gsm8k",
    algorithm="pace",
    backend="trl",
    reward_functions=["math_correctness"],
    reward_function_weights=[1.0],
    num_epochs=1,
    batch_size=4,
    learning_rate=1e-6,
    num_generations=8,
    max_completion_length=512,
    temperature=0.7,
    top_p=0.95,
    use_baseline_advantages=True,
    baseline_enabled=True,
    curriculum_enabled=False,
)

trainer.train()
```

`reward_functions` is required for a meaningful PACE run. PACE combines the
configured registry rewards or TRL-compatible custom callables, then compares
each prompt's current reward with its learned historical baseline.
`reward_function_weights` optionally supplies one weight per reward. See the
[reward functions guide](../user-guide/reward-functions.md) for registry and
custom-callable examples.

PACE expects prompt-oriented data with a `prompt` column. A ground-truth
column such as `reference`, `answer`, or `solution` is forwarded to rewards
that require it.

`use_baseline_advantages=True` uses the per-prompt baseline for the
advantage calculation, and it is the only setting that updates the baseline table
during training. `baseline_enabled` (or `curriculum_enabled`) creates the table
(warm-started from `baseline_warm_start` when given); the table is saved as
`pace_baseline.pkl` in the output directory after training (the TRL backend also writes `bolt_baseline.pkl` into each checkpoint folder).
`curriculum_enabled` samples prompts with weight proportional to
sqrt(v̂(1 - v̂)) + `curriculum_epsilon`, refreshed every `curriculum_update_freq`
steps. Both are independent optional features, but with
`use_baseline_advantages=False` the table is never updated, so the curriculum
weights stay at their starting values.

### Configuration Options

PACE subclasses the GRPO trainer, so it inherits every parameter on the
[GRPO page](grpo.md#configuration-parameters), plus:

--8<-- "docs/PARAMETERS.md:pace-bolt"

## See Also

- [Algorithms Overview](overview.md)
- [PACE Parameters](../PARAMETERS.md#pace) - Full parameter reference, including TRL vs. Unsloth backend differences
