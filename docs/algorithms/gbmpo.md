# GBMPO (Group-Based Mirror Policy Optimization)

Group-Based Mirror Policy Optimization (GBMPO) keeps the GRPO objective (grouped sampling, group-relative advantages, the clipped policy-gradient loss) and adds an L2 penalty that pulls the policy toward the reference policy.

## Overview

GBMPO subclasses the GRPO trainer and patches its loss. After the GRPO loss is computed (including the `beta` KL term when `beta` is not 0), it adds `l2_coefficient` times the mean, over completion tokens, of the squared difference between the policy's and the reference model's per-token log-probabilities (or probabilities, for the `prob_` variants). No value network is used, and the clipping of the GRPO loss is not replaced.

### When to use GBMPO?
- When you want a stronger, explicit pull toward the reference policy than the `beta` KL term alone, tuned with `gbmpo_l2_coefficient`.

`gbmpo_divergence_type` selects the penalty:

| `divergence_type` | Description |
|---|---|
| `"l2"` | L2 penalty on log-probabilities; `beta=0.0` is allowed |
| `"l2kl"` | L2 penalty on log-probabilities, meant to be used with a nonzero `beta` (the KL term) |
| `"prob_l2"` | L2 penalty on probabilities; `beta=0.0` is allowed |
| `"prob_l2kl"` | L2 penalty on probabilities, meant to be used with a nonzero `beta` |

The `beta` KL term of the GRPO loss applies with every variant whenever `beta` is not 0. The only code difference between the two variants of a pair is how `beta=0.0` is handled (see below). The trainers do not use the `GBMPOConfig` class (a `GRPOConfig` subclass with `divergence_type` and `l2_coefficient` fields, exported from `aligntune.backends.trl.rl.gbmpo`); they read `gbmpo_divergence_type` and `gbmpo_l2_coefficient` from the training config, with `"l2"` and `0.0001` as their own defaults when called without the factory.

## Configuration

To use GBMPO, pass `algorithm="gbmpo"` to the factory method:

```python
from aligntune.core.backend_factory import create_rl_trainer

trainer = create_rl_trainer(
    model_name="Qwen/Qwen3-0.6B",
    dataset_name="Anthropic/hh-rlhf",
    algorithm="gbmpo",
    backend="trl",  # Supported on Unsloth as well
    reward_functions=["length"],
    reward_function_weights=[1.0],
    num_epochs=1,
    batch_size=4,
    learning_rate=1e-6,
    num_generations=4,
    max_completion_length=256,
    temperature=0.7,
    top_p=0.95,
    beta=0.1,
    epsilon=0.2,
    gbmpo_divergence_type="l2",  # "l2", "l2kl", "prob_l2", or "prob_l2kl"
    gbmpo_l2_coefficient=0.0001,
)

trainer.train()
```

`reward_functions` is required because GBMPO uses the same prompt-and-reward
rollout contract as GRPO. It accepts registry names such as
`"math_correctness"` and TRL-compatible Python callables.
`reward_function_weights` optionally supplies one weight per reward. See the
[reward functions guide](../user-guide/reward-functions.md) for registry and
custom-callable examples.

GBMPO expects prompt-oriented data with a `prompt` column. A ground-truth
column such as `reference`, `answer`, or `solution` is only needed by the
selected reward function and is forwarded to it by the data pipeline.

The trainer first computes the parent GRPO loss, then adds the configured L2
divergence penalty using the reference-policy log probabilities. The TRL and
Unsloth implementations both use this same loss-patching flow.

Note: at the `create_rl_trainer()` factory level the kwargs are prefixed
(`gbmpo_divergence_type`, `gbmpo_l2_coefficient`) to avoid clashing with other
algorithms' parameters. If you construct `GBMPOConfig` directly instead of
going through the factory, the unprefixed field names (`divergence_type`,
`l2_coefficient`) are what `GBMPOConfig` itself takes.

When `gbmpo_divergence_type` is omitted, the factory selects `"l2kl"`.
For `"l2"` and `"prob_l2"`, an explicit `beta=0.0` is replaced by `1e-10` (it is not restored afterwards): TRL
computes the reference log-probabilities only when `beta` is not 0, and the L2 term needs them. For `"l2kl"` and
`"prob_l2kl"` with `beta=0.0` there are no reference log-probabilities, so the L2 term is skipped and the loss
is the plain GRPO loss.

## Configuration Parameters

GBMPO subclasses the full GRPO trainer, so it inherits every parameter on the
[GRPO page](grpo.md#configuration-parameters), plus:

--8<-- "docs/PARAMETERS.md:gbmpo"

## See Also

- [Algorithms Overview](overview.md)
- [GRPO Algorithm](grpo.md) - Full inherited parameter reference
