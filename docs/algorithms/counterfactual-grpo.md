# Counterfactual GRPO (C-GRPO)

Counterfactual GRPO keeps GRPO's group-relative advantages and changes how the policy-gradient loss is spread over the tokens of each completion, using counterfactual span masking.

## Overview

For each sampled completion, the trainer finds spans in the reasoning (arithmetic steps and sentences, before the final answer), masks each span in turn, and measures how much the model's probability of the remaining reasoning tokens drops. A span whose removal costs more is more important. Importances are mapped to per-token loss weights between `min_weight` and `boost_factor`, the final-answer region gets `answer_weight`, and the weights are multiplied into the per-token loss. With `enable_gradient_conservation` (the default through the factory) the weights are normalized to mean 1, so the gradient is redistributed over tokens rather than scaled up. The reward and the advantages are the ones GRPO computes; only the per-token weighting changes.

### When to use C-GRPO?
- When you train on math (GSM8K-style) or code (MBPP-style) tasks and want the policy-gradient weight concentrated on the reasoning spans that the answer depends on.

## Configuration

To use Counterfactual GRPO, pass `algorithm="counterfact_grpo"` to the factory method:

```python
from aligntune.core.backend_factory import create_rl_trainer

trainer = create_rl_trainer(
    model_name="Qwen/Qwen3-0.6B",
    dataset_name="openai/gsm8k",
    algorithm="counterfact_grpo",
    backend="trl",
    num_epochs=1,
    batch_size=4,
    learning_rate=1e-6,
    num_generations=4,
    max_completion_length=256,
    temperature=0.7,
    top_p=0.95,
    beta=0.005,
    boost_factor=2.0,
    min_weight=0.5,
    max_spans=10,
    answer_weight=1.5,
    weighting_mode="counterfactual",
)

trainer.train()
```

Counterfactual GRPO currently uses its built-in math/code reward path rather
than the normal GRPO reward-function bridge. For GSM8K-style data it extracts
the numeric answer and scores generated completions against it; for MBPP-style
data it executes the generated code against tests. Code is run in a separate child process and graded by the values it returns (see [how model-written code is run and graded](../user-guide/reward-functions.md#how-model-written-code-is-run-and-graded)); printed text and the exit code don't count. The configured
`reward_functions`/`rewards` entries are not used by the active TRL
counterfactual reward calculation, so do not rely on them to replace this
domain-specific scorer.

Use a supported math or code dataset with the answer/test fields needed by the
selected task. A generic conversational preference dataset is not an
equivalent input for this trainer.

The task is chosen from the dataset name (case does not matter): a name containing `mbpp` selects the code task, and one containing `gsm8k` or `math` selects the math task. The code task exists on the TRL backend only: the Unsloth trainer scores numeric answers and treats names containing `gsm8k`, `math` or `metamath` as math datasets.

The counterfactual weighting controls (`boost_factor`, `min_weight`,
`max_spans`, `answer_weight`, and `weighting_mode`) modify the policy-gradient
weights after the built-in reward is computed. `weighting_mode` is one of
`"counterfactual"` (the default), `"random"` (random importances, a control),
`"inverted"` (importances inverted, an ablation) and `"vanilla"` (all tokens
weighted equally, plain GRPO). When it is not given, the older `random_importance`,
`invert_importance` and `method_name="baseline"` options select the mode.

### Configuration Options

This is its own trainer class (a custom subclass of TRL's `GRPOTrainer`), not a subclass of AlignTune's GRPO trainer. It uses
the parameters on the [GRPO page](grpo.md#configuration-parameters) that map to TRL's `GRPOConfig`, with
one different default: `loss_type` is `'dapo'` unless set. Reward-function parameters do not apply (see above). It adds:

--8<-- "docs/PARAMETERS.md:counterfactual-grpo"

## See Also

- [Algorithms Overview](overview.md)
- [Counterfactual GRPO Parameters](../PARAMETERS.md#counterfactual-grpo) - Full parameter reference, including TRL vs. Unsloth backend differences
