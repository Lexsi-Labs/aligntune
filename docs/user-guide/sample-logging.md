# Qualitative Sample Logging

AlignTune can generate qualitative samples when RL training ends, so regressions that metrics miss show up in the logs. The feature is powered by `aligntune.core.rl.sample_logger` and governed by `SampleLoggingConfig`.

## When Samples Are Logged

- Available on the TRL `ppo`, `grpo` and `counterfact_grpo` trainers, on the trainers that reuse the GRPO training loop (`gspo`, `dapo`, `drgrpo`), and on Unsloth PPO, through their calls to `generate_and_log_samples`.
- Samples are generated once, when training ends (the output is labelled `post-train`). `interval_steps` and `percent_of_max_steps` are validated but no trainer reads them, so they do not trigger logging during training.
- Responses and optional reward scores are streamed to both the configured logger and stdout so they appear in notebooks and terminal logs.

## Configuration Fields

`SampleLoggingConfig` lives under the `logging` section of `UnifiedConfig`:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `False` | Master switch for sample generation |
| `prompts` | list[str] | built-in prompt trio | Prompts to feed into `model.generate`; falls back to defaults when empty |
| `interval_steps` | int? | `None` | Accepted but not used: no trainer logs during training |
| `percent_of_max_steps` | float? | `None` | Accepted but not used: no trainer logs during training |
| `num_samples` | int | `3` | How many prompts to evaluate (capped at the number of prompts) |
| `max_new_tokens` | int | `80` | Max tokens per response |
| `temperature` | float | `0.6` | Sampling temperature |
| `top_p` | float | `0.9` | Nucleus sampling parameter |

Validation in `__post_init__` ensures all numeric values are positive and that percentages fall inside `(0, 1]`.

## YAML Example

```yaml
logging:
  output_dir: ./output/ppo_run
  loggers: [tensorboard]
  sample_logging:
    enabled: true
    prompts:
      - "Summarize the core idea of reinforcement learning in two sentences."
      - "Write a concise plan for debugging PPO training instabilities."
    num_samples: 2
    max_new_tokens: 96
    temperature: 0.6
    top_p: 0.95
```

## Python API Example

```python
from aligntune.core.backend_factory import create_rl_trainer

trainer = create_rl_trainer(
 model_name="unsloth/Llama-3.2-1B-Instruct-bnb-4bit",
 dataset_name="Anthropic/hh-rlhf",
 algorithm="ppo",
 backend="unsloth",
 num_epochs=1,
 batch_size=1,
 sample_logging={
 "enabled": True,
 "num_samples": 2,
 "max_new_tokens": 72,
 "temperature": 0.8,
 },
)
trainer.train()
```

Behind the scenes, the backend factory merges the provided dictionary into a `SampleLoggingConfig` instance before passing it to the trainer.

## Reward-Aware Samples

When custom reward functions are registered on the trainer (e.g., PPO with multiple heuristic rewards), each generated response is scored and the per-reward outputs are printed alongside the prompt/response pair:

```
================================================================================
Qualitative samples (post-train) - prompts: 2
[Sample 1/2] Prompt: Summarize the core idea...
[Sample 1/2] Response: ...
[Sample 1/2] Rewards: {'reward_0': 0.81, 'reward_1': 0.42}
================================================================================
```

## Best Practices

- Keep prompts short and deterministic so diffs are easier to read in CI logs.
- Samples are generated once, after training, so keep `num_samples` and `max_new_tokens` small to keep that step short.
- On distributed training setups the samples run on the trainer's primary device; make sure enough GPU memory remains to run generation with the configured `max_new_tokens`.
- Disable qualitative samples on highly resource-constrained runs to avoid extra generation overhead.

For more context on logging knobs, revisit the API docs for `SampleLoggingConfig`.