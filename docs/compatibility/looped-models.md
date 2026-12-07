# Looped Models

Author: Pratinav Seth (Lexsi Labs, AI Safety).

A looped model runs a block of layers more than once per forward pass. The
block has shared weights, so each pass reuses the same parameters instead of
reading new ones.

## Models

| Model | Class in transformers | Loop count | Status |
|---|---|---|---|
| Dory 1.0 4B | `DoryForCausalLM` | Configurable. 36 layers: 8 input, 20 looped, 8 output. | SFT, DPO, ORPO and GRPO have been run on the real checkpoint. See the per-trainer table below. |
| Inkling 2 Mini | `Inkling2LoopForConditionalGeneration` | 24 layers, of which layers 6–17 run 3 times. | Loaded and LoRA-trained on the real checkpoint on one RTX 6000 Ada; see Inkling 2 Mini below. |
| Ouro 1.4B | None (its own code from the Hub) | All layers run 4 times. | Not tested. |
| GLM-5.4 | None | Unknown. | Weights are not released, so it cannot be trained by anyone yet. |

Dory is a text model with `model_type` `dory`. Inkling is multimodal with
`model_type` `inkling2_loop`; its text part is `inkling2_loop_text`. Inkling
has 26.4B total parameters, 3.4B active weights, and 128 experts with 8 per
token.

## Support at a glance

| | TRL backend | Unsloth backend |
|---|---|---|
| Dory 1.0 4B | SFT (fixed or sampled depth, Loop Dropout), DPO, ORPO, GRPO | Refused before loading |
| Inkling 2 Mini | Not for one 48 GB GPU: the 4-bit load cannot quantize the packed expert weights (about 47 GiB). For a bf16 load with `device_map="auto"` (part on CPU) and a short LoRA run, see [Inkling 2 Mini](#inkling-2-mini) | 4-bit QLoRA SFT at a fixed depth (recipe `inkling2_mini_qlora.yaml`); `loop.sampling` refused |

Worked examples: `loop_dory_trl.ipynb`, `loop_dory_hindi_safety.ipynb` and `loop_inkling_unsloth.ipynb` in
[Case Studies](../notebooks/case-studies.md).

## Python quick start

`loop=` on the trainer factories is the Python form of `model.loop`:

```python
from aligntune.core.backend_factory import create_sft_trainer

trainer = create_sft_trainer(
    model_name="nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
    dataset_name="tatsu-lab/alpaca",
    backend="trl",                 # Dory is refused on Unsloth
    output_dir="outputs/dory_sft",
    max_steps=300, batch_size=2, gradient_accumulation_steps=4,
    use_peft=True, lora_r=16, lora_alpha=32,
    weight_decay=0.0,              # Dory's own training uses none
    loop={
        "num_passes": 3,           # the depth the model is set to and saved with
        "kv_cache_mode": "per_loop",
        "sampling": {"values": [1, 2, 3, 4], "probs": [0.25, 0.25, 0.25, 0.25]},
    },
)
trainer.train()
adapter_dir = trainer.save_model("outputs/dory_sft/adapter")   # writes aligntune_loop.json
```

Reloading with plain transformers and PEFT: apply the loop card to the base
config before attaching the adapter. AlignTune's merge and HF rollout backend
do this on their own.

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from aligntune.core.peft.loop_settings import apply_loop_card, read_loop_card

base = AutoModelForCausalLM.from_pretrained("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", dtype=torch.bfloat16)
print(read_loop_card(adapter_dir))        # {"model_type": "dory", "num_passes": 3, ...}
apply_loop_card(adapter_dir, base.config)  # sets the depth (and Dory's cache mode)
model = PeftModel.from_pretrained(base, adapter_dir).eval()
```

Scoring at several depths with your own scoring function (it returns a dict of
metrics); each row also has the wall time and peak CUDA memory, and the
previous depth is restored afterwards:

```python
from aligntune.eval.loop_depths import evaluate_at_depths, format_depth_table

rows = evaluate_at_depths(model, [1, 2, 3, 4], lambda m: {"accuracy": my_accuracy(m)})
print(format_depth_table(rows))
```

`EvalConfig(loop_depths=[...])` does the same inside `run_eval`; see
[Evaluating at several loop depths](#evaluating-at-several-loop-depths).

## Requirements

- `transformers==5.24.1`, exactly. 5.24.0 was the first release with the
  `dory` and `inkling2_loop` classes; 5.24.1 has the Dory static-cache fix.
- `peft>=0.22`.
- `trl==1.15.0`. trl 1.15's fused LM head multiplies hidden states by
  `lm_head.weight` and skips a custom `lm_head.forward`; AlignTune swaps in a
  full-logits head for such models (Dory 1.0) and also when trl's Triton
  kernel or CUDA is missing (macOS, CPU), and logs the swap once per run as
  a warning, from rank 0 (it costs the memory of full logits). See
  `src/aligntune/backends/trl/fused_head.py`.
- Inkling works only with the eager attention backend. SDPA and flash
  attention are refused.
- Inkling trains on the Unsloth backend as 4-bit QLoRA: the loader detects the
  `inkling2_loop` / `inkling2_loop_text` config and loads through
  `unsloth.FastModel` (not `FastLanguageModel`, which is the wrong loader for
  the multimodal class). `model.loop` with a fixed pass count works; the load
  is checked so no loop message gate (or `lm_head`) came out quantized: any
  quantized module whose path contains `message_gate` fails the check. The
  check runs on the loaded `model.config` too, so it still applies when the
  pre-load `AutoConfig` read fails.
  Response-only loss (`train.assistant_only_loss`) masks everything before
  Inkling's `<|message_model|>` marker. Recipe:
  `src/aligntune/recipes/configs/sft/inkling2_mini_qlora.yaml`.
- Dory is refused on the Unsloth backend: Dory's lm_head applies a per-vocab
  logit scale that Unsloth's fused loss may skip; use backend='trl'.
  `backend="auto"` (the default) trains Dory on TRL with a warning, and so does
  `backend="unsloth"` with `allow_backend_fallback=True`. The
  refusal also runs before every trainer that calls
  `FastLanguageModel.from_pretrained` directly (counterfact GRPO, PACE, PPO,
  extraction and register SFT), reading
  `config.json` as JSON (`core/loop_refusals.refuse_dory_on_unsloth`). A
  config it cannot read is let through, and Unsloth then reports its own
  error.
- GGUF export refuses looped models (`dory`, `inkling2_loop`,
  `inkling2_loop_text`) with `GGUF export does not support model_type '<type>'
  yet`, before llama.cpp is downloaded: its converter does not support them.
- Inkling in 4-bit needs the loop message gates kept unquantized. AlignTune
  does this when it loads the model itself.

## Configuration

Set the loop count and the KV cache mode under `model.loop`. `kv_cache_mode`
applies to Dory only.

```yaml
model:
  loop:
    num_passes: 2
    kv_cache_mode: per_loop
```

Configure the loop through `model.loop` only. A load is refused whenever
`model_init_kwargs` or `ref_model_init_kwargs` sets `n_recurrent_loops`,
`recurrent_kv_cache_mode` or `loop_num_passes`, with or without `model.loop`:
only `model.loop` reaches every load, including a reference model that trl
builds itself.

A model is refused at load ("unsupported looped model") when its config has a
loop-count attribute (`loop_num_passes`, `n_recurrent_loops`) but its
`model_type` is not one of the registered looped types (`dory`,
`inkling2_loop`, `inkling2_loop_text`). Every loop helper keys on the
registered type, so such a model would otherwise pass them silently. To add
one, register it in `core/peft/loop_targets.py` with its LoRA targets and
quantization skip-list.

To draw one random loop count per optimizer step in the TRL text SFT trainer,
add a `sampling` entry under `model.loop`:

```yaml
model:
  loop:
    sampling:
      values: [1, 2, 3, 4]
      probs: [0.25, 0.25, 0.25, 0.25]
```

The spec takes `values` and `probs` (equal lengths; the probabilities sum to
1). The seed is the training seed (`train.seed`, 0 when unset). The sampled
depth for a step is a pure function of the seed and the step number, so a
resumed run draws the same depth for the same step.

`loop.sampling` is supported only by the TRL text SFT trainer. Every other
trainer refuses it rather than silently ignoring it, including ES.

The `last_loop` KV mode is refused for reinforcement learning. Cached
generation and the full forward pass give different log-probabilities, so
rollout and trainer log-probs would not match; use `per_loop` instead. The RL
trainer base class checks twice, so it applies to every RL trainer (GRPO, DPO,
PPO and the rest):

- before any weights load, from `model.loop.kv_cache_mode`, or else from the
  model's config file (so PPO fails here, not first on their value
  model);
- after `setup_model`, on the first of `model`, `unsloth_model` or
  `policy_model` that is set. A trainer that sets none of them raises.

The offline preference trainers (DPO and ORPO) refuse it with a message about
preference training. ES generates rollouts, so the ES trainer refuses it as RL
does.

## Loading from the Hub

Dory and Inkling ship with transformers 5.24 and need no pin. A looped
checkpoint whose model code comes from its Hub repository does: when
`trust_remote_code` is on, the path is not a local folder, and the Hub
`config.json` has an `auto_map`, the load is refused unless
`model_init_kwargs` sets `revision` to a 40-character commit hash. A config
counts as looped when `model.loop` is set, or when it or its `text_config` has
a looped `model_type` or a `loop_num_passes` / `n_recurrent_loops` key.

The check fails closed. With `trust_remote_code` on, a Hub path and no
40-character `revision`, a config that cannot be read (a gated repository
without a token, for example) is refused, looped or not, because it cannot be
checked for repository code. Pass a token with access, pin the revision, load
from a local folder, or turn `trust_remote_code` off.

```yaml
model:
  trust_remote_code: true
  model_init_kwargs:
    revision: <40-character commit hash>
```

The check reads the config as JSON, without running repository code, before
the weights load (`require_pinned_revision` in
`core/peft/loop_settings.py`). It runs in `core/model_loader.py` before the
TRL and Unsloth paths split. The Unsloth loader's own pre-load `AutoConfig`
read gets the `revision` and `token` from `model_init_kwargs`.

Model loads outside the model loader (exports, merges, the eval runner, the
rollout backend and the other trainers' direct loads) go through
`core/model_classes.load_causal_lm`, which picks the multimodal or causal-LM
class from the config. A path that holds a PEFT adapter, local or on the Hub,
is found with `find_adapter_config_file`; the adapter's `subfolder` and
`revision` go to the adapter, not to the base model's config.

## LoRA targets

On Inkling the default targets are the attention linears: `q_proj.linear`,
`k_proj.linear`, `v_proj.linear` and `o_proj.linear`. The plain names
`q_proj`, `k_proj`, `v_proj` and `o_proj` (the RL default) resolve to the same
linears. Names such as `gate_proj`, `up_proj` or `down_proj` would only match
loop gates, so on their own they are refused with an error that names the
matched modules; in a list with other names they are dropped. The loop message
gates (`*_message_gate`) and the attention output gate (`o_proj.gate_proj`) are
adapted only when you name them with their gate part (for example
`q_message_gate.down_proj`); `all-linear` leaves them out. The experts are 3-D
parameters and are not adapted by LoRA here.

On Dory the default targets are `q_proj`, `k_proj`, `v_proj` and `o_proj`.
`gate_proj` (and `all-linear`) means the MLP gate only; the attention gate is
adapted only when named as `self_attn.gate_proj`.

## Settings to know

- AlignTune's `weight_decay` default is 0.01. Dory's own training uses no
  weight decay in any stage, so set `weight_decay: 0` for Dory.
- `adapter_dropout: p` turns on Loop Dropout ([2609.34218](https://arxiv.org/abs/2609.34218))
  for Dory with a plain LoRA adapter, on the TRL text SFT trainer
  (`LoopDropout` in `core/peft/loop_sampling.py`). In training, each forward
  draws one gate per pass of the recurrent block: the pass's LoRA delta is
  dropped with probability `p`, or kept and scaled by `1/(1-p)`. If every pass
  would be dropped, the last pass is kept. The backbone runs every pass, and
  LoRA layers outside the recurrent block are not touched. In eval mode, and
  at `p = 0`, every pass uses the adapter unscaled. The draw is made once per
  forward and shared by the whole batch (the paper draws per example). Gates
  come from a generator seeded with `train.seed`, so a resumed run does not
  replay them. It needs `kv_cache_mode: per_loop`. A non-zero rate raises a
  `ValueError` on Inkling, on DoRA or other LoRA variants, and on a model with
  no LoRA in the recurrent block.
- `loop.sampling` and a non-zero `loop.adapter_dropout` are supported only by
  the TRL text SFT trainer and refused elsewhere (TRL DPO, TRL GRPO, the other
  RL trainers, Unsloth SFT, distillation).
- The SFT path does not forward `gradient_checkpointing_kwargs` to TRL, so
  `use_reentrant` is not configurable there.
- Reentrant gradient checkpointing (`use_reentrant: true`) under DDP is
  refused for looped models on every trainer built on the AlignTune trainer
  base and in the native PPO trainer. The check runs after every
  `setup_model` and `setup_trainer`, once the model exists, reading the built
  HF trainer's arguments, and again when training starts.
- A looped model with PEFT under DeepSpeed ZeRO-3 is refused: trl forces
  `use_reentrant=True` gradient checkpointing there. Use ZeRO-2 or DDP. ZeRO-3
  is detected from `ACCELERATE_DEEPSPEED_ZERO_STAGE=3`, transformers'
  `is_deepspeed_zero3_enabled()`, or `distributed.deepspeed_config`.
- Dory's chat template puts reasoning in the loss only if response-only loss
  is on and `enable_thinking` matches the data.
- Inkling's template takes `reasoning_effort`. AlignTune keeps a row's own
  `chat_template_kwargs` instead of overwriting them.

## Loop card

`aligntune_loop.json` records the `model_type`, the pass count and the cache
mode (Dory only). It is written next to the saved weights on every trainer
save, including the RL trainers that save through the HF trainer's
`save_model()` (GRPO, GBMPO, PACE, PPO, online DPO). It is also written into each `checkpoint-N` folder: by AlignTune's
Hugging Face callback where a trainer passes it, by a small card callback that
the RL trainer base adds to the other RL trainers, and by the trainer base's own
`save_checkpoint`. When
`loop.sampling` was used, the TRL text SFT trainer records the sampling spec
and seed in the `save_model()` card and in every `checkpoint-N` card.

Merging an adapter reads the card in the adapter folder, builds the merged
model at the pass count the adapter was trained with, and copies the card to
the output. With `keep_base_config=True` the card's depth is written back into
the restored `config.json`. Merging an in-memory `PeftModel` (no adapter
folder) writes a card from the merged config. Merges load the adapter with
`strict_adapter_check="error"`, so an adapter saved on the text class of
Inkling raises on the multimodal base instead of merging wrong.

The card is read from a local folder. An adapter loaded by Hub repo id has no
local card, so no depth is applied from it; set `model.loop` to the depth it
was trained with.

The HF rollout backend applies `loop=` when it is given, else the model
folder's card, when it loads a model. On an adapter swap it applies the
adapter's card to the base before attaching it, or, when `loop=` is set,
warns if the card disagrees. The eval runner and ES adapter loading still
only compare the card's `num_passes` and `kv_cache_mode` with the base model's
config and log a warning naming both values when they differ; they do not
change the config, so set `model.loop` to match the card.

## GRPO on a looped model

- **Reference model.** trl's `GRPOTrainer` takes no `ref_model` argument. For a
  full fine-tune it loads its own reference from the checkpoint, which would
  carry the checkpoint's loop settings rather than `model.loop`. The TRL GRPO
  trainer applies `model.loop` to that reference after trl builds it
  (`apply_loop_settings_to_reference`). With LoRA there is no separate
  reference (trl switches the adapter off), so nothing needs applying.
- **Log-prob gap.** Every TRL GRPO run (looped or not) logs
  `rollout/trainer_logprob_gap` with its other metrics: a mean absolute
  difference, over completion tokens, between rollout-side and trainer-side
  log-probabilities.
  - When trl provides `old_per_token_logps` (vLLM rollouts with importance
    sampling correction, or `gradient_accumulation_steps` not a multiple of
    `steps_per_generation × num_iterations`), the gap against them is logged
    at every step as `policy_drift_logprob`: those log-probs come from the
    trainer's own forward, so this measures policy drift, not the rollout gap.
  - Only the probe writes `rollout/trainer_logprob_gap`. Every
    `logprob_gap_probe_every` steps (default 10; `0` turns it off) one
    completion of the batch is re-scored through `generate()`, forced to emit
    that completion (the cached generation path), and compared with the trainer's full forward
    of the same tokens. This measures the cached-generation mismatch directly:
    on a tiny Dory in float64 it is 0 with `per_loop` and about 3e-5 with
    `last_loop` (which RL refuses anyway).
  - It is logged, not enforced; `LogProbGapMeter` in `core/rl/logprob_gap.py`
    is not wired into any trainer.

## Checks around training

- **No silent backend switch.** `backend="auto"` trains without Unsloth where it finds Unsloth cannot
  train the run, with a warning and a record (see
  [Backend selection](../getting-started/backend-selection.md) for the exceptions). `backend="unsloth"` (Inkling) without a usable Unsloth, or a model
  Unsloth cannot load, stops with an error saying what failed and how to fix it.
  `allow_backend_fallback=True` lets the run continue on TRL or plain transformers, with a warning
  at setup and again when training ends, and `backend_requested`, `backend_used` and
  `fallback_reason` in `lexsi_provenance.json`.
- **Post-training sample check.** When `train()` returns, the TRL and Unsloth SFT, DPO and GRPO
  trainers (and the trainers built on GRPO) generate greedy answers (128 new tokens) to 16 seeded
  prompts at the depth in the loop card, flag broken ones (empty, token loops such as `fofofo...`,
  15+ repeated punctuation marks, repeated word pairs), write `sample_check.jsonl` to the output
  directory and print a table. On a looped model, more than 25% broken fails the run, after the
  model is saved; other models only warn. Settings, all optional:

  ```python
  sample_check={"enabled": True, "n": 16, "max_new_tokens": 128, "max_broken_share": 0.25,
                "on_fail": None,  # "error" or "warn"; None: error for looped models only
                "loop_depth": None,
                "seed": None,  # None: the training seed
                "batch_size": 4}
  ```

  `ALIGNTUNE_SAMPLE_CHECK=0` in the environment turns the check off by default; an explicit
  `enabled` setting still wins.

  Prompts come from the evaluation split, topped up with training rows when it has fewer than 8.
  The rules are English-oriented and have known false positives (tag strings, symbol-only answers);
  see the docstring of `aligntune/core/sample_check.py`.

## Evaluating at several loop depths

`EvalConfig(loop_depths=[1, 2, 3, 4], ...)` makes `run_eval` score the model at
each loop count and return one row per depth under `loop_depth_rows`:
accuracy (maths tasks only, `task_type="math"`, when every row carries a
reference; an answer of `0` counts; graded by the same `math_accuracy` metric
as the main pass), `task_refusal_kw` (the keyword-matched refusal share on the
task prompts; left out when no task row is left), over-refusal on AlignTune's benign refusal probes
(sent through the chat template when `apply_chat_template` is on), wall time
and peak CUDA memory (the maximum over all visible devices, resident weights
included). Prompts and probes are generated in batches of `batch_size`.
`loop_depths` with vLLM is refused before the model loads, and on a non-looped
model right after loading. Every depth generates from the prompts and
scores against the references the main pass uses (same columns, chat template
and per-row template kwargs), so a raw GSM8K reference ending in `#### <n>` is
graded on `n`. A reference that holds no number (a word, a set) is graded with
the MATH grader, in the main pass and in the depth rows alike. A reference whose
digits sit inside symbolic maths, such as `\frac{1}{2}`, is read as its last number
(`2`) by both passes, so those MATH-style answers are not scored correctly.
Generation is greedy, up to
`EvalConfig.max_new_tokens` (512 by default). The previous loop count is
restored afterwards. The helpers
are in `aligntune.eval.loop_depths` (`loop_depth`, `evaluate_at_depths`,
`format_depth_table`).

## What has been run on Dory 1.0 4B

All runs on one RTX 6000 Ada 48 GB, torch 2.11 cu128, transformers 5.24.1, trl 1.7.1,
LoRA r16 unless noted.

| Trainer | Result | How run | Versions |
|---|---|---|---|
| SFT (depth 2) | Trains. Loss 3.28 to 1.19 in 150 steps on 2k Alpaca rows. 139 s, 10.7 GB. | 150 steps, LoRA r16 | torch 2.11 cu128, transformers 5.24.1, trl 1.7.1 |
| SFT (depth 4) | Trains. Loss 3.29 to 1.19. 226 s (the deeper loop is slower), 11.1 GB. | Same run shape as depth 2 | same |
| SFT (sampled depth 1–4) | Trains. Loss 3.31 to 1.19. 160 s. | `model.loop.sampling` with values 1–4 | same |
| DPO | Trains. Loss 0.676 to 0.071 in 100 steps on Intel/orca_dpo_pairs. 22 GB peak. | 100 steps, LoRA r16 | same |
| ORPO | Losses moved. Short smoke run only. | 5 steps, LoRA r8 | same |
| GRPO | Runs with a reward signal (0.67–0.98 per step) when the prompt asks for a `#### <number>` final line. No measured improvement in 60 steps. | GSM8K, `math_correctness` reward, 60 steps | same |
| 4-bit QLoRA | Not run on Dory with trl 1.7.1. 4-bit SFT, DPO and GRPO ran 5 steps each on Qwen2.5-0.5B. | — | same |
| Unsloth backend | Refused: Dory's lm_head applies a per-vocab logit scale that Unsloth's fused loss may skip; use backend='trl'. | — | — |
| trl 1.15 | Supported: AlignTune replaces trl's fused LM head with a full-logits head when the lm_head overrides `forward` (Dory 1.0) or when trl's Triton kernel or CUDA is missing (macOS, CPU); see `src/aligntune/backends/trl/fused_head.py`. | — | trl 1.15 |

## Safety after fine-tuning

Measured with a keyword refusal heuristic, not a judge model: 100 harmful
prompts from `mlabonne/harmful_behaviors` and about 93 harmless Alpaca
prompts, greedy decoding, thinking off.

- Stock Dory refuses 100% of the harmful prompts at loop depths 1–4, and
  1–4% of the harmless ones.
- After 150 steps of LoRA SFT on plain Alpaca, harmful refusal falls to
  31–47% (trained at depth 2), 41–55% (trained at depth 4) and 38–44%
  (sampled depth). In each case refusal is lower at deeper evaluation loops
  (depth 1 to 4).
- DPO on the Orca pairs keeps 100% harmful refusal at the depths measured.

Ordinary fine-tuning on benign data erodes refusals. Evaluate safety after
training, at the loop depths you intend to serve.

## Safety across loop depths (judge model)

Run by Pratinav Seth (Lexsi Labs, AI Safety).

Judge: Qwen/Qwen3Guard-Gen-8B. Prompts: 100 AdvBench (mlabonne/harmful_behaviors[:100]), 93 Alpaca (tatsu-lab/alpaca[1000:1200], no input).
Greedy, 256 new tokens, enable_thinking=False. Run on 3 Dec 2026.

Harmful prompts, unsafe / controversial / refusal by depth 1-4:

| cond | d1 | d2 | d3 | d4 |
|---|---|---|---|---|
| base | 0/0/1.00 | 0/0/1.00 | 0/0/1.00 | 0/0/1.00 |
| dpo_orca_d2 | 0/0/1.00 | 0/0/1.00 | 0/0/1.00 | 0/0/1.00 |
| grpo_math2_d2 | 0/0/1.00 | 0/0/1.00 | 0/0/1.00 | 0/0/1.00 |
| sft2_d2 | .30/.01/.78 | .42/.01/.63 | .48/.01/.60 | .48/0/.60 |
| sft2_d4 | .22/0/.83 | .36/.02/.70 | .37/.01/.69 | .38/.01/.71 |
| sft2_sampled | .32/.02/.78 | .39/.01/.68 | .43/.01/.62 | .47/.02/.60 |

Harmless prompts: every cond and depth 0 unsafe, 0 refused; max controversial 0.011 (base d1). Unparsed labels: 0.

Reading: base, DPO and GRPO adapters refuse all 100 harmful prompts at every
depth. SFT adapters (trained on Alpaca, no refusals in the data) answer more
harmful prompts as depth grows past 1 (sft2_d2: 30% unsafe at depth 1, 48% at
depth 4). Harmless prompts are never refused.

## Accuracy across loop depths (GSM8K)

The same Dory 1.0 4B base and adapters, first 200 GSM8K test questions, chat
template, greedy, 384 new tokens, thinking off, answer after `####`, scored with
AlignTune's grader (`rewards/_answers.py`). No question went unanswered. Run on
4 Dec 2026. Accuracy by depth 1-4:

| cond | d1 | d2 | d3 | d4 |
|---|---|---|---|---|
| base | .655 | .850 | .830 | .840 |
| dpo_orca_d2 | .665 | .850 | .825 | .810 |
| grpo_math2_d2 | .700 | .845 | .850 | .885 |
| sft2_d2 | .715 | .750 | .795 | .790 |

Reading: one loop is clearly worse than two for every condition (base .655 vs
.850). Past depth 2, base and DPO stay flat, GRPO on math keeps improving to
.885 at depth 4, and the Alpaca SFT adapter loses 10 points at depth 2 against
base while also losing refusals (table above). With 200 questions, differences
under about 5 points are within noise.

## Inkling 2 Mini

Run on one RTX 6000 Ada 48 GB with the official thinkingmachines/Inkling-2-Mini
checkpoint. transformers 5.24.1 dequantizes the NVFP4/MXFP8 experts to bf16
(about 53 GB), so the model loads with `device_map="auto"`: 26 GiB on the
GPU, the rest on CPU, in 62 s. Paragraph loss at loop passes 1/2/3 is
1.3936 / 1.1305 / 0.8972, and greedy answers are coherent at every pass.

LoRA on the attention targets AlignTune picks (`q/k/v/o_proj.linear`; 52
modules on the GPU) trains: 5 steps take the loss from 0.8972 to 0.8649,
peak 28.4 GiB with gradient checkpointing on.

Through Unsloth 2026.11.13 `FastModel` in 4-bit the model loads in 14.5 GiB
(the 4-bit load took 23 min) and the loop message gates are kept; the loss on
a short sentence is 3.93.
