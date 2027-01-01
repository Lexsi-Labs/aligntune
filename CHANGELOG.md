# Changelog

All notable changes to AlignTune will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

See [docs/CHANGELOG.md](docs/CHANGELOG.md) for the full changelog.

## [Unreleased]

### Fixed
- A linear merge with a base model named stopped mergekit with "Missing required parameter weight": `build_config` wrote `base_model` into the config for every method, and mergekit takes a base that is not among the inputs as one more input with no weight. `linear` now gets no `base_model` (the docs already said it needs none), and a vocabulary-size difference between its models now takes the first model as `tokenizer_source` instead of a `base` that is not in the config. Methods that use a base are unchanged.
- `precision: auto` chose bf16 on a GPU without native bf16 (a T4 is compute capability 7.5), and training then failed in the first matmul with "gemm input type at::BFloat16 and output type float is only supported for CUDA devices with compute capability 8.0 or higher", for full-weight and LoRA runs alike. `torch.cuda.is_bf16_supported()` answers True on such a card because a bf16 tensor can still be created there; every bf16 check in the package now passes `including_emulation=False`, so `auto` gives fp16 below compute capability 8, and the fallback that `PrecisionHandler.validate_precision` applies to an explicit `bf16` now triggers on such a card too. An explicit `fp16` or `fp32`, and `bf16` on a card that supports it, are unchanged; an explicit `bf16` on a card without it is still the user's request and is not rewritten in the training arguments.
- `precision: fp16` with all weights trainable failed at the first optimizer step with "Attempting to unscale FP16 gradients": the model is loaded in float16, so the gradients are float16 and the grad scaler cannot unscale them. The callback that already casts trainable bfloat16 weights to float32 when fp16 training begins (for 4-bit runs) now casts trainable float16 weights too, which is standard fp16 mixed precision (float32 master weights, float16 compute). This matters since an SFT YAML that leaves out `model.use_peft` trains all weights, so an fp16 YAML that used to get LoRA reached this error. A full-weight fp16 run now keeps float32 weights and uses about twice the weight memory of a float16 model; LoRA, 4-bit, bf16 and fp32 runs are unchanged.
- **The label column no longer depends on the process's hash seed.** CuratorKIT picks the label from several candidate names (`label`, `score`, `rating`, `reward`, `quality`, `preference`, `rank`, `chosen_score`, `human_preference`) in set order, which changes with `PYTHONHASHSEED`: a dataset with a boolean `label` and a 1-5 `rating` (for example `argilla/distilabel-capybara-kto-15k-binarized`) used the rating as its label in some runs, and one with only `rating` and `score` flipped its labels between runs. The data manager now keeps the first candidate in that order (so a column named exactly `label` wins) and hides the others from CuratorKIT's copy, for every task type. The hidden columns stay in the source rows and in each row's `metadata` under their own names. Because the other candidates are passed to CuratorKIT as a field mapping, a dataset with two or more label candidates now has a non-empty `field_mapping`.
- Text and token classification failed on every step with "The model did not return a loss from the inputs" for heads that take `labels` only through `**kwargs` (for example `Qwen3_5ForSequenceClassification`): `Trainer` reads label names from the forward signature, found none and dropped the labels column. All five classification trainers (TRL and Unsloth, text and token) now set `label_names=["labels"]`.
- Evolution Strategies (`ES`) training wrote no final model: the only write was `save_checkpoint` every `save_freq` iterations (default 100), so a run shorter than that left nothing on disk and the iterations after the last multiple were lost. `train()` now saves the final LoRA adapter and the tokenizer to `<output_dir>/final` when it ends, with the provenance record, and returns that folder as `model_path`. It is a subfolder on purpose: `output_dir` also holds `completions.log`, every prompt and completion of the run, which a folder uploaded to the Hub would carry. `ESTrainerBackend.save_model(output_dir=None)` does the same on demand.
- Pruning a vocabulary renumbers it (for example `<|im_end|>` moved from 151645 to 136278), but the extended model was saved with `config.json` and `generation_config.json` still holding the old special-token ids, now outside the new vocabulary, so the saved model never stopped generating. Every `*_token_id` in the model config, its text config and its generation config now follows its token to the new id; an id whose token was pruned away is dropped.
- Standard distillation could not teach a model its own base when the two differ only in unused embedding rows (a model saved with its embeddings cut to the tokenizer length, Qwen3.5: 248077 rows, against its padded base, 248320): TRL compares the two configs' `vocab_size` and refused the pair with "requires a shared vocabulary". When the student and teacher tokenizers have the same vocabulary, the frozen teacher's embeddings are now resized to the student's size; with different tokenizers nothing changes, and a warning says the teacher was left as it is. Rows added to a smaller teacher are filled by transformers, so they carry a little probability on ids the tokenizer never emits.
- Naive vocabulary extension from a corpus (`extend_tokenizer_naive(..., corpus=...)`) added tokens that no input could ever produce. The tokenizer it trains spells its tokens in byte-level characters (`à¤¹` for `ह`), and `add_tokens` matches literal text, so 12617 of the tokens added for one Hindi corpus were dead and the text was tokenized as before. Each token is now decoded back to the text it stands for before it is added; pieces of a UTF-8 character, text the base tokenizer already has as one token, and text its decoder would garble are left out.
- Continued BPE vocabulary extension (`extend_tokenizer_continued_bpe`) crashed with `IndexError: index out of range` when the corpus could not supply the requested number of merges (20000 by default): the training loop in the bundled `tokenizer_extension` popped an empty queue. It now stops when no pair is left and adds the tokens it has; the result reports `num_requested_tokens` next to `num_added_tokens`, a warning names the shortfall, and a corpus that supplies no new token raises a `ValueError` that says what to check.
- `dora_enabled=True` (or `use_dora=True`) on a distillation trainer was ignored: `create_distill_trainer` did not read it, and the student's PEFT settings (`student_peft`) did not carry it, so all eight distillation trainers (TRL and Unsloth, standard, SDFT, SDPO and GOLD) trained a plain LoRA student without saying so. It now reaches the adapter, and `pissa_init` and `loftq_init`, which had the same gap, do too. A run that set none of them is unchanged.
- An Evolution Strategies run in which every member scored the same in every iteration finished as a success with unchanged weights (equal scores give a zero update, and the run only logged the scores). It now fails with a message that says what to check: after `es.max_flat_iterations` (default 5) iterations in a row at the start of a run with no difference between members, or at the end of a shorter run in which none ever differed. Once members have differed, a run of equal scores only logs a warning and training goes on. `max_flat_iterations=0` turns the check off. A run whose reward cannot tell the answers apart, or whose `sigma` is so large that every completion is gibberish, used to run to the end and report success.

## [0.3.0] — 2026-12-31

### Added
- NVIDIA Dory 2.0 4B (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`, `model_type: dory2`) loads and trains through AlignTune. transformers has no `dory2` class, so AlignTune bundles NVIDIA's Apache-2.0 implementation (taken from NVIDIA NeMo Automodel, changes in `src/aligntune/third_party/dory2/PATCH_NOTES.md`) and registers it with `AutoConfig` and `AutoModelForCausalLM` when `aligntune` is imported; a transformers release with its own `dory2` takes over. The loop count (`n_recurrent_loops`, 1 to 4), fixed or sampled per step with `model.loop`, the loop card, `EvalConfig(loop_depths=...)` and the LoRA merge work as for Dory 1.0. LoRA targets stay on the attention, gated DeltaProduct and MLP projections and never reach the loop modules; 4-bit loading keeps those modules and `lm_head` unquantized; `kv_cache_mode: last_loop` and `adapter_dropout` are refused with a message; Unsloth and GGUF export refuse the model. `pip install "aligntune[dory2]"` adds flash-linear-attention for the CUDA kernels; without it CUDA runs a slow PyTorch reference and logs one warning. The weights have their own licence (OpenMDW-1.1), see the looped-models page. Packed batches (TRL `packing` and `padding_free`) keep their documents apart because the model reads the positions that restart at 0. The loss does not train the last token of a document to predict the first token of the next one. Assisted generation is refused, because the cache cannot roll back recurrent states. The Trainer is told the loss is not scaled, so gradient accumulation divides it as for any model.

### Fixed
- A YAML SFT config that left out `model.use_peft` trained a LoRA adapter, although `create_sft_trainer(...)` called from Python, and the documented SFT default, train the full model. `parse_config_to_unified` used the RL default (`True`) for every task; it now uses `False` for SFT and `True` for RL. The SFT `lora_dropout` default is also `0.1` as documented (it was `0.05`), and `model.peft_enabled` and `model.use_lora`, which the factory accepts from Python, are read from a YAML as well. **Behaviour change:** an SFT YAML that omits `use_peft` now trains all weights; set `use_peft: true` to keep LoRA. The three shipped long-context recipes (`llama3_1_8b_128k_longcontext`, `mistral_7b_32k_sliding_window`, `qwen25_7b_128k_longcontext`) now set it. Thanks to riit3sh.
- `sql_verifiable` took seconds to read a completion that holds a ```` ```sql ```` fence followed by tens of thousands of blank characters, because the pattern that finds the fence backtracked; it now reads such a completion in under a millisecond.
- `aligntune/backends/trl/distill/distill.py` could not be imported (it needed names and a loss module that do not exist) and nothing used it, so importing every module in the package failed; the file is removed. The distillation and SDFT trainers are unchanged.
- `TrainingConfig.use_cache` defaulted to a tuple because of a trailing comma, which crashed the TRL RL trainers; it is now a boolean (`False`). Thanks to alok-108.
- `enable_thinking` is now passed to `GRPOConfig.chat_template_kwargs` in every GRPO trainer (TRL, Unsloth, PACE and counterfactual GRPO). TRL applies it only when it renders message-list prompts with the chat template; plain-string prompts are not affected. The Unsloth, PACE and counterfactual GRPO trainers used to pass nothing and now pass `enable_thinking=False` when the option is not set, so a template that reads it (Qwen3) no longer thinks by default there. With a TRL whose `GRPOConfig` has no `chat_template_kwargs` field, `enable_thinking=True` now logs a warning instead of being dropped silently. Thanks to alok-108.
- Pass@k counted a passing code candidate twice when it ran without error, so scores were too high; each candidate is counted once. Thanks to Priyansh Kansara.
- `sql_verifiable` ran a scalar reference such as `3` as SQL and scored every answer 0, ignored fenced ` ```sql ` blocks in the completion, and compared floats exactly. It now reads literal references first, takes the last fenced query, and rounds floats (`float_precision`, default 6; `None` turns rounding off). A one-line answer such as ```` ```sql SELECT 1``` ```` is read too. Thanks to ritesh (riit3sh).
- Merging a hybrid model that alternates `linear_attn` and `self_attn` layers (Qwen3.5) failed with "required but not present in model"; each layer now asks only for the tensors it has.
- `lora_adapters=[]` raised "Number of lora_adapters (0) must match number of models"; an empty list now means no adapters, and a list of the wrong length is still refused.
- Merging models whose vocabulary sizes differ failed with a tensor size mismatch for methods that subtract the base; `merge()` now sets `tokenizer_source` in that case.
- Every `nn.Embedding` counted as an embedding in the vendored mergekit, so a vision `pos_embed` was indexed with token ids and the tokenizer merge raised `IndexError` on Qwen3.5; only vocabulary tables count now.
- The `della` merge failed with "Expected p_in >= 0 && p_in <= 1" on weights with a single-element rank dimension; it now merges them.
- When a config nests `vocab_size` in `text_config` (Qwen3.5), the merged model kept the old value and did not load; the merged size now goes to `text_config.vocab_size`.
- Merged Qwen3.5 outputs lacked `preprocessor_config.json` and could not be served; `merge()` and `merge_from_yaml()` now copy the processor files, and `merge_from_yaml()` also restores the chat template.
- `use_dora=True` and `dora_enabled=True` were silently turned off with a "DoRA is not available" warning, so DoRA runs trained plain LoRA; both the Hugging Face and Unsloth LoRA builders now pass the option through. Rollouts through vLLM or sglang may refuse a DoRA adapter.
- `target_modules="q_proj"` (or `"q_proj,v_proj"`) was read one character at a time and failed with "Target modules {'r', '_', ...} not found"; a string of module names is now split into a list.
- SFT with `padding_free=True` and no packing failed in TRL after launch ("max_length is not enforced"); `max_length` is now dropped with a warning in that case.
- `load_best_model_at_end=True` without `metric_for_best_model` in an RL `TrainingConfig` was refused by transformers after launch; with evaluation off the option is now turned off with a warning, and with evaluation on the metric defaults to `eval_loss`.
- `attn_implementation="flash_attention_2"` without a usable flash-attn package failed with an `ImportError` in `from_pretrained`; it now loads with `sdpa` and a warning. `attn_implementation="swa"` with no sliding window failed at the first attention mask; a 4096-token window is now set and logged.
- A 4-bit load with no `bnb_4bit_compute_dtype` always used bfloat16, even on fp16 runs; it now follows the run's precision.
- `create_config_template("sft", ...)` and `("rl", ...)` raised `ModuleNotFoundError`; they now build templates from the real SFT and RL config classes.
- `use_liger_kernel=True` stopped at start-up because no extra installed liger-kernel; the `trl` extra now installs it on Linux x86_64.
- A `mslk` built for another torch made `import torchao` (and so Unsloth) fail with `OSError`; `import aligntune` now hides such a `mslk` and logs a warning.
- SDFT `distillation_mode="sampled_token"` was refused by TRL with the default alpha, and the config rejected alpha 1.0; the SDFT trainers now pass 1.0 for that mode and the config accepts alpha in (0, 1] for it.
- `temperature=3` (a whole number given as an int) in a distillation config was rejected by `generate()` on the on-policy path; `temperature`, `alpha`, `lmbda`, `temperature_generation` and `learning_rate` given as ints are now converted to floats.
- `create_raft_trainer(backend="auto")` failed with "'auto' is not a valid BackendType"; `auto` now means TRL, as for the other trainers.
- PACE with `curriculum_enabled=True` failed after launch with "train_dataset must be a Dataset or IterableDataset"; the trainer now keeps the plain dataset and the curriculum picks rows through a sampler.
- RAFT with `load_best_model_at_end` failed after the model loaded because the eval and save strategies differed; they are now aligned. With no evaluation data the option is turned off with a warning, and the metric defaults to `eval_loss`.
- The RAFT trainers forced `return_outputs=True` on every step, which caused a FutureWarning and an extra forward pass; `compute_loss` is now left to `SFTTrainer`.
- TRL DPO passed no `report_to`, so no logger received metrics; it now follows `logging.loggers` (falling back to `logging.report_to`), so default DPO runs write TensorBoard logs, as the other algorithms already do.
- `precision: fp16` with a 4-bit model failed in the grad scaler with "not implemented for 'BFloat16'"; trainable bfloat16 weights are now cast to float32 when training begins (SFT, DPO, GRPO and GBMPO trainers).
- PACE curriculum refreshes now apply to the rest of the pass in progress, so runs that stop on `max_steps` see them.
- Merging with LoRA adapters now copies processor files and the chat template from the adapter entries' base models as well.
- `load_best_model_at_end` settles correctly when the evaluation or save strategy is an `IntervalStrategy` value, and a TRL RAFT config dict's `load_best_model_at_end` is no longer dropped silently.
- `create_rl_trainer(report_to="none")` now turns reporting off, and an explicit `report_to` sets the loggers (GRPO, PPO, PACE and DPO).
- 4-bit loading on `precision: auto` with a GPU that has no bfloat16 now uses float16 compute; `bf16` and `torch.bfloat16` as `bnb_4bit_compute_dtype` are no longer turned into float16.
- `flash_attention_2` falls back to sdpa only when neither flash-attn nor the `kernels` fallback is usable.
- The SFT config template can be written to JSON and YAML. `All-Linear` in any case is read as all-linear, and a target-module string such as `q_proj, v_proj` is no longer split into characters for sentence encoders.
- SDFT with `sampled_token` warns when it replaces an explicit `distillation_alpha` with 1.0. `import aligntune` no longer fails when `mslk` raises `RuntimeError` on load.
- `mergekit-tokensurgeon` loaded both tokenizers with `trust_remote_code=True` whatever `--trust-remote-code` said, so a donor or base repository's own tokenizer code ran by default. The vendored script now passes the setting you give (off unless you set it); a model whose tokenizer needs repository code now needs `--trust-remote-code`.
- `backend="auto"`: the gradient-checkpointing and pad-token pre-checks read the model's config and tokenizer without the `revision` and auth setting from `model_init_kwargs`, so they looked at the default branch (and, with `trust_remote_code`, ran its code) instead of the pinned commit, and could not read a gated model. They now use the same `revision` and auth setting as the real load, for the model's own repository; a separate `tokenizer_name_or_path` repository is read without repository code and without the model's revision. A read that fails still means "cannot tell".

## [0.2.3] — 2026-12-14

### Fixed
- Evolution strategies: the Hugging Face rollout (used when vLLM is not installed) now pads prompts on the left, returns only the newly generated tokens and stops on every end-of-sequence id the model declares (Qwen ends replies with <|endoftext|> as well as <|im_end|>). Before, shorter prompts in a batch generated after pad tokens and the prompt was echoed into the completion, so rewards were computed on the wrong text.
- Evolution strategies: each run now keeps its adapters in its own folder under `/dev/shm/es_adapters` (or the temp directory). Two runs on one machine used to overwrite and delete each other's population.
- Evolution strategies: `train()` now deletes its adapter folder when it ends, so repeated runs no longer fill shared memory.
- Evolution strategies: `save_freq` no longer ends the run with an `AttributeError`; `save_checkpoint` writes the current adapter to `<output_dir>/iteration_N`. `evaluate()` now raises `NotImplementedError` instead of returning a fitness of 0.0.
- `aligntune indic-eval run` failed with `Tasks not found: milu_hi`: none of the task names in the Indic registry exist in lm-eval 0.4.13. It now offers Belebele, INCLUDE, Indic ARC and XNLI-Hindi (names checked against lm-eval 0.4.13), skips tasks the installed lm-eval does not have with a warning, and raises an error that names working benchmarks when nothing can run.
- The tokenization guide's step 3 loaded the LoRA output of the embedding stage as a model, which fails because that folder holds an adapter. The step now merges the adapter into the base with the extended vocabulary first.

## [0.2.2] — 2026-12-09

### Fixed
- DPO-family (DPO, ORPO, SimPO) data where every row has `prompt` and replies as message lists was flattened to plain text during curation, so the chat template was never applied. It now stays as messages, so results on such data differ from earlier versions. Anything else (no `prompt` column, or any row that is text) is unchanged, with a warning if only some rows are messages, as is data run through your own `processing_fn`.
- `aligntune train --max-samples` (and any config key that is also a trainer argument) no longer fails with "multiple values for keyword argument".
- Dense text embeddings: a model Unsloth cannot load now trains as a plain Sentence Transformers model, with a warning, unless you named `backend="unsloth"` or asked for 4-bit.
- The Dory case study sends its DPO pairs as messages.
- Citation: the README, the docs home page and `CITATION.cff` give the paper (arXiv:2602.09621) and the library as two citations with their own author lists and ask users to cite both; `AUTHORS.md` is new.
- `backend="auto"`: a model whose architecture has no gradient checkpointing (OpenAI-GPT, CTRL, XLNet and a few other legacy ones), which Unsloth refuses, now trains on TRL instead of stopping PPO, PACE and counterfactual GRPO. The Unsloth PPO trainer loads its reward, value and reference models without Unsloth where it refuses a model, and its plain-transformers reward and value loaders no longer pass `load_in_4bit`, which transformers 5 rejects.
- Reward-model training failed on every run with a `TypeError` because transformers 5 removed `Trainer(tokenizer=)`; it now passes `processing_class`. `create_scalable_pipeline` no longer forwards its own `data_batch_size` option to `TrainingArguments`.
- `SFTConfigLoader.load_from_yaml` raised on any YAML file; the LoRA settings now go under `peft` (`peft_enabled` and `lora_rank` still work).
- `aligntune train --config file.yaml` ignored every command-line flag except `--backend`, `--resume` and `--accelerate-config`; typed flags such as `--lr`, `--epochs` and `--model` now override the file.
- `run_eval` on SFT-shaped data keeps the default metric of math and code tasks instead of replacing it with a text-overlap metric.
- Entry points in `pyproject.toml` that pointed at classes that do not exist (TRL SFT, Unsloth GRPO and GSPO, lm-eval) now resolve; a test imports every one.
- Asking for a method that has no trainer on a backend (for example GOLD or SDPO) now names the backend and the method and lists what is available.
- Documentation: about 70 pages checked against the code and corrected (parameters, defaults, algorithm and backend tables, CLI flags, install steps).

## [0.2.1] — 2026-12-07

The first PyPI release of the changes below: PyPI does not accept a file named for 0.2.0, so there is no 0.2.0 package.

**Contributors:** thanks to Saksham Bansal ([@skb-nitrix](https://github.com/skb-nitrix)) for their work on looped models, embedding distillation and the trl 1.15 follow-ups.

### Added
- **Tiny-sample sanity check** (`scripts/smoke_tiny_finetune.py`): trains a LoRA adapter on 24 random rows of a small instruction dataset for a few steps, generates on a few prompts and flags empty, unprintable, non-ASCII, one-word-repeated or looping answers (exit status 1 when more than a quarter are flagged or the held-out loss grows). `--backend unsloth` raises when Unsloth or a CUDA GPU is missing.
- **Post-training sample check.** When `train()` returns, the TRL and Unsloth SFT, DPO and GRPO trainers (and GSPO, DAPO, Dr. GRPO, GBMPO and PACE, which build on GRPO) generate greedy answers to 16 seeded prompts at the trained loop depth, flag empty answers, token loops, punctuation runs and repeated word pairs, write `sample_check.jsonl` to the output directory and print a table. When more than 25% are broken, a looped-model run fails (after the model is saved) and other runs warn. `sample_check={enabled, n, max_new_tokens, max_broken_share, on_fail, seed, loop_depth, batch_size}` sets it. The rules are English-oriented.
- **Embedding fine-tuning.** `create_embedding_trainer()` trains dense text embedders (`modality="text"`, on Unsloth's `FastSentenceTransformer` or, with `backend="st"`, a plain Sentence Transformers model), sparse SPLADE-style retrievers (`modality="sparse"`) and rerankers (`modality="reranker"`). It covers the retrieval, similarity, duplicate and class-aware tasks with checked dataset formats (`aligntune.data.load_embedding_dataset`), hard-negative mining (`mine_embedding_hard_negatives`), distillation from cross-encoder teacher scores (`score_with_teacher`; `distill_kl`, `margin_mse`, `distill_combined`), evaluation before and after training, export with a provenance record, and serving export to vLLM, llama.cpp GGUF and Ollama (`aligntune export gguf|ollama|vllm --task embedding`). `python -m aligntune.cli.finetune --method embedding` trains from the command line. Recipes are in `recipes/configs/embedding/`; see [docs/embedding-finetuning/](docs/embedding-finetuning/index.md). Written by Saksham Bansal (Lexsi Labs); released by Pratinav Seth (Lexsi Labs, AI Safety).
- **Looped models (Dory 1.0, Inkling 2 Mini).** `model.loop` (or `loop=` on the factories) sets the loop count and the Dory KV-cache mode for every load, including references and rollouts; `loop.sampling` draws a loop depth per optimizer step and `loop.adapter_dropout` turns on Loop Dropout (TRL text SFT only; refused elsewhere). LoRA targets resolve to the real linears with the loop gates left out, 4-bit loads keep the gates and `lm_head` unquantized, an `aligntune_loop.json` card is saved with the weights and every checkpoint and is applied again when an adapter is merged or reloaded, and `EvalConfig(loop_depths=[...])` scores a model at several depths (`aligntune.eval.loop_depths`). Guards refuse what would train silently wrong: `last_loop` caching in RL, Dory on Unsloth, reentrant checkpointing under DDP and PEFT under ZeRO-3 on looped models, and loop settings passed through `model_init_kwargs`. GRPO logs the rollout-versus-trainer log-prob gap. Inkling trains as 4-bit QLoRA on the Unsloth backend (`src/aligntune/recipes/configs/sft/inkling2_mini_qlora.yaml`). See [docs/compatibility/looped-models.md](docs/compatibility/looped-models.md).
- **Case-study notebooks** in `notebooks/case_studies/`, executed with their outputs saved: FiQA embedding fine-tuning on the Sentence Transformers and Unsloth backends, the same study sized for an Apple Silicon Mac (MPS), a fine-tuned retriever plus reranker on FiQA and SciFact, Dory 1.0 4B on TRL, Hindi post-training and the Hindi versus English refusal gap of Dory 1.0 4B, and Inkling 2 Mini on Unsloth. The docs list them, with their runtimes, under [Case Studies](docs/notebooks/case-studies.md).
- `train.merge_base_model` (also an argument of `create_sft_trainer`, `create_rl_trainer` and `create_distill_trainer`) names the full-precision base that a 4-bit or 8-bit LoRA run is merged into for a merged, quantized or GGUF push.

### Changed
- **`backend="unsloth"` now raises an error instead of falling back to TRL or transformers.** The same holds for a model Unsloth cannot load, `reward_value_loading_type="unsloth"` without Unsloth, `ModelLoader` with `use_unsloth=True`, a named `backend="unsloth"` for text embeddings where Unsloth cannot run, and an unknown `model.backend` in a distillation config. The error says what failed and how to fix it. `allow_backend_fallback=True` (default `False`) lets the run continue, with a warning at setup and again when training ends, and records `backend_requested`, `backend_used` and `fallback_reason` in `lexsi_provenance.json`. `backend="auto"` (the default) still chooses, logs and records why, and switches to TRL by itself in the cases it can detect (some trainers that load through Unsloth directly, and text embeddings, can still raise): it trains on TRL for a Dory model and, in SFT, for `model.loop.sampling` or `adapter_dropout`, `resume_from_checkpoint` and task types the Unsloth trainer does not take (classification included), and where Unsloth only fails at load time it warns and loads the model with plain transformers. `aligntune train` passes `--backend` on with `--config` too, and no longer fails when the flag is left out; `create_distill_trainer(backend="auto")` picks a backend instead of failing with "No available backend". The Unsloth classification trainers (no Unsloth classification heads) keep running on plain transformers with a warning at the start and end; text embeddings left on the default backend still train a plain Sentence Transformers model on CPU or MPS, with a warning, and loading an exported model always falls back. `BackendConfig.fallback_enabled` is removed.
- **Unsloth is no longer bundled.** The wheel and sdist no longer contain `unsloth` or `unsloth_zoo`, so AlignTune ships no GPL or AGPL code and its license expression is now `MIT AND Apache-2.0 AND LGPL-3.0-only`. To use the Unsloth backend, run `pip install "aligntune[unsloth]"`, then `pip install --no-deps unsloth==2026.11.13 unsloth_zoo==2026.11.13`. Without Unsloth everything except `backend="unsloth"` works. `scripts/check_licences.py` fails CI, and the publish workflow, if a GPL or AGPL file appears in the repository or in a built distribution. See `THIRD_PARTY_LICENSES.md`.
- **Dependencies.** `transformers==5.24.1` (needed for Dory and Inkling), `trl==1.15.0`, `sentence-transformers>=6.0.0`, `torch>=2.11.0,<2.14`, `peft>=0.22.0`, `accelerate>=1.15.0`, `datasets>=5.0.1` and `bitsandbytes>=0.46.1`. The `vllm` extra now depends on `vllm>=0.21.0,<=0.23.0` directly, and a `trl` extra is added. Changed trl defaults are pinned back to their 1.7.1 values where AlignTune does not set them (`max_completion_length`, `use_bias_correction_kl`, the MoE router loss coefficient), so results do not move silently with the trl upgrade.
- **PPO** runs on AlignTune's own copy of TRL 1.7.1's PPO trainer (`aligntune.backends.native.ppo`, Apache-2.0), since `trl.experimental.ppo` was removed in TRL 1.13.
- Documentation: installing the `vllm` extra (CUDA 13 driver, `ninja` on `PATH`, `VLLM_USE_FLASHINFER_SAMPLER=0` with a CUDA 12 `nvcc`), quick starts for dense embedding training and for looped models, and the pages that still described Unsloth as bundled.
- On trl 1.15, a full-logits LM head replaces trl's fused head when a model's `lm_head` overrides `forward` (Dory) or when Triton or CUDA is missing (macOS, CPU), and online distillation falls back to `trl.experimental.gkd` there.
- Model loads outside the SFT/RL model loader (exports, merges, the eval runner, rollouts and direct trainer loads) go through `load_causal_lm`, which picks the multimodal or causal-LM class from the config. `model_init_kwargs` now reach `from_pretrained` in the model loader. GGUF text export downloads a pinned, checksummed llama.cpp release (`--llama-cpp-ref`, `ALIGNTUNE_LLAMA_CPP_REF`, or a local checkout in `ALIGNTUNE_LLAMA_CPP_DIR`).
- A row's own `chat_template_kwargs` (for example `reasoning_effort`) are kept by the data pipeline; `enable_thinking` is added only when the row does not set it.
- GRPO and the other TRL online trainers score the sentiment, safety and toxicity rewards with one batched classifier call per batch instead of one call per completion (`params.batch_size` sets the pipeline batch; `batch_scoring = False` on a reward object keeps the old path). An error the reward raises, or a wrong number of scores, fails the step.
- Text-generation SFT keeps one checkpoint by default (`save_total_limit=1`, on TRL and Unsloth); pass a number to keep more.
- On the Unsloth RL trainers the LoRA adapter follows `gradient_checkpointing` from the model config when the training config has none; before, it was always `"unsloth"`. The RL default is off; pass `use_gradient_checkpointing=True` to `create_rl_trainer` (or set `model.gradient_checkpointing: true` in a config file) to turn it on. Unsloth counterfactual GRPO and PACE also take the training `seed` instead of a fixed 3407.
- Unsloth distillation and SDFT students use the documented LoRA defaults (`lora_alpha=32`, `lora_dropout=0.05`); before, they used 16 and 0.0.
- `create_raft_trainer(backend="trl")` raises on LoRA options and on `use_lora=True`: that route trains no adapter and used to drop them silently, turning a LoRA run into a full fine-tune. Values that change nothing are accepted.
- `loop_depths` reports accuracy only for `task_type="math"`.
- `DataManager.load_dataset` logs split progress and the final columns at INFO instead of printing them.
- The release workflow releases the version of the changelog's first released heading when it is ahead of the next patch, so a minor release can be made by merging; otherwise it bumps the patch as before.

### Fixed
- **The Unsloth notebooks install what they need.** Each notebook in `notebooks/unsloth/` now starts by installing `aligntune[unsloth]` and the pinned `unsloth` and `unsloth_zoo` (`--no-deps`), and stops with a clear message without a CUDA GPU.
- `create_sft_trainer(config=...)` and `create_rl_trainer(config=...)` read a recipe file (`recipe:` metadata plus a `config:` section, as in `src/aligntune/recipes/configs/`) from its `config:` section; before, every setting in such a file was ignored.
- `push_merged_to_hub`, `push_quantized_to_hub` and `push_gguf_to_hub` on a 4-bit or 8-bit LoRA run merged the adapter into the quantized weights. The adapter is now merged into a full-precision copy of the base loaded on the CPU (this needs the base's download and CPU memory); a base that is itself pre-quantized (`*-bnb-4bit`) is merged in place with a warning. A full-precision run is still merged where it is. Merged weights are written in shards of at most 5 GB.
- An out-of-memory error in `train()` frees the failed step's memory, logs what to change, and is raised as `torch.cuda.OutOfMemoryError`, including when `auto_find_batch_size` runs out of batch sizes.
- `aligntune train --config file.yaml --resume ...` dropped every setting of a config file whose section is named `training:`.
- `loop_depths` rows are generated from the same prompts as the main evaluation (system prompt, chat template, per-row template arguments), scored against the same references and graded by the evaluation's `math_accuracy`, so the depth rows and the main score agree on the same output. With no task row left they report no `task_refusal_kw` instead of dividing by zero.
- `math_accuracy` grades a reference that holds no number (a word, a set) with the MATH grader instead of scoring every prediction wrong.
- RL trainers that save through the Hugging Face trainer's `save_model()` (GRPO, GBMPO, PACE, PPO, online DPO, on both backends) write `aligntune_loop.json` into the final output folder.
- The fused-head full-logits fallback is logged as a warning, once per run and from rank 0 only; it was logged at INFO and not shown.
- Under torchrun (`WORLD_SIZE` > 1) the model is placed on the process's own GPU instead of `device_map="auto"`, which transformers refuses to train. A CPU launch keeps `device_map` None, and a malformed `WORLD_SIZE` or `LOCAL_RANK` no longer raises.
- Chosen and rejected columns given as whole conversations are split into the shared prompt and each reply, so DPO no longer trains on replies that begin with the user's turn or refuses rows without a prompt column.
- Embedding GGUF and Ollama exports record the local llama.cpp checkout's folder name, not the pinned tag, when `llama_cpp_dir` or `ALIGNTUNE_LLAMA_CPP_DIR` supplies the converter.
- The standard and SDFT distillation trainers (TRL and Unsloth) apply the configured `lora_r`, `lora_alpha`, `lora_dropout`, `lora_target_modules`, `use_rslora` and `init_lora_weights` to the student; before, the student adapter always used its own defaults.
- TRL counterfactual GRPO, Unsloth counterfactual GRPO and Unsloth PACE build their adapter through the shared LoRA path, so rsLoRA and `init_lora_weights` apply there.
- `create_raft_trainer(backend="unsloth")` passes `lora_dropout`, `lora_target_modules`, `use_rslora` and `rank` to the adapter instead of failing in `SFTConfig`, and raises on `use_dora` and `init_lora_weights`, which it cannot apply.
- Every message that tells you to install Unsloth gives the same two commands, `pip install "aligntune[unsloth]"` then `pip install --no-deps unsloth==2026.11.13 unsloth_zoo==2026.11.13`, says the backend needs a CUDA GPU and that `backend="trl"` or `backend="auto"` works without it (`aligntune._imports.UNSLOTH_INSTALL_HINT`). This covers the error and the fallback warning for `backend="unsloth"`, `aligntune info` and the environment diagnostics, model loading, the GGUF converter, the eval runner and Unsloth-only optimizers. One diagnostic used to suggest `pip install --upgrade torch unsloth`, which installs Unsloth's own pins and downgrades transformers.

## [0.1.36] — 2026-12-06

### Added
- TRL SFT can resume an interrupted run: `create_sft_trainer(..., resume_from_checkpoint="output/checkpoint-500")`, or `True` for the latest checkpoint in `output_dir` (also `train.resume_from_checkpoint` in a config), is passed to `Trainer.train()`, which restores the weights, optimizer, scheduler and step count. A missing folder, or `True` with no checkpoint, stops with a `ValueError` before the model loads. The default `None` keeps the current behaviour. From the command line, `aligntune train --resume latest` (or a checkpoint folder) does the same, and `python -m aligntune.cli.finetune --resume` now reaches it too. The Unsloth SFT trainers and the classification tasks do not support it yet and raise a `ValueError`, from `create_sft_trainer` and from `BackendFactory.create_trainer`, instead of starting again from step 0 (#74, @W-OK-E).

### Fixed
- DPO, distillation, SDFT and counterfactual GRPO train on a machine with no GPU. TRL's configs default `bf16` to `True`, and `TrainingArguments` stopped these trainers with "Your setup doesn't support bf16/gpu. You need to assign use_cpu ...", even with `device_map="cpu"`. With no CUDA device and no other bf16-capable accelerator they now set `bf16=False`, `fp16=False` and `use_cpu=True` (`PrecisionHandler.cpu_only_training_args()`). Runs with a GPU, including Apple MPS, are unchanged. The other TRL trainers (SFT, GRPO, PPO, ORPO, online DPO, PACE, SPIN) already turned `bf16` off without a GPU.
- `backend="auto"` no longer picks Unsloth for a model whose tokenizer Unsloth refuses. Unsloth needs a pad token distinct from eos; for a tokenizer with none and no reserved or unk token to reuse (SmolLM2, for example) it stopped with "Could not find a valid pad token". `auto` now checks the tokenizer first, with Unsloth's own pad-token check and before Unsloth is imported (importing it patches TRL), and uses TRL for such models, with a warning; `backend="unsloth"` still uses Unsloth.
- SFT runs from a config file on the TRL backend no longer import Unsloth. Config files default `chat_template` to `"auto"`, which the model loader treated as an Unsloth template name, so it imported `unsloth.chat_templates`, and that replaced TRL's `SFTTrainer` (on macOS with MLX installed, training then stopped with `NotImplementedError: Unsloth MLX: callbacks requires ...`). `"auto"` now keeps the tokenizer's own template on every backend; it was never an Unsloth template name, so nothing was applied before either. A named Unsloth template such as `"chatml"` is applied on the Unsloth backend only; on TRL it logs a warning and keeps the tokenizer's template. A `chat_template` set on a dataset in a config file is no longer replaced by the top-level default.
- `python -m aligntune.cli.finetune` always failed, for every `--method`: building its config stopped with `TypeError: DistributedConfig.__init__() got an unexpected keyword argument 'num_gpus'`, and that config was then passed to `create_sft_trainer` / `create_rl_trainer` as the model name. It now passes its options to the factories as keyword arguments (`--rewards length:1.0` becomes a reward entry; `--rl-loss-type` and `--rl-loss-weight` apply to DPO only, so GRPO and PPO keep their own loss). `--num-gpus` and `--distributed` are not used by the factories; their help now says so (launch with accelerate or torchrun for multi-GPU).
- **Code rewards: the child that runs model-written code is confined more tightly on Linux.** Landlock used to let it read
  all of `/proc`, `/dev`, `/sys`, `/etc`, `/opt` and every `sys.path` entry, so a completion could read other processes'
  `/proc` entries, the trainer's command line among them. Reads are now limited to the interpreter's prefixes and library
  paths, the system library directories, the child's own `/proc/<pid>` and a short list of files (`/dev/urandom`,
  `/proc/cpuinfo`, `/etc/ld.so.cache` and the like); the user's home, a repository checkout and other `sys.path` entries are
  refused too. The seccomp filter also refuses calls that act on other processes or on objects shared with them
  (`prlimit64` and the `sched_set*` calls on any process but the caller, `setpriority`, `ioprio_set`, `migrate_pages`,
  `move_pages`, `process_madvise`, `perf_event_open`, `kcmp`, SysV IPC and POSIX message queues, namespace, mount and
  file-handle calls, `bpf`, `userfaultfd`, keyrings, `F_SETOWN`/`FIOSETOWN`) and the file changes Landlock does not cover
  (`chown`, extended-attribute writes, `truncate` by path; `chmod` and timestamps are still allowed). The child drops every
  capability before the completion runs. Each child, in both places that start one (asserts and input/output tests, and
  HumanEval `check()` programs), reports the isolation it got over a pipe it closes before the completion runs, and the
  trainer decides on that report instead of on a probe or on a reply the completion could write. The trainer marks
  itself non-dumpable while a child is alive, and where seccomp is missing it also kills the child's leftover processes,
  found by a marker in their environment. Replies from a HumanEval child are read with `selectors`, so a trainer with
  more than 1024 open files no longer fails to grade.
- **Results change for code rewards on Linux without seccomp.** A child that reports no seccomp is refused: the completion
  is not run, scores 0, and one error names the reason. `ALIGNTUNE_SANDBOX_ALLOW_NO_SECCOMP=1` restores the best-effort
  behaviour. `ALIGNTUNE_SANDBOX_REQUIRE_ISOLATION=1` (or `true`, `yes`, `full`) now needs seccomp and Landlock both and the
  capabilities gone; `=any` needs one of the two, which is what `1` meant before. macOS and Windows have no seccomp and keep
  the process limits and a warning.
- Code rewards no longer score correct answers 0 or partly when the answer returns a `collections.Counter`, an
  `OrderedDict`, a `defaultdict` or a complex number (these now cross as plain data and are rebuilt in the trainer), or
  an object that a test only checks for truth (`assert f(x)` on an `re.Match`: only its truth value crosses, and it
  equals nothing), or when the task's function shares a builtin's name (MBPP's `sum(a, b)`). For the last, the completion's
  definition is used only as the function under test (the whole assert, or one whole side of a single comparison, named
  nowhere else in the assert, in an assert that names nothing else of the completion's); a builtin the completion redefines anywhere
  else, on the expected side or around its answer, still fails the test.
- `mbpp_reward`, and the code reward of the counterfactual GRPO trainer, find the function under test from the assert's
  syntax tree. They took the first name before a `(`, so `assert set(f(x)) == ...` named the builtin `set` (and
  `assert f (x) == ...` named nothing in `mbpp_reward`), and correct answers scored below 0.
- **Results change for `mbpp_reward`: scores are clipped to [0, 1]** (they were [-0.5, 1]), last, after the tie-breaker. A
  wrong answer, a crash, a timeout and a row with no tests all score 0, and the format penalties and the brevity bonus only move passing
  answers (a correct answer in a code fence still scores 0.98).
- Text and token classification keep the class names: with text labels, the trainers (including `ClassificationTrainer` in `Classification_trainer.py`, for TRL and Unsloth) save `model.config.id2label` and `label2id` (padded to the model's number of outputs with `LABEL_i`, so `num_labels` and the saved model are unchanged), and a saved model's predictions read back as names. LoRA runs save only the adapter, so there the names stay on the in-memory model. Numeric labels (text "2" and "10", or floats such as `10.0`) get ids in numeric order, not text order; if any label is not a number, all labels sort as text. Labels that need more classes than the model has outputs stop with a clear `ValueError` before training, in `ClassificationTrainer` too.

## [0.1.35] — 2026-11-10

### Fixed
- Text and token classification train on transformers 5: the trainers passed `tokenizer=` to `Trainer`, which transformers 5 removed, so every run stopped with a `TypeError`. They pass `processing_class=`.
- Text classification with text labels ("positive", or "0"/"1") no longer raises a `TypeError`: `Classification_trainer.py` encodes labels with `ClassificationLabelEncoder` over the whole dataset. `sft_classification.py` no longer shifts already-encoded labels again for a batch that has no 0, which put those rows in the wrong class.

## [0.1.34] — 2026-11-10

### Fixed
- Multi-turn `messages` SFT data trains on the conversation's last assistant turn: `prompt` and `completion` came from the first exchange, and `instruction_following` dropped `messages`, so it trained on the first reply. `prompt` is now the last user turn, `completion` the last assistant turn, and `messages` is kept for `instruction_following` as for `sft` (#64).

## [0.1.33] — 2026-11-10

### Fixed
- Hugging Face Hub uploads work again: `HFHubExporter` created the repository with `private=` passed to `upload_file` and `upload_folder`, which never accepted it (a `TypeError`), so it now sets the visibility when it creates the repository. `setup_hf_auth` no longer passes `write_permission` to `login`, which does not take it (the error was swallowed and logged as a failed login). `aligntune recipes run` checks the login with `huggingface_hub.whoami()` instead of the `huggingface-cli` command, which huggingface_hub 2.x no longer installs, and messages say `hf auth login`.

## [0.1.32] — 2026-11-07

### Fixed
- `HonestyReward` matches dishonesty terms at a word start, so "lie" no longer fires inside "believe" (#55, @ANDROIDHASSAN).
- `FluencyReward` matches transitions and connectors as whole words: "or" is not in "words" (#56, @ANDROIDHASSAN).
- `ConcisenessReward` counts a filler next to punctuation ("Basically,") and the two-word "you know" (#57, @ANDROIDHASSAN).
- `ReadabilityReward` caps the sentence and word scores at 1, so a very short sentence cannot hide long words or punctuation (#58, @ANDROIDHASSAN).
- `TemporalConsistencyReward` matches temporal pairs and time words as whole words: "old" is not in "told" (#59, @ANDROIDHASSAN).
- `MathReasoningReward` matches step words and units as whole words ("the" holds no unit "h"), and recognises minutes, feet, yards, km, cm, mm, ml and mg (#60, @ANDROIDHASSAN).
- `aligntune info` and the dependency checks report the TRL status from the live check; `rollout_backend="vllm"` without `ALIGNTUNE_ENABLE_VLLM=1` raises a clear error; a registry reward that fails with Unsloth's `apply_qkv` error logs a hint to use `backend="trl"` (#61, @N0VA06).

## [0.1.31] — 2026-11-05

### Changed
- **Lighter core install.** `vllm` (`trl[vllm]`), `lm-eval`, `wandb`, `PyICU`, `xformers` and `diffusers` are no longer installed by `pip install aligntune`; on macOS the install failed on vLLM, and on Kaggle or Colab vLLM could replace the preinstalled torch. They are extras: `aligntune[vllm]`, `aligntune[eval]`, `aligntune[wandb]`, `aligntune[tokenizer]`, `aligntune[unsloth]`, or `aligntune[all]` for the old set. The package imports without them. torch is capped below 2.14 so a plain install resolves a torch and torchvision pair that Unsloth accepts. If you used vLLM generation, LM-eval tasks or W&B logging, add the extra (#37).
- `code_execution` and `code_verifiable` with no tests now give 0.0 (they used to pay any code that runs,
  a stub included) and warn once: pass `test_cases`, `reference`, MBPP's `test_list`, or HumanEval's
  `test` + `entry_point`.

### Fixed
- `CurriculumSampler.update_pass_rate()` keeps a rate seeded with `set_pass_rate()`; a pass no longer lowers it (#48, @ANDROIDHASSAN).
- `math_correctness` counts each equation once; a wrong equation such as `2 + 2 = 5` now scores 0.0, not 0.5 (#49, @ANDROIDHASSAN).
- `LogicalConsistencyReward` and `HallucinationReward` match contradiction pairs as whole words, so "impossible" or "know" alone no longer lowers the score (#50, @ANDROIDHASSAN).
- ES trainer: chat-message (list) prompts are rendered with the chat template instead of failing in the tokenizer (`text input must be of type str ...`).
- `counterfact_grpo` (TRL and Unsloth) no longer crashes with `TypeError: unhashable type: 'list'` when the dataset's prompts are chat-message lists.
- Unsloth Online DPO: prompts are cut to `max_prompt_length` before training, so a prompt plus its completion no longer overruns `max_seq_length` (`The size of tensor a (256) must match the size of tensor b (257)`).
- PPO (TRL and Unsloth): `save_model` no longer fails with `'PPOTrainer' object has no attribute 'is_distributed_loading_by_transformers'` on transformers 5.22 (works on 5.17 and later alike).
- TRL SFT: `model.device_map: cpu` now also trains on the CPU (`use_cpu=True`); the Trainer used to move the
  model to a GPU when one was present.
- Unsloth ORPO: prompts are cut to `max_prompt_length` and rows whose chosen or rejected completion has no
  token left are dropped (long prompts made the log-probabilities, then the weights, NaN).

## [0.1.30] — 2026-11-03 (includes the unpublished 0.1.29)

### Security
- **Code rewards no longer run model-generated code in the trainer process.** `code_execution`,
  `code_correctness`, `mbpp_reward`, `code_verifiable` and the counterfactual-GRPO code reward now run
  each completion in a separate `sys.executable -I` process (temp working directory, minimal
  environment, CPU/memory/file-size limits, wall-clock timeout, process-group kill). Previously a
  completion could patch modules such as `math.isclose` for later grades, end a training run with
  status 0 via `sys.exit(0)`/`os._exit(0)`, or hang it with an infinite loop.
- **Tests are graded "values out".** The child process returns only the values the candidate's
  function produced, as plain data, and each assert / expected-output comparison runs in the
  trainer. Printing `PASS`/`PASS:i`, exiting with status 0, or returning an object whose `__eq__`
  is always true no longer passes a test.
- `sql_verifiable` opens `db_path` read-only with a time limit, compares result rows with the
  reference (a SQL query or literal rows), and returns 0 when a reference is given but
  `execute=False` (it used to pay any parseable query).
- Reported privately by Ebin Babu Thomas on 2 Nov 2026; the fix builds on the patch and regression
  tests he provided (MIT).

### Added
- SGLang rollout backend for GRPO (`rollout_backend="sglang"`): generation goes to a running SGLang server over HTTP, and weights sync once per optimizer step, as a LoRA adapter on a `--enable-lora` server or as streamed full weights (#32, @chayan-bit).
- SGLang rollout on Unsloth GRPO-family and counterfactual GRPO trainers, with Gemma 3 weight names, vision adapter tensors, regex LoRA `target_modules` and full sync for 4-bit models (#41, @zeralyngkhoi19).

### Changed
- SFT runs that don't set `max_steps` now train for exactly `num_epochs`. Before, the epochs were turned into steps with a floor of 10, so small datasets ran more steps than asked (#36, fixed in #39, @zeralyngkhoi19).
- `create_rl_trainer` now passes `rollout_backend` to the trainer, so `rollout_backend="vllm"` turns vLLM rollout on. Before, the argument was ignored and the trainer used `hf` (#32, @chayan-bit).


### Fixed
- HumanEval `check()` with a loop, a local variable or a multi-line assert is graded instead of counted as failed: the trainer runs `check` and forwards the candidate's calls to a confined child, so a correct solution to those tasks no longer scores 0.
- `SafeCodeExecutor` in its default restricted mode can import a short list of harmless standard modules (`typing`, `math`, `re`, `collections`, ...). Before, any import made a correct solution fail, including the `from typing import List` at the top of most HumanEval prompts. `os`, `sys` and `subprocess` are still refused.
- Counterfactual GRPO (TRL): a batch whose distinct completions all have no answer region, and which repeats one of them, no longer crashes with `'NoneType' object is not subscriptable` in `compute_soft_weights`. The repeated completions now get the same uniform importance as the first.
- Counterfactual GRPO code tasks (TRL) grade by value like the code rewards. Before, a completion that printed `PASS:0`, `PASS:1` and so on, or exited with status 0, could score full marks, and the MBPP+ output comparison ran inside the same process as the candidate, so an object with an `__eq__` that always returns True matched everything. The candidate's results now come back as plain data and are compared in the trainer, against the reference solution's results from its own child process.
- Data: chat lists stored as text, as in a CSV (`"[{'content': ..., 'role': ...}]"`), are parsed and flattened like real lists, so KTO and other trainers no longer train on the repr string.
- Data: `DataManager` accepts the SFT task names `supervised_fine_tuning` (the config default), `text_generation` and `chat_completion`; they failed with `is not a valid TaskType`.
- Data: SFT rows whose `prompt` CuratorKIT left blank take it from `instruction` (e.g. `column_mapping={"input": "prompt"}`), so user messages are no longer empty and PPO no longer fails on an empty prompt.
- Data: with `keep_columns`, a blank CuratorKIT field no longer erases the dataset's own column of the same name (the `input` prompt of `argilla/distilabel-intel-orca-dpo-pairs`), and null cells in `metadata` stay null, so Arrow no longer fails with `cannot mix list and non-list`.
- Unsloth SFT: `dataset.map` fingerprinting no longer pickles the model into host RAM (#33, @chayan-bit).
- `create_sft_trainer` / `create_rl_trainer`: values from `config` are no longer replaced by the function's own defaults. Explicit argument, then config, then default (#34, @chayan-bit).
- `create_sft_trainer` / `create_rl_trainer`: an explicit `backend=` argument is no longer replaced by the config's `backend`, nor by the `auto` filled in when the config has none (which picked Unsloth on a GPU machine). Same order: explicit argument, then config.
- YAML `train:` keys such as `gradient_checkpointing`, `optimizer` and `dataset_num_proc` are no longer dropped (#35, @chayan-bit).
- Merged models stay readable by transformers 4.x loaders: top-level `rope_theta` / `rope_scaling` / `torch_dtype` and legacy tokenizer fields are written, also with `keep_base_config=True` (#38, fixed in #39, @zeralyngkhoi19).
- Unsloth `SFTConfig` pickling at checkpoint time (#39, @zeralyngkhoi19).
- Math grading: a sentence answer such as `The answer is: 42.` drops the colon, full stop and closing paragraph around it (#42, @ANDROIDHASSAN).
- Math grading: markdown bold around a sentence answer (`**The answer is: 8.**`, `the answer is: **230.**`) is dropped too.
- GSM8K grading compares by value, so `$18`, `18%` and `3/4` grade correctly. A sign is stripped only at the ends, so `1$8` stays wrong (#43, @ANDROIDHASSAN).
- Counterfactual GRPO gold answers: MATH expressions such as `\frac{14}{3}` and a numeric zero stay as written, and a boxed answer in `solution` is used (#45, @Yuvraj27-5; reported in #44 by @ANDROIDHASSAN). On top: TRL reads the answer column it chose, one number in plain text (`72 eggs`) is the gold, and `#### 1/3` keeps the fraction.
- TRL counterfactual GRPO: a dataset named in capitals, such as `HuggingFaceH4/MATH-500`, is set up as a math dataset, as on Unsloth. Before, it went to the generic loader and failed with `KeyError: 'train'`.
- SGLang adapter sync: every training process generates with the synced adapter, not only the main one, and only the main process unloads it. Unsloth PACE raises for `rollout_backend="sglang"` instead of generating with transformers. Adapter tensors are dropped only for whole vision or audio module names (on top of #32 and #41).
- SGLang adapter sync with Unsloth 4-bit models, such as counterfactual GRPO by default: the pre-quantized `unsloth/<model>-bnb-4bit` base now matches a server running the full-precision `<model>`, instead of failing the base-model check.
### Security
- Code rewards (`code_execution`, `code_correctness`, `mbpp_reward`, `code_verifiable`) no longer run completions in the training process, and grade by value. Each call runs the code in a fresh `sys.executable -I` child with a temporary working directory, a minimal environment, a process group killed on timeout, CPU and file-size limits, and a memory limit on Linux. The child returns plain values and the trainer compares them, so printed `PASS` lines, exit status 0, `sys.exit`/`os._exit`, an always-equal `__eq__` and patching `math.isclose` no longer earn a pass, end the trainer or change later grades, and `while True` no longer hangs it. `code_correctness` scores 0 and warns when no tests arrive, instead of 0.5 for anything that compiles. The child is not a sandbox: it can still read the user's files, use the network and signal the trainer (see the reward functions guide). Reported by Ebin Babu Thomas (@ebt55).

### Known limitations
- Kernel confinement is best effort: without seccomp/Landlock (non-Linux, old kernels, some
  containers) the child is a separate process with resource limits only. `RLIMIT_NPROC` has no
  effect when running as root (the seccomp filter still blocks `fork`/`clone` there).
- Threads cannot be started in candidate code (as before, via `RLIMIT_NPROC=0`). BLAS libraries are told to use one
  thread, so `numpy` imports and numpy return values (scalars, arrays) are graded as plain values.
- HumanEval helpers (`poly`, `encode_cyclic`, ...) are taken from the task prompt. When no prompt
  reaches the reward, tasks that need one score 0, rather than trusting the candidate's own copy.
  Body-only answers need the raw (untemplated) prompt to be completed.

## [0.1.10] — 2026-08-05

Initial public release.

### Added
- **Distillation framework**: Standard, GOLD (cross-tokenizer), SDFT, and SDPO (self-distillation) methods under a unified config.
- **ES backend rollout abstraction**: a standard `transformers`-based rollout backend and a vLLM-backed one for hyperscale generation.
- **GBMPO**: four divergence-specific implementations consolidated into a single configurable trainer (`divergence_type` field).
