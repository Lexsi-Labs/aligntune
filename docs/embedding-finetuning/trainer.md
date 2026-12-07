# Dense embedding trainer

How the dense embedding trainer loads, trains and exports a model. The
default model is the text-only `google/embeddinggemma-300m`, not the newer
multimodal `google/embeddinggemma-2`.

## Loader and trainer

- Unsloth is optional and installed separately (tested release `2026.11.13`:
  `pip install "aligntune[unsloth]"`, then
  `pip install --no-deps unsloth==2026.11.13 unsloth_zoo==2026.11.13`). Its
  `unsloth.models.sentence_transformer` defines `FastSentenceTransformer`, and
  `unsloth.models.__init__` exports it. The upstream Sentence Transformers
  Unsloth example imports it with `from unsloth import FastSentenceTransformer`.
- The class exposes `from_pretrained`, `get_peft_model`, adapter save, and
  merged save methods. `from_pretrained` accepts `pooling_mode` and separate
  `load_in_4bit` / `load_in_16bit` switches; 4-bit requires 16-bit disabled.
- Training uses `SentenceTransformerTrainer` and
  `SentenceTransformerTrainingArguments`, including column-specific `prompts`.
  It does not use TRL's `SFTTrainer`.
- An isolated Windows CPU environment imported `sentence-transformers==5.7.0`
  and ran `tests/test_embedding_trainer.py`: one retrieval training
  step on a locally created tiny model, prompt mapping, Matryoshka loss,
  truncation, LoRA target selection, and export calls all passed.
- A Windows GPU smoke environment imported `FastSentenceTransformer` from
  Unsloth `2026.7.2` alongside
  `sentence-transformers==5.7.0` and PyTorch `2.6.0+cu124`. CUDA was available,
  and Unsloth's runtime patches initialized successfully. An authenticated
  run loaded EmbeddingGemma in 4-bit mode, attached an 8,896,512-parameter LoRA
  adapter, and completed ten retrieval steps in 74.74 seconds. Export and
  reload were then checked on the same GPU (next section).

## Adapter export and reload

A GPU check trains two 4-bit LoRA retrieval steps on eight query/passage pairs,
exports the adapter, reloads it with `load_export`, and compares the query
embeddings of the trained and reloaded models.

The first run failed (minimum cosine 0.985, about the same as the untrained
base). Three causes, all fixed in `load_export`:

- Sentence Transformers' `load_adapter` delegates to transformers, which did
  not map PEFT's `base_model.model.` key prefix onto the headless
  `Gemma3TextModel` encoder. All 336 LoRA tensors were reported as unexpected
  or missing and re-initialised. The adapter is now attached with
  `peft.PeftModel.from_pretrained` on the inner encoder (as Unsloth restores
  PEFT checkpoints), which restores 336/336 tensors exactly.
- Unsloth's `for_inference=True` path loads the base unquantized, ignores
  `load_in_4bit`, and resets `max_seq_length` (to 2048), so inputs longer than
  the training length are encoded differently. A 4-bit and a 16-bit load of
  the base alone differ by cosine 0.988, more than the two training steps
  change; on the 16-bit FiQA run, documents above 256 tokens reloaded at
  cosine 0.72. `load_export` therefore never uses the inference path by
  default: it loads exactly as `prepare_model` did for training, using the
  settings saved with the export (`load_in_4bit`, `max_seq_length`, `dtype`,
  pooling). Explicit keyword arguments still override them.
- The trainable Dense head modules are saved beside the adapter, not in it,
  and were reloaded from the base. They are now restored from the export.

After the fix, the reloaded 4-bit model reproduces the trained embeddings:
minimum cosine 0.99999 and maximum absolute difference 0.0011 over eight
768-dimensional query embeddings, with no unexpected or missing key warnings.
Two separate 4-bit loads of the base differ by a similar amount (cosine
0.99992), so the remainder is 4-bit/bf16 numerical noise. The offline test
`test_adapter_export_restores_trained_lora_weights` covers the PEFT reload and
head restore on a tiny BERT model.

## Model and access

- `google/embeddinggemma-300m` is the default model and the one in the official
  Sentence Transformers + Unsloth training example. It is a 300M-parameter
  text embedding model with 768-dimensional output.
- `google/embeddinggemma-2` is a distinct, newer multimodal model (740M
  parameters). AlignTune's defaults target the 300M model.
- The gated model requires an authenticated Hugging Face account that has
  accepted its terms. The successful GPU run used such an account and a local
  snapshot downloaded with one worker to avoid a Windows Xet concurrency
  failure.
- The model card says to use `float32` or `bfloat16` activations, not `float16`.
- The downloaded model's `1_Pooling/config.json` enables mean-token pooling and
  disables CLS, max, weighted-mean, and last-token pooling. AlignTune therefore
  keeps `pooling="mean"` as the checked default.

## Task prompts

The model's `config_sentence_transformers.json` stores these prefixes
(including the trailing space). AlignTune maps dataset columns to them through
`SentenceTransformerTrainingArguments(prompts=...)`:

| Task | Columns | Prefix | Model prompt name |
| --- | --- | --- | --- |
| retrieval | query column | `task: search result \| query: ` | `query` |
| retrieval | document columns | `title: none \| text: ` | `document` |
| similarity, duplicate | `sentence1` and `sentence2` | `task: sentence similarity \| query: ` | `STS`, `PairClassification` |
| class_aware | `text` | `task: classification \| query: ` | `Classification` |

Similarity and duplicate pairs are symmetric, so both sides get the same
prompt instead of the asymmetric query/document pair. Class-aware training
uses the classification prompt rather than clustering because its labels are
fixed classes that downstream classifiers predict. `EmbeddingConfig.task_prompts`
overrides any of the three symmetric prompts.

`prepare_model` registers the prompts on `model.prompts` as `query`,
`document`, `similarity`, `duplicate` and `class_aware`, so inference and
evaluation use the training prefix with `encode_query`, `encode_document`, or
`encode(texts, prompt_name=task)`.

Class-aware training uses Sentence Transformers' `GROUP_BY_LABEL` sampler,
which requires an even `batch_size` of at least 4; `EmbeddingConfig` checks
this up front.

## Export settings

`export()` writes `aligntune_embedding.json` beside the adapter or merged
model: `load_in_4bit`, `dtype`, `max_seq_length`, `pooling_mode`, `task` and
the registered prompts (no paths). `load_export()` uses these as defaults, so a
4-bit bf16 run reloads with the same settings without extra arguments;
explicit keyword arguments still win.

## Command line

```bash
python -m aligntune.cli.finetune google/embeddinggemma-300m train.jsonl \
    --method embedding --embedding-task retrieval \
    --eval-split eval.jsonl --precision bf16 --output-dir ./output/embedding
```

- `--eval-split` is a split name for a Hub dataset, or a local
  JSON/CSV/Parquet eval file when training from a local file.
- `--precision` accepts `fp32` or `bf16`; `fp16` is rejected because the
  model does not support float16 activations.
- The dense (text) trainer on the command line supports only `--backend unsloth`
  (or `auto`); in Python, `create_embedding_trainer(backend="st")` trains the same
  way on a plain Sentence Transformers model. Sparse and reranker training use
  `--backend st` ([sparse](sparse.md), [reranker](reranker.md)).
- The `finetune` command is not registered on the `aligntune` command line;
  run it as `python -m aligntune.cli.finetune`.
- Options left at their command-line defaults (`--max-steps`, `--max-length`,
  `--lora-dropout`, `--learning-rate`, ...) are not forwarded, so the
  `EmbeddingConfig` defaults apply (epoch training, 1024 tokens, no dropout).
- The command trains, then exports to `--output-dir`.

## Apple Silicon (MPS)

`EmbeddingConfig.device` picks the device: `None` (default) means cuda, then
mps, then cpu. Unsloth is used only on cuda. A named `backend="unsloth"` that
cannot use it (mps, cpu, or Unsloth not importable) is an error unless
`allow_backend_fallback=True`. With the default backend, or that setting,
`prepare_model` warns and loads a plain `SentenceTransformer` with the
same `max_seq_length`, dtype and pooling (pooling applies only to repos without
a `modules.json`, as in Unsloth), and adds LoRA through PEFT with the same
targets, rank, alpha and dropout. `load_export` falls back the same way: a
merged export loads as a plain `SentenceTransformer`; an adapter export loads
the base model and the PEFT adapter, with the settings from
`aligntune_embedding.json`.

- **No 4-bit.** `load_in_4bit=True` needs bitsandbytes on CUDA and is refused
  on mps and cpu with a `ValueError`. Reloading a 4-bit export there needs
  `load_in_4bit=False`.
- **bf16** trains on MPS with torch 2.11 (macOS 14 or later). fp32 also works.
- **Merged export** needs Unsloth; export the adapter on a Mac.
- **Loss.** The retrieval default is plain `MultipleNegativesRankingLoss`.
  `cached_mnrl` works on MPS too but uses more memory (see below).

### Memory

MPS keeps driver memory for every new padded batch shape, and
`torch.mps.empty_cache()` does not return it. With variable-length batches,
`torch.mps.driver_allocated_memory()` grows with each new length while
`current_allocated_memory()` stays flat. Measured on an M3 Max with
EmbeddingGemma-300M, full fine-tuning, batch 16, FiQA pairs:

| setup | driver memory | step time |
|---|---|---|
| seq 256, variable padding | 14 GB, rising to 34 GB by step 45 | 0.9-1.2 s |
| seq 256, padded to a multiple of 64 | flat at 18.7 GB | 1.1 s |
| seq 256, fixed padding to 256 | flat at 23.5 GB | 1.3 s |
| seq 2048, variable padding | 103 GB after 10 steps | 8.6 s |
| seq 256, LoRA r=16, variable padding | flat near 12 GB in 25 steps | 0.9 s |

Matryoshka wrapping made no difference; `cached_mnrl` grew at the same rate.
A model passed in with `model=` used to keep its own `max_seq_length` (2048 for
EmbeddingGemma); the trainer now applies `config.max_seq_length` to it, as the
Unsloth loader does.

So, on mps the trainer:

- pads each batch to a multiple of `pad_to_multiple_of` tokens, by default
  `max_seq_length // 4` (four bucket sizes). It is set for training only and
  is not saved into the export. It must divide `max_seq_length`;
- calls `torch.mps.empty_cache()` every `mps_empty_cache_steps` steps
  (default 50, `0` disables).

Keep `max_seq_length` at 256-512 on a Mac unless you need longer inputs.

## References

- [EmbeddingGemma-300M model card](https://huggingface.co/google/embeddinggemma-300m)
- [Sentence Transformers + Unsloth example](https://raw.githubusercontent.com/huggingface/sentence-transformers/main/examples/sentence_transformer/training/unsloth/training_medical_unsloth.py)
- [EmbeddingGemma 2 guide](https://ai.google.dev/gemma/docs/embeddinggemma/fine-tuning-embeddinggemma-with-sentence-transformers)
