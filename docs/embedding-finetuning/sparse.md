# Sparse (SPLADE-style) retrieval training

Sparse retrieval is a new embedding modality, `modality="sparse"`. A SPLADE
model is a masked LM followed by `SpladePooling("max")`: each text becomes a
vector over the vocabulary (about 30k dimensions) with a few dozen to a few
hundred non-zero terms, scored against other texts by dot product. The
vectors can be served from an inverted index (Lucene/OpenSearch/Elasticsearch
`rank_features` and similar), and every score is a sum over shared terms.

Training uses Sentence Transformers' `SparseEncoderTrainer` with `SpladeLoss`
around `SparseMultipleNegativesRankingLoss` and its regularizer warm-up
callback. AlignTune adds no loss of its own. The dense path
(`modality="text"`) is unchanged.

## API

```python
from aligntune.core.backend_factory import create_embedding_trainer
from aligntune.core.embedding import EmbeddingConfig

config = EmbeddingConfig(
    modality="sparse", backend="st", task="retrieval",
    model_id="distilbert/distilbert-base-uncased",
    use_lora=False,
    sparse_head="splade",                # "splade" | "csr"
    query_regularizer_weight=5e-5,
    document_regularizer_weight=3e-5,
    regularizer_warmup_ratio=1/3,
    max_active_dims=None,
    output_dir="outputs/sparse", batch_size=32, learning_rate=2e-5, num_train_epochs=2,
)
trainer = create_embedding_trainer(config=config)
trainer.prepare_data(train_dataset, eval_dataset)   # retrieval format: query, positive[, negative]
trainer.train()
report = trainer.comparison_report()               # before / after / delta, with per-query scores
path = trainer.export("outputs/sparse/export")
model = trainer.load_export(path)                  # a SparseEncoder
```

`create_embedding_trainer(modality="sparse")` with nothing else gives the same
defaults. From the command line:

```bash
python -m aligntune.cli.finetune distilbert/distilbert-base-uncased data.jsonl --method embedding \
  --embedding-modality sparse --backend st --max-steps 200
```

with the same settings in `recipes/configs/embedding/sparse_retrieval.yaml`.

### How it plugs in

- `EmbeddingConfig(modality="sparse", ...)` returns a `SparseEmbeddingConfig`
  (in `core/embedding/config.py`), which adds the sparse fields and validates
  them; text configs have none of these fields and do not change.
- The loss is registered as `EmbeddingLossRegistry.register("sparse",
  "retrieval", ...)` and the trainer as
  `BackendFactory.register_embedding_backend("sparse", "st", "retrieval",
  SparseEmbeddingTrainer)`, both on first use, as the dense Unsloth trainer is.
  `SparseEmbeddingTrainer` is also listed as an `aligntune.trainers` entry
  point.
- `SparseEmbeddingTrainer` (`backends/st/embedding/sparse.py`) is a subclass
  of `STTrainerBase` (`core/embedding/trainer_base.py`), which holds the
  prompts mapping, the training loop with the run monitor, the baseline
  capture, the evaluation guards and export with provenance, shared with
  `UnslothEmbeddingTrainer`. The sparse trainer supplies the model loader,
  `SparseEncoderTrainer`, the regularizer warm-up callback and the sparse
  report.

### Fields and defaults

| field | default | notes |
|---|---|---|
| `model_id` | `distilbert/distilbert-base-uncased` | Any `*ForMaskedLM` base or published SPLADE checkpoint. |
| `backend` | `"st"` | Plain Sentence Transformers. `"unsloth"` is refused with the reason. |
| `sparse_head` | `"splade"` | `"csr"` asks for mean pooling + `SparseAutoEncoder`, trained with `CSRLoss` (optional; unit-tested only). |
| `query_regularizer_weight`, `document_regularizer_weight` | `5e-5`, `3e-5` | SpladeLoss FLOPS weights (lambda_q, lambda_d), the values of Sentence Transformers' documentation examples. Larger values give sparser vectors. |
| `regularizer_warmup_ratio` | `1/3` | The weights rise quadratically from 0 over this share of the steps. |
| `max_active_dims` | `None` | Keep only the top-k terms per vector at encode time; saved with the export. For CSR, the number of active latents. |
| `use_lora` | `False` | `True` is refused: LoRA failed test 3 (see below). |
| `query_prompt`, `doc_prompt` | `""` | Masked-LM bases use no prompts; empty prompts are not passed to training. |
| `temperature` | `1.0` | Ranking-loss scale is `1/temperature`; SPLADE scores are unnormalised dot products, so the dense 0.05 would saturate the softmax. |
| `revision` | `None` | Pins the Hub revision of `model_id`. |

Refused up front, with a message that says why: `matryoshka_dims` and
`truncate_dim` (use `max_active_dims`), `load_in_4bit`, `task` other than
`retrieval`, `backend="unsloth"`, and a supplied model that is not a
`SparseEncoder` with the requested head.

### Which bases work

Sentence Transformers builds SPLADE only when the base's `architectures` ends
in `ForMaskedLM`; anything else silently becomes CSR. The trainer reads the
base's `config.json` first (no weights) and refuses such a base for SPLADE:

```
google/embeddinggemma-300m has architecture Gemma3TextModel, which has no masked-LM head, so
Sentence Transformers would silently build a CSR model (mean pooling + SparseAutoEncoder) instead
of SPLADE. Use a masked-LM base (an architecture ending in ForMaskedLM), for example
distilbert/distilbert-base-uncased, or set sparse_head='csr' to train CSR.
```

If `config.json` cannot be read (offline, gated), the loaded modules are
checked instead and the error names the architecture the same way.

### Evaluation

`evaluate_sparse_embedding` (and `evaluate_embedding`, which now sends a
`SparseEncoder` there) builds the corpus as the dense evaluator does and
ranks every query against it by dot product. The documents stay a sparse
matrix (a `torch.sparse.mm` with a dense block of 64 queries); there is no
dense copy of the vocabulary-size matrix and no SVD. Next to nDCG@10, MRR@10
and Recall@1/10/100 it reports:

| field | meaning |
|---|---|
| `query_active_dims`, `document_active_dims` | mean non-zero terms per vector |
| `sparsity_ratio` | share of zero entries over all query and document vectors (per side too) |
| `query_empty_vectors`, `document_empty_vectors` | count of all-zero vectors; any empty document triggers a warning |
| `estimated_index_bytes`, `index_bytes_per_document` | posting payload at 8 bytes per document term |

The headline agrees with Sentence Transformers'
`SparseInformationRetrievalEvaluator` to 1e-6 (unit test) and is
cross-checked in every real run. `comparison_report()` returns deltas, as for
dense, and keeps per-query scores so a paired test can be run; the verdict in
the experiment below is the FiQA runner's paired bootstrap, since a
library-level verdict gate is not built yet.

### Export and reload

`export(path)` writes the full model with portable
provenance (`lexsi_provenance.json`, no absolute paths) and
`aligntune_embedding.json` (`modality: "sparse"`, `sparse_head`, dtype,
max_seq_length, prompts, `max_active_dims`, base revision).
`SparseEmbeddingTrainer.load_export(path)` reloads it; the tests and every
real run check that reloaded query and document vectors match within 1e-5 at
float32. The export is a full model, so `export(merged=True)` raises
`ValueError` (there is no adapter to merge), and `load_export` refuses an
adapter directory.

### CPU, MPS, LoRA, Unsloth

- CPU and MPS: plain PyTorch through Sentence Transformers; nothing on this
  path imports Unsloth (checked in a subprocess test and in test 5).
- LoRA: refused for sparse training (`use_lora=True` raises), because test 3
  failed on both counts, quality and reload. The PEFT adapter itself now
  resolves DistilBERT's `q_lin`/`k_lin`/`v_lin` when no
  `lora_target_modules` is given; otherwise it raises an error that names
  `lora_target_modules`.
- Unsloth: refused. `FastSentenceTransformer` only builds dense
  `SentenceTransformer` models and Unsloth has no sparse code, so
  there is no speed-up to use.

## Results on held-out FiQA (tests 1-5)

Run on 3 November 2026 on one RTX A6000 (Windows; torch 2.6 + CUDA 12.4,
sentence-transformers 5.7.0, transformers 5.5.0). Another job used the GPU at full load the whole time, so wall
times are about 3x what they would be on a free GPU.

**Data.** The showcase FiQA split, unchanged: 3,000 FiQA train pairs, plus 400
held-out test queries ranked against 5,061 passages.

**Training length** was chosen on a dev split: 300 train queries held out and
scored against the 3,000 train passages. The test split was not used for this.
- DistilBERT: 2 / 5 / 10 epochs gave dev nDCG@10 0.341 / 0.392 / 0.415, so
  10 epochs (940 steps).
- Published checkpoint: 1 / 2 epochs gave 0.514 / 0.518, so 2 epochs (188
  steps, as in the dense FiQA run).

Common settings: full fine-tune, fp32, batch 32, sequence length 256, lr 2e-5,
10% warm-up, lambda_q 5e-5 and lambda_d 3e-5 (warmed up over the first third
of steps), in-batch negatives, `NO_DUPLICATES` sampler.

**Verdicts.** Every interval is the 95% paired-bootstrap CI of the mean
per-query difference, with 2,000 resamples. It comes from the FiQA runner's
`compare`, because a verdict gate is not built yet. For arms with
several seeds, per-query scores are averaged over the seeds first; the seed
spread is shown separately as sd.

### Test 1: does fine-tuning improve a sparse model?

Models:
- `distilbert/distilbert-base-uncased` as SPLADE (revision `12040acc`).
- The published SPLADE checkpoint
  `opensearch-project/opensearch-neural-sparse-encoding-v2-distill` (revision
  `269e6638`). Its licence was checked first: Apache-2.0, per the Hub licence
  tag and the model card. NAVER's `naver/splade-cocondenser-ensembledistil`
  and `naver/splade-v3` are CC BY-NC-SA 4.0 (and `splade-v3` is gated), so
  they were not used.

| system (seeds) | nDCG@10 before -> after (sd) | delta [95% CI] | MRR@10 after | R@100 before -> after | q / d active dims after |
|---|---|---|---|---|---|
| BM25 (`rank_bm25` Okapi, k1 1.5, b 0.75) | 0.4360 | - | 0.5208 | 0.7323 | - |
| DistilBERT SPLADE (42, 43, 44) | 0.0341 -> **0.4746** (0.0042) | +0.4405 [+0.4063, +0.4752] improved | 0.5432 | 0.1993 -> 0.8151 | 53 / 211 |
| OpenSearch v2-distill (42, 43, 44) | 0.6077 -> **0.6149** (0.0037) | +0.0072 [-0.0073, +0.0236] no significant change | 0.6998 | 0.8689 -> 0.8855 (+0.0167 [+0.0013, +0.0325] improved) | 128 / 229 -> 148 / 296 |
| dense EmbeddingGemma, FiQA fine-tuned (reference) | 0.7467 (earlier report: 0.7354) | - | 0.7936 | 0.9611 | 768 dense |

| comparison (nDCG@10) | delta [95% CI] | verdict |
|---|---|---|
| fine-tuned DistilBERT SPLADE vs BM25 | +0.0386 [+0.0080, +0.0695] | improved |
| fine-tuned OpenSearch vs BM25 | +0.1789 [+0.1469, +0.2106] | improved |
| fine-tuned OpenSearch vs dense reference | -0.1318 [-0.1562, -0.1081] | regressed |
| fine-tuned DistilBERT SPLADE vs dense reference | -0.2721 [-0.3025, -0.2433] | regressed |

**Against the pass thresholds:**
- **Pass condition for the published checkpoint** (the delta CI excludes 0
  upward): **not met** on nDCG@10. The delta is +0.007 [-0.007, +0.024], with
  a seed sd of 0.004. Recall@100 did improve (+0.017, CI excludes 0).
- **Fail condition** (the delta CI excludes 0 downward): not met either; the
  verdict is "no significant change".
- **"Fine-tuned model beats BM25"**: **met** by both models.

**Re-run, 10 November 2026** (seed 42 only, RTX 6000 Ada): fine-tuned
DistilBERT SPLADE scored 0.4564, +0.0205 [-0.0121, +0.0529] over BM25, no
significant change. One seed against three does not overturn the result
above, but DistilBERT SPLADE beating BM25 should be read as not settled. The
OpenSearch checkpoint still beats BM25 and is still below dense; both RRF
hybrids still regress against dense.

The checkpoint starts at 0.608, and 3,000 pairs over 2 epochs add little to
that. Its documents also get denser (229 -> 296 active terms), which makes the
index about 29% larger.

The dense reference was re-measured here by reloading the dense FiQA export:
0.7467. The earlier 0.7354 is the in-memory number. The dense run's pre-fix run
recorded 0.748 after reload, which is the known in-memory vs reload gap
(since fixed). The sparse-vs-dense comparisons above use the re-measured
per-query scores.

### Test 2: are the regularizers sane?

DistilBERT SPLADE with both weights scaled together, seeds 42 and 43. The x1
row is the test 1 arm (seeds 42-44).

| scale | lambda_q / lambda_d | nDCG@10 | doc active dims | query active dims | final doc regularizer loss |
|---|---|---|---|---|---|
| x0.1 | 5e-6 / 3e-6 | 0.4798 | 218 | 52 | 0.0002 |
| x1 | 5e-5 / 3e-5 | 0.4746 | 211 | 53 | 0.0019 |
| x10 | 5e-4 / 3e-4 | 0.4833 | 197 | 46 | 0.0125 |

- **Pass** (a setting with at most 512 doc active dims, within 1 nDCG point
  of the best): **met** by all three settings.
- **Fail** (no setting under 2,000 active dims): not triggered. No run
  produced an all-zero vector.

The wiring is live: the logged regularizer loss scales with the weights. Over
this x100 range, though, the weights barely move sparsity (218 -> 197 doc
terms), because even at x10 the FLOPS term is under 5% of the loss. Most of
the sparsity comes from the SPLADE activation and ranking training alone (the
untrained model has 16,893 doc terms). A user with a hard index budget should
set `max_active_dims` or sweep larger weights.

### Test 3: does LoRA work and help?

DistilBERT SPLADE, seeds 42 and 43. LoRA r16 (alpha 32) on
`q_lin`/`k_lin`/`v_lin`, which the adapter resolved without
`lora_target_modules`, at lr 1e-4 for the same 10 epochs.

| arm | nDCG@10 (per seed) | trained parameters | reload max abs diff |
|---|---|---|---|
| full fine-tune (seeds 42, 43) | 0.4771 (0.4798, 0.4745) | 66,985,530 | 0 (pass) |
| LoRA r16 | 0.1341 (0.1868, 0.0815) | 442,368 (MLM head: 0) | 3.46 (**fail**) |

LoRA minus full: -0.343 [-0.374, -0.311], regressed. Both of the
conditions fail:
- **Quality.** LoRA is far from "within 1 nDCG point". The masked-LM head
  (`vocab_transform` and the tied vocabulary projection), which produces the
  term weights, is not trained.
- **Reload.** `SparseEncoder.load_adapter` loaded the adapter with every LoRA
  B matrix at zero (checked: 0 of 18 non-zero). The saved keys carry PEFT's
  `base_model.model.` prefix, which does not map onto the masked LM inside
  `Transformer(fill-mask)` under transformers 5.5. The same check passes on
  CPU under transformers 5.20, so this depends on the version.

For this outcome the plan was to refuse LoRA, so **`use_lora=True` is now
refused** with an explanation. The LoRA numbers above were
produced before that change.

### Test 4: do hybrid scores help? (report only)

The best sparse run (OpenSearch, seed 43) fused with the dense reference by
reciprocal rank fusion (k 60) over each system's top 100.

| system | nDCG@10 | MRR@10 | R@100 | vs dense, nDCG@10 |
|---|---|---|---|---|
| dense | 0.7467 | 0.7936 | 0.9611 | - |
| sparse (OpenSearch, fine-tuned) | 0.6185 | 0.7058 | 0.8851 | -0.1282 [-0.1537, -0.1038] |
| RRF(dense, sparse) | 0.7128 | 0.7796 | 0.9510 | -0.0338 [-0.0505, -0.0176] |
| BM25 | 0.4360 | 0.5208 | 0.7323 | -0.3107 [-0.3464, -0.2762] |
| RRF(dense, BM25) | 0.6206 | 0.6910 | 0.9549 | -0.1261 [-0.1546, -0.1005] |

On FiQA, equal-weight RRF pulls the dense model down: the sparse model is
0.13 behind it, which is too far for fusion to help. FiQA is opinion-heavy
financial QA with few exact codes. The motivating customer case (part
numbers, clause ids) needs its own test set before anyone relies on hybrid
search.

### Length bias

| system | mean words of top-10 / corpus mean (130 words) | nDCG@10 by length of the relevant passage: short / medium / long |
|---|---|---|
| sparse (OpenSearch, fine-tuned) | 1.16 | 0.603 / 0.627 / 0.626 |
| BM25 | 1.49 | 0.339 / 0.455 / 0.514 |
| dense | 1.20 | 0.727 / 0.752 / 0.761 |

The fine-tuned SPLADE model shows no more length bias than dense here: its
top-10 passages are 16% longer than the average passage, against 20% for
dense. BM25 is the system that favours long passages on this data.

### Test 5: CPU and MPS

A CPU smoke run on a Windows laptop (CPU torch 2.9.1,
sentence-transformers 5.7.0), with a 2-layer random BERT masked LM on the
bundled fixture: 10 steps in 1.6 s, finite loss (1.39), reload max abs diff 0,
and Unsloth never imported. **Pass.** MPS was not run because no Mac was
available.

## Caveats

- **Non-English.** Both models use an English WordPiece vocabulary (30,522
  terms). SPLADE on that vocabulary will not serve multilingual or
  non-Latin-script customers; that needs a multilingual masked-LM base, which
  is untested here.
- **Terms are not words.** Vocabulary entries are word pieces and do not line
  up with BM25's tokens. Use `model.decode(vector)` to see what a vector
  matches on.
- **One dataset.** FiQA only: one split, 400 queries. The published
  checkpoint's BEIR numbers are described as zero-shot, but whether FiQA was
  in its training data cannot be checked. The before/after comparison uses
  identical data either way.
- **Tuning.** The training length was tuned (on the dev split only). The
  learning rate was not tuned, and LoRA got a single learning rate (1e-4).
- **Shared GPU.** Timings are not representative. One dev run
  (`dev_distilbert_e10`) was started twice by a scheduler mistake; both
  copies had the same config and seed, and the later one wrote the report.
