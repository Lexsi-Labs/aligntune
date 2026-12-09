# Reranker (cross-encoder) training

A reranker is a new embedding modality, `modality="reranker"`. A
cross-encoder reads one (query, document) pair at a time and returns one
relevance score, `s(q, d) = head(encoder("[CLS] q [SEP] d"))`. It is too
slow to search a corpus, so it reorders the top candidates of a first-stage
retriever (dense, sparse or BM25). A team with a working search system can
add one without re-indexing.

Training uses Sentence Transformers' `CrossEncoder`, `CrossEncoderTrainer`
and its `cross_encoder` losses, registered by name. AlignTune adds no loss of
its own. Nothing on this path imports Unsloth. The dense and sparse paths do
not change.

## API

```python
from aligntune.core.backend_factory import create_embedding_trainer

trainer = create_embedding_trainer(
    modality="reranker", backend="st", task="rerank",
    model_id="cross-encoder/ms-marco-MiniLM-L6-v2",
    loss="mnrl",                 # mnrl | cached_mnrl | bce | margin_mse | lambda
    num_negatives=4,             # MNRL in-batch negatives (ST default)
    use_lora=False,
    max_seq_length=512,
    output_dir="outputs/rerank", batch_size=16, learning_rate=2e-5, num_train_epochs=1,
)
# rows: query, positive, negative_1..negative_n   (or query, document, label for bce)
trainer.prepare_data(train_rows, eval_set, first_stage=candidates, first_stage_name="my retriever")
trainer.train()
report = trainer.evaluate(at_k=10, top_k=100)       # two-stage report, see below
comparison = trainer.comparison_report()            # base vs tuned, per-query scores kept
path = trainer.export("outputs/rerank/export")
model = trainer.load_export(path)                   # a CrossEncoder
```

`create_embedding_trainer(modality="reranker")` with nothing else gives the
same defaults. From the command line:

```bash
python -m aligntune.cli.finetune BAAI/bge-reranker-v2-m3 rows.jsonl --method embedding \
  --embedding-modality reranker --backend st --embedding-loss mnrl --max-steps 200
```

with the same settings in `recipes/configs/embedding/rerank.yaml`.

### How it plugs in

- `EmbeddingConfig(modality="reranker", ...)` returns a `RerankerConfig`
  (`core/embedding/config.py`), which adds the reranker fields and checks
  them. Text configs do not change.
- The losses are registered as `EmbeddingLossRegistry.register("reranker",
  "rerank", ...)` and the trainer as
  `BackendFactory.register_embedding_backend("reranker", "st", "rerank",
  RerankerTrainer)`, both on first use, as for the dense trainer.
  `RerankerTrainer` is also an `aligntune.trainers` entry point
  (`st_reranker`).
- `RerankerTrainer` (`backends/st/embedding/reranker.py`) subclasses
  `STTrainerBase` (shared with sparse training). It supplies the `CrossEncoder` loader,
  `CrossEncoderTrainer`, the row shaping for each loss and the two-stage
  report. Prompts and `encode_query`/`encode_document` do not apply; the
  trainer has `predict` and `rank` instead.

### Fields and defaults

| field | default | notes |
|---|---|---|
| `model_id` | `cross-encoder/ms-marco-MiniLM-L6-v2` | Small and English, for CI and fixtures. The recipe uses `BAAI/bge-reranker-v2-m3`. |
| `backend` | `"st"` | `"unsloth"` is refused with the reason (test 4). |
| `task` | `"rerank"` | The only task. |
| `loss` | `"mnrl"` | Also `cached_mnrl`, `bce`, `margin_mse`, `lambda`. |
| `num_labels` | `1` | Anything else is refused: rerankers always have just 1 output label. A checkpoint with more labels (an NLI model) is refused when it loads. |
| `num_negatives`, `scale` | `4`, `10.0` | The ST defaults for (Cached)MNRL: random in-batch negatives per query and the logit scale. Hard negatives come from the rows. |
| `teacher_model_id` | `None` | For `margin_mse` rows without a `label` column: the teacher scores them (raw logits, `Identity`). |
| `bce_pos_weight` | `None` | `pos_weight` of `BinaryCrossEntropyLoss`. Listwise rows become 1 positive and n negative pairs; set it to n to balance them. `None` leaves them unweighted. |
| `use_lora` | `False` | `True` wraps the model with PEFT `task_type="SEQ_CLS"`, so the score head is trained and saved (test 3). |
| `max_seq_length` | `512` | Query and document share it; the report gives the share of truncated pairs. |
| `rerank_top_k`, `at_k` | `100`, `10` | Defaults for `evaluate`. |
| `bf16` | `False` | Mixed precision only. Weights stay float32, so the trained model and its reload give the same scores. |

### Data

Two row shapes, normalised by `normalize_embedding_dataset(rows, "rerank")`
(`data/column_schemas.py`, `data/schemas.py`):

- listwise: `query, positive, negative_1 .. negative_n` (a single `negative`
  counts as one). Used by every loss.
- pairwise: `query, document, label` with a 0/1 label or a score in [0, 1].
  Used by `bce` only.

`mine_embedding_hard_negatives(rows, retriever, num_negatives=n)` mines the
negatives. At `n=1` (the default) it returns the same triplets as before, so
dense training is unchanged. Above 1 it returns `negative_1 .. negative_n`,
hardest first. Mine with the retriever used in production, so the negatives
have the difficulty the reranker will see.

The trainer converts the listwise rows into what each loss expects:

| loss | ST class | columns given to the loss | label |
|---|---|---|---|
| `mnrl` (default) | `MultipleNegativesRankingLoss` (Sigmoid, scale 10, 4 in-batch negatives) | query, positive, negative_1..n | none |
| `cached_mnrl` | `CachedMultipleNegativesRankingLoss` | same | none |
| `bce` | `BinaryCrossEntropyLoss` | query, document (one row per positive and per negative) | 1 / 0 |
| `margin_mse` | `MarginMSELoss` (`Identity`) | query, positive, negative_1..n | teacher logits for each document |
| `lambda` | `LambdaLoss` (`NDCGLoss2PPScheme`) | query, [positive, negatives] | [1, 0, ...] |

### Two-stage evaluation

`trainer.evaluate(first_stage=..., at_k=10, top_k=100)` mirrors production:

```
candidates = first_stage.top_k(query, k=top_k)
scores     = reranker.predict([(query, d) for d in candidates])
ndcg@at_k  = compare(sorted(candidates by scores), qrels)
```

`first_stage` can be precomputed candidates (`{query_id: [doc_id, ...]}` with
`first_stage_name`), a Sentence Transformers bi-encoder (ranked by cosine), an
object with `top_k(query, k)`, or `None` (rerank every document; for tiny
sets). With `None` the documents are shuffled with the config's `seed`
before reranking, since tied scores keep the candidate order and the
corpus built from rows lists every positive first. The evaluation set is a `RerankingEvalSet(queries, corpus, qrels)` or
`query, positive[, negative]` rows.

The report (`eval/metrics/reranking.py`) holds:

- `first_stage`: name, `top_k`, recall at `top_k`, queries with a relevant
  candidate, and the first stage's own nDCG@10, MRR@10 and MAP (no reranker).
  A score without these means little, so they are always there.
- `metrics`: nDCG@10, MRR@10 and MAP with `always_rerank_positives=False`,
  the headline. A positive the first stage missed stays missed, so a query
  whose candidates hold no positive scores 0.
- `always_rerank_positives_true`: the same with missed positives added to
  the candidates, as ST's `CrossEncoderRerankingEvaluator` does by default.
  It is an upper bound, never the headline.
- `truncated_share` (and pair length p50/p95), `latency` (ms per candidate
  set, mean, p50, p95, on the evaluation device) and per-query scores for a
  paired test.

nDCG uses the qrels grades as gains and an ideal ranking over every relevant
document, including missed ones. MAP divides by all relevant documents.

### Export and reload

`export(path)` writes the `CrossEncoder` with the provenance record
(`lexsi_provenance.json`) and `aligntune_embedding.json` (modality, dtype,
max length, activation, LoRA flag; no paths). `RerankerTrainer.load_export`
reloads it in float32; the unit test and every GPU run check that the scores
match the trained model within 1e-5. A LoRA export holds the adapter and the
score head (PEFT `modules_to_save`); `load_export` applies it to the base
model named in the adapter config. `export(path, merged=True)` writes a
standalone model with the adapter merged in and leaves the trained model as
it is.

`CrossEncoder.add_adapter(LoraConfig(task_type="SEQ_CLS"))` in
sentence-transformers 5.7 does not do this: the head stays frozen and is not
saved (checked on a tiny model). The trainer therefore wraps the
sequence-classification model with `peft.get_peft_model` itself.

## Compatibility

| | |
|---|---|
| Devices | CUDA, CPU (unit tests), MPS through `STTrainerBase`'s MPS handling (not run here: no Apple hardware) |
| Libraries | sentence-transformers 5.7.0 (CrossEncoderTrainer since 4.0.1), transformers 5.x, peft 0.18-0.20; no new package |
| Unsloth | Refused (see test 4) |
| Models | Any `*ForSequenceClassification` checkpoint with one label that `CrossEncoder` loads: BERT, XLM-RoBERTa, ELECTRA, ModernBERT, ... Layerwise and LLM rerankers are out of scope. |
| Serving | [Serving export](serving-export.md) |

## Results

Runs: one NVIDIA RTX A6000 (shared with other jobs), sentence-transformers
5.7.0, transformers 5.5.0, peft 0.18.0, torch 2.6.0, bf16 mixed precision with
float32 weights.

**Headline.** On FiQA, a reranker on top of a FiQA-fine-tuned retriever
lowers nDCG@10. Every reranker we ran, base or tuned, scores significantly
below the first stage alone (0.745). Tuning still improves the reranker
itself: MiniLM goes from 0.631 to 0.650, with every seed's interval above 0.

### Setup

- First stage: the fine-tuned EmbeddingGemma-300m export (fine-tuned on FiQA),
  loaded through its adapter, cosine, top 100. The same model is the first
  stage on SciFact and Climate-FEVER, where it is out of domain.
- Headline metrics use `always_rerank_positives=False`; the `True` upper
  bound is given beside nDCG@10. R@100 does not change with reranking.
- Verdicts: paired bootstrap over queries, 2,000 resamples, 95% interval.
  "sig" means the interval excludes 0, "n.s." that it does not. Tuned arms
  use seeds 42, 43 and 44; tables give the mean ± sd over seeds, and the
  intervals per seed.
- Training rows: FiQA 1,956 rows from the FiQA train pairs, SciFact 910
  rows from the official train qrels, each `query, positive, negative_1..4`,
  the negatives mined by the same first stage (top 50, relative margin 0.05).
  MiniLM: batch 16, lr 2e-5. bge-reranker-v2-m3: batch 8, lr 1e-5, gradient
  checkpointing. `max_seq_length` 512.

### Training length (dev)

Chosen on a dev split, never on test: 300 FiQA training queries held out
from the reranker's training rows, against their positives plus 4,000 pool
passages, ranked by the same first stage. The first stage was trained on
these queries, so this split is easy for it (first stage nDCG@10 0.908,
R@100 1.0). It is only a proxy for choosing the length.

| model | base | 1 epoch | 2 epochs | 4 epochs | chosen |
|---|---|---|---|---|---|
| MiniLM | 0.698 | 0.689 | 0.695 | 0.711 | 4 |
| bge-reranker-v2-m3 | 0.758 | 0.801 | 0.800 | not run | 1 |

### Test 1: does fine-tuning improve two-stage retrieval?

FiQA, held-out FiQA split: 400 queries, 5,061 passages. First stage
nDCG@10 0.745, MRR@10 0.792, MAP 0.689, R@100 0.954.

| arm | nDCG@10 | upper bound | MRR@10 | MAP |
|---|---|---|---|---|
| first stage only | 0.745 | | 0.792 | 0.689 |
| MiniLM base | 0.631 | 0.633 | 0.710 | 0.572 |
| MiniLM tuned, MNRL, 4 epochs | 0.650 ± 0.004 | 0.651 | 0.722 | 0.591 |
| bge-reranker-v2-m3 base | 0.681 | 0.683 | 0.742 | 0.621 |
| bge-reranker-v2-m3 tuned | not retrieved | | | |

| comparison (nDCG@10) | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| MiniLM tuned − base | +0.017 [+0.003, +0.032] | +0.023 [+0.009, +0.038] | +0.017 [+0.002, +0.032] |
| MiniLM tuned − first stage | −0.097 [−0.125, −0.072] | −0.091 [−0.118, −0.065] | −0.098 [−0.124, −0.071] |
| MiniLM base − first stage | −0.114 [−0.144, −0.087] | | |
| bge base − first stage | −0.064 [−0.091, −0.038] | | |

Per-seed tuned nDCG@10: 0.648, 0.654, 0.647.

SciFact, official test qrels: 300 queries, 5,183 documents. First stage
(the FiQA-tuned model, out of domain) nDCG@10 0.740, R@100 0.976.

| arm | nDCG@10 | upper bound | MRR@10 | MAP |
|---|---|---|---|---|
| first stage only | 0.740 | | 0.705 | 0.701 |
| MiniLM base | 0.704 | 0.709 | 0.670 | 0.662 |
| MiniLM tuned, MNRL, 4 epochs | 0.753 ± 0.005 | 0.760 | 0.717 | 0.714 |
| bge-reranker-v2-m3 base | 0.761 | 0.769 | 0.731 | 0.726 |
| bge-reranker-v2-m3 tuned | not run | | | |

| comparison (nDCG@10) | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| MiniLM tuned − base | +0.054 [+0.036, +0.073] | +0.043 [+0.026, +0.061] | +0.049 [+0.031, +0.069] |
| MiniLM tuned − first stage | +0.018 [−0.014, +0.052] | +0.008 [−0.025, +0.039] | +0.014 [−0.019, +0.050] |
| MiniLM base − first stage | −0.036 [−0.069, −0.002] | | |
| bge base − first stage | +0.021 [−0.016, +0.058] | | |

Reading:

- Tuning helps the reranker on both datasets, significantly for every seed:
  +0.019 on FiQA and +0.049 on SciFact (MiniLM, mean over seeds).
- On FiQA no reranker reaches the fine-tuned first stage. The first stage
  was trained on this domain (the dense FiQA run) and already ranks well; a general
  reranker, or one tuned on 1,956 rows, orders its top 100 worse.
- On SciFact, where the first stage is out of domain, the tuned MiniLM and
  the base bge are above it (+0.008 to +0.021), but none of these gains is
  significant on 300 queries.

### Test 2: which loss?

MiniLM, FiQA, 4 epochs, 3 seeds each. MarginMSE uses `BAAI/bge-reranker-v2-m3`
raw logits (`Identity`) as the teacher.

| loss | nDCG@10 (mean ± sd) | vs base, per seed | MNRL − this, per seed |
|---|---|---|---|
| MNRL (default) | 0.650 ± 0.004 | sig, sig, sig | |
| BCE | 0.615 ± 0.0005 | n.s. (−0.016, −0.015, −0.015) | +0.033 [+0.019, +0.048], +0.038 [+0.025, +0.052], +0.032 [+0.019, +0.044] |
| MarginMSE | 0.639 ± 0.001 | n.s. (+0.009, +0.009, +0.007) | +0.008 n.s., +0.014 [+0.002, +0.027], +0.010 n.s. |
| LambdaLoss | 0.648 ± 0.003 | sig, n.s., sig | −0.002, +0.009, −0.000, all n.s. |

MNRL beats BCE by 3.2 to 3.8 points, with every interval above 0.
The BCE arm ran without `pos_weight` on 1:4 pairs (one positive, four
negatives per row), so part of that gap may come from the class imbalance
rather than the loss; rerun it with `bce_pos_weight=4` before reading it
as a loss difference. LambdaLoss is level with MNRL; MarginMSE is slightly below. The test passes on
FiQA: MNRL ≥ BCE, so the default stays `mnrl`. The SciFact arm was not run
(see below). The failure condition needed BCE to win on both datasets, and
it lost on FiQA, so the SciFact arm cannot change the decision.

**Re-run, 10 November 2026** (seed 42 only, RTX 6000 Ada): BCE with
`bce_pos_weight=4` scored 0.6211 against 0.6451 for MNRL, so weighting the
positives closes little of the gap and the default stays `mnrl`. MNRL against
the untuned reranker (0.6309) was +0.0142 [-0.0003, +0.0290]: borderline on
this seed, where the run above had it significant on all three.

### Test 3: does LoRA work?

Not run on real data. The bge-reranker-v2-m3 full vs LoRA r16 comparison was
queued behind the bge test 1 runs when access to the workstation ended. The
unit tests check, on a tiny cross-encoder, that LoRA with `SEQ_CLS` keeps the
score head trainable, saves it, and reloads to the same scores and head
weights. LoRA stays supported, since nothing failed, but whether it lands
within 1 point of full fine-tuning is unverified.

### Test 4: the Unsloth finding

Confirmed with Unsloth 2026.7.2 on a four-pair fixture.
Neither model ships a `modules.json`.

| model | `CrossEncoder` load | `FastSentenceTransformer` load |
|---|---|---|
| `BAAI/bge-reranker-v2-m3` | `XLMRobertaForSequenceClassification`, 1 label, classifier present; logits 3.93 (relevant) vs −11.03 (irrelevant) | `[Transformer, Pooling]` over the bare `XLMRobertaModel`, no classifier, 1024-d vectors; cosine to the query 0.82 (relevant) vs 0.98 (irrelevant) |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | `BertForSequenceClassification`, 1 label, classifier present; logits 6.66 vs −11.20 | `[Transformer, Pooling]` over `BertModel`, no classifier, 384-d; cosine 0.95 vs 0.94 |

Unsloth silently drops the relevance head and returns a bi-encoder, which
for bge ranks the irrelevant passage first. Hence `backend="unsloth"` with
`modality="reranker"` raises with this reason.

### Test 5: harm control (Climate-FEVER)

MTEB ClimateFEVERHardNegatives: 1,000 test queries over 47,416 documents,
evaluation only, same first stage (out of domain).

| arm | nDCG@10 | MRR@10 | MAP |
|---|---|---|---|
| first stage only | 0.224 | 0.294 | 0.175 |
| MiniLM base | 0.267 | 0.352 | 0.203 |
| MiniLM tuned on FiQA, seeds 42 / 43 / 44 | 0.215 / 0.218 / 0.218 | | |

| comparison (nDCG@10) | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| base − first stage | +0.042 [+0.029, +0.055] | | |
| tuned − base | −0.052 [−0.059, −0.044] | −0.049 [−0.056, −0.041] | −0.049 [−0.057, −0.042] |
| tuned − first stage | −0.009 n.s. | −0.006 n.s. | −0.007 n.s. |

Harm found: the base MiniLM reranker helps here, and tuning it on FiQA
removes that gain (about −0.05, significant for every seed). The verdict is
"regressed", which a verdict gate would block. That gate is not built
yet; until it is, the experiment's own paired bootstrap gives the verdict.

### Latency, truncation, reload

| | MiniLM | bge-reranker-v2-m3 |
|---|---|---|
| ms per 100 candidates, FiQA (mean / p95) | 438 / 487 | 2,240 / 3,270 |
| ms per 100 candidates, SciFact (mean / p95) | 588 / 636 | 8,846 / 9,501 |
| truncated pairs at 512 tokens, FiQA | 5.3% | 6.3% |
| truncated pairs at 512 tokens, SciFact | 12.0% | 19.0% |

Latency is rough: the GPU was shared with other jobs, which shows in bge's
p95 and its SciFact figure. bge is still about 5x slower than MiniLM. Every
trained run reloaded its export with a max absolute score difference of 0.0
(tolerance 1e-5). MiniLM trained in 7 to 8 minutes for 4 epochs on FiQA.

### The sliding_window note

Serving export found that a merged EmbeddingGemma export written with
transformers 5.5 records a wrong `sliding_window` (257) in its
`config.json`. The first stage here loads through the adapter path, with the
base model from the Hub, so that file is never read and these results are
not affected.

### What was not run

Access to the GPU workstation ended (the GPU allotment ran out) before these
finished or were copied back:

- bge-reranker-v2-m3 tuned on FiQA (test 1): seeds 42 and 43 were running;
  their reports were never copied back, so there are no numbers. Seed 44 did
  not start.
- Test 3, LoRA vs full fine-tuning on bge-reranker-v2-m3.
- SciFact: bge-reranker-v2-m3 tuned, and the BCE and LambdaLoss arms of
  test 2.

### Pass or fail per test

| test | result |
|---|---|
| 1 | Passes for MiniLM: tuned beats base with every interval above 0 on FiQA, and on SciFact too; no tuned arm is significantly below base. bge-reranker-v2-m3 tuned: open (not retrieved). Separately, on FiQA every reranker is below the fine-tuned first stage. |
| 2 | Passes on FiQA: MNRL ≥ BCE (by 3.2 to 3.8 points); the default stays `mnrl`. SciFact arm not run. |
| 3 | Not run on real data. Unit tests pass; LoRA stays supported but is unverified. |
| 4 | Confirmed: no classifier under Unsloth. Recorded here; `backend="unsloth"` is refused. |
| 5 | Reported. Harm found: FiQA tuning lowers Climate-FEVER by about 0.05 against the base; the gate would block it. |
