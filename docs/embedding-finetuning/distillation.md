# Distillation from teacher scores

A cross-encoder (reranker) reads a query and a document together and scores
their relevance. It ranks better than a bi-encoder but is too slow to run over
a corpus. Distillation carries its graded scores into a fast bi-encoder: each
training row holds a query, its positive and K hard negatives, plus the
teacher's raw score for each of those K + 1 documents. The student learns to
reproduce the teacher's distribution over them.

This adds a teacher-scoring step and three losses for dense text retrieval
(`modality="text"`, `task="retrieval"`), all built on Sentence Transformers'
own losses: `distill_kl`, `margin_mse` and `distill_combined` (KL plus
0.1 x InfoNCE, Tamber et al., arXiv 2505.19274). The existing losses (`mnrl`,
`cached_mnrl`) and the reranker and sparse paths do not change.

## API

```python
from datasets import Dataset
from aligntune.core.embedding import EmbeddingConfig
from aligntune.backends.unsloth.embedding.embedding import UnslothEmbeddingTrainer
from aligntune.data import load_embedding_dataset, mine_embedding_hard_negatives, score_with_teacher

pairs = load_embedding_dataset("pairs.jsonl", "retrieval")                 # query, positive
mined = mine_embedding_hard_negatives(pairs, student_base, num_negatives=19)  # + negative_1..19
scored = score_with_teacher(
    mined, "BAAI/bge-reranker-v2-m3",
    revision=None,               # resolved to the Hub commit and recorded
    num_negatives=19, batch_size=64, max_length=512,
    cache_dir="teacher_cache",   # resumable; writes scored.jsonl + teacher_scores.json
)                                # query, positive, negative_1..19, label (20 raw logits)

config = EmbeddingConfig(
    task="retrieval", model_id="BAAI/bge-base-en-v1.5",
    loss="distill_combined",                 # distill_kl | margin_mse | distill_combined
    teacher_model="BAAI/bge-reranker-v2-m3", # must match the scored rows
    student_temperature=0.05, teacher_temperature=0.3,
    contrastive_temperature=0.01, contrastive_weight=0.1,
    kd_weight=None,                          # None: 1 / student_temperature**2
    teacher_mask_ratio=0.6,
)
trainer = UnslothEmbeddingTrainer(config)
train = load_embedding_dataset("teacher_cache/scored.jsonl", "retrieval", teacher_scores=True)
trainer.prepare_data(train)    # validates every score row, the column order and the teacher
trainer.train()                # logs distill_kl and distill_infonce beside loss
trainer.export("outputs/distilled")   # provenance carries the teacher and the settings
```

The same settings are in `recipes/configs/embedding/retrieval_distill.yaml`
(EmbeddingGemma student, LoRA).

### Teacher scoring: `score_with_teacher`

`aligntune.data.score_with_teacher(dataset, teacher, *, revision, num_negatives=19, batch_size=64, max_length=512, cache_dir=None, device=None, dtype=None, teacher_id=None, rows_per_chunk=256)`
(`data/embedding.py`).

- Input: `query, positive, negative_1 .. negative_K` rows from
  `mine_embedding_hard_negatives(num_negatives=K)`. Rows without the numbered
  negatives are refused with a pointer to the mining call.
- Scores: `CrossEncoder.predict(..., activation_fn=nn.Identity())`, so the
  label holds raw logits, never Sigmoid outputs (requirement 2; a Sigmoid
  squashes reranker logits and the temperatures then mean little). Scoring
  runs on the raw texts; the student's prompts are not applied.
- `teacher` is a Hub id or local path, loaded as a `CrossEncoder` at
  `revision` (bf16 on a GPU that has it, float16 otherwise, float32 on CPU),
  and refused if it has more than one output label. An already loaded model
  with `predict` is accepted too, named by `teacher_id`.
- Output: the rows plus `label = [T(q, positive), T(q, negative_1), ...]`.
  The teacher record is attached to the dataset (`teacher_metadata(dataset)`)
  and, with `cache_dir`, written as `teacher_scores.json`:

  ```json
  {"teacher": "BAAI/bge-reranker-v2-m3", "revision": "<resolved commit>",
   "activation": "identity", "scale": "raw_logits", "max_length": 512,
   "num_negatives": 19, "rows": 3000, "rows_sha256": "...", "complete": true,
   "stats": {"min": ..., "max": ..., "mean": ..., "p1": ..., "p99": ..., "max_row_spread": ...}}
  ```

- Resumable and batched (requirement 8): rows are scored in blocks of
  `rows_per_chunk` with `batch_size` pairs per forward pass, and each block is
  saved under `cache_dir/chunks/` as it finishes. A re-run with the same cache
  scores only the missing blocks. A cache written for other rows (by
  `rows_sha256`), another teacher, revision, activation, `max_length` or K is
  refused.
- `load_embedding_dataset(path, "retrieval", teacher_scores=True)` reloads
  `scored.jsonl` with the `teacher_scores.json` beside it as the dataset's
  teacher record.

### Data: `teacher_scores=True`

By default `normalize_embedding_dataset` keeps only the canonical retrieval
columns and drops `label`; it now logs a warning when it does. With
`teacher_scores=True` (retrieval only) it keeps `negative_1 .. negative_K`
and a `label` that must be a list of exactly K + 1 finite numbers per row; a
row of the wrong width raises with its index. The default path
(`num_negatives=1`, `query, positive, negative`) is unchanged.

### The three losses

All are registered under `("text", "retrieval")` in the existing
`_retrieval_loss`, and built in `core/embedding/distill.py`. Similarity is
cosine throughout.

| loss | built on | what it computes |
|---|---|---|
| `distill_kl` | ST `DistillKLDivLoss(student_temperature, teacher_temperature)` | `kd_weight x KL(softmax(t/τ_T) ‖ softmax(s/τ_S))` over the positive and the K negatives of each row |
| `margin_mse` | ST `MarginMSELoss` | MSE between the student's cosine margins `s_0 − s_j` and the teacher's `t_0 − t_j`; weight 1 |
| `distill_combined` | ST `DistillKLDivLoss` + a masked MNRL-style InfoNCE | `kd_weight x KL + contrastive_weight x InfoNCE` (Tamber et al. Eq. 2-3) |

The InfoNCE term of `distill_combined` is MNRL's softmax (scale
`1/contrastive_temperature` = 100) over the positive, the row's own negatives
and every other row's documents, except that a row's own negatives the teacher
rates close to its positive are left out (`-inf` logit): they are probably
relevant too. With the mask off it equals ST's `MultipleNegativesRankingLoss`
(`test_unmasked_infonce_equals_sentence_transformers_mnrl`).

The mask: teacher scores are min-max normalised with bounds clipped at the 1st
and 99th percentile of the **whole training set's** scores (`p1`, `p99`,
measured in `prepare_data`), and a negative is masked when
`norm(t_j) > teacher_mask_ratio x norm(t_0)`. Clipping keeps one extreme row
from compressing every other row into a narrow band. Built without
`prepare_data` (through `build_embedding_loss`), the loss clips each batch at
its own percentiles. `teacher_mask_ratio=None` masks nothing.

### Fields and defaults

| field | default | notes |
|---|---|---|
| `loss` | `None` (MNRL) | `distill_kl`, `margin_mse`, `distill_combined` (aliases `kl`, `distill_kl_div`, `marginmse`, `combined`). Not yet the default; see Decisions. |
| `teacher_model` | `None` | Required for a distillation loss. Checked against the scored dataset and recorded in provenance. |
| `teacher_revision` | `None` | When set, a dataset scored at another revision is refused. |
| `student_temperature` | `0.05` | τ_S (Tamber et al.). |
| `teacher_temperature` | `0.3` | τ_T (Tamber et al.). Also the temperature for the underflow warning. |
| `contrastive_temperature` | `0.01` | InfoNCE temperature of `distill_combined`. |
| `contrastive_weight` | `0.1` | Weight of the InfoNCE term; 0 gives KL only. |
| `kd_weight` | `None` | `None` resolves to `1/student_temperature**2` (400 at 0.05). |
| `teacher_mask_ratio` | `0.6` | In [0, 1], or `None` for no mask. |

A distillation loss with `task != "retrieval"`, without `teacher_model`, or
with the MNRL-only options `negative_sampling`/`hardness_strength` is refused
in the config. `modality="reranker"` keeps its own `margin_mse` and is not
affected (`test_reranker_margin_mse_is_unaffected`).

### Why `kd_weight = 1/τ_S²`

ST's `DistillKLDivLoss` multiplies its loss by `student_temperature**2`
(Hinton's gradient-scale correction). At τ_S = 0.05 that is 0.0025, so next to
an InfoNCE term of order 1 the KL term all but vanishes, while the run still
looks healthy. Tamber et al.'s text has no such factor. `kd_weight=None`
undoes it, which gives their balance of KL + 0.1 x InfoNCE. `kd_weight=1`
keeps ST's loss as it is; test 3 runs both (`kd on` / `kd off`).

### Validation before training

`prepare_data` (`STTrainerBase._check_teacher_scores`) runs over every row,
not the first batch as ST's own `check_teacher_targets` does:

- the text columns are exactly `query, positive, negative_1..K` in that order
  (the label's score order), and a `label` column exists;
- every label is K + 1 wide;
- every score is finite (NaN or inf raises with the row and column);
- the dataset's teacher record names `config.teacher_model` (and
  `teacher_revision`, when set), and its activation is `identity`;
- rows whose spread `(max − min)/τ_T` exceeds 100 are counted and warned
  about: a float32 softmax underflows their weakest candidates to zero. The
  count is returned in `trainer.teacher_stats["underflow_rows"]`.

A dataset without a teacher record (hand-built) trains with a warning that
its teacher cannot be checked.

### Logging and provenance

Each log entry holds the total `loss` and the terms as weighted in the loss:
`distill_kl` (already times `kd_weight`) and `distill_infonce` (already times
`contrastive_weight`) for `distill_combined`, `distill_kl` or `margin_mse`
for the single-term losses (`DistillComponentsCallback`). Under a Matryoshka
wrap the terms are summed over the dimensions, as the loss is, so they still
add up to it (`test_combined_composes_with_matryoshka`).

`export` adds `params.distillation` to `lexsi_provenance.json`: `teacher`,
`teacher_revision`, the full `teacher_record`, `teacher_score_stats`,
`student_temperature`, `teacher_temperature`, `contrastive_temperature`,
`contrastive_weight`, the resolved `kd_weight` and `teacher_mask_ratio`. The
teacher is also listed among the provenance inputs (`kind: teacher_model`).
The dataset hash already changes with the scores (`utils/provenance.py`).

## The three Sentence Transformers traps

| trap | how it is handled |
|---|---|
| `DistillKLDivLoss` needs a label of exactly `(B, N)` and at least 3 columns | `teacher_scores=True` and `prepare_data` refuse a label whose width is not K + 1, and columns out of the label's order; `score_with_teacher` always writes K + 1 scores. |
| ST multiplies the KL loss by `student_temperature**2` | `kd_weight=None` resolves to `1/τ_S²`; the resolved value is logged in the loss config and recorded in provenance, and both terms are logged separately so a vanishing term is visible. |
| `check_teacher_targets` checks the first batch only, returns on inf and only warns on underflow | `check_teacher_scores` runs over the whole column in `prepare_data`, raises on NaN and inf, and counts the underflow rows at the configured τ_T. |

## Requirements and acceptance tests

Tests are in `tests/test_embedding_distill.py` (offline, CPU, a 1-layer
random BERT and a stub teacher).

| # | requirement | how it is met | test |
|---|---|---|---|
| 1 | MUST: scoring step stores teacher id, revision, scale, max length | `score_with_teacher`, record attached to the dataset and in `teacher_scores.json` | `test_scores_are_raw_logits_per_document_in_column_order`, `test_scored_jsonl_reloads_with_its_teacher_record` |
| 2 | MUST: raw scores with `Identity` | `activation_fn=nn.Identity()`; single-label check on load | `test_scores_are_raw_logits_per_document_in_column_order` |
| 3 | MUST: K negatives in schema and mining; `num_negatives=1` unchanged | `teacher_scores=True` keeps `negative_1..K`; K-negative mining from the reranker work | `test_single_negative_mining_is_unchanged`, `test_needs_mined_negatives` |
| 4 | MUST: `distill_kl`, `margin_mse`, `distill_combined` on ST's losses | `core/embedding/distill.py`; no handwritten KL | `test_combined_is_weighted_st_kl_plus_weighted_infonce`, `test_unmasked_infonce_equals_sentence_transformers_mnrl`, `test_each_distill_loss_trains_and_logs_its_terms` |
| 5 | MUST: refuse another teacher or a mismatched score shape | `_check_teacher_scores`, `_teacher_row` | `test_scores_from_another_teacher_are_refused`, `test_label_of_wrong_width_is_refused_on_load`, `test_label_of_wrong_width_is_refused_by_prepare_data`, `test_columns_out_of_label_order_are_refused`, `test_a_cache_for_another_teacher_is_refused` |
| 6 | MUST: validate the whole column; warn above spread/τ_T 100 | `check_teacher_scores` | `test_nan_deep_in_the_scores_is_refused_before_training`, `test_wide_rows_warn_about_softmax_underflow` |
| 7 | MUST: teacher, revision, temperatures, KD weight in provenance | `params.distillation` | `test_provenance_records_teacher_temperatures_and_weight` |
| 8 | MUST: resumable, batched scoring | block cache in `cache_dir/chunks` | `test_interrupted_scoring_resumes_without_rescoring_finished_rows` |
| 9 | SHOULD: `distill_combined` the recommended corpus loss if test 1 passes | Test 1 failed, so it is **not** the recommended loss: the config default stays MNRL. The recipe `retrieval_distill.yaml` stays as an opt-in for the out-of-domain case (test 2) | - |
| 10 | SHOULD: sparse students via `SparseDistillKLDivLoss` | **Not done** (see below) | - |
| 11 | MAY: import FlagEmbedding `pos_scores`/`neg_scores` JSONL | **Not done** | - |

| acceptance test | test |
|---|---|
| A label of the wrong width raises in `prepare_data` (it used to be dropped silently) | `test_label_of_wrong_width_is_refused_by_prepare_data`; on load, `test_label_of_wrong_width_is_refused_on_load`; without `teacher_scores=True` the drop now warns, `test_retrieval_label_is_dropped_with_a_warning_by_default` |
| Scores from teacher A with `teacher_model="B"` raise when training starts | `test_scores_from_another_teacher_are_refused` |
| A NaN in row 5,000 raises before the first step | `test_nan_deep_in_the_scores_is_refused_before_training` |
| Tiny model, stub teacher, `distill_combined`: both terms in the loss, provenance lists teacher, temperatures and weight | `test_each_distill_loss_trains_and_logs_its_terms`, `test_combined_is_weighted_st_kl_plus_weighted_infonce`, `test_provenance_records_teacher_temperatures_and_weight` |
| Interrupted scoring re-run with the same cache does not rescore finished rows | `test_interrupted_scoring_resumes_without_rescoring_finished_rows` |
| `num_negatives=1` mining is identical to before | `test_single_negative_mining_is_unchanged` (compares with ST's `mine_hard_negatives(num_negatives=1, output_format="triplet")`) |

Also covered: config refusals (`test_distill_loss_needs_a_teacher_model`,
`test_distill_loss_is_retrieval_only`), the defaults and the resolved KD weight
(`test_defaults_follow_tamber_and_kd_weight_undoes_st_factor`), the recipe
(`test_recipe_builds_a_valid_config`), the mask
(`test_mask_leaves_out_negatives_the_teacher_rates_close_to_the_positive`)
and Matryoshka composition (point 9 of the plan,
`test_combined_composes_with_matryoshka`).

## What was not done

- **SHOULD 10, sparse students.** `SparseDistillKLDivLoss` is not wired to
  `modality="sparse"`; `config.distill_loss` is `None` for any modality but
  `text`, so a sparse config never reaches the distillation path. A follow-up once
  the dense result is in.
- **MAY 11, FlagEmbedding import.** No reader for its `pos_scores` /
  `neg_scores` JSONL. Converting one by hand into `negative_1..K` and `label`
  with a `teacher_scores.json` beside it works with the same loader.
- **Unsloth.** The Colab runs used the plain Sentence Transformers path
  (`UnslothEmbeddingTrainer` without Unsloth installed loads a plain
  `SentenceTransformer`). Nothing in the distillation code depends on
  Unsloth, but the combination was not run (an earlier experiment found Unsloth 2026.7.2
  fails to load a model under ST 6.2).
- **Three seeds for the best sweep setting.** Test 3's best setting has one
  seed; three are needed before adopting it. Not run, because the
  KD-off rows are effectively InfoNCE-only training (see test 3), so the
  setting is not a distillation setting to adopt.
- **Known limits found in review, not fixed in this PR:**
  - `margin_mse` fits the student's cosine margins (at most 2) to the
    teacher's raw-logit margins (up to about 20), with no scale on the
    student side, so it cannot fit and collapses (test 1). A student-side
    scale is the fix; until then `margin_mse` should not be used.
  - SciFact: 181 documents relevant to test queries are also training
    positives (the standard BEIR train/test split), which favours arms that
    memorise positives (Gemma MNRL, 0.871).
  - Test 2 measures FiQA to Climate-FEVER drift, not exactly the harm setting
    in Tamber et al.
  - The mask's score bounds come from the whole dataset in `prepare_data` but
    from each batch when the loss is built outside the trainer.
  - Offline runs record the teacher revision as `None`; online runs record
    the hash, so the two do not match each other's sidecar.
  - The dense plain-ST path loads weights in bf16 when `config.bf16` is set;
    the runs used fp32 weights with bf16 autocast (`extra_training_args`).

## Results

nDCG@10 is on a 0-1 scale; 1 point = 0.01.

**Summary.** With an off-the-shelf teacher that is barely better than the
student, distillation does not beat plain contrastive training (MNRL) on the
target data (test 1 fails). It does protect the student on an unseen domain
(test 2 passes, strongly for EmbeddingGemma). A FiQA-tuned teacher brings
`distill_combined` level with MNRL, not above it (test 4). The published
temperatures are not the best setting, but the settings that score higher
are the ones with the teacher term switched off (test 3).

### Setup

- GPU: one NVIDIA L4 (24 GB), Google Colab. BGE: fp32 weights with bf16
  autocast and gradient checkpointing. Packages: Python 3.13.16, torch
  2.14.1+cu130, transformers 5.22.1, sentence-transformers 6.2.0, datasets
  4.8.5, peft 0.21.2; no Unsloth.
- Teacher `BAAI/bge-reranker-v2-m3` at revision
  `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`, raw logits, max length 512. On
  the FiQA rows its scores run from -11.06 to 10.5 (p1 -9.88, p99 3.83;
  widest row spread 19.5).
- Students `BAAI/bge-base-en-v1.5` (full fine-tuning, batch 16, lr 2e-5, 1
  epoch, max length 256, seeds 42/43/44) and `google/embeddinggemma-300m`
  (LoRA r16, lr 1e-4, batch 8, 1 epoch, seed 42 only).
- Data: FiQA split (400 held-out queries, 5,061 passages, 3,000
  training rows); SciFact, the official test qrels (300 queries, 5,183
  documents, 916 training rows after 3 rows without enough negatives were
  dropped). K = 19 negatives mined by each student's base model (top of the
  first 100, no margin filter) from a pool without eval passages; 0 known
  positives among the negatives. Climate-FEVER (1,000 queries, 47,416
  documents) is used for evaluation only.
- Verdicts: paired bootstrap over queries, 2,000 resamples, 95% interval,
  per seed and on seed-averaged per-query scores.

### Teacher reference

The teacher reranking BGE's top 100 is not significantly better than BGE
alone: FiQA 0.6691 vs 0.6539 (+0.0152 [-0.0096, +0.0396] n.s.), SciFact
0.7401 vs 0.7344 (+0.0057 [-0.0230, +0.0372] n.s.). The pass rule says to
stop if the teacher does not beat the student; it is not significantly
better, so the runs went ahead to measure whether that matters, and it does
(test 1).

### Test 1: is combined better than contrastive?

nDCG@10, BGE mean ± sd over 3 seeds; EmbeddingGemma one seed.

| arm (loss) | BGE FiQA | BGE SciFact | Gemma FiQA | Gemma SciFact |
|---|---|---|---|---|
| base (no training) | 0.6539 | 0.7344 | 0.7062 | 0.7723 |
| mnrl (contrastive, in-batch + mined negatives) | **0.6720 ± 0.0024** | **0.7857 ± 0.0023** | **0.7031** | **0.8706** |
| distill_combined (KL × kd_weight + 0.1 × masked InfoNCE) | 0.6356 ± 0.0059 | 0.7742 ± 0.0023 | 0.7016 | 0.7802 |
| distill_kl (KL only) | 0.6054 ± 0.0029 | 0.7585 ± 0.0011 | 0.6680 | 0.7715 |
| margin_mse (score-gap MSE) | 0.2264 ± 0.0069 | 0.6607 ± 0.0027 | 0.1313 | 0.4681 |
| teacher_rerank (reference) | 0.6691 | 0.7401 | - | - |

| comparison (seed-averaged) | BGE FiQA | BGE SciFact | Gemma FiQA | Gemma SciFact |
|---|---|---|---|---|
| combined − MNRL | -0.0365 [-0.0542, -0.0190] sig − | -0.0114 [-0.0264, +0.0027] n.s. | -0.0015 n.s. | -0.0904 sig − |
| distill_kl − MNRL | -0.0666 sig − | -0.0272 sig − | -0.0351 sig − | -0.0991 sig − |
| margin_mse − MNRL | -0.4456 sig − | -0.1250 sig − | -0.5717 sig − | -0.4025 sig − |
| MNRL − base | +0.0181 sig + | +0.0513 sig + | -0.0031 n.s. | +0.0982 sig + |
| combined − base | -0.0183 sig − | +0.0399 sig + | -0.0046 n.s. | +0.0078 n.s. |

Every seed agrees in sign. R@100 follows the same order (BGE FiQA: MNRL
0.9235, combined 0.9024, base 0.9081). **Verdict: fail** (combined ≤ MNRL on
both datasets for BGE). Gemma SciFact MNRL (+0.098) is likely inflated by the
train/test document overlap noted above.

### Test 2: does it stop harm (Climate-FEVER)?

Trained on FiQA, evaluated on Climate-FEVER (nDCG@10).

| arm | BGE (3 seeds) | Gemma (seed 42) |
|---|---|---|
| base | 0.2691 | 0.2505 |
| mnrl | 0.2573 ± 0.0067 | 0.1211 |
| distill_combined | **0.2883 ± 0.0025** | **0.2594** |

| comparison | BGE | Gemma |
|---|---|---|
| MNRL − base | -0.0118 [-0.0196, -0.0038] sig − | -0.1294 [-0.1424, -0.1167] sig − |
| combined − base | +0.0191 [+0.0125, +0.0260] sig + | +0.0089 [+0.0016, +0.0161] sig + |
| combined − MNRL | +0.0309 [+0.0240, +0.0377] sig + | +0.1383 [+0.1249, +0.1516] sig + |

**Verdict: pass.** MNRL fine-tuning hurts the unseen domain (badly for
Gemma: 481 queries worse, 63 better); `distill_combined` does not hurt it and
slightly improves it, on every seed.

### Test 3: do the published temperatures hold?

BGE, FiQA, seed 42. τ_T teacher temperature, τ_S student temperature; "KD
weight on" is `kd_weight = 1/τ_S²` (the published balance), "off" is
`kd_weight = 1` (ST as it is).

| τ_T | τ_S | KD weight | nDCG@10 | R@100 | underflow rows |
|---|---|---|---|---|---|
| 0.1 | 0.02 | on | 0.6380 | 0.8977 | 708 |
| 0.1 | 0.02 | off | 0.6786 | 0.9233 | 708 |
| 0.1 | 0.05 | on | 0.6296 | 0.9019 | 708 |
| 0.1 | 0.05 | off | 0.6790 | 0.9233 | 708 |
| 0.3 | 0.02 | on | 0.6381 | 0.8977 | 0 |
| 0.3 | 0.02 | off | 0.6795 | 0.9233 | 0 |
| **0.3** | **0.05** | **on (published)** | **0.6338** | 0.9015 | 0 |
| 0.3 | 0.05 | off | 0.6793 | 0.9233 | 0 |
| 1.0 | 0.02 | on | 0.6457 | 0.9030 | 0 |
| 1.0 | 0.02 | off | 0.6795 | 0.9233 | 0 |
| 1.0 | 0.05 | on | 0.6422 | 0.9081 | 0 |
| 1.0 | 0.05 | off | 0.6797 | 0.9233 | 0 |

Best `tt1.0_ts0.05_kdoff`, +0.0458 [+0.0303, +0.0611] over the published
setting; swing 0.050. **Verdict: not pass, warn (swing ≥ 3 points).** But
the six KD-off rows are the same run in effect: with `kd_weight = 1` the KL
term is multiplied by τ_S² (0.0025 or 0.0004), so it is about 1% of the loss
or less and the temperatures change nothing (identical R@100, nDCG within
0.001). They are InfoNCE-only training at τ_c = 0.01 with the teacher mask,
which scores slightly above MNRL (0.679 vs 0.672). Among the KD-on settings
a softer teacher helps a little (τ_T = 1.0: 0.642-0.646 vs 0.630-0.638); none
reaches MNRL. τ_T = 0.1 puts 708 of 3,000 rows past the underflow warning.

### Test 4: a teacher tuned on the target

A separate run fine-tuned bge-reranker-v2-m3 on FiQA training rows (MNRL,
4 negatives, 1 epoch, lr 1e-5), cross-fitted in two folds by a hash of the
query (each fold's teacher scores only the other fold; 1,516 / 1,484 rows), and
rescored the same 3,000 rows. `distill_combined` with these scores, BGE, FiQA,
3 seeds: **0.6688 ± 0.0003**.

| comparison (seed-averaged) | nDCG@10 delta |
|---|---|
| tuned-teacher combined − off-the-shelf combined | +0.0333 [+0.0165, +0.0503] sig + |
| tuned-teacher combined − MNRL | -0.0032 [-0.0137, +0.0065] n.s. |
| tuned-teacher combined − base | +0.0150 [+0.0014, +0.0292] sig + |

A better teacher closes the gap to MNRL but does not pass it. Tuning and
rescoring took 2,731 s on the L4.

### Test 5: what does scoring cost?

Scoring 3,000 FiQA rows × 20 documents (60,000 pairs) took 339 s on the L4
(5.65 s per 1,000 pairs); K = 7 would be about 24,000 pairs, about 136 s
(estimated from that rate). Training with K = 7 took 257 s against 879 s for
K = 19. nDCG@10 at K = 7 is 0.6382 against 0.6335 at K = 19 (same seed):
K19 − K7 -0.0047 [-0.0124, +0.0030] n.s. Seven negatives are enough here.

### Loss terms

Logged terms, as weighted in the loss (KL already times `kd_weight`, InfoNCE
times 0.1), mean over training for `distill_combined`:

| run | KL mean | InfoNCE mean | KL / InfoNCE |
|---|---|---|---|
| BGE FiQA (3 seeds) | 1.96 | 0.28-0.29 | 6.7-6.9 |
| BGE SciFact (3 seeds) | 1.19-1.21 | 0.075-0.082 | 14.7-16.1 |
| Gemma FiQA | 1.51 | 0.23 | 6.6 |
| Gemma SciFact | 0.69 | 0.014 | 48.7 |

With the KD weight on, the teacher term is 7-50 times the label term, so the
student mostly copies the teacher. With it off, the ratio falls by 1/τ_S²
(400 at τ_S = 0.05), to well under 0.1. `margin_mse` stays at a mean loss of
about 20-38, which is the scale mismatch above.

### Pass or fail per test

| test | result |
|---|---|
| 1 | **Fail**: combined below MNRL on FiQA (sig) and SciFact (n.s.) for BGE |
| 2 | **Pass**: combined does not drop on Climate-FEVER; MNRL does (BGE and Gemma) |
| 3 | **Not pass, warn**: best setting +4.6 points, but it is the KD-off (InfoNCE-only) regime; swing 5 points |
| 4 | Tuned teacher: +3.3 points over the off-the-shelf teacher, level with MNRL (n.s.) |
| 5 | K = 7 as good as K = 19 (n.s.), about 3× cheaper to train, 2.5× fewer pairs to score |
