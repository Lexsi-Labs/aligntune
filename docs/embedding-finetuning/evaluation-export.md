# Embedding evaluation and export

`evaluate_embedding` accepts a canonical embedding dataset and reports metrics at
every requested Matryoshka dimension:

| Task | Metrics |
| --- | --- |
| Retrieval | Recall@1, Recall@10, MRR@10 |
| Similarity | Spearman correlation |
| Duplicate | Precision, recall, F1 at `threshold`; `best_threshold`, `best_f1` |
| Class-aware | Leave-one-out kNN accuracy; `k` is capped at the smallest class size minus one (reported as `knn_k`) |

Retrieval ranks each unique query against a deduplicated corpus: a document's
identity is its exact text, so queries that share a positive are scored
against the same corpus entry. Rows with the same query text are merged, and
all their positives count as relevant (Recall@k is the fraction of relevant
documents in the top k; MRR@10 uses the first relevant hit). Texts in an
optional `negative` column are added to the corpus as distractors.

Duplicate detection predicts a match when cosine similarity is at least
`EmbeddingConfig.duplicate_threshold` (default 0.5). The report also gives the
threshold that maximises F1 on the evaluated set (`best_threshold`,
`best_f1`); it is tuned on that set, so choose it on a validation split and
confirm on a separate test split.

Every dimension also reports average off-diagonal cosine similarity and the
effective rank of the embedding matrix. `compare_embedding_models` returns
before, after, and delta sections generated from identical inputs;
`compare_reports` does the same for two existing reports.

The trainer's `evaluate()` scores the eval dataset given to `prepare_data`, or
`evaluate(dataset=...)`. It never falls back to the training data silently:
scoring the training split needs `evaluate(allow_train_eval=True)` or
`EmbeddingConfig.allow_train_eval=True`, emits a warning, and sets
`report["split"] = "train"` (otherwise `"eval"` or `"custom"`). Missing
datasets or columns raise a `ValueError` naming what is missing.

With an eval dataset and `EmbeddingConfig.eval_baseline=True` (the default),
`train()` evaluates the untouched model on the eval split first and stores it
as `trainer.baseline_report`. After training, `trainer.comparison_report()`
returns `before`, `after`, and per-dimension `delta` sections plus run metrics.

`EmbeddingRunMonitor` records wall time and, on CUDA, peak allocated and
reserved memory (`peak_gpu_vram_allocated_bytes`,
`peak_gpu_vram_reserved_bytes`; `peak_gpu_vram_bytes` remains as an alias of
the allocated value). On MPS the same two fields hold the largest
`torch.mps.current_allocated_memory()` (tensors) and
`torch.mps.driver_allocated_memory()` (everything Metal holds, including cached
blocks) seen during training: the trainer samples them every step, before the
periodic `torch.mps.empty_cache()`, and once at exit. On CPU, or when nothing
was measured, all three are `None`, not 0.
The Unsloth embedding trainer includes these values under `run` in
its default evaluation report. `run_mteb` provides an optional lazy MTEB path
using the MTEB 2.x `get_tasks` + `evaluate` API (`output_folder` becomes a
`ResultCache`); MTEB 1.x installs without `mteb.evaluate` use `MTEB(...).run`.
MTEB is not added to AlignTune's required dependencies.

The embedding metrics are registered with `register_metric` in both
`aligntune.eval.registry.EvalRegistry` and `aligntune.eval.core.EvalRegistry`
as `embedding_retrieval`, `embedding_similarity`, `embedding_duplicate` and
`embedding_class_aware`. `get_metric(name)` returns
`func(model, dataset, **kwargs)`, which gives the full `evaluate_embedding`
report; `list_metrics()` lists exactly what is registered.

`trainer.export(path, merged=False, overwrite=False)` saves the adapter (or
merged encoder) through `CheckpointManager.export_checkpoint(..., model=...)`.
With a supplied model, the export path may not overlap the source checkpoint
or contain the checkpoint directory, and a non-empty path is refused unless
`overwrite=True`, which replaces its contents. Exporting a saved checkpoint
without `model` behaves as before.

The exported `lexsi_provenance.json` is portable. `inputs` holds
`provenance_input` entries for the base model (with `revision` when the model
card records one) and for the train and eval datasets (name, local sources by
basename, `split`, `rows`, `columns`, and a row-content `sha256`). `params`
holds the embedding configuration (task, loss, LoRA and 4-bit settings),
`merged`, `loss_class` and `dependencies`, the installed versions of
torch, transformers, sentence-transformers, peft and datasets (plus unsloth
for `backend="unsloth"`). Local
paths are written relative to the export directory, or as basenames when
outside it, so the manifest has no absolute machine paths.

Run the no-network CPU tests with:

```powershell
$env:PYTHONPATH = "src"; python -m pytest tests/test_embedding_eval_export.py tests/test_embedding_export.py -q
```

They cover all task metrics (including shared positives, distractor
negatives, and the duplicate threshold sweep), multiple dimensions, collapse
monitors, the eval-split guard, the baseline/comparison report from a tiny
training run, `_encode` truncation handling, the MTEB 2.x and legacy paths
with a fake `mteb` module, resource monitoring, provenance export, model
reload, and embedding generation from the reloaded artifact.
