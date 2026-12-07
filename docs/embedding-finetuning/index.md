# Embedding Fine-Tuning

Author: Saksham Bansal (Lexsi Labs). Lead and release author: Pratinav Seth
(Lexsi Labs, AI Safety), who also ran the 10 November 2026 re-runs.

AlignTune trains embedding models as well as generative ones: dense
embedders, sparse (SPLADE-style) retrievers and rerankers (cross-encoders).
Training runs on Sentence Transformers' trainers and losses; AlignTune adds the
config, data checks, evaluation before and after training, export with
provenance, and serving export.

| Modality | `modality=` | Backend | Page |
|---|---|---|---|
| Dense embeddings (EmbeddingGemma and compatible encoders) | `text` (default) | `unsloth` or `st` | [Trainer](trainer.md) |
| Sparse retrieval | `sparse` | `st` | [Sparse](sparse.md) |
| Reranker | `reranker` | `st` | [Reranker](reranker.md) |

```python
from aligntune.core.backend_factory import create_embedding_trainer

trainer = create_embedding_trainer(modality="sparse")   # or "text", "reranker"
```

## Quick start: dense retrieval

One retrieval run from load to export. Rows are `query`, `positive` and an
optional `negative` ([Datasets](datasets.md)); the file below ships with the
repository.

```python
from aligntune.core.backend_factory import create_embedding_trainer
from aligntune.data import load_embedding_dataset

rows = load_embedding_dataset("examples/data/embedding/retrieval.jsonl", "retrieval")
split = rows.train_test_split(test_size=0.25, seed=42)

trainer = create_embedding_trainer(
    backend="unsloth",            # or "st": a plain Sentence Transformers model, no Unsloth
    task="retrieval",             # also "similarity", "duplicate", "class_aware"
    model_id="google/embeddinggemma-300m",
    output_dir="outputs/embedding",
    use_lora=True, lora_r=16, lora_alpha=32,
    max_seq_length=256, batch_size=2, learning_rate=2e-5, num_train_epochs=1,
)
trainer.prepare_data(split["train"], split["test"])
trainer.train()                               # scores the untouched model on the eval split first
print(trainer.comparison_report()["delta"])   # Recall@k / MRR@10 after minus before

adapter = trainer.export("outputs/embedding/adapter")
model = trainer.load_export(adapter)          # a SentenceTransformer with the training prompts
vectors = model.encode_query(["what is a bond ladder?"])
```

- **Backends.** `backend="unsloth"` loads the model with Unsloth's
  `FastSentenceTransformer` on CUDA (install Unsloth first, see
  [Installation](../getting-started/installation.md#unsloth)). Naming it on Apple
  MPS or CPU is an error unless `allow_backend_fallback=True`; left unset, the
  default falls back there to a plain `SentenceTransformer` with PEFT LoRA, with
  a warning.
  `backend="st"` always uses a plain `SentenceTransformer`, with LoRA when
  `use_lora=True` or full fine-tuning when `use_lora=False`. Training is
  Sentence Transformers' own trainer in both cases.
- **4-bit.** `load_in_4bit=True` needs LoRA and Unsloth on CUDA.
- **Export.** `export(path)` writes the adapter (or, after a full fine-tune,
  the whole model) with `lexsi_provenance.json` and the load settings in
  `aligntune_embedding.json`. `export(path, merged=True)` folds the LoRA into
  the base weights and needs a model loaded by Unsloth; on `backend="st"` it
  raises `ValueError`. `trainer.export_serving(path, target="vllm")` (or
  `"gguf"`, `"ollama"`) writes a served model and checks it
  ([Serving export](serving-export.md)).
- **Sparse and reranker** models use the same calls with
  `modality="sparse"` or `modality="reranker"` (always `backend="st"`); see
  [Sparse](sparse.md) and [Reranker](reranker.md).

The command line has no `aligntune finetune` subcommand; run the module:

```bash
python -m aligntune.cli.finetune google/embeddinggemma-300m train.jsonl \
    --method embedding --embedding-task retrieval --precision bf16
python -m aligntune.cli.finetune BAAI/bge-reranker-v2-m3 rows.jsonl --method embedding \
    --embedding-modality reranker --backend st
```

Worked examples: the FiQA case-study notebooks in `notebooks/case_studies/`
(`embedding_st_fiqa.ipynb`, `embedding_st_fiqa_mps.ipynb`, `embedding_unsloth_fiqa.ipynb`) and the
retriever plus reranker notebook `rag_retriever_reranker_fiqa.ipynb`; see
[Case Studies](../notebooks/case-studies.md).

Serving export (vLLM, llama.cpp GGUF, Ollama) goes through `aligntune export`;
see [Serving export](serving-export.md).

## Pages

- [Datasets](datasets.md): the four row formats and their checks.
- [Losses](losses.md): the default loss per task and the alternatives.
- [Evaluation and export](evaluation-export.md): metrics per Matryoshka
  dimension, `export` and `load_export`.
- [Sparse retrieval](sparse.md), [Reranker](reranker.md),
  [Serving export](serving-export.md).
- [Distillation](distillation.md): dense retrieval trained on
  cross-encoder teacher scores (`distill_kl`, `margin_mse`,
  `distill_combined`), with FiQA and SciFact results.

Recipes are in `recipes/configs/embedding/`. Some results were re-run with one
seed on 10 November 2026; where that changes a published conclusion, the page
says so.
