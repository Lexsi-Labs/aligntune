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

The command line has no `aligntune finetune` subcommand; run the module:

```bash
python -m aligntune.cli.finetune google/embeddinggemma-300m train.jsonl \
    --method embedding --embedding-task retrieval --precision bf16
python -m aligntune.cli.finetune BAAI/bge-reranker-v2-m3 rows.jsonl --method embedding \
    --embedding-modality reranker --backend st
```

Worked examples: the FiQA case-study notebooks in `notebooks/case_studies/`
(`embedding_st_fiqa.ipynb`, `embedding_unsloth_fiqa.ipynb`).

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
