# Case Studies

Author: Pratinav Seth (Lexsi Labs, AI Safety).

End-to-end studies in `notebooks/case_studies/`. Each one runs a real model on
real data, states its thresholds before the run, and is saved with its outputs,
so you can read the results without running it. Every notebook also has a
smoke mode (`ALIGNTUNE_NB_SMOKE=1`) that runs the same code path with tiny
models and a few synthetic rows, as a quick check that the code runs.

Runtimes are for the saved run on one NVIDIA RTX 6000 Ada (48 GB), as printed
by the notebook's last cell, except where noted.

| Notebook | What it shows | Backend | Runtime |
|---|---|---|---|
| [`embedding_st_fiqa.ipynb`](https://github.com/Lexsi-Labs/aligntune/blob/main/notebooks/case_studies/embedding_st_fiqa.ipynb) | Full fine-tune of `BAAI/bge-base-en-v1.5` for financial QA (FiQA): MNRL against distillation from a cross-encoder teacher, scored on FiQA and on Climate-FEVER, a domain nothing is trained on. MNRL gains in-domain and loses out of domain; distillation does the reverse. | Sentence Transformers (`backend="st"`) | 17.6 min |
| [`embedding_unsloth_fiqa.ipynb`](https://github.com/Lexsi-Labs/aligntune/blob/main/notebooks/case_studies/embedding_unsloth_fiqa.ipynb) | The same study as a LoRA on `google/embeddinggemma-300m`, with time and memory per step, a merged export and a reload check. MNRL roughly halves Climate-FEVER; distillation keeps it. | Unsloth (`backend="unsloth"`) | 25.2 min |
| [`loop_dory_trl.ipynb`](https://github.com/Lexsi-Labs/aligntune/blob/main/notebooks/case_studies/loop_dory_trl.ipynb) | Post-trains the looped transformer Dory 1.0 4B: SFT with a sampled loop depth, GSM8K accuracy, speed and memory at depths 1 to 4, loop-card reload, and what benign SFT and DPO do to refusals at each depth. | TRL | about 74 min (from the saved cell timings; this notebook does not print its GPU) |
| [`loop_inkling_unsloth.ipynb`](https://github.com/Lexsi-Labs/aligntune/blob/main/notebooks/case_studies/loop_inkling_unsloth.ipynb) | 4-bit QLoRA of the looped mixture-of-experts model Inkling 2 Mini on one 48 GB GPU: the loop gates stay unquantized, response-only loss, loop-card reload, accuracy, speed and memory at depths 1 to 4, and the refusal of `loop.sampling` on Unsloth. | Unsloth | 65.5 min (`max_seq_length` 512) |

Most of the time goes to evaluation, not training: each FiQA training run takes
about 4 to 5 minutes, Dory's 300-step SFT about 6 minutes and Inkling's 60
steps about 7 minutes.

## Coming next

Three more case studies are planned. They are not in the repository yet, and
their results will be added here when the notebooks are.

| Study | What it will show | Status |
|---|---|---|
| Hindi retrieval with EmbeddingGemma | Fine-tuning `google/embeddinggemma-300m` for Hindi retrieval on MIRACL. | Planned |
| Hindi post-training of a looped model | Hindi post-training of a looped model, and the gap between its safety in English and in Hindi. | Planned |
| Retriever plus reranker for financial search | A fine-tuned retriever followed by a fine-tuned reranker, scored as a two-stage search pipeline. | Planned |

## Running them

```bash
git clone https://github.com/Lexsi-Labs/aligntune.git
cd aligntune
pip install -e .                     # the Unsloth notebooks also need Unsloth, see below
jupyter notebook notebooks/case_studies/
```

The two Unsloth notebooks need the Unsloth backend
([Installation](../getting-started/installation.md#unsloth)). The Dory and
Inkling checkpoints need `transformers==5.24.1`, which the base install pins.
See [Embedding Fine-Tuning](../embedding-finetuning/index.md) and
[Looped Models](../compatibility/looped-models.md) for the APIs the notebooks use.
