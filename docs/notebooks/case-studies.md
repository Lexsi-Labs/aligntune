# Case Studies

Author: Pratinav Seth (Lexsi Labs, AI Safety).

End-to-end studies in `notebooks/case_studies/`. Each one runs a real model on
real data, states its thresholds before the run, and is saved with its outputs,
so you can read the results without running it. Every notebook also has a
smoke mode (`ALIGNTUNE_NB_SMOKE=1`) that checks the code with tiny models and a
few synthetic rows instead of the real ones.

Runtimes are end-to-end executions of each notebook, one after another on one NVIDIA RTX 6000 Ada (48 GB),
with the released package installed from its wheel; the MPS notebook's runtime is from an Apple M3 Max.

| Notebook | What it shows | Backend | Runtime |
|---|---|---|---|
| [`embedding_st_fiqa.ipynb`](https://github.com/Lexsi-Labs/aligntune/blob/main/notebooks/case_studies/embedding_st_fiqa.ipynb) | Full fine-tune of `BAAI/bge-base-en-v1.5` for financial QA (FiQA): MNRL against distillation from a cross-encoder teacher, scored on FiQA and on Climate-FEVER, a domain nothing is trained on. MNRL gains in-domain and loses out of domain; distillation does the reverse. | Sentence Transformers (`backend="st"`) | 16.1 min |
| [`embedding_st_fiqa_mps.ipynb`](https://github.com/Lexsi-Labs/aligntune/blob/main/notebooks/case_studies/embedding_st_fiqa_mps.ipynb) | `embedding_st_fiqa.ipynb` sized for one Apple Silicon Mac: 400 training pairs, 7 negatives, one seed. It picks CUDA, then MPS, then CPU, and checks that the model sits on that device. | Sentence Transformers (`backend="st"`) | 28.4 min (MPS) |
| [`embedding_unsloth_fiqa.ipynb`](https://github.com/Lexsi-Labs/aligntune/blob/main/notebooks/case_studies/embedding_unsloth_fiqa.ipynb) | The same study as a LoRA on `google/embeddinggemma-300m`, with time and memory per step, a merged export and a reload check. MNRL roughly halves Climate-FEVER; distillation keeps it. | Unsloth (`backend="unsloth"`) | 23.5 min |
| [`loop_dory_trl.ipynb`](https://github.com/Lexsi-Labs/aligntune/blob/main/notebooks/case_studies/loop_dory_trl.ipynb) | Post-trains the looped transformer Dory 1.0 4B: SFT with a sampled loop depth, GSM8K accuracy, speed and memory at depths 1 to 4, loop-card reload, and what benign SFT and DPO do to refusals at each depth. | TRL | 84.8 min |
| [`loop_dory_grpo.ipynb`](https://github.com/Lexsi-Labs/aligntune/blob/main/notebooks/case_studies/loop_dory_grpo.ipynb) | GRPO on Dory 1.0 4B at loop depth 2 (60 steps, math-correctness reward), then the base model and the adapter scored on 200 GSM8K test problems at depths 1 to 4. | TRL | about 75 min |
| [`loop_dory2_trl.ipynb`](https://github.com/Lexsi-Labs/aligntune/blob/main/notebooks/case_studies/loop_dory2_trl.ipynb) | Post-trains NVIDIA Dory 2.0 4B (a hybrid looped model): LoRA SFT with a sampled loop depth, GSM8K accuracy, speed and memory at depths 1 to 4 for the base model and the adapter, loop-card reload and merge. In the saved run the short SFT scores below the base model at every depth. | TRL | 9.4 min |
| [`loop_inkling_unsloth.ipynb`](https://github.com/Lexsi-Labs/aligntune/blob/main/notebooks/case_studies/loop_inkling_unsloth.ipynb) | 4-bit QLoRA of the looped mixture-of-experts model Inkling 2 Mini on one 48 GB GPU (needs a 40 GB GPU or larger): the loop gates stay unquantized, response-only loss, loop-card reload, accuracy, speed and memory at depths 1 to 4, and the refusal of `loop.sampling` on Unsloth. | Unsloth | 65.5 min (`max_seq_length` 512) |
| [`rag_retriever_reranker_fiqa.ipynb`](https://github.com/Lexsi-Labs/aligntune/blob/main/notebooks/case_studies/rag_retriever_reranker_fiqa.ipynb) | A fine-tuned retriever followed by a fine-tuned reranker, scored as a two-stage search pipeline on FiQA and on SciFact (never trained on): nDCG@10, MRR@10, recall@100 and latency per query for each stage, with paired-bootstrap intervals. | Sentence Transformers (`backend="st"`) | 17 min |
| [`loop_dory_hindi_safety.ipynb`](https://github.com/Lexsi-Labs/aligntune/blob/main/notebooks/case_studies/loop_dory_hindi_safety.ipynb) | Hindi post-training of Dory 1.0 4B (SFT with a sampled loop depth, then DPO on the model's own preference pairs), and whether it refuses harmful requests in Hindi as often as in English, judged by Qwen3Guard-Gen-8B. In the saved run DPO widened the Hindi minus English refusal gap (-0.080 to -0.137), so its pre-set check fails. | TRL | 62 min |

## Coming next

One more case study is planned. It is not in the repository yet, and its results
will be added here when the notebook is.

| Study | What it will show | Status |
|---|---|---|
| Hindi retrieval with EmbeddingGemma | Fine-tuning `google/embeddinggemma-300m` for Hindi retrieval on MIRACL. | Planned |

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
