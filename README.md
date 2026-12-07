<p align="center">
  <img src="https://raw.githubusercontent.com/Lexsi-Labs/aligntune/main/assets/aligntune-banner-adaptive.png" alt="AlignTune Banner" width="1000px"/>
</p>

<div align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11+-blue.svg"/></a>
  <a href="https://github.com/Lexsi-Labs/aligntune/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg"/></a>
  <a href="https://pypi.org/project/aligntune/"><img src="https://img.shields.io/pypi/v/aligntune.svg"/></a>
</div>

<div align="center">
  <a href="https://discord.gg/MhVUGVYE8q"><img src="https://img.shields.io/badge/Discord-Join-5865F2?logo=discord&logoColor=white"/></a>
  <a href="https://github.com/Lexsi-Labs"><img src="https://img.shields.io/badge/GitHub-Lexsi--Labs-171515?logo=github&logoColor=white"/></a>
  <a href="https://x.com/Lexsi_labs"><img src="https://img.shields.io/badge/X-Follow-000000?logo=x&logoColor=white"/></a>
  <a href="https://www.linkedin.com/company/lexsi-labs/"><img src="https://img.shields.io/badge/LinkedIn-Lexsi%20Labs-0A66C2?logo=linkedin&logoColor=white"/></a>
  <a href="https://huggingface.co/Lexsi"><img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Lexsi-FFD21E"/></a>
  <a href="https://lexsi.ai"><img src="https://img.shields.io/badge/Website-lexsi.ai-ff4400.svg"/></a>
</div>

---

**AlignTune** is the definitive modular ecosystem for the **utility-driven post-training** of Large Language Models. Built for both researchers and production engineers, it abstracts the complexity of disparate training backends into a single, high-performance interface focused on maximizing model reasoning, coding, and mathematical capabilities.

The **Backend Factory** routes each training call to whichever backend (TRL, Unsloth, or ES) has the best kernel support for your algorithm and hardware, so you write one config and don't have to track backend-specific quirks yourself.

## Core Features

**Multi-Backend Architecture**: Route the same training call across TRL (the default, most-tested path), Unsloth (2x speed / 60% memory), or ES (gradient-free) backends.

**Complete RLHF Coverage**: 13+ SFT/RL algorithms including SFT, DPO, Online-DPO, PPO, GRPO, GSPO, DAPO, Dr. GRPO, GBMPO, Counterfactual GRPO, PACE, ORPO, and SPIN — plus RAFT and Distillation (Standard/SDFT).

**Full CLI Surface**: A `typer`-based CLI covering training, recipes, config validation, system diagnostics, cost/VRAM advising, model merging, an interactive training inspector, export/quantization verification, LoRA adapter management, multi-stage compositions, and Indic-language evaluation. See [CLI Reference](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/cli-reference.md).

**Embedding Fine-Tuning**: Train dense embedders, sparse SPLADE-style retrievers and rerankers with `create_embedding_trainer()`, on Sentence Transformers or Unsloth, with checked dataset formats, hard-negative mining, teacher distillation, before/after evaluation, export with provenance, and serving export to vLLM, GGUF and Ollama. See [Embedding Fine-Tuning](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/embedding-finetuning/index.md).

**Looped Models**: Post-train looped transformers (Dory 1.0 4B on TRL, Inkling 2 Mini as 4-bit QLoRA on Unsloth) with the loop depth set or sampled per step through `model.loop`, a loop card saved with every adapter, evaluation at several depths, and refusals for setups that would train silently wrong. See [Looped Models](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/compatibility/looped-models.md).

**Production-Ready**: every algorithm has been run end-to-end on real models and datasets (see [Changelog](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/CHANGELOG.md) for specifics), config values are validated before a run starts, and failures raise specific errors instead of failing silently.

### 🏛️ The 9 pillars of AlignTune Utility

AlignTune is built upon nine foundational architectural pillars that ensure production excellence and maximum model utility.

1.  **Unified Backend Factory**: A single API to toggle natively between **TRL** (Reliability), **Unsloth** (2x Speed/60% Memory), and **ES** (Gradient-free).
2.  **Advanced Parameterization**: State-of-the-art PEFT suite featuring **MoA** (Mixture of Adapters), **Text2LoRA**, and **Doc2LoRA**.
3.  **Long Context Infrastructure**: Native support for **RoPE scaling** (Linear, NTK, YaRN), **S2-Attention**, **Sliding Window Attention**, and **Sequence Packing**.
4.  **Utility Advisor**: `aligntune advise`: deterministic VRAM/time/cost/carbon estimation and algorithm recommendation based on your hardware profile, no GPU required.
5.  **Production Compositions**: `aligntune compose` orchestrates multi-stage pipelines (e.g. **SFT → MoA → ES → DPO → audit**) with automated checkpoint threading between stages.
6.  **Factuality & Alignment Auditing**: Specialized probe sets for **hallucination detection** and reasoning accuracy across domain-specific data in **BFSI, Legal, and Healthcare**, plus an `AlignmentAuditor` for tracking alignment metrics during training.
7.  **Model Merging Hub**: Native `aligntune merge` integration for **linear** and **task-arithmetic** merging (via mergekit), plus a dependency-free **LoRA adapter merge**.
8.  **Verifiable-Reward RL (RLVR)**: Built-in verifiable reward functions (math, code execution, SQL, JSON-schema, regex) for GRPO-family training, plus **SPIN** self-play fine-tuning, reducing reliance on human preference labels for reasoning tasks.
9.  **Regional Utility (Indic-Plus)**: Script-aware tokenizer extension for Devanagari, Tamil, Bengali, Telugu, Kannada, and Malayalam, and an `aligntune indic-eval` CLI.

### 🏗️ Technical Manifest (Feature Mapping)

For developers and researchers, here is the direct mapping of features to the AlignTune core:

| Feature | Implementation Path | Technical Detail |
| :--- | :--- | :--- |
| **Backend Selection** | `aligntune.core.backend_factory.BackendFactory` | Dynamic routing to TRL/Unsloth/ES kernels. |
| **Adapters (PEFT)** | `aligntune.core.adapters/` | MoA, Text2LoRA/Doc2LoRA. |
| **RoPE / Packing** | `aligntune.core.long_context/` | RoPE (YaRN/NTK), S2/Sliding-Window Attention, and packing kernels. |
| **Resource Advisor** | `aligntune.core.advisor` / `aligntune.cli.advise` | Deterministic VRAM, time, cost, and carbon profiling. |
| **Compositions** | `aligntune.core.composition/` | Multi-stage pipeline orchestration (`aligntune compose`). |
| **Merging Hub** | `aligntune.core.merge/` | linear/task-arithmetic via `mergekit`, plus LoRA merge. |
| **RAFT** | `aligntune.core.backend_factory.create_raft_trainer` | Retrieval-augmented SFT with golden/distractor document context. |
| **Verifiable Rewards** | `aligntune.rewards.verifiable` | Math, code-execution, SQL, JSON-schema, and regex reward functions for RLVR. |
| **Indic Tokenization** | `aligntune.core.tokenization/` | Script-aware BPE vocabulary expansion (continued-BPE, naive extension, pruning). |
| **Distillation** | `aligntune.core.distill/` | Standard and SDFT (self-distillation) methods. |
| **Embedding Fine-Tuning** | `aligntune.core.backend_factory.create_embedding_trainer` | Dense, sparse (SPLADE) and reranker training on Sentence Transformers or Unsloth (`aligntune.core.embedding`). |
| **Looped Models** | `aligntune.core.peft.loop_settings` / `aligntune.eval.loop_depths` | `model.loop` depth and KV-cache settings, loop cards, per-depth evaluation. |
| **Alignment Auditing** | `aligntune.eval.alignment_auditor` | `AlignmentAuditor` / `AlignmentAuditCallback` for BFSI/Legal/Healthcare probes. |
| **ES Rollout** | `aligntune.core.rollout/` | `HFRolloutBackend` / `VLLMRolloutBackend`: pluggable generation engines for Evolution Strategies. |
| **CLI** | `aligntune.cli.unified` | 12 command groups: `train`, `recipes`, `validate`, `diagnose`, `advise`, `merge`, `aligner`, `export`, `verify-export`, `adapters`, `compose`, `indic-eval`. |

## Quick Start

### Supervised Fine-Tuning (SFT)

This example and the CLI command below use the Unsloth backend, which needs a CUDA GPU and
Unsloth installed (see [Installation](#installation)); without it they raise an error.

```python
from aligntune.core.backend_factory import create_sft_trainer

# Create and train SFT model
trainer = create_sft_trainer(
    model_name="unsloth/llama-3-8b-bnb-4bit",
    dataset_name="tatsu-lab/alpaca",
    backend="unsloth",  # High-speed specialized kernels
    num_epochs=3,
    max_steps=-1,
    batch_size=4,
    learning_rate=5e-5
)

# Train the model
trainer.train()

# Evaluate
metrics = trainer.evaluate()
print(metrics)
```

### Reinforcement Learning (DPO)

```python
from aligntune.core.backend_factory import create_rl_trainer

# Create and train DPO model
trainer = create_rl_trainer(
    model_name="Qwen/Qwen3-0.6B",
    dataset_name="Anthropic/hh-rlhf",
    algorithm="dpo",   # Swap for "ppo", "grpo", "pace", "raft", etc.
    backend="trl",      # Route to TRL for scale
    num_epochs=1,
    batch_size=4,
    learning_rate=5e-5
)

# Train the model
trainer.train()
```

### The CLI, equivalently

```bash
aligntune train --model unsloth/llama-3-8b-bnb-4bit --dataset tatsu-lab/alpaca --backend unsloth --type sft --epochs 3

# Before committing GPU time, sanity-check the plan:
aligntune advise estimate --model Qwen/Qwen2.5-7B --dataset-size 10000 --algorithm grpo
aligntune validate config my_config.yaml
```

## Supported Algorithms

AlignTune supports **13+ state-of-the-art SFT/RL algorithms** with intelligent backend routing.

| Algorithm | TRL | Unsloth | Description |
| :--- | :---: | :---: | :--- |
| **SFT** | ✅ | ✅ | Standard Supervised Fine-Tuning |
| **DPO** | ✅ | ✅ | Direct Preference Optimization |
| **Online-DPO** | ✅ | ✅ | Iterative/Online variant of DPO |
| **PPO** | ✅ | ✅ | Proximal Policy Optimization |
| **GRPO** | ✅ | ✅ | Group-Relative Policy Optimization |
| **GBMPO** | ✅ | ✅ | Group-Based Mirror PO — unified config, 4 divergence types (L2/L2KL/ProbL2/ProbL2KL) |
| **Counterfactual GRPO** | ✅ | ✅ | Counterfactual variant of Group-Relative PO |
| **PACE** | ✅ | ✅ | High-efficiency Baseline-Optimized Learning |
| **GSPO** | ✅ | ✅ | Group Sequence Policy Optimization |
| **DAPO** | ✅ | ✅ | Decoupled-Clip Dynamic-Sampling PO |
| **Dr. GRPO** | ✅ | ✅ | GRPO Done Right (Unbiased variant) |
| **SPIN** | ✅ | ✅ | Self-Play Fine-Tuning |
| **ORPO** | ✅ | ✅ | Odds-Ratio Preference Optimization |
| **RAFT** | ✅ | ✅ | Retrieval Augmented Fine-Tuning (document-grounded SFT) |
| **Distillation** | ✅ | ✅ | Knowledge Distillation (Standard, SDFT) |

See the [Algorithm Zoo](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/algorithms/overview.md) for the full comparison table and selection guide.

## Installation

```bash
pip install aligntune
```

Or from source:

```bash
git clone https://github.com/Lexsi-Labs/aligntune.git
cd aligntune
pip install -e .          # or:  uv pip install -e .
```

Either command installs what SFT, DPO, GRPO and merging need (CuratorKIT for data curation, plus the
core ML stack). Heavier or platform-specific packages are extras:

| Extra | Adds | Use it for |
|---|---|---|
| `aligntune[vllm]` | `vllm` | vLLM generation (Linux with CUDA; it pins its own torch) |
| `aligntune[trl]` | `trl` | The TRL backend (already in the base install; the extra keeps the name stable) |
| `aligntune[eval]` | `lm-eval` | LM-eval benchmark tasks |
| `aligntune[wandb]` | `wandb` | Weights & Biases logging |
| `aligntune[tokenizer]` | `PyICU` | Unicode script checks when extending SentencePiece tokenizers (needs the system ICU headers) |
| `aligntune[unsloth]` | `xformers`, `diffusers` | The Unsloth backend's optional packages (Linux/Windows x86_64); Unsloth itself is a second step, see below |
| `aligntune[all]` | all of the above | The previous full install |

`mergekit` and `tokenizer-extension` are **vendored inside the `aligntune`
package itself** (under `third_party/`, built into the same wheel rather than
installed as separate distributions):

- `mergekit` (model merging) - two small patches for this project's
  transformers/pydantic versions; see `third_party/mergekit/PATCH_NOTES.md`.
- `tokenizer-extension` (Indic/multilingual vocabulary extension) - vendored
  verbatim; it is not published on PyPI. See
  `third_party/tokenizer-extension/PATCH_NOTES.md`.

Unsloth is optional and is not shipped with AlignTune. To use the Unsloth backend
(Linux, CUDA), install it yourself in a second step:

```bash
pip install "aligntune[unsloth]"
pip install --no-deps unsloth==2026.11.13 unsloth_zoo==2026.11.13
```

`--no-deps` is needed because Unsloth's published metadata caps `transformers<=5.17.0`,
while AlignTune pins `transformers==5.24.1`. Unsloth is under its own licence (see
`THIRD_PARTY_LICENSES.md`). Without it, everything except `backend="unsloth"` works.

### Requirements

- Python 3.11+
- PyTorch 2.11 to 2.13
- CUDA-compatible GPU (recommended for faster training)

## Local Notebooks

Beyond the Colab demos below, `notebooks/` ships **46 local runnable notebooks** — one per algorithm/technique (SFT, every RL algorithm, adapters, merging, long-context, tokenization). Each is a quick, tiny-model smoke test, runnable straight from the repo:

```bash
jupyter notebook notebooks/
```

Full breakdown by number range: **[docs/notebooks.md](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/notebooks.md)**.

### Case studies

`notebooks/case_studies/` holds seven executed, end-to-end case studies (outputs saved; six run on a GPU, one on an Apple Silicon Mac):

| Notebook | What it does |
|---|---|
| `embedding_st_fiqa.ipynb` | Fine-tunes `BAAI/bge-base-en-v1.5` for financial QA (FiQA) on the Sentence Transformers backend; MNRL against teacher distillation, with Climate-FEVER as an untrained domain |
| `embedding_st_fiqa_mps.ipynb` | The same case study sized to run end to end on an Apple Silicon Mac (MPS) in under 40 minutes; picks cuda, then mps, then cpu |
| `embedding_unsloth_fiqa.ipynb` | The same study with a LoRA adapter on `google/embeddinggemma-300m` on the Unsloth backend, plus merge and export |
| `loop_dory_trl.ipynb` | Post-trains the looped transformer Dory 1.0 4B on the TRL backend: SFT with a sampled loop depth, accuracy, speed and memory per depth, loop card reload, and a safety check |
| `loop_inkling_unsloth.ipynb` | 4-bit QLoRA of the looped mixture-of-experts model Inkling 2 Mini on the Unsloth backend, with per-depth accuracy, speed and memory |
| `rag_retriever_reranker_fiqa.ipynb` | A fine-tuned retriever followed by a fine-tuned reranker on FiQA and SciFact: quality and latency of each stage, and when the reranker pays for itself |
| `loop_dory_hindi_safety.ipynb` | Hindi post-training of Dory 1.0 4B (SFT, then DPO on its own preference pairs) and the refusal gap between Hindi and English |

Runtimes and the study still to come are listed in
[docs/notebooks/case-studies.md](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/notebooks/case-studies.md).
Embedding fine-tuning (dense, sparse and reranker models) is described in
[docs/embedding-finetuning/](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/embedding-finetuning/index.md), and looped models
(Dory, Inkling) in [docs/compatibility/looped-models.md](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/compatibility/looped-models.md).

## Demo Notebooks

Interactive Colab notebooks covering SFT, RL, distillation, tokenization, embedding, and long-context workflows.

| Category | Backend | Algorithm / Technique | Model | Dataset | Link |
| --- | --- | --- | --- | --- | --- |
| SFT | TRL | SFT | **Qwen/Qwen3-4B-Instruct-2507** | sohamb37lexsi/bitext-wealth-management-llm-chatbot-splits | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1okAnfMlkch-G5Dy2dmj_dfR07rtxmYoq?usp=sharing) |
| SFT | TRL | SFT | **Qwen3-4B-Instruct** | sohamb37lexsi/bitext-retail-banking-llm-chatbot-splits | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1JnFvEWZ6PDqrDAyWznCdOA9oNn8aqN2v?usp=sharing) |
| SFT | Unsloth | SFT | **Qwen/Qwen2.5-0.5B-Instruct** | bebechien/MobileGameNPC | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/15R3JOrzAUuMagCamDHsqe0wNyb44rw2j?usp=sharing) |
| SFT | TRL | SFT | **google/txgemma-2b-predict** | trialbench_adverse-event-rate-prediction | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1oTI_0fc3x4u3fs5Q2ccFBc5g45q3ScWY?usp=sharing) |
| SFT | Unsloth | SFT | **Qwen/Qwen2.5-0.5B-Instruct** | bebechien/MobileGameNP | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/11DrRbG30MUCegZTDXwR9nxEdvKaLfWCb?usp=sharing) |
| RL | Unsloth | **DPO** | microsoft/phi-2 | argilla/distilabel-intel-orca-dpo-pairs | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1aKdQzT7KGs0PEr7pO9rOXFkwQK6LzyRZ#scrollTo=dOnIJIAMxP9J) |
| RL | TRL | **DPO** | google/gemma-2-2b-it | Anthropic/hh-rlhf | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1WQhek61Z0v1zHFWT4mQwVX7n10ln-j3d?usp=sharing) |
| RL | TRL | **DPO** | sohamb37lexsi/wealth_management_Qwen3-4B-Instruct-2507 | sohamb37lexsi/bitext_wealth_management_preference_data | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1LR3KWcjQAFjSHf0MR9271ShchjPUVSpS?usp=sharing) |
| RL | Unsloth | **PPO** | Qwen/Qwen2.5-0.5B-Instruct | HuggingFaceH4/ultrachat_200k | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1G4fdtO4DhBNwjOYhuaGmvIrBU_lc159H?usp=sharing) |
| RL | TRL | **PPO** | EleutherAI/pythia-1.4b | CarperAI/openai_summarize_tldr | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1Wwk8lxtzP-xzOwIIgxYrUjQ1i4J_N6ZO?usp=sharing) |
| RL | TRL | **GRPO** (Coding) | Qwen/Qwen3-4B | google-research-datasets/mbpp | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/13HYZ-EkLC3-6wxJG_1NyWXPEuN9bIeM4?usp=sharing) |
| RL | Unsloth | **GRPO** (Math) | meta-llama/Llama-3.2-3B-Instruct | openai/gsm8k | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1mpG2gbHjk5CaSKkuoQFXxDY0fzFVIilb?usp=sharing) |
| RL | TRL | **GRPO** | meta-llama/Llama-3.2-3B-Instruct | openai/gsm8k | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/14b2dt0_iSVL8Z_8mlOx--f-d_rDCqVOP?usp=sharing) |
| RL | Unsloth | **DRGRPO** | Qwen/Qwen2.5-3B-Instruct | yahma/alpaca-cleaned | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1fAFF9LAyQw0sJfxQTE_HLaF0Xl56hfsG?usp=sharing) |
| RL | TRL | **DRGRPO** | Qwen/Qwen2-0.5B-Instruct | AI-MO/NuminaMath-TIR | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1KfrMzuGRPrZwyRuNTGep1ZL6C6h2aVjk?usp=sharing) |
| RL | Unsloth | **GSPO** | Qwen/Qwen3-1.7B | CyberNative/Code_Vulnerability_Security_DPO | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1k9UjIqdNClnGADeJzfVUeE6UVgjzc5wV?usp=sharing) |
| RL | TRL | **GSPO** | meta-llama/Llama-3.2-3B-Instruct | HuggingFaceH4/ultrachat_200k | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1k9UjIqdNClnGADeJzfVUeE6UVgjzc5wV?usp=sharing) |
| RL | Unsloth | **DAPO** | microsoft/Phi-3.5-mini-instruct | HuggingFaceH4/ultrachat_200k | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1gAa6EPc5345XRfog1nzQIFTmp_OJqNvk?usp=sharing) |
| RL | TRL | **DAPO** | meta-llama/Llama-3.2-3B-Instruct | google-research-datasets/mbpp | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1aF3LxEMmLl0fCyA5yVBAkU_Rgsy3dsh5?usp=sharing) |
| RL | TRL | **SPIN** | umarigan/llama3.2-1B-fin | gbharti/finance-alpaca | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1F0bNI87dxeP9hkhtCpsHTKLG1McnKcEz?usp=sharing) |
| RL | TRL | **ORPO** | meta-llama/Llama-3.2-1B-Instruct (then SFT output) | bhavyagoyal-lexsi/orpo-ds | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1hYZ_Kxn6eMIAY8EiukJi3VuWIOMpv_yT?usp=sharing) |
| Distillation | TRL | Offline knowledge distillation (teacher: OpenDataArena/ODA-Fin-SFT-8B) | **Qwen/Qwen3-1.7B** | bhavyagoyal-lexsi/FINANCE-offline-online-distillation-data | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1PB3jBKoc1bKi5_8qB3KgKCedMqA1P-rT?usp=sharing) |
| Distillation | TRL | Online knowledge distillation (teacher: nvidia/Riva-Translate-4B-Instruct-v2) | **tencent/Hy-MT2-1.8B** | Helsinki-NLP/opus-100 (en-hi) | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1ge7mE9o1MwYM-2I8oflSlZJcDfJS38bq?usp=sharing) |
| Distillation | TRL | Self-distillation fine-tuning (SDFT, self-teacher) | **LiquidAI/LFM2.5-2.6B** | — | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1_P98jmisLxJSsnEpNcOuoV4ERjt9Sqz2?usp=sharing) |
| Tokenization | — | Vocabulary extension (continued BPE, Arabic) | **gpt2** | M-A-D/Mixed-Arabic-Datasets-Repo | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1RxBVqXgfcp8UzdNE27XZQpknwOmG2qGS?usp=sharing) |
| Embedding | TRL | Tokenizer + embedding adaptation, then LoRA SFT (Marathi) | **LiquidAI/LFM2.5-1.2B-Instruct** | ai4bharat/sangraha + saillab/alpaca-marathi-cleaned | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1Fccrynx2lifVDjTycifYMQ4PjEtqvXQA?usp=sharing) |
| Long context | TRL | RoPE scaling (context-window extension) | **HuggingFaceTB/SmolLM-1.7B-Instruct** | bavest/fin-llama-dataset | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1d-3HCq4H9mY6jDg5ezr4k34XypNdR66t?usp=sharing) |
| Long context | TRL | Sliding-window attention (SWA) | **Qwen/Qwen2.5-3B** | Sakshi1307/FindSUM | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1TgEb40JU43oAiZKdH3wgiJVUpnbk74IC?usp=sharing) |
| Long context | TRL | Shifted sparse attention (S2-Attn) | **meta-llama/Llama-3.2-3B-Instruct** | mrSoul7766/ECTSum + ChanceFocus/flare-edtsum | [![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1ZtshdGOMC4ON1I3d-uy-_PI0_ENp6k_h?usp=sharing) |

### Further Resources

*   **[CLI Reference](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/cli-reference.md)**: All 12 command groups, `train`, `recipes`, `validate`, `diagnose`, `advise`, `merge`, `aligner`, `export`, `verify-export`, `adapters`, `compose`, `indic-eval`.
*   **[Algorithm Zoo](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/algorithms/overview.md)**: full comparison table and selection guide for every supported alignment method.
*   **[Novelty Frontiers](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/novelty_frontiers.md)**: 2026 research roadmap (forward-looking, not yet implemented).

## Documentation

- **[Getting Started](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/getting-started/installation.md)**: Installation, setup, and basic usage
- **[User Guide](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/user-guide/overview.md)**: In-depth tutorials for SFT and RL training
- **[API Reference](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/api-reference/overview.md)**: Complete Python API and class/method details
- **[CLI Reference](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/cli-reference.md)**: Full command-line interface reference
- **[Examples](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/examples/overview.md)**: End-to-end code examples
- **[Advanced Topics](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/advanced/architecture.md)**: Architecture, custom backends, and performance optimization
- **[Notebooks](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/notebooks/local.md)**: Interactive Colab notebooks and local Jupyter notebooks
- **[Hyperparameter Reference](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/PARAMETERS.md)**: Every configuration parameter, organized by training type and algorithm
- **[Unsloth Compatibility](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/unsloth_compatibility.md)**: Supported versions, known per-algorithm issues, and troubleshooting
- **[Changelog](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/CHANGELOG.md)**: Detailed, PR-by-PR change history

## Key Capabilities

- **Multiple Training Paradigms**: SFT, DPO, PPO, GRPO, RAFT, and 15+ other RL algorithms
- **Backend Flexibility**: TRL, Unsloth, and ES backends; `backend="auto"` picks one that can run
- **Reward Model Training**: Train custom reward models, including verifiable (RLVR) rewards
- **Comprehensive Evaluation**: Multi-level evaluation with lm-eval integration and Indic-language benchmarks
- **Production Ready**: Model serialization, reproducible training, and deployment-ready pipelines (GGUF/Ollama/HF Hub export)
- **Extensible Architecture**: Modular design for easy integration of custom algorithms and backends

### 🧬 Regional Specialization (Indic-Plus)

AlignTune is uniquely architected for South Asian linguistic utility, moving beyond simple evaluation:

*   **Tokenizer Extender**: Native extension of base model vocabularies (Llama-3/Mistral) using **script-aware BPE merges** for Devanagari, Tamil, Bengali, Telugu, Kannada, and Malayalam.
*   **Utility Benchmarks**: Post-training validation via `aligntune indic-eval` against MILU, IndicXTREME, and IndicGenBench.

See [Indic / Regional Post-Training](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/advanced/indic.md) for details.

## Architecture

AlignTune uses a flexible backend architecture:

<p align="center">
  <img src="https://raw.githubusercontent.com/Lexsi-Labs/aligntune/main/assets/architecture-flow.png" alt="AlignTune backend architecture: the Backend Factory routes to TRL, Unsloth, and ES backends, and to the Composition Runner which chains SFT, Adapters/MoA, RL/ES, and Audit stages" width="900px"/>
</p>

**TRL Backend:** SFT, DPO, Online-DPO, PPO, GRPO, GSPO, DAPO, Dr. GRPO, GBMPO, Counterfactual GRPO, PACE, ORPO, SPIN, RAFT, Distillation

**Unsloth Backend:** SFT, DPO, Online-DPO, PPO, GRPO, GSPO, DAPO, Dr. GRPO, GBMPO, PACE, ORPO, SPIN, RAFT (see [Supported Algorithms](#supported-algorithms))

See [Architecture](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/advanced/architecture.md) for details.

## Contributing

We welcome contributions! See our [Contributing Guide](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/contributing/guide.md) for details.

## License

This project's own code is released under the **MIT License**. See the [LICENSE](https://github.com/Lexsi-Labs/aligntune/blob/main/LICENSE) file for details, and [THIRD_PARTY_LICENSES.md](https://github.com/Lexsi-Labs/aligntune/blob/main/THIRD_PARTY_LICENSES.md) for vendored/third-party components (mergekit, CuratorKIT, Unsloth, etc.).

**Key Points:**
- **Permissive**: Use, modify, and distribute freely, including commercially, under the MIT terms.
- **Attribution**: Retain the copyright and permission notice in copies.
- **Bundled third-party components**: the wheel ships **mergekit** (LGPL-3.0), **tokenizer-extension** (Apache-2.0) and a copy of TRL's PPO trainer (Apache-2.0) under their own licenses — PEP 639 expression `MIT AND Apache-2.0 AND LGPL-3.0-only`. No GPL or AGPL code is shipped. **Unsloth is not bundled**: if you install it for the `unsloth` backend, its own licence terms (largely AGPL-3.0) apply to that installed copy.
- **CuratorKIT** (dataset curation) is optional — `pip install "aligntune[curation]"` — and is under the Lexsi Labs Source Available License (noncommercial). See [THIRD_PARTY_LICENSES.md](https://github.com/Lexsi-Labs/aligntune/blob/main/THIRD_PARTY_LICENSES.md) for the full license map.

## Citation

If you use AlignTune in your research, please cite:

**BibTeX:**
```bibtex
@software{alignTune2025,
  title        = {{AlignTune}: Modular Toolkit for Post-Training Alignment of Large Language Models},
  author       = {Lyngkhoi, R E Zera Marveen and Goyal, Bhavya and Chawla, Chirag and Bhattacharjee, Soham and Avaiya, Utsav and Kadiyala, Ram Mohan Rao and Khandoga, Mykola and Yuan, Rui and Sankarapu, Vinay Kumar and Seth, Pratinav},
  year         = {2025},
  note         = {Equal contribution: Bhavya Goyal, R E Zera Marveen Lyngkhoi, Chirag Chawla, Pratinav Seth},
  organization = {Lexsi Labs},
  url          = {https://github.com/Lexsi-Labs/aligntune}
}
```

**Plain Text:**
```
Lyngkhoi, R. E. Z. M., Goyal, B., Chawla, C., Bhattacharjee, S., Avaiya, U., Kadiyala, R. M. R.,
Khandoga, M., Yuan, R., Sankarapu, V. K., & Seth, P. (2025). AlignTune: Modular Toolkit for
Post-Training Alignment of Large Language Models. Lexsi Labs. https://github.com/Lexsi-Labs/aligntune

*Equal contribution: Bhavya Goyal, R E Zera Marveen Lyngkhoi, Chirag Chawla, Pratinav Seth
```

## Acknowledgments

AlignTune is built upon the excellent work of the following projects:

- **[HuggingFace Transformers](https://github.com/huggingface/transformers)** - Model architectures and tokenizers
- **[TRL](https://github.com/huggingface/trl)** - Transformer Reinforcement Learning library
- **[Unsloth](https://github.com/unslothai/unsloth)** - Fast and memory-efficient training
- **[HuggingFace Datasets](https://github.com/huggingface/datasets)** - Dataset loading and processing
- **[mergekit](https://github.com/arcee-ai/mergekit)** - linear/task-arithmetic model merging

## Support

- **Documentation**: [aligntune.lexsi.ai/](https://aligntune.lexsi.ai/)
- **GitHub Issues**: [github.com/Lexsi-Labs/aligntune/issues](https://github.com/Lexsi-Labs/aligntune/issues)
- **Email**: [hello@lexsi.ai](mailto:hello@lexsi.ai)
- **Discord**: [Discord Lexsi Labs](https://discord.gg/MhVUGVYE8q)

## Contact

<div align="center">
  <a href="https://lexsi.ai/">
    <img src="https://raw.githubusercontent.com/Lexsi-Labs/aligntune/main/assets/lexsilogo-adaptive.png" width="300">
  </a>
  <br>
  <a href="https://lexsi.ai/">https://www.lexsi.ai</a>
  <br><br>
  Paris 🇫🇷 · Mumbai 🇮🇳 · London 🇬🇧
  <br><br>
</div>
