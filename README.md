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

**AlignTune** post-trains language models through one Python API and CLI: supervised fine-tuning, preference and reinforcement learning, distillation, and embedding fine-tuning, on the TRL, Unsloth or evolution-strategies (ES) backends.

[Documentation](https://aligntune.lexsi.ai/) · [Quick start](#quick-start) · [Algorithms](#algorithms) · [Notebooks](#notebooks)

## Install

```bash
pip install aligntune
```

Python 3.11 or newer and PyTorch 2.11 to 2.13. A CUDA GPU is recommended. From source:

```bash
git clone https://github.com/Lexsi-Labs/aligntune.git
cd aligntune
pip install -e .
```

| Extra | Adds |
|---|---|
| `aligntune[vllm]` | vLLM generation (Linux with CUDA; it pins its own torch) |
| `aligntune[eval]` | `lm-eval` benchmark tasks |
| `aligntune[wandb]` | Weights & Biases logging |
| `aligntune[tokenizer]` | `PyICU`, for script checks when extending SentencePiece tokenizers (needs the ICU headers) |
| `aligntune[curation]` | CuratorKIT's remaining connectors |
| `aligntune[all]` | The `vllm`, `eval`, `wandb`, `tokenizer` and `unsloth` extras (not `curation`) |

Unsloth is optional and not shipped with AlignTune. On Linux with CUDA, install it in two steps:

```bash
pip install "aligntune[unsloth]"
pip install --no-deps unsloth==2026.11.13 unsloth_zoo==2026.11.13
```

`--no-deps` is needed because Unsloth's metadata caps `transformers<=5.17.0` and AlignTune pins `transformers==5.24.1`.

## Quick start

Both examples run on a plain `pip install aligntune`.

Supervised fine-tuning:

```python
from aligntune.core.backend_factory import create_sft_trainer

trainer = create_sft_trainer(
    model_name="Qwen/Qwen3-0.6B",
    dataset_name="tatsu-lab/alpaca",
    backend="trl",
    max_samples=500,
    num_epochs=1,
    batch_size=4,
    learning_rate=5e-5,
    output_dir="./sft-out",
)
trainer.train()
```

Direct preference optimization (DPO):

```python
from aligntune.core.backend_factory import create_rl_trainer

trainer = create_rl_trainer(
    model_name="Qwen/Qwen3-0.6B",
    dataset_name="Anthropic/hh-rlhf",
    algorithm="dpo",
    backend="trl",
    max_samples=500,
    num_epochs=1,
    batch_size=4,
    learning_rate=5e-5,
    output_dir="./dpo-out",
)
trainer.train()
```

From the command line:

```bash
aligntune train --model Qwen/Qwen3-0.6B --dataset tatsu-lab/alpaca --backend trl --type sft --max-steps 50
```

Before spending GPU time, estimate the cost and check a config:

```bash
aligntune advise estimate --model Qwen/Qwen2.5-7B --dataset-size 10000 --algorithm grpo
aligntune validate config my_config.yaml
```

`backend="auto"` (the default) picks a backend for you. A backend you name is the one that runs: `backend="unsloth"` without a usable Unsloth raises an error. See [Backend selection](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/getting-started/backend-selection.md).

## Algorithms

| Algorithm | TRL | Unsloth | What it is |
| :--- | :---: | :---: | :--- |
| SFT | ✅ | ✅ | Supervised fine-tuning |
| DPO | ✅ | ✅ | Direct preference optimization |
| Online-DPO | ✅ | ✅ | DPO on preferences generated during training |
| ORPO | ✅ | ✅ | Odds-ratio preference optimization |
| SPIN | ✅ | ✅ | Self-play fine-tuning |
| PPO | ✅ | ✅ | Proximal policy optimization |
| GRPO | ✅ | ✅ | Group relative policy optimization |
| GSPO | ✅ | ✅ | Group sequence policy optimization |
| DAPO | ✅ | ✅ | Decoupled clipping and dynamic sampling |
| Dr. GRPO | ✅ | ✅ | GRPO without the length and variance biases |
| GBMPO | ✅ | ✅ | Group-based mirror policy optimization |
| Counterfactual GRPO | ✅ | ✅ | Counterfactual variant of GRPO |
| PACE | ✅ | ✅ | Efficient baseline-optimized learning |
| RAFT | ✅ | ✅ | Retrieval-augmented fine-tuning |
| Distillation | ✅ | ✅ | Standard and self-distillation (SDFT) |

See the [algorithm guide](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/algorithms/overview.md) for how to choose, and the [ES backend](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/backends/overview.md) for gradient-free training.

## More than text fine-tuning

- **[Embedding fine-tuning](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/embedding-finetuning/index.md):** dense embedders, sparse (SPLADE-style) retrievers and rerankers, with evaluation and export to vLLM, GGUF and Ollama.
- **[Looped models](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/compatibility/looped-models.md):** Dory 1.0 4B and NVIDIA Dory 2.0 4B on TRL and Inkling 2 Mini on Unsloth, with the loop depth set or sampled per step. Dory 2.0 needs `pip install "aligntune[dory2]"` for its CUDA kernels.
- **[Verifiable rewards](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/user-guide/reward-functions.md):** math, code execution, SQL, JSON-schema and regex rewards for GRPO-family training.
- **[Merging](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/advanced/merging.md), [adapters](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/advanced/adapters.md) and [long context](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/advanced/long-context.md).**
- **[Indic languages](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/advanced/indic.md):** tokenizer extension for six scripts and the `aligntune indic-eval` command.
- **[CLI](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/cli-reference.md):** training, recipes, config validation, cost and memory estimates (`aligntune advise`), export and multi-stage pipelines.

## Notebooks

- [Case studies](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/notebooks/case-studies.md): end-to-end runs with saved outputs (embeddings, retrieval with reranking, looped models).
- [Colab demos](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/notebooks/demo.md): SFT, RL, distillation, tokenization and long context.
- [Local notebooks](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/notebooks/local.md): small smoke tests, one per technique.

## Documentation

- [Getting started](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/getting-started/installation.md)
- [User guide](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/user-guide/overview.md)
- [API reference](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/api-reference/overview.md) and [all parameters](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/PARAMETERS.md)
- [Unsloth compatibility](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/unsloth_compatibility.md)
- [Changelog](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/CHANGELOG.md)

## Contributing

See the [contributing guide](https://github.com/Lexsi-Labs/aligntune/blob/main/docs/contributing/guide.md).

## License

AlignTune's own code is released under the [MIT License](https://github.com/Lexsi-Labs/aligntune/blob/main/LICENSE). The wheel also contains mergekit (LGPL-3.0), tokenizer-extension (Apache-2.0) and a copy of TRL's PPO trainer (Apache-2.0). Unsloth is not bundled; if you install it, its own terms (largely AGPL-3.0) apply.

`pip install aligntune` also installs **CuratorKIT**, which is under the Lexsi Labs Source Available License v1.1 (noncommercial use without a separate licence). See [THIRD_PARTY_LICENSES.md](https://github.com/Lexsi-Labs/aligntune/blob/main/THIRD_PARTY_LICENSES.md).

## Citation

AlignTune has two citations, because the paper and the library have different author lists and describe different things: the paper presents the toolkit's design, and the library is the versioned software. If you use AlignTune in research, please cite both.

**Paper** ([arXiv:2602.09621](https://arxiv.org/abs/2602.09621)):
```bibtex
@misc{lyngkhoi2026aligntune,
  title         = {{AlignTune}: Modular Toolkit for Post-Training Alignment of Large Language Models},
  author        = {Lyngkhoi, R E Zera Marveen and Chawla, Chirag and Seth, Pratinav and Avaiya, Utsav and Bhattacharjee, Soham and Khandoga, Mykola and Yuan, Rui and Sankarapu, Vinay Kumar},
  year          = {2026},
  eprint        = {2602.09621},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2602.09621}
}
```

**Library**, AlignTune v2 (version 0.2 and later; this repository):
```bibtex
@software{aligntune2026,
  title        = {{AlignTune}: Multi-Backend Alignment and Fine-Tuning Library for LLM Post-Training},
  author       = {Lyngkhoi, R E Zera Marveen and Seth, Pratinav and Goyal, Bhavya and Bansal, Saksham and Kadiyala, Ram Mohan Rao and Sankarapu, Vinay Kumar},
  year         = {2026},
  note         = {Version 0.2 and later. Equal contribution: R E Zera Marveen Lyngkhoi, Pratinav Seth, Bhavya Goyal, Saksham Bansal},
  organization = {Lexsi Labs},
  url          = {https://github.com/Lexsi-Labs/aligntune}
}
```

GitHub's "Cite this repository" button shows the library entry from [CITATION.cff](https://github.com/Lexsi-Labs/aligntune/blob/main/CITATION.cff), which lists the paper as a reference.

## Authors

AlignTune v2 is developed at [Lexsi Labs](https://lexsi.ai) by R E Zera Marveen Lyngkhoi, Pratinav Seth, Bhavya Goyal, Saksham Bansal, Ram Mohan Rao Kadiyala and Vinay Kumar Sankarapu. It is maintained by Pratinav Seth (Lexsi Labs, AI Safety). See [AUTHORS.md](https://github.com/Lexsi-Labs/aligntune/blob/main/AUTHORS.md).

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
