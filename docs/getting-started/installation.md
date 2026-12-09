# Installation

This guide will help you install AlignTune and set up your environment.

## Requirements

- Python 3.11 or higher
- PyTorch 2.11 to 2.13 (`torch>=2.11,<2.14`; installed with AlignTune)
- CuratorKIT (dataset curation) is installed with AlignTune; it is under the Lexsi Labs Source Available License (noncommercial use without a separate licence)
- CUDA-capable GPU (recommended for training, optional for inference)

## Installation Methods

### Install from PyPI (Recommended)

```bash
pip install aligntune
```

### Install from Source

```bash
# Clone the repository
git clone https://github.com/Lexsi-Labs/aligntune.git
cd aligntune

# Install in development mode
pip install -e .

# Or include development tooling (tests, linters, etc.)
pip install -e ".[dev]"
```

### Install with Optional Dependencies

A plain `pip install aligntune` runs SFT, DPO, GRPO, merging and evaluation of your own
models. Heavier or platform-specific packages are extras you add when you need them:

| Extra | Adds | Use it for |
|---|---|---|
| `aligntune[vllm]` | `vllm` | vLLM generation (Linux with CUDA 13; it pins its own torch). See [vLLM](#vllm) below |
| `aligntune[trl]` | `trl` | The TRL backend (already in the base install; the extra keeps the name stable) |
| `aligntune[eval]` | `lm-eval` | LM-eval benchmark tasks |
| `aligntune[wandb]` | `wandb` | Weights & Biases logging |
| `aligntune[tokenizer]` | `PyICU` | Unicode script checks when extending SentencePiece tokenizers (needs the system ICU headers) |
| `aligntune[unsloth]` | `xformers`, `diffusers` | The Unsloth backend's optional packages (Linux/Windows x86_64); Unsloth itself is a second step, see [Unsloth](#unsloth) |
| `aligntune[all]` | the `vllm`, `eval`, `wandb`, `tokenizer` and `unsloth` extras | The previous full install |

Combine them with a comma, for example `pip install "aligntune[eval,wandb]"`. `torch` is capped
below 2.14 in the base install so that Unsloth can import.

Unsloth (faster training on CUDA GPUs) is optional and installed in a second
step. See [Unsloth](#unsloth) below.

### Install with `uv`

```bash
pip install uv
uv pip install -e .
```

`mergekit` (model merging, notebooks `35_merge_models` and `42_merge_peft_direct_lora`) is included and installs with the
single `pip install -e .` / `uv pip install -e .` above, as does CuratorKIT (data
curation). `aligntune[curation]` adds CuratorKIT's remaining connectors.

### Model Merging (mergekit)

`mergekit` is vendored *as part of the `aligntune` package itself* (under
`third_party/mergekit`, built into the same wheel/editable install rather
than installed as a second distribution) with two small patches for
compatibility with this project's transformers/pydantic versions (see
`third_party/mergekit/PATCH_NOTES.md`). It needs no separate install step ,
`pip install -e .` or `uv pip install -e .` from [above](#install-with-uv)
already includes it.

### Unsloth

Unsloth is optional and is not shipped with AlignTune. To use the Unsloth
backend, install it in a second step, at the tested release:

```bash
pip install "aligntune[unsloth]"
pip install --no-deps unsloth==2026.11.13 unsloth_zoo==2026.11.13
```

`--no-deps` is needed because Unsloth's published metadata caps
`transformers<=5.17.0`, while AlignTune pins `transformers==5.24.1` and
`trl==1.15.0`; letting pip resolve Unsloth's declared dependencies would
downgrade transformers. Unsloth is under its own licence (see
`THIRD_PARTY_LICENSES.md`). Without it, everything except `backend="unsloth"`
works.

The `unsloth` extra also installs the packages Unsloth imports at run time but that `--no-deps` skips (`json5`, `structlog`, `einops`, and `typer<0.29`).

**Colab:** installing AlignTune can replace Colab's preinstalled `torch` (AlignTune supports `torch>=2.11,<2.14`). Restart the runtime (*Runtime → Restart session*) after installing, then import AlignTune.

Unsloth still requires a CUDA-capable GPU at run time; without one
`backend="unsloth"` raises an error and `backend="auto"` uses TRL. See
[Unsloth Compatibility](../unsloth_compatibility.md).

### vLLM

`aligntune[vllm]` adds vLLM for generation (rollouts and evaluation). It is
Linux-only, and the vLLM release it installs is a CUDA 13 build that brings
its own torch:

```bash
pip install "aligntune[vllm]"
```

Three things to check on the machine:

- **Driver.** The NVIDIA driver must support CUDA 13 (`nvidia-smi` shows the
  highest CUDA version the driver supports).
- **ninja on `PATH`.** vLLM calls `ninja`, which the install puts in the
  environment's `bin` folder. If you run the environment's `python` without
  activating the environment, put that folder on `PATH` yourself:

    ```bash
    export PATH="/path/to/env/bin:$PATH"
    ```

- **System `nvcc` on CUDA 12.** If the machine's own CUDA toolkit (`nvcc
  --version`) is 12.x, turn off vLLM's FlashInfer sampler:

    ```bash
    export VLLM_USE_FLASHINFER_SAMPLER=0
    ```

## Verify Installation

```bash
# Check installation
python -c "import aligntune; print(aligntune.__version__)"

# Check CLI
aligntune --help

# Check system information
aligntune info
```

## Dependencies

### Core Dependencies

- `transformers` - HuggingFace Transformers library
- `trl` - Transformer Reinforcement Learning
- `datasets` - HuggingFace Datasets
- `torch` - PyTorch
- `numpy`, `pandas` - Data processing
- `scikit-learn` - Evaluation metrics
- `tensorboard` - TensorBoard logging
- `pyyaml` - Configuration management
- `tqdm` - Progress bars

### Optional Dependencies

- `wandb` - Weights & Biases logging (`aligntune[wandb]`)
- `lm-eval` - Language model evaluation (`aligntune[eval]`)
- `vllm` - vLLM generation (`aligntune[vllm]`)
- `PyICU` - Unicode script checks for tokenizer extension (`aligntune[tokenizer]`)

## GPU Setup

### CUDA Installation

AlignTune works with CUDA-enabled GPUs. Install PyTorch with CUDA support:

```bash
# AlignTune needs torch 2.11 to 2.13; pick the wheel index that matches your driver
pip install "torch>=2.11,<2.14" torchvision --index-url https://download.pytorch.org/whl/cu128
```

### Verify GPU Access

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")
```

## Unsloth Setup

Install Unsloth as shown in [Unsloth](#unsloth) above. With `backend="auto"` (the
default of `create_sft_trainer` and `create_rl_trainer`), Unsloth is used when it
is installed and a CUDA-capable GPU is available, and the run uses TRL otherwise.
`backend="unsloth"` raises an error when Unsloth cannot be used.

### Verify Unsloth

```python
from aligntune.core.backend_factory import get_backend_status

status = get_backend_status()
print(f"Unsloth available: {status['unsloth_available']}")
```

## Environment Variables

Set these environment variables for optimal performance:

```bash
# HuggingFace cache directory
export HF_HOME=/path/to/cache

# CUDA device selection
export CUDA_VISIBLE_DEVICES=0,1

# Disable tokenizers parallelism (if you see warnings)
export TOKENIZERS_PARALLELISM=false

# HuggingFace offline mode (if needed)
export HF_DATASETS_OFFLINE=1
```

## Troubleshooting

### Import Errors

```bash
# Ensure proper Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"

# Reinstall in development mode
pip install -e .
```

### CUDA Issues

```bash
# Check CUDA version
nvidia-smi

# Verify PyTorch CUDA
python -c "import torch; print(torch.cuda.is_available())"
```

### Unsloth Compatibility

If Unsloth has compatibility issues, use `backend="trl"` or `backend="auto"`; `backend="unsloth"` raises rather than switching. See [Unsloth Compatibility](../unsloth_compatibility.md) for details.

## Next Steps

- [Quick Start Guide](quickstart.md) - Get started with your first training
- [Configuration Guide](configuration.md) - Learn about configuration options
- [Backend Selection](backend-selection.md) - Choose the right backend