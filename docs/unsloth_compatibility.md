# Unsloth Compatibility Guide

This document provides comprehensive information about Unsloth compatibility with AlignTune, including supported versions, known issues, and troubleshooting steps.

## Overview

Unsloth provides faster training with memory optimizations, but requires specific environment configurations. With `backend="auto"` (the default) AlignTune does not use Unsloth where it cannot train the run, and says why (see [Backend Selection](getting-started/backend-selection.md#automatic-backend-selection)). `backend="unsloth"` that cannot be used is an error, unless you pass `allow_backend_fallback=True`.

## Supported Versions

### Recommended Combinations

| PyTorch | CUDA | Unsloth | Status |
|---------|------|---------|--------|
| 2.11 to 2.13 (`torch>=2.11,<2.14`, required by AlignTune) | matching your driver | 2026.11.13 | Supported |

### Python Requirements
- Python 3.11+ (matching `pyproject.toml`'s `requires-python`)
- CUDA-capable GPU (for GPU training)

## Currently Pinned Versions

Unsloth is optional and is **not** shipped with AlignTune. The tested release is
`2026.11.13`; install it after the `unsloth` extra:

```bash
pip install "aligntune[unsloth]"
pip install --no-deps unsloth==2026.11.13 unsloth_zoo==2026.11.13
```

`--no-deps` is needed because Unsloth's published metadata caps
`transformers<=5.17.0`, while AlignTune pins `transformers==5.24.1` and
`trl==1.15.0`. Unsloth is under its own licence (see `THIRD_PARTY_LICENSES.md`).
The findings below were recorded with the earlier `2026.7.2` release and
`trl==1.7.1`.

**Note on SDFT**: if `privileged_context` ends up empty for your dataset (training completes at `global_step=0` with no error), your dataset likely has no context-like column for the automatic alias scan to match. Set `privileged_context_column` explicitly to the column that holds the context.

## Algorithm-Specific Findings (trl 1.7.1 + unsloth 2026.7.2)

These were found and fixed via end-to-end training runs, not code review alone. Documented here since they're specific to this version combination and could resurface if either package is upgraded again.

| Algorithm | Backend | Issue | Status |
|---|---|---|---|
| ORPO | Unsloth | Unsloth silently truncates a forward pass's returned `logits` to its configured `max_seq_length`, but `ORPOTrainer.concatenated_forward` builds `labels` from the untruncated input, mismatches once a concatenated chosen+rejected batch exceeds `max_seq_length` (more likely for ORPO/CPO than single-sequence trainers) | **Fixed**: `labels` realigned to Unsloth's actual returned length |

## Known Compatibility Issues

### 1. CUDA Symbol Errors
**Error**: `undefined symbol: _ZN3c104cuda9SetDeviceEa`

**Cause**: The PyTorch build and Unsloth's CUDA extensions do not match.

**Solutions**:
- Reinstall PyTorch (`torch>=2.11,<2.14`) from the wheel index that matches your driver
- Use TRL backends instead: `--backend trl`

### 2. Flash Attention Issues
**Error**: Flash Attention 2 installation broken

**Cause**: CUDA version incompatibility with Flash Attention.

**Solutions**:
- Unsloth automatically falls back to Xformers
- Update Flash Attention: `pip install --upgrade flash-attn`
- Use TRL backends: `--backend trl`

### 3. Version Mismatches
**Error**: Version incompatibility between dependencies

**Solutions**:
- Check compatibility matrix above
- Align PyTorch with your CUDA version, and install Unsloth with `--no-deps` at the tested release (`unsloth==2026.11.13 unsloth_zoo==2026.11.13`)
- Use TRL backends: `--backend trl`

## Environment Setup

### Optimal Setup
```bash
# Install PyTorch with CUDA support
pip install "torch>=2.11,<2.14" torchvision --index-url https://download.pytorch.org/whl/cu128

# Install AlignTune, then the tested Unsloth release
pip install -e ".[unsloth]"
pip install --no-deps unsloth==2026.11.13 unsloth_zoo==2026.11.13
```

### Alternative Setup (if CUDA issues persist)
```bash
# Use TRL backends instead
pip install torch transformers trl
pip install -e .
```

## Troubleshooting

### 1. Check Environment
```bash
# Run comprehensive diagnostics
aligntune diagnose system

# Check basic info with verbose output
aligntune info --verbose
```

### 2. Common Issues and Solutions

#### Unsloth Not Detected

Unsloth is not shipped with AlignTune: install it as shown in
[Currently Pinned Versions](#currently-pinned-versions). If it is installed and
still not detected, it is almost always a GPU/CUDA problem at import time.

```bash
# Check that the installed Unsloth imports on this machine
python -c "import unsloth; print('Unsloth available')"

# If it errors, check CUDA compatibility
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}')"
```

#### CUDA Symbol Errors
- **Solution 1**: Reinstall PyTorch (`torch>=2.11,<2.14`) from the wheel index that matches your driver
- **Solution 2**: Use TRL backends: `--backend trl`

#### Flash Attention Issues
- Unsloth automatically falls back to Xformers
- No action required, but performance may be slightly reduced

### 3. Use the TRL Backend

If Unsloth is not available, ask for TRL or let `auto` choose it (`--backend unsloth` raises):

```bash
# Explicitly use TRL backends
aligntune train --model microsoft/DialoGPT-medium --dataset tatsu-lab/alpaca --backend trl

# Or let AlignTune auto-select
aligntune train --model microsoft/DialoGPT-medium --dataset tatsu-lab/alpaca --backend auto
```

## Performance Comparison

| Backend | Speed | Memory | Compatibility |
|---------|-------|--------|---------------|
| Unsloth | faster | 80% less | Requires specific setup |
| TRL | Standard | Standard | Universal |
| Legacy | Standard | Standard | Universal |

## Diagnostic Commands

### Basic Information
```bash
# Show system status
aligntune info

# Show detailed diagnostics
aligntune info --verbose
```

### Comprehensive Diagnostics
```bash
# Run full environment check
aligntune diagnose system
```

### Backend Selection
```bash
# List available backends
aligntune list-backends-cmd

# Validate model compatibility
aligntune validate model microsoft/DialoGPT-medium
```

## Error Messages and Solutions

### "Unsloth not available: cuda_symbol_error"
- **Cause**: CUDA version incompatibility
- **Solution**: Use TRL backends or fix CUDA setup

### "Unsloth not available: flash_attention_error"
- **Cause**: Flash Attention compatibility issues
- **Solution**: Unsloth will auto-fallback to Xformers

### "Unsloth not available: missing_dependency"
- **Cause**: A dependency Unsloth needs (e.g. a CUDA-enabled `torch`) failed to import
- **Solution**: Fix the CUDA/PyTorch install, or use TRL backends

## Best Practices

1. **Always test with `aligntune diagnose system`** before training
2. **Use `--backend auto`** to let AlignTune choose the best available backend
3. **Check logs** for detailed error information
4. **Fallback to TRL** if Unsloth has issues
5. **Update dependencies** regularly for best compatibility

## Getting Help

If you encounter issues not covered in this guide:

1. Run `aligntune diagnose system` and share the output
2. Check the logs for detailed error messages
3. Try using TRL backends as a fallback
4. Report issues with full diagnostic output

---

For more information, see the [main README](https://github.com/Lexsi-Labs/aligntune/blob/main/README.md) or run `aligntune info --help`.