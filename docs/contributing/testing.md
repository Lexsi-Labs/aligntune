# Testing Guide

Testing guidelines for contributing to AlignTune.

## Overview

AlignTune uses [pytest](https://pytest.org/). Settings live in `pytest.ini` (with `--strict-markers`, so a marker must be registered there before you use it); `pytest.ini` takes precedence over the `[tool.pytest.ini_options]` block in `pyproject.toml`.

## Test Structure

### Directory Layout

The test suite is flat, not organized into `core/`/`backends/`/`integration/` subpackages. Tests live directly under `tests/`, named after the module or feature they cover (e.g. `test_gbmpo`, `test_distillation_offline`, `test_adapters_moa`). `tests/conftest.py` holds shared fixtures.

```
tests/
    conftest.py
    test_<feature_or_module>.py   # flat, one per module/feature
    ...
```

When adding a new test file, put it directly under `tests/`, matching the flat convention above.

### Test File Naming

- Test files: `test_<module_name>.py`
- Test classes: `Test<ClassName>`
- Test functions: `test_<function_name>`

```python
class TestBackendFactory:
 def test_create_sft_trainer(self):
 """Test SFT trainer creation."""
 pass
```

## Writing Tests

### Basic Test

```python
import pytest
from aligntune.core.backend_factory import create_sft_trainer

def test_create_sft_trainer():
 """Test basic SFT trainer creation."""
 trainer = create_sft_trainer(
 model_name="microsoft/DialoGPT-small",
 dataset_name="tatsu-lab/alpaca",
 backend="trl",
 max_samples=10
 )
 assert trainer is not None
 assert trainer.config.model.name_or_path == "microsoft/DialoGPT-small"
```

### Fixtures

Use pytest fixtures for reusable test data:

```python
import pytest
from aligntune.core.sft.config import SFTConfig, ModelConfig, DatasetConfig

@pytest.fixture
def sample_config():
 """Sample SFT configuration."""
 return SFTConfig(
 model=ModelConfig(name_or_path="test-model"),
 dataset=DatasetConfig(name="test-dataset")
 )

def test_config_fields(sample_config):
 """The configuration keeps the values it was built with."""
 assert sample_config.model.name_or_path == "test-model"
 assert sample_config.dataset.name == "test-dataset"
```

### Parametrized Tests

Use `@pytest.mark.parametrize` for multiple test cases:

```python
from aligntune.core.long_context.rope_config import RopeConfig

@pytest.mark.parametrize("rope_type", ["linear", "dynamic", "yarn"])
def test_rope_type_accepted(rope_type):
 """Each supported RoPE type is accepted."""
 assert RopeConfig(rope_type=rope_type).rope_type == rope_type
```

## Test Markers

### Available Markers

```python
@pytest.mark.slow # Slow tests
@pytest.mark.integration # Integration tests
@pytest.mark.gpu # Requires GPU
@pytest.mark.unsloth # Requires Unsloth
@pytest.mark.serving # Real export round trips through llama.cpp, Ollama or vLLM (set ALIGNTUNE_SERVING_TESTS=1)
@pytest.mark.wandb # Requires WandB
@pytest.mark.transformers # Requires transformers
@pytest.mark.datasets # Requires datasets
@pytest.mark.peft # Requires peft
```

### Usage

```python
@pytest.mark.slow
def test_large_model_training():
 """Test training with large model."""
 pass

@pytest.mark.gpu
def test_unsloth_backend():
 """Test Unsloth backend (requires GPU)."""
 pass
```

### Running Marked Tests

```bash
# Run all tests except slow
pytest -m "not slow"

# Run only GPU tests
pytest -m gpu

# Run integration tests
pytest -m integration
```

## Test Coverage

### Coverage Requirements

- No coverage threshold is enforced by the configuration or by CI.
- New features should come with tests.

### Running Coverage

```bash
# Run with coverage
pytest --cov=src/aligntune --cov-report=html

# View HTML report
open htmlcov/index.html
```

## Mocking

### External Dependencies

Mock external dependencies:

```python
from unittest.mock import Mock, patch

@patch('aligntune.core.model_loader.build_model')
def test_model_loading(mock_build):
 """Test model loading with mock."""
 mock_build.return_value = (Mock(), Mock())  # (model, tokenizer)
 trainer = create_sft_trainer(...)
 trainer.setup_model()
 mock_build.assert_called_once()
```

## Integration Tests

### Training Pipeline

```python
@pytest.mark.integration
def test_sft_training_pipeline():
 """Test complete SFT training pipeline."""
 trainer = create_sft_trainer(
 model_name="microsoft/DialoGPT-small",
 dataset_name="tatsu-lab/alpaca",
 backend="trl",
 max_samples=10,
 num_epochs=1
 )
 
 # Train
 results = trainer.train()
 assert "train_loss" in results
 
 # Evaluate
 metrics = trainer.evaluate()
 assert "eval_loss" in metrics
 
 # Save
 path = trainer.save_model()
 assert path is not None
```

## Best Practices

1. **Test Isolation**: Each test should be independent
2. **Fast Tests**: Keep unit tests fast (<1s)
3. **Clear Names**: Use descriptive test names
4. **One Assertion**: One concept per test
5. **Fixtures**: Use fixtures for setup/teardown

## Running Tests

### All Tests

```bash
pytest
```

### Specific Test

```bash
pytest tests/test_advisor.py::TestDataStructures::test_gpu_profile_creation
```

### Verbose Output

```bash
pytest -v
```

### With Coverage

```bash
pytest --cov=src/aligntune --cov-report=term-missing
```

## Continuous Integration

`.github/workflows/tests.yml` runs on pull requests to `main` and on pushes to `main`. It runs
an explicit list of CPU-only test files (`python -m pytest ... tests/test_x.py ...`), not the whole
suite: tests that need a GPU, Unsloth, network access to the Hub or W&B are left out. Add your test
file to that list when it needs none of those.

## Next Steps

- [Code Style Guide](code-style.md) - Code style guidelines
- [Contributing Guide](guide.md) - General contributing guide