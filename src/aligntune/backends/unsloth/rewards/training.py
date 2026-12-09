"""
Unsloth Reward Model Training System for AlignTune.

This module provides comprehensive reward model training capabilities with strict validation,
no fallbacks, and production-ready implementations, organized as the Unsloth backend entrypoint
for custom reward model training (registered alongside the other Unsloth trainers).

IMPORTANT - Unsloth + Sequence Classification limitation:
Unsloth's `FastLanguageModel` does not reliably support `AutoModelForSequenceClassification`-style
classification heads (see the identical caveat in
`aligntune/backends/unsloth/rl/dpo/dpo.py::setup_model()`: "Unsloth doesn't perfectly support
SequenceClassification yet, so fallback to TRL loading for them"). A reward model IS a
sequence-classification model (num_labels=1), so this "Unsloth version" of the trainer is honest
about that limitation: it is registered/organized as the Unsloth backend entrypoint, but it loads
and trains the classification backbone with standard Hugging Face classes (`use_unsloth=False`
semantics) rather than forcing Unsloth's `FastLanguageModel` onto an architecture it doesn't
properly support. This was verified directly against `aligntune/core/model_loader.py::build_model`:
when `use_unsloth=True`, `build_model()` unconditionally calls `FastLanguageModel.from_pretrained`
(a causal-LM loader) and then applies LoRA via `PEFTFactory.apply_to_unsloth` - there is no
branch for `TaskType.TEXT_CLASSIFICATION` anywhere inside the `use_unsloth=True` path. The
`TaskType.TEXT_CLASSIFICATION` branch that builds an `AutoModelForSequenceClassification` only
exists in the `else` (`use_unsloth=False`) branch of `build_model()`. So
`build_model(..., task_type=TaskType.TEXT_CLASSIFICATION, use_unsloth=True)` would silently load a
causal-LM backbone instead of a classification head - it does NOT work. Hence this module keeps
`use_unsloth=False` for the classification backbone by default, with the reasoning documented
inline at the call sites below.
"""

import logging
import os
import json
from pathlib import Path
from typing import List, Optional, Dict, Any, Union, Tuple
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from trl import RewardTrainer, RewardConfig
import numpy as np
from dataclasses import dataclass

from ....rewards.core import CompositeReward, RewardFunction
from ....rewards.registry import RewardRegistry

logger = logging.getLogger(__name__)


class RewardModelDataset(Dataset):
    """
    PyTorch Dataset for reward model training data.

    Handles tokenization, padding, and reward score preparation with strict validation.
    """

    def __init__(
        self,
        texts: List[str],
        reward_scores: List[float],
        tokenizer: AutoTokenizer,
        max_length: int = 512,
        reference_texts: Optional[List[str]] = None
    ):
        """
        Initialize dataset with strict validation.

        Args:
            texts: List of input texts
            reward_scores: List of reward scores (must match texts length)
            tokenizer: Tokenizer for text processing
            max_length: Maximum sequence length
            reference_texts: Optional reference texts for comparison
        """
        # Strict validation
        if not texts:
            raise ValueError("texts cannot be empty")
        if not reward_scores:
            raise ValueError("reward_scores cannot be empty")
        if len(texts) != len(reward_scores):
            raise ValueError(
                f"texts and reward_scores must have same length. "
                f"Got {len(texts)} texts and {len(reward_scores)} scores"
            )
        if max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")

        # Validate reward scores are numeric
        for i, score in enumerate(reward_scores):
            if not isinstance(score, (int, float)):
                raise TypeError(f"reward_scores[{i}] must be numeric, got {type(score)}")
            if np.isnan(score) or np.isinf(score):
                raise ValueError(f"reward_scores[{i}] is invalid: {score}")

        # Validate reference texts if provided
        if reference_texts is not None:
            if len(reference_texts) != len(texts):
                raise ValueError(
                    f"reference_texts length ({len(reference_texts)}) "
                    f"must match texts length ({len(texts)})"
                )

        self.texts = texts
        self.reward_scores = reward_scores
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.reference_texts = reference_texts

        logger.info(f"Created RewardModelDataset with {len(texts)} samples")
        logger.info(f"Reward score range: [{min(reward_scores):.3f}, {max(reward_scores):.3f}]")

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get item with tokenization and error handling.

        Args:
            idx: Index of the item

        Returns:
            Dictionary with input_ids, attention_mask, and labels
        """
        if idx >= len(self.texts):
            raise IndexError(f"Index {idx} out of range for dataset of size {len(self.texts)}")

        text = self.texts[idx]
        reward_score = self.reward_scores[idx]

        # Tokenize text
        try:
            encoding = self.tokenizer(
                text,
                truncation=True,
                padding='max_length',
                max_length=self.max_length,
                return_tensors='pt'
            )
        except Exception as e:
            raise RuntimeError(f"Tokenization failed for text at index {idx}: {e}") from e

        # Prepare labels (reward scores)
        labels = torch.tensor([reward_score], dtype=torch.float32)

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': labels
        }


class RewardModelValidator:
    """
    Strict validation for reward model configurations.

    No fallbacks, no assumptions - fail fast with clear errors.
    """

    @staticmethod
    def validate_reward_source(source_config) -> None:
        """
        Validate reward model source with NO fallbacks.

        Args:
            source_config: RewardModelSourceConfig to validate

        Raises:
            ValueError: If validation fails
        """
        if not source_config:
            raise ValueError("reward_model_source must be specified")

        sources = [
            source_config.model_name,
            source_config.model_path,
            source_config.training_config
        ]
        source_count = sum(x is not None for x in sources)

        if source_count == 0:
            raise ValueError(
                "Must specify exactly one reward source: "
                "model_name (HF Hub), model_path (local), or training_config (custom)"
            )
        if source_count > 1:
            raise ValueError(
                f"Multiple reward sources specified. Found: "
                f"model_name={source_config.model_name}, "
                f"model_path={source_config.model_path}, "
                f"training_config={source_config.training_config}. "
                "Specify exactly ONE."
            )

    @staticmethod
    def validate_training_config(config) -> None:
        """
        Validate training configuration with NO defaults.

        Args:
            config: RewardModelTrainingConfig to validate

        Raises:
            ValueError: If validation fails
        """
        if not config.training_texts:
            raise ValueError("training_texts cannot be empty")
        if not isinstance(config.training_texts, list):
            raise TypeError(f"training_texts must be list, got {type(config.training_texts)}")
        if len(config.training_texts) < 10:
            raise ValueError(f"Need at least 10 training texts, got {len(config.training_texts)}")
        if not config.reward_functions:
            raise ValueError("reward_functions cannot be empty")
        if not config.base_model_name:
            raise ValueError("base_model_name cannot be empty")
        if not config.output_dir:
            raise ValueError("output_dir cannot be empty")

        # Validate reward functions exist in registry
        for func_name in config.reward_functions:
            try:
                RewardRegistry.get_reward_function(func_name)
            except KeyError:
                available = list(RewardRegistry.list_reward_functions().keys())
                raise ValueError(
                    f"Reward function '{func_name}' not found in registry. "
                    f"Available: {available}"
                )

        # Validate optional fields if provided
        if config.reference_texts and len(config.reference_texts) != len(config.training_texts):
            raise ValueError("reference_texts length must match training_texts")
        if config.reward_weights:
            if len(config.reward_weights) != len(config.reward_functions):
                raise ValueError("reward_weights length must match reward_functions")
            if not all(w > 0 for w in config.reward_weights):
                raise ValueError("All reward_weights must be positive")

        # Validate training params
        if config.num_epochs <= 0:
            raise ValueError(f"num_epochs must be positive, got {config.num_epochs}")
        if config.learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {config.learning_rate}")
        if config.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {config.batch_size}")
        if config.max_length <= 0:
            raise ValueError(f"max_length must be positive, got {config.max_length}")

    @staticmethod
    def validate_hf_model_access(model_name: str) -> None:
        """
        Validate HuggingFace model is accessible.

        Args:
            model_name: Model name to validate

        Raises:
            ValueError: If model is not accessible
        """
        try:
            from huggingface_hub import model_info
            info = model_info(model_name)
            if not info:
                raise ValueError(f"Model {model_name} not found on HuggingFace Hub")
            logger.info(f"✅ Model {model_name} is accessible on HuggingFace Hub")
        except Exception as e:
            raise ValueError(f"Cannot access model {model_name} on HuggingFace Hub: {e}") from e

    @staticmethod
    def validate_local_path(path: str) -> None:
        """
        Validate local path exists and is readable.

        Args:
            path: Path to validate

        Raises:
            FileNotFoundError: If path doesn't exist
        """
        path_obj = Path(path)
        if not path_obj.exists():
            raise FileNotFoundError(f"Path does not exist: {path}")
        if not path_obj.is_dir():
            raise ValueError(f"Path is not a directory: {path}")

        # Check for required model files
        required_files = ['config.json', 'pytorch_model.bin']
        for file_name in required_files:
            file_path = path_obj / file_name
            if not file_path.exists():
                # Try alternative names
                alt_files = ['model.safetensors', 'pytorch_model-00001-of-00001.bin']
                found = any((path_obj / alt).exists() for alt in alt_files)
                if not found:
                    raise FileNotFoundError(f"Required model file not found: {file_name}")

        logger.info(f"✅ Local model path validated: {path}")


class TRLCompatibleRewardModel(AutoModelForSequenceClassification):
    """
    Custom reward model wrapper that adds TRL-compatible score method.

    TRL's PPO trainer expects reward models to have a score method that takes
    hidden states and returns reward scores. This wrapper adds that functionality.

    Note: kept as `TRLCompatibleRewardModel` (not renamed) even in the Unsloth backend module -
    the "TRL" in the name refers to the TRL PPOTrainer interface this wrapper is compatible
    with, not the loading backend, and that compatibility requirement is unchanged here.
    """

    def __init__(self, base_model):
        # Copy all attributes from the base model
        self.__dict__.update(base_model.__dict__)
        self.__class__ = type('TRLCompatibleRewardModel', (self.__class__, base_model.__class__), {})

        # Ensure we have the score_head (classification head)
        if not hasattr(self, 'score') or not hasattr(self, 'classifier'):
            # The base model should already have a classifier head
            pass

    def score(self, hidden_states):
        """
        Compute reward scores from hidden states.

        Args:
            hidden_states: Hidden states from the model's forward pass

        Returns:
            Reward scores tensor
        """
        # Use the classifier head to compute scores from hidden states
        if hasattr(self, 'classifier'):
            # For models with a classifier head
            logits = self.classifier(hidden_states)
        elif hasattr(self, 'score'):
            # For models with a score head
            logits = self.score(hidden_states)
        else:
            # Fallback: use the last layer
            logits = self.lm_head(hidden_states) if hasattr(self, 'lm_head') else hidden_states

        # Ensure we return a tensor, not a tuple
        if isinstance(logits, tuple):
            logits = logits[0]  # Take the first element if it's a tuple

        # Return the logits as reward scores
        return logits.squeeze(-1) if logits.dim() > 1 else logits


class UnslothRewardModelLoader:
    """
    Comprehensive reward model loader with strict validation - Unsloth backend entrypoint.

    Handles HF Hub, local, and custom trained models with proper error handling.

    Note on Unsloth: reward models are `AutoModelForSequenceClassification`-based, and Unsloth's
    `FastLanguageModel` does not reliably support that architecture family (see module docstring
    and the matching comment in `backends/unsloth/rl/dpo/dpo.py::setup_model()`). This loader
    therefore loads with standard `transformers` classes rather than `FastLanguageModel`,
    matching the `use_unsloth=False` fallback used elsewhere in this repo for reward/value models.
    """

    def __init__(self):
        """Initialize loader."""
        self.logger = logging.getLogger(__name__)

    def load_from_huggingface(self, model_name: str, **kwargs) -> AutoModelForSequenceClassification:
        """
        Load reward model from HuggingFace Hub with validation.

        Args:
            model_name: Model name on HuggingFace Hub
            **kwargs: Additional arguments for model loading

        Returns:
            Loaded reward model

        Raises:
            ValueError: If model loading fails
        """
        self.logger.info(f"Loading reward model from HuggingFace Hub: {model_name}")

        # Validate model access
        RewardModelValidator.validate_hf_model_access(model_name)

        try:
            # Load tokenizer first to validate
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.logger.info(f"✅ Tokenizer loaded: {tokenizer.__class__.__name__}")

            # Load model with validation.
            # Intentionally NOT using unsloth.FastLanguageModel here: Unsloth doesn't perfectly
            # support SequenceClassification yet, so we fall back to standard transformers
            # loading for the classification backbone (same reasoning as
            # backends/unsloth/rl/dpo/dpo.py's reward/value model loading).
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=1,  # Reward models typically have 1 output
                trust_remote_code=kwargs.get('trust_remote_code', False),
                torch_dtype=kwargs.get('torch_dtype', torch.float16),
                device_map=kwargs.get('device_map', 'auto')
            )

            # Validate model architecture
            if model.config.num_labels != 1:
                self.logger.warning(
                    f"Model has {model.config.num_labels} labels, expected 1 for reward model"
                )

            self.logger.info(f"✅ Reward model loaded successfully: {model.config.architectures}")

            # Wrap with TRL-compatible interface
            trl_model = TRLCompatibleRewardModel(model)
            self.logger.info("✅ Wrapped reward model with TRL-compatible score method")
            return trl_model

        except Exception as e:
            raise RuntimeError(f"Failed to load model {model_name}: {e}") from e

    def load_from_local(self, model_path: str, **kwargs) -> AutoModelForSequenceClassification:
        """
        Load reward model from local path with validation.

        Args:
            model_path: Local path to model directory
            **kwargs: Additional arguments for model loading

        Returns:
            Loaded reward model

        Raises:
            FileNotFoundError: If path doesn't exist
        """
        self.logger.info(f"Loading reward model from local path: {model_path}")

        # Validate path
        RewardModelValidator.validate_local_path(model_path)

        try:
            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.logger.info(f"✅ Tokenizer loaded from {model_path}")

            # Load model.
            # Intentionally NOT using unsloth.FastLanguageModel here - see note in
            # load_from_huggingface() above.
            model = AutoModelForSequenceClassification.from_pretrained(
                model_path,
                num_labels=1,
                trust_remote_code=kwargs.get('trust_remote_code', False),
                torch_dtype=kwargs.get('torch_dtype', torch.float16),
                device_map=kwargs.get('device_map', 'auto')
            )

            self.logger.info(f"✅ Local reward model loaded successfully")

            # Wrap with TRL-compatible interface
            trl_model = TRLCompatibleRewardModel(model)
            self.logger.info("✅ Wrapped local reward model with TRL-compatible score method")
            return trl_model

        except Exception as e:
            raise RuntimeError(f"Failed to load local model from {model_path}: {e}") from e


class UnslothRewardModelTrainer:
    """
    Main reward model trainer - Unsloth backend entrypoint.

    Generates training data from reward functions and trains neural reward models.

    Unsloth caveat: this class is registered/organized as the Unsloth backend's reward-model
    trainer (so it can be selected consistently alongside the other Unsloth trainers), but the
    underlying classification backbone (`AutoModelForSequenceClassification`, num_labels=1) is
    loaded and trained with standard Hugging Face classes, not `unsloth.FastLanguageModel`.
    This mirrors the exact same design decision already made for reward/value models in
    `backends/unsloth/rl/dpo/dpo.py::setup_model()` ("Unsloth doesn't perfectly support
    SequenceClassification yet, so fallback to TRL loading for them"), and was independently
    confirmed against `aligntune/core/model_loader.py::build_model()`, whose `use_unsloth=True`
    path has no `TaskType.TEXT_CLASSIFICATION` branch at all (it only builds causal-LM models via
    `FastLanguageModel.from_pretrained`). All pairwise/pointwise reward-model training logic below
    is kept byte-for-byte equivalent to the TRL version.
    """

    def __init__(
        self,
        base_model_name: str,
        reward_functions: Optional[List[RewardFunction]] = None,
        composite_weights: Optional[List[float]] = None
    ):
        """
        Initialize trainer with strict validation.

        Args:
            base_model_name: Base model for reward model training
            reward_functions: List of reward functions to use
            composite_weights: Weights for composite reward
        """
        self.logger = logging.getLogger(__name__)

        # Validate inputs
        if not base_model_name:
            raise ValueError("base_model_name cannot be empty")

        self.base_model_name = base_model_name
        self.reward_functions = reward_functions or []
        self.composite_weights = composite_weights

        # Create composite reward if functions provided
        if self.reward_functions:
            self.composite_reward = CompositeReward(
                self.reward_functions,
                self.composite_weights
            )
            self.logger.info(f"Created composite reward with {len(self.reward_functions)} functions")
        else:
            self.composite_reward = None
            self.logger.warning("No reward functions provided - will need manual reward scores")

    @classmethod
    def is_available(cls) -> bool:
        """
        Check if the Unsloth reward model trainer's dependencies are available.

        Same import checks as the TRL version's reward training module, plus `unsloth` itself
        (required so this trainer can be registered consistently alongside the other Unsloth
        backend trainers).
        """
        try:
            import unsloth
            import torch
            from transformers import (
                AutoTokenizer,
                AutoModelForSequenceClassification,
                TrainingArguments,
                Trainer,
            )
            from trl import RewardTrainer, RewardConfig
            return True
        except ImportError:
            return False

    def load_training_data(
        self,
        texts: Optional[List[str]] = None,
        dataset_name: Optional[str] = None,
        dataset_path: Optional[str] = None,
        dataset_split: str = "train",
        text_column: str = "text",
        max_samples: Optional[int] = None
    ) -> List[str]:
        """
        Load training texts from various sources.

        Args:
            texts: Direct list of texts (highest priority)
            dataset_name: HuggingFace dataset name
            dataset_path: Local file path (JSON/CSV/TXT)
            dataset_split: Dataset split to use
            text_column: Column name containing text data
            max_samples: Maximum number of samples to load

        Returns:
            List of training texts

        Raises:
            ValueError: If no valid data source provided
        """
        if texts is not None:
            self.logger.info(f"Using provided texts: {len(texts)} samples")
            training_texts = texts

        elif dataset_name is not None:
            self.logger.info(f"Loading dataset from HuggingFace: {dataset_name}")
            training_texts = self._load_from_huggingface_dataset(
                dataset_name, dataset_split, text_column, max_samples
            )

        elif dataset_path is not None:
            self.logger.info(f"Loading dataset from local path: {dataset_path}")
            training_texts = self._load_from_local_file(
                dataset_path, text_column, max_samples
            )

        else:
            raise ValueError(
                "No training data source provided. Must specify one of: "
                "texts, dataset_name, or dataset_path"
            )

        if max_samples and len(training_texts) > max_samples:
            training_texts = training_texts[:max_samples]
            self.logger.info(f"Limited to {max_samples} samples")

        self.logger.info(f"Loaded {len(training_texts)} training texts")
        return training_texts

    def _load_from_huggingface_dataset(
        self,
        dataset_name: str,
        split: str,
        text_column: str,
        max_samples: Optional[int]
    ) -> List[str]:
        """Load texts from HuggingFace dataset."""
        try:
            from datasets import load_dataset

            # Load dataset
            dataset = load_dataset(dataset_name, split=split)

            # Extract texts
            if text_column not in dataset.column_names:
                available_cols = ", ".join(dataset.column_names)
                raise ValueError(
                    f"Column '{text_column}' not found in dataset. "
                    f"Available columns: {available_cols}"
                )

            texts = dataset[text_column]

            # Convert to list and filter empty texts
            texts = [text for text in texts if text and text.strip()]

            if not texts:
                raise ValueError("No valid texts found in dataset")

            return texts

        except ImportError:
            raise ImportError(
                "datasets library required for HuggingFace dataset loading. "
                "Install with: pip install datasets"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load HuggingFace dataset: {e}") from e

    def _load_from_local_file(
        self,
        file_path: str,
        text_column: str,
        max_samples: Optional[int]
    ) -> List[str]:
        """Load texts from local file."""
        import os
        import json
        import csv

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        file_ext = os.path.splitext(file_path)[1].lower()

        try:
            if file_ext == '.json':
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                # Handle different JSON structures
                if isinstance(data, list):
                    texts = [item[text_column] if isinstance(item, dict) else str(item) for item in data]
                elif isinstance(data, dict) and text_column in data:
                    texts = data[text_column]
                else:
                    raise ValueError(f"Invalid JSON structure. Expected list or dict with '{text_column}' key")

            elif file_ext == '.csv':
                import pandas as pd
                df = pd.read_csv(file_path)

                if text_column not in df.columns:
                    available_cols = ", ".join(df.columns)
                    raise ValueError(
                        f"Column '{text_column}' not found in CSV. "
                        f"Available columns: {available_cols}"
                    )

                texts = df[text_column].tolist()

            elif file_ext in ['.txt', '.text']:
                with open(file_path, 'r', encoding='utf-8') as f:
                    texts = [line.strip() for line in f if line.strip()]

            else:
                raise ValueError(f"Unsupported file format: {file_ext}. Supported: .json, .csv, .txt")

            # Filter empty texts
            texts = [text for text in texts if text and text.strip()]

            if not texts:
                raise ValueError("No valid texts found in file")

            return texts

        except Exception as e:
            raise RuntimeError(f"Failed to load local file: {e}") from e

    def generate_training_data(
        self,
        texts: List[str],
        references: Optional[List[str]] = None,
        batch_size: int = 32
    ) -> RewardModelDataset:
        """
        Generate training data using composite reward functions.

        Args:
            texts: List of input texts
            references: Optional reference texts
            batch_size: Batch size for reward computation

        Returns:
            RewardModelDataset with computed rewards

        Raises:
            ValueError: If no reward functions available
        """
        if not self.composite_reward:
            raise ValueError("No reward functions available for training data generation")

        self.logger.info(f"Generating training data for {len(texts)} texts")

        # Compute rewards in batches
        try:
            if references:
                reward_scores = self.composite_reward.batch_compute(
                    texts, references, batch_size=batch_size
                )
            else:
                reward_scores = self.composite_reward.batch_compute(
                    texts, batch_size=batch_size
                )
        except Exception as e:
            raise RuntimeError(f"Failed to compute rewards: {e}") from e

        # Validate computed rewards
        if len(reward_scores) != len(texts):
            raise ValueError(
                f"Reward computation mismatch: {len(texts)} texts, {len(reward_scores)} scores"
            )

        # Check for invalid scores
        invalid_scores = [i for i, score in enumerate(reward_scores)
                         if np.isnan(score) or np.isinf(score)]
        if invalid_scores:
            raise ValueError(f"Invalid reward scores at indices: {invalid_scores}")

        self.logger.info(f"✅ Generated {len(reward_scores)} reward scores")
        self.logger.info(f"Reward range: [{min(reward_scores):.3f}, {max(reward_scores):.3f}]")

        # Create tokenizer for dataset
        try:
            tokenizer = AutoTokenizer.from_pretrained(self.base_model_name)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
        except Exception as e:
            raise RuntimeError(f"Failed to load tokenizer: {e}") from e

        return RewardModelDataset(
            texts=texts,
            reward_scores=reward_scores,
            tokenizer=tokenizer,
            reference_texts=references
        )

    def train_reward_model(
        self,
        training_data: RewardModelDataset,
        output_dir: str,
        num_epochs: int = 3,
        learning_rate: float = 1e-5,
        batch_size: int = 8,
        gradient_accumulation_steps: int = 4,
        **kwargs
    ) -> str:
        """
        Train reward model with a standard (non-Unsloth) classification backbone.

        Note: the classification backbone (`AutoModelForSequenceClassification`) is loaded
        directly with `transformers`, not `unsloth.FastLanguageModel` - see the class/module
        docstrings for why. Typical output_dir convention for this Unsloth-backend trainer is
        something like "./output/unsloth_reward_model" (matching the "unsloth_" output naming
        used by the other Unsloth trainers in this repo), though the caller controls the exact
        value.

        Args:
            training_data: Training dataset
            output_dir: Directory to save trained model
            num_epochs: Number of training epochs
            learning_rate: Learning rate
            batch_size: Training batch size
            gradient_accumulation_steps: Gradient accumulation steps
            **kwargs: Additional training arguments

        Returns:
            Path to trained model

        Raises:
            RuntimeError: If training fails
        """
        self.logger.info(f"Training Unsloth-backend reward model for {num_epochs} epochs")
        self.logger.info(f"Output directory: {output_dir}")

        # Validate training data
        if len(training_data) == 0:
            raise ValueError("Training data cannot be empty")

        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        try:
            # Load base model.
            # Intentionally NOT using unsloth.FastLanguageModel here: Unsloth doesn't perfectly
            # support SequenceClassification yet, so this Unsloth-backend trainer falls back to
            # standard transformers loading for the classification backbone (same reasoning as
            # backends/unsloth/rl/dpo/dpo.py's reward/value model loading, and confirmed against
            # aligntune/core/model_loader.py::build_model(), whose use_unsloth=True path has no
            # TaskType.TEXT_CLASSIFICATION branch).
            model = AutoModelForSequenceClassification.from_pretrained(
                self.base_model_name,
                num_labels=1,
                torch_dtype=torch.float32
            )

            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(self.base_model_name)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            # Create training arguments
            training_args = TrainingArguments(
                output_dir=output_dir,
                num_train_epochs=num_epochs,
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=gradient_accumulation_steps,
                learning_rate=learning_rate,
                logging_steps=kwargs.get('logging_steps', 10),
                save_steps=kwargs.get('save_steps', 100),
                eval_steps=kwargs.get('eval_steps', None),
                eval_strategy="no",
                save_total_limit=2,
                remove_unused_columns=False,
                report_to="none",  # Disable wandb logging
                fp16=False,  # Disable mixed precision
                bf16=False,  # Disable bfloat16
            )

            # Create trainer
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=training_data,
                processing_class=tokenizer
            )

            # Train model
            self.logger.info("Starting Unsloth-backend reward model training...")
            trainer.train()

            # Save model
            trainer.save_model()
            tokenizer.save_pretrained(output_dir)

            # Save metadata
            metadata = {
                "base_model": self.base_model_name,
                "backend": "unsloth",
                "num_epochs": num_epochs,
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "training_samples": len(training_data),
                "reward_functions": [f.__class__.__name__ for f in self.reward_functions] if self.reward_functions else [],
                "composite_weights": self.composite_weights
            }

            with open(output_path / "training_metadata.json", "w") as f:
                json.dump(metadata, f, indent=2)

            self.logger.info(f"✅ Unsloth-backend reward model training completed: {output_dir}")
            return output_dir

        except Exception as e:
            self.logger.error(f"❌ Unsloth-backend reward model training failed: {e}")
            raise RuntimeError(f"Training failed: {e}") from e

    def create_scalable_pipeline(
        self,
        training_texts: List[str],
        output_dir: str,
        reference_texts: Optional[List[str]] = None,
        **training_kwargs
    ) -> str:
        """
        Create scalable training pipeline.

        Args:
            training_texts: Texts for training
            output_dir: Output directory
            reference_texts: Optional reference texts
            **training_kwargs: Training parameters

        Returns:
            Path to trained model
        """
        self.logger.info("Creating scalable Unsloth-backend reward model training pipeline")

        # Generate training data
        training_data = self.generate_training_data(
            texts=training_texts,
            references=reference_texts,
            batch_size=training_kwargs.pop('data_batch_size', 32)
        )

        # Train model
        model_path = self.train_reward_model(
            training_data=training_data,
            output_dir=output_dir,
            **training_kwargs
        )

        return model_path
