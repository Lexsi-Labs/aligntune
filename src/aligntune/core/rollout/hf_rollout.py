"""
HuggingFace Transformers rollout backend for generation during RL training.

Uses standard transformers.AutoModelForCausalLM.generate() for compatibility.

vLLM Rollout Backend
"""

import logging
import sys
from typing import List, Optional, Dict, Any
import torch
from transformers import AutoTokenizer

from .base import BaseRolloutBackend
from aligntune.core.model_classes import load_causal_lm

logger = logging.getLogger(__name__)


class HFRolloutBackend(BaseRolloutBackend):
    """
    HuggingFace Transformers-based rollout backend.

    Uses standard transformers.generate() for inference.
    This is the baseline backend for compatibility with all models.
    """

    def __init__(
        self,
        model_name_or_path: str,
        tokenizer_name: Optional[str] = None,
        device: str = "auto",
        dtype: str = "auto",
        **kwargs
    ):
        """
        Initialize HF rollout backend.

        Args:
            model_name_or_path: Model name or path
            tokenizer_name: Tokenizer name (defaults to model_name_or_path)
            device: Device placement ("auto", "cuda", "cpu")
            dtype: Data type ("auto", "float32", "float16", "bfloat16")
            **kwargs: Additional configuration
        """
        super().__init__(model_name_or_path, **kwargs)
        self.tokenizer_name = tokenizer_name or model_name_or_path
        self.device = device
        self.dtype = dtype
        self.model = None
        self.tokenizer = None

    def _load_model(self, model_name_or_path: str):
        """Load a causal LM from a name or folder with this backend's device and dtype."""
        model_kwargs = {
            "trust_remote_code": self.config.get("trust_remote_code", True),
        }

        if self.device == "auto":
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["device_map"] = self.device

        if self.dtype == "auto":
            model_kwargs["torch_dtype"] = torch.float32
        elif self.dtype == "float16":
            model_kwargs["torch_dtype"] = torch.float16
        elif self.dtype == "bfloat16":
            model_kwargs["torch_dtype"] = torch.bfloat16

        if "unsloth" in sys.modules:
            # Importing Unsloth patches the attention classes' forward for the whole
            # process, and the patched forward needs attributes (apply_qkv,
            # max_seq_length, rotary_emb, ...) that only FastLanguageModel sets.
            # A plain AutoModelForCausalLM would fail with
            # "'Qwen2Attention' object has no attribute 'apply_qkv'".
            from unsloth import FastLanguageModel

            model, _ = FastLanguageModel.from_pretrained(
                model_name=model_name_or_path,
                max_seq_length=self.config.get("max_seq_length", 2048),
                dtype=model_kwargs.get("torch_dtype"),
                load_in_4bit=False,
            )
            FastLanguageModel.for_inference(model)
        else:
            model = load_causal_lm(
                model_name_or_path,
                **model_kwargs
            )
        # Looped models: generate at the configured depth (loop=...), else at
        # the depth in the folder's loop card, not the checkpoint default.
        from aligntune.core.peft.loop_settings import apply_loop_card, apply_loop_settings

        if self.config.get("loop"):
            apply_loop_settings(model.config, self.config["loop"])
        else:
            apply_loop_card(model_name_or_path, model.config)
        return model

    def initialize(self) -> None:
        """Load HF model and tokenizer."""
        logger.info(f"Loading HF model from {self.model_name_or_path}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_name,
            trust_remote_code=self.config.get("trust_remote_code", True)
        )

        # Set padding token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Decoder-only models must pad on the left in a batch, or the shorter
        # prompts generate after pad tokens.
        self.tokenizer.padding_side = "left"

        self.model = self._load_model(self.model_name_or_path)

        # Enable gradient checkpointing if requested
        if self.config.get("gradient_checkpointing", False):
            self.model.gradient_checkpointing_enable()

        self.model.eval()
        self.initialized = True
        logger.info("HF backend initialized successfully")

    def _stop_token_ids(self) -> List[int]:
        """Every id the model may end a reply with.

        Passing only ``tokenizer.eos_token_id`` replaces the model's own stop list, so
        a model that ends with another id (Qwen uses <|im_end|> and <|endoftext|>)
        keeps generating past the answer.
        """
        ids = [self.tokenizer.eos_token_id]
        extra = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        ids += list(extra) if isinstance(extra, (list, tuple)) else [extra]
        return list(dict.fromkeys(i for i in ids if i is not None))

    def generate(
        self,
        prompts: List[str],
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = -1,
        num_return_sequences: int = 1,
        **kwargs
    ) -> List[List[str]]:
        """
        Generate completions using HF transformers.

        Args:
            prompts: List of prompt strings
            max_new_tokens: Maximum tokens to generate per prompt
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            num_return_sequences: Sequences to generate per prompt
            **kwargs: Additional generation parameters

        Returns:
            List of lists of generated text
        """
        if not self.initialized:
            raise RuntimeError("Backend not initialized. Call initialize() first.")

        if not prompts:
            return []

        # Tokenize prompts
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.get("max_prompt_length", 512)
        )

        # Move to device
        if self.device != "auto":
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Generate with specified parameters
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature > 0 else 1.0,
                top_p=top_p,
                top_k=top_k if top_k > 0 else -1,
                num_return_sequences=num_return_sequences,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self._stop_token_ids(),
                **kwargs
            )

        # Decode only the new tokens. With left padding every prompt in the batch
        # ends at the same column, so the completion starts at input_ids.shape[1].
        prompt_width = inputs["input_ids"].shape[1]
        results = self.tokenizer.batch_decode(
            outputs[:, prompt_width:],
            skip_special_tokens=True
        )

        # Reshape results into [num_prompts, num_return_sequences]
        final_results = []
        for i in range(len(prompts)):
            start_idx = i * num_return_sequences
            end_idx = start_idx + num_return_sequences
            final_results.append(results[start_idx:end_idx])

        return final_results

    def cleanup(self) -> None:
        """Release HF model resources."""
        logger.info("Cleaning up HF rollout backend")
        if self.model is not None:
            del self.model
        if self.tokenizer is not None:
            del self.tokenizer

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.initialized = False
        logger.info("HF backend cleanup completed")
