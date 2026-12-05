"""
Model export pipeline for AlignTune.

Supports exporting fine-tuned models to multiple formats:
- GGUF: Quantized models for llama.cpp/Ollama
- Ollama: Container models for Ollama runtime
- HuggingFace Hub: Direct upload to HF Hub
- Adapter-only: Export just LoRA adapters
- Embedding serving: vLLM, GGUF and Ollama exports of embedding models,
  checked against the source vectors (``export_serving``)
"""

from .base import BaseExporter
from .gguf import GGUFExporter
from .ollama import OllamaExporter
from .hf_hub import HFHubExporter
from .merge_adapter import MergeAdapterExporter
from .embedding import (
    SERVING_TARGETS,
    UnsupportedServingTarget,
    check_serving_compatibility,
    detect_model_type,
    export_serving,
)

__all__ = [
    "BaseExporter",
    "GGUFExporter",
    "OllamaExporter",
    "HFHubExporter",
    "MergeAdapterExporter",
    "SERVING_TARGETS",
    "UnsupportedServingTarget",
    "check_serving_compatibility",
    "detect_model_type",
    "export_serving",
]
