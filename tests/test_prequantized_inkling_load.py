"""A pre-quantized Unsloth Inkling checkpoint is refused up front (GPU run g1_unsloth: merge/export through
plain transformers hit a shape mismatch on the nf4-packed 3-D experts, then ran out of memory)."""
import json

import pytest

pytest.importorskip("peft")
from test_model_classes import tiny_llama_path, tiny_multimodal_inkling_path  # noqa: E402,F401

from aligntune.core.model_classes import load_causal_lm  # noqa: E402

BNB = {"quant_method": "bitsandbytes", "load_in_4bit": True, "bnb_4bit_quant_type": "nf4"}


def _quantize_config(folder):
    path = folder / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["quantization_config"] = BNB
    path.write_text(json.dumps(config), encoding="utf-8")


def test_load_causal_lm_refuses_prequantized_inkling(tiny_multimodal_inkling_path):  # noqa: F811
    _quantize_config(tiny_multimodal_inkling_path)
    with pytest.raises(ValueError, match="bf16 base"):
        load_causal_lm(str(tiny_multimodal_inkling_path))


def test_merge_of_an_adapter_on_a_prequantized_inkling_base_fails_early(tiny_multimodal_inkling_path, tmp_path):  # noqa: F811
    from aligntune.core.merge.peft_merger import PEFTMerger

    _quantize_config(tiny_multimodal_inkling_path)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps(
        {"base_model_name_or_path": str(tiny_multimodal_inkling_path), "peft_type": "LORA"}))
    with pytest.raises(ValueError, match="pre-quantized"):
        PEFTMerger().merge_lora(str(tiny_multimodal_inkling_path), str(tmp_path / "merged"), adapter_path=str(adapter))


def test_a_quantized_standard_model_is_not_refused(tiny_llama_path):  # noqa: F811
    """Only Inkling's packed experts are the problem; the check must not touch other architectures."""
    from aligntune.core.model_classes import _refuse_unsloth_prequantized
    from transformers import AutoConfig

    _quantize_config(tiny_llama_path)
    _refuse_unsloth_prequantized(AutoConfig.from_pretrained(str(tiny_llama_path)), "llama")
