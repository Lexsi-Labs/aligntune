"""With 4-bit loading, the bitsandbytes compute dtype follows the resolved weight dtype unless it is set.

Covers the quantization config that build_model hands to from_pretrained (fp16, bf16, "auto" on a GPU
without bfloat16, and the spellings of a user-set value); it does not train a model.

Tiny random-weight Llama saved in a temp folder; from_pretrained is replaced by a recorder.
"""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


class _Stop(Exception):
    pass


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, PreTrainedTokenizerFast

    path = tmp_path_factory.mktemp("qdtype") / "tiny"
    vocab = {t: i for i, t in enumerate(["<PAD>", "<BOS>", "<EOS>", "<UNK>"] + [chr(c) for c in range(32, 127)])}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<UNK>"))
    tk.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<BOS>", eos_token="<EOS>", pad_token="<PAD>",
                            unk_token="<UNK>").save_pretrained(path)
    LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                num_attention_heads=2, max_position_embeddings=64).save_pretrained(path)
    return str(path)


def _compute_dtype(tiny, monkeypatch, precision, **quantization):
    from aligntune.core.model_loader import build_model
    from aligntune.core.registry import TaskType
    from aligntune.core.sft.config import DatasetConfig, ModelConfig, SFTConfig, TrainingConfig

    seen = {}

    def record(cls, name, **kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", classmethod(record))
    config = SFTConfig(
        model=ModelConfig(name_or_path=tiny, precision=precision, device_map="cpu", max_seq_length=64,
                          quantization={"load_in_4bit": True, **quantization}),
        dataset=DatasetConfig(name="rows.jsonl"),
        train=TrainingConfig(per_device_batch_size=1, epochs=1),
    )
    with pytest.raises(_Stop):
        build_model(config, TaskType.SFT)
    return seen["quantization_config"].bnb_4bit_compute_dtype


@pytest.mark.parametrize("precision,expected", [
    ("fp16", torch.float16),
    ("bf16", torch.bfloat16),
    ("auto", torch.bfloat16),
])
def test_unset_compute_dtype_follows_the_precision(tiny, monkeypatch, precision, expected):
    assert _compute_dtype(tiny, monkeypatch, precision) == expected


def test_a_set_compute_dtype_wins(tiny, monkeypatch):
    assert _compute_dtype(tiny, monkeypatch, "fp16", bnb_4bit_compute_dtype="bfloat16") == torch.bfloat16


@pytest.mark.parametrize("value", ["bfloat16", "bf16", "BF16", "torch.bfloat16", torch.bfloat16])
def test_set_bfloat16_spellings_are_kept(tiny, monkeypatch, value):
    assert _compute_dtype(tiny, monkeypatch, "fp16", bnb_4bit_compute_dtype=value) == torch.bfloat16


@pytest.mark.parametrize("value", ["float16", "fp16", torch.float16])
def test_set_float16_spellings_are_kept(tiny, monkeypatch, value):
    assert _compute_dtype(tiny, monkeypatch, "bf16", bnb_4bit_compute_dtype=value) == torch.float16


def test_auto_on_a_gpu_without_bfloat16_computes_in_float16(tiny, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: False)
    assert _compute_dtype(tiny, monkeypatch, "auto") == torch.float16


def test_auto_on_a_bfloat16_gpu_computes_in_bfloat16(tiny, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    assert _compute_dtype(tiny, monkeypatch, "auto") == torch.bfloat16
