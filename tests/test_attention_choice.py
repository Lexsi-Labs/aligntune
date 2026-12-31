"""An attention request that cannot work is settled before the model loads.

CPU only; tiny random-weight Llama and a word-level tokenizer saved in a temp folder, no downloads.
"""
import pytest

from aligntune.core.attn_choice import DEFAULT_SLIDING_WINDOW, settle_attention


def test_flash_without_the_package_falls_back_to_sdpa():
    attn, window, note = settle_attention("flash_attention_2", flash_available=False)
    assert (attn, window) == ("sdpa", None) and "flash-attn" in note


def test_swa_without_a_window_gets_the_default_and_a_note():
    attn, window, note = settle_attention("swa", True, sliding_window_known=False)
    assert (attn, window) == ("swa", DEFAULT_SLIDING_WINDOW) and "sliding window" in note


def test_swa_with_a_window_is_untouched():
    assert settle_attention("swa", True, sliding_window_known=True) == ("swa", None, None)


def test_flash_with_the_package_and_other_choices_are_untouched():
    assert settle_attention("flash_attention_2", True) == ("flash_attention_2", None, None)
    for attn in ("sdpa", "eager", "s2", "auto", None):
        assert settle_attention(attn, False) == (attn, None, None)


@pytest.mark.parametrize("flash_attn,kernels,expected", [
    (False, False, False), (True, False, True), (False, True, True), (True, True, True),
])
def test_flash_is_available_with_flash_attn_or_the_kernels_fallback(monkeypatch, flash_attn, kernels, expected):
    import transformers.utils
    from aligntune.core.attn_choice import flash_attention_available

    monkeypatch.setattr(transformers.utils, "is_flash_attn_2_available", lambda: flash_attn)
    monkeypatch.setattr(transformers.utils, "is_kernels_available", lambda: kernels)
    assert flash_attention_available() is expected


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch = pytest.importorskip("torch")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    path = tmp_path_factory.mktemp("attn") / "tiny"
    vocab = {t: i for i, t in enumerate(["<PAD>", "<BOS>", "<EOS>", "<UNK>"] + [chr(c) for c in range(32, 127)])}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<UNK>"))
    tk.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<BOS>", eos_token="<EOS>", pad_token="<PAD>",
                            unk_token="<UNK>").save_pretrained(path)
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
        max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )).save_pretrained(path)
    return str(path)


def test_flash_attention_2_without_flash_attn_loads_with_sdpa(tiny, monkeypatch):
    import transformers.utils
    from aligntune.core.model_loader import build_model
    from aligntune.core.registry import TaskType
    from aligntune.core.sft.config import DatasetConfig, ModelConfig, SFTConfig, TrainingConfig

    monkeypatch.setattr(transformers.utils, "is_flash_attn_2_available", lambda: False)
    monkeypatch.setattr(transformers.utils, "is_kernels_available", lambda: False)
    config = SFTConfig(
        model=ModelConfig(name_or_path=tiny, attn_implementation="flash_attention_2", device_map="cpu",
                          max_seq_length=64),
        dataset=DatasetConfig(name="rows.jsonl"),
        train=TrainingConfig(per_device_batch_size=1, epochs=1),
    )
    model, _ = build_model(config, TaskType.SFT)
    assert model.config._attn_implementation == "sdpa"


def test_swa_without_a_window_gets_one_on_the_loaded_model(tiny):
    from aligntune.core.model_loader import build_model
    from aligntune.core.registry import TaskType
    from aligntune.core.sft.config import DatasetConfig, ModelConfig, SFTConfig, TrainingConfig

    config = SFTConfig(
        model=ModelConfig(name_or_path=tiny, attn_implementation="swa", device_map="cpu", max_seq_length=64),
        dataset=DatasetConfig(name="rows.jsonl"),
        train=TrainingConfig(per_device_batch_size=1, epochs=1),
    )
    model, _ = build_model(config, TaskType.SFT)
    assert model.config.sliding_window == DEFAULT_SLIDING_WINDOW
