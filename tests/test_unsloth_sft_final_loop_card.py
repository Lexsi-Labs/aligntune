"""The Unsloth SFT final output folder gets ``aligntune_loop.json`` (GPU run g1_unsloth: only checkpoint-N/ had it).

Unsloth itself is not installed on CPU, so the three ``setup_*`` steps are replaced by a real HF Trainer on a
tiny Dory; ``UnslothSFTTrainer.train()`` (the code under test) runs unchanged, save included.
"""
from types import SimpleNamespace

import pytest

pytest.importorskip("trl")
pytest.importorskip("peft")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if getattr(transformers, "DoryForCausalLM", None) is None:
    pytest.skip("transformers lacks Dory", allow_module_level=True)

from peft import LoraConfig, get_peft_model  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import DoryConfig, DoryForCausalLM, PreTrainedTokenizerFast, Trainer, TrainingArguments  # noqa: E402

from aligntune.backends.unsloth.sft.sft import UnslothSFTTrainer  # noqa: E402
from aligntune.core.peft.loop_settings import read_loop_card  # noqa: E402
from aligntune.core.sft.trainer_base import TaskType  # noqa: E402


def test_final_folder_has_loop_card_with_depth(tmp_path):
    vocab = {t: i for i, t in enumerate(["<PAD>", "<BOS>", "<EOS>", "<UNK>"] + [chr(c) for c in range(32, 127)])}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<UNK>"))
    tk.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<BOS>", eos_token="<EOS>", pad_token="<PAD>",
                                  unk_token="<UNK>")
    model = DoryForCausalLM(DoryConfig(
        vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=6,
        n_input_layers=2, n_recurrent_layers=2, n_output_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, sliding_window=64, max_position_embeddings=128,
        pad_token_id=0, eos_token_id=2,
        layer_types=["sliding_attention", "mlp", "full_attention", "mlp", "full_attention", "mlp"],
        n_recurrent_loops=4, recurrent_kv_cache_mode="per_loop",
    ))
    model = get_peft_model(model, LoraConfig(r=4, target_modules=["q_proj", "v_proj"]))
    rows = [{"input_ids": [1] + [4 + (i + j) % 20 for j in range(8)]} for i in range(8)]
    for r in rows:
        r["labels"] = list(r["input_ids"])
    out = tmp_path / "out"
    hf = Trainer(
        model=model, train_dataset=rows, processing_class=tok,
        args=TrainingArguments(output_dir=str(out), max_steps=2, per_device_train_batch_size=4, report_to="none",
                               save_strategy="no", use_cpu=True, remove_unused_columns=False),
    )

    t = UnslothSFTTrainer.__new__(UnslothSFTTrainer)
    t.config = SimpleNamespace(model=SimpleNamespace(max_seq_length=32), logging=SimpleNamespace(output_dir=str(out)))
    t.task_type = TaskType.SFT
    t.model, t.tokenizer, t.trainer = model, tok, hf
    t.train_dataset = rows
    t.setup_model = t.setup_data = t.setup_trainer = lambda *a, **k: None
    t.write_provenance = lambda *a, **k: None
    t.training_history = []
    t._auto_export = lambda: None
    t.train()

    card = read_loop_card(out)
    assert card is not None, "final output folder has no aligntune_loop.json"
    assert card["num_passes"] == 4
    assert card["sampling"] is None  # the Unsloth backend refuses depth sampling, so none was used
