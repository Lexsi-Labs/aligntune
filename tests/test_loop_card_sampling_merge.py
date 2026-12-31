"""Loop cards after a real TRL SFT run on a tiny Dory with LoRA and depth sampling.

The run trains at depth 4 on a base saved at depth 2, sampling {3, 4} per step:
- every checkpoint-N card and ``save_model()``'s card keep the sampling spec,
  and record the trained depth (4), not a sampled one;
- ``merge_adapters()`` on the in-memory PeftModel writes ``aligntune_loop.json``;
- ``PEFTMerger(keep_base_config=True)`` keeps the trained depth in config.json.
"""
import json

import pytest
import yaml

pytest.importorskip("trl")
pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
if getattr(transformers, "DoryForCausalLM", None) is None:
    pytest.skip("transformers lacks Dory", allow_module_level=True)

from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import DoryConfig, DoryForCausalLM, PreTrainedTokenizerFast  # noqa: E402

from aligntune.core.peft.loop_settings import LOOP_CARD_NAME, read_loop_card  # noqa: E402

SAMPLING = {"values": [3, 4], "probs": [0.5, 0.5]}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Train 3 steps, saving every step; returns (trainer, tmp dir)."""
    from aligntune.core.backend_factory import create_sft_trainer

    tmp = tmp_path_factory.mktemp("loopcard")
    vocab = {t: i for i, t in enumerate(["<PAD>", "<BOS>", "<EOS>", "<UNK>"] + [chr(c) for c in range(32, 127)])}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<UNK>"))
    tk.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<BOS>", eos_token="<EOS>", pad_token="<PAD>",
                            unk_token="<UNK>").save_pretrained(tmp / "base")
    DoryForCausalLM(DoryConfig(
        vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=6,
        n_input_layers=2, n_recurrent_layers=2, n_output_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, sliding_window=64, max_position_embeddings=128,
        pad_token_id=0, eos_token_id=2,
        layer_types=["sliding_attention", "mlp", "full_attention", "mlp", "full_attention", "mlp"],
        n_recurrent_loops=2, recurrent_kv_cache_mode="per_loop",
    )).save_pretrained(tmp / "base")
    data = tmp / "train.jsonl"
    data.write_text("".join(json.dumps({"text": "row %d " % i + "ab" * (i % 9)}) + "\n" for i in range(16)))
    cfg = {
        "model": {"name_or_path": str(tmp / "base"), "max_seq_length": 32, "precision": "fp32",
                  "device_map": "cpu", "use_peft": True, "lora_r": 4, "lora_target_modules": ["q_proj", "v_proj"],
                  "loop": {"num_passes": 4, "sampling": SAMPLING}},
        "dataset": {"name": str(data), "task_type": "pretraining"},
        "train": {"per_device_batch_size": 4, "learning_rate": 1e-3},
    }
    path = tmp / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    trainer = create_sft_trainer(config=str(path), backend="trl", max_steps=3, output_dir=str(tmp / "out"),
                                 save_strategy="steps", save_steps=1, report_to="none", seed=0)
    trainer.train()
    return trainer, tmp


def test_checkpoint_cards_keep_trained_depth_and_sampling(run):
    """checkpoint-N cards had sampling=null."""
    _, tmp = run
    checkpoints = sorted((tmp / "out").glob("checkpoint-*"))
    assert checkpoints, "no checkpoint was saved"
    for checkpoint in checkpoints:
        card = read_loop_card(checkpoint)
        assert card is not None, f"{checkpoint} has no {LOOP_CARD_NAME}"
        assert card["num_passes"] == 4, f"{checkpoint}: card has a sampled depth {card['num_passes']}"
        assert card["sampling"] is not None and card["sampling"]["values"] == SAMPLING["values"], checkpoint


def test_save_model_after_train_keeps_sampling(run):
    """train(); save_model() overwrote the card with sampling=null."""
    trainer, tmp = run
    saved = trainer.save_model(str(tmp / "saved"))
    card = read_loop_card(saved)
    assert card["num_passes"] == 4
    assert card["sampling"] is not None and card["sampling"]["values"] == SAMPLING["values"]


def test_merge_in_memory_peft_model_writes_card(run):
    """merging the in-memory PeftModel wrote no aligntune_loop.json."""
    trainer, tmp = run
    merged = trainer.merge_adapters(output_path=str(tmp / "merged"))
    card = read_loop_card(merged)
    assert card is not None and card["num_passes"] == 4
    assert json.loads((tmp / "merged" / "config.json").read_text())["n_recurrent_loops"] == 4


def test_keep_base_config_keeps_trained_depth(run):
    """keep_base_config=True wrote the base's depth (2) back."""
    from aligntune.core.merge.peft_merger import PEFTMerger

    _, tmp = run
    # The adapter the run saved in output_dir (merge_adapters above merges the in-memory model in place).
    out = PEFTMerger().merge_lora(base_model=str(tmp / "base"), adapter_path=str(tmp / "out"),
                                  output_path=str(tmp / "merged_base_cfg"), keep_base_config=True)
    config = json.loads((tmp / "merged_base_cfg" / "config.json").read_text())
    assert config["n_recurrent_loops"] == 4
    assert read_loop_card(out)["num_passes"] == 4
