"""CPU test: the Dory2 LoRA recipe (src/aligntune/recipes/configs/sft/dory2_lora.yaml).

The recipe names the real checkpoint and GSM8K. Here its settings are kept and only the model, the data, the precision and
the step count are swapped for a tiny random Dory2 and local rows, so the recipe is run through the TRL SFT trainer
without a download.
"""
import json
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("peft")
pytest.importorskip("tokenizers")

from dory2_tiny import tiny_dory2
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from aligntune.core.peft.loop_settings import read_loop_card

RECIPE = Path(__file__).resolve().parents[1] / "src" / "aligntune" / "recipes" / "configs" / "sft" / "dory2_lora.yaml"


def test_recipe_settings():
    recipe = yaml.safe_load(RECIPE.read_text())
    config = recipe["config"]
    assert recipe["recipe"]["model"] == config["model"]["name_or_path"] == "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
    assert config["backend"] == "trl"  # Unsloth refuses Dory2
    loop = config["model"]["loop"]
    assert loop["kv_cache_mode"] == "per_loop" and loop["num_passes"] == 3
    assert loop["sampling"]["values"] == [1, 2, 3, 4] and sum(loop["sampling"]["probs"]) == pytest.approx(1.0)
    assert "lora_target_modules" not in config["model"]  # the Dory2 defaults apply


def test_recipe_trains_on_a_tiny_dory2(tmp_path):
    from aligntune.core.backend_factory import create_sft_trainer

    vocab = {t: i for i, t in enumerate(["<PAD>", "<BOS>", "<EOS>", "<UNK>"] + [chr(c) for c in range(32, 127)])}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<UNK>"))
    tk.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    base = tmp_path / "base"
    PreTrainedTokenizerFast(
        tokenizer_object=tk, bos_token="<BOS>", eos_token="<EOS>", pad_token="<PAD>", unk_token="<UNK>"
    ).save_pretrained(base)
    tiny_dory2(vocab_size=len(vocab), n_recurrent_loops=4).save_pretrained(base)
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps({"question": f"What is {i}+{i}?", "answer": f"{i}+{i}={2 * i}\n#### {2 * i}"}) + "\n"
                            for i in range(12)))

    recipe = yaml.safe_load(RECIPE.read_text())
    config = recipe["config"]
    config["model"].update(name_or_path=str(base), precision="fp32", device_map="cpu", max_seq_length=64)
    # Same columns as GSM8K, and the recipe's own column mapping.
    config["datasets"][0].update(name=str(rows), split="train", max_samples=None)
    config["datasets"][0].pop("config_name", None)
    config["train"].update(max_steps=2, per_device_batch_size=2, gradient_accumulation_steps=1, warmup_steps=0, save_steps=500)
    config["logging"]["output_dir"] = str(tmp_path / "out")
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe))

    trainer = create_sft_trainer(config=str(path), backend="trl", report_to="none", seed=0,
                                 sample_check={"on_fail": "warn"})
    trainer.train()
    first = trainer.trainer.train_dataset[0]["messages"]  # the question is the user turn, the solution the reply
    assert first[0]["content"].startswith("What is") and first[1]["content"].startswith("0+0=0")
    adapter = trainer.save_model(str(tmp_path / "adapter"))
    card = read_loop_card(adapter)
    assert card["model_type"] == "dory2" and card["num_passes"] == 3 and card["kv_cache_mode"] == "per_loop"
    assert card["sampling"]["values"] == [1, 2, 3, 4]
    adapted = {n for n, p in trainer.model.named_parameters() if ".lora_" in n}
    assert adapted and all(".mixer." in n for n in adapted)
