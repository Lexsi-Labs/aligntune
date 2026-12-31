"""CPU test: a Dory2 SFT run through the TRL trainer, then merge and reload (tiny random weights, no downloads).

Trains 3 steps with sampled loop depths on a model saved to a folder and loaded back through the Auto registration, with
LoRA on the default targets. Checks the checkpoint cards, that only mixer linears carry adapters, that the merged model
records the trained depth, and that the merged model and the adapter on the base give the same greedy tokens.
"""
import json

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("trl")
pytest.importorskip("peft")
pytest.importorskip("tokenizers")

from dory2_tiny import tiny_dory2
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from aligntune.core.peft.loop_settings import LOOP_CARD_NAME, read_loop_card

SAMPLING = {"values": [1, 2, 3, 4], "probs": [0.25, 0.25, 0.25, 0.25]}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from aligntune.core.backend_factory import create_sft_trainer

    tmp = tmp_path_factory.mktemp("dory2run")
    vocab = {t: i for i, t in enumerate(["<PAD>", "<BOS>", "<EOS>", "<UNK>"] + [chr(c) for c in range(32, 60)])}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<UNK>"))
    tk.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    PreTrainedTokenizerFast(
        tokenizer_object=tk, bos_token="<BOS>", eos_token="<EOS>", pad_token="<PAD>", unk_token="<UNK>"
    ).save_pretrained(tmp / "base")
    tiny_dory2(vocab_size=len(vocab), n_recurrent_loops=2).save_pretrained(tmp / "base")
    data = tmp / "train.jsonl"
    data.write_text("".join(json.dumps({"text": "row %d " % i + "ab" * (i % 9)}) + "\n" for i in range(16)))
    cfg = {
        "model": {"name_or_path": str(tmp / "base"), "max_seq_length": 32, "precision": "fp32", "device_map": "cpu",
                  "use_peft": True, "lora_r": 4, "loop": {"num_passes": 4, "sampling": SAMPLING}},
        "dataset": {"name": str(data), "task_type": "pretraining"},
        "train": {"per_device_batch_size": 4, "learning_rate": 3e-2},
    }
    path = tmp / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    trainer = create_sft_trainer(config=str(path), backend="trl", max_steps=3, output_dir=str(tmp / "out"),
                                 save_strategy="steps", save_steps=1, report_to="none", seed=0)
    trainer.train()
    return trainer, tmp


def test_training_ran_with_adapters_on_the_mixers_only(run):
    trainer, _ = run
    names = {n for n, _ in trainer.model.named_parameters() if ".lora_" in n}
    assert names
    assert all(".mixer." in n for n in names)
    assert not any(part in n for n in names for part in ("loop_conditioning", "loop_seam", "loop_conditioner", "state_update"))
    assert trainer.model.get_base_model().config.model_type == "dory2"


def test_checkpoint_cards_keep_the_trained_depth_and_the_sampling_spec(run):
    _, tmp = run
    checkpoints = sorted((tmp / "out").glob("checkpoint-*"))
    assert checkpoints
    for checkpoint in checkpoints:
        card = read_loop_card(checkpoint)
        assert card is not None, f"{checkpoint} has no {LOOP_CARD_NAME}"
        assert card["num_passes"] == 4 and card["kv_cache_mode"] == "per_loop"
        assert card["sampling"]["values"] == SAMPLING["values"]


def test_merge_records_the_depth_and_matches_the_adapter_on_the_base(run):
    from aligntune.core.merge.peft_merger import PEFTMerger
    from transformers import AutoModelForCausalLM

    _, tmp = run
    merged_dir = PEFTMerger().merge_lora(base_model=str(tmp / "base"), adapter_path=str(tmp / "out"),
                                         output_path=str(tmp / "merged"))
    assert json.loads((tmp / "merged" / "config.json").read_text())["n_recurrent_loops"] == 4
    assert read_loop_card(merged_dir)["num_passes"] == 4
    merged = AutoModelForCausalLM.from_pretrained(merged_dir, dtype=torch.float32).eval()
    assert merged.config.n_recurrent_loops == 4

    from peft import PeftModel

    base = AutoModelForCausalLM.from_pretrained(tmp / "base", dtype=torch.float32).eval()
    base.config.n_recurrent_loops = 4
    adapter = PeftModel.from_pretrained(base, str(tmp / "out")).eval()
    ids = torch.randint(4, 32, (2, 6))
    mask = torch.ones_like(ids)
    greedy = dict(attention_mask=mask, max_new_tokens=8, do_sample=False)
    assert torch.equal(merged.generate(ids, **greedy), adapter.generate(input_ids=ids, **greedy))


def test_run_eval_scores_a_dory2_model_at_each_loop_depth(tmp_path):
    """``EvalConfig(loop_depths=...)`` goes through the eval runner on a saved dory2 folder."""
    from aligntune.eval.runner import EvalConfig, run_eval

    vocab = {t: i for i, t in enumerate(["<PAD>", "<BOS>", "<EOS>", "<UNK>"] + [chr(c) for c in range(32, 127)])}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<UNK>"))
    tk.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    model_dir = tmp_path / "dory2"
    PreTrainedTokenizerFast(
        tokenizer_object=tk, bos_token="<BOS>", eos_token="<EOS>", pad_token="<PAD>", unk_token="<UNK>"
    ).save_pretrained(model_dir)
    tiny_dory2(vocab_size=len(vocab), n_recurrent_loops=4).save_pretrained(model_dir)
    data = tmp_path / "data.json"
    data.write_text(json.dumps([{"prompt": "What is 2+2?", "answer": "4"}, {"prompt": "What is 3+3?", "answer": "6"}]))

    results = run_eval(EvalConfig(
        model_path=str(model_dir), output_dir=str(tmp_path / "out"), dataset_name=str(data), split="train",
        task_type="math", data_task_type="grpo", batch_size=1, max_samples=2, precision="fp32", device="cpu",
        val_split_ratio=None, trust_remote_code=False, apply_chat_template=False, enable_thinking=False,
        max_new_tokens=8, num_print_samples=0, loop_depths=[1, 2, 3, 4],
    ))
    rows = results["loop_depth_rows"]
    assert [row["depth"] for row in rows] == [1, 2, 3, 4]
    assert all(isinstance(row["accuracy"], float) and row["seconds"] >= 0.0 for row in rows)
