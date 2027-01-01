"""ES must not report success while learning nothing.

With equal fitness the update is zero. A run in which no member ever scored differently used to
finish as a success with unchanged weights; it now fails. A run that has learned keeps going.

Real runs on CPU with a tiny random Llama and a local dataset, so nothing is downloaded.
Author: Pratinav Seth (Lexsi Labs, AI Safety).
"""
import itertools
import json
import os
import tempfile

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast


def _tiny_base(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    text = ["the bank account balance is low", "open a new account at the bank"] * 50
    tok.train_from_iterator(text, trainers.BpeTrainer(vocab_size=120, special_tokens=["<unk>", "<s>", "</s>"]))
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", bos_token="<s>", eos_token="</s>")
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(hf_tok), hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False,
    ))
    base = tmp_path / "base"
    model.save_pretrained(base)
    hf_tok.save_pretrained(base)
    return base


def _keep_off_dev_shm(tmp_path, monkeypatch):
    """Adapter caches go under tmp_path, never into the host's shared /dev/shm."""
    real_statvfs = os.statvfs

    def statvfs(path):
        if str(path).startswith("/dev/shm"):
            raise OSError("no /dev/shm in tests")
        return real_statvfs(path)

    monkeypatch.setattr(os, "statvfs", statvfs)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


def _es(tmp_path, monkeypatch, reward, **kwargs):
    from aligntune.core.backend_factory import create_es_trainer

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.chdir(tmp_path)
    _keep_off_dev_shm(tmp_path, monkeypatch)
    data = tmp_path / "data.jsonl"
    data.write_text("".join(json.dumps({"prompt": "open a new account", "answer": "bank"}) + "\n" for _ in range(4)))
    return create_es_trainer(
        model_name=str(_tiny_base(tmp_path)), dataset_name=str(data), output_dir=str(tmp_path / "es"),
        population_size=2, batch_size=1, max_new_tokens=2, max_seq_length=32, rollout_backend="hf",
        rewards=[{"type": "custom", "params": {"function": reward}}], dtype="fp32", device_map=None, **kwargs,
    )


def _scores(*values):
    """A reward that returns the given scores in call order, then repeats the last one.
    Two members and one prompt per iteration: two calls per iteration."""
    left = itertools.chain(values, itertools.repeat(values[-1]))
    return lambda *args, **kwargs: next(left)


def test_equal_scores_stop_the_run(tmp_path, monkeypatch):
    trainer = _es(tmp_path, monkeypatch, _scores(0.0), num_iterations=20, max_flat_iterations=3)
    with pytest.raises(RuntimeError, match="learning nothing"):
        trainer.train()
    assert len(trainer.fitness_history) == 3


def test_run_shorter_than_the_limit_fails_too(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="learning nothing"):
        _es(tmp_path, monkeypatch, _scores(0.0), num_iterations=1).train()


@pytest.mark.parametrize("later_score", [0.0, 0.5, 1.0])  # collapsed, a harder batch, converged
def test_a_run_that_has_learned_warns_and_finishes(tmp_path, monkeypatch, caplog, later_score):
    # Members differ once, then a later batch scores them all alike.
    trainer = _es(tmp_path, monkeypatch, _scores(0.0, 1.0, later_score), num_iterations=8, max_flat_iterations=3)
    trainer.train()

    assert len(trainer.fitness_history) == 8
    assert caplog.text.count("weights are not moving") == 1  # once per streak, not every iteration


def test_check_can_be_turned_off(tmp_path, monkeypatch):
    trainer = _es(tmp_path, monkeypatch, _scores(0.0), num_iterations=4, max_flat_iterations=0)
    trainer.train()
    assert len(trainer.fitness_history) == 4
