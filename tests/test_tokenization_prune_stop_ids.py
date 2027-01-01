"""A pruned model still stops: its configs follow the special tokens to their new ids.

Pruning renumbers the vocabulary (for example ``<|im_end|>`` moved from 151645 to 136278), but config.json and
generation_config.json kept the old ids, outside the new vocabulary, so the saved model never stopped.
Tiny random Llama on CPU (``tiny_local_llama``), nothing downloaded.

Author: Pratinav Seth (Lexsi Labs, AI Safety).
"""
import json

from tiny_local_llama import tiny_base
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from aligntune.core.tokenization.config import (
    TokenizationDatasetConfig,
    TokenizationLoggingConfig,
    TokenizationModelConfig,
    UnifiedTokenizationConfig,
    VocabExtensionConfig,
)
from aligntune.core.tokenization.trainer import TokenizationTrainer, _remap_token_ids
from aligntune.core.tokenization.vocab.pruning_wrapper import VocabularyPruner


def _trainer(base, out):
    cfg = UnifiedTokenizationConfig(
        model=TokenizationModelConfig(
            base_model=str(base), new_tokens_count=3, precision="fp32", device_map=None, save_extended_model=True),
        vocab_extension=VocabExtensionConfig(target_languages=["hi"]),
        dataset=TokenizationDatasetConfig(),
        logging=TokenizationLoggingConfig(output_dir=str(out)),
    )
    return TokenizationTrainer(cfg)


def test_saved_configs_use_the_new_ids_of_the_special_tokens(tmp_path):
    base = tiny_base(tmp_path)
    # As in chat models: an end-of-turn token that sits after the vocabulary, so pruning moves it.
    tokenizer = AutoTokenizer.from_pretrained(base)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|im_end|>"]})
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    model = AutoModelForCausalLM.from_pretrained(base)
    model.resize_token_embeddings(len(tokenizer))
    model.config.eos_token_id = model.config.pad_token_id = end
    model.generation_config = GenerationConfig(eos_token_id=[end, 2], bos_token_id=1, pad_token_id=end)
    model.save_pretrained(base)
    tokenizer.save_pretrained(base)

    trainer = _trainer(base, tmp_path / "out")
    trainer.base_tokenizer = AutoTokenizer.from_pretrained(base)
    pruner = VocabularyPruner(method="last_n")
    pruner.train(trainer.base_tokenizer, None)
    pruner.prune(trainer.base_tokenizer, 5)
    trainer._save_extended_model()

    saved_dir = tmp_path / "out" / "model"
    saved = AutoTokenizer.from_pretrained(saved_dir)
    new_end = saved.convert_tokens_to_ids("<|im_end|>")
    assert new_end == end - 5
    config = json.loads((saved_dir / "config.json").read_text())
    generation = json.loads((saved_dir / "generation_config.json").read_text())
    assert config["eos_token_id"] == config["pad_token_id"] == generation["pad_token_id"] == new_end
    assert saved.convert_ids_to_tokens(generation["eos_token_id"]) == ["<|im_end|>", "</s>"]
    assert saved.convert_ids_to_tokens(generation["bos_token_id"]) == "<s>"


class _Tok:
    def __init__(self, vocab):
        self._vocab = vocab

    def get_vocab(self):
        return dict(self._vocab)


def test_ids_follow_their_tokens_and_a_removed_token_drops_out():
    class Cfg:
        def __init__(self):
            self.eos_token_id = 7
            self.pad_token_id = 3
            self.stop_token_id = [7, 9]
            self.vocab_size = 10  # not a token id: left alone

    old = _Tok({"a": 3, "b": 7, "c": 9})
    new = _Tok({"a": 3, "b": 4})  # `c` was pruned
    cfg = Cfg()
    _remap_token_ids((cfg, None), old, new)
    assert (cfg.eos_token_id, cfg.pad_token_id, cfg.stop_token_id, cfg.vocab_size) == (4, 3, [4], 10)
