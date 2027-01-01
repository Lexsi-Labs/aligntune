"""Naive extension from a corpus adds text the tokenizer can match, not byte-level spellings.

The tokenizer it trains spells its tokens in byte-level characters ("à¤¹" for ह), and ``add_tokens`` matches literal
text, so no input ever used the added tokens (12617 dead tokens on a Hindi corpus).

A tiny byte-level tokenizer is built in the test, nothing is downloaded.
Author: Pratinav Seth (Lexsi Labs, AI Safety).
"""
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from aligntune.core.tokenization.vocab.naive_extension import extend_tokenizer_naive

CORPUS = ["भारत की राजधानी नई दिल्ली है", "बैंक खाता खोलने के लिए पहचान पत्र", "le café est très chaud"] * 20


def _byte_tokenizer():
    """Tiny, but with the full byte alphabet as real tokenizers have, so any text is covered."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        ["the bank account balance is low", "open a new account at the bank"] * 50,
        trainers.BpeTrainer(vocab_size=300, special_tokens=["<|endoftext|>"],
                            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()),
    )
    return PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>")


def test_added_tokens_are_used():
    tokenizer = _byte_tokenizer()
    before = [len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in CORPUS[:3]]
    result = extend_tokenizer_naive(tokenizer, corpus=CORPUS, new_tokenizer_vocab_size=600, show_progress=False)

    assert result["num_added_tokens"] > 0
    after = [tokenizer(t, add_special_tokens=False)["input_ids"] for t in CORPUS[:3]]
    assert len(after[0]) < before[0] and len(after[1]) < before[1]  # the Hindi sentences got shorter
    assert [tokenizer.decode(ids) for ids in after] == CORPUS[:3]  # and still decode to the same text


def test_no_added_token_is_a_byte_level_spelling():
    tokenizer = _byte_tokenizer()
    extend_tokenizer_naive(tokenizer, corpus=CORPUS, new_tokenizer_vocab_size=600, show_progress=False)
    added = list(tokenizer.get_added_vocab())
    assert added and not any("à" in t or "¤" in t for t in added)
