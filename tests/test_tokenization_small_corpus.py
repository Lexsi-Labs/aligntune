"""Continued BPE on a corpus too small for the requested number of tokens.

Upstream popped an empty heap (``IndexError``) when the corpus could not supply the requested number of merges
(20000 by default); it now adds the tokens it has, reports that number, and says so when there are none.

A tiny byte-level tokenizer is built in the test, nothing is downloaded.
Author: Pratinav Seth (Lexsi Labs, AI Safety).
"""
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from aligntune.core.tokenization.vocab.continued_bpe import extend_tokenizer_continued_bpe

CORPUS = ["भारत की राजधानी नई दिल्ली है", "बैंक खाता खोलने के लिए पहचान पत्र"] * 20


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


def test_small_corpus_adds_what_it_can():
    tokenizer = _byte_tokenizer()
    before = len(tokenizer)
    result = extend_tokenizer_continued_bpe(tokenizer, CORPUS, num_new_tokens=20000, show_progress=False)

    assert result["num_requested_tokens"] == 20000
    assert 0 < result["num_added_tokens"] < 20000
    assert len(tokenizer) == before + result["num_added_tokens"]
    for text in CORPUS[:2]:
        assert tokenizer.decode(tokenizer(text, add_special_tokens=False)["input_ids"]) == text


def test_corpus_with_nothing_to_learn_says_so():
    tokenizer = _byte_tokenizer()
    with pytest.raises(ValueError, match="gives no new token"):
        extend_tokenizer_continued_bpe(tokenizer, [""], num_new_tokens=100, show_progress=False)
