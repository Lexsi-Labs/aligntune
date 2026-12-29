"""Qwen3.5-style configs keep vocab_size in text_config. Pratinav Seth, Lexsi Labs AI Safety."""
import pytest

pytest.importorskip("mergekit")
from transformers import PretrainedConfig
from mergekit.common import get_config_value, nested_vocab_key, set_config_value


class _Text(PretrainedConfig):
    model_type = "toy_text"


def _nested():
    c = PretrainedConfig()
    c.text_config = _Text(vocab_size=248320)
    return c


def test_key_points_into_text_config_when_top_level_has_none():
    c = _nested()
    key = nested_vocab_key(c, "vocab_size")
    assert key == "text_config.vocab_size"
    set_config_value(c, key, 248077)
    assert c.text_config.vocab_size == 248077 and get_config_value(c, key) == 248077


def test_flat_configs_are_unchanged():
    c = PretrainedConfig(vocab_size=100)
    assert nested_vocab_key(c, "vocab_size") == "vocab_size"
    assert nested_vocab_key(_nested(), "other") == "other"


def test_output_config_vocab_size_goes_to_text_config():
    from types import SimpleNamespace

    from mergekit.merge import _update_config_vocab

    c = _nested()
    tokenizer = SimpleNamespace(get_vocab=lambda: {str(i): i for i in range(248077)})
    _update_config_vocab(c, SimpleNamespace(vocab_size_config_key=None), tokenizer)
    assert c.text_config.vocab_size == 248077
