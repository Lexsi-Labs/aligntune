"""A student and teacher that share a tokenizer but differ in embedding rows must distil.

A model saved with its embeddings cut to the tokenizer length (Qwen3.5: 248077) could not teach its own
base (248320): TRL compares the two configs' vocab_size. Author: Pratinav Seth (Lexsi Labs, AI Safety).
"""
import logging
from pathlib import Path

import pytest

transformers = pytest.importorskip("transformers")

from aligntune.core.distill.trainer_base import align_teacher_vocab_size  # noqa: E402


class _Tok:
    def __init__(self, n, prefix="t"):
        self._vocab = {f"{prefix}{i}": i for i in range(n)}

    def get_vocab(self):
        return dict(self._vocab)


def _tiny(rows):
    return transformers.GPT2LMHeadModel(
        transformers.GPT2Config(vocab_size=rows, n_embd=16, n_layer=1, n_head=1, n_positions=16))


@pytest.mark.parametrize("student_rows, teacher_rows", [(120, 100), (100, 120)])
def test_same_tokenizer_teacher_is_resized_to_the_student(student_rows, teacher_rows):
    student, teacher = _tiny(student_rows), _tiny(teacher_rows)
    kept = min(student_rows, teacher_rows)
    before = teacher.get_input_embeddings().weight.detach().clone()[:kept]
    assert align_teacher_vocab_size(student, teacher, _Tok(100), _Tok(100)) is True
    # the condition TRL's GKDTrainer and DistillationTrainer raise on
    assert teacher.config.get_text_config().vocab_size == student.config.get_text_config().vocab_size == student_rows
    assert teacher.get_input_embeddings().weight.shape[0] == student_rows
    assert teacher.get_output_embeddings().weight.shape[0] == student_rows
    assert (teacher.get_input_embeddings().weight[:kept] == before).all()


def test_equal_sizes_are_left_alone():
    student, teacher = _tiny(100), _tiny(100)
    assert align_teacher_vocab_size(student, teacher, _Tok(100), _Tok(100)) is False


@pytest.mark.parametrize("teacher_tokenizer", [_Tok(100, prefix="x"), None])
def test_different_or_unknown_tokenizer_teacher_is_left_alone_and_says_so(teacher_tokenizer, caplog):
    student, teacher = _tiny(120), _tiny(100)
    with caplog.at_level(logging.WARNING):
        assert align_teacher_vocab_size(student, teacher, _Tok(100), teacher_tokenizer) is False
    assert "tokenizers are not the same" in caplog.text
    assert teacher.get_input_embeddings().weight.shape[0] == 100
    assert teacher.config.get_text_config().vocab_size == 100


@pytest.mark.parametrize("module", [
    "src/aligntune/backends/trl/distill/distillation/distillation.py",
    "src/aligntune/backends/unsloth/distill/distillation/distillation.py",
])
def test_both_standard_distillation_trainers_align_the_teacher(module):
    # The Unsloth trainer can't be imported without unsloth, so check the source of both.
    source = (Path(__file__).resolve().parents[1] / module).read_text()
    assert "align_teacher_vocab_size(self.student_model, self.teacher_model, self.tokenizer, teacher_tokenizer)" in source
