"""Data module with curriculum learning support."""

from .curriculum import CurriculumSampler, CurriculumStrategy, CurriculumStats
from .corpus_loader import CorpusLoader, load_corpus


def load_embedding_dataset(*args, **kwargs):
    from .embedding import load_embedding_dataset as implementation

    return implementation(*args, **kwargs)


def normalize_embedding_dataset(*args, **kwargs):
    from .embedding import normalize_embedding_dataset as implementation

    return implementation(*args, **kwargs)


def fit_class_label_ids(*args, **kwargs):
    from .embedding import fit_class_label_ids as implementation

    return implementation(*args, **kwargs)


def mine_embedding_hard_negatives(*args, **kwargs):
    from .embedding import mine_embedding_hard_negatives as implementation

    return implementation(*args, **kwargs)


def score_with_teacher(*args, **kwargs):
    from .embedding import score_with_teacher as implementation

    return implementation(*args, **kwargs)


def teacher_metadata(*args, **kwargs):
    from .embedding import teacher_metadata as implementation

    return implementation(*args, **kwargs)


__all__ = [
    "CurriculumSampler",
    "CurriculumStrategy",
    "CurriculumStats",
    "CorpusLoader",
    "load_corpus",
    "load_embedding_dataset",
    "normalize_embedding_dataset",
    "fit_class_label_ids",
    "mine_embedding_hard_negatives",
    "score_with_teacher",
    "teacher_metadata",
]
