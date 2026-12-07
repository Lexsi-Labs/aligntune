"""Task-scoped fallback column schemas for CuratorKIT detection failures."""

from __future__ import annotations

from typing import Dict, Iterable, Optional


# Canonical Sentence Transformers columns. Keep labels separate from text
# columns: its trainer treats label/score as targets and every other column as
# model input, in the order returned by the dataset.
EMBEDDING_COLUMN_ALIASES: dict[str, dict[str, list[str]]] = {
    "retrieval": {
        "query": ["anchor", "question", "prompt"],
        "positive": ["document", "passage", "answer", "relevant_document"],
        "negative": ["hard_negative", "negative_document", "irrelevant_document"],
    },
    "similarity": {
        "sentence1": ["text1", "sentence_a"],
        "sentence2": ["text2", "sentence_b", "candidate"],
        "score": ["similarity", "similarity_score"],
    },
    "duplicate": {
        "sentence1": ["text1", "question1", "sentence_a"],
        "sentence2": ["text2", "question2", "sentence_b"],
        "label": ["is_duplicate", "duplicate", "target"],
    },
    "class_aware": {
        "text": ["sentence", "document", "content"],
        "label": ["category", "class_id", "category_id"],
    },
    # Reranker (cross-encoder) rows, listwise: query, positive and any number
    # of hard negatives as negative_1 .. negative_n (or a single negative).
    "rerank": {
        "query": ["anchor", "question", "prompt"],
        "positive": ["relevant_document", "positive_document"],
        "negative": ["hard_negative", "negative_document", "irrelevant_document"],
    },
    # Reranker rows, pairwise (for BCE): one document and a 0/1 (or [0, 1]) label.
    "rerank_pairs": {
        "query": ["anchor", "question", "prompt"],
        "document": ["passage", "candidate", "text"],
        "label": ["relevance", "is_relevant", "target", "score"],
    },
}


TASK_FALLBACK_SCHEMAS: dict[str, list[tuple[str, dict[str, str]]]] = {
    "pretraining": [
        ("corpus", {"text": "text"}),
        ("corpus", {"content": "text"}),
        ("corpus", {"document": "text"}),
    ],
    "sft": [
        ("alpaca", {"prompt": "instruction", "response": "output"}),
        ("alpaca", {"instruction": "instruction", "output": "output"}),
        ("alpaca", {"question": "instruction", "answer": "output"}),
        ("sharegpt", {"conversations": "conversation"}),
    ],
    "dpo": [
        (
            "preference",
            {"prompt": "instruction", "chosen": "chosen", "rejected": "rejected"},
        ),
        (
            "preference",
            {
                "question": "instruction",
                "chosen": "chosen",
                "rejected": "rejected",
            },
        ),
        (
            "preference",
            {
                "prompt": "instruction",
                "chosen_response": "chosen",
                "rejected_response": "rejected",
            },
        ),
        (
            "implicit_preference",
            {"chosen": "chosen", "rejected": "rejected"},
        ),
    ],
    "grpo": [
        (
            "grpo",
            {
                "prompt": "instruction",
                "responses": "responses",
                "reward_scores": "reward_scores",
            },
        ),
        ("prompt_only", {"prompt": "instruction"}),
        ("prompt_only", {"question": "instruction"}),
    ],
    "kto": [
        ("unpaired_preference", {"prompt": "instruction", "completion": "output", "label": "label"}),
    ],
    "distillation_offline": [
        ("alpaca", {"prompt": "instruction", "response": "output"}),
        ("alpaca", {"instruction": "instruction", "output": "output"}),
        ("alpaca", {"question": "instruction", "answer": "output"}),
        ("sharegpt", {"conversations": "conversation"}),
    ],
    "distillation_online": [
        ("prompt_only", {"prompt": "instruction"}),
        ("prompt_only", {"question": "instruction"}),
        ("prompt_only", {"instruction": "instruction"}),
    ],
    "distillation_sdft": [
        ("prompt_only", {"prompt": "instruction"}),
        ("prompt_only", {"question": "instruction"}),
        ("prompt_only", {"instruction": "instruction"}),
    ],
    "distillation_sdpo": [
        ("prompt_only", {"prompt": "instruction"}),
        ("prompt_only", {"question": "instruction"}),
        ("prompt_only", {"instruction": "instruction"}),
    ],
}


def find_task_fallback(
    task_type: str, columns: Iterable[str]
) -> Optional[tuple[str, Dict[str, str]]]:
    """Return the first complete fallback schema compatible with ``columns``."""
    available = set(columns)
    candidates = TASK_FALLBACK_SCHEMAS.get(task_type, [])
    for format_name, mapping in candidates:
        if all(source_column in available for source_column in mapping):
            return format_name, mapping
    return None
