"""Load and validate text embedding datasets for Sentence Transformers."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Any, Mapping

from datasets import Dataset, DatasetDict, Features, Sequence, Value

from .column_schemas import EMBEDDING_COLUMN_ALIASES
from .loaders.csv_loader import CSVLoader
from .loaders.hf_loader import HFLoader
from .loaders.json_loader import JSONLoader
from .schemas import TASK_SCHEMAS, TaskType


_TASK_TYPES = {
    "retrieval": TaskType.EMBEDDING_RETRIEVAL,
    "similarity": TaskType.EMBEDDING_SIMILARITY,
    "duplicate": TaskType.EMBEDDING_DUPLICATE,
    "class_aware": TaskType.EMBEDDING_CLASS_AWARE,
    "rerank": TaskType.EMBEDDING_RERANK,
    "rerank_pairs": TaskType.EMBEDDING_RERANK_PAIRS,
}
_OPTIONAL_COLUMNS = {"retrieval": ("negative",), "rerank": ("negative",)}
_NUMBERED_NEGATIVE = re.compile(r"^negative_(\d+)$")
logger = logging.getLogger(__name__)

# Sidecar written beside teacher-scored data (and its scoring cache).
TEACHER_SCORES_FILE = "teacher_scores.json"
# Where a teacher-scored Dataset keeps that record in memory (Dataset.info.description).
_TEACHER_KEY = "aligntune_teacher_scores"


def _numbered_negatives(columns: Any) -> list[str]:
    """``negative_1 .. negative_n`` in numeric order."""
    found = [(int(m.group(1)), name) for name in columns if (m := _NUMBERED_NEGATIVE.match(name))]
    return [name for _, name in sorted(set(found))]


def _is_rerank_pairs(dataset: Dataset, column_mapping: Mapping[str, str] | None) -> bool:
    """Pairwise reranker rows: a document and a label rather than a positive."""
    columns = set(dataset.column_names) | set((column_mapping or {}).values())

    def has(task: str, target: str) -> bool:
        return target in columns or any(
            alias in columns for alias in EMBEDDING_COLUMN_ALIASES[task][target]
        )

    return (
        not has("rerank", "positive")
        and has("rerank_pairs", "document")
        and has("rerank_pairs", "label")
    )


def _integral_label(value: Any) -> Any:
    """Cast integral floats (e.g. 2.0 from pandas) to int so they share ids with ints."""
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _class_label_ids(values: list[Any]) -> dict[Any, int] | None:
    """Return a stable category-to-id mapping when labels are not already ints."""
    values = list(dict.fromkeys(map(_integral_label, values)))
    if all(isinstance(value, int) and not isinstance(value, bool) for value in values):
        return None
    for value in values:
        if isinstance(value, bool) or value is None:
            raise ValueError("Class-aware labels must be non-null scalar categories")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Class-aware labels must be finite categories")
        try:
            hash(value)
        except TypeError as exc:
            raise ValueError("Class-aware labels must be scalar categories") from exc
    ordered = sorted(values, key=lambda value: (type(value).__name__, repr(value)))
    return {value: index for index, value in enumerate(ordered)}


def fit_class_label_ids(
    *datasets: Dataset, column_mapping: Mapping[str, str] | None = None
) -> dict[Any, int] | None:
    """Fit one class-aware category-to-id mapping over the union of ``datasets``.

    Pass the result as ``label_ids=`` to every ``load_embedding_dataset`` or
    ``normalize_embedding_dataset`` call so separately loaded splits agree.
    Returns ``None`` when all labels are already ints (they are kept as is).
    """
    if not datasets:
        raise ValueError("fit_class_label_ids needs at least one dataset")
    values = []
    for dataset in datasets:
        source = _select_columns(dataset, "class_aware", column_mapping)["label"]
        values.extend(dataset.unique(source))
    return _class_label_ids(values)


def normalize_embedding_dataset(
    dataset: Dataset | DatasetDict,
    task: str,
    column_mapping: Mapping[str, str] | None = None,
    *,
    label_ids: Mapping[Any, int] | None = None,
    teacher_scores: bool = False,
) -> Dataset | DatasetDict:
    """Return only canonical ST input and label columns, in loss input order.

    ``column_mapping`` follows AlignTune's source-to-canonical convention,
    e.g. ``{"question": "query", "passage": "positive"}``.

    Class-aware category ids must agree across splits. A ``DatasetDict`` is
    normalized with one mapping fitted on the union of all its splits. When
    splits are normalized separately, pass the same ``label_ids`` to each.

    ``teacher_scores=True`` (retrieval only) keeps ``negative_1 .. negative_K``
    and a ``label`` of ``K + 1`` teacher scores per row, for the distillation
    losses, and keeps the teacher record of data from ``score_with_teacher``.
    Without it a retrieval ``label`` column is dropped with a warning.
    """
    task = task.lower().replace("-", "_")
    if task == "rerank" and isinstance(dataset, Dataset) and _is_rerank_pairs(dataset, column_mapping):
        task = "rerank_pairs"
    if task not in _TASK_TYPES:
        raise ValueError(f"Unknown embedding task {task!r}; expected one of {tuple(_TASK_TYPES)}")
    if isinstance(dataset, DatasetDict):
        if task == "class_aware" and label_ids is None:
            sources = {
                name: _select_columns(split, task, column_mapping)["label"]
                for name, split in dataset.items()
            }
            label_ids = _class_label_ids(
                [value for name, split in dataset.items() for value in split.unique(sources[name])]
            )
        return DatasetDict({
            name: normalize_embedding_dataset(
                split, task, column_mapping, label_ids=label_ids, teacher_scores=teacher_scores
            )
            for name, split in dataset.items()
        })
    if not isinstance(dataset, Dataset):
        raise TypeError("Embedding data must be a datasets.Dataset")
    if not len(dataset):
        raise ValueError("Embedding dataset is empty")

    if teacher_scores and task != "retrieval":
        raise ValueError("teacher_scores=True applies to retrieval data only")
    selected = _select_columns(dataset, task, column_mapping, teacher_scores=teacher_scores)
    if task == "retrieval" and not teacher_scores and "label" in dataset.column_names:
        logger.warning(
            "Dropping the retrieval label column; pass teacher_scores=True to keep "
            "teacher scores for a distillation loss"
        )
    teacher_width = (
        1 + sum(1 for target in selected if target == "negative" or _NUMBERED_NEGATIVE.match(target))
        if teacher_scores else None
    )
    if teacher_scores and "label" not in selected:
        raise ValueError(
            "teacher_scores=True needs a label column of teacher scores "
            "[T(q, positive), T(q, negative_1), ...]; score rows with score_with_teacher"
        )
    if task != "class_aware":
        class_label_ids = None
    elif label_ids is not None:
        class_label_ids = dict(label_ids)
        unknown = set(dataset.unique(selected["label"])) - set(class_label_ids)
        if unknown:
            raise ValueError(f"Class-aware labels absent from label_ids: {sorted(map(repr, unknown))}")
    else:
        class_label_ids = _class_label_ids(dataset.unique(selected["label"]))

    feature_types = {
        target: Sequence(Value("float64")) if target == "label" and teacher_scores else Value(
            "float64" if target == "score" or (target == "label" and task == "rerank_pairs") else
            "int64" if target == "label" else "string"
        )
        for target in selected
    }

    def normalize_row(row: dict[str, Any], index: int) -> dict[str, Any]:
        result = {}
        for target, source in selected.items():
            value = row[source]
            if target == "label" and teacher_scores:
                result[target] = _teacher_row(value, teacher_width, index)
            elif target == "score":
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"Row {index}: similarity score must be a finite number")
                result[target] = float(value)
            elif target == "label" and task == "rerank_pairs":
                if isinstance(value, bool):
                    value = int(value)
                if not isinstance(value, (int, float)) or not 0 <= value <= 1:
                    raise ValueError(f"Row {index}: reranker label must be 0, 1 or a score in [0, 1]")
                result[target] = float(value)
            elif target == "label":
                if task == "class_aware":
                    value = _integral_label(value)
                    if class_label_ids is not None:
                        value = class_label_ids[value]
                elif isinstance(value, bool) or (isinstance(value, float) and value in (0.0, 1.0)):
                    # pandas often materializes 0/1 labels as floats.
                    value = int(value)
                if task == "duplicate" and (not isinstance(value, int) or value not in (0, 1)):
                    raise ValueError(f"Row {index}: duplicate label must be 0 or 1")
                result[target] = value
            else:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Row {index}: {target} must be nonempty text")
                result[target] = value
        return result

    normalized = dataset.map(
        normalize_row,
        with_indices=True,
        remove_columns=dataset.column_names,
        features=Features(feature_types),
        desc=f"Validating {task} embedding rows",
    )
    record = teacher_metadata(dataset)
    return _with_teacher_metadata(normalized, record) if teacher_scores and record else normalized


def _teacher_row(value: Any, width: int, index: int) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != width:
        found = len(value) if isinstance(value, (list, tuple)) else type(value).__name__
        raise ValueError(
            f"Row {index}: label must hold {width} teacher scores (positive + "
            f"{width - 1} negatives), found {found}"
        )
    scores = []
    for score in value:
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError(f"Row {index}: teacher scores must be finite numbers, found {score!r}")
        scores.append(float(score))
    return scores


def _select_columns(
    dataset: Dataset,
    task: str,
    column_mapping: Mapping[str, str] | None,
    *,
    teacher_scores: bool = False,
) -> dict[str, str]:
    """Map each canonical column for ``task`` to its source column name."""
    columns = set(dataset.column_names)
    aliases = EMBEDDING_COLUMN_ALIASES[task]
    required = TASK_SCHEMAS[_TASK_TYPES[task]].required_columns
    ordered = [*required, *_OPTIONAL_COLUMNS.get(task, ())]
    if task == "rerank" or teacher_scores:
        targets = [*columns, *(column_mapping or {}).values()]
        numbered = _numbered_negatives(targets)
        if numbered and "negative" in targets:
            raise ValueError("Use either a negative column or negative_1..negative_n, not both")
        ordered += numbered
    if teacher_scores:
        ordered.append("label")
    explicit: dict[str, str] = {}
    for source, target in (column_mapping or {}).items():
        if target not in ordered:
            raise ValueError(f"Unknown target column {target!r} for {task}")
        if source not in columns:
            raise ValueError(f"Mapped source column {source!r} is absent; found {sorted(columns)}")
        if target in explicit:
            raise ValueError(f"Two source columns map to {target!r}")
        explicit[target] = source

    selected: dict[str, str] = {}
    for target in ordered:
        candidates = (
            [explicit[target]] if target in explicit
            else [target, *aliases.get(target, ())]
        )
        source = next((name for name in candidates if name in columns), None)
        if source is None:
            if target in required:
                raise ValueError(
                    f"{task} requires {target!r}; found {sorted(columns)}. "
                    "Pass column_mapping={source_name: canonical_name} for custom columns."
                )
            continue
        if source in selected.values():
            raise ValueError(f"Source column {source!r} would be used twice")
        selected[target] = source
    return selected


def load_embedding_dataset(
    source: str,
    task: str,
    *,
    column_mapping: Mapping[str, str] | None = None,
    split: str = "train",
    config_name: str | None = None,
    delimiter: str | None = None,
    label_ids: Mapping[Any, int] | None = None,
    teacher_scores: bool = False,
    **hf_kwargs: Any,
) -> Dataset:
    """Load a local CSV/JSON file or an HF dataset through existing loaders.

    For class-aware data loaded split by split, pass a shared ``label_ids``
    (see ``fit_class_label_ids``); otherwise each load fits its own mapping.

    ``teacher_scores=True`` keeps the negatives and teacher scores of retrieval
    rows (see ``normalize_embedding_dataset``). For a local file, the
    ``teacher_scores.json`` written beside it by ``score_with_teacher`` is
    attached as the dataset's teacher record.
    """
    path = Path(source)
    suffix = path.suffix.lower()
    if suffix in {".csv", ".json", ".jsonl"}:
        if not path.is_file():
            raise FileNotFoundError(source)
        if hf_kwargs or config_name:
            raise ValueError("HF dataset options are not supported for local CSV/JSON files")
        if suffix != ".csv" and delimiter is not None:
            raise ValueError("delimiter applies only to CSV files")
        loader = CSVLoader(source, delimiter=delimiter) if suffix == ".csv" else JSONLoader(source)
    else:
        if delimiter is not None:
            raise ValueError("delimiter applies only to CSV files")
        loader = HFLoader(source, config_name=config_name, split=split, **hf_kwargs)

    loaded = loader.load()
    if isinstance(loaded, DatasetDict):
        if split not in loaded:
            raise ValueError(f"Split {split!r} is absent; available splits: {list(loaded)}")
        loaded = loaded[split]
    sidecar = path.parent / TEACHER_SCORES_FILE
    if teacher_scores and suffix in {".csv", ".json", ".jsonl"} and sidecar.is_file():
        record = json.loads(sidecar.read_text(encoding="utf-8"))
        if _record_matches(loaded, record):
            loaded = _with_teacher_metadata(loaded, record)
        else:
            logger.warning(
                "%s does not describe %s (row count or texts differ); not attaching it",
                sidecar.name, path.name,
            )
    return normalize_embedding_dataset(
        loaded, task, column_mapping, label_ids=label_ids, teacher_scores=teacher_scores
    )


def mine_embedding_hard_negatives(
    dataset: Dataset | DatasetDict,
    model: Any,
    *,
    query_prompt: str | None = None,
    doc_prompt: str | None = None,
    train_split: str = "train",
    num_negatives: int = 1,
    **kwargs: Any,
) -> Dataset | DatasetDict:
    """Add negatives to training rows without allowing evaluation split leakage.

    A plain ``Dataset`` is treated as training data. For a ``DatasetDict``, only
    ``train_split`` is mined; all other splits are normalized and preserved.

    Existing ``negative`` values are not kept per row: they are added to the
    mining corpus (with any ``corpus=`` passed through) as extra candidates,
    and each row receives the hardest mined negatives.

    ``num_negatives=1`` (the default) gives (query, positive, negative)
    triplets, as dense retrieval training expects. A larger value gives
    (query, positive, negative_1 .. negative_n) rows, hardest first, for
    reranker training; Sentence Transformers drops rows for which fewer
    negatives were found. Mine with the retriever used in production, so the
    negatives have the difficulty the reranker will see.
    """
    if "output_format" in kwargs:
        raise ValueError("output_format is fixed (triplet, or n-tuple for num_negatives > 1)")
    if isinstance(num_negatives, bool) or not isinstance(num_negatives, int) or num_negatives < 1:
        raise ValueError("num_negatives must be a positive integer")
    if isinstance(dataset, DatasetDict):
        if train_split not in dataset:
            raise ValueError(
                f"Training split {train_split!r} is absent; available splits: {list(dataset)}"
            )
        result = {
            name: (
                mine_embedding_hard_negatives(
                    split,
                    model,
                    query_prompt=query_prompt,
                    doc_prompt=doc_prompt,
                    num_negatives=num_negatives,
                    **kwargs,
                )
                if name == train_split
                else normalize_embedding_dataset(split, "retrieval")
            )
            for name, split in dataset.items()
        }
        return DatasetDict(result)
    normalized = normalize_embedding_dataset(dataset, "retrieval")
    pairs = normalized.select_columns(["query", "positive"])
    if "negative" in normalized.column_names:
        kwargs["corpus"] = list(dict.fromkeys(
            [*(kwargs.get("corpus") or []), *normalized["negative"]]
        ))
    prompts = getattr(model, "prompts", {}) or {}
    from sentence_transformers.util import mine_hard_negatives

    mined = mine_hard_negatives(
        pairs,
        model,
        anchor_column_name="query",
        positive_column_name="positive",
        num_negatives=num_negatives,
        output_format="triplet" if num_negatives == 1 else "n-tuple",
        query_prompt=query_prompt if query_prompt is not None else prompts.get("query"),
        corpus_prompt=doc_prompt if doc_prompt is not None else prompts.get("document"),
        **kwargs,
    )
    if num_negatives == 1:
        normalized = normalize_embedding_dataset(mined, "retrieval")
        if "negative" not in normalized.column_names:
            raise ValueError("Hard-negative mining did not produce a negative column")
        return normalized
    normalized = normalize_embedding_dataset(mined, "rerank")
    if not _numbered_negatives(normalized.column_names):
        raise ValueError("Hard-negative mining did not produce negative_1..negative_n columns")
    return normalized


# ------------------------------------------------------------- teacher scores


def teacher_metadata(dataset: Any) -> dict[str, Any] | None:
    """The teacher record ``score_with_teacher`` attached to ``dataset``, or None."""
    info = getattr(dataset, "info", None)
    description = getattr(info, "description", None)
    if not description:
        return None
    try:
        parsed = json.loads(description)
    except (TypeError, ValueError):
        return None
    record = parsed.get(_TEACHER_KEY) if isinstance(parsed, dict) else None
    return dict(record) if isinstance(record, dict) else None


def _record_matches(dataset: Dataset, record: Mapping[str, Any]) -> bool:
    """Whether a teacher record was written for exactly these rows (count and texts)."""
    negatives = _numbered_negatives(dataset.column_names)[: record.get("num_negatives") or 0]
    columns = ["query", "positive", *negatives]
    if record.get("rows") != len(dataset) or not set(columns).issubset(dataset.column_names):
        return False
    rows = dataset.select_columns(columns).to_dict()
    texts = [[rows[name][index] for name in columns] for index in range(len(dataset))]
    return _texts_fingerprint(texts) == record.get("rows_sha256")


def _with_teacher_metadata(dataset: Dataset, record: Mapping[str, Any]) -> Dataset:
    dataset.info.description = json.dumps({_TEACHER_KEY: dict(record)}, sort_keys=True)
    return dataset


def _texts_fingerprint(rows: list[list[str]]) -> str:
    digest = hashlib.sha256()
    for texts in rows:
        digest.update(json.dumps(texts, ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _resolve_revision(teacher: str, revision: str | None) -> str | None:
    """The commit a Hub teacher resolves to (``revision`` offline or for a local folder)."""
    if Path(teacher).exists() or os.environ.get("HF_HUB_OFFLINE") == "1":
        return revision
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(teacher, revision=revision).sha or revision
    except Exception:  # noqa: BLE001 - offline or private: keep what the caller asked for
        return revision


def _atomic_write(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def score_with_teacher(
    dataset: Dataset,
    teacher: Any,
    *,
    revision: str | None = None,
    num_negatives: int = 19,
    batch_size: int = 64,
    max_length: int = 512,
    cache_dir: str | None = None,
    device: str | None = None,
    dtype: Any = None,
    teacher_id: str | None = None,
    rows_per_chunk: int = 256,
) -> Dataset:
    """Score every (query, document) of mined retrieval rows with a teacher cross-encoder.

    ``dataset`` holds ``query, positive, negative_1 .. negative_K`` (mine them
    with ``mine_embedding_hard_negatives(num_negatives=K)``); the first
    ``num_negatives`` negatives are scored. The result has those columns plus a
    ``label`` of ``K + 1`` raw scores ``[T(q, positive), T(q, negative_1), ...]``.
    Scores are raw logits (``Identity`` activation, never Sigmoid), on the raw
    texts: training prompts are not applied here.

    ``teacher`` is a Hub id or local path (loaded as a Sentence Transformers
    ``CrossEncoder`` at ``revision``) or an already loaded model with a
    ``predict`` method, then named by ``teacher_id``. The teacher record (id,
    resolved revision, activation, scale, ``max_length``, ``num_negatives``,
    score statistics) is attached to the result (see ``teacher_metadata``)
    and, with ``cache_dir``, written there as ``teacher_scores.json`` beside
    ``scored.jsonl``.

    With ``cache_dir`` scoring is resumable: each block of ``rows_per_chunk``
    rows is saved as it finishes, and a re-run with the same cache, teacher and
    rows scores only the missing blocks. A cache written for other rows or
    another teacher is refused.
    """
    from aligntune.core.embedding.distill import check_teacher_scores
    from aligntune.core.embedding.reranker import teacher_scores

    if isinstance(num_negatives, bool) or not isinstance(num_negatives, int) or num_negatives < 1:
        raise ValueError("num_negatives must be a positive integer")
    if batch_size <= 0 or max_length <= 0 or rows_per_chunk <= 0:
        raise ValueError("batch_size, max_length and rows_per_chunk must be positive")
    if not isinstance(dataset, Dataset) or not len(dataset):
        raise ValueError("score_with_teacher needs a non-empty datasets.Dataset")
    negatives = _numbered_negatives(dataset.column_names)
    if not {"query", "positive"}.issubset(dataset.column_names) or len(negatives) < num_negatives:
        raise ValueError(
            f"score_with_teacher needs query, positive and negative_1..negative_{num_negatives} "
            f"columns; found {dataset.column_names}. Mine them first with "
            f"mine_embedding_hard_negatives(..., num_negatives={num_negatives})"
        )
    columns = ["query", "positive", *negatives[:num_negatives]]
    rows = dataset.select_columns(columns).to_dict()
    texts = [[rows[name][index] for name in columns] for index in range(len(dataset))]

    if isinstance(teacher, str):
        teacher_name = teacher_id or teacher
        resolved = _resolve_revision(teacher, revision)
    else:
        teacher_name = teacher_id or getattr(getattr(teacher, "config", None), "_name_or_path", None)
        if not teacher_name:
            raise ValueError("Pass teacher_id= to name a teacher given as a loaded model")
        resolved = revision
    record: dict[str, Any] = {
        "teacher": teacher_name,
        "revision": resolved,
        "activation": "identity",
        "scale": "raw_logits",
        "max_length": max_length,
        "num_negatives": num_negatives,
        "rows": len(texts),
        "rows_sha256": _texts_fingerprint(texts),
        "rows_per_chunk": rows_per_chunk,
    }

    cache = Path(cache_dir) if cache_dir else None
    chunks = cache / "chunks" if cache else None
    if cache:
        chunks.mkdir(parents=True, exist_ok=True)
        sidecar = cache / TEACHER_SCORES_FILE
        if sidecar.is_file():
            previous = json.loads(sidecar.read_text(encoding="utf-8"))
            keys = ("teacher", "revision", "activation", "max_length", "num_negatives", "rows",
                    "rows_sha256", "rows_per_chunk")
            changed = [key for key in keys if previous.get(key) != record.get(key)]
            if changed:
                raise ValueError(
                    f"{cache} holds scores for other inputs ({', '.join(changed)} differ); "
                    "use a new cache_dir"
                )
        _atomic_write(sidecar, json.dumps({**record, "complete": False}, indent=2, sort_keys=True) + "\n")

    model = teacher
    scores: list[list[float]] = []
    for start in range(0, len(texts), rows_per_chunk):
        block = texts[start:start + rows_per_chunk]
        chunk_file = chunks / f"{start // rows_per_chunk:06d}.json" if chunks else None
        if chunk_file is not None and chunk_file.is_file():
            saved = json.loads(chunk_file.read_text(encoding="utf-8"))
            if saved.get("start") == start and len(saved.get("scores", ())) == len(block):
                scores.extend(saved["scores"])
                continue
        if isinstance(model, str):
            model = _load_teacher(model, resolved, max_length, device, dtype)
        block_scores = teacher_scores(
            model, [row[0] for row in block], [row[1:] for row in block], batch_size=batch_size
        )
        if chunk_file is not None:
            _atomic_write(chunk_file, json.dumps({"start": start, "scores": block_scores}))
        scores.extend(block_scores)

    stats = check_teacher_scores(scores, num_negatives + 1, teacher_temperature=math.inf)
    stats.pop("underflow_rows", None)  # depends on the training temperature
    record["stats"] = stats
    scored = Dataset.from_dict({**{name: rows[name] for name in columns}, "label": scores})
    scored = _with_teacher_metadata(scored, record)
    if cache:
        temporary = cache / "scored.jsonl.tmp"
        with temporary.open("w", encoding="utf-8") as handle:
            for row in scored:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(temporary, cache / "scored.jsonl")
        _atomic_write(
            cache / TEACHER_SCORES_FILE,
            json.dumps({**record, "complete": True}, indent=2, sort_keys=True) + "\n",
        )
    return scored


def _load_teacher(
    model_id: str, revision: str | None, max_length: int, device: str | None, dtype: Any
) -> Any:
    import torch

    from aligntune.core.embedding.reranker import check_single_label, load_cross_encoder
    from aligntune.core.embedding.trainer_base import resolve_device

    device = resolve_device(device)
    if dtype is None:
        if device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        else:
            dtype = torch.float32
    teacher = load_cross_encoder(model_id, device, dtype, max_length, revision=revision)
    check_single_label(teacher, model_id)
    return teacher
