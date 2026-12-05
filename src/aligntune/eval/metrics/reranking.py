"""Two-stage evaluation of a reranker, as it runs in production.

::

    candidates = first_stage.top_k(query, k=top_k)
    scores     = reranker.predict([(query, d) for d in candidates])
    ndcg@at_k  = compare(sorted(candidates by scores), qrels)

The headline uses ``always_rerank_positives=False``: a relevant document the
first stage missed stays missed, so a query whose first stage returns no
relevant document scores 0. Sentence Transformers'
``CrossEncoderRerankingEvaluator`` defaults to ``True`` (missed positives are
added to the candidates), which inflates the score; that number is reported
beside the headline as an upper bound. A report always names the first stage
and ``top_k``, since a reranking score means little without them.

Metrics (binary or graded relevance; gains are the qrels grades):

* ``ndcg_at_k``: DCG of the reranked top ``at_k`` over the ideal DCG of all
  relevant documents, including those the first stage missed;
* ``mrr_at_k``: reciprocal rank of the first relevant document within ``at_k``;
* ``map``: average precision over the reranked candidates, divided by the
  number of relevant documents (missed ones count as never retrieved).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

METRICS = ("ndcg", "mrr", "map")


@dataclass
class RerankingEvalSet:
    """Queries, a corpus and graded qrels (``{query_id: {doc_id: grade}}``)."""

    queries: dict[str, str]
    corpus: dict[str, str]
    qrels: dict[str, dict[str, float]]

    def __post_init__(self) -> None:
        if not self.queries or not self.corpus:
            raise ValueError("A reranking evaluation set needs queries and a corpus")
        self.qrels = {
            query: (
                {doc: 1.0 for doc in relevant}
                if not isinstance(relevant, Mapping)
                else {doc: float(grade) for doc, grade in relevant.items()}
            )
            for query, relevant in self.qrels.items()
        }
        missing = [query for query in self.queries if not any(
            grade > 0 for grade in self.qrels.get(query, {}).values()
        )]
        if missing:
            raise ValueError(f"{len(missing)} queries have no relevant document, e.g. {missing[0]!r}")
        unknown = {doc for relevant in self.qrels.values() for doc in relevant} - set(self.corpus)
        if unknown:
            raise ValueError(f"qrels name {len(unknown)} documents absent from the corpus")

    def __len__(self) -> int:
        return len(self.queries) + len(self.corpus)

    def __iter__(self):
        """Rows for provenance hashing: every query with its qrels, then every document."""
        for query, text in self.queries.items():
            yield {"query_id": query, "query": text, "qrels": dict(sorted(self.qrels[query].items()))}
        for doc, text in self.corpus.items():
            yield {"doc_id": doc, "text": text}

    @classmethod
    def from_dataset(cls, dataset: Any) -> "RerankingEvalSet":
        """From (query, positive[, negative...]) rows; a document's identity is its text."""
        columns = getattr(dataset, "column_names", ())
        if "query" not in columns or "positive" not in columns:
            raise ValueError("reranking evaluation rows need query and positive columns")
        corpus: dict[str, str] = {}
        ids: dict[str, str] = {}
        queries: dict[str, str] = {}
        qrels: dict[str, dict[str, float]] = {}

        def doc_id(text: str) -> str:
            if text not in ids:
                ids[text] = f"d{len(ids)}"
                corpus[ids[text]] = text
            return ids[text]

        query_ids: dict[str, str] = {}
        for query, positive in zip(dataset["query"], dataset["positive"]):
            qid = query_ids.setdefault(query, f"q{len(query_ids)}")
            queries[qid] = query
            qrels.setdefault(qid, {})[doc_id(positive)] = 1.0
        for name in columns:
            if name == "negative" or name.startswith("negative_"):
                for value in dataset[name]:
                    for text in [value] if isinstance(value, str) else value or ():
                        doc_id(text)
        return cls(queries, corpus, qrels)


@dataclass
class FirstStage:
    """Ranked candidate document ids per query, and what produced them."""

    name: str
    candidates: dict[str, list[str]]
    top_k: int
    details: dict[str, Any] = field(default_factory=dict)


def first_stage_candidates(
    first_stage: Any,
    eval_set: RerankingEvalSet,
    *,
    top_k: int,
    name: Optional[str] = None,
    batch_size: int = 32,
    seed: int = 0,
) -> FirstStage:
    """Resolve ``first_stage`` into the top ``top_k`` candidates per query.

    ``first_stage`` may be a :class:`FirstStage`; a mapping of query id to a
    ranked list of doc ids (``name`` required); a Sentence Transformers
    bi-encoder (ranked by cosine, using ``encode_query``/``encode_document``);
    an object with ``top_k(query, k)``, or a callable ``(query, k)``,
    returning doc ids (``name`` required); or ``None``, which reranks every
    corpus document (no first stage) in a random order fixed by ``seed``.

    With ``None`` the order matters because tied reranker scores keep it.
    Corpus order would not do: ``RerankingEvalSet.from_dataset`` puts every
    positive first, so a constant scorer would get the positives on top.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if isinstance(first_stage, FirstStage):
        stage = first_stage
        candidates = stage.candidates
        name = name or stage.name
        details = dict(stage.details)
    elif first_stage is None:
        ids = list(eval_set.corpus)
        rng = np.random.default_rng(seed)
        candidates = {
            query: [ids[i] for i in rng.permutation(len(ids))] for query in eval_set.queries
        }
        name = name or f"none (all {len(ids)} corpus documents, random order, seed {seed})"
        details = {"kind": "none", "seed": seed}
    elif isinstance(first_stage, Mapping):
        if not name:
            raise ValueError("Precomputed candidates need first_stage_name (what produced them)")
        candidates = {query: list(first_stage[query]) for query in eval_set.queries if query in first_stage}
        absent = [query for query in eval_set.queries if query not in first_stage]
        if absent:
            raise ValueError(f"No candidates for {len(absent)} queries, e.g. {absent[0]!r}")
        details = {"kind": "precomputed"}
    elif hasattr(first_stage, "encode") and not hasattr(first_stage, "top_k"):
        candidates = _dense_candidates(first_stage, eval_set, top_k, batch_size)
        name = name or _model_name(first_stage)
        details = {"kind": "dense bi-encoder", "similarity": "cosine"}
    else:
        retrieve = getattr(first_stage, "top_k", first_stage)
        if not callable(retrieve):
            raise TypeError(
                "first_stage must be FirstStage, a mapping of candidates, a bi-encoder, an object "
                "with top_k(query, k), a callable, or None"
            )
        if not name:
            name = getattr(first_stage, "name", None)
        if not name:
            raise ValueError("A retriever first stage needs first_stage_name (or a .name)")
        candidates = {query: list(retrieve(text, top_k)) for query, text in eval_set.queries.items()}
        details = {"kind": "retriever"}
    unknown = {doc for docs in candidates.values() for doc in docs} - set(eval_set.corpus)
    if unknown:
        raise ValueError(f"First-stage candidates name {len(unknown)} documents absent from the corpus")
    trimmed = {query: list(dict.fromkeys(docs))[:top_k] for query, docs in candidates.items()}
    return FirstStage(name=name, candidates=trimmed, top_k=top_k, details=details)


def _model_name(model: Any) -> str:
    card = getattr(model, "model_card_data", None)
    for value in (
        getattr(card, "base_model", None),
        getattr(getattr(model, "config", None), "_name_or_path", None),
    ):
        if isinstance(value, str) and value:
            return value
    return type(model).__name__


def _dense_candidates(
    model: Any, eval_set: RerankingEvalSet, top_k: int, batch_size: int
) -> dict[str, list[str]]:
    query_ids, doc_ids = list(eval_set.queries), list(eval_set.corpus)
    encode_query = getattr(model, "encode_query", model.encode)
    encode_document = getattr(model, "encode_document", model.encode)
    options = {"batch_size": batch_size, "convert_to_numpy": True, "show_progress_bar": False}
    queries = np.asarray(encode_query([eval_set.queries[q] for q in query_ids], **options), dtype=np.float64)
    docs = np.asarray(encode_document([eval_set.corpus[d] for d in doc_ids], **options), dtype=np.float64)
    queries /= np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)
    docs /= np.maximum(np.linalg.norm(docs, axis=1, keepdims=True), 1e-12)
    scores = queries @ docs.T
    top = np.argsort(-scores, axis=1, kind="stable")[:, :top_k]
    return {query: [doc_ids[j] for j in row] for query, row in zip(query_ids, top)}


# -------------------------------------------------------------------- metrics


def ranking_metrics(ranked: Sequence[str], relevant: Mapping[str, float], at_k: int) -> dict[str, float]:
    """nDCG@at_k, MRR@at_k and AP for one ranked list against graded qrels."""
    gains = {doc: grade for doc, grade in relevant.items() if grade > 0}
    if not gains:
        raise ValueError("A query needs at least one relevant document")
    dcg = sum(
        (2 ** gains[doc] - 1) / math.log2(rank + 2)
        for rank, doc in enumerate(ranked[:at_k]) if doc in gains
    )
    ideal = sorted(gains.values(), reverse=True)[:at_k]
    idcg = sum((2 ** grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(ideal))
    first = next((rank for rank, doc in enumerate(ranked[:at_k]) if doc in gains), None)
    hits, precision_sum = 0, 0.0
    for rank, doc in enumerate(ranked):
        if doc in gains:
            hits += 1
            precision_sum += hits / (rank + 1)
    return {
        "ndcg": dcg / idcg,
        "mrr": 0.0 if first is None else 1.0 / (first + 1),
        "map": precision_sum / len(gains),
    }


def _named(metrics: Mapping[str, float], at_k: int) -> dict[str, float]:
    return {"ndcg_at_%d" % at_k: metrics["ndcg"], "mrr_at_%d" % at_k: metrics["mrr"], "map": metrics["map"]}


def evaluate_reranker(
    model: Any,
    eval_set: RerankingEvalSet,
    first_stage: FirstStage,
    *,
    at_k: int = 10,
    batch_size: int = 32,
    latency_queries: int = 20,
    score_fn: Optional[Callable[[list[tuple[str, str]]], Any]] = None,
) -> dict[str, Any]:
    """Score ``model`` on the two-stage task; see the module docstring.

    The report holds the headline (``always_rerank_positives=False``), the
    upper bound (``True``), the first stage alone (no reranker), the
    first-stage name and ``top_k``, the share of truncated pairs, the latency
    per candidate set (``latency_queries`` queries, one ``predict`` call each,
    after one warm-up call; 0 skips it) and per-query scores for a paired test.
    """
    if at_k <= 0:
        raise ValueError("at_k must be positive")
    score = score_fn or _predict_fn(model, batch_size)
    query_ids = list(eval_set.queries)
    lists = {"false": {}, "true": {}}
    for query in query_ids:
        candidates = first_stage.candidates[query]
        relevant = [doc for doc, grade in eval_set.qrels[query].items() if grade > 0]
        lists["false"][query] = candidates
        lists["true"][query] = candidates + [doc for doc in relevant if doc not in candidates]
    pairs = sorted({(query, doc) for query in query_ids for doc in lists["true"][query]})
    texts = [(eval_set.queries[query], eval_set.corpus[doc]) for query, doc in pairs]
    started = time.perf_counter()
    values = np.asarray(score(texts), dtype=np.float64).reshape(-1) if texts else np.zeros(0)
    scoring_seconds = time.perf_counter() - started
    scores = dict(zip(pairs, values))

    per_query: dict[str, dict[str, list[float]]] = {
        arm: {metric: [] for metric in METRICS} for arm in ("first_stage", "false", "true")
    }
    found = 0
    for query in query_ids:
        relevant = eval_set.qrels[query]
        candidates = first_stage.candidates[query]
        found += any(relevant.get(doc, 0) > 0 for doc in candidates)
        arms = {"first_stage": candidates}
        for arm in ("false", "true"):
            docs = lists[arm][query]
            # Ties keep the first-stage order (sorted is stable); with no first
            # stage that order is a seeded shuffle, not corpus order.
            arms[arm] = sorted(docs, key=lambda doc: -scores[(query, doc)])
        for arm, ranked in arms.items():
            for metric, value in ranking_metrics(ranked, relevant, at_k).items():
                per_query[arm][metric].append(value)

    def mean(arm: str) -> dict[str, float]:
        return _named({m: float(np.mean(per_query[arm][m])) for m in METRICS}, at_k)

    relevant_total = sum(
        sum(1 for grade in eval_set.qrels[q].values() if grade > 0) for q in query_ids
    )
    relevant_found = sum(
        sum(1 for doc in first_stage.candidates[q] if eval_set.qrels[q].get(doc, 0) > 0)
        for q in query_ids
    )
    report = {
        "task": "rerank",
        "at_k": at_k,
        "first_stage": {
            "name": first_stage.name,
            "top_k": first_stage.top_k,
            **first_stage.details,
            "recall_at_top_k": relevant_found / relevant_total,
            "queries_with_a_relevant_candidate": found,
            "metrics": mean("first_stage"),
        },
        "always_rerank_positives": False,
        "metrics": mean("false"),
        "always_rerank_positives_true": mean("true"),
        "num_queries": len(query_ids),
        "num_documents": len(eval_set.corpus),
        "pairs_scored": len(texts),
        "scoring_seconds": scoring_seconds,
        "per_query": {
            "query_ids": query_ids,
            **{
                f"{arm}_{name}": per_query[key][metric]
                for arm, key in (("first_stage", "first_stage"), ("headline", "false"), ("upper_bound", "true"))
                for metric, name in zip(METRICS, _named(dict.fromkeys(METRICS, 0.0), at_k))
            },
        },
    }
    report.update(truncation_report(model, texts))
    if latency_queries and score_fn is None:
        report["latency"] = latency_report(model, eval_set, first_stage, latency_queries, batch_size)
    return report


def _predict_fn(model: Any, batch_size: int) -> Callable[[list[tuple[str, str]]], Any]:
    from torch import nn

    def predict(pairs: list[tuple[str, str]]) -> Any:
        # Raw logits rank exactly as Sigmoid scores do and keep the full precision.
        return model.predict(
            pairs, batch_size=batch_size, activation_fn=nn.Identity(),
            convert_to_numpy=True, show_progress_bar=False,
        )

    return predict


def truncation_report(model: Any, pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """Share of (query, document) pairs longer than the model's max length.

    Query and document share ``max_seq_length``, so a long document is cut and
    the reranker never sees its end.
    """
    tokenizer = getattr(model, "tokenizer", None)
    limit = getattr(model, "max_seq_length", None)
    if tokenizer is None or not limit or not pairs:
        return {"truncated_share": None, "max_seq_length": limit}
    lengths = []
    for start in range(0, len(pairs), 1024):
        chunk = pairs[start:start + 1024]
        encoded = tokenizer(
            [q for q, _ in chunk], [d for _, d in chunk], truncation=False,
            add_special_tokens=True, return_attention_mask=False, return_token_type_ids=False,
            verbose=False,
        )
        lengths.extend(len(ids) for ids in encoded["input_ids"])
    lengths = np.asarray(lengths)
    return {
        "truncated_share": float((lengths > limit).mean()),
        "max_seq_length": int(limit),
        "pair_tokens_p50": float(np.percentile(lengths, 50)),
        "pair_tokens_p95": float(np.percentile(lengths, 95)),
    }


def latency_report(
    model: Any,
    eval_set: RerankingEvalSet,
    first_stage: FirstStage,
    queries: int,
    batch_size: int,
) -> dict[str, Any]:
    """Wall time to rerank one query's candidate set (one ``predict`` call)."""
    import torch

    ids = list(eval_set.queries)[:queries]
    device = str(getattr(model, "device", ""))

    def run(query: str) -> float:
        pairs = [(eval_set.queries[query], eval_set.corpus[doc]) for doc in first_stage.candidates[query]]
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        started = time.perf_counter()
        model.predict(pairs, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        return (time.perf_counter() - started) * 1000

    if not ids:
        return {}
    run(ids[0])  # warm-up
    times = np.asarray([run(query) for query in ids])
    return {
        "ms_per_candidate_set_mean": float(times.mean()),
        "ms_per_candidate_set_p50": float(np.percentile(times, 50)),
        "ms_per_candidate_set_p95": float(np.percentile(times, 95)),
        "candidates_per_set": first_stage.top_k,
        "queries_timed": len(ids),
        "batch_size": batch_size,
        "device": device,
    }


def compare_reranker_reports(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Before/after/delta of two ``evaluate_reranker`` reports on the same first stage."""
    for key in ("name", "top_k"):
        if before["first_stage"][key] != after["first_stage"][key]:
            raise ValueError(f"Reports used different first stages ({key} differs)")
    if before["at_k"] != after["at_k"]:
        raise ValueError("Reports used different at_k")
    delta = {
        section: {name: after[section][name] - value for name, value in before[section].items()}
        for section in ("metrics", "always_rerank_positives_true")
    }
    return {
        "task": "rerank",
        "first_stage": {k: v for k, v in after["first_stage"].items() if k != "metrics"},
        "before": before,
        "after": after,
        "delta": delta,
    }
