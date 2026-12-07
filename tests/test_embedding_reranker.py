"""Offline CPU tests for reranker (cross-encoder) training."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from datasets import Dataset

from aligntune.core.backend_factory import BackendFactory, TrainingType, create_embedding_trainer
from aligntune.core.embedding import EmbeddingConfig, RerankerConfig
from aligntune.core.embedding.losses import EmbeddingLossRegistry
from aligntune.core.embedding.reranker import shape_for_loss
from aligntune.eval.metrics.reranking import (
    FirstStage,
    RerankingEvalSet,
    evaluate_reranker,
    first_stage_candidates,
    ranking_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
VOCAB = [
    "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
    "red", "blue", "green", "yellow", "apple", "sky", "grass", "sun",
    "fruit", "color", "plant", "bright", "what", "is",
]
TRAIN = {
    "query": ["red apple", "blue sky", "green grass", "yellow sun",
              "what is fruit", "bright color", "green plant", "what is sky"],
    "positive": ["apple fruit red", "sky blue", "grass green plant", "sun yellow bright",
                 "fruit apple", "color bright", "plant green", "sky blue bright"],
    "negative_1": ["sky blue", "apple red", "sun bright", "grass green",
                   "sky", "plant", "apple", "grass"],
    "negative_2": ["sun", "grass", "apple", "sky", "color", "fruit", "sun yellow", "fruit red"],
}
EVAL = RerankingEvalSet(
    queries={"q1": "red fruit", "q2": "blue color", "q3": "yellow bright"},
    corpus={"d1": "apple red", "d2": "blue sky color", "d3": "sun bright",
            "d4": "grass plant", "d5": "green", "d6": "what is"},
    qrels={"q1": {"d1": 1}, "q2": {"d2": 1}, "q3": {"d3": 1}},
)


@pytest.fixture(autouse=True)
def _restore_registries():
    """Reranker registrations happen lazily; undo them so other test files see
    the registries exactly as they left them."""
    losses = dict(EmbeddingLossRegistry._builders)
    backends = dict(BackendFactory._embedding_backends)
    yield
    EmbeddingLossRegistry._builders.clear()
    EmbeddingLossRegistry._builders.update(losses)
    BackendFactory._embedding_backends.clear()
    BackendFactory._embedding_backends.update(backends)


def _tiny(base: Path, num_labels: int) -> str:
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    (base / "vocab.txt").write_text("\n".join(VOCAB) + "\n", encoding="utf-8")
    BertTokenizerFast(vocab_file=str(base / "vocab.txt")).save_pretrained(base)
    torch.manual_seed(0)
    BertForSequenceClassification(BertConfig(
        vocab_size=len(VOCAB), hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32, num_labels=num_labels,
    )).save_pretrained(base)
    return str(base)


@pytest.fixture(scope="module")
def tiny_path(tmp_path_factory):
    """A tiny random BERT cross-encoder with one output label."""
    return _tiny(tmp_path_factory.mktemp("tiny-ce"), 1)


@pytest.fixture(scope="module")
def three_label_path(tmp_path_factory):
    return _tiny(tmp_path_factory.mktemp("tiny-ce3"), 3)


def _config(tiny_path, tmp_path, **overrides):
    settings = dict(
        modality="reranker", backend="st", task="rerank", model_id=tiny_path,
        device="cpu", output_dir=str(tmp_path / "out"), batch_size=4, max_steps=4,
        learning_rate=5e-3, max_seq_length=32, num_negatives=2, rerank_top_k=4,
    )
    settings.update(overrides)
    return settings


def _trainer(tiny_path, tmp_path, **overrides):
    return create_embedding_trainer(**_config(tiny_path, tmp_path, **overrides))


def _scores(model, pairs):
    return np.asarray(model.predict(
        pairs, activation_fn=torch.nn.Identity(), convert_to_numpy=True, show_progress_bar=False,
    ), dtype=np.float64)


PAIRS = [("red apple", "apple fruit red"), ("blue sky", "grass"), ("what is", "sun bright")]


# ------------------------------------------------------------ acceptance tests


def test_train_changes_scores_and_reports_two_stage_ndcg(tiny_path, tmp_path):
    trainer = _trainer(tiny_path, tmp_path)
    assert type(trainer).__name__ == "RerankerTrainer"
    assert (TrainingType.EMBEDDING, "reranker", "st", "rerank") in BackendFactory._embedding_backends
    trainer.prepare_data(Dataset.from_dict(TRAIN), EVAL)
    before = _scores(trainer.prepare_model(), PAIRS)
    trainer.train()
    after = _scores(trainer.model, PAIRS)
    assert np.abs(after - before).max() > 1e-4

    report = trainer.evaluate(at_k=10)
    assert report["always_rerank_positives"] is False
    assert 0.0 <= report["metrics"]["ndcg_at_10"] <= 1.0
    assert {"ndcg_at_10", "mrr_at_10", "map"} == set(report["metrics"])
    assert report["first_stage"]["name"].startswith("none")
    assert report["first_stage"]["top_k"] == 4
    assert report["always_rerank_positives_true"]["ndcg_at_10"] >= report["metrics"]["ndcg_at_10"]
    assert report["truncated_share"] is not None
    assert report["latency"]["candidates_per_set"] == 4
    comparison = trainer.comparison_report()
    assert set(comparison["delta"]) == {"metrics", "always_rerank_positives_true"}
    assert len(comparison["after"]["per_query"]["headline_ndcg_at_10"]) == 3
    assert "unsloth" not in sys.modules or not any(
        "unsloth" in type(m).__module__ for m in trainer.model.modules()
    )


def test_unsloth_backend_is_refused_with_the_reason():
    with pytest.raises(ValueError, match="classification head is discarded"):
        create_embedding_trainer(modality="reranker", backend="unsloth")
    with pytest.raises(ValueError, match="Unsloth cannot train a reranker"):
        EmbeddingConfig(modality="reranker", backend="unsloth")


def test_more_than_one_label_is_refused(three_label_path, tmp_path):
    with pytest.raises(ValueError, match="just 1 output label"):
        EmbeddingConfig(modality="reranker", num_labels=3)
    trainer = create_embedding_trainer(**_config(three_label_path, tmp_path))
    with pytest.raises(ValueError, match="num_labels=3"):
        trainer.prepare_model()


def test_missed_positive_scores_zero_unless_positives_are_always_reranked():
    stage = FirstStage("fixture", {"q1": ["d4", "d5"], "q2": ["d2", "d4"], "q3": ["d3"]}, top_k=2)
    report = evaluate_reranker(
        None, EVAL, stage, at_k=10, score_fn=lambda pairs: [len(d) for _, d in pairs],
    )
    per_query = report["per_query"]
    first = per_query["query_ids"].index("q1")
    assert per_query["headline_ndcg_at_10"][first] == 0.0
    assert per_query["upper_bound_ndcg_at_10"][first] > 0.0
    assert report["first_stage"]["queries_with_a_relevant_candidate"] == 2
    assert report["first_stage"]["recall_at_top_k"] == pytest.approx(2 / 3)


def test_export_reloads_to_the_same_scores(tiny_path, tmp_path):
    from aligntune.backends.st.embedding.reranker import RerankerTrainer

    trainer = _trainer(tiny_path, tmp_path)
    trainer.prepare_data(Dataset.from_dict(TRAIN), EVAL)
    trainer.train()
    path = trainer.export(str(tmp_path / "export"))
    provenance = json.loads((Path(path) / "lexsi_provenance.json").read_text(encoding="utf-8"))
    assert provenance["params"]["loss_class"] == "MultipleNegativesRankingLoss"
    settings = RerankerTrainer.read_export_settings(path)
    assert settings["modality"] == "reranker" and settings["num_labels"] == 1
    reloaded = RerankerTrainer.load_export(path, device="cpu")
    assert np.abs(_scores(reloaded, PAIRS) - _scores(trainer.model, PAIRS)).max() < 1e-5


def test_serving_export_refuses_rerankers_before_writing_anything(tiny_path, tmp_path):
    from aligntune.core.export.embedding import (
        SERVING_TARGETS,
        UnsupportedServingTarget,
        check_serving_compatibility,
        detect_model_type,
    )

    trainer = _trainer(tiny_path, tmp_path)
    trainer.prepare_data(Dataset.from_dict(TRAIN), EVAL)
    for target in SERVING_TARGETS:
        with pytest.raises(UnsupportedServingTarget, match="reranker"):
            trainer.export_serving(str(tmp_path / "serve"), target, verify=False)
    assert not (tmp_path / "serve").exists()
    # The folder-level check agrees on a real cross-encoder export.
    path = trainer.export(str(tmp_path / "export"))
    assert detect_model_type(path) == "reranker"
    for target in SERVING_TARGETS:
        with pytest.raises(UnsupportedServingTarget):
            check_serving_compatibility(path, target)


def test_lora_seq_cls_trains_saves_and_reloads_the_head(tiny_path, tmp_path):
    from safetensors.torch import load_file

    from aligntune.backends.st.embedding.reranker import RerankerTrainer

    trainer = _trainer(tiny_path, tmp_path, use_lora=True, lora_r=4, lora_alpha=8)
    model = trainer.prepare_model()
    head_before = model.model.base_model.model.classifier.modules_to_save["default"].weight.clone()
    trainer.prepare_data(Dataset.from_dict(TRAIN))
    trainer.train()
    head = model.model.base_model.model.classifier.modules_to_save["default"].weight
    assert not torch.equal(head, head_before), "the score head must train under LoRA"

    path = trainer.export(str(tmp_path / "adapter"))
    adapter = json.loads((Path(path) / "adapter_config.json").read_text(encoding="utf-8"))
    assert adapter["task_type"] == "SEQ_CLS"
    saved = load_file(str(Path(path) / "adapter_model.safetensors"))
    assert torch.equal(saved["base_model.model.classifier.weight"], head.detach())
    reloaded = RerankerTrainer.load_export(path, device="cpu")
    reloaded_head = reloaded.model.base_model.model.classifier.modules_to_save["default"].weight
    assert torch.equal(reloaded_head, head)
    assert np.abs(_scores(reloaded, PAIRS) - _scores(model, PAIRS)).max() < 1e-5

    merged = trainer.export(str(tmp_path / "merged"), merged=True)
    assert not (Path(merged) / "adapter_config.json").exists()
    assert "peft" in type(model.model).__module__, "merging must not change the trained model"
    merged_model = RerankerTrainer.load_export(merged, device="cpu")
    assert np.abs(_scores(merged_model, PAIRS) - _scores(model, PAIRS)).max() < 1e-5


# ---------------------------------------------------------------------- losses


@pytest.mark.parametrize("loss", ["mnrl", "cached_mnrl", "bce", "margin_mse", "lambda"])
def test_each_loss_builds_and_trains_one_step(loss, tiny_path, tmp_path):
    overrides = {"loss": loss, "max_steps": 1}
    if loss == "margin_mse":
        overrides["teacher_model_id"] = tiny_path
    trainer = _trainer(tiny_path, tmp_path, **overrides)
    trainer.prepare_data(Dataset.from_dict(TRAIN))
    trainer.train()
    names = {
        "mnrl": "MultipleNegativesRankingLoss", "cached_mnrl": "CachedMultipleNegativesRankingLoss",
        "bce": "BinaryCrossEntropyLoss", "margin_mse": "MarginMSELoss", "lambda": "LambdaLoss",
    }
    assert type(trainer.trainer.loss).__name__ == names[loss]
    assert np.isfinite(trainer.trainer.state.log_history[-1]["train_loss"])


def test_loss_aliases_and_unknown_losses():
    assert EmbeddingConfig(modality="reranker", loss="InfoNCE").loss == "mnrl"
    assert EmbeddingConfig(modality="reranker", loss="lambda-loss").loss == "lambda"
    assert EmbeddingConfig(modality="reranker").loss == "mnrl"
    with pytest.raises(ValueError, match="reranker loss must be one of"):
        EmbeddingConfig(modality="reranker", loss="listnet")


def test_bce_pos_weight_reaches_the_loss(tiny_path):
    from sentence_transformers import CrossEncoder

    from aligntune.core.embedding.reranker import _reranker_loss

    model = CrossEncoder(tiny_path, device="cpu")
    weighted = _reranker_loss(model, RerankerConfig(loss="bce", bce_pos_weight=4))
    assert float(weighted.pos_weight) == 4.0
    assert _reranker_loss(model, RerankerConfig(loss="bce")).pos_weight is None
    # With 1 positive and 4 negatives per row, a weight of 4 makes a positive
    # pair cost as much as its negatives together.
    logits, labels = torch.zeros(5), torch.tensor([1.0, 0, 0, 0, 0])
    plain = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    balanced = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, labels, pos_weight=weighted.pos_weight, reduction="none",
    )
    assert float(balanced[0]) == pytest.approx(float(plain[1:].sum()))
    with pytest.raises(ValueError, match="bce_pos_weight must be positive"):
        RerankerConfig(bce_pos_weight=0)


def test_rows_are_shaped_for_each_loss():
    rows = Dataset.from_dict({k: v[:2] for k, v in TRAIN.items()})
    assert shape_for_loss(rows, "mnrl").column_names == ["query", "positive", "negative_1", "negative_2"]
    bce = shape_for_loss(rows, "bce")
    assert bce.column_names == ["query", "document", "label"] and bce["label"] == [1, 0, 0, 1, 0, 0]
    lam = shape_for_loss(rows, "lambda")
    assert lam["docs"][0] == ["apple fruit red", "sky blue", "sun"] and lam["labels"][0] == [1, 0, 0]
    labelled = rows.add_column("label", [[3.0, 1.0, 0.0], [2.0, 0.5, 0.1]])
    assert shape_for_loss(labelled, "margin_mse")["label"][1] == [2.0, 0.5, 0.1]
    with pytest.raises(ValueError, match="teacher"):
        shape_for_loss(rows, "margin_mse")
    pairs = Dataset.from_dict({"query": ["a"], "document": ["b"], "label": [1.0]})
    assert shape_for_loss(pairs, "bce").num_rows == 1
    with pytest.raises(ValueError, match="suit loss='bce' only"):
        shape_for_loss(pairs, "mnrl")


def test_teacher_scores_are_raw_logits(tiny_path):
    from aligntune.core.embedding.reranker import load_cross_encoder, teacher_scores

    teacher = load_cross_encoder(tiny_path, "cpu", torch.float32, 32)
    scores = teacher_scores(teacher, ["red apple"], [["apple red", "sky"]])
    expected = _scores(teacher, [("red apple", "apple red"), ("red apple", "sky")])
    assert np.allclose(scores[0], expected, atol=1e-6)


# ------------------------------------------------------------------ evaluation


def _constant_scorer_rows(queries=5, negatives=95):
    """Rows whose positives come first in the corpus, as from_dataset builds it."""
    return Dataset.from_dict({
        "query": [f"query {i}" for i in range(queries)],
        "positive": [f"positive {i}" for i in range(queries)],
        "negative": [[f"negative {i}.{j}" for j in range(negatives // queries)]
                     for i in range(queries)],
    })


def test_no_first_stage_is_a_seeded_shuffle_so_a_constant_scorer_gets_chance():
    eval_set = RerankingEvalSet.from_dataset(_constant_scorer_rows())
    assert list(eval_set.corpus)[:5] == ["d0", "d1", "d2", "d3", "d4"]  # positives first

    def constant(pairs):
        return [0.0] * len(pairs)

    stage = first_stage_candidates(None, eval_set, top_k=1000)
    report = evaluate_reranker(None, eval_set, stage, at_k=10, score_fn=constant)
    # Corpus order would put the 5 positives at ranks 1-5: nDCG@10 0.59. A random
    # order over 100 documents gives about 0.045 on average.
    assert report["metrics"]["ndcg_at_10"] < 0.3
    assert report["metrics"] == report["first_stage"]["metrics"]
    assert "random order, seed 0" in report["first_stage"]["name"]
    again = evaluate_reranker(
        None, eval_set, first_stage_candidates(None, eval_set, top_k=1000), at_k=10,
        score_fn=constant,
    )
    assert again["per_query"] == report["per_query"]
    other = first_stage_candidates(None, eval_set, top_k=1000, seed=1)
    assert other.candidates != stage.candidates


def test_trainer_without_a_first_stage_uses_the_config_seed(tiny_path, tmp_path):
    trainer = _trainer(tiny_path, tmp_path, seed=7)
    eval_set = RerankingEvalSet.from_dataset(_constant_scorer_rows())
    stage = trainer.first_stage_for(eval_set)
    assert stage.details == {"kind": "none", "seed": 7}
    assert stage.candidates == first_stage_candidates(
        None, eval_set, top_k=trainer.top_k, seed=7,
    ).candidates


def test_ties_keep_the_first_stage_order():
    candidates = {"q1": ["d4", "d1"], "q2": ["d2", "d4"], "q3": ["d5", "d3"]}
    stage = FirstStage("fixture", candidates, top_k=2)
    report = evaluate_reranker(
        None, EVAL, stage, at_k=10, score_fn=lambda pairs: [1.0] * len(pairs),
    )
    assert report["metrics"] == report["first_stage"]["metrics"]
    assert report["per_query"]["headline_mrr_at_10"] == [0.5, 1.0, 0.5]


def test_empty_candidate_lists_score_zero():
    stage = FirstStage("empty", {"q1": [], "q2": [], "q3": []}, top_k=4)
    report = evaluate_reranker(
        None, EVAL, stage, at_k=10, score_fn=lambda pairs: [len(d) for _, d in pairs],
    )
    assert report["metrics"] == {"ndcg_at_10": 0.0, "mrr_at_10": 0.0, "map": 0.0}
    assert report["first_stage"]["recall_at_top_k"] == 0.0
    assert report["first_stage"]["queries_with_a_relevant_candidate"] == 0
    # The upper bound adds each missed positive, which is then the only candidate.
    assert report["always_rerank_positives_true"]["ndcg_at_10"] == 1.0
    assert report["pairs_scored"] == 3


def test_pairs_longer_than_max_seq_length_are_truncated_and_reported(tiny_path):
    from sentence_transformers import CrossEncoder

    from aligntune.eval.metrics.reranking import truncation_report

    model = CrossEncoder(tiny_path, device="cpu")
    model.max_seq_length = 8
    long_doc = "apple red fruit sky blue grass green plant sun"
    pairs = [("red", "apple"), ("red", long_doc)]
    report = truncation_report(model, pairs)
    assert report["max_seq_length"] == 8 and report["truncated_share"] == 0.5
    # Past the limit, more text changes nothing: the model never sees it.
    scores = _scores(model, [("red", long_doc), ("red", long_doc + " yellow bright")])
    assert scores[0] == scores[1]
    model.max_seq_length = 64
    scores = _scores(model, [("red", long_doc), ("red", long_doc + " yellow bright")])
    assert scores[0] != scores[1]


def test_ranking_metrics_by_hand():
    metrics = ranking_metrics(["x", "a", "y", "b"], {"a": 1, "b": 1, "c": 1}, at_k=10)
    assert metrics["mrr"] == 0.5
    assert metrics["map"] == pytest.approx((1 / 2 + 2 / 4) / 3)
    ideal = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert metrics["ndcg"] == pytest.approx((1 / np.log2(3) + 1 / np.log2(5)) / ideal)
    assert ranking_metrics(["x"], {"a": 1}, at_k=10)["ndcg"] == 0.0


def test_first_stage_forms(tiny_path):
    with pytest.raises(ValueError, match="first_stage_name"):
        first_stage_candidates({"q1": ["d1"], "q2": ["d2"], "q3": ["d3"]}, EVAL, top_k=2)
    stage = first_stage_candidates(
        {"q1": ["d1", "d1", "d2", "d3"], "q2": ["d2"], "q3": ["d3"]}, EVAL, top_k=2, name="bm25",
    )
    assert stage.candidates["q1"] == ["d1", "d2"] and stage.name == "bm25"

    class Retriever:
        name = "toy"

        def top_k(self, query, k):
            return ["d1", "d2", "d3"][:k]

    assert first_stage_candidates(Retriever(), EVAL, top_k=2).candidates["q2"] == ["d1", "d2"]

    from sentence_transformers import SentenceTransformer, models

    word = models.Transformer(tiny_path)
    dense = SentenceTransformer(modules=[word, models.Pooling(word.get_word_embedding_dimension())],
                                device="cpu")
    stage = first_stage_candidates(dense, EVAL, top_k=3, name="tiny-dense")
    assert all(len(docs) == 3 for docs in stage.candidates.values())
    assert stage.details["kind"] == "dense bi-encoder"


def test_eval_rows_become_an_eval_set():
    rows = Dataset.from_dict({"query": ["a", "a", "b"], "positive": ["x", "y", "x"], "negative": ["z", "z", "w"]})
    eval_set = RerankingEvalSet.from_dataset(rows)
    assert len(eval_set.queries) == 2 and len(eval_set.corpus) == 4
    assert eval_set.qrels["q0"] == {"d0": 1.0, "d1": 1.0}


# -------------------------------------------------------------- data and config


def test_rerank_rows_normalise_listwise_and_pairwise():
    from aligntune.data.embedding import normalize_embedding_dataset

    listwise = normalize_embedding_dataset(Dataset.from_dict({
        "question": ["q"], "positive": ["p"], "negative_2": ["n2"], "negative_1": ["n1"],
    }), "rerank")
    assert listwise.column_names == ["query", "positive", "negative_1", "negative_2"]
    pairs = normalize_embedding_dataset(Dataset.from_dict({
        "query": ["q", "q"], "passage": ["p", "n"], "relevance": [1, 0.25],
    }), "rerank")
    assert pairs.column_names == ["query", "document", "label"] and pairs["label"] == [1.0, 0.25]
    with pytest.raises(ValueError, match="not both"):
        normalize_embedding_dataset(Dataset.from_dict({
            "query": ["q"], "positive": ["p"], "negative": ["n"], "negative_1": ["n1"],
        }), "rerank")


def _tiny_bi_encoder(tiny_path):
    from sentence_transformers import SentenceTransformer, models

    word = models.Transformer(tiny_path)
    return SentenceTransformer(modules=[word, models.Pooling(word.get_word_embedding_dimension())],
                               device="cpu")


def test_mining_several_negatives_and_one_unchanged(tiny_path):
    from aligntune.data.embedding import mine_embedding_hard_negatives

    model = _tiny_bi_encoder(tiny_path)
    pairs = Dataset.from_dict({"query": TRAIN["query"], "positive": TRAIN["positive"]})
    corpus = TRAIN["negative_1"] + TRAIN["negative_2"]
    one = mine_embedding_hard_negatives(pairs, model, corpus=corpus, batch_size=4, use_faiss=False)
    assert one.column_names == ["query", "positive", "negative"]
    many = mine_embedding_hard_negatives(
        pairs, model, corpus=corpus, num_negatives=3, batch_size=4, use_faiss=False,
    )
    assert many.column_names == ["query", "positive", "negative_1", "negative_2", "negative_3"]
    with pytest.raises(ValueError, match="positive integer"):
        mine_embedding_hard_negatives(pairs, model, num_negatives=0)
    with pytest.raises(ValueError, match="output_format"):
        mine_embedding_hard_negatives(pairs, model, output_format="n-tuple")


def test_reranker_config_defaults_and_dense_config_unchanged():
    config = EmbeddingConfig(modality="reranker")
    assert isinstance(config, RerankerConfig)
    assert (config.backend, config.task, config.loss, config.num_negatives, config.scale) == (
        "st", "rerank", "mnrl", 4, 10.0)
    assert config.model_id == "cross-encoder/ms-marco-MiniLM-L6-v2" and not config.use_lora
    dense = EmbeddingConfig()
    assert type(dense) is EmbeddingConfig and dense.backend == "unsloth"
    with pytest.raises(ValueError, match="only apply to retrieval"):
        EmbeddingConfig(task="similarity", loss="mnrl")
    with pytest.raises(ValueError, match="rerank"):
        EmbeddingConfig(modality="reranker", task="retrieval")
    with pytest.raises(ValueError, match="matryoshka"):
        EmbeddingConfig(modality="reranker", matryoshka_dims=(8,))
    with pytest.raises(ValueError, match="dense-retrieval options"):
        EmbeddingConfig(modality="reranker", negative_sampling="hard_negatives", hardness_strength=1)


def test_reranker_is_not_an_encoder(tiny_path, tmp_path):
    trainer = _trainer(tiny_path, tmp_path)
    with pytest.raises(TypeError, match="predict or rank"):
        trainer.encode_query(["x"])
    ranked = trainer.rank("red apple", ["sky", "apple red"])
    assert {row["corpus_id"] for row in ranked} == {0, 1}


def test_recipe_builds_a_valid_reranker_config():
    recipe = yaml.safe_load((ROOT / "recipes/configs/embedding/rerank.yaml").read_text(encoding="utf-8"))
    config = EmbeddingConfig(
        model_id=recipe["model"], modality=recipe["modality"], backend=recipe["backend"],
        task=recipe["task"], **recipe["training"],
    )
    assert isinstance(config, RerankerConfig) and config.loss == "mnrl"
    assert (ROOT / recipe["dataset"]).is_file()


def test_cli_dry_run_for_a_reranker():
    from typer.testing import CliRunner

    from aligntune.cli.finetune import app

    runner = CliRunner()
    base = ["cross-encoder/ms-marco-MiniLM-L6-v2", "examples/data/embedding/rerank.jsonl",
            "--method", "embedding", "--dry-run", "--embedding-modality", "reranker"]
    result = runner.invoke(app, base + ["--backend", "st", "--embedding-loss", "bce"])
    assert result.exit_code == 0, result.output
    assert "RerankerConfig" in result.output or "rerank" in result.output
    refused = runner.invoke(app, base + ["--backend", "unsloth"])
    assert refused.exit_code != 0 and "score head" in refused.output


def test_cli_trains_a_tiny_reranker(tiny_path, tmp_path):
    from typer.testing import CliRunner

    from aligntune.cli.finetune import app

    out = tmp_path / "cli-out"
    result = CliRunner().invoke(app, [
        tiny_path, str(ROOT / "examples/data/embedding/rerank.jsonl"), "--method", "embedding",
        "--embedding-modality", "reranker", "--backend", "st", "--max-steps", "1",
        "--batch-size", "2", "--max-length", "32", "--output-dir", str(out),
    ])
    assert result.exit_code == 0, result.output
    assert (out / "aligntune_embedding.json").is_file()
