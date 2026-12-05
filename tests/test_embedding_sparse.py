"""Offline CPU tests for sparse (SPLADE-style) retrieval training."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml
from datasets import Dataset

from aligntune.core.backend_factory import BackendFactory, TrainingType, create_embedding_trainer
from aligntune.core.embedding import EmbeddingConfig, SparseEmbeddingConfig
from aligntune.core.embedding.losses import EmbeddingLossRegistry, build_embedding_loss
from aligntune.eval.metrics.sparse_embedding import (
    POSTING_BYTES,
    evaluate_sparse_embedding,
    sparse_retrieval_metrics,
    sparsity_metrics,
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
}
EVAL = {
    "query": ["red fruit", "blue color", "yellow bright", "green"],
    "positive": ["apple red", "blue sky color", "sun bright", "grass plant"],
}


@pytest.fixture(autouse=True)
def _restore_registries():
    """Sparse registrations happen lazily; undo them so other test files see
    the registries exactly as they left them."""
    losses = dict(EmbeddingLossRegistry._builders)
    backends = dict(BackendFactory._embedding_backends)
    yield
    EmbeddingLossRegistry._builders.clear()
    EmbeddingLossRegistry._builders.update(losses)
    BackendFactory._embedding_backends.clear()
    BackendFactory._embedding_backends.update(backends)


def _save_tokenizer(base):
    from transformers import BertTokenizerFast

    (base / "vocab.txt").write_text("\n".join(VOCAB) + "\n", encoding="utf-8")
    # transformers 5.x: BertTokenizerFast(vocab_file=...) keeps only the special
    # tokens, so every word was [UNK] and scores tied; pass the vocab as a dict.
    BertTokenizerFast(vocab={w: i for i, w in enumerate(VOCAB)}).save_pretrained(base)


@pytest.fixture(scope="module")
def splade_path(tmp_path_factory):
    """A tiny random BERT masked LM; SparseEncoder adds SpladePooling(max)."""
    from transformers import BertConfig, BertForMaskedLM

    base = tmp_path_factory.mktemp("tiny-splade")
    _save_tokenizer(base)
    torch.manual_seed(0)
    BertForMaskedLM(BertConfig(
        vocab_size=len(VOCAB), hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32,
    )).save_pretrained(base)
    return str(base)


@pytest.fixture(scope="module")
def distil_path(tmp_path_factory):
    """A tiny random DistilBERT masked LM (q_lin/k_lin/v_lin layer names)."""
    from transformers import DistilBertConfig, DistilBertForMaskedLM

    base = tmp_path_factory.mktemp("tiny-distil")
    _save_tokenizer(base)
    torch.manual_seed(0)
    DistilBertForMaskedLM(DistilBertConfig(
        vocab_size=len(VOCAB), dim=16, hidden_dim=32, n_layers=1, n_heads=2,
    )).save_pretrained(base)
    return str(base)


@pytest.fixture(scope="module")
def plain_bert_path(tmp_path_factory):
    """A tiny BertModel (no masked-LM head): Sentence Transformers would make it CSR."""
    from transformers import BertConfig, BertModel

    base = tmp_path_factory.mktemp("tiny-bert")
    _save_tokenizer(base)
    BertModel(BertConfig(
        vocab_size=len(VOCAB), hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32,
    )).save_pretrained(base)
    return str(base)


def _config(tmp_path, model_id, **overrides):
    options = dict(
        modality="sparse", backend="st", task="retrieval",
        model_id=model_id, output_dir=str(tmp_path / "out"), device="cpu",
        max_seq_length=12, batch_size=4, max_steps=2, learning_rate=1e-3,
    )
    options.update(overrides)
    return EmbeddingConfig(**options)


def _trainer(config):
    from aligntune.backends.st.embedding import SparseEmbeddingTrainer

    return SparseEmbeddingTrainer(config)


def _dense(vectors):
    return vectors.to_dense() if vectors.is_sparse else vectors


# --- Configuration ------------------------------------------------------------


def test_interface_config_builds_a_sparse_config_with_sparse_defaults():
    config = EmbeddingConfig(
        modality="sparse", backend="st", task="retrieval",
        model_id="distilbert/distilbert-base-uncased", use_lora=False,
        sparse_head="splade", query_regularizer_weight=5e-5,
        document_regularizer_weight=3e-5, regularizer_warmup_ratio=1 / 3,
        max_active_dims=None,
    )
    assert isinstance(config, SparseEmbeddingConfig) and isinstance(config, EmbeddingConfig)
    default = EmbeddingConfig(modality="sparse")
    assert (default.model_id, default.backend, default.task) == (
        "distilbert/distilbert-base-uncased", "st", "retrieval"
    )
    assert default.use_lora is False and default.temperature == 1.0
    assert (default.query_prompt, default.doc_prompt) == ("", "")
    assert default.regularizer_warmup_ratio == pytest.approx(1 / 3)
    # Text configs are unchanged and do not accept the sparse fields.
    text = EmbeddingConfig()
    assert type(text) is EmbeddingConfig and text.model_id == "google/embeddinggemma-300m"
    assert not hasattr(text, "sparse_head")
    with pytest.raises(TypeError):
        EmbeddingConfig(sparse_head="splade")


def test_matryoshka_truncate_and_other_dense_only_settings_are_refused():
    with pytest.raises(ValueError, match="matryoshka_dims and truncate_dim"):
        EmbeddingConfig(modality="sparse", matryoshka_dims=(128,))
    with pytest.raises(ValueError, match="matryoshka_dims and truncate_dim"):
        EmbeddingConfig(modality="sparse", truncate_dim=128)
    with pytest.raises(ValueError, match="Unsloth has no sparse"):
        EmbeddingConfig(modality="sparse", backend="unsloth")
    with pytest.raises(ValueError, match="load_in_4bit"):
        EmbeddingConfig(modality="sparse", load_in_4bit=True, use_lora=True)
    with pytest.raises(ValueError, match="retrieval"):
        EmbeddingConfig(modality="sparse", task="similarity")
    with pytest.raises(ValueError, match="sparse_head"):
        EmbeddingConfig(modality="sparse", sparse_head="dense")
    with pytest.raises(ValueError, match="regularizer_warmup_ratio"):
        EmbeddingConfig(modality="sparse", regularizer_warmup_ratio=1.5)
    with pytest.raises(ValueError, match=">= 0"):
        EmbeddingConfig(modality="sparse", document_regularizer_weight=-1.0)
    with pytest.raises(ValueError, match="max_active_dims"):
        EmbeddingConfig(modality="sparse", max_active_dims=0)
    assert EmbeddingConfig(modality="sparse", backend="sentence_transformers").backend == "st"


def test_factory_routes_sparse_and_leaves_dense_unchanged(splade_path, tmp_path):
    from aligntune.backends.st.embedding import SparseEmbeddingTrainer
    from aligntune.backends.unsloth.embedding.embedding import UnslothEmbeddingTrainer

    sparse = create_embedding_trainer(
        modality="sparse", backend="st", task="retrieval", model_id=splade_path,
        output_dir=str(tmp_path), device="cpu",
    )
    assert type(sparse) is SparseEmbeddingTrainer
    key = (TrainingType.EMBEDDING, "sparse", "st", "retrieval")
    assert BackendFactory._embedding_backends[key] is SparseEmbeddingTrainer
    defaulted = create_embedding_trainer(modality="sparse")
    assert defaulted.config.model_id == "distilbert/distilbert-base-uncased"

    dense = create_embedding_trainer(output_dir=str(tmp_path))
    assert type(dense) is UnslothEmbeddingTrainer and type(dense.config) is EmbeddingConfig
    assert (dense.config.backend, dense.config.model_id) == ("unsloth", "google/embeddinggemma-300m")

    from_dict = create_embedding_trainer(config={"modality": "sparse", "model_id": splade_path})
    assert isinstance(from_dict.config, SparseEmbeddingConfig)
    with pytest.raises(TypeError, match="sparse config"):
        SparseEmbeddingTrainer(EmbeddingConfig())


def test_sparse_loss_registers_lazily_and_builds_splade_loss(splade_path, tmp_path):
    from sentence_transformers.sparse_encoder.losses import (
        SparseMultipleNegativesRankingLoss,
        SpladeLoss,
    )

    import aligntune.backends.st.embedding.sparse  # noqa: F401 - import alone registers nothing

    assert ("sparse", "retrieval") not in EmbeddingLossRegistry.list_registered()
    trainer = _trainer(_config(
        tmp_path, splade_path, temperature=0.5,
        query_regularizer_weight=1e-3, document_regularizer_weight=2e-3,
    ))
    loss = trainer.build_loss()
    assert ("sparse", "retrieval") in EmbeddingLossRegistry.list_registered()
    assert loss is not build_embedding_loss(trainer.prepare_model(), trainer.config)
    assert isinstance(loss, SpladeLoss)
    assert isinstance(loss.loss, SparseMultipleNegativesRankingLoss)
    assert loss.loss.scale == 2.0
    assert (loss.query_regularizer_weight, loss.document_regularizer_weight) == (1e-3, 2e-3)


# --- Base-model checks ----------------------------------------------------------


def test_embeddinggemma_is_refused_and_the_error_names_the_architecture(tmp_path):
    """Read from config.json only (mocked here, so the test runs offline)."""
    from aligntune.core.embedding import sparse

    trainer = _trainer(EmbeddingConfig(
        modality="sparse", model_id="google/embeddinggemma-300m", output_dir=str(tmp_path),
    ))
    with patch.object(sparse, "base_architectures", return_value=["Gemma3TextModel"]), \
            patch("sentence_transformers.SparseEncoder") as load:
        with pytest.raises(ValueError, match="Gemma3TextModel") as error:
            trainer.prepare_model()
    load.assert_not_called()
    assert "CSR" in str(error.value) and "sparse_head='csr'" in str(error.value)


def test_a_base_without_masked_lm_head_is_refused_unless_csr_is_asked_for(
    plain_bert_path, tmp_path
):
    with pytest.raises(ValueError, match="BertModel"):
        _trainer(_config(tmp_path, plain_bert_path)).prepare_model()
    model = _trainer(_config(tmp_path, plain_bert_path, sparse_head="csr")).prepare_model()
    assert "SparseAutoEncoder" in [type(module).__name__ for module in model]


def test_a_supplied_dense_or_csr_model_is_rejected(plain_bert_path, tmp_path):
    from sentence_transformers import SentenceTransformer, SparseEncoder
    from sentence_transformers.sentence_transformer import modules

    from aligntune.backends.st.embedding import SparseEmbeddingTrainer

    dense = SentenceTransformer(modules=[modules.Transformer(plain_bert_path), modules.Pooling(16)])
    with pytest.raises(TypeError, match="modality='text'"):
        SparseEmbeddingTrainer(_config(tmp_path, plain_bert_path), model=dense)
    csr = SparseEncoder(plain_bert_path, device="cpu")
    with pytest.raises(ValueError, match="not SPLADE"):
        SparseEmbeddingTrainer(_config(tmp_path, plain_bert_path), model=csr)


# --- Training and the report ------------------------------------------------------


def test_training_then_evaluate_reports_active_dims_and_hand_computed_dot_scores(
    splade_path, tmp_path
):
    trainer = _trainer(_config(tmp_path, splade_path, regularizer_warmup_ratio=0.5))
    model = trainer.prepare_model()
    before = [p.detach().clone() for p in model.parameters()]
    trainer.prepare_data(Dataset.from_dict(TRAIN), Dataset.from_dict(EVAL))
    result = trainer.train()

    assert result.global_step == 2 and np.isfinite(result.training_loss)
    assert type(trainer.trainer).__name__ == "SparseEncoderTrainer"
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    schedulers = [c for c in trainer.trainer.callback_handler.callbacks
                  if type(c).__name__ == "SpladeRegularizerWeightSchedulerCallback"]
    assert len(schedulers) == 1 and schedulers[0].warmup_ratio == 0.5

    report = trainer.evaluate()
    metrics = report["dimensions"]["full"]
    for name in ("query_active_dims", "document_active_dims", "sparsity_ratio",
                 "query_empty_vectors", "document_empty_vectors", "ndcg_at_10"):
        assert name in metrics
    assert 0 < metrics["document_active_dims"] <= len(VOCAB)
    assert report["modality"] == "sparse" and report["split"] == "eval"

    # The ranking equals one built from a hand-computed dot product.
    queries = _dense(trainer.encode_query(EVAL["query"])).numpy().astype(np.float64)
    documents = _dense(trainer.encode_document(EVAL["positive"])).numpy().astype(np.float64)
    scores = queries @ documents.T
    # Rank 1 needs a strictly higher score: a tie ranks the relevant document last.
    by_hand = [1.0 if row[i] > np.delete(row, i).max() else 0.0
               for i, row in enumerate(scores)]
    assert report["per_query"]["full"]["recall_at_1"] == by_hand
    pair = trainer.model.similarity(
        trainer.encode_query(EVAL["query"][:1]), trainer.encode_document(EVAL["positive"][:1])
    )
    assert float(_dense(pair)[0, 0]) == pytest.approx(scores[0, 0], rel=1e-5, abs=1e-6)

    comparison = trainer.comparison_report()
    assert "ndcg_at_10" in comparison["delta"]["full"]
    assert len(comparison["per_query"]["before"]["full"]["ndcg_at_10"]) == len(EVAL["query"])


def test_full_export_records_provenance_and_reloads_to_the_same_vectors(splade_path, tmp_path):
    from aligntune.backends.st.embedding import SparseEmbeddingTrainer

    trainer = _trainer(_config(
        tmp_path, splade_path, query_prompt="q: ", doc_prompt="d: ", max_active_dims=6,
    ))
    trainer.prepare_data(Dataset.from_dict(TRAIN))
    trainer.train()
    with pytest.raises(ValueError, match="merged=True does not apply"):
        trainer.export(str(tmp_path / "merged"), merged=True)
    assert not (tmp_path / "merged").exists()
    path = trainer.export(str(tmp_path / "full"))
    settings = json.loads((tmp_path / "full" / "aligntune_embedding.json").read_text())
    assert settings["modality"] == "sparse" and settings["max_active_dims"] == 6
    assert settings["sparse_head"] == "splade"
    provenance = json.loads((tmp_path / "full" / "lexsi_provenance.json").read_text())
    text = json.dumps(provenance)
    assert str(tmp_path) not in text and tmp_path.as_posix() not in text
    assert provenance["params"]["loss_class"] == "SpladeLoss"
    assert provenance["params"]["modality"] == "sparse"
    dependencies = provenance["params"]["dependencies"]
    assert dependencies["sentence-transformers"] and "unsloth" not in dependencies

    reloaded = SparseEmbeddingTrainer.load_export(path, device="cpu")
    assert reloaded.prompts["query"] == "q: " and reloaded.max_active_dims == 6
    texts = EVAL["positive"] + EVAL["query"]
    for encode in ("encode_query", "encode_document"):
        trained = _dense(getattr(trainer, encode)(texts))
        again = _dense(getattr(reloaded, encode)(texts, max_active_dims=6))
        assert float((trained - again).abs().max()) < 1e-5
    assert int((trained != 0).sum(dim=1).max()) <= 6
    (tmp_path / "full" / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="LoRA adapter"):
        SparseEmbeddingTrainer.load_export(path, device="cpu")
    (tmp_path / "full" / "adapter_config.json").unlink()
    (tmp_path / "full" / "aligntune_embedding.json").write_text(json.dumps({"modality": "text"}))
    with pytest.raises(ValueError, match="not a sparse export"):
        SparseEmbeddingTrainer.load_export(path, device="cpu")
    # A dense export's settings file has no modality key at all.
    dense_settings = {"dtype": "float32", "pooling_mode": "mean", "task": "retrieval", "prompts": {}}
    (tmp_path / "full" / "aligntune_embedding.json").write_text(json.dumps(dense_settings))
    with pytest.raises(ValueError, match="not a sparse export"):
        SparseEmbeddingTrainer.load_export(path, device="cpu")
    # Without a settings file (e.g. a published checkpoint) the folder loads as it is.
    # Sentence Transformers 6.x also saves max_active_dims in the model's own config
    # (5.7 does not), so the loaded value is whatever the checkpoint carries.
    from sentence_transformers import SparseEncoder

    (tmp_path / "full" / "aligntune_embedding.json").unlink()
    as_saved = SparseEncoder(path, device="cpu").max_active_dims
    assert SparseEmbeddingTrainer.load_export(path, device="cpu").max_active_dims == as_saved
    # A folder saved without max_active_dims loads with none.
    assert SparseEmbeddingTrainer.load_export(splade_path, device="cpu").max_active_dims is None


def test_serving_export_refuses_sparse_before_writing_anything(splade_path, tmp_path):
    from aligntune.core.export.embedding import (
        SERVING_TARGETS,
        UnsupportedServingTarget,
        check_serving_compatibility,
        detect_model_type,
    )

    trainer = _trainer(_config(tmp_path, splade_path))
    trainer.prepare_data(Dataset.from_dict(TRAIN))
    for target in SERVING_TARGETS:
        with pytest.raises(UnsupportedServingTarget, match="sparse"):
            trainer.export_serving(str(tmp_path / "serve"), target, verify=False)
    assert not (tmp_path / "serve").exists()
    # The folder-level check agrees on a real sparse export.
    path = trainer.export(str(tmp_path / "full"))
    assert detect_model_type(path) == "sparse"
    for target in SERVING_TARGETS:
        with pytest.raises(UnsupportedServingTarget):
            check_serving_compatibility(path, target)


def test_use_lora_is_refused_for_sparse_training():
    """Test 3 failed (LoRA far below full fine-tuning), so the plan's rule
    applies: a clear error when use_lora=True."""
    with pytest.raises(ValueError, match="use_lora=True is not supported for sparse"):
        EmbeddingConfig(modality="sparse", use_lora=True)
    with pytest.raises(ValueError, match="use_lora=True is not supported for sparse"):
        create_embedding_trainer(modality="sparse", use_lora=True)


def test_lora_targets_resolve_to_q_k_v_lin_on_a_distilbert_sparse_encoder(distil_path):
    """Acceptance: with no lora_target_modules, DistilBERT's targets resolve."""
    from types import SimpleNamespace

    from sentence_transformers import SparseEncoder

    from aligntune.core.peft.factory import PEFTFactory

    model = SparseEncoder(distil_path, device="cpu")
    settings = SimpleNamespace(lora_r=4, lora_alpha=8, lora_dropout=0.0, lora_target_modules=None,
                               use_rslora=False)
    adapter = PEFTFactory.get_adapter(SimpleNamespace(model=settings))
    model = adapter.apply_to_sentence_transformer(model, None)
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    for layer in ("q_lin", "k_lin", "v_lin"):
        assert any(f"{layer}.lora_A" in name for name in trainable), layer
    assert not any("vocab" in name for name in trainable)


def test_lora_without_known_targets_names_lora_target_modules(tmp_path):
    from types import SimpleNamespace

    from aligntune.core.peft.factory import PEFTFactory

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj_in = torch.nn.Linear(2, 2)

    model = [SimpleNamespace(auto_model=Encoder())]
    settings = SimpleNamespace(lora_r=4, lora_alpha=8, lora_dropout=0.0, lora_target_modules=None)
    adapter = PEFTFactory.get_adapter(SimpleNamespace(model=settings))
    with pytest.raises(ValueError, match="lora_target_modules"):
        adapter.apply_to_sentence_transformer(model, None)


def test_csr_head_trains_with_csr_loss(plain_bert_path, tmp_path):
    trainer = _trainer(_config(tmp_path, plain_bert_path, sparse_head="csr", max_active_dims=8))
    trainer.prepare_data(Dataset.from_dict(TRAIN))
    result = trainer.train()
    assert type(trainer.trainer.loss).__name__ == "CSRLoss" and np.isfinite(result.training_loss)
    assert _dense(trainer.encode_document(EVAL["positive"])).ne(0).sum(dim=1).max() <= 8


def test_cpu_run_never_imports_unsloth(splade_path, tmp_path):
    """Requirement: CPU (and MPS) training without importing Unsloth."""
    script = f"""
import sys
from datasets import Dataset
from aligntune.core.backend_factory import create_embedding_trainer
trainer = create_embedding_trainer(modality="sparse", backend="st", model_id={splade_path!r},
    output_dir={str(tmp_path / 'run')!r}, device="cpu", max_seq_length=12, batch_size=4, max_steps=1)
trainer.prepare_data(Dataset.from_dict({TRAIN!r}))
trainer.train()
assert not any(name == "unsloth" or name.startswith("unsloth.") for name in sys.modules), "unsloth imported"
print("ok")
"""
    # utf-8: importing aligntune prints non-ASCII marks, which a Windows console codepage rejects.
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), HF_HUB_OFFLINE="1", WANDB_DISABLED="true",
               PYTHONIOENCODING="utf-8")
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                            env=env, cwd=str(tmp_path), timeout=600)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().endswith("ok")


def test_mps_device_is_passed_through_without_unsloth(splade_path, tmp_path):
    from aligntune.backends.st.embedding import sparse

    with patch.object(sparse, "load_sparse_encoder", wraps=sparse.load_sparse_encoder) as load:
        trainer = _trainer(_config(tmp_path, splade_path, device="cpu"))
        trainer.prepare_model()
    assert load.call_args.args[1] == "cpu"
    if torch.backends.mps.is_available():  # pragma: no cover - only on Apple silicon
        model = _trainer(_config(tmp_path, splade_path, device="mps")).prepare_model()
        assert model.device.type == "mps"


# --- Metrics -----------------------------------------------------------------------


class FakeSparseModel:
    similarity_fn_name = "dot"

    def __init__(self, vectors):
        self.vectors = vectors

    def encode_query(self, texts, **kwargs):
        return torch.tensor([self.vectors[t] for t in texts], dtype=torch.float32).to_sparse()

    encode_document = encode_query


def test_sparse_metrics_and_sparsity_on_known_vectors():
    vectors = {
        "q0": [1, 0, 0, 0], "q1": [0, 1, 0, 0], "q2": [0, 0, 0, 0],
        "d0": [2, 0, 0, 0], "d1": [0, 0, 3, 0], "d2": [0, 1, 0, 1],
    }
    dataset = Dataset.from_dict({"query": ["q0", "q1", "q2"], "positive": ["d0", "d1", "d2"]})
    with pytest.warns(UserWarning, match="1 of 3 queries encode to an all-zero"):
        report = evaluate_sparse_embedding(FakeSparseModel(vectors), dataset)
    metrics = report["dimensions"]["full"]
    # q0 ranks d0 first. q1 overlaps only d2, so its d1 ties with d0 at 0 and
    # ranks below it (relevant last on ties); q2 is empty and scores everything 0.
    assert report["per_query"]["full"]["recall_at_1"] == [1.0, 0.0, 0.0]
    assert metrics["mrr_at_10"] == pytest.approx((1 + 1 / 3 + 1 / 3) / 3)
    assert metrics["query_active_dims"] == pytest.approx(2 / 3)
    assert metrics["document_active_dims"] == pytest.approx(4 / 3)
    assert metrics["sparsity_ratio"] == pytest.approx(1 - (6 / 6) / 4)
    assert metrics["query_empty_vectors"] == 1 and metrics["document_empty_vectors"] == 0
    assert metrics["estimated_index_bytes"] == 4 * POSTING_BYTES
    assert metrics["document_sparsity_ratio"] == pytest.approx(1 - (4 / 3) / 4)

    dense = sparsity_metrics(torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 2.0], [1.0, 1.0]]))
    assert dense["document_active_dims"] == 1.5
    per_query = sparse_retrieval_metrics(
        torch.eye(2), torch.eye(2), [{0}, {0}], similarity="cosine"
    )
    assert per_query["recall_at_1"].tolist() == [1.0, 0.0]


def test_ties_rank_relevant_documents_last_so_an_empty_query_is_not_inflated():
    # Positives come first in the corpus (it is built in query order), so with
    # corpus-order ties the all-zero q0 would rank its d0 first.
    vectors = {"q0": [0, 0], "q1": [0, 1], "d0": [1, 0], "d1": [0, 1], "n": [1, 0]}
    dataset = Dataset.from_dict(
        {"query": ["q0", "q1"], "positive": ["d0", "d1"], "negative": ["n", "n"]}
    )
    with pytest.warns(UserWarning, match="queries encode to an all-zero"):
        report = evaluate_sparse_embedding(FakeSparseModel(vectors), dataset)
    per_query = report["per_query"]["full"]
    assert per_query["recall_at_1"] == [0.0, 1.0]
    assert per_query["mrr_at_10"] == [pytest.approx(1 / 3), 1.0]
    # Deterministic: the same inputs give the same ranking.
    again = evaluate_sparse_embedding(FakeSparseModel(vectors), dataset)["per_query"]["full"]
    assert again == per_query


def test_empty_documents_are_counted_and_warned_about():
    vectors = {"q": [1, 0], "d": [1, 0], "e": [0, 0]}
    dataset = Dataset.from_dict({"query": ["q"], "positive": ["d"], "negative": ["e"]})
    with pytest.warns(UserWarning, match="all-zero"):
        report = evaluate_sparse_embedding(FakeSparseModel(vectors), dataset)
    assert report["dimensions"]["full"]["document_empty_vectors"] == 1


def test_sparse_scoring_never_densifies_the_document_matrix():
    documents = torch.eye(5).to_sparse()
    queries = torch.eye(5)[:2].to_sparse()
    real_mm = torch.sparse.mm
    with patch.object(torch.sparse, "mm", side_effect=real_mm) as mm:
        per_query = sparse_retrieval_metrics(queries, documents, [{0}, {1}])
    # The documents go into a sparse x dense product as a sparse matrix.
    assert mm.call_count == 1 and mm.call_args.args[0].is_sparse
    assert mm.call_args.args[0].shape == (5, 5)
    assert per_query["recall_at_1"].tolist() == [1.0, 1.0]


def test_sparse_queries_are_scored_in_blocks_and_cosine_keeps_vectors_sparse():
    torch.manual_seed(0)
    # 150 queries span three 64-query blocks; each matches its own document.
    documents = (torch.eye(150) * torch.rand(150, 1) * 3 + 0.01 * torch.rand(150, 150)).to_sparse()
    queries = torch.eye(150).to_sparse()
    relevant = [{i} for i in range(150)]
    sparse_dot = sparse_retrieval_metrics(queries, documents, relevant)
    dense_dot = sparse_retrieval_metrics(queries.to_dense(), documents.to_dense(), relevant)
    assert sparse_dot["recall_at_1"].tolist() == dense_dot["recall_at_1"].tolist() == [1.0] * 150

    from aligntune.eval.metrics.sparse_embedding import _unit

    unit = _unit(documents)
    assert unit.is_sparse
    expected = documents.to_dense() / documents.to_dense().norm(dim=1, keepdim=True)
    assert torch.allclose(unit.to_dense(), expected, atol=1e-6)
    sparse_cos = sparse_retrieval_metrics(queries, documents, relevant, similarity="cosine")
    dense_cos = sparse_retrieval_metrics(
        queries.to_dense(), documents.to_dense(), relevant, similarity="cosine"
    )
    for name in sparse_cos:
        assert np.allclose(sparse_cos[name], dense_cos[name])


def test_evaluate_embedding_routes_sparse_encoders_to_dot_product(splade_path):
    from sentence_transformers import SparseEncoder

    from aligntune.eval.metrics.embedding import evaluate_embedding

    model = SparseEncoder(splade_path, device="cpu")
    report = evaluate_embedding(model, Dataset.from_dict(EVAL), "retrieval")
    assert report["modality"] == "sparse" and "document_active_dims" in report["dimensions"]["full"]
    with pytest.raises(ValueError, match="sparse"):
        evaluate_embedding(model, Dataset.from_dict(EVAL), "retrieval", dimensions=(8,))


def test_headline_matches_sentence_transformers_sparse_ir_evaluator(splade_path):
    from sentence_transformers import SparseEncoder
    from sentence_transformers.sparse_encoder.evaluation import (
        SparseInformationRetrievalEvaluator,
    )

    model = SparseEncoder(splade_path, device="cpu")
    # A fresh MLM gives near-identical vectors (many score ties, which the two
    # evaluators break differently); spread the weights.
    torch.manual_seed(1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 1.0)
    dataset = Dataset.from_dict({"query": TRAIN["query"], "positive": TRAIN["positive"]})
    ours = evaluate_sparse_embedding(model, dataset)["dimensions"]["full"]
    corpus = {str(i): text for i, text in enumerate(dict.fromkeys(TRAIN["positive"]))}
    ids = {text: key for key, text in corpus.items()}
    queries = {str(i): q for i, q in enumerate(TRAIN["query"])}
    relevant = {str(i): {ids[p]} for i, p in enumerate(TRAIN["positive"])}
    evaluator = SparseInformationRetrievalEvaluator(
        queries=queries, corpus=corpus, relevant_docs=relevant, name="x",
        ndcg_at_k=[10], mrr_at_k=[10], accuracy_at_k=[1], precision_recall_at_k=[1, 10],
        write_csv=False,
    )
    theirs = evaluator(model)
    # This tiny model still ties a lot (only two distinct document vectors).
    # Sentence Transformers breaks ties by corpus order, which here puts the
    # first queries' positives on top; ours ranks a tied relevant document last,
    # so it can only score lower, never higher.
    assert ours["ndcg_at_10"] <= theirs["x_dot_ndcg@10"] + 1e-6
    assert ours["mrr_at_10"] <= theirs["x_dot_mrr@10"] + 1e-6
    assert ours["recall_at_1"] <= theirs["x_dot_recall@1"] + 1e-6
    assert ours["query_active_dims"] == pytest.approx(theirs["x_query_active_dims"], abs=1e-4)


# --- CLI and recipe -----------------------------------------------------------------


def test_recipe_builds_a_valid_sparse_config():
    recipe = yaml.safe_load(
        (ROOT / "recipes" / "configs" / "embedding" / "sparse_retrieval.yaml").read_text(encoding="utf-8")
    )
    config = EmbeddingConfig(
        model_id=recipe["model"], modality=recipe["modality"], backend=recipe["backend"],
        task=recipe["task"], **recipe["training"],
    )
    assert isinstance(config, SparseEmbeddingConfig)
    assert config.model_id == "distilbert/distilbert-base-uncased"
    assert (ROOT / recipe["dataset"]).is_file()


def test_cli_dry_run_accepts_the_st_backend_for_sparse():
    from typer.testing import CliRunner

    from aligntune.cli.finetune import app

    runner = CliRunner()
    base = ["distilbert/distilbert-base-uncased", "examples/data/embedding/retrieval.jsonl",
            "--method", "embedding", "--dry-run"]
    result = runner.invoke(app, base + ["--embedding-modality", "sparse", "--backend", "st"])
    assert result.exit_code == 0, result.output
    assert "sparse_head" in result.output and "splade" in result.output
    refused = runner.invoke(app, base + ["--embedding-modality", "sparse", "--backend", "unsloth"])
    assert refused.exit_code != 0 and "sparse uses" in " ".join(refused.output.split())
