"""Offline CPU coverage for distillation from teacher scores."""

import json
import logging
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml
from datasets import Dataset

from aligntune.backends.unsloth.embedding.embedding import UnslothEmbeddingTrainer
from aligntune.core.embedding import EmbeddingConfig
from aligntune.core.embedding.distill import (
    DistillCombinedLoss,
    build_distill_loss,
    check_teacher_scores,
    resolve_kd_weight,
)
from aligntune.data.embedding import (
    TEACHER_SCORES_FILE,
    load_embedding_dataset,
    mine_embedding_hard_negatives,
    normalize_embedding_dataset,
    score_with_teacher,
    teacher_metadata,
)

ROOT = Path(__file__).resolve().parents[1]


def _tiny_model(root):
    """A 1-layer random BERT sentence model with a 16-word vocabulary (CPU)."""
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer import modules as models
    from transformers import BertConfig, BertModel, BertTokenizerFast

    base = root / "tiny-bert"
    if not base.exists():
        base.mkdir()
        vocab = [
            "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
            "red", "blue", "green", "yellow", "apple", "sky", "grass", "sun",
            "fruit", "color", "plant", "bright",
        ]
        (base / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
        BertTokenizerFast(vocab_file=str(base / "vocab.txt")).save_pretrained(base)
        torch.manual_seed(0)
        BertModel(BertConfig(
            vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=32,
        )).save_pretrained(base)
    return SentenceTransformer(
        modules=[models.Transformer(str(base), max_seq_length=12), models.Pooling(16)], device="cpu"
    )
TEACHER = "stub/teacher"

QUERIES = ["red apple", "blue sky", "green grass", "yellow sun"]
POSITIVES = ["apple fruit", "sky color", "grass plant", "sun bright"]
NEGATIVES_1 = ["sky color", "grass plant", "sun bright", "apple fruit"]
NEGATIVES_2 = ["grass plant", "sun bright", "apple fruit", "sky color"]


class StubTeacher:
    """A cross-encoder stand-in: score = shared words, minus a length term."""

    def __init__(self, fail_after=None):
        self.calls = 0
        self.pairs_scored = 0
        self.fail_after = fail_after
        self.activations = []

    def predict(self, pairs, batch_size=64, activation_fn=None, convert_to_numpy=True, show_progress_bar=False):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise RuntimeError("interrupted")
        self.calls += 1
        self.pairs_scored += len(pairs)
        self.activations.append(type(activation_fn).__name__)
        scores = [
            3.0 * len(set(q.split()) & set(d.replace("fruit", "apple").replace("color", "sky")
                                           .replace("plant", "grass").replace("bright", "sun").split()))
            - 0.1 * len(d)
            for q, d in pairs
        ]
        return np.asarray(scores, dtype=np.float32)


def _mined_rows(n=4, negatives=2):
    rows = {"query": QUERIES[:n], "positive": POSITIVES[:n]}
    for index, column in zip(range(1, negatives + 1), (NEGATIVES_1, NEGATIVES_2)):
        rows[f"negative_{index}"] = column[:n]
    return Dataset.from_dict(rows)


def _scored(n=4, negatives=2, teacher=TEACHER):
    return score_with_teacher(
        _mined_rows(n, negatives), StubTeacher(), teacher_id=teacher, num_negatives=negatives
    )


def _config(root, **overrides):
    options = dict(
        model_id="tiny-bert", output_dir=str(Path(root) / "out"), use_lora=False,
        loss="distill_combined", teacher_model=TEACHER, batch_size=4, max_steps=2,
        device="cpu", eval_baseline=False,
        extra_training_args={"logging_steps": 1, "disable_tqdm": True},
    )
    options.update(overrides)
    return EmbeddingConfig(**options)


class DistillConfigTests(unittest.TestCase):
    def test_distill_loss_needs_a_teacher_model(self):
        with self.assertRaisesRegex(ValueError, "teacher_model"):
            EmbeddingConfig(loss="distill_combined")

    def test_distill_loss_is_retrieval_only(self):
        with self.assertRaisesRegex(ValueError, "task must be 'retrieval'"):
            EmbeddingConfig(loss="distill_kl", task="similarity", teacher_model=TEACHER)

    def test_defaults_follow_tamber_and_kd_weight_undoes_st_factor(self):
        config = EmbeddingConfig(loss="distill_combined", teacher_model=TEACHER)
        self.assertEqual(
            (config.student_temperature, config.teacher_temperature,
             config.contrastive_temperature, config.contrastive_weight, config.teacher_mask_ratio),
            (0.05, 0.3, 0.01, 0.1, 0.6),
        )
        self.assertAlmostEqual(resolve_kd_weight(config), 400.0)
        config.kd_weight = 2.5
        self.assertEqual(resolve_kd_weight(config), 2.5)

    def test_reranker_margin_mse_is_unaffected(self):
        config = EmbeddingConfig(modality="reranker", loss="margin_mse")
        self.assertIsNone(config.distill_loss)

    def test_recipe_builds_a_valid_config(self):
        recipe = yaml.safe_load(
            (ROOT / "recipes/configs/embedding/retrieval_distill.yaml").read_text(encoding="utf-8")
        )
        config = EmbeddingConfig(model_id=recipe["model"], task=recipe["task"], **recipe["training"])
        self.assertEqual(config.distill_loss, "distill_combined")
        self.assertEqual(config.teacher_model, "BAAI/bge-reranker-v2-m3")


class TeacherScoringTests(unittest.TestCase):
    def test_scores_are_raw_logits_per_document_in_column_order(self):
        teacher = StubTeacher()
        scored = score_with_teacher(_mined_rows(), teacher, teacher_id=TEACHER, num_negatives=2)
        self.assertEqual(scored.column_names, ["query", "positive", "negative_1", "negative_2", "label"])
        self.assertEqual(set(teacher.activations), {"Identity"})
        expected = teacher.predict([(QUERIES[0], doc) for doc in (POSITIVES[0], NEGATIVES_1[0], NEGATIVES_2[0])])
        np.testing.assert_allclose(scored["label"][0], expected, rtol=1e-6)
        record = teacher_metadata(scored)
        self.assertEqual(
            {key: record[key] for key in ("teacher", "activation", "scale", "num_negatives", "rows")},
            {"teacher": TEACHER, "activation": "identity", "scale": "raw_logits", "num_negatives": 2, "rows": 4},
        )

    def test_needs_mined_negatives(self):
        rows = Dataset.from_dict({"query": QUERIES, "positive": POSITIVES})
        with self.assertRaisesRegex(ValueError, "mine_embedding_hard_negatives"):
            score_with_teacher(rows, StubTeacher(), teacher_id=TEACHER, num_negatives=2)

    def test_interrupted_scoring_resumes_without_rescoring_finished_rows(self):
        rows = _mined_rows()
        with tempfile.TemporaryDirectory() as root:
            first = StubTeacher(fail_after=1)
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                score_with_teacher(rows, first, teacher_id=TEACHER, num_negatives=2,
                                   cache_dir=root, rows_per_chunk=2)
            self.assertEqual(first.pairs_scored, 2 * 3)
            sidecar = json.loads((Path(root) / TEACHER_SCORES_FILE).read_text(encoding="utf-8"))
            self.assertFalse(sidecar["complete"])

            second = StubTeacher()
            scored = score_with_teacher(rows, second, teacher_id=TEACHER, num_negatives=2,
                                        cache_dir=root, rows_per_chunk=2)
            self.assertEqual(second.pairs_scored, 2 * 3)  # only the unfinished block
            self.assertEqual(scored["label"], _scored()["label"])
            sidecar = json.loads((Path(root) / TEACHER_SCORES_FILE).read_text(encoding="utf-8"))
            self.assertTrue(sidecar["complete"])

            third = StubTeacher()
            score_with_teacher(rows, third, teacher_id=TEACHER, num_negatives=2,
                               cache_dir=root, rows_per_chunk=2)
            self.assertEqual(third.calls, 0)

    def test_a_cache_for_another_teacher_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            score_with_teacher(_mined_rows(), StubTeacher(), teacher_id=TEACHER, num_negatives=2, cache_dir=root)
            with self.assertRaisesRegex(ValueError, "teacher"):
                score_with_teacher(_mined_rows(), StubTeacher(), teacher_id="other/teacher",
                                   num_negatives=2, cache_dir=root)

    def test_scored_jsonl_reloads_with_its_teacher_record(self):
        with tempfile.TemporaryDirectory() as root:
            score_with_teacher(_mined_rows(), StubTeacher(), teacher_id=TEACHER, num_negatives=2, cache_dir=root)
            loaded = load_embedding_dataset(str(Path(root) / "scored.jsonl"), "retrieval", teacher_scores=True)
            self.assertEqual(loaded.column_names, ["query", "positive", "negative_1", "negative_2", "label"])
            self.assertEqual(teacher_metadata(loaded)["teacher"], TEACHER)
            self.assertEqual(len(loaded["label"][0]), 3)


class DatasetValidationTests(unittest.TestCase):
    def test_label_of_wrong_width_is_refused_on_load(self):
        rows = _mined_rows().add_column("label", [[1.0, 0.0]] * 4)
        with self.assertRaisesRegex(ValueError, "Row 0: label must hold 3 teacher scores"):
            normalize_embedding_dataset(rows, "retrieval", teacher_scores=True)

    def test_retrieval_label_is_dropped_with_a_warning_by_default(self):
        rows = _mined_rows(negatives=1).rename_column("negative_1", "negative").add_column("label", [[1.0, 0.0]] * 4)
        with self.assertLogs("aligntune.data.embedding", logging.WARNING):
            normalized = normalize_embedding_dataset(rows, "retrieval")
        self.assertEqual(normalized.column_names, ["query", "positive", "negative"])

    def test_label_of_wrong_width_is_refused_by_prepare_data(self):
        rows = _mined_rows().add_column("label", [[1.0, 0.0]] * 4)
        with tempfile.TemporaryDirectory() as root:
            trainer = UnslothEmbeddingTrainer(_config(root), model=_tiny_model(Path(root)))
            with self.assertRaisesRegex(ValueError, "label holds 2 teacher scores"):
                trainer.prepare_data(rows)

    def test_scores_from_another_teacher_are_refused(self):
        with tempfile.TemporaryDirectory() as root:
            trainer = UnslothEmbeddingTrainer(_config(root, teacher_model="B"), model=_tiny_model(Path(root)))
            with self.assertRaisesRegex(ValueError, "scored by 'stub/teacher'"):
                trainer.prepare_data(_scored())

    def test_nan_deep_in_the_scores_is_refused_before_training(self):
        rows = 5001
        labels = [[1.0, 0.5, 0.0]] * rows
        labels[5000] = [1.0, float("nan"), 0.0]
        data = Dataset.from_dict({
            "query": ["q"] * rows, "positive": ["p"] * rows,
            "negative_1": ["n"] * rows, "negative_2": ["m"] * rows, "label": labels,
        })
        with tempfile.TemporaryDirectory() as root:
            trainer = UnslothEmbeddingTrainer(_config(root), model=_tiny_model(Path(root)))
            with self.assertRaisesRegex(ValueError, "Row 5000: teacher score 1 is nan"):
                trainer.prepare_data(data)

    def test_columns_out_of_label_order_are_refused(self):
        scored = _scored().select_columns(["query", "negative_1", "positive", "negative_2", "label"])
        with tempfile.TemporaryDirectory() as root:
            trainer = UnslothEmbeddingTrainer(_config(root), model=_tiny_model(Path(root)))
            with self.assertRaisesRegex(ValueError, "reads the text columns in order"):
                trainer.prepare_data(scored)

    def test_wide_rows_warn_about_softmax_underflow(self):
        labels = [[40.0, 0.0, -1.0]] * 4
        with self.assertLogs("aligntune.core.embedding.distill", logging.WARNING) as logs:
            stats = check_teacher_scores(labels, 3, teacher_temperature=0.3)
        self.assertEqual(stats["underflow_rows"], 4)
        self.assertIn("underflows", logs.output[0])

    def test_single_negative_mining_is_unchanged(self):
        from sentence_transformers.util import mine_hard_negatives

        pairs = Dataset.from_dict({"query": QUERIES, "positive": POSITIVES})
        with tempfile.TemporaryDirectory() as root:
            model = _tiny_model(Path(root))
            ours = mine_embedding_hard_negatives(pairs, model, query_prompt="", doc_prompt="", verbose=False)
            theirs = mine_hard_negatives(
                pairs, model, anchor_column_name="query", positive_column_name="positive",
                num_negatives=1, output_format="triplet", query_prompt="", corpus_prompt="", verbose=False,
            )
        self.assertEqual(ours.column_names, ["query", "positive", "negative"])
        self.assertEqual(ours.to_dict(), {"query": theirs["query"], "positive": theirs["positive"],
                                          "negative": theirs[theirs.column_names[2]]})


class DistillLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.batch, self.dim, self.docs = 4, 8, 3
        self.embeddings = [torch.randn(self.batch, self.dim, requires_grad=True) for _ in range(1 + self.docs)]
        self.labels = torch.tensor([
            [5.0, 4.5, -2.0],   # negative_1 nearly as good as the positive: masked
            [5.0, -1.0, -3.0],
            [2.0, 1.9, 1.8],    # both above 60% of the positive: masked
            [4.0, -4.0, -4.0],
        ])

    def _loss(self, **overrides):
        options = dict(student_temperature=0.05, teacher_temperature=0.3,
                       contrastive_temperature=0.01, contrastive_weight=0.1,
                       kd_weight=None, teacher_mask_ratio=0.6, score_bounds=(-4.0, 5.0))
        options.update(overrides)
        return DistillCombinedLoss(None, **options)

    def test_unmasked_infonce_equals_sentence_transformers_mnrl(self):
        from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss

        ours = self._loss(teacher_mask_ratio=None).masked_infonce(self.embeddings, self.labels)
        mnrl = MultipleNegativesRankingLoss(None, scale=100.0)
        theirs = mnrl.compute_loss_from_embeddings(self.embeddings, self.labels)
        self.assertAlmostEqual(float(ours), float(theirs), places=5)

    def test_mask_leaves_out_negatives_the_teacher_rates_close_to_the_positive(self):
        loss = self._loss()
        mask = loss.negative_mask(self.labels)
        self.assertEqual(mask.tolist(), [[True, False], [False, False], [True, True], [False, False]])
        # Equal to a softmax computed by hand without the masked entries.
        from sentence_transformers.util import cos_sim

        logits = cos_sim(self.embeddings[0], torch.cat(self.embeddings[1:])) / 0.01
        for row, negative in [(0, 0), (2, 0), (2, 1)]:
            logits[row, (negative + 1) * self.batch + row] = -math.inf
        expected = torch.nn.functional.cross_entropy(logits, torch.arange(self.batch))
        self.assertAlmostEqual(float(loss.masked_infonce(self.embeddings, self.labels)), float(expected), places=5)

    def test_combined_is_weighted_st_kl_plus_weighted_infonce(self):
        from sentence_transformers.sentence_transformer.losses import DistillKLDivLoss
        from sentence_transformers.util import pairwise_cos_sim

        loss = self._loss()
        total = loss.compute_loss_from_embeddings(self.embeddings, self.labels)
        kl = DistillKLDivLoss(None, similarity_fct=pairwise_cos_sim, student_temperature=0.05,
                              teacher_temperature=0.3).compute_loss_from_embeddings(self.embeddings, self.labels)
        nce = loss.masked_infonce(self.embeddings, self.labels)
        self.assertAlmostEqual(float(total), float(400.0 * kl + 0.1 * nce), places=3)
        means = loss.components.pop_means()
        self.assertAlmostEqual(means["distill_kl"], float(400.0 * kl), places=3)
        self.assertAlmostEqual(means["distill_infonce"], float(0.1 * nce), places=5)
        total.backward()
        self.assertTrue(all(emb.grad is not None for emb in self.embeddings))


class DistillTrainingTests(unittest.TestCase):
    def _train(self, root, **overrides):
        trainer = UnslothEmbeddingTrainer(_config(root, **overrides), model=_tiny_model(Path(root)))
        trainer.prepare_data(_scored())
        trainer.train()
        return trainer

    def test_each_distill_loss_trains_and_logs_its_terms(self):
        expected = {
            "distill_combined": {"distill_kl", "distill_infonce"},
            "distill_kl": {"distill_kl"},
            "margin_mse": {"margin_mse"},
        }
        for loss, terms in expected.items():
            with self.subTest(loss=loss), tempfile.TemporaryDirectory() as root:
                trainer = self._train(root, loss=loss)
                logged = [entry for entry in trainer.trainer.state.log_history if "loss" in entry]
                self.assertTrue(logged)
                self.assertTrue(terms.issubset(logged[0]), logged[0])
                self.assertTrue(all(math.isfinite(logged[0][term]) for term in terms))

    def test_combined_composes_with_matryoshka(self):
        with tempfile.TemporaryDirectory() as root:
            trainer = self._train(root, matryoshka_dims=(16, 8))
            self.assertEqual(type(trainer.trainer.loss).__name__, "MatryoshkaLoss")
            logged = [entry for entry in trainer.trainer.state.log_history if "loss" in entry][0]
            self.assertAlmostEqual(logged["distill_kl"] + logged["distill_infonce"], logged["loss"], places=3)

    def test_provenance_records_teacher_temperatures_and_weight(self):
        with tempfile.TemporaryDirectory() as root:
            trainer = self._train(root)
            exported = Path(trainer.export(str(Path(root) / "export")))
            provenance = json.loads((exported / "lexsi_provenance.json").read_text(encoding="utf-8"))
        distillation = provenance["params"]["distillation"]
        self.assertEqual(distillation["teacher"], TEACHER)
        self.assertEqual(distillation["teacher_record"]["activation"], "identity")
        self.assertEqual((distillation["student_temperature"], distillation["teacher_temperature"]), (0.05, 0.3))
        self.assertAlmostEqual(distillation["kd_weight"], 400.0)
        self.assertIn("teacher_model", [entry["kind"] for entry in provenance["inputs"]])


if __name__ == "__main__":
    unittest.main()
