"""Offline CPU coverage for embedding loss selection and training."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from aligntune.backends.unsloth.embedding.embedding import UnslothEmbeddingTrainer
from aligntune.core.embedding import EmbeddingConfig
from aligntune.core.embedding import losses as loss_module


def _tiny_model(root):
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
        BertModel(BertConfig(
            vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=32,
        )).save_pretrained(base)
    return SentenceTransformer(
        modules=[models.Transformer(str(base), max_seq_length=12), models.Pooling(16)]
    )


class EmbeddingLossSmoke(unittest.TestCase):
    def test_registry_has_all_text_tasks(self):
        self.assertEqual(loss_module.EmbeddingLossRegistry.list_registered(), (
            ("text", "class_aware"),
            ("text", "duplicate"),
            ("text", "retrieval"),
            ("text", "similarity"),
        ))

    def test_each_task_trains_one_matching_batch(self):
        from datasets import Dataset

        cases = {
            "retrieval": {
                "query": ["red apple", "blue sky", "green grass", "yellow sun"],
                "positive": ["apple fruit", "sky color", "grass plant", "sun bright"],
            },
            "similarity": {
                "sentence1": ["red apple", "blue sky", "green grass", "yellow sun"],
                "sentence2": ["apple fruit", "sky color", "grass plant", "sun bright"],
                "score": [0.9, 0.8, 0.7, 0.6],
            },
            "duplicate": {
                "sentence1": ["red apple", "blue sky", "green grass", "yellow sun"],
                "sentence2": ["apple red", "sky blue", "sun yellow", "grass green"],
                "label": [1, 1, 0, 0],
            },
            "class_aware": {
                "text": ["red apple", "apple fruit", "blue sky", "sky color"],
                "label": [0, 0, 1, 1],
            },
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for task, rows in cases.items():
                with self.subTest(task=task):
                    config = EmbeddingConfig(
                        task=task,
                        output_dir=str(root / task),
                        use_lora=False,
                        batch_size=4,
                        max_steps=1,
                        margin=0.5,
                        matryoshka_dims=(16, 8) if task == "retrieval" else (),
                        extra_training_args={"use_cpu": True, "disable_tqdm": True},
                    )
                    trainer = UnslothEmbeddingTrainer(config, model=_tiny_model(root))
                    trainer.prepare_data(Dataset.from_dict(rows))
                    result = trainer.train()
                    self.assertEqual(result.global_step, 1)

    def test_cached_mnrl_large_effective_batch(self):
        from datasets import Dataset
        from sentence_transformers.sentence_transformer import losses

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            queries = [f"red apple {index}" for index in range(16)]
            positives = [f"apple fruit {index}" for index in range(16)]
            config = EmbeddingConfig(
                task="retrieval",
                loss="cached_mnrl",
                output_dir=str(root / "cached"),
                use_lora=False,
                batch_size=16,
                cached_mini_batch_size=2,
                max_steps=1,
                extra_training_args={"use_cpu": True, "disable_tqdm": True},
            )
            trainer = UnslothEmbeddingTrainer(config, model=_tiny_model(root))
            trainer.prepare_data(Dataset.from_dict({"query": queries, "positive": positives}))
            selected = trainer.build_loss()
            self.assertIsInstance(selected, losses.CachedMultipleNegativesRankingLoss)
            result = trainer.train(loss=selected)
            self.assertEqual(result.global_step, 1)

    def test_config_rejects_invalid_loss_controls(self):
        with self.assertRaisesRegex(ValueError, "temperature"):
            EmbeddingConfig(temperature=0)
        with self.assertRaisesRegex(ValueError, "negative_sampling"):
            EmbeddingConfig(negative_sampling="random")
        with self.assertRaisesRegex(ValueError, "hardness_strength"):
            EmbeddingConfig(negative_sampling="hard_negatives", hardness_strength=0)

    def test_retrieval_rejects_batch_without_in_batch_negatives(self):
        with self.assertRaisesRegex(ValueError, "batch_size >= 2"):
            EmbeddingConfig(task="retrieval", batch_size=1)
        EmbeddingConfig(task="similarity", batch_size=1)

    def test_hard_negative_sampling_requires_negative_column(self):
        from datasets import Dataset

        config = EmbeddingConfig(negative_sampling="hard_negatives", hardness_strength=5.0)
        trainer = UnslothEmbeddingTrainer(config, model=object())
        pairs = {"query": ["red apple"], "positive": ["apple fruit"]}
        with self.assertRaisesRegex(ValueError, "hard-negative column"):
            trainer.prepare_data(Dataset.from_dict(pairs))
        trainer.prepare_data(Dataset.from_dict({**pairs, "negative": ["blue sky"]}))
        in_batch = UnslothEmbeddingTrainer(EmbeddingConfig(), model=object())
        in_batch.prepare_data(Dataset.from_dict(pairs))

    def test_retrieval_only_settings_rejected_for_other_tasks(self):
        cases = {
            "loss": {"loss": "cached_mnrl"},
            "negative_sampling": {
                "negative_sampling": "hard_negatives", "hardness_strength": 5.0
            },
            "hardness_strength": {"hardness_strength": 9.0},
            "cached_mini_batch_num_tokens": {"cached_mini_batch_num_tokens": 512},
        }
        for name, kwargs in cases.items():
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, f"{name}.*only apply to retrieval"):
                    EmbeddingConfig(task="duplicate", **kwargs)
        EmbeddingConfig(task="retrieval", loss="cached_mnrl", hardness_strength=9.0)

    def test_triplet_margin_is_separate_from_contrastive_margin(self):
        from sentence_transformers.sentence_transformer import losses

        self.assertEqual(EmbeddingConfig().triplet_margin, 0.5)
        with self.assertRaisesRegex(ValueError, "triplet_margin"):
            EmbeddingConfig(triplet_margin=0)
        with tempfile.TemporaryDirectory() as temp:
            model = _tiny_model(Path(temp))
            triplet = loss_module.build_embedding_loss(
                model, EmbeddingConfig(task="class_aware", margin=0.3, triplet_margin=4.0)
            )
            contrastive = loss_module.build_embedding_loss(
                model, EmbeddingConfig(task="duplicate", margin=0.3, triplet_margin=4.0)
            )
        self.assertIsInstance(triplet, losses.BatchHardTripletLoss)
        self.assertEqual(triplet.triplet_margin, 4.0)
        self.assertEqual(contrastive.margin, 0.3)

    def test_plain_contrastive_and_triplet_names_are_not_aliases(self):
        # ST has separate ContrastiveLoss and TripletLoss; these names must not
        # silently build the Online/BatchHard variants.
        with tempfile.TemporaryDirectory() as temp:
            model = _tiny_model(Path(temp))
            for task, name in (("duplicate", "contrastive"), ("class_aware", "triplet")):
                with self.subTest(name=name):
                    with self.assertRaisesRegex(ValueError, "loss must be"):
                        loss_module.build_embedding_loss(model, EmbeddingConfig(task=task, loss=name))

    def test_default_triplet_margin_is_met_by_separated_unit_vectors(self):
        import torch
        from sentence_transformers.sentence_transformer import losses, modules

        # Two classes on orthogonal unit vectors: d(a, p) = 0, d(a, n) = sqrt(2).
        embeddings = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        labels = torch.tensor([0, 0, 1, 1])
        with tempfile.TemporaryDirectory() as temp:
            model = _tiny_model(Path(temp))
            loss = loss_module.build_embedding_loss(model, EmbeddingConfig(task="class_aware"))
            self.assertEqual(float(loss.batch_hard_triplet_loss(labels, embeddings)), 0.0)
            # ST's default margin of 5 never reaches zero on unit vectors.
            old = losses.BatchHardTripletLoss(model, margin=5.0)
            self.assertGreater(float(old.batch_hard_triplet_loss(labels, embeddings)), 3.0)
            model.append(modules.Normalize())
            with self.assertRaisesRegex(ValueError, "at most 2"):
                loss_module.build_embedding_loss(
                    model, EmbeddingConfig(task="class_aware", triplet_margin=2.0)
                )

    def test_matryoshka_and_truncate_dims_checked_against_model(self):
        with tempfile.TemporaryDirectory() as temp:
            model = _tiny_model(Path(temp))
            loss = object()
            wrapped = loss_module.wrap_matryoshka_loss(model, loss, (4, 16, 8), 8)
            self.assertEqual(list(wrapped.matryoshka_dims), [16, 8, 4])
            self.assertIs(loss_module.wrap_matryoshka_loss(model, loss, (), 8), loss)
            bad = {
                "positive and unique": ((16, 8, 8), None),
                "model dimension 16": ((32, 16), None),
                "start at the model dimension": ((8, 4), None),
                "exceeds the model dimension": ((), 32),
                "one of matryoshka_dims": ((16, 8), 4),
            }
            for message, (dims, truncate_dim) in bad.items():
                with self.subTest(message=message):
                    with self.assertRaisesRegex(ValueError, message):
                        loss_module.wrap_matryoshka_loss(model, loss, dims, truncate_dim)

    def test_builder_key_error_is_not_misreported_as_missing_registration(self):
        key = ("test", "builder_error")

        def broken_builder(model, config):
            raise KeyError("bad builder input")

        loss_module.EmbeddingLossRegistry._builders[key] = broken_builder
        config = SimpleNamespace(
            modality="test", task="builder_error", matryoshka_dims=()
        )
        try:
            with self.assertRaisesRegex(KeyError, "bad builder input"):
                loss_module.EmbeddingLossRegistry.build(object(), config)
        finally:
            loss_module.EmbeddingLossRegistry._builders.pop(key)


if __name__ == "__main__":
    unittest.main()
