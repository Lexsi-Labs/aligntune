"""Offline embedding dataset coverage with no Hub calls."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datasets import Dataset
from datasets import DatasetDict

from aligntune.data import embedding
from aligntune.data import fit_class_label_ids

FIXTURES = Path(__file__).resolve().parents[1] / "examples" / "data" / "embedding"


class EmbeddingDatasetSmoke(unittest.TestCase):
    def test_csv_retrieval_with_mapping_and_optional_negative(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pairs.csv"
            path.write_text(
                "question,passage,hard_negative,unused\n"
                "red fruit,red apple,blue sky,x\n"
                "blue sky,blue color,red apple,y\n",
                encoding="utf-8",
            )
            data = embedding.load_embedding_dataset(
                str(path), "retrieval",
                column_mapping={"question": "query", "passage": "positive"},
            )
            self.assertEqual(data.column_names, ["query", "positive", "negative"])
            self.assertEqual(data[0]["negative"], "blue sky")

    def test_json_similarity_and_duplicate(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pairs.jsonl"
            path.write_text(
                "\n".join(json.dumps(row) for row in [
                    {"text1": "a", "text2": "b", "score": 0.75, "label": 1},
                    {"text1": "c", "text2": "d", "score": 0.2, "label": 0},
                ]) + "\n", encoding="utf-8",
            )
            similar = embedding.load_embedding_dataset(str(path), "similarity")
            duplicate = embedding.load_embedding_dataset(str(path), "duplicate")
            self.assertEqual(similar.column_names, ["sentence1", "sentence2", "score"])
            self.assertEqual(similar[0]["score"], 0.75)
            self.assertEqual(duplicate.column_names, ["sentence1", "sentence2", "label"])
            self.assertEqual(duplicate[1]["label"], 0)

    def test_hf_route_and_category_encoding(self):
        source = Dataset.from_dict({
            "content": ["a", "b", "c", "d"],
            "category": ["pets", "pets", "finance", "travel"],
        })
        with patch.object(embedding.HFLoader, "load", return_value=source) as load:
            data = embedding.load_embedding_dataset("org/private-dataset", "class-aware")
        load.assert_called_once()
        self.assertEqual(data.column_names, ["text", "label"])
        self.assertEqual(data[0]["label"], data[1]["label"])
        self.assertEqual(sorted(set(data["label"])), [0, 1, 2])

        bad = Dataset.from_dict({"text": ["a"], "label": [None]})
        with self.assertRaisesRegex(ValueError, "non-null scalar"):
            embedding.normalize_embedding_dataset(bad, "class_aware")

        floats = Dataset.from_dict({"text": ["a", "b", "c"], "label": [1.0, 1.0, 2.0]})
        encoded = embedding.normalize_embedding_dataset(floats, "class_aware")
        self.assertEqual(encoded["label"], [1, 1, 2])  # integral floats keep their int ids

        fractional = Dataset.from_dict({"text": ["a", "b", "c"], "label": [1.5, 1.5, 0.5]})
        encoded = embedding.normalize_embedding_dataset(fractional, "class_aware")
        self.assertEqual(encoded["label"], [1, 1, 0])

    def test_category_ids_agree_across_splits(self):
        splits = DatasetDict({
            "train": Dataset.from_dict({"text": ["a", "b", "c"], "label": ["ant", "bee", "cat"]}),
            "test": Dataset.from_dict({"text": ["d", "e"], "label": ["cat", "dog"]}),
        })
        encoded = embedding.normalize_embedding_dataset(splits, "class_aware")
        train_ids = dict(zip(splits["train"]["label"], encoded["train"]["label"]))
        test_ids = dict(zip(splits["test"]["label"], encoded["test"]["label"]))
        self.assertEqual(train_ids["cat"], test_ids["cat"])
        self.assertEqual(len(set(train_ids.values()) | set(test_ids.values())), 4)

        ids = {"ant": 0, "bee": 1, "cat": 2}
        test = embedding.normalize_embedding_dataset(
            Dataset.from_dict({"text": ["x"], "label": ["cat"]}), "class_aware", label_ids=ids
        )
        self.assertEqual(test["label"], [2])
        with self.assertRaisesRegex(ValueError, "absent from label_ids"):
            embedding.normalize_embedding_dataset(splits["test"], "class_aware", label_ids=ids)

    def test_separate_loads_share_fitted_label_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = {}
            for name, labels in {"train": ["bee", "ant", "cat"], "eval": ["cat", "dog"]}.items():
                paths[name] = Path(temp) / f"{name}.jsonl"
                paths[name].write_text("".join(
                    json.dumps({"content": f"{name} {label}", "category": label}) + "\n"
                    for label in labels
                ), encoding="utf-8")
            raw = [Dataset.from_json(str(path)) for path in paths.values()]
            ids = fit_class_label_ids(*raw)
            self.assertEqual(ids, {"ant": 0, "bee": 1, "cat": 2, "dog": 3})
            train, held_out = (
                embedding.load_embedding_dataset(str(path), "class_aware", label_ids=ids)
                for path in paths.values()
            )
            self.assertEqual(train["label"], [1, 0, 2])
            self.assertEqual(held_out["label"], [2, 3])
            with self.assertRaisesRegex(ValueError, "absent from label_ids"):
                embedding.load_embedding_dataset(
                    str(paths["eval"]), "class_aware", label_ids=fit_class_label_ids(raw[0])
                )
        self.assertIsNone(fit_class_label_ids(Dataset.from_dict({"text": ["a"], "label": [3]})))

    @staticmethod
    def _int_and_float_splits():
        # 12 classes: repr order puts "10.0" before "2.0", so a separate
        # float encoding would scramble ids.
        ints = Dataset.from_dict({"text": [f"t{i}" for i in range(12)], "label": list(range(12))})
        floats = Dataset.from_dict({"text": [f"v{i}" for i in range(12)], "label": [float(i) for i in range(12)]})
        return ints, floats

    def test_int_and_integral_float_splits_share_ids(self):
        ints, floats = self._int_and_float_splits()
        result = embedding.normalize_embedding_dataset(
            DatasetDict(train=ints, validation=floats), "class_aware"
        )
        self.assertEqual(result["train"]["label"], list(range(12)))
        self.assertEqual(result["validation"]["label"], list(range(12)))

    def test_fit_label_ids_on_int_and_integral_float_labels(self):
        ints, floats = self._int_and_float_splits()
        self.assertIsNone(fit_class_label_ids(floats, ints))
        self.assertIsNone(fit_class_label_ids(ints, floats))
        self.assertIsNone(fit_class_label_ids(floats))
        alone = embedding.normalize_embedding_dataset(floats, "class_aware")
        self.assertEqual(alone["label"], list(range(12)))

    def test_bundled_fixtures_load(self):
        expected = {
            "retrieval": ["query", "positive", "negative"],
            "similarity": ["sentence1", "sentence2", "score"],
            "duplicate": ["sentence1", "sentence2", "label"],
            "class_aware": ["text", "label"],
        }
        for task, columns in expected.items():
            with self.subTest(task=task):
                data = embedding.load_embedding_dataset(str(FIXTURES / f"{task}.jsonl"), task)
                self.assertEqual(data.column_names, columns)
                self.assertGreater(len(data), 0)

    def test_bad_mapping_and_binary_label(self):
        data = Dataset.from_dict({"text1": ["a"], "text2": ["b"], "label": [2]})
        with self.assertRaisesRegex(ValueError, "duplicate label"):
            embedding.normalize_embedding_dataset(data, "duplicate")
        floats = Dataset.from_dict({"text1": ["a", "c"], "text2": ["b", "d"], "label": [1.0, 0.0]})
        self.assertEqual(embedding.normalize_embedding_dataset(floats, "duplicate")["label"], [1, 0])
        half = Dataset.from_dict({"text1": ["a"], "text2": ["b"], "label": [0.5]})
        with self.assertRaisesRegex(ValueError, "duplicate label"):
            embedding.normalize_embedding_dataset(half, "duplicate")
        with self.assertRaisesRegex(ValueError, "Mapped source column"):
            embedding.normalize_embedding_dataset(
                data, "duplicate", {"missing": "sentence1"}
            )
        with self.assertRaisesRegex(ValueError, "requires 'positive'"):
            embedding.normalize_embedding_dataset(
                Dataset.from_dict({"query": ["a"]}), "retrieval"
            )

    def test_each_task_collates_into_sentence_transformers_inputs(self):
        from sentence_transformers.sentence_transformer.data_collator import SentenceTransformerDataCollator

        collator = SentenceTransformerDataCollator(
            preprocess_fn=lambda inputs, prompt=None, task=None: {"input_ids": [len(text) for text in inputs]}
        )
        cases = {
            "retrieval": ({"query": ["a", "b"], "positive": ["c", "d"]},
                          {"query_input_ids", "positive_input_ids"}),
            "similarity": ({"sentence1": ["a", "b"], "sentence2": ["c", "d"], "score": [0.1, 0.9]},
                           {"sentence1_input_ids", "sentence2_input_ids", "label"}),
            "duplicate": ({"sentence1": ["a", "b"], "sentence2": ["c", "d"], "label": [1, 0]},
                          {"sentence1_input_ids", "sentence2_input_ids", "label"}),
            "class_aware": ({"text": ["a", "b"], "label": [4, 4]},
                            {"text_input_ids", "label"}),
        }
        for task, (source, keys) in cases.items():
            with self.subTest(task=task):
                data = embedding.normalize_embedding_dataset(Dataset.from_dict(source), task)
                batch = collator([data[0], data[1]])
                self.assertEqual(set(batch), keys)
                if "label" in batch:
                    self.assertEqual(batch["label"].shape[0], 2)

    def test_real_hard_negative_mining_on_local_tiny_model(self):
        from sentence_transformers import SentenceTransformer
        from sentence_transformers.sentence_transformer import modules as models
        from transformers import BertConfig, BertModel, BertTokenizerFast

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            vocab = [
                "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
                "red", "blue", "green", "yellow", "apple", "sky", "grass", "sun",
            ]
            (root / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
            BertTokenizerFast(vocab_file=str(root / "vocab.txt")).save_pretrained(root)
            BertModel(BertConfig(
                vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1,
                num_attention_heads=2, intermediate_size=64,
            )).save_pretrained(root)
            model = SentenceTransformer(
                modules=[models.Transformer(str(root), max_seq_length=16), models.Pooling(32)]
            )
            pairs = Dataset.from_dict({
                "query": ["red apple", "blue sky", "green grass", "yellow sun"],
                "positive": ["apple red", "sky blue", "grass green", "sun yellow"],
            })
            mined = embedding.mine_embedding_hard_negatives(
                pairs, model, batch_size=2, verbose=False
            )
            self.assertEqual(mined.column_names, ["query", "positive", "negative"])
            self.assertEqual(len(mined), 4)
            self.assertTrue(all(row["negative"] != row["positive"] for row in mined))

    def test_mining_rejects_fixed_mining_options(self):
        data = Dataset.from_dict({"query": ["q"], "positive": ["p"]})
        with self.assertRaisesRegex(ValueError, "output_format is fixed"):
            embedding.mine_embedding_hard_negatives(data, model=None, output_format="n-tuple")
        # num_negatives is an option since the reranker rows; it must be >= 1.
        with self.assertRaisesRegex(ValueError, "num_negatives must be a positive integer"):
            embedding.mine_embedding_hard_negatives(data, model=None, num_negatives=0)

    def test_hard_negative_mining_only_touches_train_split(self):
        train = Dataset.from_dict({
            "query": ["q1", "q2"], "positive": ["d1", "d2"]
        })
        validation = Dataset.from_dict({
            "query": ["held out"], "positive": ["eval document"]
        })
        mined_train = train.add_column("negative", ["d2", "d1"])
        with patch(
            "aligntune.data.embedding.mine_embedding_hard_negatives",
            wraps=embedding.mine_embedding_hard_negatives,
        ) as wrapped, patch(
            "sentence_transformers.util.mine_hard_negatives",
            return_value=mined_train,
        ) as miner:
            result = embedding.mine_embedding_hard_negatives(
                DatasetDict(train=train, validation=validation), object()
            )
        self.assertEqual(wrapped.call_count, 2)
        miner.assert_called_once()
        mined_on = miner.call_args.args[0]
        self.assertEqual(mined_on.to_dict(), train.to_dict())
        self.assertIsNone(miner.call_args.kwargs.get("corpus"))
        self.assertIn("negative", result["train"].column_names)
        self.assertNotIn("negative", result["validation"].column_names)

    def test_user_negatives_join_mining_corpus(self):
        train = Dataset.from_dict({
            "query": ["q1", "q2"], "positive": ["d1", "d2"], "negative": ["n1", "n1"],
        })
        mined = train.select_columns(["query", "positive"]).add_column("negative", ["d2", "n1"])
        with patch("sentence_transformers.util.mine_hard_negatives", return_value=mined) as miner:
            result = embedding.mine_embedding_hard_negatives(train, object(), corpus=["extra"])
        self.assertEqual(miner.call_args.args[0].column_names, ["query", "positive"])
        self.assertEqual(miner.call_args.kwargs["corpus"], ["extra", "n1"])
        self.assertEqual(result["negative"], ["d2", "n1"])

    def test_task_aliases_do_not_cross_semantics(self):
        retrieval = Dataset.from_dict({"anchor": ["q"], "document": ["d"]})
        normalized = embedding.normalize_embedding_dataset(retrieval, "retrieval")
        self.assertEqual(normalized.column_names, ["query", "positive"])
        similarity = Dataset.from_dict({"anchor": ["a"], "candidate": ["b"], "label": [0.5]})
        with self.assertRaisesRegex(ValueError, "requires 'sentence1'"):
            embedding.normalize_embedding_dataset(similarity, "similarity")


if __name__ == "__main__":
    unittest.main()
