"""Offline CPU coverage for the embedding trainer."""

import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from aligntune.backends.unsloth.embedding.embedding import UnslothEmbeddingTrainer
from aligntune.core.embedding import EmbeddingConfig
from aligntune.core.peft import lora as lora_module


class EmbeddingTrainerSmoke(unittest.TestCase):
    def test_retrieval_train_and_truncate_without_network(self):
        from datasets import Dataset
        from sentence_transformers import SentenceTransformer
        from sentence_transformers.sentence_transformer import modules as models
        from transformers import BertConfig, BertModel, BertTokenizerFast

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "tiny-bert"
            base.mkdir()
            vocab = [
                "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
                "red", "blue", "green", "apple", "fruit", "sky", "grass",
            ]
            (base / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(base / "vocab.txt"))
            tokenizer.save_pretrained(base)
            BertModel(
                BertConfig(
                    vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1,
                    num_attention_heads=2, intermediate_size=64,
                )
            ).save_pretrained(base)
            model = SentenceTransformer(
                modules=[models.Transformer(str(base), max_seq_length=16), models.Pooling(32)]
            )
            config = EmbeddingConfig(
                model_id=str(base), output_dir=str(root / "output"),
                max_seq_length=16, batch_size=2, max_steps=1, use_lora=False,
                truncate_dim=8, matryoshka_dims=(32, 8),
                query_prompt="query: ", doc_prompt="document: ",
                extra_training_args={"use_cpu": True, "disable_tqdm": True},
            )
            trainer = UnslothEmbeddingTrainer(config, model=model)
            trainer.prepare_data(Dataset.from_dict({
                "query": ["red apple", "blue sky", "green grass", "apple fruit"],
                "positive": ["apple fruit", "sky blue", "grass green", "red apple"],
            }))
            result = trainer.train()
            self.assertGreaterEqual(result.global_step, 1)
            self.assertEqual(trainer.trainer.args.prompts, {
                "query": "query: ", "positive": "document: ",
            })
            self.assertEqual(trainer.trainer.args.batch_sampler.value, "no_duplicates")
            self.assertEqual(trainer.encode_query("red apple").shape[-1], 8)
            self.assertEqual(trainer.encode_document("apple fruit").shape[-1], 8)
            report = trainer.evaluate(allow_train_eval=True)
            self.assertEqual(report["split"], "train")
            self.assertEqual(set(report["dimensions"]), {"32", "8"})
            self.assertGreaterEqual(report["run"]["training_time_seconds"], 0)
            self.assertIn("peak_gpu_vram_bytes", report["run"])

    def test_encode_after_bf16_training_matches_an_unwrapped_forward(self):
        # The Trainer wraps model.forward in bf16 autocast for mixed precision and
        # leaves the wrapper in place, so encode() after training ran in bf16 while a
        # reloaded export runs in full precision.
        import torch
        from datasets import Dataset
        from sentence_transformers import SentenceTransformer
        from sentence_transformers.sentence_transformer import modules as models
        from transformers import BertConfig, BertModel, BertTokenizerFast

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "tiny-bert"
            base.mkdir()
            vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "red", "blue", "apple", "sky"]
            (base / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
            BertTokenizerFast(vocab_file=str(base / "vocab.txt")).save_pretrained(base)
            torch.manual_seed(0)
            BertModel(
                BertConfig(
                    vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1,
                    num_attention_heads=2, intermediate_size=64,
                )
            ).save_pretrained(base)
            model = SentenceTransformer(
                modules=[models.Transformer(str(base), max_seq_length=16), models.Pooling(32)]
            )
            trainer = UnslothEmbeddingTrainer(
                EmbeddingConfig(
                    model_id=str(base), output_dir=str(root / "output"), max_seq_length=16,
                    batch_size=2, max_steps=2, use_lora=False, bf16=True,
                    query_prompt="query: ", doc_prompt="document: ",
                    extra_training_args={"use_cpu": True, "disable_tqdm": True},
                ),
                model=model,
            )
            trainer.prepare_data(Dataset.from_dict({
                "query": ["red apple", "blue sky", "red sky", "blue apple"],
                "positive": ["apple red", "sky blue", "sky red", "apple blue"],
            }))
            trainer.train()

            self.assertNotIn("_original_forward", vars(model))
            texts = ["red apple", "blue sky"]
            encoded = model.encode(texts, convert_to_tensor=True)
            with torch.no_grad():
                features = model.tokenize(texts)
                for module in model:
                    features = module(features)
            self.assertTrue(torch.equal(encoded.cpu(), features["sentence_embedding"].cpu()))

    def test_shared_lora_helper_selects_encoder_modules(self):
        import torch

        encoder = torch.nn.Module()
        encoder.q_proj = torch.nn.Linear(4, 4)
        encoder.v_proj = torch.nn.Linear(4, 4)
        wrapped = [SimpleNamespace(auto_model=encoder)]
        fast = SimpleNamespace(get_peft_model=Mock(return_value=wrapped))
        config = EmbeddingConfig(lora_r=4, lora_alpha=8)
        adapter = lora_module.LoraAdapter(SimpleNamespace(model=config))
        self.assertIs(adapter.apply_to_sentence_transformer(wrapped, fast), wrapped)
        self.assertEqual(fast.get_peft_model.call_args.kwargs["target_modules"], ["q_proj", "v_proj"])
        self.assertEqual(fast.get_peft_model.call_args.kwargs["task_type"], "FEATURE_EXTRACTION")

    def test_adapter_and_merged_export_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            model = Mock()
            model.prompts = {}
            trainer = UnslothEmbeddingTrainer(EmbeddingConfig(), model=model)
            adapter_path = trainer.export(str(Path(temp) / "adapter"))
            merged_path = trainer.export(str(Path(temp) / "merged"), merged=True)
            model.save_pretrained.assert_called_once_with(adapter_path)
            model.save_pretrained_merged.assert_called_once_with(merged_path)
            self.assertTrue(Path(adapter_path).is_dir())
            self.assertTrue(Path(merged_path).is_dir())

    def test_prompts_cover_every_supported_task(self):
        # EmbeddingGemma's config_sentence_transformers.json: STS and Classification.
        sts = "task: sentence similarity | query: "
        classification = "task: classification | query: "
        cases = {
            "retrieval": (
                ("query", "positive", "negative"),
                {"query": "query: ", "positive": "document: ", "negative": "document: "},
            ),
            "similarity": (
                ("sentence1", "sentence2", "score"),
                {"sentence1": sts, "sentence2": sts},
            ),
            "duplicate": (
                ("sentence1", "sentence2", "label"),
                {"sentence1": sts, "sentence2": sts},
            ),
            "class_aware": (("text", "label"), {"text": classification}),
        }
        for task, (columns, expected) in cases.items():
            model = Mock(prompts={})
            trainer = UnslothEmbeddingTrainer(
                EmbeddingConfig(task=task, query_prompt="query: ", doc_prompt="document: "),
                model=model,
            )
            trainer.train_dataset = SimpleNamespace(column_names=columns)
            self.assertEqual(trainer._training_prompts(), expected)
            trainer.prepare_model()
            # Evaluation can reuse the training prefix via prompt_name=<task>.
            self.assertEqual(model.prompts["query"], "query: ")
            self.assertEqual(model.prompts["document"], "document: ")
            self.assertEqual(model.prompts["similarity"], sts)
            self.assertEqual(model.prompts["duplicate"], sts)
            self.assertEqual(model.prompts["class_aware"], classification)

    def test_task_prompt_overrides(self):
        config = EmbeddingConfig(task="similarity", task_prompts={"similarity": "sts: "})
        trainer = UnslothEmbeddingTrainer(config, model=Mock(prompts={}))
        trainer.train_dataset = SimpleNamespace(column_names=("sentence1", "sentence2", "score"))
        self.assertEqual(trainer._training_prompts(), {"sentence1": "sts: ", "sentence2": "sts: "})
        self.assertEqual(config.task_prompt("class_aware"), "task: classification | query: ")
        with self.assertRaises(ValueError):
            EmbeddingConfig(task_prompts={"similarity": 3})

    def test_class_aware_batch_size_matches_group_by_label_sampler(self):
        for bad in (2, 5):
            with self.assertRaisesRegex(ValueError, "even batch_size >= 4"):
                EmbeddingConfig(task="class_aware", batch_size=bad)
        EmbeddingConfig(task="class_aware", batch_size=4)
        EmbeddingConfig(task="retrieval", batch_size=3)

    def test_training_args_use_task_batch_sampler(self):
        import sentence_transformers
        from sentence_transformers.sentence_transformer.training_args import BatchSamplers

        cases = {
            "retrieval": (("query", "positive"), BatchSamplers.NO_DUPLICATES),
            "class_aware": (("text", "label"), BatchSamplers.GROUP_BY_LABEL),
        }
        for task, (columns, sampler) in cases.items():
            trainer = UnslothEmbeddingTrainer(EmbeddingConfig(task=task), model=Mock(prompts={}))
            trainer.prepare_data(SimpleNamespace(column_names=columns))
            args_cls, trainer_cls = Mock(), Mock()
            with patch.object(sentence_transformers, "SentenceTransformerTrainingArguments", args_cls), \
                    patch.object(sentence_transformers, "SentenceTransformerTrainer", trainer_cls):
                trainer.train(loss=Mock())
            self.assertEqual(args_cls.call_args.kwargs["batch_sampler"], sampler)
            trainer_cls.return_value.train.assert_called_once()

    def test_export_settings_round_trip_into_load_export(self):
        import json

        import torch

        config = EmbeddingConfig(
            task="similarity", load_in_4bit=True, bf16=True, max_seq_length=256,
        )
        with tempfile.TemporaryDirectory() as temp:
            model = Mock(prompts={})
            trainer = UnslothEmbeddingTrainer(config, model=model)
            trainer.prepare_model()
            path = trainer.export(str(Path(temp) / "adapter"))
            settings_text = (Path(path) / "aligntune_embedding.json").read_text(encoding="utf-8")
            self.assertNotIn(temp, settings_text)
            settings = json.loads(settings_text)
            self.assertEqual(settings["max_seq_length"], 256)
            self.assertEqual(settings["prompts"]["similarity"], "task: sentence similarity | query: ")

            fast = Mock()
            fast.from_pretrained.side_effect = lambda *a, **k: Mock(prompts={})
            unsloth = types.ModuleType("unsloth")
            unsloth.FastSentenceTransformer = fast
            with patch.dict(sys.modules, {"unsloth": unsloth}):
                loaded = UnslothEmbeddingTrainer.load_export(path, device="cuda")
                UnslothEmbeddingTrainer.load_export(
                    path, device="cuda", max_seq_length=128, load_in_4bit=False
                )

        self.assertEqual(fast.from_pretrained.call_args_list[0].kwargs, {
            "load_in_4bit": True, "dtype": torch.bfloat16, "max_seq_length": 256,
            "pooling_mode": "mean", "for_inference": False, "load_in_16bit": False,
        })
        explicit = fast.from_pretrained.call_args_list[1].kwargs
        self.assertEqual(explicit["max_seq_length"], 128)
        self.assertEqual(explicit["for_inference"], False)
        self.assertEqual(explicit["load_in_16bit"], True)
        self.assertEqual(loaded.prompts["similarity"], "task: sentence similarity | query: ")

    def test_adapter_export_restores_trained_lora_weights(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from sentence_transformers import SentenceTransformer
        from sentence_transformers.sentence_transformer import modules as models
        from transformers import BertConfig, BertModel, BertTokenizerFast

        def encoder_attr(module):
            # Newer Sentence Transformers expose auto_model as a read-only property.
            prop = isinstance(getattr(type(module), "auto_model", None), property)
            return "model" if prop else "auto_model"

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "tiny-bert"
            base.mkdir()
            vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "red", "apple", "sky"]
            (base / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
            BertTokenizerFast(vocab_file=str(base / "vocab.txt")).save_pretrained(base)
            torch.manual_seed(0)
            BertModel(
                BertConfig(
                    vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1,
                    num_attention_heads=2, intermediate_size=64,
                )
            ).save_pretrained(base)
            SentenceTransformer(
                modules=[
                    models.Transformer(str(base), max_seq_length=16),
                    models.Pooling(32),
                    models.Dense(32, 16),
                ]
            ).save(str(base))

            def load_base(*args, **kwargs):
                return SentenceTransformer(str(base))

            trained = load_base()
            module = trained[0]
            attr = encoder_attr(module)
            lora = get_peft_model(
                getattr(module, attr),
                LoraConfig(r=2, target_modules=["query", "value"], task_type="FEATURE_EXTRACTION"),
            )
            with torch.no_grad():
                for name, parameter in lora.named_parameters():
                    if "lora_B" in name:
                        parameter.normal_(std=0.5)
                trained[2].linear.weight.normal_(std=0.5)
            setattr(module, attr, lora)
            texts = ["red apple", "sky"]
            expected = trained.encode(texts, convert_to_numpy=True)
            destination = root / "adapter"
            trained.save(str(destination))
            self.assertTrue((destination / "adapter_config.json").is_file())

            fast = Mock()
            fast.from_pretrained.side_effect = load_base
            unsloth = types.ModuleType("unsloth")
            unsloth.FastSentenceTransformer = fast
            with patch.dict(sys.modules, {"unsloth": unsloth}):
                loaded = UnslothEmbeddingTrainer.load_export(
                    str(destination), device="cuda", load_in_4bit=False
                )

            fast.from_pretrained.assert_called_once_with(
                str(base), for_inference=False, load_in_4bit=False, load_in_16bit=True
            )
            # Recent transformers maps this BERT adapter either way; the GPU failure was a
            # headless Gemma3TextModel, so also pin the PEFT-wrapped reload path.
            from peft import PeftModel

            self.assertIsInstance(getattr(loaded[0], attr), PeftModel)
            base_vectors = load_base().encode(texts, convert_to_numpy=True)
            self.assertFalse(torch.allclose(torch.tensor(base_vectors), torch.tensor(expected)))
            actual = loaded.encode(texts, convert_to_numpy=True)
            self.assertTrue(torch.allclose(torch.tensor(actual), torch.tensor(expected), atol=1e-5))

    def test_reload_uses_training_load_path_not_inference_path(self):
        # Unsloth's for_inference path drops 4-bit and resets max_seq_length,
        # so reloads must mirror prepare_model for 4-bit and 16-bit exports.
        fast = Mock()
        unsloth = types.ModuleType("unsloth")
        unsloth.FastSentenceTransformer = fast
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, {"unsloth": unsloth}):
            UnslothEmbeddingTrainer.load_export(temp, device="cuda", load_in_4bit=True)
            UnslothEmbeddingTrainer.load_export(temp, device="cuda", max_seq_length=256)
        self.assertEqual(
            fast.from_pretrained.call_args_list[0].kwargs,
            {"for_inference": False, "load_in_4bit": True, "load_in_16bit": False},
        )
        self.assertEqual(
            fast.from_pretrained.call_args_list[1].kwargs,
            {"for_inference": False, "load_in_16bit": True, "max_seq_length": 256},
        )

    def test_cli_loads_local_jsonl_without_hub_lookup(self):
        from aligntune.cli.finetune import _load_embedding_source

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pairs.jsonl"
            path.write_text(
                '{"query": "red fruit", "positive": "apple"}\n'
                '{"query": "blue thing", "positive": "sky"}\n',
                encoding="utf-8",
            )
            dataset = _load_embedding_source(str(path), "validation")
            self.assertEqual(dataset.num_rows, 2)
            self.assertEqual(set(dataset.column_names), {"query", "positive"})


class EmbeddingCliTests(unittest.TestCase):
    def _invoke(self, *extra):
        from typer.testing import CliRunner

        from aligntune.cli import finetune as cli

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        rows = '{"query": "red fruit", "positive": "apple"}\n{"query": "blue", "positive": "sky"}\n'
        (root / "train.jsonl").write_text(rows, encoding="utf-8")
        (root / "eval.jsonl").write_text(rows, encoding="utf-8")
        out = root / "out"
        trainer = Mock()
        trainer.export.return_value = str(out)
        factory = Mock(return_value=trainer)
        with patch.object(cli, "create_embedding_trainer", factory):
            result = CliRunner().invoke(cli.app, [
                "some/model", str(root / "train.jsonl"), "--method", "embedding",
                "-o", str(out), *[a.replace("{root}", str(root)) for a in extra],
            ])
        return result, factory, trainer, out

    def test_embedding_cli_trains_and_exports_with_embedding_defaults(self):
        result, factory, trainer, out = self._invoke(
            "--precision", "bf16", "--eval-split", "{root}/eval.jsonl"
        )
        self.assertEqual(result.exit_code, 0, result.output)
        config = factory.call_args.kwargs["config"]
        self.assertEqual(config.model_id, "some/model")
        self.assertEqual(config.output_dir, str(out))
        self.assertTrue(config.bf16)
        # Generic SFT defaults (1000 steps, 512 tokens, 0.1 dropout, 5e-5) are not forwarded.
        self.assertEqual(config.max_steps, -1)
        self.assertEqual(config.max_seq_length, 1024)
        self.assertEqual(config.lora_dropout, 0.0)
        self.assertEqual(config.learning_rate, 2e-5)
        train_data, eval_data = trainer.prepare_data.call_args.args
        self.assertEqual(train_data.num_rows, 2)
        self.assertEqual(eval_data.num_rows, 2)
        trainer.train.assert_called_once_with()
        trainer.export.assert_called_once_with(str(out))
        self.assertIn("Model saved", result.output)

    def test_embedding_cli_names_unsloth_only_when_the_user_did(self):
        result, factory, _, _ = self._invoke()
        self.assertEqual(result.exit_code, 0, result.output)
        config = factory.call_args.kwargs["config"]
        self.assertEqual(config.backend, "unsloth")
        self.assertFalse(config.backend_explicit)  # CPU/MPS: plain Sentence Transformers with a warning
        result, factory, _, _ = self._invoke("--backend", "unsloth")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertTrue(factory.call_args.kwargs["config"].backend_explicit)

    def test_embedding_cli_forwards_explicit_options(self):
        result, factory, _, _ = self._invoke(
            "--max-steps", "5", "--max-length", "128", "--lora-dropout", "0.2", "--precision", "fp32"
        )
        self.assertEqual(result.exit_code, 0, result.output)
        config = factory.call_args.kwargs["config"]
        self.assertEqual((config.max_steps, config.max_seq_length, config.lora_dropout), (5, 128, 0.2))
        self.assertFalse(config.bf16)

    def test_embedding_cli_rejects_fp16_and_other_backends(self):
        for args, message in ((("--precision", "fp16"), "float16"), (("--backend", "trl"), "unsloth")):
            result, factory, trainer, _ = self._invoke(*args)
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn(message, result.output)
            factory.assert_not_called()
            self.assertNotIn("Model saved", result.output)

    def test_embedding_cli_does_not_claim_save_when_training_fails(self):
        from typer.testing import CliRunner

        from aligntune.cli import finetune as cli

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train.jsonl"
            path.write_text('{"query": "a", "positive": "b"}\n', encoding="utf-8")
            trainer = Mock()
            trainer.train.side_effect = RuntimeError("boom")
            with patch.object(cli, "create_embedding_trainer", Mock(return_value=trainer)):
                result = CliRunner().invoke(
                    cli.app, ["m", str(path), "--method", "embedding", "-o", temp]
                )
        self.assertEqual(result.exit_code, 1)
        trainer.export.assert_not_called()
        self.assertNotIn("Model saved", result.output)



def _tiny_bert(root: Path, *, sentence_transformers_config: bool = True) -> str:
    """A tiny local BERT, saved as a SentenceTransformer unless told otherwise."""
    import torch
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer import modules as models
    from transformers import BertConfig, BertModel, BertTokenizerFast

    base = root / "tiny-bert"
    base.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "red", "blue", "apple", "sky"]
    (base / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    BertTokenizerFast(vocab_file=str(base / "vocab.txt")).save_pretrained(base)
    torch.manual_seed(0)
    BertModel(
        BertConfig(
            vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=64,
        )
    ).save_pretrained(base)
    if sentence_transformers_config:
        SentenceTransformer(
            modules=[models.Transformer(str(base), max_seq_length=16), models.Pooling(32)],
            device="cpu",
        ).save(str(base))
    return str(base)


class EmbeddingDeviceTests(unittest.TestCase):
    """Training without Unsloth on mps/cpu (CPU-only; mps is mocked)."""

    def test_device_auto_selection(self):
        import torch

        from aligntune.backends.unsloth.embedding.embedding import resolve_device

        cases = ((True, True, "cuda"), (False, True, "mps"), (False, False, "cpu"))
        for cuda, mps, expected in cases:
            with patch.object(torch.cuda, "is_available", return_value=cuda), \
                    patch.object(torch.backends.mps, "is_available", return_value=mps):
                self.assertEqual(resolve_device(None), expected)
                self.assertEqual(resolve_device("cpu"), "cpu")
        with self.assertRaisesRegex(ValueError, "device must be"):
            EmbeddingConfig(device="tpu")

    def test_plain_loader_with_and_without_lora_never_imports_unsloth(self):
        from sentence_transformers import SentenceTransformer

        from aligntune.backends.unsloth.embedding import embedding

        with tempfile.TemporaryDirectory() as temp:
            base = _tiny_bert(Path(temp))
            for use_lora in (False, True):
                config = EmbeddingConfig(
                    model_id=base, device="cpu", use_lora=use_lora, max_seq_length=12,
                    lora_r=4, lora_alpha=8, lora_target_modules=["query", "value"],
                )
                with patch.object(embedding, "_fast_sentence_transformer") as fast:
                    model = UnslothEmbeddingTrainer(config).prepare_model()
                fast.assert_not_called()
                self.assertIsInstance(model, SentenceTransformer)
                self.assertEqual(model.device.type, "cpu")
                self.assertEqual(model.max_seq_length, 12)
                self.assertEqual(model.prompts["query"], config.query_prompt)
                trainable = [n for n, p in model.named_parameters() if p.requires_grad]
                if use_lora:
                    self.assertTrue(trainable)
                    self.assertTrue(all("lora_" in name for name in trainable))
                    self.assertEqual(model[0].auto_model.peft_config["default"].r, 4)
                else:
                    self.assertFalse(any("lora_" in name for name in trainable))

    def test_st_backend_routes_text_to_plain_sentence_transformers_even_on_cuda(self):
        from sentence_transformers import SentenceTransformer

        from aligntune.backends.st.embedding import SentenceTransformerEmbeddingTrainer
        from aligntune.backends.unsloth.embedding import embedding
        from aligntune.core.backend_factory import create_embedding_trainer

        with tempfile.TemporaryDirectory() as temp:
            base = _tiny_bert(Path(temp))
            trainer = create_embedding_trainer(
                backend="st", task="retrieval", model_id=base, use_lora=False,
                device="cuda", max_seq_length=12,
            )
            self.assertIs(type(trainer), SentenceTransformerEmbeddingTrainer)
            self.assertNotIn("unsloth", trainer.export_dependencies)
            loaded = Mock(spec=SentenceTransformer)
            with patch.object(embedding, "_fast_sentence_transformer") as fast, \
                    patch.object(embedding, "_load_plain", return_value=loaded) as plain:
                self.assertIs(trainer._load_model(), loaded)
            fast.assert_not_called()
            plain.assert_called_once()

    def test_plain_loader_applies_pooling_when_repo_has_no_sentence_transformers_config(self):
        with tempfile.TemporaryDirectory() as temp:
            base = _tiny_bert(Path(temp), sentence_transformers_config=False)
            model = UnslothEmbeddingTrainer(EmbeddingConfig(
                model_id=base, device="cpu", use_lora=False, pooling="cls", max_seq_length=16,
            )).prepare_model()
        self.assertEqual(model[1].pooling_mode, "cls")
        self.assertEqual(type(model[2]).__name__, "Normalize")

    def test_4bit_is_refused_without_cuda(self):
        import torch

        for device in ("cpu", "mps"):
            with self.assertRaisesRegex(ValueError, "load_in_4bit needs CUDA"):
                EmbeddingConfig(device=device, load_in_4bit=True)
        # Auto-selected mps is refused when the model is loaded.
        with patch.object(torch.cuda, "is_available", return_value=False), \
                patch.object(torch.backends.mps, "is_available", return_value=True):
            with self.assertRaisesRegex(ValueError, "load_in_4bit needs Unsloth"):
                UnslothEmbeddingTrainer(EmbeddingConfig(load_in_4bit=True)).prepare_model()

    def test_load_export_falls_back_to_plain_sentence_transformer(self):
        import numpy as np
        import torch

        texts = ["red apple", "blue sky"]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = _tiny_bert(root)
            for use_lora in (True, False):
                trainer = UnslothEmbeddingTrainer(EmbeddingConfig(
                    model_id=base, device="cpu", use_lora=use_lora, max_seq_length=16,
                    lora_r=4, lora_target_modules=["query", "value"],
                ))
                model = trainer.prepare_model()
                with torch.no_grad():  # stand in for training
                    for name, parameter in model.named_parameters():
                        if "lora_B" in name or not use_lora:
                            parameter.add_(torch.randn_like(parameter) * 0.1)
                expected = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
                path = trainer.export(str(root / f"export-{use_lora}"))
                self.assertEqual((Path(path) / "adapter_config.json").is_file(), use_lora)
                loaded = UnslothEmbeddingTrainer.load_export(path, device="cpu")
                actual = loaded.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
                self.assertGreaterEqual(float(np.min((expected * actual).sum(1))), 0.9999)
                self.assertEqual(loaded.max_seq_length, 16)
                self.assertEqual(loaded.prompts["query"], trainer.config.query_prompt)
            # A 4-bit export cannot be reloaded in 4-bit without Unsloth.
            settings = Path(path) / "aligntune_embedding.json"
            settings.write_text('{"load_in_4bit": true}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "4-bit"):
                UnslothEmbeddingTrainer.load_export(path, device="cpu")
            UnslothEmbeddingTrainer.load_export(path, device="cpu", load_in_4bit=False)

    def test_mps_training_buckets_padding_and_empties_cache(self):
        import sentence_transformers

        from aligntune.backends.unsloth.embedding.embedding import MpsEmptyCacheCallback

        class FakeModel(list):
            device = "mps:0"
            prompts: dict = {}

        encoder = SimpleNamespace(processing_kwargs={})
        model = FakeModel([encoder])
        trainer = UnslothEmbeddingTrainer(
            EmbeddingConfig(max_seq_length=256, mps_empty_cache_steps=10), model=model
        )
        trainer.prepare_data(SimpleNamespace(column_names=("query", "positive")))
        seen = {}

        def build_trainer(**kwargs):
            seen["padding"] = encoder.processing_kwargs
            seen["callbacks"] = kwargs["callbacks"]
            return Mock()

        with patch.object(sentence_transformers, "SentenceTransformerTrainingArguments", Mock()), \
                patch.object(sentence_transformers, "SentenceTransformerTrainer", build_trainer):
            trainer.train(loss=Mock())
        self.assertEqual(seen["padding"], {"text": {"pad_to_multiple_of": 64}})
        self.assertEqual(encoder.processing_kwargs, {})  # not saved into exports
        callback = next(c for c in seen["callbacks"] if isinstance(c, MpsEmptyCacheCallback))
        self.assertEqual(callback.every, 10)
        with patch("torch.mps.empty_cache") as empty:
            for step in (5, 10, 20):
                callback.on_step_end(None, SimpleNamespace(global_step=step), None)
        self.assertEqual(empty.call_count, 2)
        with self.assertRaisesRegex(ValueError, "divisor"):
            EmbeddingConfig(max_seq_length=256, pad_to_multiple_of=100)


if __name__ == "__main__":
    unittest.main()
