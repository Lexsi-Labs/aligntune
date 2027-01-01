"""Classification trainers name the label column, so Trainer keeps it for heads that hide `labels`.

Some heads (for example Qwen3_5ForSequenceClassification) take `labels` only through **kwargs. Trainer reads
label names from the forward signature, finds none and drops the column, so every step fails with "The model
did not return a loss from the inputs". The trainers set ``label_names=["labels"]``.

Author: Pratinav Seth (Lexsi Labs, AI Safety).
"""
from pathlib import Path
from types import SimpleNamespace

import pytest
from datasets import Dataset

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    "src/aligntune/backends/trl/sft/sft_classification.py",
    "src/aligntune/backends/trl/sft/sft_token_classification.py",
    "src/aligntune/backends/trl/sft/Classification_trainer.py",
    "src/aligntune/backends/unsloth/sft/sft_classification.py",
    "src/aligntune/backends/unsloth/sft/sft_token_classification.py",
]


def test_text_classification_keeps_labels_when_forward_hides_them(tmp_path):
    transformers = pytest.importorskip("transformers")
    from aligntune.backends.trl.sft.sft_classification import TextClassificationTrainer

    class HiddenLabels(transformers.BertForSequenceClassification):
        def forward(self, input_ids=None, attention_mask=None, **kwargs):
            return super().forward(input_ids=input_ids, attention_mask=attention_mask, **kwargs)

    data = Dataset.from_dict({"input_ids": [[1, 2], [3, 4]], "attention_mask": [[1, 1], [1, 1]], "labels": [0, 1]})
    trainer = TextClassificationTrainer.__new__(TextClassificationTrainer)
    trainer.model = HiddenLabels(transformers.BertConfig(
        vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, num_labels=2))
    trainer.tokenizer = SimpleNamespace(pad_token="[PAD]", pad_token_id=0)
    trainer.train_dataset = trainer.eval_dataset = data
    trainer.config = SimpleNamespace(
        logging=SimpleNamespace(output_dir=str(tmp_path), run_name="t"),
        model=SimpleNamespace(precision=SimpleNamespace(value="fp32")),
        train=SimpleNamespace(
            per_device_batch_size=2, per_device_eval_batch_size=None, gradient_accumulation_steps=1,
            learning_rate=1e-4, weight_decay=0.0, warmup_ratio=0, eval_interval=10, save_interval=10,
            load_best_model_at_end=False, metric_for_best_model=None, greater_is_better=None,
            max_steps=1, epochs=1, extra_params={"use_cpu": True}),
    )
    trainer.setup_training()
    assert "labels" in trainer.trainer._remove_unused_columns(data).column_names


@pytest.mark.parametrize("source", SOURCES)
def test_every_classification_trainer_names_the_label_column(source):
    # Some trainers cannot be imported without unsloth or a GPU stack, so check the source of all five.
    assert '"label_names": ["labels"]' in (ROOT / source).read_text()
