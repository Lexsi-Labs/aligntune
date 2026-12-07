"""Dense text embeddings on plain Sentence Transformers (``backend="st"``)."""

from aligntune.backends.unsloth.embedding.embedding import UnslothEmbeddingTrainer


class SentenceTransformerEmbeddingTrainer(UnslothEmbeddingTrainer):
    """The text embedding trainer without Unsloth: the model is always a plain
    ``SentenceTransformer`` (PEFT LoRA when ``use_lora``), on every device."""

    use_unsloth = False
    export_dependencies = ("torch", "transformers", "sentence-transformers", "peft", "datasets")
