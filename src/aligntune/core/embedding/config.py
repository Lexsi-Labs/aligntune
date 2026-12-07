"""Configuration shared by embedding backends and future modalities."""

from dataclasses import dataclass, field
from typing import Optional

RERANKER_MODALITY = "reranker"
RERANKER_BACKEND = "st"
RERANKER_TASK = "rerank"
# See docs/embedding-finetuning/reranker.md: small and
# English for CI and fixtures; BAAI/bge-reranker-v2-m3 is the recipe's model.
DEFAULT_RERANKER_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_LOSSES = ("mnrl", "cached_mnrl", "bce", "margin_mse", "lambda")
SPARSE_MODALITY = "sparse"
SPARSE_BACKEND = "st"
# See docs/embedding-finetuning/sparse.md: a named
# masked-LM base, so the default never becomes CSR silently.
DEFAULT_SPARSE_MODEL_ID = "distilbert/distilbert-base-uncased"
SPARSE_HEADS = ("splade", "csr")

# Symmetric-task prefixes from EmbeddingGemma's config_sentence_transformers.json
# ("STS"/"PairClassification" and "Classification"). Both inputs get the same prompt.
DEFAULT_TASK_PROMPTS: dict[str, str] = {
    "similarity": "task: sentence similarity | query: ",
    "duplicate": "task: sentence similarity | query: ",
    "class_aware": "task: classification | query: ",
}


@dataclass
class EmbeddingConfig:
    """Settings for one embedding fine-tuning run.

    Dataset loading and task-specific loss selection live in data/embedding.py and losses.py.
    ``task`` and ``modality`` remain strings so new implementations can be
    registered without changing this schema.

    ``EmbeddingConfig(modality="sparse", ...)`` returns a
    :class:`SparseEmbeddingConfig`, which adds the sparse fields and sparse
    defaults, and ``EmbeddingConfig(modality="reranker", ...)`` returns a
    :class:`RerankerConfig`, which adds the cross-encoder fields and
    defaults; text configs are unaffected.
    """

    def __new__(cls, *args, **kwargs):
        modality = kwargs.get("modality", args[1] if len(args) > 1 else None)
        if cls is EmbeddingConfig and modality == RERANKER_MODALITY:
            return object.__new__(RerankerConfig)
        if cls is EmbeddingConfig and modality == SPARSE_MODALITY:
            return object.__new__(SparseEmbeddingConfig)
        return object.__new__(cls)

    model_id: str = "google/embeddinggemma-300m"
    modality: str = "text"
    # None means "unsloth". Only a backend that was named is explicit: where Unsloth cannot run, a
    # named "unsloth" is an error (unless allow_backend_fallback) and the default trains with
    # plain Sentence Transformers, with a warning.
    backend: Optional[str] = None
    task: str = "retrieval"
    output_dir: str = "./output/embedding"
    pooling: str = "mean"
    max_seq_length: int = 1024
    truncate_dim: Optional[int] = None
    matryoshka_dims: tuple[int, ...] = ()
    query_prompt: str = "task: search result | query: "
    doc_prompt: str = "title: none | text: "
    query_column: str = "query"
    document_columns: tuple[str, ...] = ("positive", "negative")

    loss: Optional[str] = None
    temperature: float = 0.05
    margin: float = 0.5
    # Euclidean margin for BatchHardTripletLoss. Unit-normalised embeddings
    # (EmbeddingGemma ends in Normalize) are at most 2 apart, so ST's default
    # of 5 never lets the hinge reach zero; 0.5 does.
    triplet_margin: float = 0.5
    negative_sampling: str = "in_batch_negatives"
    hardness_strength: float = 0.0
    cached_mini_batch_size: int = 32
    cached_mini_batch_num_tokens: Optional[int] = None

    # Distillation from teacher scores (loss distill_kl, margin_mse or
    # distill_combined; text retrieval only). Rows carry a label of K + 1 raw
    # teacher scores (see aligntune.data.embedding.score_with_teacher), and
    # teacher_model must name the teacher that wrote them. Defaults follow
    # Tamber et al. (arXiv 2505.19274). kd_weight None means
    # 1 / student_temperature**2, which undoes the student_temperature**2
    # factor Sentence Transformers applies to its KL loss. teacher_mask_ratio
    # leaves out of the contrastive term a row's negatives the teacher scores
    # above that share of the positive (None masks nothing).
    teacher_model: Optional[str] = None
    teacher_revision: Optional[str] = None
    student_temperature: float = 0.05
    teacher_temperature: float = 0.3
    contrastive_temperature: float = 0.01
    contrastive_weight: float = 0.1
    kd_weight: Optional[float] = None
    teacher_mask_ratio: Optional[float] = 0.6
    # Train on teacher scores that carry no teacher record (e.g. rebuilt with
    # Dataset.from_list, or imported); the teacher cannot then be checked.
    allow_unrecorded_teacher: bool = False

    use_lora: bool = True
    load_in_4bit: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_target_modules: Optional[list[str] | str] = None
    lora_variant: str = "standard"
    use_rslora: bool = False
    gradient_checkpointing: bool = False
    # None picks cuda, then mps, then cpu. Unsloth is used only on cuda; mps and
    # cpu load a plain SentenceTransformer (and PEFT LoRA).
    device: Optional[str] = None
    # Pad each batch to a multiple of this many tokens (must divide
    # max_seq_length). None means max_seq_length // 4 on mps, where memory
    # grows with every new batch shape, and no extra padding elsewhere.
    pad_to_multiple_of: Optional[int] = None
    # On mps, call torch.mps.empty_cache() every N optimizer steps; 0 disables.
    mps_empty_cache_steps: int = 50

    batch_size: int = 4
    learning_rate: float = 2e-5
    num_train_epochs: float = 1.0
    max_steps: int = -1
    seed: int = 42
    bf16: bool = False
    report_to: str = "none"
    extra_training_args: dict = field(default_factory=dict)
    # Per-task prompt overrides for similarity/duplicate/class_aware; retrieval
    # uses query_prompt/doc_prompt. Missing tasks fall back to DEFAULT_TASK_PROMPTS.
    task_prompts: Optional[dict[str, str]] = None

    def task_prompt(self, task: Optional[str] = None) -> str:
        """Prompt applied to every text column of a symmetric task."""
        task = task or self.task
        prompts = {**DEFAULT_TASK_PROMPTS, **(self.task_prompts or {})}
        if task not in prompts:
            raise ValueError(f"No symmetric prompt for embedding task {task!r}")
        return prompts[task]

    eval_baseline: bool = True
    allow_train_eval: bool = False
    duplicate_threshold: float = 0.5
    # A named backend="unsloth" that cannot use Unsloth: error (False), or plain Sentence
    # Transformers with a warning (True).
    allow_backend_fallback: bool = False

    def __post_init__(self) -> None:
        self.backend_explicit = self.backend is not None  # not a field: asdict and == leave it out
        if self.backend is None:
            self.backend = "unsloth"
        for name in ("model_id", "modality", "backend", "task", "output_dir"):
            if not getattr(self, name):
                raise ValueError(f"{name} must be nonempty")
        if self.max_seq_length <= 0 or self.batch_size <= 0:
            raise ValueError("max_seq_length and batch_size must be positive")
        if self.max_steps == 0 or self.max_steps < -1:
            raise ValueError("max_steps must be positive or -1 for epoch training")
        if self.pooling not in {"mean", "cls", "max", "lasttoken"}:
            raise ValueError("pooling must be one of: mean, cls, max, lasttoken")
        if self.learning_rate <= 0 or self.num_train_epochs <= 0:
            raise ValueError("learning_rate and num_train_epochs must be positive")
        if self.lora_r <= 0 or self.lora_alpha <= 0:
            raise ValueError("LoRA rank and alpha must be positive")
        if not 0 <= self.lora_dropout < 1:
            raise ValueError("lora_dropout must be in [0, 1)")
        if self.truncate_dim is not None and self.truncate_dim <= 0:
            raise ValueError("truncate_dim must be positive")
        if self.device not in (None, "cuda", "mps", "cpu"):
            raise ValueError("device must be cuda, mps, cpu, or None for auto")
        if self.load_in_4bit and self.device in ("mps", "cpu"):
            raise ValueError(
                f"load_in_4bit needs CUDA (bitsandbytes); not available on {self.device}"
            )
        if self.pad_to_multiple_of is not None and (
            self.pad_to_multiple_of <= 0 or self.max_seq_length % self.pad_to_multiple_of
        ):
            raise ValueError("pad_to_multiple_of must be a positive divisor of max_seq_length")
        if self.mps_empty_cache_steps < 0:
            raise ValueError("mps_empty_cache_steps must be >= 0 (0 disables)")
        if self.load_in_4bit and not self.use_lora:
            raise ValueError("4-bit embedding training requires LoRA")
        if any(dim <= 0 for dim in self.matryoshka_dims):
            raise ValueError("matryoshka_dims must all be positive")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if self.margin <= 0:
            raise ValueError("margin must be positive")
        if self.triplet_margin <= 0:
            raise ValueError("triplet_margin must be positive")
        if self.task == "retrieval" and self.batch_size < 2:
            raise ValueError("retrieval MNRL needs batch_size >= 2 for in-batch negatives")
        # Reranker losses are validated by RerankerConfig.
        if self.task != "retrieval" and self.modality != RERANKER_MODALITY:
            retrieval_only = {
                "loss": (self.loss or "").lower().replace("-", "_") in {
                    "mnrl", "multiple_negatives_ranking", "infonce", "cached_mnrl",
                    "cached_multiple_negatives_ranking", "gradcache",
                },
                "negative_sampling": self.negative_sampling != "in_batch_negatives",
                "hardness_strength": self.hardness_strength != 0,
                "cached_mini_batch_num_tokens": self.cached_mini_batch_num_tokens is not None,
            }
            ignored = [name for name, is_set in retrieval_only.items() if is_set]
            if ignored:
                raise ValueError(
                    f"{', '.join(ignored)} only apply to retrieval, not task={self.task!r}"
                )
        if self.negative_sampling not in {
            "in_batch_negatives", "hard_negatives", "all_negatives"
        }:
            raise ValueError(
                "negative_sampling must be in_batch_negatives, hard_negatives, or all_negatives"
            )
        if self.hardness_strength < 0:
            raise ValueError("hardness_strength must be non-negative")
        if self.negative_sampling != "in_batch_negatives" and self.hardness_strength == 0:
            raise ValueError(
                "hardness_strength must be positive when negative_sampling selects hard negatives"
            )
        if self.cached_mini_batch_size <= 0:
            raise ValueError("cached_mini_batch_size must be positive")
        if (
            self.cached_mini_batch_num_tokens is not None
            and self.cached_mini_batch_num_tokens <= 0
        ):
            raise ValueError("cached_mini_batch_num_tokens must be positive")
        if not -1 <= self.duplicate_threshold <= 1:
            raise ValueError("duplicate_threshold must be a cosine similarity in [-1, 1]")
        if self.lora_variant != "standard":
            raise ValueError("Embedding training currently supports standard LoRA only")
        if self.task_prompts is not None and not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in self.task_prompts.items()
        ):
            raise ValueError("task_prompts must map task names to prompt strings")
        self._check_distillation()
        # Sentence Transformers' GROUP_BY_LABEL sampler needs an even batch_size >= 4.
        if self.task == "class_aware" and (self.batch_size < 4 or self.batch_size % 2):
            raise ValueError("class_aware training needs an even batch_size >= 4")

    @property
    def distill_loss(self) -> Optional[str]:
        """The canonical distillation loss name for a dense text config, else None."""
        if self.modality != "text":
            return None
        from .distill import distill_loss_name

        return distill_loss_name(self.loss)

    def _check_distillation(self) -> None:
        for name in ("student_temperature", "teacher_temperature", "contrastive_temperature"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        if self.contrastive_weight < 0:
            raise ValueError("contrastive_weight must be >= 0")
        if self.kd_weight is not None and self.kd_weight <= 0:
            raise ValueError("kd_weight must be positive, or None for 1 / student_temperature**2")
        if self.teacher_mask_ratio is not None and not 0 <= self.teacher_mask_ratio <= 1:
            raise ValueError("teacher_mask_ratio must be in [0, 1], or None to mask nothing")
        if self.distill_loss is None:
            return
        if self.task != "retrieval":
            raise ValueError(f"loss={self.loss!r} distils retrieval scores; task must be 'retrieval'")
        if not self.teacher_model:
            raise ValueError(
                f"loss={self.loss!r} needs teacher_model: the teacher whose scores the "
                "rows carry (it is checked against the scored dataset and recorded in provenance)"
            )
        if self.negative_sampling != "in_batch_negatives" or self.hardness_strength:
            raise ValueError(
                "negative_sampling and hardness_strength are MNRL options; distillation losses "
                "take their negatives from the negative_1..negative_K columns"
            )


_RERANKER_LOSS_ALIASES = {
    "mnrl": "mnrl", "multiple_negatives_ranking": "mnrl", "infonce": "mnrl",
    "cached_mnrl": "cached_mnrl", "cached_multiple_negatives_ranking": "cached_mnrl",
    "bce": "bce", "binary_cross_entropy": "bce",
    "margin_mse": "margin_mse", "marginmse": "margin_mse",
    "lambda": "lambda", "lambda_loss": "lambda", "lambdaloss": "lambda",
}


@dataclass
class RerankerConfig(EmbeddingConfig):
    """Settings for one reranker (cross-encoder) fine-tuning run.

    Built by ``EmbeddingConfig(modality="reranker", ...)`` or directly. A
    cross-encoder scores one (query, document) pair jointly and has a single
    output, so the dense fields for prompts, pooling and dimensions do not
    apply. Defaults that differ from the dense ones:

    * ``model_id``: ``cross-encoder/ms-marco-MiniLM-L6-v2``.
    * ``backend``: ``"st"`` (plain Sentence Transformers ``CrossEncoder``).
      ``"unsloth"`` is refused: its loader builds a bi-encoder from these
      checkpoints and drops the classification head.
    * ``task``: ``"rerank"``; ``max_seq_length`` 512 (query and document share it).
    * ``loss``: ``"mnrl"``; also ``cached_mnrl``, ``bce``, ``margin_mse``, ``lambda``.
    * ``use_lora`` = False. With True the adapter uses ``task_type="SEQ_CLS"``,
      so the score head is trained and saved beside the adapter.
    * ``batch_size`` = 16, ``query_prompt``/``doc_prompt`` empty.

    ``num_negatives`` and ``scale`` are the ST defaults for the MNRL losses
    (random in-batch negatives per query, and the logit scale). Hard
    negatives come from the data's ``negative_1 .. negative_n`` columns (see
    ``mine_embedding_hard_negatives(num_negatives=...)``). ``margin_mse``
    needs teacher scores: a ``label`` column, or ``teacher_model_id`` to score
    the rows with a teacher cross-encoder (raw logits, ``Identity``).
    ``rerank_top_k`` and ``at_k`` are the evaluation defaults: candidates
    reranked from the first stage, and the metric cut-off.

    ``bce_pos_weight`` is ``BinaryCrossEntropyLoss``'s ``pos_weight``: the
    weight of a positive pair against a negative. Listwise rows become one
    positive and n negative pairs, so ``n`` balances the two classes; None
    (the Sentence Transformers default) leaves them unweighted at 1:n.
    """

    model_id: str = DEFAULT_RERANKER_MODEL_ID
    modality: str = RERANKER_MODALITY
    backend: str = RERANKER_BACKEND
    task: str = RERANKER_TASK
    max_seq_length: int = 512
    query_prompt: str = ""
    doc_prompt: str = ""
    loss: Optional[str] = "mnrl"
    use_lora: bool = False
    batch_size: int = 16
    num_labels: int = 1
    num_negatives: Optional[int] = 4
    scale: float = 10.0
    teacher_model_id: Optional[str] = None
    teacher_batch_size: int = 64
    bce_pos_weight: Optional[float] = None
    rerank_top_k: int = 100
    at_k: int = 10
    revision: Optional[str] = None

    def __post_init__(self) -> None:
        backend = (self.backend or "").lower().replace("-", "_")
        if backend == "unsloth":
            raise ValueError(
                "Unsloth cannot train a reranker: FastSentenceTransformer loads a cross-encoder "
                "checkpoint (which has no modules.json) as a Transformer and a Pooling module "
                "over the bare AutoModel, so the classification head is discarded and the "
                f"result is a bi-encoder. Use backend={RERANKER_BACKEND!r} (see "
                "docs/embedding-finetuning/reranker.md, test 4)"
            )
        if backend == "sentence_transformers":
            self.backend = RERANKER_BACKEND
        super().__post_init__()
        if self.modality != RERANKER_MODALITY:
            raise ValueError(f"RerankerConfig needs modality={RERANKER_MODALITY!r}")
        if self.backend != RERANKER_BACKEND:
            raise ValueError(
                f"Reranker training needs backend={RERANKER_BACKEND!r}, not {self.backend!r}"
            )
        if self.task != RERANKER_TASK:
            raise ValueError(f"Reranker training supports task={RERANKER_TASK!r} only")
        if self.num_labels != 1:
            raise ValueError(
                f"num_labels={self.num_labels} is not supported: rerankers always have just "
                "1 output label (one relevance score per query-document pair)"
            )
        selected = _RERANKER_LOSS_ALIASES.get((self.loss or "mnrl").lower().replace("-", "_"))
        if selected is None:
            raise ValueError(f"reranker loss must be one of {', '.join(RERANKER_LOSSES)}")
        self.loss = selected
        if self.matryoshka_dims or self.truncate_dim:
            raise ValueError("matryoshka_dims and truncate_dim do not apply to a reranker")
        if self.load_in_4bit:
            raise ValueError("load_in_4bit needs Unsloth, which cannot train a reranker")
        if self.negative_sampling != "in_batch_negatives" or self.hardness_strength:
            raise ValueError(
                "negative_sampling and hardness_strength are dense-retrieval options; a reranker "
                "takes hard negatives from negative_1..negative_n columns"
            )
        if self.num_negatives is not None and self.num_negatives < 0:
            raise ValueError("num_negatives must be >= 0 (or None for every in-batch negative)")
        if self.scale <= 0:
            raise ValueError("scale must be positive")
        if self.teacher_batch_size <= 0:
            raise ValueError("teacher_batch_size must be positive")
        if self.bce_pos_weight is not None and self.bce_pos_weight <= 0:
            raise ValueError("bce_pos_weight must be positive (or None for no weighting)")
        if self.rerank_top_k <= 0 or self.at_k <= 0:
            raise ValueError("rerank_top_k and at_k must be positive")


@dataclass
class SparseEmbeddingConfig(EmbeddingConfig):
    """Settings for one sparse (SPLADE-style) retrieval fine-tuning run.

    Built by ``EmbeddingConfig(modality="sparse", ...)`` or directly. The
    sparse fields are validated here only, so text configs do not change.
    Defaults that differ from the dense ones:

    * ``model_id``: ``distilbert/distilbert-base-uncased``, a masked-LM base
      that Sentence Transformers turns into SPLADE.
    * ``backend``: ``"st"`` (plain Sentence Transformers; there is no Unsloth
      in this path).
    * ``query_prompt``/``doc_prompt``: empty; MLM bases are trained without
      prompts.
    * ``temperature`` = 1.0: SPLADE scores are unnormalised dot products, so
      the dense default of 0.05 (scale 20) would saturate the softmax.
    * ``use_lora`` = False, and True is refused (sparse test 3: LoRA trails
      full fine-tuning by far).

    ``sparse_head="splade"`` needs a masked-LM base (an architecture ending in
    ``ForMaskedLM``); any other base is refused, since Sentence Transformers
    would silently build a CSR model from it. ``sparse_head="csr"`` asks for
    that CSR model explicitly (mean pooling + ``SparseAutoEncoder``, trained
    with ``CSRLoss``).

    The regularizer weights are SpladeLoss's FLOPS weights (lambda_q and
    lambda_d), warmed up quadratically from 0 over the first
    ``regularizer_warmup_ratio`` of training steps. Larger weights give
    sparser vectors and a smaller index. ``max_active_dims`` keeps only the
    top-k terms per vector at encode time (None keeps every non-zero term;
    for CSR it is the number of active latents, default 256). ``revision``
    pins the Hub revision of ``model_id``.
    """

    model_id: str = DEFAULT_SPARSE_MODEL_ID
    modality: str = SPARSE_MODALITY
    backend: str = SPARSE_BACKEND
    pooling: str = "max"
    max_seq_length: int = 256
    query_prompt: str = ""
    doc_prompt: str = ""
    temperature: float = 1.0
    use_lora: bool = False
    sparse_head: str = "splade"
    query_regularizer_weight: float = 5e-5
    document_regularizer_weight: float = 3e-5
    regularizer_warmup_ratio: float = 1 / 3
    max_active_dims: Optional[int] = None
    revision: Optional[str] = None

    def __post_init__(self) -> None:
        backend = (self.backend or "").lower().replace("-", "_")
        if backend == "unsloth":
            raise ValueError(
                "Unsloth has no sparse encoder support (FastSentenceTransformer builds dense "
                f"SentenceTransformer models only); use backend={SPARSE_BACKEND!r}"
            )
        if backend == "sentence_transformers":
            self.backend = SPARSE_BACKEND
        super().__post_init__()
        if self.modality != SPARSE_MODALITY:
            raise ValueError(f"SparseEmbeddingConfig needs modality={SPARSE_MODALITY!r}")
        if self.backend != SPARSE_BACKEND:
            raise ValueError(f"Sparse training needs backend={SPARSE_BACKEND!r}, not {self.backend!r}")
        if self.task != "retrieval":
            raise ValueError("Sparse training supports task='retrieval' only")
        if self.sparse_head not in SPARSE_HEADS:
            raise ValueError(f"sparse_head must be one of {', '.join(SPARSE_HEADS)}")
        if self.matryoshka_dims or self.truncate_dim:
            raise ValueError(
                "matryoshka_dims and truncate_dim do not apply to sparse vectors; "
                "use max_active_dims to cap the number of active terms"
            )
        if self.load_in_4bit:
            raise ValueError("load_in_4bit needs Unsloth, which has no sparse encoder support")
        if self.use_lora:
            raise ValueError(
                "use_lora=True is not supported for sparse training: on DistilBERT SPLADE, LoRA "
                "r16 on q_lin/k_lin/v_lin trails full fine-tuning by far (the masked-LM head that "
                "produces the term weights stays frozen). Train with use_lora=False (see "
                "docs/embedding-finetuning/sparse.md, test 3)"
            )
        if self.query_regularizer_weight < 0 or self.document_regularizer_weight < 0:
            raise ValueError("query_regularizer_weight and document_regularizer_weight must be >= 0")
        if not 0 <= self.regularizer_warmup_ratio <= 1:
            raise ValueError("regularizer_warmup_ratio must be in [0, 1]")
        if self.max_active_dims is not None and self.max_active_dims <= 0:
            raise ValueError("max_active_dims must be positive")
