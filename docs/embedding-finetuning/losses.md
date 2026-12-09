# Embedding losses

Embedding loss selection is registered by `(modality, task)` in
`EmbeddingLossRegistry`. The initial text registrations reuse Sentence
Transformers directly:

| Task | Default loss | Alternatives |
| --- | --- | --- |
| Retrieval | `MultipleNegativesRankingLoss` | `CachedMultipleNegativesRankingLoss` (`loss="cached_mnrl"`); the teacher-score losses `distill_kl`, `margin_mse` and `distill_combined` (see Distillation) |
| Similarity | `CoSENTLoss` | — |
| Duplicate | `OnlineContrastiveLoss` | — |
| Class-aware | `BatchHardTripletLoss` | — |

`temperature` controls the MNRL/CoSENT scale. `margin` (default 0.5, cosine
distance) controls `OnlineContrastiveLoss`; `triplet_margin` (default 0.5, Euclidean
distance) controls `BatchHardTripletLoss`. Sentence Transformers defaults to 5,
which suits unnormalised embeddings; EmbeddingGemma ends in a `Normalize`
module, so distances are at most 2 and a margin of 5 keeps the hinge positive
for every triplet. A `triplet_margin` of 2 or more is refused for models that normalise. `negative_sampling` plus `hardness_strength` are sent
to the retrieval losses. Cached MNRL exposes both `cached_mini_batch_size` and
the Sentence Transformers 5.7 `cached_mini_batch_num_tokens` limit.

When `matryoshka_dims` is nonempty, the selected task loss is wrapped in
`MatryoshkaLoss`. Retrieval training uses `BatchSamplers.NO_DUPLICATES` for
both regular and cached MNRL.

## Validation

Misconfigurations fail early instead of being silently ignored:

- Retrieval needs `batch_size >= 2`; MNRL and cached MNRL have no in-batch
  negatives otherwise.
- `negative_sampling="hard_negatives"` or `"all_negatives"` requires a
  hard-negative column (`document_columns[1:]`, by default `negative`) in the
  training data; `prepare_data` rejects datasets without one.
- Non-retrieval tasks reject retrieval-only settings: an MNRL/cached-MNRL
  `loss`, a non-default `negative_sampling`, nonzero `hardness_strength`, and
  `cached_mini_batch_num_tokens`.
- `margin` and `triplet_margin` must be positive.
- `matryoshka_dims` must be positive and unique, and must include the model's
  full embedding dimension (e.g. `(768, 512, 256, 128)` for
  `google/embeddinggemma-300m`). Larger dims are rejected, and a missing full
  dimension raises rather than being inserted automatically. Dims are sorted
  descending before wrapping.
- `truncate_dim` must not exceed the model dimension and, when
  `matryoshka_dims` is set, must be one of them.

Model-dependent checks run when the loss is built (`build_embedding_loss` or
`wrap_matryoshka_loss`), using `model.get_embedding_dimension()`.

Run the offline CPU tests with:

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests/test_embedding_losses.py -q
```

They train one tiny local batch for every task and a 16-pair cached-MNRL batch
split into mini-batches of two, and cover the validations above. They perform
no Hub or network calls.
