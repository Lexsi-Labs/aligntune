# Vendored & patched mergekit

Source: https://github.com/arcee-ai/mergekit, tag `v0.1.4` (commit `7683563`).

Vendored (instead of installed from PyPI) because upstream 0.1.4 hard-pins
`pydantic~=2.10.6`, `safetensors~=0.5.2`, `accelerate~=1.6.0`, `click==8.2.1`,
`tqdm==4.67.1` — installing it normally downgrades those packages project-wide
and breaks `vllm`, `unsloth`, `mcp`, and `openai-harmony`, which need newer
versions. Installing this vendored copy with `--no-deps` (see
`scripts/install_mergekit.sh`) avoids touching any of that, but upstream's
actual code has two real incompatibilities with the newer `pydantic`/
`transformers` already in this project, plus one unsafe default, all fixed below.

## Patches applied

1. **`mergekit/graph.py`** — `Task` base class was missing
   `arbitrary_types_allowed=True`. Every merge-method task subclass
   (`MultislerpMergeTask`, `NearswapMergeTask`, etc.) has `torch.Tensor`
   fields; pydantic >=2.11 refuses to build a schema for those without this
   flag (raises `PydanticSchemaGenerationError`).

2. **`mergekit/architecture/base.py`** — `ConfiguredModuleArchitecture.config`
   and `ConfiguredModelArchitecture.config` were typed as
   `transformers.PretrainedConfig`. `transformers>=5.x` implements that as a
   dataclass with an unresolvable `torch` forward reference, which pydantic
   tries to auto-introspect even under `arbitrary_types_allowed=True` (raises
   `PydanticUndefinedAnnotation: name 'torch' is not defined`). Typed the
   field `Any` for pydantic's purposes only — the runtime value is still a
   real `PretrainedConfig` instance; only pydantic's schema builder ignores
   its internals now.

3. **`mergekit/architecture/auto.py`** — `infer_architecture_info` pooled the
   layer templates over all layers, so on hybrid models that alternate
   `linear_attn` and `self_attn` layers every layer asked for tensors it does
   not have ("required but not present in model"). Each layer now asks only
   for the tensors present in the model, and a missing `tied_keys` no longer
   raises `TypeError`.

4. **`mergekit/architecture/auto.py`** — `get_transformers_info` marked every
   `torch.nn.Embedding` as an embedding, so a vision tower's `pos_embed`
   (Qwen3.5) was indexed with token ids in the tokenizer merge
   (`IndexError: index ... is out of bounds`). Only the input/output
   embeddings and `nn.Embedding` modules with the same row count count now.

5. **`mergekit/sparsify.py`** — `della_magprune` divided by
   `max_rank - min_rank`, which is zero for a rank dimension of length 1
   (depthwise conv, Qwen3.5 linear attention). The resulting NaN made
   `torch.bernoulli` raise "Expected p_in >= 0 && p_in <= 1". The
   denominator is now clamped to at least 1.

6. **`mergekit/common.py`, `mergekit/merge.py`, `mergekit/tokenizer/build.py`** —
   the merged vocabulary size was written to, and read from, the top-level
   `vocab_size` even when the config nests it in `text_config` (Qwen3.5 and
   other multimodal configs). The merged embedding then had fewer rows than
   the config said and the model did not load. New `nested_vocab_key` points
   the key at `text_config.vocab_size` when the top level has none.

7. **`mergekit/scripts/tokensurgeon.py`** — `build_embedding_matrix` loaded
   the donor and original tokenizers with a hard-coded
   `trust_remote_code=True`, ignoring `--trust-remote-code` (default off), so a
   repository's own tokenizer code ran without being asked for. It now takes a
   `trust_remote_code` argument (default `False`), which `main` fills from
   `merge_options.trust_remote_code`.

Verified end-to-end with a real SLERP merge via
`aligntune.core.backend_factory.merge_models(...)`, in-project, alongside
`transformers==5.14.1`, `torch==2.11.0`, `pydantic==2.13.4` (i.e. none of
mergekit's own pins).

## Upgrading mergekit later

If bumping to a newer upstream mergekit release, re-check whether these two
issues still reproduce (`pip install --no-deps <new-version>`, run a real
merge) before reapplying the patches — a newer release may have already
fixed them upstream, or introduced new incompatibilities with whatever
`pydantic`/`transformers` versions are current in this project at the time.
