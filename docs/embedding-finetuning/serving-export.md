# Serving export for embedding models

`export_serving` turns an AlignTune embedding export (adapter or merged
folder) into something a server can run: a merged folder for vLLM, a GGUF
file for llama.cpp, or a GGUF plus Modelfile for Ollama. It refuses model
types a target cannot serve, writes `serving.json` with the prompts the
caller must add, records provenance, and, by default, starts the real server
and compares its vectors with the source model.

## How to use

From a trainer:

```python
trainer.export_serving("served", target="gguf")          # vllm (default), gguf, ollama
trainer.export_serving("served", target="gguf", quantization="Q8_0")
trainer.export_serving("served", target="ollama", ollama_model_name="my-embedder")
```

The trainer writes its export to `served/source` (the immediate parent in
provenance), then the artefact to `served/<target>`.

From a folder:

```python
from aligntune.core.export import export_serving

export_serving("outputs/run/export", "served/gguf", "gguf")
export_serving("outputs/run/export", "served/vllm", "vllm",
               verify_endpoint="http://localhost:8000")   # check a running vLLM
```

CLI:

```bash
aligntune export gguf   outputs/run/export --task embedding -o served/gguf
aligntune export ollama outputs/run/export --task embedding --name my-embedder -o served/ollama
aligntune export vllm   outputs/run/export -o served/vllm --verify-endpoint http://localhost:8000
```

`--no-verify` (or `verify=False`) writes the files without starting a
server; the output then says it was not verified.

Tools are optional and never core dependencies:

| Target | Needs |
| --- | --- |
| `vllm` | `pip install aligntune[vllm]` (Linux + CUDA), or `verify_endpoint=` for a server running elsewhere (for example the `vllm/vllm-openai` container) |
| `gguf` | Python packages the converter imports (torch, numpy, sentencepiece, which AlignTune already has). The converter is the pinned llama.cpp tag's source tree, downloaded once to `~/.cache/aligntune/llama.cpp/<tag>`, or `ALIGNTUNE_LLAMA_CPP_DIR` for a local checkout. `llama-server` on PATH to verify, `llama-quantize` on PATH to quantise |
| `ollama` | as `gguf`, plus `ollama` on PATH (the model is created with `ollama create` when verifying, or with `--create` / `ollama_create=True`; `--no-verify` alone writes the Modelfile only) |

The llama.cpp tag is a setting: `llama_cpp_ref=`, `--llama-cpp-ref`, or
`ALIGNTUNE_LLAMA_CPP_REF`. The default, `b12099`, is the tag tested here and
is recorded in `serving.json` and provenance. The converter runs with
AlignTune's Python, so it is downloaded only for tags in
`aligntune.core.export.gguf.LLAMA_CPP_PINS`: the archive of the pinned commit
must match the pinned sha256, or nothing is extracted. For any other tag, set
`ALIGNTUNE_LLAMA_CPP_DIR` to a checkout you trust.

## What each target supports

Detected from the exported folder's files (`modules.json` module types,
`config_sentence_transformers.json`, `config.json` architectures); nothing
is loaded.

| Model type | vLLM | GGUF (llama.cpp) | Ollama |
| --- | --- | --- | --- |
| Dense (EmbeddingGemma, BERT family) | **Exported** | **Exported** (EmbeddingGemma with `--sentence-transformers-dense-modules`) | **Exported** |
| Sparse (SPLADE) | Refused for now: vLLM serves BERT SPLADE upstream, not wired here | Refused: llama.cpp drops the MLM head and would serve dense vectors | Refused |
| Reranker (cross-encoder) | Refused for now: vLLM `/score`, `/rerank` upstream | Refused for now: `llama-server --rerank` upstream | Refused: Ollama has no rerank route |
| ColBERT | Refused for now  | Refused: no Dense projection, no MaxSim | Refused |

Every refusal names where the model does work (vLLM, TEI, llama.cpp or
PyLate). Further refusals, all before any file is written:

- Dense modules llama.cpp would drop: its converter maps only
  EmbeddingGemma's `2_Dense` and `3_Dense`. A BERT model with a Dense head
  is refused for GGUF and Ollama and pointed at vLLM.
- Pooling other than mean, CLS or last token (llama.cpp reads only those
  from `1_Pooling/config.json`).
- No Pooling module at all, for GGUF and Ollama.
- `quantization=` without `llama-quantize` on PATH (it used to warn and
  return the unquantised file), and `quantization=` for vLLM.

ColBERT export is refused; the matrix lists what works upstream.

## What gets written

| Target | Folder contents |
| --- | --- |
| `vllm` | merged float32 Sentence Transformers folder, `serving.json`, `lexsi_provenance.json` |
| `gguf` | `model-f16.gguf` (or `model-f16_Q8_0.gguf`, ...), tokenizer files, `serving.json`, provenance |
| `ollama` | as `gguf`, plus `Modelfile` (`FROM ./model-f16.gguf` and `PARAMETER num_ctx <max_seq_length>`, nothing else) |

Adapters are merged on CPU in float32, never in 4-bit (4-bit and
16-bit bases differ by cosine 0.988). The GGUF converter runs on the merged
folder directly (never `AutoModelForCausalLM`), with this interpreter
(`sys.executable`), not `python` from PATH.

### Prompts: `serving.json`

GGUF has no place for Sentence Transformers prompts, and none of the three
servers adds them on a plain embeddings call. A served EmbeddingGemma
without its prompts gives different vectors, with no error. So
`serving.json` holds, and the export prints:

- `prompts.query` and `prompts.document`, which the client prepends;
- `pooling`, `normalize`, `embedding_dimension`, `max_seq_length`;
- the serve command (`llama-server ... --embedding --pooling mean -c ...`,
  `vllm serve . --runner pooling --convert embed --max-model-len ...`, or
  `ollama create ...`);
- the result of the vector check, when it ran.

For vLLM the trained prompts are also written into
`config_sentence_transformers.json`, where vLLM reads them.

### Long inputs

Training cut inputs at `max_seq_length` (256 for the FiQA EmbeddingGemma run).
Servers must do the same, or long passages give different vectors (the 16-bit FiQA run
reloaded documents above 256 tokens at cosine 0.72, see
[Dense trainer](trainer.md)):

- llama-server refuses inputs longer than its context rather than cutting
  them. Send token ids cut to `max_seq_length` with the tokenizer saved
  beside the GGUF (the verification does this; on bge-small, ids and the
  same text as a string gave identical vectors).
- Ollama: `/api/embed` with `truncate: true`; the Modelfile sets `num_ctx`.
- vLLM: `truncate_prompt_tokens` in the request; `--max-model-len` is set.

### Matryoshka

Servers return the full vector. To use a smaller dimension, truncate to the
first `k` values in the client and L2-normalise again. The checks below do
exactly this at 128.

## Verification

`verify=True` (the default) starts the server, sends `prompt + text` for a
small built-in set (including a long passage) as queries and as documents,
and compares with the source model's `encode_query` / `encode_document`
(float32, CPU) via `compare_served_vectors`. The report goes to
`verification.json` and `serving.json`. Below cosine 0.99 the export fails;
between 0.99 and 0.999 it warns. A missing server tool is an error, not a
skipped check.

## Two export bugs found by the real runs

1. **EmbeddingGemma's attention window halves on reload (transformers below 5.16).**
   The Gemma 3 config halves `sliding_window` whenever
   `use_bidirectional_attention` is set, including when it reads a config it
   saved itself: 512 on the Hub, 257 in memory and in the saved file, 129
   after a reload. llama.cpp takes the file's 257 as the full window, which
   matches the 129 reload. So the merged folder and its GGUF agreed with
   each other (cosine 0.999999) but not with the trained model: passages
   longer than about 128 tokens fell to min cosine 0.930 (444 of 1,000
   below 0.999), while queries were unaffected. This was fixed upstream in
   transformers 5.16 (huggingface/transformers#47940), which saves 512 and
   reloads 257 again, so AlignTune now pins `transformers==5.24.1` and
   the export no longer rewrites the config. Checked from configs alone:
   5.15.0 saves 257 and reloads 129; 5.16.0 and 5.17.0 save 512 and reload
   257. A merged export written under an older transformers still carries
   the halved value in its `config.json`; export it again under 5.16 or later.
2. **No `tokenizer.model` in the export.** transformers 5 no longer writes
   it. Without it, llama.cpp's Gemma converter takes its BPE path and fails
   an assertion on the added `<image_soft_token>`. `prepare_merged_folder` now
   copies `tokenizer.model`, `added_tokens.json` and
   `special_tokens_map.json` from the source, or else from the base model.

## Results

Run on 4 November 2026, CPU only, on a Windows workstation, with llama.cpp
`b12099` (official Windows CPU binaries plus the converter from the same
tag) and Ollama 0.40.14 (Windows build).

Models:

- **Gemma**: the FiQA fine-tuned EmbeddingGemma-300m (LoRA adapter export:
  mean pooling, two Dense layers, `max_seq_length` 256, query and document
  prompts).
- **bge**: `BAAI/bge-small-en-v1.5` (CLS pooling, no Dense, no prompts,
  length 512).

Data: the FiQA split, 400 test queries over the 5,061-passage eval
corpus. Cosine is measured on the first 1,000 corpus passages (document
role; many are longer than the trained length) and on all 400 queries
(query role).

Reference: the source export reloaded with `load_export` in float32 on CPU.
For Gemma this is the unmerged adapter, so the merge is part of what is
tested. Each served arm sends `prompt + text`, except the no-prompt arm.
Matryoshka at 128 means truncated and re-normalised in the client, on both
sides.

### Tests 1, 2 and 4: do served vectors match? (pass: min cosine ≥ 0.999 and nDCG@10 drop ≤ 0.002)

| Model | Arm | Min cos, docs | Min cos, queries | nDCG@10 (source) | Δ | Δ at 128 | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma | GGUF f16, dense flag, prompts | 0.999999 | 0.999999 | 0.7265 (0.7264) | +0.0001 | +0.0000 | **pass** |
| Gemma | GGUF f16, caller forgets prompts | 0.8044 | 0.6790 | 0.6256 | −0.1008 | −0.1977 | fails visibly, as it should |
| Gemma | GGUF f16, no dense flag | −0.1027 | −0.1142 | 0.7261 | −0.0003 | −0.1032 | fails visibly, as it should |
| Gemma | Ollama `/api/embed`, prompts by caller | 0.999945 | 0.999979 | 0.7257 | −0.0007 | +0.0004 | **pass** |
| bge | GGUF f16 | 0.999995 | 0.999999 | 0.6234 (0.6234) | +0.0000 | −0.0004 | **pass** |
| bge | Ollama | 0.999993 | 0.999997 | 0.6225 | −0.0009 | −0.0001 | **pass** |

For bge, the no-prompt and no-dense-flag arms equal f16, as expected: it
has neither prompts nor Dense modules. The export's own `verify=True` check
(8 built-in texts x 2 roles) gave min cosine 1.000000 (Gemma GGUF),
0.999969 (Gemma Ollama), 0.999999 (bge GGUF) and 0.999997 (bge Ollama).
Ollama reported the `embedding` capability for both created models.

The no-dense arm is the reason the check uses cosine and not only nDCG.
Without the Dense layers, Gemma's pooled vectors still retrieve almost as
well at full size (nDCG −0.0003). But they live in a different space
(cosine about 0 with the source), so they are useless against an index
built with the source model, and they lose 0.10 nDCG at 128 dimensions.

Before the window fix above, the same Gemma f16 arm gave min cosine 0.930
on documents and 0.999999 on queries, with nDCG −0.0055.

### Test 3: what does quantisation cost? (pass: Q8_0 drop ≤ 0.005)

| Model | Format | Size | Min cos, docs / queries | nDCG@10 Δ | Δ at 128 | Docs/s (CPU) |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma | f16 | 593 MB | 0.999999 / 0.999999 | +0.0001 | +0.0000 | 25.5 |
| Gemma | Q8_0 | 318 MB | 0.9984 / 0.9990 | −0.0011 | +0.0022 | 34.3 |
| Gemma | Q4_K_M | 228 MB | 0.9454 / 0.9597 | −0.0088 | −0.0138 | 31.6 |
| bge | f16 | 64.5 MB | 0.999995 / 0.999999 | +0.0000 | −0.0004 | 94.5 |
| bge | Q8_0 | 35.0 MB | 0.99974 / 0.99978 | +0.0004 | +0.0003 | 116.4 |
| bge | Q4_K_M | 27.7 MB | 0.9938 / 0.9962 | +0.0029 | −0.0012 | 77.3 |

Q8_0 passes for both models: about half the size, nDCG within 0.002. It
is still below the 0.999 cosine bound for Gemma, so a Q8_0 export is not
interchangeable with an f16 index. Q4_K_M costs Gemma 0.009 nDCG (0.014 at
128) and drops cosine to 0.945, so it is not recommended for EmbeddingGemma.
Quantisation stays opt-in (`quantization=`); nothing is quantised by default.
The export's `verify=True` check uses the same bounds, so at the cosines
above a Gemma Q4_K_M export would fail it (below 0.99) and Q8_0 would pass
with a warning (below 0.999); `verify=False` keeps a quantised file without
the check.
Throughput is from llama-server on CPU with 4 slots and includes HTTP
overhead; it is indicative only (Ollama, one request at a time: 18 docs/s
for Gemma, 24 for bge).

### Test 5: refusals

In the CPU tests, all 12 model type x target pairs (fixtures for dense,
sparse, reranker and ColBERT) match the matrix, and so do the specific
refusals: a Dense head on BERT for GGUF, max pooling, quantisation without
`llama-quantize`, and vLLM with quantisation. On real folders, a refusal check gave 15 of 15 pairs matching: the FiQA Gemma adapter
export and bge (dense, all three exported), two sparse SPLADE exports
(DistilBERT and OpenSearch v2-distill, refused everywhere), and
`BAAI/bge-reranker-v2-m3` (reranker, refused everywhere).

## What was cut, and why

- **vLLM was not run (test 1 vLLM arm).** vLLM has no native Windows
  build, and on the workstation Docker Desktop's Linux engine would not
  start: no WSL distro, and no admin rights to add one. The vLLM target is
  implemented and unit-tested: merged folder, prompts in
  `config_sentence_transformers.json`, `serving.json`, provenance, the
  `vllm serve` command, and verification against a stand-in
  OpenAI-compatible server. `verify_endpoint=` checks a vLLM server
  running elsewhere, for example `vllm/vllm-openai` on a Linux GPU box:
  `aligntune export vllm <export> --verify-endpoint http://host:8000`.
  The merged folder it would serve is the one the GGUF arms were converted
  from, so the window and tokenizer fixes apply to it.
- **Test 6 (reranker and sparse to vLLM).** Not run; those pairs are refused
  and point to the upstream path.
- **TEI**: not run.
- Test 4 used the same 1,000 passages plus 400 queries as the others.
