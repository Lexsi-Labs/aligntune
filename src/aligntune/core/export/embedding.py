"""Serving export for embedding models: vLLM, GGUF (llama.cpp) and Ollama.

``export_serving`` takes an AlignTune embedding export (adapter or merged
folder), checks the model type against what each serving target can run,
writes the target's artefact plus ``serving.json`` (prompts, pooling,
sequence length) and ``lexsi_provenance.json``, and, with ``verify=True``,
starts the real server and compares its vectors with the source model's.

Serving tools are optional: vLLM comes from the ``vllm`` extra (or a
running endpoint), ``llama-server``/``llama-quantize`` and ``ollama`` from
PATH, and the GGUF converter from the pinned llama.cpp tag's source.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from .gguf import GGUF_QUANT_PRESETS, GGUFExporter, converter_identity, fetch_llama_cpp_source, resolve_llama_cpp_ref

logger = logging.getLogger(__name__)

SERVING_TARGETS = ("vllm", "gguf", "ollama")
DEFAULT_SERVING_TARGET = "vllm"
MODEL_TYPES = ("dense", "sparse", "reranker", "colbert")
SERVING_FILE = "serving.json"
VERIFICATION_FILE = "verification.json"
EXPORT_SETTINGS_FILE = "aligntune_embedding.json"
SERVED_MODEL_NAME = "aligntune-embedding"
GGUF_OUTTYPES = ("f32", "f16", "bf16")
# llama.cpp writes these pooling modes into GGUF metadata (base.py _try_set_pooling_type).
SERVABLE_POOLING = ("mean", "cls", "lasttoken")
# llama.cpp's EmbeddingGemma converter only maps the 2_Dense and 3_Dense folders.
GGUF_DENSE_ARCHITECTURES = ("Gemma3TextModel",)
GGUF_DENSE_PATHS = ("2_Dense", "3_Dense")
# Bounds from the trainer checks: a clean reload gives min cosine 0.99999, a broken one ~0.985.
PASS_COSINE = 0.999
FAIL_COSINE = 0.99

DEFAULT_VERIFY_TEXTS = (
    "What is the capital of France?",
    "How do I compute compound interest on a savings account?",
    "Paris is the capital and most populous city of France.",
    "The quick brown fox jumps over the lazy dog.",
    "Index funds track a market index and usually have low fees.",
    "Embedding models map text to vectors so that similar texts end up close together.",
    "Which bank accounts are insured, and up to what amount?",
    " ".join(
        "A long passage checks that the server keeps the trained sequence length "
        "and pools over every token the source model sees."
        for _ in range(40)
    ),
)

# What each serving target supports, per model type: "yes" (exported and
# verified here), "upstream" (the server can run it, but this exporter does
# not wire it yet) or "no". From the serving projects' sources.
SERVING_SUPPORT: Dict[Tuple[str, str], str] = {
    ("dense", "vllm"): "yes",
    ("dense", "gguf"): "yes",
    ("dense", "ollama"): "yes",
    ("sparse", "vllm"): "upstream",
    ("sparse", "gguf"): "no",
    ("sparse", "ollama"): "no",
    ("reranker", "vllm"): "upstream",
    ("reranker", "gguf"): "upstream",
    ("reranker", "ollama"): "no",
    ("colbert", "vllm"): "upstream",
    ("colbert", "gguf"): "no",
    ("colbert", "ollama"): "no",
}

_WHY_NOT = {
    ("sparse", "gguf"): "llama.cpp drops the MLM head (cls.predictions), so it would serve dense vectors",
    ("sparse", "ollama"): "Ollama loads GGUF, which cannot hold the MLM head, and has no sparse route",
    ("reranker", "ollama"): "Ollama has no rerank route (ollama/ollama#3368)",
    ("colbert", "gguf"): "llama.cpp has no ColBERT Dense projection and no MaxSim (only --pooling none)",
    ("colbert", "ollama"): "Ollama returns one pooled vector per text, not per-token vectors",
    ("sparse", "vllm"): "vLLM serves BERT SPLADE (BertSpladeSparseEmbeddingModel; RoBERTa maps to dense)",
    ("reranker", "vllm"): "vLLM serves cross-encoders on /score and /rerank",
    ("reranker", "gguf"): "llama-server serves listed ForSequenceClassification models with --rerank",
    ("colbert", "vllm"): "vLLM serves listed ColBERT architectures as token_embed via --hf-overrides",
}

_WHERE_IT_WORKS = {
    "sparse": "vLLM (BERT SPLADE, `--runner pooling`) or TEI (BERT/DistilBERT ForMaskedLM), from the merged folder",
    "reranker": "vLLM (`/score`, `/rerank`), llama.cpp (`llama-server --rerank`) or TEI, from the merged folder",
    "colbert": "vLLM (`token_embed` with `--hf-overrides`, listed architectures) or PyLate in Python",
    "dense": "vLLM, GGUF (llama.cpp) and Ollama",
}


class UnsupportedServingTarget(ValueError):
    """The model type cannot be exported to the requested serving target."""


# ---------------------------------------------------------------------------
# Reading the exported folder
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _modules(folder: Path) -> List[Dict[str, Any]]:
    modules = _read_json(folder / "modules.json")
    return modules if isinstance(modules, list) else []


def _architectures(folder: Path) -> List[str]:
    config = _read_json(folder / "config.json") or {}
    return list(config.get("architectures") or [])


def detect_model_type(folder: Union[str, Path]) -> str:
    """``dense``, ``sparse``, ``reranker`` or ``colbert``, from the folder's files.

    Reads ``modules.json`` module types, ``config_sentence_transformers.json``
    and ``config.json`` architectures; nothing is loaded.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Export folder not found: {folder}")
    module_types = [str(module.get("type", "")) for module in _modules(folder)]
    st_config = _read_json(folder / "config_sentence_transformers.json") or {}
    architectures = _architectures(folder)
    st_model_type = str(st_config.get("model_type", ""))

    if (
        st_model_type == "SparseEncoder"
        or any(
            name in module_type
            for module_type in module_types
            for name in ("SpladePooling", "SparseStaticEmbedding", "MLMTransformer", "sparse_encoder")
        )
    ):
        return "sparse"
    if (
        any("pylate" in module_type.lower() for module_type in module_types)
        or any("colbert" in arch.lower() for arch in architectures)
        or "do_query_expansion" in st_config
        or (folder / "artifact.metadata").is_file()
    ):
        return "colbert"
    if st_model_type == "CrossEncoder" or (
        not module_types and any(arch.endswith("ForSequenceClassification") for arch in architectures)
    ):
        return "reranker"
    if module_types or architectures or (folder / "adapter_config.json").is_file():
        return "dense"
    raise ValueError(
        f"{folder} is not a model export: no modules.json, config.json or adapter_config.json"
    )


def read_pooling(folder: Union[str, Path]) -> Optional[str]:
    """The Sentence Transformers pooling mode, as llama.cpp reads it, or None."""
    folder = Path(folder)
    for module in _modules(folder):
        if str(module.get("type", "")).endswith("Pooling"):
            config = _read_json(folder / module.get("path", "") / "config.json") or {}
            for key, name in (
                ("pooling_mode_mean_tokens", "mean"),
                ("pooling_mode_cls_token", "cls"),
                ("pooling_mode_lasttoken", "lasttoken"),
                ("pooling_mode_max_tokens", "max"),
                ("pooling_mode_mean_sqrt_len_tokens", "mean_sqrt_len_tokens"),
                ("pooling_mode_weightedmean_tokens", "weightedmean"),
            ):
                if config.get(key):
                    return name
            mode = config.get("pooling_mode")
            return str(mode) if mode else None
    return None


def dense_module_paths(folder: Union[str, Path]) -> List[str]:
    """Paths of the Sentence Transformers ``Dense`` modules in ``modules.json``."""
    return [
        str(module.get("path", ""))
        for module in _modules(Path(folder))
        if str(module.get("type", "")).endswith(".Dense") or str(module.get("type", "")) == "Dense"
    ]


def has_normalize(folder: Union[str, Path]) -> bool:
    return any(str(m.get("type", "")).endswith("Normalize") for m in _modules(Path(folder)))


def read_prompts(folder: Union[str, Path]) -> Dict[str, str]:
    """Prompts the model was trained with: AlignTune's settings win over the ST config."""
    folder = Path(folder)
    st_config = _read_json(folder / "config_sentence_transformers.json") or {}
    prompts = dict(st_config.get("prompts") or {})
    settings = _read_json(folder / EXPORT_SETTINGS_FILE) or {}
    prompts.update(settings.get("prompts") or {})
    return {str(key): str(value) for key, value in prompts.items()}


def read_max_seq_length(folder: Union[str, Path]) -> Optional[int]:
    folder = Path(folder)
    settings = _read_json(folder / EXPORT_SETTINGS_FILE) or {}
    value = settings.get("max_seq_length") or (
        _read_json(folder / "sentence_bert_config.json") or {}
    ).get("max_seq_length")
    if not value:
        # What Sentence Transformers falls back to: the tokenizer's limit, else the model's.
        limit = (_read_json(folder / "tokenizer_config.json") or {}).get("model_max_length")
        positions = (_read_json(folder / "config.json") or {}).get("max_position_embeddings")
        value = limit if isinstance(limit, int) and limit < 1_000_000 else positions
    return int(value) if value else None


def read_embedding_dimension(folder: Union[str, Path]) -> Optional[int]:
    folder = Path(folder)
    dense = dense_module_paths(folder)
    if dense:
        config = _read_json(folder / dense[-1] / "config.json") or {}
        if config.get("out_features"):
            return int(config["out_features"])
    for module in _modules(folder):
        if str(module.get("type", "")).endswith("Pooling"):
            config = _read_json(folder / module.get("path", "") / "config.json") or {}
            if config.get("word_embedding_dimension"):
                return int(config["word_embedding_dimension"])
    config = _read_json(folder / "config.json") or {}
    return config.get("hidden_size")


def role_prompts(prompts: Dict[str, str]) -> Dict[str, str]:
    """Query and document prompts, using ST's names (``document`` falls back to ``passage``)."""
    return {
        "query": prompts.get("query", ""),
        "document": prompts.get("document", prompts.get("passage", "")),
    }


# ---------------------------------------------------------------------------
# Compatibility check
# ---------------------------------------------------------------------------


def require_serving_support(model_type: str, target: str) -> None:
    """Raise ``UnsupportedServingTarget`` unless ``model_type`` can be exported for ``target``.

    Needs no files, so a trainer can refuse before it writes anything.
    """
    if target not in SERVING_TARGETS:
        raise ValueError(f"Unknown serving target {target!r}; expected one of {SERVING_TARGETS}")
    status = SERVING_SUPPORT[(model_type, target)]
    if status == "yes":
        return
    reason = _WHY_NOT.get((model_type, target), "")
    if status == "upstream":
        message = (
            f"export_serving does not support {model_type} models for target={target!r} yet "
            f"({reason}). Serve the merged folder directly with {_WHERE_IT_WORKS[model_type]}."
        )
    else:
        message = (
            f"A {model_type} model cannot be served with target={target!r}: {reason}. "
            f"It works with {_WHERE_IT_WORKS[model_type]}."
        )
    raise UnsupportedServingTarget(message)


def check_serving_compatibility(folder: Union[str, Path], target: str) -> Dict[str, Any]:
    """Refuse an unsupported model type, pooling or Dense layout for ``target``.

    Returns what the export needs (model type, pooling, Dense modules,
    prompts, sequence length). The error names the targets that do work.
    """
    folder = Path(folder)
    model_type = detect_model_type(folder)
    require_serving_support(model_type, target)

    pooling = read_pooling(folder)
    dense = dense_module_paths(folder)
    architectures = _architectures(folder)
    if target in ("gguf", "ollama"):
        if pooling is None:
            raise UnsupportedServingTarget(
                f"{folder} has no Sentence Transformers Pooling module, so llama.cpp cannot "
                "set the GGUF pooling type; export with Sentence Transformers modules, or use vLLM"
            )
        if dense and not (
            set(architectures) & set(GGUF_DENSE_ARCHITECTURES)
            and set(dense) <= set(GGUF_DENSE_PATHS)
        ):
            raise UnsupportedServingTarget(
                f"llama.cpp converts Dense modules only for {GGUF_DENSE_ARCHITECTURES} "
                f"({GGUF_DENSE_PATHS}); this model ({architectures or 'unknown'}, Dense {dense}) "
                "would lose them. Use target='vllm' (or TEI), which loads the Dense modules"
            )
    if pooling is not None and pooling not in SERVABLE_POOLING:
        raise UnsupportedServingTarget(
            f"Pooling {pooling!r} is not served by llama.cpp, Ollama or vLLM's ST loader; "
            f"they support {SERVABLE_POOLING}. Retrain with one of those, or serve in Python"
        )
    return {
        "model_type": model_type,
        "architectures": architectures,
        "pooling": pooling,
        "dense_modules": dense,
        "normalize": has_normalize(folder),
        "prompts": read_prompts(folder),
        "max_seq_length": read_max_seq_length(folder),
        "embedding_dimension": read_embedding_dimension(folder),
    }


# ---------------------------------------------------------------------------
# Merged folder
# ---------------------------------------------------------------------------


def prepare_merged_folder(source: Union[str, Path], destination: Union[str, Path]) -> Path:
    """Write a merged, full-precision Sentence Transformers folder for serving.

    An adapter export is loaded on CPU in float32 (never 4-bit) and merged;
    a merged export is copied. The trained prompts are written into
    ``config_sentence_transformers.json`` so vLLM sees the same ones.
    """
    source, destination = Path(source), Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Refusing to write into non-empty {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    settings = _read_json(source / EXPORT_SETTINGS_FILE) or {}
    if (source / "adapter_config.json").is_file():
        import torch

        from aligntune.backends.unsloth.embedding.embedding import UnslothEmbeddingTrainer

        model = UnslothEmbeddingTrainer.load_export(
            str(source), device="cpu", load_in_4bit=False, dtype=torch.float32
        )
        module = model[0]
        attr = "model" if isinstance(getattr(type(module), "auto_model", None), property) else "auto_model"
        encoder = getattr(module, attr)
        if hasattr(encoder, "merge_and_unload"):
            setattr(module, attr, encoder.merge_and_unload())
        model.save(str(destination))
        settings = {**settings, "load_in_4bit": False, "dtype": "float32", "merged": True}
    else:
        shutil.copytree(source, destination, dirs_exist_ok=True)
        (destination / "lexsi_provenance.json").unlink(missing_ok=True)
    _complete_tokenizer_files(destination, source)
    if settings:
        (destination / EXPORT_SETTINGS_FILE).write_text(
            json.dumps(settings, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    _sync_sentence_transformers_config(destination, read_prompts(source), read_max_seq_length(source))
    return destination


# Tokenizer files that newer transformers no longer save but llama.cpp's
# converter reads: without tokenizer.model it takes the BPE path for Gemma,
# which rejects the added token past vocab_size.
_TOKENIZER_EXTRAS = ("tokenizer.model", "added_tokens.json", "special_tokens_map.json")


def _complete_tokenizer_files(destination: Path, source: Path) -> None:
    """Copy tokenizer files missing from ``destination`` from the source folder,
    else from the base model it was trained from (Hub cache or download)."""
    adapter = _read_json(source / "adapter_config.json") or {}
    config = _read_json(source / "config.json") or {}
    base = adapter.get("base_model_name_or_path") or config.get("_name_or_path")
    for name in _TOKENIZER_EXTRAS:
        if (destination / name).exists():
            continue
        if (source / name).is_file():
            shutil.copy2(source / name, destination / name)
            continue
        if not base:
            continue
        if Path(base).is_dir():
            if (Path(base) / name).is_file():
                shutil.copy2(Path(base) / name, destination / name)
            continue
        try:
            from huggingface_hub import hf_hub_download

            shutil.copy2(hf_hub_download(base, name), destination / name)
        except Exception as exc:  # noqa: BLE001 - the base simply may not have this file
            logger.debug("No %s for %s: %s", name, base, exc)


def _sync_sentence_transformers_config(
    folder: Path, prompts: Dict[str, str], max_seq_length: Optional[int]
) -> None:
    """Make ``config_sentence_transformers.json`` carry the trained prompts and
    ``sentence_bert_config.json`` the trained length (vLLM reads both)."""
    path = folder / "config_sentence_transformers.json"
    config = _read_json(path) or {}
    if prompts and config.get("prompts") != prompts:
        logger.info("Writing the trained prompts into %s", path.name)
        config["prompts"] = prompts
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    bert_path = folder / "sentence_bert_config.json"
    bert = _read_json(bert_path)
    if max_seq_length and isinstance(bert, dict) and bert.get("max_seq_length") != max_seq_length:
        bert["max_seq_length"] = max_seq_length
        bert_path.write_text(json.dumps(bert, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------


def _run(cmd: List[str], what: str, **kwargs: Any) -> subprocess.CompletedProcess:
    logger.info("Running: %s", " ".join(cmd))
    try:
        return subprocess.run(
            cmd, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace", **kwargs
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"{what} failed: {cmd[0]} not found") from exc
    except subprocess.CalledProcessError as exc:
        tail = "\n".join((exc.stderr or exc.stdout or "").splitlines()[-30:])
        raise RuntimeError(f"{what} failed (exit {exc.returncode}):\n{tail}") from exc


def gguf_convert_command(
    model_dir: Union[str, Path],
    outfile: Union[str, Path],
    converter: Union[str, Path],
    *,
    outtype: str = "f16",
    dense_modules: bool = False,
) -> List[str]:
    """The converter call: this interpreter, never ``python`` from PATH."""
    cmd = [sys.executable, str(converter), str(model_dir), "--outfile", str(outfile), "--outtype", outtype]
    if dense_modules:
        cmd.append("--sentence-transformers-dense-modules")
    return cmd


def write_modelfile(gguf_path: Union[str, Path], output_dir: Union[str, Path], num_ctx: Optional[int]) -> Path:
    """An embedding Modelfile: the GGUF and the context length, nothing else.

    No sampling parameters and no SYSTEM prompt: Ollama decides embedding
    capability from the GGUF's ``pooling_type``, and a SYSTEM prompt is not
    applied by ``/api/embed``. Prompts are added by the caller (serving.json).
    """
    gguf_path, output_dir = Path(gguf_path), Path(output_dir)
    ref = f"./{gguf_path.name}" if gguf_path.parent.resolve() == output_dir.resolve() else str(gguf_path)
    lines = [f"FROM {ref}"]
    if num_ctx:
        lines.append(f"PARAMETER num_ctx {int(num_ctx)}")
    path = output_dir / "Modelfile"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _tool_version(cmd: List[str]) -> Optional[str]:
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    # "ollama --version" warns on stdout when no server runs; keep the version only.
    found = re.search(r"\d+\.\d+\.\d+\S*", f"{result.stdout}\n{result.stderr}")
    return found.group(0) if found else None


def _vllm_version() -> Optional[str]:
    try:
        from importlib.metadata import version

        return version("vllm")
    except Exception:  # noqa: BLE001 - not installed
        return None


def vllm_serve_command(
    model_dir: Union[str, Path],
    *,
    max_seq_length: Optional[int] = None,
    port: int = 8000,
    dtype: str = "float32",
    gpu_memory_utilization: Optional[float] = None,
) -> List[str]:
    cmd = [
        "vllm", "serve", str(model_dir),
        "--runner", "pooling", "--convert", "embed",
        "--served-model-name", SERVED_MODEL_NAME,
        "--dtype", dtype, "--port", str(port),
    ]
    if max_seq_length:
        cmd += ["--max-model-len", str(max_seq_length)]
    if gpu_memory_utilization:
        cmd += ["--gpu-memory-utilization", str(gpu_memory_utilization)]
    return cmd


def llama_server_command(
    gguf_path: Union[str, Path],
    *,
    pooling: str,
    max_seq_length: Optional[int],
    port: int = 8080,
    server: str = "llama-server",
    parallel: int = 4,
) -> List[str]:
    """llama-server for embeddings. ``-c`` is split across the ``parallel``
    slots, so it is ``parallel x max_seq_length``: each slot then holds one
    full-length input, and a batch holds ``parallel`` of them."""
    length = int(max_seq_length or 2048)
    total = str(length * parallel)
    return [
        server, "-m", str(gguf_path), "--embedding", "--pooling", "last" if pooling == "lasttoken" else pooling,
        "-c", total, "-b", total, "-ub", total, "-np", str(parallel),
        "--host", "127.0.0.1", "--port", str(port),
    ]


def export_serving(
    source: Union[str, Path],
    output_dir: Union[str, Path],
    target: str = DEFAULT_SERVING_TARGET,
    *,
    quantization: Optional[str] = None,
    llama_cpp_ref: Optional[str] = None,
    llama_cpp_dir: Optional[Union[str, Path]] = None,
    gguf_outtype: str = "f16",
    ollama_model_name: Optional[str] = None,
    ollama_create: Optional[bool] = None,
    verify: bool = True,
    verify_texts: Optional[Sequence[str]] = None,
    verify_endpoint: Optional[str] = None,
    overwrite: bool = False,
) -> str:
    """Export an AlignTune embedding folder for serving and (optionally) verify it.

    Args:
        source: An adapter or merged folder written by the embedding trainer's
            ``export`` (or any Sentence Transformers folder).
        output_dir: Where the artefact, ``serving.json`` and provenance go.
        target: ``vllm`` (default), ``gguf`` or ``ollama``.
        quantization: GGUF/Ollama only, a llama-quantize preset (``Q8_0``,
            ``Q4_K_M``, ...). Fails if ``llama-quantize`` is not on PATH.
        llama_cpp_ref: llama.cpp tag for the converter (default
            ``DEFAULT_LLAMA_CPP_REF``), recorded in provenance.
        llama_cpp_dir: A local llama.cpp checkout to use instead of the download;
            provenance then records its folder name instead of the tag.
        gguf_outtype: ``f16`` (default), ``bf16`` or ``f32``.
        ollama_model_name: Name for ``ollama create`` (default: the folder name).
        ollama_create: Ollama only, run ``ollama create`` (default: when
            ``verify``, which needs the model). ``False`` writes the
            Modelfile only and cannot be combined with ``verify``.
        verify: Start the server and compare its vectors with the source.
        verify_texts: Texts for the check (default: a small built-in set
            including a long passage).
        verify_endpoint: URL of an already running server to check instead of
            starting one (e.g. vLLM in a container).
        overwrite: Allow a non-empty ``output_dir``.

    Returns:
        The served artefact: the vLLM folder, the GGUF file, or the Ollama
        Modelfile.
    """
    from aligntune.utils.provenance import build_provenance, provenance_input, write_provenance

    source, output_dir = Path(source), Path(output_dir)
    info = check_serving_compatibility(source, target)
    if quantization and target == "vllm":
        raise ValueError("quantization applies to target='gguf' or 'ollama' only")
    if quantization and quantization not in GGUF_QUANT_PRESETS:
        raise ValueError(f"Unknown quantization {quantization!r}; expected one of {list(GGUF_QUANT_PRESETS)}")
    if gguf_outtype not in GGUF_OUTTYPES:
        raise ValueError(f"gguf_outtype must be one of {GGUF_OUTTYPES}")
    create = verify if ollama_create is None else ollama_create
    if target == "ollama" and verify and not create:
        raise ValueError("verify=True needs the Ollama model: pass ollama_create=True or verify=False")
    quantize_exe = None
    if quantization:
        # Fail before any work: an unquantised file would pass silently.
        quantize_exe = shutil.which("llama-quantize")
        if quantize_exe is None:
            raise RuntimeError(
                f"quantization={quantization!r} needs llama-quantize on PATH (llama.cpp release "
                f"{resolve_llama_cpp_ref(llama_cpp_ref)} binaries); it was not found"
            )
    resolved_source, resolved_output = source.resolve(), output_dir.resolve()
    if (
        resolved_output == resolved_source
        or resolved_output in resolved_source.parents
        or resolved_source in resolved_output.parents
    ):
        # overwrite would delete the source, and copying a folder into itself recurses.
        raise ValueError(
            f"output_dir {output_dir} must be outside the source folder {source} and not contain it"
        )
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{output_dir} is not empty; pass overwrite=True")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prompts = role_prompts(info["prompts"])
    tool: Dict[str, Any]
    if target == "vllm":
        model_dir = prepare_merged_folder(source, output_dir)
        artefact = model_dir
        serve = vllm_serve_command(".", max_seq_length=info["max_seq_length"])
        tool = {"name": "vllm", "version": _vllm_version()}
    else:
        ref = resolve_llama_cpp_ref(llama_cpp_ref)
        merged_tmp = output_dir / "_merged"
        prepare_merged_folder(source, merged_tmp)
        converter = fetch_llama_cpp_source(ref, llama_cpp_dir=llama_cpp_dir) / "convert_hf_to_gguf.py"
        gguf_path = output_dir / f"model-{gguf_outtype}.gguf"
        _run(
            gguf_convert_command(
                merged_tmp, gguf_path, converter,
                outtype=gguf_outtype, dense_modules=bool(info["dense_modules"]),
            ),
            "GGUF conversion",
        )
        # The tokenizer and configs stay beside the GGUF for clients that count tokens.
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            if (merged_tmp / name).is_file():
                shutil.copy2(merged_tmp / name, output_dir / name)
        shutil.rmtree(merged_tmp)
        if quantization:
            exporter = GGUFExporter(output_dir=output_dir, quantization=quantization, llama_cpp_ref=ref)
            gguf_path = Path(exporter._quantize_gguf(gguf_path))
        artefact = gguf_path
        tool = {"name": "llama.cpp", **converter_identity(ref, llama_cpp_dir), "converter": "convert_hf_to_gguf.py"}
        serve = llama_server_command(
            gguf_path.name, pooling=info["pooling"], max_seq_length=info["max_seq_length"]
        )
        if target == "ollama":
            model_name = ollama_model_name or _ollama_name(output_dir)
            artefact = write_modelfile(gguf_path, output_dir, info["max_seq_length"])
            tool = {**tool, "ollama": _tool_version(["ollama", "--version"]) if shutil.which("ollama") else None}
            serve = ["ollama", "create", model_name, "-f", "Modelfile"]
            if create:
                if not shutil.which("ollama"):
                    raise RuntimeError(
                        "ollama not found on PATH: install Ollama to create and verify the model, "
                        "or pass verify=False to write the Modelfile only"
                    )
                _ollama_create(model_name, artefact, output_dir / "ollama-server.log")

    serving = {
        "target": target,
        "artefact": Path(artefact).name if Path(artefact) != output_dir else ".",
        "model_type": info["model_type"],
        "architectures": info["architectures"],
        "pooling": info["pooling"],
        "normalize": info["normalize"],
        "dense_modules": info["dense_modules"],
        "embedding_dimension": info["embedding_dimension"],
        "max_seq_length": info["max_seq_length"],
        "prompts": prompts,
        "all_prompts": info["prompts"],
        "quantization": quantization,
        "gguf_outtype": None if target == "vllm" else gguf_outtype,
        "tool": tool,
        "serve_command": serve,
        "notes": _client_notes(target, prompts),
    }
    if target == "ollama":
        serving["ollama_model_name"] = model_name
    (output_dir / SERVING_FILE).write_text(json.dumps(serving, indent=2) + "\n", encoding="utf-8")
    _print_serving(serving)

    provenance = build_provenance(
        f"export.{target}",
        base_model=str(source),
        inputs=[provenance_input(source, "model", root=output_dir)],
        params={
            "target": target,
            "quantization": quantization,
            "gguf_outtype": serving["gguf_outtype"],
            "tool": tool,
            "pooling": info["pooling"],
            "prompts": prompts,
            "max_seq_length": info["max_seq_length"],
        },
        root=output_dir,
        dependencies=("torch", "transformers", "sentence-transformers"),
    )
    write_provenance(output_dir, provenance)

    if verify:
        report = verify_served(
            output_dir, source, texts=verify_texts, endpoint=verify_endpoint
        )
        serving["verification"] = report
        (output_dir / SERVING_FILE).write_text(json.dumps(serving, indent=2) + "\n", encoding="utf-8")
    return str(artefact)


def _ollama_name(output_dir: Path) -> str:
    name = "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in output_dir.name.lower())
    return f"{name.strip('-.') or 'aligntune-embedding'}:latest"


def _client_notes(target: str, prompts: Dict[str, str]) -> List[str]:
    notes = []
    if any(prompts.values()):
        notes.append(
            "Prepend the query prompt to queries and the document prompt to documents before "
            "calling the server; "
            + ("GGUF cannot store them." if target != "vllm" else "the plain embeddings API does not add them.")
        )
    notes.append(
        "Matryoshka: the server returns the full vector. Truncate to the first k dimensions "
        "in the client, then L2-normalise again."
    )
    if target == "gguf":
        notes.append(
            "llama-server rejects inputs longer than its context instead of truncating: send token ids "
            "cut to max_seq_length with the tokenizer saved here (as verification does)."
        )
    elif target == "ollama":
        notes.append("Call /api/embed with truncate=true; num_ctx is set to max_seq_length.")
    else:
        notes.append("Pass truncate_prompt_tokens=max_seq_length to cut long inputs as training did.")
    return notes


def _print_serving(serving: Dict[str, Any]) -> None:
    lines = [
        f"Serving export ({serving['target']}): {serving['artefact']}",
        f"  pooling: {serving['pooling']}  normalize: {serving['normalize']}  "
        f"max_seq_length: {serving['max_seq_length']}  dim: {serving['embedding_dimension']}",
        f"  query prompt:    {serving['prompts']['query']!r}",
        f"  document prompt: {serving['prompts']['document']!r}",
        f"  serve: {' '.join(serving['serve_command'])}",
    ]
    print("\n".join(lines))


# ---------------------------------------------------------------------------
# Talking to servers
# ---------------------------------------------------------------------------


def _post_json(url: str, payload: Dict[str, Any], timeout: float = 600) -> Any:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")[:500]
        raise RuntimeError(f"{url} returned HTTP {exc.code}: {body}") from exc


def _get_json(url: str, timeout: float = 10) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode() or "null")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_ready(url: str, process: Optional[subprocess.Popen], timeout: float, log: Optional[Path] = None) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            tail = log.read_text(errors="replace")[-3000:] if log and log.is_file() else ""
            raise RuntimeError(f"Server exited with code {process.returncode}:\n{tail}")
        try:
            urllib.request.urlopen(url, timeout=5)  # raises HTTPError for anything but 2xx/3xx
            return
        except urllib.error.HTTPError as exc:
            if exc.code < 500:
                # 4xx never turns into ready (wrong route, auth); 5xx is a server still loading.
                body = exc.read().decode(errors="replace")[:500]
                tail = log.read_text(errors="replace")[-3000:] if log and log.is_file() else ""
                raise RuntimeError(f"{url} returned HTTP {exc.code}, not ready: {body}\n{tail}") from exc
        except OSError:
            pass
        time.sleep(1)
    raise TimeoutError(f"Server at {url} not ready after {timeout:.0f}s")


@contextmanager
def _process(cmd: List[str], ready_url: str, timeout: float, log: Path, env: Optional[Dict[str, str]] = None) -> Iterator[None]:
    logger.info("Starting: %s", " ".join(cmd))
    with open(log, "w", encoding="utf-8") as handle:
        try:
            process = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, env=env)
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"{cmd[0]} not found: install it (or put it on PATH) to verify, or pass verify=False"
            ) from exc
        try:
            _wait_ready(ready_url, process, timeout, log)
            yield
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()


def openai_embed(base_url: str, texts: Sequence[str], *, model: Optional[str] = None,
                 batch_size: int = 32, extra: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Vectors from an OpenAI-compatible ``/v1/embeddings`` (vLLM, llama-server)."""
    base = base_url.rstrip("/")
    if model is None:
        try:
            model = _get_json(f"{base}/v1/models")["data"][0]["id"]
        except Exception:  # noqa: BLE001 - llama-server ignores the model field
            model = SERVED_MODEL_NAME
    vectors: List[List[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start:start + batch_size])
        payload = {"model": model, "input": batch, **(extra or {})}
        data = sorted(_post_json(f"{base}/v1/embeddings", payload)["data"], key=lambda row: row["index"])
        vectors.extend(row["embedding"] for row in data)
    return np.asarray(vectors, dtype=np.float64)


def ollama_embed(base_url: str, model: str, texts: Sequence[str], *, batch_size: int = 32) -> np.ndarray:
    """Vectors from Ollama's ``/api/embed`` (inputs truncated to num_ctx)."""
    vectors: List[List[float]] = []
    for start in range(0, len(texts), batch_size):
        payload = {"model": model, "input": list(texts[start:start + batch_size]), "truncate": True}
        vectors.extend(_post_json(f"{base_url.rstrip('/')}/api/embed", payload)["embeddings"])
    return np.asarray(vectors, dtype=np.float64)


def _ollama_host() -> str:
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
    return host if host.startswith("http") else f"http://{host}"


@contextmanager
def _ollama_server(base: str, log: Path) -> Iterator[None]:
    """Use the running Ollama server, or start ``ollama serve`` for the duration."""
    try:
        _get_json(f"{base}/api/version")
    except OSError:
        if shutil.which("ollama") is None:
            raise RuntimeError("ollama not found on PATH: install Ollama to verify, or pass verify=False")
        with _process(["ollama", "serve"], f"{base}/api/version", 120, log):
            yield
        return
    yield


def _ollama_create(model_name: str, modelfile: Path, log: Path) -> None:
    """``ollama create`` through ``OllamaExporter``; failure is an error here."""
    from .ollama import OllamaExporter

    exporter = OllamaExporter(output_dir=modelfile.parent, model_name=model_name)
    with _ollama_server(_ollama_host(), log):
        if not exporter._create_ollama_model(modelfile):
            raise RuntimeError(f"ollama create {model_name} failed (see the log above)")


def ollama_capabilities(model_name: str, base_url: Optional[str] = None) -> List[str]:
    shown = _post_json(f"{(base_url or _ollama_host()).rstrip('/')}/api/show", {"model": model_name})
    return list(shown.get("capabilities") or [])


@contextmanager
def served_embedder(
    folder: Union[str, Path],
    *,
    endpoint: Optional[str] = None,
    startup_timeout: float = 900,
    gpu_memory_utilization: Optional[float] = None,
) -> Iterator[Callable[[Sequence[str]], np.ndarray]]:
    """Start (or attach to) the server for an exported folder; yield ``embed(texts)``.

    ``embed`` sends the texts as given: prompts are the caller's job, as for
    any client of the server.
    """
    folder = Path(folder)
    serving = json.loads((folder / SERVING_FILE).read_text(encoding="utf-8"))
    target = serving["target"]
    max_len = serving.get("max_seq_length")
    log = folder / f"{target}-server.log"
    if target == "ollama":
        name = serving["ollama_model_name"]
        base = endpoint or _ollama_host()
        with _ollama_server(base, log):
            capabilities = ollama_capabilities(name, base)
            if "embedding" not in capabilities:
                raise RuntimeError(
                    f"Ollama model {name} has capabilities {capabilities}, not 'embedding': "
                    "the GGUF lacks pooling_type metadata"
                )
            yield lambda texts: ollama_embed(base, name, texts)
        return

    extra = {"truncate_prompt_tokens": max_len} if target == "vllm" and max_len else None
    if endpoint:
        yield lambda texts: openai_embed(endpoint, texts, extra=extra)
        return
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    if target == "vllm":
        if shutil.which("vllm") is None:
            raise RuntimeError(
                "vllm not found: install aligntune[vllm] (Linux + CUDA) to verify, "
                "pass verify_endpoint= for a running server, or pass verify=False"
            )
        cmd = vllm_serve_command(
            folder, max_seq_length=max_len, port=port,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        ready = f"{base}/health"
    else:
        server = shutil.which("llama-server")
        if server is None:
            raise RuntimeError(
                "llama-server not found on PATH: install the llama.cpp release binaries "
                f"({serving['tool'].get('ref') or serving['tool'].get('dir')}) to verify, or pass verify=False"
            )
        cmd = llama_server_command(
            folder / serving["artefact"], pooling=serving["pooling"], max_seq_length=max_len,
            port=port, server=server,
        )
        ready = f"{base}/health"
    encode = _token_ids(folder, max_len) if target == "gguf" else None
    with _process(cmd, ready, startup_timeout, log):
        if encode is None:
            yield lambda texts: openai_embed(base, texts, extra=extra)
        else:
            yield lambda texts: openai_embed(base, encode(texts), extra=extra)


def _token_ids(folder: Path, max_len: Optional[int]) -> Optional[Callable[[Sequence[str]], List[Any]]]:
    """Cut inputs to ``max_len`` tokens as Sentence Transformers does, sent as token ids.

    llama-server refuses over-long inputs rather than truncating them; token
    ids from the source tokenizer (special tokens included) embed exactly
    like the same text sent as a string.
    """
    if not max_len or not (folder / "tokenizer.json").is_file():
        return None
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(folder))
    return lambda texts: [
        tokenizer(text, truncation=True, max_length=max_len)["input_ids"] for text in texts
    ]


def load_source_model(source: Union[str, Path], device: str = "cpu") -> Any:
    """The trusted reference: the source export, reloaded as training saved it."""
    import torch

    from aligntune.backends.unsloth.embedding.embedding import UnslothEmbeddingTrainer

    # float32 on CPU: the most exact reference, whatever dtype training used.
    return UnslothEmbeddingTrainer.load_export(
        str(source), device=device, load_in_4bit=False, dtype=torch.float32
    )


def verify_served(
    folder: Union[str, Path],
    source: Union[str, Path, Any],
    *,
    texts: Optional[Sequence[str]] = None,
    endpoint: Optional[str] = None,
    pass_cosine: float = PASS_COSINE,
    fail_cosine: float = FAIL_COSINE,
) -> Dict[str, Any]:
    """Compare the running server's vectors with the source model's, per role.

    The served side gets ``prompt + text`` (prompts from ``serving.json``);
    the source encodes with ``encode_query`` / ``encode_document``. Raises
    if the minimum cosine is below ``fail_cosine``; warns below ``pass_cosine``.
    """
    from aligntune.eval.metrics.embedding import compare_served_vectors

    folder = Path(folder)
    serving = json.loads((folder / SERVING_FILE).read_text(encoding="utf-8"))
    texts = list(texts or DEFAULT_VERIFY_TEXTS)
    report: Dict[str, Any] = {"texts": len(texts), "pass_cosine": pass_cosine, "fail_cosine": fail_cosine}
    with served_embedder(folder, endpoint=endpoint) as embed:
        # Loaded after the server is up, so a missing tool fails before the model load.
        model = load_source_model(source) if isinstance(source, (str, Path)) else source
        for role in ("query", "document"):
            prompt = serving["prompts"].get(role, "")
            served = embed([prompt + text for text in texts])
            report[role] = compare_served_vectors(model, served, texts, role=role, threshold=pass_cosine)
    worst = min(report[role]["min_cosine"] for role in ("query", "document"))
    report["min_cosine"] = worst
    report["passed"] = worst >= pass_cosine
    (folder / VERIFICATION_FILE).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verification ({serving['target']}): min cosine {worst:.6f} over {len(texts)} texts x 2 roles")
    if worst < fail_cosine:
        raise RuntimeError(
            f"Served vectors differ from the source: min cosine {worst:.4f} < {fail_cosine} "
            f"(see {VERIFICATION_FILE})"
        )
    if worst < pass_cosine:
        logger.warning("Served vectors are close but below %.3f (min cosine %.5f)", pass_cosine, worst)
    return report
