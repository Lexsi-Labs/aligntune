"""Serving export for embedding models (vLLM, GGUF, Ollama).

Fast CPU tests with stand-ins: a fake llama.cpp converter, a fake
OpenAI-compatible server, fixture model folders. Tests that start the real
llama-server, Ollama or vLLM are marked ``serving`` and skipped unless
ALIGNTUNE_SERVING_TESTS=1 and the tools are installed.
"""

import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from aligntune.core.export import embedding as serving
from aligntune.core.export.embedding import (
    MODEL_TYPES,
    SERVING_SUPPORT,
    SERVING_TARGETS,
    UnsupportedServingTarget,
    check_serving_compatibility,
    detect_model_type,
    export_serving,
)
from aligntune.core.export import gguf as gguf_module
from aligntune.core.export.gguf import DEFAULT_LLAMA_CPP_REF, GGUFExporter, fetch_llama_cpp_source
from aligntune.eval.metrics.embedding import compare_served_vectors
from aligntune.utils.provenance import PROVENANCE_FILE, build_provenance, write_provenance

PROMPTS = {"query": "task: search result | query: ", "document": "title: none | text: "}


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) if not isinstance(data, str) else data, encoding="utf-8")


def _st_modules(folder: Path, modules, pooling="mean", dims=(768, 3072, 768)):
    entries = []
    for idx, (kind, path) in enumerate(modules):
        entries.append({"idx": idx, "name": str(idx), "path": path, "type": kind})
        if kind.endswith("Pooling") and "Splade" not in kind:
            _write(folder / path / "config.json", {
                "word_embedding_dimension": dims[0],
                f"pooling_mode_{ {'mean': 'mean_tokens', 'cls': 'cls_token', 'lasttoken': 'lasttoken', 'max': 'max_tokens'}[pooling] }": True,
            })
        if kind.endswith(".Dense"):
            first = path == "2_Dense"
            _write(folder / path / "config.json", {
                "in_features": dims[0] if first else dims[1],
                "out_features": dims[1] if first else dims[2],
            })
    _write(folder / "modules.json", entries)


def make_dense_gemma(folder: Path) -> Path:
    _st_modules(folder, [
        ("sentence_transformers.models.Transformer", ""),
        ("sentence_transformers.models.Pooling", "1_Pooling"),
        ("sentence_transformers.models.Dense", "2_Dense"),
        ("sentence_transformers.models.Dense", "3_Dense"),
        ("sentence_transformers.models.Normalize", "4_Normalize"),
    ])
    _write(folder / "config.json", {"architectures": ["Gemma3TextModel"], "hidden_size": 768})
    _write(folder / "config_sentence_transformers.json", {
        "prompts": {"query": "task: search result | query: ", "document": "title: none | text: ", "Retrieval-query": "x"},
        "default_prompt_name": None,
    })
    _write(folder / "sentence_bert_config.json", {"max_seq_length": 2048})
    _write(folder / "aligntune_embedding.json", {
        "max_seq_length": 256, "pooling_mode": "mean", "prompts": PROMPTS, "task": "retrieval",
        "dtype": "bfloat16", "load_in_4bit": False,
    })
    (folder / "model.safetensors").write_bytes(b"weights")
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    return folder


def make_dense_bert(folder: Path, *, dense: bool = False, pooling: str = "cls") -> Path:
    modules = [("sentence_transformers.models.Transformer", ""), ("sentence_transformers.models.Pooling", "1_Pooling")]
    if dense:
        modules.append(("sentence_transformers.models.Dense", "2_Dense"))
    modules.append(("sentence_transformers.models.Normalize", "3_Normalize"))
    _st_modules(folder, modules, pooling=pooling, dims=(384, 256, 256))
    _write(folder / "config.json", {"architectures": ["BertModel"], "hidden_size": 384})
    _write(folder / "sentence_bert_config.json", {"max_seq_length": 512})
    (folder / "model.safetensors").write_bytes(b"weights")
    return folder


def make_sparse(folder: Path) -> Path:
    _st_modules(folder, [
        ("sentence_transformers.sparse_encoder.models.MLMTransformer", ""),
        ("sentence_transformers.sparse_encoder.models.SpladePooling", "1_SpladePooling"),
    ])
    _write(folder / "config.json", {"architectures": ["DistilBertForMaskedLM"]})
    _write(folder / "config_sentence_transformers.json", {"model_type": "SparseEncoder"})
    return folder


def make_reranker(folder: Path) -> Path:
    _write(folder / "config.json", {"architectures": ["BertForSequenceClassification"]})
    _write(folder / "config_sentence_transformers.json", {"model_type": "CrossEncoder"})
    return folder


def make_colbert(folder: Path) -> Path:
    _st_modules(folder, [
        ("sentence_transformers.models.Transformer", ""),
        ("pylate.models.Dense.Dense", "1_Dense"),
    ])
    _write(folder / "config.json", {"architectures": ["BertModel"]})
    _write(folder / "config_sentence_transformers.json", {"do_query_expansion": True, "query_prefix": "[Q] "})
    return folder


MAKERS = {"dense": make_dense_gemma, "sparse": make_sparse, "reranker": make_reranker, "colbert": make_colbert}


@pytest.fixture
def fake_llama_cpp(tmp_path):
    """A stand-in llama.cpp folder whose converter records its argv and interpreter."""
    folder = tmp_path / "llama.cpp"
    folder.mkdir()
    (folder / "convert_hf_to_gguf.py").write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "out = Path(sys.argv[sys.argv.index('--outfile') + 1])\n"
        "out.write_bytes(b'GGUF' + b'\\0' * 16)\n"
        "Path(out.parent, 'converter_call.json').write_text(json.dumps({'argv': sys.argv[1:], 'python': sys.executable}))\n",
        encoding="utf-8",
    )
    return folder


@pytest.fixture
def no_tools(monkeypatch):
    """Pretend nothing is on PATH (llama-quantize, ollama, llama-server, vllm)."""
    real = shutil.which
    monkeypatch.setattr(serving.shutil, "which", lambda name, *a, **k: None if name in (
        "llama-quantize", "ollama", "llama-server", "vllm") else real(name, *a, **k))


# ---------------------------------------------------------------------------
# Test 5: refusals match the matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_model_type_is_detected_from_files(tmp_path, model_type):
    assert detect_model_type(MAKERS[model_type](tmp_path / model_type)) == model_type


@pytest.mark.parametrize("target", SERVING_TARGETS)
@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_compatibility_matches_matrix_for_every_pair(tmp_path, model_type, target):
    folder = MAKERS[model_type](tmp_path / model_type)
    if SERVING_SUPPORT[(model_type, target)] == "yes":
        info = check_serving_compatibility(folder, target)
        assert info["model_type"] == model_type
    else:
        with pytest.raises(UnsupportedServingTarget) as error:
            check_serving_compatibility(folder, target)
        assert model_type in str(error.value)
        # The refusal always names a target that works.
        assert any(name in str(error.value) for name in ("vLLM", "TEI", "llama.cpp", "PyLate"))


def test_matrix_covers_every_pair_and_only_dense_is_exported():
    assert set(SERVING_SUPPORT) == {(m, t) for m in MODEL_TYPES for t in SERVING_TARGETS}
    assert {pair for pair, status in SERVING_SUPPORT.items() if status == "yes"} == {
        ("dense", t) for t in SERVING_TARGETS
    }


def test_sparse_to_gguf_raises_and_names_vllm_and_tei(tmp_path, fake_llama_cpp):
    source = make_sparse(tmp_path / "sparse")
    with pytest.raises(UnsupportedServingTarget, match="vLLM") as error:
        export_serving(source, tmp_path / "out", "gguf", llama_cpp_dir=fake_llama_cpp, verify=False)
    assert "TEI" in str(error.value)
    assert not (tmp_path / "out").exists()


def test_reranker_to_ollama_names_working_servers(tmp_path):
    with pytest.raises(UnsupportedServingTarget, match="rerank") as error:
        check_serving_compatibility(make_reranker(tmp_path / "r"), "ollama")
    assert "vLLM" in str(error.value) and "llama.cpp" in str(error.value)


def test_gguf_refuses_dense_modules_llama_cpp_would_drop(tmp_path):
    source = make_dense_bert(tmp_path / "bert", dense=True)
    with pytest.raises(UnsupportedServingTarget, match="vllm"):
        check_serving_compatibility(source, "gguf")
    assert check_serving_compatibility(source, "vllm")["dense_modules"] == ["2_Dense"]


def test_unservable_pooling_is_refused(tmp_path):
    source = make_dense_bert(tmp_path / "bert", pooling="max")
    for target in SERVING_TARGETS:
        with pytest.raises(UnsupportedServingTarget, match="Pooling 'max'"):
            check_serving_compatibility(source, target)


def test_unknown_target_and_vllm_quantization_are_rejected(tmp_path):
    source = make_dense_gemma(tmp_path / "g")
    with pytest.raises(ValueError, match="Unknown serving target"):
        check_serving_compatibility(source, "tgi")
    with pytest.raises(ValueError, match="quantization"):
        export_serving(source, tmp_path / "out", "vllm", quantization="Q8_0", verify=False)


# ---------------------------------------------------------------------------
# GGUF with a stand-in converter
# ---------------------------------------------------------------------------


def test_gguf_command_has_dense_flag_and_this_interpreter(tmp_path, fake_llama_cpp, no_tools):
    source = make_dense_gemma(tmp_path / "gemma")
    artefact = export_serving(
        source, tmp_path / "out", "gguf", llama_cpp_dir=fake_llama_cpp, verify=False
    )
    assert Path(artefact).name == "model-f16.gguf" and Path(artefact).read_bytes().startswith(b"GGUF")
    call = json.loads((tmp_path / "out" / "converter_call.json").read_text())
    assert "--sentence-transformers-dense-modules" in call["argv"]
    assert call["argv"][call["argv"].index("--outtype") + 1] == "f16"
    assert Path(call["python"]).resolve() == Path(sys.executable).resolve()
    assert not (tmp_path / "out" / "_merged").exists()


def test_gguf_without_dense_modules_has_no_dense_flag(tmp_path, fake_llama_cpp, no_tools):
    source = make_dense_bert(tmp_path / "bert")
    export_serving(source, tmp_path / "out", "gguf", llama_cpp_dir=fake_llama_cpp, verify=False)
    call = json.loads((tmp_path / "out" / "converter_call.json").read_text())
    assert "--sentence-transformers-dense-modules" not in call["argv"]


def test_serving_json_has_prompts_pooling_and_is_printed(tmp_path, fake_llama_cpp, no_tools, capsys):
    source = make_dense_gemma(tmp_path / "gemma")
    export_serving(source, tmp_path / "out", "gguf", llama_cpp_dir=fake_llama_cpp, verify=False)
    spec = json.loads((tmp_path / "out" / "serving.json").read_text())
    assert spec["prompts"] == PROMPTS
    assert spec["pooling"] == "mean" and spec["normalize"] is True
    assert spec["max_seq_length"] == 256 and spec["embedding_dimension"] == 768
    assert spec["dense_modules"] == ["2_Dense", "3_Dense"]
    assert spec["serve_command"][:4] == ["llama-server", "-m", "model-f16.gguf", "--embedding"]
    command = spec["serve_command"]
    assert command[command.index("-np") + 1] == "4" and command[command.index("-c") + 1] == "1024"
    assert any("Matryoshka" in note for note in spec["notes"])
    printed = capsys.readouterr().out
    assert PROMPTS["query"] in printed and PROMPTS["document"] in printed


def test_quantization_without_llama_quantize_raises(tmp_path, fake_llama_cpp, no_tools):
    source = make_dense_gemma(tmp_path / "gemma")
    with pytest.raises(RuntimeError, match="llama-quantize"):
        export_serving(source, tmp_path / "out", "gguf", quantization="Q8_0",
                       llama_cpp_dir=fake_llama_cpp, verify=False)
    assert not (tmp_path / "out").exists()


def test_quantization_uses_text_exporter_quantize(tmp_path, fake_llama_cpp, monkeypatch):
    source = make_dense_gemma(tmp_path / "gemma")
    monkeypatch.setattr(serving.shutil, "which", lambda name, *a, **k: "llama-quantize" if name == "llama-quantize" else None)
    calls = []

    def fake_quantize(self, path):
        calls.append(self.quantization)
        out = Path(path).parent / f"{Path(path).stem}_{self.quantization}.gguf"
        out.write_bytes(b"GGUF-q")
        return out

    monkeypatch.setattr(GGUFExporter, "_quantize_gguf", fake_quantize)
    artefact = export_serving(source, tmp_path / "out", "gguf", quantization="Q4_K_M",
                              llama_cpp_dir=fake_llama_cpp, verify=False)
    assert calls == ["Q4_K_M"] and Path(artefact).name == "model-f16_Q4_K_M.gguf"
    assert json.loads((tmp_path / "out" / "serving.json").read_text())["artefact"] == "model-f16_Q4_K_M.gguf"


def test_unknown_quantization_preset_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown quantization"):
        export_serving(make_dense_gemma(tmp_path / "g"), tmp_path / "o", "gguf", quantization="Q9", verify=False)


# ---------------------------------------------------------------------------
# Ollama, vLLM, provenance
# ---------------------------------------------------------------------------


def test_ollama_modelfile_has_no_sampling_or_system(tmp_path, fake_llama_cpp, no_tools):
    source = make_dense_gemma(tmp_path / "gemma")
    modelfile = Path(export_serving(
        source, tmp_path / "out", "ollama", llama_cpp_dir=fake_llama_cpp, verify=False
    ))
    text = modelfile.read_text()
    for banned in ("temperature", "top_p", "top_k", "SYSTEM"):
        assert banned not in text
    assert text.splitlines() == ["FROM ./model-f16.gguf", "PARAMETER num_ctx 256"]


def test_ollama_verify_without_ollama_fails(tmp_path, fake_llama_cpp, no_tools):
    with pytest.raises(RuntimeError, match="ollama not found"):
        export_serving(make_dense_gemma(tmp_path / "g"), tmp_path / "out", "ollama",
                       llama_cpp_dir=fake_llama_cpp, verify=True)


def test_vllm_folder_carries_trained_prompts_and_length(tmp_path, no_tools):
    source = make_dense_gemma(tmp_path / "gemma")
    artefact = Path(export_serving(source, tmp_path / "out", "vllm", verify=False))
    assert artefact == tmp_path / "out"
    st_config = json.loads((artefact / "config_sentence_transformers.json").read_text())
    assert st_config["prompts"]["query"] == PROMPTS["query"]
    assert st_config["prompts"]["Retrieval-query"] == "x"
    assert json.loads((artefact / "sentence_bert_config.json").read_text())["max_seq_length"] == 256
    spec = json.loads((artefact / "serving.json").read_text())
    assert spec["serve_command"][:2] == ["vllm", "serve"]
    assert ["--runner", "pooling"] == spec["serve_command"][3:5]
    assert "--max-model-len" in spec["serve_command"]


def test_verify_without_vllm_fails_instead_of_passing(tmp_path, no_tools):
    with pytest.raises(RuntimeError, match="vllm not found"):
        export_serving(make_dense_gemma(tmp_path / "g"), tmp_path / "out", "vllm",
                       verify=True, verify_texts=["a"])


@pytest.mark.parametrize("target", SERVING_TARGETS)
def test_provenance_has_method_parent_and_tool_ref(tmp_path, fake_llama_cpp, no_tools, target):
    source = make_dense_gemma(tmp_path / "parent-export")
    write_provenance(source, build_provenance("embedding_finetune", base_model="google/embeddinggemma-300m"))
    export_serving(source, tmp_path / "out", target, llama_cpp_dir=fake_llama_cpp,
                   llama_cpp_ref="b9999", verify=False)
    record = json.loads((tmp_path / "out" / PROVENANCE_FILE).read_text())
    assert record["method"] == f"export.{target}"
    assert record["base_model"] == "parent-export"
    assert record["inputs"][0]["provenance"]["method"] == "embedding_finetune"
    tool = record["params"]["tool"]
    if target == "vllm":
        assert tool["name"] == "vllm" and "version" in tool
    else:
        # a local checkout was used (llama_cpp_dir), so its folder is recorded, not the tag asked for
        assert tool["name"] == "llama.cpp" and tool["dir"] == fake_llama_cpp.name and "ref" not in tool


def test_non_empty_output_needs_overwrite(tmp_path, no_tools):
    source = make_dense_gemma(tmp_path / "g")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "x").write_text("x")
    with pytest.raises(FileExistsError):
        export_serving(source, tmp_path / "out", "vllm", verify=False)
    export_serving(source, tmp_path / "out", "vllm", verify=False, overwrite=True)
    assert not (tmp_path / "out" / "x").exists()



def test_output_inside_or_around_the_source_is_refused(tmp_path, no_tools):
    source = make_dense_gemma(tmp_path / "g")
    for output in (source, source / "served", tmp_path):
        with pytest.raises(ValueError, match="outside the source"):
            export_serving(source, output, "vllm", verify=False, overwrite=True)
    assert (source / "modules.json").is_file()

# ---------------------------------------------------------------------------
# llama.cpp pin (decision 1)
# ---------------------------------------------------------------------------


def _fake_tarball(path: Path, ref: str) -> None:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in (
            (f"llama.cpp-{ref}/convert_hf_to_gguf.py", b"print('convert')\n"),
            (f"llama.cpp-{ref}/conversion/__init__.py", b""),
            (f"llama.cpp-{ref}/gguf-py/gguf/__init__.py", b""),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def _pinned_fake_tarball(tmp_path, monkeypatch, ref="b7000", tamper=False):
    """A fake source tarball for ``ref``, pinned by its sha256 (or a wrong one with ``tamper``)."""
    archive = tmp_path / f"{ref}-fake.tar.gz"
    _fake_tarball(archive, ref)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setitem(gguf_module.LLAMA_CPP_PINS, ref, ("c0ffee", "0" * 64 if tamper else digest))
    urls = []

    def fake_retrieve(url, filename):
        urls.append(url)
        shutil.copyfile(archive, filename)

    monkeypatch.setattr("aligntune.core.export.gguf.urllib.request.urlretrieve", fake_retrieve)
    return urls


def test_pin_is_a_real_tag_setting_and_whole_source_is_fetched(tmp_path, monkeypatch):
    assert DEFAULT_LLAMA_CPP_REF != "b3691" and int(DEFAULT_LLAMA_CPP_REF[1:]) >= 6718
    commit, digest = gguf_module.LLAMA_CPP_PINS[DEFAULT_LLAMA_CPP_REF]
    assert len(commit) == 40 and len(digest) == 64
    urls = _pinned_fake_tarball(tmp_path, monkeypatch)
    folder = fetch_llama_cpp_source("b7000", cache_dir=tmp_path / "cache")
    assert urls == ["https://github.com/ggml-org/llama.cpp/archive/c0ffee.tar.gz"]
    assert (folder / "conversion" / "__init__.py").is_file() and (folder / "gguf-py").is_dir()
    assert fetch_llama_cpp_source("b7000", cache_dir=tmp_path / "cache") == folder and len(urls) == 1


def test_checksum_mismatch_is_refused_before_extraction(tmp_path, monkeypatch):
    _pinned_fake_tarball(tmp_path, monkeypatch, tamper=True)
    with pytest.raises(RuntimeError, match="sha256"):
        fetch_llama_cpp_source("b7000", cache_dir=tmp_path / "cache")
    assert not (tmp_path / "cache" / "b7000").exists()


def test_unpinned_ref_is_not_downloaded(tmp_path, monkeypatch):
    def fail(url, filename):
        raise AssertionError("an unpinned ref must not be downloaded")

    monkeypatch.setattr("aligntune.core.export.gguf.urllib.request.urlretrieve", fail)
    with pytest.raises(RuntimeError, match="ALIGNTUNE_LLAMA_CPP_DIR"):
        fetch_llama_cpp_source("b9999", cache_dir=tmp_path)


def test_interrupted_download_folder_is_replaced(tmp_path, monkeypatch):
    stale = tmp_path / "cache" / "b7000"
    (stale / "conversion").mkdir(parents=True)  # extraction cut short: no converter
    _pinned_fake_tarball(tmp_path, monkeypatch)
    folder = fetch_llama_cpp_source("b7000", cache_dir=tmp_path / "cache")
    assert folder == stale and (folder / "convert_hf_to_gguf.py").is_file()


def test_text_gguf_exporter_uses_the_pinned_ref(tmp_path, monkeypatch):
    monkeypatch.delenv("ALIGNTUNE_LLAMA_CPP_REF", raising=False)
    assert GGUFExporter(output_dir=tmp_path).llama_cpp_ref == DEFAULT_LLAMA_CPP_REF
    monkeypatch.setenv("ALIGNTUNE_LLAMA_CPP_REF", "b8000")
    exporter = GGUFExporter(output_dir=tmp_path)
    assert exporter.llama_cpp_ref == "b8000"
    seen = {}
    monkeypatch.setattr(
        "aligntune.core.export.gguf.fetch_llama_cpp_source",
        lambda ref, *a, **k: seen.setdefault("ref", ref) and tmp_path,
    )
    assert exporter._download_llama_cpp_converter(tmp_path) == tmp_path / "convert_hf_to_gguf.py"
    assert seen["ref"] == "b8000"


def test_failed_download_error_names_the_setting(tmp_path, monkeypatch):
    def fail(url, filename):
        raise OSError("HTTP Error 404")

    monkeypatch.setattr("aligntune.core.export.gguf.urllib.request.urlretrieve", fail)
    with pytest.raises(RuntimeError, match="ALIGNTUNE_LLAMA_CPP_DIR"):
        fetch_llama_cpp_source(DEFAULT_LLAMA_CPP_REF, cache_dir=tmp_path)


# ---------------------------------------------------------------------------
# compare_served_vectors and verification against a stand-in server
# ---------------------------------------------------------------------------


class PromptedModel:
    """Encodes with ST-style prompts: the vector depends on prompt + text."""

    prompts = PROMPTS

    @staticmethod
    def vector(text):
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        return rng.normal(size=8)

    def encode(self, texts, prompt="", **kwargs):
        return np.stack([self.vector(prompt + t) for t in texts])

    def encode_query(self, texts, **kwargs):
        return self.encode(texts, prompt=self.prompts["query"])

    def encode_document(self, texts, **kwargs):
        return self.encode(texts, prompt=self.prompts["document"])


def test_compare_served_vectors_known_vectors():
    reference = np.array([[1.0, 0, 0], [0, 1.0, 0], [1.0, 1.0, 1.0]])
    same = compare_served_vectors(reference, reference * 5, role="document")
    assert same["min_cosine"] == pytest.approx(1.0) and same["passed"] and same["max_abs_diff"] < 1e-12
    rotated = reference.copy()
    rotated[1] = [0, np.cos(0.1), np.sin(0.1)]
    report = compare_served_vectors(reference, rotated, role="query")
    assert report["worst_index"] == 1 and report["min_cosine"] == pytest.approx(np.cos(0.1))
    assert not report["passed"]
    cut = compare_served_vectors(reference, rotated, role="query", dimension=2)
    assert cut["dimension"] == 2 and cut["min_cosine"] == pytest.approx(1.0)


def test_compare_served_vectors_encodes_source_with_role_prompts():
    model, texts = PromptedModel(), ["a", "b"]
    served = np.stack([model.vector(PROMPTS["query"] + t) for t in texts])
    assert compare_served_vectors(model, served, texts, role="query")["min_cosine"] == pytest.approx(1.0)
    assert compare_served_vectors(model, served, texts, role="document")["min_cosine"] < 0.99


def test_compare_served_vectors_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        compare_served_vectors(np.ones((2, 3)), np.ones((2, 4)), role="query")
    with pytest.raises(ValueError):
        compare_served_vectors(np.ones((2, 3)), np.ones((2, 3)), ["a"], role="query")


class _Handler(BaseHTTPRequestHandler):
    transform = staticmethod(lambda text: PromptedModel.vector(text))

    def log_message(self, *args):
        pass

    def _send(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"data": [{"id": "stand-in"}]})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert request["model"] == "stand-in"
        self._send({"data": [
            {"index": i, "embedding": list(self.transform(text))} for i, text in enumerate(request["input"])
        ]})


@pytest.fixture
def stand_in_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def _vllm_export(tmp_path):
    source = make_dense_gemma(tmp_path / "gemma")
    export_serving(source, tmp_path / "out", "vllm", verify=False)
    return tmp_path / "out"


def test_verify_against_stand_in_server_passes(tmp_path, no_tools, stand_in_server):
    folder = _vllm_export(tmp_path)
    report = serving.verify_served(folder, PromptedModel(), texts=["x", "y", "z"], endpoint=stand_in_server)
    assert report["passed"] and report["min_cosine"] == pytest.approx(1.0)
    assert json.loads((folder / "verification.json").read_text())["query"]["count"] == 3


def test_verify_fails_when_server_differs(tmp_path, no_tools, stand_in_server, monkeypatch):
    folder = _vllm_export(tmp_path)
    # A server that ignores the prompt: the no-prompts arm must visibly fail.
    monkeypatch.setattr(_Handler, "transform", staticmethod(
        lambda text: PromptedModel.vector(text.split(": ")[-1])))
    with pytest.raises(RuntimeError, match="differ from the source"):
        serving.verify_served(folder, PromptedModel(), texts=["x", "y"], endpoint=stand_in_server)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_export_task_embedding_dry_run(tmp_path, fake_llama_cpp, no_tools, monkeypatch):
    from typer.testing import CliRunner

    from aligntune.cli.export import app

    source = make_dense_gemma(tmp_path / "gemma")
    monkeypatch.setenv("ALIGNTUNE_LLAMA_CPP_DIR", str(fake_llama_cpp))
    runner = CliRunner()
    result = runner.invoke(app, ["gguf", str(source), "--task", "embedding", "-o", str(tmp_path / "g"), "--no-verify"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "g" / "model-f16.gguf").is_file() and "serving.json" in result.output
    result = runner.invoke(app, ["vllm", str(source), "-o", str(tmp_path / "v"), "--no-verify"])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, ["gguf", str(make_sparse(tmp_path / "s")), "--task", "embedding",
                                 "-o", str(tmp_path / "s-out"), "--no-verify"])
    assert result.exit_code == 1 and "TEI" in result.output
    result = runner.invoke(app, ["gguf", str(source), "--task", "audio"])
    assert result.exit_code == 1


def test_cli_embedding_refuses_another_converter(tmp_path, fake_llama_cpp, no_tools, monkeypatch):
    from typer.testing import CliRunner

    from aligntune.cli.export import app

    source = make_dense_gemma(tmp_path / "gemma")
    monkeypatch.setenv("ALIGNTUNE_LLAMA_CPP_DIR", str(fake_llama_cpp))
    result = CliRunner().invoke(app, ["gguf", str(source), "--task", "embedding", "--converter", "unsloth",
                                      "-o", str(tmp_path / "g"), "--no-verify"])
    assert result.exit_code == 1 and "--converter" in result.output
    assert not (tmp_path / "g").exists()


@pytest.fixture
def ollama_on_path(monkeypatch):
    """``ollama`` found on PATH; ``ollama create`` recorded instead of run."""
    real = shutil.which
    monkeypatch.setattr(serving.shutil, "which", lambda name, *a, **k: "/usr/bin/ollama" if name == "ollama"
                        else None if name in ("llama-quantize", "llama-server", "vllm") else real(name, *a, **k))
    monkeypatch.setattr(serving, "_tool_version", lambda cmd: "0.0-test")
    created = []
    monkeypatch.setattr(serving, "_ollama_create", lambda name, modelfile, log: created.append(name))
    return created


def test_ollama_no_verify_does_not_create_unless_asked(tmp_path, fake_llama_cpp, ollama_on_path):
    source = make_dense_gemma(tmp_path / "gemma")
    export_serving(source, tmp_path / "a", "ollama", llama_cpp_dir=fake_llama_cpp, verify=False)
    assert ollama_on_path == []
    export_serving(source, tmp_path / "b", "ollama", llama_cpp_dir=fake_llama_cpp, verify=False,
                   ollama_create=True, ollama_model_name="x:latest")
    assert ollama_on_path == ["x:latest"]
    with pytest.raises(ValueError, match="ollama_create"):
        export_serving(source, tmp_path / "c", "ollama", llama_cpp_dir=fake_llama_cpp, ollama_create=False)


def test_cli_ollama_create_flag_is_honoured(tmp_path, fake_llama_cpp, ollama_on_path, monkeypatch):
    from typer.testing import CliRunner

    from aligntune.cli.export import app

    source = make_dense_gemma(tmp_path / "gemma")
    monkeypatch.setenv("ALIGNTUNE_LLAMA_CPP_DIR", str(fake_llama_cpp))
    runner = CliRunner()
    result = runner.invoke(app, ["ollama", str(source), "--task", "embedding", "-o", str(tmp_path / "a"),
                                 "--name", "a:latest", "--no-verify"])
    assert result.exit_code == 0, result.output
    assert ollama_on_path == []
    result = runner.invoke(app, ["ollama", str(source), "--task", "embedding", "-o", str(tmp_path / "b"),
                                 "--name", "b:latest", "--no-verify", "--create"])
    assert result.exit_code == 0, result.output
    assert ollama_on_path == ["b:latest"]


class _StatusHandler(BaseHTTPRequestHandler):
    statuses = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        code = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        self.send_response(code)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"no")


@pytest.fixture
def status_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StatusHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/health"
    server.shutdown()


def test_wait_ready_fails_fast_on_4xx(status_server, monkeypatch):
    monkeypatch.setattr(_StatusHandler, "statuses", [404])
    with pytest.raises(RuntimeError, match="HTTP 404"):
        serving._wait_ready(status_server, None, timeout=30)


def test_wait_ready_waits_through_5xx_until_2xx(status_server, monkeypatch):
    monkeypatch.setattr(_StatusHandler, "statuses", [503, 503, 200])
    monkeypatch.setattr(serving.time, "sleep", lambda seconds: None)
    serving._wait_ready(status_server, None, timeout=30)
    assert _StatusHandler.statuses == [200]


# ---------------------------------------------------------------------------
# Real tools (behind the marker)
# ---------------------------------------------------------------------------

REAL = os.environ.get("ALIGNTUNE_SERVING_TESTS") == "1"
REAL_SOURCE = os.environ.get("ALIGNTUNE_SERVING_SOURCE", "BAAI/bge-small-en-v1.5")


@pytest.mark.serving
@pytest.mark.skipif(not REAL or shutil.which("llama-server") is None, reason="needs ALIGNTUNE_SERVING_TESTS=1 and llama-server")
def test_real_gguf_round_trip(tmp_path):
    from sentence_transformers import SentenceTransformer

    source = tmp_path / "source"
    SentenceTransformer(REAL_SOURCE, device="cpu").save(str(source))
    export_serving(source, tmp_path / "gguf", "gguf", verify=True)
    report = json.loads((tmp_path / "gguf" / "verification.json").read_text())
    assert report["min_cosine"] >= 0.999


@pytest.mark.serving
@pytest.mark.skipif(not REAL or shutil.which("ollama") is None, reason="needs ALIGNTUNE_SERVING_TESTS=1 and ollama")
def test_real_ollama_round_trip(tmp_path):
    from sentence_transformers import SentenceTransformer

    source = tmp_path / "source"
    SentenceTransformer(REAL_SOURCE, device="cpu").save(str(source))
    export_serving(source, tmp_path / "ollama", "ollama", ollama_model_name="aligntune-test:latest", verify=True)
    report = json.loads((tmp_path / "ollama" / "verification.json").read_text())
    assert report["min_cosine"] >= 0.999


@pytest.mark.serving
@pytest.mark.skipif(not REAL or shutil.which("vllm") is None, reason="needs ALIGNTUNE_SERVING_TESTS=1 and vllm")
def test_real_vllm_round_trip(tmp_path):
    from sentence_transformers import SentenceTransformer

    source = tmp_path / "source"
    SentenceTransformer(REAL_SOURCE, device="cpu").save(str(source))
    export_serving(source, tmp_path / "vllm", "vllm", verify=True)
    report = json.loads((tmp_path / "vllm" / "verification.json").read_text())
    assert report["min_cosine"] >= 0.999


def test_trainer_export_serving_writes_source_then_target(tmp_path, fake_llama_cpp, no_tools, monkeypatch):
    from aligntune.core.embedding.trainer_base import EmbeddingTrainerBase

    calls = []

    class Trainer(EmbeddingTrainerBase):
        prepare_data = build_loss = train = evaluate = lambda self, *a, **k: None

        def export(self, output_dir, *, merged=False, overwrite=False):
            calls.append((Path(output_dir).name, merged))
            return str(make_dense_gemma(Path(output_dir)))

    monkeypatch.setenv("ALIGNTUNE_LLAMA_CPP_DIR", str(fake_llama_cpp))
    artefact = Trainer(config=None).export_serving(str(tmp_path / "served"), "gguf", verify=False)
    assert calls == [("source", False)]
    assert Path(artefact) == tmp_path / "served" / "gguf" / "model-f16.gguf"
    record = json.loads((tmp_path / "served" / "gguf" / PROVENANCE_FILE).read_text())
    assert record["base_model"] == "source" and record["method"] == "export.gguf"


def test_merged_folder_gets_tokenizer_files_from_the_base(tmp_path, no_tools):
    base = tmp_path / "base"
    base.mkdir()
    (base / "tokenizer.model").write_bytes(b"spm")
    source = make_dense_gemma(tmp_path / "gemma")
    config = json.loads((source / "config.json").read_text())
    _write(source / "config.json", {**config, "_name_or_path": str(base)})
    export_serving(source, tmp_path / "out", "vllm", verify=False)
    assert (tmp_path / "out" / "tokenizer.model").read_bytes() == b"spm"


def test_saved_config_reloads_the_window_the_model_ran_with(tmp_path):
    # transformers 5.15 saved the halved window and halved it again on reload;
    # 5.16 (the package floor) fixed it upstream (huggingface/transformers#47940).
    transformers = pytest.importorskip("transformers")
    config_class = getattr(transformers, "Gemma3TextConfig", None)
    if config_class is None:
        pytest.skip("transformers without Gemma 3")
    config = config_class(
        vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
        num_attention_heads=1, num_key_value_heads=1, head_dim=8,
        sliding_window=512, use_bidirectional_attention=True,
    )
    config.save_pretrained(tmp_path)
    reloaded = transformers.AutoConfig.from_pretrained(tmp_path)
    assert reloaded.sliding_window == config.sliding_window


def test_trainer_export_serving_rejects_unknown_target_before_exporting(tmp_path):
    from aligntune.core.embedding.trainer_base import EmbeddingTrainerBase

    class Trainer(EmbeddingTrainerBase):
        prepare_data = build_loss = train = evaluate = lambda self, *a, **k: None

        def export(self, output_dir, *, merged=False, overwrite=False):
            raise AssertionError("export must not run for an unknown target")

    trainer = Trainer(config=None)
    assert trainer.serving_model_type == "dense"
    with pytest.raises(ValueError, match="Unknown serving target"):
        trainer.export_serving(str(tmp_path / "out"), "tei", verify=False)
    assert not (tmp_path / "out").exists()


def test_converter_identity_names_a_local_checkout_not_the_pinned_ref(tmp_path, monkeypatch):
    from aligntune.core.export.gguf import LLAMA_CPP_DIR_ENV, converter_identity

    monkeypatch.delenv(LLAMA_CPP_DIR_ENV, raising=False)
    assert converter_identity("b12099") == {"ref": "b12099"}
    assert converter_identity("b12099", llama_cpp_dir=tmp_path / "checkout") == {"dir": "checkout"}
    monkeypatch.setenv(LLAMA_CPP_DIR_ENV, str(tmp_path / "from-env"))
    assert converter_identity("b12099") == {"dir": "from-env"}
