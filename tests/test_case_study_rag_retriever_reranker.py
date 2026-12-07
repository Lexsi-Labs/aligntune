"""Checks for notebooks/case_studies/rag_retriever_reranker_fiqa.ipynb.

Always: every code cell compiles; the notebook JSON (sources and any saved
outputs) holds no local absolute path or credential; and when outputs are saved, each results table
matches the RUN_LOG lines the evaluations printed.

With ALIGNTUNE_NB_SMOKE_RUN=1 the notebook is also executed top to bottom in
SMOKE mode (ALIGNTUNE_NB_SMOKE=1: tiny models from the Hub, synthetic rows,
2 training steps, CPU) with nbclient, and the same checks run on the result.
"""
import json
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "case_studies" / "rag_retriever_reranker_fiqa.ipynb"
DATASETS = ("fiqa", "scifact")
PIPELINES = (
    "base-retriever", "tuned-retriever", "base-retriever+tuned-minilm",
    "tuned-retriever+tuned-minilm", "tuned-retriever+base-minilm", "tuned-retriever+bge-reranker",
)
REFERENCE = "tuned-retriever"

FORBIDDEN = {
    "local absolute path": r"/Users/|/home/[a-z]|/private/var/|/private/tmp/|/content/drive|[A-Z]:\\\\Users",
    "Hugging Face token": r"hf_[A-Za-z0-9]{20,}",
    "GitHub token": r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_",
    "API key": r"sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}",
}


def _notebook(path=NOTEBOOK):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _source(cell):
    source = cell["source"]
    return source if isinstance(source, str) else "".join(source)


def _output_text(cell):
    parts = []
    for output in cell.get("outputs", []):
        text = output.get("text")
        if text is None:
            text = output.get("data", {}).get("text/plain", "")
        parts.append(text if isinstance(text, str) else "".join(text))
    return "\n".join(parts)


def _check_portable(raw_json):
    found = {name: re.findall(pattern, raw_json) for name, pattern in FORBIDDEN.items()}
    assert not {name: hits for name, hits in found.items() if hits}


def _check_table_matches_run_log(nb):
    """Each results table's nDCG@10, MRR@10, R@100 and delta equal the RUN_LOG values, to 4 places."""
    cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
    logged = {}
    for cell in cells:
        for line in _output_text(cell).splitlines():
            if line.startswith("RUN_LOG "):
                entry = json.loads(line[len("RUN_LOG "):])
                logged[entry["dataset"], entry["pipeline"]] = entry
    assert set(logged) == {(d, p) for d in DATASETS for p in PIPELINES}, sorted(logged)
    table_cell = next(cell for cell in cells if "PIPELINES = [" in _source(cell))
    rows, dataset = {}, None
    for line in _output_text(table_cell).splitlines():
        fields = line.split()
        if fields and fields[0].rstrip(":") in DATASETS and fields[0].endswith(":"):
            dataset = fields[0].rstrip(":")
        elif fields and fields[0] in PIPELINES and dataset is not None and (dataset, fields[0]) not in rows:
            rows[dataset, fields[0]] = [float(value) for value in fields[1:5]]
    assert set(rows) == set(logged), _output_text(table_cell)
    for (dataset, pipeline), (ndcg, mrr, recall, delta) in rows.items():
        expected = logged[dataset, pipeline]
        assert ndcg == pytest.approx(round(expected["ndcg@10"], 4), abs=1e-4)
        assert mrr == pytest.approx(round(expected["mrr@10"], 4), abs=1e-4)
        assert recall == pytest.approx(round(expected["recall@100"], 4), abs=1e-4)
        reference = logged[dataset, REFERENCE]["ndcg@10"]
        assert delta == pytest.approx(expected["ndcg@10"] - reference, abs=1.5e-4)


def test_every_code_cell_compiles():
    for index, cell in enumerate(_notebook()["cells"]):
        if cell["cell_type"] == "code":
            compile(_source(cell), f"{NOTEBOOK.name}[{index}]", "exec")


def test_notebook_is_portable_and_public():
    raw = NOTEBOOK.read_text(encoding="utf-8")
    _check_portable(raw)
    intro = _source(_notebook()["cells"][0])
    assert "Author: Pratinav Seth (Lexsi Labs, AI Safety)" in intro


def test_forbidden_patterns_catch_what_they_should():
    for sample in ("/Users/someone/x", "hf_" + "a" * 30):
        with pytest.raises(AssertionError):
            _check_portable(json.dumps({"source": sample}))


def test_saved_outputs_table_matches_run_log():
    nb = _notebook()
    if not any(cell.get("outputs") for cell in nb["cells"] if cell["cell_type"] == "code"):
        pytest.skip("notebook is committed without outputs")
    _check_table_matches_run_log(nb)


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("ALIGNTUNE_NB_SMOKE_RUN") != "1",
                    reason="set ALIGNTUNE_NB_SMOKE_RUN=1 to execute the notebook in SMOKE mode")
def test_notebook_runs_in_smoke_mode(tmp_path, monkeypatch):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    monkeypatch.setenv("ALIGNTUNE_NB_SMOKE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [str(ROOT / "src"), *filter(None, [os.environ.get("PYTHONPATH")])]))
    monkeypatch.delenv("ALIGNTUNE_NB_WORKDIR", raising=False)
    # Warnings print this machine's site-packages path, which the portability check rejects.
    monkeypatch.setenv("PYTHONWARNINGS", "ignore")
    # A "python3" kernel spec for this interpreter, ahead of any user or system one.
    spec = tmp_path / "jupyter" / "kernels" / "python3"
    spec.mkdir(parents=True)
    (spec / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Python 3", "language": "python",
    }))
    monkeypatch.setenv("JUPYTER_PATH", str(tmp_path / "jupyter"))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    nb = nbformat.read(str(NOTEBOOK), as_version=4)
    client = nbclient.NotebookClient(
        nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(run_dir)}},
    )
    client.execute()
    nbformat.write(nb, str(run_dir / "executed.ipynb"))  # kept in tmp_path for inspection
    executed = json.loads(nbformat.writes(nb))
    _check_table_matches_run_log(executed)
    _check_portable(nbformat.writes(nb))
    results = json.loads((run_dir / "rag_retriever_reranker_run" / "results.json").read_text())
    assert results["smoke"] is True
    assert {(r["dataset"], r["pipeline"]) for r in results["rows"]} == {
        (d, p) for d in DATASETS for p in PIPELINES}
    assert {c["verdict"] for c in results["comparisons"]} <= {
        "improved", "regressed", "no significant change"}
    for name, model_id in (("retriever", "sentence-transformers-testing/stsb-bert-tiny-safetensors"),
                           ("reranker", "cross-encoder/ms-marco-TinyBERT-L2-v2")):
        export = run_dir / "rag_retriever_reranker_run" / results["exports"][name]
        provenance = json.loads((export / "lexsi_provenance.json").read_text())
        assert provenance["inputs"][0]["kind"] == "model"
        assert provenance["inputs"][0]["ref"] == model_id
