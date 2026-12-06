"""Checks for notebooks/case_studies/embedding_st_fiqa_mps.ipynb.

Same checks as test_case_study_embedding_st.py (every code cell compiles; no local
path or credential in the notebook JSON; the saved results table matches the
RUN_LOG lines), plus the device helper: the device the notebook printed is the one
its model parameters sat on.

With ALIGNTUNE_NB_SMOKE_RUN=1 the notebook is also executed top to bottom in
SMOKE mode (ALIGNTUNE_NB_SMOKE=1: tiny models, synthetic rows, 2 training steps; on
a Mac the device is mps, elsewhere cpu or cuda) with nbclient.
"""
import json
import os
import re
import sys
from pathlib import Path

import pytest

from test_case_study_embedding_st import (
    ARMS, _check_portable, _check_table_matches_run_log, _notebook, _output_text, _source,
)

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "case_studies" / "embedding_st_fiqa_mps.ipynb"


def _check_device_lines(nb):
    text = "\n".join(_output_text(cell) for cell in nb["cells"] if cell["cell_type"] == "code")
    picked = re.search(r"device=(cuda|mps|cpu)\b", text).group(1)
    on_device = re.findall(r"parameters on (\w+)", text)
    assert len(on_device) == 3 and set(on_device) == {picked}, (picked, on_device)


def test_every_code_cell_compiles():
    for index, cell in enumerate(_notebook(NOTEBOOK)["cells"]):
        if cell["cell_type"] == "code":
            compile(_source(cell), f"{NOTEBOOK.name}[{index}]", "exec")


def test_notebook_is_portable_and_public():
    _check_portable(NOTEBOOK.read_text(encoding="utf-8"))
    assert "Author: Pratinav Seth (Lexsi Labs, AI Safety)" in _source(_notebook(NOTEBOOK)["cells"][0])


def test_saved_outputs_table_and_device_match():
    nb = _notebook(NOTEBOOK)
    if not any(cell.get("outputs") for cell in nb["cells"] if cell["cell_type"] == "code"):
        pytest.skip("notebook is committed without outputs")
    _check_table_matches_run_log(nb)
    _check_device_lines(nb)


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("ALIGNTUNE_NB_SMOKE_RUN") != "1",
                    reason="set ALIGNTUNE_NB_SMOKE_RUN=1 to execute the notebook in SMOKE mode")
def test_notebook_runs_in_smoke_mode(tmp_path, monkeypatch):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    monkeypatch.setenv("ALIGNTUNE_NB_SMOKE", "1")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [str(ROOT / "src"), *filter(None, [os.environ.get("PYTHONPATH")])]))
    monkeypatch.delenv("ALIGNTUNE_NB_WORKDIR", raising=False)
    monkeypatch.setenv("PYTHONWARNINGS", "ignore")  # warnings print this machine's site-packages path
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
    nbclient.NotebookClient(
        nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(run_dir)}},
    ).execute()
    executed = json.loads(nbformat.writes(nb))
    _check_table_matches_run_log(executed)
    _check_device_lines(executed)
    _check_portable(nbformat.writes(nb))
    results = json.loads((run_dir / "embedding_st_fiqa_mps_run" / "results.json").read_text())
    assert results["smoke"] is True and set(results["results"]) == set(ARMS)
