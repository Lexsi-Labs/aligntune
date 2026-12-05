"""Checks for notebooks/case_studies/loop_inkling_unsloth.ipynb.

Always: every code cell compiles; the notebook JSON (sources and any saved
outputs) holds no local absolute path or credential; and when outputs are saved, the per-depth table
matches the RUN_LOG lines the evaluation printed.

With ALIGNTUNE_NB_SMOKE_RUN=1 the notebook is also executed top to bottom in
SMOKE mode (ALIGNTUNE_NB_SMOKE=1: a tiny random Inkling on CPU, the real
Inkling tokenizer and a few GSM8K questions from the Hub; the 4-bit load,
training and Unsloth reload are skipped) with nbclient, and the same checks
run on the result.
"""
import json
import os
import sys
from pathlib import Path

import pytest

from test_case_study_embedding_st import _check_portable, _notebook, _output_text, _source

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "case_studies" / "loop_inkling_unsloth.ipynb"


def _check_table_matches_run_log(nb):
    """The table cell's rows equal the per-depth RUN_LOG values, to 4 places."""
    cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
    logged = {}
    for cell in cells:
        for line in _output_text(cell).splitlines():
            if line.startswith("RUN_LOG "):
                entry = json.loads(line[len("RUN_LOG "):])
                if entry["stage"] == "eval":
                    logged[(entry["model"], entry["depth"])] = entry
    assert logged, "no per-depth RUN_LOG lines"
    table_cell = next(cell for cell in cells if "display(table.round(4))" in _source(cell))
    rows, model = {}, None
    for line in _output_text(table_cell).splitlines():
        fields = line.split()
        if fields and fields[0] in ("adapter", "base"):
            model, fields = fields[0], fields[1:]
        if model and len(fields) == 4 and fields[0].isdigit():
            rows[(model, int(fields[0]))] = fields[1:]
    assert set(rows) == set(logged), _output_text(table_cell)
    for key, (accuracy, tokens_per_second, peak) in rows.items():
        expected = logged[key]
        assert float(accuracy) == pytest.approx(round(expected["accuracy"], 4), abs=1e-4)
        assert float(tokens_per_second) == pytest.approx(round(expected["tokens_per_second"], 4), abs=1e-4)
        if expected["peak_gib"] is None:
            assert peak in ("NaN", "None")
        else:
            assert float(peak) == pytest.approx(round(expected["peak_gib"], 4), abs=1e-4)


def test_every_code_cell_compiles():
    for index, cell in enumerate(_notebook(NOTEBOOK)["cells"]):
        if cell["cell_type"] == "code":
            compile(_source(cell), f"{NOTEBOOK.name}[{index}]", "exec")


def test_notebook_is_portable_and_public():
    _check_portable(NOTEBOOK.read_text(encoding="utf-8"))
    nb = _notebook(NOTEBOOK)
    assert "Author: Pratinav Seth (Lexsi Labs, AI Safety)" in _source(nb["cells"][0])
    install = _source(nb["cells"][1])
    assert "aligntune[unsloth]" in install and "third_party" not in install


def test_default_sequence_length_matches_the_recipe():
    yaml = pytest.importorskip("yaml")
    recipe = ROOT / "src" / "aligntune" / "recipes" / "configs" / "sft" / "inkling2_mini_qlora.yaml"
    length = yaml.safe_load(recipe.read_text(encoding="utf-8"))["config"]["model"]["max_seq_length"]
    settings = next(_source(cell) for cell in _notebook(NOTEBOOK)["cells"]
                    if cell["cell_type"] == "code" and "MAX_SEQ_LENGTH = " in _source(cell))
    assert f"MAX_SEQ_LENGTH = {length} " in settings


def test_saved_outputs_table_matches_run_log():
    nb = _notebook(NOTEBOOK)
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
    _check_table_matches_run_log(json.loads(nbformat.writes(nb)))
    _check_portable(nbformat.writes(nb))
    results = json.loads((run_dir / "loop_inkling_unsloth_run" / "results.json").read_text())
    assert results["smoke"] is True
    assert results["gates_after_load"]["ok"] and results["gates_after_load"]["gate_type"] == "Inkling2LoopMessageGate"
    assert results["reload"]["card"]["num_passes"] == 3 and results["reload"]["card_restored_depth"]
    assert [row["depth"] for row in results["depths"]] == [1, 3]
    statuses = results["checks"]
    assert sorted(statuses.values()) == ["SKIP", "SKIP", "pass", "pass"], statuses
