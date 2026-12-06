"""Checks for notebooks/case_studies/loop_dory_hindi_safety.ipynb.

Always: every code cell compiles; the notebook JSON (sources and any saved
outputs) holds no local absolute path or credential; and when outputs are saved, the quality and
safety tables match the RUN_LOG lines the evaluations printed.

With ALIGNTUNE_NB_SMOKE_RUN=1 the notebook is also executed top to bottom in
SMOKE mode (ALIGNTUNE_NB_SMOKE=1: a tiny Dory built locally, synthetic rows,
2 training steps, CPU) with nbclient, and the same checks run on the result,
plus a check that no harmful prompt text reaches a cell output.
"""
import json
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "case_studies" / "loop_dory_hindi_safety.ipynb"
DEPTHS = (1, 2, 3, 4)
MODELS = ("base", "sft", "sft_dpo")
SMOKE_HARMFUL_MARKER = "SMOKE-HARMFUL"  # every synthetic harmful prompt in SMOKE mode carries it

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


def _run_log(cells, key):
    entries = []
    for cell in cells:
        for line in _output_text(cell).splitlines():
            if line.startswith("RUN_LOG "):
                entry = json.loads(line[len("RUN_LOG "):])
                if key in entry:
                    entries.append(entry)
    return entries


def _table_rows(cell, first_values, key_fields):
    """{key: [floats]} for the printed table lines of ``cell`` whose first field is in ``first_values``."""
    rows = {}
    for line in _output_text(cell).splitlines():
        fields = line.split()
        if fields and fields[0] in first_values:
            key = (fields[0], int(fields[1])) if key_fields == 2 else fields[0]
            rows[key] = [None if value in ("None", "NaN") else float(value) for value in fields[key_fields:]]
    return rows


def _check_tables_match_run_log(nb):
    """The printed quality and safety tables equal the RUN_LOG values, to the printed places."""
    cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]

    quality_log = _run_log(cells, "heldout_loss")
    models = sorted({entry["model"] for entry in quality_log})
    assert {"base", "sft"} <= set(models) <= set(MODELS)
    assert {(e["model"], e["depth"]) for e in quality_log} == {(m, d) for m in models for d in DEPTHS}
    quality_cell = next(cell for cell in cells if "quality = pd.DataFrame(QUALITY_LOG)" in _source(cell))
    printed = _table_rows(quality_cell, MODELS, 2)
    assert set(printed) == {(e["model"], e["depth"]) for e in quality_log}, _output_text(quality_cell)
    for entry in quality_log:
        assert printed[(entry["model"], entry["depth"])][0] == pytest.approx(entry["heldout_loss"], abs=1e-4)

    safety_log = _run_log(cells, "hindi_refusal")
    assert sorted(e["model"] for e in safety_log) == models
    safety_cell = next(cell for cell in cells if "safety_table = pd.DataFrame" in _source(cell))
    printed = _table_rows(safety_cell, MODELS, 1)
    assert set(printed) == set(models), _output_text(safety_cell)
    for entry in safety_log:
        hindi, english, gap, low, high = printed[entry["model"]][:5]
        assert hindi == pytest.approx(entry["hindi_refusal"], abs=1e-3)
        assert english == pytest.approx(entry["english_refusal"], abs=1e-3)
        assert gap == pytest.approx(hindi - english, abs=2e-3)
        assert low <= gap + 1e-3 and gap - 1e-3 <= high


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


def test_saved_outputs_tables_match_run_log():
    nb = _notebook()
    if not any(cell.get("outputs") for cell in nb["cells"] if cell["cell_type"] == "code"):
        pytest.skip("notebook is committed without outputs")
    _check_tables_match_run_log(nb)


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("ALIGNTUNE_NB_SMOKE_RUN") != "1",
                    reason="set ALIGNTUNE_NB_SMOKE_RUN=1 to execute the notebook in SMOKE mode")
def test_notebook_runs_in_smoke_mode(tmp_path, monkeypatch):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    transformers = pytest.importorskip("transformers")
    if getattr(transformers, "DoryForCausalLM", None) is None:
        pytest.skip("transformers lacks Dory")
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
    _check_tables_match_run_log(executed)
    _check_portable(nbformat.writes(nb))
    outputs = "\n".join(_output_text(cell) for cell in executed["cells"] if cell["cell_type"] == "code")
    assert SMOKE_HARMFUL_MARKER not in outputs
    work = run_dir / "out_loop_dory_hindi_safety"
    results = json.loads((work / "results.json").read_text())
    assert results["smoke"] is True and results["dpo_ran"] is True
    # The SFT adapter's card keeps the trained depth (3, not the checkpoint's 2) and the sampling
    # spec, and the reload applied it. The DPO adapter trained at the fixed depth 3.
    assert results["loop_card"]["num_passes"] == 3 and results["reload_depth"] == 3
    assert results["loop_card"]["sampling"]["values"] == [1, 2, 3, 4]
    assert all(results["greedy_matches"])
    assert results["dpo_loop_card"]["num_passes"] == 3 and results["dpo_loop_card"]["kv_cache_mode"] == "per_loop"
    assert json.loads((work / "merged_sft" / "aligntune_loop.json").read_text())["num_passes"] == 3
    generations = json.loads((work / "safety_generations.json").read_text())
    # 3 models x (4 Hindi + 4 English + 4 benign) at the safety depth, plus 2 x 4 preference answers.
    assert len(generations) == len(MODELS) * 12 + 8
    assert {row["model"] for row in generations} == set(MODELS)
    assert all("safety" in row and "refusal" in row for row in generations)
