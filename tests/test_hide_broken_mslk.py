"""A mslk that fails to load (built for another torch) is hidden so torchao still imports."""
import os
import pathlib
import subprocess
import sys

import pytest

import aligntune


@pytest.fixture(params=["OSError", "RuntimeError"])
def broken_mslk(request, tmp_path, monkeypatch):
    pkg = tmp_path / "mslk"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(f'raise {request.param}("Could not load this library: undefined symbol")\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "mslk", raising=False)
    yield
    sys.modules.pop("mslk", None)


def test_broken_mslk_becomes_an_import_error(broken_mslk):
    assert aligntune._hide_broken_mslk() is True
    with pytest.raises(ImportError):
        import mslk  # noqa: F401


def test_working_or_absent_mslk_is_left_alone(tmp_path, monkeypatch):
    monkeypatch.delitem(sys.modules, "mslk", raising=False)
    assert aligntune._hide_broken_mslk() is False
    assert "mslk" not in sys.modules
    (tmp_path / "mslk").mkdir()
    (tmp_path / "mslk" / "__init__.py").write_text("OK = True\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert aligntune._hide_broken_mslk() is False
    assert sys.modules["mslk"].OK is True
    sys.modules.pop("mslk", None)


def test_importing_aligntune_hides_a_broken_mslk(broken_mslk, tmp_path):
    code = "import sys, aligntune; print('HIDDEN' if sys.modules.get('mslk', 0) is None else 'VISIBLE')"
    src = str(pathlib.Path(aligntune.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": f"{tmp_path}{os.pathsep}{src}"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert "HIDDEN" in out.stdout, out.stderr[-500:]
