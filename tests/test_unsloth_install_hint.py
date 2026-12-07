"""Every message that tells a user to install Unsloth gives the same two commands.

A plain `pip install unsloth` resolves Unsloth's own pins, which cap transformers
below what AlignTune needs, so it must not appear as an instruction anywhere in the
package. CPU only; Unsloth is never imported.
"""
import json
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "aligntune"
BARE_INSTALL = re.compile(r"pip install(?: (?:-U|--upgrade|torch))* unsloth\b")


def test_no_bare_unsloth_install_in_package():
    offenders = [
        f"{path.relative_to(SRC)}:{n}: {line.strip()}"
        for path in SRC.rglob("*")
        if path.suffix in {".py", ".md", ".txt", ".yaml", ".yml"}
        for n, line in enumerate(path.read_text(errors="ignore").splitlines(), 1)
        if BARE_INSTALL.search(line)
    ]
    assert offenders == []


def test_hint_pins_the_tested_unsloth_release():
    from aligntune._imports import UNSLOTH_INSTALL_HINT, UNSLOTH_VERSION

    tested = re.search(r'TESTED_UNSLOTH = "([^"]+)"', (SRC / "backends/unsloth/patches.py").read_text()).group(1)
    assert UNSLOTH_VERSION == tested
    assert 'pip install "aligntune[unsloth]"' in UNSLOTH_INSTALL_HINT
    assert f"pip install --no-deps unsloth=={tested} unsloth_zoo=={tested}" in UNSLOTH_INSTALL_HINT
    assert "CUDA GPU" in UNSLOTH_INSTALL_HINT and 'backend="trl"' in UNSLOTH_INSTALL_HINT
    assert not BARE_INSTALL.search(UNSLOTH_INSTALL_HINT)


def test_unsloth_backend_error_gives_the_pinned_command(monkeypatch):
    from aligntune._imports import UNSLOTH_VERSION
    from aligntune.core import backend_factory as f

    monkeypatch.setattr(f, "_check_unsloth_available", lambda: False)
    with pytest.raises(ImportError) as error:
        f.validate_backend_selection("unsloth")
    assert f"pip install --no-deps unsloth=={UNSLOTH_VERSION} unsloth_zoo=={UNSLOTH_VERSION}" in str(error.value)


def test_every_unsloth_notebook_installs_unsloth_first():
    from aligntune._imports import UNSLOTH_VERSION

    notebooks = sorted((SRC.parents[1] / "notebooks" / "unsloth").glob("*.ipynb"))
    assert notebooks
    for path in notebooks:
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        first = next("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
        compile(first, path.name, "exec")
        assert '"aligntune[unsloth]"' in first and "--no-deps" in first, path.name
        assert f"unsloth=={UNSLOTH_VERSION}" in first and f"unsloth_zoo=={UNSLOTH_VERSION}" in first, path.name
        assert "torch.cuda.is_available()" in first, path.name
