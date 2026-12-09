"""Every entry point declared in pyproject.toml names a module and an attribute that exist."""

import ast
import importlib.util
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENTRY_POINTS = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"].get("entry-points", {})
TARGETS = [(group, name, target) for group, items in ENTRY_POINTS.items() for name, target in items.items()]


def defines(path: Path, attribute: str) -> bool:
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == attribute:
            return True
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == attribute for t in node.targets):
            return True
        if isinstance(node, (ast.Import, ast.ImportFrom)) and any((a.asname or a.name) == attribute for a in node.names):
            return True
    return False


@pytest.mark.parametrize("group, name, target", TARGETS)
def test_entry_point_resolves(group, name, target):
    module, _, attribute = target.partition(":")
    spec = importlib.util.find_spec(module.replace("aligntune.", "aligntune.", 1))
    assert spec is not None and spec.origin, f"{group}:{name}: no module {module}"
    assert defines(Path(spec.origin), attribute), f"{group}:{name}: {module} does not define {attribute}"


def test_a_method_without_a_trainer_says_what_is_available():
    pytest.importorskip("trl")
    from aligntune.core.backend_factory import create_distill_trainer

    with pytest.raises(ValueError, match=r"No distill trainer for 'gold' on the trl backend.*Available: distillation, sdft"):
        create_distill_trainer(student_model="s", teacher_model="t", dataset_name="d", backend="trl", use_uld_loss=True,
                               output_dir="out")
