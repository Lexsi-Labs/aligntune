"""Every module under aligntune.backends.trl.distill imports."""
import importlib
import pkgutil

import aligntune.backends.trl.distill as pkg


def test_every_distill_module_imports():
    for m in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
        importlib.import_module(m.name)
