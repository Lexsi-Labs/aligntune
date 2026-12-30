"""use_liger_kernel=True imports liger_kernel, so an extra has to install it."""
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_trl_extra_installs_liger_kernel_on_linux_x86_64():
    extras = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    liger = [Requirement(r) for r in extras["trl"] if Requirement(r).name == "liger-kernel"]
    assert len(liger) == 1
    env = {"sys_platform": "linux", "platform_machine": "x86_64"}
    assert liger[0].marker.evaluate(env)
    assert not liger[0].marker.evaluate({"sys_platform": "darwin", "platform_machine": "arm64"})
