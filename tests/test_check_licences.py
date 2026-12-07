"""scripts/check_licences.py: GPL/AGPL headers and licence texts fail, prose mentions and LGPL pass."""
import importlib.util
import io
import tarfile
import zipfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_licences.py"
spec = importlib.util.spec_from_file_location("check_licences", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

# Built from pieces so this file does not itself trip the repository check.
AGPL = ("# SPDX-License-" + "Identifier: AGPL-3.0-only\nprint('x')\n").encode()
AGPL_TITLE = ("    GNU AFFERO " + "GENERAL PUBLIC LICENSE\n").encode()
GPL_TITLE = ("GNU " + "GENERAL PUBLIC LICENSE\n").encode()
CLEAN = b"# AlignTune is MIT; Unsloth (AGPL-3.0 parts) is installed separately.\n"
LGPL_TITLE = b"GNU LESSER GENERAL PUBLIC LICENSE\n"


def test_headers_and_titles_are_flagged_and_prose_is_not():
    assert check.offending("pkg/mod.py", AGPL)
    assert check.offending("LICENSE", AGPL_TITLE)
    assert not check.offending("pkg/mod.py", CLEAN)
    assert not check.offending("LICENSE", LGPL_TITLE)
    assert not check.offending("third_party/mergekit/LICENSE", GPL_TITLE)


def test_wheel_and_sdist_members_are_checked(tmp_path):
    wheel = tmp_path / "pkg-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr("pkg/clean.py", CLEAN)
        z.writestr("unsloth/kernel.py", AGPL)
    sdist = tmp_path / "pkg-1.0.tar.gz"
    with tarfile.open(sdist, "w:gz") as t:
        info = tarfile.TarInfo("pkg-1.0/src/pkg/clean.py")
        info.size = len(CLEAN)
        t.addfile(info, io.BytesIO(CLEAN))
    assert check.main([str(wheel)]) == 1
    assert check.main([str(sdist)]) == 0
