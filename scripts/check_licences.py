#!/usr/bin/env python3
"""Fail if the repo, or a built sdist/wheel, carries GPL or AGPL code.

AlignTune's licence cannot carry (A)GPL code, so none may be committed or shipped.
LGPL (vendored mergekit) is allowed. Matches licence headers and licence texts,
not plain mentions such as "AGPL-3.0" in prose.

    python scripts/check_licences.py              # every git-tracked file
    python scripts/check_licences.py dist/*       # every file inside the built sdist/wheel

Author: Pratinav Seth (Lexsi Labs, AI Safety)
"""

import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

PATTERNS = [
    re.compile(r"SPDX-License-Identifier:\s*A?GPL"),
    re.compile(r"GNU Affero General Public License", re.I),
    re.compile(r"terms of the GNU General Public License"),  # GPL header; the LGPL one says "Lesser"
    re.compile(r"^\s*GNU (AFFERO )?GENERAL PUBLIC LICENSE\s*$", re.M),  # GPL/AGPL licence text title
]
# Paths (prefix match, also inside archives) allowed to match: LGPL mergekit, and this script.
ALLOW = ("third_party/mergekit/", "mergekit/", "scripts/check_licences.py")


def offending(name, data):
    name = name.replace("\\", "/")
    if any(name.startswith(a) or f"/{a}" in name for a in ALLOW):
        return False
    text = data[:200_000].decode("utf-8", "ignore")  # ponytail: headers and licence titles sit near the top
    return any(p.search(text) for p in PATTERNS)


def archive_members(path):
    if path.endswith((".whl", ".zip")):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                yield n, z.read(n)
    else:
        with tarfile.open(path) as t:
            for m in t.getmembers():
                if m.isfile():
                    yield m.name.split("/", 1)[-1], t.extractfile(m).read()


def main(argv):
    bad = []
    if argv:
        for archive in argv:
            bad += [f"{archive}:{n}" for n, d in archive_members(archive) if offending(n, d)]
    else:
        files = subprocess.run(["git", "ls-files", "-z"], capture_output=True, check=True).stdout
        for n in filter(None, files.decode().split("\0")):
            p = Path(n)
            if p.is_file() and offending(n, p.read_bytes()):
                bad.append(n)
    for b in bad:
        print(f"GPL/AGPL licence header or text: {b}")
    print(f"check_licences: {len(bad)} offending file(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
