#!/usr/bin/env python3
import re
import subprocess
from pathlib import Path

default_version = "0.1.0"
CHANGELOG = Path(__file__).resolve().parents[2] / "CHANGELOG.md"

def get_last_version() -> str:
    """Return the version number of the last release."""
    tag_info = (
        subprocess.run(
            "gh release list | grep -E -v '^.+\\.dev\\d*' | head -n 1",
            shell=True,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        .stdout.decode("utf8")
        .strip()
    )
    tag_fields = tag_info.split('\t')
    tag = tag_fields[2] if len(tag_fields) > 2 else default_version

    return tag


def bump_patch_number(version_number: str) -> str:
    """Return a copy of `version_number` with the patch number incremented."""
    major, minor, patch = version_number.split(".")
    return f"{major}.{minor}.{int(patch) + 1}"


def declared_version(changelog_text: str):
    """Return the version of the first released heading (``## [X.Y.Z]``) in the changelog, or None."""
    match = re.search(r"^## \[(\d+\.\d+\.\d+)\]", changelog_text, re.M)
    return match.group(1) if match else None


def next_version(last_version: str, declared) -> str:
    """The patch after ``last_version``, or ``declared`` when the changelog declares a later version."""
    bumped = bump_patch_number(last_version)
    if declared and tuple(map(int, declared.split("."))) > tuple(map(int, bumped.split("."))):
        return declared
    return bumped


def create_new_patch_release():
    """Create a new release on GitHub: the next patch, or the version the changelog declares if it is later."""
    try:
        last_version_number = get_last_version()
    except subprocess.CalledProcessError as err: 
        # The project doesn't have any releases yet.
        new_version_number = default_version
        print(err)
        print(f'taking default version: {new_version_number}')
    else:
        new_version_number = next_version(last_version_number, declared_version(CHANGELOG.read_text(encoding="utf-8")))

    subprocess.run(
        ["gh", "release", "create", "--generate-notes", f"{new_version_number}"],
        check=True,
    )


if __name__ == "__main__":
    create_new_patch_release()