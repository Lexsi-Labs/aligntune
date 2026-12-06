"""The release workflow's version choice (.github/scripts/release.py): the next patch, unless the
changelog's first released heading declares a later version."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("release_script", ROOT / ".github" / "scripts" / "release.py")
release = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(release)


def test_declared_version_reads_the_first_released_heading():
    text = "# Changelog\n\n## [Unreleased]\n\n## [0.2.0] - 2026-12-08\n\n## [0.1.31] - 2026-11-05\n"
    assert release.declared_version(text) == "0.2.0"
    assert release.declared_version("# Changelog\n\n## [Unreleased]\n") is None


def test_next_version():
    assert release.next_version("0.1.36", "0.2.0") == "0.2.0"     # declared minor release
    assert release.next_version("0.2.0", "0.2.0") == "0.2.1"      # after it, patches again
    assert release.next_version("0.1.36", "0.1.31") == "0.1.37"   # an older heading changes nothing
    assert release.next_version("0.1.36", None) == "0.1.37"
    assert release.next_version("0.9.5", "0.10.0") == "0.10.0"    # compared as numbers, not text


def test_this_changelog_has_a_released_heading():
    declared = release.declared_version((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
    assert declared is not None
