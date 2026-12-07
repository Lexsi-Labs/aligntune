"""The runtime Unsloth fix: a module folder that cannot be downloaded loads from an empty folder,
only on the tested Unsloth release, and the original function comes back afterwards."""
import os
import sys
from types import ModuleType

from aligntune.backends.unsloth import patches


def _fake_util(monkeypatch):
    def load_dir_path(*args, **kwargs):
        raise OSError("no such folder on the Hub")

    util = ModuleType("sentence_transformers.util")
    util.load_dir_path = load_dir_path
    package = ModuleType("sentence_transformers")
    package.util = util
    monkeypatch.setitem(sys.modules, "sentence_transformers", package)
    monkeypatch.setitem(sys.modules, "sentence_transformers.util", util)
    return util, load_dir_path


def test_failed_download_gives_an_empty_folder_on_the_tested_release(monkeypatch):
    util, original = _fake_util(monkeypatch)
    monkeypatch.setattr(patches, "_unsloth_version", lambda: patches.TESTED_UNSLOTH)
    with patches.keep_modules_without_files():
        folder = util.load_dir_path("model", "2_Normalize")
        assert os.path.isdir(folder) and not os.listdir(folder)
    assert util.load_dir_path is original


def test_other_release_is_left_alone(monkeypatch):
    util, original = _fake_util(monkeypatch)
    monkeypatch.setattr(patches, "_unsloth_version", lambda: "2099.1.1")
    with patches.keep_modules_without_files():
        assert util.load_dir_path is original
