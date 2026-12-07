from setuptools import setup, find_packages
import sys

# mergekit is vendored (with two compatibility patches, see
# third_party/mergekit/PATCH_NOTES.md) rather than installed as a separate
# distribution, so it ships as part of the aligntune wheel/editable install.
# Its package list is fixed (matches third_party/mergekit/pyproject.toml)
# rather than auto-discovered, since it lives under a different root than
# aligntune's own src/ tree and declarative [tool.setuptools.packages.find]
# only supports one `where` root.
_MERGEKIT_PACKAGES = [
    "mergekit",
    "mergekit.io",
    "mergekit.merge_methods",
    "mergekit.moe",
    "mergekit.scripts",
    "mergekit.evo",
    "mergekit.tokenizer",
    "mergekit.tokensurgeon",
    "mergekit.architecture",
    "mergekit._data",
    "mergekit._data.architectures",
    "mergekit._data.chat_templates",
]

# tokenizer-extension (Apache-2.0, "Teaching Old Tokenizers New Words" - Purason
# et al. 2025) is vendored verbatim (see third_party/tokenizer-extension/, no
# patches) rather than installed from git, so `pip install aligntune` works
# without a git dependency. Auto-discovered.
_TOKENIZER_EXTENSION_PACKAGES = find_packages(where="third_party/tokenizer-extension")

if __name__ == "__main__":
    if sys.version_info < (3, 10):
        raise RuntimeError("AlignTune requires Python 3.10 or higher")
    # Most metadata is deferred to pyproject.toml (PEP 621); this stub adds
    # only the package discovery that can't be expressed declaratively there.
    setup(
        packages=(
            find_packages(where="src")
            + _MERGEKIT_PACKAGES
            + _TOKENIZER_EXTENSION_PACKAGES
        ),
        package_dir={
            "": "src",
            "mergekit": "third_party/mergekit/mergekit",
            "tokenizer_extension": "third_party/tokenizer-extension/tokenizer_extension",
        },
    )