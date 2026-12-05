"""Runtime fixes AlignTune applies to an installed Unsloth. No Unsloth code lives here.

Unsloth is an optional runtime dependency, installed by the user under its own licence.
Each fix is checked against the Unsloth release it was written for; on any other
release it warns and does nothing, so a changed upstream is never patched blindly.
"""

import contextlib
import importlib.metadata
import logging
import tempfile

logger = logging.getLogger(__name__)

# The Unsloth release these fixes were checked against (the one the docs tell users to install).
TESTED_UNSLOTH = "2026.11.13"


def _unsloth_version():
    try:
        return importlib.metadata.version("unsloth")
    except importlib.metadata.PackageNotFoundError:
        return None


@contextlib.contextmanager
def keep_modules_without_files():
    """While loading with ``FastSentenceTransformer.from_pretrained``, keep modules that
    have no files on the Hub (Normalize, and other stateless modules).

    Unsloth 2026.11.13 downloads each non-transformer module folder with
    ``sentence_transformers.util.load_dir_path`` and drops the module when the download
    fails, which silently removes Normalize and reorders the module stack. Here a failed
    download yields an empty folder instead, so the module still loads.
    """
    version = _unsloth_version()
    if version != TESTED_UNSLOTH:
        logger.warning(
            "Unsloth %s is not the tested %s; not applying the sentence-transformer module fix. "
            "Check that Normalize modules still load.", version, TESTED_UNSLOTH,
        )
        yield
        return
    import sentence_transformers.util as st_util

    original = st_util.load_dir_path

    def load_dir_path(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - a missing folder can surface as any Hub error
            logger.info("Module folder not downloadable (%s); loading it from an empty folder", exc)
            return tempfile.mkdtemp(prefix="aligntune_st_module_")

    # ponytail: process-wide swap for the duration of one load; not thread-safe.
    st_util.load_dir_path = load_dir_path
    try:
        yield
    finally:
        st_util.load_dir_path = original
