"""
GGUF exporter for model export pipeline.

Supports GGUF export from both TRL and Unsloth checkpoints with optional quantization.
"""

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import tarfile
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Union
from transformers import AutoTokenizer
from .base import BaseExporter
from ..model_classes import load_causal_lm

logger = logging.getLogger(__name__)

# llama.cpp release tag whose converter was tested with AlignTune exports.
# Override per call (``llama_cpp_ref``) or with ALIGNTUNE_LLAMA_CPP_REF.
DEFAULT_LLAMA_CPP_REF = "b12099"
LLAMA_CPP_REF_ENV = "ALIGNTUNE_LLAMA_CPP_REF"
# A local llama.cpp checkout to use instead of downloading the tag's source.
LLAMA_CPP_DIR_ENV = "ALIGNTUNE_LLAMA_CPP_DIR"
LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp"
# Config model_types the llama.cpp converter is not known to support; GGUF
# export of these fails with a clear error instead of a converter traceback.
_GGUF_UNSUPPORTED_MODEL_TYPES = {"inkling2_loop", "inkling2_loop_text", "dory", "dory2"}


def _refuse_unsupported_model_type(model_dir) -> None:
    config_file = Path(model_dir) / "config.json"
    if not config_file.is_file():
        return  # nothing to check; the converter reports the missing config
    model_type = json.loads(config_file.read_text(encoding="utf-8")).get("model_type")
    if model_type in _GGUF_UNSUPPORTED_MODEL_TYPES:
        raise ValueError(f"GGUF export does not support model_type '{model_type}' yet")


# Tags whose source may be downloaded: tag -> (commit, sha256 of the commit's
# GitHub archive). The converter is run with this interpreter, so only a
# tarball with a known hash is used. GitHub does not promise archive bytes
# never change; if a pinned hash stops matching, check the commit and update it.
# Any other version: point ALIGNTUNE_LLAMA_CPP_DIR at a checkout you trust.
LLAMA_CPP_PINS = {
    "b12099": (
        "bee23322f1baa3d2dd16b8339bed6aff4a8eb663",
        "a803792e7a2e5d6d001924170d3964ce1ed9d845abc682126e0160e97916a678",
    ),
}


def resolve_llama_cpp_ref(ref: Optional[str] = None) -> str:
    """The llama.cpp tag to use: ``ref``, else the environment, else the tested default."""
    return ref or os.environ.get(LLAMA_CPP_REF_ENV) or DEFAULT_LLAMA_CPP_REF


def converter_identity(ref: str, llama_cpp_dir: Optional[Union[str, Path]] = None) -> Dict[str, str]:
    """What a provenance record says about the converter that ran: its pinned ``ref``, or a local checkout's folder name.

    A checkout from ``llama_cpp_dir`` or ALIGNTUNE_LLAMA_CPP_DIR is used instead of the tag, so the tag is not
    claimed for it; only the folder's name is kept (no machine path).
    """
    local = llama_cpp_dir or os.environ.get(LLAMA_CPP_DIR_ENV)
    return {"dir": Path(local).name} if local else {"ref": ref}


def fetch_llama_cpp_source(
    ref: Optional[str] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    llama_cpp_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Folder holding ``convert_hf_to_gguf.py`` for ``ref``.

    Recent converters import the ``conversion`` package and ``gguf-py`` that
    sit beside the script, so the whole source tree of the tag is downloaded
    (once, into ``cache_dir``), not the script alone. ``llama_cpp_dir`` (or
    ALIGNTUNE_LLAMA_CPP_DIR) points at an existing checkout instead.
    """
    local = llama_cpp_dir or os.environ.get(LLAMA_CPP_DIR_ENV)
    if local:
        folder = Path(local)
        if not (folder / "convert_hf_to_gguf.py").is_file():
            raise FileNotFoundError(f"No convert_hf_to_gguf.py in llama.cpp folder {folder}")
        return folder
    ref = resolve_llama_cpp_ref(ref)
    root = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "aligntune" / "llama.cpp"
    folder = root / ref
    if (folder / "convert_hf_to_gguf.py").is_file():
        return folder
    if ref not in LLAMA_CPP_PINS:
        raise RuntimeError(
            f"llama.cpp {ref} has no pinned commit and checksum, so its converter is not downloaded "
            f"(pinned: {', '.join(sorted(LLAMA_CPP_PINS))}). Set {LLAMA_CPP_DIR_ENV} to a llama.cpp "
            f"checkout of {ref} you trust."
        )
    commit, expected = LLAMA_CPP_PINS[ref]
    url = f"{LLAMA_CPP_REPO}/archive/{commit}.tar.gz"
    logger.info("Downloading llama.cpp %s (%s) source from %s", ref, commit, url)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        archive = Path(temp) / "source.tar.gz"
        try:
            urllib.request.urlretrieve(url, archive)
        except Exception as exc:
            raise RuntimeError(
                f"Could not download llama.cpp {ref} ({url}): {exc}. "
                f"Set {LLAMA_CPP_DIR_ENV} to a local llama.cpp checkout."
            ) from exc
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != expected:
            raise RuntimeError(
                f"llama.cpp {ref} archive sha256 is {digest}, expected {expected} ({url}). "
                f"Not extracting it. Set {LLAMA_CPP_DIR_ENV} to a checkout you trust."
            )
        with tarfile.open(archive) as tar:
            members = [m for m in tar.getmembers() if m.isfile() or m.isdir()]
            extract = Path(temp) / "src"
            if hasattr(tarfile, "data_filter"):
                tar.extractall(extract, members=members, filter="data")
            else:  # Python < 3.12 without the backported filter
                for member in members:
                    target = (extract / member.name).resolve()
                    if not str(target).startswith(str(extract.resolve())):
                        raise RuntimeError(f"Unsafe path in llama.cpp archive: {member.name}")
                tar.extractall(extract, members=members)
        (top,) = [entry for entry in extract.iterdir() if entry.is_dir()]
        if not (top / "convert_hf_to_gguf.py").is_file():
            raise RuntimeError(f"llama.cpp {ref} has no convert_hf_to_gguf.py")
        if (folder / "convert_hf_to_gguf.py").is_file():
            return folder  # another process finished the same download first
        if folder.exists():
            # Left over from an interrupted extraction: moving into it would nest the tree.
            shutil.rmtree(folder)
        shutil.move(str(top), str(folder))
    return folder


# GGUF quantization presets (keys = AlignTune names, values = llama-quantize types)
GGUF_QUANT_PRESETS = {
    "Q2_K": "q2_k",
    "Q3_K_M": "q3_k_m",
    "Q4_K_S": "q4_k_s",
    "Q4_K_M": "q4_k_m",
    "Q5_K_S": "q5_k_s",
    "Q5_K_M": "q5_k_m",
    "Q6_K": "q6_k",
    "Q8_0": "q8_0",
}


class GGUFExporter(BaseExporter):
    """
    Exporter for GGUF format with support for both TRL and Unsloth backends.

    Supports quantization via llama.cpp's quantize tool.
    """

    def __init__(
        self,
        output_dir: Optional[Union[str, Path]] = None,
        converter: Optional[Literal["llama-cpp", "unsloth"]] = None,
        quantization: Optional[str] = None,
        llama_cpp_ref: Optional[str] = None,
    ):
        """
        Initialize GGUF exporter.

        Args:
            output_dir: Base output directory for exported artifacts
            converter: Force specific converter ("llama-cpp" or "unsloth")
            quantization: Quantization preset (Q2_K, Q3_K_M, Q4_K_S, Q4_K_M,
                Q5_K_S, Q5_K_M, Q6_K, Q8_0)
            llama_cpp_ref: llama.cpp release tag for the converter (default:
                ALIGNTUNE_LLAMA_CPP_REF, else DEFAULT_LLAMA_CPP_REF)
        """
        super().__init__(output_dir)
        self.converter = converter
        self.quantization = quantization
        self.llama_cpp_ref = resolve_llama_cpp_ref(llama_cpp_ref)

        if quantization and quantization not in GGUF_QUANT_PRESETS:
            logger.warning(
                f"Unknown quantization preset: {quantization}. "
                f"Valid options: {list(GGUF_QUANT_PRESETS.keys())}"
            )

    def _download_llama_cpp_converter(self, temp_dir: Path) -> Path:
        """
        Converter script of the pinned llama.cpp release (``self.llama_cpp_ref``).

        Args:
            temp_dir: Unused; the source tree is cached per tag instead

        Returns:
            Path to converter script
        """
        return fetch_llama_cpp_source(self.llama_cpp_ref) / "convert_hf_to_gguf.py"

    def _get_llama_quantize(self) -> Optional[Path]:
        """
        Find llama-quantize executable in PATH or download it.

        Returns:
            Path to quantize executable or None if not available
        """
        import shutil

        # Try to find in PATH
        quantize_exe = shutil.which("llama-quantize")
        if quantize_exe:
            logger.info(f"Found llama-quantize at {quantize_exe}")
            return Path(quantize_exe)

        # Try to download with llama.cpp release
        logger.warning("llama-quantize not found in PATH. Quantization may not be available.")
        return None

    def _get_llama_quantize(self) -> Optional[Path]:
        """
        Find llama-quantize executable in PATH or download it.

        Returns:
            Path to quantize executable or None if not available
        """
        import shutil

        # Try to find in PATH
        quantize_exe = shutil.which("llama-quantize")
        if quantize_exe:
            logger.info(f"Found llama-quantize at {quantize_exe}")
            return Path(quantize_exe)

        # Try to download with llama.cpp release
        logger.warning("llama-quantize not found in PATH. Quantization may not be available.")
        return None

    def _check_unsloth_available(self) -> bool:
        """Check if Unsloth is installed."""
        try:
            import unsloth
            logger.info(f"Unsloth version {unsloth.__version__} is available")
            return True
        except ImportError:
            from ..._imports import UNSLOTH_INSTALL_HINT

            logger.warning(f"Unsloth is not installed. Cannot use Unsloth converter. {UNSLOTH_INSTALL_HINT}")
            return False

    def _export_via_unsloth(
        self, model: Any, output_path: Union[str, Path], **kwargs
    ) -> str:
        """
        Export via Unsloth's native GGUF export.

        Args:
            model: Unsloth model object
            output_path: Output directory
            **kwargs: Additional export arguments

        Returns:
            Path to exported GGUF file
        """
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        logger.info("Exporting via Unsloth's save_pretrained_gguf...")

        # Unsloth's save_pretrained_gguf handles LoRA merge automatically
        try:
            # Try the Unsloth 2.0+ API
            gguf_path = model.save_pretrained_gguf(
                save_directory=output_path,
                quantization_method=self.quantization or "q4_k_m",
            )
            return str(gguf_path)
        except TypeError:
            # Fallback for older Unsloth versions
            logger.info("Using fallback Unsloth export (older API)")
            gguf_path = output_path / "model.gguf"
            model.save_pretrained_gguf(
                save_directory=output_path,
                quantization_method=self.quantization or "q4_k_m",
            )
            return str(gguf_path)

    def _export_via_llama_cpp(
        self, checkpoint_path: Union[str, Path], output_path: Union[str, Path], **kwargs
    ) -> str:
        """
        Export via llama.cpp's converter script.

        Args:
            checkpoint_path: Path to checkpoint directory
            output_path: Output directory
            **kwargs: Additional export arguments

        Returns:
            Path to exported GGUF file
        """
        checkpoint_path = Path(checkpoint_path)
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        logger.info("Exporting via llama.cpp converter...")

        # Create temp directory for converter script
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_dir = Path(temp_dir)
            converter_script = self._download_llama_cpp_converter(temp_dir)

            # Get model directory from checkpoint
            model_dir = checkpoint_path / "model"
            if not model_dir.exists():
                model_dir = checkpoint_path

            gguf_path = output_path / "model.gguf"

            # Run converter
            cmd = [
                sys.executable,
                str(converter_script),
                str(model_dir),
                "--outfile",
                str(gguf_path),
            ]

            logger.info(f"Running: {' '.join(cmd)}")
            try:
                result = subprocess.run(cmd, check=True, capture_output=True, text=True)
                logger.info(f"Converter output: {result.stdout}")
                if result.stderr:
                    logger.warning(f"Converter stderr: {result.stderr}")
            except subprocess.CalledProcessError as e:
                logger.error(f"Converter failed: {e.stderr}")
                raise RuntimeError(f"GGUF conversion failed: {e}")

        # Apply quantization if specified
        if self.quantization:
            gguf_path = self._quantize_gguf(gguf_path)

        return str(gguf_path)

    def _quantize_gguf(self, gguf_path: Union[str, Path]) -> Path:
        """
        Quantize an existing GGUF file.

        Args:
            gguf_path: Path to original GGUF file

        Returns:
            Path to quantized GGUF file
        """
        gguf_path = Path(gguf_path)
        quantize_exe = self._get_llama_quantize()

        if not quantize_exe:
            logger.warning("Quantization requested but llama-quantize not available")
            return gguf_path

        quant_method = GGUF_QUANT_PRESETS.get(self.quantization, self.quantization)
        output_path = gguf_path.parent / f"{gguf_path.stem}_{self.quantization}.gguf"

        cmd = [str(quantize_exe), str(gguf_path), str(output_path), quant_method]

        logger.info(f"Quantizing with {self.quantization}...")
        logger.info(f"Running: {' '.join(cmd)}")

        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            logger.info(f"Quantization output: {result.stdout}")
            return output_path
        except subprocess.CalledProcessError as e:
            logger.error(f"Quantization failed: {e.stderr}")
            raise RuntimeError(f"GGUF quantization failed: {e}")

    def prepare_model(self, checkpoint_path: Union[str, Path], **kwargs) -> Any:
        """
        Prepare model for GGUF export (load HF model).

        Args:
            checkpoint_path: Path to checkpoint directory
            **kwargs: Additional arguments

        Returns:
            Loaded model
        """
        checkpoint_path = Path(checkpoint_path)
        model_dir = checkpoint_path / "model"
        if not model_dir.exists():
            model_dir = checkpoint_path

        logger.info(f"Loading model from {model_dir}")
        _refuse_unsupported_model_type(model_dir)

        try:
            model = load_causal_lm(
                model_dir,
                trust_remote_code=True,
                torch_dtype="auto",
                device_map="cpu",  # GGUF export typically happens on CPU
            )
            return model
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def export_model(
        self, model: Any, output_path: Union[str, Path], checkpoint_path: Optional[Union[str, Path]] = None, **kwargs
    ) -> str:
        """
        Export model to GGUF format.

        Args:
            model: Prepared model object
            output_path: Output directory
            checkpoint_path: Original checkpoint path (for llama-cpp fallback)
            **kwargs: Additional export arguments

        Returns:
            Path to exported GGUF file
        """
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        # Determine which converter to use
        if self.converter == "unsloth":
            if not self._check_unsloth_available():
                from ..._imports import UNSLOTH_INSTALL_HINT

                raise RuntimeError(f"Unsloth converter requested but not installed. {UNSLOTH_INSTALL_HINT}")
            return self._export_via_unsloth(model, output_path, **kwargs)

        elif self.converter == "llama-cpp":
            if checkpoint_path is None:
                raise ValueError("checkpoint_path required for llama-cpp converter")
            return self._export_via_llama_cpp(checkpoint_path, output_path, **kwargs)

        # Auto-detect converter based on available tools
        if self._check_unsloth_available():
            logger.info("Auto-detected Unsloth, using Unsloth converter")
            return self._export_via_unsloth(model, output_path, **kwargs)

        if checkpoint_path is None:
            logger.warning("No checkpoint_path for llama-cpp converter, trying Unsloth")
            if self._check_unsloth_available():
                return self._export_via_unsloth(model, output_path, **kwargs)
            raise RuntimeError("No available converters (Unsloth or llama-cpp)")

        logger.info("Auto-detected TRL, using llama.cpp converter")
        return self._export_via_llama_cpp(checkpoint_path, output_path, **kwargs)

    def export(
        self,
        checkpoint_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        **kwargs
    ) -> str:
        """
        Execute full GGUF export pipeline.

        Args:
            checkpoint_path: Path to checkpoint directory
            output_path: Output path (optional)
            **kwargs: Format-specific export arguments

        Returns:
            Path to exported GGUF file
        """
        checkpoint_path = Path(checkpoint_path)

        if not self.validate_checkpoint(checkpoint_path):
            raise ValueError(f"Invalid checkpoint: {checkpoint_path}")
        # Before llama.cpp is downloaded or its converter runs.
        model_dir = checkpoint_path / "model"
        _refuse_unsupported_model_type(model_dir if model_dir.exists() else checkpoint_path)

        if output_path is None:
            output_path = self.output_dir
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        metadata = self.get_checkpoint_metadata(checkpoint_path)
        logger.info(f"Detected backend: {metadata.get('backend', 'unknown')}")

        # For GGUF, we may use llama-cpp converter which doesn't need loaded model
        # Try direct converter approach first
        if self.converter == "llama-cpp" or (
            not self.converter and metadata.get("backend") == "trl"
        ):
            try:
                return self._export_via_llama_cpp(checkpoint_path, output_path, **kwargs)
            except Exception as e:
                logger.info(f"llama-cpp converter failed: {e}, trying model-based approach")

        # Fall back to model-based export
        model = self.prepare_model(checkpoint_path, **kwargs)
        return self.export_model(model, output_path, checkpoint_path=checkpoint_path, **kwargs)
