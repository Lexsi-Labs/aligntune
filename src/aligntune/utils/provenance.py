"""``lexsi_provenance.json``: the lineage record shared across the Lexsi stack.

Every output directory AlignTune writes (adapter, full model, merged model,
checkpoint) gets one. When an input (dataset folder, base model folder,
adapter) carries its own ``lexsi_provenance.json``, that object is embedded
under ``inputs[].provenance`` so lineage chains CuratorKIT -> AlignTune.
AuditKIT does not read this file yet; the link to it is one-way.
"""

import hashlib
import json
import re
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

PROVENANCE_FILE = "lexsi_provenance.json"
PROVENANCE_SCHEMA = "lexsi.provenance/1"
# The keys the schema allows on an ``inputs[]`` entry.
_INPUT_KEYS = ("kind", "ref", "config", "split", "provenance")


_HUB_SEGMENT = r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,95}"
_HUB_ID = re.compile(rf"{_HUB_SEGMENT}(/{_HUB_SEGMENT})?")


def is_hub_id(value: Any) -> bool:
    """Whether ``value`` has the form of a Hub id (``name`` or ``owner/name``). Never looks at the disk."""
    return isinstance(value, str) and value not in {"-", "none", "None"} and _HUB_ID.fullmatch(value) is not None


def named_input(ref: str, kind: str) -> Dict[str, Any]:
    """An ``inputs[]`` entry for a Hub id, recorded without touching the disk."""
    if not is_hub_id(ref):
        raise ValueError("named_input takes a Hub id")
    return {"kind": kind, "ref": ref, "config": None, "provenance": None}


def read_provenance(ref: Any, levels: int = 2) -> Optional[Dict[str, Any]]:
    """Provenance of a local dir, or of the nearest of a file's ``levels`` parent dirs.

    A dataset file such as ``export/train/dpo.jsonl`` resolves to
    ``export/lexsi_provenance.json``. Hub ids, in-memory objects and folders
    without the file give ``None``.
    """
    if not isinstance(ref, (str, Path)) or not Path(ref).exists():
        return None
    path = Path(ref)
    for folder in [path] if path.is_dir() else list(path.parents)[:levels]:
        try:
            return json.loads((folder / PROVENANCE_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
    return None


def _portable_ref(ref: Any, root: Any = None) -> Optional[str]:
    """Absolute path for refs that exist locally; Hub ids and other refs stay as given.

    A relative local path such as ``../base`` is meaningless once the output
    directory moves, so it is resolved at write time. With ``root`` (the
    output directory) local and absolute paths instead become relative to
    ``root`` when inside it, else their basename, so no machine path is kept.
    """
    if ref is None:
        return None
    text = str(ref)
    try:
        path = Path(text)
        local = path.exists()
    except (OSError, ValueError):
        return text
    if root is None:
        return str(path.resolve()) if local else text
    if local or path.is_absolute() or text.startswith(("/", "\\")):
        try:
            return path.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            return path.name or "."
    return text


def portable_params(value: Any, root: Any) -> Any:
    """``value`` with every local or absolute path made portable via ``_portable_ref``."""
    if isinstance(value, dict):
        return {key: portable_params(item, root) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable_params(item, root) for item in value]
    if isinstance(value, (str, Path)):
        return _portable_ref(value, root)
    return value


def provenance_input(
    ref: Any, kind: str, config: Optional[str] = None, root: Any = None
) -> Dict[str, Any]:
    """One ``inputs[]`` entry, embedding the input's own provenance when present."""
    return {
        "kind": kind,
        "ref": _portable_ref(ref, root) if isinstance(ref, (str, Path)) else type(ref).__name__,
        "config": config,
        "provenance": read_provenance(ref),
    }


def _sha256_rows(rows: Iterable[Any]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps(row, sort_keys=True, default=str, ensure_ascii=False).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def dataset_input(
    dataset: Any, split: Optional[str] = None, root: Any = None
) -> Dict[str, Any]:
    """``provenance_input`` for a dataset, plus split, size and a content hash.

    Files are hashed byte for byte; in-memory datasets (``datasets.Dataset`` or
    a list of rows) are hashed row by row as sorted-key JSON. Local source
    files of a ``datasets.Dataset`` are recorded by basename.
    """
    if isinstance(dataset, (str, Path)):
        entry = provenance_input(dataset, "dataset", root=root)
        path = Path(dataset)
        entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        entry["split"] = split
        return entry
    info = getattr(dataset, "info", None)
    sources: List[str] = list(getattr(info, "download_checksums", None) or {})
    portable = [_portable_ref(source, root) for source in sources]
    name = (
        getattr(info, "dataset_name", None)
        or (portable[0] if len(portable) == 1 else None)
        or getattr(info, "builder_name", None)
        or type(dataset).__name__
    )
    entry = provenance_input(str(name), "dataset", getattr(info, "config_name", None), root=root)
    entry["provenance"] = next(
        (record for record in map(read_provenance, sources) if record), None
    )
    sized = hasattr(dataset, "__len__")  # streaming datasets are not hashed
    rows = dataset.iter(batch_size=1024) if hasattr(dataset, "iter") else dataset
    entry.update(
        split=split,
        sources=portable,
        rows=len(dataset) if sized else None,
        columns=list(getattr(dataset, "column_names", None) or []),
        sha256=_sha256_rows(rows) if sized else None,
    )
    return entry


def package_versions(names: Iterable[str]) -> Dict[str, Optional[str]]:
    """Installed version of each distribution, ``None`` when it is missing."""
    versions: Dict[str, Optional[str]] = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def build_provenance(
    method: Optional[str],
    base_model: Optional[str] = None,
    inputs: Iterable[Dict[str, Any]] = (),
    params: Optional[Dict[str, Any]] = None,
    library: str = "aligntune",
    *,
    root: Any = None,
    dependencies: Iterable[str] = (),
) -> Dict[str, Any]:
    """The ``lexsi.provenance/1`` object.

    ``root`` is the output directory: when given, local paths in
    ``base_model`` and ``params`` are stored relative to it (or as basenames).
    ``dependencies`` adds ``params.dependencies``, the installed version of
    each named package. Keys of an input entry that the schema does not have
    (``dataset_input``'s ``sha256``, ``rows``, ``columns``, ``sources``;
    a model's ``revision``) are moved to ``params.input_details``,
    one entry per input, so the record stays a ``lexsi.provenance/1`` object.
    """
    try:
        lib_version = version(library)
    except PackageNotFoundError:
        lib_version = None
    inputs = [dict(entry) for entry in inputs]
    details = [{k: entry.pop(k) for k in list(entry) if k not in _INPUT_KEYS} for entry in inputs]
    params = dict(params or {})
    if root is not None:
        params = portable_params(params, root)
    if any(details):
        params["input_details"] = details
    dependencies = list(dependencies)
    if dependencies:
        params["dependencies"] = package_versions(dependencies)
    return {
        "schema": PROVENANCE_SCHEMA,
        "library": library,
        "version": lib_version,
        "git_sha": None,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_model": _portable_ref(base_model, root),
        "method": method,
        "inputs": inputs,
        "params": params,
    }


def write_provenance(output_dir: Any, provenance: Dict[str, Any]) -> Path:
    """Write ``provenance`` to ``output_dir/lexsi_provenance.json``."""
    path = Path(output_dir) / PROVENANCE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(provenance, indent=2, default=str), encoding="utf-8")
    return path
