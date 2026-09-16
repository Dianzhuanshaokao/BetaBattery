"""Validation for the versioned VITO LG MJ1 source manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


_REQUIRED_FILE_KEYS = {"cell_id", "temperature_k", "protocol_family", "name", "url", "size_bytes", "md5"}


def load_source_manifest(path: Path, selected_cell_ids: Iterable[int] | None = None) -> dict:
    """Load and validate a VITO source manifest, optionally selecting cell IDs."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("record_doi", "record_id", "license", "files"):
        if key not in manifest:
            raise ValueError(f"source manifest missing required key: {key}")
    if not isinstance(manifest["files"], list) or not manifest["files"]:
        raise ValueError("source manifest files must be a non-empty list")
    for entry in manifest["files"]:
        missing = _REQUIRED_FILE_KEYS - entry.keys()
        if missing:
            raise ValueError(f"source file entry missing keys: {sorted(missing)}")
        if entry["temperature_k"] != 298.15:
            raise ValueError("active VITO manifest may contain only 25 C files")
        if len(entry["md5"]) != 32 or not all(c in "0123456789abcdefABCDEF" for c in entry["md5"]):
            raise ValueError(f"invalid MD5 for {entry['name']}")
    if selected_cell_ids is not None:
        selected = set(selected_cell_ids)
        manifest = {**manifest, "files": [entry for entry in manifest["files"] if entry["cell_id"] in selected]}
        if {entry["cell_id"] for entry in manifest["files"]} != selected:
            raise ValueError("selected cell IDs are not all present in source manifest")
    return manifest
