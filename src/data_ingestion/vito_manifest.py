"""Validation for the versioned VITO LG MJ1 source manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


_REQUIRED_FILE_KEYS = {"cell_id", "temperature_k", "protocol_family", "name", "url", "size_bytes", "md5"}
_ACTIVE_CELL_IDS = {78, 79, 82, 83, 85, 86, 87, 88, 89, 91}
_EXPECTED_SCHEMA_VERSION = "2"
_EXPECTED_PROCESSING_VERSION = "schema-v2"


def load_source_manifest(path: Path, selected_cell_ids: Iterable[int] | None = None) -> dict:
    """Load and validate a VITO source manifest, optionally selecting cell IDs."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("record_doi", "record_id", "schema_version", "processing_version", "license", "files"):
        if key not in manifest:
            raise ValueError(f"source manifest missing required key: {key}")
    schema_path = Path(__file__).resolve().parents[2] / "data" / "LG_MJ1" / "manifests" / "schema_v2.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    if manifest["schema_version"] != _EXPECTED_SCHEMA_VERSION or schema.get("schema_version") != _EXPECTED_SCHEMA_VERSION:
        raise ValueError("unsupported schema version")
    if manifest["processing_version"] != _EXPECTED_PROCESSING_VERSION:
        raise ValueError("unsupported processing version")
    if not isinstance(manifest["files"], list) or not manifest["files"]:
        raise ValueError("source manifest files must be a non-empty list")
    cell_ids = [entry.get("cell_id") for entry in manifest["files"]]
    if len(cell_ids) != len(set(cell_ids)):
        raise ValueError("duplicate cell IDs in source manifest")
    if set(cell_ids) != _ACTIVE_CELL_IDS:
        raise ValueError(f"active cell set must be exactly {_ACTIVE_CELL_IDS}")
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
