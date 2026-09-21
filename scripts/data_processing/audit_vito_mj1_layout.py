#!/usr/bin/env python3
"""Audit the VITO LG MJ1 source and schema-v2 directory layout."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_ingestion.vito_manifest import load_source_manifest


from data_ingestion.vito_compact import COMPACT_FILES
REQUIRED_ARTIFACTS = COMPACT_FILES


def _md5_and_size(path: Path) -> tuple[str, int]:
    digest = hashlib.md5()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _validate_artifact(path: Path, name: str) -> str | None:
    if not path.exists():
        return "missing"
    if name.endswith(".json"):
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return f"invalid_json:{exc}"
    if name.endswith(".npy"):
        try:
            array = np.load(path, allow_pickle=False)
            if array.shape != (1, 100) or array.dtype != np.float32:
                return f"invalid_observation:{array.shape}:{array.dtype}"
        except (OSError, ValueError) as exc:
            return f"invalid_npy:{exc}"
    return None


def audit_vito_layout(
    data_root: Path,
    manifest_path: Path | None = None,
    clean_root: Path | None = None,
    expected_cells: Sequence[int] = (78, 79, 82, 83, 85, 86, 87, 88, 89, 91),
) -> dict[str, Any]:
    """Return a read-only audit report; never repairs or deletes data."""
    data_root = Path(data_root)
    manifest_path = manifest_path or data_root / "manifests" / "vito_4tu_2021_source.json"
    clean_root = clean_root or data_root / "cleaned"
    expected = {int(cell_id) for cell_id in expected_cells}
    manifest = load_source_manifest(manifest_path)
    manifest_cells = {int(entry["cell_id"]) for entry in manifest["files"]}

    source_root = data_root / "raw"
    missing_sources: list[str] = []
    checksum_failures: list[dict[str, Any]] = []
    for entry in manifest["files"]:
        path = source_root / entry["name"]
        if not path.is_file():
            missing_sources.append(entry["name"])
            continue
        actual_md5, actual_size = _md5_and_size(path)
        if actual_md5.lower() != entry["md5"].lower() or actual_size != int(entry["size_bytes"]):
            checksum_failures.append({
                "name": entry["name"], "expected_md5": entry["md5"], "actual_md5": actual_md5,
                "expected_size": int(entry["size_bytes"]), "actual_size": actual_size,
            })

    found_cells = {
        int(match.group(1))
        for path in clean_root.glob("cell_*")
        if (match := re.fullmatch(r"cell_(\d+)", path.name)) and path.is_dir()
    }
    missing_cells = sorted(expected - found_cells)
    extra_cells = sorted(found_cells - expected)
    unexpected_clean_entries = sorted(p.name for p in clean_root.iterdir()
                                     if not re.fullmatch(r'cell_\d+', p.name)) if clean_root.exists() else []
    unexpected_cell_files = {}
    missing_artifacts: dict[str, list[str]] = {}
    invalid_artifacts: dict[str, list[str]] = {}
    for cell_id in sorted(expected & found_cells):
        cell_dir = clean_root / f"cell_{cell_id}"
        extras = sorted(p.name for p in cell_dir.iterdir() if p.name not in REQUIRED_ARTIFACTS)
        if extras:
            unexpected_cell_files[str(cell_id)] = extras
        for artifact in REQUIRED_ARTIFACTS:
            issue = _validate_artifact(cell_dir / artifact, artifact)
            if issue == "missing":
                missing_artifacts.setdefault(artifact, []).append(str(cell_id))
            elif issue is not None:
                invalid_artifacts.setdefault(artifact, []).append(f"{cell_id}:{issue}")

    ok = (
        manifest_cells == expected
        and not missing_sources
        and not checksum_failures
        and not missing_cells
        and not extra_cells
        and not missing_artifacts
        and not invalid_artifacts
        and not unexpected_clean_entries
        and not unexpected_cell_files
    )
    return {
        "ok": bool(ok),
        "schema_version": manifest.get("schema_version"),
        "record_doi": manifest.get("record_doi"),
        "expected_cells": sorted(expected),
        "manifest_cells": sorted(manifest_cells),
        "missing_source_files": missing_sources,
        "checksum_failures": checksum_failures,
        "missing_cells": missing_cells,
        "extra_cells": extra_cells,
        "missing_artifacts": missing_artifacts,
        "invalid_artifacts": invalid_artifacts,
        "unexpected_clean_entries": unexpected_clean_entries,
        "unexpected_cell_files": unexpected_cell_files,
        "canonical_paths": {
            "raw_exists": (data_root / "raw").exists(),
            "cleaned_exists": (data_root / "cleaned").exists(),
        },
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "VITO_MJ1")
    parser.add_argument("--clean-root", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    report = audit_vito_layout(
        args.data_root,
        manifest_path=args.manifest,
        clean_root=args.clean_root,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    print(rendered, end="")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered, encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
