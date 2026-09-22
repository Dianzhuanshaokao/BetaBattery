#!/usr/bin/env python3
"""Download and verify the approved 25 C VITO LG MJ1 source files."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import BinaryIO
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from data_ingestion.vito_manifest import load_source_manifest as _load_validated_manifest


CHUNK_SIZE = 1024 * 1024


def load_source_manifest(path: Path) -> dict:
    """Load the source manifest through its versioned contract validator."""
    return _load_validated_manifest(Path(path))


def _hash_stream(stream: BinaryIO) -> tuple[str, str, int]:
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    size = 0
    while chunk := stream.read(CHUNK_SIZE):
        md5.update(chunk)
        sha256.update(chunk)
        size += len(chunk)
    return md5.hexdigest(), sha256.hexdigest(), size


def verify_file(path: Path, expected_md5: str, expected_size: int | None) -> dict[str, object]:
    """Return a machine-readable integrity report for one local artifact."""
    path = Path(path)
    if not path.is_file():
        return {
            "path": str(path), "valid": False, "actual_md5": None,
            "actual_sha256": None, "actual_size": None, "errors": ["missing"],
        }
    with path.open("rb") as stream:
        actual_md5, actual_sha256, actual_size = _hash_stream(stream)
    errors = []
    if actual_md5.lower() != expected_md5.lower():
        errors.append("md5_mismatch")
    if expected_size is not None and actual_size != expected_size:
        errors.append("size_mismatch")
    return {
        "path": str(path), "valid": not errors, "actual_md5": actual_md5,
        "actual_sha256": actual_sha256, "actual_size": actual_size, "errors": errors,
    }


def download_file(
    url: str,
    destination: Path,
    expected_md5: str,
    expected_size: int | None,
    resume: bool,
) -> dict[str, object]:
    """Download to ``.part``, verify it, then atomically publish it."""
    destination = Path(destination)
    if destination.exists():
        report = verify_file(destination, expected_md5, expected_size)
        if report["valid"]:
            return {**report, "reused": True, "resumed": False}
        raise FileExistsError(f"existing invalid file: {destination}; pass --force to replace it")

    part = destination.with_name(f"{destination.name}.part")
    if resume and part.exists():
        part_report = verify_file(part, expected_md5, expected_size)
        if part_report["valid"]:
            part.replace(destination)
            return {**part_report, "path": str(destination), "reused": False, "resumed": True}
    offset = part.stat().st_size if resume and part.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    request = Request(url, headers=headers)
    with urlopen(request) as response:
        status = response.getcode()
        append = offset > 0 and status == 206
        with part.open("ab" if append else "wb") as output:
            while chunk := response.read(CHUNK_SIZE):
                output.write(chunk)

    report = verify_file(part, expected_md5, expected_size)
    if not report["valid"]:
        raise ValueError(f"download verification failed for {destination}: {report['errors']}")
    part.replace(destination)
    return {**report, "path": str(destination), "reused": False, "resumed": append}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "VITO_MJ1")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--manifest", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="list planned downloads without network or filesystem writes")
    mode.add_argument("--verify-only", action="store_true", help="verify existing files without downloading")
    parser.add_argument("--resume", action="store_true", help="resume an existing .part file with HTTP Range")
    parser.add_argument("--force", action="store_true", help="replace an existing invalid completed file")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    args.manifest = args.manifest or args.data_root / "manifests" / "vito_4tu_2021_source.json"
    args.output_dir = args.output_dir or args.data_root / "raw"
    manifest = load_source_manifest(args.manifest)
    reports: list[dict[str, object]] = []
    for entry in manifest["files"]:
        destination = args.output_dir / entry["name"]
        if args.dry_run:
            reports.append({"path": str(destination), "url": entry["url"], "action": "download"})
        elif args.verify_only:
            reports.append(verify_file(destination, entry["md5"], entry["size_bytes"]))
        else:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            if args.force and destination.exists() and not verify_file(destination, entry["md5"], entry["size_bytes"])["valid"]:
                destination.unlink()
            reports.append(download_file(
                entry["url"], destination, entry["md5"], entry["size_bytes"], args.resume
            ))

    report = {"record_doi": manifest["record_doi"], "mode": "dry_run" if args.dry_run else "verify_only" if args.verify_only else "download", "files": reports}
    print(json.dumps(report, indent=2, sort_keys=True))
    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        report_path = args.data_root / "manifests" / "verification_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if all(item.get("valid", True) for item in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
