#!/usr/bin/env python3
"""Render or submit the gated two-node Gate 2B Slurm task matrix."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess

from degradation.eol_slurm import (
    MatrixChunk,
    build_sbatch_commands,
    parse_max_array_size,
    select_two_nodes,
    split_matrix_chunks,
)
from degradation.eol_storage import resolve_eol_storage_root


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SHARED_ROOT = Path("/data/lab/simulation/BetaBattery/route_a_gate2b_eol_6000")
DEFAULT_FALLBACK_ROOT = PROJECT_ROOT / "results" / "transition_data" / "gate2b_eol_6000"


def _query(command: list[str]) -> str:
    try:
        return subprocess.run(command, check=True, text=True, capture_output=True).stdout
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or error.stdout or str(error)).strip()
        raise RuntimeError(f"Command failed ({shlex.join(command)}): {detail}") from error


def _pilot_chunks(config):
    count = int(config["primary_per_stratum"])
    return [
        MatrixChunk(global_start=temperature_index * 2 * count + protocol_index * count, size=1)
        for temperature_index in range(len(config["ambient_temperatures_k"]))
        for protocol_index in range(len(config["protocol_families"]))
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "route_a_gate2b_eol_6000.json",
    )
    parser.add_argument("--mode", choices=("dry-run", "smoke", "eol-pilot", "formal"), default="dry-run")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--storage-root", type=Path)
    parser.add_argument("--preferred-storage-root", type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument("--fallback-storage-root", type=Path, default=DEFAULT_FALLBACK_ROOT)
    args = parser.parse_args()
    if args.mode == "dry-run" and args.submit:
        parser.error("--submit cannot be combined with --mode dry-run")

    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    storage_root = (
        args.storage_root.resolve()
        if args.storage_root is not None
        else resolve_eol_storage_root(
            args.preferred_storage_root,
            args.fallback_storage_root,
            min_free_gb=5.0,
        )
    )
    inventory_manifest_path = storage_root / "inventory" / "manifest.json"
    if not inventory_manifest_path.exists():
        raise FileNotFoundError(
            f"Inventory manifest not found at {inventory_manifest_path}; run build_eol_simulation_inventory.py first"
        )
    inventory_manifest = json.loads(inventory_manifest_path.read_text(encoding="utf-8"))

    sinfo_text = _query(["sinfo", "-h", "-p", "CPUcompute", "-N", "-o", "%N|%T|%C"])
    config_text = _query(["scontrol", "show", "config"])
    nodes = select_two_nodes(sinfo_text, config["allowed_nodes"])
    max_array_size = parse_max_array_size(config_text)
    total = (
        len(config["ambient_temperatures_k"])
        * len(config["protocol_families"])
        * int(config["primary_per_stratum"])
    )
    mode = "formal" if args.mode == "dry-run" else args.mode
    chunks = split_matrix_chunks(total, max_array_size) if mode == "formal" else _pilot_chunks(config)
    exports = {
        "CONFIG_PATH": str(config_path),
        "INVENTORY_PATH": inventory_manifest["primary_path"],
        "REPLACEMENTS_PATH": inventory_manifest["replacement_path"],
        "STORAGE_ROOT": str(storage_root),
    }
    if mode == "smoke":
        exports["MAX_CYCLES_OVERRIDE"] = "3"
    commands = build_sbatch_commands(
        chunks,
        nodes,
        sbatch_script=str(PROJECT_ROOT / "slurm" / "run_eol_trajectory_array.sbatch"),
        exports=exports,
    )

    (PROJECT_ROOT / "slurm_logs" / "gate2b_eol_6000").mkdir(parents=True, exist_ok=True)
    job_ids = []
    if args.submit:
        for command in commands:
            output = _query(command).strip()
            job_ids.append(output.split(";")[0])
    submitted_at = datetime.now(timezone.utc).isoformat()
    manifest = {
        "schema_version": "route-a-gate2b-submission-v1",
        "mode": mode,
        "submitted": bool(args.submit),
        "submitted_at_utc": submitted_at,
        "storage_root": str(storage_root),
        "inventory_manifest": str(inventory_manifest_path),
        "inventory_config_sha256": inventory_manifest["config_sha256"],
        "max_array_size": max_array_size,
        "selected_nodes": [node.__dict__ for node in nodes],
        "concurrency": sum(node.total_cpus for node in nodes),
        "chunks": [chunk.__dict__ for chunk in chunks],
        "commands": [shlex.join(command) for command in commands],
        "job_ids": job_ids,
    }
    manifest_dir = storage_root / "submissions"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    manifest_path = manifest_dir / f"{mode}_{stamp}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), **manifest}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
