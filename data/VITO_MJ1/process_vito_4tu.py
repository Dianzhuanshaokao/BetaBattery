#!/usr/bin/env python3
"""Clean VITO/4TU LG MJ1 source CSV files into the schema-v2 cell layout."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from data_ingestion.vito_manifest import load_source_manifest


_ALIASES = {
    "time_s": ("time_s", "total_time_seconds", "total time seconds"),
    "step_index": ("step", "step_index", "step index"),
    "voltage_v": ("voltage_v", "voltage", "voltage v"),
    "current_a": ("current_a", "current", "current a"),
    "charge_capacity_ah": ("charge_capacity_ah", "charge capacity ah"),
    "discharge_capacity_ah": ("discharge_capacity_ah", "discharge capacity ah"),
    "charge_energy_wh": ("charge_capacity_wh", "charge energy wh"),
    "discharge_energy_wh": ("discharge_capacity_wh", "discharge energy wh"),
    "cycle": ("cycle", "cycle_index", "cycle index"),
}


def _normalized_name(name: object) -> str:
    return " ".join(str(name).strip().lower().replace("_", " ").split())


def _find_column(frame: pd.DataFrame, aliases: tuple[str, ...]) -> str | None:
    normalized = {_normalized_name(column): column for column in frame.columns}
    for alias in aliases:
        if _normalized_name(alias) in normalized:
            return normalized[_normalized_name(alias)]
    return None


def _require_column(frame: pd.DataFrame, key: str) -> str:
    column = _find_column(frame, _ALIASES[key])
    if column is None:
        raise ValueError(f"VITO source is missing required column for {key}")
    return column


def _derive_cycle_index(step_index: pd.Series) -> pd.Series:
    values = pd.to_numeric(step_index, errors="coerce")
    if values.isna().any():
        raise ValueError("VITO Step column contains non-numeric values")
    step_values = values.to_numpy(dtype=float)
    reset = np.zeros(len(step_values), dtype=np.int64)
    if len(step_values) > 1:
        reset[1:] = ((np.diff(step_values) < 0) | ((step_values[1:] == 0) & (step_values[:-1] > 0))).astype(np.int64)
    return pd.Series(np.cumsum(reset), index=step_index.index, dtype="int64")


def normalize_vito_columns(frame: pd.DataFrame, temperature_k: float) -> pd.DataFrame:
    """Normalize a raw VITO CSV while preserving the recorded current sign."""
    if not np.isfinite(float(temperature_k)) or float(temperature_k) <= 0.0:
        raise ValueError("temperature_k must be finite and greater than 0 K")

    time_col = _require_column(frame, "time_s")
    step_col = _require_column(frame, "step_index")
    voltage_col = _require_column(frame, "voltage_v")
    current_col = _require_column(frame, "current_a")

    result = pd.DataFrame(index=frame.index)
    result["time_s"] = pd.to_numeric(frame[time_col], errors="coerce")
    result["step_index"] = pd.to_numeric(frame[step_col], errors="coerce")
    result["voltage_v"] = pd.to_numeric(frame[voltage_col], errors="coerce")
    result["current_a"] = pd.to_numeric(frame[current_col], errors="coerce")

    for output_name in ("charge_capacity_ah", "discharge_capacity_ah", "charge_energy_wh", "discharge_energy_wh"):
        source_column = _find_column(frame, _ALIASES[output_name])
        result[output_name] = (
            pd.to_numeric(frame[source_column], errors="coerce")
            if source_column is not None
            else np.nan
        )

    result["source_row"] = np.arange(len(result), dtype=np.int64)
    valid = result[["time_s", "step_index", "voltage_v", "current_a"]].notna().all(axis=1)
    result = result.loc[valid].copy()
    if result.empty:
        raise ValueError("VITO source has no finite time/step/current/voltage rows")
    result["time_s"] = result["time_s"] - float(result["time_s"].iloc[0])
    if (result["time_s"].diff().dropna() < 0).any():
        raise ValueError("VITO time_s must be monotonic")

    cycle_col = _find_column(frame, _ALIASES["cycle"])
    if cycle_col is not None:
        cycle = pd.to_numeric(frame.loc[result.index, cycle_col], errors="coerce")
        if cycle.isna().any():
            raise ValueError("VITO cycle column contains non-numeric values")
        result["cycle"] = cycle.astype("int64")
    else:
        result["cycle"] = _derive_cycle_index(result["step_index"])
    result["temperature_k"] = float(temperature_k)

    columns = [
        "time_s", "step_index", "current_a", "voltage_v", "temperature_k", "cycle",
        "source_row", "charge_capacity_ah", "discharge_capacity_ah", "charge_energy_wh",
        "discharge_energy_wh",
    ]
    return result[columns].reset_index(drop=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class VitoCellCleaner:
    def __init__(self, nominal_capacity_ah: float = 3.5):
        self.nominal_capacity_ah = float(nominal_capacity_ah)
        if not np.isfinite(self.nominal_capacity_ah) or self.nominal_capacity_ah <= 0.0:
            raise ValueError("nominal_capacity_ah must be finite and greater than 0")

    def clean(
        self,
        source_file: Path,
        cell_id: int,
        temperature_k: float,
        protocol_family: str,
        output_cell_dir: Path,
    ) -> dict[str, Any]:
        source_file = Path(source_file)
        frame = normalize_vito_columns(pd.read_csv(source_file), temperature_k=temperature_k)
        output_cell_dir = Path(output_cell_dir)
        output_cell_dir.mkdir(parents=True, exist_ok=True)

        capacities = frame.groupby("cycle", sort=True)["discharge_capacity_ah"].max().dropna()
        if capacities.empty:
            raise ValueError(f"VITO source has no discharge capacity for cell {cell_id}")
        bol_capacity = float(capacities.iloc[0])
        if bol_capacity <= 0.0:
            raise ValueError(f"VITO source has invalid BOL capacity for cell {cell_id}")

        cycle_summary = pd.DataFrame({"cycle": capacities.index.astype(int), "capacity_ah": capacities.to_numpy()})
        cycle_summary["soh_pct"] = cycle_summary["capacity_ah"] / bol_capacity * 100.0
        cycle_summary["temperature_k"] = float(temperature_k)
        cycle_summary["protocol_family"] = protocol_family
        cycle_summary.to_csv(output_cell_dir / "cycle_summary.csv", index=False)

        summary = cycle_summary[["cycle", "capacity_ah", "soh_pct", "temperature_k"]].copy()
        summary.insert(0, "cell_id", int(cell_id))
        summary["resistance_ohm"] = np.nan
        summary["lli_pct"] = np.nan
        summary["lam_ne_pct"] = np.nan
        summary["lam_pe_pct"] = np.nan
        summary.to_csv(output_cell_dir / "summary.csv", index=False)

        trace_columns = ["time_s", "step_index", "current_a", "voltage_v", "temperature_k", "cycle", "source_row"]
        frame[trace_columns].to_csv(output_cell_dir / "traces.csv", index=False)

        protocol = {
            "cell_id": int(cell_id),
            "temperature_k": float(temperature_k),
            "protocol_family": str(protocol_family),
            "nominal_capacity_ah": self.nominal_capacity_ah,
            "current_sign_convention": {"charge": "positive", "discharge": "negative"},
            "source_file": source_file.name,
        }
        (output_cell_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

        report = {
            "schema_version": "2",
            "processing_version": "schema-v2",
            "cell_id": int(cell_id),
            "temperature_k": float(temperature_k),
            "protocol_family": str(protocol_family),
            "source_file": source_file.name,
            "source_sha256": _sha256(source_file),
            "source_rows": int(len(frame)),
            "cycles": int(len(cycle_summary)),
            "nominal_capacity_ah": self.nominal_capacity_ah,
            "lli_lam_status": "not_available_from_source",
            "current_sign_convention": {"charge": "positive", "discharge": "negative"},
        }
        (output_cell_dir / "preprocessing_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "VITO_MJ1")
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--temperature-k", type=float, default=298.15)
    parser.add_argument("--cell-id", type=int)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    source_dir = args.source_dir or args.data_root / "sources" / "vito_4tu_2021" / "raw"
    output_dir = args.output_dir or args.data_root / "cleaned" / "schema_v2" / "vito_4tu_2021" / "cells"
    manifest_path = args.manifest or args.data_root / "manifests" / "vito_4tu_2021_source.json"
    manifest = load_source_manifest(manifest_path)
    cleaner = VitoCellCleaner()
    entries = [entry for entry in manifest["files"] if args.cell_id is None or entry["cell_id"] == args.cell_id]
    if not entries:
        raise ValueError(f"No VITO manifest entry selected for cell {args.cell_id}")
    reports = []
    for entry in entries:
        reports.append(cleaner.clean(
            source_dir / entry["name"], entry["cell_id"], entry["temperature_k"], entry["protocol_family"],
            output_dir / f"cell_{entry['cell_id']}",
        ))
    print(json.dumps({"processed_cells": len(reports), "reports": reports}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
