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
    "timestamp": ("timestamp", "datetime", "date time", "unnamed: 0", "unnamed 0"),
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

    result["source_row"] = frame.index.to_numpy(dtype=np.int64)
    valid = result[["time_s", "step_index", "voltage_v", "current_a"]].notna().all(axis=1)
    result = result.loc[valid].copy()
    if result.empty:
        raise ValueError("VITO source has no finite time/step/current/voltage rows")
    elapsed_time = result["time_s"] - float(result["time_s"].iloc[0])
    if (elapsed_time.diff().dropna() < 0).any():
        timestamp_col = _find_column(frame, _ALIASES["timestamp"])
        if timestamp_col is None:
            raise ValueError("VITO elapsed time resets but no absolute timestamp is available")
        timestamps = pd.to_datetime(frame.loc[result.index, timestamp_col], errors="coerce")
        if timestamps.isna().any():
            raise ValueError("VITO absolute timestamp contains invalid values")
        if (elapsed_time.diff().dropna() < 0).any():
            order = timestamps.sort_values(kind="mergesort").index
            result = result.loc[order].copy()
            timestamps = timestamps.loc[order]
        elapsed_time = (timestamps - timestamps.iloc[0]).dt.total_seconds()
    result["time_s"] = elapsed_time.to_numpy(dtype=float)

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


def extract_reference_capacity_events(
    frame: pd.DataFrame,
    *,
    min_capacity_ah: float = 2.5,
    max_capacity_ah: float = 3.8,
    min_start_voltage_v: float = 4.1,
    max_end_voltage_v: float = 2.6,
    min_discharge_current_a: float = 0.05,
    bol_max_current_a: float = 0.25,
    current_tolerance: float = 0.05,
    min_fraction: float = 0.9,
) -> pd.DataFrame:
    """Extract complete constant-current reference discharge episodes.

    VITO's discharge-capacity column is cumulative across the recording.  A
    physical capacity event is therefore the increment within one contiguous
    ``(cycle, step_index)`` discharge episode, not the maximum value of a
    derived cycle group.
    """
    required = {
        "cycle", "step_index", "current_a", "voltage_v", "source_row",
        "discharge_capacity_ah",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"reference event frame missing columns: {sorted(missing)}")
    if not (0.0 < min_fraction <= 1.0):
        raise ValueError("min_fraction must be in (0, 1]")
    if min_capacity_ah <= 0.0 or max_capacity_ah <= min_capacity_ah:
        raise ValueError("capacity bounds are invalid")

    events: list[dict[str, Any]] = []
    ordered = frame.sort_values("source_row", kind="stable")
    grouped = ordered.groupby(["cycle", "step_index"], sort=False, observed=True)
    for (source_cycle, step_index), group in grouped:
        current = pd.to_numeric(group["current_a"], errors="coerce").to_numpy(dtype=float)
        voltage = pd.to_numeric(group["voltage_v"], errors="coerce").to_numpy(dtype=float)
        capacity = pd.to_numeric(group["discharge_capacity_ah"], errors="coerce").to_numpy(dtype=float)
        source_rows = pd.to_numeric(group["source_row"], errors="coerce").to_numpy(dtype=float)
        if len(group) < 3 or not np.isfinite(current).all() or not np.isfinite(voltage).all():
            continue
        if not np.isfinite(capacity).all() or not np.isfinite(source_rows).all():
            continue

        discharge_mask = current <= -abs(float(min_discharge_current_a))
        if float(np.mean(discharge_mask)) < min_fraction:
            continue
        discharge_current = current[discharge_mask]
        if discharge_current.size == 0:
            continue
        median_current = float(np.median(discharge_current))
        current_band = max(abs(median_current) * float(current_tolerance), 1e-6)
        plateau_fraction = float(np.mean(np.abs(current - median_current) <= current_band))
        if plateau_fraction < min_fraction:
            continue
        if float(voltage[0]) < float(min_start_voltage_v) or float(voltage[-1]) > float(max_end_voltage_v):
            continue

        capacity_start = float(np.min(capacity))
        capacity_end = float(np.max(capacity))
        capacity_ah = capacity_end - capacity_start
        if not (float(min_capacity_ah) <= capacity_ah <= float(max_capacity_ah)):
            continue

        events.append({
            "source_cycle": int(source_cycle),
            "step_index": int(step_index),
            "source_row_start": int(np.min(source_rows)),
            "source_row_end": int(np.max(source_rows)),
            "capacity_start_ah": capacity_start,
            "capacity_end_ah": capacity_end,
            "capacity_ah": capacity_ah,
            "voltage_start_v": float(voltage[0]),
            "voltage_end_v": float(voltage[-1]),
            "current_median_a": median_current,
            "current_plateau_fraction": plateau_fraction,
            "extraction_method": "contiguous_step_capacity_increment",
        })

    if not events:
        raise ValueError("VITO source has no complete reference capacity events")
    result = pd.DataFrame(events).sort_values("source_row_start", kind="stable").reset_index(drop=True)
    result.insert(0, "event_id", np.arange(len(result), dtype=np.int64))
    bol_candidates = result["current_median_a"].abs() <= float(bol_max_current_a)
    if bol_candidates.any():
        first_bol_source_cycle = result.loc[bol_candidates, "source_cycle"].iloc[0]
        initial_bol = result[bol_candidates & (result["source_cycle"] == first_bol_source_cycle)]
        bol_capacity = float(initial_bol["capacity_ah"].max())
    else:
        bol_capacity = float(result["capacity_ah"].iloc[0])
    result["soh_pct"] = result["capacity_ah"] / bol_capacity * 100.0
    result["bol_capacity_ah"] = bol_capacity
    return result


def build_rpt_summary_and_dva_inputs(
    frame: pd.DataFrame,
    events: pd.DataFrame,
    *,
    cell_id: int,
    temperature_k: float,
    c20_max_current_a: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build one row per RPT block and select its first complete C/20 curve."""
    summary_columns = [
        "cell_id", "rpt_id", "source_cycle", "cycle", "physical_cycle_status",
        "rpt_time_s", "rpt_interval_days", "dva_selected_event_id", "dva_step_index",
        "dva_source_row_start", "dva_source_row_end", "capacity_ah", "soh_pct",
        "temperature_k", "resistance_ohm", "lli_pct", "lam_ne_pct", "lam_pe_pct",
        "resistance_status", "dva_status",
    ]
    dva_columns = [
        "rpt_id", "checkpoint", "source_cycle", "event_id", "step_index", "time_s",
        "capacity_ah", "voltage_v", "current_a", "source_row",
    ]
    if events.empty:
        return pd.DataFrame(columns=summary_columns), pd.DataFrame(columns=dva_columns)

    c20_events = events[events["current_median_a"].abs() <= float(c20_max_current_a)]
    selected = (
        c20_events.sort_values("source_row_start", kind="stable")
        .drop_duplicates("source_cycle", keep="first")
        .reset_index(drop=True)
    )
    summary_rows: list[dict[str, Any]] = []
    dva_parts: list[pd.DataFrame] = []
    previous_time_s: float | None = None
    for rpt_id, event in selected.iterrows():
        row_start = int(event["source_row_start"])
        row_end = int(event["source_row_end"])
        curve = frame[frame["source_row"].between(row_start, row_end)].copy()
        curve = curve.sort_values("source_row", kind="stable")
        if curve.empty:
            raise ValueError(f"DVA event {int(event['event_id'])} has no source rows")
        rpt_time_s = float(curve["time_s"].iloc[0])
        interval_days = np.nan if previous_time_s is None else (rpt_time_s - previous_time_s) / 86400.0
        previous_time_s = rpt_time_s

        capacity = pd.to_numeric(curve["discharge_capacity_ah"], errors="coerce")
        dva_parts.append(pd.DataFrame({
            "rpt_id": int(rpt_id),
            "checkpoint": int(rpt_id),
            "source_cycle": int(event["source_cycle"]),
            "event_id": int(event["event_id"]),
            "step_index": curve["step_index"].to_numpy(dtype=np.int64),
            "time_s": curve["time_s"].to_numpy(dtype=float) - rpt_time_s,
            "capacity_ah": capacity.to_numpy(dtype=float) - float(capacity.min()),
            "voltage_v": curve["voltage_v"].to_numpy(dtype=float),
            "current_a": curve["current_a"].to_numpy(dtype=float),
            "source_row": curve["source_row"].to_numpy(dtype=np.int64),
        }))
        summary_rows.append({
            "cell_id": int(cell_id),
            "rpt_id": int(rpt_id),
            "source_cycle": int(event["source_cycle"]),
            "cycle": np.nan,
            "physical_cycle_status": "not_available_from_source",
            "rpt_time_s": rpt_time_s,
            "rpt_interval_days": interval_days,
            "dva_selected_event_id": int(event["event_id"]),
            "dva_step_index": int(event["step_index"]),
            "dva_source_row_start": row_start,
            "dva_source_row_end": row_end,
            "capacity_ah": float(event["capacity_ah"]),
            "soh_pct": float(event["soh_pct"]),
            "temperature_k": float(temperature_k),
            "resistance_ohm": np.nan,
            "lli_pct": np.nan,
            "lam_ne_pct": np.nan,
            "lam_pe_pct": np.nan,
            "resistance_status": "not_evaluated",
            "dva_status": "pending_stage0",
        })

    summary = pd.DataFrame(summary_rows, columns=summary_columns)
    dva = pd.concat(dva_parts, ignore_index=True) if dva_parts else pd.DataFrame(columns=dva_columns)
    return summary, dva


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

        cycle_summary = extract_reference_capacity_events(frame)
        cycle_summary["temperature_k"] = float(temperature_k)
        cycle_summary["protocol_family"] = protocol_family
        cycle_summary.to_csv(output_cell_dir / "cycle_summary.csv", index=False)

        summary, dva_inputs = build_rpt_summary_and_dva_inputs(
            frame,
            cycle_summary,
            cell_id=cell_id,
            temperature_k=temperature_k,
        )
        summary.to_csv(output_cell_dir / "summary.csv", index=False)
        dva_inputs.to_csv(output_cell_dir / "dva_input_curves.csv", index=False)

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
            "source_row_count": int(len(frame)),
            "nominal_capacity_ah": self.nominal_capacity_ah,
            "reference_capacity_status": "episode_increment",
            "reference_capacity_events": int(len(cycle_summary)),
            "rpt_blocks": int(len(summary)),
            "bol_capacity_ah": float(cycle_summary["bol_capacity_ah"].iloc[0]),
            "physical_cycle_status": "not_available_from_source",
            "lli_lam_status": "pending_stage0",
            "dva_selection_rule": "first_complete_c20_per_rpt_block",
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
    # Keep legacy numerical helpers for regression; the public CLI has one writer.
    from scripts.data_processing.rebuild_vito_rpt import rebuild
    args = _parse_args()
    if args.temperature_k != 298.15:
        raise ValueError("only the confirmed 25 C source is supported")
    if args.source_dir and args.source_dir.resolve() != (args.data_root / "raw").resolve():
        raise ValueError("use --data-root with its canonical raw/ directory")
    manifest = load_source_manifest(args.manifest or args.data_root / "manifests/vito_4tu_2021_source.json")
    verification = json.loads((args.data_root / "manifests/verification_report.json").read_text())
    reports = {Path(item["path"]).name: item for item in verification["files"]}
    entries = [e for e in manifest["files"] if args.cell_id is None or e["cell_id"] == args.cell_id]
    if not entries:
        raise ValueError("requested cell is not in the source manifest")
    for entry in entries:
        rebuild(entry, args.data_root, (args.output_dir or args.data_root / "cleaned") / f"cell_{entry['cell_id']}",
                reports[entry["name"]])
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
