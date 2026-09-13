from __future__ import annotations

import argparse
import csv
import json
import math
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = Path(os.getenv("BETABATTERY_DATA_DIR", PROJECT_ROOT / "data")) / "Pouches"
DEFAULT_OUTPUT_ROOT = DEFAULT_DATA_ROOT / "cleaned" if (DEFAULT_DATA_ROOT / "cleaned").exists() else DEFAULT_DATA_ROOT / "clean"

CORE_PARQUET_COLUMNS = [
    "time_stamp",
    "del_time",
    "current (A)",
    "voltage (V)",
    "step_no",
    "temp",
    "source",
    "rpt",
    "soc",
]


@dataclass(frozen=True)
class CellRecord:
    cell_index: int
    group_index: int | None
    efc_life: float | None
    cell_type: str


def cell_category(cell_type: str) -> str:
    return cell_type.split("-", maxsplit=1)[0]


def read_cell_records(data_root: Path) -> dict[int, CellRecord]:
    relation_path = data_root / "number_relationship.xlsx"
    table = pd.read_excel(relation_path, sheet_name="Sheet1")
    records: dict[int, CellRecord] = {}
    for row in table.to_dict("records"):
        cell_index = int(row["cell index"])
        records[cell_index] = CellRecord(
            cell_index=cell_index,
            group_index=_optional_int(row.get("group index")),
            efc_life=_optional_float(row.get("efc life")),
            cell_type=str(row.get("Cell Type", "")).strip(),
        )
    return records


def _optional_int(value: Any) -> int | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return int(value)


def _optional_float(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return float(value)


def map_zip_members(zip_path: Path, pattern: str) -> dict[int, str]:
    regex = re.compile(pattern)
    members: dict[int, str] = {}
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            match = regex.search(name)
            if match:
                members[int(match.group(1))] = name
    return members


def read_rpt_excel(archive: zipfile.ZipFile, member: str) -> pd.DataFrame:
    with archive.open(member) as source:
        return pd.read_excel(source, sheet_name="Sheet1")


def clean_summary(rpt_df: pd.DataFrame, record: CellRecord) -> pd.DataFrame:
    df = rpt_df.copy()
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    rpt_number_col = "RPT Number" if "RPT Number" in df.columns else "rpt"
    if rpt_number_col not in df.columns:
        raise KeyError(f"RPT number column not found. Columns: {df.columns.tolist()}")
    capacity_col = "discharge_cap" if "discharge_cap" in df.columns else "discharge_ah"
    if capacity_col not in df.columns:
        raise KeyError(f"Discharge capacity column not found. Columns: {df.columns.tolist()}")

    if "is_outlier" in df.columns and (~df["is_outlier"].astype(bool)).any():
        df = df[~df["is_outlier"].astype(bool)].copy()

    if capacity_col != "discharge_cap":
        df["discharge_cap"] = df[capacity_col]
    df["rpt_number"] = df[rpt_number_col].astype(str)
    df["rpt_index"] = df["rpt_number"].str.extract(r"(\d+)").astype(float).astype("Int64")
    df = collapse_duplicate_rpts(df)
    df["checkpoint"] = np.arange(len(df), dtype=int)
    df["cell_id"] = f"cell_{record.cell_index:03d}"
    df["cell_type"] = record.cell_type
    df["group_index"] = record.group_index
    df["efc_life"] = record.efc_life
    df["capacity_ah"] = pd.to_numeric(df["discharge_cap"], errors="coerce")
    first_capacity = df["capacity_ah"].dropna().iloc[0] if not df["capacity_ah"].dropna().empty else np.nan
    df["soh_pct"] = 100.0 * df["capacity_ah"] / first_capacity

    ordered = [
        "checkpoint",
        "rpt_index",
        "rpt_number",
        "time_stamp",
        "discharge_cap",
        "capacity_ah",
        "soh_pct",
        "dcr_pulse",
        "dcr_post_pulse",
        "time_stamp_dcr",
        "capacity loss (%)",
        "dcr increase (%)",
        "cell_id",
        "cell_type",
        "group_index",
        "efc_life",
        "test_case",
        "temperature",
        "current ",
        "SOC",
        "total_throughput_ah",
        "median_temperature",
    ]
    return df[[col for col in ordered if col in df.columns]]


def collapse_duplicate_rpts(df: pd.DataFrame) -> pd.DataFrame:
    if not df["rpt_index"].duplicated().any():
        return df.sort_values(["rpt_index", "time_stamp"], na_position="last").reset_index(drop=True)

    aggregations = {}
    for column in df.columns:
        if column == "rpt_index":
            continue
        if column in {"discharge_cap", "discharge_ah", "dcr_pulse", "dcr_post_pulse", "capacity loss (%)", "dcr increase (%)", "total_throughput_ah", "median_temperature"}:
            aggregations[column] = "mean"
        else:
            aggregations[column] = "first"
    return (
        df.sort_values(["rpt_index", "time_stamp"], na_position="last")
        .groupby("rpt_index", as_index=False)
        .agg(aggregations)
        .reset_index(drop=True)
    )


def parquet_source_for_cell(data_root: Path, parquet_members: dict[int, str], cell_index: int) -> tuple[str, Path | str] | None:
    updated = data_root / "updated_data" / f"{cell_index:03d}_single_parquet_with_soc_and_corrections_updated.parquet"
    if updated.exists():
        return "file", updated
    member = parquet_members.get(cell_index)
    if member:
        return "zip", member
    return None


def extract_parquet_member(archive: zipfile.ZipFile, member: str) -> Path:
    suffix = Path(member).suffix
    temp = tempfile.NamedTemporaryFile(prefix="pouches_", suffix=suffix, delete=False)
    temp_path = Path(temp.name)
    try:
        with archive.open(member) as source, temp:
            while True:
                chunk = source.read(1024 * 1024 * 16)
                if not chunk:
                    break
                temp.write(chunk)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return temp_path


def clean_traces(parquet_path: Path, summary: pd.DataFrame) -> pd.DataFrame:
    parquet_file = pq.ParquetFile(parquet_path)
    wanted = [col for col in CORE_PARQUET_COLUMNS if col in parquet_file.schema.names]
    if not {"time_stamp", "current (A)", "voltage (V)", "rpt"}.issubset(set(wanted)):
        return empty_traces()

    checkpoint_by_rpt = {
        int(row.rpt_index): int(row.checkpoint)
        for row in summary[["rpt_index", "checkpoint"]].dropna().itertuples(index=False)
    }
    chunks = []
    for row_group in range(parquet_file.num_row_groups):
        frame = parquet_file.read_row_group(row_group, columns=wanted).to_pandas()
        frame = frame[pd.notna(frame["rpt"])]
        if not frame.empty:
            chunks.append(frame)
    if not chunks:
        return empty_traces()

    data = pd.concat(chunks, ignore_index=True)
    traces = []
    for rpt_value, group in data.groupby("rpt", sort=True):
        try:
            rpt_index = int(float(rpt_value))
        except (TypeError, ValueError):
            continue
        checkpoint = checkpoint_by_rpt.get(rpt_index)
        if checkpoint is None:
            continue
        segment = longest_discharge_segment(group)
        if segment is None:
            continue
        traces.append(format_trace(segment, checkpoint, rpt_index))

    if not traces:
        return empty_traces()
    return pd.concat(traces, ignore_index=True)


def longest_discharge_segment(frame: pd.DataFrame) -> pd.DataFrame | None:
    work = frame.sort_values("time_stamp").reset_index(drop=True)
    current = pd.to_numeric(work["current (A)"], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(current)
    if not finite.any():
        return None

    negative = finite & (current < -0.02)
    positive = finite & (current > 0.02)
    mask = negative if negative.sum() >= positive.sum() else positive
    segments = contiguous_true_segments(mask)
    if not segments:
        return None
    start, stop = max(segments, key=lambda item: item[1] - item[0])
    if stop - start < 5:
        return None
    return work.iloc[start:stop].copy()


def contiguous_true_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[False, mask, False].astype(int))
    starts = np.where(edges == 1)[0]
    stops = np.where(edges == -1)[0]
    return list(zip(starts, stops))


def format_trace(segment: pd.DataFrame, checkpoint: int, rpt_index: int) -> pd.DataFrame:
    segment = segment.sort_values("time_stamp").reset_index(drop=True)
    time_s = (pd.to_datetime(segment["time_stamp"]) - pd.to_datetime(segment["time_stamp"]).iloc[0]).dt.total_seconds()
    current = pd.to_numeric(segment["current (A)"], errors="coerce").to_numpy(dtype=float)
    capacity = cumulative_capacity_ah(time_s.to_numpy(dtype=float), current)

    out = pd.DataFrame(
        {
            "checkpoint": checkpoint,
            "rpt_index": rpt_index,
            "trace_role": "low_rate_discharge",
            "time_s": time_s,
            "current_a": current,
            "voltage_v": pd.to_numeric(segment["voltage (V)"], errors="coerce"),
            "capacity_ah": capacity,
        }
    )
    for source_col, target_col in (("temp", "temp_c"), ("soc", "soc"), ("step_no", "step_no"), ("source", "source")):
        if source_col in segment.columns:
            out[target_col] = segment[source_col].to_numpy()
    return out


def cumulative_capacity_ah(time_s: np.ndarray, current_a: np.ndarray) -> np.ndarray:
    capacity = np.zeros_like(time_s, dtype=float)
    if len(time_s) < 2:
        return capacity
    dt = np.diff(time_s)
    avg_current = 0.5 * (np.abs(current_a[1:]) + np.abs(current_a[:-1]))
    capacity[1:] = np.cumsum(avg_current * dt / 3600.0)
    return capacity


def empty_traces() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "checkpoint",
            "rpt_index",
            "trace_role",
            "time_s",
            "current_a",
            "voltage_v",
            "capacity_ah",
            "temp_c",
            "soc",
            "step_no",
            "source",
        ]
    )


def process_all(data_root: Path, output_root: Path) -> dict[str, Any]:
    records = read_cell_records(data_root)
    rpt_members = map_zip_members(data_root / "rpt_data.zip", r"/(\d{3})_dchg_cap_rpt\.xlsx$")
    parquet_members = map_zip_members(
        data_root / "parquet_data.zip",
        r"/(\d{3})_single_parquet_with_soc_and_corrections(?:_updated)?\.parquet$",
    )
    output_root.mkdir(parents=True, exist_ok=True)

    manifest = {
        "cell_count": len(records),
        "summary_count": 0,
        "trace_count": 0,
        "missing_rpt": [],
        "missing_parquet": [],
        "trace_failures": [],
        "cells": [],
    }

    with zipfile.ZipFile(data_root / "rpt_data.zip") as rpt_zip, zipfile.ZipFile(data_root / "parquet_data.zip") as parquet_zip:
        for cell_index in sorted(records):
            record = records[cell_index]
            cell_id = f"cell_{cell_index:03d}"
            category = cell_category(record.cell_type)
            cell_dir = output_root / category / cell_id
            cell_dir.mkdir(parents=True, exist_ok=True)

            rpt_member = rpt_members.get(cell_index)
            if not rpt_member:
                manifest["missing_rpt"].append(cell_id)
                continue
            summary = clean_summary(read_rpt_excel(rpt_zip, rpt_member), record)
            summary.to_csv(cell_dir / "summary.csv", index=False)
            manifest["summary_count"] += 1

            parquet_source = parquet_source_for_cell(data_root, parquet_members, cell_index)
            trace_rows = 0
            if parquet_source is None:
                manifest["missing_parquet"].append(cell_id)
                traces = empty_traces()
            else:
                source_kind, source_value = parquet_source
                temp_path: Path | None = None
                try:
                    parquet_path = Path(source_value) if source_kind == "file" else extract_parquet_member(parquet_zip, str(source_value))
                    temp_path = None if source_kind == "file" else parquet_path
                    traces = clean_traces(parquet_path, summary)
                    trace_rows = len(traces)
                except Exception as exc:
                    manifest["trace_failures"].append({"cell_id": cell_id, "error": repr(exc)})
                    traces = empty_traces()
                finally:
                    if temp_path is not None:
                        temp_path.unlink(missing_ok=True)

            traces.to_csv(cell_dir / "traces.csv", index=False)
            if trace_rows:
                manifest["trace_count"] += 1
            manifest["cells"].append(
                {
                    "cell_id": cell_id,
                    "cell_category": category,
                    "cell_type": record.cell_type,
                    "group_index": record.group_index,
                    "relative_dir": str(Path(category) / cell_id),
                    "summary_rows": int(len(summary)),
                    "trace_rows": int(trace_rows),
                    "rpt_member": rpt_member,
                    "parquet_source": None if parquet_source is None else str(parquet_source[1]),
                }
            )
            print(f"{cell_id}: summary={len(summary)} trace_rows={trace_rows}", flush=True)

    with (output_root / "manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean the Pouches Zenodo dataset into per-cell summary and RPT traces.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    manifest = process_all(args.data_root, args.output_root)
    print(json.dumps({key: manifest[key] for key in ("cell_count", "summary_count", "trace_count", "missing_rpt", "missing_parquet", "trace_failures")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
