import argparse
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat


import os

WORKSPACE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("BETABATTERY_DATA_DIR", WORKSPACE_DIR / "data")) / "XJTU"
DEFAULT_RAW_DIR = DATA_DIR / "raw" / "Battery Dataset" / "Batch-6"
DEFAULT_CLEAN_DIR = DATA_DIR / "cleaned" if (DATA_DIR / "cleaned").exists() else DATA_DIR / "clean"
NOMINAL_CAPACITY_AH = 2.0
ROOM_TEMPERATURE_C = 25


def downsample_to_30s(df_step: pd.DataFrame, time_col: str) -> pd.DataFrame:
    df_step = df_step.sort_values(time_col).copy()
    times = df_step[time_col].to_numpy(dtype=float)
    if len(times) == 0:
        return df_step.assign(time_s=pd.Series(dtype=float))

    start_time = times[0]
    elapsed_times = times - start_time
    max_elapsed = elapsed_times[-1]
    target_times = np.arange(0.0, max_elapsed + 1e-3, 30.0)

    indices = []
    for target in target_times:
        idx = np.searchsorted(elapsed_times, target)
        if idx >= len(elapsed_times):
            idx = len(elapsed_times) - 1
        elif idx > 0 and abs(elapsed_times[idx] - target) > abs(elapsed_times[idx - 1] - target):
            idx -= 1
        indices.append(idx)

    unique_indices = list(dict.fromkeys(indices))
    df_resampled = df_step.iloc[unique_indices].copy()
    df_resampled["time_s"] = elapsed_times[unique_indices]
    return df_resampled


def _as_1d_float(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=float).reshape(-1)


def _battery_number(path: Path) -> int:
    match = re.search(r"battery-(\d+)\.mat$", path.name, re.IGNORECASE)
    if not match:
        raise ValueError(f"Could not parse XJTU battery number from {path.name}")
    return int(match.group(1))


def _output_dir_for_battery(output_dir: Path, battery_number: int) -> Path:
    return output_dir / f"{ROOM_TEMPERATURE_C}T_SimSatellite_XJTU_cell_{battery_number}"


def _display_path(path: Path) -> Path:
    resolved = path.resolve()
    try:
        return resolved.relative_to(WORKSPACE_DIR)
    except ValueError:
        return path


def _description(step: dict[str, Any]) -> str:
    return str(step.get("description", ""))


def _is_capacity_test(step: dict[str, Any]) -> bool:
    return "test capacity" in _description(step).lower()


def _discharge_mask(step: dict[str, Any]) -> np.ndarray:
    return _as_1d_float(step["current_A"]) < -1e-8


def _discharge_capacity_ah(step: dict[str, Any]) -> float:
    mask = _discharge_mask(step)
    capacity = _as_1d_float(step["capacity_Ah"])
    if not np.any(mask):
        return float("nan")
    discharge_capacity = capacity[mask]
    return float(np.nanmax(discharge_capacity) - np.nanmin(discharge_capacity))


def _summary_capacity(summary: dict[str, Any] | None, source_index: int, step: dict[str, Any]) -> float:
    if summary and "discharge_capacity_Ah" in summary:
        values = _as_1d_float(summary["discharge_capacity_Ah"])
        if source_index < len(values) and np.isfinite(values[source_index]):
            return float(values[source_index])
    return _discharge_capacity_ah(step)


def _cumulative_throughput_ah(summary: dict[str, Any] | None, source_index: int) -> float:
    if not summary:
        return float("nan")
    total = 0.0
    found = False
    for key in ("charge_capacity_Ah", "discharge_capacity_Ah"):
        if key in summary:
            values = _as_1d_float(summary[key])
            total += float(np.nansum(values[: source_index + 1]))
            found = True
    return total if found else float("nan")


def _trace_frame(checkpoint: int, step: dict[str, Any]) -> pd.DataFrame:
    mask = _discharge_mask(step)
    if not np.any(mask):
        raise ValueError(f"Capacity test step {checkpoint} has no discharge samples")

    time_s = _as_1d_float(step["relative_time_min"])[mask] * 60.0
    capacity = _as_1d_float(step["capacity_Ah"])[mask]
    capacity = capacity - float(np.nanmin(capacity))
    df_clean = pd.DataFrame(
        {
            "raw_time_s": time_s,
            "current_a": _as_1d_float(step["current_A"])[mask],
            "voltage_v": _as_1d_float(step["voltage_V"])[mask],
            "capacity_ah": capacity,
        }
    )
    df_resampled = downsample_to_30s(df_clean, "raw_time_s")

    return pd.DataFrame(
        {
            "checkpoint": checkpoint,
            "trace_role": "low_rate_discharge",
            "time_s": df_resampled["time_s"],
            "current_a": df_resampled["current_a"],
            "voltage_v": df_resampled["voltage_v"],
            "capacity_ah": df_resampled["capacity_ah"],
        }
    )


def _cell_summary_and_traces(
    data: list[dict[str, Any]],
    summary: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    capacity_indices = [idx for idx, step in enumerate(data) if _is_capacity_test(step)]
    if not capacity_indices:
        raise ValueError("No XJTU capacity-test steps found")

    rows = []
    traces = []
    baseline_capacity = None
    for checkpoint, source_index in enumerate(capacity_indices):
        step = data[source_index]
        capacity_ah = _summary_capacity(summary, source_index, step)
        if baseline_capacity is None and np.isfinite(capacity_ah):
            baseline_capacity = max(float(capacity_ah), 1e-12)

        rows.append(
            {
                "checkpoint": checkpoint,
                "cycle": source_index + 1,
                "throughput_ah": _cumulative_throughput_ah(summary, source_index),
                "capacity_ah": capacity_ah,
                "soh_pct": 100.0 * capacity_ah / max(float(baseline_capacity or NOMINAL_CAPACITY_AH), 1e-12),
                "dcir_ohm": np.nan,
                "lli_pct": 0.0,
                "lam_ne_pct": 0.0,
                "lam_pe_pct": 0.0,
            }
        )
        traces.append(_trace_frame(checkpoint, step))

    return pd.DataFrame(rows), pd.concat(traces, ignore_index=True)


def process_battery(mat_path: Path, output_dir: Path) -> Path:
    mat = loadmat(mat_path, squeeze_me=True, struct_as_record=False, simplify_cells=True)
    if "data" not in mat:
        raise ValueError(f"{mat_path} does not contain a 'data' variable")

    data = mat["data"]
    if not isinstance(data, list):
        data = list(np.asarray(data).reshape(-1))
    summary = mat.get("summary")

    battery_number = _battery_number(mat_path)
    summary_df, traces_df = _cell_summary_and_traces(data, summary)

    cell_output_dir = _output_dir_for_battery(output_dir, battery_number)
    cell_output_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(cell_output_dir / "summary.csv", index=False)
    traces_df.to_csv(cell_output_dir / "traces.csv", index=False)
    return cell_output_dir


def process_batch6(raw_dir: Path = DEFAULT_RAW_DIR, output_dir: Path = DEFAULT_CLEAN_DIR) -> list[Path]:
    mat_paths = sorted(raw_dir.glob("Sim_satellite_battery-*.mat"), key=_battery_number)
    if not mat_paths:
        raise ValueError(f"No Batch-6 XJTU .mat files found in {raw_dir}")

    written = []
    for mat_path in mat_paths:
        print(f"Processing {_display_path(mat_path)}...")
        cell_dir = process_battery(mat_path, output_dir)
        summary_rows = sum(1 for _ in open(cell_dir / "summary.csv")) - 1
        trace_rows = sum(1 for _ in open(cell_dir / "traces.csv")) - 1
        print(f"  {_display_path(cell_dir)}: summary={summary_rows} traces={trace_rows}")
        written.append(cell_dir)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean XJTU Batch-6 simulated satellite battery data.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CLEAN_DIR)
    parser.add_argument("--battery", type=int, nargs="*", help="Optional battery numbers to process.")
    args = parser.parse_args()

    if args.battery:
        written = []
        for battery_number in args.battery:
            mat_path = args.raw_dir / f"Sim_satellite_battery-{battery_number}.mat"
            if not mat_path.exists():
                raise FileNotFoundError(mat_path)
            written.append(process_battery(mat_path, args.output_dir))
    else:
        written = process_batch6(args.raw_dir, args.output_dir)

    print(f"Wrote {len(written)} XJTU Batch-6 cleaned cell directories.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
