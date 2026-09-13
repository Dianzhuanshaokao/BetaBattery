import argparse
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat

import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from degradation.ocv_fitting import fit_degradation_modes_from_ocv_traces

DATA_DIR = Path(os.getenv("BETABATTERY_DATA_DIR", PROJECT_ROOT / "data")) / "Oxford_Kokam"
DEFAULT_MAT_PATH = (
    DATA_DIR / "raw" / "Oxford_Battery_Degradation_Dataset_1.mat"
    if (DATA_DIR / "raw" / "Oxford_Battery_Degradation_Dataset_1.mat").exists()
    else DATA_DIR / "Oxford_Battery_Degradation_Dataset_1.mat"
)
DEFAULT_CLEANED_DIR = DATA_DIR / "cleaned"

NOMINAL_CAPACITY_AH = 0.740
TEST_TEMPERATURE_C = 40
PSEUDO_OCV_CURRENT_A = -0.040


def downsample_to_30s(df_step: pd.DataFrame, time_col: str) -> pd.DataFrame:
    df_step = df_step.sort_values(time_col).copy()
    times = df_step[time_col].to_numpy(dtype=float)
    if len(times) == 0:
        return df_step.assign(time_s=pd.Series(dtype=float))

    start_time = times[0]
    elapsed_times = times - start_time
    max_elapsed = elapsed_times[-1]
    target_times = np.arange(0, max_elapsed + 1e-3, 30.0)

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


def _get_field(obj: Any, field: str) -> Any:
    if isinstance(obj, dict):
        return obj[field]
    return getattr(obj, field)


def _has_field(obj: Any, field: str) -> bool:
    if isinstance(obj, dict):
        return field in obj
    return hasattr(obj, field)


def _field_names(obj: Any) -> list[str]:
    if isinstance(obj, dict):
        return [str(key) for key in obj.keys() if not str(key).startswith("__")]
    if hasattr(obj, "_fieldnames"):
        return [str(name) for name in obj._fieldnames]
    return []


def _as_1d_float(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=float).reshape(-1)


def _time_axis_seconds(values: Any) -> np.ndarray:
    times = _as_1d_float(values)
    if len(times) == 0:
        return times
    if np.nanmin(times) > 100_000:
        return (times - times[0]) * 86400.0
    return times


def _cycle_number(cycle_name: str) -> int:
    match = re.fullmatch(r"cyc(\d+)", cycle_name, re.IGNORECASE)
    if not match:
        raise ValueError(f"Unexpected Oxford cycle key: {cycle_name}")
    return int(match.group(1))


def _cell_number(cell_name: str) -> int:
    match = re.fullmatch(r"Cell(\d+)", cell_name, re.IGNORECASE)
    if not match:
        raise ValueError(f"Unexpected Oxford cell key: {cell_name}")
    return int(match.group(1))


def _capacity_ah(step: Any) -> float:
    q_mah = _as_1d_float(_get_field(step, "q"))
    if len(q_mah) == 0:
        return float("nan")
    return float((np.nanmax(q_mah) - np.nanmin(q_mah)) / 1000.0)


def _trace_frame(cycle_index: int, ocvdc_step: Any) -> pd.DataFrame:
    raw_time = _time_axis_seconds(_get_field(ocvdc_step, "t"))
    voltage = _as_1d_float(_get_field(ocvdc_step, "v"))
    capacity = _as_1d_float(_get_field(ocvdc_step, "q")) / 1000.0
    capacity = capacity - np.nanmin(capacity)

    if not (len(raw_time) == len(voltage) == len(capacity)):
        raise ValueError("OCVdc t, v, and q arrays have different lengths")

    df_clean = pd.DataFrame(
        {
            "raw_time": raw_time,
            "voltage_v": voltage,
            "current_a": PSEUDO_OCV_CURRENT_A,
            "capacity_ah": capacity,
        }
    )
    df_resampled = downsample_to_30s(df_clean, "raw_time")

    return pd.DataFrame(
        {
            "checkpoint": cycle_index,
            "trace_role": "low_rate_discharge",
            "time_s": df_resampled["time_s"],
            "current_a": df_resampled["current_a"],
            "voltage_v": df_resampled["voltage_v"],
            "capacity_ah": df_resampled["capacity_ah"],
        }
    )


def _cell_summary_and_traces(cell_data: Any, estimate_degradation: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    cycle_names = sorted(
        [name for name in _field_names(cell_data) if re.fullmatch(r"cyc\d+", name, re.IGNORECASE)],
        key=_cycle_number,
    )
    if not cycle_names:
        raise ValueError("No Oxford characterisation cycles found")

    capacities = []
    rows = []
    traces = []

    for checkpoint, cycle_name in enumerate(cycle_names):
        cycle_data = _get_field(cell_data, cycle_name)
        cycle_num = _cycle_number(cycle_name)

        capacity_step_name = "C1dc" if _has_field(cycle_data, "C1dc") else "OCVdc"
        capacity_ah = _capacity_ah(_get_field(cycle_data, capacity_step_name))
        capacities.append(capacity_ah)

        rows.append(
            {
                "checkpoint": checkpoint,
                "cycle": cycle_num,
                "throughput_ah": cycle_num * 2.0 * NOMINAL_CAPACITY_AH,
                "capacity_1c_ah": capacity_ah,
                "lli_pct": 0.0,
                "lam_ne_pct": 0.0,
                "lam_pe_pct": 0.0,
            }
        )

        if _has_field(cycle_data, "OCVdc"):
            traces.append(_trace_frame(checkpoint, _get_field(cycle_data, "OCVdc")))

    summary = pd.DataFrame(rows)
    base_capacity = float(summary["capacity_1c_ah"].dropna().iloc[0])
    summary["soh_pct"] = 100.0 * summary["capacity_1c_ah"] / max(base_capacity, 1e-12)
    if not traces:
        raise ValueError("No OCVdc traces found")

    traces_df = pd.concat(traces, ignore_index=True)
    if estimate_degradation:
        modes = fit_degradation_modes_from_ocv_traces(
            traces_df,
            nominal_capacity_ah=float(summary["capacity_1c_ah"].dropna().iloc[0]),
        )
        summary = summary.drop(columns=["lli_pct", "lam_ne_pct", "lam_pe_pct"]).merge(
            modes,
            on="checkpoint",
            how="left",
        )
        for col in ["lli_pct", "lam_ne_pct", "lam_pe_pct"]:
            summary[col] = summary[col].fillna(0.0)

    summary = summary[
        [
            "checkpoint",
            "cycle",
            "throughput_ah",
            "soh_pct",
            "lli_pct",
            "lam_ne_pct",
            "lam_pe_pct",
            *([col for col in ["ocv_fit_rmse_v", "ocv_fit_voltage_offset_v"] if col in summary.columns]),
        ]
    ]

    return summary, traces_df


def process_dataset(
    mat_path: Path,
    output_dir: Path,
    cells: list[str] | None = None,
    estimate_degradation: bool = True,
) -> list[Path]:
    mat = loadmat(mat_path, squeeze_me=True, struct_as_record=False, simplify_cells=True)
    cell_names = sorted(
        [name for name in _field_names(mat) if re.fullmatch(r"Cell\d+", name, re.IGNORECASE)],
        key=_cell_number,
    )
    if cells is not None:
        requested = set(cells)
        cell_names = [name for name in cell_names if name in requested]

    if not cell_names:
        raise ValueError(f"No requested Oxford cells found in {mat_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    written_dirs = []
    for cell_name in cell_names:
        cell_no = _cell_number(cell_name)
        print(f"Processing {cell_name}...")
        summary, traces = _cell_summary_and_traces(
            _get_field(mat, cell_name),
            estimate_degradation=estimate_degradation,
        )

        cell_output_dir = output_dir / f"{TEST_TEMPERATURE_C}T_DriveCycle_Oxford_Kokam_cell_{cell_no}"
        cell_output_dir.mkdir(parents=True, exist_ok=True)
        summary.to_csv(cell_output_dir / "summary.csv", index=False)
        traces.to_csv(cell_output_dir / "traces.csv", index=False)
        written_dirs.append(cell_output_dir)
        print(f"  summary.csv: {len(summary)} rows")
        print(f"  traces.csv: {len(traces)} rows")

    return written_dirs


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean Oxford Kokam battery degradation data.")
    parser.add_argument("--mat-path", type=Path, default=DEFAULT_MAT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CLEANED_DIR)
    parser.add_argument("--cells", nargs="*", help="Optional MATLAB cell keys to process, e.g. Cell1 Cell2.")
    parser.add_argument(
        "--skip-ocv-degradation-fit",
        action="store_true",
        help="Keep LLI/LAM columns at zero instead of estimating them from OCVdc.",
    )
    args = parser.parse_args()

    process_dataset(
        args.mat_path,
        args.output_dir,
        cells=args.cells,
        estimate_degradation=not args.skip_ocv_degradation_fit,
    )
    print("\nOxford Kokam preprocessing complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
