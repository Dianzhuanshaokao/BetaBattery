"""Run and plot Oxford Kokam CP-window C/18.5 comparisons."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parents[2]
if str(project_root / "src") not in sys.path:
    sys.path.insert(0, str(project_root / "src"))

from calibration.run_single_comparison import (  # noqa: E402
    resolve_cell_dir,
    run_simulation_with_overrides,
)
from degradation.rpt_features import compute_dqdv_curve  # noqa: E402


DEFAULT_CELL_FOLDER = "40T_DriveCycle_Oxford_Kokam_cell_1"
DEFAULT_OUTPUT_DIR = project_root / "results" / "oxford_cp0_cp3_comparison"


def comparison_checkpoints(n_checkpoints: int) -> list[int]:
    return list(range(0, int(n_checkpoints) + 1))


def _filter_checkpoints(df: pd.DataFrame, checkpoints: Iterable[int]) -> pd.DataFrame:
    if df.empty or "checkpoint" not in df.columns:
        return df.copy()
    wanted = set(int(cp) for cp in checkpoints)
    return df[df["checkpoint"].astype(int).isin(wanted)].copy()


def _x_axis(summary: pd.DataFrame) -> tuple[str, str]:
    if "cycle" in summary.columns:
        return "cycle", "Cycle"
    return "checkpoint", "Checkpoint"


def _plot_summary_metrics(
    sim_summary: pd.DataFrame,
    exp_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    metrics = [
        ("soh_pct", "SOH", "SOH (%)"),
        ("lli_pct", "LLI", "LLI (%)"),
        ("lam_ne_pct", "LAM NE", "LAM NE (%)"),
        ("lam_pe_pct", "LAM PE", "LAM PE (%)"),
    ]
    x_col, x_label = _x_axis(exp_summary if not exp_summary.empty else sim_summary)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False)
    for ax, (col, title, ylabel) in zip(axes.ravel(), metrics):
        if not exp_summary.empty and col in exp_summary.columns and x_col in exp_summary.columns:
            ax.plot(exp_summary[x_col], exp_summary[col], "ko-", label="Experimental", lw=1.5, ms=4)
        if not sim_summary.empty and col in sim_summary.columns and x_col in sim_summary.columns:
            ax.plot(sim_summary[x_col], sim_summary[col], "r^-", label="Simulation", lw=1.8, ms=4)
        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    fig.suptitle("Oxford CP0-CP3 Summary Metrics")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _trace_for(df: pd.DataFrame, checkpoint: int, role: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    return df[
        (df["checkpoint"].astype(int) == int(checkpoint))
        & (df["trace_role"].astype(str) == role)
    ].sort_values("time_s")


def prepare_c185_discharge_trace(df: pd.DataFrame, checkpoint: int) -> pd.DataFrame:
    """Return C/18.5 discharge with discharged capacity increasing from zero."""
    trace = _trace_for(df, checkpoint, "low_rate_discharge")
    if trace.empty:
        return trace
    trace = trace.copy()
    capacity = trace["capacity_ah"].to_numpy(dtype=float)
    trace["capacity_ah"] = np.abs(capacity - capacity[0])
    return trace


def _plot_voltage_capacity(
    sim_traces: pd.DataFrame,
    exp_traces: pd.DataFrame,
    checkpoints: list[int],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, len(checkpoints), figsize=(4.2 * len(checkpoints), 4.0), sharey=True)
    if len(checkpoints) == 1:
        axes = np.asarray([axes])

    for col_idx, checkpoint in enumerate(checkpoints):
        ax = axes[col_idx]
        exp_trace = prepare_c185_discharge_trace(exp_traces, checkpoint)
        sim_trace = prepare_c185_discharge_trace(sim_traces, checkpoint)
        if not exp_trace.empty:
            ax.plot(exp_trace["capacity_ah"], exp_trace["voltage_v"], "k-", label="Experimental", lw=1.4)
        if not sim_trace.empty:
            ax.plot(sim_trace["capacity_ah"], sim_trace["voltage_v"], "r--", label="Simulation", lw=1.6)
        ax.set_title(f"CP{checkpoint} C/18.5 Discharge")
        ax.set_xlabel("Capacity (Ah)")
        if col_idx == 0:
            ax.set_ylabel("Voltage (V)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)

    fig.suptitle("Oxford C/18.5 Discharge Voltage-Capacity Comparison")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_dqdv(
    sim_traces: pd.DataFrame,
    exp_traces: pd.DataFrame,
    checkpoints: list[int],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, len(checkpoints), figsize=(4.2 * len(checkpoints), 4.0), sharey=True)
    if len(checkpoints) == 1:
        axes = np.asarray([axes])

    for ax, checkpoint in zip(axes, checkpoints):
        exp_trace = prepare_c185_discharge_trace(exp_traces, checkpoint)
        sim_trace = prepare_c185_discharge_trace(sim_traces, checkpoint)
        if not exp_trace.empty:
            try:
                exp_curve = compute_dqdv_curve(exp_trace, window_size=5)
                ax.plot(exp_curve.voltage_grid_v, exp_curve.dq_dv, "k-", label="Experimental", lw=1.4)
            except Exception as exc:
                ax.text(0.5, 0.25, f"Exp dQ/dV failed:\n{exc}", ha="center", transform=ax.transAxes, fontsize=8)
        if not sim_trace.empty:
            try:
                sim_curve = compute_dqdv_curve(sim_trace, window_size=5)
                ax.plot(sim_curve.voltage_grid_v, sim_curve.dq_dv, "r--", label="Simulation", lw=1.6)
            except Exception as exc:
                ax.text(0.5, 0.08, f"Sim dQ/dV failed:\n{exc}", ha="center", transform=ax.transAxes, fontsize=8)
        ax.set_title(f"CP{checkpoint} C/18.5 Discharge dQ/dV")
        ax.set_xlabel("Voltage (V)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("dQ/dV (Ah/V)")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _voltage_rmse_at_common_capacity(exp_trace: pd.DataFrame, sim_trace: pd.DataFrame) -> float:
    if exp_trace.empty or sim_trace.empty:
        return float("nan")
    exp_sorted = exp_trace.sort_values("capacity_ah")
    sim_sorted = sim_trace.sort_values("capacity_ah")
    exp_q = exp_sorted["capacity_ah"].to_numpy(dtype=float)
    sim_q = sim_sorted["capacity_ah"].to_numpy(dtype=float)
    exp_v = exp_sorted["voltage_v"].to_numpy(dtype=float)
    sim_v = sim_sorted["voltage_v"].to_numpy(dtype=float)
    q_min = max(float(np.nanmin(exp_q)), float(np.nanmin(sim_q)))
    q_max = min(float(np.nanmax(exp_q)), float(np.nanmax(sim_q)))
    if q_max <= q_min:
        return float("nan")
    q_grid = np.linspace(q_min, q_max, 256)
    exp_interp = np.interp(q_grid, exp_q, exp_v)
    sim_interp = np.interp(q_grid, sim_q, sim_v)
    return float(np.sqrt(np.mean((sim_interp - exp_interp) ** 2)))


def write_trace_metrics(
    sim_traces: pd.DataFrame,
    exp_traces: pd.DataFrame,
    checkpoints: list[int],
    output_path: Path,
) -> Path:
    rows = []
    for checkpoint in checkpoints:
        role = "low_rate_discharge"
        exp_trace = prepare_c185_discharge_trace(exp_traces, checkpoint)
        sim_trace = prepare_c185_discharge_trace(sim_traces, checkpoint)
        rows.append(
            {
                "checkpoint": checkpoint,
                "trace_role": role,
                "exp_points": len(exp_trace),
                "sim_points": len(sim_trace),
                "exp_capacity_span_ah": (
                    float(exp_trace["capacity_ah"].max() - exp_trace["capacity_ah"].min())
                    if not exp_trace.empty
                    else np.nan
                ),
                "sim_capacity_span_ah": (
                    float(sim_trace["capacity_ah"].max() - sim_trace["capacity_ah"].min())
                    if not sim_trace.empty
                    else np.nan
                ),
                "voltage_rmse_v": _voltage_rmse_at_common_capacity(exp_trace, sim_trace),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path


def plot_cp_window_comparison(
    sim_summary: pd.DataFrame,
    sim_traces: pd.DataFrame,
    exp_summary: pd.DataFrame,
    exp_traces: pd.DataFrame,
    output_dir: Path,
    checkpoints: list[int],
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    sim_summary = _filter_checkpoints(sim_summary, checkpoints)
    sim_traces = _filter_checkpoints(sim_traces, checkpoints)
    exp_summary = _filter_checkpoints(exp_summary, checkpoints)
    exp_traces = _filter_checkpoints(exp_traces, checkpoints)

    outputs = {
        "summary_metrics": output_dir / "summary_metrics_cp0_cp3.png",
        "c185_voltage_capacity": output_dir / "c185_voltage_capacity_cp0_cp3.png",
        "c185_dqdv": output_dir / "c185_dqdv_cp0_cp3.png",
        "c185_trace_metrics": output_dir / "c185_trace_metrics_cp0_cp3.csv",
    }
    _plot_summary_metrics(sim_summary, exp_summary, outputs["summary_metrics"])
    _plot_voltage_capacity(sim_traces, exp_traces, checkpoints, outputs["c185_voltage_capacity"])
    _plot_dqdv(sim_traces, exp_traces, checkpoints, outputs["c185_dqdv"])
    write_trace_metrics(sim_traces, exp_traces, checkpoints, outputs["c185_trace_metrics"])
    return outputs


def load_experimental_frames(cell_folder: str, checkpoints: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cell_dir = resolve_cell_dir(cell_folder)
    summary = pd.read_csv(cell_dir / "summary.csv")
    traces = pd.read_csv(cell_dir / "traces.csv")
    return _filter_checkpoints(summary, checkpoints), _filter_checkpoints(traces, checkpoints)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Oxford CP-window comparison plots.")
    parser.add_argument("--cell-folder", default=DEFAULT_CELL_FOLDER)
    parser.add_argument("--n-checkpoints", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    checkpoints = comparison_checkpoints(args.n_checkpoints)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running Oxford simulation for checkpoints {checkpoints}", flush=True)
    sim_summary, sim_traces, sim_features = run_simulation_with_overrides(
        overrides={},
        cell_folder=args.cell_folder,
        n_checkpoints=args.n_checkpoints,
        cycles_per_checkpoint=78,
    )
    sim_summary.to_csv(output_dir / "sim_summary_cp0_cp3.csv", index=False)
    sim_traces.to_csv(output_dir / "sim_traces_cp0_cp3.csv", index=False)
    sim_features.to_csv(output_dir / "sim_features_cp0_cp3.csv", index=False)

    exp_summary, exp_traces = load_experimental_frames(args.cell_folder, checkpoints)
    exp_summary.to_csv(output_dir / "exp_summary_cp0_cp3.csv", index=False)
    exp_traces.to_csv(output_dir / "exp_traces_cp0_cp3.csv", index=False)

    outputs = plot_cp_window_comparison(
        sim_summary=sim_summary,
        sim_traces=sim_traces,
        exp_summary=exp_summary,
        exp_traces=exp_traces,
        output_dir=output_dir,
        checkpoints=checkpoints,
    )
    for label, path in outputs.items():
        print(f"{label}: {path}", flush=True)


if __name__ == "__main__":
    main()
