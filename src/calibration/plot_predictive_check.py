import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from degradation.rpt_features import compute_dqdv_curve
from degradation.simulator import CoupledDegradationSimulator, DegradationModelConfig, ProtocolConfig
from calibration.run_sequential_calibration import (
    build_checkpoint_throughput_targets,
    default_rpt_config_for_condition,
    estimated_total_throughput_per_cycle,
)


PARAMETER_MAP = {
    "sei_lithium_diffusivity": "Inner SEI lithium interstitial diffusivity [m2.s-1]",
    "inner_outer_sei_partial_molar_volume": [
        "Inner SEI partial molar volume [m3.mol-1]",
        "Outer SEI partial molar volume [m3.mol-1]",
    ],
    "sei_growth_activation_energy": "SEI growth activation energy [J.mol-1]",
    "dead_lithium_decay_constant": "Dead lithium decay constant [s-1]",
    "plating_rate_constant": "Lithium plating kinetic rate constant [m.s-1]",
    "negative_lam_rate": "Negative electrode LAM constant proportional term [s-1]",
    "positive_lam_rate": "Positive electrode LAM constant proportional term [s-1]",
    "negative_cracking_rate_factor": "Negative electrode cracking rate factor [m.(Pa.m0.5)-m_cr]",
    "negative_electrode_diffusivity_activation_energy": "Negative electrode diffusivity activation energy [J.mol-1]",
}


def select_config_records(trajectory: list[dict], max_checkpoint: int) -> list[dict]:
    """Select one calibrated config for each checkpoint from CP0 through max_checkpoint."""
    by_checkpoint = {int(record["checkpoint"]): record for record in trajectory}
    missing = [cp for cp in range(0, max_checkpoint + 1) if cp not in by_checkpoint]
    if missing:
        raise ValueError(f"Missing calibrated config for checkpoint(s): {missing}")
    return [by_checkpoint[cp] for cp in range(0, max_checkpoint + 1)]


def build_model_config(cell_folder: str) -> DegradationModelConfig:
    config_path = project_root / "configs" / "degradation_config.json"
    if config_path.exists():
        model_config = DegradationModelConfig.from_config_file(config_path)
    else:
        model_config = DegradationModelConfig(parameter_set="OKane2023")

    is_lg_m50 = "LG" in cell_folder or "Expt" in cell_folder or "M50" in cell_folder
    nominal_capacity = 5.0 if is_lg_m50 else 2.0
    model_config.parameter_updates["Nominal cell capacity [A.h]"] = nominal_capacity
    model_config.parameter_updates["Ambient temperature [K]"] = 25.0 + 273.15
    model_config.parameter_updates["Initial temperature [K]"] = 25.0 + 273.15
    model_config.early_stopping_soh_threshold = 30.0
    return model_config


def build_protocol(
    cell_folder: str,
    cycles_per_checkpoint: int,
    n_checkpoints: int,
    exp_summary: pd.DataFrame,
    nominal_capacity_ah: float,
) -> ProtocolConfig:
    protocol_kwargs = {
        "cycles_per_checkpoint": cycles_per_checkpoint,
        "n_checkpoints": n_checkpoints,
        "checkpoint_throughput_targets_ah": build_checkpoint_throughput_targets(
            exp_summary,
            cell_folder,
            nominal_capacity_ah,
        ),
        "estimated_throughput_per_ageing_cycle_ah": estimated_total_throughput_per_cycle(
            cell_folder,
            nominal_capacity_ah,
        ),
    }
    name_lower = cell_folder.lower()
    if "expt1" in name_lower:
        protocol_kwargs["pre_ageing_steps"] = []
        protocol_kwargs["ageing_cycle_steps"] = [
            "Charge at 1C for 0.3 hours or until 4.2V",
            "Discharge at 0.3C until 2.5V",
        ]
    elif "expt2" in name_lower:
        protocol_kwargs["pre_ageing_steps"] = [
            "Charge at 1C for 0.7 hours or until 4.2V",
        ]
        protocol_kwargs["ageing_cycle_steps"] = [
            "Charge at 1C for 0.15 hours or until 4.2V",
            "Discharge at 0.3C for 0.5 hours or until 2.5V",
        ]
    elif "expt3" in name_lower:
        protocol_kwargs["pre_ageing_steps"] = [
            "Charge at 1C for 0.85 hours or until 4.2V",
        ]
        protocol_kwargs["ageing_cycle_steps"] = [
            "Charge at 1C until 4.2V",
            "Hold at 4.2V until C/100",
            "Discharge at 0.3C for 0.5 hours or until 2.5V",
        ]
    elif "expt5" in name_lower:
        protocol_kwargs["pre_ageing_steps"] = []
        protocol_kwargs["rpt_config"] = default_rpt_config_for_condition(cell_folder)
        protocol_kwargs["ageing_cycle_steps"] = [
            "Charge at 1C until 4.2V",
            "Hold at 4.2V until C/100",
            "Rest for 30 minutes",
            "Discharge at 0.3C until 2.5V",
            "Rest for 30 minutes",
        ]
    return ProtocolConfig(**protocol_kwargs)


def parameter_overrides(record: dict) -> dict:
    params = record["parameters"]
    overrides = {}
    for short_name, model_names in PARAMETER_MAP.items():
        if short_name not in params:
            continue
        if isinstance(model_names, str):
            model_names = [model_names]
        for model_name in model_names:
            overrides[model_name] = params[short_name]
    return overrides


def add_checkpoint_zero_baseline(summary: pd.DataFrame, exp_summary: pd.DataFrame) -> pd.DataFrame:
    cp0 = exp_summary[exp_summary["checkpoint"] == 0].iloc[0].to_dict()
    baseline = {
        "checkpoint": 0,
        "cycle": int(cp0.get("cycle", 0)),
        "throughput_ah": float(cp0.get("throughput_ah", 0.0)),
        "capacity_01c_ah": np.nan,
        "dcir_ohm": float(cp0.get("dcir_ohm", 0.0)),
        "lli_pct": float(cp0.get("lli_pct", 0.0)),
        "lam_ne_pct": float(cp0.get("lam_ne_pct", 0.0)),
        "lam_pe_pct": float(cp0.get("lam_pe_pct", 0.0)),
        "soh_pct": float(cp0.get("soh_pct", 100.0)),
    }
    if summary.empty:
        return pd.DataFrame([baseline])
    summary = summary.copy()
    summary = summary[summary["checkpoint"] != 0]
    return pd.concat([pd.DataFrame([baseline]), summary], ignore_index=True)


def apply_experimental_cycle_numbers(summary: pd.DataFrame, exp_summary: pd.DataFrame) -> pd.DataFrame:
    cycle_by_cp = {int(row["checkpoint"]): int(row["cycle"]) for _, row in exp_summary.iterrows()}
    summary = summary.copy()
    summary["cycle"] = summary["checkpoint"].map(cycle_by_cp).fillna(summary["cycle"]).astype(int)
    if "throughput_ah" in exp_summary.columns:
        throughput_by_cp = {
            int(row["checkpoint"]): float(row["throughput_ah"])
            for _, row in exp_summary.iterrows()
            if pd.notna(row["throughput_ah"])
        }
        summary["throughput_ah"] = summary["checkpoint"].map(throughput_by_cp).fillna(summary.get("throughput_ah"))
    return summary


def final_checkpoint_reached(
    sim_summary: pd.DataFrame,
    final_checkpoint: int,
    target_throughput_ah: float | None,
    tolerance_fraction: float = 0.02,
) -> tuple[bool, str]:
    if sim_summary.empty:
        return False, "no checkpoint summary rows were produced"
    max_checkpoint = int(sim_summary["checkpoint"].max())
    if max_checkpoint < final_checkpoint:
        return False, f"only reached CP{max_checkpoint}, expected CP{final_checkpoint}"
    final_rows = sim_summary[sim_summary["checkpoint"] == final_checkpoint]
    if final_rows.empty:
        return False, f"missing final CP{final_checkpoint} summary row"
    if target_throughput_ah is not None and "throughput_ah" in final_rows.columns:
        actual = float(final_rows.iloc[0]["throughput_ah"])
        minimum = float(target_throughput_ah) * (1.0 - tolerance_fraction)
        if actual < minimum:
            return False, (
                f"final throughput {actual:.3f} Ah is below target "
                f"{float(target_throughput_ah):.3f} Ah"
            )
    return True, "complete"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-checkpoints", type=int, default=3, help="Final checkpoint id to simulate for validation")
    parser.add_argument("--cell-folder", type=str, default="25T_1C_Expt2_C_cell_C", help="Cell folder under data/LG_M50T/cleaned")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")

    cell_dir = project_root / "data" / "LG_M50T" / "cleaned" / args.cell_folder
    summary_csv = cell_dir / "summary.csv"
    traces_csv = cell_dir / "traces.csv"
    trajectory_path = project_root / "results" / "parameter_aging_trajectory.json"
    results_dir = project_root / "results"

    print("=== Running SBI Multi-Config Predictive Check ===", flush=True)
    print(f"Final checkpoint to simulate: CP{args.max_checkpoints}", flush=True)
    print(f"Cell Folder: {args.cell_folder}", flush=True)

    if not trajectory_path.exists():
        print(f"Error: {trajectory_path} not found. Please run sequential calibration first.", flush=True)
        sys.exit(1)

    exp_summary = pd.read_csv(summary_csv)
    exp_traces = pd.read_csv(traces_csv)
    final_rows = exp_summary[exp_summary["checkpoint"] == args.max_checkpoints]
    if final_rows.empty:
        print(f"Error: checkpoint {args.max_checkpoints} is not present in {summary_csv}.", flush=True)
        sys.exit(1)
    final_cycle = int(final_rows.iloc[0]["cycle"])

    with open(trajectory_path, "r") as f:
        trajectory = json.load(f)

    try:
        config_records = select_config_records(trajectory, args.max_checkpoints)
    except ValueError as exc:
        print(f"Error: {exc}. Rerun sequential calibration with --force-fresh to include CP0.", flush=True)
        sys.exit(1)

    cp1_row = exp_summary[exp_summary["checkpoint"] == 1]
    dyn_cycles = int(cp1_row.iloc[0]["cycle"]) if not cp1_row.empty else final_cycle
    model_config = build_model_config(args.cell_folder)
    nominal_capacity = float(model_config.parameter_updates.get("Nominal cell capacity [A.h]", 5.0))
    protocol = build_protocol(args.cell_folder, dyn_cycles, args.max_checkpoints, exp_summary, nominal_capacity)

    sim_results = []
    final_target_throughput = protocol.checkpoint_throughput_targets_ah.get(args.max_checkpoints)
    for record in config_records:
        fit_cp = int(record["checkpoint"])
        print(f"Running CP{fit_cp}-fit config to CP{args.max_checkpoints}...", flush=True)
        try:
            simulator = CoupledDegradationSimulator(model_config, protocol)
            sim_summary, sim_traces, _ = simulator.run(parameter_overrides=parameter_overrides(record))
            reached, reason = final_checkpoint_reached(
                sim_summary,
                final_checkpoint=args.max_checkpoints,
                target_throughput_ah=final_target_throughput,
            )
            if not reached:
                print(f"[Warning] CP{fit_cp}-fit simulation excluded from check plot: {reason}.", flush=True)
                continue
            sim_summary = add_checkpoint_zero_baseline(sim_summary, exp_summary)
            sim_summary = apply_experimental_cycle_numbers(sim_summary, exp_summary)
            sim_results.append({
                "fit_cp": fit_cp,
                "summary": sim_summary,
                "traces": sim_traces,
            })
        except Exception as exc:
            print(f"[Warning] CP{fit_cp}-fit simulation failed: {exc}", flush=True)

    if not sim_results:
        print("[Error] No calibrated predictive simulations reached the final checkpoint throughput target.", flush=True)
        sys.exit(1)

    exp_summary_filtered = exp_summary[
        (exp_summary["checkpoint"] >= 0) & (exp_summary["checkpoint"] <= args.max_checkpoints)
    ].copy()
    x_col = "throughput_ah" if "throughput_ah" in exp_summary_filtered.columns else "cycle"
    x_label = "Throughput Capacity (Ah)" if x_col == "throughput_ah" else "Cycle Number"
    exp_cp = exp_traces[exp_traces["checkpoint"] == args.max_checkpoints]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    colors = plt.cm.viridis(np.linspace(0.10, 0.85, len(sim_results)))

    ax_soh = axes[0, 0]
    ax_soh.plot(exp_summary_filtered[x_col], exp_summary_filtered["soh_pct"], "ko", label="Experimental Checkpoints", markersize=6)
    for color, result in zip(colors, sim_results):
        summary = result["summary"]
        label = f"SBI fit CP{result['fit_cp']}"
        ax_soh.plot(summary[x_col], summary["soh_pct"], "-", color=color, label=label, linewidth=2)
    ax_soh.set_title("Long-Loop SOH Capacity Fade Validation")
    ax_soh.set_xlabel(x_label)
    ax_soh.set_ylabel("State of Health (SOH %)")
    ax_soh.grid(True, linestyle="--", alpha=0.6)
    ax_soh.legend()

    ax_discharge = axes[0, 1]
    ax_discharge.plot(exp_cp["capacity_ah"], exp_cp["voltage_v"], "k-", label="Experimental Data", linewidth=2)
    for color, result in zip(colors, sim_results):
        traces = result["traces"]
        cp_trace = traces[
            (traces["checkpoint"] == args.max_checkpoints) &
            (traces["trace_role"] == "low_rate_discharge")
        ] if not traces.empty else pd.DataFrame()
        if not cp_trace.empty:
            ax_discharge.plot(cp_trace["capacity_ah"], cp_trace["voltage_v"], "-", color=color, label=f"SBI fit CP{result['fit_cp']}", linewidth=2)
    ax_discharge.set_title(f"Discharge Profile (Cycle {final_cycle})")
    ax_discharge.set_xlabel("Discharge Capacity (Ah)")
    ax_discharge.set_ylabel("Voltage (V)")
    ax_discharge.grid(True, linestyle="--", alpha=0.6)
    ax_discharge.legend()

    ax_dqdv = axes[0, 2]
    try:
        exp_cp_mock = exp_cp.copy()
        if "trace_role" not in exp_cp_mock.columns:
            exp_cp_mock["trace_role"] = "low_rate_discharge"
        if "time_s" not in exp_cp_mock.columns:
            exp_cp_mock["time_s"] = np.arange(len(exp_cp_mock))
        if "current_a" not in exp_cp_mock.columns:
            exp_cp_mock["current_a"] = -0.5
        exp_curve = compute_dqdv_curve(exp_cp_mock, window_size=5)
        ax_dqdv.plot(exp_curve.voltage_grid_v, exp_curve.dq_dv, "k-", label="Experimental Data", linewidth=2)
    except Exception as exc:
        print(f"Failed to plot experimental dQ/dV: {exc}", flush=True)

    for color, result in zip(colors, sim_results):
        traces = result["traces"]
        cp_trace = traces[
            (traces["checkpoint"] == args.max_checkpoints) &
            (traces["trace_role"] == "low_rate_discharge")
        ] if not traces.empty else pd.DataFrame()
        if cp_trace.empty:
            continue
        try:
            curve = compute_dqdv_curve(cp_trace, window_size=5)
            ax_dqdv.plot(curve.voltage_grid_v, curve.dq_dv, "-", color=color, label=f"SBI fit CP{result['fit_cp']}", linewidth=2)
        except Exception as exc:
            print(f"Failed to plot CP{result['fit_cp']} dQ/dV: {exc}", flush=True)
    ax_dqdv.set_title(f"dQ/dV Curve (Cycle {final_cycle})")
    ax_dqdv.set_xlabel("Voltage (V)")
    ax_dqdv.set_ylabel("dQ/dV (Ah/V)")
    ax_dqdv.grid(True, linestyle="--", alpha=0.6)
    ax_dqdv.legend()

    panel_specs = [
        (axes[1, 0], "lli_pct", "Loss of Lithium Inventory (LLI)", "LLI (%)"),
        (axes[1, 1], "lam_pe_pct", "Loss of Active Material in PE (LAM PE)", "LAM PE (%)"),
        (axes[1, 2], "lam_ne_pct", "Loss of Active Material in NE (LAM NE)", "LAM NE (%)"),
    ]
    for ax, column, title, ylabel in panel_specs:
        ax.plot(exp_summary_filtered[x_col], exp_summary_filtered[column], "ko", label="Experimental Data", markersize=6)
        for color, result in zip(colors, sim_results):
            summary = result["summary"]
            ax.plot(summary[x_col], summary[column], "-", color=color, label=f"SBI fit CP{result['fit_cp']}", linewidth=2)
        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend()

    plt.tight_layout()
    predictive_plot_path = results_dir / "sbi_predictive_check.png"
    plt.savefig(predictive_plot_path, dpi=300, bbox_inches="tight")
    print(f"Saved Predictive Check to: {predictive_plot_path}", flush=True)
    plt.close("all")

    print("=== Verification complete! ===", flush=True)


if __name__ == "__main__":
    main()
