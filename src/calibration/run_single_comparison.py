import argparse
import json
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
if str(project_root / "src") not in sys.path:
    sys.path.insert(0, str(project_root / "src"))

def load_calibration_spec():
    spec_path = project_root / "configs" / "calibration_spec.json"
    with open(spec_path, "r") as f:
        return json.load(f)

def build_arg_parser(spec=None):
    spec = spec or load_calibration_spec()
    parser = argparse.ArgumentParser(description="Run single simulation with custom parameters.")
    for p in spec:
        name = p["name"]
        bounds = p["bounds"]
        transform = p.get("transform", "linear")
        parser.add_argument(
            f"--{name}",
            type=float,
            help=f"{p.get('literature_label', name)} (transform: {transform}, bounds: {bounds})",
        )
    parser.add_argument("--cell-folder", type=str, default="40T_DriveCycle_Oxford_Kokam_cell_1")
    parser.add_argument("--output-plot", type=str, default="results/simulation_comparison.png")
    parser.add_argument("--n-checkpoints", type=int, default=77)
    return parser


def decode_parameter_overrides(args, spec=None):
    spec = spec or load_calibration_spec()
    args_dict = vars(args)
    parameter_overrides = {}
    for p in spec:
        name = p["name"]
        val_raw = args_dict.get(name)
        if val_raw is None:
            continue
        transform = p.get("transform", "linear")
        if transform == "log10":
            val = 10 ** float(val_raw)
        else:
            val = float(val_raw)
        for target in p.get("targets", []):
            parameter_overrides[target] = val
    return parameter_overrides


def parse_cli_args(argv=None):
    spec = load_calibration_spec()
    parser = build_arg_parser(spec)
    args = parser.parse_args(argv)
    return decode_parameter_overrides(args, spec), args


def parse_and_decode_args(argv=None):
    overrides, _ = parse_cli_args(argv)
    return overrides

from degradation.simulator import CoupledDegradationSimulator, DegradationModelConfig, ProtocolConfig
import pandas as pd
from calibration.run_sequential_calibration import (
    build_checkpoint_throughput_targets,
    estimated_total_throughput_per_cycle,
    detect_nominal_capacity_ah
)

DEFAULT_CELL_FOLDER = "40T_DriveCycle_Oxford_Kokam_cell_1"
DATA_ROOTS = [
    project_root / "data" / "Oxford_Kokam" / "cleaned",
    project_root / "data" / "LG_M50T" / "cleaned",
]


def resolve_cell_dir(cell_folder: str) -> Path:
    candidate = Path(cell_folder)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    for root in DATA_ROOTS:
        cell_dir = root / cell_folder
        if cell_dir.exists():
            return cell_dir
    return DATA_ROOTS[0] / cell_folder


def build_protocol_for_cell(
    cell_folder,
    n_checkpoints=15,
    cycles_per_checkpoint=78,
    nominal_capacity=None,
    rpt_config=None,
    rpt_steps=None,
    rpt_extractors=None,
):
    nominal_capacity = nominal_capacity or detect_nominal_capacity_ah(cell_folder)
    cell_dir = resolve_cell_dir(cell_folder)
    summary_path = cell_dir / "summary.csv"

    throughput_targets = {}
    if summary_path.exists():
        sum_df = pd.read_csv(summary_path)
        throughput_targets = build_checkpoint_throughput_targets(sum_df, cell_folder, nominal_capacity)

    protocol_kwargs = {
        "cycles_per_checkpoint": cycles_per_checkpoint,
        "n_checkpoints": n_checkpoints,
        "include_bol_rpt": True,
        "checkpoint_throughput_targets_ah": throughput_targets,
        "estimated_throughput_per_ageing_cycle_ah": estimated_total_throughput_per_cycle(cell_folder, nominal_capacity),
    }
    default_rpt_config = "short" if ("oxford" in cell_folder.lower() or "kokam" in cell_folder.lower()) else None
    if default_rpt_config is not None:
        protocol_kwargs["rpt_config"] = default_rpt_config

    if "oxford" in cell_folder.lower() or "kokam" in cell_folder.lower():
        protocol_kwargs["ageing_cycle_steps"] = [
            "Charge at 2C for 3 hours or until 4.2 V",
            "Hold at 4.2 V until C/100",
            "Rest for 30 minutes",
            "Discharge at 1C for 3 hours or until 2.7 V",
            "Rest for 30 minutes",
        ]
    elif "expt5" in cell_folder.lower():
        protocol_kwargs["ageing_cycle_steps"] = [
            "Charge at 0.3C until 4.2V",
            "Hold at 4.2V until C/100",
            "Rest for 30 minutes",
            "Discharge at 1C until 2.5V",
            "Rest for 30 minutes",
        ]
    if rpt_config is not None:
        protocol_kwargs["rpt_config"] = rpt_config
    if rpt_steps is not None:
        protocol_kwargs["rpt_steps"] = rpt_steps
    if rpt_extractors is not None:
        protocol_kwargs["rpt_extractors"] = rpt_extractors

    return ProtocolConfig(**protocol_kwargs)


def run_simulation_with_overrides(overrides, cell_folder, n_checkpoints=15, cycles_per_checkpoint=78, rpt_config=None, rpt_steps=None, rpt_extractors=None):
    config_path = project_root / "configs" / "degradation_config.json"
    if config_path.exists():
        model_config = DegradationModelConfig.from_config_file(config_path)
    else:
        model_config = DegradationModelConfig(parameter_set="OKane2023")
        
    nominal_capacity = detect_nominal_capacity_ah(cell_folder)
    
    # Get temperature from folder name or default
    temp = 25.0
    try:
        if "T_" in cell_folder:
            temp = float(cell_folder.split("_")[0].replace("T", ""))
    except Exception:
        pass
        
    model_config.parameter_updates["Nominal cell capacity [A.h]"] = nominal_capacity
    model_config.parameter_updates["Ambient temperature [K]"] = temp + 273.15
    model_config.parameter_updates["Initial temperature [K]"] = temp + 273.15
    model_config.early_stopping_soh_threshold = 30.0

    protocol = build_protocol_for_cell(
        cell_folder=cell_folder,
        n_checkpoints=n_checkpoints,
        cycles_per_checkpoint=cycles_per_checkpoint,
        nominal_capacity=nominal_capacity,
        rpt_config=rpt_config,
        rpt_steps=rpt_steps,
        rpt_extractors=rpt_extractors,
    )
    
    # Force coarse grid in tests to be fast
    if cycles_per_checkpoint == 1:
        model_config.var_pts = {"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 10, "r_p": 10}
        
    simulator = CoupledDegradationSimulator(model_config, protocol)
    df_summary, df_traces, df_features = simulator.run(parameter_overrides=overrides)
    return df_summary, df_traces, df_features

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from degradation.rpt_features import compute_dqdv_curve
from calibration.plot_predictive_check import add_checkpoint_zero_baseline, apply_experimental_cycle_numbers

def compare_and_plot(sim_summary, sim_traces, cell_folder, output_plot):
    cell_dir = resolve_cell_dir(cell_folder)
    exp_summary_path = cell_dir / "summary.csv"
    exp_traces_path = cell_dir / "traces.csv"
    
    if not exp_summary_path.exists() or not exp_traces_path.exists():
        print(f"Experimental data not found at {cell_dir}. Plotting simulation only.", flush=True)
        exp_summary = pd.DataFrame()
        exp_traces = pd.DataFrame()
    else:
        exp_summary = pd.read_csv(exp_summary_path)
        exp_traces = pd.read_csv(exp_traces_path)
        
    # Align cycle/throughput numbers
    if not exp_summary.empty:
        sim_summary = add_checkpoint_zero_baseline(sim_summary, exp_summary)
        sim_summary = apply_experimental_cycle_numbers(sim_summary, exp_summary)
        x_col = "throughput_ah" if "throughput_ah" in exp_summary.columns else "cycle"
        x_label = "Throughput (Ah)" if x_col == "throughput_ah" else "Cycle Number"
    else:
        x_col = "cycle"
        x_label = "Cycle Number"
        
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # List of metrics for the first 5 plots
    metrics = [
        ("soh_pct", "State of Health (SOH)", "SOH (%)", axes[0, 0]),
        ("lli_pct", "Loss of Lithium Inventory (LLI)", "LLI (%)", axes[0, 1]),
        ("lam_ne_pct", "Loss of Active Material in NE", "LAM NE (%)", axes[1, 0]),
        ("lam_pe_pct", "Loss of Active Material in PE", "LAM PE (%)", axes[1, 1]),
    ]
    
    for key, title, ylabel, ax in metrics:
        if not exp_summary.empty and key in exp_summary.columns:
            ax.plot(exp_summary[x_col], exp_summary[key], "ko-", label="Experimental", markersize=6, lw=1.5)
        # Filter sim_summary to only rows that are present
        sim_summary_valid = (
            sim_summary[sim_summary[key].notna()]
            if sim_summary is not None and key in sim_summary.columns
            else pd.DataFrame()
        )
        if not sim_summary_valid.empty and key in sim_summary_valid.columns:
            ax.plot(sim_summary_valid[x_col], sim_summary_valid[key], "r^-", label="Simulation", markersize=6, lw=2)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel(x_label)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()

    axes[0, 2].axis("off")
        
    # Plot 6: dQ/dV comparison at the latest checkpoint
    ax_dqdv = axes[1, 2]
    try:
        # Determine the latest checkpoint that has simulation traces
        sim_cps = sim_traces["checkpoint"].unique() if not sim_traces.empty else []
        sim_cps = [cp for cp in sim_cps if cp >= 0]
        
        if sim_cps:
            latest_cp = max(sim_cps)
        else:
            latest_cp = 0
            
        # Plot simulation latest completed CP trace if available
        if latest_cp > 0:
            sim_trace_latest = sim_traces[
                (sim_traces["checkpoint"] == latest_cp) &
                (sim_traces["trace_role"] == "low_rate_discharge")
            ]
            if not sim_trace_latest.empty:
                sim_curve = compute_dqdv_curve(sim_trace_latest, window_size=5)
                ax_dqdv.plot(sim_curve.voltage_grid_v, sim_curve.dq_dv, "r-", label=f"Simulation (CP{latest_cp})", lw=2)
            else:
                ax_dqdv.text(0.5, 0.6, f"No simulation trace for CP{latest_cp}", ha="center", va="center", color="red", transform=ax_dqdv.transAxes)
        else:
            ax_dqdv.text(0.5, 0.6, "Simulation did not complete CP1", ha="center", va="center", color="red", transform=ax_dqdv.transAxes)
            
        # Plot experimental latest completed CP trace (or CP15 if none)
        exp_cp_to_plot = latest_cp if latest_cp > 0 else (int(exp_summary["checkpoint"].max()) if not exp_summary.empty else 0)
        
        if not exp_traces.empty and exp_cp_to_plot >= 0:
            exp_trace_latest = exp_traces[
                (exp_traces["checkpoint"] == exp_cp_to_plot) &
                (exp_traces["trace_role"] == "low_rate_discharge")
            ]
            if not exp_trace_latest.empty:
                exp_curve = compute_dqdv_curve(exp_trace_latest, window_size=5)
                ax_dqdv.plot(exp_curve.voltage_grid_v, exp_curve.dq_dv, "k-", label=f"Experimental (CP{exp_cp_to_plot})", lw=1.5)
                
        ax_dqdv.set_title(f"dQ/dV Curve Comparison (CP{exp_cp_to_plot})", fontsize=12, fontweight="bold")
        ax_dqdv.set_xlabel("Voltage (V)")
        ax_dqdv.set_ylabel("dQ/dV (Ah/V)")
        ax_dqdv.grid(True, linestyle="--", alpha=0.5)
        ax_dqdv.legend()
        
    except Exception as e:
        ax_dqdv.text(0.5, 0.5, f"dQ/dV error:\n{e}", ha="center", va="center", color="red")
        print(f"Warning: dQ/dV plotting failed: {e}")
        
    plt.tight_layout()
    Path(output_plot).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_plot, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison plot to {output_plot}", flush=True)

def main():
    overrides, args = parse_cli_args()
    
    print(f"Running simulation for {args.cell_folder} up to {args.n_checkpoints} checkpoints...", flush=True)
    df_summary, df_traces, df_features = run_simulation_with_overrides(
        overrides=overrides,
        cell_folder=args.cell_folder,
        n_checkpoints=args.n_checkpoints,
        cycles_per_checkpoint=78
    )
    
    print("Generating comparison plots...", flush=True)
    compare_and_plot(df_summary, df_traces, args.cell_folder, args.output_plot)
    print("Simulation & comparison completed successfully!", flush=True)

if __name__ == "__main__":
    main()
