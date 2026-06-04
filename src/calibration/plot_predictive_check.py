import sys
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from degradation.simulator import CoupledDegradationSimulator, DegradationModelConfig, ProtocolConfig, get_cycle_tuple
from degradation.rpt_features import compute_dqdv_curve, compute_soh_pct

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-checkpoints", type=int, default=4, help="Number of checkpoints to simulate for long-term validation")
    parser.add_argument("--cell-folder", type=str, default="25T_1C_Expt2_C_cell_C", help="Cell folder under data/LG_M50T/cleaned")
    parser.add_argument("--skip-nominal", action="store_true", help="Skip running the nominal (uncalibrated) simulation")
    args = parser.parse_args()
    
    # Use Agg backend for matplotlib headless support
    import matplotlib
    matplotlib.use("Agg")
    
    cell_dir = project_root / "data" / "LG_M50T" / "cleaned" / args.cell_folder
    summary_csv = cell_dir / "summary.csv"
    traces_csv = cell_dir / "traces.csv"
    trajectory_path = project_root / "results" / "parameter_aging_trajectory.json"
    results_dir = project_root / "results"
    
    print("=== Running Posterior Segmented Predictive Check Comparison ===", flush=True)
    print(f"Max Checkpoints to simulate: {args.max_checkpoints}", flush=True)
    print(f"Cell Folder: {args.cell_folder}", flush=True)
    
    if not trajectory_path.exists():
        print(f"Error: {trajectory_path} not found. Please run the sequential calibration first.", flush=True)
        sys.exit(1)
        
    with open(trajectory_path, "r") as f:
        trajectory = json.load(f)
        
    max_available = max(int(r["checkpoint"]) for r in trajectory)
    if args.max_checkpoints > max_available:
        print(f"Warning: requested max_checkpoints {args.max_checkpoints} is greater than available {max_available}. Capping to {max_available}.", flush=True)
        args.max_checkpoints = max_available
        
    # Determine nominal capacity
    is_lg_m50 = "LG" in args.cell_folder or "Expt" in args.cell_folder or "M50" in args.cell_folder
    nominal_capacity = 5.0 if is_lg_m50 else 2.0
    
    # Setup simulator configs
    config_path = project_root / "configs" / "degradation_config.json"
    if config_path.exists():
        model_config = DegradationModelConfig.from_config_file(config_path)
    else:
        model_config = DegradationModelConfig(parameter_set="OKane2023")
    model_config.parameter_updates["Nominal cell capacity [A.h]"] = nominal_capacity
    model_config.parameter_updates["Ambient temperature [K]"] = 25.0 + 273.15
    model_config.parameter_updates["Initial temperature [K]"] = 25.0 + 273.15
    model_config.early_stopping_soh_threshold = 30.0
    
    # Determine dynamic cycles per checkpoint from summary data
    sum_df = pd.read_csv(summary_csv)
    cp1_row = sum_df[sum_df["checkpoint"] == 1]
    dyn_cycles = 517
    if not cp1_row.empty:
        dyn_cycles = int(cp1_row.iloc[0]["cycle"])

    # Setup protocol
    protocol_kwargs = {
        "cycles_per_checkpoint": dyn_cycles,
        "n_checkpoints": args.max_checkpoints
    }
    name_lower = args.cell_folder.lower()
    if "expt1" in name_lower:
        protocol_kwargs["pre_ageing_steps"] = []
        protocol_kwargs["ageing_cycle_steps"] = [
            "Charge at 1C for 0.3 hours or until 4.2V",
            "Discharge at 0.3C until 2.5V"
        ]
    elif "expt2" in name_lower:
        protocol_kwargs["pre_ageing_steps"] = [
            "Charge at 1C for 0.7 hours or until 4.2V"
        ]
        protocol_kwargs["ageing_cycle_steps"] = [
            "Charge at 1C for 0.15 hours or until 4.2V",
            "Discharge at 0.3C for 0.5 hours or until 2.5V"
        ]
    elif "expt3" in name_lower:
        protocol_kwargs["pre_ageing_steps"] = [
            "Charge at 1C for 0.85 hours or until 4.2V"
        ]
        protocol_kwargs["ageing_cycle_steps"] = [
            "Charge at 1C until 4.2V",
            "Hold at 4.2V until C/100",
            "Discharge at 0.3C for 0.5 hours or until 2.5V"
        ]
    elif "expt5" in name_lower:
        protocol_kwargs["pre_ageing_steps"] = []
        protocol_kwargs["ageing_cycle_steps"] = [
            "Charge at 1C until 4.2V",
            "Hold at 4.2V until C/100",
            "Discharge at 1C until 2.5V"
        ]
        
    protocol = ProtocolConfig(**protocol_kwargs)
    
    # 1. Run Nominal (Uncalibrated) Simulation
    nom_summary = pd.DataFrame()
    nom_traces = pd.DataFrame()
    if not args.skip_nominal:
        print("Running nominal (uncalibrated) simulation...", flush=True)
        try:
            nom_simulator = CoupledDegradationSimulator(model_config, protocol)
            nom_summary, nom_traces, _ = nom_simulator.run()
        except Exception as e:
            print(f"Warning: Nominal simulation failed: {e}. Plotting without nominal curves.", flush=True)
    else:
        print("Skipping nominal simulation as requested.", flush=True)
    
    # 2. Run Calibrated (Segmented Parameter Drift) Simulation
    print("Running calibrated segmented simulation...", flush=True)
    cal_summary_rows = []
    cal_traces_list = []
    starting_solution = None
    cal_simulator = CoupledDegradationSimulator(model_config, protocol=None)
    
    # Import pybamm
    import pybamm
    
    for cp in range(1, args.max_checkpoints + 1):
        print(f"Running calibrated simulation for segment {cp}/{args.max_checkpoints}...", flush=True)
        # Find the record for this checkpoint
        record = next((r for r in trajectory if int(r["checkpoint"]) == cp), None)
        if record is None:
            print(f"Error: Checkpoint {cp} not found in parameter trajectory JSON. Cannot run full segments.", flush=True)
            sys.exit(1)
            
        calibrated_params = record["parameters"]
        overrides = {
            "Inner SEI lithium interstitial diffusivity [m2.s-1]": calibrated_params["sei_lithium_diffusivity"],
            "Lithium plating kinetic rate constant [m.s-1]": calibrated_params["plating_rate_constant"],
            "Negative electrode LAM constant proportional term [s-1]": calibrated_params["negative_lam_rate"],
            "Negative electrode critical stress [Pa]": calibrated_params["negative_critical_stress"],
            "Positive electrode LAM constant proportional term [s-1]": calibrated_params["positive_lam_rate"],
            "Positive electrode critical stress [Pa]": calibrated_params["positive_critical_stress"]
        }
        
        # Segment protocol for exactly 1 checkpoint
        segment_protocol = ProtocolConfig(
            cycles_per_checkpoint=dyn_cycles,
            n_checkpoints=1,
            pre_ageing_steps=protocol.pre_ageing_steps if cp == 1 else [],
            ageing_cycle_steps=protocol.ageing_cycle_steps
        )
        
        cycle_definition = get_cycle_tuple(segment_protocol)
        experiment = pybamm.Experiment([cycle_definition], period=segment_protocol.period)
        parameter_values = cal_simulator.build_parameter_values(parameter_overrides=overrides)
        
        simulation = pybamm.Simulation(
            cal_simulator.model,
            parameter_values=parameter_values,
            experiment=experiment,
            solver=cal_simulator.solver,
            var_pts=cal_simulator.model_config.var_pts,
        )
        
        solve_kwargs = {"starting_solution": starting_solution}
        if starting_solution is None:
            solve_kwargs["initial_soc"] = cal_simulator.model_config.initial_soc
        solve_kwargs["calc_esoh"] = False
        
        try:
            solution = simulation.solve(**solve_kwargs)
            cycle_solution = solution.cycles[-1]
            
            # Check if it completed the expected number of steps
            expected_steps = len(cycle_definition)
            if len(cycle_solution.steps) < expected_steps:
                print(f"[Warning] Calibrated simulation terminated early at checkpoint {cp} ({len(cycle_solution.steps)}/{expected_steps} steps).", flush=True)
                break
                
            summary_row, trace_df, _ = cal_simulator.extract_cycle_artifacts(
                cycle_solution=cycle_solution,
                checkpoint=cp
            )
            
            # Map checkpoints and cycle offset correctly
            summary_row["cycle"] = cp * dyn_cycles
            trace_df["checkpoint"] = cp
            
            cal_summary_rows.append(summary_row)
            cal_traces_list.append(trace_df)
            starting_solution = solution
        except Exception as e:
            print(f"[Warning] Calibrated simulation failed at checkpoint {cp}: {e}. Stopping calibrated simulation here.", flush=True)
            break
        
    if cal_summary_rows:
        cal_summary = compute_soh_pct(pd.DataFrame(cal_summary_rows))
        cal_traces = pd.concat(cal_traces_list, ignore_index=True)
    else:
        print("[Error] Calibrated simulation failed at the very first checkpoint. Exiting.", flush=True)
        sys.exit(1)
    
    # 3. Load Experimental Target
    exp_summary = pd.read_csv(summary_csv)
    exp_traces = pd.read_csv(traces_csv)
    
    # Filter experimental summary to match maximum simulated checkpoints
    exp_summary_filtered = exp_summary[
        (exp_summary["checkpoint"] >= 1) & (exp_summary["checkpoint"] <= args.max_checkpoints)
    ].copy()
    
    # Normalize SOH relative to Checkpoint 1 (Cycle 517)
    exp_cp1_soh = exp_summary.loc[exp_summary["checkpoint"] == 1, "soh_pct"].values[0]
    exp_summary_filtered["soh_normalized"] = 100.0 * exp_summary_filtered["soh_pct"] / exp_cp1_soh
    
    if not nom_summary.empty:
        nom_cp1_cap = nom_summary.loc[nom_summary["checkpoint"] == 1, "capacity_01c_ah"].values[0]
        nom_summary["soh_normalized"] = 100.0 * nom_summary["capacity_01c_ah"] / nom_cp1_cap
    
    cal_cp1_cap = cal_summary.loc[cal_summary["checkpoint"] == 1, "capacity_01c_ah"].values[0]
    cal_summary["soh_normalized"] = 100.0 * cal_summary["capacity_01c_ah"] / cal_cp1_cap
    
    # 4. Plot 6-Panel Comparison Dashboard
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # 4.1 Long-Loop SOH decay comparison
    ax_soh = axes[0, 0]
    ax_soh.plot(exp_summary_filtered["cycle"], exp_summary_filtered["soh_normalized"], 'ko', label="Experimental Checkpoints", markersize=6)
    if not nom_summary.empty:
        ax_soh.plot(nom_summary["cycle"], nom_summary["soh_normalized"], 'r--', label="Nominal (Uncalibrated)", linewidth=1.5)
    ax_soh.plot(cal_summary["cycle"], cal_summary["soh_normalized"], 'g-', label="SBI Calibrated (Segmented)", linewidth=2)
    ax_soh.set_title("Long-Loop SOH Capacity Fade Validation")
    ax_soh.set_xlabel("Cycle Number")
    ax_soh.set_ylabel("State of Health (SOH % relative to CP1)")
    ax_soh.grid(True, linestyle="--", alpha=0.6)
    ax_soh.legend()
    
    # 4.2 Discharge Curves comparison at the final checkpoint
    ax_discharge = axes[0, 1]
    # Experimental
    exp_cp = exp_traces[exp_traces["checkpoint"] == args.max_checkpoints]
    ax_discharge.plot(exp_cp["capacity_ah"], exp_cp["voltage_v"], 'k-', label="Experimental Data", linewidth=2)
    # Nominal
    nom_max_cp = nom_summary["checkpoint"].max() if not nom_summary.empty else args.max_checkpoints
    if not nom_traces.empty:
        nom_cp = nom_traces[(nom_traces["checkpoint"] == nom_max_cp) & (nom_traces["trace_role"] == "low_rate_discharge")]
        ax_discharge.plot(nom_cp["capacity_ah"], nom_cp["voltage_v"], 'r--', label=f"Nominal (CP {nom_max_cp})", linewidth=1.5)
    # Calibrated Segmented
    cal_max_cp = cal_summary["checkpoint"].max() if not cal_summary.empty else args.max_checkpoints
    cal_cp = cal_traces[(cal_traces["checkpoint"] == cal_max_cp) & (cal_traces["trace_role"] == "low_rate_discharge")]
    ax_discharge.plot(cal_cp["capacity_ah"], cal_cp["voltage_v"], 'g-', label=f"SBI Calibrated (CP {cal_max_cp})", linewidth=2)
    
    final_cycle = cal_max_cp * dyn_cycles
    ax_discharge.set_title(f"Discharge Profile (Cycle {final_cycle})")
    ax_discharge.set_xlabel("Discharge Capacity (Ah)")
    ax_discharge.set_ylabel("Voltage (V)")
    ax_discharge.grid(True, linestyle="--", alpha=0.6)
    ax_discharge.legend()
    
    # 4.3 dQ/dV Curves comparison at the final checkpoint
    ax_dqdv = axes[0, 2]
    
    # Experimental dQ/dV
    try:
        exp_cp_mock = exp_cp.copy()
        if "trace_role" not in exp_cp_mock.columns:
            exp_cp_mock["trace_role"] = "low_rate_discharge"
        if "time_s" not in exp_cp_mock.columns:
            exp_cp_mock["time_s"] = np.arange(len(exp_cp_mock))
        if "current_a" not in exp_cp_mock.columns:
            exp_cp_mock["current_a"] = -0.5
        exp_curve = compute_dqdv_curve(exp_cp_mock, window_size=5)
        ax_dqdv.plot(exp_curve.voltage_grid_v, exp_curve.dq_dv, 'k-', label="Experimental Data", linewidth=2)
    except Exception as e:
        print(f"Failed to plot experimental dQ/dV: {e}")
        
    # Nominal dQ/dV
    if not nom_traces.empty:
        try:
            nom_curve = compute_dqdv_curve(nom_cp, window_size=5)
            ax_dqdv.plot(nom_curve.voltage_grid_v, nom_curve.dq_dv, 'r--', label="Nominal (Uncalibrated)", linewidth=1.5)
        except Exception as e:
            print(f"Failed to plot nominal dQ/dV: {e}")
        
    # Calibrated Segmented dQ/dV
    try:
        cal_curve = compute_dqdv_curve(cal_cp, window_size=5)
        ax_dqdv.plot(cal_curve.voltage_grid_v, cal_curve.dq_dv, 'g-', label="SBI Calibrated (Segmented)", linewidth=2)
    except Exception as e:
        print(f"Failed to plot calibrated dQ/dV: {e}")
        
    ax_dqdv.set_title(f"dQ/dV Curve (Cycle {final_cycle})")
    ax_dqdv.set_xlabel("Voltage (V)")
    ax_dqdv.set_ylabel("dQ/dV (Ah/V)")
    ax_dqdv.grid(True, linestyle="--", alpha=0.6)
    ax_dqdv.legend()

    # 4.4 LLI Comparison
    ax_lli = axes[1, 0]
    ax_lli.plot(exp_summary_filtered["cycle"], exp_summary_filtered["lli_pct"], 'ko', label="Experimental Data", markersize=6)
    if not nom_summary.empty:
        ax_lli.plot(nom_summary["cycle"], nom_summary["lli_pct"], 'r--', label="Nominal (Uncalibrated)", linewidth=1.5)
    ax_lli.plot(cal_summary["cycle"], cal_summary["lli_pct"], 'g-', label="SBI Calibrated (Segmented)", linewidth=2)
    ax_lli.set_title("Loss of Lithium Inventory (LLI)")
    ax_lli.set_xlabel("Cycle Number")
    ax_lli.set_ylabel("LLI (%)")
    ax_lli.grid(True, linestyle="--", alpha=0.6)
    ax_lli.legend()

    # 4.5 LAM PE Comparison
    ax_lam_pe = axes[1, 1]
    ax_lam_pe.plot(exp_summary_filtered["cycle"], exp_summary_filtered["lam_pe_pct"], 'ko', label="Experimental Data", markersize=6)
    if not nom_summary.empty:
        ax_lam_pe.plot(nom_summary["cycle"], nom_summary["lam_pe_pct"], 'r--', label="Nominal (Uncalibrated)", linewidth=1.5)
    ax_lam_pe.plot(cal_summary["cycle"], cal_summary["lam_pe_pct"], 'g-', label="SBI Calibrated (Segmented)", linewidth=2)
    ax_lam_pe.set_title("Loss of Active Material in PE (LAM PE)")
    ax_lam_pe.set_xlabel("Cycle Number")
    ax_lam_pe.set_ylabel("LAM PE (%)")
    ax_lam_pe.grid(True, linestyle="--", alpha=0.6)
    ax_lam_pe.legend()

    # 4.6 LAM NE Comparison
    ax_lam_ne = axes[1, 2]
    ax_lam_ne.plot(exp_summary_filtered["cycle"], exp_summary_filtered["lam_ne_pct"], 'ko', label="Experimental Data", markersize=6)
    if not nom_summary.empty:
        ax_lam_ne.plot(nom_summary["cycle"], nom_summary["lam_ne_pct"], 'r--', label="Nominal (Uncalibrated)", linewidth=1.5)
    ax_lam_ne.plot(cal_summary["cycle"], cal_summary["lam_ne_pct"], 'g-', label="SBI Calibrated (Segmented)", linewidth=2)
    ax_lam_ne.set_title("Loss of Active Material in NE (LAM NE)")
    ax_lam_ne.set_xlabel("Cycle Number")
    ax_lam_ne.set_ylabel("LAM NE (%)")
    ax_lam_ne.grid(True, linestyle="--", alpha=0.6)
    ax_lam_ne.legend()
    
    plt.tight_layout()
    predictive_plot_path = results_dir / "sbi_predictive_check.png"
    plt.savefig(predictive_plot_path, dpi=300, bbox_inches="tight")
    print(f"Saved Predictive Check to: {predictive_plot_path}", flush=True)
    plt.close("all")
    
    print("=== Verification complete! ===", flush=True)

if __name__ == "__main__":
    main()
