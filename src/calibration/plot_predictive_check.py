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

from degradation.simulator import CoupledDegradationSimulator, DegradationModelConfig, ProtocolConfig
from degradation.rpt_features import compute_dqdv_curve

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=int, default=1, help="Checkpoint to plot comparison for")
    parser.add_argument("--cell-folder", type=str, default="25T_1C_Expt2_C_cell_C", help="Cell folder under data/LG_M50T/cleaned")
    args = parser.parse_args()
    
    # Use Agg backend for matplotlib headless support
    import matplotlib
    matplotlib.use("Agg")
    
    cell_dir = project_root / "data" / "LG_M50T" / "cleaned" / args.cell_folder
    summary_csv = cell_dir / "summary.csv"
    traces_csv = cell_dir / "traces.csv"
    trajectory_path = project_root / "results" / "parameter_aging_trajectory.json"
    results_dir = project_root / "results"
    
    print("=== Running Posterior Predictive Check Comparison ===", flush=True)
    print(f"Checkpoint: {args.checkpoint}", flush=True)
    print(f"Cell Folder: {args.cell_folder}", flush=True)
    
    if not trajectory_path.exists():
        print(f"Error: {trajectory_path} not found. Please run the sequential calibration first.", flush=True)
        sys.exit(1)
        
    with open(trajectory_path, "r") as f:
        trajectory = json.load(f)
        
    # Find the record for the requested checkpoint
    record = next((r for r in trajectory if int(r["checkpoint"]) == args.checkpoint), None)
    if record is None:
        print(f"Error: Checkpoint {args.checkpoint} not found in parameter aging trajectory.", flush=True)
        sys.exit(1)
        
    calibrated_params = record["parameters"]
    cycle_to_plot = record["cycle"]
    print("Calibrated parameters loaded:")
    print(json.dumps(calibrated_params, indent=4))
    
    # Determine nominal capacity
    is_lg_m50 = "LG" in args.cell_folder or "Expt" in args.cell_folder or "M50" in args.cell_folder
    nominal_capacity = 5.0 if is_lg_m50 else 2.0
    
    # Setup simulator configs
    model_config = DegradationModelConfig(parameter_set="OKane2023")
    model_config.parameter_updates["Nominal cell capacity [A.h]"] = nominal_capacity
    model_config.parameter_updates["Ambient temperature [K]"] = 25.0 + 273.15
    model_config.parameter_updates["Initial temperature [K]"] = 25.0 + 273.15
    
    # Setup protocol
    protocol_kwargs = {
        "cycles_per_checkpoint": 517,
        "n_checkpoints": args.checkpoint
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
        
    protocol = ProtocolConfig(**protocol_kwargs)
    
    # 3. Run Nominal (Uncalibrated) Simulation
    print("Running nominal (uncalibrated) simulation...", flush=True)
    nom_simulator = CoupledDegradationSimulator(model_config, protocol)
    nom_summary, nom_traces, _ = nom_simulator.run()
    
    # 4. Run Calibrated (Posterior Mean) Simulation
    print("Running calibrated simulation...", flush=True)
    overrides = {
        "Inner SEI lithium interstitial diffusivity [m2.s-1]": calibrated_params["sei_lithium_diffusivity"],
        "Lithium plating kinetic rate constant [m.s-1]": calibrated_params["plating_rate_constant"],
        "Negative electrode LAM constant proportional term [s-1]": calibrated_params["negative_lam_rate"],
        "Negative electrode critical stress [Pa]": calibrated_params["negative_critical_stress"],
        "Positive electrode LAM constant proportional term [s-1]": calibrated_params["positive_lam_rate"]
    }
    cal_simulator = CoupledDegradationSimulator(model_config, protocol)
    cal_summary, cal_traces, _ = cal_simulator.run(parameter_overrides=overrides)
    
    # 5. Load Experimental Target
    exp_traces = pd.read_csv(traces_csv)
    
    # 6. Plot comparisons at the requested checkpoint
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 6.1 Discharge Curves comparison
    ax_discharge = axes[0]
    # Experimental
    exp_cp = exp_traces[exp_traces["checkpoint"] == args.checkpoint]
    ax_discharge.plot(exp_cp["capacity_ah"], exp_cp["voltage_v"], 'k-', label="Experimental Data", linewidth=2)
    # Nominal
    nom_cp = nom_traces[(nom_traces["checkpoint"] == args.checkpoint) & (nom_traces["trace_role"] == "low_rate_discharge")]
    ax_discharge.plot(nom_cp["capacity_ah"], nom_cp["voltage_v"], 'r--', label="Nominal (Uncalibrated)", linewidth=1.5)
    # Calibrated
    cal_cp = cal_traces[(cal_traces["checkpoint"] == args.checkpoint) & (cal_traces["trace_role"] == "low_rate_discharge")]
    ax_discharge.plot(cal_cp["capacity_ah"], cal_cp["voltage_v"], 'g-', label="SBI Calibrated", linewidth=2)
    
    ax_discharge.set_title(f"Discharge Capacity-Voltage Curve (Cycle {cycle_to_plot})")
    ax_discharge.set_xlabel("Discharge Capacity (Ah)")
    ax_discharge.set_ylabel("Voltage (V)")
    ax_discharge.grid(True, linestyle="--", alpha=0.6)
    ax_discharge.legend()
    
    # 6.2 dQ/dV Curves comparison
    ax_dqdv = axes[1]
    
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
    try:
        nom_curve = compute_dqdv_curve(nom_cp, window_size=5)
        ax_dqdv.plot(nom_curve.voltage_grid_v, nom_curve.dq_dv, 'r--', label="Nominal (Uncalibrated)", linewidth=1.5)
    except Exception as e:
        print(f"Failed to plot nominal dQ/dV: {e}")
        
    # Calibrated dQ/dV
    try:
        cal_curve = compute_dqdv_curve(cal_cp, window_size=5)
        ax_dqdv.plot(cal_curve.voltage_grid_v, cal_curve.dq_dv, 'g-', label="SBI Calibrated", linewidth=2)
    except Exception as e:
        print(f"Failed to plot calibrated dQ/dV: {e}")
        
    ax_dqdv.set_title(f"dQ/dV Curve (Cycle {cycle_to_plot})")
    ax_dqdv.set_xlabel("Voltage (V)")
    ax_dqdv.set_ylabel("dQ/dV (Ah/V)")
    ax_dqdv.grid(True, linestyle="--", alpha=0.6)
    ax_dqdv.legend()
    
    predictive_plot_path = results_dir / "sbi_predictive_check.png"
    plt.savefig(predictive_plot_path, dpi=300, bbox_inches="tight")
    print(f"Saved Predictive Check to: {predictive_plot_path}", flush=True)
    plt.close("all")
    
    print("=== Verification complete! ===", flush=True)

if __name__ == "__main__":
    main()
