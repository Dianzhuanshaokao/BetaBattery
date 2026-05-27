import sys
import json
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
    # Use Agg backend for matplotlib headless support
    import matplotlib
    matplotlib.use("Agg")
    
    summary_csv = project_root / "data" / "experimental_summary_sample.csv"
    traces_csv = project_root / "data" / "experimental_traces_sample.csv"
    calibrated_path = project_root / "results" / "calibrated_parameters.json"
    results_dir = project_root / "results"
    
    print("=== Running Posterior Predictive Check Comparison ===", flush=True)
    
    # 1. Load calibrated parameters
    if not calibrated_path.exists():
        print(f"Error: {calibrated_path} not found. Please run the calibration first.", flush=True)
        sys.exit(1)
        
    with open(calibrated_path, "r") as f:
        calibrated_params = json.load(f)
        
    print("Calibrated parameters loaded:")
    print(json.dumps(calibrated_params, indent=4))
    
    # 2. Setup simulator configs
    config_path = project_root / "configs" / "degradation_config.json"
    if config_path.exists():
        model_config = DegradationModelConfig.from_config_file(config_path)
    else:
        model_config = DegradationModelConfig(parameter_set="OKane2023")
    protocol = ProtocolConfig(cycles_per_checkpoint=10, n_checkpoints=5)
    
    # 3. Run Nominal (Uncalibrated) Simulation
    print("Running nominal (uncalibrated) simulation...", flush=True)
    nom_simulator = CoupledDegradationSimulator(model_config, protocol)
    nom_summary, nom_traces, _ = nom_simulator.run()
    
    # 4. Run Calibrated (Posterior Mean) Simulation
    print("Running calibrated simulation...", flush=True)
    overrides = {
        "Outer SEI solvent diffusivity [m2.s-1]": calibrated_params["sei_solvent_diffusivity"],
        "Lithium plating kinetic rate constant [m.s-1]": calibrated_params["plating_rate_constant"],
        "Negative electrode LAM constant proportional term [s-1]": calibrated_params["negative_lam_rate"],
        "Negative electrode critical stress [Pa]": calibrated_params["negative_critical_stress"]
    }
    cal_simulator = CoupledDegradationSimulator(model_config, protocol)
    cal_summary, cal_traces, _ = cal_simulator.run(parameter_overrides=overrides)
    
    # 5. Load Experimental Target
    exp_traces = pd.read_csv(traces_csv)
    
    # 6. Plot comparisons at the final checkpoint (Checkpoint 5 / Cycle 50)
    cp_to_plot = 5
    cycle_to_plot = 50
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 6.1 Discharge Curves comparison
    ax_discharge = axes[0]
    # Experimental
    exp_cp = exp_traces[exp_traces["checkpoint"] == cp_to_plot]
    ax_discharge.plot(exp_cp["capacity_ah"], exp_cp["voltage_v"], 'k-', label="Experimental Data", linewidth=2)
    # Nominal
    nom_cp = nom_traces[(nom_traces["checkpoint"] == cp_to_plot) & (nom_traces["trace_role"] == "low_rate_discharge")]
    ax_discharge.plot(nom_cp["capacity_ah"], nom_cp["voltage_v"], 'r--', label="Nominal (Uncalibrated)", linewidth=1.5)
    # Calibrated
    cal_cp = cal_traces[(cal_traces["checkpoint"] == cp_to_plot) & (cal_traces["trace_role"] == "low_rate_discharge")]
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
