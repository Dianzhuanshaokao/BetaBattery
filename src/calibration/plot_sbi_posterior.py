import sys
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from calibration.sbi_engine import SBICalibrator, extract_features_from_experimental_data
from degradation.simulator import CoupledDegradationSimulator, DegradationModelConfig, ProtocolConfig
from sbi.analysis import pairplot

def main():
    # Use Agg backend for matplotlib headless support
    import matplotlib
    matplotlib.use("Agg")
    
    spec_path = project_root / "configs" / "calibration_spec.json"
    summary_csv = project_root / "data" / "experimental_summary_sample.csv"
    traces_csv = project_root / "data" / "experimental_traces_sample.csv"
    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    print("=== Visualizing SBI Calibration & Posterior Process ===", flush=True)
    
    # 1. Initialize calibrator and models
    config_path = project_root / "configs" / "degradation_config.json"
    if config_path.exists():
        model_config = DegradationModelConfig.from_config_file(config_path)
    else:
        model_config = DegradationModelConfig(parameter_set="OKane2023")
    protocol = ProtocolConfig(cycles_per_checkpoint=10, n_checkpoints=5)
    calibrator = SBICalibrator(
        spec_path=str(spec_path),
        model_config=model_config,
        protocol=protocol
    )
    
    # 2. Load experimental data and extract feature vector
    checkpoints = list(range(1, protocol.n_checkpoints + 1))
    x_obs = extract_features_from_experimental_data(
        summary_csv_path=str(summary_csv),
        traces_csv_path=str(traces_csv),
        checkpoints=checkpoints,
        window_size=5
    )
    x_obs_tensor = torch.as_tensor(x_obs, dtype=torch.float32)
    
    # 3. Perform prior simulations to build posterior model
    # We use 50 simulations for a quick run
    n_simulations = 50
    print(f"Running prior simulations ({n_simulations})...", flush=True)
    theta_samples = calibrator.prior.sample((n_simulations,))
    
    from joblib import Parallel, delayed
    from calibration.sbi_engine import run_sbi_single_simulation_worker
    
    results = Parallel(n_jobs=10, verbose=10)(
        delayed(run_sbi_single_simulation_worker)(
            theta_np=theta.numpy(),
            calibration_spec=calibrator.spec,
            model_config=calibrator.model_config,
            protocol=calibrator.protocol,
            checkpoints=checkpoints,
        )
        for theta in theta_samples
    )
    x_sims = np.array(results)
    
    theta_tensor = torch.as_tensor(theta_samples, dtype=torch.float32)
    x_tensor = torch.as_tensor(x_sims, dtype=torch.float32)
    x_tensor = x_tensor + torch.randn_like(x_tensor) * 1e-4
    
    from sbi.inference import SNPE_C
    inference = SNPE_C(prior=calibrator.prior, density_estimator="maf")
    density_estimator = inference.append_simulations(theta_tensor, x_tensor).train(show_train_summary=False)
    posterior = inference.build_posterior(density_estimator)
    
    # Sample from posterior conditioned on x_obs
    print("Sampling from posterior...", flush=True)
    samples = posterior.sample((1000,), x=x_obs_tensor, show_progress_bars=False)
    
    # 4. Save Corner Plot of Posterior Distribution
    print("Generating Corner Plot...", flush=True)
    param_names = [s["name"] for s in calibrator.spec]
    limits = [s["bounds"] for s in calibrator.spec]
    
    # Load calibrated parameters if they exist
    calibrated_path = results_dir / "calibrated_parameters.json"
    if calibrated_path.exists():
        with open(calibrated_path, "r") as f:
            calibrated_dict = json.load(f)
        # Convert back to log10 space for display
        calibrated_points = []
        for s in calibrator.spec:
            val = calibrated_dict[s["name"]]
            if s.get("transform") == "log10":
                calibrated_points.append(np.log10(val))
            else:
                calibrated_points.append(val)
    else:
        calibrated_points = samples.mean(dim=0).numpy().tolist()
        
    fig, ax = pairplot(
        samples,
        limits=limits,
        labels=param_names,
        points=calibrated_points,
        points_colors="red",
        figsize=(8, 8)
    )
    corner_plot_path = results_dir / "sbi_posterior_corner.png"
    plt.savefig(corner_plot_path, dpi=300, bbox_inches="tight")
    print(f"Saved Posterior Corner Plot to: {corner_plot_path}", flush=True)
    plt.close("all")
    
    # 5. Posterior Predictive Check: Compare curves
    print("Running simulations to compare uncalibrated vs. calibrated...", flush=True)
    
    # Nominal (uncalibrated) simulation
    print("Running nominal simulation...", flush=True)
    nominal_sim = CoupledDegradationSimulator(model_config, protocol)
    nom_summary, nom_traces, _ = nominal_sim.run()
    
    # Calibrated simulation
    print("Running calibrated simulation...", flush=True)
    calibrated_config = {}
    for idx, s in enumerate(calibrator.spec):
        val = calibrated_points[idx]
        if s.get("transform") == "log10":
            val = 10**val
        calibrated_config[s["targets"][0]] = val
        
    calibrated_sim = CoupledDegradationSimulator(model_config, protocol)
    cal_summary, cal_traces, _ = calibrated_sim.run(parameter_overrides=calibrated_config)
    
    # Load experimental traces
    exp_traces = pd.read_csv(traces_csv)
    
    # We will plot the final checkpoint (Checkpoint 5 / Cycle 50) as representative
    cp_to_plot = 5
    cycle_to_plot = 50
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 5.1 Discharge Curves comparison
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
    
    # 5.2 dQ/dV Curves comparison
    ax_dqdv = axes[1]
    from degradation.rpt_features import compute_dqdv_curve
    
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
    print(f"Saved Posterior Predictive Check to: {predictive_plot_path}", flush=True)
    plt.close("all")
    
    print("=== Visualization complete! ===", flush=True)

if __name__ == "__main__":
    main()
