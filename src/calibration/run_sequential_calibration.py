import sys
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from degradation.simulator import DegradationModelConfig, ProtocolConfig
from calibration.sbi_engine import SBICalibrator, extract_features_from_experimental_data, run_sbi_single_simulation_worker


def discover_experiment_conditions(data_dir: Path) -> list[dict]:
    """
    Scans the data directory for subfolders named like {temp}T_{rate}C (e.g. 25T_1C).
    Falls back to the root files if no subdirectories are found.
    """
    conditions = []
    
    # Check for subdirectories
    subdirs = [d for d in data_dir.iterdir() if d.is_dir() and "T_" in d.name]
    
    if subdirs:
        for d in subdirs:
            name = d.name
            try:
                # Parse temperature and rate from name (e.g., 25T_1C -> temp=25.0, rate=1.0)
                temp_part, rate_part = name.split("_")
                temp = float(temp_part.replace("T", ""))
                rate = float(rate_part.replace("C", ""))
            except ValueError:
                # If naming cannot be parsed, default to nominal values
                temp = 25.0
                rate = 1.0
                
            summary_path = d / "summary.csv"
            traces_path = d / "traces.csv"
            
            if summary_path.exists() and traces_path.exists():
                conditions.append({
                    "name": name,
                    "temp_c": temp,
                    "rate_c": rate,
                    "summary": summary_path,
                    "traces": traces_path
                })
    
    # Fallback to root files if no folders found
    if not conditions:
        root_summary = data_dir / "experimental_summary_sample.csv"
        root_traces = data_dir / "experimental_traces_sample.csv"
        if root_summary.exists() and root_traces.exists():
            conditions.append({
                "name": "25T_1C_baseline",
                "temp_c": 25.0,
                "rate_c": 1.0,
                "summary": root_summary,
                "traces": root_traces
            })
            
    return conditions


def run_multi_condition_simulation(
    theta_np: np.ndarray,
    calibration_spec: list,
    conditions: list[dict],
    checkpoints: list[int]
) -> np.ndarray:
    """Runs simulation for each condition and concatenates their feature vectors."""
    global_features = []
    for cond in conditions:
        config_path = project_root / "configs" / "degradation_config.json"
        if config_path.exists():
            model_config = DegradationModelConfig.from_config_file(config_path)
            model_config.ambient_temperature_c = cond["temp_c"]
        else:
            model_config = DegradationModelConfig(
                parameter_set="OKane2023",
                ambient_temperature_c=cond["temp_c"]
            )
        protocol = ProtocolConfig(
            cycles_per_checkpoint=10,
            n_checkpoints=max(checkpoints)
        )
        
        # Run worker simulation for this specific condition
        features = run_sbi_single_simulation_worker(
            theta_np=theta_np,
            calibration_spec=calibration_spec,
            model_config=model_config,
            protocol=protocol,
            checkpoints=checkpoints
        )
        global_features.extend(features)
        
    return np.array(global_features, dtype=float)


class MultiConditionSBICalibrator(SBICalibrator):
    """Calibrator that handles multiple experimental conditions simultaneously."""
    def __init__(self, spec_path, conditions):
        super().__init__(spec_path)
        self.conditions = conditions

    def calibrate_multi(self, x_obs, checkpoints, n_simulations=10, n_jobs=-1):
        import torch
        from joblib import Parallel, delayed
        from sbi.inference import SNPE_C
        
        x_obs_tensor = torch.as_tensor(x_obs, dtype=torch.float32)
        theta_samples = self.prior.sample((n_simulations,))
        
        print(f"Running {n_simulations} parallel simulations across {len(self.conditions)} conditions...", flush=True)
        results = Parallel(n_jobs=n_jobs, verbose=5)(
            delayed(run_multi_condition_simulation)(
                theta_np=theta.numpy(),
                calibration_spec=self.spec,
                conditions=self.conditions,
                checkpoints=checkpoints,
            )
            for theta in theta_samples
        )
        
        x_sims = np.array(results)
        theta_tensor = torch.as_tensor(theta_samples, dtype=torch.float32)
        x_tensor = torch.as_tensor(x_sims, dtype=torch.float32)
        x_tensor = x_tensor + torch.randn_like(x_tensor) * 1e-4
        
        inference = SNPE_C(prior=self.prior, density_estimator="maf")
        density_estimator = inference.append_simulations(theta_tensor, x_tensor).train(show_train_summary=False)
        posterior = inference.build_posterior(density_estimator)
        
        samples = posterior.sample((1000,), x=x_obs_tensor, show_progress_bars=False)
        best_theta = samples.mean(dim=0).numpy()
        
        calibrated = {}
        for idx, s in enumerate(self.spec):
            raw = float(best_theta[idx])
            transform = s.get("transform", "linear")
            if transform == "log10":
                val = 10 ** raw
            else:
                val = raw
            calibrated[s["name"]] = val
            
        return calibrated


def main():
    parser = argparse.ArgumentParser(description="Run Sequential SBI Calibration over successive RPT checkpoints.")
    parser.add_argument(
        "--simulations", 
        type=int, 
        default=30,
        help="Number of simulations to run per SBI checkpoint iteration"
    )
    parser.add_argument(
        "--jobs", 
        type=int, 
        default=10,
        help="Number of parallel jobs"
    )
    args = parser.parse_args()

    spec_path = project_root / "configs" / "calibration_spec.json"
    data_dir = project_root / "data"
    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    print("=== Sequential RPT Calibration Pipeline ===", flush=True)
    
    # 1. Discover conditions
    conditions = discover_experiment_conditions(data_dir)
    print(f"Discovered {len(conditions)} condition(s):", flush=True)
    for c in conditions:
        print(f"  - {c['name']} (Temp: {c['temp_c']}°C, Rate: {c['rate_c']}C)", flush=True)

    # 2. Determine available checkpoints from summary
    # We read the first condition to determine checkpoints
    first_summary = pd.read_csv(conditions[0]["summary"])
    available_checkpoints = sorted(first_summary["checkpoint"].unique())
    print(f"Available RPT checkpoints for sequential calibration: {available_checkpoints}", flush=True)

    # 3. Sequential calibration loop
    trajectory = []
    
    calibrator = MultiConditionSBICalibrator(spec_path=str(spec_path), conditions=conditions)
    
    for k in range(1, len(available_checkpoints) + 1):
        active_checkpoints = available_checkpoints[:k]
        current_max_checkpoint = active_checkpoints[-1]
        current_cycle = int(first_summary[first_summary["checkpoint"] == current_max_checkpoint].iloc[0]["cycle"])
        
        print(f"\n--- Iteration {k}/{len(available_checkpoints)}: Calibrating up to Checkpoint {current_max_checkpoint} (Cycle {current_cycle}) ---", flush=True)
        
        # 3.1 Extract feature vector from experimental data for active checkpoints
        x_obs_global = []
        for cond in conditions:
            x_obs_cond = extract_features_from_experimental_data(
                summary_csv_path=str(cond["summary"]),
                traces_csv_path=str(cond["traces"]),
                checkpoints=active_checkpoints,
                window_size=5
            )
            x_obs_global.extend(x_obs_cond)
            
        x_obs_global = np.array(x_obs_global)
        
        # 3.2 Run calibration
        calibrated_params = calibrator.calibrate_multi(
            x_obs=x_obs_global,
            checkpoints=active_checkpoints,
            n_simulations=args.simulations,
            n_jobs=args.jobs
        )
        
        # Record iteration information
        record = {
            "checkpoint": current_max_checkpoint,
            "cycle": current_cycle,
            "parameters": calibrated_params
        }
        trajectory.append(record)
        
        print(f"Calibration Complete for Checkpoint {current_max_checkpoint}:", flush=True)
        for name, value in calibrated_params.items():
            print(f"  {name}: {value:.4e}", flush=True)
            
    # 4. Save trajectory to JSON
    traj_path = results_dir / "parameter_aging_trajectory.json"
    with open(traj_path, "w") as f:
        json.dump(trajectory, f, indent=4)
    print(f"\nSaved aging parameter trajectory to: {traj_path}", flush=True)

    # 5. Plot Parameter Drift curves
    df_traj = []
    for r in trajectory:
        row = {"cycle": r["cycle"], "checkpoint": r["checkpoint"]}
        row.update(r["parameters"])
        df_traj.append(row)
    df_traj = pd.DataFrame(df_traj)
    
    param_names = list(trajectory[0]["parameters"].keys())
    fig, axes = plt.subplots(len(param_names), 1, figsize=(8, 2.5 * len(param_names)), sharex=True)
    if len(param_names) == 1:
        axes = [axes]
        
    for idx, name in enumerate(param_names):
        ax = axes[idx]
        ax.plot(df_traj["cycle"], df_traj[name], marker='o', color='#1f77b4', lw=2)
        ax.set_ylabel(name, fontsize=10, fontweight='bold')
        ax.grid(True, linestyle="--", alpha=0.5)
        
    axes[-1].set_xlabel("Cycles", fontsize=11, fontweight='bold')
    fig.suptitle("Physical Parameter Drift over Aging Cycles", fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    drift_plot_path = results_dir / "parameter_drift_curves.png"
    fig.savefig(drift_plot_path, dpi=150)
    print(f"Saved parameter drift visualization to: {drift_plot_path}", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
