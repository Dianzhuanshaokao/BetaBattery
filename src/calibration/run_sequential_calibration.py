import sys
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure project root and src/ are in sys.path
project_root = Path(__file__).resolve().parents[2]
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


from degradation.simulator import DegradationModelConfig, ProtocolConfig
from calibration.sbi_engine import SBICalibrator, extract_features_from_experimental_data, run_sbi_single_simulation_worker


def load_and_filter_trajectory(traj_path: Path, all_checkpoints: list[int], force_fresh: bool = False) -> tuple[list[dict], list[int]]:
    """Loads existing trajectory data and filters the remaining checkpoints to run."""
    trajectory = []
    completed_checkpoints = set()
    
    if traj_path.exists() and not force_fresh:
        try:
            with open(traj_path, "r") as f:
                trajectory = json.load(f)
            for record in trajectory:
                completed_checkpoints.add(record["checkpoint"])
        except Exception as e:
            print(f"Warning: Failed to parse existing trajectory JSON: {e}. Starting fresh.", flush=True)
            trajectory = []
            completed_checkpoints = set()
            
    remaining_checkpoints = [cp for cp in all_checkpoints if cp not in completed_checkpoints]
    return trajectory, remaining_checkpoints


def build_active_checkpoints(all_checkpoints: list[int], current_checkpoint: int) -> list[int]:
    """Build the cumulative calibration window, anchored at checkpoint 0."""
    active = all_checkpoints[:all_checkpoints.index(current_checkpoint) + 1]
    return [0] + active if 0 not in active else active


def discover_calibration_checkpoints(summary_rows, max_checkpoint: int | None = None) -> list[int]:
    """Return cumulative calibration checkpoints, including checkpoint 0 as a real iteration."""
    if isinstance(summary_rows, pd.DataFrame):
        raw_checkpoints = summary_rows["checkpoint"].unique()
    else:
        raw_checkpoints = [row["checkpoint"] for row in summary_rows]

    checkpoints = sorted(int(cp) for cp in raw_checkpoints if int(cp) >= 0)
    if max_checkpoint is not None:
        checkpoints = [cp for cp in checkpoints if cp <= max_checkpoint]
    return checkpoints


TOTAL_THROUGHPUT_COLUMNS = [
    "throughput_ah",
    "cumulative_throughput_ah",
    "throughput_capacity_ah",
    "Throughput capacity [A.h]",
    "Throughput Capacity [A h]",
    "Cumulative Throughput [A h]",
]

CHARGE_THROUGHPUT_COLUMNS = [
    "charge_throughput_ah",
    "Charge Throughput [A h]",
    "Cumulative Charge Throughput [A h]",
]

DISCHARGE_THROUGHPUT_COLUMNS = [
    "discharge_throughput_ah",
    "Discharge Throughput [A h]",
    "Cumulative Discharge Throughput [A h]",
]


def estimated_total_throughput_per_cycle(condition_name: str, nominal_capacity_ah: float) -> float:
    """Estimate total absolute throughput per aging cycle for fallback alignment."""
    name_lower = condition_name.lower()
    if "oxford" in name_lower or "kokam" in name_lower:
        return 2.0 * nominal_capacity_ah
    if "expt1" in name_lower:
        return 0.6 * nominal_capacity_ah
    if "expt2" in name_lower:
        return 0.3 * nominal_capacity_ah
    if "expt3" in name_lower:
        return 0.3 * nominal_capacity_ah
    if "expt5" in name_lower:
        return 2.0 * nominal_capacity_ah
    return 2.0 * nominal_capacity_ah

def detect_nominal_capacity_ah(condition_name: str) -> float:
    if "Oxford" in condition_name or "Kokam" in condition_name:
        return 0.740
    if "LG" in condition_name or "Expt" in condition_name or "M50" in condition_name:
        return 5.0
    return 2.0


def build_checkpoint_throughput_targets(
    summary_df: pd.DataFrame,
    condition_name: str,
    nominal_capacity_ah: float,
) -> dict[int, float]:
    """Build checkpoint total-throughput targets from experimental data or protocol fallback."""
    for column in TOTAL_THROUGHPUT_COLUMNS:
        if column in summary_df.columns:
            return {
                int(row["checkpoint"]): float(row[column])
                for _, row in summary_df.iterrows()
                if pd.notna(row[column])
            }

    charge_column = next((column for column in CHARGE_THROUGHPUT_COLUMNS if column in summary_df.columns), None)
    discharge_column = next((column for column in DISCHARGE_THROUGHPUT_COLUMNS if column in summary_df.columns), None)
    if charge_column and discharge_column:
        return {
            int(row["checkpoint"]): float(row[charge_column]) + float(row[discharge_column])
            for _, row in summary_df.iterrows()
            if pd.notna(row[charge_column]) and pd.notna(row[discharge_column])
        }

    for column in CHARGE_THROUGHPUT_COLUMNS:
        if column in summary_df.columns:
            # LG summary files expose a "Charge Throughput" field whose values
            # are on the cumulative total-throughput scale for checkpoint alignment.
            return {
                int(row["checkpoint"]): float(row[column])
                for _, row in summary_df.iterrows()
                if pd.notna(row[column])
            }

    per_cycle = estimated_total_throughput_per_cycle(condition_name, nominal_capacity_ah)
    return {
        int(row["checkpoint"]): float(row["cycle"]) * per_cycle
        for _, row in summary_df.iterrows()
        if pd.notna(row["cycle"])
    }


def default_rpt_config_for_condition(condition_name: str) -> str | None:
    """Read the condition's default RPT config from degradation_config metadata."""
    if "oxford" in condition_name.lower() or "kokam" in condition_name.lower():
        return "short"
    if "expt5" not in condition_name.lower():
        return None
    config_path = project_root / "configs" / "degradation_config.json"
    if not config_path.exists():
        return None
    try:
        with open(config_path, "r") as f:
            config = json.load(f)
    except Exception:
        return None
    expt5_notes = config.get("experiment_protocol_notes", {}).get("Expt5_StandardCycle", {})
    rpt_schedule = expt5_notes.get("rpt_schedule", {})
    return rpt_schedule.get("default_rpt_config")


def discover_experiment_conditions(data_dir: Path) -> list[dict]:
    """
    Scans the data directory for subfolders named like {temp}T_{rate}C (e.g. 25T_1C).
    Falls back to the root files if no subdirectories are found.
    """
    conditions = []
    
    # Check for subdirectories recursively
    subdirs = []
    try:
        for d in data_dir.rglob("*"):
            if d.is_dir() and "T_" in d.name:
                subdirs.append(d)
    except Exception:
        pass
    
    if subdirs:
        for d in subdirs:
            name = d.name
            try:
                # Parse temperature and rate from name (e.g., 25T_1C_cellA -> temp=25.0, rate=1.0)
                parts = name.split("_")
                temp_part = parts[0]
                rate_part = parts[1]
                temp = float(temp_part.replace("T", ""))
                # Handle rate part (e.g. 1C or DST)
                rate_clean = rate_part.replace("C", "")
                try:
                    rate = float(rate_clean)
                except ValueError:
                    rate = 1.0
            except Exception:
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
    checkpoints: list[int],
    cycles_per_checkpoint: int = 10,
    penalize_missing_checkpoints: bool = True,
    solver_preference: str | None = None,
) -> np.ndarray:
    """Runs simulation for each condition and concatenates their feature vectors."""
    global_features = []
    for cond in conditions:
        config_path = project_root / "configs" / "degradation_config.json"
        if config_path.exists():
            model_config = DegradationModelConfig.from_config_file(config_path)
        else:
            model_config = DegradationModelConfig(parameter_set="OKane2023")
        nominal_capacity = detect_nominal_capacity_ah(cond["name"])
        
        # Override capacity and temperature parameter updates
        model_config.parameter_updates["Nominal cell capacity [A.h]"] = nominal_capacity
        model_config.parameter_updates["Ambient temperature [K]"] = cond["temp_c"] + 273.15
        model_config.parameter_updates["Initial temperature [K]"] = cond["temp_c"] + 273.15
        model_config.early_stopping_soh_threshold = 30.0
        if solver_preference:
            model_config.solver_preference = solver_preference
        
        # Determine dynamic cycles per checkpoint from summary data
        sum_df = pd.read_csv(cond["summary"])
        cp1_row = sum_df[sum_df["checkpoint"] == 1]
        if not cp1_row.empty:
            dyn_cycles = int(cp1_row.iloc[0]["cycle"])
        else:
            dyn_cycles = cycles_per_checkpoint

        protocol_kwargs = {
            "cycles_per_checkpoint": dyn_cycles,
            "n_checkpoints": max(checkpoints),
            "include_bol_rpt": 0 in checkpoints,
            "checkpoint_throughput_targets_ah": build_checkpoint_throughput_targets(
                sum_df,
                cond["name"],
                nominal_capacity,
            ),
            "estimated_throughput_per_ageing_cycle_ah": estimated_total_throughput_per_cycle(
                cond["name"],
                nominal_capacity,
            ),
        }
        rpt_config = default_rpt_config_for_condition(cond["name"])
        if rpt_config is not None:
            protocol_kwargs["rpt_config"] = rpt_config
        
        # Adjust protocol steps for specific experiments
        name_lower = cond["name"].lower()
        if "oxford" in name_lower or "kokam" in name_lower:
            protocol_kwargs["pre_ageing_steps"] = []
            protocol_kwargs["ageing_cycle_steps"] = [
                "Charge at 2C for 3 hours or until 4.2 V",
                "Hold at 4.2 V until C/100",
                "Rest for 30 minutes",
                "Discharge at 1C for 3 hours or until 2.7 V",
                "Rest for 30 minutes",
            ]
        elif "expt1" in name_lower:
            # Expt 1: 0-30% SOC
            protocol_kwargs["pre_ageing_steps"] = []
            protocol_kwargs["ageing_cycle_steps"] = [
                "Charge at 1C for 0.3 hours or until 4.2V",
                "Discharge at 0.3C until 2.5V"
            ]
        elif "expt2" in name_lower:
            # Expt 2: 70-85% SOC
            protocol_kwargs["pre_ageing_steps"] = [
                "Charge at 1C for 0.7 hours or until 4.2V"
            ]
            protocol_kwargs["ageing_cycle_steps"] = [
                "Charge at 1C for 0.15 hours or until 4.2V",
                "Discharge at 0.3C for 0.5 hours or until 2.5V"
            ]
        elif "expt3" in name_lower:
            # Expt 3: 85-100% SOC
            protocol_kwargs["pre_ageing_steps"] = [
                "Charge at 1C for 0.85 hours or until 4.2V"
            ]
            protocol_kwargs["ageing_cycle_steps"] = [
                "Charge at 1C until 4.2V",
                "Hold at 4.2V until C/100",
                "Discharge at 0.3C for 0.5 hours or until 2.5V"
            ]
        elif "expt5" in name_lower:
            # Expt 5: 0.3C charge, 1C discharge standard aging cycle.
            protocol_kwargs["pre_ageing_steps"] = []
            protocol_kwargs["ageing_cycle_steps"] = [
                "Charge at 0.3C until 4.2V",
                "Hold at 4.2V until C/100",
                "Rest for 30 minutes",
                "Discharge at 1C until 2.5V",
                "Rest for 30 minutes"
            ]
            
        protocol = ProtocolConfig(**protocol_kwargs)
        
        # Run worker simulation for this specific condition
        features = run_sbi_single_simulation_worker(
            theta_np=theta_np,
            calibration_spec=calibration_spec,
            model_config=model_config,
            protocol=protocol,
            checkpoints=checkpoints,
            timeout=None,
            penalize_missing_checkpoints=penalize_missing_checkpoints,
        )
        if features is None:
            return None
        global_features.extend(features)
        
    return np.array(global_features, dtype=float)


class MultiConditionSBICalibrator(SBICalibrator):
    """Calibrator that handles multiple experimental conditions simultaneously."""
    def __init__(self, spec_path, conditions):
        super().__init__(spec_path)
        self.conditions = conditions

    def calibrate_multi(self, x_obs, checkpoints, n_simulations=10, n_jobs=-1, cycles_per_checkpoint=10):
        import torch
        from joblib import Parallel, delayed
        from sbi.inference import SNPE_C
        from calibration.sbi_engine import (
            SBI_FEATURES_PER_CHECKPOINT,
            clip_features,
            compute_weighted_loss,
            estimate_map_theta,
            sample_and_clip,
        )
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        x_obs = clip_features(np.array(x_obs), checkpoints)
        x_obs_tensor = torch.as_tensor(x_obs, dtype=torch.float32).to(device)
        theta_samples = self.prior.sample((n_simulations,))
        
        print(f"Running {n_simulations} parallel simulations across {len(self.conditions)} conditions...", flush=True)
        results = Parallel(n_jobs=n_jobs, verbose=5)(
            delayed(run_multi_condition_simulation)(
                theta_np=theta.numpy(),
                calibration_spec=self.spec,
                conditions=self.conditions,
                checkpoints=checkpoints,
                cycles_per_checkpoint=cycles_per_checkpoint,
                penalize_missing_checkpoints=False,
            )
            for theta in theta_samples
        )
        
        # Filter out failed simulations
        valid_indices = [i for i, r in enumerate(results) if r is not None]
        if len(valid_indices) == 0:
            raise RuntimeError("All simulations failed before reaching requested checkpoints; cannot train SBI posterior.")
        else:
            x_sims = np.array([results[i] for i in valid_indices])
            
        x_sims = clip_features(x_sims, checkpoints)
        theta_samples_valid = theta_samples[valid_indices]
        
        # 4. Train SBI density estimator
        theta_tensor = torch.as_tensor(theta_samples_valid, dtype=torch.float32)
        x_tensor = torch.as_tensor(x_sims, dtype=torch.float32)
        x_tensor = x_tensor + torch.randn_like(x_tensor) * 1e-4
        
        inference = SNPE_C(prior=self.prior, density_estimator="maf", device=device)
        density_estimator = inference.append_simulations(theta_tensor, x_tensor).train(show_train_summary=False)
        posterior = inference.build_posterior(density_estimator)
        
        # 5. Find best parameters using weighted loss refinement
        best_theta_map = estimate_map_theta(posterior, x_obs_tensor)
        
        print("Refining parameter selection using the weighted loss function...", flush=True)
        try:
            candidate_samples = sample_and_clip(posterior, 500, x_obs_tensor)
            log_probs = posterior.log_prob(candidate_samples, x=x_obs_tensor, norm_posterior=False)
            
            k_candidates = 20
            top_k_indices = torch.topk(log_probs, k=k_candidates).indices
            candidate_thetas = candidate_samples[top_k_indices]
            
            print(f"Simulating top {k_candidates} posterior candidates in parallel to find the one minimizing weighted loss...", flush=True)
            candidate_results = Parallel(n_jobs=n_jobs, verbose=0)(
                delayed(run_multi_condition_simulation)(
                    theta_np=theta.detach().cpu().numpy(),
                    calibration_spec=self.spec,
                    conditions=self.conditions,
                    checkpoints=checkpoints,
                    cycles_per_checkpoint=cycles_per_checkpoint,
                    penalize_missing_checkpoints=False,
                )
                for theta in candidate_thetas
            )
            
            best_idx = None
            min_loss = float("inf")
            for idx, res in enumerate(candidate_results):
                if res is not None:
                    loss = 0.0
                    n_feat_per_cp = SBI_FEATURES_PER_CHECKPOINT
                    n_cond = len(self.conditions)
                    
                    for cond_idx in range(n_cond):
                        offset_start = cond_idx * (n_feat_per_cp * len(checkpoints))
                        offset_end = (cond_idx + 1) * (n_feat_per_cp * len(checkpoints))
                        cond_res = res[offset_start:offset_end]
                        cond_obs = x_obs[offset_start:offset_end]
                        loss += compute_weighted_loss(cond_res, cond_obs, checkpoints)
                        
                    loss /= n_cond
                    if loss < min_loss:
                        min_loss = loss
                        best_idx = idx
                        
            if best_idx is not None:
                best_theta = candidate_thetas[best_idx].detach().cpu().numpy()
                print(f"Refinement successful! Selected candidate {best_idx} with weighted loss: {min_loss:.6f}", flush=True)
            else:
                raise RuntimeError("All posterior refinement candidates failed to reach the requested checkpoints.")
        except Exception as e:
            raise RuntimeError(f"Refinement failed to produce a complete calibrated candidate: {e}") from e
            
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
    parser.add_argument(
        "--data-root",
        type=Path,
        default=project_root / "data" / "Oxford_Kokam" / "cleaned",
        help="Directory containing cleaned condition folders."
    )
    parser.add_argument(
        "--folders",
        type=str,
        default=None,
        help="Comma-separated list of subfolders under data/ to calibrate. If None, all discovered folders are calibrated."
    )
    parser.add_argument(
        "--max-checkpoints",
        type=int,
        default=None,
        help="Maximum number of checkpoints to calibrate sequentially. If None, calibrates all."
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=10,
        help="Number of cycles per checkpoint simulation"
    )
    parser.add_argument(
        "--force-fresh",
        action="store_true",
        help="If set, ignore existing trajectory files and start a fresh calibration from scratch."
    )
    args = parser.parse_args()

    spec_path = project_root / "configs" / "calibration_spec.json"
    data_dir = args.data_root
    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    print("=== Sequential RPT Calibration Pipeline ===", flush=True)
    
    # 1. Discover conditions
    all_conditions = discover_experiment_conditions(data_dir)
    if args.folders:
        folder_list = [f.strip() for f in args.folders.split(",") if f.strip()]
        conditions = [c for c in all_conditions if c["name"] in folder_list]
    else:
        conditions = all_conditions
        
    print(f"Discovered {len(conditions)} condition(s) for calibration:", flush=True)
    for c in conditions:
        print(f"  - {c['name']} (Temp: {c['temp_c']}°C, Rate: {c['rate_c']}C)", flush=True)

    # 2. Determine available checkpoints from summary
    # We read the first condition to determine checkpoints
    first_summary = pd.read_csv(conditions[0]["summary"])
    all_checkpoints = discover_calibration_checkpoints(first_summary, max_checkpoint=args.max_checkpoints)
    if not all_checkpoints:
        raise RuntimeError("No calibration checkpoints were found in the first condition summary.")
        
    traj_path = results_dir / "parameter_aging_trajectory.json"
    trajectory, available_checkpoints = load_and_filter_trajectory(
        traj_path=traj_path,
        all_checkpoints=all_checkpoints,
        force_fresh=args.force_fresh
    )
    
    print(f"Total available checkpoints: {all_checkpoints}", flush=True)
    print(f"Remaining checkpoints to calibrate: {available_checkpoints}", flush=True)
    
    if not available_checkpoints:
        print("\nAll checkpoints already calibrated. Nothing to do!", flush=True)
        return

    # 3. Sequential calibration loop
    calibrator = MultiConditionSBICalibrator(spec_path=str(spec_path), conditions=conditions)
    
    for idx, current_max_checkpoint in enumerate(available_checkpoints):
        # Determine overall iteration index relative to all checkpoints
        overall_idx = all_checkpoints.index(current_max_checkpoint) + 1
        current_cycle = int(first_summary[first_summary["checkpoint"] == current_max_checkpoint].iloc[0]["cycle"])
        
        print(f"\n--- Iteration {overall_idx}/{len(all_checkpoints)}: Calibrating up to Checkpoint {current_max_checkpoint} (Cycle {current_cycle}) ---", flush=True)
        
        # Build active checkpoints list up to current checkpoint (inclusive), anchored at checkpoint 0
        active_checkpoints = build_active_checkpoints(all_checkpoints, current_max_checkpoint)
        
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
            n_jobs=args.jobs,
            cycles_per_checkpoint=args.cycles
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
            
        # 3.3 Atomic save to trajectory JSON
        temp_path = traj_path.with_suffix(".json.tmp")
        try:
            with open(temp_path, "w") as f:
                json.dump(trajectory, f, indent=4)
            import os
            os.replace(temp_path, traj_path)
            print(f"Saved intermediate parameter trajectory to: {traj_path}", flush=True)
        except Exception as e:
            print(f"Warning: Failed to save trajectory JSON atomically: {e}", flush=True)
            
        # 3.4 Update Parameter Drift curves plot
        try:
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
                
            for p_idx, name in enumerate(param_names):
                ax = axes[p_idx]
                ax.plot(df_traj["cycle"], df_traj[name], marker='o', color='#1f77b4', lw=2)
                ax.set_ylabel(name, fontsize=10, fontweight='bold')
                ax.grid(True, linestyle="--", alpha=0.5)
                
            axes[-1].set_xlabel("Cycles", fontsize=11, fontweight='bold')
            fig.suptitle("Physical Parameter Drift over Aging Cycles", fontsize=14, fontweight='bold')
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            
            drift_plot_path = results_dir / "parameter_drift_curves.png"
            fig.savefig(drift_plot_path, dpi=150)
            plt.close(fig)
            print(f"Updated parameter drift visualization at: {drift_plot_path}", flush=True)
        except Exception as e:
            print(f"Warning: Failed to update drift plot: {e}", flush=True)

    # 4. Generate predictive check comparison plot automatically
    try:
        print("\n=== Generating Post-Calibration Predictive Check Plot ===", flush=True)
        import subprocess
        cmd = [
            sys.executable,
            str(project_root / "src" / "calibration" / "plot_predictive_check.py"),
            "--cell-folder", conditions[0]["name"],
            "--max-checkpoints", str(all_checkpoints[-1])
        ]
        print(f"Executing: {' '.join(cmd)}", flush=True)
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(result.stdout, flush=True)
        print("Successfully generated predictive check comparison plot.", flush=True)
    except subprocess.CalledProcessError as e:
        print(f"Warning: Failed to run predictive check plot script: {e}", flush=True)
        if e.stdout:
            print("Predictive check stdout:", flush=True)
            print(e.stdout, flush=True)
        if e.stderr:
            print("Predictive check stderr:", flush=True)
            print(e.stderr, flush=True)
    except Exception as e:
        print(f"Warning: Failed to run predictive check plot script: {e}", flush=True)
        if 'result' in locals() and result.stderr:
            print("Stderr details:", result.stderr, flush=True)


if __name__ == "__main__":
    main()
