import json
import torch
import numpy as np
import pandas as pd
from typing import Any
from sbi.inference import SNPE_C
from sbi.utils import BoxUniform

def run_sbi_single_simulation_worker(
    theta_np: np.ndarray,
    calibration_spec: list,
    model_config: Any,
    protocol: Any,
    checkpoints: list
) -> np.ndarray:
    """Run a single simulation and extract features for SBI training."""
    from degradation.simulator import CoupledDegradationSimulator
    from degradation.rpt_features import compute_dqdv_curve
    
    # 1. Decode theta to parameter updates
    parameter_updates = {}
    for spec, raw in zip(calibration_spec, theta_np):
        transform = spec.get("transform", "linear")
        if transform == "log10":
            val = 10 ** float(raw)
        else:
            val = float(raw)
        for target in spec.get("targets", []):
            parameter_updates[target] = val
            
    # 2. Run simulation
    sim_summary = pd.DataFrame()
    sim_trace = pd.DataFrame()
    try:
        simulator = CoupledDegradationSimulator(model_config, protocol)
        sim_summary, sim_trace, _ = simulator.run(parameter_overrides=parameter_updates)
    except Exception as e:
        print(f"[SBI worker warning] Simulation failed: {e}", flush=True)
        
    # 3. Extract features checkpoint by checkpoint
    features = []
    for cp in checkpoints:
        matching_rows = sim_summary[sim_summary["checkpoint"] == cp] if not sim_summary.empty else pd.DataFrame()
        if not matching_rows.empty:
            sum_row = matching_rows.iloc[0]
            features.extend([sum_row.get("soh_pct", 100.0), sum_row.get("dcir_ohm", 0.015)])
            cp_trace = sim_trace[(sim_trace["checkpoint"] == cp) & (sim_trace["trace_role"] == "low_rate_discharge")] if not sim_trace.empty else pd.DataFrame()
            if not cp_trace.empty:
                try:
                    curve = compute_dqdv_curve(cp_trace)
                    features.extend([curve.peak_voltage_v, curve.peak_height, curve.area_abs])
                except Exception:
                    features.extend([2.5, 0.0, 0.0])
            else:
                features.extend([2.5, 0.0, 0.0])
        else:
            features.extend([0.0, 1.0])       # soh_pct = 0.0, dcir_ohm = 1.0 (high resistance)
            features.extend([2.5, 0.0, 0.0])  # dead voltage curve features
            
    return np.array(features, dtype=float)


class SBICalibrator:
    def __init__(self, spec_path, model_config=None, protocol=None):
        with open(spec_path, "r") as f:
            self.spec = json.load(f)
            
        self.num_params = len(self.spec)
        lows = torch.tensor([s["bounds"][0] for s in self.spec], dtype=torch.float32)
        highs = torch.tensor([s["bounds"][1] for s in self.spec], dtype=torch.float32)
        self.prior = BoxUniform(low=lows, high=highs)
        
        from degradation.simulator import DegradationModelConfig, ProtocolConfig
        self.model_config = model_config or DegradationModelConfig()
        self.protocol = protocol or ProtocolConfig()
        
    def calibrate(self, x_obs=None, n_simulations=10, n_jobs=-1):
        import torch
        import numpy as np
        from joblib import Parallel, delayed
        from sbi.inference import SNPE_C
        
        # 1. If x_obs is not provided, generate a synthetic one using midpoints of parameter bounds
        if x_obs is None:
            midpoint_theta = np.array([0.5 * (s["bounds"][0] + s["bounds"][1]) for s in self.spec])
            x_obs = run_sbi_single_simulation_worker(
                theta_np=midpoint_theta,
                calibration_spec=self.spec,
                model_config=self.model_config,
                protocol=self.protocol,
                checkpoints=list(range(1, self.protocol.n_checkpoints + 1))
            )
            
        x_obs_tensor = torch.as_tensor(x_obs, dtype=torch.float32)
        
        # 2. Sample parameters from prior
        theta_samples = self.prior.sample((n_simulations,))
        
        # 3. Run parallel simulations
        print(f"Starting {n_simulations} parallel simulations via joblib with {n_jobs} jobs...", flush=True)
        checkpoints = list(range(1, self.protocol.n_checkpoints + 1))
        
        results = Parallel(n_jobs=n_jobs, verbose=10)(
            delayed(run_sbi_single_simulation_worker)(
                theta_np=theta.numpy(),
                calibration_spec=self.spec,
                model_config=self.model_config,
                protocol=self.protocol,
                checkpoints=checkpoints,
            )
            for theta in theta_samples
        )
        
        x_sims = np.array(results)
        
        # 4. Train SBI density estimator
        theta_tensor = torch.as_tensor(theta_samples, dtype=torch.float32)
        x_tensor = torch.as_tensor(x_sims, dtype=torch.float32)
        
        # Add tiny jitter to prevent zero-variance columns from crashing Normalizing Flows z-scoring
        x_tensor = x_tensor + torch.randn_like(x_tensor) * 1e-4
        
        inference = SNPE_C(prior=self.prior, density_estimator="maf")
        density_estimator = inference.append_simulations(theta_tensor, x_tensor).train(show_train_summary=False)
        posterior = inference.build_posterior(density_estimator)
        
        # 5. Sample from posterior conditioned on x_obs
        samples = posterior.sample((1000,), x=x_obs_tensor, show_progress_bars=False)
        best_theta = samples.mean(dim=0).numpy()
        
        # Decode best parameters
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


def extract_features_from_experimental_data(
    summary_csv_path: str,
    traces_csv_path: str,
    checkpoints: list[int],
    window_size: int = 5
) -> np.ndarray:
    """
    Extracts the feature vector from experimental summary and trace files.
    
    summary_csv_path: Path to CSV containing:
        - checkpoint: int (1, 2, 3...)
        - cycle: int (10, 20, 30...)
        - soh_pct: float (SOH %)
        - dcir_ohm: float (DCIR in Ohm)
        
    traces_csv_path: Path to CSV containing:
        - checkpoint: int (1, 2, 3...)
        - voltage_v: float
        - capacity_ah: float
    """
    summary_df = pd.read_csv(summary_csv_path)
    traces_df = pd.read_csv(traces_csv_path)
    from degradation.rpt_features import compute_dqdv_curve
    
    features = []
    for cp in checkpoints:
        # 1. Summary features
        cp_summary = summary_df[summary_df["checkpoint"] == cp]
        if not cp_summary.empty:
            soh = float(cp_summary.iloc[0]["soh_pct"])
            dcir = float(cp_summary.iloc[0]["dcir_ohm"])
        else:
            soh = 0.0
            dcir = 1.0 # default high resistance
            
        features.extend([soh, dcir])
        
        # 2. Trace features
        cp_trace = traces_df[traces_df["checkpoint"] == cp].copy()
        if not cp_trace.empty:
            # Automatically populate columns required by compute_dqdv_curve if they are missing
            if "trace_role" not in cp_trace.columns:
                cp_trace["trace_role"] = "low_rate_discharge"
            if "time_s" not in cp_trace.columns:
                # Mock time_s (since normalize_trace expects it for sorting and elapsed time)
                cp_trace["time_s"] = np.arange(len(cp_trace), dtype=float)
            if "current_a" not in cp_trace.columns:
                cp_trace["current_a"] = -0.5  # mock negative current for discharge
                
            try:
                curve = compute_dqdv_curve(cp_trace, window_size=window_size)
                features.extend([curve.peak_voltage_v, curve.peak_height, curve.area_abs])
            except Exception as e:
                print(f"[Warning] Failed to compute dQ/dV for checkpoint {cp}: {e}")
                features.extend([2.5, 0.0, 0.0])
        else:
            features.extend([2.5, 0.0, 0.0])
            
    return np.array(features, dtype=float)


