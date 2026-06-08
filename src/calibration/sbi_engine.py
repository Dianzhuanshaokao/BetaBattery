import json
import torch
import numpy as np
import pandas as pd
from typing import Any
from sbi.inference import SNPE_C
from sbi.utils import BoxUniform
from torch.distributions import Distribution, Uniform, Normal, constraints

class TruncatedNormal(Distribution):
    has_rsample = True
    
    def __init__(self, loc, scale, low, high):
        self.loc = torch.as_tensor(loc, dtype=torch.float32)
        self.scale = torch.as_tensor(scale, dtype=torch.float32)
        self.low = torch.as_tensor(low, dtype=torch.float32)
        self.high = torch.as_tensor(high, dtype=torch.float32)
        self.normal = Normal(self.loc, self.scale)
        
        self.cdf_low = self.normal.cdf(self.low)
        self.cdf_high = self.normal.cdf(self.high)
        self.cdf_diff = torch.clamp(self.cdf_high - self.cdf_low, min=1e-6)
        
        super().__init__(batch_shape=self.loc.shape, event_shape=torch.Size())
        
    def sample(self, sample_shape=torch.Size()):
        with torch.no_grad():
            return self.rsample(sample_shape)
            
    def rsample(self, sample_shape=torch.Size()):
        shape = self._extended_shape(sample_shape)
        u = torch.rand(shape, device=self.loc.device)
        u_scaled = self.cdf_low + u * self.cdf_diff
        u_scaled = torch.clamp(u_scaled, min=1e-7, max=1.0 - 1e-7)
        return self.normal.icdf(u_scaled)
        
    def log_prob(self, value):
        inside = (value >= self.low) & (value <= self.high)
        log_p = self.normal.log_prob(value) - torch.log(self.cdf_diff)
        return torch.where(inside, log_p, torch.full_like(log_p, float("-inf")))

class HybridPrior(Distribution):
    def __init__(self, specs):
        self.specs = specs
        self.dists = []
        lows = []
        highs = []
        for s in specs:
            prior_type = s.get("prior_type", "uniform")
            bounds = s["bounds"]
            lows.append(bounds[0])
            highs.append(bounds[1])
            if prior_type == "normal":
                self.dists.append(TruncatedNormal(s["center"], s["std"], bounds[0], bounds[1]))
            else:
                self.dists.append(Uniform(bounds[0], bounds[1]))
                
        self.low = torch.tensor(lows, dtype=torch.float32)
        self.high = torch.tensor(highs, dtype=torch.float32)
        super().__init__(batch_shape=torch.Size([len(specs)]), event_shape=torch.Size())
        
    @property
    def support(self):
        return constraints.interval(self.low, self.high)
        
    @property
    def mean(self):
        means = []
        for d in self.dists:
            if isinstance(d, Uniform):
                means.append((d.low + d.high) / 2.0)
            elif isinstance(d, TruncatedNormal):
                means.append(d.loc)
            else:
                means.append(torch.tensor(0.0))
        return torch.stack(means).to(self.low.device)
        
    @property
    def stddev(self):
        stddevs = []
        for d in self.dists:
            if isinstance(d, Uniform):
                stddevs.append((d.high - d.low) / (12.0 ** 0.5))
            elif isinstance(d, TruncatedNormal):
                stddevs.append(d.scale)
            else:
                stddevs.append(torch.tensor(1.0))
        return torch.stack(stddevs).to(self.low.device)

    def sample(self, sample_shape=torch.Size()):
        samples = [d.sample(sample_shape) for d in self.dists]
        return torch.stack(samples, dim=-1)
        
    def rsample(self, sample_shape=torch.Size()):
        samples = [d.rsample(sample_shape) for d in self.dists]
        return torch.stack(samples, dim=-1)
        
    def log_prob(self, value):
        if value.ndim == 1:
            log_p = torch.stack([d.log_prob(value[i]) for i, d in enumerate(self.dists)])
            return log_p.sum()
        else:
            log_p = torch.stack([d.log_prob(value[:, i]) for i, d in enumerate(self.dists)], dim=-1)
            return log_p.sum(dim=-1)


def clip_features(feat: np.ndarray, checkpoints: list[int]) -> np.ndarray:
    n_feat_per_cp = 8
    n_feat_per_cond = n_feat_per_cp * len(checkpoints)
    
    clipped = feat.copy()
    if clipped.ndim == 1:
        n_cond = len(clipped) // n_feat_per_cond
        for cond_idx in range(n_cond):
            cond_offset = cond_idx * n_feat_per_cond
            for idx in range(len(checkpoints)):
                offset = cond_offset + idx * n_feat_per_cp
                clipped[offset + 0] = np.clip(clipped[offset + 0], 40.0, 105.0)     # soh_pct
                clipped[offset + 1] = np.clip(clipped[offset + 1], 0.0, 0.2)        # dcir_ohm
                clipped[offset + 2] = np.clip(clipped[offset + 2], 0.0, 30.0)       # lli_pct
                clipped[offset + 3] = np.clip(clipped[offset + 3], 0.0, 30.0)       # lam_ne_pct
                clipped[offset + 4] = np.clip(clipped[offset + 4], 0.0, 30.0)       # lam_pe_pct
                clipped[offset + 5] = np.clip(clipped[offset + 5], 2.5, 4.5)        # peak_voltage_v
                clipped[offset + 6] = np.clip(clipped[offset + 6], -50.0, 0.0)      # peak_height
                clipped[offset + 7] = np.clip(clipped[offset + 7], 0.0, 30.0)       # area_abs
    elif clipped.ndim == 2:
        n_cond = clipped.shape[1] // n_feat_per_cond
        for cond_idx in range(n_cond):
            cond_offset = cond_idx * n_feat_per_cond
            for idx in range(len(checkpoints)):
                offset = cond_offset + idx * n_feat_per_cp
                clipped[:, offset + 0] = np.clip(clipped[:, offset + 0], 40.0, 105.0)
                clipped[:, offset + 1] = np.clip(clipped[:, offset + 1], 0.0, 0.2)
                clipped[:, offset + 2] = np.clip(clipped[:, offset + 2], 0.0, 30.0)
                clipped[:, offset + 3] = np.clip(clipped[:, offset + 3], 0.0, 30.0)
                clipped[:, offset + 4] = np.clip(clipped[:, offset + 4], 0.0, 30.0)
                clipped[:, offset + 5] = np.clip(clipped[:, offset + 5], 2.5, 4.5)
                clipped[:, offset + 6] = np.clip(clipped[:, offset + 6], -50.0, 0.0)
                clipped[:, offset + 7] = np.clip(clipped[:, offset + 7], 0.0, 30.0)
    return clipped

def sample_and_clip(posterior, num_samples, x_obs_tensor):
    import torch
    # Sample without rejection to avoid 0% acceptance hangs
    samples = posterior.sample((num_samples,), x=x_obs_tensor, show_progress_bars=False, reject_outside_prior=False)
    
    # Clip samples to the prior support boundaries
    if hasattr(posterior, 'prior') and hasattr(posterior.prior, 'low') and hasattr(posterior.prior, 'high'):
        low = torch.as_tensor(posterior.prior.low, dtype=samples.dtype, device=samples.device)
        high = torch.as_tensor(posterior.prior.high, dtype=samples.dtype, device=samples.device)
        samples = torch.clamp(samples, min=low, max=high)
    return samples

def estimate_map_theta(posterior, x_obs_tensor, num_samples=5000):
    import torch
    samples = sample_and_clip(posterior, num_samples, x_obs_tensor)
    log_probs = posterior.log_prob(samples, x=x_obs_tensor, norm_posterior=False)
    best_sample_idx = torch.argmax(log_probs)
    return samples[best_sample_idx].detach().cpu().numpy()

def compute_weighted_loss(x_sim: np.ndarray, x_obs: np.ndarray, checkpoints: list[int], weights: dict[str, float] = None, use_mpe: bool = True) -> float | np.ndarray:
    """
    Computes the loss between simulated and observed features.
    If use_mpe is True, computes the Mean Percentage Error (MPE) / MAPE.
    Otherwise, computes the weighted MAE with the specified weights.
    Features per checkpoint (8 elements):
      0: soh_pct
      1: dcir_ohm
      2: lli_pct
      3: lam_ne_pct
      4: lam_pe_pct
      5: peak_voltage_v (ignored in loss)
      6: peak_height (ignored in loss)
      7: area_abs (ignored in loss)
    """
    n_feat_per_cp = 8
    
    if use_mpe:
        # Prevent division by zero with a small epsilon floor
        eps = 1e-6
        if x_sim.ndim == 1:
            loss = 0.0
            for idx in range(len(checkpoints)):
                offset = idx * n_feat_per_cp
                soh_err = abs(x_sim[offset + 0] - x_obs[offset + 0]) / max(abs(x_obs[offset + 0]), eps)
                dcir_err = abs(x_sim[offset + 1] - x_obs[offset + 1]) / max(abs(x_obs[offset + 1]), eps)
                lli_err = abs(x_sim[offset + 2] - x_obs[offset + 2]) / max(abs(x_obs[offset + 2]), eps)
                lamne_err = abs(x_sim[offset + 3] - x_obs[offset + 3]) / max(abs(x_obs[offset + 3]), eps)
                lampe_err = abs(x_sim[offset + 4] - x_obs[offset + 4]) / max(abs(x_obs[offset + 4]), eps)
                
                loss += (soh_err + dcir_err + lli_err + lamne_err + lampe_err)
            return loss / (5.0 * len(checkpoints))
        else:
            losses = np.zeros(x_sim.shape[0])
            for idx in range(len(checkpoints)):
                offset = idx * n_feat_per_cp
                soh_err = np.abs(x_sim[:, offset + 0] - x_obs[offset + 0]) / max(abs(x_obs[offset + 0]), eps)
                dcir_err = np.abs(x_sim[:, offset + 1] - x_obs[offset + 1]) / max(abs(x_obs[offset + 1]), eps)
                lli_err = np.abs(x_sim[:, offset + 2] - x_obs[offset + 2]) / max(abs(x_obs[offset + 2]), eps)
                lamne_err = np.abs(x_sim[:, offset + 3] - x_obs[offset + 3]) / max(abs(x_obs[offset + 3]), eps)
                lampe_err = np.abs(x_sim[:, offset + 4] - x_obs[offset + 4]) / max(abs(x_obs[offset + 4]), eps)
                
                losses += (soh_err + dcir_err + lli_err + lamne_err + lampe_err)
            return losses / (5.0 * len(checkpoints))
    else:
        if weights is None:
            # Default weights to balance scales (dcir has 1000.0 weight as requested)
            weights = {
                "soh": 1.0,
                "dcir": 1000.0,
                "lli": 1.0,
                "lamne": 1.0,
                "lampe": 1.0
            }
            
        if x_sim.ndim == 1:
            loss = 0.0
            for idx in range(len(checkpoints)):
                offset = idx * n_feat_per_cp
                soh_err = abs(x_sim[offset + 0] - x_obs[offset + 0])
                dcir_err = abs(x_sim[offset + 1] - x_obs[offset + 1])
                lli_err = abs(x_sim[offset + 2] - x_obs[offset + 2])
                lamne_err = abs(x_sim[offset + 3] - x_obs[offset + 3])
                lampe_err = abs(x_sim[offset + 4] - x_obs[offset + 4])
                
                loss += (
                    weights["soh"] * soh_err +
                    weights["dcir"] * dcir_err +
                    weights["lli"] * lli_err +
                    weights["lamne"] * lamne_err +
                    weights["lampe"] * lampe_err
                )
            return loss / (5.0 * len(checkpoints))
        else:
            losses = np.zeros(x_sim.shape[0])
            for idx in range(len(checkpoints)):
                offset = idx * n_feat_per_cp
                soh_err = np.abs(x_sim[:, offset + 0] - x_obs[offset + 0])
                dcir_err = np.abs(x_sim[:, offset + 1] - x_obs[offset + 1])
                lli_err = np.abs(x_sim[:, offset + 2] - x_obs[offset + 2])
                lamne_err = np.abs(x_sim[:, offset + 3] - x_obs[offset + 3])
                lampe_err = np.abs(x_sim[:, offset + 4] - x_obs[offset + 4])
                
                losses += (
                    weights["soh"] * soh_err +
                    weights["dcir"] * dcir_err +
                    weights["lli"] * lli_err +
                    weights["lamne"] * lamne_err +
                    weights["lampe"] * lampe_err
                )
            return losses / (5.0 * len(checkpoints))


def extract_simulation_features(
    sim_summary: pd.DataFrame,
    sim_trace: pd.DataFrame,
    checkpoints: list[int],
    penalize_missing_checkpoints: bool = True,
) -> np.ndarray | None:
    """Extract SBI features, optionally filtering incomplete simulations for training."""
    from degradation.rpt_features import compute_dqdv_curve

    features = []
    for cp in checkpoints:
        matching_rows = sim_summary[sim_summary["checkpoint"] == cp] if not sim_summary.empty else pd.DataFrame()
        if not matching_rows.empty:
            sum_row = matching_rows.iloc[0]
            features.extend([
                sum_row.get("soh_pct", 100.0),
                sum_row.get("dcir_ohm", 0.015),
                sum_row.get("lli_pct", 0.0),
                sum_row.get("lam_ne_pct", 0.0),
                sum_row.get("lam_pe_pct", 0.0)
            ])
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
            if cp == 0:
                features.extend([
                    100.0,  # soh_pct at initial checkpoint
                    0.015,  # dcir_ohm baseline placeholder when no simulated RPT exists
                    0.0,    # lli_pct
                    0.0,    # lam_ne_pct
                    0.0,    # lam_pe_pct
                    2.5,    # peak_voltage_v
                    0.0,    # peak_height
                    0.0     # area_abs
                ])
                continue
            if not penalize_missing_checkpoints:
                return None
            features.extend([
                0.0,    # soh_pct (will be clipped to 40.0)
                1.0,    # dcir_ohm (will be clipped to 0.2)
                100.0,  # lli_pct (will be clipped to 30.0)
                100.0,  # lam_ne_pct (will be clipped to 30.0)
                100.0,  # lam_pe_pct (will be clipped to 30.0)
                2.5,    # peak_voltage_v
                -100.0, # peak_height (will be clipped to -50.0)
                0.0     # area_abs
            ])

    return np.array(features, dtype=float)


def run_sbi_single_simulation_worker(
    theta_np: np.ndarray,
    calibration_spec: list,
    model_config: Any,
    protocol: Any,
    checkpoints: list,
    timeout: float | None = None,
    penalize_missing_checkpoints: bool = True,
) -> np.ndarray:
    """Run a single simulation and extract features for SBI training."""
    import uuid
    import subprocess
    import sys
    import os
    import pickle
    from pathlib import Path
    
    project_root = Path(__file__).resolve().parents[2]
    scratch_dir = project_root / "scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    
    unique_id = uuid.uuid4().hex
    input_path = scratch_dir / f"sim_in_{unique_id}.pkl"
    output_path = scratch_dir / f"sim_out_{unique_id}.pkl"
    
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
            
    # Write inputs to pickle
    with open(input_path, "wb") as f:
        pickle.dump({
            "model_config": model_config,
            "protocol": protocol,
            "parameter_updates": parameter_updates
        }, f)
        
    sim_summary = pd.DataFrame()
    sim_trace = pd.DataFrame()
    
    try:
        runner_path = project_root / "src" / "calibration" / "run_single_simulation_subproc.py"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(project_root / "src")
        
        result = subprocess.run(
            [sys.executable, str(runner_path), str(input_path), str(output_path)],
            timeout=timeout,
            capture_output=True,
            text=True,
            env=env
        )
        
        if result.returncode == 0 and output_path.exists():
            with open(output_path, "rb") as f:
                out_data = pickle.load(f)
            if out_data.get("success", False):
                sim_summary = out_data["sim_summary"]
                sim_trace = out_data["sim_trace"]
            else:
                print(f"[SBI worker warning] Simulation subproc failed: {out_data.get('error')}", flush=True)
                if "traceback" in out_data:
                    print(out_data["traceback"], flush=True)
        else:
            print(f"[SBI worker warning] Simulation subproc exited with code {result.returncode}\n"
                  f"stdout: {result.stdout}\nstderr: {result.stderr}", flush=True)
                  
    except subprocess.TimeoutExpired:
        print(f"[SBI worker warning] Simulation timed out (exceeded {timeout}s)!", flush=True)
    except Exception as e:
        print(f"[SBI worker warning] Unexpected simulation error: {e}", flush=True)
    finally:
        # Clean up temp files
        try:
            if input_path.exists():
                input_path.unlink()
        except Exception:
            pass
        try:
            if output_path.exists():
                output_path.unlink()
        except Exception:
            pass
            
    return extract_simulation_features(
        sim_summary=sim_summary,
        sim_trace=sim_trace,
        checkpoints=checkpoints,
        penalize_missing_checkpoints=penalize_missing_checkpoints,
    )


class SBICalibrator:
    def __init__(self, spec_path, model_config=None, protocol=None):
        with open(spec_path, "r") as f:
            self.spec = json.load(f)
            
        self.prior = HybridPrior(self.spec)
        
        from degradation.simulator import DegradationModelConfig, ProtocolConfig
        self.model_config = model_config or DegradationModelConfig()
        self.protocol = protocol or ProtocolConfig()
        
    def calibrate(self, x_obs=None, n_simulations=10, n_jobs=-1):
        import torch
        import numpy as np
        from joblib import Parallel, delayed
        from sbi.inference import SNPE_C
        
        checkpoints = list(range(1, self.protocol.n_checkpoints + 1))
        
        # 1. If x_obs is not provided, generate a synthetic one using midpoints of parameter bounds
        if x_obs is None:
            midpoint_theta = np.array([0.5 * (s["bounds"][0] + s["bounds"][1]) for s in self.spec])
            x_obs = run_sbi_single_simulation_worker(
                theta_np=midpoint_theta,
                calibration_spec=self.spec,
                model_config=self.model_config,
                protocol=self.protocol,
                checkpoints=checkpoints
            )
            
        device = "cuda" if torch.cuda.is_available() else "cpu"
        x_obs = clip_features(np.array(x_obs), checkpoints)
        x_obs_tensor = torch.as_tensor(x_obs, dtype=torch.float32).to(device)
        
        # 2. Sample parameters from prior
        theta_samples = self.prior.sample((n_simulations,))
        
        # 3. Run parallel simulations
        print(f"Starting {n_simulations} parallel simulations via joblib with {n_jobs} jobs...", flush=True)
        
        results = Parallel(n_jobs=n_jobs, verbose=10)(
            delayed(run_sbi_single_simulation_worker)(
                theta_np=theta.numpy(),
                calibration_spec=self.spec,
                model_config=self.model_config,
                protocol=self.protocol,
                checkpoints=checkpoints,
                timeout=None,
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
        
        # Add tiny jitter to prevent zero-variance columns from crashing Normalizing Flows z-scoring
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
                delayed(run_sbi_single_simulation_worker)(
                    theta_np=theta.detach().cpu().numpy(),
                    calibration_spec=self.spec,
                    model_config=self.model_config,
                    protocol=self.protocol,
                    checkpoints=checkpoints,
                    timeout=None,
                    penalize_missing_checkpoints=True,
                )
                for theta in candidate_thetas
            )
            
            best_idx = None
            min_loss = float("inf")
            for idx, res in enumerate(candidate_results):
                if res is not None:
                    loss = compute_weighted_loss(res, x_obs, checkpoints)
                    if loss < min_loss:
                        min_loss = loss
                        best_idx = idx
                        
            if best_idx is not None:
                best_theta = candidate_thetas[best_idx].detach().cpu().numpy()
                print(f"Refinement successful! Selected candidate {best_idx} with weighted loss: {min_loss:.6f}", flush=True)
            else:
                print("[Warning] All candidate simulations failed. Falling back to default MAP estimate.", flush=True)
                best_theta = best_theta_map
        except Exception as e:
            print(f"[Warning] Refinement failed: {e}. Falling back to default MAP estimate.", flush=True)
            best_theta = best_theta_map
            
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
    
    # Find SOH at checkpoint 1 to normalize experimental SOH relative to CP1
    cp1_summary = summary_df[summary_df["checkpoint"] == 1]
    soh_cp1 = float(cp1_summary.iloc[0]["soh_pct"]) if not cp1_summary.empty else 100.0
    
    features = []
    for cp in checkpoints:
        # 1. Summary features
        cp_summary = summary_df[summary_df["checkpoint"] == cp]
        if not cp_summary.empty:
            raw_soh = float(cp_summary.iloc[0]["soh_pct"])
            soh = 100.0 * raw_soh / soh_cp1
            dcir = float(cp_summary.iloc[0]["dcir_ohm"])
            lli = float(cp_summary.iloc[0].get("lli_pct", 0.0))
            lam_ne = float(cp_summary.iloc[0].get("lam_ne_pct", 0.0))
            lam_pe = float(cp_summary.iloc[0].get("lam_pe_pct", 0.0))
        else:
            soh = 0.0
            dcir = 1.0 # default high resistance
            lli = 100.0
            lam_ne = 100.0
            lam_pe = 100.0
            
        features.extend([soh, dcir, lli, lam_ne, lam_pe])
        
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
