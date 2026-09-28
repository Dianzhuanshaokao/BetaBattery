import json
import torch
import numpy as np
import pandas as pd
from typing import Any
from sbi.inference import SNPE_C
from sbi.utils import BoxUniform
from torch.distributions import Distribution, Uniform, Normal, constraints

from calibration.mj1_degradation_observations import DEGRADATION_FEATURE_NAMES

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


class Triangular(Distribution):
    has_rsample = True

    def __init__(self, low, mode, high):
        self.low = torch.as_tensor(low, dtype=torch.float32)
        self.peak = torch.as_tensor(mode, dtype=torch.float32)
        self.high = torch.as_tensor(high, dtype=torch.float32)
        if not bool(torch.all((self.low < self.peak) & (self.peak < self.high))):
            raise ValueError("triangular mode must lie strictly inside its bounds")
        super().__init__(batch_shape=self.low.shape, event_shape=torch.Size())

    def sample(self, sample_shape=torch.Size()):
        with torch.no_grad():
            return self.rsample(sample_shape)

    def rsample(self, sample_shape=torch.Size()):
        u = torch.rand(self._extended_shape(sample_shape), device=self.low.device)
        width = self.high - self.low
        split = (self.peak - self.low) / width
        left = self.low + torch.sqrt(u * width * (self.peak - self.low))
        right = self.high - torch.sqrt((1.0 - u) * width * (self.high - self.peak))
        return torch.where(u < split, left, right)

    def log_prob(self, value):
        value = torch.as_tensor(value, dtype=torch.float32, device=self.low.device)
        width = self.high - self.low
        left_density = 2.0 * (value - self.low) / (width * (self.peak - self.low))
        right_density = 2.0 * (self.high - value) / (width * (self.high - self.peak))
        density = torch.where(value <= self.peak, left_density, right_density)
        inside = (value >= self.low) & (value <= self.high)
        return torch.where(
            inside & (density > 0),
            torch.log(density),
            torch.full_like(density, float("-inf")),
        )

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
            elif prior_type == "triangular":
                self.dists.append(Triangular(bounds[0], s["center"], bounds[1]))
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
            elif isinstance(d, Triangular):
                means.append((d.low + d.peak + d.high) / 3.0)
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
            elif isinstance(d, Triangular):
                variance = (
                    d.low**2 + d.peak**2 + d.high**2
                    - d.low * d.peak - d.low * d.high - d.peak * d.high
                ) / 18.0
                stddevs.append(torch.sqrt(variance))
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


SBI_FEATURE_NAMES = DEGRADATION_FEATURE_NAMES
SBI_FEATURES_PER_CHECKPOINT = len(SBI_FEATURE_NAMES)
SBI_FEATURE_CLIP_BOUNDS = (
    (40.0, 105.0),
    (0.0, float("inf")),
    (0.0, 30.0),
    (0.0, 30.0),
    (0.0, 30.0),
)


def clip_features(feat: np.ndarray, checkpoints: list[int]) -> np.ndarray:
    n_feat_per_cond = SBI_FEATURES_PER_CHECKPOINT * len(checkpoints)
    clipped = feat.copy()
    width = clipped.shape[0] if clipped.ndim == 1 else clipped.shape[1]
    n_cond = width // n_feat_per_cond
    for cond_idx in range(n_cond):
        cond_offset = cond_idx * n_feat_per_cond
        for checkpoint_idx in range(len(checkpoints)):
            offset = cond_offset + checkpoint_idx * SBI_FEATURES_PER_CHECKPOINT
            for feature_idx, (lower, upper) in enumerate(SBI_FEATURE_CLIP_BOUNDS):
                target = offset + feature_idx
                if clipped.ndim == 1:
                    clipped[target] = np.clip(clipped[target], lower, upper)
                elif clipped.ndim == 2:
                    clipped[:, target] = np.clip(clipped[:, target], lower, upper)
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

def compute_weighted_loss(
    x_sim: np.ndarray,
    x_obs: np.ndarray,
    checkpoints: list[int],
    weights: dict[str, float] = None,
    use_mpe: bool = True,
) -> float | np.ndarray:
    """
    Computes the loss between simulated and observed features.
    If use_mpe is True, computes the Mean Percentage Error (MPE) / MAPE.
    Otherwise, computes the weighted MAE with the specified weights.
    Features per checkpoint: SOH, resistance, LLI, LAM_NE, and LAM_PE.

    CP0 is treated as the initial state anchor and is skipped entirely.
    Percentage-error terms with near-zero observed denominators are skipped.
    """
    n_feat_per_cp = SBI_FEATURES_PER_CHECKPOINT
    feature_weights = weights or {
        "soh": 0.5,
        "resistance": 1.0 / 6.0,
        "lli": 1.0 / 6.0,
        "lam_ne": 1.0 / 6.0,
        "lam_pe": 1.0 / 6.0,
    }
    weighted_features = [
        ("soh", 0),
        ("resistance", 1),
        ("lli", 2),
        ("lam_ne", 3),
        ("lam_pe", 4),
    ]
    n_feat_per_cond = n_feat_per_cp * len(checkpoints)
    
    if use_mpe:
        eps = 1e-6
        if x_sim.ndim == 1:
            loss = 0.0
            included = 0
            n_cond = max(len(x_sim) // n_feat_per_cond, 1)
            for cond_idx in range(n_cond):
                cond_offset = cond_idx * n_feat_per_cond
                for idx in range(len(checkpoints)):
                    if int(checkpoints[idx]) == 0:
                        continue
                    offset = cond_offset + idx * n_feat_per_cp
                    cp_loss = 0.0
                    used_weight = 0.0
                    for name, feat_idx in weighted_features:
                        denom = abs(float(x_obs[offset + feat_idx]))
                        if not np.isfinite(denom) or denom <= eps:
                            continue
                        err = abs(float(x_sim[offset + feat_idx]) - float(x_obs[offset + feat_idx])) / denom
                        cp_loss += feature_weights[name] * err
                        used_weight += feature_weights[name]
                    if used_weight > 0:
                        loss += cp_loss / used_weight
                        included += 1
            return loss / max(included, 1)
        else:
            losses = np.zeros(x_sim.shape[0])
            included = 0
            for idx in range(len(checkpoints)):
                if int(checkpoints[idx]) == 0:
                    continue
                offset = idx * n_feat_per_cp
                cp_losses = np.zeros(x_sim.shape[0])
                used_weight = 0.0
                for name, feat_idx in weighted_features:
                    denom = abs(float(x_obs[offset + feat_idx]))
                    if not np.isfinite(denom) or denom <= eps:
                        continue
                    err = np.abs(x_sim[:, offset + feat_idx] - x_obs[offset + feat_idx]) / denom
                    cp_losses += feature_weights[name] * err
                    used_weight += feature_weights[name]
                if used_weight > 0:
                    losses += cp_losses / used_weight
                    included += 1
            return losses / max(included, 1)
    else:
        if x_sim.ndim == 1:
            loss = 0.0
            included = 0
            n_cond = max(len(x_sim) // n_feat_per_cond, 1)
            for cond_idx in range(n_cond):
                cond_offset = cond_idx * n_feat_per_cond
                for idx in range(len(checkpoints)):
                    if int(checkpoints[idx]) == 0:
                        continue
                    offset = cond_offset + idx * n_feat_per_cp
                    for name, feat_idx in weighted_features:
                        if np.isfinite(x_obs[offset + feat_idx]):
                            loss += feature_weights[name] * abs(x_sim[offset + feat_idx] - x_obs[offset + feat_idx])
                    included += 1
            return loss / max(included, 1)
        else:
            losses = np.zeros(x_sim.shape[0])
            included = 0
            for idx in range(len(checkpoints)):
                if int(checkpoints[idx]) == 0:
                    continue
                offset = idx * n_feat_per_cp
                for name, feat_idx in weighted_features:
                    if np.isfinite(x_obs[offset + feat_idx]):
                        losses += feature_weights[name] * np.abs(x_sim[:, offset + feat_idx] - x_obs[offset + feat_idx])
                included += 1
            return losses / max(included, 1)


def extract_simulation_features(
    sim_summary: pd.DataFrame,
    sim_trace: pd.DataFrame,
    checkpoints: list[int],
    penalize_missing_checkpoints: bool = True,
) -> np.ndarray | None:
    """Extract SBI features, optionally filtering incomplete simulations for training."""
    features = []
    for cp in checkpoints:
        matching_rows = sim_summary[sim_summary["checkpoint"] == cp] if not sim_summary.empty else pd.DataFrame()
        if not matching_rows.empty:
            sum_row = matching_rows.iloc[0]
            checkpoint_features = [
                float(sum_row.get("soh_pct", 100.0)),
                float(sum_row.get("resistance_ohm", sum_row.get("dcir_ohm", sum_row.get("r50_ohm", np.nan)))),
                float(sum_row.get("lli_pct", 0.0)),
                float(sum_row.get("lam_ne_pct", 0.0)),
                float(sum_row.get("lam_pe_pct", 0.0)),
            ]
            if not np.isfinite(checkpoint_features).all():
                if not penalize_missing_checkpoints:
                    return None
                # Failure sentinel for a simulated checkpoint only; experimental
                # missingness remains NaN and is controlled by observation masks.
                checkpoint_features = [0.0, 1.0, 100.0, 100.0, 100.0]
            features.extend(checkpoint_features)
        else:
            if not penalize_missing_checkpoints:
                return None
            # Failure sentinel for a simulated checkpoint only.
            features.extend([
                0.0,
                1.0,
                100.0,
                100.0,
                100.0,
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
                    penalize_missing_checkpoints=False,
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
                raise RuntimeError("All posterior refinement candidates failed to reach the requested checkpoints.")
        except Exception as e:
            raise RuntimeError(f"Refinement failed to produce a complete calibrated candidate: {e}") from e
            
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
        - lli_pct, lam_ne_pct, lam_pe_pct: degradation mode estimates
        
    traces_csv_path: Path to CSV containing:
        - checkpoint: int (1, 2, 3...)
        - voltage_v: float
        - capacity_ah: float
    """
    summary_df = pd.read_csv(summary_csv_path)

    features = []
    for cp in checkpoints:
        cp_summary = summary_df[summary_df["checkpoint"] == cp]
        if not cp_summary.empty:
            row = cp_summary.iloc[0]
            soh = float(row.get("soh_pct", np.nan))
            resistance = float(row.get("resistance_ohm", row.get("dcir_ohm", row.get("r50_ohm", np.nan))))
            lli = float(row.get("lli_pct", np.nan))
            lam_ne = float(row.get("lam_ne_pct", np.nan))
            lam_pe = float(row.get("lam_pe_pct", np.nan))
        else:
            soh = resistance = lli = lam_ne = lam_pe = np.nan

        features.extend([soh, resistance, lli, lam_ne, lam_pe])

    return np.array(features, dtype=float)
