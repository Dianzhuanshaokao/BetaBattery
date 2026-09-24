import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

project_root = Path(__file__).resolve().parents[2]
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from calibration.run_sequential_calibration import (  # noqa: E402
    build_active_checkpoints,
    discover_calibration_checkpoints,
    discover_experiment_conditions,
    extract_features_from_experimental_data,
    run_multi_condition_simulation,
)
from calibration.mj1_degradation_observations import DEGRADATION_FEATURE_NAMES  # noqa: E402
from calibration.sbi_engine import (  # noqa: E402
    HybridPrior,
    SBI_FEATURES_PER_CHECKPOINT,
    clip_features,
    compute_weighted_loss,
)


def model_state_dict(model: torch.nn.Module) -> dict:
    return model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict()


def theta_to_parameter_dict(theta_raw: np.ndarray, spec: list[dict]) -> dict[str, float]:
    params = {}
    for raw, item in zip(theta_raw, spec):
        value = 10 ** float(raw) if item.get("transform", "linear") == "log10" else float(raw)
        params[item["name"]] = value
    return params


class ForwardSurrogate(torch.nn.Module):
    def __init__(self, n_parameters: int, n_features: int, hidden: int = 128):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_parameters, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, n_features),
        )

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        return self.net(theta)


def build_observation_vector(conditions: list[dict], checkpoints: list[int]) -> np.ndarray:
    x_obs_global = []
    for cond in conditions:
        x_obs_cond = extract_features_from_experimental_data(
            summary_csv_path=str(cond["summary"]),
            traces_csv_path=str(cond["traces"]),
            checkpoints=checkpoints,
            window_size=5,
        )
        x_obs_global.extend(x_obs_cond)
    return np.asarray(x_obs_global, dtype=float)


def load_existing_theta_samples(sample_output_dir: Path) -> np.ndarray:
    theta_parts = []
    for shard_path in sorted(sample_output_dir.glob("shard_*.npz")):
        shard = np.load(shard_path)
        if "theta_train" in shard and len(shard["theta_train"]):
            theta_parts.append(np.asarray(shard["theta_train"], dtype=float))
    if not theta_parts:
        raise RuntimeError(f"No existing theta samples found under {sample_output_dir}")
    return np.concatenate(theta_parts, axis=0)


def build_feasible_proposal_spec(
    spec: list[dict],
    theta_samples: np.ndarray,
    q_low: float = 0.05,
    q_high: float = 0.95,
    margin: float = 0.25,
) -> list[dict]:
    theta = np.asarray(theta_samples, dtype=float)
    if theta.ndim != 2 or theta.shape[1] != len(spec):
        raise ValueError("theta_samples must have shape (n_samples, n_parameters).")
    if theta.shape[0] < 2:
        raise ValueError("At least two existing valid samples are required to build a feasible proposal.")
    if not (0.0 <= q_low < q_high <= 1.0):
        raise ValueError("q_low and q_high must satisfy 0 <= q_low < q_high <= 1.")
    if margin < 0:
        raise ValueError("margin must be non-negative.")

    proposal = copy.deepcopy(spec)
    lows = np.quantile(theta, q_low, axis=0)
    highs = np.quantile(theta, q_high, axis=0)
    for idx, item in enumerate(proposal):
        original_low, original_high = map(float, spec[idx]["bounds"])
        low = float(lows[idx])
        high = float(highs[idx])
        width = max(high - low, 0.0)
        if width <= 1e-12:
            width = 0.1 * (original_high - original_low)
        pad = margin * width
        item["bounds"] = [
            max(original_low, low - pad),
            min(original_high, high + pad),
        ]
    return proposal


def simulate_training_dataset(
    spec: list[dict],
    conditions: list[dict],
    checkpoints: list[int],
    n_simulations: int,
    n_jobs: int,
    cycles_per_checkpoint: int,
    seed: int = 0,
    solver_preference: str | None = "idaklu",
    sampling_spec: list[dict] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    prior = HybridPrior(sampling_spec or spec)
    theta_samples = prior.sample((n_simulations,)).detach().cpu().numpy()

    print(
        f"Running {n_simulations} random forward simulations for surrogate training...",
        flush=True,
    )
    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(run_multi_condition_simulation)(
            theta_np=theta,
            calibration_spec=spec,
            conditions=conditions,
            checkpoints=checkpoints,
            cycles_per_checkpoint=cycles_per_checkpoint,
            penalize_missing_checkpoints=False,
            solver_preference=solver_preference,
        )
        for theta in theta_samples
    )

    valid_indices = [idx for idx, result in enumerate(results) if result is not None]
    if not valid_indices:
        raise RuntimeError("No valid forward simulations reached the requested checkpoints.")

    theta_valid = theta_samples[valid_indices]
    x_valid = np.asarray([results[idx] for idx in valid_indices], dtype=float)
    x_valid = clip_features(x_valid, checkpoints)
    print(
        f"Collected {len(valid_indices)}/{n_simulations} valid surrogate training samples.",
        flush=True,
    )
    return theta_valid, x_valid


def parse_max_checkpoint(value: str | int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    value = str(value).strip().lower()
    if value in {"", "all", "none"}:
        return None
    return int(value)


def train_forward_surrogate(
    theta_train: np.ndarray,
    x_train: np.ndarray,
    epochs: int,
    lr: float,
    hidden: int,
    device: torch.device | None = None,
    multi_gpu: bool = False,
) -> tuple[ForwardSurrogate, dict[str, torch.Tensor], list[float]]:
    device = device or torch.device("cpu")
    theta_tensor = torch.as_tensor(theta_train, dtype=torch.float32, device=device)
    x_tensor = torch.as_tensor(x_train, dtype=torch.float32, device=device)

    stats = {
        "theta_mean": theta_tensor.mean(dim=0),
        "theta_std": theta_tensor.std(dim=0, unbiased=False).clamp_min(1e-6),
        "x_mean": x_tensor.mean(dim=0),
        "x_std": x_tensor.std(dim=0, unbiased=False).clamp_min(1e-6),
    }
    theta_norm = (theta_tensor - stats["theta_mean"]) / stats["theta_std"]
    x_norm = (x_tensor - stats["x_mean"]) / stats["x_std"]

    model = ForwardSurrogate(theta_train.shape[1], x_train.shape[1], hidden=hidden).to(device)
    if multi_gpu and torch.cuda.device_count() > 1:
        print(f"Training surrogate with DataParallel on {torch.cuda.device_count()} GPUs.", flush=True)
        model = torch.nn.DataParallel(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses: list[float] = []

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        pred = model(theta_norm)
        loss = torch.nn.functional.mse_loss(pred, x_norm)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if epoch == 1 or epoch % max(epochs // 10, 1) == 0:
            print(f"Surrogate epoch {epoch}/{epochs}: mse={losses[-1]:.6e}", flush=True)

    return model, stats, losses


def optimize_parameters_against_surrogate(
    model: ForwardSurrogate,
    stats: dict[str, torch.Tensor],
    spec: list[dict],
    x_obs: np.ndarray,
    checkpoints: list[int],
    steps: int,
    lr: float,
) -> tuple[np.ndarray, float]:
    device = next(model.parameters()).device
    stats = {key: value.to(device) for key, value in stats.items()}
    low = torch.as_tensor([item["bounds"][0] for item in spec], dtype=torch.float32, device=device)
    high = torch.as_tensor([item["bounds"][1] for item in spec], dtype=torch.float32, device=device)
    raw = torch.zeros(len(spec), dtype=torch.float32, device=device, requires_grad=True)
    x_obs_np = clip_features(np.asarray(x_obs, dtype=float), checkpoints)
    optimizer = torch.optim.Adam([raw], lr=lr)

    for step in range(1, steps + 1):
        optimizer.zero_grad()
        theta = low + torch.sigmoid(raw) * (high - low)
        theta_norm = (theta - stats["theta_mean"]) / stats["theta_std"]
        x_pred_norm = model(theta_norm.unsqueeze(0)).squeeze(0)
        x_pred = x_pred_norm * stats["x_std"] + stats["x_mean"]
        x_pred_np = x_pred.detach().cpu().numpy()
        loss_value = compute_weighted_loss(x_pred_np, x_obs_np, checkpoints=checkpoints, use_mpe=True)

        # Recompute the differentiable equivalent for the active five-feature loss.
        loss = torch.zeros((), dtype=torch.float32, device=device)
        included = 0
        feature_weights = [
            (0, 0.5),
            (1, 1.0 / 6.0),
            (2, 1.0 / 6.0),
            (3, 1.0 / 6.0),
            (4, 1.0 / 6.0),
        ]
        n_feat_per_cond = SBI_FEATURES_PER_CHECKPOINT * len(checkpoints)
        n_cond = max(len(x_obs_np) // n_feat_per_cond, 1)
        for cond_idx in range(n_cond):
            cond_offset = cond_idx * n_feat_per_cond
            for cp_idx, checkpoint in enumerate(checkpoints):
                if int(checkpoint) == 0:
                    continue
                offset = cond_offset + cp_idx * SBI_FEATURES_PER_CHECKPOINT
                cp_loss = torch.zeros((), dtype=torch.float32, device=device)
                used_weight = 0.0
                for feat_idx, weight in feature_weights:
                    obs = float(x_obs_np[offset + feat_idx])
                    if not np.isfinite(obs) or abs(obs) <= 1e-6:
                        continue
                    cp_loss = cp_loss + weight * torch.abs(x_pred[offset + feat_idx] - obs) / abs(obs)
                    used_weight += weight
                if used_weight > 0:
                    loss = loss + cp_loss / used_weight
                    included += 1
        loss = loss / max(included, 1)
        loss.backward()
        optimizer.step()

        if step == 1 or step % max(steps // 10, 1) == 0:
            print(f"Inverse step {step}/{steps}: surrogate_loss={float(loss_value):.6e}", flush=True)

    theta_final_tensor = low + torch.sigmoid(raw.detach()) * (high - low)
    theta_final = theta_final_tensor.cpu().numpy()
    final_pred = model(((theta_final_tensor - stats["theta_mean"]) / stats["theta_std"]).unsqueeze(0)).squeeze(0)
    final_pred = final_pred * stats["x_std"] + stats["x_mean"]
    final_loss = float(compute_weighted_loss(final_pred.detach().cpu().numpy(), x_obs_np, checkpoints, use_mpe=True))
    return theta_final, final_loss


def save_surrogate_artifacts(
    output_dir: Path,
    model: ForwardSurrogate,
    stats: dict[str, torch.Tensor],
    spec: list[dict],
    checkpoints: list[int],
    theta_train: np.ndarray,
    x_train: np.ndarray,
    training_losses: list[float],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model_state_dict(model),
            "stats": {key: value.detach().cpu() for key, value in stats.items()},
            "spec": spec,
            "checkpoints": checkpoints,
            "n_parameters": theta_train.shape[1],
            "n_features": x_train.shape[1],
        },
        output_dir / "surrogate_forward_model.pt",
    )
    np.savez(
        output_dir / "surrogate_training_data.npz",
        theta_train=theta_train,
        x_train=x_train,
        training_losses=np.asarray(training_losses),
    )


def compute_posterior_distribution(
    model: ForwardSurrogate,
    stats: dict[str, torch.Tensor],
    spec: list[dict],
    x_obs: np.ndarray,
    theta_pred: np.ndarray,
    checkpoints: list[int],
    n_samples: int = 1500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute parameter posterior distribution (mean, covariance, credible intervals) via surrogate likelihood weighting."""
    rng = np.random.default_rng(seed)
    n_params = len(spec)
    lows = np.array([s["bounds"][0] for s in spec], dtype=float)
    highs = np.array([s["bounds"][1] for s in spec], dtype=float)
    spans = highs - lows

    n_local = int(n_samples * 0.7)
    n_global = n_samples - n_local

    local_samples = rng.normal(loc=theta_pred, scale=0.15 * spans, size=(n_local, n_params))
    global_samples = rng.uniform(low=lows, high=highs, size=(n_global, n_params))
    candidates = np.vstack([local_samples, global_samples])
    candidates = np.clip(candidates, lows, highs)

    device = next(model.parameters()).device
    theta_mean = stats["theta_mean"].to(device)
    theta_std = stats["theta_std"].to(device)
    x_mean = stats["x_mean"].to(device)
    x_std = stats["x_std"].to(device)

    with torch.no_grad():
        cand_tensor = torch.as_tensor(candidates, dtype=torch.float32, device=device)
        cand_norm = (cand_tensor - theta_mean) / torch.clamp(theta_std, min=1e-8)
        preds_norm = model(cand_norm)
        preds = preds_norm * x_std + x_mean
        preds_np = preds.cpu().numpy()

    losses = np.array([
        compute_weighted_loss(pred, x_obs, checkpoints=checkpoints, use_mpe=True)
        for pred in preds_np
    ], dtype=float)

    min_loss = float(np.nanmin(losses))
    tau = max(float(np.nanmedian(losses) - min_loss), 1e-3)
    log_w = -(losses - min_loss) / tau
    w = np.exp(np.clip(log_w, -50.0, 0.0))
    w_sum = np.sum(w)
    if w_sum > 0:
        w = w / w_sum
    else:
        w = np.ones_like(w) / len(w)

    mu_theta = np.sum(candidates * w[:, None], axis=0)
    diff = candidates - mu_theta[None, :]
    cov_theta = (diff * w[:, None]).T @ diff
    cov_theta = 0.5 * (cov_theta + cov_theta.T) + np.eye(n_params) * 1e-8
    std_theta = np.sqrt(np.diag(cov_theta))

    sorted_idx = np.argsort(candidates, axis=0)
    q05 = np.zeros(n_params, dtype=float)
    q50 = np.zeros(n_params, dtype=float)
    q95 = np.zeros(n_params, dtype=float)
    for j in range(n_params):
        order = sorted_idx[:, j]
        sorted_cand = candidates[order, j]
        cum_w = np.cumsum(w[order])
        q05[j] = sorted_cand[np.searchsorted(cum_w, 0.05)]
        q50[j] = sorted_cand[np.searchsorted(cum_w, 0.50)]
        q95[j] = sorted_cand[np.searchsorted(cum_w, 0.95)]

    param_names = [s["name"] for s in spec]
    return {
        "parameter_names": param_names,
        "point_estimate_raw": {name: float(theta_pred[i]) for i, name in enumerate(param_names)},
        "point_estimate_physical": theta_to_parameter_dict(theta_pred, spec),
        "posterior_mean_raw": {name: float(mu_theta[i]) for i, name in enumerate(param_names)},
        "posterior_mean_physical": theta_to_parameter_dict(mu_theta, spec),
        "posterior_std_raw": {name: float(std_theta[i]) for i, name in enumerate(param_names)},
        "covariance_matrix_raw": cov_theta.tolist(),
        "credible_intervals_raw": {
            "p05": {name: float(q05[i]) for i, name in enumerate(param_names)},
            "p50": {name: float(q50[i]) for i, name in enumerate(param_names)},
            "p95": {name: float(q95[i]) for i, name in enumerate(param_names)},
        },
        "credible_intervals_physical": {
            "p05": theta_to_parameter_dict(q05, spec),
            "p50": theta_to_parameter_dict(q50, spec),
            "p95": theta_to_parameter_dict(q95, spec),
        },
    }


def compute_and_save_residual_bias(
    x_obs: np.ndarray,
    x_sim: np.ndarray,
    checkpoints: list[int],
    output_dir: Path,
    feature_names: list[str] | None = None,
) -> dict[str, Any]:
    """Compute and export residual error bias delta between observation and simulation."""
    if feature_names is None:
        feature_names = list(DEGRADATION_FEATURE_NAMES)

    x_obs_arr = np.asarray(x_obs, dtype=float)
    x_sim_arr = np.asarray(x_sim, dtype=float)
    delta = x_obs_arr - x_sim_arr

    n_feats = len(feature_names)
    checkpoint_residuals: dict[str, dict[str, float]] = {}
    feature_residuals: dict[str, list[float]] = {feat: [] for feat in feature_names}

    for cp_idx, cp in enumerate(checkpoints):
        cp_dict: dict[str, float] = {}
        for feat_idx, feat in enumerate(feature_names):
            idx = cp_idx * n_feats + feat_idx
            if idx < len(delta):
                res_val = float(delta[idx])
                cp_dict[feat] = res_val
                feature_residuals[feat].append(res_val)
        checkpoint_residuals[str(cp)] = cp_dict

    mean_bias: dict[str, float] = {}
    std_bias: dict[str, float] = {}
    max_abs_residual: dict[str, float] = {}
    rmse: dict[str, float] = {}

    for feat in feature_names:
        vals = np.array(feature_residuals[feat], dtype=float)
        mean_bias[feat] = float(np.mean(vals)) if len(vals) > 0 else 0.0
        std_bias[feat] = float(np.std(vals)) if len(vals) > 0 else 0.0
        max_abs_residual[feat] = float(np.max(np.abs(vals))) if len(vals) > 0 else 0.0
        rmse[feat] = float(np.sqrt(np.mean(vals**2))) if len(vals) > 0 else 0.0

    residual_payload = {
        "feature_names": feature_names,
        "checkpoints": [int(c) for c in checkpoints],
        "mean_bias": mean_bias,
        "std_bias": std_bias,
        "max_abs_residual": max_abs_residual,
        "rmse": rmse,
        "checkpoint_residuals": checkpoint_residuals,
        "raw_residual_vector": delta.tolist(),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "residual_bias.json", "w") as f:
        json.dump(residual_payload, f, indent=2)

    return residual_payload


def update_posterior_sampling_config(
    config_path: Path | str,
    posterior_dist: dict[str, Any],
    residual_bias: dict[str, Any],
) -> None:
    """Synchronize calibrated posterior distribution and noise levels into posterior sampling config."""
    p = Path(config_path)
    if p.exists():
        with open(p, "r") as f:
            cfg = json.load(f)
    else:
        cfg = {"feature_names": residual_bias.get("feature_names", []), "process_noise": {}}

    std_bias = residual_bias.get("std_bias", {})
    noise_map = {
        "soh": std_bias.get("soh_pct", 0.4),
        "lli_pct": std_bias.get("lli_pct", 0.2),
        "lam_ne_pct": std_bias.get("lam_ne_pct", 0.2),
        "lam_pe_pct": std_bias.get("lam_pe_pct", 0.2),
    }
    if "process_noise" not in cfg:
        cfg["process_noise"] = {}
    for k, v in noise_map.items():
        if v and v > 0:
            cfg["process_noise"][k] = float(v)

    cfg["parameter_posterior"] = {
        "mean_physical": posterior_dist.get("posterior_mean_physical", {}),
        "mean_raw": posterior_dist.get("posterior_mean_raw", {}),
        "std_raw": posterior_dist.get("posterior_std_raw", {}),
        "covariance_matrix": posterior_dist.get("covariance_matrix_raw", []),
        "credible_intervals_physical": posterior_dist.get("credible_intervals_physical", {}),
    }

    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(cfg, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Train a forward surrogate and invert it against RPT data.")
    parser.add_argument("--mode", choices=["full", "sample", "train-validate"], default="full")
    parser.add_argument("--folders", type=str, default=None, help="Comma-separated cleaned data folders to use.")
    parser.add_argument("--max-checkpoints", type=str, default="all", help="Maximum checkpoint id to include, or 'all'.")
    parser.add_argument("--simulations", type=int, default=200, help="Random forward simulations for surrogate training.")
    parser.add_argument("--jobs", type=int, default=8, help="Parallel simulation jobs.")
    parser.add_argument("--cycles", type=int, default=10, help="Fallback cycles per checkpoint.")
    parser.add_argument("--epochs", type=int, default=500, help="Forward surrogate training epochs.")
    parser.add_argument("--inverse-steps", type=int, default=1000, help="Gradient steps for inverse parameter prediction.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Forward surrogate learning rate.")
    parser.add_argument("--inverse-lr", type=float, default=5e-2, help="Inverse optimization learning rate.")
    parser.add_argument("--hidden", type=int, default=128, help="Hidden width for the surrogate MLP.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=project_root / "data" / "Oxford_Kokam" / "cleaned",
        help="Directory containing cleaned condition folders.",
    )
    parser.add_argument("--output-dir", type=str, default=str(project_root / "results" / "surrogate_calibration"))
    parser.add_argument("--sample-output-dir", type=str, default=None, help="Directory for multi-node sample shards.")
    parser.add_argument("--sample-shard-index", type=int, default=0, help="Shard index for sample mode.")
    parser.add_argument("--sample-shards", type=int, default=1, help="Total number of sample shards.")
    parser.add_argument("--seed", type=int, default=20260614)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--multi-gpu", action="store_true", help="Use all visible GPUs for surrogate training.")
    parser.add_argument("--solver-preference", choices=["idaklu", "casadi"], default="idaklu")
    parser.add_argument("--proposal-from-existing", action="store_true", help="Sample inside a proposal box fitted to existing valid shards.")
    parser.add_argument("--proposal-q-low", type=float, default=0.05)
    parser.add_argument("--proposal-q-high", type=float, default=0.95)
    parser.add_argument("--proposal-margin", type=float, default=0.25)
    parser.add_argument(
        "--export-posterior-config",
        type=str,
        default=None,
        help="Optional path to posterior sampling config JSON to synchronize with posterior distribution and residual noise.",
    )
    args = parser.parse_args()

    spec_path = project_root / "configs" / "calibration_spec.json"
    with open(spec_path, "r") as f:
        spec = json.load(f)

    conditions = discover_experiment_conditions(args.data_root)
    if args.folders:
        requested = {folder.strip() for folder in args.folders.split(",") if folder.strip()}
        conditions = [cond for cond in conditions if cond["name"] in requested]
    if not conditions:
        raise RuntimeError("No matching calibration conditions found.")

    first_summary = pd.read_csv(conditions[0]["summary"])
    max_checkpoint = parse_max_checkpoint(args.max_checkpoints)
    all_checkpoints = discover_calibration_checkpoints(first_summary, max_checkpoint=max_checkpoint)
    checkpoints = build_active_checkpoints(all_checkpoints, max(all_checkpoints))
    print(f"Using checkpoints: {checkpoints}", flush=True)
    print(f"Solver preference: {args.solver_preference}", flush=True)

    x_obs = build_observation_vector(conditions, checkpoints)
    output_dir = Path(args.output_dir)
    sample_output_dir = Path(args.sample_output_dir) if args.sample_output_dir else output_dir / "sample_shards"
    sampling_spec = None
    if args.proposal_from_existing:
        existing_theta = load_existing_theta_samples(sample_output_dir)
        sampling_spec = build_feasible_proposal_spec(
            spec,
            existing_theta,
            q_low=args.proposal_q_low,
            q_high=args.proposal_q_high,
            margin=args.proposal_margin,
        )
        print(
            f"Sampling from feasible proposal fitted to {len(existing_theta)} existing valid sample(s).",
            flush=True,
        )
        for item in sampling_spec:
            print(f"  {item['name']}: bounds={item['bounds']}", flush=True)

    if args.mode in {"full", "sample"}:
        shard_simulations = args.simulations
        if args.mode == "sample":
            shard_simulations = int(np.ceil(args.simulations / max(args.sample_shards, 1)))
            print(
                f"Sampling shard {args.sample_shard_index + 1}/{args.sample_shards} "
                f"with {shard_simulations} simulations.",
                flush=True,
            )
        theta_train, x_train = simulate_training_dataset(
            spec=spec,
            conditions=conditions,
            checkpoints=checkpoints,
            n_simulations=shard_simulations,
            n_jobs=args.jobs,
            cycles_per_checkpoint=args.cycles,
            seed=args.seed + args.sample_shard_index,
            solver_preference=args.solver_preference,
            sampling_spec=sampling_spec,
        )
        if args.mode == "sample":
            sample_output_dir.mkdir(parents=True, exist_ok=True)
            shard_path = sample_output_dir / f"shard_{args.sample_shard_index:03d}.npz"
            if shard_path.exists():
                raise RuntimeError(f"Refusing to overwrite existing sample shard: {shard_path}")
            np.savez(shard_path, theta_train=theta_train, x_train=x_train)
            print(f"Saved sample shard to {shard_path}", flush=True)
            return
    else:
        shard_paths = sorted(sample_output_dir.glob("shard_*.npz"))
        if not shard_paths:
            fallback_dataset = output_dir / "surrogate_training_data.npz"
            if not fallback_dataset.exists() and sample_output_dir.exists():
                fallback_dataset = sample_output_dir / "surrogate_training_data.npz"
            if fallback_dataset.exists():
                shard_paths = [fallback_dataset]
                print(f"Using aggregate surrogate training dataset: {fallback_dataset}", flush=True)
            else:
                raise RuntimeError(f"No sample shards found under {sample_output_dir} and no {fallback_dataset}")
        theta_parts = []
        x_parts = []
        for shard_path in shard_paths:
            shard = np.load(shard_path)
            theta_parts.append(shard["theta_train"])
            x_parts.append(shard["x_train"])
        theta_train = np.concatenate(theta_parts, axis=0)
        x_train = np.concatenate(x_parts, axis=0)
        print(f"Loaded {len(theta_train)} valid samples from {len(shard_paths)} shard(s).", flush=True)

    if args.device == "cuda":
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}", flush=True)

    model, stats, training_losses = train_forward_surrogate(
        theta_train=theta_train,
        x_train=x_train,
        epochs=args.epochs,
        lr=args.lr,
        hidden=args.hidden,
        device=device,
        multi_gpu=args.multi_gpu,
    )
    theta_pred, surrogate_loss = optimize_parameters_against_surrogate(
        model=model,
        stats=stats,
        spec=spec,
        x_obs=x_obs,
        checkpoints=checkpoints,
        steps=args.inverse_steps,
        lr=args.inverse_lr,
    )

    save_surrogate_artifacts(output_dir, model, stats, spec, checkpoints, theta_train, x_train, training_losses)
    params = theta_to_parameter_dict(theta_pred, spec)
    result = {
        "checkpoints": checkpoints,
        "surrogate_loss": surrogate_loss,
        "parameters_raw": {item["name"]: float(raw) for item, raw in zip(spec, theta_pred)},
        "parameters": params,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "surrogate_inverse_parameters.json", "w") as f:
        json.dump(result, f, indent=2)

    # 1. Export parameter posterior distribution Sigma_theta and credible intervals
    posterior_dist = compute_posterior_distribution(
        model=model,
        stats=stats,
        spec=spec,
        x_obs=x_obs,
        theta_pred=theta_pred,
        checkpoints=checkpoints,
    )
    with open(output_dir / "posterior_distribution.json", "w") as f:
        json.dump(posterior_dist, f, indent=2)
    print(f"Saved parameter posterior distribution to {output_dir / 'posterior_distribution.json'}", flush=True)

    validation_features = run_multi_condition_simulation(
        theta_np=theta_pred,
        calibration_spec=spec,
        conditions=conditions,
        checkpoints=checkpoints,
        cycles_per_checkpoint=args.cycles,
        penalize_missing_checkpoints=False,
        solver_preference=args.solver_preference,
    )

    # 2. Export residual error bias delta = x_obs - x_sim
    theta_pred_tensor = torch.as_tensor(theta_pred, dtype=torch.float32, device=device)
    theta_pred_norm = (theta_pred_tensor - stats["theta_mean"].to(device)) / torch.clamp(stats["theta_std"].to(device), min=1e-8)
    surr_x_pred = model(theta_pred_norm.unsqueeze(0)).squeeze(0) * stats["x_std"].to(device) + stats["x_mean"].to(device)
    surr_x_pred_np = surr_x_pred.detach().cpu().numpy()

    if validation_features is None:
        validation_loss = None
        validation_status = "failed_before_requested_checkpoints"
        print("[Validation] PyBaMM validation failed before the requested checkpoints.", flush=True)
        residual_bias = compute_and_save_residual_bias(
            x_obs=x_obs,
            x_sim=surr_x_pred_np,
            checkpoints=checkpoints,
            output_dir=output_dir,
        )
        print(f"Saved surrogate-fallback residual bias to {output_dir / 'residual_bias.json'}", flush=True)
    else:
        validation_features = clip_features(np.asarray(validation_features, dtype=float), checkpoints)
        validation_loss = float(compute_weighted_loss(validation_features, x_obs, checkpoints, use_mpe=True))
        validation_status = "complete"
        print(f"[Validation] PyBaMM validation loss: {validation_loss:.6e}", flush=True)
        residual_bias = compute_and_save_residual_bias(
            x_obs=x_obs,
            x_sim=validation_features,
            checkpoints=checkpoints,
            output_dir=output_dir,
        )
        print(f"Saved residual bias to {output_dir / 'residual_bias.json'}", flush=True)

    validation_path = output_dir / "surrogate_validation.json"
    with open(validation_path, "w") as f:
        json.dump(
            {
                "status": validation_status,
                "loss": validation_loss,
                "checkpoints": checkpoints,
            },
            f,
            indent=2,
        )

    if args.export_posterior_config:
        update_posterior_sampling_config(args.export_posterior_config, posterior_dist, residual_bias)
        print(f"Updated posterior sampling config at {args.export_posterior_config}", flush=True)

    print(f"Saved surrogate inverse parameters to {output_dir / 'surrogate_inverse_parameters.json'}", flush=True)
    print(f"Saved PyBaMM validation status to {validation_path}", flush=True)


if __name__ == "__main__":
    main()
