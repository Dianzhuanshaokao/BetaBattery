import argparse
import copy
import json
import sys
from pathlib import Path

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

        # Recompute the differentiable equivalent for the active four-feature loss.
        loss = torch.zeros((), dtype=torch.float32, device=device)
        included = 0
        feature_weights = [(0, 0.5), (1, 1.0 / 6.0), (2, 1.0 / 6.0), (3, 1.0 / 6.0)]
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
                    if abs(obs) <= 1e-6:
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
            raise RuntimeError(f"No sample shards found under {sample_output_dir}")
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

    validation_features = run_multi_condition_simulation(
        theta_np=theta_pred,
        calibration_spec=spec,
        conditions=conditions,
        checkpoints=checkpoints,
        cycles_per_checkpoint=args.cycles,
        penalize_missing_checkpoints=False,
        solver_preference=args.solver_preference,
    )
    if validation_features is None:
        validation_loss = None
        validation_status = "failed_before_requested_checkpoints"
        print("[Validation] PyBaMM validation failed before the requested checkpoints.", flush=True)
    else:
        validation_features = clip_features(np.asarray(validation_features, dtype=float), checkpoints)
        validation_loss = float(compute_weighted_loss(validation_features, x_obs, checkpoints, use_mpe=True))
        validation_status = "complete"
        print(f"[Validation] PyBaMM validation loss: {validation_loss:.6e}", flush=True)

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

    print(f"Saved surrogate inverse parameters to {output_dir / 'surrogate_inverse_parameters.json'}", flush=True)
    print(f"Saved PyBaMM validation status to {validation_path}", flush=True)


if __name__ == "__main__":
    main()
