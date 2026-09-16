#!/usr/bin/env python3
"""
Offline Deep Ensemble Transition Model Training Script.

Trains a DeepEnsembleTransitionModel on P2D transition samples (e.g. Oxford Kokam 2,000 samples)
and saves the ensemble weights to results/transition_model/.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from transition_model.deep_ensemble import DeepEnsembleTransitionModel


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("train_transition_model")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] [%(name)s]: %(message)s")
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    return logger


def split_transition_data(
    data_dict: dict[str, np.ndarray],
    val_split: float,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Use the canonical grouped split when present; random split only legacy datasets."""
    n_samples = data_dict["states"].shape[0]
    if "split" in data_dict:
        split = np.asarray(data_dict["split"]).reshape(-1)
        if split.shape[0] != n_samples:
            raise ValueError("split must contain one value per transition row")
        train_idx = np.flatnonzero(split == 0)
        val_idx = np.flatnonzero(split == 1)
        if train_idx.size == 0 or val_idx.size == 0:
            raise ValueError("canonical split must contain non-empty train (0) and validation (1) rows")
    else:
        rng = np.random.default_rng(seed)
        indices = rng.permutation(n_samples)
        n_val = int(n_samples * val_split)
        val_idx = indices[:n_val]
        train_idx = indices[n_val:]

    def subset(indices: np.ndarray) -> dict[str, np.ndarray]:
        return {
            key: value[indices] if np.asarray(value).ndim > 0 and len(value) == n_samples else value
            for key, value in data_dict.items()
        }

    return subset(train_idx), subset(val_idx)


def train_transition_model(
    data_path: Path,
    output_weights_path: Path,
    num_models: int = 5,
    hidden_dim: int = 128,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 1e-3,
    val_split: float = 0.2,
    seed: int = 42,
    logger: logging.Logger | None = None,
) -> dict[str, float]:
    if logger is None:
        logger = setup_logger()

    if not data_path.exists():
        raise FileNotFoundError(f"Transition dataset not found at {data_path}")

    logger.info(f"Loading transition dataset from {data_path}...")
    npz_data = np.load(data_path)
    data_dict = {k: npz_data[k] for k in npz_data.files}

    n_samples = data_dict["states"].shape[0]
    logger.info(f"Loaded {n_samples} transition samples (states: {data_dict['states'].shape}).")

    train_data, val_data = split_transition_data(data_dict, val_split=val_split, seed=seed)

    logger.info(
        f"Train split: {len(train_data['states'])} samples | "
        f"Validation split: {len(val_data['states'])} samples"
    )

    sample_contexts = train_data["contexts"][:2] if "contexts" in train_data else None
    sample_feat = DeepEnsembleTransitionModel._extract_features(
        train_data["states"][:2], train_data["actions"][:2], sample_contexts
    )
    input_dim = int(sample_feat.shape[1])
    logger.info(f"Feature dimension: {input_dim} (states=10, actions={train_data['actions'].shape[1]})")

    model = DeepEnsembleTransitionModel(
        num_models=num_models,
        hidden_dim=hidden_dim,
        input_dim=input_dim,
        output_dim=22,
    )

    logger.info(f"Fitting Deep Ensemble ({num_models} MLPs, {epochs} epochs, lr={lr})...")
    avg_loss = model.fit(
        train_data,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
    )
    logger.info(f"Ensemble training completed. Final average training loss: {avg_loss:.6f}")

    # Evaluate on validation split
    val_states = val_data["states"]
    val_actions = val_data["actions"]
    val_next_states = val_data["next_states"]
    val_diag = val_data["diagnostics"]

    preds_mean, preds_std = model.predict_ensemble(val_states, val_actions, val_data.get("contexts"))

    # Next state delta: pred[:, 0:10] is delta s
    pred_next_states = val_states + preds_mean[:, :10]
    soh_mae = float(np.mean(np.abs(pred_next_states[:, 0] - val_next_states[:, 0])))
    soh_rmse = float(np.sqrt(np.mean((pred_next_states[:, 0] - val_next_states[:, 0]) ** 2)))
    res_mae = float(np.mean(np.abs(pred_next_states[:, 1] - val_next_states[:, 1])))

    # Diagnostics: pred[:, 10] is charging time
    time_mae = float(np.mean(np.abs(preds_mean[:, 10] - val_diag[:, 0])))
    temp_mae = float(np.mean(np.abs(preds_mean[:, 11] - val_diag[:, 1])))

    logger.info("=== Validation Metrics ===")
    logger.info(f"  SOH MAE:           {soh_mae:.4e} % (RMSE: {soh_rmse:.4e} %)")
    logger.info(f"  Resistance MAE:    {res_mae:.4e} Ohm")
    logger.info(f"  Charging Time MAE: {time_mae:.4f} h")
    logger.info(f"  Max Temp MAE:      {temp_mae:.4f} K")
    if "priv_obs" in val_data and val_data["priv_obs"].shape[1] == 6 and preds_mean.shape[1] >= 22:
        val_priv = val_data["priv_obs"]
        eta_mae = float(np.mean(np.abs(preds_mean[:, 16] - val_priv[:, 0])))
        sei_mae = float(np.mean(np.abs(preds_mean[:, 17] - val_priv[:, 1])))
        logger.info(f"  Plating Overpotential MAE: {eta_mae * 1e3:.4f} mV")
        logger.info(f"  SEI Thickness MAE:        {sei_mae * 1e9:.4f} nm")
    logger.info(f"  Mean Epistemic Uncertainty (SOH std): {np.mean(preds_std[:, 0]):.4e}")

    # Save weights
    output_weights_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_weights(output_weights_path)
    logger.info(f"Saved ensemble surrogate weights to {output_weights_path}")

    metrics = {
        "train_loss": avg_loss,
        "soh_mae": soh_mae,
        "soh_rmse": soh_rmse,
        "res_mae": res_mae,
        "time_mae": time_mae,
        "temp_mae": temp_mae,
    }
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train Deep Ensemble Transition Model on P2D dataset")
    parser.add_argument(
        "--data-path",
        type=str,
        default="results/transition_data/oxford_transitions_physics.npz",
        help="Path to merged transition dataset .npz",
    )
    parser.add_argument(
        "--output-weights",
        type=str,
        default="results/transition_model/oxford_ensemble_surrogate.npz",
        help="Path to save trained weights .npz",
    )
    parser.add_argument("--num-models", type=int, default=10, help="Number of ensemble members (default 10)")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Hidden dimension of MLPs (default 128)")
    parser.add_argument("--epochs", type=int, default=80, help="Number of training epochs (default 80)")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (default 64)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default 1e-3)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()
    logger = setup_logger()

    train_transition_model(
        data_path=Path(args.data_path),
        output_weights_path=Path(args.output_weights),
        num_models=args.num_models,
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        logger=logger,
    )


if __name__ == "__main__":
    main()
