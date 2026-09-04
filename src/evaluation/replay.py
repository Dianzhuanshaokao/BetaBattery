from __future__ import annotations

import numpy as np


def compute_replay_consistency(predicted: np.ndarray, observed: np.ndarray) -> dict[str, float]:
    predicted = np.asarray(predicted, dtype=float)
    observed = np.asarray(observed, dtype=float)
    if predicted.shape != observed.shape:
        raise ValueError("predicted and observed arrays must share shape")
    error = predicted - observed
    rmse = float(np.sqrt(np.mean(error**2)))
    mae = float(np.mean(np.abs(error)))
    bias = float(np.mean(error))
    return {"rmse": rmse, "mae": mae, "bias": bias}


def compare_strategy_rankings(twin_scores: dict[str, float], real_scores: dict[str, float]) -> dict[str, float | bool]:
    common = [name for name in twin_scores if name in real_scores]
    if len(common) < 2:
        raise ValueError("Need at least two overlapping strategies for ranking comparison")

    twin_order = sorted(common, key=lambda n: twin_scores[n], reverse=True)
    real_order = sorted(common, key=lambda n: real_scores[n], reverse=True)

    rank_twin = {name: idx for idx, name in enumerate(twin_order)}
    rank_real = {name: idx for idx, name in enumerate(real_order)}

    d2 = 0.0
    n = len(common)
    for name in common:
        d = rank_twin[name] - rank_real[name]
        d2 += d * d
    spearman = 1.0 - (6.0 * d2) / (n * (n * n - 1.0))

    return {
        "spearman": float(spearman),
        "same_top1": bool(twin_order[0] == real_order[0]),
    }
