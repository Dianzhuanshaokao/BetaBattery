import numpy as np

from evaluation.replay import compare_strategy_rankings, compute_replay_consistency


def test_compute_replay_consistency_metrics():
    pred = np.array([1.0, 2.0, 3.0])
    obs = np.array([1.0, 2.5, 2.5])
    metrics = compute_replay_consistency(pred, obs)
    assert metrics["rmse"] > 0
    assert metrics["mae"] > 0


def test_compare_strategy_rankings_returns_spearman_and_top1():
    twin = {"a": 0.9, "b": 0.8, "c": 0.6}
    real = {"a": 0.88, "b": 0.7, "c": 0.4}
    out = compare_strategy_rankings(twin, real)
    assert out["spearman"] > 0.9
    assert out["same_top1"] is True
