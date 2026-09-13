import pytest
import numpy as np
from rul_prediction.features import (
    build_composite_rul_features,
    extract_early_life_features,
    extract_severson_features,
    extract_zhang_discovery_features,
)
from rul_prediction.models import RULPredictor


def test_features_and_predictor():
    raw_cycle_data = {
        "Cycle": np.arange(1, 51),
        "Capacity [A.h]": 5.0 - np.arange(1, 51) * 0.005,
        "Resistance [Ohm]": 0.03 + np.arange(1, 51) * 0.0002,
    }

    feats = extract_early_life_features(raw_cycle_data)
    assert "capacity_slope" in feats
    assert "resistance_slope" in feats

    feat_array = np.array(list(feats.values()))
    X = np.random.randn(10, len(feat_array))
    y = 500 + np.random.randn(10) * 50

    predictor = RULPredictor(model_type="gpr")
    predictor.fit(X, y)

    pred_mean, pred_std = predictor.predict(feat_array.reshape(1, -1))
    assert pred_mean[0] > 0
    assert pred_std[0] > 0


def test_severson_differential_features():
    raw_cycle_data = {
        "Cycle": np.arange(1, 101),
        "Capacity [A.h]": 1.0 - np.arange(1, 101) * 0.001,
        "Resistance [Ohm]": 0.05 + np.arange(1, 101) * 0.0001,
    }
    feats = extract_severson_features(raw_cycle_data)
    assert "log_var_delta_q" in feats
    assert "delta_r" in feats
    assert "delta_r_ratio" in feats
    assert feats["delta_r"] > 0
    assert feats["capacity_slope"] < 0


def test_zhang_discovery_features_and_composite_builder():
    state = {
        "soh": 95.0,
        "resistance_ohm": 0.035,
        "temperature_k": 300.0,
        "throughput_ah": 120.0,
        "lli_pct": 3.2,
        "lam_ne_pct": 1.5,
        "lam_pe_pct": 1.0,
        "soh_trend": -0.05,
        "resistance_trend": 0.0002,
        "uncertainty_score": 0.08,
    }
    priv = {
        "eta_plating": -0.01,
        "delta_l_sei": 1.5e-8,
        "cs_surf_ne": 12000.0,
        "cs_surf_pe": 24000.0,
        "delta_phi_e": 0.08,
        "delta_temp_core_surf": 2.5,
    }
    action = [2.0, 1.5, 0.8, 0.5]

    # Test Zhang discovery feature extraction
    z_feats = extract_zhang_discovery_features(state, priv)
    assert z_feats["plating_severity"] > 0.0  # -(-0.01) = 0.01
    assert z_feats["delta_phi_e"] == 0.08

    # Test Actor mode: 10 + 4 = 14 dims
    vec_actor = build_composite_rul_features(state, action, mode="actor")
    assert vec_actor.shape == (1, 14)

    # Test Critic mode: 10 + 6 + 4 = 20 dims
    vec_critic = build_composite_rul_features(state, action, priv_obs_features=priv, mode="critic")
    assert vec_critic.shape == (1, 20)
