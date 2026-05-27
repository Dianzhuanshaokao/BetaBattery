import pytest
import numpy as np
from rul_prediction.features import extract_early_life_features
from rul_prediction.models import RULPredictor

def test_features_and_predictor():
    # Mock data representing voltage and capacity over 50 cycles
    raw_cycle_data = {
        "Cycle": np.arange(1, 51),
        "Capacity [A.h]": 5.0 - np.arange(1, 51) * 0.005,
        "Resistance [Ohm]": 0.03 + np.arange(1, 51) * 0.0002
    }
    
    feats = extract_early_life_features(raw_cycle_data)
    assert "capacity_slope" in feats
    assert "resistance_slope" in feats
    
    # Convert dictionary values to array for prediction
    feat_array = np.array(list(feats.values()))
    X = np.random.randn(10, len(feat_array))
    y = 500 + np.random.randn(10) * 50  # cycle life labels
    
    predictor = RULPredictor(model_type="gpr")
    predictor.fit(X, y)
    
    pred_mean, pred_std = predictor.predict(feat_array.reshape(1, -1))
    assert pred_mean[0] > 0
    assert pred_std[0] > 0
