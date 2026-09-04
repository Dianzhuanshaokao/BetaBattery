import numpy as np

from rul_prediction.models import ActionConditionedRULPredictor


def test_action_conditioned_rul_predictor_fit_predict():
    rng = np.random.default_rng(0)
    state = rng.normal(size=(64, 6))
    action = rng.uniform(low=[0.1, 0.1, 0.1, 0.02], high=[2.0, 1.5, 1.0, 0.2], size=(64, 4))
    y = 600 - 40 * action[:, 0] - 20 * action[:, 1] + 10 * state[:, 0]

    predictor = ActionConditionedRULPredictor(n_estimators=120, random_state=0)
    predictor.fit(state, action, y)

    mean, std = predictor.predict(state[:4], action[:4])
    assert mean.shape == (4,)
    assert std.shape == (4,)
    assert np.all(std > 0)
