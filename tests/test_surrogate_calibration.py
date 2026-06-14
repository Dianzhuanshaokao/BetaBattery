import numpy as np

from calibration.run_surrogate_calibration import (
    build_feasible_proposal_spec,
    optimize_parameters_against_surrogate,
    theta_to_parameter_dict,
    train_forward_surrogate,
)


def test_theta_to_parameter_dict_decodes_log_and_linear_values():
    spec = [
        {"name": "log_param", "transform": "log10"},
        {"name": "linear_param", "transform": "linear"},
    ]

    params = theta_to_parameter_dict(np.array([-2.0, 3.0]), spec)

    assert params["log_param"] == 0.01
    assert params["linear_param"] == 3.0


def test_build_feasible_proposal_spec_uses_existing_theta_quantiles_without_exceeding_bounds():
    spec = [
        {"name": "p0", "transform": "linear", "bounds": [0.0, 10.0]},
        {"name": "p1", "transform": "linear", "bounds": [-5.0, 5.0]},
    ]
    theta = np.array(
        [
            [2.0, -1.0],
            [3.0, 0.0],
            [4.0, 1.0],
            [5.0, 2.0],
        ],
        dtype=float,
    )

    proposal = build_feasible_proposal_spec(spec, theta, q_low=0.25, q_high=0.75, margin=0.5)

    assert proposal[0]["bounds"][0] > spec[0]["bounds"][0]
    assert proposal[0]["bounds"][1] < spec[0]["bounds"][1]
    assert proposal[1]["bounds"][0] >= spec[1]["bounds"][0]
    assert proposal[1]["bounds"][1] <= spec[1]["bounds"][1]
    assert spec[0]["bounds"] == [0.0, 10.0]


def test_surrogate_train_and_inverse_optimization_smoke():
    spec = [
        {"name": "p0", "transform": "linear", "bounds": [0.0, 1.0]},
        {"name": "p1", "transform": "linear", "bounds": [0.0, 1.0]},
    ]
    theta_train = np.array(
        [
            [0.1, 0.1],
            [0.9, 0.1],
            [0.1, 0.9],
            [0.9, 0.9],
        ],
        dtype=float,
    )
    # One checkpoint, eight features. Only first five features are used by the loss.
    x_train = np.array(
        [
            [90.0, 0.020, 1.0, 2.0, 3.0, 3.7, -2.0, 1.0],
            [95.0, 0.025, 2.0, 3.0, 4.0, 3.7, -2.0, 1.0],
            [92.0, 0.030, 3.0, 4.0, 5.0, 3.7, -2.0, 1.0],
            [97.0, 0.035, 4.0, 5.0, 6.0, 3.7, -2.0, 1.0],
        ],
        dtype=float,
    )

    model, stats, _ = train_forward_surrogate(theta_train, x_train, epochs=5, lr=1e-2, hidden=8)
    theta_pred, loss = optimize_parameters_against_surrogate(
        model=model,
        stats=stats,
        spec=spec,
        x_obs=x_train[0],
        checkpoints=[1],
        steps=3,
        lr=1e-2,
    )

    assert theta_pred.shape == (2,)
    assert np.isfinite(loss)
