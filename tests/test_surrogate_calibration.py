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
    # One checkpoint, five active features: SOH, resistance, LLI, LAM_NE, LAM_PE.
    x_train = np.array(
        [
            [90.0, 0.030, 1.0, 2.0, 3.0],
            [95.0, 0.035, 2.0, 3.0, 4.0],
            [92.0, 0.040, 3.0, 4.0, 5.0],
            [97.0, 0.045, 4.0, 5.0, 6.0],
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


def test_compute_posterior_distribution_returns_valid_covariance_and_intervals(tmp_path):
    from calibration.run_surrogate_calibration import compute_posterior_distribution

    spec = [
        {"name": "p0", "transform": "linear", "bounds": [0.0, 1.0]},
        {"name": "p1", "transform": "log10", "bounds": [-4.0, -1.0]},
    ]
    theta_train = np.array(
        [
            [0.2, -3.5],
            [0.8, -3.5],
            [0.2, -1.5],
            [0.8, -1.5],
        ],
        dtype=float,
    )
    x_train = np.array(
        [
            [90.0, 0.030, 1.0, 2.0, 3.0],
            [95.0, 0.035, 2.0, 3.0, 4.0],
            [92.0, 0.040, 3.0, 4.0, 5.0],
            [97.0, 0.045, 4.0, 5.0, 6.0],
        ],
        dtype=float,
    )

    model, stats, _ = train_forward_surrogate(theta_train, x_train, epochs=5, lr=1e-2, hidden=8)
    theta_pred = np.array([0.5, -2.5], dtype=float)

    post = compute_posterior_distribution(
        model=model,
        stats=stats,
        spec=spec,
        x_obs=x_train[0],
        theta_pred=theta_pred,
        checkpoints=[1],
        n_samples=50,
    )

    assert "covariance_matrix_raw" in post
    cov = np.array(post["covariance_matrix_raw"])
    assert cov.shape == (2, 2)
    # Check symmetric
    assert np.allclose(cov, cov.T)
    # Check positive definite
    eigvals = np.linalg.eigvalsh(cov)
    assert np.all(eigvals > 0)

    # Check credible intervals ordering
    p05 = post["credible_intervals_raw"]["p05"]
    p50 = post["credible_intervals_raw"]["p50"]
    p95 = post["credible_intervals_raw"]["p95"]
    for name in ["p0", "p1"]:
        assert p05[name] <= p50[name] <= p95[name]

    # Check physical values decoding
    assert "p1" in post["posterior_mean_physical"]
    assert post["posterior_mean_physical"]["p1"] > 0


def test_compute_and_save_residual_bias_creates_valid_json(tmp_path):
    import json
    from calibration.run_surrogate_calibration import compute_and_save_residual_bias

    x_obs = np.array([98.0, 0.030, 1.0, 2.0, 1.5, 95.0, 0.040, 3.0, 5.0, 4.0])
    x_sim = np.array([97.0, 0.032, 1.2, 1.8, 1.5, 93.0, 0.043, 3.5, 4.5, 3.8])
    checkpoints = [1, 2]

    res = compute_and_save_residual_bias(
        x_obs=x_obs,
        x_sim=x_sim,
        checkpoints=checkpoints,
        output_dir=tmp_path,
    )

    out_file = tmp_path / "residual_bias.json"
    assert out_file.exists()
    with open(out_file, "r") as f:
        data = json.load(f)

    assert data["checkpoints"] == [1, 2]
    assert data["feature_names"] == ["soh_pct", "resistance_ohm", "lli_pct", "lam_ne_pct", "lam_pe_pct"]
    # SOH residuals: (98-97)=1.0, (95-93)=2.0 -> mean = 1.5
    assert np.isclose(data["mean_bias"]["soh_pct"], 1.5)
    assert np.isclose(data["checkpoint_residuals"]["1"]["soh_pct"], 1.0)
    assert np.isclose(data["checkpoint_residuals"]["2"]["soh_pct"], 2.0)


def test_update_posterior_sampling_config(tmp_path):
    import json
    from calibration.run_surrogate_calibration import update_posterior_sampling_config

    cfg_file = tmp_path / "posterior_sampling_config.json"
    initial_cfg = {
        "feature_names": ["soh", "lli_pct", "lam_ne_pct", "lam_pe_pct"],
        "process_noise": {"soh": 0.4, "lli_pct": 0.2},
    }
    with open(cfg_file, "w") as f:
        json.dump(initial_cfg, f)

    post_dist = {
        "posterior_mean_physical": {"param1": 1.5e-5},
        "posterior_mean_raw": {"param1": -4.82},
        "posterior_std_raw": {"param1": 0.15},
        "covariance_matrix_raw": [[0.0225]],
        "credible_intervals_physical": {"p05": {"param1": 1e-5}, "p95": {"param1": 2e-5}},
    }
    res_bias = {
        "std_bias": {"soh_pct": 0.35, "lli_pct": 0.18, "lam_ne_pct": 0.22, "lam_pe_pct": 0.19}
    }

    update_posterior_sampling_config(cfg_file, post_dist, res_bias)

    with open(cfg_file, "r") as f:
        updated = json.load(f)

    assert updated["process_noise"]["soh"] == 0.35
    assert updated["process_noise"]["lam_ne_pct"] == 0.22
    assert "parameter_posterior" in updated
    assert updated["parameter_posterior"]["mean_physical"]["param1"] == 1.5e-5
