from twin.posterior import TwinEstimator


def test_twin_estimator_predict_update_cycle_reduces_std_with_observation():
    feature_names = ["soh", "temperature_k"]
    estimator = TwinEstimator(
        feature_names=feature_names,
        process_noise={"soh": 0.2, "temperature_k": 0.2},
        posterior_std_floor=1e-4,
        rng_seed=0,
    )
    belief = estimator.initialize(initial_mean={"soh": 100.0, "temperature_k": 298.15})
    pred = estimator.predict(belief, {"soh": 99.0, "temperature_k": 300.0})
    post = estimator.update(pred, {"soh": 99.2, "temperature_k": 299.8})

    assert post.mean["soh"] < 100.0
    assert post.std["soh"] <= pred.std["soh"]


def test_residual_model_load_from_stage_a_json(tmp_path):
    import json
    from twin.posterior import ResidualModel, TwinEstimator

    residual_file = tmp_path / "residual_bias.json"
    stage_a_output = {
        "feature_names": ["soh_pct", "lli_pct", "lam_ne_pct", "lam_pe_pct"],
        "mean_bias": {"soh_pct": 1.25, "lli_pct": -0.15, "lam_ne_pct": 0.3, "lam_pe_pct": 0.4},
        "std_bias": {"soh_pct": 0.2, "lli_pct": 0.05, "lam_ne_pct": 0.1, "lam_pe_pct": 0.1},
    }
    with open(residual_file, "w") as f:
        json.dump(stage_a_output, f)

    res_model = ResidualModel.load_from_json(residual_file, alpha=0.2)
    assert res_model.feature_names == ["soh_pct", "lli_pct", "lam_ne_pct", "lam_pe_pct"]
    assert res_model.bias["soh_pct"] == 1.25

    # Applying bias should shift prediction
    predicted = {"soh_pct": 90.0, "lli_pct": 2.0, "lam_ne_pct": 3.0, "lam_pe_pct": 2.5}
    corrected = res_model.apply(predicted)
    assert corrected["soh_pct"] == 91.25
    assert corrected["lli_pct"] == 1.85

    # Test integration with TwinEstimator
    estimator = TwinEstimator(
        feature_names=["soh_pct", "lli_pct"],
        process_noise={"soh_pct": 0.1, "lli_pct": 0.1},
        residual_model=res_model,
    )
    belief = estimator.initialize(initial_mean={"soh_pct": 95.0, "lli_pct": 1.0})
    # Predict with proposed next mean: corrected = proposed + bias
    next_pred = estimator.predict(belief, proposed_next_mean={"soh_pct": 92.0, "lli_pct": 1.5})
    assert next_pred.mean["soh_pct"] == 93.25
