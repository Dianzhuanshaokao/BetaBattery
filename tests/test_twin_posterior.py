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
