from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from twin.posterior import ResidualModel, TwinBeliefState, TwinEstimator


P2D_STATE_KEYS = [
    "soh",
    "resistance_ohm",
    "temperature_k",
    "throughput_ah",
    "lli_pct",
    "lam_ne_pct",
    "lam_pe_pct",
    "soh_trend",
    "resistance_trend",
]
FEATURE_NAMES = [*P2D_STATE_KEYS, "uncertainty_score"]

UNCERTAINTY_SCALES = {
    "soh": 12.0,
    "resistance_ohm": 0.04,
    "temperature_k": 8.0,
    "throughput_ah": 500.0,
    "lli_pct": 8.0,
    "lam_ne_pct": 6.0,
    "lam_pe_pct": 5.0,
    "soh_trend": 0.05,
    "resistance_trend": 0.002,
}


def _make_process_noise() -> dict[str, float]:
    return {
        "soh": 0.4,
        "resistance_ohm": 0.001,
        "temperature_k": 0.25,
        "throughput_ah": 0.05,
        "lli_pct": 0.2,
        "lam_ne_pct": 0.2,
        "lam_pe_pct": 0.2,
        "soh_trend": 0.05,
        "resistance_trend": 0.0001,
        "uncertainty_score": 0.0,
    }


def _make_initial_mean() -> dict[str, float]:
    return {
        "soh": 98.0,
        "resistance_ohm": 0.042,
        "temperature_k": 298.15,
        "throughput_ah": 150.0,
        "lli_pct": 2.0,
        "lam_ne_pct": 1.2,
        "lam_pe_pct": 0.8,
        "soh_trend": -0.02,
        "resistance_trend": 0.00005,
        "uncertainty_score": 0.0,
    }


def _make_initial_std() -> dict[str, float]:
    return {
        "soh": 0.6,
        "resistance_ohm": 0.002,
        "temperature_k": 0.4,
        "throughput_ah": 2.0,
        "lli_pct": 0.4,
        "lam_ne_pct": 0.3,
        "lam_pe_pct": 0.25,
        "soh_trend": 0.01,
        "resistance_trend": 0.00005,
        "uncertainty_score": 0.0,
    }


def _make_estimator(seed: int = 42, n_particles: int = 256) -> TwinEstimator:
    return TwinEstimator(
        feature_names=FEATURE_NAMES,
        process_noise=_make_process_noise(),
        posterior_std_floor=1e-4,
        rng_seed=seed,
        n_particles=n_particles,
        ess_threshold_ratio=0.5,
        uncertainty_scales=UNCERTAINTY_SCALES,
        uncertainty_scales_version="joule_p2d_train_q95_q05_test_v1",
    )


def test_initialize_seed_reproducibility_and_rms_uncertainty_score() -> None:
    est_a = _make_estimator(seed=123)
    est_b = _make_estimator(seed=123)
    est_c = _make_estimator(seed=999)

    b_a = est_a.initialize(_make_initial_mean(), _make_initial_std())
    b_b = est_b.initialize(_make_initial_mean(), _make_initial_std())
    b_c = est_c.initialize(_make_initial_mean(), _make_initial_std())

    assert b_a.particles is not None and b_a.weights is not None
    assert b_a.particles.shape == (256, 9)
    assert np.allclose(b_a.weights.sum(), 1.0)
    assert np.array_equal(b_a.particles, b_b.particles)
    assert b_a.mean == b_b.mean
    assert b_a.std == b_b.std
    assert not np.array_equal(b_a.particles, b_c.particles)

    # Monotonic channels remain non-negative at initialization.
    for key in ("lli_pct", "lam_ne_pct", "lam_pe_pct", "throughput_ah"):
        idx = list(b_a.state_feature_names).index(key)
        assert np.all(b_a.particles[:, idx] >= 0.0)

    expected_rms = float(
        np.sqrt(np.mean([(b_a.std[k] / UNCERTAINTY_SCALES[k]) ** 2 for k in P2D_STATE_KEYS]))
    )
    assert b_a.mean["uncertainty_score"] == pytest.approx(expected_rms, rel=1e-6)
    assert b_a.lineage["rng_seed"] == 123
    assert b_a.lineage["uncertainty_scales_version"] == "joule_p2d_train_q95_q05_test_v1"

    with pytest.raises(ValueError, match="uncertainty_scales"):
        TwinEstimator(
            feature_names=FEATURE_NAMES,
            process_noise=_make_process_noise(),
            uncertainty_scales={**UNCERTAINTY_SCALES, "soh": 0.0},
        )


def test_predict_propagates_non_negative_lli_lam_and_widens_std() -> None:
    est = _make_estimator(seed=7)
    belief = est.initialize(_make_initial_mean(), _make_initial_std())

    # Propose negative LLI/LAM deltas that a buggy surrogate might emit.
    proposed = dict(belief.mean)
    proposed["soh"] -= 0.15
    proposed["throughput_ah"] += 3.5
    proposed["lli_pct"] -= 0.8
    proposed["lam_ne_pct"] -= 0.4
    proposed["lam_pe_pct"] -= 0.3

    propagated = est.predict(belief, proposed)
    assert propagated.step_count == belief.step_count + 1
    assert propagated.mean["lli_pct"] >= belief.mean["lli_pct"]
    assert propagated.mean["lam_ne_pct"] >= belief.mean["lam_ne_pct"]
    assert propagated.mean["lam_pe_pct"] >= belief.mean["lam_pe_pct"]
    assert propagated.mean["soh"] < belief.mean["soh"]
    assert propagated.mean["throughput_ah"] > belief.mean["throughput_ah"]

    for key in P2D_STATE_KEYS:
        assert propagated.std[key] > belief.std[key]
    assert propagated.mean["uncertainty_score"] > belief.mean["uncertainty_score"]


def test_update_rejects_surrogate_and_unspecified_sources_without_narrowing_std() -> None:
    est = _make_estimator(seed=11)
    belief = est.initialize(_make_initial_mean(), _make_initial_std())
    pred = est.predict(belief, _make_initial_mean())
    std_before = dict(pred.std)
    residual_before = dict(est.residual_model.bias)

    with pytest.raises(ValueError, match="observation_source"):
        est.update(pred, {"soh": 97.5}, observation_source="surrogate")
    with pytest.raises(ValueError, match="observation_source"):
        est.update(pred, {"soh": 97.5})
    with pytest.raises(ValueError, match="source"):
        est.residual_model.update(pred.mean, {"soh": 97.5}, source="surrogate")

    assert pred.std == std_before
    assert est.residual_model.bias == residual_before


def test_real_rpt_particle_likelihood_partial_mask_and_ess_resampling() -> None:
    est = _make_estimator(seed=21, n_particles=512)
    init_mean = _make_initial_mean()
    init_std = _make_initial_std()
    init_std["soh"] = 1.5
    init_std["lli_pct"] = 0.8
    belief = est.initialize(init_mean, init_std)

    obs = {
        "soh": 96.4,
        "resistance_ohm": 0.0445,
        "lli_pct": 2.9,
        "temperature_k": float("nan"),  # ignored via partial observation mask
    }
    obs_std = {"soh": 0.2, "resistance_ohm": 0.0005, "lli_pct": 0.15}

    updated = est.update(
        belief,
        obs,
        observation_source="real_rpt",
        observation_std=obs_std,
    )
    assert updated.rpt_count == 1
    assert len(updated.ess_history) == 1
    assert updated.ess_history[0] < 0.5 * est.n_particles
    assert updated.lineage["resample_count"] >= 1
    assert updated.lineage["last_update_source"] == "real_rpt"
    # After resampling weights are reset uniformly.
    assert np.allclose(updated.weights, 1.0 / est.n_particles)

    # Observed channels move toward measurement and sharpen posterior std.
    assert abs(updated.mean["soh"] - obs["soh"]) < abs(belief.mean["soh"] - obs["soh"])
    assert abs(updated.mean["lli_pct"] - obs["lli_pct"]) < abs(belief.mean["lli_pct"] - obs["lli_pct"])
    assert updated.std["soh"] < belief.std["soh"]
    assert updated.std["lli_pct"] < belief.std["lli_pct"]

    # Empty real observation with no finite state channels raises cleanly.
    with pytest.raises(ValueError, match="observed"):
        est.update(belief, {"temperature_k": float("nan")}, observation_source="real_rpt")


def test_monotonic_rpt_anchor_clamping_and_residual_source_tracking() -> None:
    est = _make_estimator(seed=33, n_particles=512)
    belief = est.initialize(_make_initial_mean(), _make_initial_std())

    # First RPT establishes anchors higher than initial guesses.
    rpt1 = est.update(
        belief,
        {"lli_pct": 4.2, "lam_ne_pct": 2.4, "lam_pe_pct": 1.6, "soh": 95.0},
        observation_source="real_rpt",
        observation_std={"lli_pct": 0.1, "lam_ne_pct": 0.1, "lam_pe_pct": 0.1, "soh": 0.2},
    )
    assert rpt1.anchors["lli_pct"] >= 4.0
    assert est.residual_model.last_update_source == "real_rpt"
    assert est.residual_model.update_counts_by_source["real_rpt"] == 1

    # Propagate forward, then inject a noisy second RPT below previous anchors.
    pred = est.predict(rpt1, rpt1.mean)
    rpt2 = est.update(
        pred,
        {"lli_pct": 3.8, "lam_ne_pct": 2.0, "lam_pe_pct": 1.3, "soh": 94.5},
        observation_source="real_rpt",
        observation_std={"lli_pct": 0.1, "lam_ne_pct": 0.1, "lam_pe_pct": 0.1, "soh": 0.2},
    )
    assert rpt2.mean["lli_pct"] >= rpt1.anchors["lli_pct"]
    assert rpt2.mean["lam_ne_pct"] >= rpt1.anchors["lam_ne_pct"]
    assert rpt2.mean["lam_pe_pct"] >= rpt1.anchors["lam_pe_pct"]
    assert rpt2.anchors["lli_pct"] >= rpt1.anchors["lli_pct"]
    assert rpt2.anchors["lam_ne_pct"] >= rpt1.anchors["lam_ne_pct"]
    assert rpt2.anchors["lam_pe_pct"] >= rpt1.anchors["lam_pe_pct"]


def test_serialization_roundtrip_preserves_state_and_lineage(tmp_path: Path) -> None:
    est = _make_estimator(seed=55, n_particles=256)
    b0 = est.initialize(_make_initial_mean(), _make_initial_std())
    b1 = est.predict(b0, _make_initial_mean())
    b2 = est.update(
        b1,
        {"soh": 97.6, "lli_pct": 2.3},
        observation_source="real_p2d_anchor",
        observation_std={"soh": 0.2, "lli_pct": 0.1},
    )

    belief_path = tmp_path / "belief.json"
    belief_path.write_text(json.dumps(b2.to_dict()), encoding="utf-8")
    loaded_belief = TwinBeliefState.from_dict(json.loads(belief_path.read_text(encoding="utf-8")))

    assert loaded_belief.mean == pytest.approx(b2.mean)
    assert loaded_belief.std == pytest.approx(b2.std)
    assert loaded_belief.anchors == pytest.approx(b2.anchors)
    assert np.allclose(loaded_belief.particles, b2.particles)
    assert np.allclose(loaded_belief.weights, b2.weights)
    assert loaded_belief.lineage == b2.lineage

    est_path = tmp_path / "estimator.json"
    est_path.write_text(json.dumps(est.to_dict()), encoding="utf-8")
    loaded_est = TwinEstimator.from_dict(json.loads(est_path.read_text(encoding="utf-8")))

    assert loaded_est.rng_seed == est.rng_seed
    assert loaded_est.uncertainty_scales == pytest.approx(UNCERTAINTY_SCALES)
    assert loaded_est.uncertainty_scales_version == est.uncertainty_scales_version
    assert loaded_est.residual_model.update_counts_by_source == {"real_p2d_anchor": 1}

    sample_orig = est.sample_episode_context(b2)
    sample_loaded = loaded_est.sample_episode_context(loaded_belief)
    assert sample_orig == pytest.approx(sample_loaded)


def test_real_rpt_particle_likelihood_matches_conjugate_gaussian_without_rejuvenation() -> None:
    est = _make_estimator(seed=101, n_particles=2048)
    init_mean = _make_initial_mean()
    init_std = _make_initial_std()
    init_std["soh"] = 1.0
    belief = est.initialize(init_mean, init_std)

    obs_soh = 98.5  # +0.5 sigma away from 98.0 -> well inside particle hull, no rejuvenation
    obs_sigma = 0.5
    updated = est.update(
        belief,
        {"soh": obs_soh},
        observation_source="real_rpt",
        observation_std={"soh": obs_sigma},
    )
    assert updated.lineage["rejuvenated"] is False
    # Exact conjugate Gaussian posterior: var_post = 1 / (1/1.0^2 + 1/0.5^2) = 0.2
    expected_var = 1.0 / (1.0 / (1.0**2) + 1.0 / (obs_sigma**2))
    expected_mean = expected_var * (init_mean["soh"] / (1.0**2) + obs_soh / (obs_sigma**2))
    expected_std = float(np.sqrt(expected_var))
    assert updated.mean["soh"] == pytest.approx(expected_mean, abs=0.05)
    assert updated.std["soh"] == pytest.approx(expected_std, abs=0.05)
    # Unobserved LLI should remain close to initial mean/std.
    assert updated.mean["lli_pct"] == pytest.approx(belief.mean["lli_pct"], abs=0.05)
