"""Component tests for the conditional Gaussian working-error model only."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from calibration.joule_mj1_7d_training import build_working_error_model


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/joule_mj1_7d_training.json"
EXPECTED_BLOCKS = (
    ("m_capacity", 399, "Ah"),
    ("rpt_capacity", 4, "Ah"),
    ("pulse_r_0p5c", 51, "ohm"),
    ("pulse_r_0p1c", 34, "ohm"),
)


def _block_config(name):
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return next(block for block in config["working_error"]["blocks"] if block["name"] == name)


def test_builder_constructs_frozen_488d_block_diagonal_covariance_and_factor():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    before = deepcopy(config)
    model = build_working_error_model("base", config=config)

    assert model.scenario == "base"
    assert model.amplitude_multiplier == 1.0
    assert model.dimension == 488
    assert model.covariance.shape == model.cholesky.shape == (488, 488)
    assert model.covariance.dtype == model.cholesky.dtype == np.float64
    assert np.isfinite(model.covariance).all()
    assert np.isfinite(model.cholesky).all()
    np.testing.assert_allclose(model.covariance, model.covariance.T, rtol=0, atol=1e-15)
    np.testing.assert_allclose(model.cholesky @ model.cholesky.T, model.covariance, rtol=1e-12, atol=1e-15)
    assert np.all(np.diag(model.cholesky) > 0)
    assert tuple(model.block_slices) == tuple(name for name, _, _ in EXPECTED_BLOCKS)
    assert [model.block_slices[name].stop - model.block_slices[name].start for name, _, _ in EXPECTED_BLOCKS] == [399, 4, 51, 34]
    assert config == before

    slices = [model.block_slices[name] for name, _, _ in EXPECTED_BLOCKS]
    for i, left in enumerate(slices):
        for j, right in enumerate(slices):
            if i != j:
                assert np.count_nonzero(model.covariance[left, right]) == 0

    with pytest.raises(ValueError):
        model.covariance[0, 0] = 0.0
    with pytest.raises(TypeError):
        model.block_slices["new_block"] = slice(0, 1)


def test_reference_difference_covariance_uses_the_shared_baseline_term():
    model = build_working_error_model("base")
    m = model.block_slices["m_capacity"]
    rpt = model.block_slices["rpt_capacity"]
    r05 = model.block_slices["pulse_r_0p5c"]
    r01 = model.block_slices["pulse_r_0p1c"]

    # D K D.T gives 2*a^2*(1-rho) for a target-reference pair.
    m_cfg = _block_config("m_capacity")
    expected_m = 2 * m_cfg["base_amplitude"] ** 2 * (1 - np.exp(-1 / m_cfg["cycle_length"]))
    assert model.covariance[m.start, m.start] == pytest.approx(expected_m, rel=1e-13)

    rpt_cfg = _block_config("rpt_capacity")
    expected_rpt = 2 * rpt_cfg["base_amplitude"] ** 2 * (1 - np.exp(-100 / rpt_cfg["cycle_length"]))
    assert model.covariance[rpt.start, rpt.start] == pytest.approx(expected_rpt, rel=1e-13)

    # RPT200, SOC40 minus RPT100, SOC40; nominal SOC remains an explicit kernel axis.
    r_cfg = _block_config("pulse_r_0p5c")
    amp2 = r_cfg["base_amplitude"] ** 2
    rho_cycle = np.exp(-100 / r_cfg["cycle_length"])
    assert model.covariance[r05.start, r05.start] == pytest.approx(2 * amp2 * (1 - rho_cycle), rel=1e-13)
    # Adjacent SOC contrasts share both the target and reference SOC correlation.
    rho_soc = np.exp(-2.5 / r_cfg["soc_length_percentage_points"])
    expected_adjacent = 2 * amp2 * (rho_soc - rho_cycle * rho_soc)
    assert model.covariance[r05.start, r05.start + 1] == pytest.approx(expected_adjacent, rel=1e-13)

    r01_cfg = _block_config("pulse_r_0p1c")
    expected_r01 = 2 * r01_cfg["base_amplitude"] ** 2 * (
        1 - np.exp(-100 / r01_cfg["cycle_length"])
    )
    assert model.covariance[r01.start, r01.start] == pytest.approx(expected_r01, rel=1e-13)


def test_low_base_high_scenarios_scale_covariance_by_multiplier_squared():
    low = build_working_error_model("low")
    base = build_working_error_model("base")
    high = build_working_error_model("high")

    assert (low.amplitude_multiplier, base.amplitude_multiplier, high.amplitude_multiplier) == (0.5, 1.0, 2.0)
    np.testing.assert_allclose(low.covariance, 0.25 * base.covariance, rtol=1e-13, atol=1e-18)
    np.testing.assert_allclose(high.covariance, 4.0 * base.covariance, rtol=1e-13, atol=1e-18)
    np.testing.assert_allclose(low.cholesky, 0.5 * base.cholesky, rtol=1e-13, atol=1e-18)
    np.testing.assert_allclose(high.cholesky, 2.0 * base.cholesky, rtol=1e-13, atol=1e-18)


def test_sample_requires_explicit_generator_reuses_factor_and_is_reproducible(monkeypatch):
    model = build_working_error_model("base")
    monkeypatch.setattr(np.linalg, "cholesky", lambda *_: pytest.fail("sample refactored covariance"))
    first = model.sample(np.random.default_rng(2345))
    second = model.sample(np.random.default_rng(2345))
    assert first.shape == (488,)
    assert first.dtype == np.float64
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)
    with pytest.raises(TypeError, match="Generator"):
        model.sample(None)
    with pytest.raises(ValueError, match="scenario"):
        build_working_error_model("best")


@pytest.mark.parametrize(
    ("field", "value"),
    (("jitter", 1e-10), ("select_best_scenario_by_real_residual", True)),
)
def test_builder_rejects_jitter_or_residual_based_scenario_selection(field, value):
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config["working_error"][field] = value
    with pytest.raises(ValueError, match="working_error"):
        build_working_error_model("base", config=config)


def test_cholesky_failure_is_propagated_without_jitter_or_fallback(monkeypatch):
    def fail(_):
        raise np.linalg.LinAlgError("registered factorization failure")

    monkeypatch.setattr(np.linalg, "cholesky", fail)
    with pytest.raises(np.linalg.LinAlgError, match="registered factorization failure"):
        build_working_error_model("base")


def test_metadata_identifies_working_discrepancy_not_calibrated_measurement_noise():
    model = build_working_error_model("base")
    assert model.working_model_defined is True
    assert model.distribution == "gaussian"
    assert "not_calibrated_sensor_noise" in model.interpretation
    assert model.cross_block_independence_assumed is True
    assert model.jitter == 0.0
    assert np.all(model.mean == 0.0)
    assert model.measurement_error_calibrated is False
    assert model.uncertainty_propagated is False
    assert model.likelihood_defined is False
    assert model.parameter_truth_available is False
    assert model.verdict_emitted is False
    assert model.source_matched is False
    assert model.dataset_ready_for_training is False
    assert model.network_implemented is False
    assert model.trainer_implemented is False
    assert model.training_authorized is False
    assert model.posterior_execution_authorized is False
