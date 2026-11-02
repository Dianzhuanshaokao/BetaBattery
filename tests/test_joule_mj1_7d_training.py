"""Component tests for working-error and network-coordinate interfaces only."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest

from calibration import joule_mj1_7d_training as training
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
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    model = build_working_error_model("base", config=config)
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
    assert model.network_implemented is config["network_recipe"]["implemented"]
    assert model.trainer_implemented is False
    assert model.training_authorized is False
    assert model.posterior_execution_authorized is False


def test_math_builder_passes_through_posterior_authorization_metadata_without_gating():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config["posterior_execution_authorized"] = True

    model = build_working_error_model("base", config=config)

    assert model.posterior_execution_authorized is True


def test_whiten_difference_observation_solves_with_reusable_base_factor_without_mutating_input():
    factor = np.eye(488, dtype=np.float64)
    factor[1, 0] = 0.25
    factor[7, 4] = -0.1
    vector = np.linspace(-2.0, 3.0, 488, dtype=np.float64)
    batch = np.stack((vector, vector * 0.5))
    original = batch.copy()

    whitened = training.whiten_difference_observation(batch, base_cholesky=factor)
    expected = np.linalg.solve(factor, batch.T).T

    assert whitened.shape == batch.shape
    assert whitened.dtype == np.float32
    np.testing.assert_allclose(whitened, expected.astype(np.float32), rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(batch, original)
    single = training.whiten_difference_observation(vector, base_cholesky=factor)
    assert single.shape == (488,)
    assert single.dtype == np.float32
    np.testing.assert_allclose(single, np.linalg.solve(factor, vector).astype(np.float32), rtol=1e-6, atol=1e-7)


def test_whitening_builds_base_factor_by_default_and_reuses_explicit_factor(monkeypatch):
    factor = np.diag(np.linspace(0.5, 1.5, 488))
    calls = []

    class Model:
        cholesky = factor

    def build(scenario):
        calls.append(scenario)
        return Model()

    monkeypatch.setattr(training, "build_working_error_model", build)
    values = np.ones(488, dtype=np.float64)
    default = training.whiten_difference_observation(values)
    assert calls == ["base"]
    np.testing.assert_allclose(default, (values / np.diag(factor)).astype(np.float32))

    calls.clear()
    first = training.whiten_difference_observation(values, base_cholesky=factor)
    second = training.whiten_difference_observation(values * 2, base_cholesky=factor)
    assert calls == []
    np.testing.assert_allclose(second, 2 * first)


@pytest.mark.parametrize(
    "values",
    [
        np.full(488, np.nan),
        np.full(488, np.inf),
        np.ma.array(np.ones(488), mask=np.arange(488) == 12),
        np.ones((2, 487)),
        np.ones((1, 1, 488)),
    ],
)
def test_whitening_rejects_missing_nonfinite_or_wrong_axis(values):
    with pytest.raises(ValueError):
        training.whiten_difference_observation(values, base_cholesky=np.eye(488))


def test_network_builder_adapts_registered_recipe_to_shared_sbi_builder(monkeypatch):
    received = {}
    sentinel_result = object()

    def fake_generic_builder(spec):
        received.update(spec)
        return lambda theta, x: sentinel_result

    fake_module = ModuleType("calibration.sbi_0p1c_posterior")
    fake_module.build_network_builder = fake_generic_builder
    monkeypatch.setitem(sys.modules, "calibration.sbi_0p1c_posterior", fake_module)
    builder = training.build_network_builder()

    assert callable(builder)
    assert builder(np.zeros((3, 7)), np.zeros((3, 488))) is sentinel_result
    assert received == {
        "model": "nsf",
        "z_score_theta": "independent",
        "z_score_x": "none",
        "hidden_features": 128,
        "num_transforms": 5,
        "num_bins": 10,
        "embedding": {
            "kind": "fc",
            "input_dim": 488,
            "output_dim": 64,
            "num_layers": 2,
            "num_hiddens": 128,
        },
    }

    with pytest.raises(ValueError, match="theta input"):
        builder(np.zeros((3, 11)), np.zeros((3, 488)))
    with pytest.raises(ValueError, match="x input"):
        builder(np.zeros((3, 7)), np.zeros((3, 506)))
    with pytest.raises(ValueError, match="same batch size"):
        builder(np.zeros((3, 7)), np.zeros((2, 488)))


def test_network_builder_rejects_unapproved_recipe_before_generic_builder(monkeypatch):
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config["network_recipe"]["approved"] = False
    fake_module = ModuleType("calibration.sbi_0p1c_posterior")
    fake_module.build_network_builder = lambda *_: pytest.fail(
        "unapproved recipe reached the estimator builder"
    )
    monkeypatch.setitem(sys.modules, "calibration.sbi_0p1c_posterior", fake_module)
    with pytest.raises(ValueError, match="network recipe"):
        training.build_network_builder(config)
