import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from calibration.sbi_0p1c_simulation import (
    ForwardModelFailure, build_experiment, combine_steps, draw_candidates, protocol_spec, run_pilot,
)
from calibration.sbi_0p1c_observation import load_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "configs/internal/sbi_0p1c.json")
PILOT = json.loads((ROOT / "configs/internal/sbi_0p1c_pilot.json").read_text())


def test_64_original_candidates_are_reproducible_and_within_author_bounds():
    theta = draw_candidates(CONFIG, PILOT)
    assert theta.shape == (64, 11)
    assert np.array_equal(theta, draw_candidates(CONFIG, PILOT))
    low = np.array([p["low"] for p in CONFIG["prior"]["parameters"]])
    high = np.array([p["high"] for p in CONFIG["prior"]["parameters"]])
    assert np.all(theta >= low) and np.all(theta <= high)


def test_protocol_uses_real_01c_current_and_separate_cv_cutoff():
    spec = protocol_spec(CONFIG, PILOT)
    assert spec["current_a"] == 0.35
    assert spec["cv_cutoff_a"] == 0.175
    assert spec["voltage_v"] == 2.5
    assert spec["leg_duration_s"] == 111000


def test_installed_pybamm_can_build_both_named_events_without_solving():
    import pybamm

    experiment, cc, cv = build_experiment(pybamm, CONFIG, PILOT)
    assert cc.value == 0.35
    assert cv.value == 2.5
    assert cc.termination[0].get_event_name(cc) == "Voltage < 2.5 [V] [experiment]"
    assert cv.termination[0].get_event_name(cv) == "abs(Current [A]) < 0.175 [A] [experiment]"
    assert experiment.cycle_lengths == [2]


def test_only_shared_cc_cv_boundary_is_omitted_from_encoding_not_raw_trace():
    cc = pd.DataFrame({"time_s": [0, 10], "capacity_ah": [0, 1],
                       "voltage_v": [4.2, 2.50001], "current_a": [-0.35, -0.35]})
    cv = pd.DataFrame({"time_s": [10, 12], "capacity_ah": [1, 1.01],
                       "voltage_v": [2.5, 2.5], "current_a": [-0.35, -0.175]})
    trace, observation, omitted = combine_steps(cc, cv, CONFIG)
    assert len(trace) == 4
    assert omitted == 1
    assert observation.shape == (100, 2)
    assert observation[-1, 0] == pytest.approx(1.01 / 3.5)
    with pytest.raises(ForwardModelFailure, match="capacity continuity"):
        cv.capacity_ah += 0.1
        combine_steps(cc, cv, CONFIG)


def test_sample_failures_are_recorded_without_extra_draws_or_fake_curves(tmp_path):
    calls = []

    def runner(theta, config, pilot):
        calls.append(theta.copy())
        raise ForwardModelFailure("synthetic solver failure")

    report = run_pilot(CONFIG, PILOT, tmp_path / "run", runner=runner)
    assert len(calls) == 64
    assert report["attempted_count"] == 64
    assert report["completed_count"] == 0
    assert report["failed_count"] == 64
    assert not report["training_started"]
    assert not list((tmp_path / "run").rglob("observation_qv.npy"))
    assert "ForwardModelFailure" in (tmp_path / "run/sample_000/traceback.txt").read_text()


def test_configuration_error_stops_remaining_candidates(tmp_path):
    def runner(*args):
        raise KeyError("missing model key")

    report = run_pilot(CONFIG, PILOT, tmp_path / "run", runner=runner)
    assert report["status"] == "aborted_configuration_error"
    assert report["attempted_count"] == 1
    assert report["not_attempted_count"] == 63
    assert (tmp_path / "run/sample_000/traceback.txt").exists()


def test_physical_prior_is_used_by_the_forward_entry_and_requires_its_own_budget():
    from calibration.sbi_0p1c_prior import domain_diagnostics, sample_prior

    config = load_config(ROOT / "configs/sbi_0p1c_prior.json")
    budget = dict(PILOT, approved=False, candidate_count=8, max_proposals=4096)
    with pytest.raises(ValueError, match="approved"):
        draw_candidates(config, budget)
    budget["approved"] = True  # Synthetic sampler test only; no forward runner.
    candidates = draw_candidates(config, budget)
    assert np.array_equal(candidates, sample_prior(config, 8, seed=0, max_proposals=4096)[0])
    assert domain_diagnostics(candidates, config)["valid"].all()


def test_pilot_publication_failure_cleans_staging_and_allows_retry(tmp_path, monkeypatch):
    original = np.save

    def fail(*args, **kwargs):
        raise OSError("synthetic write failure")

    monkeypatch.setattr(np, "save", fail)
    with pytest.raises(OSError, match="synthetic write failure"):
        run_pilot(CONFIG, dict(PILOT, candidate_count=1), tmp_path / "run")
    assert not (tmp_path / "run").exists()
    assert not list(tmp_path.glob(".*staging*"))
    monkeypatch.setattr(np, "save", original)

    def failed_forward(*args):
        raise ForwardModelFailure("synthetic failure, no solve")

    report = run_pilot(CONFIG, dict(PILOT, candidate_count=1), tmp_path / "run", runner=failed_forward)
    assert report["failed_count"] == 1


def test_trace_diagnostics_use_signed_project_current_without_filtering_or_mutation():
    from calibration.sbi_0p1c_simulation import trace_diagnostics

    trace = pd.DataFrame({"phase": ["cc", "cc", "cv", "cv"],
                          "time_s": [0, 3600, 3600, 3602],
                          "capacity_ah": [0, 0.35, 0.35, 0.3501],
                          "voltage_v": [4.21, 2.50001, 2.5, 2.5],
                          "current_a": [-0.35, -0.35, 0.25, -0.175]})
    before = trace.copy(deep=True)
    report = trace_diagnostics(trace, CONFIG)
    assert report["initial_loaded_voltage_v"] == 4.21
    assert report["initial_loaded_voltage_above_upper_limit"] is True
    assert report["sampled_charging_current_count"] == 1
    assert report["cv_initial_project_current_a"] == 0.25
    assert report["cv_duration_s"] == 2
    signed = (0.35 * 3600 - (0.25 - 0.175) * 2 / 2) / 3600
    assert report["signed_discharge_current_integral_ah"] == pytest.approx(signed)
    assert report["current_integral_minus_capacity_state_ah"] == pytest.approx(signed - 0.3501)
    pd.testing.assert_frame_equal(trace, before)


def test_trace_diagnostics_agree_with_known_constant_discharge_charge():
    from calibration.sbi_0p1c_simulation import trace_diagnostics

    trace = pd.DataFrame({"phase": ["cc", "cc", "cv", "cv"],
                          "time_s": [0, 3600, 3600, 7200],
                          "capacity_ah": [0, 0.35, 0.35, 0.6125],
                          "voltage_v": [4.0, 2.5, 2.5, 2.5],
                          "current_a": [-0.35, -0.35, -0.35, -0.175]})
    report = trace_diagnostics(trace, CONFIG)
    assert report["signed_discharge_current_integral_ah"] == pytest.approx(0.6125)
    assert report["current_integral_minus_capacity_state_ah"] == pytest.approx(0, abs=1e-15)
    assert report["sampled_charging_current_count"] == 0


def test_registered_physical_pilot_freezes_the_confirmed_32_candidates_and_protocol():
    import hashlib

    pilot = json.loads((ROOT / "configs/internal/sbi_0p1c_physical_pilot.json").read_text())
    config = load_config(ROOT / "configs/sbi_0p1c_prior.json")
    assert pilot["approved"] is True
    assert pilot["candidate_count"] == 32
    assert pilot["seed"] == 1
    assert pilot["max_proposals"] == 4096
    assert pilot["training_allowed"] is False and pilot["replace_failed_candidates"] is False
    assert pilot["solver"] == PILOT["solver"]
    assert pilot["output_period_s"] == PILOT["output_period_s"]
    candidates = draw_candidates(config, pilot)
    assert candidates.shape == (32, 11)
    assert pilot["candidate_coordinates_sha256"] == hashlib.sha256(candidates.astype("<f8").tobytes()).hexdigest()
    assert pilot["authorization"]["user_confirmation"] == "确认推进"


@pytest.fixture
def fixed_design():
    import hashlib
    from calibration.sbi_0p1c_prior import sample_prior

    config = load_config(ROOT / "configs/sbi_0p1c_prior.json")
    coordinates = sample_prior(config, 12, seed=12, max_proposals=4096)[0][::-1].copy()
    pilot = dict(PILOT, sampling="fixed_diagnostic_design", candidate_count=12,
                 candidate_coordinates=coordinates.tolist(), seed=12,
                 candidate_coordinates_sha256=hashlib.sha256(coordinates.astype("<f8").tobytes()).hexdigest())
    return config, pilot, coordinates


def test_fixed_design_uses_exact_ordered_coordinates_without_prior_resampling(fixed_design, monkeypatch):
    import calibration.sbi_0p1c_simulation as module

    config, pilot, expected = fixed_design
    monkeypatch.setattr(module, "sample_prior", lambda *a, **k: pytest.fail("fixed design was resampled"))
    result = draw_candidates(config, pilot)
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == np.float64


@pytest.mark.parametrize("invalid", ["count", "shape", "nonfinite", "box", "ocv"])
def test_fixed_design_rejects_invalid_coordinates_before_any_forward(fixed_design, invalid):
    config, pilot, coordinates = fixed_design
    if invalid == "count":
        pilot["candidate_count"] = 11
    elif invalid == "shape":
        coordinates = coordinates[:, :10]
    elif invalid == "nonfinite":
        coordinates[0, 0] = np.nan
    elif invalid == "box":
        coordinates[0, 7] = .9
    else:
        coordinates[0, 10] = 0
    pilot["candidate_coordinates"] = coordinates.tolist()
    with pytest.raises(ValueError, match="fixed diagnostic"):
        draw_candidates(config, pilot)


def test_fixed_design_budget_runs_each_candidate_once_and_preserves_failures(fixed_design, tmp_path):
    config, pilot, expected = fixed_design
    calls = []

    def failed_forward(coordinates, *args):
        calls.append(coordinates.copy())
        raise ForwardModelFailure("synthetic failure, no solve")

    report = run_pilot(config, pilot, tmp_path / "run", runner=failed_forward)
    np.testing.assert_array_equal(calls, expected)
    np.testing.assert_array_equal(np.load(tmp_path / "run/candidates_11.npy"), expected)
    assert report["attempted_count"] == report["failed_count"] == 12
    assert not list((tmp_path / "run").rglob("observation_qv.npy"))
    assert len(list((tmp_path / "run").rglob("traceback.txt"))) == 12
    assert report["training_started"] is False


def test_fixed_design_still_requires_diagnostic_only_approval(fixed_design):
    config, pilot, _ = fixed_design
    pilot["approved"] = False
    with pytest.raises(ValueError, match="approved"):
        draw_candidates(config, pilot)


def test_fixed_design_rejects_valid_but_unapproved_coordinate_drift(fixed_design):
    config, pilot, coordinates = fixed_design
    coordinates[0, 4] += .001
    pilot["candidate_coordinates"] = coordinates.tolist()
    with pytest.raises(ValueError, match="fixed diagnostic coordinates hash"):
        draw_candidates(config, pilot)
