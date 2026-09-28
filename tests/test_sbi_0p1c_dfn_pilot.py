import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from calibration.sbi_0p1c_dfn_pilot import (
    ForwardModelFailure, build_experiment, combine_steps, draw_candidates, protocol_spec, run_pilot,
)
from calibration.sbi_0p1c_observation import load_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "configs/sbi_0p1c.json")
PILOT = json.loads((ROOT / "configs/sbi_0p1c_pilot.json").read_text())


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
