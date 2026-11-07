"""SBC ranks, posterior gate, and descriptive P2D selection. No DFN values are invented."""

import json
from pathlib import Path

import numpy as np
import pytest

from calibration.joule_mj1_7d_calibration_flow import (
    assert_training_release_allowed,
    assign_holdout_split,
    flow_plan,
    sample_released_posterior,
    sbc_report,
    select_p2d_replay_draws,
    simulation_based_calibration_ranks,
)
from scripts.joule_mj1_7d_calibration_flow import main as flow_main


def test_sbc_ranks_count_samples_below_the_simulation_label():
    theta = np.zeros((1, 7))
    samples = np.array([[[-1.0] * 7, [1.0] * 7]])
    ranks = simulation_based_calibration_ranks(theta, samples)
    pilot = sbc_report(np.zeros((2, 7)), np.zeros((2, 4, 7)))
    formal_theta = np.zeros((32, 7))
    formal = sbc_report(formal_theta, np.ones((32, 2, 7)))

    assert ranks.tolist() == [[1] * 7]
    assert pilot["sbc_theta_is_simulation_label"] is True
    assert pilot["joule_parameter_truth_available"] is False
    assert pilot["calibration_claim_allowed"] is False
    assert formal["calibration_claim_allowed"] is True
    assert formal["scientific_acceptance"] is False


def test_posterior_sampling_requires_the_training_release_gate():
    class FakePosterior:
        def sample(self, shape, *, raw_observation):
            assert raw_observation.shape == (488,)
            return np.zeros((shape[0], 7))

    with pytest.raises(PermissionError, match="training_release_allowed"):
        sample_released_posterior(
            FakePosterior(),
            np.zeros(488),
            sample_count=2,
            training_manifest={"scientific_acceptance": False},
        )

    manifest = {
        "scientific_acceptance": False,
        "training_release": {
            "training_release_allowed": True,
            "scientific_acceptance": False,
        },
    }
    drawn = sample_released_posterior(
        FakePosterior(), np.zeros(488), sample_count=2, training_manifest=manifest,
    )

    assert drawn["samples_log10"].shape == (2, 7)
    assert drawn["parameter_truth_available"] is False
    assert drawn["dataset_identity"] == "joule_adapted"
    with pytest.raises(PermissionError, match="scientific_acceptance"):
        assert_training_release_allowed({
            "scientific_acceptance": True,
            "training_release": {"training_release_allowed": True, "scientific_acceptance": False},
        })


def test_holdout_and_p2d_selection_are_reproducible_and_descriptive():
    split = assign_holdout_split(list(range(8, 48)))
    samples = np.arange(20 * 7, dtype=np.float64).reshape(20, 7)
    first = select_p2d_replay_draws(samples, count=3, seed=1106)
    second = select_p2d_replay_draws(samples, count=3, seed=1106)

    assert split["train_candidate_ids"] == list(range(8, 40))
    assert split["validation_candidate_ids"] == list(range(40, 48))
    assert split["disjoint"] is True
    assert first == second
    assert first["purpose"] == "descriptive_p2d_replay"
    assert first["verdict_emitted"] is False
    with pytest.raises(ValueError, match="not enough"):
        assign_holdout_split([1, 2, 3, 4, 6, 7])


def test_flow_plan_and_unapproved_execution_stop(tmp_path):
    contract = json.loads(Path("configs/internal/joule_mj1_7d_calibration_flow.json").read_text(encoding="utf-8"))
    plan = flow_plan(contract)
    code = flow_main([
        "--config", "configs/internal/joule_mj1_7d_calibration_flow.json",
        "--output-dir", str(tmp_path / "plan"),
        "--stage", "plan",
    ])
    refused = flow_main([
        "--config", "configs/internal/joule_mj1_7d_calibration_flow.json",
        "--output-dir", str(tmp_path / "run"),
        "--stage", "sbc",
        "--execute",
        "--candidate-id", "100",
    ])

    assert contract["execution_approved"] is False
    assert plan["sbc_pilot_candidate_ids"] == [100, 101]
    assert plan["sbc_formal_candidate_ids"] == list(range(100, 132))
    assert plan["p2d_replay_formal_candidate_ids"] == [200, 201, 202]
    assert plan["calibration_claim_allowed"] is False
    assert code == 0
    assert refused == 2
    assert not (tmp_path / "run").exists()


def test_rank_cli_writes_supplied_arrays_without_execution(tmp_path):
    theta = tmp_path / "theta.npy"
    samples = tmp_path / "samples.npy"
    np.save(theta, np.zeros((2, 7)))
    np.save(samples, np.zeros((2, 3, 7)))
    code = flow_main([
        "--config", "configs/internal/joule_mj1_7d_calibration_flow.json",
        "--output-dir", str(tmp_path / "ranks"),
        "--stage", "ranks",
        "--theta", str(theta),
        "--samples", str(samples),
    ])
    report = json.loads((tmp_path / "ranks" / "sbc_ranks.json").read_text(encoding="utf-8"))

    assert code == 0
    assert report["simulation_count"] == 2
    assert report["calibration_claim_allowed"] is False
    assert report["sbc_theta_is_simulation_label"] is True
    assert report["joule_parameter_truth_available"] is False
