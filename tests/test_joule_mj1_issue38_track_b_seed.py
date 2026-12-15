from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from identification_11d import issue38_track_b_seed as smoke
from scripts import plot_issue38_track_b_figures as figures
from scripts import joule_mj1_issue38_cell8_anchor as cell8_anchor


def test_identified_curve_and_independent_replay_provenance_names_one_fresh_solve():
    provenance = smoke._fresh_independent_replay_provenance()
    assert provenance["forward_solve_count"] == 1
    assert provenance["fresh_relative_to_optimizer_evaluations"] is True
    assert provenance["identified_curve_and_independent_replay_share_solve"] is True
    assert provenance["independent_curve_solves"] is False


def test_actual_cccv_metrics_score_only_the_common_qv_coverage():
    q_observed = np.linspace(0.0, 3.5, 100)
    v_observed = 2.5 + 0.1 * q_observed
    observed = np.column_stack((q_observed / 3.5, (v_observed - 2.5) / 1.7)).astype(np.float32)
    q_simulated = np.linspace(0.0, 3.495, 100)
    steps = [{
        "discharge_capacity_ah": q_simulated,
        "terminal_voltage_v": 2.5 + 0.1 * q_simulated,
    }]

    metrics, q_model, _v_model = cell8_anchor._actual_qv_metrics(
        steps,
        observed,
        {"nominal_capacity_ah": 3.5, "lower_voltage_v": 2.5, "upper_voltage_v": 4.2},
    )

    assert metrics["capacity_error_mAh"] == pytest.approx(-5.0)
    assert metrics["common_capacity_point_count"] == 99
    assert metrics["full_measured_capacity_covered"] is False
    assert metrics["last_common_capacity_ah"] < 3.5
    assert q_model[-1] == pytest.approx(3.495)
    assert metrics["common_qv_rmse_v"] == pytest.approx(0.0, abs=2e-8)


def test_actual_anchor_conservation_helper_uses_strict_lithium_and_exact_pore_gates():
    base = {
        "status": "completed",
        "conservation_passed": True,
        "metrics": {"capacity_error_mAh": 0.0, "common_qv_rmse_v": 0.0},
        "initial_total_lithium_residual_mol": 0.5e-12,
        "cc_to_cv_switch_total_lithium_residual_mol": -0.5e-12,
        "independent_whole_cell_total_lithium_residual_mol": 0.0,
        "initial_state_handoff_mapping_residuals_mol": {"initial_liquid_handoff_mapping_mol": 0.0},
        "raw_pore_volume_residual_m3": 0.0,
        "max_abs_all_strict_lithium_residual_mol": 1e-8,
        "per_pool_flux_closure_below_1e_12_mol": False,
    }
    assert cell8_anchor.recorder_record_conservation_passed(base) is True
    assert cell8_anchor.recorder_record_conservation_passed({
        **base, "cc_to_cv_switch_total_lithium_residual_mol": 1e-12,
    }) is False
    assert cell8_anchor.recorder_record_conservation_passed({
        **base, "raw_pore_volume_residual_m3": 1e-30,
    }) is False


def test_round0_zero_sealed_proof_uses_the_complete_observation_manifest():
    provenance = {
        "sampling": {"uses_real_cells": False, "candidate_count": 64, "retries": 0, "refills": 0},
        "sealed_cells_accessed": [],
        "test48_read": False,
    }
    observations = {
        str(cell_id): {
            "cell_id": cell_id,
            "rpt_cycle": 100,
            "artifact": f"observations/cell_{cell_id}_rpt100_qv.npy",
            "source_realpath": f"/data/LG_MJ1/observations/cell_{cell_id}/rpt_100/observation_qv.npy",
        }
        for cell_id in (55, 71, 54)
    }
    manifest = {
        "all_64_attempts_terminal_before_open": True,
        "allowed_cell_ids": [55, 71, 54],
        "sealed_cells_accessed": [],
        "test48_read": False,
        "observations": observations,
    }

    proof = cell8_anchor._validate_round0_zero_sealed_provenance(provenance, manifest)

    assert proof["round0_sac_read"] is False
    assert proof["round0_cell_8_read"] is False
    assert [item["cell_id"] for item in proof["round0_observations"]] == [55, 71, 54]
    manifest["observations"]["8"] = {
        "cell_id": 8,
        "rpt_cycle": 200,
        "artifact": "observations/cell_8_rpt200_qv.npy",
        "source_realpath": "/data/LG_MJ1/observations/cell_8/rpt_200/observation_qv.npy",
    }
    with pytest.raises(ValueError, match="only cells 55, 71 and 54"):
        cell8_anchor._validate_round0_zero_sealed_provenance(provenance, manifest)


def test_saved_actual_search_selection_prefers_m1_core_gate_candidates():
    def record(evaluation_id, start_index, capacity_error, qv_rmse):
        return {
            "evaluation_id": evaluation_id,
            "stage": f"actual_start_{start_index}_initial",
            "status": "completed_conservation_failed",
            "sampling_coordinates_11d": np.full(11, start_index, dtype=float).tolist(),
            "metrics": {"capacity_error_mAh": capacity_error, "common_qv_rmse_v": qv_rmse},
            "initial_total_lithium_residual_mol": 0.0,
            "cc_to_cv_switch_total_lithium_residual_mol": 0.0,
            "independent_whole_cell_total_lithium_residual_mol": 0.0,
            "initial_state_handoff_mapping_residuals_mol": {"initial_liquid_handoff_mapping_mol": 0.0},
            "raw_pore_volume_residual_m3": 0.0,
            "max_abs_all_strict_lithium_residual_mol": 1e-8,
        }

    records = [record(0, 0, 1.0, 0.020), record(1, 1, 6.0, 0.001), record(2, 2, 2.0, 0.030)]
    solutions = [{"start_index": i, "start_theta_11d": [float(i)] * 11} for i in range(3)]

    selected = cell8_anchor._select_saved_actual_candidates(
        evaluations=records, original_solutions=solutions
    )

    assert selected["core_conservation_candidate_count"] == 3
    assert selected["m1_and_core_conservation_candidate_count"] == 2
    assert selected["selected_candidate"]["evaluation_id"] == 0
    assert selected["selected_candidate"]["requested_aggregate_conservation_passed"] is True


@pytest.mark.parametrize("cohort", ["test48", "sac", "validation", "unknown"])
def test_preopen_guard_rejects_non_dev51_cohorts(cohort, tmp_path):
    with pytest.raises(ValueError, match="positive Dev51 allowlist"):
        smoke.guard_dev51_observation_path(tmp_path, cell_id=55, cohort=cohort)


@pytest.mark.parametrize("cell_id", [9, 13, 69, 80, 77, 21])
def test_preopen_guard_rejects_all_six_heldout_cells(cell_id, tmp_path):
    with pytest.raises(ValueError, match="held-out cell"):
        smoke.guard_dev51_observation_path(tmp_path, cell_id=cell_id)


@pytest.mark.parametrize("cell_id", [8, 48, 57, 100])
def test_preopen_guard_rejects_any_cell_outside_positive_allowlist(cell_id, tmp_path):
    with pytest.raises(ValueError, match="positive Dev51 allowlist"):
        smoke.guard_dev51_observation_path(tmp_path, cell_id=cell_id)


def test_symlink_to_forbidden_test48_path_is_rejected_before_loader_opens(tmp_path, monkeypatch):
    data_root = tmp_path / "raw"
    expected = data_root / "LG_MJ1/observations/cell_55/rpt_100/observation_qv.npy"
    expected.parent.mkdir(parents=True)
    forbidden = data_root / "test48/cell_48/rpt_100/observation_qv.npy"
    forbidden.parent.mkdir(parents=True)
    forbidden.write_bytes(b"sealed target must not be opened")
    expected.symlink_to(forbidden)

    def forbidden_loader(*args, **kwargs):
        raise AssertionError("observation loader ran before the realpath guard")

    monkeypatch.setattr(smoke, "load_observation_qv", forbidden_loader)
    with pytest.raises(ValueError, match="forbidden lineage|symlink"):
        smoke.load_dev51_observation(data_root, cell_id=55)


def test_complete_three_cell_preflight_fails_before_any_observation_loader(tmp_path, monkeypatch):
    data_root = tmp_path / "raw"
    expected = data_root / "LG_MJ1/observations/cell_54/rpt_100/observation_qv.npy"
    expected.parent.mkdir(parents=True)
    forbidden = data_root / "sac/cell_54/rpt_100/observation_qv.npy"
    forbidden.parent.mkdir(parents=True)
    forbidden.write_bytes(b"forbidden target")
    expected.symlink_to(forbidden)

    def forbidden_loader(*args, **kwargs):
        raise AssertionError("preflight must finish for the full allowlist before opening")

    monkeypatch.setattr(smoke, "load_observation_qv", forbidden_loader)
    with pytest.raises(ValueError, match="forbidden lineage|symlink"):
        smoke.preflight_dev51_rpt100_paths(data_root)


def test_deterministic_point_seed_ranking_and_closest_capacity_fallback():
    eligible_scores = [
        {"candidate_id": 0, "qv_rmse_v": 0.02, "abs_capacity_error_mah": 1.0},
        {"candidate_id": 1, "qv_rmse_v": 0.01, "abs_capacity_error_mah": 4.9},
        {"candidate_id": 2, "qv_rmse_v": 0.01, "abs_capacity_error_mah": 4.9},
        {"candidate_id": 3, "qv_rmse_v": 0.001, "abs_capacity_error_mah": 5.0},
    ]
    selected, diagnostic_only = smoke.rank_point_seed(eligible_scores)
    assert selected["candidate_id"] == 1
    assert diagnostic_only is False

    fallback_scores = [
        {"candidate_id": 5, "qv_rmse_v": 0.001, "abs_capacity_error_mah": 8.0},
        {"candidate_id": 3, "qv_rmse_v": 0.02, "abs_capacity_error_mah": 5.0},
        {"candidate_id": 2, "qv_rmse_v": 0.02, "abs_capacity_error_mah": 5.0},
    ]
    selected, diagnostic_only = smoke.rank_point_seed(fallback_scores)
    assert selected["candidate_id"] == 2
    assert diagnostic_only is True


def test_sha256_parent_chain_verifies_and_detects_a_changed_parent(tmp_path):
    parent = tmp_path / "prior.json"
    child = tmp_path / "theta.npy"
    parent.write_bytes(b"registered-prior")
    child.write_bytes(b"fixed-candidate-matrix")
    references = {
        "prior.json": hashlib.sha256(parent.read_bytes()).hexdigest(),
        "theta.npy": hashlib.sha256(child.read_bytes()).hexdigest(),
    }
    assert smoke.verify_referenced_sha256(tmp_path, references)
    parent.write_bytes(b"changed-prior")
    assert not smoke.verify_referenced_sha256(tmp_path, references)


@pytest.mark.parametrize("error_mah,expected", [(4.999, True), (5.0, False), (5.001, False), (None, False)])
def test_m1_result_is_false_at_or_above_five_milliamphours(error_mah, expected):
    assert smoke.m1_passed(error_mah) is expected


def test_fixed_attempt_ledger_requires_all_ids_and_zero_refills():
    records = [
        {
            "candidate_id": candidate_id,
            "status": "completed" if candidate_id < 60 else "forward_failed",
            "retry_count": 0,
            "refill_count": 0,
        }
        for candidate_id in range(64)
    ]
    assert smoke.validate_fixed_attempt_ledger(records)
    assert sum(record["status"] == "completed" for record in records) == 60
    assert sum(record["status"] == "forward_failed" for record in records) == 4

    records[12]["refill_count"] = 1
    assert not smoke.validate_fixed_attempt_ledger(records)
    records[12]["refill_count"] = 0
    assert not smoke.validate_fixed_attempt_ledger(records[:-1])
    records[12]["candidate_id"] = 63
    assert not smoke.validate_fixed_attempt_ledger(records)


def test_mocked_pipeline_opens_observations_after_64_terminal_attempts_and_verifies_chain(
    tmp_path, monkeypatch
):
    output = tmp_path / "results/track_b_b1_smoke"
    data_root = tmp_path / "raw"
    source_paths = {}
    observed = np.column_stack(
        (np.linspace(0.0, 1.0, 100), np.linspace(1.0, 0.0, 100))
    ).astype(np.float32)
    for cell_id in (55, 71, 54):
        path = data_root / f"LG_MJ1/observations/cell_{cell_id}/rpt_100/observation_qv.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"synthetic-source-{cell_id}".encode())
        source_paths[cell_id] = path

    solve_calls = 0
    observation_calls = 0

    def fake_run_dfn(coordinates, config, budget):
        nonlocal solve_calls
        solve_calls += 1
        trace = pd.DataFrame(
            {
                "time_s": [0.0, 2.0],
                "capacity_ah": [0.0, 3.5],
                "voltage_v": [4.2, 2.5],
                "current_a": [-0.35, -0.175],
                "phase": ["cc", "cv"],
            }
        )
        return {
            "trace": trace,
            "observation": observed.copy(),
            "diagnostics": {"endpoint_capacity_ah": 3.5, "terminations": ["event: voltage", "event: current"]},
        }

    def fake_load_observation(data_root_arg, *, cell_id, rpt_cycle=100, cohort="dev51"):
        nonlocal observation_calls
        assert solve_calls == 64, "real observations must wait for all fixed prior attempts"
        assert rpt_cycle == 100 and cohort == "dev51"
        observation_calls += 1
        return observed.copy(), source_paths[cell_id]

    monkeypatch.setattr(smoke, "run_dfn", fake_run_dfn)
    monkeypatch.setattr(smoke, "load_dev51_observation", fake_load_observation)
    summary = smoke.run_track_b1_smoke(output_dir=output, data_root=data_root)

    assert solve_calls == 67  # 64 prior attempts plus three independent M1 replays.
    assert observation_calls == 3
    assert summary["key_metrics"]["total_attempts"] == 64
    assert summary["key_metrics"]["completed_attempts"] == 64
    assert summary["key_metrics"]["sha256_chain_verified"] is True
    assert smoke._validate_parent_chain(output)
    for cell_id in ("55", "71", "54"):
        assert summary["key_metrics"]["per_cell_m1_results"][cell_id]["m1_passed"] is True
    assert (output / "summary.json").stat().st_size > 0
    assert (output / "report.md").stat().st_size > 0


def _round1_score(candidate_id, capacity_error_mAh, common_qv_rmse_mV):
    return {
        "candidate_id": candidate_id,
        "capacity_error_ah": capacity_error_mAh / 1000.0,
        "capacity_error_mAh": capacity_error_mAh,
        "abs_capacity_error_mAh": abs(capacity_error_mAh),
        "common_qv_rmse_v": common_qv_rmse_mV / 1000.0,
        "common_qv_rmse_mV": common_qv_rmse_mV,
    }


def test_round1_joint_objective_uses_registered_capacity_and_voltage_scales():
    metrics = {"capacity_delta_ah": 0.005, "voltage_rmse_v": 0.010}
    assert smoke._round1_objective(metrics) == pytest.approx(2.0)
    assert smoke._round1_objective({"capacity_delta_ah": 0.0, "voltage_rmse_v": 0.0}) == 0.0


def test_round1_start_selection_uses_three_exact_pareto_points_when_available():
    config = smoke.load_config(smoke.ROOT / "configs/sbi_0p1c_prior.json")
    bounds = np.asarray([[item["low"], item["high"]] for item in config["prior"]["parameters"]])
    theta = np.tile(bounds.mean(axis=1), (4, 1))
    theta[:, 0] += np.arange(4) * 0.1
    scores = [
        _round1_score(0, 1.0, 10.0),
        _round1_score(1, 5.0, 5.0),
        _round1_score(2, 10.0, 1.0),
        _round1_score(3, 12.0, 12.0),
    ]
    selected = smoke._round1_select_dispersed_starts(theta, scores, bounds=bounds)
    assert {item["candidate_id"] for item in selected} == {0, 1, 2}
    assert all(item["pareto_front_member"] for item in selected)
    assert all(item["start_selection_basis"] == "exact_capacity_vs_qv_pareto_front" for item in selected)


def test_figure5_selected_solution_uses_selected_start_index_and_checks_metadata():
    selected_theta = np.linspace(0.0, 1.0, 11)
    other_theta = np.linspace(1.0, 2.0, 11)
    result = {
        "multi_start_optimizer": {
            "selected_start_index": 2,
            "selected_theta_11d": selected_theta.tolist(),
            "selected_optimizer_objective_J": 2.0,
            "solutions": [
                {"start_index": 1, "final_theta_11d": other_theta.tolist(), "final_objective_J": 1.0},
                {"start_index": 2, "final_theta_11d": selected_theta.tolist(), "final_objective_J": 2.0},
            ],
        }
    }
    solution, theta = figures._selected_start_solution(result)
    assert solution["start_index"] == 2
    np.testing.assert_array_equal(theta, selected_theta)

    result["multi_start_optimizer"]["selected_theta_11d"] = other_theta.tolist()
    with pytest.raises(ValueError, match="coordinates disagree"):
        figures._selected_start_solution(result)


def test_round1_sparse_front_retains_front_and_uses_registered_near_front_fallback():
    config = smoke.load_config(smoke.ROOT / "configs/sbi_0p1c_prior.json")
    bounds = np.asarray([[item["low"], item["high"]] for item in config["prior"]["parameters"]])
    theta = np.tile(bounds.mean(axis=1), (5, 1))
    theta[:, 0] += np.arange(5) * 0.1
    scores = [
        _round1_score(0, 1.0, 7.0),
        _round1_score(1, 2.0, 5.0),
        _round1_score(2, 10.0, 15.0),
        _round1_score(3, 5.0, 14.0),
        _round1_score(4, 20.0, 20.0),
    ]
    selected = smoke._round1_select_dispersed_starts(theta, scores, bounds=bounds)
    selected_by_id = {item["candidate_id"]: item for item in selected}
    assert {0, 1}.issubset(selected_by_id)
    assert selected_by_id[0]["pareto_front_member"] is True
    assert selected_by_id[1]["pareto_front_member"] is True
    fallback = [item for item in selected if not item["pareto_front_member"]]
    assert len(fallback) == 1
    assert fallback[0]["candidate_id"] == 3
    assert fallback[0]["start_selection_basis"] == "dispersed_near_front_fallback_J_within_8x_best"


def test_round1_recorder_rejects_out_of_domain_theta_without_calling_dfn(tmp_path, monkeypatch):
    config = smoke.load_config(smoke.ROOT / "configs/sbi_0p1c_prior.json")
    bounds = np.asarray([[item["low"], item["high"]] for item in config["prior"]["parameters"]])
    theta = bounds.mean(axis=1)
    theta[0] = bounds[0, 0] - 0.01
    calls = 0

    def forbidden_solver(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise AssertionError("out-of-domain coordinates must be rejected before DFN solve")

    monkeypatch.setattr(smoke, "run_dfn", forbidden_solver)
    recorder = smoke._Round1ObjectiveRecorder(
        cell_id=55,
        measured=np.zeros((100, 2), dtype=np.float32),
        config=config,
        budget={},
        bounds=bounds,
        work_dir=tmp_path,
        prepared_manifest_sha256="a" * 64,
    )
    objective, result, evaluation_id = recorder.evaluate(theta, stage="test_outside_prior")
    assert np.isinf(objective)
    assert result is None
    assert evaluation_id == 0
    assert calls == 0
    assert recorder.records[0]["status"] == "domain_rejected"
    assert recorder.records[0]["domain_diagnostics"]["outside_box"] is True
    saved = json.loads((tmp_path / "local_evaluation_ledger.json").read_text())
    assert saved["evaluations"][0]["status"] == "domain_rejected"
