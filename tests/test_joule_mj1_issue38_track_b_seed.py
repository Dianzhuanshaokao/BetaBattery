from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from identification_11d import issue38_track_b_seed as smoke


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
