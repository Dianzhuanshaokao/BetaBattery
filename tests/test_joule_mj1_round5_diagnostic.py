from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from cccv_simulation.round5_preregistration import (
    FIXED_DENOMINATOR,
    PREREGISTRATION_SHA256,
    PREREGISTERED_CELL_IDS,
    PREREGISTERED_INTERVALS,
    PREREGISTERED_THRESHOLDS,
    _baseline_chain_provenance,
    _validate_60492_checkpoint_lineage,
    _relative_worktree_paths,
    evaluate_threshold,
    refresh_round5_audit_payload,
    score_interval,
    score_preregistered_cohort,
)
from scripts import joule_mj1_round5_diagnostic as r5_cli


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _valid_fit_selection_provenance() -> dict:
    return {
        "source": "results/issue-33-digital-twin/round5/frozen_7dc_fit_provenance.json",
        "excluded_heldout_cell_ids": list(PREREGISTERED_CELL_IDS),
        "heldout_cells_used_for_fit": False,
        "heldout_cells_used_for_model_selection": False,
        "heldout_cells_used_for_prior_forward_simulation": False,
    }


def _entry(
    tmp_path: Path,
    *,
    cell_id: int = 9,
    start_cycle: int = 200,
    end_cycle: int = 300,
    action: str = "M",
    preceding_action: str = "M",
    history_code: str = "DMMHH",
    observed_start: float = 3.1,
    simulated_start: float = 3.1,
    observed_q_start_plus_1: float | None = None,
    simulated_q_start_plus_1: float | None = None,
    run_report_path: str | None = None,
    fit_selection_provenance: dict | None = None,
) -> tuple[dict, Path, Path]:
    observed_q = {
        cycle: 3.1 - 0.001 * (cycle - start_cycle)
        for cycle in range(start_cycle, end_cycle + 1)
    }
    simulated_q = dict(observed_q)
    if observed_q_start_plus_1 is not None:
        observed_q[start_cycle + 1] = observed_q_start_plus_1
    if simulated_q_start_plus_1 is not None:
        simulated_q[start_cycle + 1] = simulated_q_start_plus_1

    repo_root = tmp_path / "repo"
    data_root = tmp_path / "data"
    qv_records = {}
    for label, cycle, capacity in (
        ("qv_start", start_cycle, observed_start),
        ("qv_end", end_cycle, 3.0),
    ):
        relative = Path("data/LG_MJ1/observations") / f"cell_{cell_id}/rpt_{cycle}/report.json"
        path = repo_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "experiment": "SBI_0.1C",
            "cell_id": cell_id,
            "nominal_checkpoint_cycles": cycle,
            "source_member": f"fixture/cell_{cell_id}_rpt_{cycle}.csv",
            "source_sha256": f"raw-member-sha-{cell_id}-{cycle}",
            "status": "encoded_not_inferred",
            "endpoint_capacity_ah": capacity,
            "protocol_provenance": "paper nominal CC-CV, not measured I/Step",
        }
        path.write_text(json.dumps(report), encoding="utf-8")
        qv_records[label] = {
            "artifact_root": "repo",
            "path": relative.as_posix(),
            "sha256": _sha(path),
            "source_member": report["source_member"],
            "source_member_sha256": report["source_sha256"],
            "capacity_protocol_id": "joule_mj1_0p1c_rpt_qv",
            "cell_id": cell_id,
            "rpt_cycle": cycle,
        }

    retention_relative = Path("LG_MJ1/raw/retention/Retention.csv")
    retention_path = data_root / retention_relative
    retention_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [""] + [str(cell) for cell in range(1, cell_id + 1)]
    action_row = ["CYC"] + ["DMMMM"] * cell_id
    action_row[cell_id] = history_code
    rows = [columns, action_row]
    for cycle in range(start_cycle, end_cycle + 1):
        row = [str(cycle)] + ["0.0"] * cell_id
        row[cell_id] = str(observed_q[cycle])
        rows.append(row)
    with retention_path.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(rows)

    entry = {
        "cell_id": cell_id,
        "start_cycle": start_cycle,
        "end_cycle": end_cycle,
        "action": action,
        "status": "completed",
        "observed_0p1c_ah": {"start": observed_start, "end": 3.0},
        "simulated_0p1c_ah": {"start": simulated_start, "end": 3.0},
        "observed_1c_ah_by_cycle": {str(k): v for k, v in observed_q.items()},
        "simulated_1c_ah_by_cycle": {str(k): v for k, v in simulated_q.items()},
        "observed_source_provenance": {
            "cell_id": cell_id,
            "start_rpt_cycle": start_cycle,
            "end_rpt_cycle": end_cycle,
            "preceding_action": preceding_action,
            "action": action,
            "action_history_code": history_code,
            **qv_records,
            "retention_1c": {
                "artifact_root": "data",
                "path": retention_relative.as_posix(),
                "sha256": _sha(retention_path),
                "cell_id": cell_id,
                "start_cycle": start_cycle,
                "end_cycle": end_cycle,
                "capacity_protocol_id": "joule_mj1_1c_cc_cv_to_2p5v_cv_0p1c_cutoff",
            },
        },
        "simulated_chain": {
            "chain_id": f"cell{cell_id}:rpt{start_cycle}->{action}{start_cycle + 1}-{end_cycle}",
            "q_start": {
                "job_id": None,
                "source_run_job_id": "job-before",
                "cycle_number": start_cycle,
                "protocol_code": preceding_action,
                "source_type": "accepted_ageing_cycle_record",
                "status": "completed",
                "accepted_for_continuation": True,
            },
            "continuation_checkpoint": {
                "source_job_id": "job-before",
                "cycle_number": start_cycle,
                "full_rpt_protocol_complete": True,
                "path": "results/rpt_start/endpoint_checkpoint.json",
            },
            "continuation_job_id": "job-after",
            "continuation_job_attribution": {
                "job_id": "job-after",
                "source_job_id": "job-before",
                "source_checkpoint": "results/rpt_start/endpoint_checkpoint.json",
                "run_report_path": run_report_path or f"results/cell_{cell_id}/run_report.json",
                "source": "run_report.json",
            },
            "cycle_records": [
                {
                    "cycle_number": cycle,
                    "job_id": None,
                    "protocol_code": action,
                    "status": "completed",
                    "accepted_for_continuation": True,
                }
                for cycle in range(start_cycle + 1, end_cycle + 1)
            ],
        },
        **({"fit_selection_provenance": fit_selection_provenance} if fit_selection_provenance is not None else {}),
    }
    return entry, repo_root, data_root


def test_all_threshold_boundaries_use_the_registered_comparator():
    for name, rule in PREREGISTERED_THRESHOLDS.items():
        limit = rule["limit"]
        if rule["comparison"] == "<":
            assert evaluate_threshold(name, limit - 1e-9)["passed"]
            assert not evaluate_threshold(name, limit)["passed"]
        else:
            assert evaluate_threshold(name, limit)["passed"]
            assert not evaluate_threshold(name, limit + 1e-9)["passed"]
        assert not evaluate_threshold(name, None)["passed"]


def test_identical_curves_pass_with_verified_source_and_chain(tmp_path):
    entry, repo_root, data_root = _entry(tmp_path)
    result = score_interval(entry, repo_root=repo_root, data_root=data_root)

    assert result["status"] == "scored"
    assert result["observed_source_validation"]["status"] == "verified"
    assert result["observed_source_validation"]["preceding_action"] == "M"
    assert result["simulated_chain_provenance"]["valid"] is True
    assert result["metrics"]["j_observed_mAh"] == pytest.approx(-1.0)
    assert result["metrics"]["j_simulated_mAh"] == pytest.approx(-1.0)
    assert result["metrics"]["one_c_rmse_mAh"] == pytest.approx(0.0)
    assert result["passed_all_gates"] is True
    assert result["fit_selection_provenance"] is None
    assert result["fit_selection_provenance_status"] == "unverified"
    assert result["release_ready"] is False
    assert result["parameter_truth_available"] is False
    assert result["verdict_emitted"] is False
    assert result["exact_waveform_match"] is False


def test_boundary_switch_uses_source_preceding_action_for_q_start(tmp_path):
    entry, repo_root, data_root = _entry(
        tmp_path,
        cell_id=69,
        action="D",
        preceding_action="H",
        history_code="DHDDH",
    )
    result = score_interval(entry, repo_root=repo_root, data_root=data_root)

    assert result["observed_source_validation"]["preceding_action"] == "H"
    assert result["observed_source_validation"]["action"] == "D"
    assert result["simulated_chain_provenance"]["valid"] is True
    assert result["passed_all_gates"] is True


def test_missing_observed_source_makes_interval_unscorable(tmp_path):
    entry, repo_root, data_root = _entry(tmp_path)
    del entry["observed_source_provenance"]
    result = score_interval(entry, repo_root=repo_root, data_root=data_root)

    assert result["status"] == "unscorable"
    assert "observed source provenance is missing" in result["failure_reason"]
    assert result["passed_all_gates"] is False
    assert result["gates"]["j_same_sign_when_observed_magnitude_at_least_3_mAh"]["passed"] is False


def test_qv_rpt_mismatch_makes_interval_unscorable(tmp_path):
    entry, repo_root, data_root = _entry(tmp_path)
    entry["observed_source_provenance"]["qv_end"]["rpt_cycle"] = 400
    result = score_interval(entry, repo_root=repo_root, data_root=data_root)

    assert result["status"] == "unscorable"
    assert "qv_end source cell/RPT identity mismatch" in result["failure_reason"]


def test_qv_cell_mismatch_makes_interval_unscorable(tmp_path):
    entry, repo_root, data_root = _entry(tmp_path)
    entry["observed_source_provenance"]["qv_start"]["cell_id"] = 8
    result = score_interval(entry, repo_root=repo_root, data_root=data_root)

    assert result["status"] == "unscorable"
    assert "qv_start source cell/RPT identity mismatch" in result["failure_reason"]


def test_retention_source_sha_mismatch_makes_interval_unscorable(tmp_path):
    entry, repo_root, data_root = _entry(tmp_path)
    entry["observed_source_provenance"]["retention_1c"]["sha256"] = "0" * 64
    result = score_interval(entry, repo_root=repo_root, data_root=data_root)

    assert result["status"] == "unscorable"
    assert "SHA-256 is missing or mismatched" in result["failure_reason"]


def test_60492_checkpoint_lineage_and_null_job_ids_are_explicit():
    checkpoint_path = "/results/track_b/rpt_200/endpoint_checkpoint.json"
    cycle = {
        "cycle_number": 200,
        "job_id": None,
        "protocol_code": "M",
        "status": "completed",
        "accepted_for_continuation": True,
    }
    continuation = [
        {
            "cycle_number": cycle_number,
            "job_id": None,
            "protocol_code": "M",
            "status": "completed",
            "accepted_for_continuation": True,
        }
        for cycle_number in range(201, 301)
    ]
    evidence = _baseline_chain_provenance(
        start_cycle=200,
        end_cycle=300,
        source_job_id="60377",
        continuation_job_id="60492",
        continuation_source_checkpoint=checkpoint_path,
        continuation_run_report_path="results/issue-33-digital-twin/round3/physics/native_forward/run_report.json",
        cycle200_record=cycle,
        continuation_records=continuation,
    )
    assert evidence["q_start"]["job_id"] is None
    assert evidence["cycle_records"][0]["job_id"] is None
    assert evidence["continuation_job_attribution"]["job_id"] == "60492"
    assert evidence["continuation_job_attribution"]["run_report_path"].endswith("run_report.json")
    assert evidence["continuation_job_attribution"]["source"] == "run_report.json"

    checkpoint = {
        "cell_id": 8,
        "rpt_cycle": 200,
        "provenance": {
            "completed_cycle": 200,
            "full_rpt_protocol_complete": True,
            "next_m_cycle": 201,
            "expected_batch_count": 38,
            "completed_batch_count": 38,
            "expected_step_count": 144,
            "completed_step_count": 144,
        },
    }
    rollout = {"job_id": 60377}
    run = {
        "cell_id": 8,
        "start_cycle": 200,
        "end_cycle": 300,
        "explicit_action": "M",
        "source_job_id": 60377,
        "slurm_job_id": 60492,
        "source_checkpoint": checkpoint_path,
    }
    verified = _validate_60492_checkpoint_lineage(
        checkpoint=checkpoint,
        checkpoint_path=Path(checkpoint_path),
        run_report=run,
        rollout_report=rollout,
    )
    assert verified["status"] == "verified"
    checkpoint["provenance"]["expected_step_count"] = 143
    with pytest.raises(ValueError, match="protocol-completion"):
        _validate_60492_checkpoint_lineage(
            checkpoint=checkpoint,
            checkpoint_path=Path(checkpoint_path),
            run_report=run,
            rollout_report=rollout,
        )


def test_curve_offset_is_not_removed_or_translated_before_scoring(tmp_path):
    entry, repo_root, data_root = _entry(tmp_path)
    entry["simulated_1c_ah_by_cycle"] = {
        str(cycle): value + 0.001
        for cycle, value in (
            (int(key), value) for key, value in entry["simulated_1c_ah_by_cycle"].items()
        )
    }
    result = score_interval(entry, repo_root=repo_root, data_root=data_root)

    assert result["metrics"]["one_c_rmse_mAh"] == pytest.approx(1.0)
    assert result["metrics"]["one_c_mae_mAh"] == pytest.approx(1.0)
    assert result["metrics"]["one_c_signed_bias_mAh"] == pytest.approx(1.0)


def test_capacity_endpoint_error_is_strictly_less_than_five_mAh(tmp_path):
    exact, repo_root, data_root = _entry(tmp_path / "exact", simulated_start=3.105)
    exact["simulated_0p1c_ah"]["end"] = 3.005
    below, below_repo_root, below_data_root = _entry(tmp_path / "below", simulated_start=3.104999)
    below["simulated_0p1c_ah"]["end"] = 3.004999

    exact_result = score_interval(exact, repo_root=repo_root, data_root=data_root)
    below_result = score_interval(below, repo_root=below_repo_root, data_root=below_data_root)

    assert exact_result["gates"]["start_0p1c_abs_error_mAh"]["passed"] is False
    assert exact_result["gates"]["end_0p1c_abs_error_mAh"]["passed"] is False
    assert below_result["gates"]["start_0p1c_abs_error_mAh"]["passed"] is True
    assert below_result["gates"]["end_0p1c_abs_error_mAh"]["passed"] is True


def test_j_sign_gate_applies_at_three_mAh_but_not_below_three(tmp_path):
    at_boundary, repo_root, data_root = _entry(
        tmp_path / "at", observed_q_start_plus_1=3.103, simulated_q_start_plus_1=3.097
    )
    below_boundary, below_repo_root, below_data_root = _entry(
        tmp_path / "below", observed_q_start_plus_1=3.102999, simulated_q_start_plus_1=3.097
    )
    at = score_interval(at_boundary, repo_root=repo_root, data_root=data_root)
    below = score_interval(
        below_boundary, repo_root=below_repo_root, data_root=below_data_root
    )

    assert at["gates"]["j_abs_error_mAh"]["passed"]
    assert not at["gates"]["j_same_sign_when_observed_magnitude_at_least_3_mAh"]["passed"]
    assert not below["gates"]["j_same_sign_when_observed_magnitude_at_least_3_mAh"]["condition_applies"]
    assert below["gates"]["j_same_sign_when_observed_magnitude_at_least_3_mAh"]["passed"]


def test_probe_or_cross_chain_q_start_cannot_score_j_even_if_numeric_error_is_small(tmp_path):
    entry, repo_root, data_root = _entry(tmp_path)
    entry["simulated_chain"]["q_start"]["source_type"] = "isolated_probe"
    result = score_interval(entry, repo_root=repo_root, data_root=data_root)

    assert result["gates"]["j_same_continuous_chain"]["passed"] is False
    assert result["gates"]["j_abs_error_mAh"]["passed"] is False
    assert result["gates"]["j_same_sign_when_observed_magnitude_at_least_3_mAh"]["passed"] is False
    assert result["passed_all_gates"] is False


def test_missing_failed_and_unexpected_cells_preserve_denominator_six(tmp_path):
    valid, repo_root, data_root = _entry(tmp_path / "valid")
    failed = dict(valid, status="failed", cell_id=13, start_cycle=400, end_cycle=500)
    replacement = dict(valid, cell_id=8)
    result = score_preregistered_cohort(
        [valid, failed, replacement], repo_root=repo_root, data_root=data_root
    )

    assert FIXED_DENOMINATOR == 6
    assert result["actual_denominator"] == 6
    assert result["passed_interval_count"] == 1
    assert result["unexpected_cell_ids_ignored"] == [8]
    assert [row["cell_id"] for row in result["intervals"]] == [
        interval["cell_id"] for interval in PREREGISTERED_INTERVALS
    ]
    assert sum(row["status"] == "unscorable" for row in result["intervals"]) == 5
    assert result["cohort_passed"] is False
    assert result["fit_selection_provenance"]["status"] == "unverified"


def test_wrong_interval_or_duplicate_cell_is_not_a_replacement(tmp_path):
    wrong, repo_root, data_root = _entry(tmp_path / "wrong")
    wrong["end_cycle"] = 400
    duplicate, _, _ = _entry(tmp_path / "duplicate")
    result = score_preregistered_cohort(
        [wrong, duplicate], repo_root=repo_root, data_root=data_root
    )

    first = result["intervals"][0]
    assert first["status"] == "unscorable"
    assert first["failure_reason"] == "duplicate_fixed_cell_entries"
    assert result["actual_denominator"] == 6
    assert result["passed_interval_count"] == 0

    wrong_only = score_preregistered_cohort([wrong], repo_root=repo_root, data_root=data_root)
    assert wrong_only["intervals"][0]["failure_reason"] == "fixed_interval_identity_mismatch"
    assert wrong_only["passed_interval_count"] == 0


def test_malformed_json_rows_do_not_remove_fixed_denominator_slots(tmp_path):
    result = score_preregistered_cohort(
        [None, "not-an-interval"], repo_root=tmp_path, data_root=tmp_path
    )

    assert result["actual_denominator"] == FIXED_DENOMINATOR
    assert result["scored_interval_count"] == 0
    assert result["passed_interval_count"] == 0
    assert result["cohort_passed"] is False


def test_generic_non_60492_run_report_attribution_passes_and_missing_path_fails(tmp_path):
    entry, repo_root, data_root = _entry(
        tmp_path,
        cell_id=13,
        start_cycle=400,
        end_cycle=500,
        action="M",
        preceding_action="D",
        history_code="DHMDM",
        run_report_path="results/issue-33-digital-twin/cell_13_m400/custom_run_report.json",
    )
    ok = score_interval(entry, repo_root=repo_root, data_root=data_root)
    assert ok["simulated_chain_provenance"]["valid"] is True
    assert ok["passed_all_gates"] is True

    bad_entry = json.loads(json.dumps(entry))
    bad_entry["simulated_chain"]["continuation_job_attribution"]["run_report_path"] = ""
    bad = score_interval(bad_entry, repo_root=repo_root, data_root=data_root)
    assert bad["simulated_chain_provenance"]["valid"] is False
    assert bad["simulated_chain_provenance"]["reason"] == "continuation_job_attribution_missing_or_conflicting"
    assert bad["passed_all_gates"] is False


def test_unscorable_gates_schema_matches_scored_gates_schema(tmp_path):
    good, repo_root, data_root = _entry(tmp_path / "good")
    scored = score_interval(good, repo_root=repo_root, data_root=data_root)
    bad = json.loads(json.dumps(good))
    del bad["observed_source_provenance"]
    unscorable = score_interval(bad, repo_root=repo_root, data_root=data_root)

    assert set(unscorable["gates"]) == set(scored["gates"])
    for gate_name in scored["gates"]:
        assert set(unscorable["gates"][gate_name]) == set(scored["gates"][gate_name])


def test_cohort_requires_explicit_heldout_exclusion_provenance_for_cohort_passed(tmp_path):
    histories = {
        9: ("DMMHH", "M"),
        13: ("DHMDM", "D"),
        69: ("DHDDH", "H"),
        80: ("DMHMD", "M"),
        77: ("DHHDD", "H"),
        21: ("DMHMH", "M"),
    }
    shared_root = tmp_path / "shared"
    repo_root = shared_root / "repo"
    data_root = shared_root / "data"
    retention_relative = Path("LG_MJ1/raw/retention/Retention.csv")
    retention_path = data_root / retention_relative
    retention_path.parent.mkdir(parents=True, exist_ok=True)
    max_cid = max(histories)
    columns = [""] + [str(cell) for cell in range(1, max_cid + 1)]
    action_row = ["CYC"] + ["DMMMM"] * max_cid
    for cid, (hcode, _) in histories.items():
        action_row[cid] = hcode
    rows = [columns, action_row]
    for cycle in range(200, 501):
        row = [str(cycle)] + ["0.0"] * max_cid
        for cid in histories:
            row[cid] = str(3.1 - 0.001 * (cycle - 200))
        rows.append(row)
    with retention_path.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(rows)
    retention_sha = _sha(retention_path)

    entries_without_prov = []
    for spec in PREREGISTERED_INTERVALS:
        cid = spec["cell_id"]
        hcode, prev = histories[cid]
        entry, _, _ = _entry(
            shared_root / f"stage_{cid}",
            cell_id=cid,
            start_cycle=spec["start_cycle"],
            end_cycle=spec["end_cycle"],
            action=spec["action"],
            preceding_action=prev,
            history_code=hcode,
            run_report_path=f"results/cohort/cell_{cid}/run_report.json",
        )
        # Copy the per-cell Q-V report fixtures into shared repo_root and point Retention.csv to shared data_root.
        for label in ("qv_start", "qv_end"):
            rel = entry["observed_source_provenance"][label]["path"]
            src_report = shared_root / f"stage_{cid}" / "repo" / rel
            dst_report = repo_root / rel
            dst_report.parent.mkdir(parents=True, exist_ok=True)
            dst_report.write_bytes(src_report.read_bytes())
        entry["observed_1c_ah_by_cycle"] = {
            str(cycle): 3.1 - 0.001 * (cycle - 200)
            for cycle in range(spec["start_cycle"], spec["end_cycle"] + 1)
        }
        entry["simulated_1c_ah_by_cycle"] = dict(entry["observed_1c_ah_by_cycle"])
        entry["observed_source_provenance"]["retention_1c"]["sha256"] = retention_sha
        entries_without_prov.append(entry)

    no_prov = score_preregistered_cohort(entries_without_prov, repo_root=repo_root, data_root=data_root)
    assert no_prov["scored_interval_count"] == 6
    assert no_prov["passed_interval_count"] == 6
    assert no_prov["fit_selection_provenance"]["status"] == "unverified"
    assert no_prov["fit_selection_provenance"]["heldout_cells_excluded_verified"] is False
    assert no_prov["cohort_passed"] is False

    incomplete_prov = _valid_fit_selection_provenance()
    incomplete_prov["excluded_heldout_cell_ids"] = [9, 13, 69, 80, 77]  # missing 21
    partial = score_preregistered_cohort(
        entries_without_prov,
        repo_root=repo_root,
        data_root=data_root,
        cohort_fit_selection_provenance=incomplete_prov,
    )
    assert partial["fit_selection_provenance"]["status"] == "unverified"
    assert partial["cohort_passed"] is False

    not_false_prov = _valid_fit_selection_provenance()
    not_false_prov["heldout_cells_used_for_model_selection"] = True
    tainted = score_preregistered_cohort(
        entries_without_prov,
        repo_root=repo_root,
        data_root=data_root,
        cohort_fit_selection_provenance=not_false_prov,
    )
    assert tainted["fit_selection_provenance"]["status"] == "unverified"
    assert tainted["cohort_passed"] is False

    valid_prov = _valid_fit_selection_provenance()
    passed = score_preregistered_cohort(
        entries_without_prov,
        repo_root=repo_root,
        data_root=data_root,
        cohort_fit_selection_provenance=valid_prov,
    )
    assert passed["passed_interval_count"] == 6
    assert passed["fit_selection_provenance"]["status"] == "verified"
    assert passed["fit_selection_provenance"]["heldout_cells_excluded_verified"] is True
    assert passed["cohort_passed"] is True


@pytest.mark.parametrize("missing_source", ["qv_start", "retention_1c"])
def test_missing_observed_file_only_marks_that_fixed_interval_unscorable(tmp_path, missing_source):
    missing, repo_root, data_root = _entry(tmp_path / "missing", cell_id=9)
    valid, other_repo_root, other_data_root = _entry(
        tmp_path / "valid",
        cell_id=13,
        start_cycle=400,
        end_cycle=500,
        action="M",
        preceding_action="D",
        history_code="DHMDM",
    )

    for entry, source_repo, source_data in (
        (missing, repo_root, data_root),
        (valid, other_repo_root, other_data_root),
    ):
        for label in ("qv_start", "qv_end"):
            relative = entry["observed_source_provenance"][label]["path"]
            destination = repo_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((source_repo / relative).read_bytes())
        original_retention = Path(entry["observed_source_provenance"]["retention_1c"]["path"])
        retention_relative = Path("LG_MJ1/raw/retention") / f"Retention_cell_{entry['cell_id']}.csv"
        retention_path = data_root / retention_relative
        retention_path.parent.mkdir(parents=True, exist_ok=True)
        retention_path.write_bytes((source_data / original_retention).read_bytes())
        entry["observed_source_provenance"]["retention_1c"]["path"] = retention_relative.as_posix()
        entry["observed_source_provenance"]["retention_1c"]["sha256"] = _sha(retention_path)

    missing_artifact = missing["observed_source_provenance"][missing_source]
    missing_path = (repo_root if missing_source != "retention_1c" else data_root) / missing_artifact["path"]
    missing_path.unlink()
    result = score_preregistered_cohort([missing, valid], repo_root=repo_root, data_root=data_root)

    assert result["actual_denominator"] == FIXED_DENOMINATOR == 6
    assert result["scored_interval_count"] == 1
    assert result["intervals"][0]["cell_id"] == 9
    assert result["intervals"][0]["status"] == "unscorable"
    assert f"{missing_source} source artifact is missing or unreadable" in result["intervals"][0]["failure_reason"]
    assert result["intervals"][1]["cell_id"] == 13
    assert result["intervals"][1]["status"] == "scored"
    assert all(row["status"] == "unscorable" for row in result["intervals"][2:])
    assert result["cohort_passed"] is False


def test_refresh_normalizes_existing_older_worktree_paths_only(tmp_path, monkeypatch):
    repo_root = tmp_path / "current"
    relative_source = Path("src/cccv_simulation/round5_preregistration.py")
    current_source = repo_root / relative_source
    current_source.parent.mkdir(parents=True)
    current_source.write_text("fixture\n", encoding="utf-8")

    main_tree_result = "/home/zxsun/BetaBattery/results/issue-33-digital-twin/example.json"
    equivalent_result = repo_root / "results/issue-33-digital-twin/example.json"
    equivalent_result.parent.mkdir(parents=True)
    equivalent_result.write_text("fixture\n", encoding="utf-8")
    old_worktree_path = (
        tmp_path
        / ".t3/worktrees/BetaBattery/older-slot"
        / relative_source
    )
    prior_audit = {
        "preregistration_sha256": PREREGISTRATION_SHA256,
        "older_worktree_references": [str(old_worktree_path)],
        "main_tree_result": main_tree_result,
        "rpt400_boundary_evidence": {
            "rpt400_full_protocol": {},
            "recoverable_prestate_scope": {},
        },
        "preregistered_six_source_checkability_only": {"cells": []},
    }
    monkeypatch.setattr(
        "cccv_simulation.round5_preregistration._read_json",
        lambda _path: {
            "rpt": {
                "continuation_state_provenance": {
                    "expected_batch_count": 38,
                    "expected_step_count": 144,
                },
                "accepted_batch_count": 38,
                "completed_step_count": 144,
            }
        },
    )

    refreshed = refresh_round5_audit_payload(
        prior_audit=prior_audit,
        results_root=tmp_path / "results",
        repo_root=repo_root,
    )

    assert refreshed["older_worktree_references"] == [relative_source.as_posix()]
    assert refreshed["main_tree_result"] == main_tree_result
    assert _relative_worktree_paths(main_tree_result, repo_root) == main_tree_result
    assert str(old_worktree_path) not in json.dumps(refreshed)


def test_cli_refuses_to_overwrite_existing_scientific_outputs(tmp_path, monkeypatch, capsys):
    output_dir = tmp_path / "round5_out"
    output_dir.mkdir()
    target = output_dir / "round5_source_and_state_audit.json"
    target.write_text('{"sentinel": true}\n', encoding="utf-8")

    prior_audit = tmp_path / "prior_audit.json"
    prior_audit.write_text(
        json.dumps(
            {
                "preregistration_sha256": PREREGISTRATION_SHA256,
                "fixed_denominator": FIXED_DENOMINATOR,
                "rpt400_boundary_evidence": {
                    "rpt400_full_protocol": {},
                    "recoverable_prestate_scope": {},
                },
                "preregistered_six_source_checkability_only": {"cells": []},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    prerequisites = []
    publish_calls = []

    def fake_baseline(**_kwargs):
        prerequisites.append("baseline")
        return {"metrics": {}, "gates": {}}

    actual_publish = r5_cli.publish_audit_bundle

    def publish_spy(**kwargs):
        publish_calls.append(kwargs)
        return actual_publish(**kwargs)

    monkeypatch.setattr(
        "cccv_simulation.round5_preregistration._read_json",
        lambda _path: {
            "rpt": {
                "continuation_state_provenance": {
                    "expected_batch_count": 38,
                    "expected_step_count": 144,
                },
                "accepted_batch_count": 38,
                "completed_step_count": 144,
            }
        },
    )
    monkeypatch.setattr(r5_cli, "check_60492_baseline", fake_baseline)
    monkeypatch.setattr(r5_cli, "publish_audit_bundle", publish_spy)

    exit_code = r5_cli.main(
        [
            "refresh",
            "--results-root",
            str(tmp_path),
            "--prior-audit",
            str(prior_audit),
            "--output-dir",
            str(output_dir),
        ]
    )
    assert exit_code == 2
    assert prerequisites == ["baseline"]
    assert len(publish_calls) == 1
    assert "refusing to overwrite existing scientific outputs" in capsys.readouterr().err
    assert target.read_text(encoding="utf-8") == '{"sentinel": true}\n'

    cohort_input = tmp_path / "empty_cohort.json"
    cohort_input.write_text('{"intervals": []}\n', encoding="utf-8")
    cohort_output = tmp_path / "existing_cohort.json"
    cohort_output.write_text('{"cohort_sentinel": true}\n', encoding="utf-8")
    cohort_exit = r5_cli.main(
        [
            "score-cohort",
            "--input-json",
            str(cohort_input),
            "--output-json",
            str(cohort_output),
        ]
    )
    assert cohort_exit == 2
    assert "refusing to overwrite scientific output" in capsys.readouterr().err
    assert cohort_output.read_text(encoding="utf-8") == '{"cohort_sentinel": true}\n'


def test_render_round1_report_accepts_json_string_cycle_keys(tmp_path):
    from cccv_simulation.round5_preregistration import render_round1_report, PREREGISTERED_THRESHOLDS

    audit = {
        "preregistration_sha256": "abc",
        "source_protocol_audit": {
            "measured_0p1c_qv": {
                "cell_8_endpoints": {
                    str(c): {
                        "source_member": f"m_{c}.csv",
                        "endpoint_capacity_ah": 3.1,
                        "endpoint_voltage_v": 2.5,
                    }
                    for c in (200, 300, 400)
                }
            },
            "measured_1c_retention": {
                "cell_8_observed_ah_by_actual_cycle": {
                    str(c): 3.1 for c in (200, 201, 300, 400)
                }
            },
        },
        "preregistered_six_source_checkability_only": {"cells": []},
        "native_checkpoint_inventory": {
            "rpt400_pre_after_d400": {},
            "rpt400_post_full_rpt": {},
        },
        "rpt400_boundary_evidence": {
            "rpt400_full_protocol": {
                "completed_batches": 38,
                "expected_batches": 38,
                "completed_steps": 144,
                "expected_steps": 144,
                "model_time_delta_s": 161081.857,
            },
            "no_rpt_control": {
                "job_id": "62218",
                "wait_s": 0.0,
                "rpt_arm_j_mAh": -2.503,
                "no_rpt_arm_j_mAh": -0.254,
            },
        },
    }
    baseline = {
        "metrics": {
            "start_0p1c_error_mAh": -17.0,
            "end_0p1c_error_mAh": -12.0,
            "0p1c_increment_error_mAh": 5.0,
            "j_simulated_mAh": -4.0,
            "j_observed_mAh": 21.0,
            "raw_q1_q10_simulated_mAh": 3.9,
            "raw_q1_q10_observed_mAh": 19.8,
            "wave_frozen_e10_simulated_mAh": 1.0,
            "wave_frozen_e10_observed_mAh": 14.1,
        },
        "gates": {
            name: {"value": 1.0, "comparison": rule["comparison"], "limit": rule["limit"], "passed": True}
            for name, rule in PREREGISTERED_THRESHOLDS.items()
        },
    }
    rendered = render_round1_report(audit, baseline)
    assert "RPT200" in rendered and "RPT400" in rendered and "38/38 batches" in rendered


@pytest.mark.parametrize(
    "duration_s",
    [600.0, 160836.0345929644, 161081.856596848, 245.8220038836011],
)
def test_ageing_forward_duration_step_preserves_float64_round_trip(duration_s):
    import sys
    from types import SimpleNamespace

    from cccv_simulation.ageing_forward import JouleMj1SevenDForward

    calls = []

    class FakeStep:
        def __init__(self, *, description, tags, **_kwargs):
            self.description = description
            self.tags = tags

    class FakeStepAPI:
        @staticmethod
        def rest(**kwargs):
            calls.append(("rest", kwargs))
            return FakeStep(**kwargs)

        @staticmethod
        def c_rate(_rate, **kwargs):
            calls.append(("c_rate", kwargs))
            return FakeStep(**kwargs)

    forward = object.__new__(JouleMj1SevenDForward)
    forward.pybamm = SimpleNamespace(step=FakeStepAPI())
    steps = forward._make_steps(
        [
            {
                "phase": "long_rest",
                "control": "REST",
                "direction": "rest",
                "termination_kind": "duration",
                "duration_s": duration_s,
            },
            {
                "phase": "long_cc",
                "control": "CC",
                "direction": "charge",
                "termination_kind": "duration",
                "duration_s": duration_s,
                "c_rate": 0.02,
                "nominal_current_a": 0.07,
            },
        ]
    )

    assert len(steps) == 2
    assert [kwargs["duration"] for _, kwargs in calls] == [
        f"{duration_s:.17g} seconds",
        f"{duration_s:.17g} seconds",
    ]
    for _, kwargs in calls:
        parsed_s = float(kwargs["duration"].removesuffix(" seconds"))
        difference_s = abs(parsed_s - duration_s)
        tolerance_s = 8 * sys.float_info.epsilon * max(1.0, duration_s)
        assert difference_s == 0.0
        assert difference_s <= tolerance_s


def test_contrast1_preflight_uses_fixed_coordinates_and_d400_four_step_plan(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import cccv_simulation.round5_cell8_controls as controls

    coordinates = [float(i) for i in range(11)]
    context = {
        "pre_path": tmp_path / "pre_rpt400_state/endpoint_checkpoint.json",
        "pre_ckpt": SimpleNamespace(
            provenance={"completed_event": "rpt400_not_started_after_d400"},
            seven_d_log10_values=tuple(float(i) for i in range(7)),
        ),
        "post_ckpt": SimpleNamespace(
            provenance={"completed_event": "rpt400_full_charge_after_soc_pulses"}
        ),
        "registration_path": tmp_path / "resource_registration.json",
        "registration": {"fixed_model": {"eleven_d_sampling_coordinates": coordinates}},
    }
    monkeypatch.setattr(controls, "load_cell8_pre_rpt400_context", lambda **_kwargs: context)

    payload = controls.preflight_contrast1(
        repo_root=tmp_path,
        data_root=tmp_path,
        results_root=tmp_path,
        output_dir=tmp_path / "preflight",
    )

    assert payload["status"] == "passed"
    assert payload["simulation_executed"] is False
    assert payload["pre_completed_event"] == "rpt400_not_started_after_d400"
    assert payload["phase_and_fixed_11d"]["source_key"] == "fixed_model.eleven_d_sampling_coordinates"
    assert payload["phase_and_fixed_11d"]["coordinates"] == coordinates
    assert payload["phase_and_fixed_11d"]["conditional_inference_performed"] is False
    assert payload["plan"]["shared_fork_phase"] == "rpt400_not_started_after_d400"
    assert payload["plan"]["common_input_checkpoint"].endswith(
        "pre_rpt400_state/endpoint_checkpoint.json"
    )
    assert payload["plan"]["rpt_batches_replayed"] == 0
    assert payload["plan"]["probe_steps"] == [
        "0.1C CC charge to 4.2 V",
        "4.2 V CV charge to 0.05C",
        "0.1C CC discharge to 2.5 V",
        "2.5 V CV discharge to 0.05C",
    ]
    assert payload["plan"]["probe_step_count_per_arm"] == 4
    assert payload["plan"]["probe_per_arm_count"] == 1

    import inspect
    import ast

    source = inspect.getsource(controls)
    run_source = inspect.getsource(controls.run_contrast1)
    assert "infer_endpoint_conditional_11d" not in source
    assert "_registered_fixed_11d_coordinates(ctx)" in run_source
    assert "nominal_rpt_batch_plan" not in run_source
    assert "batches_to_full_charge" not in run_source
    run_tree = ast.parse(run_source)
    helper_calls = [
        node
        for node in ast.walk(run_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_run_isolated_0p1c_qv_probe"
    ]
    assert len(helper_calls) == 2
    assert not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "probe_capacity"
        for node in ast.walk(run_tree)
    )


@pytest.mark.parametrize("arm_label", ["unanchored", "anchored"])
@pytest.mark.parametrize("state_isolated", [True, False])
def test_contrast1_arm_executes_one_registered_four_step_probe(
    tmp_path, monkeypatch, arm_label, state_isolated
):
    from types import SimpleNamespace
    from contextlib import nullcontext
    import sys

    import cccv_simulation.round5_cell8_controls as controls
    from cccv_simulation.dryout_bridge import DryoutBoundary
    from cccv_simulation.rpt_protocol import rebuild_boundary_and_handoff as real_rebuild_boundary_and_handoff
    from cccv_simulation.wetted_domain import SolidDomainTransfer, SolidLithiumInventory
    from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary, AccessibleDomainBoundaryUpdate

    probe_steps = [
        {"phase": phase, "event_completed": True, "expected_termination": f"{phase} event", "actual_termination": f"{phase} event"}
        for phase in (
            "RPT_charge_CC",
            "RPT_charge_CV",
            "RPT_discharge_CC",
            "RPT_discharge_CV",
        )
    ]
    native_solution = SimpleNamespace(last_state=object())
    solid = SolidLithiumInventory(1.0, 2.0, 0.0, 0.0, 0.0, 0.0)
    local_boundary = DryoutBoundary(
        pore_volume_m3=1.0,
        jelly_roll_liquid_volume_m3=1.0,
        reservoir_volume_m3=0.0,
        jelly_roll_lithium_mol=1.0,
        jelly_roll_ec_mol=1.0,
        reservoir_lithium_mol=0.0,
        reservoir_ec_mol=0.0,
        effective_wetted_fraction=1.0,
    )
    next_boundary = AccessibleDomainBoundary(
        accessible_fraction=0.9,
        dry_pore_volume_m3=0.1,
        local=local_boundary,
        dry_solid_increment=solid,
    )
    boundary_update = AccessibleDomainBoundaryUpdate(
        accepted=True,
        state=next_boundary,
        external_batch=None,
        external_update=None,
        solid_transfer=SolidDomainTransfer(
            fraction_before=1.0,
            fraction_after=0.9,
            wetted=solid,
            dry_increment=solid,
            transferred=solid,
        ),
        diagnostics={
            "physical_pore_volume_conservation_residual_m3": 0.0,
            "pore_volume_delta_m3": 0.0,
            "old_accessible_fraction": 1.0,
        },
        rejection_reasons=(),
        source_dfn_end_liquid_lithium_mol=1.0,
        target_mixed_liquid_lithium_mol=1.0,
    )
    rebuild_records = []

    def tracking_rebuild(record):
        rebuild_records.append(record)
        assert record["forward"]["continuation_solution"] is native_solution
        assert isinstance(record["boundary_update"], dict)
        return real_rebuild_boundary_and_handoff(record)

    fake_rpt_protocol = SimpleNamespace(
        rpt_mode_list=lambda: [{
            "charge_c_rate": 0.1,
            "full_charge_steps": [dict(step) for step in probe_steps[:2]],
            "full_discharge_steps": [dict(step) for step in probe_steps[2:]],
        }],
        rebuild_boundary_and_handoff=tracking_rebuild,
    )
    fake_endpoint_initial_state = SimpleNamespace(
        compute_0p1c_qv_summary=lambda _steps, observation_qv=None: {
            "status": "completed",
            "model_capacity_ah": 2.75,
            "encoded_qv_rmse": 0.1,
            "model_encoded_qv": [],
            "observed_encoded_qv": None,
        }
    )
    fake_wetted_domain_forward = SimpleNamespace()
    fake_spatial_average = SimpleNamespace(corrected_spatial_averages=nullcontext)
    monkeypatch.setitem(sys.modules, "cccv_simulation.endpoint_initial_state", fake_endpoint_initial_state)
    monkeypatch.setitem(sys.modules, "cccv_simulation.rpt_protocol", fake_rpt_protocol)
    monkeypatch.setitem(sys.modules, "cccv_simulation.spatial_average", fake_spatial_average)
    monkeypatch.setitem(sys.modules, "cccv_simulation.wetted_domain_forward", fake_wetted_domain_forward)
    def extract_inventories(solution, boundary, handoff):
        if solution is native_solution.last_state:
            assert isinstance(boundary, AccessibleDomainBoundary)
            assert boundary.accessible_fraction == pytest.approx(0.9)
            assert handoff.target_fraction == pytest.approx(0.9)
        return {
            "solution": {"total_lithium_mol": 1.0},
            "boundary": {"pore_volume_m3": 1.0},
            "handoff": {"source_liquid_lithium_mol": 1.0},
        }

    monkeypatch.setattr(controls, "_extract_solution_inventories", extract_inventories)
    coupled_calls = []
    forward_calls = []

    class FakeForward:
        def _run(self, **_kwargs):
            forward_calls.append(1)
            return {
                "status": "completed",
                "step_results": probe_steps,
                "continuation_solution": native_solution,
                "continuation_state_provenance": {"completed_event": "discharge_complete"},
            }

    def fake_run_coupled(forward, **kwargs):
        coupled_calls.append(kwargs)
        result = kwargs["forward_call"]()
        return {
            "status": "completed",
            "accepted_for_continuation": True,
            "whole_cell_lithium_balance_residual_mol": 0.0,
            "boundary_update": boundary_update,
            "forward": result,
            "mechanical_lam_increment_mol": 0.0,
            "dryout_observables": {"physical_state_valid": True},
        }

    fake_wetted_domain_forward._run_coupled_boundary_cycle = fake_run_coupled
    state = object()
    boundary = object()
    handoff = object()

    class FakeEngine:
        def __init__(self):
            self.state = state
            self.boundary = boundary
            self._pending_handoff = handoff
            self.mechanical_lam_increment_mol = 0.0
            self.ec_partial_molar_volume_m3_mol = 1.0
            self.amount_tolerance_mol = 1e-8
            self.volume_tolerance_m3 = 1e-12
            self.state_provenance = {"protocol_code": "D", "completed_cycle": 400}
            self.snapshot_count = 0

        def _snapshot(self):
            self.snapshot_count += 1
            return SimpleNamespace(
                state=(
                    self.state
                    if state_isolated or self.snapshot_count == 1
                    else object()
                ),
                boundary=self.boundary,
                handoff=self._pending_handoff,
                model_time_s=1.0,
                mechanical_lam_increment_mol=0.0,
                provenance=dict(self.state_provenance),
            )

    engine = FakeEngine()
    monkeypatch.setattr(controls, "_make_engine_forward", lambda _engine: FakeForward())
    result = controls._run_isolated_0p1c_qv_probe(
        engine=engine,
        obs_qv=None,
        arm_label=arm_label,
    )

    assert len(coupled_calls) == len(forward_calls) == 1
    assert coupled_calls[0]["rpt_cycle"] == 400
    assert coupled_calls[0]["forward_call"] is not None
    assert result["arm"] == arm_label
    assert result["probe"]["main_state_isolated"] is state_isolated
    if not state_isolated:
        assert result["status"] == "failed"
        assert result["probe"]["status"] == "failed"
        assert result["probe"]["capacity_ah"] is None
        assert "main engine state" in result["failure_reason"]
        return

    assert result["status"] == "completed"
    assert result["probe"]["step_count"] == 4
    assert result["probe"]["protocol"] == "registered_0p1c_four_step_charge_discharge"
    assert [event["phase"] for event in result["probe"]["cutoff_events"]] == [
        "RPT_charge_CC",
        "RPT_charge_CV",
        "RPT_discharge_CC",
        "RPT_discharge_CV",
    ]
    assert result["probe"]["raw_net_ah"] == pytest.approx(2.75)
    assert result["probe"]["inventories_before"]["solution"]["total_lithium_mol"] == 1.0
    assert result["probe"]["inventories_after"]["boundary"]["pore_volume_m3"] == 1.0
    assert result["probe"]["whole_cell_lithium_balance_residual_mol"] == 0.0
    assert result["probe"]["physical_pore_volume_conservation_residual_m3"] == 0.0
    assert result["probe"]["main_state_isolated"] is True
    assert len(rebuild_records) == 1
    assert result["probe"]["inventories_after"]["boundary"]["pore_volume_m3"] == 1.0


def test_contrast2_matching_failure_skips_probe_and_d401():
    from types import SimpleNamespace

    import cccv_simulation.round5_cell8_controls as controls

    def fail_if_called(*_args, **_kwargs):
        pytest.fail("probe or D401 executed despite a failed matching gate")

    engine = SimpleNamespace(probe_capacity=fail_if_called, run_cycle=fail_if_called)
    continuation = controls._run_sham_probe_and_d401_if_matched(
        matching_passed=False,
        sham_engine=engine,
        sham_forward_cls=object(),
    )

    assert continuation["status"] == "indeterminate"
    assert continuation["d401_executed"] is False
    assert continuation["sham_probe"] is None
    assert continuation["d401_record"] is None
    assert continuation["d401_wall_time_s"] is None
    assert controls.SHAM_TIME_ATOL_S == 1e-3
    assert controls.SHAM_NEG_STO_ATOL == 1e-5
    assert controls.SHAM_TARGET_ELAPSED_S == 161081.856596848
    assert controls.SHAM_TARGET_NEG_STO == 0.040751813942339433


def test_contrast1_d400_projection_rejection_is_indeterminate_and_reports_diagnostics():
    from types import SimpleNamespace

    import numpy as np
    import cccv_simulation.round5_cell8_controls as controls

    rejection_reason = "EndpointStateProjectionInfeasible: scaled eps_s profile exceeds its physical upper bound"
    rejection = controls._projection_rejection_diagnostics(
        rejection_reason=rejection_reason,
        out_of_bounds_rejected_without_clipping=True,
    )
    corrected_projection = SimpleNamespace(
        eps_s_before=np.array([2.0]),
        eps_s_after=np.array([1.0]),
        eps_s_native_volume_mean=2.0,
        c_s_before_mol_m3=np.array([[1.0]]),
        c_s_after_mol_m3=np.array([[3.0]]),
        c_offset_mol_m3=2.0,
    )
    accepted_projection = SimpleNamespace(mapping=(corrected_projection, corrected_projection))
    request = SimpleNamespace(
        physical_parameters_by_name={"eps_s_n": 1.0, "eps_s_p": 1.0}
    )
    assert rejection["anchored_projection_accepted"] is False
    assert rejection["rejection_reason"] == rejection_reason
    assert rejection["clipping_performed"] is False
    assert rejection["out_of_bounds_rejected_without_clipping"] is True
    assert controls._projection_clipping_performed(accepted_projection, request) is False

    corrected_projection_clipped = SimpleNamespace(
        **{
            **vars(corrected_projection),
            "eps_s_after": np.array([0.9]),
        }
    )
    clipped_result = SimpleNamespace(mapping=(corrected_projection_clipped, corrected_projection))
    assert controls._projection_clipping_performed(clipped_result, request) is True
    probe_ok = {"probe": {"status": "completed", "main_state_isolated": True}}
    assert controls._contrast1_status(
        anchored_projection_accepted=False,
        unanchored=probe_ok,
        anchored={"probe": None},
    ) == "indeterminate"
    assert controls._contrast1_status(
        anchored_projection_accepted=True,
        unanchored=probe_ok,
        anchored={"probe": {"status": "completed", "main_state_isolated": False}},
    ) == "indeterminate"
    assert controls._contrast1_status(
        anchored_projection_accepted=True,
        unanchored=probe_ok,
        anchored={"probe": {"status": "completed", "main_state_isolated": True}},
    ) == "completed"


def test_contrast1_preserves_registered_native_checkpoint_seven_d_role():
    import ast
    import inspect

    import cccv_simulation.round5_cell8_controls as controls

    tree = ast.parse(inspect.getsource(controls.run_contrast1))
    role_arguments = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id not in {
            "build_endpoint_fixed_parameter_candidate",
            "build_endpoint_corrected_state",
        }:
            continue
        role = next(keyword.value for keyword in node.keywords if keyword.arg == "seven_d_role")
        role_arguments[node.func.id] = ast.literal_eval(role)

    assert role_arguments == {
        "build_endpoint_fixed_parameter_candidate": "native_checkpoint_preserved",
        "build_endpoint_corrected_state": "native_checkpoint_preserved",
    }


@pytest.mark.parametrize(
    "sham_probe",
    [
        {
            "status": "failed",
            "capacity_ah": 2.8,
            "main_state_isolated": True,
            "branch_state_isolated": True,
        },
        {
            "status": "completed",
            "capacity_ah": 2.8,
            "main_state_isolated": True,
            "branch_state_isolated": False,
        },
    ],
)
def test_contrast2_invalid_sham_probe_is_excluded_and_rendered(sham_probe):
    import cccv_simulation.round5_cell8_controls as controls

    isolated_probe = controls._isolated_sham_probe_comparison(
        sham_probe=sham_probe,
        rpt_capacity_ah=2.81,
    )
    assert isolated_probe["sham_conditioned_ah"] is None
    assert isolated_probe["rpt_minus_sham_0p1c_mAh"] is None
    assert isolated_probe["sham_probe_status"] == sham_probe["status"]

    report = controls.render_round2_controls_report(
        {},
        {
            "status": "completed_matched",
            "d401_executed": True,
            "isolated_0p1c_probes": isolated_probe,
            "d401_comparison": {"rpt_minus_sham_J_mAh": 12.5},
        },
    )
    assert f"`{sham_probe['status']}`" in report
    assert f"`{str(sham_probe['main_state_isolated']).lower()}`" in report
    assert f"`{str(sham_probe['branch_state_isolated']).lower()}`" in report
    assert "`12.5 mAh`" in report


@pytest.mark.parametrize(
    ("runner_name", "artifact_name"),
    [
        ("run_contrast1", "contrast1_result.json"),
        ("run_contrast2", "contrast2_result.json"),
        ("run_contrast2", "sham_conditioned_state"),
        ("run_contrast2", "sham_d401_state"),
    ],
)
def test_control_module_refuses_existing_result_and_checkpoint_outputs(
    tmp_path, runner_name, artifact_name
):
    import cccv_simulation.round5_cell8_controls as controls

    output_dir = tmp_path / runner_name
    target = output_dir / artifact_name
    if artifact_name.endswith(".json"):
        target.parent.mkdir(parents=True)
        target.write_text('{"sentinel": true}\n', encoding="utf-8")
    else:
        target.mkdir(parents=True)
        (target / "sentinel").write_text("unchanged\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        getattr(controls, runner_name)(
            repo_root=tmp_path,
            data_root=tmp_path,
            results_root=tmp_path,
            output_dir=output_dir,
        )
    if target.is_dir():
        assert (target / "sentinel").read_text(encoding="utf-8") == "unchanged\n"
    else:
        assert target.read_text(encoding="utf-8") == '{"sentinel": true}\n'


@pytest.mark.parametrize("preflight_flag", ["--preflight-contrast1", "--preflight-contrast2"])
def test_controls_cli_refuses_repeated_preflight_write(tmp_path, monkeypatch, capsys, preflight_flag):
    import cccv_simulation.round5_cell8_controls as controls
    from scripts import joule_mj1_round5_controls as controls_cli

    output_dir = tmp_path / preflight_flag.removeprefix("--")
    output_dir.mkdir()
    target = output_dir / "preflight.json"
    target.write_text('{"sentinel": true}\n', encoding="utf-8")
    monkeypatch.setattr(
        controls,
        "load_cell8_pre_rpt400_context",
        lambda **_kwargs: pytest.fail("preflight read inputs before refusing the existing output"),
    )

    code = controls_cli.main(
        [
            preflight_flag,
            "--data-root",
            str(tmp_path),
            "--results-root",
            str(tmp_path),
            "--output-dir",
            str(output_dir),
        ]
    )

    assert code == 2
    assert "refusing to overwrite preflight output" in capsys.readouterr().err
    assert target.read_text(encoding="utf-8") == '{"sentinel": true}\n'


def test_controls_cli_rejects_non_single_slurm_cpu_and_sets_thread_caps(tmp_path, monkeypatch, capsys):
    from scripts import joule_mj1_round5_controls as controls_cli

    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(name, "8")

    code = controls_cli.main(
        [
            "--run-contrast2",
            "--data-root",
            str(tmp_path),
            "--results-root",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "no_output"),
        ]
    )

    assert code == 2
    assert "SLURM_CPUS_PER_TASK=1" in capsys.readouterr().err
    assert {name: __import__("os").environ[name] for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"
    )} == {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


@pytest.mark.parametrize(
    ("contrast2_status", "d401_executed"),
    [("completed_matched", True), ("indeterminate", False)],
)
def test_render_round2_controls_report_accepts_completed_and_indeterminate(
    tmp_path, capsys, contrast2_status, d401_executed
):
    from scripts import joule_mj1_round5_controls as controls_cli

    results_root = tmp_path / "results"
    round5 = results_root / "issue-33-digital-twin/round5"
    c1_path = round5 / "contrast1_11d_start_anchor/contrast1_result.json"
    c2_path = round5 / "contrast2_rpt400_matched_sham/contrast2_result.json"
    c1_path.parent.mkdir(parents=True)
    c2_path.parent.mkdir(parents=True)
    c1 = {
        "status": "indeterminate",
        "git_commit_sha": "integrated-sha",
        "slurm_job_id": "111",
        "source_checkpoint": "pre_rpt400_state/endpoint_checkpoint.json",
        "source_phase": "rpt400_not_started_after_d400",
        "anchored_projection_accepted": False,
        "projection_rejection_reason": "EndpointStateProjectionInfeasible: D400 projection out of bounds",
        "projection_audit": {
            "clipping_performed": False,
            "out_of_bounds_rejected_without_clipping": True,
        },
        "arms": {
            "unanchored": {
                "status": "completed",
                "probe": {
                    "status": "completed",
                    "capacity_ah": 3.02,
                    "main_state_isolated": False,
                    "encoded_qv_rmse_vs_cell8_rpt400": 0.1,
                    "cutoff_events": [
                        {"phase": phase, "event_completed": True}
                        for phase in ("charge_CC", "charge_CV", "discharge_CC", "discharge_CV")
                    ],
                    "whole_cell_lithium_balance_residual_mol": 1e-12,
                    "physical_pore_volume_conservation_residual_m3": 1e-15,
                },
            },
            "anchored": {"status": "skipped_projection_rejected", "probe": None},
        },
        "comparison": {
            "unanchored_0p1c_signed_error_mAh": -20.0,
            "unanchored_0p1c_abs_error_mAh": 20.0,
            "anchored_0p1c_signed_error_mAh": None,
            "anchored_0p1c_abs_error_mAh": None,
            "anchored_improves_absolute_error": None,
            "anchored_abs_error_below_5_mAh": None,
        },
    }
    c2 = {
        "status": contrast2_status,
        "git_commit_sha": "runner-sha",
        "slurm_job_id": "222",
        "source_checkpoint": "pre_rpt400_state/endpoint_checkpoint.json",
        "d401_executed": d401_executed,
        "reused_rpt400_treatment": {"accepted_batches": 38, "completed_steps": 144},
        "matching_gate": {
            "target_elapsed_s": 161081.856596848,
            "time_residual_s": 0.0002,
            "time_atol_s": 0.001,
            "target_neg_sto": 0.040751813942339433,
            "neg_sto_residual": 2e-6,
            "neg_sto_atol": 1e-5,
        },
        "sham_conditioning": {
            "trim_duration_s": 821.0,
            "trim_coulomb_flux_c": 202.0,
            "loss_increments_mol": {"negative_sei_lithium_loss_mol": 1e-9},
            "lithium_balance_residual_mol": 1e-12,
            "pore_volume_residual_m3": 1e-15,
        },
        "isolated_0p1c_probes": {
            "sham_conditioned_ah": None,
            "sham_probe_status": "failed",
            "main_state_isolated": False,
            "branch_state_isolated": True,
            "rpt_minus_sham_0p1c_mAh": None,
        },
        "d401_comparison": {
            "shared_q400_1c_ah": 3.0,
            "reused_rpt_arm_q401_1c_ah": 2.99,
            "sham_arm_q401_1c_ah": 2.98 if d401_executed else None,
            "reused_rpt_arm_J_mAh": -10.0,
            "sham_arm_J_mAh": -20.0 if d401_executed else None,
            "rpt_minus_sham_J_mAh": 10.0 if d401_executed else None,
            "sham_d401_lithium_residual_mol": 1e-12 if d401_executed else None,
            "sham_d401_pore_volume_residual_m3": 1e-15 if d401_executed else None,
        },
    }
    c1_path.write_text(json.dumps(c1), encoding="utf-8")
    c2_path.write_text(json.dumps(c2), encoding="utf-8")

    code = controls_cli.main(["--render-report", "--results-root", str(results_root)])

    report_path = round5 / "round5_round2_controls_report.md"
    report = report_path.read_text(encoding="utf-8")
    assert code == 0
    assert "Contrast 1 status / commit / Slurm job" in report
    assert "indeterminate" in report
    assert "completed/expected `0/2`" in report
    assert (
        "- unanchored: status `failed`, capacity `未记录`, "
        "signed/absolute error `未记录` / `未记录`"
    ) in report
    assert contrast2_status in report
    assert "Sham 0.1C probe status / main-state isolated / branch-state isolated: `failed` / `false` / `true`" in report
    assert "161081.856596848 s" in report
    assert "negative_sei_lithium_loss_mol" in report
    assert "ageing_forward.py" in report and ":.17g" in report

    overwrite_dir = tmp_path / "report_overwrite"
    overwrite_dir.mkdir()
    overwrite_path = overwrite_dir / "round5_round2_controls_report.md"
    overwrite_path.write_text("sentinel\n", encoding="utf-8")
    overwrite_code = controls_cli.main(
        ["--render-report", "--results-root", str(results_root), "--output-dir", str(overwrite_dir)]
    )
    assert overwrite_code == 2
    assert "refusing to overwrite scientific output" in capsys.readouterr().err
    assert overwrite_path.read_text(encoding="utf-8") == "sentinel\n"


def _round5_boundary_update_dataclass():
    from cccv_simulation.dryout_bridge import DryoutBoundary
    from cccv_simulation.wetted_domain import SolidDomainTransfer, SolidLithiumInventory
    from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary, AccessibleDomainBoundaryUpdate

    solid = SolidLithiumInventory(1.0, 2.0, 0.0, 0.0, 0.0, 0.0)
    local = DryoutBoundary(
        pore_volume_m3=1.0,
        jelly_roll_liquid_volume_m3=1.0,
        reservoir_volume_m3=0.0,
        jelly_roll_lithium_mol=1.0,
        jelly_roll_ec_mol=1.0,
        reservoir_lithium_mol=0.0,
        reservoir_ec_mol=0.0,
        effective_wetted_fraction=1.0,
    )
    return AccessibleDomainBoundaryUpdate(
        accepted=True,
        state=AccessibleDomainBoundary(
            accessible_fraction=0.9,
            dry_pore_volume_m3=0.1,
            local=local,
            dry_solid_increment=solid,
        ),
        external_batch=None,
        external_update=None,
        solid_transfer=SolidDomainTransfer(
            fraction_before=1.0,
            fraction_after=0.9,
            wetted=solid,
            dry_increment=solid,
            transferred=solid,
        ),
        diagnostics={
            "physical_pore_volume_conservation_residual_m3": 0.0,
            "pore_volume_delta_m3": 0.0,
            "old_accessible_fraction": 1.0,
        },
        rejection_reasons=(),
        source_dfn_end_liquid_lithium_mol=1.0,
        target_mixed_liquid_lithium_mol=1.0,
    )


def test_contrast2_normalizes_real_boundary_update_and_preserves_solution(monkeypatch):
    from types import SimpleNamespace

    import cccv_simulation.round5_cell8_controls as controls
    from cccv_simulation.rpt_protocol import rebuild_boundary_and_handoff
    from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundaryUpdate

    native_solution = SimpleNamespace(last_state=object())
    forward = {"continuation_solution": native_solution, "step_results": []}
    raw_record = {
        "status": "completed",
        "accepted_for_continuation": True,
        "whole_cell_lithium_balance_residual_mol": 0.0,
        "boundary_update": _round5_boundary_update_dataclass(),
        "forward": forward,
        "dryout_observables": {"physical_state_valid": True},
    }
    assert isinstance(raw_record["boundary_update"], AccessibleDomainBoundaryUpdate)

    normalized = controls._normalize_coupled_record(raw_record)
    assert normalized["forward"] is forward
    assert normalized["forward"]["continuation_solution"] is native_solution
    assert isinstance(normalized["boundary_update"], dict)

    engine = SimpleNamespace(amount_tolerance_mol=1e-8, volume_tolerance_m3=1e-12)
    controls._check_batch_conservation(normalized, engine, label="sham_conditioning")
    boundary, handoff = rebuild_boundary_and_handoff(normalized)
    assert boundary.accessible_fraction == pytest.approx(0.9)
    assert handoff.target_fraction == pytest.approx(0.9)
    assert normalized["boundary_update"]["diagnostics"][
        "physical_pore_volume_conservation_residual_m3"
    ] == 0.0

    extracted = []

    def extract_inventories(solution, rebuilt_boundary, rebuilt_handoff):
        extracted.append((solution, rebuilt_boundary, rebuilt_handoff))
        return {
            "solution": {"total_lithium_mol": 3.0},
            "boundary": {"pore_volume_m3": rebuilt_boundary.local.pore_volume_m3},
            "handoff": {"target_liquid_lithium_mol": rebuilt_handoff.target_liquid_lithium_mol},
        }

    monkeypatch.setattr(controls, "_extract_solution_inventories", extract_inventories)
    inventories = controls._extract_solution_inventories(native_solution.last_state, boundary, handoff)
    assert extracted[0][0] is native_solution.last_state
    assert inventories["boundary"]["pore_volume_m3"] == 1.0
    assert inventories["handoff"]["target_liquid_lithium_mol"] == 1.0


def test_batch_conservation_error_surfaces_nested_diagnostics_with_outer_precedence():
    from types import SimpleNamespace

    import cccv_simulation.round5_cell8_controls as controls

    record = {
        "status": "cycle_solver_failed",
        "accepted_for_continuation": False,
        "failure_message": "outer message wins",
        "failure_traceback": None,
        "forward": {
            "status": "solver_failed",
            "failure_message": "nested message",
            "failure_traceback": "first traceback line\nsecond traceback line",
            "solver_error_event": {"z": 2, "a": "错误"},
            "failure_step_diagnostic": {"phase": "D401", "step": 3},
        },
    }

    with pytest.raises(RuntimeError) as exc_info:
        controls._check_batch_conservation(record, SimpleNamespace(), label="sham_conditioning")

    message = str(exc_info.value)
    assert "status=cycle_solver_failed" in message
    assert "accepted_for_continuation=False" in message
    assert "forward_status=solver_failed" in message
    assert "failure_message=outer message wins" in message
    assert 'solver_error_event={"a": "错误", "z": 2}' in message
    assert 'failure_step_diagnostic={"phase": "D401", "step": 3}' in message
    assert "failure_traceback=first traceback line\nsecond traceback line" in message


def test_batch_conservation_error_falls_back_per_field_and_explicitly_reports_missing_json():
    from types import SimpleNamespace

    import cccv_simulation.round5_cell8_controls as controls

    record = {
        "status": "cycle_solver_failed",
        "accepted_for_continuation": False,
        "failure_message": None,
        "failure_traceback": None,
        "solver_error_event": None,
        "forward": {
            "status": "solver_failed",
            "failure_message": "nested failure",
            "failure_traceback": "line one\nline two",
            "failure_step_diagnostic": {"event": "voltage cut-off", "index": 4},
        },
    }

    with pytest.raises(RuntimeError) as exc_info:
        controls._check_batch_conservation(record, SimpleNamespace(), label="sham_conditioning")

    message = str(exc_info.value)
    assert "failure_message=nested failure" in message
    assert 'failure_step_diagnostic={"event": "voltage cut-off", "index": 4}' in message
    assert "solver_error_event=null" in message
    assert "failure_traceback=line one\nline two" in message

    without_diagnostics = dict(record, forward={"status": "solver_failed"})
    with pytest.raises(RuntimeError) as missing_info:
        controls._check_batch_conservation(without_diagnostics, SimpleNamespace(), label="sham_conditioning")
    assert "failure_message=None" in str(missing_info.value)
    assert "failure_step_diagnostic=null" in str(missing_info.value)
    assert "solver_error_event=null" in str(missing_info.value)
    assert "failure_traceback=None" in str(missing_info.value)


def test_contrast2_solver_failure_exits_two_before_creating_scientific_outputs(
    tmp_path, monkeypatch, capsys
):
    from types import SimpleNamespace
    import sys

    import cccv_simulation.round5_cell8_controls as controls
    from scripts import joule_mj1_round5_controls as controls_cli

    pre_ckpt = SimpleNamespace(
        provenance={"protocol_code": "D", "completed_cycle": 400},
        boundary=object(),
        pending_handoff=object(),
        native_solution=object(),
        mechanical_lam_increment_mol=0.0,
        model_time_s=100.0,
    )
    context = {
        "base_engine": SimpleNamespace(ec_partial_molar_volume_m3_mol=1.0),
        "pre_ckpt": pre_ckpt,
        "post_ckpt": SimpleNamespace(),
        "rpt400_json": {"model_time_delta_s": 5.0},
        "action_history": ["DMMH"],
    }
    failure_forward = {
        "status": "solver_failed",
        "failure_message": "synthetic sham solver failure",
        "failure_traceback": "solver line one\nsolver line two",
        "solver_error_event": {"event": "voltage failure", "step": 2},
        "failure_step_diagnostic": {"phase": "sham_conditioning", "index": 2},
    }
    failed_record = {
        "status": "cycle_solver_failed",
        "accepted_for_continuation": False,
        "forward": failure_forward,
    }
    fake_forward_module = SimpleNamespace(
        _run_coupled_boundary_cycle=lambda *_args, **_kwargs: failed_record
    )
    monkeypatch.setitem(sys.modules, "cccv_simulation.spatial_average", SimpleNamespace(corrected_spatial_averages=lambda: __import__("contextlib").nullcontext()))
    monkeypatch.setitem(sys.modules, "cccv_simulation.wetted_domain_forward", fake_forward_module)
    monkeypatch.setattr(controls, "load_cell8_pre_rpt400_context", lambda **_kwargs: context)
    monkeypatch.setattr(controls, "compute_sham_conditioning_plan", lambda **_kwargs: {"target_elapsed_model_time_s": 5.0})
    monkeypatch.setattr(controls, "sham_step_specs", lambda _plan: [])
    monkeypatch.setattr(controls, "_make_engine_forward", lambda *_args, **_kwargs: object())
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")

    output_dir = tmp_path / "contrast2_rpt400_matched_sham"
    code = controls_cli.main(
        [
            "--run-contrast2",
            "--data-root",
            str(tmp_path / "data"),
            "--results-root",
            str(tmp_path / "results"),
            "--output-dir",
            str(output_dir),
        ]
    )

    assert code == 2
    stderr = capsys.readouterr().err
    assert "round5 controls failed: RuntimeError: sham_conditioning failed" in stderr
    assert "synthetic sham solver failure" in stderr
    assert "solver line one\nsolver line two" in stderr
    assert 'solver_error_event={"event": "voltage failure", "step": 2}' in stderr
    assert 'failure_step_diagnostic={"index": 2, "phase": "sham_conditioning"}' in stderr
    assert not (output_dir / "contrast2_result.json").exists()
    assert not (output_dir / "sham_conditioned_state").exists()
    assert not (output_dir / "sham_d401_state").exists()


def _install_contrast1_projection_fixture(monkeypatch, tmp_path, *, failure_at=None, failure=None):
    from types import SimpleNamespace
    import sys

    import numpy as np
    import cccv_simulation.round5_cell8_controls as controls
    from cccv_simulation.endpoint_state import EndpointCheckpoint, EndpointStateProjectionInfeasible

    def trip(stage):
        if failure_at == stage:
            raise failure

    projection = SimpleNamespace(
        eps_s_before=np.array([1.0]),
        eps_s_after=np.array([1.0]),
        eps_s_native_volume_mean=1.0,
        c_s_before_mol_m3=np.array([1.0]),
        c_s_after_mol_m3=np.array([2.0]),
        c_offset_mol_m3=1.0,
    )
    corrected = SimpleNamespace(
        mapping=(projection, projection),
        provenance={"mapping_name": "fixture"},
        solution=object(),
        inventories_before={},
        inventories_after={},
        delta_particle_lithium_mol=0.0,
    )
    request = SimpleNamespace(
        sampling_parameter_names=("eps_s_n", "eps_s_p"),
        physical_parameters_by_name={"eps_s_n": 1.0, "eps_s_p": 1.0},
    )
    candidate = SimpleNamespace(parameter_values={"candidate": 1.0})
    target_forward = SimpleNamespace(model=object(), solver=object(), var_pts={})

    def load_prior_config(_path):
        trip("load_prior_config")
        return {"prior": "decoded"}

    def build_request(*_args, **_kwargs):
        trip("build_endpoint_state_mapping_request")
        return request

    def build_candidate(*_args, **_kwargs):
        trip("build_endpoint_fixed_parameter_candidate")
        return candidate

    def make_forward(*_args, **_kwargs):
        trip("_make_engine_forward")
        return target_forward

    def build_corrected(*_args, **_kwargs):
        trip("build_endpoint_corrected_state")
        return corrected

    def evaluate(*_args, **_kwargs):
        trip("evaluate_wetted_initial_state")
        return {"candidate": "audit"}

    def rebuild(*_args, **_kwargs):
        trip("rebuild_endpoint_candidate_target_state")
        return object(), object(), {}, {"accepted": True}

    fake_endpoint_initial_state = SimpleNamespace(
        build_endpoint_corrected_state=build_corrected,
        rebuild_endpoint_candidate_target_state=rebuild,
    )
    fake_endpoint_state = SimpleNamespace(
        EndpointCheckpoint=EndpointCheckpoint,
        EndpointStateProjectionInfeasible=EndpointStateProjectionInfeasible,
        NativeEndpointContext=lambda **kwargs: SimpleNamespace(**kwargs),
    )
    fake_endpoint_target = SimpleNamespace(
        DEFAULT_PRIOR_CONFIG="fixture_prior.json",
        load_observation_qv=lambda *_args, **_kwargs: np.zeros((2, 2)),
    )
    fake_rpt_forward = SimpleNamespace(
        evaluate_wetted_initial_state=lambda *args, **kwargs: evaluate(*args, **kwargs),
        wetted_audit_runtime_kwargs=lambda *_args, **_kwargs: {"runtime_cache": None, "runtime_context_key": "fixture"},
    )
    monkeypatch.setitem(sys.modules, "cccv_simulation.endpoint_initial_state", fake_endpoint_initial_state)
    monkeypatch.setitem(sys.modules, "cccv_simulation.endpoint_state", fake_endpoint_state)
    monkeypatch.setitem(sys.modules, "cccv_simulation.endpoint_target", fake_endpoint_target)
    monkeypatch.setitem(sys.modules, "cccv_simulation.spatial_average", SimpleNamespace(corrected_spatial_averages=lambda: __import__("contextlib").nullcontext()))
    monkeypatch.setitem(sys.modules, "cccv_simulation.wetted_domain_forward", fake_rpt_forward)
    monkeypatch.setitem(sys.modules, "data_processing.mj1_raw_qv", SimpleNamespace(load_config=load_prior_config))
    monkeypatch.setitem(
        sys.modules,
        "identification_11d.endpoint_sbi",
        SimpleNamespace(
            EndpointRPTCondition=lambda **kwargs: SimpleNamespace(**kwargs),
            build_endpoint_state_mapping_request=build_request,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "identification_7d.fixed_parameters",
        SimpleNamespace(build_endpoint_fixed_parameter_candidate=build_candidate),
    )

    pre_ckpt = SimpleNamespace(
        provenance={
            "completed_event": "rpt400_not_started_after_d400",
            "state_kind": "pybamm_solution",
        },
        native_solution=object(),
        boundary=SimpleNamespace(accessible_fraction=0.9),
        pending_handoff=object(),
        mechanical_lam_increment_mol=0.0,
        model_time_s=400.0,
        seven_d_log10_values=tuple(float(i) for i in range(7)),
        sei_reference_thickness_m=5e-9,
    )
    base_engine = SimpleNamespace(candidate=SimpleNamespace(parameter_values={"fixed": 1.0}))
    context = {
        "repo_root": tmp_path,
        "data_root": tmp_path,
        "pre_path": tmp_path / "pre_rpt400_state/endpoint_checkpoint.json",
        "base_engine": base_engine,
        "pre_ckpt": pre_ckpt,
        "action_history": ["DMMH"],
    }
    monkeypatch.setattr(controls, "load_cell8_pre_rpt400_context", lambda **_kwargs: context)
    monkeypatch.setattr(controls, "_fixed_11d_phase_audit", lambda _ctx: {"source_path": "fixture"})
    monkeypatch.setattr(controls, "_registered_fixed_11d_coordinates", lambda _ctx: np.arange(11, dtype=float))
    monkeypatch.setattr(controls, "_read_json", lambda _path: {"source_member": "cell8-rpt400", "endpoint_capacity_ah": 3.1})
    monkeypatch.setattr(controls, "_make_engine_forward", make_forward)
    monkeypatch.setattr(controls, "_adopt_checkpoint_on_engine", lambda *_args, **_kwargs: SimpleNamespace())
    monkeypatch.setattr(
        controls,
        "_run_isolated_0p1c_qv_probe",
        lambda *, arm_label, **_kwargs: {
            "arm": arm_label,
            "status": "completed",
            "probe": {"status": "completed", "capacity_ah": 3.0},
        },
    )
    monkeypatch.setattr(
        controls,
        "_extract_solution_inventories",
        lambda *_args: {"solution": {}, "boundary": {}, "handoff": {}},
    )
    monkeypatch.setattr(controls, "_git_commit_sha", lambda _root: "fixture-sha")
    return controls, EndpointStateProjectionInfeasible


def test_contrast1_projection_infeasible_is_indeterminate_without_clipping(tmp_path, monkeypatch):
    from cccv_simulation.endpoint_state import EndpointStateProjectionInfeasible

    fake_failure = EndpointStateProjectionInfeasible("scaled porosity exceeds physical bound")
    controls, _ = _install_contrast1_projection_fixture(
        monkeypatch,
        tmp_path,
        failure_at="build_endpoint_corrected_state",
        failure=fake_failure,
    )
    payload = controls.run_contrast1(
        repo_root=tmp_path,
        data_root=tmp_path,
        results_root=tmp_path,
        output_dir=tmp_path / "projection_infeasible",
    )

    assert payload["status"] == "indeterminate"
    assert payload["projection_audit"]["anchored_projection_accepted"] is False
    assert payload["projection_audit"]["out_of_bounds_rejected_without_clipping"] is True
    assert payload["projection_audit"]["clipping_performed"] is False


@pytest.mark.parametrize(
    "candidate_error",
    [
        "candidate electrolyte lithium must be finite and positive",
        "candidate accessible pore volume must be finite and positive",
    ],
)
def test_contrast1_candidate_domain_value_error_is_indeterminate(tmp_path, monkeypatch, candidate_error):
    controls, _ = _install_contrast1_projection_fixture(
        monkeypatch,
        tmp_path,
        failure_at="rebuild_endpoint_candidate_target_state",
        failure=ValueError(candidate_error),
    )
    payload = controls.run_contrast1(
        repo_root=tmp_path,
        data_root=tmp_path,
        results_root=tmp_path,
        output_dir=tmp_path / "candidate_domain_rejection",
    )

    assert payload["status"] == "indeterminate"
    assert payload["projection_audit"]["anchored_projection_accepted"] is False
    assert payload["projection_audit"]["out_of_bounds_rejected_without_clipping"] is False
    assert candidate_error in payload["projection_audit"]["rejection_reason"]


@pytest.mark.parametrize(
    ("failure_at", "failure"),
    [
        ("load_prior_config", FileNotFoundError("missing prior config")),
        ("load_prior_config", ValueError("prior decode error")),
        ("build_endpoint_state_mapping_request", KeyError("missing sampling coordinate")),
        ("build_endpoint_fixed_parameter_candidate", TypeError("candidate type mismatch")),
        ("_make_engine_forward", TypeError("engine construction failed")),
        ("evaluate_wetted_initial_state", ValueError("handoff fraction mismatch")),
        ("rebuild_endpoint_candidate_target_state", ValueError("handoff fraction mismatch")),
    ],
)
def test_contrast1_unrelated_anchor_errors_propagate(tmp_path, monkeypatch, failure_at, failure):
    controls, _ = _install_contrast1_projection_fixture(
        monkeypatch,
        tmp_path,
        failure_at=failure_at,
        failure=failure,
    )

    with pytest.raises(type(failure)) as exc_info:
        controls.run_contrast1(
            repo_root=tmp_path,
            data_root=tmp_path,
            results_root=tmp_path,
            output_dir=tmp_path / f"propagate_{failure_at}",
        )
    assert str(failure) in str(exc_info.value)


def _mock_round5_slurm_python(tmp_path, monkeypatch):
    import os
    import sys

    mock_python = tmp_path / "mock_python.sh"
    call_log = tmp_path / "python_calls.log"
    mock_python.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "printf '%s\\n' \"$*\" >> \"$MOCK_PYTHON_LOG\"\n"
        "if [[ \"${1:-}\" == \"-c\" ]]; then\n"
        "  exec \"$MOCK_REAL_PYTHON\" \"$@\"\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    mock_python.chmod(0o755)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    monkeypatch.setenv("BETABATTERY_WORKTREE", str(Path(__file__).resolve().parents[1]))
    monkeypatch.setenv("BETABATTERY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("BETABATTERY_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("BETABATTERY_CONTROL_OUTPUT", str(tmp_path / "control_output"))
    monkeypatch.setenv("BETABATTERY_PYTHON", str(mock_python))
    monkeypatch.setenv("MOCK_REAL_PYTHON", sys.executable)
    monkeypatch.setenv("MOCK_PYTHON_LOG", str(call_log))
    return call_log, tmp_path / "control_output" / "preflight.json"


@pytest.mark.parametrize(
    ("contrast", "args", "plan_key"),
    [
        ("contrast1", ["contrast1", "--skip-preflight"], "plan"),
        ("contrast1", ["--skip-preflight", "contrast1"], "plan"),
        ("contrast2", ["contrast2", "--skip-preflight"], "pre_solve_fixed_plan"),
        ("contrast2", ["--skip-preflight", "contrast2"], "pre_solve_fixed_plan"),
        ("contrast2_matched", ["contrast2_matched", "--skip-preflight"], "pre_solve_fixed_plan"),
        ("contrast2_matched", ["--skip-preflight", "contrast2_matched"], "pre_solve_fixed_plan"),
    ],
)
def test_round5_slurm_skip_preflight_runs_without_modifying_preflight(
    tmp_path, monkeypatch, contrast, args, plan_key
):
    import os
    import subprocess

    call_log, preflight_path = _mock_round5_slurm_python(tmp_path, monkeypatch)
    preflight_path.parent.mkdir(parents=True)
    preflight_bytes = json.dumps(
        {"cell_id": 8, "status": "passed", plan_key: {"sentinel": "keep"}}
    ).encode("utf-8") + b"\n"
    preflight_path.write_bytes(preflight_bytes)

    completed = subprocess.run(
        ["bash", str(Path(__file__).resolve().parents[1] / "scripts/run_joule_mj1_round5_control_slurm.sh"), *args],
        cwd=tmp_path,
        env=os.environ.copy(),
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert preflight_path.read_bytes() == preflight_bytes
    invocations = call_log.read_text(encoding="utf-8").splitlines()
    assert len(invocations) == 2
    assert invocations[0].startswith("-c ")
    cli_contrast = contrast.replace("_", "-")
    assert f"--run-{cli_contrast}" in invocations[1]
    assert f"--preflight-{cli_contrast}" not in "\n".join(invocations)


@pytest.mark.parametrize(
    "preflight_content",
    [
        None,
        b"",
        b"not-json\n",
        b'{"status":"failed","cell_id":8}\n',
        b'{"status":"passed","cell_id":9}\n',
    ],
)
def test_round5_slurm_skip_preflight_fails_closed_for_bad_preflight(
    tmp_path, monkeypatch, preflight_content
):
    import os
    import subprocess

    call_log, preflight_path = _mock_round5_slurm_python(tmp_path, monkeypatch)
    preflight_path.parent.mkdir(parents=True)
    if preflight_content is not None:
        preflight_path.write_bytes(preflight_content)

    completed = subprocess.run(
        [
            "bash",
            str(Path(__file__).resolve().parents[1] / "scripts/run_joule_mj1_round5_control_slurm.sh"),
            "contrast2",
            "--skip-preflight",
        ],
        cwd=tmp_path,
        env=os.environ.copy(),
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 2
    assert completed.stderr.strip()
    assert "--run-contrast2" not in call_log.read_text(encoding="utf-8") if call_log.exists() else True
    if preflight_content is None:
        assert not preflight_path.exists()
    else:
        assert preflight_path.read_bytes() == preflight_content


@pytest.mark.parametrize(
    "preflight_content",
    [
        None,
        b"not-json\n",
        b'{"status":"passed","cell_id":8}\n',
        b'{"status":"passed","cell_id":8,"pre_solve_fixed_plan":{}}\n',
    ],
)
def test_round5_slurm_contrast1_skip_preflight_fails_closed_before_solver(
    tmp_path, monkeypatch, preflight_content
):
    import os
    import subprocess

    call_log, preflight_path = _mock_round5_slurm_python(tmp_path, monkeypatch)
    preflight_path.parent.mkdir(parents=True)
    if preflight_content is not None:
        preflight_path.write_bytes(preflight_content)

    completed = subprocess.run(
        [
            "bash",
            str(Path(__file__).resolve().parents[1] / "scripts/run_joule_mj1_round5_control_slurm.sh"),
            "contrast1",
            "--skip-preflight",
        ],
        cwd=tmp_path,
        env=os.environ.copy(),
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 2
    assert completed.stderr.strip()
    assert "--run-contrast1" not in call_log.read_text(encoding="utf-8") if call_log.exists() else True
    if preflight_content is None:
        assert not preflight_path.exists()
    else:
        assert preflight_path.read_bytes() == preflight_content


@pytest.mark.parametrize("args", [["contrast2", "--unknown"], ["contrast2", "--skip-preflight", "--skip-preflight"], ["contrast1", "extra"]])
def test_round5_slurm_rejects_unknown_or_extra_arguments(tmp_path, monkeypatch, args):
    import os
    import subprocess

    call_log, _preflight_path = _mock_round5_slurm_python(tmp_path, monkeypatch)
    completed = subprocess.run(
        ["bash", str(Path(__file__).resolve().parents[1] / "scripts/run_joule_mj1_round5_control_slurm.sh"), *args],
        cwd=tmp_path,
        env=os.environ.copy(),
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 2
    assert "usage:" in completed.stderr
    assert not call_log.exists()


def _sham_plan_checkpoints():
    from types import SimpleNamespace

    import numpy as np

    import cccv_simulation.round5_cell8_controls as controls

    n_n_max = 0.14270
    gross_delta_li_mol = 0.00017834358749846586
    delta_neg_sto = gross_delta_li_mol / n_n_max
    pre_neg_sto = controls.SHAM_TARGET_NEG_STO - delta_neg_sto

    def solution(neg_sto, pos_sto, lithium_mol):
        values = {
            "Average negative particle stoichiometry": neg_sto,
            "Average positive particle stoichiometry": pos_sto,
            "Total lithium in primary phase in negative electrode [mol]": lithium_mol,
        }
        return {
            name: SimpleNamespace(entries=np.asarray([value], dtype=np.float64))
            for name, value in values.items()
        }

    pre_ckpt = SimpleNamespace(
        native_solution=solution(pre_neg_sto, 0.51, n_n_max * pre_neg_sto)
    )
    post_ckpt = SimpleNamespace(
        native_solution=solution(controls.SHAM_TARGET_NEG_STO, 0.21, 0.0)
    )
    return controls, pre_ckpt, post_ckpt


def test_stripping_compensated_sham_plan_math_and_validation():
    controls, pre_ckpt, post_ckpt = _sham_plan_checkpoints()
    compensation_li_mol = 8.142407118475286e-05
    plan = controls.compute_sham_conditioning_plan(
        pre_ckpt=pre_ckpt,
        post_ckpt=post_ckpt,
        target_elapsed_s=controls.SHAM_TARGET_ELAPSED_S,
        stripping_compensation_li_mol=compensation_li_mol,
    )

    assert plan["stripping_compensation_li_mol"] == compensation_li_mol
    assert plan["gross_delta_li_mol"] == pytest.approx(0.00017834358749846586)
    assert plan["net_trim_delta_li_mol"] == pytest.approx(
        plan["gross_delta_li_mol"] - compensation_li_mol
    )
    assert plan["expected_trim_charge_c"] == pytest.approx(9.35131, abs=5e-5)
    assert plan["trim_duration_s"] == pytest.approx(133.590, abs=0.002)
    assert plan["rest_duration_s"] + plan["trim_duration_s"] == controls.SHAM_TARGET_ELAPSED_S

    for invalid_compensation in (-1e-8, float("nan"), float("inf"), plan["gross_delta_li_mol"]):
        with pytest.raises(ValueError, match="stripping_compensation|smaller than"):
            controls.compute_sham_conditioning_plan(
                pre_ckpt=pre_ckpt,
                post_ckpt=post_ckpt,
                target_elapsed_s=controls.SHAM_TARGET_ELAPSED_S,
                stripping_compensation_li_mol=invalid_compensation,
            )


@pytest.mark.parametrize("observed_loss", [0.0, 1e-8, float("nan"), float("inf")])
def test_stripping_provenance_rejects_non_negative_or_non_finite_loss(tmp_path, observed_loss):
    import cccv_simulation.round5_cell8_controls as controls

    source_path = (
        tmp_path
        / "issue-33-digital-twin/round5/contrast2_rpt400_matched_sham/contrast2_result.json"
    )
    source_path.parent.mkdir(parents=True)
    source_path.write_text(
        json.dumps(
            {
                "cell_id": 8,
                "status": "indeterminate",
                "slurm_job_id": "62324",
                "sham_conditioning": {
                    "loss_increments_mol": {"plating_lithium_loss_mol": observed_loss}
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="finite and negative"):
        controls._load_stripping_compensation_provenance(tmp_path)


@pytest.mark.parametrize(
    ("function_name", "artifact_name"),
    [
        ("preflight_contrast2_matched", "preflight.json"),
        ("run_contrast2_matched", "contrast2_matched_result.json"),
        ("run_contrast2_matched", "sham_conditioned_state"),
        ("run_contrast2_matched", "sham_d401_state"),
    ],
)
def test_contrast2_matched_refuses_existing_outputs_before_reading_source(
    tmp_path, monkeypatch, function_name, artifact_name
):
    import cccv_simulation.round5_cell8_controls as controls

    output_dir = tmp_path / "round2_cell8_sham"
    target = output_dir / artifact_name
    if artifact_name.endswith(".json"):
        target.parent.mkdir(parents=True)
        target.write_text('{"sentinel": true}\n', encoding="utf-8")
    else:
        target.mkdir(parents=True)
        (target / "sentinel").write_text("keep\n", encoding="utf-8")
    monkeypatch.setattr(
        controls,
        "_load_stripping_compensation_provenance",
        lambda *_args, **_kwargs: pytest.fail("read source before refusing existing outputs"),
    )

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        getattr(controls, function_name)(
            repo_root=tmp_path,
            data_root=tmp_path,
            results_root=tmp_path,
            output_dir=output_dir,
        )
    if target.is_dir():
        assert (target / "sentinel").read_text(encoding="utf-8") == "keep\n"
    else:
        assert target.read_text(encoding="utf-8") == '{"sentinel": true}\n'


@pytest.mark.parametrize(
    ("flag", "function_name"),
    [
        ("--preflight-contrast2-matched", "preflight_contrast2_matched"),
        ("--run-contrast2-matched", "run_contrast2_matched"),
    ],
)
def test_controls_cli_matched_flags_select_function_and_default_output(
    tmp_path, monkeypatch, capsys, flag, function_name
):
    from scripts import joule_mj1_round5_controls as controls_cli

    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    selected = {}

    def fake_control(**kwargs):
        selected.update(kwargs)
        return {"status": "passed"}

    monkeypatch.setattr(controls_cli, function_name, fake_control)
    code = controls_cli.main(
        [
            flag,
            "--data-root",
            str(tmp_path / "data"),
            "--results-root",
            str(tmp_path / "results"),
        ]
    )

    assert code == 0
    assert selected["output_dir"] == (
        tmp_path / "results/issue-33-digital-twin/round5/round2_cell8_sham"
    )
    assert str(selected["output_dir"]) in capsys.readouterr().out


def test_stripping_provenance_loads_fixed_round1_source(tmp_path):
    import cccv_simulation.round5_cell8_controls as controls

    source_path = (
        tmp_path
        / "issue-33-digital-twin/round5/contrast2_rpt400_matched_sham/contrast2_result.json"
    )
    source_path.parent.mkdir(parents=True)
    source_path.write_text(
        json.dumps(
            {
                "cell_id": 8,
                "status": "indeterminate",
                "slurm_job_id": "62324",
                "sham_conditioning": {
                    "loss_increments_mol": {
                        "plating_lithium_loss_mol": -8.142407118475286e-05
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    provenance = controls._load_stripping_compensation_provenance(tmp_path)
    assert provenance["source_contrast2_result"] == str(source_path.resolve())
    assert provenance["source_slurm_job_id"] == "62324"
    assert provenance["observed_plating_lithium_loss_mol"] == -8.142407118475286e-05
    assert provenance["stripping_compensation_li_mol"] == 8.142407118475286e-05
    assert provenance["stripping_compensation_charge_c"] > 0
