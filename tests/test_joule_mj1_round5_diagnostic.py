from __future__ import annotations

import pytest

from cccv_simulation.round5_preregistration import (
    FIXED_DENOMINATOR,
    PREREGISTERED_INTERVALS,
    PREREGISTERED_THRESHOLDS,
    evaluate_threshold,
    score_interval,
    score_preregistered_cohort,
)


def _entry(*, observed_start=3.1, simulated_start=3.1, observed_q201=None, simulated_q201=None):
    start_cycle, end_cycle = 200, 300
    observed_q = {
        cycle: 3.1 - 0.001 * (cycle - start_cycle)
        for cycle in range(start_cycle, end_cycle + 1)
    }
    simulated_q = dict(observed_q)
    if observed_q201 is not None:
        observed_q[201] = observed_q201
    if simulated_q201 is not None:
        simulated_q[201] = simulated_q201
    return {
        "cell_id": 9,
        "start_cycle": start_cycle,
        "end_cycle": end_cycle,
        "action": "M",
        "status": "completed",
        "observed_0p1c_ah": {"start": 3.1, "end": 3.0},
        "simulated_0p1c_ah": {"start": simulated_start, "end": 3.0},
        "observed_1c_ah_by_cycle": {str(k): v for k, v in observed_q.items()},
        "simulated_1c_ah_by_cycle": {str(k): v for k, v in simulated_q.items()},
        "simulated_chain": {
            "chain_id": "cell9:rpt200->m201-300",
            "q_start": {
                "job_id": "job-before",
                "cycle_number": start_cycle,
                "protocol_code": "M",
                "source_type": "accepted_ageing_cycle_record",
                "status": "completed",
                "accepted_for_continuation": True,
            },
            "continuation_checkpoint": {
                "source_job_id": "job-before",
                "cycle_number": start_cycle,
                "full_rpt_protocol_complete": True,
            },
            "continuation_job_id": "job-after",
            "cycle_records": [
                {
                    "cycle_number": cycle,
                    "job_id": "job-after",
                    "protocol_code": "M",
                    "status": "completed",
                    "accepted_for_continuation": True,
                }
                for cycle in range(start_cycle + 1, end_cycle + 1)
            ],
        },
    }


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


def test_identical_unshifted_curves_pass_and_use_a_verified_continuation_chain():
    result = score_interval(_entry())

    assert result["status"] == "scored"
    assert result["simulated_chain_provenance"]["valid"] is True
    assert result["metrics"]["j_observed_mAh"] == pytest.approx(-1.0)
    assert result["metrics"]["j_simulated_mAh"] == pytest.approx(-1.0)
    assert result["metrics"]["one_c_rmse_mAh"] == pytest.approx(0.0)
    assert result["passed_all_gates"] is True
    assert result["release_ready"] is False
    assert result["parameter_truth_available"] is False
    assert result["verdict_emitted"] is False
    assert result["exact_waveform_match"] is False


def test_curve_offset_is_not_removed_or_translated_before_scoring():
    entry = _entry()
    entry["simulated_1c_ah_by_cycle"] = {
        str(cycle): value + 0.001
        for cycle, value in ((int(key), value) for key, value in entry["simulated_1c_ah_by_cycle"].items())
    }
    entry["simulated_chain"]["q_start"]["source_type"] = "accepted_ageing_cycle_record"
    result = score_interval(entry)

    assert result["metrics"]["one_c_rmse_mAh"] == pytest.approx(1.0)
    assert result["metrics"]["one_c_mae_mAh"] == pytest.approx(1.0)
    assert result["metrics"]["one_c_signed_bias_mAh"] == pytest.approx(1.0)


def test_capacity_endpoint_error_is_strictly_less_than_five_mAh():
    exact = _entry(simulated_start=3.105)
    exact["simulated_0p1c_ah"]["end"] = 3.005
    below = _entry(simulated_start=3.104999)
    below["simulated_0p1c_ah"]["end"] = 3.004999

    exact_result = score_interval(exact)
    below_result = score_interval(below)

    assert exact_result["gates"]["start_0p1c_abs_error_mAh"]["passed"] is False
    assert exact_result["gates"]["end_0p1c_abs_error_mAh"]["passed"] is False
    assert below_result["gates"]["start_0p1c_abs_error_mAh"]["passed"] is True
    assert below_result["gates"]["end_0p1c_abs_error_mAh"]["passed"] is True


def test_j_sign_gate_applies_at_three_mAh_but_not_below_three():
    at_boundary = score_interval(
        _entry(observed_q201=3.103, simulated_q201=3.097)
    )
    below_boundary = score_interval(
        _entry(observed_q201=3.102999, simulated_q201=3.097)
    )

    assert at_boundary["gates"]["j_abs_error_mAh"]["passed"]
    assert not at_boundary["gates"]["j_same_sign_when_observed_magnitude_at_least_3_mAh"]["passed"]
    assert not below_boundary["gates"]["j_same_sign_when_observed_magnitude_at_least_3_mAh"]["condition_applies"]
    assert below_boundary["gates"]["j_same_sign_when_observed_magnitude_at_least_3_mAh"]["passed"]


def test_probe_or_cross_chain_q_start_cannot_score_j_even_if_numeric_error_is_small():
    entry = _entry()
    entry["simulated_chain"]["q_start"]["source_type"] = "isolated_probe"
    result = score_interval(entry)

    assert result["gates"]["j_same_continuous_chain"]["passed"] is False
    assert result["gates"]["j_abs_error_mAh"]["passed"] is False
    assert result["gates"]["j_same_sign_when_observed_magnitude_at_least_3_mAh"]["passed"] is False
    assert result["passed_all_gates"] is False


def test_missing_failed_and_unexpected_cells_preserve_denominator_six():
    valid = _entry()
    failed = dict(valid, status="failed", cell_id=13, start_cycle=400, end_cycle=500)
    replacement = dict(valid, cell_id=8)
    result = score_preregistered_cohort([valid, failed, replacement])

    assert FIXED_DENOMINATOR == 6
    assert result["actual_denominator"] == 6
    assert result["passed_interval_count"] == 1
    assert result["unexpected_cell_ids_ignored"] == [8]
    assert [row["cell_id"] for row in result["intervals"]] == [
        interval["cell_id"] for interval in PREREGISTERED_INTERVALS
    ]
    assert sum(row["status"] == "unscorable" for row in result["intervals"]) == 5
    assert result["cohort_passed"] is False


def test_wrong_interval_or_duplicate_cell_is_not_a_replacement():
    wrong = _entry()
    wrong["end_cycle"] = 400
    duplicate = _entry()
    result = score_preregistered_cohort([wrong, duplicate])

    first = result["intervals"][0]
    assert first["status"] == "unscorable"
    assert first["failure_reason"] == "duplicate_fixed_cell_entries"
    assert result["actual_denominator"] == 6
    assert result["passed_interval_count"] == 0

    wrong_only = score_preregistered_cohort([wrong])
    assert wrong_only["intervals"][0]["failure_reason"] == "fixed_interval_identity_mismatch"
    assert wrong_only["passed_interval_count"] == 0


def test_malformed_json_rows_do_not_remove_fixed_denominator_slots():
    result = score_preregistered_cohort([None, "not-an-interval"])

    assert result["actual_denominator"] == FIXED_DENOMINATOR
    assert result["scored_interval_count"] == 0
    assert result["passed_interval_count"] == 0
