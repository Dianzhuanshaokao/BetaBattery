"""Pure arithmetic and metadata tests; no native build or solve."""
import json
import math

import pytest

from degradation.joule_mj1_idas_error_test import summarize_idas_error_test


def payload():
    return {
        "schema_version": 1, "captured": True, "branch": "main_state", "state_count": 3,
        "solve_call_id": 8, "captured_solve_call_id": 8, "terminal_flag": -3,
        "trial_time": 4.0, "step_size": 0.01, "order": 2,
        "error_test_failures": 3, "ck": 0.5, "suppress_algebraic": True,
        "ee": [2.0, 1000.0, 4.0], "ewt": [2.0, 10.0, 3.0],
        "id": [1.0, 0.0, 1.0], "wrms_norm": math.sqrt(160 / 3),
    }


def metadata():
    return {"state_count": 3, "y_slices": [
        {"name": "particle state", "slices": [{"start": 0, "stop": 1, "step": None}]},
        {"name": "potential", "slices": [{"start": 1, "stop": 2, "step": None}]},
        {"name": "side reaction", "slices": [{"start": 2, "stop": 3, "step": None}]},
    ]}


def test_masked_rms_uses_full_state_count_and_maps_indices():
    result = summarize_idas_error_test(payload(), metadata(), solution_flag=-3)
    assert result["status"] == "captured"
    assert result["weighted_error_rms"] == pytest.approx(math.sqrt(40 / 3))
    assert result["normalisation_count"] == 3
    assert result["included_state_count"] == 2
    assert result["ranked_components"][0]["index"] == 2
    assert result["ranked_components"][0]["state_names"] == ["side reaction"]
    assert result["ranked_components"][0]["weighted_error"] == 6.0
    assert result["physical_acceptance_checked"] is False
    json.dumps(result, allow_nan=False)


def test_unsuppressed_algebraic_component_is_included():
    p = payload(); p["suppress_algebraic"] = False
    p["wrms_norm"] = math.hypot(4, 10000, 12) / math.sqrt(3)
    result = summarize_idas_error_test(p, metadata(), solution_flag=-3)
    assert result["included_state_count"] == 3
    assert result["ranked_components"][0]["index"] == 1
    assert result["weighted_error_rms"] == pytest.approx(math.hypot(2, 5000, 6) / math.sqrt(3))


@pytest.mark.parametrize("change", [
    {"captured_solve_call_id": 7}, {"schema_version": 2},
    {"branch": "quadrature"}, {"state_count": 513},
    {"ee": [1.0]}, {"ewt": [2.0, -1.0, 3.0]},
    {"ee": [2.0, float("nan"), 4.0]}, {"id": [1, 2, 1]},
])
def test_invalid_or_unpaired_snapshots_are_not_ranked(change):
    p = payload(); p.update(change)
    result = summarize_idas_error_test(p, metadata(), solution_flag=-3)
    assert result["status"] == "invalid_snapshot"
    assert "ranked_components" not in result
    json.dumps(result, allow_nan=False)


def test_missing_and_uncaptured_are_explicit():
    assert summarize_idas_error_test(None, metadata(), solution_flag=-3)["status"] == "unavailable"
    p = payload(); p["captured"] = False
    assert summarize_idas_error_test(p, metadata(), solution_flag=-3)["status"] == "not_captured"


def test_model_count_mismatch_does_not_name_states():
    m = metadata(); m["state_count"] = 4
    result = summarize_idas_error_test(payload(), m, solution_flag=-3)
    assert result["status"] == "invalid_snapshot"


def test_successful_call_is_qualified_as_recovered_rejection():
    p = payload(); p["terminal_flag"] = 0
    result = summarize_idas_error_test(p, metadata(), solution_flag=0)
    assert result["status"] == "captured"
    assert result["terminal_error_test_failure"] is False


def test_native_return_and_outer_no_progress_flag_are_distinct():
    p = payload(); p["terminal_flag"] = 0
    result = summarize_idas_error_test(p, metadata(), solution_flag=-3)
    assert result["status"] == "captured"
    assert result["native_terminal_flag"] == 0
    assert result["solution_flag"] == -3
    assert result["solution_flag_matches_native"] is False
    assert result["terminal_error_test_failure"] is False
    assert result["captured_solve_call_id"] == result["solve_call_id"] == 8


def test_minus_three_alone_does_not_claim_terminal_trial():
    result = summarize_idas_error_test(payload(), metadata(), solution_flag=-3)
    assert result["terminal_error_test_failure"] is False
    p = payload(); p["terminal_error_test_failure"] = True
    assert summarize_idas_error_test(p, metadata(), solution_flag=-3)["terminal_error_test_failure"] is True


def test_uncaptured_configuration_status_is_preserved():
    p = payload(); p.update(captured=False, capture_status="unsupported_configuration")
    assert summarize_idas_error_test(p, metadata(), solution_flag=-3)["reason"] == "unsupported_configuration"


def test_finite_large_rms_does_not_overflow_before_normalisation():
    p = payload(); p.update(state_count=512, ee=[1e308] * 512,
                            ewt=[1.0] * 512, id=[1.0] * 512,
                            wrms_norm=1e308)
    result = summarize_idas_error_test(p, {"state_count": 512}, solution_flag=-3)
    assert result["weighted_error_rms"] == pytest.approx(5e307)
    json.dumps(result, allow_nan=False)


def test_uncaptured_call_preserves_native_flag_for_outer_guard_diagnosis():
    p = payload(); p.update(captured=False, terminal_flag=0,
                            capture_status="no_main_state_reject")
    result = summarize_idas_error_test(p, metadata(), solution_flag=-3)
    assert result["native_terminal_flag"] == 0
    assert result["solution_flag"] == -3
    assert result["solution_flag_matches_native"] is False
    assert "ranked_components" not in result
