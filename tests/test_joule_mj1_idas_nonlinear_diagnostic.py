"""Pure wire-format reader tests; no native build, import, or solver call."""
import json
import math
from pathlib import Path
import re

import pytest

from degradation.joule_mj1_idas_nonlinear_diagnostic import (
    read_idas_nls_failure_log,
)


PREFIX = "BETABATTERY_IDAS_NLS_FAILURE "


def record(**changes):
    value = {
        "schema_version": 1,
        "kind": "idas_nls_failure",
        "solve_call_id": 3021837,
        "terminal_flag": -4,
        "raw_nflag": -4,
        "tn": 1.25,
        "h": 0.01,
        "order": 2,
        "cj": 100.0,
        "state_count": 3,
        "capture_status": "captured",
        "predictor_y": [1.0, 2.0, 3.0],
        "predictor_yp": [4.0, 5.0, 6.0],
        "correction": [0.1, 0.2, 0.3],
        "nonfinite_counts": {
            "tn": 0,
            "h": 0,
            "cj": 0,
            "predictor_y": 0,
            "predictor_yp": 0,
            "correction": 0,
        },
    }
    value.update(changes)
    return value


def rate_rejection(**changes):
    value = {
        "capture_status": "captured",
        "iteration": 2,
        "current_norm": 1.25,
        "initial_norm": 4.0,
        "rate": 0.5,
        "threshold": 0.1,
        "tolerance": 0.01,
        "state_count": 3,
        "delta": [0.1, 0.2, 0.3],
        "ewt": [1.0, 1.1, 1.2],
        "nonfinite_counts": {
            "current_norm": 0,
            "initial_norm": 0,
            "rate": 0,
            "threshold": 0,
            "tolerance": 0,
            "delta": 0,
            "ewt": 0,
        },
    }
    value.update(changes)
    return value


def write_log(tmp_path, *lines):
    path = tmp_path / "solver.stderr"
    path.write_bytes(b"\n".join(line if isinstance(line, bytes) else line.encode() for line in lines))
    return path


def metadata(state_count=3):
    return {"state_count": state_count}


def encoded(value):
    return PREFIX + json.dumps(value, allow_nan=False, separators=(",", ":"))


def read(path, *, call_id=3021837, flag=-4, state_count=3):
    return read_idas_nls_failure_log(
        path,
        solve_call_id=call_id,
        terminal_flag=flag,
        model_metadata=metadata(state_count),
    )


def test_reads_only_exact_paired_record_and_qualifies_raw_buffers(tmp_path):
    unrelated = record(solve_call_id=8)
    path = write_log(
        tmp_path,
        "normal stderr output",
        encoded(unrelated),
        encoded(record()),
        "another unrelated line",
    )

    result = read(path)

    assert result["status"] == "captured"
    assert result["data_status"] == "finite"
    assert result["solve_call_id"] == 3021837
    assert result["terminal_flag"] == -4
    assert result["raw_nflag"] == -4
    assert result["state_count"] == 3
    assert result["predictor_y"] == [1.0, 2.0, 3.0]
    assert result["predictor_yp"] == [4.0, 5.0, 6.0]
    assert result["correction"] == [0.1, 0.2, 0.3]
    assert result["failed_Newton_state_claimed"] is False
    assert result["physical_acceptance_checked"] is False
    json.dumps(result, allow_nan=False)


def test_reports_same_call_different_terminal_flag(tmp_path):
    path = write_log(tmp_path, encoded(record(terminal_flag=-3)))

    result = read(path)

    assert result["status"] == "identity_mismatch"
    assert result["failed_Newton_state_claimed"] is False
    assert result["physical_acceptance_checked"] is False


def test_reports_identity_mismatch_when_other_call_is_present(tmp_path):
    path = write_log(tmp_path, encoded(record(solve_call_id=8)))

    result = read(path)
    assert result["status"] == "identity_mismatch"
    assert result["mismatched_record_count"] == 1


def test_reports_missing_when_no_prefixed_record_is_present(tmp_path):
    path = write_log(tmp_path, "normal solver stderr", "")

    assert read(path)["status"] == "missing"


def test_duplicate_exact_records_are_ambiguous(tmp_path):
    line = encoded(record())
    path = write_log(tmp_path, line, line)

    result = read(path)

    assert result["status"] == "ambiguous"
    assert result["matching_record_count"] == 2
    assert "predictor_y" not in result


def test_truncated_oversized_target_record_is_reported(tmp_path):
    line = encoded(record()) + (" " * 66000)
    path = write_log(tmp_path, line)

    result = read(path)

    assert result["status"] == "invalid_record"
    assert result["reason"] == "line_too_long"


def test_nonfinite_values_are_null_and_counted(tmp_path):
    value = record(
        tn=None,
        predictor_y=[1.0, None, 3.0],
        predictor_yp=[None, 5.0, None],
        correction=[0.1, 0.2, None],
        nonfinite_counts={
            "tn": 1,
            "h": 0,
            "cj": 0,
            "predictor_y": 1,
            "predictor_yp": 2,
            "correction": 1,
        },
    )
    result = read(write_log(tmp_path, encoded(value)))

    assert result["status"] == "captured"
    assert result["data_status"] == "contains_nonfinite"
    assert result["tn"] is None
    assert result["predictor_y"] == [1.0, None, 3.0]
    assert result["nonfinite_counts"]["predictor_yp"] == 2
    json.dumps(result, allow_nan=False)


def test_c_style_negative_zero_token_keeps_its_sign(tmp_path):
    line = encoded(record()).replace(
        '"predictor_y":[1.0,2.0,3.0]',
        '"predictor_y":[-0,2.0,3.0]',
    )
    assert '"predictor_y":[-0,2.0,3.0]' in line

    result = read(write_log(tmp_path, line))

    assert result["status"] == "captured"
    assert result["predictor_y"][0] == 0.0
    assert math.copysign(1.0, result["predictor_y"][0]) == -1.0


def test_optional_iteration_metadata_is_retained_when_available(tmp_path):
    value = record(nls_current_iteration=3, nls_iteration_getter_flag=0)

    result = read(write_log(tmp_path, encoded(value)))

    assert result["status"] == "captured"
    assert result["nls_current_iteration"] == 3
    assert result["nls_iteration_getter_flag"] == 0
    assert result["nls_iteration_status"] == "available"


def test_optional_iteration_metadata_reports_getter_unavailable(tmp_path):
    value = record(nls_current_iteration=None, nls_iteration_getter_flag=-1)

    result = read(write_log(tmp_path, encoded(value)))

    assert result["status"] == "captured"
    assert result["nls_current_iteration"] is None
    assert result["nls_iteration_getter_flag"] == -1
    assert result["nls_iteration_status"] == "unavailable"


def test_old_payload_without_optional_iteration_fields_is_not_recorded(tmp_path):
    result = read(write_log(tmp_path, encoded(record())))

    assert result["status"] == "captured"
    assert result["nls_iteration_status"] == "not_recorded"
    assert "nls_current_iteration" not in result
    assert "nls_iteration_getter_flag" not in result


def test_old_payload_without_rate_rejection_is_not_recorded(tmp_path):
    result = read(write_log(tmp_path, encoded(record())))

    assert result["status"] == "captured"
    assert result["rate_rejection_status"] == "not_recorded"
    assert "rate_rejection" not in result


def test_explicit_null_rate_rejection_is_not_observed(tmp_path):
    result = read(write_log(tmp_path, encoded(record(rate_rejection=None))))

    assert result["status"] == "captured"
    assert result["rate_rejection_status"] == "not_observed"
    assert "rate_rejection" not in result


def test_rate_rejection_retains_same_point_metadata_and_vectors(tmp_path):
    value = record(
        raw_nflag=902,
        nls_current_iteration=3,
        nls_iteration_getter_flag=0,
        rate_rejection=rate_rejection(),
    )

    result = read(write_log(tmp_path, encoded(value)))

    assert result["status"] == "captured"
    assert result["rate_rejection_status"] == "captured"
    assert result["nls_current_iteration"] == 3
    assert result["rate_rejection"]["iteration"] == 2
    assert result["rate_rejection"]["state_count"] == result["state_count"] == 3
    assert result["rate_rejection"]["delta"] == [0.1, 0.2, 0.3]
    assert result["rate_rejection"]["ewt"] == [1.0, 1.1, 1.2]
    assert result["rate_rejection"]["data_status"] == "finite"
    assert result["data_status"] == "finite"
    json.dumps(result, allow_nan=False)


def test_rate_rejection_is_independent_of_optional_getter_pair(tmp_path):
    value = record(raw_nflag=902, rate_rejection=rate_rejection())

    result = read(write_log(tmp_path, encoded(value)))

    assert result["status"] == "captured"
    assert result["nls_iteration_status"] == "not_recorded"
    assert result["rate_rejection_status"] == "captured"
    assert result["rate_rejection"]["iteration"] == 2


def test_rate_rejection_state_count_must_match_parent_and_model(tmp_path):
    value = record(
        raw_nflag=902,
        rate_rejection=rate_rejection(
            state_count=2,
            delta=[0.1, 0.2],
            ewt=[1.0, 1.1],
        ),
    )

    result = read(write_log(tmp_path, encoded(value)))

    assert result["status"] == "invalid_record"


def test_rate_rejection_iteration_must_match_successful_parent_getter(tmp_path):
    value = record(
        raw_nflag=902,
        nls_current_iteration=4,
        nls_iteration_getter_flag=0,
        rate_rejection=rate_rejection(iteration=2),
    )

    result = read(write_log(tmp_path, encoded(value)))

    assert result["status"] == "invalid_record"


@pytest.mark.parametrize("iteration", [0, True, 1.0])
def test_rate_rejection_callback_iteration_must_be_positive_integer(tmp_path, iteration):
    value = record(raw_nflag=902, rate_rejection=rate_rejection(iteration=iteration))

    result = read(write_log(tmp_path, encoded(value)))

    assert result["status"] == "invalid_record"


def test_rate_rejection_vectors_allow_exactly_512_states(tmp_path):
    count = 512
    vectors = [float(i) for i in range(count)]
    value = record(
        raw_nflag=902,
        state_count=count,
        predictor_y=vectors,
        predictor_yp=vectors,
        correction=vectors,
        rate_rejection=rate_rejection(
            state_count=count,
            delta=vectors,
            ewt=vectors,
        ),
        nonfinite_counts={
            "tn": 0,
            "h": 0,
            "cj": 0,
            "predictor_y": 0,
            "predictor_yp": 0,
            "correction": 0,
        },
    )

    result = read(write_log(tmp_path, encoded(value)), state_count=count)

    assert result["status"] == "captured"
    assert len(result["rate_rejection"]["delta"]) == count
    assert len(result["rate_rejection"]["ewt"]) == count


def test_rate_rejection_vectors_above_512_states_are_rejected(tmp_path):
    count = 513
    vectors = [0.0] * count
    value = record(
        raw_nflag=902,
        state_count=count,
        capture_status="state_limit",
        predictor_y=[],
        predictor_yp=[],
        correction=[],
        rate_rejection=rate_rejection(
            state_count=count,
            delta=vectors,
            ewt=vectors,
        ),
        nonfinite_counts={
            "tn": 0,
            "h": 0,
            "cj": 0,
            "predictor_y": 0,
            "predictor_yp": 0,
            "correction": 0,
        },
    )

    result = read(write_log(tmp_path, encoded(value)), state_count=count)

    assert result["status"] == "invalid_record"


def test_rate_rejection_nonfinite_values_are_null_counted_and_merged(tmp_path):
    rate = rate_rejection(
        current_norm=None,
        delta=[0.1, None, 0.3],
        nonfinite_counts={
            "current_norm": 1,
            "initial_norm": 0,
            "rate": 0,
            "threshold": 0,
            "tolerance": 0,
            "delta": 1,
            "ewt": 0,
        },
    )
    value = record(raw_nflag=902, rate_rejection=rate)

    result = read(write_log(tmp_path, encoded(value)))

    assert result["status"] == "captured"
    assert result["rate_rejection_status"] == "captured"
    assert result["rate_rejection"]["current_norm"] is None
    assert result["rate_rejection"]["delta"] == [0.1, None, 0.3]
    assert result["rate_rejection"]["data_status"] == "contains_nonfinite"
    assert result["data_status"] == "contains_nonfinite"
    json.dumps(result, allow_nan=False)


def test_rate_rejection_object_requires_raw_rate_test_rejection_flag(tmp_path):
    value = record(raw_nflag=-4, rate_rejection=rate_rejection())

    result = read(write_log(tmp_path, encoded(value)))

    assert result["status"] == "invalid_record"


@pytest.mark.parametrize(
    "iteration,getter_flag",
    [(None, 0), (3, -1)],
)
def test_iteration_and_getter_flag_null_consistency_is_validated(
    tmp_path, iteration, getter_flag
):
    value = record(
        nls_current_iteration=iteration,
        nls_iteration_getter_flag=getter_flag,
    )

    result = read(write_log(tmp_path, encoded(value)))

    assert result["status"] == "invalid_record"


@pytest.mark.parametrize(
    "iteration,getter_flag",
    [(True, 0), (3, True)],
)
def test_boolean_is_not_an_iteration_integer(tmp_path, iteration, getter_flag):
    value = record(
        nls_current_iteration=iteration,
        nls_iteration_getter_flag=getter_flag,
    )

    result = read(write_log(tmp_path, encoded(value)))

    assert result["status"] == "invalid_record"


@pytest.mark.parametrize(
    "optional_field",
    ["nls_current_iteration", "nls_iteration_getter_flag"],
)
def test_optional_iteration_fields_must_appear_as_a_pair(tmp_path, optional_field):
    fields = {
        "nls_current_iteration": 3,
        "nls_iteration_getter_flag": 0,
    }
    fields.pop(optional_field)
    result = read(write_log(tmp_path, encoded(record(**fields))))

    assert result["status"] == "invalid_record"


def test_legacy_39310_real_log_replays_without_iteration_metadata():
    log_path = (
        Path(__file__).resolve().parents[1]
        / "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/dfn_expression_audit/ocp_candidate/rpt_probe/native_build/39310/logs/rpt-capture.err"
    )
    if not log_path.is_file():
        pytest.skip("ignored historical 39310 capture log is unavailable")

    result = read_idas_nls_failure_log(
        log_path,
        solve_call_id=3021837,
        terminal_flag=-4,
        model_metadata={"state_count": 185},
    )

    assert result["status"] == "captured"
    assert result["solve_call_id"] == 3021837
    assert result["terminal_flag"] == -4
    assert result["nls_iteration_status"] == "not_recorded"
    assert "nls_current_iteration" not in result
    assert "nls_iteration_getter_flag" not in result


@pytest.mark.parametrize(
    "capture_status",
    ["state_limit", "unsupported_configuration", "vector_unavailable"],
)
def test_uncaptured_status_is_preserved_without_arrays(tmp_path, capture_status):
    value = record(
        capture_status=capture_status,
        predictor_y=[],
        predictor_yp=[],
        correction=[],
    )
    result = read(write_log(tmp_path, encoded(value)))

    assert result["status"] == "not_captured"
    assert result["capture_status"] == capture_status
    assert result["predictor_y"] == []
    assert result["failed_Newton_state_claimed"] is False
    json.dumps(result, allow_nan=False)


def test_state_limit_preserves_large_state_count_without_captured_arrays(tmp_path):
    value = record(
        state_count=600,
        capture_status="state_limit",
        predictor_y=[],
        predictor_yp=[],
        correction=[],
    )
    result = read(write_log(tmp_path, encoded(value)), state_count=600)

    assert result["status"] == "not_captured"
    assert result["capture_status"] == "state_limit"
    assert result["state_count"] == 600
    assert result["predictor_y"] == []
    assert result["nonfinite_counts"]["correction"] == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"solve_call_id": True},
        {"terminal_flag": True},
        {"raw_nflag": 0},
        {"raw_nflag": True},
        {"schema_version": True},
        {"state_count": True},
        {"state_count": 4},
        {"predictor_y": [1.0, 2.0]},
        {"predictor_yp": [1.0, 2.0, 3.0, 4.0]},
        {"nonfinite_counts": {"tn": True}},
        {
            "nonfinite_counts": {
                "tn": 0,
                "h": 0,
                "cj": 0,
                "predictor_y": 1,
                "predictor_yp": 0,
                "correction": 0,
            }
        },
        {"unexpected": 1},
        {"tn": "NaN"},
    ],
)
def test_invalid_fields_or_identity_are_rejected(tmp_path, changes):
    result = read(write_log(tmp_path, encoded(record(**changes))))

    assert result["status"] == "invalid_record"
    assert result["failed_Newton_state_claimed"] is False
    assert result["physical_acceptance_checked"] is False
    json.dumps(result, allow_nan=False)


def test_nonstandard_json_nan_is_rejected(tmp_path):
    line = encoded(record()).replace('"tn":1.25', '"tn":NaN')
    result = read(write_log(tmp_path, line))

    assert result["status"] == "invalid_record"


def test_array_limit_and_metadata_limit_are_enforced(tmp_path):
    too_many = record(
        state_count=513,
        predictor_y=[0.0] * 513,
        predictor_yp=[0.0] * 513,
        correction=[0.0] * 513,
        nonfinite_counts={
            "tn": 0,
            "h": 0,
            "cj": 0,
            "predictor_y": 0,
            "predictor_yp": 0,
            "correction": 0,
        },
    )
    path = write_log(tmp_path, encoded(too_many))

    assert read(path, state_count=513)["status"] == "invalid_record"
    assert read(path, state_count=True)["status"] == "invalid_request"


def test_malformed_target_record_and_missing_file_are_explicit(tmp_path):
    malformed = (
        PREFIX
        + '{"solve_call_id":3021837,"terminal_flag":-4,"broken":'
    )
    assert read(write_log(tmp_path, malformed))["status"] == "invalid_record"
    assert read(tmp_path / "missing.stderr")["status"] == "missing"


def test_malformed_oversized_integer_does_not_escape_reader(tmp_path):
    line = PREFIX + '{"solve_call_id":' + ("9" * 5000) + ',"terminal_flag":-4}'

    assert read(write_log(tmp_path, line))["status"] == "invalid_record"


def test_reader_rejects_boolean_requested_identity(tmp_path):
    path = write_log(tmp_path, encoded(record()))
    result = read_idas_nls_failure_log(
        path,
        solve_call_id=True,
        terminal_flag=-4,
        model_metadata=metadata(),
    )
    assert result["status"] == "invalid_request"


def _producer_patch():
    return (Path(__file__).resolve().parents[1]
        / "src/degradation/joule_mj1_idas_nonlinear_diagnostic.patch").read_text()


def test_c_producer_wire_keys_and_prefix_match_reader():
    from degradation import joule_mj1_idas_nonlinear_diagnostic as reader

    patch = _producer_patch()
    keys = set(re.findall(r'\\"([A-Za-z_][A-Za-z0-9_]*)\\":', patch))
    assert reader._RECORD_FIELDS | reader._OPTIONAL_RECORD_FIELDS <= keys
    assert reader._RATE_RECORD_FIELDS <= keys
    assert '\\"rate_rejection\\":' in patch
    assert '"' + reader._PREFIX.decode() + '"' in patch
    assert "#define IDA_NLS_FAILURE_LINE_CAP 65536" in patch
    assert "IDA_NLS_FAILURE_MAX_STATES IDA_ERROR_TEST_SNAPSHOT_MAX_STATES" in patch


def test_c_producer_patch_preserves_public_interface_and_solver_state():
    patch = _producer_patch()
    targets = {
        left
        for left, right in re.findall(r"^diff --git a/(\S+) b/(\S+)$", patch, re.M)
        if left == right
    }
    assert targets == {
        "src/idas/idas.c", "src/idas/idas_nls.c", "src/idas/idas_impl.h",
        "src/idas/idas_io.c",
    }
    assert "include/idas/idas.h" not in patch
    added = "\n".join(line[1:] for line in patch.splitlines()
        if line.startswith("+") and not line.startswith("+++"))
    mem_writes = set(re.findall(r"IDA_mem->(\w+)\s*(?:=(?!=)|\+=|-=|\+\+|--)", added))
    assert mem_writes <= {"ida_nls_rate_rejection"}
    # The new observer resets only its private pending copy, never solver state.
    assert re.findall(r"memset\(\s*([^,]+),", added) == ["trial"]
    assert "IDAErrorTrialSnapshot* trial = &IDA_mem->ida_error_trial_snapshot;" in added
    assert "IDASolve(" not in added and "IDACalcIC(" not in added


def test_c_producer_gates_terminal_same_call_before_emission():
    patch = _producer_patch()
    assert patch.index("nflag = IDANls(IDA_mem)") < patch.index(
        "IDACaptureNlsFailureAttempt(IDA_mem, nflag, &nls_failure)")
    assert "if (kflag < 0 && nls_failure.active)" in patch
    assert "observer->solve_call_id != snapshot->solve_call_id" in patch
    assert "observer == NULL || !observer->enabled || observer->solve_call_id <= 0" in patch
    assert "errno = saved_errno" in patch
