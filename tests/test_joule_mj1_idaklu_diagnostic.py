import gc
import hashlib
import json
import os
import threading
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from degradation import joule_mj1_idaklu_diagnostic as idaklu_diagnostic
from degradation.joule_mj1_idaklu_diagnostic import summarize_idaklu_failure


class FakeSolverError(Exception):
    pass


class FakeScalar:
    def __init__(self, value):
        self.value = value


class FakeVariable:
    def __init__(self, name, scale=1.0, reference=0.0):
        self.name = name
        self.scale = scale
        self.reference = reference


class FakePybamm:
    __version__ = "26.4.3"
    SolverError = FakeSolverError
    Scalar = FakeScalar

    class IDAKLUSolver:
        def _post_process_solution(self, sol, model):
            raise FakeSolverError("IDA_CONV_FAIL")


class RawSolution:
    def __init__(self, *, flag=-4, t=None, y=None, yp=None, y_term=None):
        self.flag = flag
        if t is not None:
            self.t = t
        if y is not None:
            self.y = y
        if yp is not None:
            self.yp = yp
        if y_term is not None:
            self.y_term = y_term


def _error_with_idaklu_frame(raw, model):
    solver = FakePybamm.IDAKLUSolver()
    try:
        solver._post_process_solution(raw, model)
    except FakeSolverError as error:
        return error
    raise AssertionError("fake IDAKLU post-processor did not raise")


def _model(state_count, y_slices=None):
    return SimpleNamespace(
        len_rhs_and_alg=state_count,
        y_slices={} if y_slices is None else y_slices,
    )


def test_summarizes_bounded_native_arrays_and_simple_variable_metadata():
    raw = RawSolution(
        t=np.array([0.0, 1.0, 2.0]),
        y=np.array([10.0, 20.0, 11.0, 21.0, 12.0, 22.0]),
        yp=np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        y_term=np.array([12.0, 22.0]),
    )
    variable = FakeVariable("Negative concentration", FakeScalar(3.0), 0.5)
    model = _model(2, {variable: [slice(0, 2)]})

    snapshot = summarize_idaklu_failure(_error_with_idaklu_frame(raw, model), FakePybamm)

    assert snapshot["status"] == "captured"
    assert snapshot["raw_solution"]["flag"] == {"available": True, "value": -4}
    assert snapshot["raw_solution"]["t"]["tail_values"] == [0.0, 1.0, 2.0]
    assert snapshot["raw_solution"]["t"]["tail_hex"] == [
        float(0.0).hex(), float(1.0).hex(), float(2.0).hex(),
    ]
    assert snapshot["raw_solution"]["yp"]["shape"] == [6]
    assert snapshot["raw_solution"]["yp"]["dtype"] == "float64"
    assert snapshot["raw_solution"]["y_term"]["shape"] == [2]
    last_state = snapshot["raw_solution"]["y"]["last_state"]
    assert last_state["layout"] == "(t, n_states)"
    assert last_state["raw_scaled_values"] == [12.0, 22.0]
    assert last_state["finite_count"] == 2
    assert last_state["minimum"] == 12.0
    assert last_state["maximum"] == 22.0
    assert len(last_state["sha256"]) == 64
    assert snapshot["model"]["y_slices"][0] == {
        "name": "Negative concentration",
        "slices": [{"start": 0, "stop": 2, "step": None}],
        "scale": {"available": True, "value": 3.0},
        "reference": {"available": True, "value": 0.5},
    }
    json.dumps(snapshot, allow_nan=False)


def test_summarizes_last_returned_yp_row_as_raw_scaled_derivative():
    raw = RawSolution(
        t=np.array([0.0, 1.0, 2.0]),
        y=np.array([10.0, 20.0, 11.0, 21.0, 12.0, 22.0]),
        yp=np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    )

    snapshot = summarize_idaklu_failure(
        _error_with_idaklu_frame(raw, _model(2)), FakePybamm
    )

    yp_last_state = snapshot["raw_solution"]["yp"]["last_state"]
    assert yp_last_state["sample_scope"] == "one_returned_last_time_row"
    assert yp_last_state["raw_scaled_values"] == [5.0, 6.0]
    assert snapshot["raw_solution"]["yp"]["last_state_reason"] == "captured"
    interpretation = snapshot["interpretation"]["derivative_values"]
    assert "not a failed Newton iterate" in interpretation
    assert "not asserted to equal failure time" in interpretation
    assert "no physical residual" in interpretation
    json.dumps(snapshot, allow_nan=False)


def test_missing_native_fields_are_individually_reported():
    snapshot = summarize_idaklu_failure(
        _error_with_idaklu_frame(RawSolution(), _model(0)), FakePybamm
    )

    assert snapshot["raw_solution"]["flag"]["value"] == -4
    for field in ("t", "y", "yp", "y_term"):
        assert snapshot["raw_solution"][field]["available"] is False
        assert snapshot["raw_solution"][field]["reason"] == "attribute_missing"
    assert snapshot["raw_solution"]["y"]["last_state"] is None
    assert snapshot["raw_solution"]["yp"]["last_state"] is None
    assert snapshot["raw_solution"]["yp"]["last_state_reason"] == "array_unsupported"
    json.dumps(snapshot, allow_nan=False)


def test_empty_yp_has_no_last_state():
    raw = RawSolution(
        t=np.array([0.0, 1.0]), y=np.array([1.0, 2.0]), yp=np.array([])
    )

    snapshot = summarize_idaklu_failure(
        _error_with_idaklu_frame(raw, _model(1)), FakePybamm
    )

    assert snapshot["raw_solution"]["yp"]["shape"] == [0]
    assert snapshot["raw_solution"]["yp"]["last_state"] is None
    assert snapshot["raw_solution"]["yp"]["last_state_reason"] == "layout_mismatch"
    json.dumps(snapshot, allow_nan=False)


def test_mismatched_yp_layout_has_no_last_state():
    raw = RawSolution(
        t=np.array([0.0, 1.0]), y=np.array([1.0, 2.0]), yp=np.arange(3.0)
    )

    snapshot = summarize_idaklu_failure(
        _error_with_idaklu_frame(raw, _model(1)), FakePybamm
    )

    assert snapshot["raw_solution"]["yp"]["last_state"] is None
    assert snapshot["raw_solution"]["yp"]["last_state_reason"] == "layout_mismatch"
    json.dumps(snapshot, allow_nan=False)


def test_null_and_nonfinite_yp_have_no_fabricated_values():
    class NullYpRaw(RawSolution):
        def __init__(self):
            super().__init__(t=np.array([0.0, 1.0]), y=np.array([1.0, 2.0]))
            self.yp = None

    null_snapshot = summarize_idaklu_failure(
        _error_with_idaklu_frame(NullYpRaw(), _model(1)), FakePybamm
    )
    assert null_snapshot["raw_solution"]["yp"]["available"] is True
    assert null_snapshot["raw_solution"]["yp"]["supported"] is False
    assert null_snapshot["raw_solution"]["yp"]["last_state"] is None
    assert (
        null_snapshot["raw_solution"]["yp"]["last_state_reason"]
        == "array_unsupported"
    )

    nonfinite_snapshot = summarize_idaklu_failure(
        _error_with_idaklu_frame(
            RawSolution(
                t=np.array([0.0, 1.0]),
                y=np.array([1.0, 2.0]),
                yp=np.array([np.nan, np.inf]),
            ),
            _model(1),
        ),
        FakePybamm,
    )
    yp_last_state = nonfinite_snapshot["raw_solution"]["yp"]["last_state"]
    assert yp_last_state["raw_scaled_values"] == [None]
    assert yp_last_state["finite_count"] == 0
    assert yp_last_state["nonfinite_count"] == 1
    assert yp_last_state["minimum"] is None
    assert yp_last_state["maximum"] is None
    json.dumps(null_snapshot, allow_nan=False)
    json.dumps(nonfinite_snapshot, allow_nan=False)


def test_non_idaklu_traceback_frame_is_not_scanned_for_sol_locals():
    raw = RawSolution(t=np.array([0.0]), y=np.array([1.0]))

    def unrelated_solver_frame(sol, model):
        raise FakeSolverError("not the registered IDAKLU frame")

    try:
        unrelated_solver_frame(raw, _model(1))
    except FakeSolverError as error:
        snapshot = summarize_idaklu_failure(error, FakePybamm)

    assert snapshot["status"] == "post_process_frame_not_found"
    assert snapshot["post_process_frame_found"] is False
    assert "raw_solution" not in snapshot
    json.dumps(snapshot, allow_nan=False)


def test_non_numeric_y_is_reported_without_state_interpretation():
    raw = RawSolution(t=np.array([0.0, 1.0]), y=np.array(["x", "y"]))
    snapshot = summarize_idaklu_failure(
        _error_with_idaklu_frame(raw, _model(1)), FakePybamm
    )

    assert snapshot["raw_solution"]["y"]["available"] is True
    assert snapshot["raw_solution"]["y"]["last_state"] is None
    assert snapshot["raw_solution"]["y"]["last_state_reason"] == "non_numeric_dtype"
    json.dumps(snapshot, allow_nan=False)


def test_nonfinite_last_state_is_sample_scoped_and_json_safe():
    raw = RawSolution(
        t=np.array([0.0, 1.0]),
        y=np.array([np.nan, np.inf, -np.inf, 2.0]),
    )
    snapshot = summarize_idaklu_failure(
        _error_with_idaklu_frame(raw, _model(2)), FakePybamm
    )

    last_state = snapshot["raw_solution"]["y"]["last_state"]
    assert last_state["sample_scope"] == "one_returned_last_time_row"
    assert last_state["raw_scaled_values"] == [None, 2.0]
    assert last_state["finite_count"] == 1
    assert last_state["nonfinite_count"] == 1
    assert last_state["minimum"] == last_state["maximum"] == 2.0
    json.dumps(snapshot, allow_nan=False)


class GuardedArray(np.ndarray):
    """ndarray subclass that fails if the diagnostic reads an unbounded region."""

    def __new__(cls, values, max_read):
        result = np.asarray(values).view(cls)
        result.max_read = max_read
        result.read_sizes = []
        return result

    def __array_finalize__(self, source):
        self.max_read = getattr(source, "max_read", 512)
        self.read_sizes = getattr(source, "read_sizes", [])

    def __getitem__(self, key):
        value = super().__getitem__(key)
        size = int(np.asarray(value).size)
        self.read_sizes.append(size)
        if size > self.max_read:
            raise AssertionError(f"attempted to read {size} values")
        return value


def test_large_histories_are_only_sliced_at_the_tail_and_last_state():
    time_count = 10_000
    state_count = 32
    raw_t = GuardedArray(np.arange(time_count, dtype=np.float64), max_read=8)
    raw_y = GuardedArray(
        np.arange(time_count * state_count, dtype=np.float64), max_read=512
    )
    raw_yp = GuardedArray(
        np.arange(time_count * state_count, dtype=np.float64), max_read=512
    )
    raw = RawSolution(t=raw_t, y=raw_y, yp=raw_yp)

    snapshot = summarize_idaklu_failure(
        _error_with_idaklu_frame(raw, _model(state_count)), FakePybamm
    )

    assert len(snapshot["raw_solution"]["t"]["tail_values"]) == 8
    assert len(snapshot["raw_solution"]["y"]["last_state"]["raw_scaled_values"]) == 32
    assert len(snapshot["raw_solution"]["yp"]["last_state"]["raw_scaled_values"]) == 32
    assert max(raw_t.read_sizes) <= 8
    assert max(raw_y.read_sizes) <= 512
    assert max(raw_yp.read_sizes) <= 512


def test_state_vector_over_limit_is_not_sampled():
    state_count = 513
    raw = RawSolution(
        t=np.array([0.0, 1.0]),
        y=np.arange(2 * state_count, dtype=np.float64),
    )
    snapshot = summarize_idaklu_failure(
        _error_with_idaklu_frame(raw, _model(state_count)), FakePybamm
    )

    assert snapshot["model"]["state_count"] == state_count
    assert snapshot["raw_solution"]["y"]["last_state"] is None
    assert snapshot["raw_solution"]["y"]["last_state_reason"] == "state_limit_exceeded"
    raw.yp = np.arange(2 * state_count, dtype=np.float64)
    snapshot = summarize_idaklu_failure(
        _error_with_idaklu_frame(raw, _model(state_count)), FakePybamm
    )
    assert snapshot["raw_solution"]["yp"]["last_state"] is None
    assert snapshot["raw_solution"]["yp"]["last_state_reason"] == "state_limit_exceeded"


def test_empty_time_axis_refuses_last_state_extraction():
    raw = RawSolution(t=np.array([], dtype=np.float64), y=np.array([], dtype=np.float64))
    snapshot = summarize_idaklu_failure(
        _error_with_idaklu_frame(raw, _model(1)), FakePybamm
    )

    assert snapshot["raw_solution"]["t"]["tail_values"] == []
    assert snapshot["raw_solution"]["y"]["last_state"] is None
    assert snapshot["raw_solution"]["y"]["last_state_reason"] == "empty_time_axis"


def test_longdouble_state_dtype_is_not_interpreted():
    if np.dtype(np.longdouble).itemsize <= 8:
        pytest.skip("platform longdouble is no wider than float64")
    raw = RawSolution(
        t=np.array([0.0, 1.0]),
        y=np.array([1.0, 2.0], dtype=np.longdouble),
    )
    snapshot = summarize_idaklu_failure(
        _error_with_idaklu_frame(raw, _model(1)), FakePybamm
    )

    assert snapshot["raw_solution"]["y"]["numeric_dtype"] is False
    assert snapshot["raw_solution"]["y"]["last_state"] is None
    assert snapshot["raw_solution"]["y"]["last_state_reason"] == "dtype_itemsize_exceeds_8"
    json.dumps(snapshot, allow_nan=False)


def test_y_slices_are_capped_and_symbolic_scale_is_not_evaluated():
    class ForbiddenSymbol:
        def evaluate(self, *args, **kwargs):
            raise AssertionError("diagnostic must not evaluate symbols")

    variables = {
        FakeVariable(f"state-{index:02d}", scale=ForbiddenSymbol()): [
            slice(index, index + 1)
        ]
        for index in range(70)
    }
    raw = RawSolution(t=np.array([0.0, 1.0]), y=np.array([1.0, 2.0]))
    snapshot = summarize_idaklu_failure(
        _error_with_idaklu_frame(raw, _model(1, variables)), FakePybamm
    )

    assert len(snapshot["model"]["y_slices"]) == 64
    assert snapshot["model"]["y_slices_truncated"] is True
    assert snapshot["model"]["y_slices"][0]["scale"] == {
        "available": False,
        "reason": "not_simple_scalar_or_numeric",
    }
    json.dumps(snapshot, allow_nan=False)


def test_version_drift_is_rejected_before_traceback_inspection():
    class DriftedPybamm(FakePybamm):
        __version__ = "26.4.4"

    error = FakeSolverError("unrelated")
    with pytest.raises(RuntimeError, match="require[s]? PyBaMM 26.4.3"):
        summarize_idaklu_failure(error, DriftedPybamm)


def test_traceback_walk_stops_after_48_frames():
    def recurse(remaining):
        if remaining == 0:
            raise FakeSolverError("no IDAKLU frame")
        return recurse(remaining - 1)

    try:
        recurse(60)
    except FakeSolverError as error:
        snapshot = summarize_idaklu_failure(error, FakePybamm)

    assert snapshot["status"] == "post_process_frame_not_found"
    assert snapshot["frames_examined"] == 48
    assert snapshot["frame_search_truncated"] is True
    json.dumps(snapshot, allow_nan=False)


def test_snapshot_does_not_retain_traceback_or_raw_solution_references():
    class WeakRaw(RawSolution):
        pass

    raw = WeakRaw(t=np.array([0.0, 1.0]), y=np.array([1.0, 2.0]))
    raw_ref = weakref.ref(raw)
    error = _error_with_idaklu_frame(raw, _model(1))
    snapshot = summarize_idaklu_failure(error, FakePybamm)

    del raw
    del error
    gc.collect()

    assert raw_ref() is None
    assert snapshot["status"] == "captured"
    json.dumps(snapshot, allow_nan=False)


def test_reads_isolated_native_error_test_snapshot_from_same_raw_solution():
    raw = RawSolution(flag=-3, t=np.array([1.0]), y=np.array([2.0]), yp=np.array([0.0]))
    raw.error_test_snapshot = {
        "schema_version": 1, "captured": True, "branch": "main_state",
        "state_count": 1, "solve_call_id": 4, "captured_solve_call_id": 4,
        "terminal_flag": -3, "terminal_error_test_failure": True,
        "trial_time": 1.01, "step_size": 0.01, "order": 1,
        "error_test_failures": 2, "ck": 0.5, "suppress_algebraic": False,
        "wrms_norm": 4.0, "ee": [2.0], "ewt": [2.0], "id": [1.0],
    }
    model = _model(1, {FakeVariable("particle state"): [slice(0, 1)]})
    result = summarize_idaklu_failure(_error_with_idaklu_frame(raw, model), FakePybamm)
    native = result["native_error_test"]
    assert native["status"] == "captured"
    assert native["ranked_components"][0]["state_names"] == ["particle state"]
    assert native["weighted_error_rms"] == 2.0
    assert native["native_terminal_flag"] == -3
    assert result["raw_solution"]["y"]["last_state"]["raw_scaled_values"] == [2.0]
    json.dumps(result, allow_nan=False)


def test_native_observer_absent_preserves_original_snapshot_shape():
    result = summarize_idaklu_failure(
        _error_with_idaklu_frame(RawSolution(), _model(0)), FakePybamm
    )
    assert "native_error_test" not in result


def test_malformed_native_error_test_does_not_discard_original_failure():
    raw = RawSolution(flag=-3)
    raw.error_test_snapshot = {"captured": True}
    result = summarize_idaklu_failure(_error_with_idaklu_frame(raw, _model(1)), FakePybamm)
    assert result["native_error_test"]["status"] == "invalid_snapshot"


def test_corrected_trial_reader_is_opt_in_and_uses_original_failure_context(monkeypatch):
    from degradation import joule_mj1_idas_error_test as reader

    raw = RawSolution(flag=-3, t=np.array([1.0]), y=np.array([2.0]))
    raw.error_test_snapshot = {
        "schema_version": 1, "captured": True, "branch": "main_state",
        "state_count": 1, "solve_call_id": 8, "captured_solve_call_id": 8,
        "terminal_flag": 0, "terminal_error_test_failure": False,
        "trial_time": 1.0, "step_size": 0.01, "order": 1,
        "error_test_failures": 1, "ck": 0.5, "suppress_algebraic": False,
        "ee": [4.0], "ewt": [1.0], "id": [1.0], "wrms_norm": 4.0,
    }
    seen = []

    def read_trial(path, context):
        seen.append((path, context["native_error_test"].copy()))
        return {"status": "captured", "trial_y": [3.0], "trial_yp": [4.0]}

    monkeypatch.setattr(reader, "read_idas_corrected_trial", read_trial, raising=False)
    monkeypatch.delenv("BETABATTERY_IDAS_ERROR_TRIAL_PATH", raising=False)
    error = _error_with_idaklu_frame(raw, _model(1))
    original = summarize_idaklu_failure(error, FakePybamm)
    assert not seen
    assert "native_corrected_trial" not in original

    monkeypatch.setenv("BETABATTERY_IDAS_ERROR_TRIAL_PATH", "run-owned/trial.json")
    result = summarize_idaklu_failure(error, FakePybamm)
    assert result["native_corrected_trial"]["trial_y"] == [3.0]
    assert seen[0][0] == "run-owned/trial.json"
    assert seen[0][1]["native_terminal_flag"] == 0
    assert seen[0][1]["solution_flag"] == -3
    assert result["raw_solution"] == original["raw_solution"]
    assert str(error) == "IDA_CONV_FAIL"


def test_corrected_trial_observer_error_does_not_replace_solver_error(monkeypatch):
    from degradation import joule_mj1_idas_error_test as reader

    def broken_reader(*args):
        raise OSError("trial file unavailable")

    monkeypatch.setattr(reader, "read_idas_corrected_trial", broken_reader, raising=False)
    monkeypatch.setenv("BETABATTERY_IDAS_ERROR_TRIAL_PATH", "run-owned/trial.json")
    error = _error_with_idaklu_frame(RawSolution(flag=-3), _model(1))
    result = summarize_idaklu_failure(error, FakePybamm)
    assert result["native_corrected_trial"]["status"] == "unavailable"
    assert result["raw_solution"]["flag"]["value"] == -3
    assert str(error) == "IDA_CONV_FAIL"


def test_corrected_trial_file_pairs_native_success_with_outer_failure(tmp_path, monkeypatch):
    raw = RawSolution(flag=-3, t=np.array([1.0]), y=np.array([2.0]))
    raw.error_test_snapshot = {
        "schema_version": 1, "captured": True, "branch": "main_state",
        "state_count": 1, "solve_call_id": 8, "captured_solve_call_id": 8,
        "terminal_flag": 0, "terminal_error_test_failure": False,
        "trial_time": 1.01, "step_size": 0.01, "order": 1,
        "error_test_failures": 1, "ck": 0.5, "suppress_algebraic": False,
        "ee": [4.0], "ewt": [1.0], "id": [1.0], "wrms_norm": 4.0,
    }
    path = tmp_path / "corrected_trial.json"
    path.write_text(json.dumps({
        "schema_version": 1, "kind": "idas_lte_corrected_trial",
        "capture_status": "captured", "solve_call_id": 8,
        "captured_solve_call_id": 8, "terminal_flag": 0, "state_count": 1,
        "trial_time": 1.01, "step_size": 0.01, "order": 1, "ck": 0.5,
        "trial_y": [3.0], "trial_yp": [4.0],
        "nonfinite_counts": dict(trial_y=0, trial_yp=0, trial_time=0, step_size=0, ck=0),
        "semantics": "nls_converged_lte_rejected_corrected_trial",
    }))
    monkeypatch.setenv("BETABATTERY_IDAS_ERROR_TRIAL_PATH", str(path))
    result = summarize_idaklu_failure(_error_with_idaklu_frame(raw, _model(1)), FakePybamm)
    trial = result["native_corrected_trial"]
    assert trial["status"] == "captured"
    assert trial["trial_y"] == [3.0]
    assert trial["trial_yp"] == [4.0]
    assert trial["terminal_error_test_failure"] is False
    assert result["raw_solution"]["y"]["last_state"]["raw_scaled_values"] == [2.0]
    assert result["raw_solution"]["flag"]["value"] == -3


def _step_observer_pybamm(step):
    class BaseSolver:
        def step(self, *args, **kwargs):
            return step(self, *args, **kwargs)

    class IDAKLUSolver(BaseSolver):
        pass

    return SimpleNamespace(
        __version__="26.4.3", BaseSolver=BaseSolver, IDAKLUSolver=IDAKLUSolver
    )


def _observe_step_stderr(pybamm, fd, records, *, max_capture_bytes=65536,
                         get_step_identity=None, context_identity=None,
                         publish_record=None):
    return idaklu_diagnostic.observe_idaklu_step_stderr(
        pybamm,
        get_step_identity=get_step_identity or (lambda solver, args, kwargs: None),
        publish_record=publish_record or records.append,
        context_identity=context_identity or {
            "candidate_id": "candidate-7", "rpt_cycle": 100, "batch_index": 11,
        },
        stderr_fd=fd,
        max_capture_bytes=max_capture_bytes,
    )


def test_step_stderr_observer_recognizes_the_actual_40318_ic_fail_logger_tag(tmp_path):
    message = (
        b"[ERROR][rank 0][/project/sundials/src/idas/idas_ic.c:1410]"
        b"[IDAICFailFlag] The linesearch algorithm failed: step too small or too many backtracks.\n"
    )
    with (tmp_path / "stderr.log").open("w+b") as stream:
        records = []
        fd = stream.fileno()
        module = _step_observer_pybamm(lambda solver: os.write(fd, message))
        with _observe_step_stderr(module, fd, records):
            module.IDAKLUSolver().step()
    assert records[-1]["stderr"]["text"] == message.decode()
    assert records[-1]["stderr"]["native_ic_pattern_present"] == "present"


def test_step_stderr_observer_binds_installed_pybamm_dispatch_without_calling_solver(tmp_path):
    import pybamm

    original = pybamm.BaseSolver.step
    assert pybamm.IDAKLUSolver.step is original
    records = []
    with (tmp_path / "stderr.log").open("w+b") as stream:
        with _observe_step_stderr(pybamm, stream.fileno(), records):
            assert pybamm.IDAKLUSolver.step is pybamm.BaseSolver.step
            assert pybamm.BaseSolver.step.__wrapped__ is original
    assert pybamm.BaseSolver.step is original
    assert records == []


def test_step_stderr_observer_does_not_swallow_operator_interrupt_after_return(tmp_path):
    module = _step_observer_pybamm(lambda solver: object())
    original = module.BaseSolver.step
    records = []

    def publish(record):
        records.append(record)
        if record["event"] == "terminal":
            raise KeyboardInterrupt("operator interrupt")

    with (tmp_path / "stderr.log").open("w+b") as stream:
        with pytest.raises(KeyboardInterrupt, match="operator interrupt"):
            with _observe_step_stderr(module, stream.fileno(), records, publish_record=publish):
                module.IDAKLUSolver().step()
    assert module.BaseSolver.step is original


def test_step_stderr_observer_preserves_step_call_and_reads_only_new_bytes(tmp_path):
    path = tmp_path / "stderr.log"
    path.write_bytes(b"existing bytes\n")
    with path.open("r+b") as stream:
        stream.seek(0, 2)
        fd = stream.fileno()
        written = b"IDACalcIC failed in stub\n"
        result = object()
        observed = {}

        def original_step(solver, *args, **kwargs):
            observed["args"] = args
            observed["kwargs"] = kwargs
            observed["count"] = observed.get("count", 0) + 1
            observed["started_seen"] = [r["event"] for r in records]
            os.write(fd, written)
            observed["offset_after_write"] = os.lseek(fd, 0, os.SEEK_CUR)
            return result

        pybamm = _step_observer_pybamm(original_step)
        original_method = pybamm.BaseSolver.step
        records = []
        identity = {"step_index": 3, "phase": "REST2"}
        solver = pybamm.IDAKLUSolver()
        positional = (object(), object(), 0.25)
        keywords = {"inputs": {"sentinel": 9}, "save": False}

        def publish(record):
            records.append(record)
            if record["event"] == "terminal":
                raise OSError("terminal record sink failed")

        with _observe_step_stderr(
            pybamm, fd, records,
            get_step_identity=lambda owner, args, kwargs: identity,
            publish_record=publish,
        ):
            assert solver.step(*positional, **keywords) is result

        assert pybamm.BaseSolver.step is original_method
        assert observed["count"] == 1
        assert observed["args"] == positional
        assert observed["kwargs"] == keywords
        assert observed["started_seen"] == ["started"]
        assert os.lseek(fd, 0, os.SEEK_CUR) == observed["offset_after_write"]
        assert path.read_bytes() == b"existing bytes\n" + written
        assert [record["event"] for record in records] == ["started", "terminal"]
        terminal = records[1]
        assert terminal["step_status"] == "returned"
        assert terminal["context_identity"]["candidate_id"] == "candidate-7"
        assert terminal["context_identity"]["rpt_cycle"] == 100
        assert terminal["context_identity"]["batch_index"] == 11
        assert terminal["callback_step_identity"] == identity
        assert terminal["stderr"]["text"] == written.decode()
        assert terminal["stderr"]["new_bytes"] == len(written)
        assert terminal["stderr"]["start_offset"] == len(b"existing bytes\n")
        assert terminal["stderr"]["end_offset"] == len(b"existing bytes\n") + len(written)
        assert terminal["stderr"]["sha256"] == hashlib.sha256(written).hexdigest()
        assert terminal["stderr"]["device"] == path.stat().st_dev
        assert terminal["stderr"]["inode"] == path.stat().st_ino
        assert terminal["stderr"]["capture_truncated"] is False
        assert terminal["stderr"]["native_ic_pattern_present"] == "present"
        assert len(terminal["stderr"]["sha256"]) == 64
        assert terminal["stderr"]["native_ic_call_count_observed"] is False
        assert terminal["stderr"]["association_scope"] == "python_BaseSolver.step_call_window"
        assert terminal["pid"] == os.getpid()
        assert terminal["call_ordinal"] == 1
        assert "raw_return" not in terminal and "physical_verdict" not in terminal


def test_step_stderr_observer_preserves_original_exception_identity_and_restores(tmp_path):
    path = tmp_path / "stderr.log"
    with path.open("w+b") as stream:
        fd = stream.fileno()
        error = FakeSolverError("step failed")
        records = []

        def original_step(solver, *args, **kwargs):
            os.write(fd, b"solver diagnostic\n")
            raise error

        pybamm = _step_observer_pybamm(original_step)
        original_method = pybamm.BaseSolver.step
        solver = pybamm.IDAKLUSolver()

        def publish(record):
            records.append(record)
            if record["event"] == "terminal":
                raise OSError("terminal record sink failed")

        with _observe_step_stderr(pybamm, fd, records, publish_record=publish):
            with pytest.raises(FakeSolverError) as captured:
                solver.step("sentinel")

        assert captured.value is error
        assert pybamm.BaseSolver.step is original_method
        assert records[-1]["event"] == "terminal"
        assert records[-1]["step_status"] == "raised"
        assert records[-1]["callback_step_identity"] is None
        assert records[-1]["stderr"]["native_ic_pattern_present"] == "not_observed"


def test_step_stderr_observer_refuses_pipe_before_call(tmp_path):
    read_fd, write_fd = os.pipe()
    calls = []
    records = []
    pybamm = _step_observer_pybamm(
        lambda solver, *args, **kwargs: calls.append((args, kwargs))
    )
    original_method = pybamm.BaseSolver.step
    try:
        with pytest.raises(RuntimeError, match="regular file"):
            with _observe_step_stderr(pybamm, write_fd, records):
                pass
        assert calls == []
        assert pybamm.BaseSolver.step is original_method
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_step_stderr_observer_reports_truncated_capture_without_absence_claim(tmp_path):
    path = tmp_path / "stderr.log"
    with path.open("w+b") as stream:
        fd = stream.fileno()
        records = []
        body = b"IDACalcIC failure detail follows"
        pybamm = _step_observer_pybamm(
            lambda solver, *args, **kwargs: (os.write(fd, body), object())[1]
        )
        with _observe_step_stderr(pybamm, fd, records, max_capture_bytes=8):
            pybamm.IDAKLUSolver().step()

    stderr = records[-1]["stderr"]
    assert stderr["new_bytes"] == len(body)
    assert stderr["captured_bytes"] == 8
    assert stderr["capture_truncated"] is True
    assert stderr["text"] == body[-8:].decode()
    assert stderr["native_ic_pattern_present"] == "unknown_truncated"


def test_step_stderr_observer_rejects_nested_context_and_restores_outer_method(tmp_path):
    path = tmp_path / "stderr.log"
    with path.open("w+b") as stream:
        fd = stream.fileno()
        pybamm = _step_observer_pybamm(lambda solver, *args, **kwargs: None)
        original_method = pybamm.BaseSolver.step
        records = []
        with _observe_step_stderr(pybamm, fd, records):
            with pytest.raises(RuntimeError, match="already active"):
                with _observe_step_stderr(pybamm, fd, records):
                    pass
        assert pybamm.BaseSolver.step is original_method


def test_step_stderr_observer_fails_before_step_if_started_record_cannot_publish(tmp_path):
    path = tmp_path / "stderr.log"
    with path.open("w+b") as stream:
        fd = stream.fileno()
        calls = []
        pybamm = _step_observer_pybamm(
            lambda solver, *args, **kwargs: calls.append((args, kwargs))
        )
        original_method = pybamm.BaseSolver.step

        def fail_publish(record):
            raise OSError("cannot publish start")

        with pytest.raises(OSError, match="cannot publish start"):
            with _observe_step_stderr(
                pybamm, fd, [], publish_record=fail_publish
            ):
                pybamm.IDAKLUSolver().step("must-not-run")

        assert calls == []
        assert pybamm.BaseSolver.step is original_method


def test_step_stderr_observer_rejects_version_drift_before_patching(tmp_path):
    path = tmp_path / "stderr.log"
    with path.open("w+b") as stream:
        fd = stream.fileno()
        calls = []
        pybamm = _step_observer_pybamm(
            lambda solver, *args, **kwargs: calls.append((args, kwargs))
        )
        pybamm.__version__ = "26.4.4"
        original_method = pybamm.BaseSolver.step

        with pytest.raises(RuntimeError, match="requires PyBaMM 26.4.3"):
            with _observe_step_stderr(pybamm, fd, []):
                pybamm.IDAKLUSolver().step("must-not-run")

        assert calls == []
        assert pybamm.BaseSolver.step is original_method


def test_step_stderr_observer_rejects_concurrent_context(tmp_path):
    path = tmp_path / "stderr.log"
    with path.open("w+b") as stream:
        fd = stream.fileno()
        pybamm = _step_observer_pybamm(lambda solver, *args, **kwargs: None)
        entered = threading.Event()
        release = threading.Event()
        thread_errors = []

        def hold_context():
            try:
                with _observe_step_stderr(pybamm, fd, []):
                    entered.set()
                    if not release.wait(timeout=5):
                        raise TimeoutError("observer context release timed out")
            except Exception as error:
                thread_errors.append(error)

        worker = threading.Thread(target=hold_context)
        worker.start()
        try:
            assert entered.wait(timeout=5)
            with pytest.raises(RuntimeError, match="already active"):
                with _observe_step_stderr(pybamm, fd, []):
                    pass
        finally:
            release.set()
            worker.join(timeout=5)

        assert not worker.is_alive()
        assert thread_errors == []
