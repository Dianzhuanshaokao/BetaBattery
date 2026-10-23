import gc
import inspect
import json
import weakref

import numpy as np
import pybamm
import pytest

from degradation.joule_mj1_time_diagnostic import capture_solution_time_failure


def _install_solver_call_guards(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("real PyBaMM simulation/integrator execution is forbidden")

    monkeypatch.setattr(pybamm.Simulation, "solve", forbidden)
    monkeypatch.setattr(pybamm.CasadiSolver, "_integrate_single", forbidden)
    monkeypatch.setattr(pybamm.CasadiSolver, "create_integrator", forbidden)
    monkeypatch.setattr(pybamm.CasadiSolver, "_run_integrator", forbidden)


def _synthetic_safe_frame(previous, current, t, dt, t_window, **extra_locals):
    namespace = {
        "__name__": "pybamm.solvers.casadi_solver",
    }
    arguments = ["solution", "current_step_sol", "t", "dt", "t_window"]
    arguments.extend(extra_locals)
    signature = ", ".join(arguments)
    source = (
        f"def _integrate_single({signature}):\n"
        "    return solution + current_step_sol\n"
    )
    exec(source, namespace)
    values = {
        "solution": previous,
        "current_step_sol": current,
        "t": t,
        "dt": dt,
        "t_window": t_window,
        **extra_locals,
    }
    return namespace["_integrate_single"], values


def _descriptor():
    return inspect.getattr_static(pybamm.Solution, "_ensure_sorted_t")


def test_legal_segments_and_intra_segment_duplicates_preserve_original_behavior():
    first = np.asarray([0.0, 1.0, 1.0, 2.0])
    second = np.asarray([2.5, 3.0])
    originals = [first.copy(), second.copy()]
    events = []
    descriptor = _descriptor()

    with capture_solution_time_failure(events.append):
        assert pybamm.Solution._ensure_sorted_t([first, second], "all_ts") is None

    assert events == []
    assert _descriptor() is descriptor
    for actual, expected in zip([first, second], originals, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ("current_start", "expected_difference"),
    [(2.0, 0.0), (1.5, -0.5), (1.0, -1.0)],
)
def test_cross_segment_duplicate_overlap_and_backstep_are_diagnosed_exactly(
    current_start, expected_difference,
):
    first = np.asarray([0.0, 2.0])
    second = np.asarray([current_start, 3.0])
    originals = [first.copy(), second.copy()]
    events = []

    with capture_solution_time_failure(events.append):
        with pytest.raises(ValueError, match="strictly increasing across all segments"):
            pybamm.Solution._ensure_sorted_t([first, second], "all_ts")

    assert len(events) == 1
    event = events[0]
    assert event["exception_type"] == "ValueError"
    assert event["name"] == "all_ts"
    assert event["segment_count"] == 2
    assert event["finite_summary"] == {
        "finite_segment_count": 2,
        "nonfinite_segment_count": 0,
        "unknown_segment_count": 0,
        "nonfinite_segment_indices_sample": [],
        "nonfinite_segment_indices_truncated": False,
    }
    violation = event["first_violation"]
    assert violation["kind"] == "cross_segment_not_strictly_increasing"
    assert violation["left"]["segment_index"] == 0
    assert violation["left"]["point_index"] == 1
    assert violation["right"]["segment_index"] == 1
    assert violation["right"]["point_index"] == 0
    assert violation["left"]["time"]["hex"] == float(2.0).hex()
    assert violation["right"]["time"]["hex"] == float(current_start).hex()
    assert violation["difference"]["hex"] == float(expected_difference).hex()
    assert {row["index"] for row in event["segment_summaries"]} == {0, 1}
    json.dumps(event, allow_nan=False)
    for actual, expected in zip([first, second], originals, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ("times", "bad_pair", "finite"),
    [
        (np.asarray([0.0, 2.0, 1.0, 3.0]), [1, 2], [True]),
        (np.asarray([0.0, np.nan, 2.0]), [0, 1], [False]),
    ],
)
def test_first_intra_segment_violation_and_nonfinite_values_are_json_safe(
    times, bad_pair, finite,
):
    original = times.copy()
    events = []

    with capture_solution_time_failure(events.append):
        with pytest.raises(ValueError, match="unique and sorted"):
            pybamm.Solution._ensure_sorted_t([times], "all_ts")

    event = events[0]
    assert event["finite_summary"]["finite_segment_count"] == int(finite[0])
    assert event["finite_summary"]["nonfinite_segment_count"] == int(not finite[0])
    violation = event["first_violation"]
    assert violation["kind"] == "within_segment_not_nondecreasing"
    assert [violation["left"]["point_index"], violation["right"]["point_index"]] == bad_pair
    if np.isnan(times[1]):
        assert violation["right"]["time"] == {
            "value": None, "hex": "nan", "finite": False,
        }
        assert violation["difference"]["value"] is None
    json.dumps(event, allow_nan=False)
    np.testing.assert_array_equal(times, original)


def test_finite_summary_and_segment_examples_are_bounded():
    segments = [np.asarray([np.nan, float(index)]) for index in range(20)]
    events = []

    with capture_solution_time_failure(events.append):
        with pytest.raises(ValueError):
            pybamm.Solution._ensure_sorted_t(segments, "all_ts")

    event = events[0]
    assert event["segment_count"] == 20
    assert event["finite_summary"]["nonfinite_segment_count"] == 20
    assert event["finite_summary"]["nonfinite_segment_indices_sample"] == list(range(8))
    assert event["finite_summary"]["nonfinite_segment_indices_truncated"] is True
    assert len(event["segment_summaries"]) <= 3
    json.dumps(event, allow_nan=False)


def test_first_intra_segment_violation_is_found_across_scan_chunk_boundary():
    times = np.arange(2050, dtype=float)
    times[1025] = times[1024] - 1.0
    events = []

    with capture_solution_time_failure(events.append):
        with pytest.raises(ValueError, match="unique and sorted"):
            pybamm.Solution._ensure_sorted_t([times], "all_ts")

    violation = events[0]["first_violation"]
    assert violation["left"]["point_index"] == 1024
    assert violation["right"]["point_index"] == 1025
    assert violation["difference"]["hex"] == float(-1.0).hex()
    json.dumps(events[0], allow_nan=False)


def test_solution_addition_reproduces_and_captures_a_cross_segment_overlap(monkeypatch):
    _install_solver_call_guards(monkeypatch)
    model = pybamm.BaseModel()
    previous = pybamm.Solution(
        np.asarray([0.0, 1.0]), np.zeros((1, 2)), model, {}, check_solution=False,
    )
    current = pybamm.Solution(
        np.asarray([1.0, 1.0]), np.zeros((1, 2)), model, {}, check_solution=False,
    )
    events = []

    with capture_solution_time_failure(events.append):
        with pytest.raises(ValueError, match="strictly increasing across all segments"):
            previous + current

    assert events[0]["first_violation"]["kind"] == (
        "cross_segment_not_strictly_increasing"
    )
    assert events[0]["first_violation"]["left"]["time"]["hex"] == float(1.0).hex()
    assert events[0]["first_violation"]["right"]["time"]["hex"] == float(1.0).hex()
    context = events[0]["call_context"]
    addition = context["solution_addition"]
    assert addition["available"] is True
    assert addition["source"]["module"] == "pybamm.solvers.solution"
    assert addition["source"]["function"] == "__add__"
    assert addition["source"]["line"] > 0
    assert addition["self"]["segment_count"] == 1
    assert addition["self"]["last_segment"]["length"] == 2
    assert addition["self"]["last_segment"]["dtype"] == "float64"
    assert (
        addition["self"]["last_segment"]["tail"][-1]["time"]["hex"]
        == float(1.0).hex()
    )
    assert addition["other"]["segment_count"] == 1
    assert addition["other"]["first_segment"]["length"] == 2
    assert addition["other"]["first_segment"]["dtype"] == "float64"
    assert (
        addition["other"]["first_segment"]["head"][0]["time"]["hex"]
        == float(1.0).hex()
    )
    assert addition["boundary_comparison"] == {
        "available": True,
        "other_first_eq_self_last": True,
        "other_first_lt_self_last": False,
        "other_first_le_self_last": True,
    }
    assert context["casadi_safe_window"] == {
        "available": False, "reason": "registered_frame_not_found",
    }
    assert len(json.dumps(events[0], allow_nan=False)) < 12_000


def test_observer_failure_is_secondary_and_original_value_error_is_reraised(caplog):
    observed = []
    times = [np.asarray([0.0, 2.0, 1.0])]

    def observer(event):
        observed.append(event)
        raise OSError("diagnostic sink failed")

    with capture_solution_time_failure(observer):
        with pytest.raises(ValueError, match="unique and sorted") as caught:
            pybamm.Solution._ensure_sorted_t(times, "all_ts")

    assert type(caught.value) is ValueError
    assert "diagnostic sink failed" not in str(caught.value)
    assert observed[0]["exception_type"] == "ValueError"
    assert "diagnostic sink failed" in caplog.text


def test_original_static_method_is_called_once_and_same_value_error_is_reraised(
    monkeypatch,
):
    original_descriptor = _descriptor()
    original_error = ValueError("original validation error")
    calls = []

    def counted_original(ts, name):
        calls.append((ts, name))
        raise original_error

    monkeypatch.setattr(
        pybamm.Solution, "_ensure_sorted_t", staticmethod(counted_original),
    )
    installed_descriptor = _descriptor()

    with capture_solution_time_failure(lambda event: None):
        with pytest.raises(ValueError) as caught:
            pybamm.Solution._ensure_sorted_t([np.asarray([0.0, 1.0])], "all_ts")

    assert caught.value is original_error
    assert len(calls) == 1
    assert _descriptor() is installed_descriptor
    monkeypatch.setattr(
        pybamm.Solution, "_ensure_sorted_t", original_descriptor,
    )
    assert _descriptor() is original_descriptor


def test_staticmethod_descriptor_is_restored_after_normal_and_exceptional_exit():
    descriptor = _descriptor()
    with capture_solution_time_failure(lambda event: None):
        assert _descriptor() is not descriptor
    assert _descriptor() is descriptor

    with pytest.raises(RuntimeError, match="caller failed"):
        with capture_solution_time_failure(lambda event: None):
            raise RuntimeError("caller failed")
    assert _descriptor() is descriptor


def test_nested_capture_is_rejected_and_outer_patch_is_restored():
    descriptor = _descriptor()
    with capture_solution_time_failure(lambda event: None):
        with pytest.raises(RuntimeError, match="nested or parallel"):
            with capture_solution_time_failure(lambda event: None):
                pass
    assert _descriptor() is descriptor


def test_call_context_captures_exact_safe_window_and_duplicate_boundary(monkeypatch):
    _install_solver_call_guards(monkeypatch)

    class Marker:
        pass

    t = float.fromhex("0x1.86af02e1932a1p+11")
    dt = 1e-13
    t_window = np.asarray([t, t + dt])
    assert t_window[0] == t_window[1]
    model = pybamm.BaseModel()
    previous = pybamm.Solution(
        np.asarray([t - 1.0, t]), np.zeros((1, 2)), model, {}, check_solution=False,
    )
    current = pybamm.Solution(
        t_window, np.zeros((1, 2)), model, {}, check_solution=False,
    )
    marker = Marker()
    marker_ref = weakref.ref(marker)
    safe_frame, local_values = _synthetic_safe_frame(
        previous,
        current,
        t,
        dt,
        t_window,
        dt_max=dt,
        count=0,
        first_ts_solved=True,
        marker=marker,
    )
    events = []

    with capture_solution_time_failure(events.append):
        try:
            safe_frame(**local_values)
        except ValueError as error:
            error.__traceback__ = None
            caught_error = error
        else:
            raise AssertionError("synthetic duplicate time must fail validation")

    context = events[0]["call_context"]
    safe = context["casadi_safe_window"]
    assert safe["available"] is True
    assert safe["source"]["module"] == "pybamm.solvers.casadi_solver"
    assert safe["source"]["function"] == "_integrate_single"
    assert safe["source"]["line"] > 0
    assert safe["locals"]["t"]["hex"] == t.hex()
    assert safe["locals"]["dt"]["hex"] == dt.hex()
    assert safe["locals"]["dt_max"]["hex"] == dt.hex()
    assert safe["locals"]["count"]["value"] == 0
    assert safe["locals"]["first_ts_solved"]["value"] is True
    assert safe["locals"]["t_window"]["available"] is True
    assert safe["locals"]["t_window"]["dtype"] == "float64"
    assert safe["locals"]["t_window"]["length"] == 2
    assert [point["time"]["hex"] for point in safe["locals"]["t_window"]["head"]] == [
        t.hex(), t.hex(),
    ]
    addition = context["solution_addition"]
    assert addition["self"]["last_segment"]["tail"][-1]["time"]["hex"] == t.hex()
    assert addition["other"]["first_segment"]["length"] == 2
    assert addition["other"]["first_segment"]["dtype"] == "float64"
    assert addition["boundary_comparison"] == {
        "available": True,
        "other_first_eq_self_last": True,
        "other_first_lt_self_last": False,
        "other_first_le_self_last": True,
    }
    json.dumps(events[0], allow_nan=False)
    assert len(json.dumps(events[0])) < 12_000
    del caught_error, local_values, safe_frame, marker
    gc.collect()
    assert marker_ref() is None


def test_call_context_marks_unavailable_safe_locals_explicitly(monkeypatch):
    _install_solver_call_guards(monkeypatch)
    model = pybamm.BaseModel()
    previous = pybamm.Solution(
        np.asarray([0.0, 2.0]), np.zeros((1, 2)), model, {}, check_solution=False,
    )
    current = pybamm.Solution(
        np.asarray([1.0]), np.zeros((1, 1)), model, {}, check_solution=False,
    )
    safe_frame, local_values = _synthetic_safe_frame(
        previous, current, 1.0, 0.0, np.asarray([1.0, 1.0]),
    )
    events = []

    with capture_solution_time_failure(events.append):
        with pytest.raises(ValueError, match="strictly increasing across all segments"):
            safe_frame(**local_values)

    safe = events[0]["call_context"]["casadi_safe_window"]
    assert safe["available"] is True
    assert safe["locals"]["t"]["available"] is True
    for key in ("dt_max", "count", "first_ts_solved"):
        assert safe["locals"][key] == {
            "available": False, "reason": "local_not_found",
        }
    assert safe["locals"]["t_window"]["available"] is True
    json.dumps(events[0], allow_nan=False)


def test_real_safe_loop_context_with_mock_integrator_and_no_numerical_solve(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("real numerical simulation is forbidden")

    monkeypatch.setattr(pybamm.Simulation, "solve", forbidden)
    model = pybamm.BaseModel()
    model.calculate_sensitivities = False
    model.events = [pybamm.Event("synthetic event", pybamm.Scalar(1))]
    solver = pybamm.CasadiSolver(mode="safe", max_step_decrease_count=5)
    monkeypatch.setattr(solver, "create_integrator", lambda *args, **kwargs: None)
    monkeypatch.setattr(solver, "_solve_for_event", lambda solution, y0: solution)
    windows = []

    def array_only_integrator(model, y0, inputs_dict, inputs, t_window, **kwargs):
        index = len(windows)
        windows.append(t_window.copy())
        # One initial success, then five synthetic failures before each success.
        # The real safe loop controls count/dt/dt_max and builds its own windows.
        if index and (index - 1) % 6 != 5:
            raise pybamm.SolverError("synthetic integration failure")
        return pybamm.Solution(
            t_window.copy(), np.zeros((1, len(t_window))), model, {},
            check_solution=False,
        )

    monkeypatch.setattr(solver, "_run_integrator", array_only_integrator)
    events = []
    with capture_solution_time_failure(events.append):
        with pytest.raises(ValueError, match="strictly increasing across all segments"):
            solver._integrate_single(
                model, np.arange(3000.0, 4801.0, 60.0), {}, np.zeros((1, 1)),
            )
    assert len(windows) < 100
    assert windows[-1].shape == (2,) and windows[-1][0] == windows[-1][1]
    context = events[0]["call_context"]
    safe = context["casadi_safe_window"]
    assert safe["available"] is True
    assert safe["source"]["line"] > 0
    assert safe["locals"]["count"]["value"] == 5
    assert safe["locals"]["first_ts_solved"]["value"] is True
    assert safe["locals"]["dt"]["value"] == safe["locals"]["dt_max"]["value"]
    assert safe["locals"]["dt"]["value"] > 0
    assert safe["locals"]["t"]["value"] + safe["locals"]["dt"]["value"] == safe["locals"]["t"]["value"]
    assert context["solution_addition"]["other"]["first_segment"]["length"] == 2
    assert context["solution_addition"]["boundary_comparison"]["other_first_eq_self_last"] is True
    json.dumps(events[0], allow_nan=False)


def test_context_capture_failure_keeps_original_value_error_primary(monkeypatch):
    from degradation import joule_mj1_time_diagnostic as module
    original_error = ValueError("original time failure")

    def original(ts, name):
        raise original_error

    def failed_context():
        raise OSError("context observation failure")

    monkeypatch.setattr(pybamm.Solution, "_ensure_sorted_t", staticmethod(original))
    monkeypatch.setattr(module, "_capture_call_context", failed_context)
    events = []
    with capture_solution_time_failure(events.append):
        with pytest.raises(ValueError) as caught:
            pybamm.Solution._ensure_sorted_t([np.asarray([0.0, 1.0])], "all_ts")
    assert caught.value is original_error
    assert events[0]["call_context"]["casadi_safe_window"]["available"] is False
    assert events[0]["call_context"]["solution_addition"]["reason"] == "context_capture_failed:OSError"
