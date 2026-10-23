import json
import inspect

import numpy as np
import pybamm
import pytest

from degradation.joule_mj1_time_diagnostic import capture_solution_time_failure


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


def test_solution_addition_reproduces_a_cross_segment_overlap_without_solving():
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
