"""Compare simulated and observed full CC-CV endpoints for 7D RPT intervals.

Q-V inputs are voltage vectors in volts on the 100-point uniform normalized
discharge-capacity grid. The capacity values are reported separately in Ah.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence
import json
import math

import numpy as np


CELL_IDS = tuple(range(1, 82))
RPT_CYCLES = (100, 200, 300, 400, 500)
QV_POINTS = 100
_THRESHOLD_NAMES = ("qv_rmse_v_max", "capacity_relative_error_max")
_KEY_FIELDS = ("cell_id", "start_rpt_cycle", "end_rpt_cycle")
_ERROR_VECTOR_FIELDS = ("start_qv_error_v", "end_qv_error_v")


def normalize_interval_key(key) -> tuple[int, int, int]:
    """Return the stable (cell, start RPT, end RPT) identity for an interval."""
    if isinstance(key, Mapping):
        values = tuple(int(key[name]) for name in _KEY_FIELDS)
    else:
        values = tuple(int(value) for value in key)
    if len(values) != 3:
        raise ValueError("interval key must contain cell_id, start_rpt_cycle, end_rpt_cycle")
    return values


def full_interval_keys(
    cell_ids: Iterable[int] = CELL_IDS,
    rpt_cycles: Sequence[int] = RPT_CYCLES,
) -> list[tuple[int, int, int]]:
    """Return the declared complete 81-cell × four-adjacent-RPT scope."""
    cycles = tuple(int(value) for value in rpt_cycles)
    return [
        (int(cell_id), start, end)
        for cell_id in cell_ids
        for start, end in zip(cycles[:-1], cycles[1:])
    ]


def _key_record(key: tuple[int, int, int]) -> dict[str, int]:
    return dict(zip(_KEY_FIELDS, key))


def _thresholds(values: Mapping[str, float]) -> dict[str, float]:
    missing = [name for name in _THRESHOLD_NAMES if name not in values]
    if missing:
        raise ValueError(f"validation thresholds missing: {', '.join(missing)}")
    resolved = {name: float(values[name]) for name in _THRESHOLD_NAMES}
    if not all(math.isfinite(value) and value >= 0 for value in resolved.values()):
        raise ValueError("validation thresholds must be finite and non-negative")
    return resolved


def _voltage_vector(values, label: str) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (QV_POINTS,):
        raise ValueError(f"{label} must be a {QV_POINTS}-point voltage vector")
    if not np.isfinite(vector).all():
        raise ValueError(f"{label} contains non-finite voltage")
    return vector


def _capacity(value, label: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{label} must be finite and positive")
    return result


def compare_interval(
    *,
    expected_key,
    model_start_qv_v,
    observed_start_qv_v,
    model_end_qv_v,
    observed_end_qv_v,
    model_start_capacity_ah,
    observed_start_capacity_ah,
    model_end_capacity_ah,
    observed_end_capacity_ah,
    thresholds: Mapping[str, float],
    status: str = "completed",
    failure_reason: str | None = None,
) -> dict:
    """Compare one interval, applying criteria only to its ending RPT.

    Start-point deviations and capacity change are diagnostics. They are kept in
    the report and do not become additional pass/fail conditions.
    """
    key = normalize_interval_key(expected_key)
    limits = _thresholds(thresholds)
    report = {
        **_key_record(key),
        "qv_scope": "full_cc_cv",
        "qv_grid": f"{QV_POINTS}_points_uniform_normalized_discharge_capacity",
        "thresholds": limits,
        "status": status,
        "passed_criteria": False,
        "criteria_failures": [],
        "failure_reason": failure_reason,
        "start_qv_error_v": None,
        "end_qv_error_v": None,
    }
    if status != "completed":
        report["failure_reason"] = failure_reason or f"interval status is {status}"
        return report

    try:
        model_start = _voltage_vector(model_start_qv_v, "model_start_qv_v")
        observed_start = _voltage_vector(observed_start_qv_v, "observed_start_qv_v")
        model_end = _voltage_vector(model_end_qv_v, "model_end_qv_v")
        observed_end = _voltage_vector(observed_end_qv_v, "observed_end_qv_v")
        model_start_capacity = _capacity(model_start_capacity_ah, "model_start_capacity_ah")
        observed_start_capacity = _capacity(observed_start_capacity_ah, "observed_start_capacity_ah")
        model_end_capacity = _capacity(model_end_capacity_ah, "model_end_capacity_ah")
        observed_end_capacity = _capacity(observed_end_capacity_ah, "observed_end_capacity_ah")
    except (TypeError, ValueError, OverflowError) as exc:
        report["status"] = "invalid"
        report["failure_reason"] = str(exc)
        return report

    start_error = model_start - observed_start
    end_error = model_end - observed_end
    model_delta = model_end_capacity - model_start_capacity
    observed_delta = observed_end_capacity - observed_start_capacity
    delta_abs_error = abs(model_delta - observed_delta)

    report.update({
        "start_qv_error_v": start_error.tolist(),
        "start_qv_rmse_v": float(np.sqrt(np.mean(start_error ** 2))),
        "start_qv_max_abs_error_v": float(np.max(np.abs(start_error))),
        "end_qv_error_v": end_error.tolist(),
        "end_qv_rmse_v": float(np.sqrt(np.mean(end_error ** 2))),
        "end_qv_max_abs_error_v": float(np.max(np.abs(end_error))),
        "model_start_capacity_ah": model_start_capacity,
        "observed_start_capacity_ah": observed_start_capacity,
        "start_capacity_abs_error_ah": abs(model_start_capacity - observed_start_capacity),
        "start_capacity_relative_error": abs(model_start_capacity - observed_start_capacity) / observed_start_capacity,
        "model_end_capacity_ah": model_end_capacity,
        "observed_end_capacity_ah": observed_end_capacity,
        "end_capacity_abs_error_ah": abs(model_end_capacity - observed_end_capacity),
        "end_capacity_relative_error": abs(model_end_capacity - observed_end_capacity) / observed_end_capacity,
        "model_capacity_delta_ah": model_delta,
        "observed_capacity_delta_ah": observed_delta,
        "capacity_delta_abs_error_ah": delta_abs_error,
        "capacity_delta_relative_error": (
            delta_abs_error / abs(observed_delta) if observed_delta != 0 else None
        ),
    })

    if report["end_qv_rmse_v"] > limits["qv_rmse_v_max"]:
        report["criteria_failures"].append("end_qv_rmse_v_exceeds_threshold")
    if report["end_capacity_relative_error"] > limits["capacity_relative_error_max"]:
        report["criteria_failures"].append("end_capacity_relative_error_exceeds_threshold")
    report["passed_criteria"] = not report["criteria_failures"]
    report["failure_reason"] = None
    return report


def _compact_interval_report(record: Mapping) -> dict:
    result = {name: record.get(name) for name in _KEY_FIELDS}
    result.update({
        "status": record.get("status", "invalid"),
        "passed_criteria": bool(record.get("passed_criteria", False)),
        "criteria_failures": list(record.get("criteria_failures", [])),
        "failure_reason": record.get("failure_reason"),
        "detail_path": record.get("detail_path"),
    })
    context_names = (
        "query_row", "selected_draw_index", "selected_candidate_id",
        "selected_theta_log10", "candidate_spec_path", "posterior_model_artifact",
        "forward_dir",
    )
    result.update({name: record[name] for name in context_names if name in record})
    metric_names = (
        "start_qv_rmse_v", "start_qv_max_abs_error_v",
        "end_qv_rmse_v", "end_qv_max_abs_error_v",
        "model_start_capacity_ah", "observed_start_capacity_ah",
        "start_capacity_abs_error_ah", "start_capacity_relative_error",
        "model_end_capacity_ah", "observed_end_capacity_ah",
        "end_capacity_abs_error_ah", "end_capacity_relative_error",
        "model_capacity_delta_ah", "observed_capacity_delta_ah",
        "capacity_delta_abs_error_ah", "capacity_delta_relative_error",
    )
    result.update({name: record[name] for name in metric_names if name in record})
    for name in ("start_cc_cv_boundary", "end_cc_cv_boundary"):
        if name in record:
            result[name] = record[name]
    return result


def summarize_intervals(
    *,
    expected_keys: Iterable,
    interval_reports: Iterable[Mapping],
    thresholds: Mapping[str, float],
) -> dict:
    """Summarize an explicit interval scope without inferring full coverage."""
    expected_list = [normalize_interval_key(key) for key in expected_keys]
    limits = _thresholds(thresholds)
    expected_set = set(expected_list)
    records_by_key: dict[tuple[int, int, int], list[Mapping]] = defaultdict(list)
    unexpected = []
    for record in interval_reports:
        key = normalize_interval_key(record)
        if key in expected_set:
            records_by_key[key].append(record)
        else:
            unexpected.append(_compact_interval_report(record))

    rows = []
    missing_keys, excluded_keys, execution_failed_keys, criteria_failed_keys, invalid_keys = [], [], [], [], []
    for key in expected_list:
        matching = records_by_key.get(key, [])
        if len(matching) > 1:
            row = {
                **_key_record(key), "status": "invalid", "passed_criteria": False,
                "criteria_failures": [], "failure_reason": "multiple reports for expected interval",
                "detail_path": None,
            }
            invalid_keys.append(_key_record(key))
        elif not matching:
            row = {
                **_key_record(key), "status": "missing", "passed_criteria": False,
                "criteria_failures": [], "failure_reason": "no report for expected interval",
                "detail_path": None,
            }
            missing_keys.append(_key_record(key))
        else:
            row = _compact_interval_report(matching[0])
            if row["status"] == "completed" and row["passed_criteria"]:
                pass
            elif row["status"] == "completed":
                criteria_failed_keys.append({
                    **_key_record(key),
                    "criteria_failures": row["criteria_failures"],
                })
            elif row["status"] == "invalid":
                invalid_keys.append({**_key_record(key), "failure_reason": row["failure_reason"]})
            elif row["status"] == "missing":
                missing_keys.append({**_key_record(key), "failure_reason": row["failure_reason"]})
            elif row["status"] == "excluded":
                excluded_keys.append({**_key_record(key), "failure_reason": row["failure_reason"]})
            else:
                execution_failed_keys.append({
                    **_key_record(key), "failure_reason": row["failure_reason"] or row["status"],
                })
        rows.append(row)

    unique_expected = len(expected_set) == len(expected_list) and bool(expected_list)
    full_set = set(full_interval_keys())
    full_requested = unique_expected and expected_set == full_set
    completed_count = sum(row["status"] == "completed" for row in rows)
    passed_count = sum(row["status"] == "completed" and row["passed_criteria"] for row in rows)
    criteria_failed_count = len(criteria_failed_keys)
    execution_failed_count = len(execution_failed_keys)
    invalid_count = len(invalid_keys)
    excluded_count = len(excluded_keys)
    missing_count = len(missing_keys) + excluded_count
    requested_scope_complete = bool(
        unique_expected and not missing_count and not execution_failed_count
        and not criteria_failed_count and not invalid_count
        and completed_count == len(expected_list) and passed_count == len(expected_list)
    )

    if requested_scope_complete:
        status = "complete"
    elif criteria_failed_count and not (missing_count or execution_failed_count or invalid_count):
        status = "failed"
    else:
        status = "incomplete"

    return {
        "status": status,
        "thresholds": limits,
        "qv_scope": "full_cc_cv",
        "qv_grid": f"{QV_POINTS}_points_uniform_normalized_discharge_capacity",
        "expected_count": len(expected_list),
        "unique_expected_count": len(expected_set),
        "scope_definition_valid": unique_expected,
        "full_scope_requested": full_requested,
        "full_scope_expected_count": len(full_set),
        "report_count": sum(len(records) for records in records_by_key.values()),
        "unexpected_count": len(unexpected),
        "completed_count": completed_count,
        "passed_count": passed_count,
        "criteria_failed_count": criteria_failed_count,
        "execution_failed_count": execution_failed_count,
        "invalid_count": invalid_count,
        "excluded_count": excluded_count,
        "missing_count": missing_count,
        "expected_keys": [_key_record(key) for key in expected_list],
        "missing_keys": missing_keys,
        "execution_failed_keys": execution_failed_keys,
        "criteria_failed_keys": criteria_failed_keys,
        "invalid_keys": invalid_keys,
        "excluded_keys": excluded_keys,
        "unexpected_reports": unexpected,
        "requested_scope_complete": requested_scope_complete,
        "all_cells_intervals_complete": bool(full_requested and requested_scope_complete),
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "scientific_acceptance": False,
        "intervals": rows,
    }


def _read_batch_qv(
    directory: Path, cycle: int, *, points: int = QV_POINTS,
) -> tuple[np.ndarray, float, dict]:
    """Read the complete 0.1C CC-CV RPT, including all persisted protocol steps."""
    candidates = []
    for record_path in sorted(directory.glob(f"rpt{cycle}_batch_*.json")):
        with record_path.open(encoding="utf-8") as handle:
            record = json.load(handle)
        forward = record.get("forward", {})
        batch = forward.get("batch", record.get("batch", {}))
        try:
            is_full_discharge = (
                batch.get("kind") == "full_discharge"
                and math.isclose(float(batch.get("mode_c_rate")), 0.1, rel_tol=0, abs_tol=1e-12)
            )
        except (TypeError, ValueError):
            is_full_discharge = False
        if is_full_discharge:
            candidates.append((record_path, record, forward, batch))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"RPT{cycle} requires one 0.1C full-discharge batch; found {len(candidates)}"
        )

    record_path, record, forward, batch = candidates[0]
    if record.get("status") != "completed" or forward.get("status") != "completed":
        raise ValueError(f"RPT{cycle} 0.1C full-discharge batch is not completed")
    steps = batch.get("steps", [])
    step_results = forward.get("step_results", [])
    if len(steps) != len(step_results) or len(steps) < 2:
        raise ValueError(f"RPT{cycle} does not contain the complete CC-CV step sequence")
    if (
        forward.get("all_named_events_completed") is not True
        or int(forward.get("completed_event_count", 0)) != len(steps)
    ):
        raise ValueError(f"RPT{cycle} CC-CV named events are incomplete")
    controls = [step.get("control") for step in steps]
    if controls != ["CC", "CV"]:
        raise ValueError(f"RPT{cycle} full discharge is missing its CC-CV sequence")

    archive_path = record_path.with_name(f"{record_path.stem}_trajectory.npz")
    qv_steps = []
    with np.load(archive_path, allow_pickle=False) as arrays:
        for index in range(len(step_results)):
            prefix = f"{record_path.stem}_step_{index}_"
            capacity = np.asarray(arrays[prefix + "discharge_capacity_ah"], dtype=np.float64)
            voltage = np.asarray(arrays[prefix + "terminal_voltage_v"], dtype=np.float64)
            qv_steps.append({
                "discharge_capacity_ah": capacity,
                "terminal_voltage_v": voltage,
            })
    from calibration.joule_mj1_7d_interval_dataset import concatenate_cc_cv_discharge_steps

    capacity, voltage, boundary = concatenate_cc_cv_discharge_steps(qv_steps)
    discharged_capacity = capacity - capacity[0]
    total_capacity = float(discharged_capacity[-1])
    if not math.isfinite(total_capacity) or total_capacity <= 0:
        raise ValueError(f"RPT{cycle} full discharge has invalid capacity")
    from calibration.joule_mj1_7d_interval import resample_qv

    curve = resample_qv(discharged_capacity, voltage, points=points)
    return curve, total_capacity, boundary


def evaluate_interval_index(
    *,
    index_path: Path,
    observation_root: Path,
    forward_root: Path | None,
    thresholds: Mapping[str, float],
    selection_path: Path | None = None,
) -> tuple[dict, list[dict]]:
    """Evaluate explicit interval-index rows and return summary plus details."""
    index_path = Path(index_path)
    with index_path.open(encoding="utf-8") as handle:
        index = json.load(handle)
    expected = index["expected_keys"]
    intervals = index.get("intervals", [])
    selections_by_key: dict[tuple[int, int, int], list[Mapping]] = defaultdict(list)
    selection_payload = None
    if selection_path is not None:
        selection_path = Path(selection_path)
        with selection_path.open(encoding="utf-8") as handle:
            selection_payload = json.load(handle)
        if not isinstance(selection_payload, Mapping):
            raise ValueError("selection overlay must contain a JSON object")
        selected_draws = selection_payload.get("selected_draws")
        if not isinstance(selected_draws, list):
            raise ValueError("selection overlay must contain a selected_draws list")
        expected_set = {normalize_interval_key(key) for key in expected}
        for selected in selected_draws:
            key = normalize_interval_key(selected)
            if key not in expected_set:
                raise ValueError(f"selected draw references unexpected interval {key}")
            selections_by_key[key].append(selected)
    if forward_root is not None:
        base = Path(forward_root)
    elif selection_payload and selection_payload.get("candidate_root"):
        base = Path(selection_payload["candidate_root"])
    else:
        base = index_path.parent
    from calibration.joule_mj1_7d_interval import real_rpt_qv

    def add_index_context(report, item):
        for name in (
            "protocol_history", "source_member", "query_row", "selected_draw_index",
            "selected_candidate_id", "selected_theta_log10", "candidate_spec_path",
            "posterior_model_artifact",
        ):
            if name in item:
                report[name] = item[name]
        if item.get("candidates") is not None:
            report["candidate_attempt_count"] = len(item["candidates"])
        return report

    reports = []
    for source_item in intervals:
        item = dict(source_item)
        key = normalize_interval_key(item)
        if selection_path is not None:
            # Selection is an overlay only: it never edits the source index and
            # no catalog forward_dir can stand in for an explicit draw choice.
            item["forward_dir"] = None
            selected_rows = selections_by_key.get(key, [])
            if len(selected_rows) > 1:
                report = compare_interval(
                    expected_key=key,
                    model_start_qv_v=None,
                    observed_start_qv_v=None,
                    model_end_qv_v=None,
                    observed_end_qv_v=None,
                    model_start_capacity_ah=None,
                    observed_start_capacity_ah=None,
                    model_end_capacity_ah=None,
                    observed_end_capacity_ah=None,
                    thresholds=thresholds,
                    status="invalid",
                    failure_reason="multiple posterior draws selected for one expected interval",
                )
                reports.append(add_index_context(report, item))
                continue
            if selected_rows:
                selected = selected_rows[0]
                item["forward_dir"] = selected.get("forward_dir")
                for source_name, target_name in (
                    ("query_row", "query_row"),
                    ("draw_index", "selected_draw_index"),
                    ("candidate_id", "selected_candidate_id"),
                    ("theta_log10", "selected_theta_log10"),
                    ("candidate_spec_path", "candidate_spec_path"),
                    ("posterior_model_artifact", "posterior_model_artifact"),
                ):
                    if source_name in selected:
                        item[target_name] = selected[source_name]
                if "selected_theta_log10" in item:
                    theta = np.asarray(item["selected_theta_log10"], dtype=np.float64)
                    if theta.shape != (7,) or not np.isfinite(theta).all():
                        report = compare_interval(
                            expected_key=key,
                            model_start_qv_v=None,
                            observed_start_qv_v=None,
                            model_end_qv_v=None,
                            observed_end_qv_v=None,
                            model_start_capacity_ah=None,
                            observed_start_capacity_ah=None,
                            model_end_capacity_ah=None,
                            observed_end_capacity_ah=None,
                            thresholds=thresholds,
                            status="invalid",
                            failure_reason="selected posterior theta_log10 is not a finite seven-vector",
                        )
                        reports.append(add_index_context(report, item))
                        continue
                if not item["forward_dir"]:
                    item["failure_reason"] = "selected posterior draw has no forward_dir"
            elif item.get("status") == "ready":
                item["failure_reason"] = "no posterior draw selected for expected interval"
        status = str(item.get("status", "missing"))
        if status == "complete":
            status = "completed"
        forward_dir_value = item.get("forward_dir")
        if not forward_dir_value:
            if status in ("ready", "completed", "complete"):
                status = "missing"
            report = compare_interval(
                expected_key=key,
                model_start_qv_v=None,
                observed_start_qv_v=None,
                model_end_qv_v=None,
                observed_end_qv_v=None,
                model_start_capacity_ah=None,
                observed_start_capacity_ah=None,
                model_end_capacity_ah=None,
                observed_end_capacity_ah=None,
                thresholds=thresholds,
                status=status,
                failure_reason=(item.get("failure_reason")
                                or "no explicitly selected validation forward_dir"),
            )
            reports.append(add_index_context(report, item))
            continue

        directory = Path(forward_dir_value)
        if not directory.is_absolute():
            directory = base / directory
        if status in ("excluded", "missing"):
            report = compare_interval(
                expected_key=key,
                model_start_qv_v=None,
                observed_start_qv_v=None,
                model_end_qv_v=None,
                observed_end_qv_v=None,
                model_start_capacity_ah=None,
                observed_start_capacity_ah=None,
                model_end_capacity_ah=None,
                observed_end_capacity_ah=None,
                thresholds=thresholds,
                status=status,
                failure_reason=item.get("failure_reason"),
            )
            reports.append(add_index_context(report, item))
            continue

        try:
            model_start_qv, model_start_capacity, model_start_boundary = _read_batch_qv(
                directory, key[1],
            )
            model_end_qv, model_end_capacity, model_end_boundary = _read_batch_qv(
                directory, key[2],
            )
            observed_start_qv, observed_start_capacity = real_rpt_qv(
                Path(observation_root), key[0], key[1], points=QV_POINTS,
            )
            observed_end_qv, observed_end_capacity = real_rpt_qv(
                Path(observation_root), key[0], key[2], points=QV_POINTS,
            )
            report = compare_interval(
                expected_key=key,
                model_start_qv_v=model_start_qv,
                observed_start_qv_v=observed_start_qv,
                model_end_qv_v=model_end_qv,
                observed_end_qv_v=observed_end_qv,
                model_start_capacity_ah=model_start_capacity,
                observed_start_capacity_ah=observed_start_capacity,
                model_end_capacity_ah=model_end_capacity,
                observed_end_capacity_ah=observed_end_capacity,
                thresholds=thresholds,
            )
            report["start_cc_cv_boundary"] = model_start_boundary
            report["end_cc_cv_boundary"] = model_end_boundary
        except (FileNotFoundError, OSError, KeyError, ValueError, TypeError) as exc:
            report = compare_interval(
                expected_key=key,
                model_start_qv_v=None,
                observed_start_qv_v=None,
                model_end_qv_v=None,
                observed_end_qv_v=None,
                model_start_capacity_ah=None,
                observed_start_capacity_ah=None,
                model_end_capacity_ah=None,
                observed_end_capacity_ah=None,
                thresholds=thresholds,
                status="failed",
                failure_reason=f"{type(exc).__name__}: {exc}",
            )
        report["forward_dir"] = str(directory)
        reports.append(add_index_context(report, item))

    summary = summarize_intervals(
        expected_keys=expected,
        interval_reports=reports,
        thresholds=thresholds,
    )
    summary["index_path"] = str(index_path)
    if selection_path is not None:
        summary["selection_path"] = str(selection_path)
        summary["selected_draw_count"] = sum(len(rows) for rows in selections_by_key.values())
    details = [{**report, **{name: report.get(name) for name in _ERROR_VECTOR_FIELDS}}
               for report in reports]
    return summary, details


def _read_query_observation(observation_root: Path, observation: Mapping, label: str) -> np.ndarray:
    report_name = observation.get("report")
    if not report_name:
        raise FileNotFoundError(f"{label} observation report is missing")
    report_path = Path(report_name)
    if not report_path.is_absolute():
        report_path = observation_root / report_path
    qv_path = report_path.parent / "observation_qv.npy"
    if not qv_path.is_file():
        raise FileNotFoundError(f"{label} observation Q-V is missing: {qv_path}")
    qv = np.asarray(np.load(qv_path, allow_pickle=False), dtype=np.float32)
    if qv.shape != (QV_POINTS, 2) or not np.isfinite(qv).all():
        raise ValueError(f"{label} observation Q-V must be a finite (100, 2) array")
    return qv


def build_interval_query_features(
    *,
    index_path: Path,
    data_root: Path,
    results_root: Path,
) -> tuple[np.ndarray, dict]:
    """Build inference-only 433D queries from observed endpoints and saved 11D means.

    The returned rows are not training candidates. The catalog index remains
    read-only and retains every expected key, including unavailable intervals.
    """
    index_path = Path(index_path)
    data_root = Path(data_root)
    results_root = Path(results_root)
    with index_path.open(encoding="utf-8") as handle:
        index = json.load(handle)
    expected = [normalize_interval_key(key) for key in index["expected_keys"]]
    if len(set(expected)) != len(expected):
        raise ValueError("interval_index.expected_keys contains duplicate keys")
    names = index.get("feature_names")
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        raise ValueError("interval_index.feature_names must contain unique names")

    from calibration.joule_mj1_7d_interval_dataset import (
        FEATURE_DIMENSION,
        _read_csv_records,
        _sampling_summary,
        encode_interval_features,
    )

    if len(names) != FEATURE_DIMENSION:
        raise ValueError("interval_index feature axis differs from interval encoder")
    observation_root = data_root / "LG_MJ1" / "observations"
    records_path = observation_root / "records.csv"
    summary_path = results_root / "11D" / "closed_loop" / "posterior_summary.npz"
    records = _read_csv_records(records_path)
    coordinates = _sampling_summary(records, summary_path)
    intervals_by_key = {
        normalize_interval_key(row): row for row in index.get("intervals", [])
    }
    rows: list[np.ndarray] = []
    row_order: list[dict] = []
    unavailable: list[dict] = []
    for key in expected:
        interval = intervals_by_key.get(key)
        if interval is None:
            unavailable.append({
                **_key_record(key), "status": "missing",
                "failure_reason": "interval record missing from source index",
            })
            continue
        if interval.get("status") != "ready":
            unavailable.append({
                **_key_record(key), "status": interval.get("status", "missing"),
                "failure_reason": interval.get("failure_reason") or "source interval is not ready",
            })
            continue
        try:
            start_observation = interval["start_observation"]
            end_observation = interval["observed_end_observation"]
            start_qv = _read_query_observation(observation_root, start_observation, "start")
            end_qv = _read_query_observation(observation_root, end_observation, "observed end")
            start_11d = np.asarray(
                interval["initial_11d"]["sampling_coordinates"], dtype=np.float64,
            )
            end_11d = coordinates.get((key[0], key[2]))
            if end_11d is None:
                raise ValueError("observed end 11D posterior mean is missing")
            if start_11d.shape != (11,) or not np.isfinite(start_11d).all():
                raise ValueError("start 11D posterior mean is invalid")
            protocol = interval.get("protocol")
            if not isinstance(protocol, Mapping):
                raise ValueError("interval protocol features are missing")
            feature = encode_interval_features(
                start_qv=start_qv,
                simulated_end_qv=end_qv,
                start_capacity_ah=float(start_observation["capacity_ah"]),
                simulated_end_capacity_ah=float(end_observation["capacity_ah"]),
                start_11d_coordinates=start_11d,
                simulated_end_11d_coordinates=end_11d,
                protocol=protocol,
            )
        except (FileNotFoundError, KeyError, OSError, TypeError, ValueError) as exc:
            unavailable.append({
                **_key_record(key), "status": "invalid_query",
                "failure_reason": f"{type(exc).__name__}: {exc}",
            })
            continue
        row = {
            **_key_record(key),
            "query_row": len(rows),
            "split": interval.get("split"),
            "protocol_code": interval.get("protocol_code"),
            "protocol_history": interval.get("protocol_history"),
            "start_source_member": start_observation.get("source_member"),
            "observed_end_source_member": end_observation.get("source_member"),
            "start_11d_source": interval.get("initial_11d", {}).get("source"),
            "observed_end_11d_source": "posterior_summary_mean_at_observed_end_rpt",
            "feature_source": "observed_endpoint_qv_capacity_11d_and_protocol",
            "training_row": False,
        }
        rows.append(feature)
        row_order.append(row)

    features = np.asarray(rows, dtype=np.float32).reshape(len(rows), len(names))
    manifest = {
        "schema_version": 1,
        "query_role": "observed_interval_conditions_for_trained_7d_posterior",
        "interval_index": str(index_path),
        "expected_keys": index["expected_keys"],
        "feature_names": list(names),
        "feature_count": len(names),
        "query_count": len(row_order),
        "row_order": row_order,
        "unavailable_keys": unavailable,
        "training_rows": False,
        "parameter_truth_available": False,
        "scientific_acceptance": False,
    }
    return features, manifest


def export_interval_candidate_specs(
    *,
    query_manifest_path: Path,
    query_features_path: Path,
    posterior_draws_path: Path,
    selected_keys_path: Path | None,
    candidate_root: Path,
    output_dir: Path,
    draw_index: int = 0,
    inference_seed: int = 1106,
    all_queryable: bool = False,
) -> dict:
    """Export explicit posterior draw-0 candidate specs and a validation overlay.

    Output specs use the data campaign's single-candidate input schema. Their
    root must remain separate from the training candidate root so posterior
    validation forwards cannot be collected back into the training dataset.
    """
    query_manifest_path = Path(query_manifest_path)
    query_features_path = Path(query_features_path)
    posterior_draws_path = Path(posterior_draws_path)
    if selected_keys_path is not None:
        selected_keys_path = Path(selected_keys_path)
    candidate_root = Path(candidate_root).expanduser().resolve()
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite candidate spec output: {output_dir}")
    if isinstance(draw_index, bool) or int(draw_index) < 0:
        raise ValueError("draw_index must be a non-negative integer")

    query_manifest = json.loads(query_manifest_path.read_text(encoding="utf-8"))
    feature_names = tuple(query_manifest.get("feature_names", ()))
    row_order = query_manifest.get("row_order")
    if not feature_names or not isinstance(row_order, list):
        raise ValueError("query manifest must contain feature_names and row_order")
    query_features = np.asarray(np.load(query_features_path, allow_pickle=False))
    if query_features.shape != (len(row_order), len(feature_names)):
        raise ValueError("query features shape differs from manifest row_order/features")
    with np.load(posterior_draws_path, allow_pickle=False) as archive:
        if "samples" not in archive.files or "feature_names" not in archive.files:
            raise ValueError("posterior draw file must contain samples and feature_names")
        samples = np.asarray(archive["samples"], dtype=np.float64)
        posterior_feature_names = tuple(str(v) for v in archive["feature_names"].tolist())
    if posterior_feature_names != feature_names:
        raise ValueError("posterior draw feature axis differs from the query manifest")
    if samples.ndim != 3 or samples.shape[0] != len(row_order) or samples.shape[2] != 7:
        raise ValueError("posterior samples must have shape (query_rows, draws, 7)")
    if draw_index >= samples.shape[1]:
        raise ValueError(f"draw_index {draw_index} is outside the posterior samples")
    query_row_by_key = {
        normalize_interval_key(row): int(row["query_row"]) for row in row_order
    }
    if all_queryable:
        if selected_keys_path is not None:
            raise ValueError("use either all_queryable or selected_keys_path")
        keys = [normalize_interval_key(row) for row in row_order]
    else:
        if selected_keys_path is None:
            raise ValueError("provide selected_keys_path or explicitly request all_queryable")
        selected_payload = json.loads(Path(selected_keys_path).read_text(encoding="utf-8"))
        requested_keys = (
            selected_payload.get("selected_keys") if isinstance(selected_payload, Mapping)
            else selected_payload
        )
        if not isinstance(requested_keys, list):
            raise ValueError("selected key file must contain a selected_keys list")
        keys = [normalize_interval_key(key) for key in requested_keys]
    if len(set(keys)) != len(keys):
        raise ValueError("selected_keys contains duplicate intervals")
    expected = {normalize_interval_key(key) for key in query_manifest.get("expected_keys", [])}
    unknown = [key for key in keys if key not in expected]
    if unknown:
        raise ValueError(f"selected key is outside query manifest expected_keys: {unknown[0]}")
    unavailable_by_key = {
        normalize_interval_key(row): row for row in query_manifest.get("unavailable_keys", [])
    }
    artifact_dir = None
    metadata_path = posterior_draws_path.with_suffix(".json")
    if metadata_path.is_file():
        inference_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        artifact_dir = inference_metadata.get("artifact_dir")
    else:
        inference_metadata = {}

    output_dir.mkdir(parents=True, exist_ok=False)
    specs_dir = output_dir / "candidate_specs"
    specs_dir.mkdir(exist_ok=False)
    specs_readme = (
        "# Explicit posterior validation candidate specs\n\n"
        "Each JSON is a caller-selected posterior draw for one cell/RPT interval. "
        "Run these with the interval campaign `run-candidate` CLI using this file's "
        "separate posterior candidate root; do not collect this root into the training dataset.\n"
    )
    (specs_dir / "README.md").write_text(specs_readme, encoding="utf-8")
    query_row_map = {normalize_interval_key(row): row for row in row_order}
    selected_draws = []
    unavailable_draws = [
        {**{name: value for name, value in row.items() if name in _KEY_FIELDS},
         "status": row.get("status", "unavailable"),
         "failure_reason": row.get("failure_reason", "query row unavailable")}
        for row in query_manifest.get("unavailable_keys", [])
    ]
    for key in keys:
        query_row = query_row_by_key.get(key)
        if query_row is None:
            if key not in unavailable_by_key:
                unavailable_draws.append({
                    **_key_record(key), "status": "unavailable",
                    "failure_reason": "no observed query row",
                })
            continue
        theta = samples[query_row, int(draw_index)]
        if theta.shape != (7,) or not np.isfinite(theta).all():
            unavailable_draws.append({
                **_key_record(key), "status": "invalid_draw",
                "failure_reason": "selected posterior draw is not a finite seven-vector",
            })
            continue
        task_id = len(selected_draws)
        candidate_id = query_row
        query_row_metadata = query_row_map[key]
        relative_forward_dir = Path(
            f"cell_{key[0]}/rpt_{key[1]}_{key[2]}/candidate_{candidate_id:04d}"
        ).as_posix()
        spec = {
            "task_id": task_id,
            **_key_record(key),
            "candidate_id": candidate_id,
            "draw_index": int(draw_index),
            "candidate_within_interval": 0,
            "split": query_row_metadata.get("split"),
            "protocol_code": query_row_metadata.get("protocol_code"),
            "protocol_history": query_row_metadata.get("protocol_history"),
            "theta_log10": theta.tolist(),
            "candidate_role": "posterior_validation_draw",
            "candidate_source": "shared_interval_posterior_draw_index_0",
            "proposal": {
                "query_row": query_row,
                "draw_index": int(draw_index),
                "query_source": "observed_endpoint_features",
                "posterior_draws_path": str(posterior_draws_path),
                "artifact_dir": artifact_dir,
                "inference_seed": int(inference_seed),
            },
            "seed": int(inference_seed),
            "initial_11d_source": query_row_metadata.get("start_11d_source"),
            "parameter_truth_available": False,
            "residual_used_for_selection": False,
        }
        spec_name = f"cell_{key[0]}_rpt_{key[1]}_{key[2]}_draw_{int(draw_index)}.json"
        spec_path = specs_dir / spec_name
        spec_path.write_text(
            json.dumps(spec, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        selected_draws.append({
            **_key_record(key),
            "query_row": query_row,
            "task_id": task_id,
            "draw_index": int(draw_index),
            "theta_log10": theta.tolist(),
            "candidate_id": candidate_id,
            "task_id": query_row,
            "candidate_spec_path": str(spec_path),
            "posterior_model_artifact": artifact_dir,
            "inference_seed": int(inference_seed),
            "forward_dir": relative_forward_dir,
        })

    selection_overlay = {
        "schema_version": 1,
        "selection_scope": "all_queryable_keys" if all_queryable else "explicit_selected_keys",
        "selection_rule": "selected query keys use actual posterior sample draw_index 0; never posterior_mean or fit residual",
        "draw_index": int(draw_index),
        "query_manifest_path": str(query_manifest_path),
        "posterior_draws_path": str(posterior_draws_path),
        "posterior_model_artifact": artifact_dir,
        "inference_seed": int(inference_seed),
        "candidate_root": str(candidate_root),
        "expected_keys": query_manifest.get("expected_keys", []),
        "selected_draws": selected_draws,
        "unavailable_draws": unavailable_draws,
        "parameter_truth_available": False,
        "scientific_acceptance": False,
    }
    (output_dir / "README.md").write_text(
        "# Selected 7D interval posterior draws\n\n"
        "`selected_draws.json` is a validation overlay for the source `interval_index.json`. "
        "Candidate specs are caller-selected actual posterior samples, kept under a separate "
        "P2D candidate root and never collected into the training dataset. Unavailable and "
        "excluded interval keys remain recorded; they do not count as pass.\n",
        encoding="utf-8",
    )
    selection_path = output_dir / "selected_draws.json"
    selection_path.write_text(
        json.dumps(selection_overlay, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {
        "selection_path": str(selection_path),
        "candidate_spec_dir": str(specs_dir),
        "selected_count": len(selected_draws),
        "unavailable_count": len(unavailable_draws),
        "draw_index": int(draw_index),
    }


def load_interval_validation_config(path: Path) -> dict:
    """Load shared development criteria from the 7D closed-loop contract."""
    with Path(path).open(encoding="utf-8") as handle:
        config = json.load(handle)
    validation = config["interval_validation"]
    if int(validation["qv_points"]) != QV_POINTS:
        raise ValueError(f"interval validation requires {QV_POINTS}-point Q-V input")
    return {
        "thresholds": _thresholds(validation["thresholds"]),
        "qv_points": QV_POINTS,
        "criteria_apply_to": validation["criteria_apply_to"],
    }
