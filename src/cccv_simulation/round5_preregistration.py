"""Frozen Issue #33 round-five source audit and preregistered scorer.

This module only reads recorded inputs. It does not fit parameters, select
candidates, invoke a battery solver, or write scientific outputs unless the
caller explicitly asks the CLI to publish its audit bundle.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np

from scripts.joule_mj1_rpt_boundary_study import _curve_error_metrics, _shape


PREREGISTRATION_SHA256 = "e333299627692e38f9f92af6af4e617e6c1f8c554f09ca18f4750d1e50bfbb0c"
COORDINATES_FILENAME = "60492_capacity_coordinates.json"
ONE_C_CAPACITY_PROTOCOL_ID = "joule_mj1_1c_cc_cv_to_2p5v_cv_0p1c_cutoff"
PREREGISTERED_INTERVALS = (
    {"cell_id": 9, "start_cycle": 200, "end_cycle": 300, "action": "M"},
    {"cell_id": 13, "start_cycle": 400, "end_cycle": 500, "action": "M"},
    {"cell_id": 69, "start_cycle": 200, "end_cycle": 300, "action": "D"},
    {"cell_id": 80, "start_cycle": 400, "end_cycle": 500, "action": "D"},
    {"cell_id": 77, "start_cycle": 200, "end_cycle": 300, "action": "H"},
    {"cell_id": 21, "start_cycle": 400, "end_cycle": 500, "action": "H"},
)
PREREGISTERED_CELL_IDS = tuple(int(item["cell_id"]) for item in PREREGISTERED_INTERVALS)
PREREGISTERED_THRESHOLDS = {
    "start_0p1c_abs_error_mAh": {"limit": 5.0, "comparison": "<"},
    "end_0p1c_abs_error_mAh": {"limit": 5.0, "comparison": "<"},
    "one_c_rmse_mAh": {"limit": 9.0, "comparison": "<="},
    "one_c_mae_mAh": {"limit": 7.5, "comparison": "<="},
    "j_abs_error_mAh": {"limit": 8.0, "comparison": "<="},
    "raw_q1_q10_abs_error_mAh": {"limit": 8.0, "comparison": "<="},
    "wave_frozen_e10_abs_error_mAh": {"limit": 8.0, "comparison": "<="},
    "slope_10_50_abs_error_mAh_per_cycle": {"limit": 0.15, "comparison": "<="},
    "slope_50_100_abs_error_mAh_per_cycle": {"limit": 0.15, "comparison": "<="},
    "quadratic_second_derivative_abs_error_mAh_per_cycle2": {
        "limit": 0.003,
        "comparison": "<=",
    },
}
FIXED_DENOMINATOR = len(PREREGISTERED_INTERVALS)
QUALITY_FLAGS = {
    "release_ready": False,
    "parameter_truth_available": False,
    "verdict_emitted": False,
    "exact_waveform_match": False,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _repo_relative(path: Path, repo_root: Path) -> str:
    return Path(path).resolve().relative_to(Path(repo_root).resolve()).as_posix()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _finite_float(value: Any, *, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def evaluate_threshold(name: str, value: float | None, *, evidence_valid: bool = True) -> dict[str, Any]:
    """Evaluate one frozen numeric gate, retaining missing and invalid evidence."""
    if name not in PREREGISTERED_THRESHOLDS:
        raise KeyError(f"unknown preregistered threshold: {name}")
    rule = PREREGISTERED_THRESHOLDS[name]
    limit = float(rule["limit"])
    numeric = None if value is None else _finite_float(value, label=name)
    if numeric is None:
        passed = False
        reason = "metric_missing"
    elif not evidence_valid:
        passed = False
        reason = "required_provenance_invalid"
    else:
        at_limit = math.isclose(numeric, limit, rel_tol=0.0, abs_tol=1e-12)
        passed = (numeric < limit and not at_limit) if rule["comparison"] == "<" else (
            numeric < limit or at_limit
        )
        reason = None if passed else "threshold_exceeded"
    return {
        "value": numeric,
        "limit": limit,
        "comparison": rule["comparison"],
        "passed": bool(passed),
        "reason": reason,
    }


def _false_gates(reason: str) -> dict[str, dict[str, Any]]:
    gates = {
        name: evaluate_threshold(name, None)
        for name in PREREGISTERED_THRESHOLDS
    }
    gates["j_same_continuous_chain"] = {
        "passed": False,
        "reason": reason,
        "chain_id": None,
    }
    gates["j_same_sign_when_observed_magnitude_at_least_3_mAh"] = {
        "condition": "abs(J_observed_mAh) >= 3.0",
        "condition_applies": None,
        "observed_magnitude_mAh": None,
        "passed": False,
        "reason": reason,
    }
    return gates


def _cycle_values(values: Mapping[Any, Any], start: int, end: int, *, label: str) -> list[float]:
    normalized = {str(key): value for key, value in values.items()}
    expected = [str(cycle) for cycle in range(start + 1, end + 1)]
    missing = [cycle for cycle in expected if cycle not in normalized]
    if missing:
        raise ValueError(f"{label} is missing cycles: {missing[:5]}")
    return [
        _finite_float(normalized[cycle], label=f"{label}[{cycle}]")
        for cycle in expected
    ]


def _capacity_pair(value: Mapping[str, Any], *, label: str) -> tuple[float, float]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must provide start and end Ah")
    return (
        _finite_float(value.get("start"), label=f"{label}.start"),
        _finite_float(value.get("end"), label=f"{label}.end"),
    )


def _resolve_source_artifact(
    artifact: Mapping[str, Any],
    *,
    repo_root: Path,
    data_root: Path,
    label: str,
) -> tuple[Path, str]:
    root_name = artifact.get("artifact_root")
    root = {"repo": repo_root, "data": data_root}.get(root_name)
    if root is None:
        raise ValueError(f"{label} has an unknown artifact_root")
    relative = Path(str(artifact.get("path", "")))
    if relative.is_absolute():
        raise ValueError(f"{label} path must be root-relative")
    resolved_root = root.resolve()
    try:
        resolved_path = (resolved_root / relative).resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"{label} source artifact is missing or unreadable") from exc
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"{label} path escapes its declared source root") from exc
    try:
        actual_sha = _sha256(resolved_path)
    except OSError as exc:
        raise ValueError(f"{label} source artifact is missing or unreadable") from exc
    expected_sha = artifact.get("sha256")
    if not isinstance(expected_sha, str) or actual_sha != expected_sha:
        raise ValueError(f"{label} file SHA-256 is missing or mismatched")
    return resolved_path, actual_sha


def _validate_observed_source_provenance(
    entry: Mapping[str, Any],
    *,
    observed_0p1c_ah: tuple[float, float],
    observed_1c_ah_by_cycle: Mapping[Any, Any],
    repo_root: Path | None,
    data_root: Path | None,
) -> dict[str, Any]:
    """Verify source files, identity, both RPT endpoints and raw retention rows."""
    if repo_root is None or data_root is None:
        raise ValueError("repo_root and data_root are required for observed-source verification")
    repo_root = Path(repo_root).expanduser().resolve()
    data_root = Path(data_root).expanduser().resolve()
    cell_id = int(entry["cell_id"])
    start = int(entry["start_cycle"])
    end = int(entry["end_cycle"])
    action = str(entry.get("action"))
    source = entry.get("observed_source_provenance")
    if not isinstance(source, Mapping):
        raise ValueError("observed source provenance is missing")
    if (
        source.get("cell_id") != cell_id
        or source.get("start_rpt_cycle") != start
        or source.get("end_rpt_cycle") != end
        or source.get("action") != action
    ):
        raise ValueError("observed source cell, RPT endpoints, or action do not match the scored interval")
    preceding_action = source.get("preceding_action")
    history_code = source.get("action_history_code")
    if not isinstance(preceding_action, str) or not isinstance(history_code, str):
        raise ValueError("observed source must declare its action history and preceding action")
    previous_index = (start - 1) // 100
    interval_index = start // 100
    if (
        previous_index >= len(history_code)
        or interval_index >= len(history_code)
        or history_code[previous_index] != preceding_action
        or history_code[interval_index] != action
    ):
        raise ValueError("observed action history does not match preceding_action and interval action")

    qv_start = source.get("qv_start")
    qv_end = source.get("qv_end")
    if not isinstance(qv_start, Mapping) or not isinstance(qv_end, Mapping):
        raise ValueError("both observed 0.1C RPT source records are required")
    qv_rows = []
    for label, artifact, rpt_cycle, expected_capacity in (
        ("qv_start", qv_start, start, observed_0p1c_ah[0]),
        ("qv_end", qv_end, end, observed_0p1c_ah[1]),
    ):
        if artifact.get("cell_id") != cell_id or artifact.get("rpt_cycle") != rpt_cycle:
            raise ValueError(f"{label} source cell/RPT identity mismatch")
        if artifact.get("capacity_protocol_id") != "joule_mj1_0p1c_rpt_qv":
            raise ValueError(f"{label} source capacity protocol is missing or incompatible")
        path, actual_sha = _resolve_source_artifact(
            artifact, repo_root=repo_root, data_root=data_root, label=label
        )
        report = _read_json(path)
        if (
            report.get("experiment") != "SBI_0.1C"
            or int(report.get("cell_id", -1)) != cell_id
            or int(report.get("nominal_checkpoint_cycles", -1)) != rpt_cycle
            or report.get("status") != "encoded_not_inferred"
            or not report.get("source_member")
            or report.get("source_member") != artifact.get("source_member")
            or report.get("source_sha256") != artifact.get("source_member_sha256")
        ):
            raise ValueError(f"{label} Q-V report identity or source-member SHA mismatch")
        report_capacity = _finite_float(report.get("endpoint_capacity_ah"), label=f"{label}.endpoint_capacity_ah")
        if not math.isclose(report_capacity, expected_capacity, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"{label} observed 0.1C capacity differs from its source report")
        qv_rows.append(
            {
                "rpt_cycle": rpt_cycle,
                "path": artifact["path"],
                "file_sha256": actual_sha,
                "source_member": report["source_member"],
                "source_member_sha256": report["source_sha256"],
            }
        )

    retention = source.get("retention_1c")
    if not isinstance(retention, Mapping):
        raise ValueError("1C retention source provenance is missing")
    if (
        retention.get("cell_id") != cell_id
        or retention.get("start_cycle") != start
        or retention.get("end_cycle") != end
        or retention.get("capacity_protocol_id") != ONE_C_CAPACITY_PROTOCOL_ID
    ):
        raise ValueError("1C source cell, cycle bounds, or capacity protocol mismatch")
    retention_path, retention_sha = _resolve_source_artifact(
        retention, repo_root=repo_root, data_root=data_root, label="retention_1c"
    )
    with retention_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        action_row = next(reader, None)
        if header is None or action_row is None or action_row[0] != "CYC":
            raise ValueError("Retention.csv lacks the registered CYC/action header")
        try:
            cell_column = header.index(str(cell_id))
        except ValueError as exc:
            raise ValueError("Retention.csv does not contain the scored cell") from exc
        source_code = action_row[cell_column]
        if source_code != history_code:
            raise ValueError("Retention.csv action history differs from observed-source provenance")
        actual_values: dict[int, float] = {}
        for row in reader:
            if not row or not row[0].strip():
                continue
            try:
                cycle = int(row[0])
            except ValueError:
                continue
            if start <= cycle <= end:
                if cycle in actual_values:
                    raise ValueError(f"duplicate Retention.csv CYC row {cycle}")
                actual_values[cycle] = _finite_float(
                    row[cell_column], label=f"Retention.csv[{cell_id},{cycle}]"
                )
    expected_cycles = set(range(start, end + 1))
    if set(actual_values) != expected_cycles:
        raise ValueError("Retention.csv is missing one or more registered 1C cycle rows")
    normalized_observed = {str(key): value for key, value in observed_1c_ah_by_cycle.items()}
    for cycle, actual in actual_values.items():
        if str(cycle) not in normalized_observed:
            raise ValueError(f"observed 1C capacity is missing CYC {cycle}")
        supplied = _finite_float(normalized_observed[str(cycle)], label=f"observed_1c_ah_by_cycle[{cycle}]")
        if not math.isclose(actual, supplied, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"observed 1C capacity conflicts with Retention.csv CYC {cycle}")
    return {
        "status": "verified",
        "cell_id": cell_id,
        "start_rpt_cycle": start,
        "end_rpt_cycle": end,
        "preceding_action": preceding_action,
        "action": action,
        "action_history_code": history_code,
        "qv_reports": qv_rows,
        "retention_1c": {
            "path": retention["path"],
            "file_sha256": retention_sha,
            "capacity_protocol_id": ONE_C_CAPACITY_PROTOCOL_ID,
            "cycle_row_count": len(actual_values),
        },
    }


def _is_nonempty_id(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, str):
        return bool(value.strip())
    return False


def _is_valid_run_report_path(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    if not stripped or "\x00" in stripped:
        return False
    path = Path(stripped)
    return path.suffix == ".json" and bool(path.stem)


def _validate_fit_selection_provenance(provenance: Any) -> tuple[bool, str | None]:
    if not isinstance(provenance, Mapping):
        return False, "fit_selection_provenance_missing"
    excluded = provenance.get("excluded_heldout_cell_ids")
    if (
        not isinstance(excluded, Sequence)
        or isinstance(excluded, (str, bytes))
        or any(isinstance(item, bool) or not isinstance(item, int) for item in excluded)
    ):
        return False, "excluded_heldout_cell_ids_missing_or_malformed"
    if not set(PREREGISTERED_CELL_IDS).issubset(set(excluded)):
        return False, "excluded_heldout_cell_ids_incomplete"
    if provenance.get("heldout_cells_used_for_fit") is not False:
        return False, "heldout_cells_used_for_fit_not_explicitly_false"
    if provenance.get("heldout_cells_used_for_model_selection") is not False:
        return False, "heldout_cells_used_for_model_selection_not_explicitly_false"
    prior_forward_flag = provenance.get(
        "heldout_cells_used_for_prior_forward_simulation",
        provenance.get("heldout_cells_used_for_forward_simulation"),
    )
    if prior_forward_flag is not False:
        return False, "heldout_cells_used_for_prior_forward_simulation_not_explicitly_false"
    if (
        "heldout_cells_used_for_fit_selection_or_forward_simulation" in provenance
        and provenance.get("heldout_cells_used_for_fit_selection_or_forward_simulation") is not False
    ):
        return False, "heldout_cells_combined_exclusion_flag_not_false"
    source_ref = (
        provenance.get("source")
        or provenance.get("fit_artifact_path")
        or provenance.get("attestation")
    )
    if not isinstance(source_ref, str) or not source_ref.strip():
        return False, "fit_selection_provenance_source_missing"
    return True, None


def _same_chain_evidence(
    evidence: Mapping[str, Any] | None,
    *,
    start_cycle: int,
    end_cycle: int,
    action: str,
    preceding_action: str,
) -> tuple[bool, str | None]:
    if not isinstance(evidence, Mapping):
        return False, "simulated_chain_provenance_missing"
    chain_id = evidence.get("chain_id")
    q_start = evidence.get("q_start")
    checkpoint = evidence.get("continuation_checkpoint")
    continuation_job_id = evidence.get("continuation_job_id")
    job_attribution = evidence.get("continuation_job_attribution")
    records = evidence.get("cycle_records")
    if not isinstance(chain_id, str) or not chain_id.strip():
        return False, "chain_id_missing"
    if not isinstance(q_start, Mapping):
        return False, "q_start_provenance_missing"
    if (
        q_start.get("source_type") != "accepted_ageing_cycle_record"
        or q_start.get("cycle_number") != start_cycle
        or q_start.get("protocol_code") != preceding_action
        or q_start.get("status") != "completed"
        or q_start.get("accepted_for_continuation") is not True
        or not _is_nonempty_id(q_start.get("source_run_job_id"))
    ):
        return False, "q_start_is_not_an_accepted_preceding_cycle_record"
    if not isinstance(checkpoint, Mapping):
        return False, "continuation_checkpoint_provenance_missing"
    checkpoint_path = checkpoint.get("path")
    if (
        checkpoint.get("cycle_number") != start_cycle
        or checkpoint.get("full_rpt_protocol_complete") is not True
        or not isinstance(checkpoint_path, str)
        or not checkpoint_path.strip()
        or not _is_nonempty_id(checkpoint.get("source_job_id"))
        or str(checkpoint.get("source_job_id")) != str(q_start.get("source_run_job_id"))
    ):
        return False, "q_start_and_continuation_checkpoint_are_not_linked"
    if not _is_nonempty_id(continuation_job_id):
        return False, "continuation_job_id_missing"
    if not isinstance(job_attribution, Mapping):
        return False, "continuation_job_attribution_missing_or_conflicting"
    report_path = job_attribution.get("run_report_path")
    attr_source = job_attribution.get("source")
    if (
        not _is_valid_run_report_path(report_path)
        or (attr_source is not None and (not isinstance(attr_source, str) or not attr_source.strip()))
        or not _is_nonempty_id(job_attribution.get("job_id"))
        or not _is_nonempty_id(job_attribution.get("source_job_id"))
        or not isinstance(job_attribution.get("source_checkpoint"), str)
        or not job_attribution.get("source_checkpoint", "").strip()
        or str(job_attribution.get("job_id")) != str(continuation_job_id)
        or str(job_attribution.get("source_job_id")) != str(q_start.get("source_run_job_id"))
        or str(job_attribution.get("source_checkpoint")) != str(checkpoint_path)
    ):
        return False, "continuation_job_attribution_missing_or_conflicting"
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        return False, "accepted_cycle_record_list_missing"
    by_cycle: dict[int, Mapping[str, Any]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            return False, "malformed_cycle_record_provenance"
        try:
            cycle = int(record.get("cycle_number"))
        except (TypeError, ValueError):
            return False, "malformed_cycle_number_provenance"
        if cycle in by_cycle:
            return False, f"duplicate_cycle_provenance_{cycle}"
        by_cycle[cycle] = record
    expected = set(range(start_cycle + 1, end_cycle + 1))
    if set(by_cycle) != expected:
        return False, "cycle_record_provenance_does_not_match_requested_interval"
    for cycle, record in by_cycle.items():
        if (
            record.get("status") != "completed"
            or record.get("accepted_for_continuation") is not True
            or record.get("protocol_code") != action
            or record.get("job_id") not in (None, continuation_job_id, str(continuation_job_id))
        ):
            return False, f"cycle_{cycle}_was_not_an_accepted_same_action_continuation"
    return True, None


def _unscorable_interval(entry: Mapping[str, Any], reason: str) -> dict[str, Any]:
    provenance = entry.get("fit_selection_provenance")
    prov_valid, prov_reason = _validate_fit_selection_provenance(provenance)
    return {
        "cell_id": entry.get("cell_id"),
        "start_cycle": entry.get("start_cycle"),
        "end_cycle": entry.get("end_cycle"),
        "action": entry.get("action"),
        "status": "unscorable",
        "failure_reason": reason,
        "metrics": {},
        "gates": _false_gates(reason),
        "fit_selection_provenance": provenance if isinstance(provenance, Mapping) else None,
        "fit_selection_provenance_status": "verified" if prov_valid else "unverified",
        "fit_selection_provenance_reason": prov_reason,
        "passed_all_gates": False,
        **QUALITY_FLAGS,
    }


def score_interval(
    entry: Mapping[str, Any],
    *,
    repo_root: Path | None = None,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Score one interval in raw units, with no shifts or cross-chain J fill."""
    identity = {key: entry.get(key) for key in ("cell_id", "start_cycle", "end_cycle", "action")}
    status = entry.get("status")
    if status != "completed":
        return _unscorable_interval(entry, f"interval_status_{status or 'missing'}")
    try:
        start = int(entry["start_cycle"])
        end = int(entry["end_cycle"])
        if end - start != 100:
            raise ValueError("registered interval must span exactly 100 cycles")
        observed_start_ah, observed_end_ah = _capacity_pair(
            entry.get("observed_0p1c_ah"), label="observed_0p1c_ah"
        )
        simulated_start_ah, simulated_end_ah = _capacity_pair(
            entry.get("simulated_0p1c_ah"), label="simulated_0p1c_ah"
        )
        observed = _cycle_values(
            entry.get("observed_1c_ah_by_cycle", {}), start, end, label="observed_1c_ah_by_cycle"
        )
        simulated = _cycle_values(
            entry.get("simulated_1c_ah_by_cycle", {}), start, end, label="simulated_1c_ah_by_cycle"
        )
        observed_q_start = _finite_float(
            entry.get("observed_1c_ah_by_cycle", {}).get(str(start),
                entry.get("observed_1c_ah_by_cycle", {}).get(start)),
            label=f"observed_1c_ah_by_cycle[{start}]",
        )
        simulated_q_start = _finite_float(
            entry.get("simulated_1c_ah_by_cycle", {}).get(str(start),
                entry.get("simulated_1c_ah_by_cycle", {}).get(start)),
            label=f"simulated_1c_ah_by_cycle[{start}]",
        )
        source_validation = _validate_observed_source_provenance(
            entry,
            observed_0p1c_ah=(observed_start_ah, observed_end_ah),
            observed_1c_ah_by_cycle=entry.get("observed_1c_ah_by_cycle", {}),
            repo_root=repo_root,
            data_root=data_root,
        )
        chain_valid, chain_reason = _same_chain_evidence(
            entry.get("simulated_chain"),
            start_cycle=start,
            end_cycle=end,
            action=source_validation["action"],
            preceding_action=source_validation["preceding_action"],
        )
        curve = _curve_error_metrics(observed, simulated)
        observed_shape = curve["observed_shape"]
        simulated_shape = curve["simulated_shape"]
        shape_error = curve["simulated_minus_observed_shape"]
        # Q[start+1]-Q[start] is explicit here; Q[start+1] is curve index 0.
        j_obs = 1000.0 * (observed[0] - observed_q_start)
        j_sim = 1000.0 * (simulated[0] - simulated_q_start)
        metrics = {
            "start_0p1c_error_mAh": 1000.0 * (simulated_start_ah - observed_start_ah),
            "end_0p1c_error_mAh": 1000.0 * (simulated_end_ah - observed_end_ah),
            "0p1c_observed_change_mAh": 1000.0 * (observed_end_ah - observed_start_ah),
            "0p1c_simulated_change_mAh": 1000.0 * (simulated_end_ah - simulated_start_ah),
            "0p1c_increment_error_mAh": 1000.0 * (
                (simulated_end_ah - simulated_start_ah) - (observed_end_ah - observed_start_ah)
            ),
            "one_c_rmse_mAh": float(curve["curve_rmse_mah"]),
            "one_c_mae_mAh": float(curve["curve_mae_mah"]),
            "one_c_signed_bias_mAh": float(curve["curve_signed_bias_mah"]),
            "j_observed_mAh": j_obs,
            "j_simulated_mAh": j_sim,
            "j_signed_error_mAh": j_sim - j_obs,
            "raw_q1_q10_observed_mAh": float(observed_shape["raw_drop_q1_q10_mah"]),
            "raw_q1_q10_simulated_mAh": float(simulated_shape["raw_drop_q1_q10_mah"]),
            "raw_q1_q10_signed_error_mAh": float(shape_error["raw_drop_q1_q10_mah"]),
            "wave_frozen_e10_observed_mAh": float(observed_shape["wave_frozen_e10_mah"]),
            "wave_frozen_e10_simulated_mAh": float(simulated_shape["wave_frozen_e10_mah"]),
            "wave_frozen_e10_signed_error_mAh": float(shape_error["wave_frozen_e10_mah"]),
            "late_slope_adjusted_excess_observed_mAh": float(
                observed_shape["late_slope_adjusted_raw_mah"]
            ),
            "late_slope_adjusted_excess_simulated_mAh": float(
                simulated_shape["late_slope_adjusted_raw_mah"]
            ),
            "late_slope_adjusted_excess_signed_error_mAh": float(
                shape_error["late_slope_adjusted_raw_mah"]
            ),
            "slope_10_50_signed_error_mAh_per_cycle": float(
                shape_error["slope_10_50_mah_per_cycle"]
            ),
            "slope_50_100_signed_error_mAh_per_cycle": float(
                shape_error["slope_50_100_mah_per_cycle"]
            ),
            "quadratic_second_derivative_signed_error_mAh_per_cycle2": float(
                shape_error["quadratic_second_derivative_mah_per_cycle2"]
            ),
        }
        abs_values = {
            "start_0p1c_abs_error_mAh": abs(metrics["start_0p1c_error_mAh"]),
            "end_0p1c_abs_error_mAh": abs(metrics["end_0p1c_error_mAh"]),
            "one_c_rmse_mAh": metrics["one_c_rmse_mAh"],
            "one_c_mae_mAh": metrics["one_c_mae_mAh"],
            "j_abs_error_mAh": abs(metrics["j_signed_error_mAh"]),
            "raw_q1_q10_abs_error_mAh": abs(metrics["raw_q1_q10_signed_error_mAh"]),
            "wave_frozen_e10_abs_error_mAh": abs(metrics["wave_frozen_e10_signed_error_mAh"]),
            "slope_10_50_abs_error_mAh_per_cycle": abs(
                metrics["slope_10_50_signed_error_mAh_per_cycle"]
            ),
            "slope_50_100_abs_error_mAh_per_cycle": abs(
                metrics["slope_50_100_signed_error_mAh_per_cycle"]
            ),
            "quadratic_second_derivative_abs_error_mAh_per_cycle2": abs(
                metrics["quadratic_second_derivative_signed_error_mAh_per_cycle2"]
            ),
        }
        gates = {
            name: evaluate_threshold(name, value, evidence_valid=(chain_valid if name == "j_abs_error_mAh" else True))
            for name, value in abs_values.items()
        }
        gates["j_same_continuous_chain"] = {
            "passed": chain_valid,
            "reason": chain_reason,
            "chain_id": (entry.get("simulated_chain") or {}).get("chain_id"),
        }
        sign_applies = abs(j_obs) >= 3.0
        same_sign = (j_sim > 0.0 and j_obs > 0.0) or (j_sim < 0.0 and j_obs < 0.0) or (
            j_sim == 0.0 and j_obs == 0.0
        )
        gates["j_same_sign_when_observed_magnitude_at_least_3_mAh"] = {
            "condition": "abs(J_observed_mAh) >= 3.0",
            "condition_applies": sign_applies,
            "observed_magnitude_mAh": abs(j_obs),
            "passed": bool(chain_valid and (not sign_applies or same_sign)),
            "reason": chain_reason if not chain_valid else (
                None if not sign_applies or same_sign else "j_sign_mismatch"
            ),
        }
        provenance = entry.get("fit_selection_provenance")
        prov_valid, prov_reason = _validate_fit_selection_provenance(provenance)
        return {
            **identity,
            "status": "scored",
            "metrics": metrics,
            "gates": gates,
            "observed_source_validation": source_validation,
            "simulated_chain_provenance": {
                "valid": chain_valid,
                "reason": chain_reason,
                "chain_id": (entry.get("simulated_chain") or {}).get("chain_id"),
            },
            "fit_selection_provenance": provenance if isinstance(provenance, Mapping) else None,
            "fit_selection_provenance_status": "verified" if prov_valid else "unverified",
            "fit_selection_provenance_reason": prov_reason,
            "passed_all_gates": all(gate.get("passed") is True for gate in gates.values()),
            **QUALITY_FLAGS,
        }
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, OSError) as exc:
        provenance = entry.get("fit_selection_provenance")
        prov_valid, prov_reason = _validate_fit_selection_provenance(provenance)
        return {
            **identity,
            "status": "unscorable",
            "failure_reason": f"{type(exc).__name__}: {exc}",
            "metrics": {},
            "gates": _false_gates("required_input_or_provenance_invalid"),
            "fit_selection_provenance": provenance if isinstance(provenance, Mapping) else None,
            "fit_selection_provenance_status": "verified" if prov_valid else "unverified",
            "fit_selection_provenance_reason": prov_reason,
            "passed_all_gates": False,
            **QUALITY_FLAGS,
        }


def _fit_selection_provenance_summary(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows = []
    for entry in entries:
        provenance = entry.get("fit_selection_provenance") if isinstance(entry, Mapping) else None
        valid, reason = _validate_fit_selection_provenance(provenance)
        rows.append(
            {
                "cell_id": entry.get("cell_id") if isinstance(entry, Mapping) else None,
                "status": "verified" if valid else "unverified",
                "reason": reason,
                "provenance": provenance if isinstance(provenance, Mapping) else None,
            }
        )
    all_verified = len(rows) == FIXED_DENOMINATOR and all(row["status"] == "verified" for row in rows)
    return {
        "status": "verified" if all_verified else "unverified",
        "heldout_cells_excluded_verified": all_verified,
        "required_excluded_cell_ids": list(PREREGISTERED_CELL_IDS),
        "entries": rows,
    }


def score_preregistered_cohort(
    entries: Sequence[Mapping[str, Any]],
    *,
    repo_root: Path | None = None,
    data_root: Path | None = None,
    cohort_fit_selection_provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Score the six fixed intervals; missing, failed, duplicate or replaced rows stay in N=6."""
    by_cell: dict[int, list[Mapping[str, Any]]] = {}
    unexpected: list[Any] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            unexpected.append(None)
            continue
        try:
            cell_id = int(entry.get("cell_id"))
        except (TypeError, ValueError):
            unexpected.append(entry.get("cell_id"))
            continue
        by_cell.setdefault(cell_id, []).append(entry)
    expected_cell_ids = {int(row["cell_id"]) for row in PREREGISTERED_INTERVALS}
    unexpected.extend(sorted(cell_id for cell_id in by_cell if cell_id not in expected_cell_ids))
    expected_rows = []
    scored_rows = []
    for expected in PREREGISTERED_INTERVALS:
        cell_id = expected["cell_id"]
        candidates = by_cell.get(cell_id, [])
        if len(candidates) == 0:
            row = _unscorable_interval({**expected, "status": "missing"}, "fixed_interval_missing")
        elif len(candidates) > 1:
            row = _unscorable_interval({**expected, "status": "duplicate"}, "duplicate_fixed_cell_entries")
        else:
            candidate = dict(candidates[0])
            if candidate.get("fit_selection_provenance") is None and cohort_fit_selection_provenance is not None:
                candidate["fit_selection_provenance"] = cohort_fit_selection_provenance
            if any(candidate.get(key) != expected[key] for key in ("start_cycle", "end_cycle", "action")):
                row = _unscorable_interval(candidate, "fixed_interval_identity_mismatch")
            else:
                row = score_interval(candidate, repo_root=repo_root, data_root=data_root)
        expected_rows.append(expected)
        scored_rows.append(row)
    fit_summary = _fit_selection_provenance_summary(scored_rows)
    if cohort_fit_selection_provenance is not None:
        cohort_prov_valid, cohort_prov_reason = _validate_fit_selection_provenance(
            cohort_fit_selection_provenance
        )
        fit_summary["cohort_attestation_status"] = "verified" if cohort_prov_valid else "unverified"
        fit_summary["cohort_attestation_reason"] = cohort_prov_reason
        if not cohort_prov_valid:
            fit_summary["status"] = "unverified"
            fit_summary["heldout_cells_excluded_verified"] = False
    return {
        "cohort": "issue33_round5_preregistered_six",
        "requested_denominator": FIXED_DENOMINATOR,
        "actual_denominator": len(scored_rows),
        "preregistered_intervals": expected_rows,
        "unexpected_cell_ids_ignored": unexpected,
        "scored_interval_count": sum(row["status"] == "scored" for row in scored_rows),
        "passed_interval_count": sum(row["passed_all_gates"] for row in scored_rows),
        "intervals": scored_rows,
        "cohort_passed": (
            len(scored_rows) == FIXED_DENOMINATOR
            and all(row["passed_all_gates"] for row in scored_rows)
            and fit_summary["heldout_cells_excluded_verified"] is True
        ),
        "fit_selection_provenance": fit_summary,
        **QUALITY_FLAGS,
    }


def _read_capacity_matrix(
    path: Path,
    *,
    development_cell_column: int,
    selected_row_labels: set[int],
) -> dict[str, Any]:
    """Keep row labels and cell 8 development values only; discard other cells' values."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        columns = next(reader, None)
        action_row = next(reader, None)
        if columns is None or action_row is None or action_row[0] != "CYC":
            raise ValueError(f"capacity table must have a column header and CYC/action row: {path}")
        cycle_labels: set[int] = set()
        selected_values: dict[int, float] = {}
        for row in reader:
            if not row or not row[0].strip():
                continue
            try:
                label = int(row[0])
            except ValueError:
                continue
            if label in cycle_labels:
                raise ValueError(f"duplicate capacity-table row label {label}: {path}")
            cycle_labels.add(label)
            if label in selected_row_labels:
                if development_cell_column >= len(row):
                    raise ValueError(f"cell 8 column is missing from row {label}: {path}")
                selected_values[label] = float(row[development_cell_column])
    return {
        "column_labels": columns,
        "action_row": action_row,
        "cycle_labels": cycle_labels,
        "selected_cell8_values": selected_values,
    }


def _record_index(path: Path) -> dict[tuple[int, int], dict[str, str]]:
    result = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["cell_id"]), int(row["nominal_checkpoint_cycles"]))
            if key in result:
                raise ValueError(f"duplicate Q-V observation record: {key}")
            result[key] = row
    return result


def _checkpoint_state_summary(checkpoint_json: Path) -> dict[str, Any]:
    metadata = _read_json(checkpoint_json)
    state_path = checkpoint_json.with_name("native_state.pkl")
    result: dict[str, Any] = {
        "checkpoint_metadata_path": str(checkpoint_json),
        "native_state_path": str(state_path),
        "native_state_exists": state_path.is_file(),
        "cell_id": metadata.get("cell_id"),
        "rpt_cycle": metadata.get("rpt_cycle"),
        "model_time_s": metadata.get("model_time_s"),
        "mechanical_lam_increment_mol": metadata.get("mechanical_lam_increment_mol"),
        "seven_d_log10_values": metadata.get("seven_d_log10_values"),
        "sei_reference_thickness_m": metadata.get("sei_reference_thickness_m"),
        "provenance": metadata.get("provenance", {}),
        "read_only_state_evaluation": "not_attempted",
    }
    if not state_path.is_file():
        result["read_only_state_evaluation"] = "native_state_pickle_missing"
        return result
    try:
        import cloudpickle

        with state_path.open("rb") as stream:
            bundle = cloudpickle.load(stream)
        solution = bundle.get("solution") if isinstance(bundle, Mapping) else bundle
        if solution is None:
            raise ValueError("serialized checkpoint has no solution")
        variables = (
            "Average negative particle stoichiometry",
            "Average positive particle stoichiometry",
            "Total lithium in electrolyte [mol]",
            "Total lithium [mol]",
            "Total lithium lost to side reactions [mol]",
            "Total lithium in primary phase in negative electrode [mol]",
            "Total lithium in primary phase in positive electrode [mol]",
        )
        terminal = {}
        for name in variables:
            values = np.asarray(solution[name].entries, dtype=np.float64)
            terminal[name] = float(values.reshape(-1)[-1])
        state = bundle if isinstance(bundle, Mapping) else {}
        boundary = state.get("boundary")
        handoff = state.get("handoff")
        if boundary is not None:
            local = boundary.local
            terminal["external_boundary"] = {
                "accessible_fraction": float(boundary.accessible_fraction),
                "dry_pore_volume_m3": float(boundary.dry_pore_volume_m3),
                "local_pore_volume_m3": float(local.pore_volume_m3),
                "jelly_roll_lithium_mol": float(local.jelly_roll_lithium_mol),
                "reservoir_lithium_mol": float(local.reservoir_lithium_mol),
                "reservoir_ec_mol": float(local.reservoir_ec_mol),
            }
        if handoff is not None:
            terminal["pending_handoff"] = {
                "source_fraction": float(handoff.source_fraction),
                "target_fraction": float(handoff.target_fraction),
                "source_liquid_lithium_mol": float(handoff.source_liquid_lithium_mol),
                "target_liquid_lithium_mol": float(handoff.target_liquid_lithium_mol),
                "target_pore_volume_m3": float(handoff.target_pore_volume_m3),
            }
        result.update(
            read_only_state_evaluation="loaded_stored_solution_no_solver_call",
            explicit_full_cell_soc_variable_available=False,
            soc_proxies={
                "definition": "terminal volume-averaged active-particle stoichiometry; not a separately calibrated full-cell SOC",
                "negative": terminal["Average negative particle stoichiometry"],
                "positive": terminal["Average positive particle stoichiometry"],
            },
            terminal_inventory=terminal,
        )
        del bundle, solution
    except Exception as exc:  # Stored-pickle inspection is diagnostic, not a solve prerequisite.
        result.update(
            read_only_state_evaluation="unavailable",
            state_read_error=f"{type(exc).__name__}: {exc}",
            explicit_full_cell_soc_variable_available=False,
        )
    return result


def audit_round5_sources_and_states(
    *,
    repo_root: Path,
    data_root: Path,
    results_root: Path,
) -> dict[str, Any]:
    """Audit source capacity semantics, saved checkpoints, and the next-slice design."""
    repo_root = Path(repo_root).resolve()
    data_root = Path(data_root).expanduser().resolve()
    results_root = Path(results_root).expanduser().resolve()
    lg_data_root = data_root / "LG_MJ1" if (data_root / "LG_MJ1").is_dir() else data_root
    round5_dir = results_root / "CCCV/issue33_digital_twin/round5"
    prereg_path = round5_dir / "preregistration.md"
    coordinates_path = round5_dir / COORDINATES_FILENAME
    prereg_sha = _sha256(prereg_path)
    if prereg_sha != PREREGISTRATION_SHA256:
        raise ValueError("round-five preregistration SHA-256 differs from the frozen value")
    coordinates = _read_json(coordinates_path)

    manifest_path = repo_root / "data/LG_MJ1/manifests/joule_discharge_source.json"
    verification_path = repo_root / "data/LG_MJ1/manifests/joule_discharge_verification.json"
    manifest = _read_json(manifest_path)
    verification = _read_json(verification_path)
    retention_path = lg_data_root / "raw/retention/Retention.csv"
    retention_rpt_path = lg_data_root / "raw/retention/Retention_RPT.csv"
    retention_table = _read_capacity_matrix(
        retention_path,
        development_cell_column=8,
        selected_row_labels={200, 201, 210, 300, 400},
    )
    retention_rpt_table = _read_capacity_matrix(
        retention_rpt_path,
        development_cell_column=8,
        selected_row_labels={3, 4, 5},
    )
    retention_cycle_labels = retention_table["cycle_labels"]
    retention_rpt_cycle_labels = sorted(retention_rpt_table["cycle_labels"])
    retention_headers = retention_table["action_row"]
    records_path = repo_root / "data/LG_MJ1/observations/records.csv"
    observation_root = repo_root / "data/LG_MJ1/observations"
    observation_records = _record_index(records_path)

    fixed_cell_audit = []
    for interval in PREREGISTERED_INTERVALS:
        cell_id = int(interval["cell_id"])
        start = int(interval["start_cycle"])
        end = int(interval["end_cycle"])
        protocol_code = retention_headers[cell_id] if cell_id < len(retention_headers) else ""
        preceding_index = (start - 1) // 100
        action_index = start // 100
        preceding_action_from_history = (
            protocol_code[preceding_index] if preceding_index < len(protocol_code) else None
        )
        action_from_history = protocol_code[action_index] if action_index < len(protocol_code) else None
        qv_reports = []
        for cycle in (start, end):
            row = observation_records.get((cell_id, cycle))
            report_path = observation_root / row["report"] if row and row.get("report") else None
            qv_reports.append(
                {
                    "rpt_cycle": cycle,
                    "observation_record_exists": row is not None,
                    "observation_report_exists": bool(report_path and report_path.is_file()),
                    "source_member": row.get("source_member") if row else None,
                    "source_record_status": row.get("status") if row else None,
                }
            )
        retention_rows_present = all(cycle in retention_cycle_labels for cycle in range(start, end + 1))
        fixed_cell_audit.append(
            {
                **interval,
                "retention_protocol_history_code": protocol_code,
                "preceding_action_from_history": preceding_action_from_history,
                "action_position_in_history": action_index + 1,
                "action_from_history_code": action_from_history,
                "action_matches_preregistration": action_from_history == interval["action"],
                "retention_1c_cycle_rows_present": retention_rows_present,
                "retention_rpt_source_row_labels_present": bool(retention_rpt_cycle_labels),
                "qv_checkpoint_source_records": qv_reports,
                "capacity_values_read_for_this_fixed_cell": False,
                "fit_selection_or_forward_simulation_performed": False,
            }
        )

    cell8_reports = {}
    for cycle in (200, 300, 400):
        record = observation_records.get((8, cycle))
        if record is None:
            raise ValueError(f"cell 8 RPT{cycle} Q-V observation record is missing")
        report = _read_json(observation_root / record["report"])
        cell8_reports[cycle] = {
            "rpt_cycle": cycle,
            "source_member": report.get("source_member"),
            "source_sha256": report.get("source_sha256"),
            "endpoint_capacity_ah": float(report["endpoint_capacity_ah"]),
            "endpoint_voltage_v": float(report["endpoint_voltage_v"]),
            "protocol_provenance": report.get("protocol_provenance"),
            "time_reconstructed": report.get("time_reconstructed"),
            "source_report_path": (Path("data/LG_MJ1/observations") / record["report"]).as_posix(),
        }
    cell8_history = retention_headers[8]
    cell8_1c = retention_table["selected_cell8_values"]
    if not all(cycle in cell8_1c for cycle in (200, 201, 210, 300, 400)):
        raise ValueError("cell 8 source retention is missing a requested cycle label")
    cell8_rpt = {}
    for rpt_cycle, rpt_row_label in ((200, 3), (300, 4), (400, 5)):
        rpt_cell8_values = retention_rpt_table["selected_cell8_values"]
        if rpt_row_label not in rpt_cell8_values:
            raise ValueError(f"cell 8 Retention_RPT.csv row {rpt_row_label} is missing")
        cell8_rpt[rpt_cycle] = {
            "source_row_label": rpt_row_label,
            "capacity_ah": rpt_cell8_values[rpt_row_label],
            "matching_qv_report_capacity_ah": cell8_reports[rpt_cycle]["endpoint_capacity_ah"],
            "matches_qv_endpoint": math.isclose(
                rpt_cell8_values[rpt_row_label], cell8_reports[rpt_cycle]["endpoint_capacity_ah"],
                rel_tol=0.0, abs_tol=1e-9,
            ),
            "row_mapping_basis": "capacity equality with the reported nominal Q-V checkpoint; source CYC row itself is not labeled with the nominal RPT cycle",
        }

    coordinates_summary = {
        "source_jobs": coordinates.get("source_jobs"),
        "scope": coordinates.get("scope"),
        "rpt_0p1c_net_and_cc_countercomparison": coordinates.get("rpt_0p1c_net_and_cc_countercomparison"),
        "1c_simulated_cycle_segments_ah": coordinates.get("1c_simulated_cycle_segments_ah"),
        "1c_diagnostic": coordinates.get("1c_diagnostic"),
        "interpretation": coordinates.get("interpretation"),
        "sha256": _sha256(coordinates_path),
    }

    results_issue33 = results_root / "CCCV/issue33_digital_twin"
    checkpoint_specs = {
        "60377_rpt200_post": results_issue33 / "track_b_full_rollout/rpt_200/endpoint_checkpoint.json",
        "60492_rpt300_post": results_issue33 / "round3/physics/native_forward/rpt_300/endpoint_checkpoint.json",
        "rpt400_pre_after_d400": results_issue33 / "round4/physical_accuracy/pre_rpt400_state/endpoint_checkpoint.json",
        "rpt400_post_full_rpt": results_issue33 / "round4/physical_accuracy/rpt_treatment_rpt400/endpoint_checkpoint.json",
        "rpt_arm_d401_post": results_issue33 / "round4/physical_accuracy/rpt_d401_state/endpoint_checkpoint.json",
        "62218_no_rpt_d401_post": results_issue33 / "round4/physical_accuracy/no_rpt_control_coupled/no_rpt_d401_state/endpoint_checkpoint.json",
    }
    checkpoints = {
        label: _checkpoint_state_summary(path)
        for label, path in checkpoint_specs.items()
    }
    r4_run = _read_json(results_issue33 / "round4/physical_accuracy/run_report.json")
    rpt400 = _read_json(results_issue33 / "round4/physical_accuracy/rpt400.json")
    no_rpt_run = _read_json(
        results_issue33 / "round4/physical_accuracy/no_rpt_control_coupled/run_report.json"
    )
    control_score = _read_json(
        results_issue33 / "round4/physical_accuracy/no_rpt_control_coupled/control_score.json"
    )
    checkpoint_inventory = _read_json(
        results_issue33 / "round4/physical_accuracy/checkpoint_inventory.json"
    )
    rpt_payload = rpt400.get("rpt") or {}
    rpt_continuation_provenance = rpt_payload.get("continuation_state_provenance") or {}
    rpt_batches = rpt_payload.get("batches") or []
    rpt_complete = rpt_payload.get("full_rpt_protocol_complete") is True
    completed_steps = rpt_payload.get("completed_step_count")
    rpt400_meta = {
        "source_checkpoint": checkpoints["rpt400_pre_after_d400"]["checkpoint_metadata_path"],
        "recoverable_prestate_scope": {
            "rpt200": "No pre-RPT200 native Solution checkpoint was persisted in the reviewed 60377/60492 artifacts; accepted cycle-200 M record and the full-RPT200 post-state are recoverable.",
            "rpt400": "The later saved pre-RPT400 state is recoverable after D400; the complete RPT400 post-state and the 62218 no-RPT D401 post-state are also saved.",
            "inventory_decision": checkpoint_inventory.get("decision"),
            "inventory_decision_scope": "The inventory decision searched nominal-history pre-RPT checkpoints before the counterfactual R4 prefix was saved; round-five contrasts use the explicit counterfactual pre_rpt400_state after H301-350/D351-400 and D400.",
        },
        "counterfactual_shared_prefix": {
            "H_cycles": (r4_run.get("stages", {}).get("shared_prefix") or {}).get("H_cycles"),
            "D_cycles": (r4_run.get("stages", {}).get("shared_prefix") or {}).get("D_cycles"),
            "last_action_before_rpt400": (r4_run.get("pre_rpt400_snapshot") or {}).get("last_action"),
        },
        "pre_rpt400_event": r4_run.get("pre_rpt400_snapshot", {}).get("terminal_event"),
        "rpt400_full_protocol": {
            "status": rpt_payload.get("status", rpt400.get("status")),
            "full_rpt_protocol_complete": rpt_complete,
            "completed_batches": len(rpt_batches),
            "expected_batches": rpt_continuation_provenance.get("expected_batch_count"),
            "completed_steps": completed_steps,
            "expected_steps": rpt_continuation_provenance.get("expected_step_count"),
            "model_time_delta_s": rpt400.get("model_time_delta_s"),
            "wall_time_s": rpt400.get("external_stage_wall_time_s"),
            "capacity_ah_by_rate": rpt400.get("capacity_ah_by_rate"),
            "terminal_event": rpt400.get("terminal_event"),
            "summed_loss_increments_mol": (rpt400.get("physics") or {}).get("summed_loss_increments_mol"),
            "terminal_inventory_changes": {
                key: value
                for key, value in ((rpt400.get("physics") or {}).get("endpoint_values") or {}).items()
                if key in (
                    "electrolyte_lithium_mol",
                    "particle_lithium_mol",
                    "planar_sei_lithium_loss_mol",
                    "crack_sei_lithium_loss_mol",
                    "plating_lithium_loss_mol",
                    "total_lithium_lost_mol",
                )
            },
            "max_abs_lithium_closure_residual_mol": (rpt400.get("physics") or {}).get(
                "maximum_absolute_lithium_closure_residual_mol"
            ),
        },
        "no_rpt_control": {
            "job_id": no_rpt_run.get("slurm_job_id"),
            "completed": no_rpt_run.get("status") == "completed",
            "explicit_no_rpt_control": no_rpt_run.get("explicit_no_rpt_control"),
            "wait_s": control_score.get("no_rpt_wait_s"),
            "time_matched": control_score.get("time_matched"),
            "exact_soc_matched": False,
            "shared_q400_1c_ah": control_score.get("shared_q400_1c_ah"),
            "rpt_arm_j_mAh": control_score.get("rpt_arm_J_mAh"),
            "no_rpt_arm_j_mAh": control_score.get("no_rpt_arm_J_mAh"),
            "rpt_minus_no_rpt_j_mAh": control_score.get("rpt_minus_no_rpt_J_mAh"),
            "terminal_capacity_probe_difference_mAh": control_score.get(
                "post_rpt_minus_no_rpt_0p1c_mAh"
            ),
        },
    }
    source_protocol = {
        "source_manifest": {
            "path": _repo_relative(manifest_path, repo_root),
            "sha256": _sha256(manifest_path),
            "kind": manifest.get("kind"),
            "paper_doi": manifest.get("paper_doi"),
            "data_doi": manifest.get("data_doi"),
            "repository_ref": manifest.get("repository_ref"),
            "protocol_family": manifest.get("protocol_family"),
            "cell_ids": manifest.get("cell_ids"),
        },
        "official_source_verification": {
            "path": _repo_relative(verification_path, repo_root),
            "sha256": _sha256(verification_path),
            "verified_utc": verification.get("verified_utc"),
            "verified_member_count": (verification.get("archive") or {}).get("member_count"),
            "paper_printed_page_11": (verification.get("paper") or {}).get("methods_printed_page_11"),
            "paper_printed_page_12": (verification.get("paper") or {}).get("methods_printed_page_12"),
        },
        "measured_0p1c_qv": {
            "cell_8_endpoints": cell8_reports,
            "source_file_contract": "official observation is Q-V only; source manifest says measured time/current/Step fields are absent",
            "source_endpoint_capacity_rule": "source Q-V endpoint is the final recorded Q coordinate; report marks time_reconstructed=false",
            "source_cc_cv_inclusion": "manifest calls it a full CC-CV RPT discharge, but the Q-V member has no current, time, or Step fields; actual CC/CV segment contributions and terminal current are not independently recoverable",
            "nominal_project_protocol": "0.1C and 0.5C modes each have the registered SOC-pulse/rest sequence, then full charge; 0.1C discharge is CC to 2.5 V then CV to 0.05C and 0.5C discharge CV cutoff is 0.2C. This is the model protocol, not proof of source event-level cutoff",
        },
        "measured_1c_retention": {
            "source_root": "BETABATTERY_DATA_DIR",
            "source_table": "LG_MJ1/raw/retention/Retention.csv",
            "source_table_sha256": _sha256(retention_path),
            "cycle_labels_present": [min(retention_cycle_labels), max(retention_cycle_labels)],
            "cycle_row_count": len(retention_cycle_labels),
            "cell_8_action_history_code": cell8_history,
            "cell_8_action_201_300": cell8_history[2],
            "nominal_action_protocols": {
                "M": "0.5C charge to 3.8 V/CV to 0.1C",
                "D": "2C charge to 3.9 V/CV to 0.1C",
                "H": "2C charge to 4.0 V/CV to 0.1C",
                "shared_cycle_tail": "0.5C charge to 4.2 V/CV to 0.05C, then 1C discharge CC to 2.5 V/CV to 0.1C",
            },
            "cell_8_observed_ah_by_actual_cycle": cell8_1c,
            "cell_8_q1c_cycle_200_to_201_change_mAh": 1000.0 * (cell8_1c[201] - cell8_1c[200]),
            "rpt_source_table": "LG_MJ1/raw/retention/Retention_RPT.csv",
            "rpt_source_table_sha256": _sha256(retention_rpt_path),
            "rpt_source_row_labels": retention_rpt_cycle_labels,
            "cell_8_rpt_capacity_crosscheck": cell8_rpt,
            "paper_nominal_cycling_discharge": "1C CC-CV to 2.5 V; CV cutoff 0.1C (paper Methods, printed page 11)",
            "source_table_limit": "retention table stores one capacity value per CYC row and an action-history code; it has no per-step current/time/Step fields and cannot decompose CC versus CV contribution",
        },
    }

    anchor_coords = None
    registration_path = results_issue33 / "round4/physical_accuracy/resource_registration.json"
    if registration_path.is_file():
        registration = _read_json(registration_path)
        anchor_coords = (registration.get("fixed_model") or {}).get("eleven_d_sampling_coordinates")
    next_slice = {
        "status": "specification_only_no_simulation_submitted",
        "sample": "cell 8 development diagnostic only; none of the preregistered six cells used",
        "contrast_1_registered_11d_start_anchor": {
            "question": "With 7D frozen, does the existing 11D physical endpoint projection reduce the 0.1C RPT400 capacity error from the same native state?",
            "exact_input_checkpoint": checkpoints["rpt400_pre_after_d400"]["native_state_path"],
            "input_event": "cell 8 D400 discharge CV cutoff at 2.5 V and 0.1C; RPT400 not started",
            "fixed_7d_log10": checkpoints["rpt400_pre_after_d400"]["seven_d_log10_values"],
            "fixed_11d_sampling_coordinates_source": str(registration_path),
            "fixed_11d_sampling_coordinates": anchor_coords,
            "observed_qv_source": cell8_reports[400],
            "arms": {
                "unanchored": "Use the saved native state unchanged; run one isolated registered 0.1C charge/discharge Q-V probe.",
                "anchored": "From the identical state build the already-registered EndpointStateMappingRequest from cell 8 RPT400 Q-V and fixed 11D coordinates; call build_endpoint_corrected_state; run the identical isolated probe.",
            },
            "probe_steps": [
                "0.1C CC charge to 4.2 V",
                "CV charge at 4.2 V to 0.05C (0.175 A for 3.5 Ah)",
                "0.1C CC discharge to 2.5 V",
                "CV discharge at 2.5 V to 0.05C (0.175 A)",
            ],
            "measurements": ["raw net Ah and Q-V endpoint", "100-point encoded Q-V diagnostic", "before/after lithium inventories and handoff deltas"],
            "stop_rule": "exactly one probe per arm; no ageing cycles, fitting, model comparison, or candidate replacement",
        },
        "contrast_2_rpt400_vs_equal_time_equal_soc_no_rpt": {
            "question": "At the same saved cell 8 pre-RPT400 state and fixed 7D, does the complete two-mode RPT change the subsequent same-action D401 boundary response after elapsed model time and operational SOC are matched?",
            "exact_shared_input_checkpoint": checkpoints["rpt400_pre_after_d400"]["native_state_path"],
            "fixed_7d_log10": checkpoints["rpt400_pre_after_d400"]["seven_d_log10_values"],
            "treatment": "Reuse the already completed RPT400 treatment state: 38 batches/144 steps, 0.1C and 0.5C modes, then D401; no RPT rerun is needed for the specification.",
            "control": {
                "omit": "All RPT SOC pulses, rests and full charge/discharge sequences.",
                "elapsed_model_time_target_s": rpt400.get("model_time_delta_s"),
                "time_match": "Use 0 A rest plus a single low-rate SOC trim; allocate rest duration so total model time equals the RPT treatment duration exactly.",
                "operational_soc_definition": "terminal volume-averaged negative-particle stoichiometry from the saved treatment endpoint",
                "target_soc_proxy": (checkpoints["rpt400_post_full_rpt"].get("soc_proxies") or {}).get("negative"),
                "absolute_tolerance": 1e-5,
                "record_also": "positive-particle mean stoichiometry, coulomb throughput, side-reaction and external-pool changes; the two-electrode stoichiometry pair is not claimed to match exactly",
            },
            "common_continuation": "From each conditioned branch run the same D401 protocol once. Q400 is the accepted D400 capacity from the shared prefix; Q401 is from that same branch's accepted D401 record. Do not use isolated probes to fill J.",
            "probe_isolation": "Pre/post 0.1C diagnostic probes run on separate forks and never rejoin the D401 continuation.",
            "measurements": ["Q400/Q401/J", "phase and terminal cutoffs", "negative/positive mean stoichiometry", "all lithium-pool deltas", "wall/model time", "lithium and pore closure"],
            "interpretation_limit": "The low-rate SOC trim itself changes physical state; report its charge throughput and side reactions. This is an equal-time, anode-stoichiometry-matched sham, not a pure no-current control or proof of unique mechanism.",
        },
        "resource_budget": {
            "partition": "CPUcompute",
            "nodes": 1,
            "tasks": 1,
            "cpus_per_task": 1,
            "gpu": 0,
            "memory_request": "omitted",
            "maximum_slurm_time": "24:00:00",
            "maximum_core_hours": 24,
            "budget_basis": "single-cell forward work only; existing RPT400 treatment is reused. The 44.75 h model-time rest is not wall-time benchmarked.",
            "submission_in_this_slice": False,
        },
    }
    return _relative_worktree_paths(
        {
            "created_at_utc": _utc_now(),
            "status": "completed_read_only_audit",
            "preregistration_path": str(prereg_path),
            "preregistration_sha256": prereg_sha,
            "fixed_denominator": FIXED_DENOMINATOR,
            "source_protocol_audit": source_protocol,
            "60492_capacity_coordinates_crosscheck": coordinates_summary,
            "preregistered_six_source_checkability_only": {
                "fixed_denominator": FIXED_DENOMINATOR,
                "values_read": False,
                "fit_or_selection_performed": False,
                "forward_simulation_performed": False,
                "cells": fixed_cell_audit,
            },
            "native_checkpoint_inventory": checkpoints,
            "rpt400_boundary_evidence": rpt400_meta,
            "next_slice_minimum_experiment_specification": next_slice,
            "scope": {
                "test48_read": False,
                "preregistered_six_capacity_values_read": False,
                "fit_performed": False,
                "candidate_selection_performed": False,
                "forward_simulation_performed": False,
                "slurm_job_submitted": False,
                "model_or_prior_changed": False,
            },
            **QUALITY_FLAGS,
        },
        repo_root,
    )


def _relative_worktree_paths(value: Any, repo_root: Path) -> Any:
    if isinstance(value, Mapping):
        return {key: _relative_worktree_paths(item, repo_root) for key, item in value.items()}
    if isinstance(value, list):
        return [_relative_worktree_paths(item, repo_root) for item in value]
    if isinstance(value, str):
        candidate = Path(value)
        if candidate.is_absolute():
            resolved_root = Path(repo_root).resolve()
            try:
                return candidate.resolve().relative_to(resolved_root).as_posix()
            except ValueError:
                pass

            parts = candidate.parts
            marker = (".t3", "worktrees", "BetaBattery")
            for index in range(len(parts) - len(marker) - 1):
                if parts[index : index + len(marker)] != marker:
                    continue
                relative_parts = parts[index + len(marker) + 1 :]
                if not relative_parts:
                    continue
                relative = Path(*relative_parts)
                try:
                    (resolved_root / relative).resolve(strict=True).relative_to(resolved_root)
                except (OSError, ValueError):
                    continue
                return relative.as_posix()
            return value
    return value


def refresh_round5_audit_payload(*, prior_audit: Mapping[str, Any], results_root: Path, repo_root: Path) -> dict[str, Any]:
    """Refresh only persisted R5 review metadata; do not rescan the six source rows."""
    audit = _relative_worktree_paths(dict(prior_audit), Path(repo_root))
    if audit.get("preregistration_sha256") != PREREGISTRATION_SHA256:
        raise ValueError("stored R5 audit does not point to the frozen preregistration")
    results_root = Path(results_root).expanduser().resolve()
    results_issue33 = results_root / "CCCV/issue33_digital_twin"
    rpt400_path = results_issue33 / "round4/physical_accuracy/rpt400.json"
    rpt400 = _read_json(rpt400_path)
    rpt_provenance = (rpt400.get("rpt") or {}).get("continuation_state_provenance")
    if not isinstance(rpt_provenance, Mapping):
        raise ValueError("RPT400 continuation_state_provenance is missing")
    rpt_summary = audit["rpt400_boundary_evidence"]["rpt400_full_protocol"]
    rpt_summary.update(
        expected_batches=rpt_provenance.get("expected_batch_count"),
        expected_steps=rpt_provenance.get("expected_step_count"),
        completed_batches=(rpt400.get("rpt") or {}).get("accepted_batch_count"),
        completed_steps=(rpt400.get("rpt") or {}).get("completed_step_count"),
        expected_counts_source="rpt400.json:rpt.continuation_state_provenance",
    )
    inventory_note = (
        "The inventory decision searched nominal-history pre-RPT checkpoints before the counterfactual R4 prefix was saved; "
        "round-five contrasts use the explicit counterfactual pre_rpt400_state after H301-350/D351-400 and D400."
    )
    audit["rpt400_boundary_evidence"]["recoverable_prestate_scope"]["inventory_decision_scope"] = inventory_note
    fixed_cells = audit["preregistered_six_source_checkability_only"]["cells"]
    switched = []
    for cell in fixed_cells:
        code = str(cell.get("retention_protocol_history_code", ""))
        start = int(cell["start_cycle"])
        previous_index = (start - 1) // 100
        action_index = start // 100
        previous = code[previous_index] if previous_index < len(code) else None
        action = code[action_index] if action_index < len(code) else None
        cell["preceding_action_from_history"] = previous
        cell["action_from_history_code"] = action
        cell["action_matches_preregistration"] = action == cell["action"]
        cell["capacity_values_read_for_this_fixed_cell"] = False
        if previous != action:
            switched.append(
                {
                    "cell_id": cell["cell_id"],
                    "start_cycle": start,
                    "preceding_action": previous,
                    "continuation_action": action,
                }
            )
    audit["j_boundary_action_validation"] = {
        "preceding_action_source": "Retention.csv action-history code for CYC=start_cycle",
        "continuation_action_source": "Retention.csv action-history code for CYC=start_cycle+1..end_cycle",
        "q_start_simulation_must_match": "preceding_action",
        "continued_simulation_cycles_must_match": "action",
        "boundary_switch_intervals": switched,
    }
    audit["created_at_utc"] = _utc_now()
    audit["source_rescan_performed"] = False
    return audit


def _baseline_chain_provenance(
    *,
    start_cycle: int,
    end_cycle: int,
    source_job_id: str,
    continuation_job_id: str,
    continuation_source_checkpoint: str,
    continuation_run_report_path: str | Path,
    cycle200_record: Mapping[str, Any],
    continuation_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    run_report_str = str(continuation_run_report_path)
    return {
        "chain_id": f"cell8:{source_job_id}:rpt{start_cycle}->{continuation_job_id}",
        "q_start": {
            "job_id": cycle200_record.get("job_id"),
            "source_run_job_id": source_job_id,
            "cycle_number": int(cycle200_record["cycle_number"]),
            "protocol_code": cycle200_record.get("protocol_code"),
            "source_type": "accepted_ageing_cycle_record",
            "status": cycle200_record.get("status"),
            "accepted_for_continuation": cycle200_record.get("accepted_for_continuation"),
        },
        "continuation_checkpoint": {
            "source_job_id": source_job_id,
            "cycle_number": start_cycle,
            "full_rpt_protocol_complete": True,
            "source": "track_b_full_rollout/rpt_200/endpoint_checkpoint.json",
            "path": continuation_source_checkpoint,
        },
        "continuation_job_id": continuation_job_id,
        "continuation_job_attribution": {
            "job_id": continuation_job_id,
            "source_job_id": source_job_id,
            "source_checkpoint": continuation_source_checkpoint,
            "run_report_path": run_report_str,
            "source": Path(run_report_str).name,
        },
        "cycle_records": [
            {
                "cycle_number": int(row["cycle_number"]),
                "job_id": row.get("job_id"),
                "protocol_code": row.get("protocol_code"),
                "status": row.get("status"),
                "accepted_for_continuation": row.get("accepted_for_continuation"),
            }
            for row in continuation_records
        ],
        "lineage_note": "accepted cycle 200 -> completed RPT200 checkpoint -> accepted M201-300 continuation",
    }


def _observed_source_provenance(
    *,
    cell_id: int,
    start_cycle: int,
    end_cycle: int,
    action: str,
    repo_root: Path,
    data_root: Path,
) -> dict[str, Any]:
    observations_root = repo_root / "data/LG_MJ1/observations"
    records = _record_index(observations_root / "records.csv")
    qv: dict[str, Any] = {}
    for label, cycle in (("qv_start", start_cycle), ("qv_end", end_cycle)):
        record = records.get((cell_id, cycle))
        if record is None:
            raise ValueError(f"observed Q-V source record is missing for cell {cell_id} RPT{cycle}")
        relative_report = Path("data/LG_MJ1/observations") / record["report"]
        report = _read_json(repo_root / relative_report)
        qv[label] = {
            "artifact_root": "repo",
            "path": relative_report.as_posix(),
            "sha256": _sha256(repo_root / relative_report),
            "source_member": report.get("source_member"),
            "source_member_sha256": report.get("source_sha256"),
            "capacity_protocol_id": "joule_mj1_0p1c_rpt_qv",
            "cell_id": cell_id,
            "rpt_cycle": cycle,
        }
    retention_relative = Path("LG_MJ1/raw/retention/Retention.csv")
    retention_path = data_root / retention_relative
    with retention_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        action_row = next(reader)
    try:
        cell_column = header.index(str(cell_id))
    except ValueError as exc:
        raise ValueError(f"Retention.csv lacks cell {cell_id}") from exc
    history_code = action_row[cell_column]
    prior_index = (start_cycle - 1) // 100
    interval_index = start_cycle // 100
    if prior_index >= len(history_code) or interval_index >= len(history_code):
        raise ValueError("Retention action history does not cover the scored interval")
    preceding_action = history_code[prior_index]
    if history_code[interval_index] != action:
        raise ValueError("scored interval action conflicts with the Retention action-history code")
    return {
        "cell_id": cell_id,
        "start_rpt_cycle": start_cycle,
        "end_rpt_cycle": end_cycle,
        "preceding_action": preceding_action,
        "action": action,
        "action_history_code": history_code,
        **qv,
        "retention_1c": {
            "artifact_root": "data",
            "path": retention_relative.as_posix(),
            "sha256": _sha256(retention_path),
            "cell_id": cell_id,
            "start_cycle": start_cycle,
            "end_cycle": end_cycle,
            "capacity_protocol_id": ONE_C_CAPACITY_PROTOCOL_ID,
        },
    }


def _validate_60492_checkpoint_lineage(
    *,
    checkpoint: Mapping[str, Any],
    checkpoint_path: Path,
    run_report: Mapping[str, Any],
    rollout_report: Mapping[str, Any],
) -> dict[str, Any]:
    provenance = checkpoint.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("60377 RPT200 checkpoint has no provenance object")
    expected = {
        "completed_cycle": 200,
        "full_rpt_protocol_complete": True,
        "next_m_cycle": 201,
        "expected_batch_count": 38,
        "completed_batch_count": 38,
        "expected_step_count": 144,
        "completed_step_count": 144,
    }
    if any(provenance.get(key) != value for key, value in expected.items()):
        raise ValueError("60377 RPT200 checkpoint protocol-completion provenance differs")
    if int(checkpoint.get("cell_id", -1)) != 8 or int(checkpoint.get("rpt_cycle", -1)) != 200:
        raise ValueError("60377 checkpoint identity is not cell 8 RPT200")
    if (
        int(run_report.get("cell_id", -1)) != 8
        or int(run_report.get("start_cycle", -1)) != 200
        or int(run_report.get("end_cycle", -1)) != 300
        or run_report.get("explicit_action") != "M"
        or str(run_report.get("source_job_id")) != str(rollout_report.get("job_id"))
    ):
        raise ValueError("60492 run report does not identify the linked cell8 M200-300 continuation")
    declared_path = Path(str(run_report.get("source_checkpoint", ""))).resolve()
    if declared_path != checkpoint_path.resolve():
        raise ValueError("60492 run report source checkpoint differs from the verified RPT200 checkpoint")
    return {
        "status": "verified",
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_source_job_id": str(rollout_report["job_id"]),
        "completed_cycle": 200,
        "full_rpt_protocol_complete": True,
        "next_m_cycle": 201,
        "expected_batch_count": provenance["expected_batch_count"],
        "completed_batch_count": provenance["completed_batch_count"],
        "expected_step_count": provenance["expected_step_count"],
        "completed_step_count": provenance["completed_step_count"],
        "continuation_job_id": str(run_report["slurm_job_id"]),
        "continuation_job_attribution_source": "60492 run_report.json",
        "run_report_source_checkpoint": run_report["source_checkpoint"],
    }


def check_60492_baseline(
    *,
    results_root: Path,
    repo_root: Path,
    data_root: Path,
) -> dict[str, Any]:
    """Independently recompute all frozen diagnostics from the saved 60492 chain."""
    results_root = Path(results_root).expanduser().resolve()
    repo_root = Path(repo_root).resolve()
    data_root = Path(data_root).expanduser().resolve()
    round5 = results_root / "CCCV/issue33_digital_twin/round5"
    if _sha256(round5 / "preregistration.md") != PREREGISTRATION_SHA256:
        raise ValueError("round-five preregistration SHA-256 differs from the frozen value")
    coordinates_path = round5 / COORDINATES_FILENAME
    coordinates = _read_json(coordinates_path)
    score_path = results_root / "CCCV/issue33_digital_twin/round3/physics/native_forward/scoring.json"
    run_path = results_root / "CCCV/issue33_digital_twin/round3/physics/native_forward/run_report.json"
    cycles_path = results_root / "CCCV/issue33_digital_twin/round3/physics/native_forward/cycle_records.jsonl"
    prior_path = results_root / "CCCV/issue33_digital_twin/track_b_full_rollout/rollout_report.json"
    checkpoint_path = results_root / "CCCV/issue33_digital_twin/track_b_full_rollout/rpt_200/endpoint_checkpoint.json"
    score = _read_json(score_path)
    run = _read_json(run_path)
    prior = _read_json(prior_path)
    rpt200_checkpoint = _read_json(checkpoint_path)
    checkpoint_lineage = _validate_60492_checkpoint_lineage(
        checkpoint=rpt200_checkpoint,
        checkpoint_path=checkpoint_path,
        run_report=run,
        rollout_report=prior,
    )
    cycle_records = [json.loads(line) for line in cycles_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    prior_cycle_200 = prior["intervals"][0]["cycle_records"][-1]
    if (int(prior_cycle_200.get("cycle_number", -1)), prior_cycle_200.get("protocol_code")) != (200, "M"):
        raise ValueError("60377 does not provide the accepted M cycle 200 source for J")
    observed_by_cycle = score["1c_observed_ah_by_cycle"]
    simulated_by_cycle = score["1c_simulated_ah_by_cycle"]
    observed_0p1c = score["rpt_capacity_ah"]["measured_0p1c"]
    simulated_0p1c = score["rpt_capacity_ah"]["simulated_0p1c"]
    entry = {
        "cell_id": 8,
        "start_cycle": 200,
        "end_cycle": 300,
        "action": "M",
        "status": "completed",
        "observed_0p1c_ah": {
            "start": observed_0p1c.get("200", observed_0p1c.get(200)),
            "end": observed_0p1c.get("300", observed_0p1c.get(300)),
        },
        "simulated_0p1c_ah": {
            "start": simulated_0p1c.get("200", simulated_0p1c.get(200)),
            "end": simulated_0p1c.get("300", simulated_0p1c.get(300)),
        },
        "observed_1c_ah_by_cycle": observed_by_cycle,
        "simulated_1c_ah_by_cycle": simulated_by_cycle,
        "observed_source_provenance": _observed_source_provenance(
            cell_id=8,
            start_cycle=200,
            end_cycle=300,
            action="M",
            repo_root=repo_root,
            data_root=data_root,
        ),
        "simulated_chain": _baseline_chain_provenance(
            start_cycle=200,
            end_cycle=300,
            source_job_id=str(prior["job_id"]),
            continuation_job_id=str(run["slurm_job_id"]),
            continuation_source_checkpoint=run["source_checkpoint"],
            continuation_run_report_path=run_path,
            cycle200_record=prior_cycle_200,
            continuation_records=cycle_records,
        ),
    }
    result = score_interval(entry, repo_root=repo_root, data_root=data_root)
    if result.get("status") != "scored":
        raise ValueError(f"60492 baseline did not score: {result.get('failure_reason')}")
    archived = _read_json(results_root / "CCCV/issue33_digital_twin/round4/physical_accuracy/archive_recomputation.json")
    archived_60492 = archived["cell8_same_start_m_60492"]
    expected = coordinates["rpt_0p1c_net_and_cc_countercomparison"]
    diag = coordinates["1c_diagnostic"]
    expected_values = {
        "start_0p1c_error_mAh": expected["200"]["sim_net_error_mAh"],
        "end_0p1c_error_mAh": expected["300"]["sim_net_error_mAh"],
        "one_c_rmse_mAh": float(archived_60492["paired_1c_shape_recomputed"]["curve_rmse_mah"]),
        "one_c_mae_mAh": float(archived_60492["paired_1c_shape_recomputed"]["curve_mae_mah"]),
        "j_simulated_mAh": diag["net_J_mAh"],
        "j_observed_mAh": diag["observed_J_mAh"],
        "raw_q1_q10_simulated_mAh": diag["net_E10_mAh"],
        "raw_q1_q10_observed_mAh": float(archived_60492["paired_1c_shape_recomputed"]["observed_shape"]["raw_drop_q1_q10_mah"]),
        "wave_frozen_e10_simulated_mAh": float(archived_60492["paired_1c_shape_recomputed"]["simulated_shape"]["wave_frozen_e10_mah"]),
        "wave_frozen_e10_observed_mAh": float(archived_60492["paired_1c_shape_recomputed"]["observed_shape"]["wave_frozen_e10_mah"]),
        "slope_10_50_signed_error_mAh_per_cycle": float(archived_60492["paired_1c_shape_recomputed"]["simulated_minus_observed_shape"]["slope_10_50_mah_per_cycle"]),
        "slope_50_100_signed_error_mAh_per_cycle": float(archived_60492["paired_1c_shape_recomputed"]["simulated_minus_observed_shape"]["slope_50_100_mah_per_cycle"]),
        "quadratic_second_derivative_signed_error_mAh_per_cycle2": float(archived_60492["paired_1c_shape_recomputed"]["simulated_minus_observed_shape"]["quadratic_second_derivative_mah_per_cycle2"]),
    }
    actual_metrics = result["metrics"]
    comparisons = {
        key: {
            "actual": actual_metrics[key],
            "expected": float(value),
            "matches_within_1e-8": math.isclose(actual_metrics[key], float(value), rel_tol=0.0, abs_tol=1e-8),
        }
        for key, value in expected_values.items()
    }
    if not all(item["matches_within_1e-8"] for item in comparisons.values()):
        raise ValueError("60492 recomputation differs from the frozen coordinate/archive values")
    cc_only = coordinates["rpt_0p1c_net_and_cc_countercomparison"]
    ccc = coordinates["1c_diagnostic"]
    result.update(
        {
            "scope": "cell 8 development diagnostic only; not one of the fixed six",
            "preregistration_sha256": PREREGISTRATION_SHA256,
            "coordinates_sha256": _sha256(coordinates_path),
            "source_files": {
                "score": str(score_path),
                "run_report": str(run_path),
                "cycle_records": str(cycles_path),
                "prior_rollout": str(prior_path),
                "rpt200_checkpoint": str(checkpoint_path),
            },
            "metric_crosschecks": comparisons,
            "cc_only_countercomparison": {
                "rpt200": cc_only["200"],
                "rpt300": cc_only["300"],
                "J": {
                    "observed_mAh": ccc["observed_J_mAh"],
                    "net_simulated_mAh": ccc["net_J_mAh"],
                    "cc_only_simulated_mAh": ccc["cc_only_J_mAh"],
                    "cc_only_still_wrong_sign": ccc["cc_only_J_mAh"] * ccc["observed_J_mAh"] < 0.0,
                    "cc_only_absolute_error_mAh": abs(ccc["cc_only_J_mAh"] - ccc["observed_J_mAh"]),
                    "net_absolute_error_mAh": abs(ccc["net_J_mAh"] - ccc["observed_J_mAh"]),
                },
                "raw_e10": {
                    "observed_mAh": ccc["observed_E10_mAh"],
                    "net_simulated_mAh": ccc["net_E10_mAh"],
                    "cc_only_simulated_mAh": ccc["cc_only_E10_mAh"],
                },
                "conclusion": "CC-only worsens both 0.1C endpoint errors; for J it moves the simulated value by only 0.699 mAh and remains negative versus an observed +21.338 mAh. It cannot explain the measured sign reversal.",
            },
            "numeric_metrics": actual_metrics,
            "threshold_gates": result["gates"],
            "chain_provenance": result["simulated_chain_provenance"],
            "observed_source_validation": result["observed_source_validation"],
            "rpt200_checkpoint_verification": checkpoint_lineage,
            "raw_simulated_cycle_record_job_ids": sorted(
                {row.get("job_id") for row in cycle_records}, key=lambda value: "" if value is None else str(value)
            ),
            "continuation_job_attribution": {
                "job_id": run.get("slurm_job_id"),
                "run_report_path": str(run_path),
                "source": "60492 run_report.json",
                "source_job_id": run.get("source_job_id"),
                "source_checkpoint": run.get("source_checkpoint"),
                "raw_cycle_record_job_id_values_preserved": True,
            },
            "fixed_six_denominator_note": "60492 is a separate diagnostic baseline; it does not replace or enter the preregistered six-cell denominator.",
            **QUALITY_FLAGS,
        }
    )
    return result


def render_round1_report(audit: Mapping[str, Any], score: Mapping[str, Any]) -> str:
    metrics = score["metrics"]
    gates = score["gates"]
    cell8 = audit["source_protocol_audit"]["measured_0p1c_qv"]["cell_8_endpoints"]
    source1c = audit["source_protocol_audit"]["measured_1c_retention"]["cell_8_observed_ah_by_actual_cycle"]
    checked = audit["preregistered_six_source_checkability_only"]["cells"]
    states = audit["native_checkpoint_inventory"]
    pre_rpt_soc = states["rpt400_pre_after_d400"].get("soc_proxies") or {}
    post_rpt_soc = states["rpt400_post_full_rpt"].get("soc_proxies") or {}
    pre_rpt_boundary = (states["rpt400_pre_after_d400"].get("terminal_inventory") or {}).get(
        "external_boundary", {}
    )
    post_rpt_boundary = (states["rpt400_post_full_rpt"].get("terminal_inventory") or {}).get(
        "external_boundary", {}
    )

    def _fmt(value: Any, precision: int = 6) -> str:
        return "unavailable" if value is None else f"{float(value):.{precision}f}"

    def _fmt_sci(value: Any) -> str:
        return "unavailable" if value is None else f"{float(value):.3e}"

    rpt = audit["rpt400_boundary_evidence"]["rpt400_full_protocol"]
    no_rpt = audit["rpt400_boundary_evidence"]["no_rpt_control"]
    lines = [
        "# Issue #33 R5 首轮源与状态诊断",
        "",
        f"预登记 SHA-256：`{audit['preregistration_sha256']}`。本报告只复核已登记的 cell 8 开发诊断和六芯源表动作/圈号可核查性；未拟合、选模或前向求解。",
        "",
        "## 源容量口径",
        "",
        "官方 0.1C 文件是 Q–V 轨迹，清单说明不含实测电流、时间或 Step；终点电压接近 2.5 V，但单凭轨迹不能分解 CC/CV Ah 或实测截止事件。Joule Methods 给出的老化放电是 1C CC-CV 至 2.5 V、CV 截止 0.1C；Retention 表每个 `CYC` 只存一个容量值，不能从表内独立重建分段积分。",
        "Retention.csv 的五位动作码按每 100 圈登记。M/D/H 分别是 0.5C→3.8 V、2C→3.9 V、2C→4.0 V 的首段充电并 CV 至 0.1C；随后各动作共用 0.5C→4.2 V/CV 0.05C 充电和 1C→2.5 V/CV 0.1C 放电。该 CC-CV 解释来自 Joule 方法/项目协议；原始容量表没有各步容量分项。",
        "",
        "| cell 8 检查点 | Q–V 来源成员 | Q–V 终点 (Ah) | 终点电压 (V) | 1C retention CYC | 1C 容量 (Ah) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    def _by_cycle(mapping: Mapping[Any, Any], cycle: int) -> Any:
        if cycle in mapping:
            return mapping[cycle]
        return mapping[str(cycle)]

    for cycle in (200, 300, 400):
        qv = _by_cycle(cell8, cycle)
        lines.append(
            f"| RPT{cycle} | `{qv['source_member']}` | {qv['endpoint_capacity_ah']:.6f} | {qv['endpoint_voltage_v']:.6f} | {cycle} | {_by_cycle(source1c, cycle):.6f} |"
        )
    q200 = float(_by_cycle(source1c, 200))
    q201 = float(_by_cycle(source1c, 201))
    lines.extend(
        [
            f"| M201 首圈 | retention 原始行 | — | — | 201 | {q201:.6f} |",
            "",
            f"cell 8 的源 1C 容量在 CYC 200→201 上升 `{1000*(q201-q200):.3f} mAh`。Q–V 终点与 `Retention_RPT.csv` 对照相符，但该 RPT 表用 1–6 的行标签而未写名义圈号；cell 8 的具体映射由 Q–V 终点数值交叉确认。",
            "",
            "## 60492 预登记门槛复核",
            "",
            "| 指标 | 复算值 | 门槛 | 结果 |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    pretty_names = {
        "start_0p1c_abs_error_mAh": "0.1C 起点绝对误差 (mAh)",
        "end_0p1c_abs_error_mAh": "0.1C 终点绝对误差 (mAh)",
        "one_c_rmse_mAh": "1C RMSE (mAh)",
        "one_c_mae_mAh": "1C MAE (mAh)",
        "j_abs_error_mAh": "J 绝对误差 (mAh)",
        "raw_q1_q10_abs_error_mAh": "raw Q1−Q10 绝对误差 (mAh)",
        "wave_frozen_e10_abs_error_mAh": "Wave 冻结 E10 绝对误差 (mAh)",
        "slope_10_50_abs_error_mAh_per_cycle": "10–50 斜率绝对误差 (mAh/cycle)",
        "slope_50_100_abs_error_mAh_per_cycle": "50–100 斜率绝对误差 (mAh/cycle)",
        "quadratic_second_derivative_abs_error_mAh_per_cycle2": "二阶导绝对误差 (mAh/cycle²)",
    }
    for name, title in pretty_names.items():
        gate = gates[name]
        lines.append(
            f"| {title} | {gate['value']:.6f} | `{gate['comparison']} {gate['limit']}` | {'PASS' if gate['passed'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            f"0.1C 有符号误差：起点 `{metrics['start_0p1c_error_mAh']:.3f} mAh`，终点 `{metrics['end_0p1c_error_mAh']:.3f} mAh`；容量变化误差 `{metrics['0p1c_increment_error_mAh']:.3f} mAh`。",
            f"1C 边界：`J_sim={metrics['j_simulated_mAh']:+.3f} mAh`，`J_obs={metrics['j_observed_mAh']:+.3f} mAh`；早段 `raw={metrics['raw_q1_q10_simulated_mAh']:.3f}/{metrics['raw_q1_q10_observed_mAh']:.3f} mAh`，`Wave={metrics['wave_frozen_e10_simulated_mAh']:.3f}/{metrics['wave_frozen_e10_observed_mAh']:.3f} mAh`。J 的 Q200 来自 60377 已接受 M200，Q201–Q300 来自从完整 RPT200 检查点续接的 60492 M 链；前后链证据已核实。",
            "",
            "CC-only 反事实复核：RPT200/300 的 0.1C 端点误差从净 Ah 的 −17.049/−12.275 mAh 变为 −19.444/−14.506 mAh，两个端点都更差；J 只从 −4.132 移到 −3.433 mAh，仍与 +21.338 mAh 实测变号，不能解释起点偏差和边界跃迁。",
            "",
            "## 六芯只读源可核查性",
            "",
            "固定分母为 6。这里只检查 action-history code、Retention 的圈号行、观测记录/报告文件存在性；没有读取六芯容量数值，也没有做拟合、选模或模拟。",
            "",
            "| cell / 区间 | history code | 前圈→续段动作 | 1C 圈号行 | 起终点 Q–V 记录 |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for cell in checked:
        reports = cell["qv_checkpoint_source_records"]
        reports_ok = all(r["observation_record_exists"] and r["observation_report_exists"] for r in reports)
        lines.append(
            f"| {cell['cell_id']} / {cell['start_cycle']}–{cell['end_cycle']} | `{cell['retention_protocol_history_code']}` | {cell.get('preceding_action_from_history')}→{cell['action_from_history_code']} | {'present' if cell['retention_1c_cycle_rows_present'] else 'missing'} | {'both present' if reports_ok else 'missing'} |"
        )
    lines.extend(
        [
            "",
            "J 的前圈 protocol 按 `CYC=start_cycle` 的实测动作历史单独验证，后段 protocol 按 `CYC=start_cycle+1..end_cycle` 验证；边界换档不会被误拒为同动作链断裂。",
            "",
            "## 检查点状态与下一切片",
            "",
            f"RPT400 完整路径为 `{rpt['completed_batches']}/{rpt['expected_batches']} batches`、`{rpt['completed_steps']}/{rpt['expected_steps']} steps`，模型时间 `{rpt['model_time_delta_s']:.3f} s`。该前态来自反事实 H301–350/D351–400，最后一步 D400；不是 cell 8 实测名义历史续接。RPT 前 D400 终态为 2.5 V、0.1C CV 截止；RPT 末态为 2.5 V、0.2C CV 截止。检查点没有单一校准的全电芯 SOC 字段：负极平均颗粒化学计量由 `{_fmt(pre_rpt_soc.get('negative'))}` 变为 `{_fmt(post_rpt_soc.get('negative'))}`，正极由 `{_fmt(pre_rpt_soc.get('positive'))}` 变为 `{_fmt(post_rpt_soc.get('positive'))}`。边界液锂为 `{_fmt(pre_rpt_boundary.get('jelly_roll_lithium_mol'), 9)}`→`{_fmt(post_rpt_boundary.get('jelly_roll_lithium_mol'), 9)} mol`，外部储液池为 `{_fmt_sci(pre_rpt_boundary.get('reservoir_lithium_mol'))}`→`{_fmt_sci(post_rpt_boundary.get('reservoir_lithium_mol'))} mol`。",
            f"旧 no-RPT 控制 `{no_rpt['job_id']}` 的等待时间 `{no_rpt['wait_s']}` s，未配平历时和精确 SOC；旧 J 为 RPT/no-RPT `{no_rpt['rpt_arm_j_mAh']:.3f}/{no_rpt['no_rpt_arm_j_mAh']:.3f} mAh`。下一切片规格已定义一个等时间、负极平均化学计量匹配的 sham 控制，并单独报告低倍率 trim 的影响。",
            "",
            "完整输入路径、检查点锂池账本、阈值逐项复核和下一切片双对照规格见相邻 JSON。所有产物维持 `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。",
            "",
        ]
    )
    return "\n".join(lines)


def publish_audit_bundle(
    *,
    audit: Mapping[str, Any],
    baseline: Mapping[str, Any],
    output_dir: Path,
) -> list[Path]:
    """Publish exactly the three R5 diagnostic files atomically without overwrite."""
    output_dir = Path(output_dir).expanduser().resolve()
    filenames = (
        "round5_source_and_state_audit.json",
        "round5_60492_scorer_check.json",
        "round5_round1_diagnostic_report.md",
    )
    protected = {"preregistration.md", COORDINATES_FILENAME}
    targets = [output_dir / name for name in filenames]
    if any(path.name in protected for path in targets):
        raise ValueError("refusing to overwrite a frozen preregistration input")
    existing = [str(path) for path in targets if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing scientific outputs: {existing}")
    payloads: dict[str, str] = {
        "round5_source_and_state_audit.json": json.dumps(
            audit, ensure_ascii=False, indent=2, allow_nan=False
        ) + "\n",
        "round5_60492_scorer_check.json": json.dumps(
            baseline, ensure_ascii=False, indent=2, allow_nan=False
        ) + "\n",
        "round5_round1_diagnostic_report.md": render_round1_report(audit, baseline),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    published = []
    for target, content in zip(targets, payloads.values(), strict=True):
        fd, pending_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".pending", dir=output_dir)
        pending = Path(pending_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(pending, target)
            pending.unlink()
            published.append(target)
        except Exception:
            try:
                pending.unlink()
            except FileNotFoundError:
                pass
            raise
    directory_fd = os.open(output_dir, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return published
