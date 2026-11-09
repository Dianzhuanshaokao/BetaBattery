"""Catalog adjacent Joule RPT intervals and collect simulated 7D candidates.

The source catalog contains observed start/end Q-V curves and the start RPT's
11D posterior mean in sampling coordinates.  Candidate endpoint features must
come from a simulated endpoint; measured endpoint curves are kept only as
catalog metadata for later validation and are never copied into ``x``.
"""

from __future__ import annotations

import copy
import csv
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from degradation.joule_mj1_protocol import FIRST_CHARGE, cycle_step_list


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RPT_CYCLES = (100, 200, 300, 400, 500)
INTERVAL_STARTS = (100, 200, 300, 400)
NOMINAL_CAPACITY_AH = 3.5
QV_POINTS = 100
QV_CHANNELS = ("q_ah_over_3p5", "v_minus_2p5_over_1p7")

ELEVEN_D_COORDINATE_NAMES = (
    "log10_D_s_n", "log10_D_s_p", "log10_k_n", "log10_k_p", "D_e",
    "sigma_e", "log10_R_f", "eps_s_n", "eps_s_p", "theta_n_init",
    "theta_p_init",
)
ELEVEN_D_LOG10 = (True, True, True, True, False, False, True, False, False, False, False)
ELEVEN_D_CONFIG_NAMES = (
    "D_s_n [m2/s]", "D_s_p [m2/s]", "k_n [(A/m2)(mol/m3)^(-1.5)]",
    "k_p [(A/m2)(mol/m3)^(-1.5)]", "D_e", "sigma_e", "R_f [ohm*m^2]",
    "eps_s_n", "eps_s_p", "theta_n_init", "theta_p_init",
)

PROTOCOL_PARAMETER_NAMES = (
    "charge_stage_1_c_rate", "charge_stage_1_cutoff_voltage_v",
    "charge_stage_1_cv_cutoff_c_rate", "charge_stage_2_c_rate",
    "charge_stage_2_cutoff_voltage_v", "charge_stage_2_cv_cutoff_c_rate",
    "discharge_stage_1_c_rate", "discharge_stage_1_cutoff_voltage_v",
    "discharge_stage_1_cv_cutoff_c_rate",
)
CC_CV_BOUNDARY_TOLERANCE_AH = 1e-12


def build_feature_names() -> tuple[str, ...]:
    """Return the stable interleaved, row-major feature column order."""
    names: list[str] = []
    for side in ("start", "simulated_end"):
        for point in range(QV_POINTS):
            names.extend((f"{side}_qv_{point:03d}_q_ah_over_3p5",
                          f"{side}_qv_{point:03d}_v_minus_2p5_over_1p7"))
    names.extend(("start_capacity_ah", "simulated_end_capacity_ah"))
    names.extend(f"start_11d_{name}" for name in ELEVEN_D_COORDINATE_NAMES)
    names.extend(f"simulated_end_11d_{name}" for name in ELEVEN_D_COORDINATE_NAMES)
    names.extend(f"protocol_{name}" for name in PROTOCOL_PARAMETER_NAMES)
    return tuple(names)


FEATURE_NAMES = build_feature_names()
FEATURE_DIMENSION = len(FEATURE_NAMES)


def concatenate_cc_cv_discharge_steps(
    step_results: Sequence[Mapping[str, Any]],
    *,
    boundary_tolerance_ah: float = CC_CV_BOUNDARY_TOLERANCE_AH,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Join accepted CC/CV discharge segments across their shared event state.

    Each segment must be strictly increasing in its own native discharge
    capacity. Adjacent segments share the same event point; a tiny negative Q
    jump from floating-point roundoff is reconciled only at that boundary by
    keeping the preceding endpoint once. A larger jump is reported as an
    error instead of sorting, truncating, or offsetting the source segments.
    """
    if not step_results:
        raise ValueError("CC-CV discharge requires at least one accepted step")
    tolerance = float(boundary_tolerance_ah)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("boundary_tolerance_ah must be finite and non-negative")
    q_parts: list[np.ndarray] = []
    v_parts: list[np.ndarray] = []
    boundary_deltas: list[float] = []
    previous_q = None
    for index, step in enumerate(step_results):
        try:
            q = np.asarray(step["discharge_capacity_ah"], dtype=np.float64)
            v = np.asarray(step["terminal_voltage_v"], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"CC-CV step {index} is missing Q-V arrays") from exc
        if (q.ndim != 1 or q.size < 2 or v.shape != q.shape
                or not np.isfinite(q).all() or not np.isfinite(v).all()):
            raise ValueError(f"CC-CV step {index} must contain finite paired one-dimensional Q-V arrays")
        if np.any(np.diff(q) <= 0):
            raise ValueError(f"discharge capacity is not strictly increasing within CC-CV step {index}")
        if previous_q is not None:
            delta = float(q[0] - previous_q)
            boundary_deltas.append(delta)
            if abs(delta) > tolerance:
                raise ValueError(
                    f"CC-CV boundary Q discontinuity {delta:.17g} Ah exceeds {tolerance:.17g} Ah"
                )
            # This is only the same event sample repeated across adjacent
            # solver segments (the observed runs differ by at most one ULP).
            q = q[1:]
            v = v[1:]
        if q.size:
            q_parts.append(q)
            v_parts.append(v)
            previous_q = float(q[-1])
    if not q_parts:
        raise ValueError("CC-CV discharge has no Q-V points after boundary reconciliation")
    capacity = np.concatenate(q_parts)
    voltage = np.concatenate(v_parts)
    if np.any(np.diff(capacity) <= 0):
        raise ValueError("concatenated CC-CV discharge capacity is not strictly increasing")
    metadata = {
        "shared_boundary_count": len(boundary_deltas),
        "boundary_q_delta_ah": boundary_deltas,
        "max_abs_roundoff_ah": max((abs(value) for value in boundary_deltas), default=0.0),
        "tolerance_ah": tolerance,
        "reconciled_samples": len(boundary_deltas),
    }
    return capacity, voltage, metadata


def interval_protocol(protocol_history: str, start_rpt_cycle: int) -> dict[str, Any]:
    """Describe the 100-cycle M/D/H block with numeric CC-CV parameters.

    The ordered arrays preserve the stage structure for a later multi-stage
    protocol.  The current feature contract uses two charge stages and one
    discharge stage (nine scalar values).
    """
    if (not isinstance(protocol_history, str) or len(protocol_history) != 5
            or any(code not in FIRST_CHARGE for code in protocol_history)):
        raise ValueError("protocol_history must be a five-letter M/D/H history")
    if start_rpt_cycle not in INTERVAL_STARTS:
        raise ValueError("start_rpt_cycle must be one of 100, 200, 300 or 400")
    protocol_code = protocol_history[start_rpt_cycle // 100]
    steps = cycle_step_list(protocol_code)
    charge_stages = [
        {
            "c_rate": float(steps[0]["c_rate"]),
            "cutoff_voltage_v": float(steps[0]["until_voltage_v"]),
            "cv_cutoff_c_rate": float(steps[1]["until_current_c_rate"]),
        },
        {
            "c_rate": float(steps[2]["c_rate"]),
            "cutoff_voltage_v": float(steps[2]["until_voltage_v"]),
            "cv_cutoff_c_rate": float(steps[3]["until_current_c_rate"]),
        },
    ]
    discharge_stages = [{
        "c_rate": float(steps[4]["c_rate"]),
        "cutoff_voltage_v": float(steps[4]["until_voltage_v"]),
        "cv_cutoff_c_rate": float(steps[5]["until_current_c_rate"]),
    }]
    return {
        "protocol_code": protocol_code,
        "protocol_history": protocol_history,
        "first_cycle": start_rpt_cycle + 1,
        "last_cycle": start_rpt_cycle + 100,
        "temperature_k": 298.15,
        "nominal_capacity_ah": NOMINAL_CAPACITY_AH,
        "cc_charge_stages": charge_stages,
        "cc_discharge_stages": discharge_stages,
        "numeric_parameters": [
            value
            for stage in (charge_stages[0], charge_stages[1], discharge_stages[0])
            for value in (stage["c_rate"], stage["cutoff_voltage_v"], stage["cv_cutoff_c_rate"])
        ],
        "provenance": "published nominal protocol parameters; not a measured current-time waveform",
    }


def _as_qv(value: Any, name: str) -> np.ndarray:
    qv = np.asarray(value, dtype=np.float64)
    if qv.shape != (QV_POINTS, len(QV_CHANNELS)) or not np.isfinite(qv).all():
        raise ValueError(f"{name} must be a finite (100, 2) encoded Q-V array")
    return qv


def _as_eleven_d(value: Any, name: str) -> np.ndarray:
    coordinates = np.asarray(value, dtype=np.float64)
    if coordinates.shape != (11,) or not np.isfinite(coordinates).all():
        raise ValueError(f"{name} must be a finite length-11 sampling-coordinate vector")
    return coordinates


def encode_interval_features(
    start_qv: np.ndarray,
    simulated_end_qv: np.ndarray,
    start_capacity_ah: float,
    simulated_end_capacity_ah: float,
    start_11d_coordinates: Sequence[float],
    simulated_end_11d_coordinates: Sequence[float],
    protocol: Mapping[str, Any],
) -> np.ndarray:
    """Encode one candidate interval as the fixed 433-dimensional input.

    Both Q-V arrays use the registered (100,2) channel encoding and are
    flattened in NumPy row-major order: ``[Q0,V0,Q1,V1,...]``.  The end-side
    arguments are deliberately named ``simulated_*`` so measured endpoints do
    not become synthetic training conditions by accident.
    """
    start_encoded = _as_qv(start_qv, "start_qv")
    end_encoded = _as_qv(simulated_end_qv, "simulated_end_qv")
    start_11d = _as_eleven_d(start_11d_coordinates, "start_11d_coordinates")
    end_11d = _as_eleven_d(simulated_end_11d_coordinates, "simulated_end_11d_coordinates")
    capacities = np.asarray([start_capacity_ah, simulated_end_capacity_ah], dtype=np.float64)
    if not np.isfinite(capacities).all() or np.any(capacities <= 0):
        raise ValueError("start and simulated-end capacities must be finite and positive")
    protocol_values = np.asarray(protocol.get("numeric_parameters"), dtype=np.float64)
    if protocol_values.shape != (len(PROTOCOL_PARAMETER_NAMES),) or not np.isfinite(protocol_values).all():
        raise ValueError("protocol must provide the nine registered numeric_parameters")
    values = np.concatenate((
        start_encoded.reshape(-1, order="C"),
        end_encoded.reshape(-1, order="C"),
        capacities,
        start_11d,
        end_11d,
        protocol_values,
    ))
    if values.shape != (FEATURE_DIMENSION,) or not np.isfinite(values).all():
        raise ValueError("encoded interval feature vector has an invalid shape or non-finite values")
    return values.astype(np.float32)


def _read_csv_records(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def ordered_encoded_records(records: Sequence[Mapping[str, str]]) -> list[Mapping[str, str]]:
    """Return encoded records in the compact order used by the 11D producer.

    ``sbi_0p1c_closed_loop`` sorts the registry by ``(cell_id, RPT cycle)``
    before skipping unencoded rows and assigning ``posterior_summary.index``.
    Exporting this helper keeps every interval consumer from re-deriving a
    different row order.
    """
    encoded = [row for row in records if row["status"] == "encoded_not_inferred"]
    return sorted(
        encoded,
        key=lambda row: (int(row["cell_id"]), int(row["nominal_checkpoint_cycles"])),
    )


def _sampling_summary(
    records: Sequence[Mapping[str, str]], summary_path: Path,
) -> dict[tuple[int, int], np.ndarray]:
    encoded_records = ordered_encoded_records(records)
    with np.load(summary_path, allow_pickle=False) as summary:
        indices = np.asarray(summary["index"], dtype=np.int64)
        means = np.asarray(summary["posterior_mean"], dtype=np.float64)
    if means.shape != (len(indices), 11):
        raise ValueError("11D posterior_mean must have shape (N, 11)")
    if indices.shape != (len(encoded_records),):
        raise ValueError("11D posterior index does not align with encoded observation records")
    coordinates: dict[tuple[int, int], np.ndarray] = {}
    for position, record in enumerate(encoded_records):
        rows = np.flatnonzero(indices == position)
        if rows.size != 1:
            continue
        key = (int(record["cell_id"]), int(record["nominal_checkpoint_cycles"]))
        coordinates[key] = means[int(rows[0])].copy()
    return coordinates


def _history_from_record(record: Mapping[str, str] | None) -> str | None:
    if record is None:
        return None
    source_member = Path(record["source_member"]).parts
    if len(source_member) != 2:
        return None
    history = source_member[0]
    if len(history) != 5 or any(code not in FIRST_CHARGE for code in history):
        return None
    return history


def _load_observation_record(
    record: Mapping[str, str] | None, observation_root: Path,
) -> tuple[np.ndarray | None, float | None, dict[str, Any], list[str]]:
    if record is None:
        return None, None, {}, ["record_missing"]
    quality_notes = json.loads(record.get("quality_notes") or "[]")
    info = {
        "source_member": record.get("source_member"),
        "report": record.get("report"),
        "status": record.get("status"),
        "quality_notes": quality_notes,
    }
    if record.get("status") != "encoded_not_inferred":
        reason = record.get("status") or "record_not_encoded"
        if quality_notes:
            reason += ":" + ",".join(str(note) for note in quality_notes)
        return None, None, info, [reason]
    report_path = observation_root / str(record["report"])
    if not report_path.is_file():
        return None, None, info, ["report_missing"]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    observation_path = report_path.parent / "observation_qv.npy"
    if not observation_path.is_file():
        return None, None, {**info, "report_metadata": report}, ["observation_qv_missing"]
    observation = np.asarray(np.load(observation_path, allow_pickle=False))
    if observation.shape != (QV_POINTS, len(QV_CHANNELS)) or not np.isfinite(observation).all():
        return None, None, {**info, "report_metadata": report}, ["observation_qv_invalid"]
    if report.get("status") != "encoded_not_inferred":
        return None, None, {**info, "report_metadata": report}, [f"report_status:{report.get('status')}"]
    if (int(report.get("cell_id", -1)) != int(record["cell_id"])
            or int(report.get("nominal_checkpoint_cycles", -1)) != int(record["nominal_checkpoint_cycles"])):
        return None, None, {**info, "report_metadata": report}, ["report_identity_mismatch"]
    try:
        capacity = float(report["endpoint_capacity_ah"])
    except (KeyError, TypeError, ValueError):
        return None, None, {**info, "report_metadata": report}, ["endpoint_capacity_missing"]
    if not np.isfinite(capacity) or capacity <= 0:
        return None, None, {**info, "report_metadata": report}, ["endpoint_capacity_invalid"]
    info["report_metadata"] = {
        key: report.get(key)
        for key in ("endpoint_capacity_ah", "endpoint_voltage_v", "observation_shape", "status")
    }
    return observation, capacity, info, []


def _fixed_split(split_config_path: Path) -> dict[int, str]:
    config = json.loads(split_config_path.read_text(encoding="utf-8"))
    groups: dict[int, str] = {}
    for split in ("development", "validation", "test"):
        for cell_id in config["cell_ids"][split]:
            groups[int(cell_id)] = split
    return groups


def build_interval_index(
    data_root: str | Path,
    results_root: str | Path,
    *,
    split_config_path: str | Path | None = None,
    records_path: str | Path | None = None,
    posterior_summary_path: str | Path | None = None,
    cells: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Build the complete 81-cell × 4-interval source catalog.

    Missing curves, non-encodable source curves and missing 11D starts remain
    as interval rows with explicit reasons.  No replacement curve is inferred.
    """
    data_root = Path(data_root).expanduser().resolve()
    results_root = Path(results_root).expanduser().resolve()
    observation_root = data_root / "LG_MJ1" / "observations"
    records_file = Path(records_path) if records_path else observation_root / "records.csv"
    summary_file = Path(posterior_summary_path) if posterior_summary_path else (
        results_root / "11D" / "closed_loop" / "posterior_summary.npz"
    )
    split_file = Path(split_config_path) if split_config_path else (
        PROJECT_ROOT / "configs" / "internal" / "sbi_0p1c_real_split.json"
    )
    records = _read_csv_records(records_file)
    records_by_key: dict[tuple[int, int], Mapping[str, str]] = {}
    for record in records:
        key = (int(record["cell_id"]), int(record["nominal_checkpoint_cycles"]))
        if key in records_by_key:
            raise ValueError(f"duplicate observation record for cell/RPT {key}")
        records_by_key[key] = record
    summary_coordinates = _sampling_summary(records, summary_file)
    split_by_cell = _fixed_split(split_file)
    cell_ids = sorted(set(int(cell) for cell in (cells if cells is not None else split_by_cell)))
    histories = {
        cell_id: _history_from_record(records_by_key.get((cell_id, 500)))
        for cell_id in cell_ids
    }
    intervals: list[dict[str, Any]] = []
    expected_keys: list[list[int]] = []
    for cell_id in cell_ids:
        if cell_id not in split_by_cell:
            raise ValueError(f"cell {cell_id} is missing from the registered whole-cell split")
        history = histories[cell_id]
        for start_cycle in INTERVAL_STARTS:
            end_cycle = start_cycle + 100
            key = [cell_id, start_cycle, end_cycle]
            expected_keys.append(key)
            start_record = records_by_key.get((cell_id, start_cycle))
            end_record = records_by_key.get((cell_id, end_cycle))
            start_qv, start_capacity, start_info, start_reasons = _load_observation_record(
                start_record, observation_root,
            )
            end_qv, end_capacity, end_info, end_reasons = _load_observation_record(
                end_record, observation_root,
            )
            reasons = [f"start:{reason}" for reason in start_reasons]
            reasons.extend(f"end:{reason}" for reason in end_reasons)
            start_11d = summary_coordinates.get((cell_id, start_cycle))
            if start_11d is None:
                reasons.append("start:11d_posterior_mean_missing")
            if history is None:
                reasons.append("protocol:five_stage_history_missing")
            protocol = interval_protocol(history, start_cycle) if history else None
            status = "ready" if not reasons else "excluded"
            intervals.append({
                "cell_id": cell_id,
                "start_rpt_cycle": start_cycle,
                "end_rpt_cycle": end_cycle,
                "split": split_by_cell[cell_id],
                "status": status,
                "failure_reason": "; ".join(reasons) if reasons else None,
                "forward_dir": None,
                "candidates": [],
                "protocol": protocol,
                "initial_11d": {
                    "sampling_coordinates": start_11d.tolist() if start_11d is not None else None,
                    "coordinate_names": list(ELEVEN_D_COORDINATE_NAMES),
                    "log10": list(ELEVEN_D_LOG10),
                    "source": "posterior_summary_mean_at_start_rpt" if start_11d is not None else None,
                    "semantics": "effective RPT state; not parameter truth",
                },
                "start_observation": {
                    **start_info,
                    "observation_path": (
                        str(Path(start_info["report"]).parent / "observation_qv.npy")
                        if start_info.get("report") else None
                    ),
                    "capacity_ah": start_capacity,
                },
                "observed_end_observation": {
                    **end_info,
                    "observation_path": (
                        str(Path(end_info["report"]).parent / "observation_qv.npy")
                        if end_info.get("report") else None
                    ),
                    "capacity_ah": end_capacity,
                    "use_for_training_features": False,
                },
                "protocol_history": history,
                "protocol_code": protocol["protocol_code"] if protocol else None,
            })
    return {
        "schema_version": 1,
        "dataset_role": "Joule-adapted synthetic candidate pairs; no parameter truth",
        "expected_keys": expected_keys,
        "intervals": intervals,
        "split_source": "configs/internal/sbi_0p1c_real_split.json",
        "split_labels": ["development", "validation", "test"],
        "feature_dimension": FEATURE_DIMENSION,
        "feature_names": list(FEATURE_NAMES),
        "qv_encoding": {
            "shape": [QV_POINTS, 2],
            "channels": list(QV_CHANNELS),
            "flatten_order": "row-major interleaved [Q0,V0,Q1,V1,...]",
            "source_scale": ["Q_Ah/3.5", "(V_V-2.5)/1.7"],
        },
        "eleven_d_coordinates": {
            "names": list(ELEVEN_D_COORDINATE_NAMES),
            "source_parameter_names": list(ELEVEN_D_CONFIG_NAMES),
            "log10": list(ELEVEN_D_LOG10),
            "source": "results/11D/closed_loop/posterior_summary.npz posterior_mean sampling coordinates",
        },
        "protocol_parameter_names": list(PROTOCOL_PARAMETER_NAMES),
        "theta_log10_names": [
            "sei_lithium_diffusivity", "inner_outer_sei_partial_molar_volume",
            "dead_lithium_decay_constant", "plating_rate_constant",
            "positive_lam_rate", "negative_lam_rate", "negative_cracking_rate_factor",
        ],
        "candidate_collection": {
            "training_row_rule": "include every completed candidate with finite 7D target and all 433 features",
            "residual_filtering": False,
            "simulated_endpoint_11d_required": True,
        },
    }


def _candidate_key(candidate: Mapping[str, Any]) -> tuple[int, int, int]:
    return (int(candidate["cell_id"]), int(candidate["start_rpt_cycle"]),
            int(candidate["end_rpt_cycle"]))


def collect_interval_candidates(
    interval_index: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    *,
    observation_root: str | Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Collect all complete, feature-complete candidates without residual filters.

    Each candidate mapping includes its explicit ``theta_log10`` and simulated
    endpoint arrays/coordinates. Failed and incomplete candidates are retained
    in ``intervals[*].candidates`` but do not create a training row.
    """
    updated = copy.deepcopy(dict(interval_index))
    observation_root = Path(observation_root).expanduser().resolve()
    interval_by_key = {
        (int(item["cell_id"]), int(item["start_rpt_cycle"]), int(item["end_rpt_cycle"])): item
        for item in updated["intervals"]
    }
    rows: list[np.ndarray] = []
    theta_rows: list[np.ndarray] = []
    cell_rows: list[int] = []
    start_rows: list[int] = []
    end_rows: list[int] = []
    split_rows: list[str] = []
    candidate_id_rows: list[int] = []
    dataset_rows: list[dict[str, Any]] = []
    allowed_endpoint_sources = {"sbi_from_simulated_qv", "caller_supplied_simulation"}
    for candidate in candidates:
        key = _candidate_key(candidate)
        if key not in interval_by_key:
            raise ValueError(f"candidate references an unknown interval {key}")
        interval = interval_by_key[key]
        candidate_id = int(candidate["candidate_id"])
        existing = [int(item["candidate_id"]) for item in interval["candidates"]]
        if candidate_id in existing:
            raise ValueError(f"duplicate candidate_id {candidate_id} for interval {key}")
        metadata = {
            "candidate_id": candidate_id,
            "status": str(candidate.get("status", "feature_missing")),
            "output_dir": candidate.get("output_dir"),
            "failure_reason": candidate.get("failure_reason"),
            "theta_log10": candidate.get("theta_log10"),
            "initial_11d_source": candidate.get("initial_11d_source"),
            "endpoint_11d_source": candidate.get("simulated_end_11d_source"),
            "feature_status": candidate.get("feature_status"),
            "feature_failure": candidate.get("feature_failure"),
            "candidate_role": candidate.get("candidate_role"),
            "candidate_source": candidate.get("candidate_source"),
            "proposal": candidate.get("proposal"),
            "seed": candidate.get("seed"),
            "feature_status": "not_included",
        }
        interval["candidates"].append(metadata)
        if interval["status"] != "ready":
            metadata["feature_status"] = "not_included_interval_excluded"
            metadata["failure_reason"] = metadata["failure_reason"] or interval["failure_reason"]
            continue
        if candidate.get("status") != "completed":
            metadata["feature_status"] = "not_included_simulation_incomplete"
            metadata["failure_reason"] = metadata["failure_reason"] or "candidate_not_completed"
            continue
        if candidate.get("simulated_end_11d_source") not in allowed_endpoint_sources:
            metadata["feature_status"] = "not_included_endpoint_11d_missing_or_observed"
            metadata["failure_reason"] = metadata["failure_reason"] or (
                "simulated endpoint 11D must come from SBI on simulated Q-V or an explicit simulated condition"
            )
            continue
        if candidate.get("initial_11d_source") != interval["initial_11d"]["source"]:
            metadata["feature_status"] = "not_included_initial_11d_source_mismatch"
            metadata["failure_reason"] = metadata["failure_reason"] or (
                "candidate initial 11D source does not match the interval start posterior mean"
            )
            continue
        try:
            theta = np.asarray(candidate["theta_log10"], dtype=np.float64)
            if theta.shape != (7,) or not np.isfinite(theta).all():
                raise ValueError("theta_log10 must be a finite length-7 vector")
            start_path = Path(interval["start_observation"]["report"])
            start_qv_path = observation_root / start_path.parent / "observation_qv.npy"
            start_qv = np.load(start_qv_path, allow_pickle=False)
            start_capacity = float(interval["start_observation"]["capacity_ah"])
            feature = encode_interval_features(
                start_qv=start_qv,
                simulated_end_qv=candidate["simulated_end_qv"],
                start_capacity_ah=start_capacity,
                simulated_end_capacity_ah=float(candidate["simulated_end_capacity_ah"]),
                start_11d_coordinates=interval["initial_11d"]["sampling_coordinates"],
                simulated_end_11d_coordinates=candidate["simulated_end_11d_coordinates"],
                protocol=interval["protocol"],
            )
        except (KeyError, TypeError, ValueError, OSError) as exc:
            metadata["feature_status"] = "not_included_features_incomplete"
            metadata["failure_reason"] = metadata["failure_reason"] or f"feature_missing:{exc}"
            continue
        metadata["feature_status"] = "included_in_dataset"
        rows.append(feature)
        theta_rows.append(theta)
        cell_rows.append(key[0])
        start_rows.append(key[1])
        end_rows.append(key[2])
        split_rows.append(str(interval["split"]))
        candidate_id_rows.append(candidate_id)
        dataset_rows.append({
            "row": len(dataset_rows), "cell_id": key[0], "start_rpt_cycle": key[1],
            "end_rpt_cycle": key[2], "candidate_id": candidate_id,
            "split": interval["split"],
        })
    n = len(rows)
    arrays = {
        "theta_log10": np.asarray(theta_rows, dtype=np.float32).reshape(n, 7),
        "x": np.asarray(rows, dtype=np.float32).reshape(n, FEATURE_DIMENSION),
        "cell_id": np.asarray(cell_rows, dtype=np.int16),
        "start_rpt_cycle": np.asarray(start_rows, dtype=np.int16),
        "end_rpt_cycle": np.asarray(end_rows, dtype=np.int16),
        "candidate_id": np.asarray(candidate_id_rows, dtype=np.int32),
        "split": np.asarray(split_rows, dtype="U12"),
    }
    updated["dataset"] = {
        "path": "dataset.npz",
        "row_count": n,
        "feature_dimension": FEATURE_DIMENSION,
        "row_order": dataset_rows,
        "split_values": ["development", "validation", "test"],
        "training_row_rule": "all completed candidates with finite labels and all features; no residual screening",
    }
    return updated, arrays


def write_interval_index(path: str | Path, index: Mapping[str, Any]) -> None:
    """Atomically write the interval index JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(pending, path)
