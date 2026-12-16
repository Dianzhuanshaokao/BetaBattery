#!/usr/bin/env python3
"""Recompute archived Joule 1C metrics and run one RPT-boundary fork study."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from typing import Any, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ISSUE33 = Path("CCCV/issue33_digital_twin")
OUTPUT_RELATIVE = ISSUE33 / "round4" / "physical_accuracy"
PAIR_ARCHIVE = Path("CCCV/issue33_digital_twin/round2/archived_1c_pairs.json")
WAVE7_INTERVALS = Path("CCCV/stage_a_wave7/dev15_dual_k20_k50_b0fix/intervals")
SOURCE_60492 = ISSUE33 / "round3/physics/native_forward"
SOURCE_60377 = ISSUE33 / "track_b_full_rollout"


def _results_root() -> Path:
    return Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results")).expanduser().resolve()


def _data_root() -> Path:
    return Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data")).expanduser().resolve()


def _output_dir(override: str | None) -> Path:
    return Path(override).expanduser().resolve() if override else _results_root() / OUTPUT_RELATIVE


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    pending.replace(path)


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.polyfit(x, y, 1)[0])


def _shape(capacity_mah: Sequence[float]) -> dict[str, float]:
    q = np.asarray(capacity_mah, dtype=np.float64)
    if q.shape != (100,) or not np.isfinite(q).all():
        raise ValueError("each archived 1C trajectory must contain 100 finite capacities")
    cycle = np.arange(1.0, 101.0)
    late_slope = _slope(cycle[19:], q[19:])
    quadratic = np.polyfit(cycle, q, 2)
    raw = float(q[0] - q[9])
    return {
        "wave_frozen_e10_mah": float((q[0] - q[10]) - (10.0 / 99.0) * (q[0] - q[99])),
        "raw_drop_q1_q10_mah": raw,
        "late_slope_adjusted_raw_mah": float(raw - 9.0 * (-late_slope)),
        "slope_10_50_mah_per_cycle": _slope(cycle[9:50], q[9:50]),
        "slope_50_100_mah_per_cycle": _slope(cycle[49:100], q[49:100]),
        "slope_20_100_mah_per_cycle": late_slope,
        "quadratic_second_derivative_mah_per_cycle2": float(2.0 * quadratic[0]),
    }


def _curve_error_metrics(observed_ah: Sequence[float], simulated_ah: Sequence[float]) -> dict[str, Any]:
    observed = np.asarray(observed_ah, dtype=np.float64) * 1000.0
    simulated = np.asarray(simulated_ah, dtype=np.float64) * 1000.0
    if observed.shape != (100,) or simulated.shape != (100,):
        raise ValueError("observed and simulated 1C arrays must both contain 100 values")
    obs_shape = _shape(observed)
    sim_shape = _shape(simulated)
    errors = {key: float(sim_shape[key] - obs_shape[key]) for key in obs_shape}
    residual = simulated - observed
    return {
        "observed_shape": obs_shape,
        "simulated_shape": sim_shape,
        "simulated_minus_observed_shape": errors,
        "absolute_shape_error": {key: abs(value) for key, value in errors.items()},
        "observed_start_q1_mah": float(observed[0]),
        "simulated_start_q1_mah": float(simulated[0]),
        "start_absolute_error_mah": float(residual[0]),
        "observed_end_q100_mah": float(observed[-1]),
        "simulated_end_q100_mah": float(simulated[-1]),
        "end_absolute_error_mah": float(residual[-1]),
        "observed_start_subtracted_change_mah": float(observed[-1] - observed[0]),
        "simulated_start_subtracted_change_mah": float(simulated[-1] - simulated[0]),
        "start_subtracted_increment_error_mah": float(
            (simulated[-1] - simulated[0]) - (observed[-1] - observed[0])
        ),
        "curve_rmse_mah": float(np.sqrt(np.mean(residual**2))),
        "curve_mae_mah": float(np.mean(np.abs(residual))),
        "curve_signed_bias_mah": float(np.mean(residual)),
    }


def _cycle_stage_time(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    wall = []
    charge_model_s = 0.0
    discharge_model_s = 0.0
    full_model_s = 0.0
    for record in records:
        if record.get("wall_time_s") is not None:
            wall.append(float(record["wall_time_s"]))
        full_model_s += float(record.get("completed_model_time_s") or 0.0)
        for step in (record.get("forward") or {}).get("step_results", []):
            duration = max(0.0, float(step.get("end_time_s", 0.0)) - float(step.get("start_time_s", 0.0)))
            if step.get("direction") == "charge":
                charge_model_s += duration
            elif step.get("direction") == "discharge":
                discharge_model_s += duration
    return {
        "cycle_count": len(records),
        "per_cycle_wall_time_record_count": len(wall),
        "summed_cycle_wall_time_s": float(math.fsum(wall)) if wall else None,
        "mean_cycle_wall_time_s": float(math.fsum(wall) / len(wall)) if wall else None,
        "charge_model_duration_s": charge_model_s,
        "discharge_model_duration_s": discharge_model_s,
        "sum_cycle_model_duration_s": full_model_s,
    }


def _archived_interval_time(results_root: Path, pair: Mapping[str, Any]) -> dict[str, Any]:
    cell, start = int(pair["cell"]), int(pair["start_cycle"])
    end, protocol = int(pair.get("end_cycle", start + 100)), str(pair["protocol"])
    root = results_root / WAVE7_INTERVALS
    matches = sorted(root.glob(f"*_cell_{cell}_rpt_{start}_{end}"))
    if len(matches) != 1:
        return {"status": "unavailable", "matching_interval_directories": [str(p) for p in matches]}
    records = []
    for cycle in range(start + 1, end + 1):
        path = matches[0] / f"m_cycle_{cycle}.json"
        if not path.is_file():
            return {"status": "incomplete", "missing_cycle_file": str(path)}
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record.get("cycle_number"), record.get("protocol_code"), record.get("status"),
                record.get("accepted_for_continuation")) != (cycle, protocol, "completed", True):
            raise ValueError(f"archived cycle provenance mismatch: {path}")
        records.append(record)
    return {"status": "complete", "interval_directory": str(matches[0]), **_cycle_stage_time(records)}


def _cell_weighted_mean(rows: Sequence[Mapping[str, Any]], getter) -> float | None:
    by_cell: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        value = getter(row)
        if value is not None and math.isfinite(float(value)):
            by_cell[int(row["cell"])].append(float(value))
    means = [float(np.mean(v)) for v in by_cell.values() if v]
    return float(np.mean(means)) if means else None


def _shape_recompute(results_root: Path) -> dict[str, Any]:
    archive_path = results_root / PAIR_ARCHIVE
    archive = json.loads(archive_path.read_text(encoding="utf-8"))
    if len(archive["pairs"]) != 15 or int(archive["paired_intervals"]) != 15:
        raise ValueError("expected exactly the archived 15 paired development intervals")
    rows = []
    for pair in archive["pairs"]:
        metrics = _curve_error_metrics(pair["observed_normal_1c_ah"], pair["simulated_normal_1c_ah"])
        stored = pair["observed"], pair["simulated"]
        computed = metrics["observed_shape"], metrics["simulated_shape"]
        checks = {
            "raw_drop_q1_q10_mah": "e10_mah",
            "late_slope_adjusted_raw_mah": "e10_excess_mah",
            "slope_10_50_mah_per_cycle": "slope_10_50_mah_cyc",
            "slope_50_100_mah_per_cycle": "slope_50_100_mah_cyc",
            "quadratic_second_derivative_mah_per_cycle2": "quadratic_curvature_mah_cyc2",
        }
        for shape, old in zip(computed, stored):
            for new_key, old_key in checks.items():
                if abs(shape[new_key] - float(old[old_key])) > 1e-8:
                    raise ValueError(f"independent archived shape check failed: {pair['cell']} {old_key}")
        row = {
            "cell": int(pair["cell"]),
            "start_cycle": int(pair["start_cycle"]),
            "end_cycle": int(pair["start_cycle"]) + 100,
            "protocol": str(pair["protocol"]),
            **metrics,
            "actual_cycle_solver_time": _archived_interval_time(results_root, pair),
        }
        rows.append(row)
    metrics_to_aggregate = (
        "wave_frozen_e10_mah", "raw_drop_q1_q10_mah", "late_slope_adjusted_raw_mah",
        "slope_10_50_mah_per_cycle", "slope_50_100_mah_per_cycle",
        "quadratic_second_derivative_mah_per_cycle2",
    )
    aggregate = {}
    for metric in metrics_to_aggregate:
        aggregate[metric] = {
            "cell_weighted_observed_mean": _cell_weighted_mean(rows, lambda r: r["observed_shape"][metric]),
            "cell_weighted_simulated_mean": _cell_weighted_mean(rows, lambda r: r["simulated_shape"][metric]),
            "cell_weighted_signed_error": _cell_weighted_mean(rows, lambda r: r["simulated_minus_observed_shape"][metric]),
            "cell_weighted_absolute_error": _cell_weighted_mean(rows, lambda r: r["absolute_shape_error"][metric]),
            "interval_weighted_absolute_error": float(np.mean([r["absolute_shape_error"][metric] for r in rows])),
        }
    for metric in ("start_absolute_error_mah", "end_absolute_error_mah", "start_subtracted_increment_error_mah",
                   "curve_rmse_mah", "curve_mae_mah", "curve_signed_bias_mah"):
        aggregate[metric] = {
            "cell_weighted_signed_mean": _cell_weighted_mean(rows, lambda r: r[metric]),
            "cell_weighted_absolute_mean": _cell_weighted_mean(rows, lambda r: abs(r[metric])),
            "interval_weighted_mean": float(np.mean([r[metric] for r in rows])),
        }
    by_protocol = {}
    for protocol in ("M", "D", "H"):
        group = [r for r in rows if r["protocol"] == protocol]
        by_protocol[protocol] = {
            "paired_intervals": len(group),
            "paired_cells": len({int(r["cell"]) for r in group}),
            "cell_weighted_absolute_error": {
                metric: _cell_weighted_mean(group, lambda r, m=metric: r["absolute_shape_error"][m])
                for metric in metrics_to_aggregate
            },
            "cell_weighted_1c_curve_rmse_mah": _cell_weighted_mean(group, lambda r: r["curve_rmse_mah"]),
            "cell_weighted_start_absolute_error_mah": _cell_weighted_mean(group, lambda r: abs(r["start_absolute_error_mah"])),
            "cell_weighted_end_absolute_error_mah": _cell_weighted_mean(group, lambda r: abs(r["end_absolute_error_mah"])),
            "cell_weighted_start_subtracted_increment_error_mah": _cell_weighted_mean(
                group, lambda r: abs(r["start_subtracted_increment_error_mah"])),
        }
    wall_s = [r["actual_cycle_solver_time"].get("summed_cycle_wall_time_s") for r in rows
              if r["actual_cycle_solver_time"].get("status") == "complete"]
    timings_by_protocol = {}
    for protocol in ("M", "D", "H"):
        group = [r["actual_cycle_solver_time"].get("summed_cycle_wall_time_s") for r in rows
                 if r["protocol"] == protocol and r["actual_cycle_solver_time"].get("status") == "complete"]
        timings_by_protocol[protocol] = {
            "n_intervals_with_cycle_timings": len(group),
            "summed_wall_time_s": float(math.fsum(group)) if group else None,
            "mean_interval_wall_time_s": float(np.mean(group)) if group else None,
        }
    return {
        "source_archive": str(archive_path),
        "requested_intervals": int(archive["requested_intervals"]),
        "paired_intervals": int(archive["paired_intervals"]),
        "paired_cells": int(archive["paired_cells"]),
        "paired_J_boundaries": int(archive["paired_jumps"]),
        "exclusions": archive.get("exclusions", []),
        "J_exclusion": archive.get("jump_exclusion"),
        "scope": "development-only; no validation/test files read",
        "aggregate": aggregate,
        "by_protocol": by_protocol,
        "actual_cycle_solver_time": {
            "n_intervals_with_times": len(wall_s),
            "summed_wall_time_s": float(math.fsum(wall_s)) if wall_s else None,
            "by_protocol": timings_by_protocol,
            "limitation": "per-cycle whole ageing-cycle wall times are saved; historical isolated probes and terminal RPT wall times are not exposed by this per-cycle archive",
        },
        "intervals": rows,
    }


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _records_from_rollout(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    m_records = list(report["intervals"][0]["cycle_records"])
    h_201 = list(report["cycle_201_live"]["cycle_records"])
    h_rest = list(report["intervals"][1]["cycle_records"])
    h_records = h_201 + h_rest
    if len(m_records) != 100 or len(h_records) != 100:
        raise ValueError("60377 must contain 100 accepted M and 100 accepted H cycle records")
    if any(r.get("protocol_code") != "M" for r in m_records):
        raise ValueError("60377 M cycle history is not all M")
    if any(r.get("protocol_code") != "H" for r in h_records):
        raise ValueError("60377 H cycle history is not all H")
    return m_records + h_records


def _rpt_capacity_ah(rpt_detail: Mapping[str, Any], cycle: int) -> dict[str, float]:
    steps = [step for batch in rpt_detail.get("batches", [])
             for step in (batch.get("forward") or {}).get("step_results", [])]
    result = {}
    for rate, label in ((0.1, "0p1c"), (0.5, "0p5c")):
        phases = [f"rpt{cycle}_{label}_full_discharge_cc_00", f"rpt{cycle}_{label}_full_discharge_cv_01"]
        selected = [step for step in steps if step.get("phase") in phases]
        if len(selected) != 2 or [step["phase"] for step in selected] != phases:
            continue
        if any(step.get("event_completed") is not True for step in selected):
            continue
        result[str(rate)] = float(math.fsum(float(step["discharge_capacity_change_ah"]) for step in selected))
    return result


def _shape_metrics_for_chain(q_by_cycle: Mapping[str, Any]) -> dict[str, Any]:
    q = {int(k): float(v) for k, v in q_by_cycle.items()}
    if not all(cycle in q for cycle in range(200, 301)):
        raise ValueError("same-start 1C archive must include Q200 through Q300")
    curve = [q[k] for k in range(201, 301)]
    metric = _curve_error_metrics(curve, curve)
    # The self-pair above supplies a common, validated shape implementation.
    return {
        "q200_ah": q[200],
        "q201_ah": q[201],
        "q300_ah": q[300],
        "jump_j_mah": 1000.0 * (q[201] - q[200]),
        "curve_shape": metric["observed_shape"],
    }


def _physical_span(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"status": "unavailable"}
    first = (records[0].get("dryout_observables") or {}).get("endpoint_values") or {}
    last = (records[-1].get("dryout_observables") or {}).get("endpoint_values") or {}
    endpoints = {}
    for key in sorted(set(first) & set(last)):
        a, b = first[key], last[key]
        if isinstance(a, list) and isinstance(b, list) and a and b:
            endpoints[key] = {"start": float(a[0]), "end": float(b[-1]), "change": float(b[-1] - a[0])}
    loss = defaultdict(float)
    for record in records:
        for key, value in ((record.get("dryout_observables") or {}).get("loss_increments_mol") or {}).items():
            loss[key] += float(value)
    lithium = [abs(float(r["whole_cell_lithium_balance_residual_mol"])) for r in records
               if r.get("whole_cell_lithium_balance_residual_mol") is not None]
    pore = [abs(float(((r.get("boundary_update") or {}).get("diagnostics") or {})
                      .get("physical_pore_volume_conservation_residual_m3")))
            for r in records if ((r.get("boundary_update") or {}).get("diagnostics") or {})
            .get("physical_pore_volume_conservation_residual_m3") is not None]
    return {
        "status": "available",
        "record_count": len(records),
        "endpoint_values": endpoints,
        "summed_loss_increments_mol": dict(loss),
        "maximum_absolute_lithium_closure_residual_mol": max(lithium) if lithium else None,
        "maximum_absolute_pore_volume_closure_residual_m3": max(pore) if pore else None,
        **_cycle_stage_time(records),
    }


def _rpt_physics_span(rpt_detail: Mapping[str, Any]) -> dict[str, Any]:
    batches = rpt_detail.get("batches") or []
    if not batches:
        return {"status": "unavailable", "batch_count": 0}
    first = (batches[0].get("dryout_observables") or {}).get("endpoint_values") or {}
    last = (batches[-1].get("dryout_observables") or {}).get("endpoint_values") or {}
    endpoints = {}
    for key in sorted(set(first) & set(last)):
        a, b = first[key], last[key]
        if isinstance(a, list) and isinstance(b, list) and a and b:
            endpoints[key] = {"start": float(a[0]), "end": float(b[-1]), "change": float(b[-1] - a[0])}
    loss = defaultdict(float)
    lithium = []
    pore = []
    for batch in batches:
        for key, value in ((batch.get("dryout_observables") or {}).get("loss_increments_mol") or {}).items():
            loss[key] += float(value)
        if batch.get("whole_cell_lithium_balance_residual_mol") is not None:
            lithium.append(abs(float(batch["whole_cell_lithium_balance_residual_mol"])))
        residual = ((batch.get("boundary_update") or {}).get("diagnostics") or {}).get(
            "physical_pore_volume_conservation_residual_m3")
        if residual is not None:
            pore.append(abs(float(residual)))
    return {
        "status": "available",
        "batch_count": len(batches),
        "step_count": int(rpt_detail.get("completed_step_count", 0)),
        "endpoint_values": endpoints,
        "summed_loss_increments_mol": dict(loss),
        "maximum_absolute_lithium_closure_residual_mol": max(lithium) if lithium else None,
        "maximum_absolute_pore_volume_closure_residual_m3": max(pore) if pore else None,
        "completed_model_time_s": rpt_detail.get("completed_model_time_s"),
    }


def _wall_from_rpt(rpt: Mapping[str, Any]) -> float | None:
    candidates = [rpt.get("wall_time_s"), (rpt.get("rpt") or {}).get("wall_time_s")]
    for batch in (rpt.get("rpt") or {}).get("batches", []):
        candidates.append(batch.get("wall_time_s"))
        candidates.append((batch.get("forward") or {}).get("wall_time_s"))
    values = [float(v) for v in candidates if isinstance(v, (int, float)) and math.isfinite(float(v))]
    return float(math.fsum(values)) if values else None


def _parse_elapsed_accounting(path: Path, job_id: str) -> dict[str, Any]:
    if not path.is_file():
        return {"status": "unavailable", "path": str(path)}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split("|")
        if fields and fields[0] == job_id and len(fields) > 5:
            parts = fields[5].split(":")
            seconds = int(parts[-1]) + 60 * int(parts[-2]) + (3600 * int(parts[-3]) if len(parts) >= 3 else 0)
            return {"status": fields[3], "exit_code": fields[4], "elapsed": fields[5], "elapsed_seconds": seconds,
                    "path": str(path)}
    return {"status": "unavailable", "path": str(path)}


def _warning_assessment(results_root: Path) -> dict[str, Any]:
    path = results_root.parent / "slurm_logs/issue33_cell8_m-60492.err"
    if not path.is_file():
        return {"status": "unavailable", "path": str(path)}
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    warning_lines = [line.strip() for line in lines if "RuntimeWarning" in line or "slope = (y_hi - y_lo)" in line]
    return {
        "status": "observed" if warning_lines else "no_warning_lines",
        "path": str(path),
        "warning_occurrences": sum("RuntimeWarning" in line for line in lines),
        "emitter": "scipy.interpolate._interpolate.py:501 (interp1d slope construction)",
        "reported_expression": "slope = (y_hi - y_lo) / (x_hi - x_lo)[:, None]",
        "dependent_variable_or_interpolator_call_site": "unknown from the saved stderr: no traceback or variable name was emitted",
        "interpretation_limit": "the warning shows invalid interpolation slope arithmetic; the archived evidence does not identify which PyBaMM/state variable supplied x or y, nor whether the affected value entered the accepted trajectory",
        "lines": warning_lines,
    }


def analyze_archives(results_root: Path) -> dict[str, Any]:
    s15 = _shape_recompute(results_root)
    dir60492 = results_root / SOURCE_60492
    score = json.loads((dir60492 / "scoring.json").read_text(encoding="utf-8"))
    run60492 = json.loads((dir60492 / "run_report.json").read_text(encoding="utf-8"))
    cycles60492 = _jsonl(dir60492 / "cycle_records.jsonl")
    q_obs = score["1c_observed_ah_by_cycle"]
    q_m = score["1c_simulated_ah_by_cycle"]
    m_curves = _curve_error_metrics([q_obs[str(k)] for k in range(201, 301)],
                                    [q_m[str(k)] for k in range(201, 301)])
    j_obs_m = 1000.0 * (float(q_obs["201"]) - float(q_obs["200"]))
    j_sim_m = 1000.0 * (float(q_m["201"]) - float(q_m["200"]))
    m_abs_start = 1000.0 * (float(q_m["200"]) - float(q_obs["200"]))
    m_abs_201 = 1000.0 * (float(q_m["201"]) - float(q_obs["201"]))
    m_abs_300_1c = 1000.0 * (float(q_m["300"]) - float(q_obs["300"]))
    m_increment_200_300 = 1000.0 * (
        (float(q_m["300"]) - float(q_m["200"])) - (float(q_obs["300"]) - float(q_obs["200"]))
    )
    rpt_capacity = score["rpt_capacity_ah"]
    rpt0_start = float(rpt_capacity["simulated_0p1c"]["200"])
    rpt0_end = float(rpt_capacity["simulated_0p1c"]["300"])
    rptobs_start = float(rpt_capacity["measured_0p1c"]["200"])
    rptobs_end = float(rpt_capacity["measured_0p1c"]["300"])
    rpt0_change_error = 1000.0 * ((rpt0_end - rpt0_start) - (rptobs_end - rptobs_start))

    run60377_path = results_root / SOURCE_60377 / "rollout_report.json"
    run60377 = json.loads(run60377_path.read_text(encoding="utf-8"))
    _records_from_rollout(run60377)
    h_curve = score["archived_H_same_start_simulation"]["1c_ah_by_cycle"]
    h = _shape_metrics_for_chain(h_curve)
    m = _shape_metrics_for_chain(q_m)
    stored_to_recomputed = {
        "e10_mah": "raw_drop_q1_q10_mah",
        "e10_excess_mah": "late_slope_adjusted_raw_mah",
        "slope_10_50_mah_cyc": "slope_10_50_mah_per_cycle",
        "slope_50_100_mah_cyc": "slope_50_100_mah_per_cycle",
        "quadratic_curvature_mah_cyc2": "quadratic_second_derivative_mah_per_cycle2",
    }
    for tag, shape in (("observed", m_curves["observed_shape"]), ("simulated", m_curves["simulated_shape"])):
        stored = score["1c_shape"]
        for old_key, new_key in stored_to_recomputed.items():
            if abs(shape[new_key] - float(stored[old_key][tag])) > 1e-8:
                raise ValueError(f"60492 {tag} shape recomputation differs from the archived score: {old_key}")
    stored_h_shape = score["archived_H_same_start_simulation"]["1c_shape"]
    for old_key, new_key in stored_to_recomputed.items():
        if abs(h["curve_shape"][new_key] - float(stored_h_shape[old_key])) > 1e-8:
            raise ValueError(f"60377 H shape recomputation differs from the archived score: {old_key}")
    if (abs(j_obs_m - float(score["1c_shape"]["jump_J_mah"]["observed"])) > 1e-8
            or abs(j_sim_m - float(score["1c_shape"]["jump_J_mah"]["simulated"])) > 1e-8
            or abs(m_curves["curve_rmse_mah"] - float(score["1c_rmse_mah"])) > 1e-8):
        raise ValueError("60492 independently recomputed J/RMSE differs from the archived score")
    h_rpt0c = float(score["archived_H_same_start_simulation"]["rpt300_0p1c_ah"])
    shared_q = np.asarray([float(h_curve[str(k)]) for k in range(201, 301)])
    m_shared_q = np.asarray([float(q_m[str(k)]) for k in range(201, 301)])

    m_records = cycles60492
    h_records = [*run60377["cycle_201_live"]["cycle_records"], *run60377["intervals"][1]["cycle_records"]]
    h_mrecords = run60377["intervals"][0]["cycle_records"]
    rpt_m_detail = run60492["rpt_300"]["rpt"]
    rpt_h_detail = run60377["intervals"][1]["simulated_rpt"]["rpt"]
    measured_m_shape = score["1c_shape"]
    acc60492 = _parse_elapsed_accounting(dir60492 / "slurm_accounting.txt", "60492")

    return {
        "created_at_utc": _utc_now(),
        "status": "completed",
        "development_scope": {"validation_cells_read": 0, "test_cells_read": 0, "test48_read": False,
                              "parameter_truth_available": False, "verdict_emitted": False,
                              "release_ready": False, "exact_waveform_match": False},
        "fifteen_interval_archive": s15,
        "cell8_same_start_m_60492": {
            "source_job_id": 60492,
            "source_rpt200_checkpoint_job_id": 60377,
            "action": "M cycles 201-300",
            "paired_1c_cycles": 100,
            "paired_1c_shape_recomputed": m_curves,
            "archived_metric_crosscheck": "PASS",
            "stored_shape_check": measured_m_shape,
            "J_cycle201_minus_cycle200_mah": {"observed_M": j_obs_m, "simulated_M": j_sim_m,
                                              "simulated_minus_observed": j_sim_m - j_obs_m},
            "1c_absolute_and_increment_errors_mah": {
                "absolute_q200_start_error_sim_minus_obs": m_abs_start,
                "absolute_q201_error_sim_minus_obs": m_abs_201,
                "absolute_q300_end_error_sim_minus_obs": m_abs_300_1c,
                "start_subtracted_q200_to_q300_increment_error": m_increment_200_300,
                "start_subtracted_q201_to_q300_increment_error": m_curves["start_subtracted_increment_error_mah"],
            },
            "zero_point_one_c_rpt_endpoints": {
                "RPT200": {"observed_ah": rptobs_start, "simulated_ah": rpt0_start,
                           "absolute_error_mAh": 1000.0 * (rpt0_start - rptobs_start)},
                "RPT300": {"observed_ah": rptobs_end, "simulated_ah": rpt0_end,
                           "absolute_error_mAh": 1000.0 * (rpt0_end - rptobs_end)},
                "observed_change_mAh": 1000.0 * (rptobs_end - rptobs_start),
                "simulated_change_mAh": 1000.0 * (rpt0_end - rpt0_start),
                "start_subtracted_increment_error_mAh": rpt0_change_error,
            },
            "simulated_0p5c_rpt300_capacity_ah": rpt_capacity.get("simulated_0p5c", {}).get("300"),
            "internal_physics": {
                "ageing_M_201_300": _physical_span(m_records),
                "terminal_RPT300": _rpt_physics_span(rpt_m_detail),
            },
            "actual_solve_time": {
                "scheduler_job": acc60492,
                "ageing_cycle_wall_and_charge_discharge_model_time": _cycle_stage_time(m_records),
                "isolated_probe_wall_time_s": {k: v.get("wall_time_s") for k, v in run60492.get("probes", {}).items()},
                "terminal_RPT_wall_time_s": _wall_from_rpt(run60492["rpt_300"]),
                "terminal_RPT_wall_time_status": "not saved as a separate timer" if _wall_from_rpt(run60492["rpt_300"]) is None else "present",
            },
        },
        "same_start_h_counterfactual_60377": {
            "source_job_id": 60377,
            "same_native_start_as_M_60492": True,
            "action": "H cycles 201-300",
            "paired_real_H_observation": False,
            "model_only": True,
            "J_cycle201_minus_cycle200_mah": h["jump_j_mah"],
            "curve_shape_201_300": h["curve_shape"],
            "archived_metric_crosscheck": "PASS",
            "rpt300_0p1c_capacity_ah": h_rpt0c,
            "model_only_H_minus_M": {
                "J_mAh": h["jump_j_mah"] - m["jump_j_mah"],
                "RPT300_0p1c_capacity_mAh": 1000.0 * (h_rpt0c - rpt0_end),
                "1c_curve_rmse_mAh": float(np.sqrt(np.mean((shared_q - m_shared_q) ** 2)) * 1000.0),
                "shape_difference": {key: h["curve_shape"][key] - m["curve_shape"][key]
                                     for key in h["curve_shape"]},
            },
            "internal_physics": {
                "ageing_H_201_300": _physical_span(h_records),
                "source_M_101_200": _physical_span(h_mrecords),
                "terminal_RPT300": _rpt_physics_span(rpt_h_detail),
            },
            "actual_solve_time": {
                "saved_process_elapsed_seconds": run60377.get("elapsed_seconds"),
                "scheduler_elapsed_as_reported_in_track_b_summary": "31m39s",
                "scheduler_elapsed_source": str(results_root / SOURCE_60377 / "summary.md"),
                "controller_query": "scontrol reported Invalid job id for historical 60377; no fresh scheduler accounting available",
                "M101_200_cycle_wall_and_model_time": _cycle_stage_time(h_mrecords),
                "H201_300_cycle_wall_and_model_time": _cycle_stage_time(h_records),
                "RPT300_wall_time_s": _wall_from_rpt(run60377["intervals"][1]["simulated_rpt"]),
                "RPT_wall_time_status": "not saved as a separate timer"
                if _wall_from_rpt(run60377["intervals"][1]["simulated_rpt"]) is None else "present",
            },
        },
        "interpolation_warning": _warning_assessment(results_root),
        "interpretation": [
            "The 15-interval archive lacks a simulated 1C value immediately before each independent interval; its paired_J_boundaries denominator remains 0/15.",
            "The 60377 H trajectory is a same-start simulated counterfactual; its M comparison is not real H evidence.",
            "The 60492 measured M J is positive while the fixed-parameter simulated M J is negative; separate Q–V capacity anchor errors from 1C trajectory increment errors.",
            "The SciPy warning identifies interpolation slope arithmetic but does not identify a physical variable or prove that the affected value entered an accepted cycle.",
        ],
    }


def _format_num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "unknown"
    return f"{float(value):.{digits}f}"


def _analysis_summary(report: Mapping[str, Any]) -> str:
    s15 = report["fifteen_interval_archive"]
    agg = s15["aggregate"]
    lines = [
        "# R4-B 历史物理精度复算",
        "",
        "仅读取开发集归档，不重跑 60377/60492，不读取 validation/test/test48。曲线均为原始配对 1C Ah 数组的独立重算，容量误差单位 mAh；斜率与曲率单位见列名。",
        "",
        "## 15 段配对曲线",
        "",
        f"分母：{s15['paired_intervals']}/{s15['requested_intervals']} 区间、{s15['paired_cells']} 芯；同链边界 J 为 {s15['paired_J_boundaries']}/15。J 缺失原因：{s15['J_exclusion']}。汇总按 cell 等权，逐区间明细在 `archive_recomputation.json`。",
        "",
        "| 指标 (mAh，斜率 mAh/圈，二阶导 mAh/圈²) | 观测均值 | 模拟均值 | 模拟−实测有符号误差 | cell等权绝对误差 |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in [
        ("wave_frozen_e10_mah", "Wave 冻结 E10"),
        ("raw_drop_q1_q10_mah", "raw Q1−Q10"),
        ("late_slope_adjusted_raw_mah", "raw−9×(−slope20_100)"),
        ("slope_10_50_mah_per_cycle", "斜率 10–50"),
        ("slope_50_100_mah_per_cycle", "斜率 50–100"),
        ("quadratic_second_derivative_mah_per_cycle2", "二次拟合二阶导"),
    ]:
        a = agg[key]
        lines.append(f"| {label} | {_format_num(a['cell_weighted_observed_mean'])} | {_format_num(a['cell_weighted_simulated_mean'])} | {_format_num(a['cell_weighted_signed_error'])} | {_format_num(a['cell_weighted_absolute_error'])} |")
    lines.extend([
        "",
        f"逐曲线末端绝对误差的 cell 等权平均 {_format_num(agg['end_absolute_error_mah']['cell_weighted_absolute_mean'])} mAh；起点扣除后的百点变化误差绝对值平均 {_format_num(agg['start_subtracted_increment_error_mah']['cell_weighted_absolute_mean'])} mAh。时间复算覆盖 {s15['actual_cycle_solver_time']['n_intervals_with_times']}/15 段 whole ageing-cycle wall time；RPT 与隔离探针分项未由这些 cycle 文件保存。",
        "",
        "## 60492 同起点 M 与 60377 H 模拟对照",
        "",
        "| 指标 | 实测 M | 模拟 M (60492) | H 模拟 (60377，同起点) | H−M 模拟差 |",
        "|---|---:|---:|---:|---:|",
    ])
    m = report["cell8_same_start_m_60492"]
    h = report["same_start_h_counterfactual_60377"]
    mh = h["model_only_H_minus_M"]
    lines.extend([
        f"| J, Q201−Q200 (mAh) | {_format_num(m['J_cycle201_minus_cycle200_mah']['observed_M'])} | {_format_num(m['J_cycle201_minus_cycle200_mah']['simulated_M'])} | {_format_num(h['J_cycle201_minus_cycle200_mah'])} | {_format_num(mh['J_mAh'])} |",
        f"| Wave 冻结 E10 (mAh) | {_format_num(m['paired_1c_shape_recomputed']['observed_shape']['wave_frozen_e10_mah'])} | {_format_num(m['paired_1c_shape_recomputed']['simulated_shape']['wave_frozen_e10_mah'])} | {_format_num(h['curve_shape_201_300']['wave_frozen_e10_mah'])} | {_format_num(mh['shape_difference']['wave_frozen_e10_mah'])} |",
        f"| raw Q1−Q10 (mAh) | {_format_num(m['paired_1c_shape_recomputed']['observed_shape']['raw_drop_q1_q10_mah'])} | {_format_num(m['paired_1c_shape_recomputed']['simulated_shape']['raw_drop_q1_q10_mah'])} | {_format_num(h['curve_shape_201_300']['raw_drop_q1_q10_mah'])} | {_format_num(mh['shape_difference']['raw_drop_q1_q10_mah'])} |",
        f"| late-slope adjusted (mAh) | {_format_num(m['paired_1c_shape_recomputed']['observed_shape']['late_slope_adjusted_raw_mah'])} | {_format_num(m['paired_1c_shape_recomputed']['simulated_shape']['late_slope_adjusted_raw_mah'])} | {_format_num(h['curve_shape_201_300']['late_slope_adjusted_raw_mah'])} | {_format_num(mh['shape_difference']['late_slope_adjusted_raw_mah'])} |",
        f"| 10–50 slope (mAh/圈) | {_format_num(m['paired_1c_shape_recomputed']['observed_shape']['slope_10_50_mah_per_cycle'], 5)} | {_format_num(m['paired_1c_shape_recomputed']['simulated_shape']['slope_10_50_mah_per_cycle'], 5)} | {_format_num(h['curve_shape_201_300']['slope_10_50_mah_per_cycle'], 5)} | {_format_num(mh['shape_difference']['slope_10_50_mah_per_cycle'], 5)} |",
        f"| 50–100 slope (mAh/圈) | {_format_num(m['paired_1c_shape_recomputed']['observed_shape']['slope_50_100_mah_per_cycle'], 5)} | {_format_num(m['paired_1c_shape_recomputed']['simulated_shape']['slope_50_100_mah_per_cycle'], 5)} | {_format_num(h['curve_shape_201_300']['slope_50_100_mah_per_cycle'], 5)} | {_format_num(mh['shape_difference']['slope_50_100_mah_per_cycle'], 5)} |",
        f"| quadratic second derivative (mAh/圈²) | {_format_num(m['paired_1c_shape_recomputed']['observed_shape']['quadratic_second_derivative_mah_per_cycle2'], 6)} | {_format_num(m['paired_1c_shape_recomputed']['simulated_shape']['quadratic_second_derivative_mah_per_cycle2'], 6)} | {_format_num(h['curve_shape_201_300']['quadratic_second_derivative_mah_per_cycle2'], 6)} | {_format_num(mh['shape_difference']['quadratic_second_derivative_mah_per_cycle2'], 6)} |",
        "",
        f"M 的 1C 曲线 RMSE/MAE/bias 为 {_format_num(m['paired_1c_shape_recomputed']['curve_rmse_mah'])}/{_format_num(m['paired_1c_shape_recomputed']['curve_mae_mah'])}/{_format_num(m['paired_1c_shape_recomputed']['curve_signed_bias_mah'])} mAh。Q200/Q300 绝对误差为 {_format_num(m['1c_absolute_and_increment_errors_mah']['absolute_q200_start_error_sim_minus_obs'])}/{_format_num(m['1c_absolute_and_increment_errors_mah']['absolute_q300_end_error_sim_minus_obs'])} mAh；Q200→Q300 起点扣除增量误差 {_format_num(m['1c_absolute_and_increment_errors_mah']['start_subtracted_q200_to_q300_increment_error'])} mAh。",
        f"0.1C RPT200/RPT300 绝对误差为 {_format_num(m['zero_point_one_c_rpt_endpoints']['RPT200']['absolute_error_mAh'])}/{_format_num(m['zero_point_one_c_rpt_endpoints']['RPT300']['absolute_error_mAh'])} mAh；RPT200→300 起点扣除增量误差 {_format_num(m['zero_point_one_c_rpt_endpoints']['start_subtracted_increment_error_mAh'])} mAh。H 模拟 RPT300 0.1C 与 M 模拟相差 {_format_num(mh['RPT300_0p1c_capacity_mAh'])} mAh；它不是 H 实测误差。",
        "",
        "## 实际时长、物理账本与告警",
        "",
        f"60492 Slurm 实耗 {m['actual_solve_time']['scheduler_job'].get('elapsed', 'unknown')}；100 个 M ageing cycle 的记录 wall time 合计 {_format_num(m['actual_solve_time']['ageing_cycle_wall_and_charge_discharge_model_time']['summed_cycle_wall_time_s'], 1)} s，RPT 单独 wall timer={'有' if m['actual_solve_time']['terminal_RPT_wall_time_s'] is not None else '无'}。60377 保存的进程 elapsed 为 {_format_num(h['actual_solve_time']['saved_process_elapsed_seconds'], 1)} s；归档 summary 报 Slurm elapsed 31m39s，但控制器已不保留 job ID。M/H cycle wall 和模型充/放电时长按 JSON 记录在逐项账本；RPT 专属 wall 未保存，未以总时长扣减伪造。",
        "",
        f"60492 ageing M200 圈账本、RPT300 账本及 60377 H 对照的逐变量端点/增量、闭合残差和可用阶段时长见 JSON。插值告警可定位到 SciPy `{report['interpolation_warning'].get('emitter', 'unknown')}` 的斜率计算；变量名和调用点仍未知，不能从有限编码或警告行推断其物理影响。",
        "",
        "曲率是逐圈容量序列全长二次拟合的二阶导数，仅作轨迹形状诊断；它不是已验证的膝点或失效阈值。",
        "",
        "复算命令：",
        "",
        "```bash",
        "export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "python scripts/joule_mj1_rpt_boundary_study.py --analyze",
        "```",
        "",
    ])
    return "\n".join(lines)


def _helper_module(results_root: Path):
    helper_path = ROOT / "results_scripts/CCCV/issue33_digital_twin/track_b_physical_smoke/run_physical_smoke.py"
    if not helper_path.is_file():
        raise FileNotFoundError(f"cell_8 candidate builder is missing: {helper_path}")
    spec = importlib.util.spec_from_file_location("_issue33_cell8_physical_smoke", helper_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load the cell_8 candidate builder: {helper_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, helper_path


def _load_cell8_context(results_root: Path, data_root: Path):
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
    from data_processing.mj1_raw_qv import load_rpt_reference_voltages
    helper, helper_path = _helper_module(results_root)
    candidate_builder, seed_path = helper.build_cell8_engine(data_root, results_root)
    source_checkpoint = results_root / SOURCE_60492 / "rpt_300/endpoint_checkpoint.json"
    metadata = json.loads(source_checkpoint.read_text(encoding="utf-8"))
    provenance = metadata["provenance"]
    if (metadata.get("cell_id"), metadata.get("rpt_cycle"), provenance.get("full_rpt_protocol_complete"),
            provenance.get("completed_event"), provenance.get("next_m_cycle"), provenance.get("scope")) != (
            8, 300, True, "rpt300_two_mode_protocol_complete", 301, "counterfactual_simulated"):
        raise ValueError("60492 source is not a complete simulated two-mode RPT300 endpoint")
    actions = tuple(str(x) for x in provenance.get("counterfactual_action_history", []))
    if actions != ("M",) * 200:
        raise ValueError("60492 source does not carry the registered M-to-RPT300 action history")
    engine_kwargs = {
        "candidate": candidate_builder.candidate,
        "protocol_history": candidate_builder.protocol_history,
        "solver_factory": candidate_builder.solver_factory,
        "var_pts": candidate_builder.var_pts,
        "amount_tolerance_mol": candidate_builder.amount_tolerance_mol,
        "volume_tolerance_m3": candidate_builder.volume_tolerance_m3,
        "ec_partial_molar_volume_m3_mol": candidate_builder.ec_partial_molar_volume_m3_mol,
        "max_step_duration": candidate_builder.max_step_duration,
        "equation_diagnostic": candidate_builder.equation_diagnostic,
    }
    source_engine = JouleMj1CCCVEngine.from_counterfactual_checkpoint(
        source_checkpoint,
        expected_action_history=actions,
        **engine_kwargs,
    )
    reference = load_rpt_reference_voltages(8, source_engine.protocol_history, data_root=data_root)
    if reference.get("reference_id") != provenance.get("reference_id"):
        raise ValueError("60492 RPT reference identity differs from its saved checkpoint")
    return {
        "engine_class": JouleMj1CCCVEngine,
        "source_engine": source_engine,
        "engine_kwargs": engine_kwargs,
        "source_checkpoint": source_checkpoint,
        "source_metadata": metadata,
        "source_action_history": actions,
        "reference": reference,
        "helper_path": helper_path,
        "fixed_candidate_seed": seed_path,
    }


def _native_state_last_vector(solution: Any) -> np.ndarray | None:
    try:
        y = np.asarray(solution.y, dtype=np.float64)
        return y[:, -1].copy() if y.ndim == 2 else y.reshape(-1).copy()
    except Exception:
        return None


def _native_states_match(left: Any, right: Any) -> bool | None:
    if left is right:
        return False
    a, b = _native_state_last_vector(left), _native_state_last_vector(right)
    if a is None or b is None or a.shape != b.shape:
        return None
    return bool(np.array_equal(a, b))


def _potential_summaries(solution: Any) -> dict[str, Any]:
    names = [
        "Negative electrode potential [V]",
        "Lithium plating overpotential [V]",
        "Negative electrode surface potential difference [V]",
        "State of Charge [%]",
    ]
    result = {}
    for name in names:
        try:
            values = np.asarray(solution[name].entries, dtype=np.float64)
            finite = values[np.isfinite(values)]
            if finite.size:
                result[name] = {"status": "available", "minimum": float(np.min(finite)),
                                "maximum": float(np.max(finite)), "terminal": float(finite[-1]),
                                "n_finite_values": int(finite.size)}
        except Exception:
            continue
    return result


def preflight(output_dir: Path) -> dict[str, Any]:
    import pybamm

    results_root, data_root = _results_root(), _data_root()
    context = _load_cell8_context(results_root, data_root)
    source = context["source_engine"]
    arm_a = source.fork_counterfactual(protocol_code="D")
    arm_b = source.fork_counterfactual(protocol_code="D")
    if arm_a.state is arm_b.state:
        raise ValueError("preflight failed: forked native states share object identity")
    state_match = _native_states_match(arm_a.state, arm_b.state)
    if state_match is False:
        raise ValueError("preflight failed: forked native state arrays differ")
    report = {
        "created_at_utc": _utc_now(),
        "status": "passed",
        "cell_id": 8,
        "source_job_id": 60492,
        "source_checkpoint": str(context["source_checkpoint"]),
        "source_provenance": context["source_metadata"]["provenance"],
        "source_checkpoint_validation": source.provenance_validation,
        "shared_start_301": {"last_accepted_cycle": source.last_accepted_cycle,
                              "protocol_history": source.protocol_history,
                              "model_time_s": source.model_time_s,
                              "seven_d_log10": list(source.log10_7d_parameters),
                              "reference_id": context["reference"].get("reference_id")},
        "fork_check": {"native_solution_objects_distinct": True,
                       "last_state_vector_equal": state_match,
                       "left_provenance": arm_a.state_provenance,
                       "right_provenance": arm_b.state_provenance},
        "model_variable_probe": _potential_summaries(source.state),
        "software": {"python": sys.version.split()[0], "pybamm": pybamm.__version__, "numpy": np.__version__},
        "helper_builder": str(context["helper_path"]),
        "fixed_candidate_seed": str(context["fixed_candidate_seed"]),
        "simulation_executed": False,
        "validation_test48_read": False,
    }
    _write_json(output_dir / "preflight.json", report)
    return report


def _save_state_snapshot(engine: Any, path: Path, event: str, kind: str) -> Path:
    from cccv_simulation.endpoint_state import save_endpoint_checkpoint

    provenance = dict(engine.state_provenance)
    provenance.update(
        completed_event=event,
        completed_cycle=engine.last_accepted_cycle,
        rpt_cycle=engine.last_accepted_cycle,
        full_rpt_protocol_complete=False,
        next_m_cycle=None,
        pre_rpt_or_cycle_diagnostic_snapshot=True,
        state_kind="diagnostic_native_snapshot",
    )
    return save_endpoint_checkpoint(path, {
        "cell_id": engine.cell_id,
        "rpt_cycle": engine.last_accepted_cycle,
        "batch": {"kind": kind, "cell_id": engine.cell_id, "cycle": engine.last_accepted_cycle},
        "provenance": provenance,
        "solution": engine.state,
        "boundary": engine.boundary,
        "handoff": engine._pending_handoff,
        "mechanical_lam_increment_mol": engine.mechanical_lam_increment_mol,
        "model_time_s": engine.model_time_s,
        "seven_d_log10_values": engine.log10_7d_parameters,
        "sei_reference_thickness_m": engine.sei_reference_thickness_m,
    })


def _one_c_capacity_ah(record: Mapping[str, Any]) -> float:
    steps = [step for step in (record.get("forward") or {}).get("step_results", [])
             if step.get("direction") == "discharge"]
    if (record.get("accepted_for_continuation") is not True
            or [step.get("phase") for step in steps] != ["discharge_CC", "discharge_CV"]
            or steps[0].get("target", {}).get("c_rate") != 1.0
            or any(step.get("event_completed") is not True for step in steps)):
        raise ValueError("accepted D cycle is missing the complete 1C CC–CV discharge")
    capacity = float(math.fsum(float(step["discharge_capacity_change_ah"]) for step in steps))
    if not math.isfinite(capacity) or capacity <= 0.0:
        raise ValueError("invalid 1C CC–CV net discharge")
    return capacity


def _check_cycle(record: Mapping[str, Any], engine: Any) -> None:
    if record.get("status") != "completed" or record.get("accepted_for_continuation") is not True:
        raise RuntimeError(f"cycle {record.get('cycle_number')} failed: {record.get('status')}")
    lithium = float(record["whole_cell_lithium_balance_residual_mol"])
    pore = float(record["boundary_update"]["diagnostics"]["physical_pore_volume_conservation_residual_m3"])
    if not math.isfinite(lithium) or abs(lithium) > engine.amount_tolerance_mol:
        raise RuntimeError(f"cycle {record.get('cycle_number')} exceeded lithium conservation tolerance")
    if not math.isfinite(pore) or abs(pore) > engine.volume_tolerance_m3:
        raise RuntimeError(f"cycle {record.get('cycle_number')} exceeded pore-volume conservation tolerance")
    dryout = record.get("dryout_observables") or {}
    if dryout.get("physical_state_valid") is False:
        raise RuntimeError(f"cycle {record.get('cycle_number')} reported invalid physical state")


def _check_rpt_batches(detail: Mapping[str, Any], engine: Any, expected_batches: int, expected_steps: int) -> None:
    batches = detail.get("batches") or []
    if (detail.get("full_rpt_protocol_complete") is not True or len(batches) != expected_batches
            or detail.get("completed_step_count") != expected_steps):
        raise RuntimeError("RPT400 did not complete the registered 38-batch / 144-step two-mode protocol")
    for batch in batches:
        if batch.get("accepted_for_continuation") is not True or batch.get("status") != "completed":
            raise RuntimeError("RPT400 contains a non-accepted batch")
        lithium = float(batch["whole_cell_lithium_balance_residual_mol"])
        pore = float(batch["boundary_update"]["diagnostics"]["physical_pore_volume_conservation_residual_m3"])
        if not math.isfinite(lithium) or abs(lithium) > engine.amount_tolerance_mol:
            raise RuntimeError("RPT400 exceeded lithium conservation tolerance")
        if not math.isfinite(pore) or abs(pore) > engine.volume_tolerance_m3:
            raise RuntimeError("RPT400 exceeded pore-volume conservation tolerance")
        if (batch.get("dryout_observables") or {}).get("physical_state_valid") is False:
            raise RuntimeError("RPT400 reported invalid physical state")


def _probe(engine: Any, cycle: int) -> dict[str, Any]:
    started = time.perf_counter()
    result = engine.probe_capacity(cycle_index=cycle)
    result["external_stage_wall_time_s"] = time.perf_counter() - started
    if (result.get("status") != "completed" or result.get("main_state_isolated") is not True
            or result.get("branch_state_isolated") is not True
            or not math.isfinite(float(result.get("capacity_ah", math.nan)))
            or float(result["capacity_ah"]) <= 0.0):
        raise RuntimeError(f"isolated 0.1C probe at cycle {cycle} failed")
    return result


def _terminal_event(record: Mapping[str, Any]) -> dict[str, Any]:
    steps = (record.get("forward") or {}).get("step_results") or []
    if not steps:
        return {"status": "unavailable"}
    step = steps[-1]
    return {key: step.get(key) for key in ("phase", "direction", "target", "actual_termination",
                                           "end_voltage_v", "end_current_a", "end_time_s",
                                           "event_completed")}


def _endpoint_values(record: Mapping[str, Any]) -> dict[str, Any]:
    values = ((record.get("dryout_observables") or {}).get("endpoint_values") or {})
    result = {}
    for key, seq in values.items():
        if isinstance(seq, list) and seq:
            result[key] = float(seq[-1])
    return result


def _rpt_relaxation_proxy(detail: Mapping[str, Any]) -> dict[str, Any]:
    rows = []
    for batch in detail.get("batches", []):
        steps = (batch.get("forward") or {}).get("step_results") or []
        pulse = next((s for s in steps if "pulse_2c_discharge" in str(s.get("phase", ""))), None)
        rest2 = next((s for s in steps if str(s.get("phase", "")).endswith("_rest2")), None)
        if pulse and rest2 and pulse.get("end_voltage_v") is not None and rest2.get("end_voltage_v") is not None:
            rows.append({
                "phase": pulse.get("phase"),
                "pulse_end_voltage_v": float(pulse["end_voltage_v"]),
                "rest2_end_voltage_v": float(rest2["end_voltage_v"]),
                "rest2_duration_s": rest2.get("actual_duration_s"),
                "rest2_minus_pulse_end_voltage_v": float(rest2["end_voltage_v"] - pulse["end_voltage_v"]),
                "rest2_event_completed": rest2.get("event_completed"),
            })
    values = [r["rest2_minus_pulse_end_voltage_v"] for r in rows]
    return {
        "definition": "terminal voltage after registered 20-minute rest2 minus voltage at end of 10-second 2C discharge pulse",
        "interpretation": "model-side relaxation proxy; not a source-matched observation and not a mechanism-specific recovery measurement",
        "n_pulse_rows": len(rows),
        "mean_v": float(np.mean(values)) if values else None,
        "median_v": float(np.median(values)) if values else None,
        "min_v": float(np.min(values)) if values else None,
        "max_v": float(np.max(values)) if values else None,
        "rows": rows,
    }


def _load_from_checkpoint(context: Mapping[str, Any], path: Path, actions: Sequence[str]):
    return context["engine_class"].from_counterfactual_checkpoint(
        path,
        expected_action_history=tuple(actions),
        **context["engine_kwargs"],
    )


def run_boundary(output_dir: Path) -> dict[str, Any]:
    from cccv_simulation.cccv_engine import _compact_rpt
    from cccv_simulation.endpoint_state import load_endpoint_checkpoint
    from cccv_simulation.rpt_protocol import load_nominal_rpt_method_contract, nominal_rpt_batch_plan
    from cccv_simulation.spatial_average import corrected_spatial_averages
    from cccv_simulation.twin_rollout import _internal_diagnostics

    if (output_dir / "run_report.json").exists():
        raise FileExistsError("run_report.json already exists; preserve this run and do not overwrite it")
    output_dir.mkdir(parents=True, exist_ok=True)
    source_context = None
    active_engine = None
    records_path = output_dir / "physical_records.jsonl"
    report: dict[str, Any] = {
        "created_at_utc": _utc_now(), "status": "running", "stage": "restore_60492_rpt300",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
        "slurm_job_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "slurm_job_node_list": os.environ.get("SLURM_JOB_NODELIST"),
        "source_checkpoint_job_id": 60492,
        "source_checkpoint": str(_results_root() / SOURCE_60492 / "rpt_300/endpoint_checkpoint.json"),
        "new_cells": [8], "validation_test48_read": False,
        "action_plan": {"shared_prefix": {"H": [301, 350], "D": [351, 400]},
                        "branch_actions": {"rpt_treatment": "full RPT400 then D401",
                                           "no_rpt_control": "skip RPT400 then D401"}},
        "arms": {}, "stages": {}, "last_accepted_cycle": 300,
        "status_claims": {"parameter_truth_available": False, "verdict_emitted": False,
                          "release_ready": False, "exact_waveform_match": False,
                          "real_cell_policy_ranking_verified": False},
    }
    started_job = time.perf_counter()

    def persist() -> None:
        report["updated_at_utc"] = _utc_now()
        _write_json(output_dir / "run_report.json", report)

    def alarm(signum, _frame):
        raise InterruptedError(f"Slurm termination signal {signum}; saving last accepted native state")

    signal.signal(signal.SIGUSR1, alarm)
    signal.signal(signal.SIGTERM, alarm)
    persist()
    try:
        results_root, data_root = _results_root(), _data_root()
        context = _load_cell8_context(results_root, data_root)
        source_context = context
        active_engine = context["source_engine"]
        source_state = active_engine.state
        action_history = list(context["source_action_history"])
        prefix_started = time.perf_counter()
        prefix_start_model_time = active_engine.model_time_s
        prefix_records = []
        output_dir.mkdir(parents=True, exist_ok=True)
        with corrected_spatial_averages(), records_path.open("x", encoding="utf-8") as record_log:
            for cycle in range(301, 401):
                code = "H" if cycle <= 350 else "D"
                stage_started = time.perf_counter()
                record = active_engine.run_cycle(cycle, explicit_protocol_code=code)
                record["external_stage_wall_time_s"] = time.perf_counter() - stage_started
                _check_cycle(record, active_engine)
                net = _one_c_capacity_ah(record)
                record["accepted_1c_net_discharge_ah"] = net
                record_log.write(json.dumps(_jsonable(record), ensure_ascii=False, allow_nan=False) + "\n")
                record_log.flush()
                prefix_records.append(record)
                action_history.append(code)
                report["last_accepted_cycle"] = active_engine.last_accepted_cycle
                report["stages"].setdefault("shared_prefix", {"start_cycle": 301, "last_cycle": 300,
                                                                  "H_cycles": 0, "D_cycles": 0,
                                                                  "wall_time_s_by_action": {"H": 0.0, "D": 0.0},
                                                                  "model_time_s_by_action": {"H": 0.0, "D": 0.0}})
                prefix_row = report["stages"]["shared_prefix"]
                prefix_row["last_cycle"] = cycle
                prefix_row["H_cycles" if code == "H" else "D_cycles"] += 1
                prefix_row["wall_time_s_by_action"][code] += record["external_stage_wall_time_s"]
                prefix_row["model_time_s_by_action"][code] += float(record.get("completed_model_time_s") or 0.0)
                report["last_accepted_1c_capacity_ah"] = net
                persist()
            prefix_wall = time.perf_counter() - prefix_started
            report["stages"]["shared_prefix"].update(
                total_external_wall_time_s=prefix_wall,
                cumulative_model_time_delta_s=active_engine.model_time_s - prefix_start_model_time,
            )
            q400 = float(prefix_records[-1]["accepted_1c_net_discharge_ah"])
            if active_engine.last_accepted_cycle != 400 or active_engine.state is source_state:
                raise RuntimeError("shared precursor did not advance to a new cycle400 native state")

            pre_snapshot = _save_state_snapshot(active_engine, output_dir / "pre_rpt400_state",
                                                "rpt400_not_started_after_d400", "pre_rpt_native_snapshot")
            report["pre_rpt400_snapshot"] = {
                "metadata_path": str(pre_snapshot),
                "state_kind": "diagnostic pre-RPT native snapshot; full_rpt_protocol_complete=false",
                "last_action": "D400", "terminal_event": _terminal_event(prefix_records[-1]),
                "model_time_s": active_engine.model_time_s,
                "local_state_variables": _potential_summaries(active_engine.state),
            }
            persist()

            pre_probe = _probe(active_engine, 400)
            report["stages"]["pre_rpt_0p1c_probe_wall_time_s"] = pre_probe["external_stage_wall_time_s"]
            _write_json(output_dir / "isolated_probes.json", {"pre_rpt400": pre_probe})
            persist()

            rpt_engine = active_engine.fork_counterfactual(protocol_code="D")
            control_engine = _build_no_rpt_research_engine(context, load_endpoint_checkpoint(pre_snapshot), action_history)
            if rpt_engine.state is control_engine.state:
                raise RuntimeError("RPT and no-RPT arms did not receive isolated native states")
            state_match = _native_states_match(rpt_engine.state, control_engine.state)
            if state_match is False:
                raise RuntimeError("RPT and no-RPT initial state vectors differ")
            pre_model_time = active_engine.model_time_s

            rpt_started = time.perf_counter()
            expected = nominal_rpt_batch_plan(400, context["reference"])
            rpt_result, rpt_checkpoint = rpt_engine.run_simulated_rpt(
                rpt_cycle=400,
                reference=context["reference"],
                method_contract=load_nominal_rpt_method_contract(),
                full_two_mode=True,
                checkpoint_dir=output_dir / "rpt_treatment_rpt400",
            )
            rpt_wall = time.perf_counter() - rpt_started
            rpt_detail = rpt_result.get("rpt", {})
            if rpt_result.get("status") != "completed" or not rpt_checkpoint:
                _write_json(output_dir / "rpt400_failed.json", {**rpt_result, "external_stage_wall_time_s": rpt_wall})
                raise RuntimeError(f"RPT400 failed or produced no checkpoint: {rpt_result.get('status')}")
            _check_rpt_batches(rpt_detail, rpt_engine, expected["batch_count"], expected["step_count"])
            _write_json(output_dir / "rpt400.json", {
                "status": rpt_result["status"], "rpt_cycle": 400,
                "external_stage_wall_time_s": rpt_wall,
                "model_time_delta_s": rpt_engine.model_time_s - pre_model_time,
                "checkpoint_path": rpt_checkpoint,
                "capacity_ah_by_rate": _rpt_capacity_ah(rpt_detail, 400),
                "physics": _rpt_physics_span(rpt_detail),
                "relaxation_proxy": _rpt_relaxation_proxy(rpt_detail),
                "terminal_event": _terminal_event(rpt_detail["batches"][-1]),
                "rpt": _compact_rpt(rpt_detail),
            })
            report["stages"]["rpt400_full_two_mode"] = {
                "wall_time_s": rpt_wall,
                "model_time_delta_s": rpt_engine.model_time_s - pre_model_time,
                "batches": len(rpt_detail.get("batches", [])),
                "steps": rpt_detail.get("completed_step_count"),
                "checkpoint_path": rpt_checkpoint,
            }
            report["arms"]["rpt_treatment"] = {
                "status": "rpt400_completed",
                "starting_state_equal_to_control": state_match,
                "starting_cycle": 400,
                "terminal_event": _terminal_event(rpt_detail["batches"][-1]),
                "pre_capacity_0p1c_ah": float(pre_probe["capacity_ah"]),
                "rpt_protocol_capacity_ah_by_rate": _rpt_capacity_ah(rpt_detail, 400),
                "physics_change_during_rpt": _rpt_physics_span(rpt_detail),
                "relaxation_proxy": _rpt_relaxation_proxy(rpt_detail),
            }
            persist()

            post_rpt_engine = _load_from_checkpoint(context, Path(rpt_checkpoint), action_history)
            active_engine = post_rpt_engine
            post_rpt_probe = _probe(post_rpt_engine, 400)
            _write_json(output_dir / "isolated_probes.json", {"pre_rpt400": pre_probe,
                        "post_rpt400_treatment": post_rpt_probe, "post_no_rpt_control": pre_probe})
            rpt_actions_started = time.perf_counter()
            rpt_d401 = post_rpt_engine.run_cycle(401, explicit_protocol_code="D")
            rpt_d401["external_stage_wall_time_s"] = time.perf_counter() - rpt_actions_started
            _check_cycle(rpt_d401, post_rpt_engine)
            rpt_q401 = _one_c_capacity_ah(rpt_d401)
            rpt_d401["accepted_1c_net_discharge_ah"] = rpt_q401
            report["last_accepted_cycle"] = post_rpt_engine.last_accepted_cycle
            record_log.write(json.dumps(_jsonable(rpt_d401), ensure_ascii=False, allow_nan=False) + "\n")
            record_log.flush()
            rpt_401_state = _save_state_snapshot(post_rpt_engine, output_dir / "rpt_d401_state",
                                                 "m_cycle_complete", "cycle_diagnostic_snapshot")

            control_probe = {**pre_probe, "external_stage_wall_time_s": 0.0, "reuses_pre_rpt_measurement": True}
            active_engine = control_engine
            control_actions_started = time.perf_counter()
            control_d401 = control_engine.run_cycle(401, explicit_protocol_code="D")
            control_d401["external_stage_wall_time_s"] = time.perf_counter() - control_actions_started
            _write_json(output_dir / "control_d401_attempt.json", control_d401)
            _check_cycle(control_d401, control_engine)
            control_q401 = _one_c_capacity_ah(control_d401)
            control_d401["accepted_1c_net_discharge_ah"] = control_q401
            report["last_accepted_cycle"] = control_engine.last_accepted_cycle
            record_log.write(json.dumps(_jsonable(control_d401), ensure_ascii=False, allow_nan=False) + "\n")
            record_log.flush()
            control_401_state = _save_state_snapshot(control_engine, output_dir / "no_rpt_d401_state",
                                                     "m_cycle_complete", "cycle_diagnostic_snapshot")
            _write_json(output_dir / "isolated_probes.json", {
                "pre_rpt400": pre_probe,
                "post_rpt400_treatment": post_rpt_probe,
                "post_no_rpt_control": control_probe,
            })

            post_rpt_delta = float(post_rpt_probe["capacity_ah"] - pre_probe["capacity_ah"])
            post_control_delta = float(control_probe["capacity_ah"] - pre_probe["capacity_ah"])
            rpt_j = 1000.0 * (rpt_q401 - q400)
            control_j = 1000.0 * (control_q401 - q400)
            report["arms"]["rpt_treatment"].update(
                post_capacity_0p1c_ah=float(post_rpt_probe["capacity_ah"]),
                post_capacity_change_from_pre_mAh=1000.0 * post_rpt_delta,
                q400_1c_ah=q400, q401_1c_ah=rpt_q401, J_q401_minus_q400_mAh=rpt_j,
                D401_terminal_event=_terminal_event(rpt_d401),
                D401_physics=_physical_span([rpt_d401]),
                D401_native_snapshot=str(rpt_401_state),
                terminal_local_state_variables=_potential_summaries(post_rpt_engine.state),
                post_rpt_model_time_s=post_rpt_engine.model_time_s,
            )
            report["arms"]["no_rpt_control"] = {
                "status": "no_rpt_then_D401_completed",
                "starting_state_equal_to_rpt_arm": state_match,
                "post_capacity_0p1c_ah": float(control_probe["capacity_ah"]),
                "post_capacity_change_from_pre_mAh": 1000.0 * post_control_delta,
                "q400_1c_ah": q400, "q401_1c_ah": control_q401,
                "J_q401_minus_q400_mAh": control_j,
                "D401_terminal_event": _terminal_event(control_d401),
                "D401_physics": _physical_span([control_d401]),
                "D401_native_snapshot": str(control_401_state),
                "terminal_local_state_variables": _potential_summaries(control_engine.state),
                "model_time_s": control_engine.model_time_s,
                "rpt_wait_matched": False,
            }
            report["comparison"] = {
                "same_action_boundary_J_difference_rpt_minus_no_rpt_mAh": rpt_j - control_j,
                "post_probe_capacity_difference_rpt_minus_no_rpt_mAh": 1000.0 * (
                    float(post_rpt_probe["capacity_ah"]) - float(control_probe["capacity_ah"])),
                "rpt_vs_no_rpt_model_time_gap_s": report["stages"]["rpt400_full_two_mode"]["model_time_delta_s"],
                "cumulative_model_time_gap_after_D401_s": post_rpt_engine.model_time_s - control_engine.model_time_s,
                "pre_boundary_Q400_shared_1c_ah": q400,
                "interpretation": "same native start and same D401 action; RPT elapsed time is unmatched; total RPT-treatment contrast only, with no single-mechanism attribution",
                "comparison_to_prior_observed_M_J_mAh": {
                    "historical_observed_60492_J_mAh": 21.338,
                    "directly_comparable": False,
                    "reason": "new boundary is RPT400 after H301-350/D351-400, whereas the observed +21.338 mAh is cell_8 M at RPT200-201",
                },
            }
            report["stages"]["post_rpt_probe_wall_time_s"] = post_rpt_probe["external_stage_wall_time_s"]
            report["stages"]["post_no_rpt_probe_wall_time_s"] = control_probe["external_stage_wall_time_s"]
            report["stages"]["rpt_d401_wall_time_s"] = rpt_d401["external_stage_wall_time_s"]
            report["stages"]["no_rpt_d401_wall_time_s"] = control_d401["external_stage_wall_time_s"]
            report["last_accepted_cycle"] = 401
            report["stages"]["job_external_wall_time_so_far_s"] = time.perf_counter() - started_job
            report["status"] = "completed"
            report["stage"] = "complete"
            report["completed_at_utc"] = _utc_now()
            report["internal_diagnostics"] = {
                "shared_prefix": _internal_diagnostics(active_engine, [{"cycle_records": prefix_records}]),
                "rpt_arm_d401": _internal_diagnostics(post_rpt_engine, [{"cycle_records": [rpt_d401]}]),
                "no_rpt_arm_d401": _internal_diagnostics(control_engine, [{"cycle_records": [control_d401]}]),
            }
            persist()
    except BaseException as exc:
        report["status"] = "failed"
        report["stage"] = report.get("stage", "unknown")
        report["failure"] = {"type": type(exc).__name__, "message": str(exc),
                             "traceback": traceback.format_exc(), "occurred_at_utc": _utc_now()}
        if active_engine is not None:
            report["last_accepted_cycle"] = active_engine.last_accepted_cycle
            try:
                last_path = _save_state_snapshot(active_engine, output_dir / "last_accepted_state",
                                                 "failed_run_last_accepted_cycle", "failed_run_last_accepted_snapshot")
                report["failure"]["last_accepted_native_snapshot"] = str(last_path)
            except Exception:
                report["failure"]["snapshot_error"] = traceback.format_exc()
        _write_json(output_dir / "failure.json", report["failure"])
        persist()
        raise
    finally:
        if active_engine is not None:
            report.setdefault("stages", {})["job_external_wall_time_s"] = time.perf_counter() - started_job
            report.setdefault("terminal_source_engine", {})["model_time_s"] = active_engine.model_time_s
            report.setdefault("terminal_source_engine", {})["last_accepted_cycle"] = active_engine.last_accepted_cycle
        persist()
    summary_path = output_dir / "rpt_boundary_summary.md"
    summary_path.write_text(_boundary_summary(report), encoding="utf-8")
    return report


def _boundary_summary(report: Mapping[str, Any]) -> str:
    arms = report.get("arms", {})
    treatment = arms.get("rpt_treatment", {})
    control = arms.get("no_rpt_control", {})
    comp = report.get("comparison", {})
    stages = report.get("stages", {})
    lines = [
        "# R4-B RPT 边界判别",
        "",
        f"状态：`{report.get('status')}`；作业：`{report.get('slurm_job_id') or 'not available'}`；来源为 cell_8 的 60492 post-RPT300 counterfactual checkpoint。",
        "",
        "共用前串为 H301–350、D351–400。到 D400 放电截止态后，以两个相互隔离的 native 分叉比较完整 0.1C+0.5C RPT400 与无 RPT 低位续接；两臂都测隔离 0.1C，并执行同一 D401。无 RPT 臂没有补等 RPT 时长，因此结果只描述整体处理差异。",
        "",
        "| 量 | 完整 RPT 臂 | 无 RPT 对照 |",
        "|---|---:|---:|",
        f"| pre-RPT 0.1C capacity (Ah) | {_format_num(treatment.get('pre_capacity_0p1c_ah'), 6)} | {_format_num(treatment.get('pre_capacity_0p1c_ah'), 6)} |",
        f"| post-treatment isolated 0.1C capacity (Ah) | {_format_num(treatment.get('post_capacity_0p1c_ah'), 6)} | {_format_num(control.get('post_capacity_0p1c_ah'), 6)} |",
        f"| post−pre probe change (mAh) | {_format_num(treatment.get('post_capacity_change_from_pre_mAh'))} | {_format_num(control.get('post_capacity_change_from_pre_mAh'))} |",
        f"| Q400 1C (Ah) | {_format_num(treatment.get('q400_1c_ah'), 6)} | {_format_num(control.get('q400_1c_ah'), 6)} |",
        f"| D401 Q401 1C (Ah) | {_format_num(treatment.get('q401_1c_ah'), 6)} | {_format_num(control.get('q401_1c_ah'), 6)} |",
        f"| same-action J=Q401−Q400 (mAh) | {_format_num(treatment.get('J_q401_minus_q400_mAh'))} | {_format_num(control.get('J_q401_minus_q400_mAh'))} |",
        "",
        f"RPT−control 的 J 差为 {_format_num(comp.get('same_action_boundary_J_difference_rpt_minus_no_rpt_mAh'))} mAh；post-probe 容量差为 {_format_num(comp.get('post_probe_capacity_difference_rpt_minus_no_rpt_mAh'))} mAh。两者检验的是同一模型在该固定前态下的处理效应，不等同于实芯反事实验证。历史实测 M 的 +21.338 mAh 来自 RPT200，不是本次 RPT400 的直接标签。",
        "",
        "## 时长与末态",
        "",
        f"H301–350 wall {_format_num(stages.get('shared_prefix', {}).get('wall_time_s_by_action', {}).get('H'), 1)} s；D351–400 wall {_format_num(stages.get('shared_prefix', {}).get('wall_time_s_by_action', {}).get('D'), 1)} s；完整 RPT400 wall {_format_num(stages.get('rpt400_full_two_mode', {}).get('wall_time_s'), 1)} s；两支 D401 wall {_format_num(stages.get('rpt_d401_wall_time_s'), 1)}/{_format_num(stages.get('no_rpt_d401_wall_time_s'), 1)} s。RPT 模型时间 {_format_num(comp.get('rpt_vs_no_rpt_model_time_gap_s'), 1)} s，对照未等待；D401 后累计模型时间差另记为 {_format_num(comp.get('cumulative_model_time_gap_after_D401_s'), 1)} s。",
        "",
        f"cycle400 结束与 0.5C RPT400 完成均位于放电截止端；末步电压、电流、事件、模型末态变量及 0.1C probes 原始报告分别在 `run_report.json`、`rpt400.json`、`isolated_probes.json`。如没有显式 SOC 变量，只报告放电截止事件，不把它转换成精确 SOC。RPT rest2−2C pulse 的电压变化按 34 个 SOC×倍率脉冲报告为模型松弛代理，不是机理或安全证明。",
        "",
        "## 物理量、守恒与运行限制",
        "",
        "逐周期及 RPT 批次保留 LLI、平面/裂纹 SEI、镀锂净变化（负值可代表模型净剥离）、死锂、负/正极 LAM、颗粒/电解液锂端点与增量、局部浓度、闭合残差、事件和逐阶段用时。只在确有模型变量时报告局部负极电位；变量缺失保持 unknown。",
        "",
        f"pre-RPT diagnostic snapshot：[`pre_rpt400_state/endpoint_checkpoint.json`](pre_rpt400_state/endpoint_checkpoint.json)。它的 `full_rpt_protocol_complete=false`，仅为分叉证据，不是名义续接 checkpoint。完整 RPT 输出 checkpoint：`{report.get('arms', {}).get('rpt_treatment', {}).get('checkpoint_path', 'not available')}`。",
        "",
        "允许结论：给定 cell_8 固定 11D/7D 与 H50+D50 前史，模型是否产生 RPT 相对无 RPT 的容量探针及 D401 J 差。不能单机理归因；若控制、事件、探针、内部量或守恒不完整，结果保留为失败/未知，不改冻结合同。",
        "",
    ]
    return "\n".join(lines)


def _load_no_rpt_control_context(base_output: Path) -> dict[str, Any]:
    from cccv_simulation.endpoint_state import load_endpoint_checkpoint

    results_root, data_root = _results_root(), _data_root()
    context = _load_cell8_context(results_root, data_root)
    pre_path = base_output / "pre_rpt400_state/endpoint_checkpoint.json"
    checkpoint = load_endpoint_checkpoint(pre_path)
    metadata = dict(checkpoint.metadata)
    provenance = dict(checkpoint.provenance)
    if (metadata.get("cell_id"), metadata.get("rpt_cycle"), provenance.get("completed_cycle"),
            provenance.get("completed_event"), provenance.get("full_rpt_protocol_complete")) != (
            8, 400, 400, "rpt400_not_started_after_d400", False):
        raise ValueError("saved source is not the accepted pre-RPT400 D400 native snapshot")
    if tuple(checkpoint.seven_d_log10_values) != tuple(context["engine_kwargs"]["candidate"].seven_d_log10_values):
        raise ValueError("pre-RPT400 snapshot 7D differs from the fixed candidate")
    records = _jsonl(base_output / "physical_records.jsonl")
    prefix = [r for r in records if 301 <= int(r.get("cycle_number", -1)) <= 400]
    if (len(prefix) != 100 or [int(r["cycle_number"]) for r in prefix] != list(range(301, 401))
            or any(r.get("status") != "completed" or r.get("accepted_for_continuation") is not True for r in prefix)):
        raise ValueError("saved shared prefix does not contain 100 accepted cycles 301-400")
    expected_prefix = ["H"] * 50 + ["D"] * 50
    if [str(r["protocol_code"]) for r in prefix] != expected_prefix:
        raise ValueError("saved shared prefix action sequence differs from H301-350/D351-400")
    history = list(context["source_action_history"]) + [str(r["protocol_code"]) for r in prefix]
    if len(history) != 300 or history[:200] != ["M"] * 200 or history[200:] != expected_prefix:
        raise ValueError("reconstructed no-RPT action history is inconsistent with saved cycle records")
    q400_records = [r for r in prefix if int(r["cycle_number"]) == 400]
    if len(q400_records) != 1:
        raise ValueError("shared prefix has no unique completed cycle400 D record")
    return {"context": context, "checkpoint": checkpoint, "metadata": metadata,
            "provenance": provenance, "pre_path": pre_path, "records": records,
            "prefix": prefix, "action_history": history,
            "q400_1c_ah": float(q400_records[0]["accepted_1c_net_discharge_ah"])}


def _build_no_rpt_research_engine(context: Mapping[str, Any], checkpoint: Any,
                                  action_history: Sequence[str]):
    """Adopt the verified pre-RPT snapshot in a single diagnostic D401 fork."""
    from cccv_simulation.rpt_protocol import cycle_step_list
    from cccv_simulation.wetted_domain_forward import JouleMj1WettedDomainForward

    class NoRPTD401Forward(JouleMj1WettedDomainForward):
        def run_m_cycle(self, *, cycle_number, starting_solution, starting_state_provenance,
                        cell_id, protocol_code, history_code, allow_counterfactual_transition=False,
                        continuous_action=None):
            provenance = starting_state_provenance
            if (
                (cell_id, cycle_number, protocol_code, history_code) != (8, 401, "D", "DMMHD")
                or allow_counterfactual_transition is not True or continuous_action is not None
                or starting_solution is not checkpoint.native_solution
                or provenance.get("completed_cycle") != 400
                or provenance.get("completed_event") != "rpt400_not_started_after_d400"
                or provenance.get("full_rpt_protocol_complete") is not False
                or provenance.get("no_rpt_control") is not True
            ):
                raise ValueError("research forward requires the verified cell_8 pre-RPT400 state and explicit D401")
            self._require_solution(starting_solution, "saved pre-RPT400 native solution")
            return self._run(
                key="r4b_no_rpt_d401", phase="ageing_cycle", cycle_number=401, protocol_code="D",
                specs=cycle_step_list("D"), starting_solution=starting_solution,
                starting_state_provenance=provenance,
                completion_provenance={
                    "cell_id": 8, "completed_cycle": 401, "completed_event": "m_cycle_complete",
                    "protocol_code": "D", "state_kind": "pybamm_solution", "is_counterfactual": True,
                    "source": "r4b_diagnostic_no_rpt_d401", "no_rpt_control": True,
                    "full_rpt_protocol_complete": False, "production_continuation_eligible": False,
                },
            )

    engine = context["source_engine"].fork_counterfactual(protocol_code="D")
    engine.boundary = checkpoint.boundary
    engine._pending_handoff = checkpoint.pending_handoff
    engine.mechanical_lam_increment_mol = float(checkpoint.mechanical_lam_increment_mol)
    engine._model_time_s = float(checkpoint.model_time_s)
    engine._state = checkpoint.native_solution
    provenance = dict(checkpoint.provenance)
    provenance.update(
        cell_id=8,
        completed_cycle=400,
        completed_event="rpt400_not_started_after_d400",
        rpt_cycle=400,
        full_rpt_protocol_complete=False,
        next_m_cycle=None,
        state_kind="pybamm_solution",
        protocol_code="D",
        incoming_protocol_code="D",
        protocol_mode="counterfactual_cccv",
        upstream_protocol_mode="counterfactual_cccv",
        is_counterfactual=True,
        nominal_history_matched=False,
        checkpoint_origin="counterfactual_no_rpt_research_snapshot",
        source="R4B_saved_pre_rpt400_native_snapshot",
        counterfactual_action_history=list(action_history),
        no_rpt_control=True,
        rpt_skipped_at_cycle=400,
        research_only=True,
        production_continuation_eligible=False,
    )
    engine._state_provenance = provenance
    engine.forward_factory = NoRPTD401Forward
    engine.sei_reference_thickness_m = float(checkpoint.sei_reference_thickness_m)
    engine._counterfactual_action_history = list(action_history)
    engine.provenance_validation = {
        "status": "research_only_no_rpt_control",
        "source_full_rpt_protocol_complete": False,
        "production_continuation_eligible": False,
        "coupled_forward": "registered D sequence with a research-only pre-RPT start",
    }
    engine.checkpoint_path = None
    return engine


def preflight_no_rpt_control(base_output: Path) -> dict[str, Any]:
    inputs = _load_no_rpt_control_context(base_output)
    engine = _build_no_rpt_research_engine(
        inputs["context"], inputs["checkpoint"], inputs["action_history"]
    )
    forward = engine._make_forward()
    forward._run = lambda **payload: [step["phase"] for step in payload["specs"]]
    phase_order = forward.run_m_cycle(
        cycle_number=401, starting_solution=engine.state, starting_state_provenance=engine.state_provenance,
        cell_id=8, protocol_code="D", history_code=engine.protocol_history, allow_counterfactual_transition=True,
    )
    report = {
        "created_at_utc": _utc_now(),
        "status": "passed",
        "simulation_executed": False,
        "source_snapshot": str(inputs["pre_path"]),
        "source_native_solution_loaded": engine.state is inputs["checkpoint"].native_solution,
        "last_accepted_cycle": engine.last_accepted_cycle,
        "next_action": "D401",
        "forward_phase_order_no_solve": phase_order,
        "cycle400_completed_event": engine.state_provenance["completed_event"],
        "full_rpt_protocol_complete": engine.state_provenance["full_rpt_protocol_complete"],
        "next_m_cycle_contract_field": engine.state_provenance["next_m_cycle"],
        "no_rpt_control_marker": engine.state_provenance["no_rpt_control"],
        "research_only": engine.state_provenance["research_only"],
        "production_continuation_eligible": engine.provenance_validation["production_continuation_eligible"],
        "reconstructed_action_history_length": len(inputs["action_history"]),
        "prefix_actions": {"M": 200, "H": 50, "D": 50},
        "q400_1c_ah": inputs["q400_1c_ah"],
        "candidate_7d_matches_saved_native_state": tuple(engine.log10_7d_parameters)
        == tuple(inputs["checkpoint"].seven_d_log10_values),
    }
    out = base_output / "no_rpt_control_coupled"
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "preflight.json", report)
    return report


def run_no_rpt_control(base_output: Path) -> dict[str, Any]:
    from cccv_simulation.endpoint_state import save_endpoint_checkpoint
    from cccv_simulation.spatial_average import corrected_spatial_averages

    out = base_output / "no_rpt_control_coupled"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run_report.json").exists():
        raise FileExistsError("no-RPT control report already exists; do not retry automatically")
    inputs = _load_no_rpt_control_context(base_output)
    engine = _build_no_rpt_research_engine(
        inputs["context"], inputs["checkpoint"], inputs["action_history"]
    )
    report = {
        "created_at_utc": _utc_now(), "status": "running", "stage": "control_D401",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "source_snapshot": str(inputs["pre_path"]),
        "source_checkpoint_full_rpt_complete": False,
        "explicit_no_rpt_control": True,
        "production_contract_changed": False,
        "action": {"cycle": 401, "protocol_code": "D"},
        "action_history_length_before_D401": len(inputs["action_history"]),
        "shared_q400_1c_ah": inputs["q400_1c_ah"],
        "last_accepted_cycle": 400,
    }
    _write_json(out / "run_report.json", report)
    try:
        started = time.perf_counter()
        with corrected_spatial_averages():
            record = engine.run_cycle(401, explicit_protocol_code="D")
        record["external_stage_wall_time_s"] = time.perf_counter() - started
        record["research_no_rpt_control"] = True
        record["full_rpt_protocol_complete_at_start"] = False
        record["rpt_skipped_at_cycle"] = 400
        # Persist the complete engine record, including its original traceback, before judging it.
        _write_json(out / "cycle401_control.json", record)
        if record.get("status") != "completed" or record.get("accepted_for_continuation") is not True:
            report.update(status="failed", stage="control_D401", failure_message=record.get("failure_message"),
                          failure_traceback=record.get("failure_traceback"), record_path=str(out / "cycle401_control.json"),
                          actual_wall_time_s=record["external_stage_wall_time_s"])
            _write_json(out / "failure.json", report)
            _write_json(out / "run_report.json", report)
            return report
        _check_cycle(record, engine)
        q401 = _one_c_capacity_ah(record)
        record["accepted_1c_net_discharge_ah"] = q401
        q400 = inputs["q400_1c_ah"]
        j_no_rpt = 1000.0 * (q401 - q400)
        prior_rows = _jsonl(base_output / "physical_records.jsonl")
        rpt_d401 = next(r for r in prior_rows if int(r.get("cycle_number", -1)) == 401)
        q401_rpt = float(rpt_d401["accepted_1c_net_discharge_ah"])
        j_rpt = 1000.0 * (q401_rpt - q400)
        provenance = dict(engine.state_provenance)
        provenance.update(
            no_rpt_control=True,
            research_only=True,
            production_continuation_eligible=False,
            full_rpt_protocol_complete=False,
            next_m_cycle=None,
            counterfactual_action_history=list(engine._counterfactual_action_history),
        )
        checkpoint = save_endpoint_checkpoint(out / "no_rpt_d401_state", {
            "cell_id": 8, "rpt_cycle": 401,
            "batch": {"kind": "no_rpt_control_diagnostic", "cell_id": 8, "cycle": 401},
            "provenance": provenance,
            "solution": engine.state,
            "boundary": engine.boundary,
            "handoff": engine._pending_handoff,
            "mechanical_lam_increment_mol": engine.mechanical_lam_increment_mol,
            "model_time_s": engine.model_time_s,
            "seven_d_log10_values": engine.log10_7d_parameters,
            "sei_reference_thickness_m": engine.sei_reference_thickness_m,
        })
        treatment = _load_from_checkpoint(
            inputs["context"], base_output / "rpt_treatment_rpt400/endpoint_checkpoint.json", inputs["action_history"],
        )
        pre_probe = json.loads((base_output / "isolated_probes.json").read_text())["pre_rpt400"]
        with corrected_spatial_averages():
            post_probe = _probe(treatment, 400)
        _write_json(out / "paired_0p1c_probes.json", {"shared_pre_rpt400": pre_probe, "post_rpt400": post_probe,
                    "post_skip400": pre_probe, "post_skip_reuses_identical_pre_state": True})
        score = {
            "shared_q400_1c_ah": q400,
            "rpt_arm_q401_1c_ah": q401_rpt,
            "no_rpt_arm_q401_1c_ah": q401,
            "rpt_arm_J_mAh": j_rpt,
            "no_rpt_arm_J_mAh": j_no_rpt,
            "rpt_minus_no_rpt_J_mAh": j_rpt - j_no_rpt,
            "same_pre_rpt_state": True,
            "same_D401_action": True,
            "rpt_elapsed_model_time_s": json.loads((base_output / "rpt400.json").read_text())
            ["model_time_delta_s"],
            "no_rpt_wait_s": 0.0,
            "time_matched": False,
            "post_rpt_minus_no_rpt_0p1c_mAh": 1000.0 * (post_probe["capacity_ah"] - pre_probe["capacity_ah"]),
            "rpt_arm_closure": {
                "lithium_residual_mol": rpt_d401.get("whole_cell_lithium_balance_residual_mol"),
                "pore_volume_residual_m3": ((rpt_d401.get("boundary_update") or {}).get("diagnostics") or {}).get(
                    "physical_pore_volume_conservation_residual_m3"),
            },
            "no_rpt_arm_closure": {
                "lithium_residual_mol": record.get("whole_cell_lithium_balance_residual_mol"),
                "pore_volume_residual_m3": ((record.get("boundary_update") or {}).get("diagnostics") or {}).get(
                    "physical_pore_volume_conservation_residual_m3"),
            },
            "no_rpt_cycle401_wall_time_s": record["external_stage_wall_time_s"],
            "no_rpt_native_snapshot": str(checkpoint),
            "interpretation": "model-only same-action RPT-versus-skip contrast; control elapsed time is unmatched and no real H/D counterfactual exists",
        }
        _write_json(out / "control_score.json", score)
        report.update(status="completed", stage="complete", cycle401_status="completed",
                      q401_1c_ah=q401, J_no_rpt_mAh=j_no_rpt,
                      J_rpt_mAh=j_rpt, J_rpt_minus_no_rpt_mAh=j_rpt-j_no_rpt,
                      actual_wall_time_s=record["external_stage_wall_time_s"],
                      cycle_record=str(out / "cycle401_control.json"),
                      native_snapshot=str(checkpoint))
        _write_json(out / "run_report.json", report)
        return report
    except BaseException as exc:
        report.update(status="failed", stage=report.get("stage", "control_D401"),
                      failure_type=type(exc).__name__, failure_message=str(exc),
                      failure_traceback=traceback.format_exc(), occurred_at_utc=_utc_now())
        _write_json(out / "failure.json", report)
        _write_json(out / "run_report.json", report)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--analyze", action="store_true", help="recompute archived curves and timing only")
    group.add_argument("--preflight", action="store_true", help="read and fork the 60492 checkpoint; no solve")
    group.add_argument("--run-boundary", action="store_true", help="run the registered CPU RPT boundary study")
    group.add_argument("--preflight-no-rpt-control", action="store_true",
                       help="load the saved pre-RPT400 diagnostic state and reconstruct explicit no-RPT provenance; no solve")
    group.add_argument("--run-no-rpt-control", action="store_true",
                       help="run only D401 from the saved pre-RPT400 native snapshot using the research no-RPT adapter")
    parser.add_argument("--output-dir", help="defaults to BETABATTERY_RESULTS_DIR/.../round4/physical_accuracy")
    args = parser.parse_args()
    out = _output_dir(args.output_dir)
    if args.analyze:
        out.mkdir(parents=True, exist_ok=True)
        report = analyze_archives(_results_root())
        _write_json(out / "archive_recomputation.json", report)
        (out / "archive_summary.md").write_text(_analysis_summary(report), encoding="utf-8")
        print(f"wrote {out / 'archive_recomputation.json'}")
        print(f"paired intervals={report['fifteen_interval_archive']['paired_intervals']}/15; paired J={report['fifteen_interval_archive']['paired_J_boundaries']}/15")
        print(f"60492 M J error={report['cell8_same_start_m_60492']['J_cycle201_minus_cycle200_mah']['simulated_minus_observed']:.3f} mAh")
        return
    if args.preflight:
        report = preflight(out)
        print(f"preflight={report['status']}; source=60492/RPT300; simulated={report['simulation_executed']}")
        return
    if args.preflight_no_rpt_control:
        report = preflight_no_rpt_control(out)
        print(f"no-rpt-preflight={report['status']}; cycle={report['last_accepted_cycle']}; next=D401; simulated=False")
        return
    if args.run_no_rpt_control:
        report = run_no_rpt_control(out)
        print(f"no-rpt-control={report['status']}; J_no_rpt_mAh={report.get('J_no_rpt_arm_mAh')}; job={report.get('slurm_job_id')}")
        if report.get("status") != "completed":
            raise SystemExit(1)
        return
    report = run_boundary(out)
    print(f"run={report['status']}; job={report.get('slurm_job_id')}; cycle={report.get('last_accepted_cycle')}")


if __name__ == "__main__":
    main()
