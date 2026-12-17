#!/usr/bin/env python3
"""Offline scorer for the preregistered Stage A coupled-pool development grid.

The manifest has one row per cell and parameter point. Each chain summary must
contain the needed 1C CC+CV cycle capacities; the fixed RPT starts below make
14 segment scores per point. This script never runs a solver.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

CELLS = (29, 48, 50, 55, 69, 79, 80)
SEGMENT_STARTS = {
    29: (200, 300), 48: (200, 300),
    50: (300, 400), 80: (300, 400),
    55: (200, 400), 69: (200, 400), 79: (200, 400),
}
ALPHAS = (0.02, 0.05, 0.10)
TAU_FS = (2.0, 4.0, 8.0)
TAU_S = 20.0
EXPECTED_SEGMENTS = 14
MANIFEST_FIELDS = ("cell_id", "alpha", "tau_f_h", "tau_s_h", "chain_summary")
RETENTION_PATH = Path(__file__).resolve().parents[1] / "data/LG_MJ1/raw/retention/Retention.csv"


def _number(value: Any) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("non-finite number")
    return result


def _same(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9)


def _cycle_inputs(starts: Iterable[int]) -> set[int]:
    required: set[int] = set()
    for r in starts:
        required.update((r, r + 1, r + 11, r + 20, r + 100))
    return required


def _read_retention(path: Path) -> tuple[dict[int, dict[int, float]], dict[str, Any]]:
    """Read only the seven registered cell columns and the cycle-label column."""
    required_by_cell = {cell: _cycle_inputs(SEGMENT_STARTS[cell]) for cell in CELLS}
    values: dict[int, dict[int, float]] = {cell: {} for cell in CELLS}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        cell_columns = {cell: header.index(str(cell)) for cell in CELLS}
        marker = next(rows)
        if not marker or marker[0].strip().upper() != "CYC":
            raise ValueError("Retention.csv second row must begin with CYC")
        required_cycles = set().union(*required_by_cell.values())
        for row in rows:
            if not row or not row[0].strip().isdigit():
                continue
            cycle = int(row[0])
            if cycle not in required_cycles:
                continue
            for cell in CELLS:
                if cycle not in required_by_cell[cell]:
                    continue
                raw = row[cell_columns[cell]].strip()
                if raw:
                    values[cell][cycle] = _number(raw)
    missing = {
        str(cell): sorted(required_by_cell[cell] - set(values[cell]))
        for cell in CELLS if required_by_cell[cell] - set(values[cell])
    }
    return values, {
        "path": str(path.resolve()),
        "registered_cells": list(CELLS),
        "required_scalar_count": sum(map(len, required_by_cell.values())),
        "present_scalar_count": sum(map(len, values.values())),
        "missing_scalar_count": sum(len(v) for v in missing.values()),
        "missing_cycles_by_cell": missing,
    }


def _metric(q: Mapping[int, float], r: int, n: int) -> float:
    # J uses r/r+1; E_n uses r+1, r+11, r+n, as preregistered.
    return 1000.0 * ((q[r + 1] - q[r + 11]) - (10.0 / (n - 1)) * (q[r + 1] - q[r + n]))


def _segment_metrics(q: Mapping[int, float], r: int) -> dict[str, float]:
    return {
        "J": 1000.0 * (q[r + 1] - q[r]),
        "E20": _metric(q, r, 20),
        "E100": _metric(q, r, 100),
    }


def _load_manifest(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    tasks: list[dict[str, Any]] = []
    errors: list[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or any(field not in reader.fieldnames for field in MANIFEST_FIELDS):
            raise ValueError(f"manifest must contain columns: {', '.join(MANIFEST_FIELDS)}")
        for line, row in enumerate(reader, start=2):
            try:
                task = {
                    "cell_id": int(row["cell_id"]),
                    "alpha": _number(row["alpha"]),
                    "tau_f_h": _number(row["tau_f_h"]),
                    "tau_s_h": _number(row["tau_s_h"]),
                    "chain_summary": row["chain_summary"].strip(),
                    "manifest_line": line,
                }
                if task["cell_id"] not in CELLS:
                    raise ValueError(f"cell_id {task['cell_id']} is outside the registered development set")
                point = (task["alpha"], task["tau_f_h"], task["tau_s_h"])
                if not (_same(point[0], 0.0) or _is_candidate(point)):
                    raise ValueError("parameter point is outside the registered grid/control")
                if _same(point[0], 0.0) and not _same(point[2], TAU_S):
                    raise ValueError("alpha=0 control must retain tau_s_h=20")
                if not task["chain_summary"]:
                    raise ValueError("empty chain_summary path")
                summary_path = Path(task["chain_summary"]).expanduser()
                if not summary_path.is_absolute():
                    summary_path = path.resolve().parent / summary_path
                task["summary_path"] = summary_path
                tasks.append(task)
            except (TypeError, ValueError, KeyError) as exc:
                errors.append(f"line {line}: {exc}")
    return tasks, errors


def _read_summary(task: Mapping[str, Any]) -> tuple[dict[int, float], str | None]:
    path: Path = task["summary_path"]
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {}, f"summary_unreadable:{type(exc).__name__}"
    if not isinstance(summary, Mapping):
        return {}, "summary_root_not_object"
    return _capacities_from_summary(summary, task)


def _point_key(task: Mapping[str, Any]) -> tuple[float, float, float]:
    return (float(task["alpha"]), float(task["tau_f_h"]), float(task["tau_s_h"]))


def _is_candidate(key: tuple[float, float, float]) -> bool:
    alpha, tau_f, tau_s = key
    return any(_same(alpha, a) for a in ALPHAS) and any(_same(tau_f, t) for t in TAU_FS) and _same(tau_s, TAU_S)


def _aggregate(
    tasks: list[dict[str, Any]],
    retention: Mapping[int, Mapping[int, float]],
    manifest_errors: list[str] | None = None,
) -> dict[str, Any]:
    grouped: dict[tuple[float, float, float], list[dict[str, Any]]] = {}
    for task in tasks:
        grouped.setdefault(_point_key(task), []).append(task)
    expected_points = [(a, t, TAU_S) for a, t in itertools.product(ALPHAS, TAU_FS)]
    baseline_keys = sorted(key for key in grouped if _same(key[0], 0.0))
    all_keys = expected_points + [key for key in baseline_keys if key not in expected_points]
    totals: list[dict[str, Any]] = []
    segment_details: dict[str, Any] = {}

    for key in all_keys:
        alpha, tau_f, tau_s = key
        group = grouped.get(key, [])
        by_cell: dict[int, list[dict[str, Any]]] = {}
        for task in group:
            by_cell.setdefault(int(task["cell_id"]), []).append(task)
        segments: list[dict[str, Any]] = []
        cell_errors: dict[int, dict[str, list[float]]] = {}
        for cell in CELLS:
            cell_tasks = by_cell.get(cell, [])
            task = cell_tasks[0] if len(cell_tasks) == 1 else None
            reason: str | None = None
            capacities: dict[int, float] = {}
            if len(cell_tasks) == 0:
                reason = "missing_manifest_task"
            elif len(cell_tasks) > 1:
                reason = "duplicate_manifest_task"
            else:
                task_key = _point_key(task)
                if not _is_candidate(task_key) and not _same(task_key[0], 0.0):
                    reason = "unregistered_parameter_point"
                else:
                    capacities, reason = _read_summary(task)
            for r in SEGMENT_STARTS[cell]:
                segment_reason = reason
                required = _cycle_inputs((r,))
                if segment_reason is None:
                    absent_sim = sorted(required - set(capacities))
                    absent_obs = sorted(required - set(retention[cell]))
                    if absent_sim:
                        segment_reason = "missing_or_invalid_1c_capacity_cycles:" + ",".join(map(str, absent_sim))
                    elif absent_obs:
                        segment_reason = "missing_retention_cycles:" + ",".join(map(str, absent_obs))
                item: dict[str, Any] = {"cell_id": cell, "rpt_start": r, "valid": segment_reason is None}
                if segment_reason is None:
                    obs = _segment_metrics(retention[cell], r)
                    sim = _segment_metrics(capacities, r)
                    err = {name: sim[name] - obs[name] for name in ("J", "E20", "E100")}
                    item.update({"observed_mah": obs, "simulated_mah": sim, "error_mah": err})
                    per_cell = cell_errors.setdefault(cell, {name: [] for name in ("J", "E20", "E100")})
                    for name in per_cell:
                        per_cell[name].append(err[name])
                else:
                    item["failure"] = segment_reason
                segments.append(item)

        complete = len(segments) == EXPECTED_SEGMENTS and all(s["valid"] for s in segments)
        score = None
        per_cell_mean_errors: dict[str, Any] = {}
        if complete:
            for cell in CELLS:
                per_cell_mean_errors[str(cell)] = {
                    name: sum(cell_errors[cell][name]) / len(cell_errors[cell][name])
                    for name in ("J", "E20", "E100")
                }
            score = sum(
                abs(per_cell_mean_errors[str(cell)]["J"]) / 10.0
                + abs(per_cell_mean_errors[str(cell)]["E20"]) / 3.0
                + abs(per_cell_mean_errors[str(cell)]["E100"]) / 5.0
                for cell in CELLS
            ) / len(CELLS)
        status_counts = {"valid": sum(s["valid"] for s in segments), "failed_or_missing": EXPECTED_SEGMENTS - sum(s["valid"] for s in segments)}
        entry = {
            "alpha": alpha, "tau_f_h": tau_f, "tau_s_h": tau_s,
            "segment_denominator": EXPECTED_SEGMENTS,
            "valid_segments": status_counts["valid"],
            "failed_or_missing_segments": status_counts["failed_or_missing"],
            "complete": complete,
            "selection_eligible": complete and alpha > 0.0 and _is_candidate(key),
            "score": score,
            "per_cell_mean_signed_errors_mah": per_cell_mean_errors if complete else None,
        }
        totals.append(entry)
        segment_details[f"alpha={alpha:g},tau_f_h={tau_f:g},tau_s_h={tau_s:g}"] = segments

    eligible = [row for row in totals if row["selection_eligible"]]
    eligible.sort(key=lambda row: (row["score"], row["alpha"], row["tau_f_h"], row["tau_s_h"]))
    return {
        "status": "scored" if eligible else "no_complete_candidate",
        "expected_parameter_points": 9,
        "expected_cells": list(CELLS),
        "segments_per_point": EXPECTED_SEGMENTS,
        "segment_starts_by_cell": {str(k): list(v) for k, v in SEGMENT_STARTS.items()},
        "points": totals,
        "alpha_zero_baselines": [row for row in totals if _same(row["alpha"], 0.0)],
        "best_candidate": eligible[0] if eligible else None,
        "complete_eligible_candidate_count": len(eligible),
        "manifest_errors": manifest_errors or [],
        "segment_ledger": segment_details,
    }


def _synthetic_summary(cell: int, alpha: float, tau_f: float) -> dict[str, Any]:
    cycles = []
    for cycle in range(101, 501):
        q = 3.4 - 0.0008 * (cycle - 100) + 0.0000004 * (cycle - 100) ** 2
        cycles.append({
            "cycle_number": cycle, "cc_capacity_ah": 0.7 * q,
            "cv_capacity_ah": 0.3 * q, "total_capacity_ah": q,
            "accepted_for_continuation": True, "physical_state_valid": True,
            "named_events_complete": True,
        })
    return {"status": "completed", "cell_id": cell, "alpha": alpha, "tau_f_h": tau_f,
            "tau_s_h": TAU_S, "cycles": cycles}


def _self_test() -> dict[str, Any]:
    synthetic_retention = {
        cell: {cycle: 3.3 - 0.0007 * cycle + 0.0000002 * cycle * cycle for cycle in _cycle_inputs(starts)}
        for cell, starts in SEGMENT_STARTS.items()
    }
    tasks: list[dict[str, Any]] = []
    for alpha, tau_f in itertools.product(ALPHAS, TAU_FS):
        for cell in CELLS:
            tasks.append({"cell_id": cell, "alpha": alpha, "tau_f_h": tau_f, "tau_s_h": TAU_S,
                          "summary_path": Path("<synthetic>"), "_synthetic": _synthetic_summary(cell, alpha, tau_f)})
    for cell in CELLS:
        tasks.append({"cell_id": cell, "alpha": 0.0, "tau_f_h": 4.0, "tau_s_h": TAU_S,
                      "summary_path": Path("<synthetic>"), "_synthetic": _synthetic_summary(cell, 0.0, 4.0)})

    # Use a temporary in-memory reader shim by materializing only a local test copy
    # of the summary resolver, keeping the production path behavior unchanged.
    original = _read_summary
    try:
        globals()["_read_summary"] = lambda task: _capacities_from_summary(task["_synthetic"], task)
        tied = _aggregate(tasks, synthetic_retention)
        best = tied["best_candidate"]
        if (best is None or best["alpha"] != 0.02 or best["tau_f_h"] != 2.0 or best["tau_s_h"] != 20.0):
            raise AssertionError("complete tie did not use alpha/tau_f/tau_s ascending order")
        if not all(row["complete"] for row in tied["alpha_zero_baselines"]):
            raise AssertionError("alpha=0 baseline was not complete")
        if any(row["selection_eligible"] for row in tied["alpha_zero_baselines"]):
            raise AssertionError("alpha=0 control entered candidate selection")

        # A missing cycle 500 invalidates only cell 50's r=400 segment: 13/14.
        damaged = [dict(task, _synthetic=dict(task["_synthetic"], cycles=list(task["_synthetic"]["cycles"]))) for task in tasks]
        task = next(t for t in damaged if t["cell_id"] == 50 and t["alpha"] == 0.02 and t["tau_f_h"] == 2.0)
        task["_synthetic"]["cycles"] = [r for r in task["_synthetic"]["cycles"] if r["cycle_number"] != 500]
        partial = _aggregate(damaged, synthetic_retention)
        p = next(row for row in partial["points"] if row["alpha"] == 0.02 and row["tau_f_h"] == 2.0)
        if p["valid_segments"] != 13 or p["segment_denominator"] != 14 or p["selection_eligible"]:
            raise AssertionError("missing segment did not preserve the 14-segment denominator")

        # Missing one whole cell task leaves its two segments in the denominator.
        missing_task = [t for t in tasks if not (t["cell_id"] == 29 and t["alpha"] == 0.02 and t["tau_f_h"] == 4.0)]
        missing = _aggregate(missing_task, synthetic_retention)
        m = next(row for row in missing["points"] if row["alpha"] == 0.02 and row["tau_f_h"] == 4.0)
        if m["valid_segments"] != 12 or m["segment_denominator"] != 14 or m["selection_eligible"]:
            raise AssertionError("missing task did not preserve the 14-segment denominator")

        # Cell 48 data assigned to cell 29 is rejected as an ownership error.
        wrong = [dict(task, _synthetic=dict(task["_synthetic"])) for task in tasks]
        task = next(t for t in wrong if t["cell_id"] == 29 and t["alpha"] == 0.02 and t["tau_f_h"] == 8.0)
        task["_synthetic"]["cell_id"] = 48
        ownership = _aggregate(wrong, synthetic_retention)
        o = next(row for row in ownership["points"] if row["alpha"] == 0.02 and row["tau_f_h"] == 8.0)
        failures = ownership["segment_ledger"]["alpha=0.02,tau_f_h=8,tau_s_h=20"]
        if o["valid_segments"] != 12 or any(s.get("failure") != "cell_ownership_mismatch" for s in failures if s["cell_id"] == 29):
            raise AssertionError("wrong cell ownership was not rejected")
    finally:
        globals()["_read_summary"] = original
    return {
        "status": "passed",
        "all_complete_tie_best": {"alpha": best["alpha"], "tau_f_h": best["tau_f_h"], "tau_s_h": best["tau_s_h"]},
        "alpha_zero_baseline_count": len(tied["alpha_zero_baselines"]),
        "missing_segment": {"valid": p["valid_segments"], "denominator": p["segment_denominator"], "eligible": p["selection_eligible"]},
        "missing_task": {"valid": m["valid_segments"], "denominator": m["segment_denominator"], "eligible": m["selection_eligible"]},
        "wrong_cell_ownership": {"valid": o["valid_segments"], "denominator": o["segment_denominator"], "eligible": o["selection_eligible"], "failure": "cell_ownership_mismatch"},
    }


def _capacities_from_summary(summary: Mapping[str, Any], task: Mapping[str, Any]) -> tuple[dict[int, float], str | None]:
    if summary.get("status") != "completed":
        return {}, f"chain_status:{summary.get('status', 'missing')}"
    try:
        if int(summary["cell_id"]) != task["cell_id"]:
            return {}, "cell_ownership_mismatch"
        for key in ("alpha", "tau_f_h", "tau_s_h"):
            if not _same(_number(summary[key]), float(task[key])):
                return {}, f"parameter_mismatch:{key}"
    except (KeyError, TypeError, ValueError):
        return {}, "missing_or_invalid_identity_fields"

    rows = summary.get("cycles")
    if not isinstance(rows, list):
        return {}, "missing_cycles_array"
    cycle_rows: dict[int, Mapping[str, Any]] = {}
    for row in rows:
        try:
            cycle = int(row["cycle_number"])
        except (KeyError, TypeError, ValueError):
            continue
        if cycle in cycle_rows:
            return {}, f"duplicate_cycle:{cycle}"
        cycle_rows[cycle] = row

    required = _cycle_inputs(SEGMENT_STARTS[task["cell_id"]])
    capacities: dict[int, float] = {}
    for cycle in required:
        row = cycle_rows.get(cycle)
        if row is None:
            continue
        if row.get("accepted_for_continuation") is not True or row.get("physical_state_valid") is not True or row.get("named_events_complete") is not True:
            continue
        try:
            cc = _number(row["cc_capacity_ah"])
            cv = _number(row["cv_capacity_ah"])
            total = _number(row["total_capacity_ah"])
            if not math.isclose(cc + cv, total, rel_tol=0.0, abs_tol=1e-9):
                continue
            capacities[cycle] = total
        except (KeyError, TypeError, ValueError):
            continue
    return capacities, None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="run synthetic scoring-contract checks")
    mode.add_argument("--check-retention-only", action="store_true", help="check required scalar completeness without scoring")
    mode.add_argument("--manifest", type=Path, help="CSV task manifest; produces offline candidate scores")
    parser.add_argument("--retention", type=Path, default=RETENTION_PATH)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.self_test:
        print(json.dumps(_self_test(), ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    retention, completeness = _read_retention(args.retention)
    if args.check_retention_only:
        print(json.dumps({"status": "complete" if completeness["missing_scalar_count"] == 0 else "incomplete", **completeness}, ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if completeness["missing_scalar_count"] == 0 else 2
    tasks, errors = _load_manifest(args.manifest)
    report = _aggregate(tasks, retention, errors)
    report["retention_completeness"] = completeness
    if completeness["missing_scalar_count"]:
        report["status"] = "blocked_missing_retention_scalars"
        report["best_candidate"] = None
        for point in report["points"]:
            point["selection_eligible"] = False
            point["score"] = None
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["best_candidate"] is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
