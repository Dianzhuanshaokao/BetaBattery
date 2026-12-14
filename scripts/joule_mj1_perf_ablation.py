#!/usr/bin/env python3
"""Paired single-variable runtime-cache ablation for Issue #36 Round 2."""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from typing import Any, Mapping, Sequence

import numpy as np

from cccv_simulation.perf_profiler import RuntimeProfiler


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR_DEFAULT = Path(os.environ.get("BETABATTERY_DATA_DIR", REPO_ROOT / "data")).expanduser().resolve()
RESULTS_DIR_DEFAULT = Path("/home/zxsun/BetaBattery/results")
OUTPUT_DIR_DEFAULT = RESULTS_DIR_DEFAULT / "CCCV/issue36_perf/round2_ablation"
STAGING_DIR_DEFAULT = RESULTS_DIR_DEFAULT / "CCCV/issue36_perf/.staging_round2_ablation"
SLURM_LOG_DIR = Path("/home/zxsun/BetaBattery/slurm_logs")
ARM_SWITCHES = {
    "baseline": (False, False),
    "only_step_runtime_reuse": (True, False),
    "step_runtime_plus_audit_reuse": (True, True),
}
TOLERANCES = {
    "step_time_s": 1e-3,
    "rpt_model_time_s": 1e-2,
    "capacity_ah": 1e-6,
    "voltage_v": 1e-5,
    "lli_lam_percentage_points": 1e-5,
    "lithium_pool_mol": 1e-11,
    "lithium_closure_mol": 1e-12,
    "pore_volume_m3": 1e-15,
    "wetted_ratio": 1e-9,
    "native_coordinate_abs": 1e-9,
    "native_coordinate_rel": 1e-7,
    "action_ranking_tie_ah": 2e-6,
    "phase_reconciliation_fraction": 0.02,
}
PHYSICAL_STEP_FIELDS = (
    "control",
    "direction",
    "c_rate",
    "voltage_v",
    "until_voltage_v",
    "until_current_c_rate",
    "termination_kind",
    "duration_s",
)
_ACTIVE_CAPTURE: dict[str, Any] | None = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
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
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    return str(value)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending.{os.getpid()}")
    pending.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(pending, path)


def _runtime_environment() -> dict[str, Any]:
    affinity = None
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = sorted(os.sched_getaffinity(0))
        except OSError:
            pass
    return {
        "pid": os.getpid(),
        "node_name": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cpu_affinity": affinity,
        "thread_env": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        },
        "git_commit_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip(),
        "versions": {
            "python": platform.python_version(),
            "pybamm": importlib.metadata.version("pybamm"),
            "pybammsolvers": importlib.metadata.version("pybammsolvers"),
            "casadi": importlib.metadata.version("casadi"),
            "numpy": importlib.metadata.version("numpy"),
        },
    }


def _benchmark_module():
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import joule_mj1_perf_benchmark as benchmark

    return benchmark


def _engine_module():
    import cccv_simulation.cccv_engine as module

    return module


def _forward_module():
    import cccv_simulation.wetted_domain_forward as module

    return module


def _native_state_record(solution: Any) -> dict[str, Any]:
    if solution is None or not getattr(solution, "all_models", None):
        return {"available": False}
    model = solution.all_models[-1]
    native = np.asarray(solution.all_ys[-1][:, -1], dtype=np.float64).reshape(-1)
    fields = []
    for variable, slices in getattr(model, "y_slices", {}).items():
        ranges = []
        for state_slice in slices:
            ranges.append([int(state_slice.start or 0), int(state_slice.stop)])
        try:
            scale = np.asarray(variable.scale.evaluate(), dtype=np.float64).reshape(-1).tolist()
        except Exception:
            scale = None
        try:
            reference = np.asarray(variable.reference.evaluate(), dtype=np.float64).reshape(-1).tolist()
        except Exception:
            reference = None
        fields.append({
            "name": getattr(variable, "name", None),
            "domain": list(getattr(variable, "domain", ()) or ()),
            "ranges": ranges,
            "shape": [stop - start for start, stop in ranges],
            "scale": scale,
            "reference": reference,
        })
    fields.sort(key=lambda item: (str(item["name"]), item["ranges"]))
    try:
        inputs = _jsonable(solution.all_inputs[-1])
    except (AttributeError, IndexError, TypeError):
        inputs = {}
    return {
        "available": True,
        "native_vector": native.tolist(),
        "native_vector_shape": list(native.shape),
        "native_fields": fields,
        "time_s": float(solution.t[-1]),
        "inputs": inputs,
    }


def _state_observables(solution: Any) -> dict[str, Any]:
    if solution is None:
        return {}
    names = (
        "Terminal voltage [V]",
        "Total lithium in electrolyte [mol]",
        "X-averaged negative particle concentration [mol.m-3]",
        "X-averaged positive particle concentration [mol.m-3]",
        "Total lithium lost [mol]",
        "X-averaged negative electrode active material volume fraction",
        "X-averaged positive electrode active material volume fraction",
    )
    result = {}
    for name in names:
        try:
            entries = np.asarray(solution[name].entries, dtype=np.float64)
            result[name] = {
                "first": float(entries.reshape(-1)[0]),
                "last": float(entries.reshape(-1)[-1]),
                "shape": list(entries.shape),
            }
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return result


def _audit_coverage_for_cycle(record: Mapping[str, Any]) -> bool:
    forward = record.get("forward") or {}
    audits = forward.get("negative_jtot_atol_audit") or []
    steps = forward.get("step_results") or []
    if len(audits) != len(steps) or not steps:
        return False
    for index, (audit, step) in enumerate(zip(audits, steps, strict=True)):
        if (
            audit.get("step_index") != index
            or audit.get("phase") != step.get("phase")
            or not audit.get("run_key")
            or audit.get("negative_jtot_atol_a_m2") != 1e-10
            or audit.get("applied_before_solver_setup") is not True
            or any(abs(float(value) - 1e-12) > 0.0 for value in audit.get("cv_current_atol_values", ()))
        ):
            return False
    return True


def _audit_coverage_for_batch(batch: Mapping[str, Any]) -> bool:
    forward = batch.get("forward") or {}
    audits = batch.get("negative_jtot_atol_audit") or []
    steps = forward.get("step_results") or []
    if len(audits) != len(steps) or not steps:
        return False
    for index, (audit, step) in enumerate(zip(audits, steps, strict=True)):
        if (
            audit.get("step_index") != index
            or audit.get("phase") != step.get("phase")
            or not audit.get("run_key")
            or audit.get("negative_jtot_atol_a_m2") != 1e-10
            or audit.get("applied_before_solver_setup") is not True
            or any(abs(float(value) - 1e-12) > 0.0 for value in audit.get("cv_current_atol_values", ()))
        ):
            return False
    return True


def _expected_rpt_cache_lookup_counts(rpt_result: Mapping[str, Any]) -> tuple[int, int]:
    unique_physical_steps = set()
    lookup_count = 0
    for attempt in rpt_result.get("batches", ()):
        batch = attempt.get("batch") or {}
        batch_keys = {
            tuple(_jsonable(step.get(name)) for name in PHYSICAL_STEP_FIELDS)
            for step in batch.get("steps", ())
        }
        lookup_count += len(batch_keys)
        unique_physical_steps.update(batch_keys)
    misses = len(unique_physical_steps)
    return misses, lookup_count - misses


def _initial_total_lithium(boundary: Any, handoff: Any, mechanical_lam: float) -> float:
    return float(
        sum(asdict(handoff.target_solid_lithium).values())
        + sum(asdict(boundary.dry_solid_increment).values())
        + boundary.local.jelly_roll_lithium_mol
        + boundary.local.reservoir_lithium_mol
        + mechanical_lam
    )


def _lli_lam_percentage_points(
    solution: Any, *, initial_total_lithium_mol: float
) -> dict[str, float]:
    if solution is None:
        return {}
    if not math.isfinite(initial_total_lithium_mol) or initial_total_lithium_mol <= 0:
        raise ValueError("percentage-point derivation requires positive initial cell lithium")
    result: dict[str, float] = {}
    try:
        total_lost = np.asarray(solution["Total lithium lost [mol]"].entries, dtype=np.float64).reshape(-1)
        result["lli_pp"] = float(100.0 * (total_lost[-1] - total_lost[0]) / initial_total_lithium_mol)
    except (KeyError, TypeError, ValueError, AttributeError):
        pass
    for prefix, name in (
        ("negative_lam_pp", "X-averaged negative electrode active material volume fraction"),
        ("positive_lam_pp", "X-averaged positive electrode active material volume fraction"),
    ):
        try:
            values = np.asarray(solution[name].entries, dtype=np.float64).reshape(-1)
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        if values.size and math.isfinite(float(values[0])) and values[0] > 0:
            result[prefix] = float(100.0 * (values[0] - values[-1]) / values[0])
    return result


def _compact_cycle_record(record: Mapping[str, Any]) -> dict[str, Any]:
    return _jsonable(record)


def _compact_rpt_result(result: Mapping[str, Any]) -> dict[str, Any]:
    batches = []
    for item in result.get("batches", ()):
        if not isinstance(item, Mapping):
            continue
        batches.append({
            "batch": _jsonable(item.get("batch")),
            "status": item.get("status"),
            "accepted_for_continuation": item.get("accepted_for_continuation"),
            "forward": _jsonable(item.get("forward")),
            "dryout_observables": _jsonable(item.get("dryout_observables")),
            "boundary_update": _jsonable(item.get("boundary_update")),
            "whole_cell_lithium_balance_residual_mol": item.get(
                "whole_cell_lithium_balance_residual_mol"
            ),
            "mechanical_lam_increment_mol": item.get("mechanical_lam_increment_mol"),
            "negative_jtot_atol_audit": _jsonable(item.get("negative_jtot_atol_audit", [])),
        })
    return {
        "status": result.get("status"),
        "rpt_cycle": result.get("rpt_cycle"),
        "completed_step_count": result.get("completed_step_count"),
        "accepted_batch_count": result.get("accepted_batch_count"),
        "completed_model_time_s": result.get("completed_model_time_s"),
        "full_rpt_protocol_complete": result.get("full_rpt_protocol_complete"),
        "batches": batches,
        "final_boundary": _jsonable(result.get("final_boundary")),
        "final_handoff": _jsonable(result.get("final_handoff")),
        "mechanical_lam_increment_mol": result.get("mechanical_lam_increment_mol"),
        "continuation_state_provenance": _jsonable(result.get("continuation_state_provenance")),
    }


def _finite_float(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) and math.isfinite(float(value))


def _common_grid_max_diff(x_a: Sequence[float], y_a: Sequence[float], x_b: Sequence[float], y_b: Sequence[float]) -> float | None:
    xa, ya = np.asarray(x_a, dtype=np.float64).reshape(-1), np.asarray(y_a, dtype=np.float64).reshape(-1)
    xb, yb = np.asarray(x_b, dtype=np.float64).reshape(-1), np.asarray(y_b, dtype=np.float64).reshape(-1)
    if min(xa.size, ya.size, xb.size, yb.size) < 2:
        return None
    lo, hi = max(float(np.min(xa)), float(np.min(xb))), min(float(np.max(xa)), float(np.max(xb)))
    if not math.isfinite(lo + hi) or hi <= lo:
        return None
    common = np.unique(np.concatenate((xa[(xa >= lo) & (xa <= hi)], xb[(xb >= lo) & (xb <= hi)])))
    if common.size < 2:
        common = np.linspace(lo, hi, 2)
    xa_order = np.argsort(xa)
    xb_order = np.argsort(xb)
    xa_sorted, ya_sorted = xa[xa_order], ya[xa_order]
    xb_sorted, yb_sorted = xb[xb_order], yb[xb_order]
    xa_unique, ia = np.unique(xa_sorted, return_index=True)
    xb_unique, ib = np.unique(xb_sorted, return_index=True)
    if min(xa_unique.size, xb_unique.size) < 2:
        return None
    diff = np.interp(common, xa_unique, ya_sorted[ia]) - np.interp(common, xb_unique, yb_sorted[ib])
    return float(np.max(np.abs(diff)))


def _compare_step_signals(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    if left.get("phase") != right.get("phase") or left.get("actual_termination") != right.get("actual_termination"):
        return {"passed": False, "reason": "step identity or termination differs"}
    start_diff = abs(float(left.get("start_time_s", 0.0)) - float(right.get("start_time_s", 0.0)))
    end_diff = abs(float(left.get("end_time_s", 0.0)) - float(right.get("end_time_s", 0.0)))
    time_diff = max(start_diff, end_diff)
    q_a = left.get("discharge_capacity_ah") or []
    q_b = right.get("discharge_capacity_ah") or []
    v_a = left.get("terminal_voltage_v") or []
    v_b = right.get("terminal_voltage_v") or []
    t_a = left.get("time_s") or []
    t_b = right.get("time_s") or []
    cap_a = left.get("discharge_capacity_change_ah")
    cap_b = right.get("discharge_capacity_change_ah")
    cap_diff = abs(float(cap_a) - float(cap_b)) if _finite_float(cap_a) and _finite_float(cap_b) else 0.0
    voltage_diff = None
    if left.get("direction") == "discharge" and len(q_a) > 1 and len(q_b) > 1:
        qa = np.asarray(q_a, dtype=np.float64)
        qb = np.asarray(q_b, dtype=np.float64)
        voltage_diff = _common_grid_max_diff(qa - qa[0], v_a, qb - qb[0], v_b)
    return {
        "passed": (
            time_diff <= TOLERANCES["step_time_s"]
            and cap_diff <= TOLERANCES["capacity_ah"]
            and (voltage_diff is None or voltage_diff <= TOLERANCES["voltage_v"])
        ),
        "start_time_abs_diff_s": start_diff,
        "end_time_abs_diff_s": end_diff,
        "capacity_abs_diff_ah": cap_diff,
        "discharge_voltage_max_abs_diff_v": voltage_diff,
    }


def _recursive_physics_diffs(left: Any, right: Any, path: str = "") -> list[dict[str, Any]]:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        diffs = []
        for key in sorted(set(left) & set(right), key=str):
            diffs.extend(_recursive_physics_diffs(left[key], right[key], f"{path}.{key}" if path else str(key)))
        return diffs
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return [{"path": path, "passed": False, "reason": "array lengths differ"}]
        diffs = []
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            diffs.extend(_recursive_physics_diffs(a, b, f"{path}[{index}]"))
        return diffs
    if not (_finite_float(left) and _finite_float(right)):
        return []
    key = path.lower()
    delta = abs(float(left) - float(right))
    if "residual" in key and "mol" in key:
        tolerance = TOLERANCES["lithium_closure_mol"]
    elif "time" in key or key.endswith("_s"):
        tolerance = TOLERANCES["step_time_s"]
    elif "mol" in key or "lithium" in key:
        tolerance = TOLERANCES["lithium_pool_mol"]
    elif "m3" in key or "pore_volume" in key or "volume" in key:
        tolerance = TOLERANCES["pore_volume_m3"]
    elif "fraction" in key or "porosity" in key or "wetted" in key:
        tolerance = TOLERANCES["wetted_ratio"]
    else:
        tolerance = 0.0
    return [{"path": path, "abs_diff": delta, "tolerance": tolerance, "passed": delta <= tolerance}]


def _residual_gates(value: Any, path: str = "") -> list[dict[str, Any]]:
    if isinstance(value, Mapping):
        gates = []
        for key, item in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            gates.extend(_residual_gates(item, child_path))
        return gates
    if isinstance(value, (list, tuple)):
        gates = []
        for index, item in enumerate(value):
            gates.extend(_residual_gates(item, f"{path}[{index}]"))
        return gates
    if not _finite_float(value) or "residual" not in path.lower():
        return []
    lower = path.lower()
    if lower.endswith("inventory_vs_total_lost_residual"):
        # PyBaMM's non-LAM-adjusted diagnostic (paired diff is checked separately in
        # ledger_numeric_diffs <= 1e-11 mol); whole-cell closure uses
        # whole_cell_lithium_balance_residual_mol and inventory_vs_side_reactions_plus_lam_residual.
        return []
    if "mol" in lower or "lithium" in lower:
        tolerance = TOLERANCES["lithium_closure_mol"]
    elif "m3" in lower or "volume" in lower:
        tolerance = TOLERANCES["pore_volume_m3"]
    else:
        return []
    magnitude = abs(float(value))
    return [{"path": path, "magnitude": magnitude, "tolerance": tolerance, "passed": magnitude <= tolerance}]


def _compare_cycle_records(left: Mapping[str, Any], right: Mapping[str, Any], *, label: str) -> dict[str, Any]:
    left_steps = ((left.get("forward") or {}).get("step_results") or [])
    right_steps = ((right.get("forward") or {}).get("step_results") or [])
    if len(left_steps) != len(right_steps) or not left_steps:
        return {"label": label, "passed": False, "reason": "step counts differ or are empty"}
    step_comparisons = [
        _compare_step_signals(a, b) for a, b in zip(left_steps, right_steps, strict=True)
    ]
    ledger_diffs = []
    for key in ("dryout_observables", "boundary_update"):
        ledger_diffs.extend(_recursive_physics_diffs(left.get(key), right.get(key), key))
    ledger_diffs.extend(_recursive_physics_diffs(
        left.get("mechanical_lam_increment_mol"), right.get("mechanical_lam_increment_mol"),
        "mechanical_lam_increment_mol",
    ))
    residual_checks = _residual_gates(left) + _residual_gates(right)
    li_left = left.get("whole_cell_lithium_balance_residual_mol")
    li_right = right.get("whole_cell_lithium_balance_residual_mol")
    li_abs = max(
        abs(float(value)) for value in (li_left, li_right) if _finite_float(value)
    ) if any(_finite_float(value) for value in (li_left, li_right)) else math.inf
    li_pair = abs(float(li_left) - float(li_right)) if _finite_float(li_left) and _finite_float(li_right) else math.inf
    lli_lam_left = left.get("lli_lam_percentage_points", {})
    lli_lam_right = right.get("lli_lam_percentage_points", {})
    required_pp = ("lli_pp", "negative_lam_pp", "positive_lam_pp")
    pp_available = all(key in lli_lam_left and key in lli_lam_right for key in required_pp)
    pp_diffs = {
        key: abs(float(lli_lam_left[key]) - float(lli_lam_right[key]))
        for key in sorted(set(lli_lam_left) & set(lli_lam_right))
        if _finite_float(lli_lam_left[key]) and _finite_float(lli_lam_right[key])
    }
    passed = (
        left.get("status") == right.get("status") == "completed"
        and all(step.get("passed") for step in step_comparisons)
        and all(item.get("passed") for item in ledger_diffs)
        and all(item.get("passed") for item in residual_checks)
        and li_abs <= TOLERANCES["lithium_closure_mol"]
        and li_pair <= TOLERANCES["lithium_pool_mol"]
        and pp_available
        and all(value <= TOLERANCES["lli_lam_percentage_points"] for value in pp_diffs.values())
    )
    return {
        "label": label,
        "passed": passed,
        "step_count": len(left_steps),
        "step_comparisons": step_comparisons,
        "lithium_closure_max_abs_mol": li_abs,
        "lithium_residual_pair_abs_diff_mol": li_pair,
        "lli_lam_percentage_point_abs_diffs": pp_diffs,
        "lli_lam_metrics_available": pp_available,
        "ledger_numeric_diffs": ledger_diffs,
        "residual_magnitude_checks": residual_checks,
    }


def _paired_order(scores: Mapping[str, float], tie_tolerance: float) -> dict[str, str]:
    result = {}
    labels = sorted(scores)
    for index, left in enumerate(labels):
        for right in labels[index + 1 :]:
            delta = float(scores[left]) - float(scores[right])
            order = "tie" if abs(delta) <= tie_tolerance else (f"{left}>{right}" if delta > 0 else f"{right}>{left}")
            result[f"{left}:{right}"] = order
    return result


def _compare_native_states(left: Mapping[str, Any], right: Mapping[str, Any], *, exact: bool = False) -> dict[str, Any]:
    if not left.get("available") or not right.get("available"):
        return {"passed": False, "reason": "native state missing"}
    signature_equal = left.get("native_fields") == right.get("native_fields")
    a = np.asarray(left.get("native_vector"), dtype=np.float64)
    b = np.asarray(right.get("native_vector"), dtype=np.float64)
    if a.shape != b.shape:
        return {"passed": False, "reason": "native coordinate shapes differ", "shape_left": list(a.shape), "shape_right": list(b.shape)}
    absolute = np.abs(a - b)
    if exact:
        coordinate_ok = bool(np.array_equal(a, b))
    else:
        tolerance = TOLERANCES["native_coordinate_abs"] + TOLERANCES["native_coordinate_rel"] * np.maximum(np.abs(a), np.abs(b))
        coordinate_ok = bool(np.all(absolute <= tolerance))
    inputs_equal = left.get("inputs") == right.get("inputs")
    return {
        "passed": bool(signature_equal and coordinate_ok and (inputs_equal if exact else True)),
        "native_field_signature_exact": signature_equal,
        "solution_inputs_exact": inputs_equal,
        "native_coordinate_max_abs_diff": float(np.max(absolute)) if absolute.size else 0.0,
        "native_coordinate_exact": bool(np.array_equal(a, b)),
        "native_coordinate_tolerance": {
            "absolute": TOLERANCES["native_coordinate_abs"],
            "relative": TOLERANCES["native_coordinate_rel"],
            "exact_requested": exact,
        },
    }


def _compare_rpt_signals(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    if left.get("status") != right.get("status") or left.get("status") != "completed":
        return {"passed": False, "reason": "RPT completion status differs or is incomplete"}
    left_batches, right_batches = left.get("batches") or [], right.get("batches") or []
    if len(left_batches) != 38 or len(right_batches) != 38:
        return {"passed": False, "reason": "RPT batch count is not 38"}
    all_steps = []
    pulse_diffs = []
    charge_diffs = []
    physics_diffs = []
    pulse_duration_current_checks = []
    percentage_point_diffs = []
    audit_count = 0
    pulse_batch_count = 0
    for batch_index, (a_batch, b_batch) in enumerate(zip(left_batches, right_batches, strict=True)):
        a_meta, b_meta = a_batch.get("batch") or {}, b_batch.get("batch") or {}
        if a_meta.get("batch_index") != b_meta.get("batch_index") or a_meta.get("kind") != b_meta.get("kind"):
            return {"passed": False, "reason": f"RPT batch {batch_index} identity differs"}
        a_steps = ((a_batch.get("forward") or {}).get("step_results") or [])
        b_steps = ((b_batch.get("forward") or {}).get("step_results") or [])
        if len(a_steps) != len(b_steps) or not a_steps:
            return {"passed": False, "reason": f"RPT batch {batch_index} step count differs"}
        audit_count += len(a_batch.get("negative_jtot_atol_audit") or [])
        if a_meta.get("kind") == "pulse_point":
            pulse_batch_count += 1
        for step_index, (a_step, b_step) in enumerate(zip(a_steps, b_steps, strict=True)):
            comparison = _compare_step_signals(a_step, b_step)
            all_steps.append(comparison)
            if a_meta.get("kind") == "pulse_point" and a_step.get("control") in ("CC", "REST"):
                ta = np.asarray(a_step.get("time_s") or [], dtype=np.float64)
                tb = np.asarray(b_step.get("time_s") or [], dtype=np.float64)
                va = np.asarray(a_step.get("terminal_voltage_v") or [], dtype=np.float64)
                vb = np.asarray(b_step.get("terminal_voltage_v") or [], dtype=np.float64)
                local_a = ta - ta[0] if ta.size else ta
                local_b = tb - tb[0] if tb.size else tb
                is_2c_pulse = float(((a_step.get("target") or {}).get("c_rate") or 0.0)) == 2.0
                if is_2c_pulse:
                    pulse_diff = _common_grid_max_diff(local_a, va, local_b, vb)
                    if pulse_diff is not None:
                        pulse_diffs.append(pulse_diff)
                    current_a = np.asarray(a_step.get("current_a") or [], dtype=np.float64)
                    current_b = np.asarray(b_step.get("current_a") or [], dtype=np.float64)
                    if min(ta.size, tb.size, current_a.size, current_b.size) >= 2:
                        integrator = getattr(np, "trapezoid", None) or np.trapz
                        charge_a = float(integrator(current_a, ta) / 3600.0)
                        charge_b = float(integrator(current_b, tb) / 3600.0)
                        charge_diffs.append(abs(charge_a - charge_b))
                if a_step.get("control") == "REST" or is_2c_pulse:
                    expected_duration = float(((a_step.get("target") or {}).get("duration_s") or 0.0))
                    actual_a = float(ta[-1] - ta[0]) if ta.size >= 2 else math.inf
                    actual_b = float(tb[-1] - tb[0]) if tb.size >= 2 else math.inf
                    duration_tol = 8 * np.finfo(np.float64).eps * max(
                        1.0, abs(expected_duration), abs(float(ta[0]) if ta.size else 0.0), abs(float(ta[-1]) if ta.size else 0.0)
                    )
                    expected_current = 0.0
                    if is_2c_pulse:
                        sign = -1.0 if a_step.get("direction") == "charge" else 1.0
                        expected_current = sign * 2.0 * 3.5
                    current_tol = 8 * np.finfo(np.float64).eps * max(1.0, abs(expected_current))
                    current_a = np.asarray(a_step.get("current_a") or [], dtype=np.float64)
                    current_b = np.asarray(b_step.get("current_a") or [], dtype=np.float64)
                    pulse_duration_current_checks.append({
                        "passed": (
                            abs(actual_a - expected_duration) <= duration_tol
                            and abs(actual_b - expected_duration) <= duration_tol
                            and current_a.size > 0
                            and current_b.size > 0
                            and bool(np.all(np.abs(current_a - expected_current) <= current_tol))
                            and bool(np.all(np.abs(current_b - expected_current) <= current_tol))
                        ),
                        "phase": a_step.get("phase"),
                        "expected_duration_s": expected_duration,
                        "actual_duration_left_s": actual_a,
                        "actual_duration_right_s": actual_b,
                        "expected_current_a": expected_current,
                    })
        for key in ("dryout_observables", "boundary_update"):
            physics_diffs.extend(
                _recursive_physics_diffs(a_batch.get(key), b_batch.get(key), f"batch[{batch_index}].{key}")
            )
        physics_diffs.extend(_recursive_physics_diffs(
            a_batch.get("mechanical_lam_increment_mol"),
            b_batch.get("mechanical_lam_increment_mol"),
            f"batch[{batch_index}].mechanical_lam_increment_mol",
        ))
        physics_diffs.extend(_residual_gates(a_batch, f"left_batch[{batch_index}]"))
        physics_diffs.extend(_residual_gates(b_batch, f"right_batch[{batch_index}]"))
        pp_a = a_batch.get("lli_lam_percentage_points") or {}
        pp_b = b_batch.get("lli_lam_percentage_points") or {}
        for pp_key in ("lli_pp", "negative_lam_pp", "positive_lam_pp"):
            if pp_key not in pp_a or pp_key not in pp_b:
                percentage_point_diffs.append({"path": f"batch[{batch_index}].{pp_key}", "passed": False})
            else:
                pp_diff = abs(float(pp_a[pp_key]) - float(pp_b[pp_key]))
                percentage_point_diffs.append({
                    "path": f"batch[{batch_index}].{pp_key}",
                    "abs_diff_pp": pp_diff,
                    "passed": pp_diff <= TOLERANCES["lli_lam_percentage_points"],
                })
        li_a = a_batch.get("whole_cell_lithium_balance_residual_mol")
        li_b = b_batch.get("whole_cell_lithium_balance_residual_mol")
        if not (_finite_float(li_a) and _finite_float(li_b)):
            physics_diffs.append({"path": f"batch[{batch_index}].lithium_residual", "passed": False})
        else:
            physics_diffs.append({
                "path": f"batch[{batch_index}].lithium_residual",
                "abs_diff": abs(float(li_a) - float(li_b)),
                "tolerance": TOLERANCES["lithium_closure_mol"],
                "passed": abs(float(li_a) - float(li_b)) <= TOLERANCES["lithium_closure_mol"]
                and max(abs(float(li_a)), abs(float(li_b))) <= TOLERANCES["lithium_closure_mol"],
            })
    dt_diff = abs(float(left.get("completed_model_time_s") or 0.0) - float(right.get("completed_model_time_s") or 0.0))
    physics_diffs.extend(_recursive_physics_diffs(
        left.get("final_boundary"), right.get("final_boundary"), "final_boundary"
    ))
    physics_diffs.extend(_recursive_physics_diffs(
        left.get("final_handoff"), right.get("final_handoff"), "final_handoff"
    ))
    physics_diffs.extend(_recursive_physics_diffs(
        left.get("mechanical_lam_increment_mol"),
        right.get("mechanical_lam_increment_mol"),
        "mechanical_lam_increment_mol",
    ))
    physics_diffs.extend(_residual_gates(left.get("final_boundary"), "left_final_boundary"))
    physics_diffs.extend(_residual_gates(right.get("final_boundary"), "right_final_boundary"))
    capacities = {}
    for rate in (0.1, 0.5):
        def rate_capacity(payload):
            total = 0.0
            found = False
            for batch in payload.get("batches", ()):
                meta = batch.get("batch") or {}
                if meta.get("kind") == "full_discharge" and float(meta.get("mode_c_rate")) == rate:
                    steps = ((batch.get("forward") or {}).get("step_results") or [])
                    total += sum(
                        float(step.get("discharge_capacity_change_ah") or 0.0)
                        for step in steps if step.get("direction") == "discharge"
                    )
                    found = True
            return total if found else None
        qa, qb = rate_capacity(left), rate_capacity(right)
        capacities[str(rate)] = abs(float(qa) - float(qb)) if qa is not None and qb is not None else None
    pulse_count_ok = pulse_batch_count == 34 and len(pulse_diffs) == 34 and audit_count == 144
    passed = (
        all(item.get("passed") for item in all_steps)
        and all(item.get("passed") for item in physics_diffs)
        and all(item.get("passed") for item in percentage_point_diffs)
        and all(value is not None and value <= TOLERANCES["capacity_ah"] for value in capacities.values())
        and pulse_count_ok
        and all(item.get("passed") for item in pulse_duration_current_checks)
        and max(pulse_diffs, default=0.0) <= TOLERANCES["voltage_v"]
        and max(charge_diffs, default=0.0) <= TOLERANCES["capacity_ah"]
        and dt_diff <= TOLERANCES["rpt_model_time_s"]
    )
    return {
        "passed": passed,
        "batch_count": len(left_batches),
        "step_count": sum(len((b.get("forward") or {}).get("step_results") or []) for b in left_batches),
        "soc_pulse_batch_count": pulse_batch_count,
        "negative_jtot_atol_audit_entry_count": audit_count,
        "max_step_time_abs_diff_s": max(
            (max(item.get("start_time_abs_diff_s", 0.0), item.get("end_time_abs_diff_s", 0.0)) for item in all_steps),
            default=0.0,
        ),
        "model_time_abs_diff_s": dt_diff,
        "capacity_abs_diff_ah_by_rate": capacities,
        "max_pulse_voltage_abs_diff_v": max(pulse_diffs, default=None),
        "max_soc_pulse_charge_abs_diff_ah": max(charge_diffs, default=None),
        "pulse_duration_current_checks": pulse_duration_current_checks,
        "all_step_comparisons_passed": all(item.get("passed") for item in all_steps),
        "all_physics_diffs_passed": all(item.get("passed") for item in physics_diffs),
        "lli_lam_percentage_point_checks": percentage_point_diffs,
        "physics_diff_count": len(physics_diffs),
    }


def _profile_cycles(engine: Any, solver_factory: Any, items: Sequence[tuple[int, str | None, Any | None]], *, label: str):
    profiler = RuntimeProfiler()
    engine.solver_factory = profiler.instrument_solver_factory(solver_factory)
    records = []
    capture = _ACTIVE_CAPTURE
    previous_collect = bool(capture.get("collect_cycle_signals")) if capture is not None else False
    if capture is not None:
        capture["collect_cycle_signals"] = True
        capture["cycle_signals"] = []
    started = time.perf_counter()
    try:
        with profiler:
            for cycle, protocol_code, action in items:
                item_id = f"{label}_{cycle}_{protocol_code or 'continuous'}"
                with profiler.item(item_id, "cccv_cycle", {"cycle_number": cycle, "protocol_code": protocol_code}):
                    record = engine.run_cycle(
                        cycle,
                        explicit_protocol_code=protocol_code,
                        explicit_action=action,
                    )
                records.append(_compact_cycle_record(record))
    finally:
        if capture is not None:
            raw_records = capture.pop("cycle_signals", [])
            capture["collect_cycle_signals"] = previous_collect
            if len(raw_records) == len(records):
                records = raw_records
    wall = time.perf_counter() - started
    return records, profiler.totals(), wall


def _new_engine(engine_class, checkpoint: Any, components: Mapping[str, Any], *, protocol_code=None):
    return engine_class(
        candidate=components["candidate"],
        state=checkpoint.native_solution,
        boundary=checkpoint.boundary,
        pending_handoff=checkpoint.pending_handoff,
        mechanical_lam_increment_mol=float(checkpoint.mechanical_lam_increment_mol),
        model_time_s=float(checkpoint.model_time_s),
        state_provenance=dict(checkpoint.provenance),
        protocol_history=components["protocol_history"],
        solver_factory=components["solver_factory"],
        var_pts=components["var_pts"],
        amount_tolerance_mol=components["amount_tolerance_mol"],
        volume_tolerance_m3=components["volume_tolerance_m3"],
        ec_partial_molar_volume_m3_mol=components["ec_partial_molar_volume_m3_mol"],
        max_step_duration=components["max_step_duration"],
        equation_diagnostic=components["equation_diagnostic"],
        seven_d_source=components["seven_d_source"],
        counterfactual_protocol_code=protocol_code,
        research_full_nominal_rpt_tail=True,
    )


def _engine_from_rpt_terminal(engine_class, components, *, rpt_result, starting_model_time_s, protocol_code="D"):
    return engine_class(
        candidate=components["candidate"],
        state=rpt_result["continuation_solution"],
        boundary=rpt_result["final_boundary"],
        pending_handoff=rpt_result["final_handoff"],
        mechanical_lam_increment_mol=float(rpt_result["mechanical_lam_increment_mol"]),
        model_time_s=float(starting_model_time_s) + float(rpt_result["completed_model_time_s"]),
        state_provenance=dict(rpt_result["continuation_state_provenance"]),
        protocol_history=components["protocol_history"],
        solver_factory=components["solver_factory"],
        var_pts=components["var_pts"],
        amount_tolerance_mol=components["amount_tolerance_mol"],
        volume_tolerance_m3=components["volume_tolerance_m3"],
        ec_partial_molar_volume_m3_mol=components["ec_partial_molar_volume_m3_mol"],
        max_step_duration=components["max_step_duration"],
        equation_diagnostic=components["equation_diagnostic"],
        seven_d_source=components["seven_d_source"],
        counterfactual_protocol_code=protocol_code,
    )


def _timed_one_cycle(engine, components, *, cycle: int, label: str, protocol_code: str | None = None, action=None):
    records, totals, wall = _profile_cycles(
        engine,
        components["solver_factory"],
        [(cycle, protocol_code, action)],
        label=label,
    )
    native = _native_state_record(engine.state)
    if records:
        records[0]["native_state"] = native
    return {"cycle": records[0] if records else {}, "profile": totals, "wall_s": wall, "native_state": native}


def _snapshot_engine(engine: Any) -> dict[str, Any]:
    solution = engine.state
    return {
        "native_state": _native_state_record(solution),
        "state_provenance": _jsonable(engine.state_provenance),
        "model_time_s": engine.model_time_s,
        "boundary": _jsonable(engine.boundary),
        "pending_handoff": _jsonable(engine._pending_handoff),
        "mechanical_lam_increment_mol": engine.mechanical_lam_increment_mol,
        "counterfactual_action_history": _jsonable(engine._counterfactual_action_history),
        "counterfactual_planned_actions": _jsonable(engine._counterfactual_planned_actions),
        "lazy_observables": _state_observables(solution),
    }


def _run_additional_validations(
    *,
    arm: str,
    benchmark: Any,
    results_dir: Path,
    arm_dir: Path,
    captured_rpt: Mapping[str, Any],
    load_endpoint_checkpoint: Any,
    continuous_action_type: Any,
    counters: Mapping[str, bool],
) -> dict[str, Any]:
    engine_module = _engine_module()
    engine_class = engine_module.JouleMj1CCCVEngine
    switches = counters
    step_reuse = bool(switches["reuse_step_runtime"])
    audit_reuse = bool(switches["reuse_audit_model"])

    b_context = benchmark._load_rpt400_prestate_and_history(results_dir)
    pre_ck = b_context["pre_checkpoint"]
    rpt200_meta = json.loads((results_dir / benchmark.RPT200_CHECKPOINT_REL).read_text(encoding="utf-8"))
    components_b = benchmark._build_cell8_runtime_components(
        pre_ck,
        rpt_cycle_label=400,
        eleven_d_source_label="p1_02_rpt200_to_d400_preserved",
        coords_11d_override=rpt200_meta["provenance"]["sampling_coordinates_11d"],
        protocol_history_override="DMMHD",
    )
    live_result = captured_rpt
    reload_path = arm_dir / "rpt_checkpoint_roundtrip" / "endpoint_checkpoint.json"
    reloaded_checkpoint = load_endpoint_checkpoint(reload_path)
    live_state_record = _native_state_record(live_result.get("continuation_solution"))
    reload_state_record = _native_state_record(reloaded_checkpoint.native_solution)
    checkpoint_start_match = _compare_native_states(live_state_record, reload_state_record, exact=True)
    if not checkpoint_start_match["passed"]:
        raise RuntimeError("RPT400 live/reloaded native state differs before D401")

    d401_started = time.perf_counter()
    live_engine = _engine_from_rpt_terminal(
        engine_class,
        components_b,
        rpt_result=live_result,
        starting_model_time_s=float(pre_ck.model_time_s),
    )
    live_d401 = _timed_one_cycle(live_engine, components_b, cycle=401, label=f"{arm}_d401_live", protocol_code="D")
    reload_d401 = None
    if arm == "step_runtime_plus_audit_reuse":
        reload_engine = engine_class(
            candidate=components_b["candidate"],
            state=reloaded_checkpoint.native_solution,
            boundary=reloaded_checkpoint.boundary,
            pending_handoff=reloaded_checkpoint.pending_handoff,
            mechanical_lam_increment_mol=float(reloaded_checkpoint.mechanical_lam_increment_mol),
            model_time_s=float(reloaded_checkpoint.model_time_s),
            state_provenance=dict(reloaded_checkpoint.provenance),
            protocol_history=components_b["protocol_history"],
            solver_factory=components_b["solver_factory"],
            var_pts=components_b["var_pts"],
            amount_tolerance_mol=components_b["amount_tolerance_mol"],
            volume_tolerance_m3=components_b["volume_tolerance_m3"],
            ec_partial_molar_volume_m3_mol=components_b["ec_partial_molar_volume_m3_mol"],
            max_step_duration=components_b["max_step_duration"],
            equation_diagnostic=components_b["equation_diagnostic"],
            seven_d_source=components_b["seven_d_source"],
            counterfactual_protocol_code="D",
        )
        reload_d401 = _timed_one_cycle(
            reload_engine, components_b, cycle=401, label=f"{arm}_d401_reload", protocol_code="D"
        )
    d401_wall_s = time.perf_counter() - d401_started
    d401_live_reload_cycle = (
        _compare_cycle_records(live_d401["cycle"], reload_d401["cycle"], label="D401 live vs reloaded")
        if reload_d401 is not None else None
    )
    d401_live_reload_native = (
        _compare_native_states(live_d401["native_state"], reload_d401["native_state"])
        if reload_d401 is not None else None
    )

    # Protocol switching and one explicit C1/V1 action start from the same RPT200 checkpoint.
    rpt200 = load_endpoint_checkpoint(results_dir / benchmark.RPT200_CHECKPOINT_REL)
    components_a = benchmark._build_cell8_runtime_components(
        rpt200,
        rpt_cycle_label=200,
        eleven_d_source_label="p1_02_rpt200_continuation_tail",
    )
    switch_parent = _new_engine(engine_class, rpt200, components_a)
    switch_branch = switch_parent.fork_counterfactual(action_sequence=["M", "H", "D", "M"])
    switch_codes = ("M", "H", "D", "M")
    switch_items = [(201 + index, code, None) for index, code in enumerate(switch_codes)]
    switch_started = time.perf_counter()
    switch_records, switch_profile, switch_wall_s = _profile_cycles(
        switch_branch, components_a["solver_factory"], switch_items, label=f"{arm}_switch"
    )
    switch_action = continuous_action_type(
        c_rate=1.5,
        cutoff_voltage_v=3.95,
        action_id="issue36-r2-c15-v395",
    )
    continuous_parent = _new_engine(engine_class, rpt200, components_a)
    continuous_branch = continuous_parent.fork_continuous_actions([switch_action])
    continuous_run = _timed_one_cycle(
        continuous_branch,
        components_a,
        cycle=201,
        label=f"{arm}_continuous",
        action=switch_action,
    )
    switch_wall_s = max(switch_wall_s, 0.0) + continuous_run["wall_s"]
    switch_valid = (
        len(switch_records) == 4
        and all(row.get("status") == "completed" and row.get("accepted_for_continuation") is True for row in switch_records)
        and continuous_run["cycle"].get("status") == "completed"
        and continuous_run["cycle"].get("accepted_for_continuation") is True
    )

    # Warm a parent cache, advance both children, and then compare every parent-owned value.
    warm_parent = _new_engine(engine_class, rpt200, components_a, protocol_code="M")
    warm_profiler = RuntimeProfiler()
    warm_parent.solver_factory = warm_profiler.instrument_solver_factory(components_a["solver_factory"])
    warm_started = time.perf_counter()
    with warm_profiler:
        warm_records = []
        for cycle in (201, 202):
            with warm_profiler.item(f"{arm}_fork_parent_{cycle}", "cccv_cycle", {"cycle_number": cycle}):
                warm_records.append(warm_parent.run_cycle(cycle))
    warm_wall_s = time.perf_counter() - warm_started
    cache_entries_before_forks = len(getattr(warm_parent._step_runtime_cache, "_step_entries", {}))
    parent_before = _snapshot_engine(warm_parent)
    nominal_child = warm_parent.fork()
    counterfactual_child = warm_parent.fork_counterfactual(protocol_code="H")
    nominal_child_result = _timed_one_cycle(
        nominal_child, components_a, cycle=203, label=f"{arm}_fork_nominal", protocol_code="M"
    )
    counterfactual_child_result = _timed_one_cycle(
        counterfactual_child, components_a, cycle=203, label=f"{arm}_fork_counterfactual", protocol_code="H"
    )
    parent_after = _snapshot_engine(warm_parent)
    fork_immutable = parent_before == parent_after
    fork_children_wall_s = nominal_child_result["wall_s"] + counterfactual_child_result["wall_s"]
    if step_reuse or audit_reuse:
        fork_cache_isolation = (
            warm_parent._step_runtime_cache is not None
            and warm_parent._step_runtime_cache is not nominal_child._step_runtime_cache
            and warm_parent._step_runtime_cache is not counterfactual_child._step_runtime_cache
            and nominal_child._step_runtime_cache is not counterfactual_child._step_runtime_cache
        )
        warm_cache_populated = (cache_entries_before_forks > 0) if step_reuse else True
    else:
        fork_cache_isolation = (
            warm_parent._step_runtime_cache is None
            and nominal_child._step_runtime_cache is None
            and counterfactual_child._step_runtime_cache is None
        )
        warm_cache_populated = cache_entries_before_forks == 0

    # M/D/H ranking uses matched isolated start and end 0.1C capacity probes.
    ranking = {}
    ranking_started = time.perf_counter()
    for code in ("M", "D", "H"):
        ranking_engine = _new_engine(engine_class, rpt200, components_a, protocol_code=code)
        profiler = RuntimeProfiler()
        ranking_engine.solver_factory = profiler.instrument_solver_factory(components_a["solver_factory"])
        with profiler, profiler.item(f"{arm}_ranking_{code}", "action_ranking", {"protocol_code": code}):
            run = ranking_engine.run_cycles(
                max_cycles=2,
                # The engine API validates 100-cycle RPT milestones even when
                # max_cycles caps this diagnostic rollout at two cycles.
                end_rpt_cycle=300,
                probe_at_start=True,
                probe_every=2,
                run_terminal_rpt=False,
            )
        probes = run.get("capacity_probes") or []
        if len(probes) < 2 or any(probe.get("status") != "completed" for probe in probes):
            raise RuntimeError(f"{code} action ranking did not produce both isolated capacity probes")
        q_start = float(probes[0]["capacity_ah"])
        q_end = float(probes[-1]["capacity_ah"])
        charge_time = math.fsum(
            float(step.get("end_time_s", 0.0)) - float(step.get("start_time_s", 0.0))
            for cycle_record in run.get("cycle_records", ())
            for step in ((cycle_record.get("forward") or {}).get("step_results") or [])
            if step.get("direction") == "charge"
        )
        ranking[code] = {
            "status": run.get("status"),
            "cycle_count": len(run.get("cycle_records") or []),
            "start_capacity_ah": q_start,
            "end_capacity_ah": q_end,
            "score_q_start_minus_q_end_ah": q_start - q_end,
            "charging_time_s": charge_time,
            "profile": profiler.totals(),
        }
    ranking_wall_s = time.perf_counter() - ranking_started
    ranking_scores = {key: value["score_q_start_minus_q_end_ah"] for key, value in ranking.items()}
    ranking_orders = _paired_order(ranking_scores, TOLERANCES["action_ranking_tie_ah"])
    ranking_pairwise_score_differences = {
        f"{left}-{right}": float(ranking_scores[left]) - float(ranking_scores[right])
        for left, right in (("M", "D"), ("M", "H"), ("D", "H"))
    }

    return {
        "status": "passed" if (
            live_d401["cycle"].get("status") == "completed"
            and (
                reload_d401 is None
                or (
                    reload_d401["cycle"].get("status") == "completed"
                    and d401_live_reload_cycle.get("passed") is True
                    and d401_live_reload_native.get("passed") is True
                )
            )
            and switch_valid
            and fork_immutable
            and fork_cache_isolation
            and warm_cache_populated
            and nominal_child_result["cycle"].get("status") == "completed"
            and counterfactual_child_result["cycle"].get("status") == "completed"
            and all(item["status"] == "completed" and item["cycle_count"] == 2 for item in ranking.values())
        ) else "failed",
        "d401": {
            "checkpoint_live_reload_native_match": checkpoint_start_match,
            "live": live_d401,
            "reloaded": reload_d401,
            "baseline": live_d401 if arm == "baseline" else None,
            "live_reload_cycle_comparison": d401_live_reload_cycle,
            "live_reload_native_comparison": d401_live_reload_native,
            "wall_s_total": d401_wall_s,
        },
        "protocol_switch": {
            "codes": list(switch_codes),
            "records": switch_records,
            "profile": switch_profile,
            "registered_continuous_action": switch_action.to_record(),
            "continuous": continuous_run,
            "all_completed": switch_valid,
            "wall_s_total": switch_wall_s,
        },
        "forks": {
            "parent_records": warm_records,
            "parent_before": parent_before,
            "parent_after": parent_after,
            "parent_immutable_bit_for_bit": fork_immutable,
            "runtime_cache_entries_before_fork": cache_entries_before_forks,
            "cache_isolation": fork_cache_isolation,
            "child_advance_wall_s": fork_children_wall_s,
            "nominal_child": nominal_child_result,
            "counterfactual_child": counterfactual_child_result,
            "parent_warm_wall_s": warm_wall_s,
        },
        "action_ranking": {
            "per_action": ranking,
            "pairwise_order": ranking_orders,
            "pairwise_score_differences_ah": ranking_pairwise_score_differences,
            "tie_tolerance_ah": TOLERANCES["action_ranking_tie_ah"],
            "wall_s_total": ranking_wall_s,
        },
    }


def _install_arm_switches(arm: str, capture: dict[str, Any]):
    if arm not in ARM_SWITCHES:
        raise ValueError(f"unknown ablation arm {arm!r}")
    step_reuse, audit_reuse = ARM_SWITCHES[arm]
    global _ACTIVE_CAPTURE
    _ACTIVE_CAPTURE = capture
    engine_module = _engine_module()
    forward_module = _forward_module()
    import cccv_simulation.rpt_protocol as rpt_module

    original_engine = engine_module.JouleMj1CCCVEngine
    original_forward = forward_module.JouleMj1WettedDomainForward
    original_run_rpt = rpt_module.run_nominal_rpt

    class ArmForward(original_forward):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("reuse_step_runtime", step_reuse)
            kwargs.setdefault("reuse_audit_model", audit_reuse)
            super().__init__(*args, **kwargs)

        def run_coupled_rpt_batch(self, *args, **kwargs):
            result = super().run_coupled_rpt_batch(*args, **kwargs)
            if capture.get("collect_rpt_batch_signals"):
                coupled_forward = result.get("forward") if isinstance(result, Mapping) else None
                solution = coupled_forward.get("continuation_solution") if isinstance(coupled_forward, Mapping) else None
                initial_li = _initial_total_lithium(
                    kwargs["boundary"], self.handoff, kwargs["mechanical_lam_increment_mol"]
                )
                capture.setdefault("rpt_batch_signals", []).append({
                    "batch": _jsonable(kwargs.get("batch")),
                    "lli_lam_percentage_points": _lli_lam_percentage_points(
                        solution, initial_total_lithium_mol=initial_li
                    ),
                    "native_state": _native_state_record(solution),
                })
            return result

        def run_coupled_m_cycle(self, *args, **kwargs):
            initial_total = _initial_total_lithium(
                kwargs["boundary"], self.handoff, kwargs["mechanical_lam_increment_mol"]
            )
            result = super().run_coupled_m_cycle(*args, **kwargs)
            if capture.get("collect_cycle_signals"):
                full_forward = result.get("forward") if isinstance(result, Mapping) else None
                solution = full_forward.get("continuation_solution") if isinstance(full_forward, Mapping) else None
                compact_forward = {
                    key: value
                    for key, value in (full_forward or {}).items()
                    if key not in ("continuation_solution", "final_state")
                }
                steps = compact_forward.get("step_results") or []
                duration = math.fsum(
                    float(step.get("end_time_s", 0.0)) - float(step.get("start_time_s", 0.0))
                    for step in steps
                )
                capture.setdefault("cycle_signals", []).append({
                    "cycle_number": result.get("cycle_number", kwargs.get("cycle_number")),
                    "protocol_code": result.get("forward", {}).get("protocol_code") if isinstance(result.get("forward"), Mapping) else kwargs.get("protocol_code"),
                    "status": result.get("status"),
                    "accepted_for_continuation": result.get("accepted_for_continuation"),
                    "completed_model_time_s": duration,
                    "forward": _jsonable(compact_forward),
                    "dryout_observables": _jsonable(result.get("dryout_observables")),
                    "boundary_update": _jsonable(result.get("boundary_update")),
                    "whole_cell_lithium_balance_residual_mol": result.get("whole_cell_lithium_balance_residual_mol"),
                    "mechanical_lam_increment_mol": result.get("mechanical_lam_increment_mol"),
                    "lli_lam_percentage_points": _lli_lam_percentage_points(
                        solution, initial_total_lithium_mol=initial_total
                    ) if solution is not None else {},
                    "native_state": _native_state_record(solution),
                })
            return result

    class ArmEngine(original_engine):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("reuse_step_runtime", step_reuse)
            kwargs.setdefault("reuse_audit_model", audit_reuse)
            super().__init__(*args, **kwargs)

        pass

    def run_nominal_rpt_with_switches(*args, **kwargs):
        kwargs.setdefault("reuse_step_runtime", step_reuse)
        kwargs.setdefault("reuse_audit_model", audit_reuse)
        result = original_run_rpt(*args, **kwargs)
        if kwargs.get("rpt_cycle") == 400:
            capture["rpt_result"] = result
        return result

    engine_module.JouleMj1CCCVEngine = ArmEngine
    engine_module.JouleMj1WettedDomainForward = ArmForward
    forward_module.JouleMj1WettedDomainForward = ArmForward
    rpt_module.JouleMj1WettedDomainForward = ArmForward
    rpt_module.run_nominal_rpt = run_nominal_rpt_with_switches
    return ArmEngine, ArmForward, {"reuse_step_runtime": step_reuse, "reuse_audit_model": audit_reuse}


def _worker_run(arm: str, data_dir: Path, results_dir: Path, staging_dir: Path) -> dict[str, Any]:
    benchmark = _benchmark_module()
    from cccv_simulation.endpoint_state import load_endpoint_checkpoint
    from cccv_simulation.rpt_protocol import ContinuousCCCVAction

    capture: dict[str, Any] = {}
    engine_class, _forward_class, switches = _install_arm_switches(arm, capture)
    arm_dir = staging_dir / arm
    arm_dir.mkdir(parents=True, exist_ok=False)

    capture["collect_cycle_signals"] = True
    cycle_result = benchmark.run_cycles_benchmark(data_dir, results_dir, arm_dir)
    capture["collect_cycle_signals"] = False
    cycle_signals = capture.pop("cycle_signals", [])
    if len(cycle_signals) != 10:
        raise RuntimeError(f"{arm}: expected 10 captured M-cycle records, got {len(cycle_signals)}")
    _write_json(arm_dir / "cycles_signals.json", {"cycles": cycle_signals})

    capture["collect_rpt_batch_signals"] = True
    try:
        rpt_result_report = benchmark.run_rpt_benchmark(data_dir, results_dir, arm_dir)
    except Exception as exc:
        capture["collect_rpt_batch_signals"] = False
        partial_rpt = capture.get("rpt_result")
        if isinstance(partial_rpt, Mapping):
            _write_json(arm_dir / "rpt_failure.json", {
                "failure": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "partial_rpt": _compact_rpt_result(partial_rpt),
                "captured_batch_state_count": len(capture.get("rpt_batch_signals", [])),
                "captured_batch_states": capture.get("rpt_batch_signals", []),
            })
        raise
    capture["collect_rpt_batch_signals"] = False
    rpt_result = capture.pop("rpt_result", None)
    rpt_batch_signals = capture.pop("rpt_batch_signals", [])
    if not isinstance(rpt_result, Mapping) or len(rpt_batch_signals) != 38:
        raise RuntimeError(f"{arm}: RPT400 did not provide all 38 native batch signals")
    rpt_signals = _compact_rpt_result(rpt_result)
    if len(rpt_signals["batches"]) != 38:
        raise RuntimeError(f"{arm}: expected 38 compact RPT batches")
    for batch, signal in zip(rpt_signals["batches"], rpt_batch_signals, strict=True):
        batch["lli_lam_percentage_points"] = signal["lli_lam_percentage_points"]
        batch["native_state"] = signal["native_state"]
    _write_json(arm_dir / "rpt_signals.json", rpt_signals)

    counts_a = cycle_result["profiler_totals"]["counts"]
    counts_b = rpt_result_report["profiler_totals"]["counts"]
    audit_a = sum(
        len(((item.get("forward") or {}).get("negative_jtot_atol_audit") or []))
        for item in cycle_signals
    )
    audit_b = sum(len(item.get("negative_jtot_atol_audit") or []) for item in rpt_signals["batches"])
    audit_coverage_a = all(_audit_coverage_for_cycle(item) for item in cycle_signals)
    audit_coverage_b = all(_audit_coverage_for_batch(item) for item in rpt_signals["batches"])
    expected_a_full = 6 if switches["reuse_step_runtime"] else 60
    # PyBaMM unifies duration-aliased REST steps (600s/1200s/1800s) into one built
    # Rest model while preserving distinct physical cache keys (46 misses / 98 hits),
    # reducing Benchmark B full IDAKLU setups from 110 down to 44 (<= 46).
    expected_b_full = 44 if switches["reuse_step_runtime"] else 110
    expected_b_cache_misses, expected_b_cache_hits = _expected_rpt_cache_lookup_counts(rpt_result)
    # Benchmark A always audits ten cycles; reuse changes model builds, not audit executions.
    expected_audit_builds_a = 1 if switches["reuse_audit_model"] else 10
    expected_audit_builds_b = 1 if switches["reuse_audit_model"] else 38
    core_gates = {
        "A_10_cycles_60_steps": cycle_result.get("cycle_count") == 10 and cycle_result.get("step_count") == 60,
        "A_clear_mapping_audit_conservation_counts": all(
            counts_a.get(name) == 10
            for name in (
                "simulations_clear_count",
                "wetted_domain_mapping_count",
                "initial_state_audit_count",
                "conservation_gate_count",
            )
        ),
        "A_60_consistent_ics_and_steps": counts_a.get("consistent_ic_count") == 60 and counts_a.get("step_solve_count") == 60,
        "A_full_solver_setup_count": counts_a.get("solver_full_setup_count") == expected_a_full,
        "A_component_atol_audit_entries": audit_a == 60,
        "A_component_atol_audit_identity_and_order": audit_coverage_a,
        "A_audit_model_build_count": counts_a.get("audit_sim_build_count") == expected_audit_builds_a,
        "B_38_batches_144_steps": rpt_result_report.get("batch_count") == 38 and rpt_result_report.get("step_count") == 144,
        "B_clear_mapping_audit_conservation_counts": all(
            counts_b.get(name) == 38
            for name in (
                "simulations_clear_count",
                "wetted_domain_mapping_count",
                "initial_state_audit_count",
                "conservation_gate_count",
            )
        ),
        "B_144_consistent_ics_and_steps": counts_b.get("consistent_ic_count") == 144 and counts_b.get("step_solve_count") == 144,
        "B_full_solver_setup_count": counts_b.get("solver_full_setup_count") == expected_b_full,
        "B_component_atol_audit_entries": audit_b == 144,
        "B_component_atol_audit_identity_and_order": audit_coverage_b,
        "B_audit_model_build_count": counts_b.get("audit_sim_build_count") == expected_audit_builds_b,
        "A_reconciliation_under_2_percent": abs(float(cycle_result["profiler_totals"]["phase_reconciliation"]["unaccounted_overhead_fraction"])) < TOLERANCES["phase_reconciliation_fraction"],
        "B_reconciliation_under_2_percent": abs(float(rpt_result_report["profiler_totals"]["phase_reconciliation"]["unaccounted_overhead_fraction"])) < TOLERANCES["phase_reconciliation_fraction"],
    }
    if switches["reuse_step_runtime"]:
        core_gates["A_step_cache_misses"] = counts_a.get("step_cache_miss_count") == 6
        core_gates["A_step_cache_hits"] = counts_a.get("step_cache_hit_count", 0) >= 54
        core_gates["B_step_cache_misses"] = counts_b.get("step_cache_miss_count") == expected_b_cache_misses
        core_gates["B_step_cache_hits"] = counts_b.get("step_cache_hit_count", 0) == expected_b_cache_hits
    else:
        core_gates["baseline_step_cache_disabled"] = counts_a.get("step_cache_hit_count", 0) == 0 and counts_a.get("step_cache_miss_count", 0) == 0 and counts_b.get("step_cache_hit_count", 0) == 0 and counts_b.get("step_cache_miss_count", 0) == 0
    if switches["reuse_audit_model"]:
        core_gates["A_audit_cache_1_miss_9_hits"] = counts_a.get("audit_cache_miss_count") == 1 and counts_a.get("audit_cache_hit_count") == 9
        core_gates["B_audit_cache_1_miss_37_hits"] = counts_b.get("audit_cache_miss_count") == 1 and counts_b.get("audit_cache_hit_count") == 37
    else:
        core_gates["audit_cache_disabled"] = counts_a.get("audit_cache_hit_count", 0) == 0 and counts_a.get("audit_cache_miss_count", 0) == 0 and counts_b.get("audit_cache_hit_count", 0) == 0 and counts_b.get("audit_cache_miss_count", 0) == 0

    validations = None
    if arm in ("baseline", "step_runtime_plus_audit_reuse"):
        try:
            validations = _run_additional_validations(
                arm=arm,
                benchmark=benchmark,
                results_dir=results_dir,
                arm_dir=arm_dir,
                captured_rpt=rpt_result,
                load_endpoint_checkpoint=load_endpoint_checkpoint,
                continuous_action_type=ContinuousCCCVAction,
                counters=switches,
            )
        except Exception as exc:
            validations = {
                "status": "failed",
                "failure": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            _write_json(arm_dir / "continuation_validation_failure.json", validations)
        _write_json(arm_dir / "continuation_validation.json", validations)

    env = _runtime_environment()
    vmhwm_mib = benchmark._read_vmhwm_mib()
    profiler_a = cycle_result["profiler_totals"]
    profiler_b = rpt_result_report["profiler_totals"]
    archive_passed = (
        all(core_gates.values())
        and
        cycle_result.get("status") == "passed"
        and rpt_result_report.get("status") == "passed"
    )
    summary = {
        "status": "passed" if archive_passed and (validations is None or validations["status"] == "passed") else "failed",
        "arm": arm,
        "switches": switches,
        "environment": env,
        "vmhwm_mib": vmhwm_mib,
        "benchmark_a": cycle_result,
        "benchmark_b": rpt_result_report,
        "validations": validations,
        "core_gates": core_gates,
        "profile_counts": {"A": counts_a, "B": counts_b},
        "negative_jtot_audit_entries": {"A": audit_a, "B": audit_b},
        "negative_jtot_audit_coverage": {"A": audit_coverage_a, "B": audit_coverage_b},
        "expected_step_cache_lookups": {
            "A_misses": 6,
            "A_hits": 54,
            "B_misses": expected_b_cache_misses,
            "B_hits": expected_b_cache_hits,
        },
        "timing": {
            "A_cycle_1_s": cycle_result["summary_timings"]["cycle_1_first_timed_cycle_from_loaded_checkpoint_s"],
            "A_cycles_2_to_10_median_s": cycle_result["summary_timings"]["cycles_2_to_10_median_s"],
            "A_cycles_2_to_10_max_s": cycle_result["summary_timings"]["cycles_2_to_10_max_s"],
            "B_rpt_call_wall_s": rpt_result_report["rpt_call_wall_s"],
            "B_by_batch_kind": rpt_result_report["summary_timings"].get("by_batch_kind", {}),
        },
        "archive_gates_passed": archive_passed,
        "artifact_directory": f"{arm}/",
    }
    _write_json(arm_dir / "arm_summary.json", summary)
    return summary


def _pair_cycle_sets(left: Sequence[Mapping[str, Any]], right: Sequence[Mapping[str, Any]], *, label: str) -> dict[str, Any]:
    if len(left) != len(right):
        return {"passed": False, "reason": "cycle counts differ", "left_count": len(left), "right_count": len(right)}
    comparisons = [
        _compare_cycle_records(a, b, label=f"{label} cycle {index + 1}")
        for index, (a, b) in enumerate(zip(left, right, strict=True))
    ]
    for comparison, a, b in zip(comparisons, left, right, strict=True):
        steps_a = ((a.get("forward") or {}).get("step_results") or [])
        steps_b = ((b.get("forward") or {}).get("step_results") or [])
        discharge_a = math.fsum(
            float(step.get("discharge_capacity_change_ah") or 0.0)
            for step in steps_a if step.get("direction") == "discharge"
        )
        discharge_b = math.fsum(
            float(step.get("discharge_capacity_change_ah") or 0.0)
            for step in steps_b if step.get("direction") == "discharge"
        )
        cap_diff = abs(discharge_a - discharge_b)
        time_diff = abs(
            float(a.get("completed_model_time_s") or 0.0)
            - float(b.get("completed_model_time_s") or 0.0)
        )
        comparison["net_1c_discharge_capacity_abs_diff_ah"] = cap_diff
        comparison["cycle_duration_abs_diff_s"] = time_diff
        comparison["passed"] = bool(
            comparison.get("passed")
            and cap_diff <= TOLERANCES["capacity_ah"]
            and time_diff <= TOLERANCES["step_time_s"]
        )
    return {"passed": all(item.get("passed") for item in comparisons), "comparisons": comparisons}


def _compare_additional_validations(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    if left.get("status") != "passed" or right.get("status") != "passed":
        return {"passed": False, "reason": "one or both arm validation sets failed"}
    d401_left, d401_right = left["d401"], right["d401"]
    baseline_d401 = d401_left.get("baseline") or d401_left.get("live")
    d401_comparisons = {}
    for source in ("live", "reloaded"):
        r_result = d401_right.get(source)
        if r_result is None:
            d401_comparisons[source] = {"passed": False, "reason": "Arm 3 D401 path missing"}
            continue
        l_cycle = baseline_d401["cycle"]
        r_cycle = r_result["cycle"]
        d401_comparisons[source] = {
            "cycle": _compare_cycle_records(l_cycle, r_cycle, label=f"D401 Arm 1 baseline vs Arm 3 {source}"),
            "native_state": _compare_native_states(
                baseline_d401["native_state"], r_result["native_state"]
            ),
        }
    switch_left, switch_right = left["protocol_switch"], right["protocol_switch"]
    switch_comparison = _pair_cycle_sets(
        switch_left["records"], switch_right["records"], label="M-H-D-M"
    )
    continuous_comparison = _compare_cycle_records(
        left["protocol_switch"]["continuous"]["cycle"],
        right["protocol_switch"]["continuous"]["cycle"],
        label="registered continuous action",
    )
    forks_left, forks_right = left["forks"], right["forks"]
    fork_nominal_comparison = _compare_cycle_records(
        forks_left["nominal_child"]["cycle"],
        forks_right["nominal_child"]["cycle"],
        label="warmed nominal fork",
    )
    fork_cf_comparison = _compare_cycle_records(
        forks_left["counterfactual_child"]["cycle"],
        forks_right["counterfactual_child"]["cycle"],
        label="warmed counterfactual fork",
    )
    fork_native_comparisons = {
        "nominal_child": _compare_native_states(
            forks_left["nominal_child"]["native_state"],
            forks_right["nominal_child"]["native_state"],
        ),
        "counterfactual_child": _compare_native_states(
            forks_left["counterfactual_child"]["native_state"],
            forks_right["counterfactual_child"]["native_state"],
        ),
    }
    ranking_left = left["action_ranking"]["per_action"]
    ranking_right = right["action_ranking"]["per_action"]
    ranking_score_differences = {
        code: float(ranking_right[code]["score_q_start_minus_q_end_ah"])
        - float(ranking_left[code]["score_q_start_minus_q_end_ah"])
        for code in ("M", "D", "H")
    }
    ranking_charging_time_differences = {
        code: float(ranking_right[code]["charging_time_s"])
        - float(ranking_left[code]["charging_time_s"])
        for code in ("M", "D", "H")
    }
    ranking_scores_left = {
        code: float(ranking_left[code]["score_q_start_minus_q_end_ah"])
        for code in ("M", "D", "H")
    }
    ranking_scores_right = {
        code: float(ranking_right[code]["score_q_start_minus_q_end_ah"])
        for code in ("M", "D", "H")
    }
    ranking_pairwise_gaps = {
        "arm1": {f"{a}-{b}": ranking_scores_left[a] - ranking_scores_left[b] for a, b in (("M", "D"), ("M", "H"), ("D", "H"))},
        "arm3": {f"{a}-{b}": ranking_scores_right[a] - ranking_scores_right[b] for a, b in (("M", "D"), ("M", "H"), ("D", "H"))},
    }
    ranking_charging_times = {
        "arm1": {code: float(ranking_left[code]["charging_time_s"]) for code in ("M", "D", "H")},
        "arm3": {code: float(ranking_right[code]["charging_time_s"]) for code in ("M", "D", "H")},
    }
    order_equal = left["action_ranking"]["pairwise_order"] == right["action_ranking"]["pairwise_order"]
    passed = (
        all(item.get("cycle", {}).get("passed") and item.get("native_state", {}).get("passed") for item in d401_comparisons.values())
        and switch_comparison.get("passed") is True
        and continuous_comparison.get("passed") is True
        and fork_nominal_comparison.get("passed") is True
        and fork_cf_comparison.get("passed") is True
        and all(item.get("passed") for item in fork_native_comparisons.values())
        and forks_left.get("parent_immutable_bit_for_bit") is True
        and forks_right.get("parent_immutable_bit_for_bit") is True
        and forks_left.get("cache_isolation") is True
        and forks_right.get("cache_isolation") is True
        and order_equal
        and all(value["cycle_count"] == 2 for value in ranking_left.values())
        and all(value["cycle_count"] == 2 for value in ranking_right.values())
    )
    return {
        "passed": passed,
        "d401": d401_comparisons,
        "protocol_switch": switch_comparison,
        "continuous_action": continuous_comparison,
        "forks": {
            "nominal_child": fork_nominal_comparison,
            "counterfactual_child": fork_cf_comparison,
            "native_state_comparisons": fork_native_comparisons,
            "arm1_parent_immutable": forks_left["parent_immutable_bit_for_bit"],
            "arm3_parent_immutable": forks_right["parent_immutable_bit_for_bit"],
            "arm1_cache_isolated": forks_left["cache_isolation"],
            "arm3_cache_isolated": forks_right["cache_isolation"],
        },
        "action_ranking": {
            "pairwise_order_match": order_equal,
            "pairwise_order": left["action_ranking"]["pairwise_order"],
            "pairwise_score_differences_ah": ranking_pairwise_gaps,
            "charging_time_s": ranking_charging_times,
            "score_q_start_minus_q_end_arm3_minus_arm1_ah": ranking_score_differences,
            "charging_time_arm3_minus_arm1_s": ranking_charging_time_differences,
        },
    }


def _arm_comparison(staging_dir: Path, arm_summaries: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    baseline = arm_summaries["baseline"]
    expected_arms = ("only_step_runtime_reuse", "step_runtime_plus_audit_reuse")
    output = {"per_arm": {}, "passed": True}
    baseline_a = json.loads((staging_dir / "baseline" / "cycles_signals.json").read_text(encoding="utf-8"))["cycles"]
    baseline_b = json.loads((staging_dir / "baseline" / "rpt_signals.json").read_text(encoding="utf-8"))
    for arm in expected_arms:
        arm_a = json.loads((staging_dir / arm / "cycles_signals.json").read_text(encoding="utf-8"))["cycles"]
        arm_b = json.loads((staging_dir / arm / "rpt_signals.json").read_text(encoding="utf-8"))
        a_comparison = _pair_cycle_sets(baseline_a, arm_a, label=f"A baseline vs {arm}")
        b_comparison = _compare_rpt_signals(baseline_b, arm_b)
        item = {"benchmark_a": a_comparison, "benchmark_b": b_comparison}
        if arm == "step_runtime_plus_audit_reuse":
            validation_base = baseline.get("validations")
            validation_cached = arm_summaries[arm].get("validations")
            item["continuation_switch_fork_ranking"] = _compare_additional_validations(
                validation_base or {}, validation_cached or {}
            )
        item["passed"] = bool(
            a_comparison.get("passed")
            and b_comparison.get("passed")
            and item.get("continuation_switch_fork_ranking", {"passed": True}).get("passed")
        )
        output["per_arm"][arm] = item
        output["passed"] = output["passed"] and item["passed"]
    return output


def _render_report(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Issue #36 Round 2: CCCV/RPT runtime reuse ablation",
        "",
        f"- Status: **{summary.get('status')}**",
        f"- Commit: `{summary.get('environment', {}).get('git_commit_sha')}`",
        f"- Slurm job: `{summary.get('environment', {}).get('slurm_job_id')}` on `{summary.get('environment', {}).get('node_name')}`",
        f"- PyBaMM: `{summary.get('environment', {}).get('versions', {}).get('pybamm')}`",
        "",
        "## Three paired arms",
        "",
        "| Arm | A cycle 1 (s) | A cycles 2–10 median/max (s) | B total RPT (s) | 34 SOC pulses (s) | Full solver setup A/B | VmHWM (MiB) | Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for arm, item in summary.get("arms", {}).items():
        a = item["benchmark_a"]["summary_timings"]
        b = item["benchmark_b"]["summary_timings"]
        counts_a = item["benchmark_a"]["profiler_totals"]["counts"]
        counts_b = item["benchmark_b"]["profiler_totals"]["counts"]
        pulse_batches = item["benchmark_b"]["archive_verification"].get("per_batch", [])
        pulse_count = sum(row.get("kind") == "pulse_point" for row in pulse_batches)
        by_kind = b.get("by_batch_kind", {})
        pulse_wall = math.fsum(
            float(values.get("wall_total_s", 0.0))
            for key, values in by_kind.items() if key.endswith("_pulse_point")
        )
        lines.append(
            f"| `{arm}` | {a['cycle_1_first_timed_cycle_from_loaded_checkpoint_s']:.3f} | "
            f"{a['cycles_2_to_10_median_s']:.3f}/{a['cycles_2_to_10_max_s']:.3f} | "
            f"{b['rpt_call_wall_s']:.3f} | {pulse_count} / {pulse_wall:.3f} | "
            f"{counts_a.get('solver_full_setup_count')}/{counts_b.get('solver_full_setup_count')} | "
            f"{item.get('vmhwm_mib')} | `{item.get('status')}` |"
        )
    lines.extend(["", "## Paired verification", ""])
    comparison = summary.get("paired_comparison") or {}
    for arm, item in comparison.get("per_arm", {}).items():
        lines.append(f"- `{arm}` vs baseline: A `{item['benchmark_a']['passed']}`, B `{item['benchmark_b']['passed']}`.")
        if "continuation_switch_fork_ranking" in item:
            extra = item["continuation_switch_fork_ranking"]
            lines.append(f"  - D401/checkpoint/switch/fork/ranking: `{extra.get('passed')}`.")
            if "action_ranking" in extra:
                lines.append(f"  - Action order: `{extra['action_ranking']['pairwise_order']}`; score deltas (Arm 3 − Arm 1), Ah: `{extra['action_ranking']['score_q_start_minus_q_end_arm3_minus_arm1_ah']}`.")
                lines.append(f"  - M/D/H pairwise score gaps (Ah): `{extra['action_ranking']['pairwise_score_differences_ah']}`.")
                lines.append(f"  - M/D/H charging times (s): `{extra['action_ranking']['charging_time_s']}`; Arm 3 − Arm 1: `{extra['action_ranking']['charging_time_arm3_minus_arm1_s']}`.")
                arm_val = (summary.get("arms", {}).get(arm, {}).get("validations") or {})
                lines.append(
                    "  - Additional timings (D401, M→H→D→M + continuous, warm fork child advances, ranking), s: "
                    f"`{(arm_val.get('d401') or {}).get('wall_s_total')}`, "
                    f"`{(arm_val.get('protocol_switch') or {}).get('wall_s_total')}`, "
                    f"`{(arm_val.get('forks') or {}).get('child_advance_wall_s')}`, "
                    f"`{(arm_val.get('action_ranking') or {}).get('wall_s_total')}`."
                )
            elif extra.get("reason"):
                lines.append(f"  - Failure reason: `{extra['reason']}`.")
    if not comparison:
        lines.append("- Paired comparisons are unavailable because one or more arm workers did not finish.")
    lines.extend(["", "## Runtime counters", ""])
    for arm, item in summary.get("arms", {}).items():
        counts_a = item["benchmark_a"]["profiler_totals"]["counts"]
        counts_b = item["benchmark_b"]["profiler_totals"]["counts"]
        lines.append(
            f"- `{arm}`: full setup A/B `{counts_a.get('solver_full_setup_count')}/{counts_b.get('solver_full_setup_count')}`, "
            f"IC-only setup `{counts_a.get('solver_ic_only_setup_count')}/{counts_b.get('solver_ic_only_setup_count')}`, "
            f"consistent IC `{counts_a.get('consistent_ic_count')}/{counts_b.get('consistent_ic_count')}`, "
            f"step cache hits/misses A `{counts_a.get('step_cache_hit_count')}/{counts_a.get('step_cache_miss_count')}`, "
            f"B `{counts_b.get('step_cache_hit_count')}/{counts_b.get('step_cache_miss_count')}`, "
            f"audit cache hits/misses A `{counts_a.get('audit_cache_hit_count')}/{counts_a.get('audit_cache_miss_count')}`, "
            f"B `{counts_b.get('audit_cache_hit_count')}/{counts_b.get('audit_cache_miss_count')}`."
        )
    lines.extend(["", "## Timing reconciliation", ""])
    for arm, item in summary.get("arms", {}).items():
        for name, benchmark_key in (("A", "benchmark_a"), ("B", "benchmark_b")):
            recon = item[benchmark_key]["profiler_totals"]["phase_reconciliation"]
            lines.append(f"- `{arm}` {name}: unaccounted `{100*float(recon['unaccounted_overhead_fraction']):.4f}%`.")
    lines.append("")
    return "\n".join(lines)


def _preflight(data_dir: Path, results_dir: Path, staging_dir: Path, output_dir: Path) -> dict[str, Any]:
    import pybamm
    if pybamm.__version__ != "26.4.3":
        raise RuntimeError(f"PyBaMM 26.4.3 is required by the frozen contract; found {pybamm.__version__}")
    if results_dir != RESULTS_DIR_DEFAULT.resolve():
        raise ValueError(f"results_dir must be the authorized main-tree path {RESULTS_DIR_DEFAULT}")
    if output_dir != OUTPUT_DIR_DEFAULT.resolve() or staging_dir != STAGING_DIR_DEFAULT.resolve():
        raise ValueError("Round 2 output and staging paths must match the authorized paths exactly")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite Round 2 output: {output_dir}")
    if staging_dir.exists() and not staging_dir.is_dir():
        raise FileExistsError(f"Round 2 staging path exists but is not a directory: {staging_dir}")
    if not data_dir.is_dir() or not results_dir.is_dir():
        raise FileNotFoundError("registered data or results directory is unavailable")
    if shutil.disk_usage(results_dir).free < 100 * 1024 * 1024:
        raise OSError("insufficient free space for Round 2 artifacts")
    if not SLURM_LOG_DIR.is_dir() or not os.access(SLURM_LOG_DIR, os.W_OK):
        raise OSError(f"Slurm log directory is missing or not writable: {SLURM_LOG_DIR}")

    staging_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_preexisted = staging_dir.exists()
    if not stage_preexisted:
        staging_dir.mkdir()
    probe = staging_dir / f".write_probe.{os.getpid()}"
    try:
        probe.write_text("round2-preflight\n", encoding="utf-8")
        if probe.read_text(encoding="utf-8") != "round2-preflight\n":
            raise OSError("staging write probe did not round-trip")
    finally:
        probe.unlink(missing_ok=True)
        if not stage_preexisted:
            staging_dir.rmdir()
    log_probe = SLURM_LOG_DIR / f"issue36_r2_ablation_preflight_{os.getpid()}.out"
    if log_probe.exists():
        raise FileExistsError(f"refusing to overwrite log probe: {log_probe}")
    try:
        log_probe.write_text("round2-log-preflight\n", encoding="utf-8")
        if log_probe.read_text(encoding="utf-8") != "round2-log-preflight\n":
            raise OSError("Slurm log write probe did not round-trip")
    finally:
        log_probe.unlink(missing_ok=True)

    benchmark = _benchmark_module()
    registered_preflight = benchmark.run_preflight(data_dir, results_dir)
    if registered_preflight.get("status") != "passed" or registered_preflight.get("simulation_executed") is not False:
        raise RuntimeError("Round 1 input/protocol preflight did not pass without simulation")
    from cccv_simulation.endpoint_state import load_endpoint_checkpoint
    from cccv_simulation.step_runtime_cache import StepRuntimeCache
    from cccv_simulation.wetted_domain_forward import (
        JouleMj1WettedDomainForward,
        evaluate_wetted_initial_state,
    )
    from cccv_simulation.wetted_domain import initialise_wetted_domain_from_state
    from cccv_simulation.wetted_domain import ACCESSIBLE_DOMAIN_INPUT

    rpt200 = load_endpoint_checkpoint(results_dir / benchmark.RPT200_CHECKPOINT_REL)
    components = benchmark._build_cell8_runtime_components(
        rpt200,
        rpt_cycle_label=200,
        eleven_d_source_label="p1_02_rpt200_continuation_tail",
    )
    runtime_cache = StepRuntimeCache()

    def make_preflight_runner():
        return JouleMj1WettedDomainForward(
            full_parameter_values=components["candidate"].parameter_values,
            log10_7d_parameters=components["candidate"].seven_d_log10_values,
            solver=components["solver_factory"](),
            handoff=rpt200.pending_handoff,
            amount_tolerance_mol=components["amount_tolerance_mol"],
            volume_tolerance_m3=components["volume_tolerance_m3"],
            max_step_duration=components["max_step_duration"],
            var_pts=components["var_pts"],
            positive_current_candidate=True,
            material_volume_porosity_candidate=True,
            negative_jtot_atol_a_m2=1e-10,
            negative_jtot_atol_allow_cv=True,
            equation_diagnostic=components["equation_diagnostic"],
            reuse_step_runtime=True,
            reuse_audit_model=True,
            step_runtime_cache=runtime_cache,
        )

    first_runner = make_preflight_runner()
    first_key = first_runner.runtime_context_key()
    second_runner = make_preflight_runner()
    second_key = second_runner.runtime_context_key()
    if first_key != second_key or first_runner.model is not second_runner.model:
        raise RuntimeError("cache-enabled constructors failed strict key/template reuse preflight")
    handoff = rpt200.pending_handoff
    initial_mapping = initialise_wetted_domain_from_state(
        first_runner.model,
        rpt200.native_solution,
        fraction_before=handoff.source_fraction,
        fraction_after=handoff.target_fraction,
        liquid_lithium_before_mol=handoff.source_liquid_lithium_mol,
        liquid_lithium_after_mol=handoff.target_liquid_lithium_mol,
    )
    audit_kwargs = {
        "fraction": handoff.target_fraction,
        "runtime_cache": runtime_cache,
        "runtime_context_key": first_key,
        "source_solution": rpt200.native_solution,
        "electrolyte_multiplier": initial_mapping["electrolyte_concentration_multiplier"],
    }
    audit_first = evaluate_wetted_initial_state(
        first_runner.model,
        first_runner.parameter_values,
        first_runner.solver,
        first_runner.var_pts,
        **audit_kwargs,
    )
    audit_second = evaluate_wetted_initial_state(
        second_runner.model,
        second_runner.parameter_values,
        second_runner.solver,
        second_runner.var_pts,
        **audit_kwargs,
    )
    if audit_first != audit_second:
        raise RuntimeError("cached audit expressions changed values for the same fresh native state")
    if runtime_cache._step_entries or len(runtime_cache._audit_entries) != 1:
        raise RuntimeError("solver-free preflight built step solvers or missed audit model reuse")

    rpt_context = benchmark._load_rpt400_prestate_and_history(results_dir)
    rpt_checkpoint = rpt_context["pre_checkpoint"]
    rpt200_metadata = json.loads((results_dir / benchmark.RPT200_CHECKPOINT_REL).read_text(encoding="utf-8"))
    rpt_components = benchmark._build_cell8_runtime_components(
        rpt_checkpoint,
        rpt_cycle_label=400,
        eleven_d_source_label="p1_02_rpt200_to_d400_preserved",
        coords_11d_override=rpt200_metadata["provenance"]["sampling_coordinates_11d"],
        protocol_history_override="DMMHD",
    )
    from data_processing.mj1_raw_qv import load_rpt_reference_voltages
    from cccv_simulation.rpt_protocol import nominal_rpt_batch_plan

    rpt_reference = load_rpt_reference_voltages(8, "DMMHD", data_root=data_dir)
    rpt_plan = nominal_rpt_batch_plan(400, rpt_reference)
    pulse_batch = next(batch for batch in rpt_plan["batches"] if batch["kind"] == "pulse_point")
    rpt_step_cache = StepRuntimeCache()
    pulse_runner = JouleMj1WettedDomainForward(
        full_parameter_values=rpt_components["candidate"].parameter_values,
        log10_7d_parameters=rpt_components["candidate"].seven_d_log10_values,
        solver=rpt_components["solver_factory"](),
        handoff=rpt_checkpoint.pending_handoff,
        amount_tolerance_mol=rpt_components["amount_tolerance_mol"],
        volume_tolerance_m3=rpt_components["volume_tolerance_m3"],
        max_step_duration=rpt_components["max_step_duration"],
        var_pts=rpt_components["var_pts"],
        positive_current_candidate=True,
        material_volume_porosity_candidate=True,
        negative_jtot_atol_a_m2=1e-10,
        negative_jtot_atol_allow_cv=True,
        equation_diagnostic=rpt_components["equation_diagnostic"],
        reuse_step_runtime=True,
        step_runtime_cache=rpt_step_cache,
    )
    rpt_simulation = pulse_runner._simulation("rpt400_preflight_pulse", pulse_batch["steps"])
    rpt_simulation.build_for_experiment(inputs={ACCESSIBLE_DOMAIN_INPUT: pulse_runner.handoff.target_fraction})
    rpt_solver_setup_count = sum(
        bool(getattr(solver, "_model_set_up", {}))
        for solver in set(rpt_simulation.steps_to_built_solvers.values())
    )
    if (
        len(rpt_simulation.steps_to_built_models) != 3
        or len(rpt_step_cache._step_entries) != 4
        or len(rpt_simulation._compiled_model_state_mappers) != 3
        or rpt_solver_setup_count != 0
    ):
        raise RuntimeError("RPT Rest-duration alias runtime preflight did not build three models/four keys without solver setup")

    solver_key_probe = StepRuntimeCache.context_key(
        parameter_values={"probe": 1.0},
        log10_7d_parameters=(0.0,) * 7,
        solver=pybamm.IDAKLUSolver(options={"print_stats": True}),
        var_pts={"x_n": 3},
        physics_options={"negative_jtot_atol_a_m2": 1e-10},
    )
    return {
        "status": "passed",
        "simulation_executed": False,
        "pybamm_version": pybamm.__version__,
        "data_dir": str(data_dir),
        "results_dir": str(results_dir),
        "staging_path_write_probe": "passed_and_removed",
        "slurm_log_path_write_probe": "passed_and_removed",
        "available_bytes": shutil.disk_usage(results_dir).free,
        "solver_free_round1_preflight": registered_preflight,
        "cache_constructor_preflight": {
            "forward_solve_executed": False,
            "runtime_context_key_equal": first_key == second_key,
            "dfn_template_reused": first_runner.model is second_runner.model,
            "discretised_step_entries": len(runtime_cache._step_entries),
            "audit_model_entries": len(runtime_cache._audit_entries),
            "same_batch_audit_expression_values": audit_first == audit_second,
        },
        "rpt_pulse_step_preflight": {
            "forward_solve_executed": False,
            "step_count": len(pulse_batch["steps"]),
            "unique_discretised_models": len(rpt_simulation.steps_to_built_models),
            "physical_step_cache_entries": len(rpt_step_cache._step_entries),
            "ordered_mapper_count": len(rpt_simulation._compiled_model_state_mappers),
            "solver_setup_count": rpt_solver_setup_count,
            "duration_aliasing_safe": True,
        },
        "step_runtime_key_probe": solver_key_probe,
        "authorized_arms": {name: {"reuse_step_runtime": values[0], "reuse_audit_model": values[1]} for name, values in ARM_SWITCHES.items()},
    }


def _run_orchestrator(data_dir: Path, results_dir: Path, staging_dir: Path, output_dir: Path) -> tuple[dict[str, Any], int]:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("the paired run must execute inside the one pre-authorized Slurm job")
    if results_dir != RESULTS_DIR_DEFAULT.resolve() or staging_dir != STAGING_DIR_DEFAULT.resolve() or output_dir != OUTPUT_DIR_DEFAULT.resolve():
        raise ValueError("Round 2 paths must match the authorized main-tree locations")
    if output_dir.exists() or staging_dir.exists():
        raise FileExistsError("Round 2 output or staging path already exists; refusing overwrite")
    dirty = subprocess.check_output(["git", "status", "--short"], cwd=REPO_ROOT, text=True)
    if dirty.strip():
        raise RuntimeError(f"worktree must be clean before Slurm execution: {dirty.strip()}")
    start_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    staging_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir()
    child_env = dict(os.environ)
    child_env.update({
        "BETABATTERY_DATA_DIR": str(data_dir),
        "BETABATTERY_RESULTS_DIR": str(results_dir),
        "PYTHONPATH": f"{REPO_ROOT / 'src'}:{REPO_ROOT}",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })
    arm_summaries: dict[str, Any] = {}
    worker_failures = []
    for arm in ARM_SWITCHES:
        command = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--arm",
            arm,
            "--data-dir",
            str(data_dir),
            "--results-dir",
            str(results_dir),
            "--staging-dir",
            str(staging_dir),
            "--output-dir",
            str(output_dir),
        ]
        completed = subprocess.run(command, cwd=REPO_ROOT, env=child_env, check=False)
        arm_summary_path = staging_dir / arm / "arm_summary.json"
        if arm_summary_path.is_file():
            arm_summaries[arm] = json.loads(arm_summary_path.read_text(encoding="utf-8"))
        if completed.returncode != 0:
            worker_failures.append({"arm": arm, "return_code": completed.returncode})

    paired = None
    if set(arm_summaries) == set(ARM_SWITCHES):
        paired = _arm_comparison(staging_dir, arm_summaries)
    arms_ok = set(arm_summaries) == set(ARM_SWITCHES) and all(
        item.get("status") == "passed" for item in arm_summaries.values()
    )
    status = "passed" if arms_ok and paired and paired.get("passed") and not worker_failures else "failed"
    summary = {
        "schema_version": 2,
        "created_at_utc": _utc_now(),
        "status": status,
        "experiment": "issue36_round2_single_variable_step_and_audit_runtime_reuse",
        "contract_digest": "fnv1a64-utf16:af94b69909cac28c",
        "ledger_round": 1,
        "environment": _runtime_environment(),
        "worktree": str(REPO_ROOT),
        "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=REPO_ROOT, text=True).strip(),
        "commit_sha": start_sha,
        "slurm": {
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "partition": os.environ.get("SLURM_JOB_PARTITION"),
            "node": platform.node(),
            "nodes": os.environ.get("SLURM_JOB_NUM_NODES"),
            "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        },
        "arms": arm_summaries,
        "paired_comparison": paired,
        "worker_failures": worker_failures,
        "tolerances": TOLERANCES,
        "output_paths": {"staging": str(staging_dir), "published": str(output_dir)},
    }
    _write_json(staging_dir / "ablation_summary.json", summary)
    (staging_dir / "ablation_report.md").write_text(_render_report(summary), encoding="utf-8")
    if status == "passed":
        os.replace(staging_dir, output_dir)
    return summary, 0 if status == "passed" else 1


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="solver-free read/write-path preflight")
    parser.add_argument("--arm", choices=tuple(ARM_SWITCHES), help=argparse.SUPPRESS)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR_DEFAULT)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR_DEFAULT)
    parser.add_argument("--staging-dir", type=Path, default=STAGING_DIR_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = args.data_dir.expanduser().resolve()
    results_dir = args.results_dir.expanduser().resolve()
    staging_dir = args.staging_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    os.environ.setdefault("BETABATTERY_DATA_DIR", str(data_dir))
    os.environ.setdefault("BETABATTERY_RESULTS_DIR", str(results_dir))
    if args.preflight:
        result = _preflight(data_dir, results_dir, staging_dir, output_dir)
        print(json.dumps(_jsonable(result), ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    if args.arm:
        result = _worker_run(args.arm, data_dir, results_dir, staging_dir)
        print(json.dumps({"arm": args.arm, "status": result["status"]}))
        return 0 if result["status"] == "passed" else 1
    summary, status = _run_orchestrator(data_dir, results_dir, staging_dir, output_dir)
    print(json.dumps({"status": summary["status"], "published": summary["output_paths"]["published"]}, ensure_ascii=False))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
