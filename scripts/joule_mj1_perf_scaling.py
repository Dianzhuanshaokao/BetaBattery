#!/usr/bin/env python3
"""Issue 36 Round 3 single-node, multi-process scaling harness.

The module intentionally imports only the Python standard library at import
time. Slurm ranks and trajectory children establish their CPU affinity and
single-thread environment before loading the numerical stack.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time
import traceback
import uuid
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SPLIT_RELATIVE = Path("configs/internal/sbi_0p1c_real_split.json")
CHECKPOINT_ROOT_RELATIVE = Path(
    "MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_02"
)
CELL_ORDER = (8, 33, 47, 60)
ACTION_ORDER = ("M", "D", "H", "A5")
CONCURRENCY_LEVELS = (1, 2, 4, 8, 16)
CONTRACT_DIGEST = "fnv1a64-utf16:e1c5ca5798dded7b"
LEDGER_ROUND = 3
DENOMINATOR = 16
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
PHASES: tuple[tuple[str, bool, bool, int], ...] = (
    ("baseline_p1", False, False, 1),
    ("optimized_p1", True, True, 1),
    ("optimized_p2", True, True, 2),
    ("optimized_p4", True, True, 4),
    ("optimized_p8", True, True, 8),
    ("optimized_p16", True, True, 16),
)
EVENT_ORDER = ("CC1", "CV1", "CC2", "CV2", "discharge_CC", "discharge_CV")
LI_TOLERANCE_MOL = 1e-12
PORE_TOLERANCE_M3 = 1e-15
CAPACITY_TOLERANCE_AH = 1e-6
TIME_TOLERANCE_S = 1e-3


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _results_root() -> Path:
    return Path(os.environ.get("BETABATTERY_RESULTS_DIR", REPO_ROOT / "results")).expanduser().resolve()


def canonical_checkpoint_paths(results_dir: str | Path) -> dict[int, dict[str, Path]]:
    root = Path(results_dir).expanduser().resolve()
    return {
        cell_id: {
            "json": root
            / CHECKPOINT_ROOT_RELATIVE
            / f"cell_{cell_id}"
            / "rpt_200/continuation_tail/endpoint_checkpoint.json",
            "pickle": root
            / CHECKPOINT_ROOT_RELATIVE
            / f"cell_{cell_id}"
            / "rpt_200/continuation_tail/native_state.pkl",
        }
        for cell_id in CELL_ORDER
    }


def canonical_trajectories() -> list[dict[str, Any]]:
    return [
        {
            "index": index,
            "cell_id": cell_id,
            "action_id": action_id,
            "trajectory_id": f"cell_{cell_id}_{action_id}",
        }
        for index, (cell_id, action_id) in enumerate(
            (cell_id, action_id)
            for cell_id in CELL_ORDER
            for action_id in ACTION_ORDER
        )
    ]


def static_round_robin_indices(rank: int, concurrency: int) -> list[int]:
    if isinstance(rank, bool) or not isinstance(rank, int):
        raise ValueError("rank must be an integer")
    if isinstance(concurrency, bool) or not isinstance(concurrency, int):
        raise ValueError("concurrency must be an integer")
    if concurrency not in CONCURRENCY_LEVELS or not 0 <= rank < concurrency:
        raise ValueError("rank/concurrency pair is outside the registered phase plan")
    return list(range(rank, DENOMINATOR, concurrency))


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dataclass_fields__"):
        from dataclasses import asdict

        return _jsonable(asdict(value))
    if hasattr(value, "tolist"):
        try:
            return _jsonable(value.tolist())
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return _jsonable(value.item())
        except Exception:
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def atomic_json_write(path: str | Path, payload: Mapping[str, Any]) -> tuple[float, float]:
    """Write JSON atomically and return its monotonic write interval."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_name(f".{target.name}.pending.{os.getpid()}.{uuid.uuid4().hex}")
    started = time.perf_counter()
    try:
        pending.write_text(
            json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(pending, target)
    finally:
        try:
            pending.unlink(missing_ok=True)
        except OSError:
            pass
    return started, time.perf_counter()


def _write_text_atomic(path: str | Path, text: str) -> tuple[float, float]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_name(f".{target.name}.pending.{os.getpid()}.{uuid.uuid4().hex}")
    started = time.perf_counter()
    try:
        pending.write_text(text, encoding="utf-8")
        os.replace(pending, target)
    finally:
        try:
            pending.unlink(missing_ok=True)
        except OSError:
            pass
    return started, time.perf_counter()


def _load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _split_membership(results_dir: str | Path) -> dict[str, Any]:
    split_path = REPO_ROOT / SPLIT_RELATIVE
    split = _load_json(split_path)
    ids = split.get("cell_ids")
    if not isinstance(ids, Mapping):
        raise ValueError("split metadata has no cell_ids mapping")
    dev = set(ids.get("development", ()))
    validation = set(ids.get("validation", ()))
    test = set(ids.get("test", ()))
    requested = set(CELL_ORDER)
    if not requested <= dev:
        raise ValueError("canonical scaling cells are not all in the development split")
    if requested & (validation | test):
        raise ValueError("canonical scaling cells overlap a validation or test split")
    return {
        "split_path": str(split_path),
        "development_membership_verified": True,
        "validation_disjoint": True,
        "test_disjoint": True,
        "heldout_disjoint": True,
        "canonical_cell_count": len(requested),
    }


def validate_checkpoint_paths(
    json_path: str | Path,
    results_dir: str | Path,
    cell_id: int,
) -> dict[str, Path]:
    """Resolve and validate both checkpoint files before either is opened."""
    if cell_id not in CELL_ORDER:
        raise ValueError("checkpoint cell is outside the development allowlist")
    allowed = canonical_checkpoint_paths(results_dir)[cell_id]
    supplied_json = Path(json_path).expanduser().resolve(strict=True)
    supplied_pickle = supplied_json.with_name("native_state.pkl").resolve(strict=True)
    allowed_json = allowed["json"].resolve(strict=True)
    allowed_pickle = allowed["pickle"].resolve(strict=True)
    if allowed_json != allowed["json"] or allowed_pickle != allowed["pickle"]:
        raise ValueError("canonical checkpoint files must not resolve through symlinks")
    if supplied_json != allowed["json"]:
        raise ValueError("endpoint checkpoint JSON is not one of the canonical allowlisted files")
    if supplied_pickle != allowed["pickle"]:
        raise ValueError("native_state.pkl sidecar is not one of the canonical allowlisted files")
    return {"json": supplied_json, "pickle": supplied_pickle}


def _set_single_thread_environment() -> None:
    for name in THREAD_ENV_VARS:
        os.environ[name] = "1"


def verify_single_cpu_affinity(pin_cpu: int | None = None) -> dict[str, Any]:
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("Linux CPU affinity APIs are required")
    current = set(os.sched_getaffinity(0))
    if pin_cpu is not None:
        if isinstance(pin_cpu, bool) or not isinstance(pin_cpu, int) or pin_cpu not in current:
            raise RuntimeError("requested pin CPU is outside the inherited affinity mask")
        os.sched_setaffinity(0, {pin_cpu})
        current = set(os.sched_getaffinity(0))
        if current != {pin_cpu}:
            raise RuntimeError(
                f"requested CPU {pin_cpu} affinity was not enforced; observed {sorted(current)}"
            )
    if len(current) != 1:
        raise RuntimeError(f"expected a single-CPU affinity mask, observed {sorted(current)}")
    logical_cpu = next(iter(current))
    info = read_cpu_topology(logical_cpu)
    return {
        "single_cpu_affinity_verified": True,
        "cpu_affinity": [logical_cpu],
        "logical_cpu": logical_cpu,
        "physical_package_id": info.get("physical_package_id"),
        "core_id": info.get("core_id"),
        "physical_core_key": info.get("physical_core_key"),
        "threads_per_core": info.get("threads_per_core"),
        "node_name": platform.node(),
    }


def read_cpu_topology(logical_cpu: int) -> dict[str, Any]:
    topology_dir = Path(f"/sys/devices/system/cpu/cpu{logical_cpu}/topology")
    try:
        package = int((topology_dir / "physical_package_id").read_text().strip())
        core = int((topology_dir / "core_id").read_text().strip())
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"physical topology unavailable for logical CPU {logical_cpu}") from exc
    sibling_cpus: list[int] = []
    for path in Path("/sys/devices/system/cpu").glob("cpu[0-9]*"):
        suffix = path.name[3:]
        if not suffix.isdigit():
            continue
        try:
            other_package = int((path / "topology/physical_package_id").read_text().strip())
            other_core = int((path / "topology/core_id").read_text().strip())
        except (OSError, ValueError):
            continue
        if (other_package, other_core) == (package, core):
            sibling_cpus.append(int(suffix))
    sibling_cpus = sorted(set(sibling_cpus))
    return {
        "logical_cpu": logical_cpu,
        "physical_package_id": package,
        "core_id": core,
        "physical_core_key": [package, core],
        "threads_per_core": len(sibling_cpus) or None,
        "smt_siblings_all_logical_cpus": sibling_cpus,
    }


def build_node_topology(allocated_cpus: Sequence[int] | None = None) -> dict[str, Any]:
    if allocated_cpus is None:
        if not hasattr(os, "sched_getaffinity"):
            raise RuntimeError("Linux CPU affinity API is required to inventory allocated CPUs")
        allocated = sorted(os.sched_getaffinity(0))
    else:
        allocated = sorted(set(int(cpu) for cpu in allocated_cpus))
    per_cpu: list[dict[str, Any]] = []
    for cpu in allocated:
        try:
            per_cpu.append(read_cpu_topology(cpu))
        except RuntimeError:
            per_cpu.append(
                {
                    "logical_cpu": cpu,
                    "physical_package_id": None,
                    "core_id": None,
                    "physical_core_key": None,
                    "threads_per_core": None,
                    "smt_siblings_all_logical_cpus": [],
                }
            )
    physical = [tuple(item["physical_core_key"]) for item in per_cpu if item["physical_core_key"]]
    return {
        "node_name": platform.node(),
        "allocated_logical_cpus": allocated,
        "allocated_logical_cpu_count": len(allocated),
        "per_cpu_topology": per_cpu,
        "distinct_allocated_physical_core_count": len(set(physical)),
        "threads_per_core": {
            str(item["logical_cpu"]): item["threads_per_core"] for item in per_cpu
        },
    }


def select_distinct_physical_core_cpus(
    node_topology: Mapping[str, Any], limit: int = 16
) -> dict[str, Any]:
    """Choose the lowest allocated logical CPU on each distinct physical core."""
    allocated = sorted(set(int(cpu) for cpu in node_topology.get("allocated_logical_cpus", ())))
    by_cpu = {
        int(item["logical_cpu"]): item
        for item in node_topology.get("per_cpu_topology", ())
        if isinstance(item, Mapping) and isinstance(item.get("logical_cpu"), int)
    }
    candidates: list[tuple[int, int, int, Mapping[str, Any]]] = []
    for cpu in allocated:
        item = by_cpu.get(cpu)
        if item is None:
            continue
        package = item.get("physical_package_id")
        core = item.get("core_id")
        if isinstance(package, int) and not isinstance(package, bool) and isinstance(core, int) and not isinstance(core, bool):
            candidates.append((package, core, cpu, item))
    candidates.sort(key=lambda entry: (entry[0], entry[1], entry[2]))
    selected: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for package, core, cpu, item in candidates:
        key = (package, core)
        if key in seen:
            continue
        seen.add(key)
        siblings = item.get("smt_siblings_all_logical_cpus")
        if not isinstance(siblings, (list, tuple)):
            siblings = [candidate for candidate in allocated if tuple(by_cpu.get(candidate, {}).get("physical_core_key") or ()) == key]
        sibling_cpus = sorted({int(sibling) for sibling in siblings if isinstance(sibling, int) and not isinstance(sibling, bool)})
        siblings_in_allocation = sorted(set(sibling_cpus).intersection(allocated))
        selected.append(
            {
                "logical_cpu": cpu,
                "physical_package_id": package,
                "core_id": core,
                "physical_core_key": [package, core],
                "smt_siblings_all_logical_cpus": sibling_cpus,
                "smt_siblings_in_allocation": siblings_in_allocation,
                "has_smt_sibling_in_allocation": any(sibling != cpu for sibling in siblings_in_allocation),
                "threads_per_core": item.get("threads_per_core"),
            }
        )
        if len(selected) == limit:
            break
    return {
        "selected_physical_core_cpus": [item["logical_cpu"] for item in selected],
        "selected_physical_cores": selected,
        "no_smt_contention_scope": "concurrent ranks within this job only",
    }


def _binding_matches_expected(
    binding: Any,
    *,
    expected_cpu: int,
    expected_core_key: Sequence[int],
    node_name: str,
    label: str,
) -> list[str]:
    if not isinstance(binding, Mapping):
        return [f"{label} is missing CPU binding telemetry"]
    errors: list[str] = []
    if binding.get("single_cpu_affinity_verified") is not True:
        errors.append(f"{label} did not verify single-CPU affinity")
    logical_cpu = binding.get("logical_cpu")
    affinity = binding.get("cpu_affinity")
    if (
        isinstance(logical_cpu, bool)
        or not isinstance(logical_cpu, int)
        or logical_cpu != expected_cpu
        or not isinstance(affinity, list)
        or len(affinity) != 1
        or isinstance(affinity[0], bool)
        or affinity[0] != expected_cpu
    ):
        errors.append(f"{label} CPU affinity does not match planned logical CPU {expected_cpu}")
    key = binding.get("physical_core_key")
    if (
        not isinstance(key, list)
        or len(key) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) for value in key)
        or key != list(expected_core_key)
    ):
        errors.append(f"{label} physical package/core does not match its assigned rank")
    package = binding.get("physical_package_id")
    core = binding.get("core_id")
    if (
        isinstance(package, bool)
        or not isinstance(package, int)
        or package != expected_core_key[0]
        or isinstance(core, bool)
        or not isinstance(core, int)
        or core != expected_core_key[1]
    ):
        errors.append(f"{label} physical package/core fields do not match its assigned rank")
    if binding.get("node_name") != node_name:
        errors.append(f"{label} ran on a different node from its assigned rank")
    return errors


def verify_phase_bindings(
    rank_records: Sequence[Mapping[str, Any]],
    concurrency: int,
    node_name: str,
    planned_physical_cores: Sequence[Mapping[str, Any]],
    trajectory_records: Sequence[Mapping[str, Any]],
    attempts: Sequence[Mapping[str, Any]],
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    by_rank: dict[Any, Mapping[str, Any]] = {}
    for record in rank_records:
        rank = record.get("rank")
        if rank in by_rank:
            errors.append(f"duplicate rank telemetry for rank {rank}")
        by_rank[rank] = record
    if set(by_rank) != set(range(concurrency)):
        errors.append("rank telemetry does not cover every active rank")
    cores: list[tuple[int, int]] = []
    planned_by_rank = list(planned_physical_cores[:concurrency])
    if len(planned_by_rank) != concurrency:
        errors.append("planned physical-core selection does not cover every active rank")
    for rank in range(concurrency):
        record = by_rank.get(rank)
        if record is None:
            continue
        if rank >= len(planned_by_rank):
            continue
        planned = planned_by_rank[rank]
        expected_cpu = planned.get("logical_cpu")
        pair = planned.get("physical_core_key")
        if isinstance(expected_cpu, bool) or not isinstance(expected_cpu, int) or not isinstance(pair, list) or len(pair) != 2:
            errors.append(f"rank {rank} has an invalid planned physical-core binding")
            continue
        errors.extend(
            _binding_matches_expected(
                record,
                expected_cpu=expected_cpu,
                expected_core_key=pair,
                node_name=node_name,
                label=f"rank {rank}",
            )
        )
        if record.get("physical_core_key") != pair:
            errors.append(f"rank {rank} has no physical package/core identity")
        else:
            cores.append((pair[0], pair[1]))
    if len(cores) != concurrency or len(set(cores)) != concurrency:
        errors.append("active ranks do not occupy distinct physical cores")

    trajectory_by_id = {
        record.get("trajectory_id"): record for record in trajectory_records
    }
    attempts_by_id: dict[Any, Mapping[str, Any]] = {}
    for attempt in attempts:
        trajectory_id = attempt.get("trajectory_id")
        if trajectory_id in attempts_by_id:
            errors.append(f"duplicate attempt telemetry for {trajectory_id}")
        attempts_by_id[trajectory_id] = attempt
    for trajectory in canonical_trajectories():
        trajectory_id = trajectory["trajectory_id"]
        rank = trajectory["index"] % concurrency
        if rank >= len(planned_by_rank):
            continue
        planned = planned_by_rank[rank]
        expected_cpu = planned.get("logical_cpu")
        expected_pair = planned.get("physical_core_key")
        record = trajectory_by_id.get(trajectory_id)
        attempt = attempts_by_id.get(trajectory_id)
        payload = record.get("payload") if isinstance(record, Mapping) else None
        trajectory_binding = payload.get("cpu_binding") if isinstance(payload, Mapping) else None
        attempt_binding = attempt.get("cpu_binding") if isinstance(attempt, Mapping) else None
        if isinstance(expected_cpu, bool) or not isinstance(expected_cpu, int) or not isinstance(expected_pair, list) or len(expected_pair) != 2:
            errors.append(f"{trajectory_id} has no planned rank binding")
            continue
        errors.extend(
            _binding_matches_expected(
                trajectory_binding,
                expected_cpu=expected_cpu,
                expected_core_key=expected_pair,
                node_name=node_name,
                label=f"trajectory {trajectory_id}",
            )
        )
        errors.extend(
            _binding_matches_expected(
                attempt_binding,
                expected_cpu=expected_cpu,
                expected_core_key=expected_pair,
                node_name=node_name,
                label=f"attempt {trajectory_id}",
            )
        )
    return not errors, errors


def union_length(intervals: Sequence[Sequence[float]]) -> float:
    normalized: list[tuple[float, float]] = []
    for interval in intervals:
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            raise ValueError("I/O intervals must be [start, end] pairs")
        start, end = float(interval[0]), float(interval[1])
        if not math.isfinite(start) or not math.isfinite(end) or end < start:
            raise ValueError("I/O interval endpoints must be finite and ordered")
        normalized.append((start, end))
    normalized.sort()
    total = 0.0
    if not normalized:
        return total
    start, end = normalized[0]
    for next_start, next_end in normalized[1:]:
        if next_start > end:
            total += end - start
            start, end = next_start, next_end
        else:
            end = max(end, next_end)
    return total + end - start


def linux_wait4_rss_mib(ru_maxrss_kib: float | int | None) -> float | None:
    if ru_maxrss_kib is None:
        return None
    value = float(ru_maxrss_kib)
    if not math.isfinite(value) or value < 0:
        return None
    return value / 1024.0


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _safe_ratio(numerator: Any, denominator: Any) -> float | None:
    top, bottom = _finite_float(numerator), _finite_float(denominator)
    if top is None or bottom is None or bottom == 0.0:
        return None
    return top / bottom


def phase_metrics(
    concurrency: int,
    wall_s: float,
    trajectories: Sequence[Mapping[str, Any]],
    attempts: Sequence[Mapping[str, Any]],
    summary_write_interval: Sequence[float],
) -> dict[str, Any]:
    valid_count = sum(item.get("valid") is True for item in trajectories)
    rate = 3600.0 * valid_count / wall_s if wall_s > 0 else None
    core_rate = 3600.0 * valid_count / (concurrency * wall_s) if wall_s > 0 else None
    task_times = [
        value
        for attempt in attempts
        if (value := _finite_float(attempt.get("attempt_wall_s"))) is not None
    ]
    complete_timing = len(task_times) == DENOMINATOR and len(attempts) == DENOMINATOR
    if complete_timing and task_times:
        slowest = max(task_times)
        median = statistics.median(task_times)
        straggler = slowest / median if median > 0 else None
    else:
        slowest = None
        straggler = None
    worker_peaks = [
        value
        for item in trajectories
        if (value := _finite_float(item.get("vmhwm_mib"))) is not None
    ]
    wait4_peaks = [
        value
        for attempt in attempts
        if (value := linux_wait4_rss_mib(attempt.get("ru_maxrss_kib"))) is not None
    ]
    if len(wait4_peaks) >= concurrency and len(wait4_peaks) == DENOMINATOR:
        concurrent_peak = sum(sorted(wait4_peaks, reverse=True)[:concurrency])
    else:
        concurrent_peak = None
    if len(worker_peaks) >= concurrency and len(worker_peaks) == DENOMINATOR:
        vmhwm_upper_bound = sum(sorted(worker_peaks, reverse=True)[:concurrency])
    else:
        vmhwm_upper_bound = None
    child_intervals: list[Sequence[float]] = []
    child_io_s = 0.0
    for attempt in attempts:
        ckpt_interval = attempt.get("ckpt_read_interval")
        write_interval = attempt.get("trajectory_write_interval")
        for interval in (ckpt_interval, write_interval):
            if isinstance(interval, (list, tuple)) and len(interval) == 2:
                child_intervals.append(interval)
        for key in ("checkpoint_load_s", "atomic_json_write_s"):
            value = _finite_float(attempt.get(key))
            if value is not None:
                child_io_s += value
    summary_write_s = max(0.0, float(summary_write_interval[1]) - float(summary_write_interval[0]))
    io_intervals = child_intervals + [summary_write_interval]
    io_union_s = union_length(io_intervals)
    return {
        "fixed_denominator": DENOMINATOR,
        "valid_trajectories": valid_count,
        "valid_trajectories_per_hour": rate,
        "valid_trajectories_per_core_hour": core_rate,
        "scaling_efficiency": None,
        "optimization_speedup_p1": None,
        "failure_rate": (DENOMINATOR - valid_count) / DENOMINATOR,
        "task_timing_coverage_count": len(task_times),
        "task_timing_expected_count": DENOMINATOR,
        "slowest_task_wall_s": slowest,
        "straggler_ratio": straggler,
        "child_vmhwm_mib_count": len(worker_peaks),
        "child_vmhwm_median_mib": statistics.median(worker_peaks) if worker_peaks else None,
        "child_vmhwm_max_mib": max(worker_peaks) if worker_peaks else None,
        "wait4_ru_maxrss_mib_count": len(wait4_peaks),
        "wait4_ru_maxrss_median_mib": statistics.median(wait4_peaks) if wait4_peaks else None,
        "wait4_ru_maxrss_max_mib": max(wait4_peaks) if wait4_peaks else None,
        "concurrent_worker_rss_upper_bound_mib": concurrent_peak,
        "child_vmhwm_upper_bound_mib": vmhwm_upper_bound,
        "child_disk_io_s": child_io_s,
        "phase_summary_write_s": summary_write_s,
        "disk_io_s": child_io_s + summary_write_s,
        "wall_clock_io_union_s": io_union_s,
        "phase_wall_clock_io_union_fraction": io_union_s / wall_s if wall_s > 0 else None,
    }


def _bits_for_float(value: Any) -> str:
    import numpy as np

    array = np.asarray([value], dtype=np.float64)
    return f"{int(array.view(np.uint64)[0]):016x}"


def _native_state_record(solution: Any) -> dict[str, Any]:
    import numpy as np

    if solution is None or not getattr(solution, "all_models", None):
        raise ValueError("engine final state has no native PyBaMM model")
    model = solution.all_models[-1]
    vector = np.asarray(solution.all_ys[-1][:, -1], dtype=np.float64).reshape(-1)
    variables: list[dict[str, Any]] = []
    for variable, state_slices in getattr(model, "y_slices", {}).items():
        ranges = [
            [int(state_slice.start or 0), int(state_slice.stop)]
            for state_slice in state_slices
        ]
        variables.append(
            {
                "name": getattr(variable, "name", None),
                "slices": ranges,
                "shapes": [stop - start for start, stop in ranges],
            }
        )
    variables.sort(key=lambda item: (str(item["name"]), item["slices"]))
    layout = {
        "variable_names": [item["name"] for item in variables],
        "slices": [item["slices"] for item in variables],
        "shapes": [item["shapes"] for item in variables],
        "dtype": str(vector.dtype),
        "length": int(vector.size),
    }
    bits = [f"{int(item):016x}" for item in vector.view(np.uint64)]
    values = [float(item) if math.isfinite(float(item)) else None for item in vector]
    return {"values": values, "bits": bits, "layout": layout}


def _cycle_action(action_id: str, action: Any | None) -> Any:
    return action.to_record() if action is not None else action_id


def _cycle_record(
    record: Mapping[str, Any], action_id: str, action: Any | None, native_record: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    import numpy as np

    forward = record.get("forward") or {}
    steps = forward.get("step_results") or []
    normalized_steps = []
    for step in steps:
        normalized_steps.append(
            {
                "phase": step.get("phase"),
                "event_completed": step.get("event_completed"),
                "direction": step.get("direction"),
                "actual_termination": step.get("actual_termination"),
                "start_time_s": step.get("start_time_s"),
                "end_time_s": step.get("end_time_s"),
                "discharge_capacity_change_ah": step.get("discharge_capacity_change_ah"),
            }
        )
    discharge_steps = [
        step for step in steps if step.get("phase") in ("discharge_CC", "discharge_CV")
    ]
    net_capacity = None
    if [step.get("phase") for step in discharge_steps] == ["discharge_CC", "discharge_CV"]:
        net_capacity = math.fsum(float(step["discharge_capacity_change_ah"]) for step in discharge_steps)
    li = record.get("whole_cell_lithium_balance_residual_mol")
    boundary_update = record.get("boundary_update") or {}
    diagnostics = boundary_update.get("diagnostics") or {}
    pore = diagnostics.get("physical_pore_volume_conservation_residual_m3")
    time_value = record.get("model_time_s")
    audits = forward.get("negative_jtot_atol_audit") or []
    bits: dict[str, Any] = {}
    for name, value in (
        ("net_discharge_capacity_ah", net_capacity),
        ("cumulative_model_time_s", time_value),
        ("whole_cell_lithium_balance_residual_mol", li),
        ("physical_pore_volume_conservation_residual_m3", pore),
    ):
        if value is not None:
            bits[name] = f"{int(np.asarray([value], dtype=np.float64).view(np.uint64)[0]):016x}"
    handoff = record.get("handoff") or {}
    handoff_accepted = isinstance(handoff, Mapping) and all(
        _finite_float(handoff.get(key)) is not None
        for key in (
            "source_fraction", "target_fraction", "source_liquid_lithium_mol",
            "target_liquid_lithium_mol", "target_pore_volume_m3",
        )
    ) and isinstance(handoff.get("target_solid_lithium"), Mapping)
    return {
        "cycle_number": record.get("cycle_number"),
        "action": _cycle_action(action_id, action),
        "status": record.get("status"),
        "accepted_for_continuation": record.get("accepted_for_continuation"),
        "event_order": [step.get("phase") for step in normalized_steps],
        "termination_reasons": [step.get("actual_termination") for step in normalized_steps],
        "step_count": len(normalized_steps),
        "steps": normalized_steps,
        "cumulative_model_time_s": time_value,
        "net_discharge_capacity_ah": net_capacity,
        "whole_cell_lithium_balance_residual_mol": li,
        "physical_pore_volume_conservation_residual_m3": pore,
        "boundary_accepted": boundary_update.get("accepted") is True,
        "handoff_accepted": handoff_accepted,
        "tolerance_audit": audits,
        "float64_bits": bits,
    }


def _audit_gate(cycle: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    steps = cycle.get("steps") or []
    audits = cycle.get("tolerance_audit") or []
    if len(audits) != len(steps) or not steps:
        return ["tolerance audit does not cover every named event"]
    for index, (audit, step) in enumerate(zip(audits, steps, strict=True)):
        if (
            audit.get("step_index") != index
            or audit.get("phase") != step.get("phase")
            or not audit.get("run_key")
            or audit.get("negative_jtot_atol_a_m2") != 1e-10
            or audit.get("applied_before_solver_setup") is not True
        ):
            errors.append(f"event {index} lacks the registered pre-setup negative-jtot tolerance audit")
        values = audit.get("cv_current_atol_values")
        if not isinstance(values, list) or any(_finite_float(value) != 1e-12 for value in values):
            errors.append(f"event {index} has an invalid CV-current tolerance audit")
        if "CV" in str(step.get("phase")) and not values:
            errors.append(f"CV event {index} lacks the registered CV-current tolerance")
    return errors


def trajectory_gate_errors(payload: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    cycles = payload.get("cycle_records")
    if not isinstance(cycles, list) or len(cycles) != 10:
        errors.append("trajectory must contain cycles 201 through 210")
        cycles = cycles if isinstance(cycles, list) else []
    expected_cycles = list(range(201, 211))
    if [cycle.get("cycle_number") for cycle in cycles] != expected_cycles:
        errors.append("trajectory cycle numbering is incomplete or out of order")
    for cycle in cycles:
        cycle_no = cycle.get("cycle_number")
        prefix = f"cycle {cycle_no}"
        if cycle.get("status") != "completed" or cycle.get("accepted_for_continuation") is not True:
            errors.append(f"{prefix} was not accepted for continuation")
        if cycle.get("event_order") != list(EVENT_ORDER) or cycle.get("step_count") != 6:
            errors.append(f"{prefix} did not complete all six named events in order")
        if any(not reason for reason in cycle.get("termination_reasons") or ()):
            errors.append(f"{prefix} is missing a named-event termination reason")
        if cycle.get("boundary_accepted") is not True or cycle.get("handoff_accepted") is not True:
            errors.append(f"{prefix} boundary or handoff was not accepted")
        for key, limit in (
            ("whole_cell_lithium_balance_residual_mol", LI_TOLERANCE_MOL),
            ("physical_pore_volume_conservation_residual_m3", PORE_TOLERANCE_M3),
            ("cumulative_model_time_s", math.inf),
            ("net_discharge_capacity_ah", math.inf),
        ):
            value = _finite_float(cycle.get(key))
            if value is None:
                errors.append(f"{prefix} is missing finite {key}")
            elif abs(value) > limit:
                errors.append(f"{prefix} exceeds {key} conservation tolerance")
        for step_index, step in enumerate(cycle.get("steps") or ()):
            for key in ("start_time_s", "end_time_s"):
                if _finite_float(step.get(key)) is None:
                    errors.append(f"{prefix} event {step_index} is missing finite {key}")
            if step.get("event_completed") is not True:
                errors.append(f"{prefix} event {step_index} was not accepted")
            if step.get("phase") in ("discharge_CC", "discharge_CV") and _finite_float(
                step.get("discharge_capacity_change_ah")
            ) is None:
                errors.append(f"{prefix} event {step_index} is missing discharge capacity")
        errors.extend(f"{prefix}: {message}" for message in _audit_gate(cycle))
    native = payload.get("native_state")
    if not isinstance(native, Mapping):
        errors.append("final native state is missing")
    else:
        values = native.get("values")
        bits = native.get("bits")
        layout = native.get("layout")
        if not isinstance(values, list) or not values or any(_finite_float(value) is None for value in values):
            errors.append("final native state vector is missing or non-finite")
        if not isinstance(bits, list) or len(bits) != (len(values) if isinstance(values, list) else -1):
            errors.append("final native state float64 bit patterns are incomplete")
        if not isinstance(layout, Mapping) or layout.get("dtype") != "float64" or layout.get("length") != len(values or ()):
            errors.append("final native state layout metadata is incomplete")
        if isinstance(layout, Mapping) and not all(
            isinstance(layout.get(key), list) for key in ("variable_names", "slices", "shapes")
        ):
            errors.append("final native state variable/slice/shape layout is incomplete")
    if payload.get("valid") is not True:
        errors.append("trajectory was marked invalid by its child")
    return errors


def _numeric_diagnostics(left: Sequence[Any], right: Sequence[Any], path: str) -> tuple[float | None, dict[str, Any] | None]:
    max_diff: float | None = 0.0
    first: dict[str, Any] | None = None
    if len(left) != len(right):
        return None, {"path": path, "left_length": len(left), "right_length": len(right)}
    for index, (a, b) in enumerate(zip(left, right, strict=True)):
        av, bv = _finite_float(a), _finite_float(b)
        if av is None or bv is None:
            return None, {"path": path, "index": index, "left": a, "right": b}
        diff = abs(av - bv)
        max_diff = max(max_diff or 0.0, diff)
        if diff != 0.0 and first is None:
            first = {"path": path, "index": index, "left": av, "right": bv, "abs_diff": diff}
    return max_diff, first


def compare_optimized_trajectories(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    max_diff = 0.0
    first_mismatch = None
    for key in ("cell_id", "action_id"):
        if left.get(key) != right.get(key):
            errors.append(f"paired trajectories differ on {key}")
    left_cycles, right_cycles = left.get("cycle_records") or [], right.get("cycle_records") or []
    if len(left_cycles) != len(right_cycles):
        errors.append("paired trajectories have different cycle counts")
    for index, (a, b) in enumerate(zip(left_cycles, right_cycles)):
        for key in (
            "cycle_number", "action", "event_order", "termination_reasons", "step_count", "status",
            "accepted_for_continuation",
        ):
            if a.get(key) != b.get(key):
                errors.append(f"cycle {index} differs on {key}")
        for key in (
            "net_discharge_capacity_ah", "cumulative_model_time_s",
            "whole_cell_lithium_balance_residual_mol", "physical_pore_volume_conservation_residual_m3",
        ):
            if (a.get("float64_bits") or {}).get(key) != (b.get("float64_bits") or {}).get(key):
                errors.append(f"cycle {index} float64 bits differ on {key}")
                if first_mismatch is None:
                    first_mismatch = {
                        "path": f"cycle_records[{index}].float64_bits.{key}",
                        "left_bits": (a.get("float64_bits") or {}).get(key),
                        "right_bits": (b.get("float64_bits") or {}).get(key),
                    }
            av, bv = _finite_float(a.get(key)), _finite_float(b.get(key))
            if av is not None and bv is not None:
                max_diff = max(max_diff, abs(av - bv))
                if av != bv and first_mismatch is None:
                    first_mismatch = {"path": f"cycle_records[{index}].{key}", "left": av, "right": bv}
    left_native, right_native = left.get("native_state") or {}, right.get("native_state") or {}
    if left_native.get("layout") != right_native.get("layout"):
        errors.append("final native-vector layout differs")
        if first_mismatch is None:
            first_mismatch = {
                "path": "native_state.layout",
                "left": left_native.get("layout"),
                "right": right_native.get("layout"),
            }
    left_bits, right_bits = left_native.get("bits") or [], right_native.get("bits") or []
    if left_bits != right_bits:
        errors.append("final native-state float64 bits differ")
        if first_mismatch is None:
            mismatch_index = next(
                (index for index, (a, b) in enumerate(zip(left_bits, right_bits)) if a != b),
                min(len(left_bits), len(right_bits)),
            )
            first_mismatch = {
                "path": "native_state.bits",
                "index": mismatch_index,
                "left_bits": left_bits[mismatch_index] if mismatch_index < len(left_bits) else None,
                "right_bits": right_bits[mismatch_index] if mismatch_index < len(right_bits) else None,
            }
    native_diff, _ = _numeric_diagnostics(
        left_native.get("values") or [], right_native.get("values") or [], "native_state.values"
    )
    if native_diff is None:
        max_diff_out = None
    else:
        max_diff = max(max_diff, native_diff)
        max_diff_out = max_diff
    return {
        "passed": not errors,
        "errors": errors,
        "max_abs_diff": max_diff_out,
        "first_mismatch": first_mismatch,
    }


def compare_baseline_optimized(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    max_native_diff, first_native = _numeric_diagnostics(
        (left.get("native_state") or {}).get("values") or [],
        (right.get("native_state") or {}).get("values") or [],
        "native_state.values",
    )
    left_cycles, right_cycles = left.get("cycle_records") or [], right.get("cycle_records") or []
    if len(left_cycles) != len(right_cycles):
        errors.append("paired trajectories have different cycle counts")
    for index, (a, b) in enumerate(zip(left_cycles, right_cycles)):
        for key in (
            "cycle_number", "action", "event_order", "termination_reasons", "step_count", "status",
            "accepted_for_continuation",
        ):
            if a.get(key) != b.get(key):
                errors.append(f"cycle {index} differs on {key}")
        for key, tolerance in (
            ("net_discharge_capacity_ah", CAPACITY_TOLERANCE_AH),
            ("cumulative_model_time_s", TIME_TOLERANCE_S),
            ("whole_cell_lithium_balance_residual_mol", LI_TOLERANCE_MOL),
            ("physical_pore_volume_conservation_residual_m3", PORE_TOLERANCE_M3),
        ):
            av, bv = _finite_float(a.get(key)), _finite_float(b.get(key))
            if av is None or bv is None:
                errors.append(f"cycle {index} lacks finite {key}")
            elif abs(av - bv) > tolerance:
                errors.append(f"cycle {index} exceeds {key} paired tolerance")
        for step_index, (step_a, step_b) in enumerate(zip(a.get("steps") or [], b.get("steps") or [])):
            for key in ("start_time_s", "end_time_s"):
                av, bv = _finite_float(step_a.get(key)), _finite_float(step_b.get(key))
                if av is None or bv is None or abs(av - bv) > TIME_TOLERANCE_S:
                    errors.append(f"cycle {index} step {step_index} exceeds {key} paired tolerance")
        for key, limit in (
            ("whole_cell_lithium_balance_residual_mol", LI_TOLERANCE_MOL),
            ("physical_pore_volume_conservation_residual_m3", PORE_TOLERANCE_M3),
        ):
            av, bv = _finite_float(a.get(key)), _finite_float(b.get(key))
            if av is not None and abs(av) > limit:
                errors.append(f"baseline cycle {index} exceeds its {key} conservation gate")
            if bv is not None and abs(bv) > limit:
                errors.append(f"optimized cycle {index} exceeds its {key} conservation gate")
    return {
        "passed": not errors,
        "errors": errors,
        "final_native_state_max_abs_diff": max_native_diff,
        "final_native_state_first_mismatch": first_native,
    }


def _checkpoint_components(checkpoint: Any, cell_id: int) -> dict[str, Any]:
    import numpy as np
    from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020

    from cccv_simulation.composite_anode_mechanics import FROZEN_GR_SIOX_MODE_NAME
    from cccv_simulation.config import load_p2d_runtime_config
    from cccv_simulation.endpoint_target import (
        DEFAULT_PRIOR_CONFIG,
        DEFAULT_SIMULATION_CONFIG,
        _build_cell_rpt_11d_draw_from_coords,
    )
    from cccv_simulation.equation_diagnostic import EquationDiagnosticSpec
    from cccv_simulation.wetted_domain_forward import build_registered_idaklu_solver
    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from identification_11d.endpoint_sbi import decode_endpoint_11d_candidate
    from identification_7d.fixed_parameters import (
        PyBaMMFunctionHypothesis,
        RPT100MechanisticInitialState,
        RPT100ReservoirState,
        build_endpoint_fixed_parameter_candidate,
        build_joule_mj1_7d_fixed_parameter_candidate,
    )

    provenance = dict(checkpoint.provenance)
    protocol_history = str(provenance.get("protocol_code") or "")
    if len(protocol_history) != 5:
        raise ValueError(f"cell {cell_id} checkpoint has no registered five-letter history")
    coordinates = np.asarray(provenance["sampling_coordinates_11d"], dtype=np.float64)
    prior_config = load_prior_config(REPO_ROOT / DEFAULT_PRIOR_CONFIG)
    sim_cfg, base_cfg, domain_cfg, _ = load_p2d_runtime_config(
        REPO_ROOT / DEFAULT_SIMULATION_CONFIG, root=REPO_ROOT
    )
    solver_cfg = dict(sim_cfg["solver"])
    seven_d = tuple(float(value) for value in checkpoint.seven_d_log10_values)
    mech_state = RPT100MechanisticInitialState(
        **base_cfg["mechanistic_state"]["values"],
        source_status=base_cfg["mechanistic_state"]["source_status"],
        field_provenance=base_cfg["mechanistic_state"]["field_provenance"],
    )
    reservoir_state = RPT100ReservoirState(
        **base_cfg["reservoir_state"]["values"],
        source_status=base_cfg["reservoir_state"]["source_status"],
        field_provenance=base_cfg["reservoir_state"]["field_provenance"],
    )
    draw = _build_cell_rpt_11d_draw_from_coords(
        coords=coordinates,
        prior_config=prior_config,
        cell_id=cell_id,
        rpt_cycle=200,
        protocol_history=protocol_history,
        summary_meta={"eleven_d_source": "p1_02_rpt200_continuation_tail"},
    )
    overrides = {
        "Negative electrode volume change": PyBaMMFunctionHypothesis(
            function=graphite_volume_change_Ai2020,
            source_reference="PyBaMM OKane2022 Ai2020",
            status="source_transfer_hypothesis",
            rationale=str(
                sim_cfg.get(
                    "negative_volume_change_function",
                    "PyBaMM26.4.3_OKane2022_graphite_volume_change_Ai2020_transfer_hypothesis",
                )
            ),
        )
    }
    base_candidate = build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=draw,
        mechanistic_state=mech_state,
        reservoir_state=reservoir_state,
        seven_d_log10_values=seven_d,
        seven_d_role="native_checkpoint_preserved",
        plating_state_scale_mol_m3=base_cfg["plating_state_scale_mol_m3"],
        function_overrides=overrides,
    )
    decoded = decode_endpoint_11d_candidate(coordinates, prior_config=prior_config)
    candidate = build_endpoint_fixed_parameter_candidate(
        source_parameter_values=base_candidate.parameter_values,
        sampling_parameter_names=decoded.parameter_names,
        physical_parameters_by_name=decoded.physical_parameters_by_name,
        seven_d_log10_values=seven_d,
        seven_d_role="explicit_prior_draw",
        sei_reference_thickness_m=float(checkpoint.sei_reference_thickness_m),
    )

    def solver_factory():
        solver = build_registered_idaklu_solver(
            rtol=float(solver_cfg["rtol"]),
            atol=float(solver_cfg["atol"]),
            root_tol=float(solver_cfg["registered_algebraic_root_tol"]),
            root_step_tol=float(solver_cfg["registered_algebraic_root_step_tol"]),
        )
        options = getattr(solver, "options", {})
        if options.get("num_threads") != 1 or options.get("num_solvers") != 1:
            raise RuntimeError("registered IDAKLU solver must use num_threads=1 and num_solvers=1")
        return solver

    return {
        "candidate": candidate,
        "protocol_history": protocol_history,
        "solver_factory": solver_factory,
        "var_pts": dict(solver_cfg["var_pts"]),
        "amount_tolerance_mol": float(domain_cfg["amount_tolerance_mol"]),
        "volume_tolerance_m3": float(domain_cfg["volume_tolerance_m3"]),
        "ec_partial_molar_volume_m3_mol": float(domain_cfg["ec_partial_molar_volume_m3_mol"]),
        "max_step_duration": solver_cfg["max_step_duration"],
        "equation_diagnostic": EquationDiagnosticSpec(
            track="joule_mj1_frozen_composite_mechanics",
            candidate_id=FROZEN_GR_SIOX_MODE_NAME,
            graphite_volume_stress_mode=FROZEN_GR_SIOX_MODE_NAME,
        ),
        "seven_d_source": {"role": "native_checkpoint_preserved", "seven_d_log10": list(seven_d)},
        "solver_cfg": solver_cfg,
    }


def _make_engine(checkpoint: Any, components: Mapping[str, Any], *, cell_id: int,
                 reuse_step_runtime: bool, reuse_audit_model: bool, action_code: str | None = None):
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine

    return JouleMj1CCCVEngine(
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
        counterfactual_protocol_code=action_code,
        research_full_nominal_rpt_tail=True,
        reuse_step_runtime=reuse_step_runtime,
        reuse_audit_model=reuse_audit_model,
    )


def _load_allowed_checkpoint(json_path: Path, results_dir: Path, cell_id: int):
    paths = validate_checkpoint_paths(json_path, results_dir, cell_id)
    _split_membership(results_dir)
    # The loader performs the trusted-local cloudpickle read only after both
    # the JSON and pickle paths have passed the canonical allowlist check.
    from cccv_simulation.endpoint_state import load_endpoint_checkpoint

    checkpoint = load_endpoint_checkpoint(paths["json"])
    if checkpoint.provenance.get("cell_id") != cell_id or checkpoint.provenance.get("rpt_cycle") != 200:
        raise ValueError("checkpoint provenance does not match the canonical cell/RPT200 identity")
    if checkpoint.provenance.get("next_m_cycle") != 201:
        raise ValueError("checkpoint provenance is not qualified to start cycle 201")
    return checkpoint


def preflight(results_dir: str | Path) -> dict[str, Any]:
    from cccv_simulation.ageing_forward import _m_cycle_start_provenance
    from cccv_simulation.rpt_protocol import ContinuousCCCVAction

    root = Path(results_dir).expanduser().resolve()
    split_info = _split_membership(root)
    checkpoints: dict[int, Any] = {}
    component_cache: dict[int, dict[str, Any]] = {}
    checkpoint_paths = canonical_checkpoint_paths(root)
    for cell_id in CELL_ORDER:
        checkpoints[cell_id] = _load_allowed_checkpoint(checkpoint_paths[cell_id]["json"], root, cell_id)
        component_cache[cell_id] = _checkpoint_components(checkpoints[cell_id], cell_id)
    trajectories = []
    for item in canonical_trajectories():
        cell_id, action_id = item["cell_id"], item["action_id"]
        checkpoint, components = checkpoints[cell_id], component_cache[cell_id]
        protocol_code = action_id if action_id in ("M", "D", "H") else "M"
        _m_cycle_start_provenance(
            dict(checkpoint.provenance),
            201,
            cell_id=cell_id,
            protocol_code=protocol_code,
            history_code=components["protocol_history"],
            allow_counterfactual_transition=True,
        )
        engine = _make_engine(
            checkpoint,
            components,
            cell_id=cell_id,
            reuse_step_runtime=True,
            reuse_audit_model=True,
            action_code=action_id if action_id in ("M", "D", "H") else None,
        )
        action_plan_validated = True
        if action_id == "A5":
            action = ContinuousCCCVAction(1.50, 3.90, "A5")
            branch = engine.fork_continuous_actions([action] * 10)
            action_plan_validated = len(branch._counterfactual_planned_actions) == 10
        trajectories.append(
            {
                "cell_id": cell_id,
                "action_id": action_id,
                "engine_constructed": True,
                "starting_cycle": engine.last_accepted_cycle,
                "research_full_nominal_rpt_tail": engine._research_full_nominal_rpt_tail,
                "action_and_provenance_validated": action_plan_validated,
                "solver_setup": False,
                "solve_count": 0,
            }
        )
    return {
        "status": "passed",
        "contract_version": 2,
        "contract_digest": CONTRACT_DIGEST,
        "simulation_executed": False,
        "solver_setup": False,
        "solve_count": 0,
        "split_membership": split_info,
        "checkpoint_count": len(checkpoints),
        "trajectory_construction_count": len(trajectories),
        "trajectories": trajectories,
    }


def _native_failure_record() -> dict[str, Any]:
    return {"values": [], "bits": [], "layout": {"variable_names": [], "slices": [], "shapes": [], "dtype": "float64", "length": 0}}


def run_child(
    *,
    checkpoint_path: Path,
    results_dir: Path,
    cell_id: int,
    action_id: str,
    optimized: bool,
    trajectory_path: Path,
    telemetry_path: Path,
    staging_dir: Path,
    pin_cpu: int,
) -> int:
    _set_single_thread_environment()
    binding = verify_single_cpu_affinity(pin_cpu)
    paths = validate_checkpoint_paths(checkpoint_path, results_dir, cell_id)
    _split_membership(results_dir)
    ckpt_read_started: float | None = None
    telemetry: dict[str, Any] = {"cpu_binding": binding}
    try:
        from cccv_simulation.endpoint_state import load_endpoint_checkpoint

        ckpt_read_started = time.perf_counter()
        checkpoint = load_endpoint_checkpoint(paths["json"])
        ckpt_read_end = time.perf_counter()
        telemetry["ckpt_read_interval"] = [ckpt_read_started, ckpt_read_end]
        telemetry["ckpt_read_start_mono"] = ckpt_read_started
        telemetry["ckpt_read_end_mono"] = ckpt_read_end
        telemetry["checkpoint_load_s"] = ckpt_read_end - ckpt_read_started
        if checkpoint.provenance.get("cell_id") != cell_id or checkpoint.provenance.get("rpt_cycle") != 200:
            raise ValueError("checkpoint provenance does not match the canonical cell/RPT200 identity")
        if checkpoint.provenance.get("next_m_cycle") != 201:
            raise ValueError("checkpoint provenance is not qualified to start cycle 201")
        from cccv_simulation.spatial_average import corrected_spatial_averages
        from cccv_simulation.rpt_protocol import ContinuousCCCVAction

        components = _checkpoint_components(checkpoint, cell_id)
        engine = _make_engine(
            checkpoint,
            components,
            cell_id=cell_id,
            reuse_step_runtime=optimized,
            reuse_audit_model=optimized,
            action_code=action_id if action_id in ("M", "D", "H") else None,
        )
        action = ContinuousCCCVAction(1.50, 3.90, "A5") if action_id == "A5" else None
        if action_id not in ACTION_ORDER:
            raise ValueError("trajectory action is outside the canonical action list")
        run_engine = engine
        if action is not None:
            run_engine = engine.fork_continuous_actions([action] * 10)
        with corrected_spatial_averages():
            if action is None:
                interval = run_engine.run_counterfactual_interval(cycles=10, protocol_code=action_id)
            else:
                interval = run_engine.run_continuous_action_interval([action] * 10)
        cycle_records = [
            _cycle_record(record, action_id, action)
            for record in interval.get("cycle_records", ())
        ]
        native = _native_state_record(run_engine.state)
        for cycle in cycle_records:
            cycle["float64_bits"].update(
                {
                    key: _bits_for_float(cycle[key])
                    for key in (
                        "net_discharge_capacity_ah",
                        "cumulative_model_time_s",
                        "whole_cell_lithium_balance_residual_mol",
                        "physical_pore_volume_conservation_residual_m3",
                    )
                    if cycle.get(key) is not None
                }
            )
        payload: dict[str, Any] = {
            "schema_version": 1,
            "trajectory_id": f"cell_{cell_id}_{action_id}",
            "cell_id": cell_id,
            "action_id": action_id,
            "action": _cycle_action(action_id, action),
            "optimized": optimized,
            "status": interval.get("status"),
            "cycles_requested": interval.get("cycles_requested"),
            "cycles_completed": interval.get("cycles_completed"),
            "cycle_records": cycle_records,
            "native_state": native,
            "source_checkpoint": str(paths["json"]),
            "cpu_binding": binding,
        }
        payload["failure_reasons"] = trajectory_gate_errors({**payload, "valid": True})
        payload["valid"] = not payload["failure_reasons"]
    except Exception as exc:
        if ckpt_read_started is not None:
            ckpt_read_end = time.perf_counter()
            telemetry.setdefault("ckpt_read_interval", [ckpt_read_started, ckpt_read_end])
            telemetry.setdefault("ckpt_read_start_mono", ckpt_read_started)
            telemetry.setdefault("ckpt_read_end_mono", ckpt_read_end)
            telemetry.setdefault("checkpoint_load_s", ckpt_read_end - ckpt_read_started)
        payload = {
            "schema_version": 1,
            "trajectory_id": f"cell_{cell_id}_{action_id}",
            "cell_id": cell_id,
            "action_id": action_id,
            "status": "worker_exception",
            "cycles_requested": 10,
            "cycles_completed": 0,
            "cycle_records": [],
            "native_state": _native_failure_record(),
            "cpu_binding": binding,
            "failure_reasons": [f"{type(exc).__name__}: {exc}"],
            "failure_traceback": traceback.format_exc(),
            "valid": False,
        }
    payload["vmhwm_mib"] = _read_vmhwm_mib()
    write_interval = atomic_json_write(trajectory_path, payload)
    telemetry["trajectory_write_interval"] = list(write_interval)
    telemetry["trajectory_write_start_mono"] = write_interval[0]
    telemetry["trajectory_write_end_mono"] = write_interval[1]
    telemetry["atomic_json_write_s"] = write_interval[1] - write_interval[0]
    telemetry["trajectory_path"] = str(trajectory_path)
    telemetry["trajectory_valid"] = payload.get("valid") is True
    telemetry["vmhwm_mib"] = payload.get("vmhwm_mib")
    telemetry["child_exit_code"] = 0 if payload.get("valid") is True else 1
    atomic_json_write(telemetry_path, telemetry)
    return int(telemetry["child_exit_code"])


def _read_vmhwm_mib() -> float | None:
    try:
        lines = Path("/proc/self/status").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) / 1024.0
    return None


def run_rank(
    *,
    phase_name: str,
    concurrency: int,
    staging_dir: Path,
    results_dir: Path,
    rank_value: int | None = None,
    pin_cpu: int,
) -> int:
    _set_single_thread_environment()
    if phase_name not in {phase[0] for phase in PHASES}:
        raise ValueError("unknown scaling phase")
    phase = next(item for item in PHASES if item[0] == phase_name)
    if concurrency != phase[3]:
        raise ValueError("rank concurrency differs from the frozen phase plan")
    rank = int(os.environ["SLURM_PROCID"] if rank_value is None else rank_value)
    if not 0 <= rank < concurrency:
        raise ValueError("rank is outside the frozen concurrency plan")
    binding = verify_single_cpu_affinity(pin_cpu)
    phase_dir = staging_dir / phase_name
    logs_dir = phase_dir / "logs"
    traj_dir = phase_dir / "trajectories"
    telemetry_dir = phase_dir / "telemetry"
    for directory in (logs_dir, traj_dir, telemetry_dir):
        directory.mkdir(parents=True, exist_ok=True)
    attempts: list[dict[str, Any]] = []
    trajectories = canonical_trajectories()
    for index in static_round_robin_indices(rank, concurrency):
        item = trajectories[index]
        trajectory_path = traj_dir / f"{item['trajectory_id']}.json"
        child_telemetry_path = telemetry_dir / f"{item['trajectory_id']}.child.json"
        attempt_path = telemetry_dir / f"{item['trajectory_id']}.attempt.json"
        log_path = logs_dir / f"{item['trajectory_id']}.log"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--run-child",
            "--checkpoint-path",
            str(canonical_checkpoint_paths(results_dir)[item["cell_id"]]["json"]),
            "--results-dir",
            str(results_dir),
            "--cell-id",
            str(item["cell_id"]),
            "--action-id",
            item["action_id"],
            "--trajectory-path",
            str(trajectory_path),
            "--telemetry-path",
            str(child_telemetry_path),
            "--staging-dir",
            str(staging_dir),
        ]
        if phase[1]:
            command.append("--optimized")
        command.extend(("--pin-cpu", str(pin_cpu)))
        env = os.environ.copy()
        for name in THREAD_ENV_VARS:
            env[name] = "1"
        attempt_started = time.perf_counter()
        return_code: int
        ru_maxrss_kib: float | None = None
        failure_traceback = None
        try:
            with log_path.open("wb") as log_handle:
                child = subprocess.Popen(command, cwd=REPO_ROOT, env=env, stdout=log_handle, stderr=subprocess.STDOUT)
                waited_pid, status, usage = os.wait4(child.pid, 0)
                if waited_pid != child.pid:
                    raise RuntimeError("wait4 returned a different child process")
                return_code = os.waitstatus_to_exitcode(status)
                child.returncode = return_code
                ru_maxrss_kib = float(usage.ru_maxrss)
        except Exception:
            return_code = 127
            failure_traceback = traceback.format_exc()
            with log_path.open("a", encoding="utf-8") as log_handle:
                log_handle.write(failure_traceback)
        attempt_ended = time.perf_counter()
        try:
            child_telemetry = _load_json(child_telemetry_path) if child_telemetry_path.is_file() else {}
        except Exception:
            child_telemetry = {}
        attempt = {
            "rank": rank,
            "trajectory_index": index,
            "trajectory_id": item["trajectory_id"],
            "cell_id": item["cell_id"],
            "action_id": item["action_id"],
            "attempt_number": 1,
            "attempt_start_mono": attempt_started,
            "attempt_end_mono": attempt_ended,
            "attempt_wall_s": attempt_ended - attempt_started,
            "exit_code": return_code,
            "ru_maxrss_kib": ru_maxrss_kib,
            "log_path": str(log_path),
            "failure_traceback": failure_traceback,
            **child_telemetry,
        }
        atomic_json_write(attempt_path, attempt)
        attempts.append(attempt)
    rank_record = {
        "rank": rank,
        "concurrency": concurrency,
        "phase_name": phase_name,
        **binding,
        "attempt_count": len(attempts),
        "attempts": attempts,
        "rank_exit_code": 0 if all(item["exit_code"] == 0 for item in attempts) else 1,
    }
    atomic_json_write(phase_dir / "telemetry" / f"rank_{rank}.json", rank_record)
    return rank_record["rank_exit_code"]


def _read_phase_files(phase_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rank_files = sorted((phase_dir / "telemetry").glob("rank_*.json"))
    attempt_files = sorted((phase_dir / "telemetry").glob("*.attempt.json"))
    ranks = [_load_json(path) for path in rank_files]
    attempts = [_load_json(path) for path in attempt_files]
    return ranks, attempts


def _trajectory_records(phase_dir: Path) -> list[dict[str, Any]]:
    records = []
    for item in canonical_trajectories():
        path = phase_dir / "trajectories" / f"{item['trajectory_id']}.json"
        if not path.is_file():
            records.append({**item, "artifact_path": str(path), "valid": False, "failure_reasons": ["missing trajectory artifact"]})
            continue
        try:
            payload = _load_json(path)
            errors = trajectory_gate_errors(payload)
            records.append(
                {
                    **item,
                    "artifact_path": str(path),
                    "valid": not errors,
                    "failure_reasons": errors,
                    "vmhwm_mib": payload.get("vmhwm_mib"),
                    "payload": payload,
                }
            )
        except Exception as exc:
            records.append(
                {
                    **item,
                    "artifact_path": str(path),
                    "valid": False,
                    "failure_reasons": [f"artifact read error: {type(exc).__name__}: {exc}"],
                }
            )
    return records


def _read_attempts_from_rank_records(rank_records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [dict(attempt) for rank in rank_records for attempt in rank.get("attempts", ())]


def _attempt_schedule_gate(
    attempts: Sequence[Mapping[str, Any]], concurrency: int | None = None
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    ids = [attempt.get("trajectory_id") for attempt in attempts]
    expected = [item["trajectory_id"] for item in canonical_trajectories()]
    if len(ids) != DENOMINATOR:
        errors.append(f"expected {DENOMINATOR} attempts, observed {len(ids)}")
    if set(ids) != set(expected):
        errors.append("attempt set differs from the canonical trajectory denominator")
    if len(set(ids)) != len(ids):
        errors.append("duplicate trajectory attempt detected")
    if any(attempt.get("attempt_number") != 1 for attempt in attempts):
        errors.append("attempt count exceeded the one-attempt cap")
    if concurrency is not None:
        expected_index = {item["trajectory_id"]: item["index"] for item in canonical_trajectories()}
        per_rank = {rank: 0 for rank in range(concurrency)}
        for attempt in attempts:
            trajectory_id = attempt.get("trajectory_id")
            rank = attempt.get("rank")
            if trajectory_id not in expected_index or isinstance(rank, bool) or not isinstance(rank, int):
                errors.append("attempt lacks a canonical trajectory index or integer rank")
                continue
            if rank != expected_index[trajectory_id] % concurrency:
                errors.append(f"{trajectory_id} violates static round-robin rank assignment")
            if rank in per_rank:
                per_rank[rank] += 1
        if any(count != DENOMINATOR // concurrency for count in per_rank.values()):
            errors.append("rank attempt counts differ from the static round-robin schedule")
    return not errors, errors


def _phase_report_markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Issue 36 Round 3 Scaling Harness",
        "",
        f"- Status: `{summary.get('status')}`",
        f"- Contract digest: `{summary.get('contract_digest')}`",
        f"- Ledger round: `{summary.get('ledger_round')}`",
        f"- Fixed trajectory denominator: `{DENOMINATOR}`",
        f"- Selected physical-core CPUs: `{summary.get('selected_physical_core_cpus')}`",
        f"- No-SMT-contention scope: `{(summary.get('node_cpu_topology') or {}).get('no_smt_contention_scope')}`",
        f"- Warm-up pre-read: `{summary.get('warmup_preread_s')}` s",
        "",
        "| Phase | P | Valid/16 | Wall (s) | Valid trajectories/hour | Core-hour rate | Efficiency | Failure rate | Straggler ratio | RSS upper bound (MiB) | I/O union fraction |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, phase in summary.get("phases", {}).items():
        metrics = phase.get("metrics", {})
        lines.append(
            "| {name} | {p} | {valid}/16 | {wall} | {rate} | {core} | {eff} | {failure} | {strag} | {rss} | {io} |".format(
                name=name,
                p=phase.get("concurrency"),
                valid=metrics.get("valid_trajectories", 0),
                wall=phase.get("wall_s"),
                rate=metrics.get("valid_trajectories_per_hour"),
                core=metrics.get("valid_trajectories_per_core_hour"),
                eff=metrics.get("scaling_efficiency"),
                failure=metrics.get("failure_rate"),
                strag=metrics.get("straggler_ratio"),
                rss=metrics.get("concurrent_worker_rss_upper_bound_mib"),
                io=metrics.get("phase_wall_clock_io_union_fraction"),
            )
        )
    lines.extend(("", "## Gates", ""))
    for name, passed in summary.get("gates", {}).items():
        lines.append(f"- `{name}`: `{'PASS' if passed else 'FAIL'}`")
    accounting = summary.get("slurm_accounting") or summary.get("sacct")
    if accounting:
        lines.extend(
            (
                "",
                "## Slurm accounting",
                "",
                f"- Job ID: `{accounting.get('slurm_job_id')}`",
                f"- Node(s): `{accounting.get('nodelist')}`",
                f"- State / exit code: `{accounting.get('state')}` / `{accounting.get('exit_code')}`",
                f"- Elapsed: `{accounting.get('elapsed_s')}` s",
                f"- AllocCPUS / AllocTRES: `{accounting.get('alloc_cpus')}` / `{accounting.get('alloc_tres')}`",
                f"- Billing CPUs: `{accounting.get('billing_cpus')}`",
                f"- Slurm allocated CPU-hours: `{accounting.get('slurm_allocated_cpu_hours')}`",
                f"- Slurm billed CPU-hours: `{accounting.get('slurm_billed_cpu_hours')}`",
                f"- Selected physical-core capacity-hours: `{accounting.get('selected_physical_core_capacity_hours')}`",
                f"- Active phase physical-core-hours: `{accounting.get('active_phase_physical_core_hours')}`",
            )
        )
    failures = summary.get("failures") or []
    if failures:
        lines.extend(("", "## Failures", ""))
        lines.extend(f"- {failure}" for failure in failures)
    lines.append("")
    return "\n".join(lines)


def _default_phase_launcher(
    commands: Sequence[Sequence[str]], env: Mapping[str, str], phase_dir: Path
) -> list[dict[str, Any]]:
    """Launch every planned rank directly and preserve its real process result."""
    logs_dir = phase_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    launched: list[tuple[int, subprocess.Popen[Any], Path]] = []
    results: list[dict[str, Any]] = []
    with ExitStack() as stack:
        for command in commands:
            argv = list(command)
            try:
                rank = int(argv[argv.index("--rank") + 1])
            except (ValueError, IndexError):
                rank = len(results) + len(launched)
            log_path = logs_dir / f"rank_{rank}.log"
            try:
                log_handle = stack.enter_context(log_path.open("wb"))
                process = subprocess.Popen(
                    argv,
                    cwd=REPO_ROOT,
                    env=dict(env),
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                )
            except Exception:
                failure = traceback.format_exc()
                try:
                    with log_path.open("ab") as log_handle:
                        log_handle.write(failure.encode("utf-8", errors="replace"))
                except OSError:
                    pass
                results.append(
                    {
                        "rank": rank,
                        "exit_code": 127,
                        "log_path": str(log_path),
                        "launcher_traceback": failure,
                    }
                )
                continue
            launched.append((rank, process, log_path))
        for rank, process, log_path in launched:
            try:
                exit_code = int(process.wait())
                result = {"rank": rank, "exit_code": exit_code, "log_path": str(log_path)}
            except Exception:
                result = {
                    "rank": rank,
                    "exit_code": 127,
                    "log_path": str(log_path),
                    "launcher_traceback": traceback.format_exc(),
                }
            results.append(result)
    return sorted(results, key=lambda item: item["rank"])


def _pre_read_checkpoints(results_dir: Path) -> float:
    paths = canonical_checkpoint_paths(results_dir)
    started = time.perf_counter()
    for cell_id in CELL_ORDER:
        pair = validate_checkpoint_paths(paths[cell_id]["json"], results_dir, cell_id)
        for path in (pair["json"], pair["pickle"]):
            with path.open("rb") as handle:
                while handle.read(1024 * 1024):
                    pass
    return time.perf_counter() - started


def run_all(
    *,
    staging_dir: str | Path,
    output_dir: str | Path,
    contract_digest: str,
    ledger_round: int,
    results_dir: str | Path,
    phase_launcher: Callable[
        [Sequence[Sequence[str]], Mapping[str, str], Path], Sequence[Mapping[str, Any]]
    ] | None = None,
) -> int:
    if contract_digest != CONTRACT_DIGEST or ledger_round != LEDGER_ROUND:
        raise ValueError("run-all contract digest or ledger round differs from the frozen contract")
    staging = Path(staging_dir).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if staging.exists() or output.exists():
        raise FileExistsError("refusing run-all: staging-dir or output-dir already exists")
    staging.mkdir(parents=True, exist_ok=False)
    results = Path(results_dir).expanduser().resolve()
    try:
        topology = build_node_topology()
    except Exception:
        topology = {
            "node_name": platform.node(),
            "allocated_logical_cpus": [],
            "allocated_logical_cpu_count": 0,
            "per_cpu_topology": [],
            "distinct_allocated_physical_core_count": 0,
            "threads_per_core": {},
            "topology_error": traceback.format_exc(),
        }
    selection = select_distinct_physical_core_cpus(topology)
    selected_cpus = selection["selected_physical_core_cpus"]
    topology["selected_physical_core_cpus"] = selected_cpus
    topology["selected_physical_cores"] = selection["selected_physical_cores"]
    topology["no_smt_contention_scope"] = selection["no_smt_contention_scope"]
    if len(selected_cpus) < 16:
        failure = (
            "fewer than 16 distinct physical cores are available in the process affinity mask "
            f"({len(selected_cpus)} selected; 16 required)"
        )
        if topology.get("topology_error"):
            failure += "; topology inventory failed"
        summary = {
            "schema_version": 2,
            "contract_version": 2,
            "contract_digest": contract_digest,
            "ledger_round": ledger_round,
            "status": "preliminary_failed",
            "published": False,
            "created_at_utc": _utc_now(),
            "fixed_denominator": DENOMINATOR,
            "results_dir": str(results),
            "node_cpu_topology": topology,
            "selected_physical_core_cpus": selected_cpus,
            "warmup_preread_s": None,
            "phases": {},
            "gates": {"at_least_16_distinct_physical_cores_available": False},
            "failures": [failure],
            "slurm_accounting": None,
        }
        atomic_json_write(staging / "scaling_summary.json", summary)
        _write_text_atomic(staging / "scaling_report.md", _phase_report_markdown(summary))
        return 1

    split_info = _split_membership(results)
    warmup_s: float | None = None
    failures: list[str] = []
    try:
        warmup_s = _pre_read_checkpoints(results)
    except Exception:
        failures.append("checkpoint warm-up pre-read failed: " + traceback.format_exc())
    phase_summaries: dict[str, dict[str, Any]] = {}
    phase_data: dict[str, dict[str, Any]] = {}
    for phase_name, optimized_step, optimized_audit, concurrency in PHASES:
        phase_dir = staging / phase_name
        (phase_dir / "logs").mkdir(parents=True, exist_ok=True)
        (phase_dir / "trajectories").mkdir(parents=True, exist_ok=True)
        (phase_dir / "telemetry").mkdir(parents=True, exist_ok=True)
        commands = [
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--run-rank",
                "--phase-name",
                phase_name,
                "--concurrency",
                str(concurrency),
                "--rank",
                str(rank),
                "--pin-cpu",
                str(selected_cpus[rank]),
                "--staging-dir",
                str(staging),
                "--results-dir",
                str(results),
            ]
            for rank in range(concurrency)
        ]
        env = os.environ.copy()
        for name in THREAD_ENV_VARS:
            env[name] = "1"
        wall_started = time.perf_counter()
        launcher_traceback = None
        rank_processes: list[dict[str, Any]] = []
        try:
            rank_processes = [
                dict(item)
                for item in (phase_launcher or _default_phase_launcher)(commands, env, phase_dir)
            ]
        except Exception:
            launcher_traceback = traceback.format_exc()
        rank_exit_codes = {
            str(item.get("rank")): item.get("exit_code") for item in rank_processes
        }
        complete_process_set = (
            len(rank_processes) == concurrency
            and len(rank_exit_codes) == concurrency
            and set(rank_exit_codes) == {str(rank) for rank in range(concurrency)}
        )
        all_processes_zero = complete_process_set and all(
            item.get("exit_code") == 0 for item in rank_processes
        )
        code = 0 if all_processes_zero and launcher_traceback is None else 1
        rank_records, attempts = _read_phase_files(phase_dir)
        trajectory_records = _trajectory_records(phase_dir)
        bindings_ok, binding_errors = verify_phase_bindings(
            rank_records,
            concurrency,
            topology["node_name"],
            selection["selected_physical_cores"],
            trajectory_records,
            attempts,
        )
        attempts_ok, attempt_errors = _attempt_schedule_gate(attempts, concurrency)
        valid_count = sum(item.get("valid") is True for item in trajectory_records)
        phase_payload = {
            "phase_name": phase_name,
            "concurrency": concurrency,
            "optimized_step_runtime": optimized_step,
            "optimized_audit_model": optimized_audit,
            "launcher_exit_code": code,
            "launcher_traceback": launcher_traceback,
            "rank_processes": rank_processes,
            "rank_records": rank_records,
            "attempts": attempts,
            "trajectories": [
                {key: value for key, value in item.items() if key != "payload"}
                for item in trajectory_records
            ],
            "valid_trajectories": valid_count,
            "rank_exit_codes": rank_exit_codes,
            "distinct_physical_core_binding_verified": bindings_ok,
            "binding_errors": binding_errors,
            "attempt_schedule_verified": attempts_ok,
            "attempt_errors": attempt_errors,
        }
        summary_write_interval = atomic_json_write(phase_dir / "phase_summary.json", phase_payload)
        wall_ended = summary_write_interval[1]
        wall_s = wall_ended - wall_started
        metrics = phase_metrics(
            concurrency,
            wall_s,
            trajectory_records,
            attempts,
            summary_write_interval,
        )
        phase_summaries[phase_name] = {
            "concurrency": concurrency,
            "optimized_step_runtime": optimized_step,
            "optimized_audit_model": optimized_audit,
            "launcher_exit_code": code,
            "rank_processes": rank_processes,
            "phase_summary_write_interval": list(summary_write_interval),
            "phase_summary_write_start_mono": summary_write_interval[0],
            "phase_summary_write_end_mono": summary_write_interval[1],
            "phase_summary_write_s": summary_write_interval[1] - summary_write_interval[0],
            "wall_s": wall_s,
            "metrics": metrics,
            "valid_trajectories": valid_count,
            "distinct_physical_core_binding_verified": bindings_ok,
            "attempt_schedule_verified": attempts_ok,
            "rank_exit_codes": phase_payload["rank_exit_codes"],
            "phase_summary_path": str(phase_dir / "phase_summary.json"),
        }
        phase_data[phase_name] = {
            item["trajectory_id"]: item.get("payload") for item in trajectory_records
        }
        if launcher_traceback:
            failures.append(f"{phase_name} launcher failed: {launcher_traceback}")
        if code != 0:
            failures.append(f"{phase_name} phase launcher exit code was {code}")
        for process in rank_processes:
            if process.get("exit_code") != 0:
                failures.append(
                    f"{phase_name} rank {process.get('rank')} process exit code was "
                    f"{process.get('exit_code')} (log: {process.get('log_path')})"
                )
        if valid_count != DENOMINATOR:
            failures.append(f"{phase_name} had {valid_count}/{DENOMINATOR} valid trajectories")
        if not bindings_ok:
            failures.extend(f"{phase_name} binding: {item}" for item in binding_errors)
        if not attempts_ok:
            failures.extend(f"{phase_name} attempts: {item}" for item in attempt_errors)
    base_rate = phase_summaries["baseline_p1"]["metrics"].get("valid_trajectories_per_hour")
    opt_rate = phase_summaries["optimized_p1"]["metrics"].get("valid_trajectories_per_hour")
    optimization_speedup = _safe_ratio(opt_rate, base_rate)
    for name, phase in phase_summaries.items():
        if name.startswith("optimized_p"):
            phase["metrics"]["optimization_speedup_p1"] = optimization_speedup
            concurrency = phase["concurrency"]
            p1_rate = _finite_float(opt_rate)
            rate = _finite_float(phase["metrics"].get("valid_trajectories_per_hour"))
            phase["metrics"]["scaling_efficiency"] = (
                _safe_ratio(rate, concurrency * p1_rate)
                if p1_rate not in (None, 0.0) and rate is not None
                else None
            )
    pair_results: dict[str, Any] = {"optimized_cross_concurrency": {}, "baseline_vs_optimized_p1": {}}
    ref_opt = phase_data.get("optimized_p1", {})
    for phase_name, _, _, concurrency in PHASES:
        if not phase_name.startswith("optimized_p") or concurrency == 1:
            continue
        comparisons = {}
        for trajectory in canonical_trajectories():
            trajectory_id = trajectory["trajectory_id"]
            left = ref_opt.get(trajectory_id)
            right = phase_data[phase_name].get(trajectory_id)
            comparison = (
                compare_optimized_trajectories(left, right)
                if isinstance(left, Mapping) and isinstance(right, Mapping)
                else {"passed": False, "errors": ["paired artifact is missing"], "max_abs_diff": None, "first_mismatch": None}
            )
            comparisons[trajectory_id] = comparison
        pair_results["optimized_cross_concurrency"][phase_name] = {
            "passed": all(item["passed"] for item in comparisons.values()),
            "trajectory_count": len(comparisons),
            "comparisons": comparisons,
        }
    baseline_data = phase_data.get("baseline_p1", {})
    comparisons = {}
    for trajectory in canonical_trajectories():
        trajectory_id = trajectory["trajectory_id"]
        left = baseline_data.get(trajectory_id)
        right = ref_opt.get(trajectory_id)
        comparison = (
            compare_baseline_optimized(left, right)
            if isinstance(left, Mapping) and isinstance(right, Mapping)
            else {"passed": False, "errors": ["paired artifact is missing"], "final_native_state_max_abs_diff": None}
        )
        comparisons[trajectory_id] = comparison
    pair_results["baseline_vs_optimized_p1"] = {
        "passed": all(item["passed"] for item in comparisons.values()),
        "trajectory_count": len(comparisons),
        "comparisons": comparisons,
    }
    gates = {
        "all_six_phases_16_of_16_valid": all(
            item["valid_trajectories"] == DENOMINATOR for item in phase_summaries.values()
        ),
        "distinct_physical_core_binding_all_phases": all(
            item["distinct_physical_core_binding_verified"] for item in phase_summaries.values()
        ),
        "one_attempt_per_trajectory_all_phases": all(
            item["attempt_schedule_verified"] for item in phase_summaries.values()
        ),
        "optimized_cross_concurrency_bit_exact": all(
            item["passed"] for item in pair_results["optimized_cross_concurrency"].values()
        ),
        "baseline_vs_optimized_p1_round2_tolerances": pair_results["baseline_vs_optimized_p1"]["passed"],
        "all_phase_launchers_exit_zero": all(item["launcher_exit_code"] == 0 for item in phase_summaries.values()),
        "all_rank_exit_codes_zero": all(
            all(code == 0 for code in item["rank_exit_codes"].values())
            and len(item["rank_exit_codes"]) == item["concurrency"]
            for item in phase_summaries.values()
        ),
    }
    if not all(gates.values()):
        failures.extend(f"gate failed: {name}" for name, passed in gates.items() if not passed)
    summary: dict[str, Any] = {
        "schema_version": 2,
        "contract_version": 2,
        "contract_digest": contract_digest,
        "ledger_round": ledger_round,
        "status": "preliminary_passed" if all(gates.values()) else "preliminary_failed",
        "published": False,
        "created_at_utc": _utc_now(),
        "fixed_denominator": DENOMINATOR,
        "results_dir": str(results),
        "split_membership": split_info,
        "node_cpu_topology": topology,
        "selected_physical_core_cpus": selected_cpus,
        "warmup_preread_s": warmup_s,
        "phases": phase_summaries,
        "paired_comparisons": pair_results,
        "gates": gates,
        "failures": failures,
        "slurm_accounting": None,
    }
    atomic_json_write(staging / "scaling_summary.json", summary)
    _write_text_atomic(staging / "scaling_report.md", _phase_report_markdown(summary))
    return 0 if all(gates.values()) else 1


def finalize(
    *,
    staging_dir: str | Path,
    output_dir: str | Path,
    slurm_job_id: str,
    sacct_state: str,
    sacct_exit_code: str,
    sacct_elapsed_s: float,
    sacct_nodelist: str,
    sacct_alloc_cpus: int,
    sacct_alloc_tres: str = "",
) -> dict[str, Any]:
    staging = Path(staging_dir).expanduser().resolve(strict=True)
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError("refusing finalize: output-dir already exists")
    if staging.parent != output.parent:
        raise ValueError("atomic finalization requires staging and output to share a parent directory")
    elapsed = float(sacct_elapsed_s)
    if isinstance(sacct_alloc_cpus, bool) or not isinstance(sacct_alloc_cpus, int) or sacct_alloc_cpus <= 0:
        raise ValueError("sacct AllocCPUS must be a positive integer")
    if not isinstance(sacct_alloc_tres, str):
        raise ValueError("sacct AllocTRES must be a string")
    if (
        sacct_state != "COMPLETED"
        or sacct_exit_code != "0:0"
        or not math.isfinite(elapsed)
        or not 0.0 < elapsed <= 3600.0
    ):
        raise ValueError("sacct must report COMPLETED, 0:0, and elapsed time in (0, 3600] seconds")
    summary_path = staging / "scaling_summary.json"
    report_path = staging / "scaling_report.md"
    if not summary_path.is_file() or not report_path.is_file():
        raise FileNotFoundError("staging summary and report are required for finalization")
    summary = _load_json(summary_path)
    if summary.get("contract_digest") != CONTRACT_DIGEST or summary.get("ledger_round") != LEDGER_ROUND:
        raise ValueError("staging summary contract digest or ledger round differs from this harness")
    phases = summary.get("phases") or {}
    required_phase_names = [phase[0] for phase in PHASES]
    if set(phases) != set(required_phase_names):
        raise ValueError("staging summary does not contain all six registered phases")
    if any(phase.get("valid_trajectories") != DENOMINATOR for phase in phases.values()):
        raise ValueError("all six phases must have 16/16 valid trajectories before publication")
    if any(phase.get("distinct_physical_core_binding_verified") is not True for phase in phases.values()):
        raise ValueError("distinct physical-core binding was not verified for every phase")
    gates = summary.get("gates") or {}
    if gates.get("optimized_cross_concurrency_bit_exact") is not True or gates.get(
        "baseline_vs_optimized_p1_round2_tolerances"
    ) is not True:
        raise ValueError("paired numerical acceptance gates have not all passed")
    if not all(gates.get(key) is True for key in (
        "all_six_phases_16_of_16_valid",
        "distinct_physical_core_binding_all_phases",
        "one_attempt_per_trajectory_all_phases",
        "optimized_cross_concurrency_bit_exact",
        "baseline_vs_optimized_p1_round2_tolerances",
        "all_phase_launchers_exit_zero",
        "all_rank_exit_codes_zero",
    )):
        raise ValueError("staging summary has a failed acceptance gate")
    billing_match = re.search(r"(?:^|,)billing=(\d+)(?:,|$)", sacct_alloc_tres)
    billing_cpus = int(billing_match.group(1)) if billing_match else None
    allocated_cpu_hours = float(sacct_alloc_cpus) * elapsed / 3600.0
    billed_cpu_hours = (
        float(billing_cpus) * elapsed / 3600.0 if billing_cpus is not None else None
    )
    selected_capacity_hours = 16.0 * elapsed / 3600.0
    active_core_hours = sum(
        float(phase["concurrency"]) * float(phase["wall_s"])
        for phase in phases.values()
    ) / 3600.0
    summary["status"] = "finalized"
    summary["published"] = True
    summary["slurm_accounting"] = {
        "slurm_job_id": slurm_job_id,
        "state": sacct_state,
        "exit_code": sacct_exit_code,
        "elapsed_s": elapsed,
        "nodelist": sacct_nodelist,
        "alloc_cpus": sacct_alloc_cpus,
        "alloc_tres": sacct_alloc_tres,
        "billing_cpus": billing_cpus,
        "slurm_allocated_cpu_hours": allocated_cpu_hours,
        "slurm_billed_cpu_hours": billed_cpu_hours,
        "selected_physical_core_capacity_hours": selected_capacity_hours,
        "active_phase_physical_core_hours": active_core_hours,
    }
    summary["slurm_allocated_cpu_hours"] = allocated_cpu_hours
    summary["slurm_billed_cpu_hours"] = billed_cpu_hours
    summary["selected_physical_core_capacity_hours"] = selected_capacity_hours
    summary["active_phase_physical_core_hours"] = active_core_hours
    report_started = time.perf_counter()
    _write_text_atomic(report_path, _phase_report_markdown(summary))
    report_ended = time.perf_counter()
    summary["report_publish_time_s"] = report_ended - report_started
    atomic_json_write(summary_path, summary)
    os.replace(staging, output)
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--run-all", action="store_true")
    mode.add_argument("--run-rank", action="store_true")
    mode.add_argument("--run-child", action="store_true")
    mode.add_argument("--finalize", action="store_true")
    parser.add_argument("--staging-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--contract-digest")
    parser.add_argument("--ledger-round", type=int)
    parser.add_argument("--results-dir", type=Path, default=_results_root())
    parser.add_argument("--phase-name")
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--checkpoint-path", type=Path)
    parser.add_argument("--cell-id", type=int)
    parser.add_argument("--action-id")
    parser.add_argument("--trajectory-path", type=Path)
    parser.add_argument("--telemetry-path", type=Path)
    parser.add_argument("--optimized", action="store_true")
    parser.add_argument("--pin-cpu", type=int)
    parser.add_argument("--slurm-job-id")
    parser.add_argument("--sacct-state")
    parser.add_argument("--sacct-exit-code")
    parser.add_argument("--sacct-elapsed-s", type=float)
    parser.add_argument("--sacct-nodelist")
    parser.add_argument("--sacct-alloc-cpus", type=int)
    parser.add_argument("--sacct-alloc-tres", default="")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.preflight:
        result = preflight(args.results_dir)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.run_all:
        required = (args.staging_dir, args.output_dir, args.contract_digest, args.ledger_round)
        if any(value is None for value in required):
            raise ValueError("--run-all requires staging/output paths, contract digest, and ledger round")
        return run_all(
            staging_dir=args.staging_dir,
            output_dir=args.output_dir,
            contract_digest=args.contract_digest,
            ledger_round=args.ledger_round,
            results_dir=args.results_dir,
        )
    if args.run_rank:
        if args.staging_dir is None or args.phase_name is None or args.concurrency is None:
            raise ValueError("--run-rank requires staging-dir, phase-name, and concurrency")
        if args.pin_cpu is None:
            raise ValueError("--run-rank requires --pin-cpu")
        return run_rank(
            phase_name=args.phase_name,
            concurrency=args.concurrency,
            staging_dir=args.staging_dir,
            results_dir=args.results_dir,
            rank_value=args.rank,
            pin_cpu=args.pin_cpu,
        )
    if args.run_child:
        required = (
            args.checkpoint_path,
            args.cell_id,
            args.action_id,
            args.trajectory_path,
            args.telemetry_path,
            args.staging_dir,
        )
        if any(value is None for value in required):
            raise ValueError("--run-child is missing a required trajectory argument")
        if args.pin_cpu is None:
            raise ValueError("--run-child requires --pin-cpu")
        staging = args.staging_dir.expanduser().resolve(strict=True)
        target = args.trajectory_path.expanduser().resolve()
        telemetry = args.telemetry_path.expanduser().resolve()
        if staging not in target.parents or staging not in telemetry.parents:
            raise ValueError("child artifact paths must remain under staging-dir")
        return run_child(
            checkpoint_path=args.checkpoint_path,
            results_dir=args.results_dir.expanduser().resolve(),
            cell_id=args.cell_id,
            action_id=args.action_id,
            optimized=args.optimized,
            trajectory_path=target,
            telemetry_path=telemetry,
            staging_dir=staging,
            pin_cpu=args.pin_cpu,
        )
    if args.finalize:
        required = (
            args.staging_dir,
            args.output_dir,
            args.slurm_job_id,
            args.sacct_state,
            args.sacct_exit_code,
            args.sacct_elapsed_s,
            args.sacct_nodelist,
            args.sacct_alloc_cpus,
        )
        if any(value is None for value in required):
            raise ValueError("--finalize requires staging/output paths and all sacct metadata")
        summary = finalize(
            staging_dir=args.staging_dir,
            output_dir=args.output_dir,
            slurm_job_id=args.slurm_job_id,
            sacct_state=args.sacct_state,
            sacct_exit_code=args.sacct_exit_code,
            sacct_elapsed_s=args.sacct_elapsed_s,
            sacct_nodelist=args.sacct_nodelist,
            sacct_alloc_cpus=args.sacct_alloc_cpus,
            sacct_alloc_tres=args.sacct_alloc_tres,
        )
        print(json.dumps({"status": summary["status"], "output_dir": str(args.output_dir)}, indent=2))
        return 0
    raise AssertionError("unreachable CLI mode")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(1)
