#!/usr/bin/env python3
"""Paired CPUcompute equivalence and throughput gate for opt-in 11D DFN presets."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import traceback

import numpy as np

from data_processing.mj1_raw_qv import load_config
from identification_11d.startpoint_prior import domain_diagnostics, sample_prior
from identification_11d.startpoint_simulation import (
    FAST_FORWARD_OPT_IN_PRESETS,
    ForwardModelFailure,
    run_dfn,
    run_dfn_fast_opt_in,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    "src/identification_11d/dfn_11d_runtime_cache.py",
    "src/identification_11d/startpoint_simulation.py",
    "scripts/joule_mj1_11d_perf_benchmark.py",
    "tests/test_joule_mj1_11d_runtime_cache.py",
)
PROFILE_FIELDS = (
    "parameter_processing_s",
    "model_build_and_discretization_s",
    "solver_setup_s",
    "integration_s",
    "postprocessing_s",
)
PREREGISTRATION_SEED = 380038
PREREGISTERED_DRAW_COUNT = 64
EXPECTED_CANDIDATE_COUNT = 12
OBJECTIVE_ERROR_BAND_V = 0.0005
TERMINAL_STATE_RTOL = 1e-3
TERMINAL_STATE_ATOL = 1e-6
MINIMUM_NET_SPEEDUP = 1.25
BASELINE_ARM = "baseline_casadi_safe_2s"
PRIMARY_ARMS = {
    "idaklu_rtol1e-3_2s": "idaklu_rtol1e-3_atol1e-3_period2s",
    "casadi_safe_20s": "casadi_safe_rtol1e-3_atol1e-3_period20s",
    "idaklu_rtol1e-3_20s": "idaklu_rtol1e-3_atol1e-3_period20s",
}
STRICT_ARMS = {
    "idaklu_rtol1e-5_2s": "idaklu_rtol1e-5_atol1e-6_period2s",
    "idaklu_rtol1e-5_20s": "idaklu_rtol1e-5_atol1e-6_period20s",
}
ARM_PRESETS = {**PRIMARY_ARMS, **STRICT_ARMS}


def _require_cpucompute_environment() -> None:
    expected = {
        "SLURM_JOB_PARTITION": "CPUcompute",
        "SLURM_NNODES": "1",
        "SLURM_NTASKS": "1",
        "SLURM_CPUS_PER_TASK": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "GPU": "0",
        "CUDA_VISIBLE_DEVICES": "",
    }
    mismatches = {
        name: {"expected": value, "actual": os.environ.get(name)}
        for name, value in expected.items()
        if os.environ.get(name) != value
    }
    if not os.environ.get("SLURM_JOB_ID"):
        mismatches["SLURM_JOB_ID"] = {"expected": "set by Slurm", "actual": None}
    if not os.environ.get("BETABATTERY_DATA_DIR"):
        mismatches["BETABATTERY_DATA_DIR"] = {"expected": "set", "actual": None}
    if mismatches:
        raise RuntimeError(f"real DFN benchmark requires the approved CPUcompute environment: {mismatches}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_identity(expected_commit: str) -> dict:
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=all"],
        check=True, capture_output=True, text=True,
    ).stdout
    identity = {
        "commitSha": commit,
        "expectedCommitSha": expected_commit,
        "workingTreeClean": not bool(status.strip()),
        "statusPorcelain": status,
        "moduleSha256": {name: _sha256(ROOT / name) for name in SOURCE_FILES},
    }
    if commit != expected_commit:
        raise RuntimeError(f"checked-out commit {commit} does not match expected {expected_commit}")
    if not identity["workingTreeClean"]:
        raise RuntimeError(f"benchmark requires a clean worktree; status={status!r}")
    return identity


def _coordinate_hash(coordinates: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(coordinates, dtype="<f8").tobytes()).hexdigest()


def _preregistered_candidates(config):
    """Draw a fixed-seed synthetic prior cohort and stratify it before any solves."""
    draws, sampling = sample_prior(
        config, PREREGISTERED_DRAW_COUNT, seed=PREREGISTRATION_SEED,
        max_proposals=100 * PREREGISTERED_DRAW_COUNT,
    )
    if not domain_diagnostics(draws, config)["valid"].all():
        raise AssertionError("fixed synthetic prior draw contains an invalid coordinate")
    bounds = np.asarray([[p["low"], p["high"]] for p in config["prior"]["parameters"]], dtype=float)
    unit = (draws - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    centrality = np.linalg.norm(unit - 0.5, axis=1)
    rate_dimensions = np.array([0, 1, 2, 3, 4])
    rate_score = np.mean(unit[:, rate_dimensions], axis=1)

    ordinary = list(np.argsort(centrality, kind="stable")[:6])
    selected = set(ordinary)
    slow_tail = [i for i in np.argsort(rate_score, kind="stable") if i not in selected][:3]
    selected.update(slow_tail)
    fast_tail = [i for i in np.argsort(-rate_score, kind="stable") if i not in selected][:3]
    indices = [(i, "ordinary_center") for i in ordinary]
    indices.extend((i, "low_transport_kinetic_tail") for i in slow_tail)
    indices.extend((i, "high_transport_kinetic_tail") for i in fast_tail)
    if len(indices) != EXPECTED_CANDIDATE_COUNT or len({i for i, _ in indices}) != EXPECTED_CANDIDATE_COUNT:
        raise AssertionError("pre-registered synthetic strata do not contain twelve unique candidates")
    candidates = [
        {"candidate_id": candidate_id, "stratum": stratum,
         "coordinates": draws[index].astype(float).tolist(),
         "candidate_sha256": _coordinate_hash(draws[index]),
         "objective_error_band_v": OBJECTIVE_ERROR_BAND_V}
        for candidate_id, (index, stratum) in enumerate(indices)
    ]
    return candidates, sampling


def _run(label, arm, candidate, config, pilot, preset_name=None, *, paired=True):
    coordinates = np.asarray(candidate["coordinates"], dtype=np.float64)
    timing = {}
    record = {
        "label": label,
        "arm": arm,
        "preset_name": preset_name,
        "candidate_id": candidate["candidate_id"],
        "stratum": candidate["stratum"],
        "candidate_sha256": _coordinate_hash(coordinates),
        "paired_evaluation": paired,
        "coordinates": coordinates.tolist(),
    }
    try:
        if preset_name is None:
            result = run_dfn(coordinates.copy(), config, pilot, timing=timing)
        else:
            result = run_dfn_fast_opt_in(
                coordinates.copy(), config, pilot, preset_name=preset_name, timing=timing,
            )
        record.update(
            status="completed",
            endpoint_capacity_ah=float(result["diagnostics"]["endpoint_capacity_ah"]),
            terminations=result["diagnostics"]["terminations"],
            cc_termination_elapsed_s=float(result["diagnostics"]["cc_termination_elapsed_s"]),
            cv_termination_elapsed_s=float(result["diagnostics"]["cv_termination_elapsed_s"]),
        )
        return record, result
    except ForwardModelFailure as error:
        record.update(status="forward_failed", exception_type=type(error).__name__, error=str(error))
        return record, None
    except Exception as error:  # A configuration error is retained and makes the gate fail.
        record.update(
            status="configuration_error", exception_type=type(error).__name__, error=str(error),
            traceback=traceback.format_exc(),
        )
        return record, None
    finally:
        record["timing"] = dict(timing)


def _fixed_q_voltage(result, q_grid):
    if result is None:
        return None
    trace = result["trace"]
    q = np.asarray(trace["capacity_ah"], dtype=np.float64)
    voltage = np.asarray(trace["voltage_v"], dtype=np.float64)
    if (q.ndim != 1 or voltage.shape != q.shape or len(q) < 2
            or not np.isfinite(q).all() or not np.isfinite(voltage).all()
            or np.any(np.diff(q) < -1e-10) or q[0] > 1e-8 or q[-1] < q_grid[-1]):
        return None
    unique_q, unique_indices = np.unique(q, return_index=True)
    if len(unique_q) < 2:
        return None
    return np.interp(q_grid, unique_q, voltage[unique_indices])


def _compare(reference, actual, q_grid):
    if reference is None or actual is None:
        return {
            "equivalent": False,
            "reason": "one or both paired forwards did not complete",
            "termination_strictly_identical": False,
            "terminal_state_consistent": False,
        }
    reference_voltage = _fixed_q_voltage(reference, q_grid)
    actual_voltage = _fixed_q_voltage(actual, q_grid)
    if reference_voltage is None or actual_voltage is None:
        rmse_v = max_abs_v = None
        fixed_q_grid_available = False
    else:
        difference = actual_voltage - reference_voltage
        rmse_v = float(np.sqrt(np.mean(np.square(difference))))
        max_abs_v = float(np.max(np.abs(difference)))
        fixed_q_grid_available = True
    reference_diag, actual_diag = reference["diagnostics"], actual["diagnostics"]
    capacity_diff_mah = abs(
        float(reference_diag["endpoint_capacity_ah"])
        - float(actual_diag["endpoint_capacity_ah"])
    ) * 1000
    termination_same = reference_diag["terminations"] == actual_diag["terminations"]
    event_time_differences = {
        name: abs(float(reference_diag[name]) - float(actual_diag[name]))
        for name in ("cc_termination_elapsed_s", "cv_termination_elapsed_s")
    }

    reference_state = np.asarray(reference.get("terminal_state", []), dtype=np.float64)
    actual_state = np.asarray(actual.get("terminal_state", []), dtype=np.float64)
    same_state_shape = (
        reference_state.shape == actual_state.shape and reference_state.size > 0
        and np.isfinite(reference_state).all() and np.isfinite(actual_state).all()
    )
    if same_state_shape:
        state_delta = np.abs(actual_state - reference_state)
        state_limit = TERMINAL_STATE_ATOL + TERMINAL_STATE_RTOL * np.abs(reference_state)
        state_ratio = float(np.max(state_delta / state_limit))
        state_max_abs = float(np.max(state_delta))
        state_consistent = bool(np.all(state_delta <= state_limit))
    else:
        state_ratio = state_max_abs = None
        state_consistent = False
    numerical = (
        fixed_q_grid_available
        and capacity_diff_mah <= 0.25
        and rmse_v is not None and rmse_v <= 0.0005
        and max_abs_v is not None and max_abs_v <= 0.001
        and termination_same
        and max(event_time_differences.values()) <= 2.0
        and state_consistent
    )
    return {
        "equivalent": bool(numerical),
        "fixed_q_grid_available": fixed_q_grid_available,
        "capacity_diff_mah": capacity_diff_mah,
        "voltage_rmse_v": rmse_v,
        "voltage_max_abs_diff_v": max_abs_v,
        "termination_strictly_identical": bool(termination_same),
        "event_time_differences_s": event_time_differences,
        "event_time_within_2s": max(event_time_differences.values()) <= 2.0,
        "terminal_state_consistent": state_consistent,
        "terminal_state_size": int(reference_state.size) if same_state_shape else None,
        "terminal_state_max_abs_diff": state_max_abs,
        "terminal_state_max_tolerance_ratio": state_ratio,
        "terminal_state_tolerance": {"rtol": TERMINAL_STATE_RTOL, "atol": TERMINAL_STATE_ATOL},
    }


def _quantiles(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return {"mean": None, "median": None, "p90": None, "max": None}
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.9)),
        "max": float(np.max(values)),
    }


def _phase_summary(records):
    return {
        name: _quantiles([r.get("timing", {}).get(name, 0.0) for r in records])
        for name in PROFILE_FIELDS
    } | {"total_wall_s": _quantiles([r.get("timing", {}).get("total_wall_s", 0.0) for r in records])}


def _effective_throughput(records):
    total_wall = float(sum(r.get("timing", {}).get("total_wall_s", 0.0) for r in records))
    success_count = sum(r["status"] == "completed" for r in records)
    return {
        "attempt_count": len(records),
        "success_count": success_count,
        "success_rate": success_count / len(records) if records else None,
        "total_attempt_wall_s": total_wall,
        "effective_successful_evals_per_hour": 3600 * success_count / total_wall if total_wall > 0 else None,
    }


def _paired_arm_summary(baseline_records, arm_records):
    baseline_by_id = {r["candidate_id"]: r for r in baseline_records}
    arm_by_id = {r["candidate_id"]: r for r in arm_records}
    baseline_times, arm_times, ratios = [], [], []
    for candidate_id in sorted(baseline_by_id.keys() & arm_by_id.keys()):
        baseline_s = float(baseline_by_id[candidate_id]["timing"].get("total_wall_s", 0.0))
        arm_s = float(arm_by_id[candidate_id]["timing"].get("total_wall_s", 0.0))
        baseline_times.append(baseline_s)
        arm_times.append(arm_s)
        if arm_s > 0:
            ratios.append(baseline_s / arm_s)
    baseline_throughput = _effective_throughput(list(baseline_by_id.values()))
    arm_throughput = _effective_throughput(list(arm_by_id.values()))
    base_eval_rate = baseline_throughput["effective_successful_evals_per_hour"]
    arm_eval_rate = arm_throughput["effective_successful_evals_per_hour"]
    return {
        "paired_candidate_count": len(ratios),
        "baseline_paired_wall_s": _quantiles(baseline_times),
        "candidate_wall_s": _quantiles(arm_times),
        "paired_speedup_baseline_over_candidate": _quantiles(ratios),
        "baseline_effective_throughput": baseline_throughput,
        "candidate_effective_throughput": arm_throughput,
        "net_effective_throughput_speedup": arm_eval_rate / base_eval_rate
        if base_eval_rate and arm_eval_rate is not None else None,
    }


def _write_runs_csv(path: Path, records) -> None:
    fields = [
        "label", "arm", "preset_name", "candidate_id", "stratum", "paired_evaluation",
        "candidate_sha256", "status", *PROFILE_FIELDS, "total_wall_s", "endpoint_capacity_ah",
        "terminations", "exception_type", "error",
    ]
    with tempfile.NamedTemporaryFile(mode="w", newline="", prefix=".atomic_", suffix=".tmp",
                                     dir=path.parent, delete=False, encoding="utf-8") as handle:
        temporary = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {key: record.get(key) for key in fields}
            timing = record.get("timing", {})
            for name in PROFILE_FIELDS + ("total_wall_s",):
                row[name] = timing.get(name)
            row["terminations"] = json.dumps(record.get("terminations"), separators=(",", ":"))
            writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())
    if path.exists():
        temporary.unlink(missing_ok=True)
        raise FileExistsError(f"refusing to overwrite {path}")
    os.replace(temporary, path)


def _atomic_json(path: Path, content) -> None:
    with tempfile.NamedTemporaryFile(mode="w", prefix=".atomic_", suffix=".tmp", dir=path.parent,
                                     delete=False, encoding="utf-8") as handle:
        temporary = Path(handle.name)
        json.dump(content, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    if path.exists():
        temporary.unlink(missing_ok=True)
        raise FileExistsError(f"refusing to overwrite {path}")
    os.replace(temporary, path)


def _arm_metrics(arm, baseline_records, arm_records, results, baseline_results, q_grid):
    candidate_comparisons = {}
    for candidate_id in sorted(baseline_results):
        candidate_comparisons[str(candidate_id)] = _compare(
            baseline_results[candidate_id], results.get(candidate_id), q_grid,
        )
    all_equivalent = len(candidate_comparisons) == EXPECTED_CANDIDATE_COUNT and all(
        result.get("equivalent", False) for result in candidate_comparisons.values()
    )
    baseline_success = sum(r["status"] == "completed" for r in baseline_records)
    arm_success = sum(r["status"] == "completed" for r in arm_records)
    return {
        "candidate_comparisons": candidate_comparisons,
        "all_candidate_comparisons_equivalent": all_equivalent,
        "successful_forwards": arm_success,
        "success_denominator": EXPECTED_CANDIDATE_COUNT,
        "success_rate_not_below_baseline": arm_success >= baseline_success,
        "timing_and_throughput": _paired_arm_summary(baseline_records, arm_records),
        "five_stage_timing": _phase_summary(arm_records),
    }


def _objective_ranking(arm_results, baseline_results, q_grid, candidate_manifest):
    anchor = baseline_results.get(0)
    target = _fixed_q_voltage(anchor, q_grid) if anchor is not None else None
    if target is None:
        return {"available": False, "reason": "synthetic target anchor candidate 0 did not complete"}, {}
    scores = {}
    for arm, results in arm_results.items():
        scores[arm] = {}
        for candidate_id, result in results.items():
            voltage = _fixed_q_voltage(result, q_grid)
            if voltage is not None:
                scores[arm][candidate_id] = float(np.sqrt(np.mean(np.square(voltage - target))))
    bands = {item["candidate_id"]: item["objective_error_band_v"] for item in candidate_manifest}
    baseline_scores = scores.get(BASELINE_ARM, {})
    separated_pairs = []
    ambiguous_pairs = []
    ambiguous_candidates = set()
    for left in sorted(baseline_scores):
        for right in sorted(baseline_scores):
            if left >= right:
                continue
            gap = abs(baseline_scores[left] - baseline_scores[right])
            record = {"candidate_ids": [left, right], "baseline_objective_gap_v": gap,
                      "combined_error_band_v": bands[left] + bands[right]}
            if gap > bands[left] + bands[right]:
                separated_pairs.append(record)
            else:
                ambiguous_pairs.append(record)
                ambiguous_candidates.update((left, right))
    arm_ranking = {}
    for arm, arm_scores in scores.items():
        violations = []
        covered = set(arm_scores) == set(baseline_scores)
        for pair in separated_pairs:
            left, right = pair["candidate_ids"]
            if left not in arm_scores or right not in arm_scores:
                violations.append({**pair, "reason": "candidate missing from arm objective scores"})
            elif ((baseline_scores[left] < baseline_scores[right])
                  != (arm_scores[left] < arm_scores[right])):
                violations.append({**pair, "candidate_objectives_v": [arm_scores[left], arm_scores[right]],
                                   "reason": "separated candidate order changed"})
        winner = min(arm_scores, key=arm_scores.get) if arm_scores else None
        arm_ranking[arm] = {
            "candidate_count_scored": len(arm_scores),
            "complete_candidate_coverage": covered,
            "winner_candidate_id_before_baseline_recheck": winner,
            "separated_pair_count": len(separated_pairs),
            "order_violations": violations,
            "separated_candidate_order_100_percent_consistent": covered and not violations,
        }
        if winner is not None:
            ambiguous_candidates.add(winner)
    return {
        "available": True,
        "interpretation": "synthetic objective-stability diagnostic; candidate 0 baseline Q-V is the fixed target for every arm",
        "target_anchor_candidate_id": 0,
        "common_q_grid_ah": q_grid.tolist(),
        "objective_definition": "voltage RMSE in volts on the fixed common Q grid",
        "preregistered_error_band_v_by_candidate": {str(k): v for k, v in bands.items()},
        "baseline_objective_v_by_candidate": {str(k): v for k, v in baseline_scores.items()},
        "ambiguous_pairs_requiring_baseline_recheck": ambiguous_pairs,
        "separated_pairs": separated_pairs,
        "arms": arm_ranking,
    }, scores | {"ambiguous_candidate_ids": sorted(ambiguous_candidates)}


def benchmark(output_dir: Path, prior_config_path: Path, simulation_config_path: Path, expected_commit: str):
    _require_cpucompute_environment()
    initial_identity = _source_identity(expected_commit)
    config = load_config(prior_config_path)
    pilot = json.loads(simulation_config_path.read_text(encoding="utf-8"))
    candidates, sampling = _preregistered_candidates(config)
    if len(candidates) != EXPECTED_CANDIDATE_COUNT:
        raise AssertionError("wrong pre-registered sample count")
    # Validate every preset against the immutable baseline contract before the first solve.
    from identification_11d.startpoint_simulation import build_fast_opt_in_pilot
    for preset_name in ARM_PRESETS.values():
        build_fast_opt_in_pilot(pilot, preset_name)

    output_dir.mkdir(parents=True, exist_ok=True)
    if any((output_dir / name).exists() for name in ("run_manifest.json", "report.json", "runs.csv")):
        raise FileExistsError(f"refusing to overwrite benchmark artifacts in {output_dir}")

    frozen_inputs = {
        "prior_config_path": str(prior_config_path),
        "prior_config_sha256": _sha256(prior_config_path),
        "simulation_config_path": str(simulation_config_path),
        "simulation_config_sha256": _sha256(simulation_config_path),
    }
    run_manifest = {
        "schema_version": 1,
        "experiment": "Issue38 Round2 11D decoupled solver/output-period acceleration gate",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "worktreePath": str(ROOT),
        "commitSha": initial_identity["commitSha"],
        "workingTreeClean": initial_identity["workingTreeClean"],
        "moduleSha256": initial_identity["moduleSha256"],
        "benchmarkCodeSha": initial_identity["moduleSha256"]["scripts/joule_mj1_11d_perf_benchmark.py"],
        "inputConfigFiles": frozen_inputs,
        "preregistration": {
            "seed": PREREGISTRATION_SEED,
            "draw_count": PREREGISTERED_DRAW_COUNT,
            "candidate_count": len(candidates),
            "sampling": sampling,
            "candidate_manifest": candidates,
        },
        "baseline_and_candidate_arms": {
            "baseline": {"solver": "CasadiSolver", "mode": "safe", "rtol": 1e-3,
                         "atol": 1e-3, "output_period_s": 2},
            "candidates": {arm: {"preset_name": preset,
                                  "solver": FAST_FORWARD_OPT_IN_PRESETS[preset]}
                           for arm, preset in ARM_PRESETS.items()},
        },
        "comparison_gate": {
            "capacity_abs_diff_max_mah": 0.25,
            "voltage_rmse_max_v": 0.0005,
            "voltage_max_abs_diff_max_v": 0.001,
            "event_names_exact": True,
            "event_time_abs_diff_max_s": 2.0,
            "objective_error_band_v_per_candidate": OBJECTIVE_ERROR_BAND_V,
            "terminal_state_rtol": TERMINAL_STATE_RTOL,
            "terminal_state_atol": TERMINAL_STATE_ATOL,
            "required_net_speedup_strictly_greater_than": MINIMUM_NET_SPEEDUP,
        },
        "frozen_before_solver_attempts": True,
    }
    _atomic_json(output_dir / "run_manifest.json", run_manifest)
    run_manifest_sha256 = _sha256(output_dir / "run_manifest.json")

    records = []
    paired_results = {arm: {} for arm in (BASELINE_ARM, *PRIMARY_ARMS.keys())}
    baseline_record_by_id = {}
    order_rng = np.random.default_rng(PREREGISTRATION_SEED + 1)

    def run_paired_arm(candidate, arm):
        if arm == BASELINE_ARM:
            record, result = _run(
                f"{arm}_candidate_{candidate['candidate_id']:02d}", arm,
                candidate, config, pilot,
            )
        else:
            record, result = _run(
                f"{arm}_candidate_{candidate['candidate_id']:02d}", arm,
                candidate, config, pilot, ARM_PRESETS[arm],
            )
        records.append(record)
        paired_results[arm][candidate["candidate_id"]] = result
        if arm == BASELINE_ARM:
            baseline_record_by_id[candidate["candidate_id"]] = record
        return record, result

    for candidate in candidates:
        arms = [BASELINE_ARM, *PRIMARY_ARMS.keys()]
        order_rng.shuffle(arms)
        if candidate["candidate_id"] == 0:
            arms.remove(BASELINE_ARM)
            run_paired_arm(candidate, BASELINE_ARM)
        for arm in arms:
            run_paired_arm(candidate, arm)

    baseline_records = [baseline_record_by_id[i] for i in range(EXPECTED_CANDIDATE_COUNT)]
    baseline_capacities = [r["endpoint_capacity_ah"] for r in baseline_records if r["status"] == "completed"]
    # Leave a 1 mAh endpoint margin so every pair that satisfies the 0.25 mAh
    # capacity gate is still sampled on the same full-length comparison grid.
    common_q_max_ah = min(baseline_capacities) - 0.001 if baseline_capacities else None
    if common_q_max_ah is None or common_q_max_ah <= 0:
        raise RuntimeError("no successful baseline candidate can define the fixed common Q grid")
    q_grid = np.linspace(0.0, common_q_max_ah, 100, dtype=np.float64)

    baseline_results = paired_results[BASELINE_ARM]
    primary_metrics = {
        arm: _arm_metrics(
            arm, baseline_records,
            [r for r in records if r["arm"] == arm and r["paired_evaluation"]],
            paired_results[arm], baseline_results, q_grid,
        )
        for arm in PRIMARY_ARMS
    }

    strict_fallback_triggered = any(
        not primary_metrics[arm]["all_candidate_comparisons_equivalent"]
        for arm in ("idaklu_rtol1e-3_2s", "idaklu_rtol1e-3_20s")
    )
    strict_records = []
    strict_results = {arm: {} for arm in STRICT_ARMS}
    if strict_fallback_triggered:
        for candidate in candidates:
            strict_order = list(STRICT_ARMS)
            order_rng.shuffle(strict_order)
            for arm in strict_order:
                record, result = _run(
                    f"{arm}_candidate_{candidate['candidate_id']:02d}", arm,
                    candidate, config, pilot, ARM_PRESETS[arm],
                )
                record["paired_evaluation"] = True
                record["fallback_reason"] = "IDAKLU rtol/atol 1e-3 failed at least one strict primary comparison"
                records.append(record)
                strict_records.append(record)
                strict_results[arm][candidate["candidate_id"]] = result

    all_arms = {BASELINE_ARM: paired_results[BASELINE_ARM], **paired_results, **strict_results}
    arm_metrics = dict(primary_metrics)
    if strict_fallback_triggered:
        for arm in STRICT_ARMS:
            arm_metrics[arm] = _arm_metrics(
                arm, baseline_records,
                [r for r in strict_records if r["arm"] == arm],
                strict_results[arm], baseline_results, q_grid,
            )
    baseline_results_for_objective = {k: v for k, v in baseline_results.items() if v is not None}
    ranking_report, score_data = _objective_ranking(
        all_arms, baseline_results_for_objective, q_grid, candidates,
    )

    ambiguous_ids = score_data.get("ambiguous_candidate_ids", [])
    selected_ids = {
        detail["winner_candidate_id_before_baseline_recheck"]
        for detail in ranking_report.get("arms", {}).values()
        if detail.get("winner_candidate_id_before_baseline_recheck") is not None
    }
    recheck_ids = sorted(set(ambiguous_ids) | selected_ids)
    recheck_records = []
    recheck_results = {}
    candidate_by_id = {candidate["candidate_id"]: candidate for candidate in candidates}
    for candidate_id in recheck_ids:
        record, result = _run(
            f"baseline_selection_recheck_candidate_{candidate_id:02d}",
            "baseline_selection_recheck", candidate_by_id[candidate_id], config, pilot,
            paired=False,
        )
        record["paired_evaluation"] = False
        records.append(record)
        recheck_records.append(record)
        recheck_results[candidate_id] = result
        record["initial_baseline_comparison"] = _compare(
            baseline_results.get(candidate_id), result, q_grid,
        )
        if result is not None:
            record["synthetic_objective_v"] = score_data.get(BASELINE_ARM, {}).get(candidate_id)

    if recheck_ids and all(recheck_results.get(i) is not None for i in recheck_ids):
        recheck_scores = {
            i: _fixed_q_voltage(recheck_results[i], q_grid) for i in recheck_ids
        }
        target = _fixed_q_voltage(baseline_results.get(0), q_grid)
        recheck_objectives = {
            i: float(np.sqrt(np.mean(np.square(recheck_scores[i] - target))))
            for i in recheck_ids if recheck_scores[i] is not None and target is not None
        }
        bands = {item["candidate_id"]: item["objective_error_band_v"] for item in candidates}
        recheck_order_violations = []
        for left in recheck_ids:
            for right in recheck_ids:
                if left >= right or left not in recheck_objectives or right not in recheck_objectives:
                    continue
                original = score_data.get(BASELINE_ARM, {})
                if (left in original and right in original
                        and abs(original[left] - original[right]) > bands[left] + bands[right]
                        and ((original[left] < original[right])
                             != (recheck_objectives[left] < recheck_objectives[right]))):
                    recheck_order_violations.append([left, right])
    else:
        recheck_objectives = {}
        recheck_order_violations = [["incomplete baseline rechecks"]]

    selection_report = {
        "ambiguous_and_selected_candidate_ids_rechecked": recheck_ids,
        "baseline_recheck_count": len(recheck_records),
        "recheck_status_by_candidate": {str(r["candidate_id"]): r["status"] for r in recheck_records},
        "initial_baseline_pair_comparisons": {
            str(r["candidate_id"]): r.get("initial_baseline_comparison") for r in recheck_records
        },
        "rechecked_objective_v_by_candidate": {str(k): v for k, v in recheck_objectives.items()},
        "separated_order_violations_after_recheck": recheck_order_violations,
        "baseline_rechecks_complete_and_order_preserved": not recheck_order_violations,
    }
    ranking_report["baseline_selection_rechecks"] = selection_report
    for arm, details in ranking_report.get("arms", {}).items():
        winner = details.get("winner_candidate_id_before_baseline_recheck")
        details["winner_rechecked_with_baseline"] = winner in recheck_ids if winner is not None else False
        details["winner_recheck_status"] = (
            recheck_results[winner] is not None if winner in recheck_results else False
        )

    gate_summary = {}
    for arm, metrics in arm_metrics.items():
        throughput = metrics["timing_and_throughput"]["net_effective_throughput_speedup"]
        rank = ranking_report.get("arms", {}).get(arm, {})
        equivalence = metrics["all_candidate_comparisons_equivalent"]
        success_not_lower = metrics["success_rate_not_below_baseline"]
        ranking_pass = rank.get("separated_candidate_order_100_percent_consistent", False)
        speed_pass = throughput is not None and throughput > MINIMUM_NET_SPEEDUP
        winner_id = rank.get("winner_candidate_id_before_baseline_recheck")
        winner_recheck_pass = (
            winner_id in recheck_results
            and recheck_results[winner_id] is not None
            and ranking_report.get("baseline_selection_rechecks", {}).get(
                "baseline_rechecks_complete_and_order_preserved", False
            )
            and _compare(
                baseline_results.get(winner_id), recheck_results[winner_id], q_grid,
            ).get("equivalent", False)
        )
        gate_summary[arm] = {
            "numerical_equivalence_pass": equivalence,
            "success_rate_not_below_baseline": success_not_lower,
            "candidate_ordering_pass": ranking_pass,
            "baseline_selection_recheck_pass": bool(winner_recheck_pass),
            "net_speedup": throughput,
            "required_net_speedup_strictly_greater_than": MINIMUM_NET_SPEEDUP,
            "net_speedup_pass": speed_pass,
            "opt_in_fast_path_qualified": bool(
                equivalence and success_not_lower and ranking_pass and winner_recheck_pass and speed_pass
            ),
        }
    qualified = [arm for arm, detail in gate_summary.items() if detail["opt_in_fast_path_qualified"]]
    selected_opt_in_arm = max(
        qualified,
        key=lambda arm: gate_summary[arm]["net_speedup"],
        default=None,
    )
    final_identity = _source_identity(expected_commit)
    if initial_identity["moduleSha256"] != final_identity["moduleSha256"]:
        raise RuntimeError("benchmark target module bytes changed during the run")
    final_inputs = {
        "prior_config_path": str(prior_config_path),
        "prior_config_sha256": _sha256(prior_config_path),
        "simulation_config_path": str(simulation_config_path),
        "simulation_config_sha256": _sha256(simulation_config_path),
    }
    if final_inputs != frozen_inputs:
        raise RuntimeError("benchmark input configuration bytes changed during the run")

    paired_runs = [r for r in records if r["paired_evaluation"]]
    report = {
        "schema_version": 2,
        "experiment": "Issue38 Round2 11D decoupled solver/output-period acceleration gate",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "python": os.sys.version,
        "numpy": np.__version__,
        "pybamm": __import__("pybamm").__version__,
        "worktreePath": str(ROOT),
        "commitSha": initial_identity["commitSha"],
        "workingTreeClean": initial_identity["workingTreeClean"],
        "moduleSha256": initial_identity["moduleSha256"],
        "benchmarkCodeSha": initial_identity["moduleSha256"]["scripts/joule_mj1_11d_perf_benchmark.py"],
        "sourceIdentityRecheckedAtEnd": final_identity,
        "runManifestSha256": run_manifest_sha256,
        "inputConfigFiles": frozen_inputs,
        "sampling": {
            "kind": "deterministic synthetic physical-prior draw, stratified before any solver attempt",
            "seed": PREREGISTRATION_SEED,
            "draw_count": PREREGISTERED_DRAW_COUNT,
            "selected_count": len(candidates),
            "proposal_summary": sampling,
            "sealed_or_held_out_data_read": False,
            "candidate_manifest": candidates,
        },
        "fixed_solver_and_protocol_contract": {
            "initial_state_and_chemistry": "identical baseline pilot / same candidate coordinates",
            "var_pts": pilot["solver"]["var_pts"],
            "temperature_k": config["protocol"]["temperature_k"],
            "cc_cv_protocol": "same registered discharge CC then CV with same event termination definitions",
            "baseline": {"solver": "CasadiSolver", "mode": "safe", "rtol": 1e-3,
                         "atol": 1e-3, "output_period_s": 2},
            "candidate_arms": {
                arm: {"preset_name": preset, "solver": FAST_FORWARD_OPT_IN_PRESETS[preset]}
                for arm, preset in ARM_PRESETS.items()
            },
            "common_q_grid_ah": q_grid.tolist(),
            "common_q_grid_max_ah": common_q_max_ah,
            "common_q_grid_endpoint_margin_below_minimum_baseline_capacity_ah": 0.001,
            "comparison_tolerances": {
                "capacity_abs_diff_max_mah": 0.25,
                "voltage_rmse_max_v": 0.0005,
                "voltage_max_abs_diff_max_v": 0.001,
                "cc_cv_event_names_exact": True,
                "event_time_abs_diff_max_s": 2.0,
                "terminal_state_rtol": TERMINAL_STATE_RTOL,
                "terminal_state_atol": TERMINAL_STATE_ATOL,
            },
            "synthetic_objective_error_band_v_per_candidate": OBJECTIVE_ERROR_BAND_V,
            "minimum_net_speedup_strictly_greater_than": MINIMUM_NET_SPEEDUP,
        },
        "paired_candidate_timing_and_success": {
            "paired_candidate_denominator": EXPECTED_CANDIDATE_COUNT,
            "all_preregistered_candidates_retained_in_success_denominator": True,
            "special_failure_probe": {
                "status": "not_measured",
                "reason": "No separate failure-probe coordinates were pre-registered; hard-tail cohort candidates remain in paired denominator.",
            },
            "baseline": {
                "success_count": sum(r["status"] == "completed" for r in baseline_records),
                "success_denominator": EXPECTED_CANDIDATE_COUNT,
                "five_stage_timing": _phase_summary(baseline_records),
                "effective_throughput": _effective_throughput(baseline_records),
            },
            "arms": arm_metrics,
            "strict_tolerance_fallback_triggered": strict_fallback_triggered,
            "paired_run_count": len(paired_runs),
        },
        "objective_ranking_and_selection": ranking_report,
        "equivalenceVerdict": {
            "criteria": "all registered candidate numerical comparisons, success rate, synthetic objective ordering, and baseline selection rechecks pass",
            "arm_gates": gate_summary,
            "any_opt_in_arm_qualified": bool(qualified),
        },
        "optInFastPathQualified": selected_opt_in_arm is not None,
        "optInPresetName": ARM_PRESETS.get(selected_opt_in_arm) if selected_opt_in_arm else None,
        "selectedQualifiedArm": selected_opt_in_arm,
        "runtime_cache_enabled": False,
        "default_contract_changed": False,
        "runs": records,
    }
    _atomic_json(output_dir / "report.json", report)
    _write_runs_csv(output_dir / "runs.csv", records)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--prior-config", type=Path, default=ROOT / "configs/sbi_0p1c_prior.json")
    parser.add_argument("--simulation-config", type=Path, default=ROOT / "configs/sbi_0p1c_simulation.json")
    args = parser.parse_args()
    result = benchmark(
        args.output_dir.resolve(), args.prior_config.resolve(), args.simulation_config.resolve(),
        args.expected_commit,
    )
    print(json.dumps({
        "report": str((args.output_dir.resolve() / "report.json")),
        "commitSha": result["commitSha"],
        "workingTreeClean": result["workingTreeClean"],
        "equivalenceVerdict": result["equivalenceVerdict"],
        "optInFastPathQualified": result["optInFastPathQualified"],
        "optInPresetName": result["optInPresetName"],
    }, sort_keys=True), flush=True)
    # A scientifically unqualified preset is a completed benchmark with a negative gate verdict.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
