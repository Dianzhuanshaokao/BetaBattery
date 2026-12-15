#!/usr/bin/env python3
"""CPUcompute-only equivalence and throughput check for the 11D DFN cache."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import tempfile
import traceback

import numpy as np

from data_processing.mj1_raw_qv import load_config
from identification_11d.dfn_11d_runtime_cache import DFNRuntimeCache
from identification_11d.sbi_0p1c_prior import domain_diagnostics
from identification_11d.sbi_0p1c_simulation import ForwardModelFailure, run_dfn


ROOT = Path(__file__).resolve().parents[1]
PROFILE_FIELDS = (
    "parameter_processing_s",
    "model_build_and_discretization_s",
    "solver_setup_s",
    "integration_s",
    "postprocessing_s",
)
VOLTAGE_EQUIVALENCE_TOLERANCE_V = 1e-5
CAPACITY_EQUIVALENCE_TOLERANCE_MAH = 1e-3
SYNTHETIC_CANDIDATES = np.array([
    [-13.3, -13.5, -4.8, -4.9, 2.5, 1.4, -3.4, 0.55, 0.58, 0.70, 0.25],
    [-12.6, -14.0, -4.5, -5.3, 3.1, 1.8, -3.1, 0.60, 0.54, 0.72, 0.27],
    [-14.0, -12.8, -5.4, -4.6, 1.8, 1.1, -3.7, 0.65, 0.52, 0.68, 0.22],
], dtype=float)


def _require_cpucompute_environment() -> None:
    expected = {
        "SLURM_JOB_PARTITION": "CPUcompute",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "GPU": "0",
    }
    mismatches = {
        name: {"expected": value, "actual": os.environ.get(name)}
        for name, value in expected.items()
        if os.environ.get(name) != value
    }
    if not os.environ.get("SLURM_JOB_ID"):
        mismatches["SLURM_JOB_ID"] = {"expected": "set by Slurm", "actual": None}
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, ""):
        mismatches["CUDA_VISIBLE_DEVICES"] = {
            "expected": "empty or unset", "actual": os.environ.get("CUDA_VISIBLE_DEVICES")
        }
    if not os.environ.get("BETABATTERY_DATA_DIR"):
        mismatches["BETABATTERY_DATA_DIR"] = {"expected": "set", "actual": None}
    if mismatches:
        raise RuntimeError(f"real DFN benchmark requires the approved CPUcompute environment: {mismatches}")


def _coordinate_hash(coordinates: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(coordinates, dtype="<f8").tobytes()).hexdigest()


def _run(label, method, coordinates, config, pilot, cache=None):
    timing = {}
    record = {
        "label": label,
        "method": method,
        "candidate_sha256": _coordinate_hash(coordinates),
        "coordinates": np.asarray(coordinates, dtype=float).tolist(),
    }
    try:
        result = run_dfn(
            coordinates.copy(), config, pilot,
            use_runtime_cache=(method == "cached"),
            runtime_cache=cache,
            timing=timing,
        )
        record.update(
            status="completed",
            endpoint_capacity_ah=float(result["diagnostics"]["endpoint_capacity_ah"]),
            terminations=result["diagnostics"]["terminations"],
            initial_loaded_voltage_v=float(result["diagnostics"]["initial_loaded_voltage_v"]),
        )
        return record, result
    except ForwardModelFailure as error:
        record.update(status="forward_failed", exception_type=type(error).__name__, error=str(error))
        return record, None
    except Exception as error:
        record.update(
            status="configuration_error", exception_type=type(error).__name__, error=str(error),
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        record["timing"] = dict(timing)


def _compare(reference, actual):
    if reference is None or actual is None:
        return {
            "equivalent": False,
            "reason": "one or both forwards did not complete",
            "termination_strictly_identical": False,
        }
    voltage_a = np.asarray(reference["observation"][:, 1], dtype=np.float64) * 1.7
    voltage_b = np.asarray(actual["observation"][:, 1], dtype=np.float64) * 1.7
    if voltage_a.shape != voltage_b.shape:
        voltage_diff = float("inf")
    else:
        voltage_diff = float(np.max(np.abs(voltage_a - voltage_b)))
    capacity_diff = abs(
        float(reference["diagnostics"]["endpoint_capacity_ah"])
        - float(actual["diagnostics"]["endpoint_capacity_ah"])
    ) * 1000
    termination_same = (
        reference["diagnostics"]["terminations"] == actual["diagnostics"]["terminations"]
    )
    return {
        "max_abs_qv_voltage_diff_v": voltage_diff,
        "max_abs_capacity_diff_mah": capacity_diff,
        "termination_strictly_identical": termination_same,
        "equivalent": (
            voltage_diff <= VOLTAGE_EQUIVALENCE_TOLERANCE_V
            and capacity_diff <= CAPACITY_EQUIVALENCE_TOLERANCE_MAH
            and termination_same
        ),
    }


def _phase_means(records):
    eligible = [r for r in records if r["status"] == "completed"]
    if not eligible:
        return {name: None for name in PROFILE_FIELDS} | {"total_wall_s": None}
    return {
        **{
            name: float(np.mean([r["timing"].get(name, 0.0) for r in eligible]))
            for name in PROFILE_FIELDS
        },
        "total_wall_s": float(np.mean([r["timing"].get("total_wall_s", 0.0) for r in eligible])),
        "sample_count": len(eligible),
    }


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


def _write_runs_csv(path: Path, records) -> None:
    fields = [
        "label", "method", "status", "candidate_sha256", "cache_hit", "cache_key",
        *PROFILE_FIELDS, "total_wall_s", "endpoint_capacity_ah", "terminations",
        "exception_type", "error",
    ]
    with tempfile.NamedTemporaryFile(mode="w", newline="", prefix=".atomic_", suffix=".tmp",
                                     dir=path.parent, delete=False, encoding="utf-8") as handle:
        temporary = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {key: record.get(key) for key in fields}
            timing = record.get("timing", {})
            for field in PROFILE_FIELDS + ("total_wall_s", "cache_hit", "cache_key"):
                row[field] = timing.get(field)
            row["terminations"] = json.dumps(record.get("terminations"), separators=(",", ":"))
            writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())
    if path.exists():
        temporary.unlink(missing_ok=True)
        raise FileExistsError(f"refusing to overwrite {path}")
    os.replace(temporary, path)


def benchmark(output_dir: Path, prior_config_path: Path, simulation_config_path: Path):
    _require_cpucompute_environment()
    config = load_config(prior_config_path)
    pilot = json.loads(simulation_config_path.read_text(encoding="utf-8"))
    candidates = SYNTHETIC_CANDIDATES.copy()
    sampling = {"kind": "fixed_synthetic_design_within_physical_prior", "seed": None}
    if not domain_diagnostics(candidates, config)["valid"].all():
        raise ValueError("fixed synthetic candidates left the registered physical prior domain")
    if not np.all(np.ptp(candidates, axis=0) > 0):
        raise AssertionError("fixed prior candidates must vary in all eleven coordinates")
    if np.any(np.all(candidates[:-1] == candidates[1:], axis=1)):
        raise AssertionError("adjacent synthetic candidates unexpectedly match")

    initial_shift = candidates[0].copy()
    initial_shift[9] += 0.01
    initial_shift[10] += 0.01
    if not domain_diagnostics(initial_shift[None, :], config)["valid"][0]:
        raise ValueError("fixed initial-stoichiometry perturbation left the registered prior domain")

    failure_candidates = np.array([
        [-16.0, -16.0, -8.0, -8.0, 0.3, 0.3, -1.0, 0.4, 0.4, 0.473, 0.3755],
        [-16.0, -10.0, -8.0, -2.0, 0.3, 0.3, -1.0, 0.4, 0.4, 0.52, 0.36],
        [-10.0, -16.0, -8.0, -8.0, 0.3, 0.3, -1.0, 0.4, 0.4, 0.60, 0.30],
    ], dtype=float)
    valid_failure_candidates = domain_diagnostics(failure_candidates, config)["valid"]
    if not valid_failure_candidates.all():
        raise ValueError("a registered extreme failure candidate left the physical prior domain")

    records = []
    baseline = {}

    def baseline_run(label, coordinates):
        record, result = _run(label, "baseline", coordinates, config, pilot)
        records.append(record)
        if record["status"] == "configuration_error":
            raise RuntimeError(record["error"])
        baseline.setdefault(_coordinate_hash(coordinates), []).append((record, result))
        return record, result

    theta1, theta2, theta3 = candidates
    baseline_t1, result_t1 = baseline_run("baseline_theta1", theta1)
    baseline_t1_repeat, result_t1_repeat = baseline_run("baseline_theta1_repeat", theta1)
    baseline_t2, result_t2 = baseline_run("baseline_theta2", theta2)
    baseline_t3, result_t3 = baseline_run("baseline_theta3", theta3)
    baseline_shift, result_shift = baseline_run("baseline_theta1_initial_shift", initial_shift)

    main_cache = DFNRuntimeCache()
    cached_results = {}
    for label, coordinates in (
        ("cached_theta1_cold", theta1),
        ("cached_theta1_hot_repeat", theta1),
        ("cached_theta2", theta2),
        ("cached_theta3", theta3),
        ("cached_theta1_return", theta1),
        ("cached_theta1_initial_shift", initial_shift),
    ):
        record, result = _run(label, "cached", coordinates, config, pilot, main_cache)
        records.append(record)
        cached_results[label] = (record, result)
        if record["status"] == "configuration_error":
            raise RuntimeError(record["error"])

    reload_cache = DFNRuntimeCache()
    reload_record, reload_result = _run(
        "cached_fresh_cache_theta1", "cached", theta1, config, pilot, reload_cache
    )
    records.append(reload_record)
    if reload_record["status"] == "configuration_error":
        raise RuntimeError(reload_record["error"])
    reload_shift_record, reload_shift_result = _run(
        "cached_fresh_cache_theta1_initial_shift", "cached", initial_shift,
        config, pilot, reload_cache,
    )
    records.append(reload_shift_record)
    if reload_shift_record["status"] == "configuration_error":
        raise RuntimeError(reload_shift_record["error"])

    comparisons = {
        "baseline_same_parameter_repeat": _compare(result_t1, result_t1_repeat),
        "same_parameter_first": _compare(result_t1, cached_results["cached_theta1_cold"][1]),
        "same_parameter_repeat": _compare(result_t1_repeat, cached_results["cached_theta1_hot_repeat"][1]),
        "sequence_theta2": _compare(result_t2, cached_results["cached_theta2"][1]),
        "sequence_theta3": _compare(result_t3, cached_results["cached_theta3"][1]),
        "sequence_theta1_return": _compare(result_t1, cached_results["cached_theta1_return"][1]),
        "initial_stoichiometry_shift_reused_cache": _compare(
            result_shift, cached_results["cached_theta1_initial_shift"][1]
        ),
        "fresh_cache_reload": _compare(result_t1, reload_result),
        "fresh_cache_initial_stoichiometry_shift": _compare(result_shift, reload_shift_result),
    }

    failure_check = {
        "attempted_valid_prior_candidates": [],
        "failure_candidate_found": False,
        "failure_type_equivalent": False,
        "failure_message_equivalent": False,
        "cache_entries_after_failure": None,
        "post_failure_normal_point_equivalent": False,
    }
    for index, coordinates in enumerate(failure_candidates):
        label = f"baseline_extreme_failure_candidate_{index}"
        record, result = baseline_run(label, coordinates)
        failure_check["attempted_valid_prior_candidates"].append({
            "candidate_sha256": record["candidate_sha256"],
            "status": record["status"],
            "exception_type": record.get("exception_type"),
        })
        if record["status"] != "forward_failed":
            continue
        failure_check["failure_candidate_found"] = True
        cache = DFNRuntimeCache()
        cached_failure_record, cached_failure_result = _run(
            f"cached_extreme_failure_candidate_{index}", "cached", coordinates,
            config, pilot, cache,
        )
        records.append(cached_failure_record)
        failure_check["cached_exception_type"] = cached_failure_record.get("exception_type")
        failure_check["baseline_exception_type"] = record.get("exception_type")
        failure_check["failure_type_equivalent"] = (
            cached_failure_record["status"] == "forward_failed"
            and cached_failure_record.get("exception_type") == record.get("exception_type")
        )
        failure_check["cached_failure_message"] = cached_failure_record.get("error")
        failure_check["baseline_failure_message"] = record.get("error")
        failure_check["failure_message_equivalent"] = (
            cached_failure_record.get("error") == record.get("error")
        )
        failure_check["cache_entries_after_failure"] = cache.snapshot()["entries"]
        normal_record, normal_result = _run(
            "cached_normal_after_failure", "cached", theta1, config, pilot, cache
        )
        records.append(normal_record)
        failure_check["post_failure_normal_point_equivalent"] = (
            normal_record["status"] == "completed"
            and _compare(result_t1, normal_result)["equivalent"]
        )
        failure_check["post_failure_normal_comparison"] = _compare(result_t1, normal_result)
        failure_check["post_failure_cache_snapshot"] = cache.snapshot()
        break

    success_comparisons = all(value.get("equivalent", False) for value in comparisons.values())
    all_terminations_identical = all(
        value.get("termination_strictly_identical", False) for value in comparisons.values()
    )
    failure_equivalent = (
        failure_check["failure_candidate_found"]
        and failure_check["failure_type_equivalent"]
        and failure_check["failure_message_equivalent"]
        and failure_check["cache_entries_after_failure"] == 0
        and failure_check["post_failure_normal_point_equivalent"]
    )
    all_cases_passed = success_comparisons and all_terminations_identical and failure_equivalent

    baseline_successes = [r for r in records if r["method"] == "baseline" and r["status"] == "completed"]
    cached_successes = [r for r in records if r["method"] == "cached" and r["status"] == "completed"]
    cached_hot = [r for r in cached_successes if r["timing"].get("cache_hit") is True]
    cached_cold = [r for r in cached_successes if r["timing"].get("cache_hit") is False]
    baseline_mean_s = float(np.mean([r["timing"]["total_wall_s"] for r in baseline_successes])) if baseline_successes else None
    cached_all_mean_s = float(np.mean([r["timing"]["total_wall_s"] for r in cached_successes])) if cached_successes else None
    cached_hot_mean_s = float(np.mean([r["timing"]["total_wall_s"] for r in cached_hot])) if cached_hot else None
    throughput = {
        "baseline_success_evals_per_hour": 3600 / baseline_mean_s if baseline_mean_s else None,
        "cached_all_success_evals_per_hour": 3600 / cached_all_mean_s if cached_all_mean_s else None,
        "cached_hot_success_evals_per_hour": 3600 / cached_hot_mean_s if cached_hot_mean_s else None,
        "baseline_mean_wall_s": baseline_mean_s,
        "cached_all_mean_wall_s": cached_all_mean_s,
        "cached_hot_mean_wall_s": cached_hot_mean_s,
        "overall_speedup": baseline_mean_s / cached_all_mean_s if baseline_mean_s and cached_all_mean_s else None,
        "hot_speedup": baseline_mean_s / cached_hot_mean_s if baseline_mean_s and cached_hot_mean_s else None,
        "baseline_success_count": len(baseline_successes),
        "cached_success_count": len(cached_successes),
    }
    profiling = {
        "baseline_mean": _phase_means(baseline_successes),
        "cached_cold_mean": _phase_means(cached_cold),
        "cached_hot_mean": _phase_means(cached_hot),
        "phase_definition": {
            "parameter_processing_s": "decode, prior/static validation, and ParameterValues construction",
            "model_build_and_discretization_s": "DFN/Experiment/Simulation and PyBaMM experiment model, mesh, and discretization build",
            "solver_setup_s": "CasadiSolver construction, set_up, and CasADi integrator creation/compilation",
            "integration_s": "CC and CV solve wall time after measured build and solver setup",
            "postprocessing_s": "step extraction, combine_steps, encode_qv, and trace_diagnostics",
        },
    }

    report = {
        "schema_version": 1,
        "experiment": "Issue38 Round1 TrackB 11D runtime cache performance/equivalence",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "python": os.sys.version,
        "numpy": np.__version__,
        "pybamm": __import__("pybamm").__version__,
        "sampling": sampling,
        "candidate_coordinates": {"theta1": theta1.tolist(), "theta2": theta2.tolist(),
                                  "theta3": theta3.tolist(), "theta1_initial_shift": initial_shift.tolist()},
        "all_eleven_dimensions_vary_across_theta1_theta2_theta3": bool(np.all(np.ptp(candidates, axis=0) > 0)),
        "changed_dimensions_theta1_to_theta2": np.flatnonzero(theta1 != theta2).tolist(),
        "changed_dimensions_theta2_to_theta3": np.flatnonzero(theta2 != theta3).tolist(),
        "initial_stoichiometry_change_only_indices": np.flatnonzero(initial_shift != theta1).tolist(),
        "profiling_breakdown": profiling,
        "equivalence_metrics": {
            "tolerances": {
                "max_abs_qv_voltage_diff_v": VOLTAGE_EQUIVALENCE_TOLERANCE_V,
                "max_abs_capacity_diff_mah": CAPACITY_EQUIVALENCE_TOLERANCE_MAH,
            },
            "comparisons": comparisons,
            "failure_behavior": failure_check,
            "all_successful_case_comparisons_pass": success_comparisons,
            "termination_100_percent_identical": all_terminations_identical,
            "failure_equivalent_and_zero_pollution": failure_equivalent,
            "all_cases_passed": all_cases_passed,
        },
        "throughput_comparison": throughput,
        "default_enabled": False,
        "default_enable_gate_passed": all_cases_passed,
        "runs": records,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(output_dir / "report.json", report)
    _write_runs_csv(output_dir / "runs.csv", records)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prior-config", type=Path, default=ROOT / "configs/sbi_0p1c_prior.json")
    parser.add_argument("--simulation-config", type=Path, default=ROOT / "configs/sbi_0p1c_simulation.json")
    args = parser.parse_args()
    result = benchmark(
        args.output_dir.resolve(), args.prior_config.resolve(), args.simulation_config.resolve(),
    )
    print(json.dumps({
        "report": str((args.output_dir.resolve() / "report.json")),
        "all_cases_passed": result["equivalence_metrics"]["all_cases_passed"],
        "throughput_comparison": result["throughput_comparison"],
    }, sort_keys=True), flush=True)
    return 0 if result["equivalence_metrics"]["all_cases_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
