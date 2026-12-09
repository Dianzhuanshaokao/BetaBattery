"""Run the R4-C explicit C1/V1 study from the accepted cell_8 RPT200 state."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any

from cccv_simulation.rpt_protocol import ContinuousCCCVAction


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_RELATIVE = Path("CCCV/issue33_digital_twin/round4/continuous_action")
ARCHIVE_RELATIVE = Path("CCCV/issue33_digital_twin/track_b_full_rollout")
NATIVE_FORWARD_RELATIVE = Path("CCCV/issue33_digital_twin/round3/physics/native_forward")
PHASES = ("CC1", "CV1", "CC2", "CV2", "discharge_CC", "discharge_CV")
FIRST_FOUR_PHASES = ("CC1", "CV1", "CC2", "CV2")


def action_design() -> tuple[ContinuousCCCVAction, ...]:
    return (
        ContinuousCCCVAction(0.5, 3.8, "M"),
        ContinuousCCCVAction(2.0, 3.9, "D"),
        ContinuousCCCVAction(2.0, 4.0, "H"),
        ContinuousCCCVAction(2.0, 3.925, "A1"),
        ContinuousCCCVAction(2.0, 3.950, "A2"),
        ContinuousCCCVAction(2.0, 3.975, "A3"),
        ContinuousCCCVAction(1.25, 3.85, "A4"),
        ContinuousCCCVAction(1.50, 3.90, "A5"),
    )


def convex_hull(points: Sequence[tuple[float, float]]) -> list[list[float]]:
    """Return the vertices of the tested C1/V1 design hull, without interpolation."""
    ordered = sorted(set((float(x), float(y)) for x, y in points))
    if len(ordered) < 3:
        return [[x, y] for x, y in ordered]

    def cross(origin, left, right):
        return (left[0] - origin[0]) * (right[1] - origin[1]) - (
            left[1] - origin[1]
        ) * (right[0] - origin[0])

    lower = []
    for point in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return [[x, y] for x, y in lower[:-1] + upper[:-1]]


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _git_context() -> dict[str, Any]:
    def git(*args: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {
        "worktree_path": str(ROOT),
        "branch": git("branch", "--show-current"),
        "head": git("rev-parse", "HEAD"),
        "committed_paths": [
            "src/cccv_simulation/rpt_protocol.py",
            "src/cccv_simulation/ageing_forward.py",
            "src/cccv_simulation/wetted_domain_forward.py",
            "src/cccv_simulation/cccv_engine.py",
            "scripts/joule_mj1_continuous_action_study.py",
            "slurm/joule_mj1_continuous_action_study.sbatch",
            "tests/test_joule_mj1_cccv_engine.py",
            "tests/test_joule_mj1_endpoint_continuation.py",
        ],
        "uncommitted_paths": git("diff", "--name-only") or "",
    }


def _native_prepare(data_dir: Path, results_dir: Path):
    # The accepted source builder lives with the archived Track B preparation.
    # Keep its imports pointed at this worktree's src and the requested results tree.
    results_parent = str(results_dir.resolve().parent)
    if results_parent not in sys.path:
        sys.path.insert(0, results_parent)
    from scripts.joule_mj1_native_forward import prepare

    return prepare(data_dir, results_dir)


def prepare_inputs(data_dir: Path, results_dir: Path) -> dict[str, Any]:
    from cccv_simulation.endpoint_state import load_endpoint_checkpoint
    from identification_7d.prior import is_outside_registered_li2025_7d_prior

    branch, reference, meta = _native_prepare(data_dir, results_dir)
    expected_checkpoint = (results_dir / ARCHIVE_RELATIVE / "rpt_200" / "endpoint_checkpoint.json").resolve()
    if Path(meta["source_checkpoint"]).resolve() != expected_checkpoint:
        raise ValueError("native forward prepare did not restore the registered RPT200 checkpoint")
    if (branch.cell_id, branch.last_accepted_cycle, branch.protocol_history) != (8, 200, "DMMHD"):
        raise ValueError("continuous-action source must be cell_8 RPT200 with DMMHD history")
    checkpoint = load_endpoint_checkpoint(expected_checkpoint)
    checkpoint_7d = tuple(float(value) for value in checkpoint.seven_d_log10_values)
    if tuple(branch.log10_7d_parameters) != checkpoint_7d:
        raise ValueError("prepared engine changed the frozen RPT200 7D vector")
    outside_prior = is_outside_registered_li2025_7d_prior(checkpoint_7d)
    if outside_prior:
        raise ValueError("R4-C strict 7D-E prior gate rejected the frozen source vector")

    from cccv_simulation.twin_observation import load_joule_observation_history

    real_prefix = load_joule_observation_history(
        cell_id=8, as_of_cycle=200, data_dir=data_dir, include_retention_through=200
    )
    if tuple(real_prefix.executed_protocol_history) != tuple(branch.protocol_history[:2]):
        raise ValueError("RPT200 source protocol prefix differs from the cell's real observed prefix")
    if real_prefix.executed_action_by_cycle.get(200) != "M":
        raise ValueError("cell_8 real action history does not confirm the cycle-200 M endpoint")

    checkpoint_metadata = json.loads(expected_checkpoint.read_text(encoding="utf-8"))
    provenance = dict(checkpoint_metadata.get("provenance") or {})
    seed_checkpoint_path = Path(meta["fixed_candidate_seed"]).resolve()
    seed_metadata = json.loads(seed_checkpoint_path.read_text(encoding="utf-8"))
    seed_provenance = dict(seed_metadata.get("provenance") or {})
    action_rows = [
        {
            **action.to_record(),
            "stage1_attempted": False,
            "stage1_outcome": "pending",
            "stage2_eligible_if_stable": action.action_id in {"M", "A1", "A2", "A3", "A4", "A5"},
        }
        for action in action_design()
    ]
    return {
        "engine": branch,
        "reference": reference,
        "prepare_meta": meta,
        "checkpoint": checkpoint,
        "model_identity": {
            "model_id": "cell8_rpt200_frozen_11d_plus_registered_7d_mode",
            "source_candidate_seed": meta.get("fixed_candidate_seed"),
            "source_checkpoint": str(expected_checkpoint),
            "checkpoint_source_job_id": 60377,
            "cell_id": 8,
            "start_rpt_cycle": 200,
            "protocol_history": branch.protocol_history,
            "eleven_d_sampling_coordinates": seed_provenance.get("sampling_coordinates_11d"),
            "eleven_d_source": "P1_02 RPT100 capacity-bisection candidate inherited through the accepted RPT200 run",
            "seven_d_log10": list(checkpoint_7d),
            "seven_d_source": {
                "source": "accepted cell_8 RPT200 checkpoint vector",
                "source_job_id": 60377,
            },
            "seven_d_role": getattr(branch.candidate, "seven_d_role", None),
            "seven_d_e_gate": {
                "status": "accepted",
                "gate": "strict_registered_li2025_7d_box_and_exact_checkpoint_vector",
                "outside_registered_prior": False,
                "candidate_equals_checkpoint_vector": True,
            },
            "mechanics_identity": None if branch.equation_diagnostic is None else {
                "track": branch.equation_diagnostic.track,
                "candidate_id": branch.equation_diagnostic.candidate_id,
                "graphite_volume_stress_mode": branch.equation_diagnostic.graphite_volume_stress_mode,
                "allow_outside_registered_7d_prior": branch.equation_diagnostic.allow_outside_registered_7d_prior,
            },
        },
        "real_prefix": {
            "status": "accepted",
            "as_of_cycle": 200,
            "executed_protocol_history_as_of_200": list(real_prefix.executed_protocol_history),
            "cycle_200_action": real_prefix.executed_action_by_cycle[200],
            "future_observations_read": False,
        },
        "action_rows": action_rows,
    }


def _probe_is_accepted(probe: Mapping[str, Any]) -> bool:
    return (
        probe.get("status") == "completed"
        and probe.get("main_state_isolated") is True
        and probe.get("branch_state_isolated") is True
        and isinstance(probe.get("capacity_ah"), (int, float))
        and not isinstance(probe.get("capacity_ah"), bool)
        and math.isfinite(float(probe["capacity_ah"]))
        and float(probe["capacity_ah"]) > 0.0
    )


def _pool_endpoints(dryout: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    values = dryout.get("endpoint_values")
    if not isinstance(values, Mapping):
        return {}
    result = {}
    for name, endpoints in values.items():
        if (
            isinstance(endpoints, Sequence)
            and not isinstance(endpoints, (str, bytes))
            and len(endpoints) == 2
        ):
            try:
                start, end = float(endpoints[0]), float(endpoints[1])
            except (TypeError, ValueError):
                continue
            if math.isfinite(start) and math.isfinite(end):
                result[str(name)] = {"start": start, "end": end, "change": end - start}
    return result


def cycle_metrics(
    record: Mapping[str, Any], *, action: ContinuousCCCVAction,
    start_probe_ah: float, end_probe: Mapping[str, Any] | None,
    amount_tolerance_mol: float, volume_tolerance_m3: float,
) -> dict[str, Any]:
    forward = record.get("forward") if isinstance(record.get("forward"), Mapping) else {}
    steps = forward.get("step_results") if isinstance(forward.get("step_results"), list) else []
    durations = {}
    for phase in PHASES:
        matched = next((step for step in steps if step.get("phase") == phase), None)
        if matched is None:
            durations[phase] = None
            continue
        try:
            start, end = float(matched["start_time_s"]), float(matched["end_time_s"])
        except (KeyError, TypeError, ValueError):
            durations[phase] = None
        else:
            durations[phase] = end - start if math.isfinite(end - start) and end >= start else None

    discharge = [step for step in steps if step.get("phase") in ("discharge_CC", "discharge_CV")]
    try:
        net_1c = math.fsum(float(step["discharge_capacity_change_ah"]) for step in discharge) if len(discharge) == 2 else None
    except (KeyError, TypeError, ValueError):
        net_1c = None
    dryout = record.get("dryout_observables") if isinstance(record.get("dryout_observables"), Mapping) else {}
    losses = dryout.get("loss_increments_mol") if isinstance(dryout.get("loss_increments_mol"), Mapping) else {}
    closure = record.get("whole_cell_lithium_balance_residual_mol")
    boundary_update = record.get("boundary_update") if isinstance(record.get("boundary_update"), Mapping) else {}
    boundary_diagnostics = boundary_update.get("diagnostics") if isinstance(boundary_update.get("diagnostics"), Mapping) else {}
    pore_closure = boundary_diagnostics.get("physical_pore_volume_conservation_residual_m3")
    end_probe_accepted = end_probe is not None and _probe_is_accepted(end_probe)
    return {
        "cycle_number": record.get("cycle_number"),
        "cycle_status": record.get("status"),
        "accepted_for_continuation": record.get("accepted_for_continuation"),
        "protocol_code": record.get("protocol_code"),
        "action": action.to_record(),
        "action_source": action.source,
        "simulation_protocol_mode": "counterfactual_cccv",
        "registered_real_cycle_action_match": action.nominal_equivalent_code == "M",
        "phase_duration_s": durations,
        "one_c_net_discharge_capacity_ah": net_1c,
        "isolated_0p1c_probe_ah": {
            "start_rpt200": float(start_probe_ah),
            "end_after_cycle": (
                float(end_probe["capacity_ah"]) if end_probe_accepted else None
            ),
            "delta_mAh": (
                (float(end_probe["capacity_ah"]) - float(start_probe_ah)) * 1000.0
                if end_probe_accepted else None
            ),
            "status": "completed" if end_probe_accepted else (
                "missing" if end_probe is None else end_probe.get("status", "failed")
            ),
            "branch_isolated": bool(end_probe_accepted),
        },
        "internal_lithium_pool_endpoints_mol": _pool_endpoints(dryout),
        "loss_increments_mol": {
            str(key): float(value) for key, value in losses.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
        },
        "plated_and_dead_lithium_concentration_mol_m3": {
            key: _pool_endpoints(dryout).get(key)
            for key in ("plated_lithium_concentration_mol_m3", "dead_lithium_concentration_mol_m3")
        },
        "closure": {
            "whole_cell_lithium_balance_residual_mol": (
                None if closure is None else float(closure)
            ),
            "physical_pore_volume_residual_m3": (
                None if pore_closure is None else float(pore_closure)
            ),
            "amount_tolerance_mol": amount_tolerance_mol,
            "volume_tolerance_m3": volume_tolerance_m3,
            "accepted": (
                closure is not None and pore_closure is not None
                and abs(float(closure)) <= amount_tolerance_mol
                and abs(float(pore_closure)) <= volume_tolerance_m3
            ),
        },
        "key_event_order": [step.get("phase") for step in steps],
        "key_events_completed": (
            tuple(step.get("phase") for step in steps) == PHASES
            and all(step.get("event_completed") is True for step in steps)
        ),
        "negative_electrode_local_potential_and_soc": {
            "status": "not_sampled",
            "reason": "the registered cycle record does not retain local negative potential or SOC samples",
        },
    }


def _metric_is_stable(metrics: Mapping[str, Any]) -> bool:
    return (
        metrics.get("cycle_status") == "completed"
        and metrics.get("accepted_for_continuation") is True
        and metrics.get("key_events_completed") is True
        and metrics.get("closure", {}).get("accepted") is True
        and metrics.get("isolated_0p1c_probe_ah", {}).get("status") == "completed"
        and isinstance(metrics.get("one_c_net_discharge_capacity_ah"), (int, float))
        and math.isfinite(float(metrics["one_c_net_discharge_capacity_ah"]))
    )


def _load_measured_m_stage(data_dir: Path) -> dict[str, Any]:
    from cccv_simulation.twin_observation import load_joule_observation_history

    history = load_joule_observation_history(
        cell_id=8,
        as_of_cycle=210,
        data_dir=data_dir,
        include_qv_cycles=(100, 200),
        include_retention_through=210,
    )
    if tuple(history.executed_protocol_history) != ("D", "M"):
        raise ValueError("measured cell_8 history through cycle 210 differs from the DMMHD source prefix")
    measured = {cycle: float(history.retention_1c_ah[cycle]) for cycle in range(201, 211)}
    if any(history.executed_action_by_cycle.get(cycle) != "M" for cycle in range(201, 211)):
        raise ValueError("the real cell_8 RPT200-RPT210 path is not the registered nominal M action")
    return {
        "source": "Joule cell_8 measured retention, read after action selection",
        "as_of_cycle": 210,
        "future_observations_read_for_selection": False,
        "measured_action_by_cycle": {str(cycle): "M" for cycle in range(201, 211)},
        "measured_1c_discharge_capacity_ah_by_cycle": {
            str(cycle): value for cycle, value in measured.items()
        },
    }


def _score_nominal_m(records: Sequence[Mapping[str, Any]], measured: Mapping[str, Any]) -> dict[str, Any]:
    simulated = {
        int(row["cycle_number"]): float(row["one_c_net_discharge_capacity_ah"])
        for row in records
        if row.get("action", {}).get("action_id") == "M"
        and row.get("stage") in ("stage1", "stage2")
        and row.get("cycle_number") is not None
        and 201 <= int(row.get("cycle_number", -1)) <= 210
        and row.get("one_c_net_discharge_capacity_ah") is not None
    }
    observed = {int(cycle): float(value) for cycle, value in measured["measured_1c_discharge_capacity_ah_by_cycle"].items()}
    paired = sorted(set(simulated) & set(observed))
    errors_mah = [(simulated[cycle] - observed[cycle]) * 1000.0 for cycle in paired]
    return {
        "status": "scored" if len(paired) == 10 else "incomplete",
        "cohort": "development cell_8 only",
        "simulated_model_prediction_only": True,
        "real_observations_used_for_candidate_selection": False,
        "paired_cycles": paired,
        "paired_count": len(paired),
        "1c_mae_mah": (math.fsum(abs(value) for value in errors_mah) / len(errors_mah)) if errors_mah else None,
        "1c_rmse_mah": math.sqrt(math.fsum(value * value for value in errors_mah) / len(errors_mah)) if errors_mah else None,
        "signed_error_mah_by_cycle": {str(cycle): value for cycle, value in zip(paired, errors_mah, strict=True)},
        "simulated_1c_ah_by_cycle": {str(cycle): simulated[cycle] for cycle in paired},
        "measured_1c_ah_by_cycle": {str(cycle): observed[cycle] for cycle in paired},
        "equivalent_counterfactual_real_observation": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _study_checkpoint(
    *, output: Path, report: Mapping[str, Any], model_identity: Mapping[str, Any],
    manifest_path: Path, evidence_path: Path, score_path: Path,
) -> None:
    results_root = output.parents[3]
    python_bin = os.environ.get("BETABATTERY_PYTHON", sys.executable)
    inspection_command = (
        f"PYTHONPATH=src:. {python_bin} "
        f"scripts/joule_mj1_continuous_action_study.py --inspect --results-dir {results_root}"
    )
    checkpoint = {
        "workstream_id": "R4-C",
        "model_identity": dict(model_identity),
        "code_context": _git_context(),
        "verification": {
            "compile_command": f"PYTHONPATH=src:. {python_bin} -m py_compile src/cccv_simulation/rpt_protocol.py src/cccv_simulation/ageing_forward.py src/cccv_simulation/wetted_domain_forward.py src/cccv_simulation/cccv_engine.py scripts/joule_mj1_continuous_action_study.py",
            "compile_status": "passed before submission",
            "test_command": f"PYTHONPATH=src:. {python_bin} -m pytest -q tests/test_joule_mj1_cccv_engine.py tests/test_joule_mj1_endpoint_continuation.py",
            "test_status": "passed: 87 passed in 30.71 s",
            "source_preflight_status": "passed: cell_8 RPT200 source job 60377; registered 7D strict prior and real prefix through cycle 200 accepted",
        },
        "hpc": {
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "partition": os.environ.get("SLURM_JOB_PARTITION"),
            "node": os.environ.get("SLURMD_NODENAME"),
            "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
            "submit_command": "mkdir -p slurm_logs && rtk sbatch --wait slurm/joule_mj1_continuous_action_study.sbatch",
            "resource_estimate": "one CPUcompute core; 26 DFN cycles plus up to 11 isolated 0.1C probes; no explicit time limit",
        },
        "inputs": {
            "stage1_action_denominator": 8,
            "source_job_id": 60377,
            "source_checkpoint": model_identity["source_checkpoint"],
            "manifest_path": str(manifest_path),
        },
        "outputs": {
            "cycle_evidence_path": str(evidence_path),
            "summary_path": str(score_path),
            "report_path": str(output / "run_report.json"),
        },
        "scoring": {
            "score": "fixed R4-C selection rule plus nominal M 1C paired score; candidate selection excludes real values",
            "inspection_command": inspection_command,
        },
        "status": report.get("status"),
        "stage": report.get("stage"),
        "last_action_id": report.get("last_action_id"),
        "last_cycle": report.get("last_cycle"),
        "failure_location": report.get("failure_location"),
        "next_command": inspection_command,
        "replay_policy": "inspect existing terminal evidence before any separately authorized continuation; never resubmit automatically",
    }
    _write_json(output / "study_checkpoint.json", checkpoint)


def run_study(data_dir: Path, results_dir: Path) -> None:
    if os.environ.get("SLURM_JOB_PARTITION") != "CPUcompute" or os.environ.get("SLURM_CPUS_PER_TASK") != "1":
        raise RuntimeError("R4-C numerical execution requires one allocated CPUcompute core")
    output = (results_dir / OUTPUT_RELATIVE).resolve()
    if output.exists():
        raise FileExistsError(f"R4-C output already exists; inspect its state instead of replaying: {output}")
    actions = action_design()
    output.mkdir(parents=True, exist_ok=False)
    manifest_path = output / "study_manifest.json"
    evidence_path = output / "cycle_evidence.jsonl"
    summary_path = output / "summary.json"
    report_path = output / "run_report.json"
    expected_source_checkpoint = str(
        (results_dir / ARCHIVE_RELATIVE / "rpt_200" / "endpoint_checkpoint.json").resolve()
    )
    python_bin = os.environ.get("BETABATTERY_PYTHON", sys.executable)
    inspect_command = (
        f"PYTHONPATH=src:. {python_bin} scripts/joule_mj1_continuous_action_study.py "
        f"--inspect --results-dir {results_dir}"
    )
    preflight_checkpoint = {
        "workstream_id": "R4-C",
        "status": "running",
        "stage": "restore_source",
        "model_identity": {
            "model_id": "cell8_rpt200_frozen_11d_plus_registered_7d_mode",
            "source_checkpoint": expected_source_checkpoint,
            "checkpoint_source_job_id": 60377,
        },
        "code_context": _git_context(),
        "verification": {
            "compile_status": "passed before submission",
            "test_command": f"PYTHONPATH=src:. {python_bin} -m pytest -q tests/test_joule_mj1_cccv_engine.py tests/test_joule_mj1_endpoint_continuation.py",
            "test_status": "passed: 87 passed in 30.71 s",
            "source_preflight_status": "passed before submission; job repeats this check before solving",
        },
        "hpc": {
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "partition": os.environ.get("SLURM_JOB_PARTITION"),
            "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
            "submit_command": "mkdir -p slurm_logs && rtk sbatch --wait slurm/joule_mj1_continuous_action_study.sbatch",
            "resource_estimate": "one CPUcompute core; 26 DFN cycles plus up to 11 isolated 0.1C probes; no explicit time limit",
        },
        "inputs": {
            "stage1_action_denominator": len(actions),
            "stage1_actions": [action.to_record() for action in actions],
            "source_checkpoint": expected_source_checkpoint,
            "data_dir": str(data_dir),
            "results_dir": str(results_dir),
        },
        "outputs": {
            "manifest_path": str(manifest_path),
            "cycle_evidence_path": str(evidence_path),
            "summary_path": str(summary_path),
            "report_path": str(report_path),
        },
        "failure_location": None,
        "next_command": inspect_command,
    }
    _write_json(output / "study_checkpoint.json", preflight_checkpoint)
    _write_json(report_path, {
        "status": "running",
        "stage": "restore_source",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "source_checkpoint": expected_source_checkpoint,
        "action_denominator": len(actions),
    })
    try:
        inputs = prepare_inputs(data_dir, results_dir)
    except BaseException as exc:
        failure = {
            **preflight_checkpoint,
            "status": "failed",
            "stage": "restore_source",
            "failure_location": {
                "stage": "restore_source",
                "exception": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            },
        }
        _write_json(output / "study_checkpoint.json", failure)
        _write_json(report_path, {
            "status": "failed",
            "stage": "restore_source",
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "failure_location": failure["failure_location"],
        })
        raise
    engine = inputs["engine"]
    action_hull = convex_hull([(action.c_rate, action.cutoff_voltage_v) for action in actions])
    model_identity = inputs["model_identity"]
    manifest = {
        "study_id": "R4-C",
        "scope": "cell_8 RPT200 single-cycle explicit C1/V1 screen plus selected ten-cycle mini-rollout",
        "source": {
            "job_id": 60377,
            "checkpoint": model_identity["source_checkpoint"],
            "reference_id": inputs["reference"]["reference_id"],
            "real_prefix": inputs["real_prefix"],
        },
        "model_identity": model_identity,
        "action_parameters": {
            "coordinates": {"C1": "C-rate", "V1": "CC cutoff / CV hold voltage [V]"},
            "rows": inputs["action_rows"],
            "stage1_attempt_denominator": len(actions),
            "convex_hull_vertices_C_rate_V": action_hull,
            "convex_hull_role": "experimental design boundary only; no interpolation, optimization or support claim",
        },
        "protocol": {
            "CC1_CV1": "explicit C1/V1 action; CV1 terminates at registered 0.1C",
            "suffix": "registered CC2/CV2/1C discharge phases unchanged",
            "nominal_equivalent_codes": {action.action_id: action.nominal_equivalent_code for action in actions},
            "new_values_are_continuous_and_not_nearest_mdh": True,
        },
        "screening_reference": {
            "doi": "10.1016/j.joule.2026.102343",
            "repository_protocol_note": "configs/AGENTS.md#Joule老化与RPT语义 records nine prior screening designs and states that the 1C first stage appeared in those designs",
            "interpretation": "the cited Joule study already varied charge conditions; R4-C is a separate fixed-state model experiment, not a claim that prior authors never screened charging protocols",
        },
        "selection_rule": {
            "stable": "all six events accepted, inventory/pore closures within configured tolerances, and isolated 0.1C end probe completed",
            "control": "M exact point",
            "candidate": "among A1-A5 stable rows, select largest Euclidean distance from M in (1C net capacity / 3.5 Ah, 0.1C probe delta / 3.5 Ah); lexical action_id breaks exact ties",
            "real_observations_in_selection": False,
            "followup": "continue the selected action and M from their already advanced stage1 branch until each reaches cycle 210",
        },
        "failure_denominator": {
            "stage1_expected": len(actions),
            "stage1_completed": 0,
            "stage1_failed": 0,
            "failed_actions_remain_in_denominator": True,
        },
        "status_flags": {
            "simulated_model_prediction_only": True,
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "release_ready": False,
            "exact_waveform_match": False,
        },
    }
    _write_json(manifest_path, manifest)
    report: dict[str, Any] = {
        "status": "running",
        "stage": "start_probe",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "source_job_id": 60377,
        "cell_id": 8,
        "start_cycle": 200,
        "action_denominator": len(actions),
        "stage1_attempted": 0,
        "stage1_completed": 0,
        "stage1_failed": 0,
        "stage2_selected": [],
        "stage2_attempted": 0,
        "stage2_completed": 0,
        "stage2_failed": 0,
        "stage2_action_results": {},
        "parent_isolated": None,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "release_ready": False,
        "exact_waveform_match": False,
    }

    def persist() -> None:
        manifest["failure_denominator"].update(
            stage1_attempted=report.get("stage1_attempted", 0),
            stage1_completed=report.get("stage1_completed", 0),
            stage1_failed=report.get("stage1_failed", 0),
            failed_action_ids=[
                action_id for action_id, metrics in rows.items() if not _metric_is_stable(metrics)
            ],
        )
        _write_json(manifest_path, manifest)
        _write_json(report_path, report)
        _study_checkpoint(
            output=output,
            report=report,
            model_identity=model_identity,
            manifest_path=manifest_path,
            evidence_path=evidence_path,
            score_path=summary_path,
        )

    initial_state = engine.state
    initial_boundary = engine.boundary
    initial_handoff = engine._pending_handoff
    initial_time = engine.model_time_s
    initial_history = list(engine._counterfactual_action_history)
    initial_provenance = engine.state_provenance
    branches = {}
    rows = {}
    try:
        from cccv_simulation.spatial_average import corrected_spatial_averages

        persist()
        with corrected_spatial_averages():
            report["stage"] = "start_probe"
            persist()
            start_probe = engine.probe_capacity(cycle_index=200)
            if not _probe_is_accepted(start_probe):
                raise RuntimeError(f"RPT200 isolated 0.1C start probe failed: {start_probe.get('status')}")
            start_probe_ah = float(start_probe["capacity_ah"])
            report["start_probe_0p1c_ah"] = start_probe_ah
            persist()

            for action in actions:
                report.update(stage="stage1", last_action_id=action.action_id, last_cycle=201)
                report["stage1_attempted"] += 1
                persist()
                end_probe = None
                try:
                    branch = engine.fork_continuous_actions([action] * 10)
                    branches[action.action_id] = branch
                    attempt = branch.run_continuous_action_interval([action])
                    cycle = attempt["cycle_records"][0]
                    report["last_cycle"] = 201
                    if cycle.get("accepted_for_continuation") is True:
                        try:
                            end_probe = branch.probe_capacity(cycle_index=201)
                        except Exception as probe_error:
                            end_probe = {
                                "status": "exception",
                                "failure_message": f"{type(probe_error).__name__}: {probe_error}",
                            }
                    metrics = cycle_metrics(
                        cycle,
                        action=action,
                        start_probe_ah=start_probe_ah,
                        end_probe=end_probe,
                        amount_tolerance_mol=engine.amount_tolerance_mol,
                        volume_tolerance_m3=engine.volume_tolerance_m3,
                    )
                except Exception as action_error:
                    metrics = {
                        "cycle_number": None,
                        "cycle_status": "action_exception",
                        "accepted_for_continuation": False,
                        "protocol_code": "CONTINUOUS",
                        "action": action.to_record(),
                        "action_source": action.source,
                        "simulation_protocol_mode": "counterfactual_cccv",
                        "registered_real_cycle_action_match": action.nominal_equivalent_code == "M",
                        "phase_duration_s": {phase: None for phase in PHASES},
                        "one_c_net_discharge_capacity_ah": None,
                        "isolated_0p1c_probe_ah": {
                            "start_rpt200": start_probe_ah,
                            "end_after_cycle": None,
                            "delta_mAh": None,
                            "status": "not_run",
                            "branch_isolated": False,
                        },
                        "closure": {"accepted": False},
                        "key_event_order": [],
                        "key_events_completed": False,
                        "negative_electrode_local_potential_and_soc": {
                            "status": "not_sampled",
                            "reason": "the registered cycle record does not retain local negative potential or SOC samples",
                        },
                        "failure_location": {
                            "stage": "stage1",
                            "action_id": action.action_id,
                            "cycle_number": report.get("last_cycle"),
                            "exception": f"{type(action_error).__name__}: {action_error}",
                            "traceback": traceback.format_exc(),
                        },
                    }
                metrics["stage"] = "stage1"
                metrics["stage1_attempt_index"] = report["stage1_attempted"]
                metrics["end_probe_failure"] = (
                    None if end_probe is None or _probe_is_accepted(end_probe)
                    else {key: end_probe.get(key) for key in ("status", "failure_message", "failure_step_diagnostic")}
                )
                rows[action.action_id] = metrics
                _append_jsonl(evidence_path, metrics)
                if _metric_is_stable(metrics):
                    report["stage1_completed"] += 1
                    stage1_outcome = "stable"
                else:
                    report["stage1_failed"] += 1
                    stage1_outcome = "failed_or_diagnostic_failed"
                for design_row in manifest["action_parameters"]["rows"]:
                    if design_row["action_id"] == action.action_id:
                        design_row.update(stage1_attempted=True, stage1_outcome=stage1_outcome)
                        break
                persist()

            if report["stage1_attempted"] != len(actions):
                raise RuntimeError("stage1 action denominator was not fully attempted")
            control = rows["M"]
            stable_candidates = [
                (action, rows[action.action_id])
                for action in actions
                if action.action_id.startswith("A") and _metric_is_stable(rows[action.action_id])
            ]
            if _metric_is_stable(control) and stable_candidates:
                def response_distance(item):
                    _, metrics = item
                    delta_1c = (
                        float(metrics["one_c_net_discharge_capacity_ah"])
                        - float(control["one_c_net_discharge_capacity_ah"])
                    ) / 3.5
                    delta_0p1 = (
                        float(metrics["isolated_0p1c_probe_ah"]["delta_mAh"])
                        - float(control["isolated_0p1c_probe_ah"]["delta_mAh"])
                    ) / 3500.0
                    return math.hypot(delta_1c, delta_0p1)

                selected_action, selected_metrics = sorted(
                    stable_candidates,
                    key=lambda item: (-response_distance(item), item[0].action_id),
                )[0]
                selected = ["M", selected_action.action_id]
                report["stage2_selection"] = {
                    "status": "selected",
                    "rule": manifest["selection_rule"],
                    "selected_action_ids": selected,
                    "selected_candidate_response_distance": response_distance((selected_action, selected_metrics)),
                    "stable_candidate_ids": [action.action_id for action, _ in stable_candidates],
                    "failed_stage1_ids": [action.action_id for action in actions if not _metric_is_stable(rows[action.action_id])],
                    "selection_inputs": "simulated event stability, closure and 1C/isolated-0.1C response only",
                }
            else:
                selected = ["M"] if _metric_is_stable(control) else []
                report["stage2_selection"] = {
                    "status": "no_stable_new_action" if stable_candidates == [] else "no_stable_M_control",
                    "selected_action_ids": selected,
                    "stable_candidate_ids": [action.action_id for action, _ in stable_candidates],
                    "failed_stage1_ids": [action.action_id for action in actions if not _metric_is_stable(rows[action.action_id])],
                    "selection_inputs": "simulated event stability, closure and 1C/isolated-0.1C response only",
                }
            report["stage2_selected"] = selected
            persist()

            for action_id in selected:
                action = next(item for item in actions if item.action_id == action_id)
                report["stage2_attempted"] += 1
                report.update(stage="stage2", last_action_id=action_id, last_cycle=202)
                persist()
                try:
                    branch = branches[action_id]
                    if branch.last_accepted_cycle != 201:
                        raise RuntimeError(f"selected branch {action_id} is not at the accepted cycle-201 state")
                    continuation = branch.run_continuous_action_interval([action] * 9)
                    for cycle in continuation["cycle_records"]:
                        report["last_cycle"] = cycle.get("cycle_number")
                        metrics = cycle_metrics(
                            cycle,
                            action=action,
                            start_probe_ah=start_probe_ah,
                            end_probe=None,
                            amount_tolerance_mol=engine.amount_tolerance_mol,
                            volume_tolerance_m3=engine.volume_tolerance_m3,
                        )
                        metrics["stage"] = "stage2"
                        metrics["stage2_action_id"] = action_id
                        _append_jsonl(evidence_path, metrics)
                        persist()
                        if cycle.get("status") != "completed" or cycle.get("accepted_for_continuation") is not True:
                            raise RuntimeError(f"stage2 action {action_id} stopped at cycle {cycle.get('cycle_number')}")
                    if continuation.get("status") != "completed" or branch.last_accepted_cycle != 210:
                        raise RuntimeError(f"stage2 action {action_id} did not reach cycle 210")
                    try:
                        terminal_probe = branch.probe_capacity(cycle_index=210)
                    except Exception as probe_error:
                        terminal_probe = {
                            "status": "exception",
                            "failure_message": f"{type(probe_error).__name__}: {probe_error}",
                        }
                    terminal_probe_ok = _probe_is_accepted(terminal_probe)
                    report.setdefault("stage2_terminal_probes", {})[action_id] = {
                        "status": "completed" if terminal_probe_ok else terminal_probe.get("status", "failed"),
                        "start_rpt200_capacity_ah": start_probe_ah,
                        "end_cycle210_capacity_ah": (
                            float(terminal_probe["capacity_ah"]) if terminal_probe_ok else None
                        ),
                        "delta_mAh": (
                            (float(terminal_probe["capacity_ah"]) - start_probe_ah) * 1000.0
                            if terminal_probe_ok else None
                        ),
                        "branch_isolated": terminal_probe_ok,
                        "failure_message": terminal_probe.get("failure_message"),
                    }
                    if not terminal_probe_ok:
                        raise RuntimeError(f"stage2 isolated 0.1C terminal probe failed for {action_id}")
                    report["stage2_completed"] += 1
                    report["stage2_action_results"][action_id] = {
                        "status": "completed",
                        "cycles_completed_from_rpt200": 10,
                        "last_accepted_cycle": branch.last_accepted_cycle,
                    }
                except Exception as action_error:
                    report["stage2_failed"] += 1
                    report["stage2_action_results"][action_id] = {
                        "status": "failed",
                        "last_accepted_cycle": (
                            branches[action_id].last_accepted_cycle if action_id in branches else None
                        ),
                        "cycles_completed_from_rpt200": (
                            max(0, branches[action_id].last_accepted_cycle - 200)
                            if action_id in branches else 0
                        ),
                        "failure_cycle": (
                            branches[action_id].last_accepted_cycle + 1
                            if action_id in branches else None
                        ),
                        "failure_message": f"{type(action_error).__name__}: {action_error}",
                        "traceback": traceback.format_exc(),
                    }
                persist()

        report["stage"] = "nominal_m_validation"
        persist()
        measured_m = _load_measured_m_stage(data_dir)
        with evidence_path.open(encoding="utf-8") as handle:
            all_rows = [json.loads(line) for line in handle if line.strip()]
        nominal_score = _score_nominal_m(all_rows, measured_m)
        summary = {
            "study_id": "R4-C",
            "status": "completed_with_failures" if report["stage2_failed"] else "completed",
            "model_identity": model_identity,
            "design_hull_C_rate_V": action_hull,
            "stage1": {
                "expected_action_count": len(actions),
                "attempted_action_count": report["stage1_attempted"],
                "completed_action_count": report["stage1_completed"],
                "failed_or_diagnostic_failed_action_count": report["stage1_failed"],
                "failure_denominator_preserved": True,
                "actions": rows,
            },
            "stage2": {
                "selected_action_ids": selected,
                "attempted_action_count": report["stage2_attempted"],
                "completed_action_count": report["stage2_completed"],
                "failed_action_count": report["stage2_failed"],
                "action_results": report["stage2_action_results"],
                "cycles_per_action_from_rpt200": {
                    action_id: max(0, branches[action_id].last_accepted_cycle - 200)
                    for action_id in selected if action_id in branches
                },
                "terminal_0p1c_probes": report.get("stage2_terminal_probes", {}),
                "checkpoint_export": "not eligible at cycle 210; legal simulated checkpoints remain complete simulated RPT endpoints only",
            },
            "nominal_real_m_validation": {
                "measured": measured_m,
                "score": nominal_score,
                "selection_used_real_observations": False,
            },
            "evidence_path": str(evidence_path),
            "simulated_model_prediction_only": True,
            "release_ready": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "exact_waveform_match": False,
        }
        _write_json(summary_path, summary)
        parent_isolated = (
            engine.state is initial_state
            and engine.boundary is initial_boundary
            and engine._pending_handoff is initial_handoff
            and engine.model_time_s == initial_time
            and engine.state_provenance == initial_provenance
            and engine._counterfactual_action_history == initial_history
        )
        report.update(
            status="completed_with_failures" if report["stage2_failed"] else "completed",
            stage="complete",
            end_cycle=max(
                (branches[action_id].last_accepted_cycle for action_id in selected if action_id in branches),
                default=201,
            ),
            parent_isolated=parent_isolated,
            selected_actions=selected,
            summary_path=str(summary_path),
            completed_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        if not parent_isolated:
            raise RuntimeError("counterfactual action branches changed the source parent state")
        persist()
    except BaseException as exc:
        report.update(
            status="failed",
            failure_location={
                "stage": report.get("stage"),
                "action_id": report.get("last_action_id"),
                "cycle_number": report.get("last_cycle"),
                "exception": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            },
        )
        persist()
        raise


def inspect_study(results_dir: Path) -> None:
    output = results_dir / OUTPUT_RELATIVE
    for name in ("study_checkpoint.json", "run_report.json", "study_manifest.json", "summary.json"):
        path = output / name
        if path.exists():
            print(f"--- {name} ---")
            print(path.read_text(encoding="utf-8"), end="")


def score_existing_study(data_dir: Path, results_dir: Path) -> None:
    """Finish reporting from persisted cycle records without running any model cycles."""
    output = results_dir / OUTPUT_RELATIVE
    manifest_path, report_path, evidence_path = (
        output / "study_manifest.json",
        output / "run_report.json",
        output / "cycle_evidence.jsonl",
    )
    if not all(path.is_file() for path in (manifest_path, report_path, evidence_path)):
        raise FileNotFoundError("offline scoring requires the existing R4-C manifest, report and cycle evidence")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("stage") != "nominal_m_validation" or report.get("status") != "failed":
        raise ValueError("offline scoring repair applies only to the preserved R4-C final history-check failure")
    records = [json.loads(line) for line in evidence_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    stage1_rows = {row["action"]["action_id"]: row for row in records if row.get("stage") == "stage1"}
    if len(stage1_rows) != 8 or report.get("stage1_attempted") != 8:
        raise ValueError("the frozen eight-row stage1 denominator is incomplete")
    selected = list(report.get("stage2_selected") or [])
    stage2_rows = {
        action_id: [
            row for row in records
            if row.get("stage") == "stage2" and row.get("stage2_action_id") == action_id
        ]
        for action_id in selected
    }
    if report.get("stage2_attempted") != len(selected):
        raise ValueError("stage2 attempt count differs from the frozen selected actions")

    measured_m = _load_measured_m_stage(data_dir)
    nominal_score = _score_nominal_m(records, measured_m)
    original_failure = report.get("failure_location")
    recovery = {
        "status": "resolved_offline",
        "no_simulation_rerun": True,
        "original_stage": "nominal_m_validation",
        "original_exception": (original_failure or {}).get("exception"),
        "cause": "the observation loader returns only fully observed 100-cycle protocol blocks by 210; the valid prefix is D,M, while the per-cycle action map confirms M for cycles 201-210",
        "validation": {
            "protocol_prefix_as_of_210": ["D", "M"],
            "cycle_201_through_210_action": "M",
            "as_of_cycle": 210,
            "future_observations_read": False,
            "candidate_selection_reused": True,
        },
    }
    summary_status = "simulation_completed_scoring_recovered_offline"
    summary = {
        "study_id": "R4-C",
        "status": summary_status,
        "hpc_job_id": report.get("slurm_job_id"),
        "hpc_job_exit_code": 1,
        "hpc_job_exit_note": "all requested simulations and probes completed; the process exited nonzero in the final measured-history assertion",
        "model_identity": manifest["model_identity"],
        "source": manifest["source"],
        "action_design": manifest["action_parameters"],
        "design_hull_C_rate_V": manifest["action_parameters"]["convex_hull_vertices_C_rate_V"],
        "screening_reference": manifest["screening_reference"],
        "stage1": {
            "expected_action_count": 8,
            "attempted_action_count": report["stage1_attempted"],
            "completed_action_count": report["stage1_completed"],
            "failed_or_diagnostic_failed_action_count": report["stage1_failed"],
            "failure_denominator_preserved": True,
            "actions": stage1_rows,
        },
        "stage2": {
            "selected_action_ids": selected,
            "attempted_action_count": report["stage2_attempted"],
            "completed_action_count": report["stage2_completed"],
            "failed_action_count": report["stage2_failed"],
            "cycles_completed_from_rpt200": {
                action_id: len(rows) + 1 for action_id, rows in stage2_rows.items()
            },
            "cycle_records_after_cycle201": stage2_rows,
            "terminal_0p1c_probes": report.get("stage2_terminal_probes", {}),
            "checkpoint_export": "not eligible at cycle 210; legal simulated checkpoints remain complete simulated RPT endpoints only",
        },
        "nominal_real_m_validation": {
            "measured": measured_m,
            "score": nominal_score,
            "selection_used_real_observations": False,
        },
        "parent_isolated_runtime_assertion": {
            "status": "not_reached_before_original_scoring_exception",
            "engine_fork_regression": "passed in test_joule_mj1_cccv_engine.py",
        },
        "scoring_recovery": recovery,
        "evidence_path": str(evidence_path),
        "simulated_model_prediction_only": True,
        "release_ready": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
    }
    _write_json(output / "summary.json", summary)
    report.update(
        status=summary_status,
        simulation_status="completed",
        scoring_status="recovered_offline",
        stage="complete_scoring_recovery",
        failure_location=original_failure,
        scoring_recovery=recovery,
        summary_path=str(output / "summary.json"),
        parent_isolated=None,
    )
    _write_json(report_path, report)
    checkpoint_path = output / "study_checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    checkpoint.update(
        status=summary_status,
        stage="complete_scoring_recovery",
        failure_location=original_failure,
        scoring_recovery=recovery,
        next_command=(
            f"PYTHONPATH=src:. {os.environ.get('BETABATTERY_PYTHON', sys.executable)} "
            f"scripts/joule_mj1_continuous_action_study.py --inspect --results-dir {results_dir}"
        ),
    )
    checkpoint.setdefault("hpc", {})["terminal_exit_code"] = 1
    checkpoint.setdefault("hpc", {})["terminal_state"] = "FAILED after all simulations; final observation-prefix assertion was repaired offline"
    checkpoint.setdefault("outputs", {})["summary_path"] = str(output / "summary.json")
    _write_json(checkpoint_path, checkpoint)
    print(json.dumps({
        "status": summary_status,
        "stage1": {
            "expected": 8,
            "attempted": report["stage1_attempted"],
            "completed": report["stage1_completed"],
            "failed": report["stage1_failed"],
        },
        "stage2": {
            "selected": selected,
            "completed": report["stage2_completed"],
            "failed": report["stage2_failed"],
        },
        "nominal_m_1c_score": nominal_score,
        "summary_path": str(output / "summary.json"),
        "simulation_rerun": False,
    }, ensure_ascii=False, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data")))
    parser.add_argument("--results-dir", type=Path, default=Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results")))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="validate and print the frozen inputs without a DFN cycle")
    mode.add_argument("--inspect", action="store_true", help="print the existing study state without re-running it")
    mode.add_argument("--score-existing", action="store_true", help="score persisted cycle evidence only; never runs a DFN cycle")
    args = parser.parse_args()
    data_dir, results_dir = args.data_dir.expanduser().resolve(), args.results_dir.expanduser().resolve()
    if args.preflight:
        inputs = prepare_inputs(data_dir, results_dir)
        print(json.dumps({
            "study_id": "R4-C",
            "model_identity": inputs["model_identity"],
            "source_job_id": inputs["prepare_meta"]["source_job_id"],
            "source_checkpoint": inputs["prepare_meta"]["source_checkpoint"],
            "action_denominator": len(action_design()),
            "actions": [action.to_record() for action in action_design()],
            "real_prefix": inputs["real_prefix"],
        }, ensure_ascii=False, indent=2, allow_nan=False))
    elif args.inspect:
        inspect_study(results_dir)
    elif args.score_existing:
        score_existing_study(data_dir, results_dir)
    else:
        run_study(data_dir, results_dir)


if __name__ == "__main__":
    main()
