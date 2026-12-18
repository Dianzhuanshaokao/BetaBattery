#!/usr/bin/env python3
"""Rebuild a clean cell-8 RPT100 anchor with standalone and actual CCCV checks."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import traceback
from typing import Any, Mapping, Sequence

import numpy as np

from identification_11d import issue38_track_b_seed as track_b
from identification_11d.startpoint_simulation import qv_pair_metrics, run_dfn
from data_processing.mj1_raw_qv import concatenate_cc_cv_discharge_steps
from cccv_simulation import issue38_track_a as track_a


ROOT = Path(__file__).resolve().parents[1]
CAPACITY_WEIGHT_MAH = 5.0
COMMON_QV_RMSE_WEIGHT_MV = 10.0
LOCAL_JACOBIAN_STEP_SCALED = 0.01
LOCAL_JACOBIAN_Q_POINTS = 30
THREE_START_OPTIMIZER = dict(track_b.ROUND1_OPTIMIZER)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix=f".{path.name}.", suffix=".tmp",
            dir=path.parent, delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False, default=_json_default)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_npz_atomic(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix=f".{path.name}.", suffix=".npz", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def _require_cpucompute() -> None:
    if os.getenv("SLURM_JOB_ID") is None or os.getenv("SLURM_JOB_PARTITION") != "CPUcompute":
        raise RuntimeError("cell-8 DFN runs require an authorized CPUcompute Slurm allocation")
    if os.getenv("SLURM_CPUS_PER_TASK") != "1":
        raise RuntimeError("cell-8 anchor requires exactly one Slurm CPU")
    if any(os.getenv(name) != "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")):
        raise RuntimeError("cell-8 anchor requires OMP/OPENBLAS/MKL thread counts fixed to one")
    if os.getenv("GPU", "0") != "0" or os.getenv("CUDA_VISIBLE_DEVICES", "") != "":
        raise RuntimeError("cell-8 anchor requires CPU-only execution with no visible CUDA devices")


def _actual_qv_metrics(
    step_results: Sequence[Mapping[str, Any]], observed_qv: np.ndarray,
    protocol: Mapping[str, Any],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    q_model, v_model, _ = concatenate_cc_cv_discharge_steps(step_results)
    q_model = np.asarray(q_model, dtype=np.float64).reshape(-1)
    v_model = np.asarray(v_model, dtype=np.float64).reshape(-1)
    if q_model.size < 2 or v_model.shape != q_model.shape:
        raise ValueError("actual CCCV replay did not retain a complete CC-CV discharge curve")
    q_model = q_model - q_model[0]
    nominal_capacity_ah = float(protocol["nominal_capacity_ah"])
    lower_voltage_v = float(protocol["lower_voltage_v"])
    voltage_span_v = float(protocol["upper_voltage_v"]) - lower_voltage_v
    q_observed = np.asarray(observed_qv[:, 0], dtype=np.float64) * nominal_capacity_ah
    v_observed = lower_voltage_v + np.asarray(observed_qv[:, 1], dtype=np.float64) * voltage_span_v
    if q_observed.shape != (100,) or np.any(np.diff(q_observed) <= 0):
        raise ValueError("cell-8 RPT100 observation has an invalid absolute-capacity axis")
    common = (q_observed >= q_model[0]) & (q_observed <= q_model[-1])
    if not np.any(common):
        raise ValueError("actual CCCV replay has no common measured capacity points")
    q_common = q_observed[common]
    residual = np.interp(q_common, q_model, v_model) - v_observed[common]
    q_obs = float(q_observed[-1])
    q_sim = float(q_model[-1])
    end_common_q = float(q_common[-1])
    return (
        {
            "simulated_capacity_ah": q_sim,
            "measured_capacity_ah": q_obs,
            "capacity_error_mAh": float((q_sim - q_obs) * 1000.0),
            "common_qv_rmse_v": float(np.sqrt(np.mean(residual**2))),
            "qv_start_residual_v": float(np.interp(0.0, q_model, v_model) - v_observed[0]),
            "qv_last_common_point_residual_v": float(residual[-1]),
            "last_common_capacity_ah": end_common_q,
            "common_capacity_point_count": int(np.count_nonzero(common)),
            "common_capacity_point_fraction": float(np.mean(common)),
            "full_measured_capacity_covered": bool(q_sim >= q_obs),
        },
        q_model,
        v_model,
    )


def _actual_residual_vector(
    *, q_model: np.ndarray, v_model: np.ndarray, observed_qv: np.ndarray,
    q_grid: np.ndarray, protocol: Mapping[str, Any],
) -> np.ndarray | None:
    nominal_capacity_ah = float(protocol["nominal_capacity_ah"])
    lower_voltage_v = float(protocol["lower_voltage_v"])
    voltage_span_v = float(protocol["upper_voltage_v"]) - lower_voltage_v
    q_observed = np.asarray(observed_qv[:, 0], dtype=np.float64) * nominal_capacity_ah
    v_observed = lower_voltage_v + np.asarray(observed_qv[:, 1], dtype=np.float64) * voltage_span_v
    if np.any(q_grid < q_model[0]) or np.any(q_grid > q_model[-1]):
        return None
    q_sim = float(q_model[-1])
    q_obs = float(q_observed[-1])
    voltage_residual = np.interp(q_grid, q_model, v_model) - np.interp(q_grid, q_observed, v_observed)
    return np.concatenate((
        [(q_sim - q_obs) * 1000.0 / CAPACITY_WEIGHT_MAH],
        voltage_residual / (COMMON_QV_RMSE_WEIGHT_MV / 1000.0),
    ))


def _step_switch_lithium_residual(step_solutions: Sequence[Any]) -> float:
    if len(step_solutions) != 2:
        raise ValueError("the registered RPT100 anchor must have exactly CC and CV discharge steps")

    def total(solution: Any, endpoint: int) -> float:
        values = np.asarray(solution["Total lithium [mol]"].entries, dtype=np.float64).reshape(-1)
        if not values.size or not np.isfinite(values).all():
            raise ValueError("step transition is missing finite Total lithium [mol]")
        return float(values[0] if endpoint == 0 else values[-1])

    return total(step_solutions[1], 0) - total(step_solutions[0], -1)


def _rpt100_anchor_batch() -> dict[str, Any]:
    from cccv_simulation.rpt_protocol import rpt_mode_list

    mode = next(item for item in rpt_mode_list() if float(item["charge_c_rate"]) == 0.1)
    steps = []
    for index, source in enumerate(mode["full_discharge_steps"]):
        step = dict(source)
        step["phase"] = f"rpt100_0p1c_full_discharge_{step['control'].lower()}_{index:02d}"
        step["termination_kind"] = "event"
        steps.append(step)
    return {
        "rpt_cycle": 100,
        "cell_id": 8,
        "history_code": "DMMMM",
        "batch_index": 0,
        "mode_c_rate": 0.1,
        "kind": "full_discharge",
        "soc_index": None,
        "reference_id": "cell_8_rpt100_qv_observation_capacity_anchor_only",
        "measurement_only": True,
        "steps": steps,
    }


def _validate_round0_zero_sealed_provenance(
    provenance: Mapping[str, Any], observation_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify the archived pure-synthetic run and its complete RPT100 input inventory."""
    sampling = provenance.get("sampling")
    if not isinstance(sampling, Mapping):
        raise ValueError("Round 0 provenance is missing its prior-sampling record")
    if (
        sampling.get("uses_real_cells") is not False
        or sampling.get("candidate_count") != 64
        or sampling.get("retries") != 0
        or sampling.get("refills") != 0
        or provenance.get("sealed_cells_accessed") != []
        or provenance.get("test48_read") is not False
    ):
        raise ValueError("Round 0 provenance does not prove a fixed pure-synthetic 64-draw run")
    if (
        observation_manifest.get("all_64_attempts_terminal_before_open") is not True
        or observation_manifest.get("allowed_cell_ids") != [55, 71, 54]
        or observation_manifest.get("sealed_cells_accessed") != []
        or observation_manifest.get("test48_read") is not False
    ):
        raise ValueError("Round 0 observation manifest does not prove the registered post-simulation Dev51 scope")
    observations = observation_manifest.get("observations")
    if not isinstance(observations, Mapping) or set(observations) != {"55", "71", "54"}:
        raise ValueError("Round 0 observation inventory must contain only cells 55, 71 and 54")
    inventory = []
    for cell_id in (55, 71, 54):
        item = observations[str(cell_id)]
        if (
            not isinstance(item, Mapping)
            or item.get("cell_id") != cell_id
            or item.get("rpt_cycle") != 100
            or item.get("artifact") != f"observations/cell_{cell_id}_rpt100_qv.npy"
            or not str(item.get("source_realpath", "")).endswith(
                f"/observations/cell_{cell_id}/rpt_100/observation_qv.npy"
            )
        ):
            raise ValueError(f"Round 0 observation inventory has an unexpected source for cell {cell_id}")
        inventory.append({
            "cell_id": cell_id,
            "rpt_cycle": 100,
            "source_realpath": str(item["source_realpath"]),
            "artifact": str(item["artifact"]),
        })
    return {
        "round0_sampling_uses_real_cells": False,
        "round0_prior_draw_count": 64,
        "round0_observation_opened_after_all_64_attempts_terminal": True,
        "round0_observations": inventory,
        "round0_sealed_cells_accessed": [],
        "round0_test48_read": False,
        "round0_sac_read": False,
        "round0_cell_8_read": False,
        "proof_basis": [
            "hash-verified Round 0 provenance records uses_real_cells=false, zero retries/refills, and no sealed cells",
            "hash-verified Round 0 observation manifest permits only cell 55/71/54 RPT100 after all 64 draws are terminal",
            "the complete Round 0 input inventory contains no cell-8 or sac source path",
        ],
    }


def _run_actual_cccv_candidate(
    *, coordinates: np.ndarray, prior_config: Mapping[str, Any], mechanism_config: Mapping[str, Any],
    p0_log10: Sequence[float], solver_config: Mapping[str, Any], domain_config: Mapping[str, Any],
    observed_qv: np.ndarray, observation_protocol: Mapping[str, Any], temperature_k: float,
) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray] | None]:
    started = time.perf_counter()
    record: dict[str, Any] = {
        "candidate_role": track_b.R1_CANDIDATE_ROLE,
        "sampling_coordinates_11d": np.asarray(coordinates, dtype=np.float64).tolist(),
        "status": "pending",
    }
    try:
        valid, domain = track_a._domain_validity(coordinates, prior_config)
        raw_ocv = float(np.asarray(domain["ocv_v"]).reshape(-1)[0])
        record["joint_prior_domain"] = {
            "valid": bool(valid),
            "ocv_v": raw_ocv if np.isfinite(raw_ocv) else None,
        }
        if not valid:
            record.update(
                status="domain_rejected",
                rejection_reason="joint_11d_prior_geometry_or_ocv; coordinates were not clipped",
                objective_J=None,
            )
            return record, None

        candidate, physical, _mechanism, reservoir = track_a._candidate_parameter_bundle(
            coordinates=coordinates,
            prior_config=prior_config,
            mech_config=mechanism_config,
            p0_log10=p0_log10,
        )
        runner = track_a._make_rpt_runner(
            candidate=candidate,
            log10_7d_parameters=p0_log10,
            solver_config=solver_config,
            domain_config=domain_config,
            handoff=track_a._placeholder_handoff(reservoir.__dict__),
        )
        boundary, handoff, mechanical_lam, initial_ledger = track_a._initial_boundary_and_handoff(
            runner, reservoir.__dict__
        )
        coupled = runner.run_coupled_rpt100_anchor(
            batch=_rpt100_anchor_batch(),
            starting_solution=None,
            starting_state_provenance=track_a._rpt100_parameter_provenance(candidate),
            boundary=boundary,
            mechanical_lam_increment_mol=mechanical_lam,
            ec_partial_molar_volume_m3_mol=float(domain_config["ec_partial_molar_volume_m3_mol"]),
        )
        if coupled.get("status") != "completed":
            forward = coupled.get("forward") if isinstance(coupled.get("forward"), Mapping) else {}
            record.update(
                status=str(coupled.get("status", "forward_failed")),
                failure_message=coupled.get("failure_message") or forward.get("failure_message"),
                failure_traceback=coupled.get("failure_traceback") or forward.get("failure_traceback"),
                objective_J=None,
                physical_parameters_11d=[float(value) for value in physical],
            )
            return record, None

        from cccv_simulation.rpt_protocol import _negative_jtot_atol_audit_matches_batch

        anchor_batch = _rpt100_anchor_batch()
        if not _negative_jtot_atol_audit_matches_batch(
            coupled["forward"].get("negative_jtot_atol_audit"),
            anchor_batch,
            float(solver_config["negative_jtot_atol_a_m2"]),
        ):
            raise ValueError("actual RPT100 replay did not pass the registered negative-jtot tolerance audit")
        conservation = track_a._batch_initial_conservation(coupled, handoff)
        flux_closure = track_a.flux_consistent_lithium_closure(
            coupled,
            incoming_handoff=handoff,
            incoming_boundary=boundary,
            mechanical_lam_before_mol=mechanical_lam,
            parameter_values=runner.parameter_values,
            accessible_fraction=boundary.accessible_fraction,
        )
        forward = coupled["forward"]
        solution = forward["continuation_solution"].cycles[-1]
        step_solutions = list(solution.steps)
        switch_residual = _step_switch_lithium_residual(step_solutions)
        metrics, q_model, v_model = _actual_qv_metrics(
            forward["step_results"], observed_qv, observation_protocol
        )
        initial_total = float(conservation["whole_cell_lithium_residual_mol"])
        independent_total = float(flux_closure["independent_whole_cell_total_lithium_residual_mol"])
        raw_pore = float(conservation["raw_pore_volume_residual_m3"])
        initial_mapping_residuals = [
            abs(float(value))
            for value in flux_closure["initial_state_handoff_mapping_residuals_mol"].values()
        ]
        all_li_residuals = [
            abs(float(value)) for value in flux_closure["all_strict_lithium_residuals_mol"]
        ]
        conservation_passed = bool(
            abs(initial_total) < 1e-12
            and abs(switch_residual) < 1e-12
            and abs(independent_total) < 1e-12
            and max(initial_mapping_residuals, default=0.0) < 1e-12
            and raw_pore == 0.0
        )
        boundary_update = coupled["boundary_update"]
        boundary_diagnostics = getattr(boundary_update, "diagnostics", {})
        physical_pore_residual = boundary_diagnostics.get(
            "physical_pore_volume_conservation_residual_m3"
        )
        objective = (metrics["capacity_error_mAh"] / CAPACITY_WEIGHT_MAH) ** 2 + (
            metrics["common_qv_rmse_v"] * 1000.0 / COMMON_QV_RMSE_WEIGHT_MV
        ) ** 2
        record.update(
            status="completed" if conservation_passed else "completed_conservation_failed",
            physical_parameters_11d=[float(value) for value in physical],
            metrics=metrics,
            objective_J=float(objective) if conservation_passed else None,
            objective_weights={
                "capacity_error_mAh": CAPACITY_WEIGHT_MAH,
                "common_qv_rmse_mV": COMMON_QV_RMSE_WEIGHT_MV,
            },
            initial_total_lithium_residual_mol=initial_total,
            cc_to_cv_switch_total_lithium_residual_mol=float(switch_residual),
            independent_whole_cell_total_lithium_residual_mol=independent_total,
            initial_state_handoff_mapping_residuals_mol=dict(
                flux_closure["initial_state_handoff_mapping_residuals_mol"]
            ),
            max_abs_all_strict_lithium_residual_mol=max(all_li_residuals, default=0.0),
            per_pool_flux_closure_below_1e_12_mol=bool(max(all_li_residuals, default=0.0) < 1e-12),
            per_pool_flux_closure_is_diagnostic=True,
            raw_pore_volume_residual_m3=raw_pore,
            physical_boundary_pore_volume_conservation_residual_m3=(
                None if physical_pore_residual is None else float(physical_pore_residual)
            ),
            hard_conservation_basis=(
                "initial aggregate, CC-to-CV switch aggregate, and independent whole-cell total lithium residuals each <1e-12 mol; "
                "raw initial pore-volume residual exactly 0.0 m3; per-pool reaction-flux residuals are retained as diagnostics"
            ),
            initial_liquid_inventory_ledger=initial_ledger,
            seven_d_p0_log10=[float(value) for value in p0_log10],
            conservation_passed=conservation_passed,
            configuration_identity={
                "simulation_config": "configs/joule_mj1_cccv_simulation.json",
                "solver_kind": "IDAKLUSolver",
                "solver_rtol": float(solver_config["rtol"]),
                "solver_atol": float(solver_config["atol"]),
                "registered_algebraic_root_tol": float(solver_config["registered_algebraic_root_tol"]),
                "registered_algebraic_root_step_tol": float(solver_config["registered_algebraic_root_step_tol"]),
                "var_pts": dict(solver_config["var_pts"]),
                "max_step_duration": solver_config["max_step_duration"],
                "negative_jtot_atol_a_m2": float(solver_config["negative_jtot_atol_a_m2"]),
                "positive_current_candidate": True,
                "material_volume_porosity_candidate": True,
                "thermal_config_supplied": False,
            },
            full_measured_qv_coverage=metrics["full_measured_capacity_covered"],
            material_volume_porosity_candidate=True,
            mechanical_model_identity="PyBaMM26.4.3_OKane2022_graphite_volume_change_Ai2020_transfer_hypothesis",
            thermal_mode="isothermal",
            temperature_k=float(temperature_k),
        )
        return record, (q_model, v_model)
    except Exception as error:
        record.update(
            status="evaluation_failed",
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(),
            objective_J=None,
        )
        return record, None
    finally:
        record["elapsed_s"] = time.perf_counter() - started
        gc.collect()


class _ActualCCCVRecorder:
    def __init__(
        self, *, output_dir: Path, prior_config: Mapping[str, Any], mechanism_config: Mapping[str, Any],
        p0_log10: Sequence[float], solver_config: Mapping[str, Any], domain_config: Mapping[str, Any],
        observed_qv: np.ndarray, temperature_k: float,
        ledger_name: str = "actual_cccv_evaluation_ledger.json",
    ):
        self.output_dir = output_dir
        self.prior_config = prior_config
        self.mechanism_config = mechanism_config
        self.p0_log10 = tuple(float(value) for value in p0_log10)
        self.solver_config = solver_config
        self.domain_config = domain_config
        self.observed_qv = observed_qv
        self.observation_protocol = dict(prior_config["protocol"])
        self.temperature_k = float(temperature_k)
        self.ledger_path = self.output_dir / "data" / ledger_name
        self.records: list[dict[str, Any]] = []
        self.curves: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def evaluate(self, theta: np.ndarray, *, stage: str) -> tuple[float, tuple[np.ndarray, np.ndarray] | None, int]:
        evaluation_id = len(self.records)
        record, curve = _run_actual_cccv_candidate(
            coordinates=np.asarray(theta, dtype=np.float64),
            prior_config=self.prior_config,
            mechanism_config=self.mechanism_config,
            p0_log10=self.p0_log10,
            solver_config=self.solver_config,
            domain_config=self.domain_config,
            observed_qv=self.observed_qv,
            observation_protocol=self.observation_protocol,
            temperature_k=self.temperature_k,
        )
        record["evaluation_id"] = evaluation_id
        record["stage"] = stage
        self.records.append(record)
        if curve is not None:
            self.curves[evaluation_id] = curve
        self.persist(state="running")
        objective = record.get("objective_J")
        return (float(objective) if objective is not None else float("inf")), curve, evaluation_id

    def persist(self, *, state: str) -> None:
        _write_json_atomic(self.ledger_path, {
            "schema_version": 1,
            "cell_id": 8,
            "rpt_cycle": 100,
            "candidate_role": track_b.R1_CANDIDATE_ROLE,
            "status": state,
            "evaluation_count": len(self.records),
            "objective_weights": {
                "capacity_error_mAh": CAPACITY_WEIGHT_MAH,
                "common_qv_rmse_mV": COMMON_QV_RMSE_WEIGHT_MV,
            },
            "evaluations": self.records,
        })


def _actual_pattern_search(
    *, start_theta: np.ndarray, start_index: int, bounds: np.ndarray, recorder: _ActualCCCVRecorder,
) -> dict[str, Any]:
    scaled = track_b._round1_scaled_coordinates(start_theta, bounds)
    initial_j, _initial_curve, initial_eval = recorder.evaluate(
        start_theta, stage=f"actual_start_{start_index}_initial"
    )
    best_theta = np.asarray(start_theta, dtype=np.float64).copy()
    best_j = initial_j
    best_eval = initial_eval
    iterations = []
    for cycle in range(THREE_START_OPTIMIZER["cycles"]):
        step = float(THREE_START_OPTIMIZER["initial_step_scaled"]) / (2 ** cycle)
        cycle_start_j = best_j
        accepted = 0
        for dimension in range(11):
            proposals = []
            for direction in THREE_START_OPTIMIZER["directions_per_coordinate"]:
                scaled_proposal = scaled.copy()
                scaled_proposal[dimension] += float(direction) * step
                theta = track_b._round1_theta_from_scaled(scaled_proposal, bounds)
                objective, _curve, evaluation_id = recorder.evaluate(
                    theta,
                    stage=f"actual_start_{start_index}_cycle_{cycle}_dimension_{dimension}_direction_{direction}",
                )
                proposals.append((objective, theta, evaluation_id))
            objective, candidate, evaluation_id = min(
                proposals, key=lambda item: (item[0], tuple(item[1].tolist()))
            )
            if np.isfinite(objective) and objective < best_j:
                best_theta = np.asarray(candidate, dtype=np.float64).copy()
                scaled = track_b._round1_scaled_coordinates(best_theta, bounds)
                best_j = objective
                best_eval = evaluation_id
                accepted += 1
        iterations.append({
            "cycle": cycle,
            "step_scaled": step,
            "objective_before": None if not np.isfinite(cycle_start_j) else float(cycle_start_j),
            "objective_after": None if not np.isfinite(best_j) else float(best_j),
            "accepted_coordinate_moves": accepted,
        })
        recorder.persist(state="running")
    final_record = recorder.records[best_eval]
    return {
        "start_index": int(start_index),
        "start_theta_11d": np.asarray(start_theta, dtype=np.float64).tolist(),
        "start_objective_J": None if not np.isfinite(initial_j) else float(initial_j),
        "start_evaluation_id": initial_eval,
        "final_theta_11d": best_theta.tolist(),
        "final_objective_J": None if not np.isfinite(best_j) else float(best_j),
        "final_evaluation_id": best_eval,
        "final_status": final_record.get("status"),
        "final_metrics": final_record.get("metrics"),
        "iterations": iterations,
    }


def _hard_conservation_passed(record: Mapping[str, Any]) -> bool:
    if not isinstance(record.get("metrics"), Mapping):
        return False
    mapping = record.get("initial_state_handoff_mapping_residuals_mol")
    if not isinstance(mapping, Mapping):
        return False
    try:
        initial_residual = abs(float(record["initial_total_lithium_residual_mol"]))
        switch_residual = abs(float(record["cc_to_cv_switch_total_lithium_residual_mol"]))
        independent_residual = abs(float(record["independent_whole_cell_total_lithium_residual_mol"]))
        mapping_residual = max((abs(float(value)) for value in mapping.values()), default=0.0)
        pore_residual = float(record["raw_pore_volume_residual_m3"])
    except (KeyError, TypeError, ValueError):
        return False
    return bool(
        initial_residual < 1e-12
        and switch_residual < 1e-12
        and independent_residual < 1e-12
        and mapping_residual < 1e-12
        and pore_residual == 0.0
    )


def _objective_from_record(record: Mapping[str, Any]) -> float:
    metrics = record.get("metrics")
    if not isinstance(metrics, Mapping):
        return float("inf")
    try:
        capacity_error = float(metrics["capacity_error_mAh"])
        qv_rmse_mV = float(metrics["common_qv_rmse_v"]) * 1000.0
    except (KeyError, TypeError, ValueError):
        return float("inf")
    if not np.isfinite([capacity_error, qv_rmse_mV]).all():
        return float("inf")
    return (capacity_error / CAPACITY_WEIGHT_MAH) ** 2 + (
        qv_rmse_mV / COMMON_QV_RMSE_WEIGHT_MV
    ) ** 2


def _select_saved_actual_candidates(
    *, evaluations: Sequence[Mapping[str, Any]],
    original_solutions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Select among already-run actual evaluations using the requested hard gates."""
    by_start: dict[int, list[Mapping[str, Any]]] = {index: [] for index in range(3)}
    for record in evaluations:
        stage = str(record.get("stage", ""))
        for start_index in by_start:
            if stage.startswith(f"actual_start_{start_index}_"):
                by_start[start_index].append(record)
                break
    best_by_start = []
    for start_index in range(3):
        initial_rows = [
            record for record in by_start[start_index]
            if record.get("stage") == f"actual_start_{start_index}_initial"
        ]
        if len(initial_rows) != 1:
            raise ValueError(f"saved actual ledger must contain one initial record for start {start_index}")
        rows = [
            record for record in by_start[start_index]
            if _hard_conservation_passed(record) and np.isfinite(_objective_from_record(record))
        ]
        best = min(rows, key=lambda item: (_objective_from_record(item), int(item["evaluation_id"]))) if rows else None
        best_by_start.append({
            "start_index": start_index,
            "start_theta_11d": list(initial_rows[0]["sampling_coordinates_11d"]),
            "evaluated_candidate_count": len(by_start[start_index]),
            "core_conservation_candidate_count": len(rows),
            "best_saved_evaluation": None if best is None else {
                "evaluation_id": int(best["evaluation_id"]),
                "objective_J": _objective_from_record(best),
                "sampling_coordinates_11d": list(best["sampling_coordinates_11d"]),
                "physical_parameters_11d": best.get("physical_parameters_11d"),
                "metrics": dict(best["metrics"]),
                "max_abs_all_strict_lithium_residual_mol": best.get(
                    "max_abs_all_strict_lithium_residual_mol"
                ),
            },
        })
    all_core = [
        record for record in evaluations
        if _hard_conservation_passed(record) and np.isfinite(_objective_from_record(record))
    ]
    eligible = [
        record for record in all_core
        if abs(float(record["metrics"]["capacity_error_mAh"])) < 5.0
    ]
    selection_pool = eligible or all_core
    selection_basis = (
        "lowest registered objective among saved actual evaluations passing M1 and the requested aggregate conservation gates"
        if eligible else
        "lowest registered objective among saved actual evaluations passing the requested aggregate conservation gates"
    )
    if selection_pool:
        selected = min(
            selection_pool,
            key=lambda item: (_objective_from_record(item), int(item["evaluation_id"])),
        )
    else:
        finite_diagnostic = [record for record in evaluations if np.isfinite(_objective_from_record(record))]
        selected = min(
            finite_diagnostic,
            key=lambda item: (_objective_from_record(item), int(item["evaluation_id"])),
        ) if finite_diagnostic else None
        selection_basis = "lowest objective among completed saved diagnostics; no candidate passed requested aggregate conservation gates"
    if len(original_solutions) != 3:
        raise ValueError("saved actual search summary must contain exactly three registered starts")
    return {
        "source_evaluation_count": len(evaluations),
        "recomputed_forward_solves": 0,
        "core_conservation_candidate_count": len(all_core),
        "m1_and_core_conservation_candidate_count": len(eligible),
        "best_evaluation_by_start": best_by_start,
        "selection_basis": selection_basis,
        "selected_candidate": None if selected is None else {
            "evaluation_id": int(selected["evaluation_id"]),
            "start_index": next(
                index for index, rows in by_start.items() if selected in rows
            ),
            "sampling_coordinates_11d": list(selected["sampling_coordinates_11d"]),
            "physical_parameters_11d": selected.get("physical_parameters_11d"),
            "objective_J": _objective_from_record(selected),
            "metrics": dict(selected["metrics"]),
            "requested_aggregate_conservation_passed": _hard_conservation_passed(selected),
            "max_abs_all_strict_lithium_residual_mol": selected.get(
                "max_abs_all_strict_lithium_residual_mol"
            ),
        },
        "interpretation": (
            "Retrospective best-observed selection over the fixed 333-entry actual-engine evaluation ledger. "
            "No candidate evaluations were repeated or refilled; the earlier recorder's additional per-pool "
            "flux-residual gate was excluded because it is not part of the task's specified aggregate M1 gates."
        ),
    }


def _actual_local_identifiability(
    *, theta: np.ndarray, bounds: np.ndarray, base_curve: tuple[np.ndarray, np.ndarray],
    observed_qv: np.ndarray, recorder: _ActualCCCVRecorder,
) -> dict[str, Any]:
    q_model, _v_model = base_curve
    q_observed = np.asarray(observed_qv[:, 0], dtype=np.float64) * float(
        recorder.observation_protocol["nominal_capacity_ah"]
    )
    q_end = min(float(q_model[-1]), float(q_observed[-1]))
    q_grid = np.linspace(0.0, q_end, LOCAL_JACOBIAN_Q_POINTS)
    base = _actual_residual_vector(
        q_model=q_model, v_model=base_curve[1], observed_qv=observed_qv,
        q_grid=q_grid, protocol=recorder.observation_protocol,
    )
    if base is None:
        return {
            "status": "base_common_coverage_unavailable",
            "finite_difference_step_scaled": LOCAL_JACOBIAN_STEP_SCALED,
            "interpretation_limit": "Local finite differences do not establish global identifiability or parameter truth.",
        }
    jacobian = np.full((len(base), 11), np.nan, dtype=np.float64)
    columns = []
    center = track_b._round1_scaled_coordinates(theta, bounds)
    for dimension in range(11):
        side_residuals: dict[int, np.ndarray] = {}
        side_status: dict[int, str] = {}
        for direction in (-1, 1):
            proposal = center.copy()
            proposal[dimension] += direction * LOCAL_JACOBIAN_STEP_SCALED
            coordinates = track_b._round1_theta_from_scaled(proposal, bounds)
            _objective, curve, evaluation_id = recorder.evaluate(
                coordinates,
                stage=f"actual_identifiability_dimension_{dimension}_direction_{direction}",
            )
            record = recorder.records[evaluation_id]
            if curve is None:
                side_status[direction] = str(record.get("status"))
                continue
            residual = _actual_residual_vector(
                q_model=curve[0], v_model=curve[1], observed_qv=observed_qv,
                q_grid=q_grid, protocol=recorder.observation_protocol,
            )
            if residual is None:
                side_status[direction] = "completed_but_fixed_common_grid_not_covered"
            else:
                side_residuals[direction] = residual
                side_status[direction] = "completed"
        if -1 in side_residuals and 1 in side_residuals:
            jacobian[:, dimension] = (side_residuals[1] - side_residuals[-1]) / (
                2.0 * LOCAL_JACOBIAN_STEP_SCALED
            )
            method = "central"
        elif 1 in side_residuals:
            jacobian[:, dimension] = (side_residuals[1] - base) / LOCAL_JACOBIAN_STEP_SCALED
            method = "forward_one_sided"
        elif -1 in side_residuals:
            jacobian[:, dimension] = (base - side_residuals[-1]) / LOCAL_JACOBIAN_STEP_SCALED
            method = "backward_one_sided"
        else:
            method = "unavailable"
        columns.append({
            "parameter_index": dimension,
            "finite_difference_step_scaled": LOCAL_JACOBIAN_STEP_SCALED,
            "method": method,
            "minus_status": side_status.get(-1),
            "plus_status": side_status.get(1),
            "sensitivity_norm": (
                None if not np.isfinite(jacobian[:, dimension]).all()
                else float(np.linalg.norm(jacobian[:, dimension]))
            ),
        })
    finite_columns = np.isfinite(jacobian).all(axis=0)
    if not finite_columns.any():
        return {
            "status": "no_finite_difference_columns",
            "columns": columns,
            "singular_values": None,
            "finite_difference_step_scaled": LOCAL_JACOBIAN_STEP_SCALED,
            "q_grid_ah": q_grid.tolist(),
            "interpretation_limit": "Local finite differences do not establish global identifiability or parameter truth.",
        }
    finite_jacobian = jacobian[:, finite_columns]
    singular = np.linalg.svd(finite_jacobian, compute_uv=False)
    return {
        "status": "completed",
        "parameter_columns_available": int(finite_columns.sum()),
        "parameter_columns_total": 11,
        "finite_difference_step_scaled": LOCAL_JACOBIAN_STEP_SCALED,
        "q_grid_ah": q_grid.tolist(),
        "residual_vector_definition": "[capacity delta / 5 mAh, actual CCCV voltage residual at 30 fixed absolute-Ah points / 10 mV]",
        "columns": columns,
        "singular_values": singular.tolist(),
        "condition_number": None if singular[-1] <= 0 else float(singular[0] / singular[-1]),
        "jacobian": [
            [float(value) if np.isfinite(value) else None for value in row]
            for row in jacobian
        ],
        "interpretation_limit": "Local actual-engine finite differences do not establish global identifiability or parameter truth.",
    }


def run_anchor(*, data_root: Path, round0_root: Path, output_dir: Path) -> dict[str, Any]:
    _require_cpucompute()
    data_root = data_root.expanduser().resolve(strict=True)
    round0_root = round0_root.expanduser().resolve(strict=True)
    output_dir = output_dir.expanduser().resolve()
    try:
        output_dir.relative_to(data_root)
    except ValueError:
        pass
    else:
        raise ValueError("anchor results must not be written beneath the read-only data root")
    output_paths = (
        output_dir / "cell8_rpt100_verified_anchor.json",
        output_dir / "cell8_anchor_summary.json",
        output_dir / "data/standalone_local",
        output_dir / "data/standalone_11d_independent_replay.npz",
        output_dir / "data/actual_cccv_evaluation_ledger.json",
        output_dir / "data/actual_cccv_independent_replay.npz",
    )
    existing = [path.as_posix() for path in output_paths if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing cell-8 anchor outputs: {existing}")
    anchor_path = output_dir / "cell8_rpt100_verified_anchor.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "data").mkdir(exist_ok=True)

    prior_path = ROOT / "configs/sbi_0p1c_prior.json"
    standalone_config_path = ROOT / "configs/sbi_0p1c_simulation.json"
    cccv_config_path = ROOT / "configs/joule_mj1_cccv_simulation.json"
    seven_d_prior_path = ROOT / "configs/internal/joule_mj1_7d_prior_margins.json"
    prior_config, standalone_budget = track_b._load_contract(prior_path, standalone_config_path)
    theta_r0, curves_r0, attempts_r0, r0_parents = track_b._round1_load_pure_synthetic_round0(
        round0_root, prior_config
    )
    if len(curves_r0) != 64 or theta_r0.shape != (64, 11):
        raise ValueError("clean Round 0 source must provide exactly 64 pure-synthetic 11D draws and curves")
    provenance_r0 = json.loads((round0_root / "provenance.json").read_text(encoding="utf-8"))
    round0_observation_manifest = json.loads(
        (round0_root / "observations/manifest.json").read_text(encoding="utf-8")
    )
    zero_sealed_data_proof = _validate_round0_zero_sealed_provenance(
        provenance_r0, round0_observation_manifest
    )

    observed_qv, observation_path = track_a.load_cell8_rpt100_qv(data_root)
    if observation_path != data_root / "LG_MJ1/observations/cell_8/rpt_100/observation_qv.npy":
        raise ValueError("cell-8 observation path changed after the RPT100-only pre-open guard")
    observation_sha256 = _sha256(observation_path)
    observed_capacity_ah = float(observed_qv[-1, 0]) * float(
        prior_config["protocol"]["nominal_capacity_ah"]
    )
    bounds = np.asarray([[item["low"], item["high"]] for item in prior_config["prior"]["parameters"]], dtype=np.float64)
    parameter_names = [str(item["name"]) for item in prior_config["prior"]["parameters"]]
    pure_synthetic_scores = track_b._round1_observation_scores(
        cell_id=8, measured=observed_qv, candidate_qv=curves_r0, config=prior_config
    )
    pure_starts = track_b._round1_select_dispersed_starts(
        theta_r0, pure_synthetic_scores, bounds=bounds,
        count=THREE_START_OPTIMIZER["start_count_per_cell"],
    )
    start_ids = [int(item["candidate_id"]) for item in pure_starts]
    standalone_work = output_dir / "data/standalone_local"
    standalone_work.mkdir(exist_ok=False)
    standalone_recorder = track_b._Round1ObjectiveRecorder(
        cell_id=8,
        measured=observed_qv,
        config=prior_config,
        budget=standalone_budget,
        bounds=bounds,
        work_dir=standalone_work,
        prepared_manifest_sha256=hashlib.sha256(
            (observation_sha256 + json.dumps(r0_parents, sort_keys=True)).encode("utf-8")
        ).hexdigest(),
    )
    standalone_solutions = []
    for start in pure_starts:
        start_id = int(start["candidate_id"])
        standalone_solutions.append(track_b._round1_coordinate_pattern_search(
            start_theta=theta_r0[start_id].copy(), start_id=start_id, recorder=standalone_recorder
        ))
    standalone_recorder._persist(state="all_evaluations_terminal")
    finite_standalone = [item for item in standalone_solutions if item.get("final_objective_J") is not None]
    if finite_standalone:
        best_standalone = min(
            finite_standalone,
            key=lambda item: (float(item["final_objective_J"]), int(item["start_index"])),
        )
        standalone_theta = np.asarray(best_standalone["final_theta_11d"], dtype=np.float64)
    else:
        best_standalone = None
        standalone_theta = theta_r0[start_ids[0]].copy()

    standalone_replay: dict[str, Any]
    standalone_curve_path = output_dir / "data/standalone_11d_independent_replay.npz"
    standalone_replay_result = None
    standalone_replay_error = None
    try:
        standalone_replay_result = run_dfn(standalone_theta.copy(), prior_config, standalone_budget)
        standalone_metrics = qv_pair_metrics(
            observed_qv, np.asarray(standalone_replay_result["observation"], dtype=np.float32), prior_config
        )
        standalone_trace = standalone_replay_result["trace"]
        numeric = standalone_trace.select_dtypes(include=[np.number])
        _write_npz_atomic(
            standalone_curve_path,
            candidate_role=np.asarray(track_b.R1_CANDIDATE_ROLE),
            evaluation_role=np.asarray("fresh_independent_standalone_11d_cccv_replay"),
            theta_11d=np.asarray(standalone_theta, dtype="<f8"),
            observation_qv=np.asarray(standalone_replay_result["observation"], dtype=np.float32),
            trace_values=numeric.to_numpy(dtype="<f8"),
            trace_columns=np.asarray(numeric.columns, dtype="U64"),
            trace_phase=np.asarray(standalone_trace["phase"], dtype="U8"),
        )
        standalone_replay = {
            "status": "completed",
            "candidate_role": track_b.R1_CANDIDATE_ROLE,
            "simulated_capacity_ah": float(standalone_metrics["simulated_capacity_ah"]),
            "measured_capacity_ah": float(standalone_metrics["measured_capacity_ah"]),
            "capacity_error_mAh": float(standalone_metrics["capacity_delta_ah"] * 1000.0),
            "common_qv_rmse_v": float(standalone_metrics["voltage_rmse_v"]),
            "common_capacity_point_count": int(standalone_metrics["common_capacity_point_count"]),
            "full_measured_capacity_covered": bool(standalone_metrics["full_measured_capacity_covered"]),
            "artifact": standalone_curve_path.relative_to(output_dir).as_posix(),
            "artifact_sha256": _sha256(standalone_curve_path),
            "same_curve_interpretation": "Fresh forward solve independent of the standalone local optimizer; same RPT100 observation is used for fit and replay.",
        }
    except Exception as error:
        standalone_replay_error = {
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
        standalone_replay = {"status": "forward_failed", **standalone_replay_error}

    from cccv_simulation.config import load_p2d_runtime_config
    from identification_7d.prior import load_li2025_7d_prior

    cccv_sim_config, mechanism_config, domain_config, resolved_cccv_path = load_p2d_runtime_config(
        cccv_config_path, root=ROOT
    )
    if resolved_cccv_path.name != "joule_mj1_cccv_simulation.json":
        raise ValueError("actual replay must use the registered joule_mj1_cccv_simulation.json")
    seven_d_specs = load_li2025_7d_prior(seven_d_prior_path)
    p0_log10 = tuple(float(spec.mode) for spec in seven_d_specs)

    actual_recorder = _ActualCCCVRecorder(
        output_dir=output_dir,
        prior_config=prior_config,
        mechanism_config=mechanism_config,
        p0_log10=p0_log10,
        solver_config=cccv_sim_config["solver"],
        domain_config=domain_config,
        observed_qv=observed_qv,
        temperature_k=float(cccv_sim_config["temperature_k"]),
    )
    actual_starts = [
        np.asarray(item["final_theta_11d"], dtype=np.float64)
        for item in standalone_solutions
    ]
    actual_solutions = [
        _actual_pattern_search(
            start_theta=start,
            start_index=index,
            bounds=bounds,
            recorder=actual_recorder,
        )
        for index, start in enumerate(actual_starts)
    ]
    finite_actual_solutions = [
        item for item in actual_solutions
        if item.get("final_objective_J") is not None
        and item.get("final_status") == "completed"
    ]
    eligible_actual_solutions = [
        item for item in finite_actual_solutions
        if abs(float(item["final_metrics"]["capacity_error_mAh"])) < 5.0
        and recorder_record_conservation_passed(actual_recorder.records[int(item["final_evaluation_id"])])
    ]
    if eligible_actual_solutions:
        selected_actual = min(
            eligible_actual_solutions,
            key=lambda item: (float(item["final_objective_J"]), int(item["start_index"])),
        )
        actual_selection_basis = "best_objective_among_M1_and_conservation_eligible_actual_endpoints"
    elif finite_actual_solutions:
        selected_actual = min(
            finite_actual_solutions,
            key=lambda item: (float(item["final_objective_J"]), int(item["start_index"])),
        )
        actual_selection_basis = "best_finite_conservation_valid_actual_endpoint_diagnostic"
    else:
        selected_actual = None
        actual_selection_basis = "no_finite_actual_engine_local_endpoint"

    actual_replay_record: dict[str, Any]
    actual_curve: tuple[np.ndarray, np.ndarray] | None = None
    if selected_actual is None:
        actual_replay_record = {
            "status": "not_run_no_finite_actual_candidate",
            "candidate_role": track_b.R1_CANDIDATE_ROLE,
            "m1_passed": False,
            "selection_basis": actual_selection_basis,
        }
        selected_theta_actual = None
    else:
        selected_theta_actual = np.asarray(selected_actual["final_theta_11d"], dtype=np.float64)
        _actual_objective, actual_curve, independent_replay_id = actual_recorder.evaluate(
            selected_theta_actual,
            stage="selected_candidate_fresh_independent_actual_cccv_replay",
        )
        actual_replay_record = dict(actual_recorder.records[independent_replay_id])
        actual_replay_record["selection_basis"] = actual_selection_basis
        actual_replay_record["m1_passed"] = bool(
            actual_replay_record.get("status") == "completed"
            and actual_replay_record.get("metrics") is not None
            and abs(float(actual_replay_record["metrics"]["capacity_error_mAh"])) < 5.0
            and recorder_record_conservation_passed(actual_replay_record)
        )
    actual_recorder.persist(state="all_evaluations_terminal")

    identifiability_summary = {"status": "not_run_no_finite_actual_replay"}
    if selected_theta_actual is not None and actual_curve is not None:
        identifiability_summary = _actual_local_identifiability(
            theta=selected_theta_actual,
            bounds=bounds,
            base_curve=actual_curve,
            observed_qv=observed_qv,
            recorder=actual_recorder,
        )
        actual_recorder.persist(state="all_evaluations_terminal")

    actual_curve_path: Path | None = None
    if actual_curve is not None and selected_theta_actual is not None:
        actual_curve_path = output_dir / "data/actual_cccv_independent_replay.npz"
        _write_npz_atomic(
            actual_curve_path,
            candidate_role=np.asarray(track_b.R1_CANDIDATE_ROLE),
            evaluation_role=np.asarray("fresh_independent_actual_cccv_idaklu_replay"),
            theta_11d=np.asarray(selected_theta_actual, dtype="<f8"),
            q_model_ah=np.asarray(actual_curve[0], dtype="<f8"),
            voltage_v=np.asarray(actual_curve[1], dtype="<f8"),
        )
        actual_replay_record["curve_artifact"] = actual_curve_path.relative_to(output_dir).as_posix()
        actual_replay_record["curve_artifact_sha256"] = _sha256(actual_curve_path)

    metrics_distribution = [
        {
            "start_index": int(item["start_index"]),
            "final_objective_J": item["final_objective_J"],
            "final_status": item["final_status"],
            "final_metrics": item["final_metrics"],
            "final_theta_11d": item["final_theta_11d"],
        }
        for item in actual_solutions
    ]
    finite_metric_rows = [
        item for item in metrics_distribution if item.get("final_metrics") is not None
    ]
    actual_capacity_errors = [float(item["final_metrics"]["capacity_error_mAh"]) for item in finite_metric_rows]
    actual_qv_rmses = [float(item["final_metrics"]["common_qv_rmse_v"]) for item in finite_metric_rows]
    multi_start_summary = {
        "pure_synthetic_start_source": track_b.R0_CANDIDATE_ROLE,
        "round0_candidate_count": 64,
        "round0_converged_candidate_count": sum(item["status"] == "completed" for item in attempts_r0),
        "selected_pure_synthetic_start_indices": start_ids,
        "initial_starts_selected_by": "capacity_5mAh_and_common_QV_shape_10mV_objective_Pareto_front_then_scaled_prior_dispersion",
        "standalone_11d_optimizer": {
            "settings": THREE_START_OPTIMIZER,
            "objective_weights": {
                "capacity_error_mAh": CAPACITY_WEIGHT_MAH,
                "common_qv_rmse_mV": COMMON_QV_RMSE_WEIGHT_MV,
            },
            "evaluation_count": len(standalone_recorder.records),
            "solutions": standalone_solutions,
            "selection": None if best_standalone is None else {
                "start_index": int(best_standalone["start_index"]),
                "theta_11d": standalone_theta.tolist(),
                "objective_J": best_standalone["final_objective_J"],
            },
        },
        "actual_cccv_optimizer": {
            "settings": THREE_START_OPTIMIZER,
            "objective_weights": {
                "capacity_error_mAh": CAPACITY_WEIGHT_MAH,
                "common_qv_rmse_mV": COMMON_QV_RMSE_WEIGHT_MV,
            },
            "initial_candidate_role": track_b.R1_CANDIDATE_ROLE,
            "evaluation_count_including_independent_replay_and_identifiability": len(actual_recorder.records),
            "solutions": metrics_distribution,
            "endpoint_distribution": {
                "finite_endpoint_count": len(finite_metric_rows),
                "capacity_error_mAh_min_median_max": (
                    None if not actual_capacity_errors else [
                        float(np.min(actual_capacity_errors)),
                        float(np.median(actual_capacity_errors)),
                        float(np.max(actual_capacity_errors)),
                    ]
                ),
                "common_qv_rmse_v_min_median_max": (
                    None if not actual_qv_rmses else [
                        float(np.min(actual_qv_rmses)),
                        float(np.median(actual_qv_rmses)),
                        float(np.max(actual_qv_rmses)),
                    ]
                ),
            },
            "selected_solution": None if selected_actual is None else {
                "start_index": int(selected_actual["start_index"]),
                "theta_11d": selected_theta_actual.tolist(),
                "objective_J": selected_actual["final_objective_J"],
                "selection_basis": actual_selection_basis,
            },
        },
    }

    source_hashes = {
        "configs/sbi_0p1c_prior.json": _sha256(prior_path),
        "configs/sbi_0p1c_simulation.json": _sha256(standalone_config_path),
        "configs/joule_mj1_cccv_simulation.json": _sha256(cccv_config_path),
        "configs/internal/joule_mj1_7d_prior_margins.json": _sha256(seven_d_prior_path),
        "cell_8_rpt100_observation_qv.npy": observation_sha256,
        "scripts/joule_mj1_issue38_cell8_anchor.py": _sha256(Path(__file__).resolve()),
        "src/identification_11d/issue38_track_b_seed.py": _sha256(ROOT / "src/identification_11d/issue38_track_b_seed.py"),
        "src/identification_11d/startpoint_prior.py": _sha256(ROOT / "src/identification_11d/startpoint_prior.py"),
        "src/identification_11d/startpoint_simulation.py": _sha256(ROOT / "src/identification_11d/startpoint_simulation.py"),
        "src/identification_7d/fixed_parameters.py": _sha256(ROOT / "src/identification_7d/fixed_parameters.py"),
        "src/identification_7d/prior.py": _sha256(ROOT / "src/identification_7d/prior.py"),
        "src/cccv_simulation/issue38_track_a.py": _sha256(ROOT / "src/cccv_simulation/issue38_track_a.py"),
        "src/cccv_simulation/wetted_domain_forward.py": _sha256(ROOT / "src/cccv_simulation/wetted_domain_forward.py"),
        "src/cccv_simulation/endpoint_initial_state.py": _sha256(ROOT / "src/cccv_simulation/endpoint_initial_state.py"),
        "src/data_processing/mj1_raw_qv.py": _sha256(ROOT / "src/data_processing/mj1_raw_qv.py"),
        **r0_parents,
    }
    standalone_ledger_path = standalone_work / "local_evaluation_ledger.json"
    actual_ledger_path = output_dir / "data/actual_cccv_evaluation_ledger.json"
    summary_path = output_dir / "cell8_anchor_summary.json"
    summary = {
        "schema_version": 1,
        "experiment": "Issue #38 Round 2 clean cell-8 RPT100 anchor",
        "status": "verified_m1_pass" if actual_replay_record.get("m1_passed") is True else "best_diagnostic_m1_failed",
        "cell_id": 8,
        "rpt_cycle": 100,
        "git_commit": _git_commit(),
        "observed_capacity_ah": observed_capacity_ah,
        "parameter_names_11d": parameter_names,
        "sampling_coordinates_11d": None if selected_theta_actual is None else selected_theta_actual.tolist(),
        "physical_parameters_11d": actual_replay_record.get("physical_parameters_11d"),
        "provenance": {
            "pure_synthetic_source_role": track_b.R0_CANDIDATE_ROLE,
            "pure_synthetic_round0_root": round0_root.as_posix(),
            "observation_conditioned_local_candidate_role": track_b.R1_CANDIDATE_ROLE,
            "observation_source": observation_path.as_posix(),
            "cell8_observation_files_opened": ["LG_MJ1/observations/cell_8/rpt_100/observation_qv.npy"],
            "cell8_rpt200_to_500_observations_read": False,
            "test48_read": False,
            "sealed_six_cells_read": False,
            "sac_read": False,
            "zero_sealed_data_proof": {
                **zero_sealed_data_proof,
                "current_cell8_rpt_cycles_opened": [100],
            },
            "prior_conditioning": "joint uniform author box conditioned on registered MJ1 geometry and OCV; no clipping",
            "actual_cccv_model": "registered Joule MJ1 CCCV P2D, IDAKLUSolver, Ai2020 graphite volume-change transfer hypothesis, material_volume_porosity_candidate=True",
            "initial_liquid_construction": "registered actual native wet-pore integral at 1200 mol/m3 Li and 4541 mol/m3 EC; fully wetted fraction applied once",
            "thermal_path": f"isothermal {float(cccv_sim_config['temperature_k']):.2f} K; target_thermal was not used",
            "seven_d_initialization": "Li2025 registered P0 prior mode",
            "parameter_truth_available": False,
            "verdict_emitted": False,
        },
        "objective": {
            "formula": "J=(capacity_error_mAh/5)^2+(common_qv_rmse_mV/10)^2",
            "capacity_weight_mAh": CAPACITY_WEIGHT_MAH,
            "common_qv_rmse_weight_mV": COMMON_QV_RMSE_WEIGHT_MV,
            "qv_domain": "measured absolute-capacity points within actual model coverage; no extrapolation",
        },
        "standalone_11d_replay": standalone_replay,
        "actual_cccv_independent_replay": actual_replay_record,
        "multi_start_summary": multi_start_summary,
        "identifiability_summary": identifiability_summary,
        "quality_flags": {
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "release_ready": False,
            "exact_waveform_match": False,
            "test48_read": False,
            "sealed_six_cells_read": False,
            "sac_read": False,
            "cell8_rpt200_to_500_observations_read": False,
        },
    }
    _write_json_atomic(summary_path, summary)
    source_hashes.update({
        "data/standalone_local/local_evaluation_ledger.json": _sha256(standalone_ledger_path),
        "data/actual_cccv_evaluation_ledger.json": _sha256(actual_ledger_path),
        "cell8_anchor_summary.json": _sha256(summary_path),
    })
    if standalone_curve_path.exists():
        source_hashes["data/standalone_11d_independent_replay.npz"] = _sha256(standalone_curve_path)
    if actual_curve_path is not None:
        source_hashes["data/actual_cccv_independent_replay.npz"] = _sha256(actual_curve_path)
    anchor_payload = {
        **summary,
        "sha256_manifest": source_hashes,
    }
    _write_json_atomic(anchor_path, anchor_payload)
    return {
        "status": summary["status"],
        "anchor_path": anchor_path.as_posix(),
        "summary_path": summary_path.as_posix(),
        "actual_m1_passed": actual_replay_record.get("m1_passed", False),
        "actual_capacity_error_mAh": (
            None if actual_replay_record.get("metrics") is None
            else actual_replay_record["metrics"]["capacity_error_mAh"]
        ),
        "actual_qv_rmse_v": (
            None if actual_replay_record.get("metrics") is None
            else actual_replay_record["metrics"]["common_qv_rmse_v"]
        ),
    }


def finalize_existing_run(
    *, data_root: Path, round0_root: Path, output_dir: Path,
) -> dict[str, Any]:
    """Replay the best saved actual-engine candidate without repeating the 333 searches."""
    _require_cpucompute()
    data_root = data_root.expanduser().resolve(strict=True)
    round0_root = round0_root.expanduser().resolve(strict=True)
    output_dir = output_dir.expanduser().resolve(strict=True)
    anchor_path = output_dir / "cell8_rpt100_verified_anchor.json"
    summary_path = output_dir / "cell8_anchor_summary.json"
    original_ledger_path = output_dir / "data/actual_cccv_evaluation_ledger.json"
    if not anchor_path.is_file() or not summary_path.is_file() or not original_ledger_path.is_file():
        raise FileNotFoundError("finalization requires the completed first-pass anchor, summary and evaluation ledger")
    final_ledger_path = output_dir / "data/actual_cccv_final_validation_ledger.json"
    replay_curve_path = output_dir / "data/actual_cccv_independent_replay.npz"
    reconstruction_path = output_dir / "data/actual_cccv_search_reconstruction.json"
    if any(path.exists() for path in (final_ledger_path, replay_curve_path, reconstruction_path)):
        raise FileExistsError("refusing to repeat the reserved independent replay or local diagnostic evaluations")

    anchor = json.loads(anchor_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    original_ledger = json.loads(original_ledger_path.read_text(encoding="utf-8"))
    if anchor.get("cell_id") != 8 or anchor.get("rpt_cycle") != 100 or summary.get("cell_id") != 8:
        raise ValueError("saved anchor identity differs from cell 8 RPT100")
    if summary.get("actual_cccv_independent_replay", {}).get("status") != "not_run_no_finite_actual_candidate":
        raise ValueError("saved run already contains an actual CCCV independent replay")
    if len(original_ledger.get("evaluations", [])) != 333:
        raise ValueError("saved actual CCCV ledger must contain exactly the 333 fixed local-search evaluations")

    prior_path = ROOT / "configs/sbi_0p1c_prior.json"
    cccv_config_path = ROOT / "configs/joule_mj1_cccv_simulation.json"
    seven_d_prior_path = ROOT / "configs/internal/joule_mj1_7d_prior_margins.json"
    prior_config = track_b.load_config(prior_path)
    _r0_theta, _r0_qv, _r0_attempts, r0_parents = track_b._round1_load_pure_synthetic_round0(
        round0_root, prior_config
    )
    r0_provenance = json.loads((round0_root / "provenance.json").read_text(encoding="utf-8"))
    r0_observation_manifest = json.loads(
        (round0_root / "observations/manifest.json").read_text(encoding="utf-8")
    )
    _validate_round0_zero_sealed_provenance(r0_provenance, r0_observation_manifest)
    anchor_manifest = anchor.get("sha256_manifest", {})
    if any(anchor_manifest.get(name) != digest for name, digest in r0_parents.items()):
        raise ValueError("Round 0 parent hashes differ from the saved anchor run")
    if anchor_manifest.get("data/actual_cccv_evaluation_ledger.json") != _sha256(original_ledger_path):
        raise ValueError("saved actual CCCV evaluation ledger changed after the fixed search")
    from cccv_simulation.config import load_p2d_runtime_config
    from identification_7d.prior import load_li2025_7d_prior

    cccv_sim_config, mechanism_config, domain_config, resolved_cccv_path = load_p2d_runtime_config(
        cccv_config_path, root=ROOT
    )
    if resolved_cccv_path.name != "joule_mj1_cccv_simulation.json":
        raise ValueError("final replay must use the registered Joule MJ1 CCCV configuration")
    seven_d_specs = load_li2025_7d_prior(seven_d_prior_path)
    p0_log10 = tuple(float(spec.mode) for spec in seven_d_specs)
    observed_qv, observation_path = track_a.load_cell8_rpt100_qv(data_root)
    expected_observation = data_root / "LG_MJ1/observations/cell_8/rpt_100/observation_qv.npy"
    if observation_path != expected_observation:
        raise ValueError("final replay observation path differs from the cell-8 RPT100 allowlist")
    observation_sha256 = _sha256(observation_path)
    if anchor.get("sha256_manifest", {}).get("cell_8_rpt100_observation_qv.npy") != observation_sha256:
        raise ValueError("cell-8 RPT100 observation changed since the saved actual search")

    original_solutions = summary["multi_start_summary"]["actual_cccv_optimizer"]["solutions"]
    search_reconstruction = _select_saved_actual_candidates(
        evaluations=original_ledger["evaluations"],
        original_solutions=original_solutions,
    )
    selected = search_reconstruction.get("selected_candidate")
    if selected is None:
        raise RuntimeError("saved actual-engine search contains no finite Q-V diagnostic to replay")
    selected_theta = np.asarray(selected["sampling_coordinates_11d"], dtype=np.float64)

    recorder = _ActualCCCVRecorder(
        output_dir=output_dir,
        prior_config=prior_config,
        mechanism_config=mechanism_config,
        p0_log10=p0_log10,
        solver_config=cccv_sim_config["solver"],
        domain_config=domain_config,
        observed_qv=observed_qv,
        temperature_k=float(cccv_sim_config["temperature_k"]),
        ledger_name=final_ledger_path.name,
    )
    _objective, curve, replay_id = recorder.evaluate(
        selected_theta,
        stage="selected_saved_candidate_fresh_independent_actual_cccv_replay",
    )
    replay_record = dict(recorder.records[replay_id])
    replay_record["selection_basis"] = search_reconstruction["selection_basis"]
    replay_record["selected_saved_evaluation_id"] = int(selected["evaluation_id"])
    replay_record["m1_passed"] = bool(
        replay_record.get("metrics") is not None
        and abs(float(replay_record["metrics"]["capacity_error_mAh"])) < 5.0
        and recorder_record_conservation_passed(replay_record)
    )

    identifiability = {"status": "not_run_independent_replay_failed"}
    if curve is not None:
        identifiability = _actual_local_identifiability(
            theta=selected_theta,
            bounds=np.asarray(
                [[item["low"], item["high"]] for item in prior_config["prior"]["parameters"]],
                dtype=np.float64,
            ),
            base_curve=curve,
            observed_qv=observed_qv,
            recorder=recorder,
        )
    recorder.persist(state="all_evaluations_terminal")
    if curve is not None:
        _write_npz_atomic(
            replay_curve_path,
            candidate_role=np.asarray(track_b.R1_CANDIDATE_ROLE),
            evaluation_role=np.asarray("fresh_independent_actual_cccv_idaklu_replay"),
            theta_11d=np.asarray(selected_theta, dtype="<f8"),
            q_model_ah=np.asarray(curve[0], dtype="<f8"),
            voltage_v=np.asarray(curve[1], dtype="<f8"),
        )
        replay_record["curve_artifact"] = replay_curve_path.relative_to(output_dir).as_posix()
        replay_record["curve_artifact_sha256"] = _sha256(replay_curve_path)

    search_reconstruction.update({
        "independent_replay_evaluation_id": replay_id,
        "identifiability_evaluation_count": max(0, len(recorder.records) - 1),
        "final_selection_is_independent_replay_candidate": True,
    })
    _write_json_atomic(reconstruction_path, {
        "schema_version": 1,
        "cell_id": 8,
        "rpt_cycle": 100,
        "source_ledger": original_ledger_path.relative_to(output_dir).as_posix(),
        "source_ledger_sha256": _sha256(original_ledger_path),
        "fixed_search_evaluations_repeated": 0,
        "new_actual_engine_evaluations": len(recorder.records),
        "candidate_selection": search_reconstruction,
    })

    actual_optimizer = summary["multi_start_summary"]["actual_cccv_optimizer"]
    per_start = search_reconstruction["best_evaluation_by_start"]
    reconstructed_solutions = []
    for row in per_start:
        best = row["best_saved_evaluation"]
        reconstructed_solutions.append({
            "start_index": row["start_index"],
            "start_theta_11d": row["start_theta_11d"],
            "final_theta_11d": None if best is None else best["sampling_coordinates_11d"],
            "final_objective_J": None if best is None else best["objective_J"],
            "final_evaluation_id": None if best is None else best["evaluation_id"],
            "final_status": "no_core_conservation_candidate" if best is None else "best_saved_candidate_by_start",
            "final_metrics": None if best is None else best["metrics"],
            "evaluated_candidate_count": row["evaluated_candidate_count"],
            "core_conservation_candidate_count": row["core_conservation_candidate_count"],
        })
    distribution_rows = [row for row in reconstructed_solutions if row.get("final_metrics") is not None]
    q_errors = [float(row["final_metrics"]["capacity_error_mAh"]) for row in distribution_rows]
    qv_rmses = [float(row["final_metrics"]["common_qv_rmse_v"]) for row in distribution_rows]
    actual_optimizer.update({
        "solutions": reconstructed_solutions,
        "evaluation_count_including_independent_replay_and_identifiability": (
            len(original_ledger["evaluations"]) + len(recorder.records)
        ),
        "endpoint_distribution": {
            "finite_endpoint_count": len(distribution_rows),
            "capacity_error_mAh_min_median_max": None if not q_errors else [
                float(np.min(q_errors)), float(np.median(q_errors)), float(np.max(q_errors))
            ],
            "common_qv_rmse_v_min_median_max": None if not qv_rmses else [
                float(np.min(qv_rmses)), float(np.median(qv_rmses)), float(np.max(qv_rmses))
            ],
        },
        "selected_solution": {
            "evaluation_id": selected["evaluation_id"],
            "start_index": selected["start_index"],
            "theta_11d": selected_theta.tolist(),
            "objective_J": selected["objective_J"],
            "selection_basis": search_reconstruction["selection_basis"],
            "retrospective_selection_from_saved_attempts": True,
        },
        "search_reconstruction": search_reconstruction,
    })
    summary.update({
        "status": "verified_m1_pass" if replay_record["m1_passed"] else "best_diagnostic_m1_failed",
        "git_commit": _git_commit(),
        "sampling_coordinates_11d": selected_theta.tolist(),
        "physical_parameters_11d": replay_record.get("physical_parameters_11d"),
        "actual_cccv_independent_replay": replay_record,
        "multi_start_summary": summary["multi_start_summary"],
        "identifiability_summary": identifiability,
    })
    _write_json_atomic(summary_path, summary)
    manifest = dict(anchor.get("sha256_manifest", {}))
    manifest["scripts/joule_mj1_issue38_cell8_anchor.py"] = _sha256(Path(__file__).resolve())
    manifest["data/actual_cccv_search_reconstruction.json"] = _sha256(reconstruction_path)
    manifest["data/actual_cccv_final_validation_ledger.json"] = _sha256(final_ledger_path)
    manifest["cell8_anchor_summary.json"] = _sha256(summary_path)
    if replay_curve_path.exists():
        manifest["data/actual_cccv_independent_replay.npz"] = _sha256(replay_curve_path)
    _write_json_atomic(anchor_path, {**summary, "sha256_manifest": manifest})
    return {
        "status": summary["status"],
        "anchor_path": anchor_path.as_posix(),
        "selected_saved_evaluation_id": selected["evaluation_id"],
        "actual_m1_passed": replay_record["m1_passed"],
        "actual_capacity_error_mAh": (
            None if replay_record.get("metrics") is None else replay_record["metrics"]["capacity_error_mAh"]
        ),
        "actual_qv_rmse_v": (
            None if replay_record.get("metrics") is None else replay_record["metrics"]["common_qv_rmse_v"]
        ),
        "identifiability_status": identifiability.get("status"),
    }


def recorder_record_conservation_passed(record: Mapping[str, Any]) -> bool:
    return bool(
        record.get("status") == "completed"
        and record.get("conservation_passed") is True
        and _hard_conservation_passed(record)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data")))
    parser.add_argument("--round0-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--finalize-existing", action="store_true")
    args = parser.parse_args(argv)
    if args.finalize_existing:
        result = finalize_existing_run(
            data_root=args.data_root,
            round0_root=args.round0_root,
            output_dir=args.output_dir,
        )
    else:
        result = run_anchor(data_root=args.data_root, round0_root=args.round0_root, output_dir=args.output_dir)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
