"""Run and persist one standard 100-cycle Joule MJ1 7D interval candidate."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import traceback

import numpy as np

from project_paths import PROJECT_ROOT


_SERIES = (
    "time_s",
    "terminal_voltage_v",
    "current_a",
    "discharge_capacity_ah",
    "throughput_capacity_ah",
)


def publish(path: Path, payload: dict) -> None:
    """Replace one JSON evidence record atomically."""
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(pending, path)


def record_step_arrays(result: dict, name: str, arrays: dict[str, np.ndarray]) -> dict:
    """Store numerical step series in NPZ and retain their JSON metadata."""
    record = {key: value for key, value in result.items() if key not in ("final_state", "continuation_solution")}
    compact_steps = []
    for index, step in enumerate(record["step_results"]):
        compact = dict(step)
        for series in _SERIES:
            values = compact.pop(series, None)
            if values:
                arrays[f"{name}_step_{index}_{series}"] = np.asarray(values, dtype=np.float64)
        compact_steps.append(compact)
    record["step_results"] = compact_steps
    return record


def endpoint_comparison(steps, observation_root, cell_id, cycle, criteria):
    """Compare full CC+CV Q-V on relative Q, with absolute capacity separate."""
    from calibration.joule_mj1_7d_interval import real_rpt_qv, resample_qv
    from calibration.joule_mj1_7d_interval_dataset import concatenate_cc_cv_discharge_steps

    capacity, voltage, boundary_info = concatenate_cc_cv_discharge_steps(steps)
    capacity = capacity - capacity[0]
    model = resample_qv(capacity, voltage, points=100)
    observed, observed_capacity = real_rpt_qv(observation_root, cell_id, cycle, points=100)
    rmse = float(np.sqrt(np.mean((model - observed) ** 2)))
    model_capacity = float(capacity[-1])
    capacity_abs_error = float(abs(model_capacity - observed_capacity))
    capacity_error = float(capacity_abs_error / observed_capacity)
    simulated_qv = np.column_stack((
        np.linspace(0.0, model_capacity / 3.5, 100),
        (model - 2.5) / 1.7,
    ))
    return {
        "rpt_cycle": cycle, "qv_scope": "full_cc_cv",
        "qv_grid": "100_points_normalized_discharge_capacity",
        "simulated_qv_feature_encoding": "Q_Ah/3.5 and (V_V-2.5)/1.7; uniform source Q grid",
        "rpt_qv_rmse_v": rmse, "model_capacity_ah": model_capacity,
        "real_capacity_ah": observed_capacity, "capacity_relative_error": capacity_error,
        "capacity_abs_error_ah": capacity_abs_error,
        "simulated_qv_encoded": simulated_qv.tolist(),
        "qv_step_boundary_reconciliation": boundary_info,
        "criteria": criteria,
        "passes_curve_criteria": bool(rmse <= criteria["qv_rmse_v_max"]
                                       and capacity_error <= criteria["capacity_relative_error_max"]),
    }


def try_endpoint_comparison(steps, observation_root, cell_id, cycle, criteria):
    """Record an optional Q-V diagnostic error without propagating it into P2D execution."""
    try:
        return {"status": "completed", "metrics": endpoint_comparison(
            steps, observation_root, cell_id, cycle, criteria,
        )}
    except Exception as exc:
        return {
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }


def persist_interval_batch(
    record, *, output_dir, name, observation_root, cell_id, cycle, criteria,
):
    """Persist accepted numerical arrays before attempting optional Q-V metrics."""
    batch = record.get("batch") or {}
    forward = record["forward"]
    original_steps = forward["step_results"]
    arrays = {}
    record["forward"] = record_step_arrays(forward, name, arrays)
    np.savez_compressed(output_dir / f"{name}_trajectory.npz", **arrays)

    result = None
    is_endpoint = (
        batch.get("kind") == "full_discharge"
        and batch.get("mode_c_rate") == .1
        and forward.get("status") == "completed"
        and forward.get("all_named_events_completed") is True
    )
    if is_endpoint:
        result = try_endpoint_comparison(
            original_steps, observation_root, cell_id, cycle, criteria,
        )
        record["endpoint_comparison"] = result
    publish(output_dir / f"{name}.json", record)
    return result


def add_interval_capacity_diagnostics(comparisons, start_cycle, end_cycle):
    """Retain start bias and the simulated/observed 100-cycle capacity changes."""
    start_comparison = comparisons.get(str(start_cycle))
    end_comparison = comparisons.get(str(end_cycle))
    if start_comparison is None:
        return comparisons
    start_bias = start_comparison["model_capacity_ah"] - start_comparison["real_capacity_ah"]
    start_comparison["start_capacity_bias_ah"] = start_bias
    start_comparison["start_capacity_abs_error_ah"] = abs(start_bias)
    if end_comparison is not None:
        modeled_change = end_comparison["model_capacity_ah"] - start_comparison["model_capacity_ah"]
        observed_change = end_comparison["real_capacity_ah"] - start_comparison["real_capacity_ah"]
        end_comparison["model_capacity_change_ah"] = modeled_change
        end_comparison["observed_capacity_change_ah"] = observed_change
        end_comparison["capacity_change_abs_error_ah"] = abs(modeled_change - observed_change)
        end_comparison["start_capacity_bias_ah"] = start_bias
        end_comparison["start_capacity_abs_error_ah"] = abs(start_bias)
    return comparisons


def run_interval_candidate(config, *, output_dir, data_dir, results_dir):
    """Execute one candidate using the registered source, initial state, and RPT protocol."""
    import pybamm
    from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020

    from calibration.joule_mj1_7d_simulator import simulate_interval_candidate
    from degradation.joule_mj1_7d_fixed_parameters import (
        load_cell_rpt_11d_draw, RPT100MechanisticInitialState, RPT100ReservoirState,
        PyBaMMFunctionHypothesis,
    )
    from degradation.joule_mj1_ageing_observation import load_rpt_reference_voltages
    from degradation.joule_mj1_dryout_bridge import DryoutBoundary
    from degradation.joule_mj1_log_governor import NativeIcStderrThrottle
    from degradation.joule_mj1_rpt import load_nominal_rpt_method_contract
    from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
    from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary

    pilot = config["interval_pilot"]
    cell, start, end = pilot["cell_id"], pilot["start_rpt_cycle"], pilot["end_rpt_cycle"]
    history = pilot["protocol_history"]
    lg_root = data_dir / "LG_MJ1"
    report = json.loads((lg_root / f"observations/cell_{cell}/rpt_500/report.json").read_text())
    if Path(report["source_member"]).parts[0] != history:
        raise ValueError("requested history differs from this cell's source protocol")
    draw = load_cell_rpt_11d_draw(
        PROJECT_ROOT, cell, start,
        summary_path=results_dir / "11D/closed_loop/posterior_summary.npz",
        records_path=lg_root / "observations/records.csv",
    )
    base = json.loads((PROJECT_ROOT / config["fixed_condition_source"]["base_pilot_config"]).read_text())
    domain = json.loads((PROJECT_ROOT / config["source_contracts"]["accessible_domain_contract"]).read_text())
    state = RPT100MechanisticInitialState(**base["mechanistic_state"]["values"],
        source_status=base["mechanistic_state"]["source_status"],
        field_provenance=base["mechanistic_state"]["field_provenance"])
    reservoir = RPT100ReservoirState(**base["reservoir_state"]["values"],
        source_status=base["reservoir_state"]["source_status"],
        field_provenance=base["reservoir_state"]["field_provenance"])
    seed = domain["accessible_domain_seed"]
    boundary = AccessibleDomainBoundary(
        seed["accessible_fraction"], seed["dry_pore_volume_m3"],
        DryoutBoundary.from_seed(asdict(reservoir)),
        SolidLithiumInventory(**seed["dry_solid_increment_mol"]))
    reference = load_rpt_reference_voltages(cell, history, data_root=data_dir)
    solver_config = base["solver"]
    solver_factory = lambda: pybamm.IDAKLUSolver(
        rtol=solver_config["rtol"], atol=solver_config["atol"])
    criteria = {key: pilot[key] for key in ("qv_rmse_v_max", "capacity_relative_error_max")}
    metadata = {
        **pilot, "protocol_code": history[start // 100],
        "eleven_d_initial_state": {"parameter_names": list(draw.parameter_names),
            "physical_values": list(draw.physical_values), "source_member": draw.source_member},
        "mechanistic_state": asdict(state), "reservoir_state": asdict(reservoir),
        "initial_boundary": asdict(boundary), "reference_source": reference["source"],
        "solver": {"kind": "IDAKLUSolver", "rtol": solver_config["rtol"],
            "atol": solver_config["atol"], "options": solver_factory().options,
            "var_pts": solver_config["var_pts"], "pybamm_version": pybamm.__version__,
            "negative_jtot_atol_a_m2": 1e-10},
        "conditioned_prefix_not_simulated": True,
        "parameter_truth_available": False, "verdict_emitted": False,
        "eleven_d_uncertainty_propagated": False, "hidden_state_uncertainty_propagated": False,
        "source_matched": False,
    }
    publish(output_dir / "inputs.json", metadata)
    comparisons = {}
    comparison_failures = {}

    def persist(event, _state):
        if event["kind"] == "rpt_complete":
            return
        record = dict(event["record"])
        cycle = event["cycle"]
        batch = record.get("batch")
        name = (f"rpt{cycle}_batch_{batch['batch_index']:02d}" if batch
                else f"m_cycle_{cycle}")
        comparison = persist_interval_batch(
            record,
            output_dir=output_dir,
            name=name,
            observation_root=lg_root / "observations",
            cell_id=cell,
            cycle=cycle,
            criteria=criteria,
        )
        if comparison is not None:
            if comparison["status"] == "completed":
                comparisons[str(cycle)] = comparison["metrics"]
            else:
                comparison_failures[str(cycle)] = comparison

    def progress(event):
        if event["event"] != "rpt_progress" and event["event"] != "m_cycle_progress":
            print(json.dumps(event), flush=True)
        if event["event"] in ("m_cycle_completed", "rpt_completed"):
            publish(output_dir / "progress.json", event)

    checkpoint_dir = output_dir / "endpoint_full_charge"

    def save_full_charge_state(payload):
        from degradation.joule_mj1_endpoint_state import save_endpoint_checkpoint

        save_endpoint_checkpoint(checkpoint_dir, payload)

    with NativeIcStderrThrottle(fd=2):
        trajectory = simulate_interval_candidate(
            eleven_d_draw=draw, end_rpt_cycle=end, log10_7d_values=pilot["seven_d_log10"],
            mechanistic_state=state, reservoir_state=reservoir,
            plating_state_scale_mol_m3=base["plating_state_scale_mol_m3"],
            seven_d_role=pilot.get("candidate_role", "explicit_prior_draw"),
            on_full_charge_state=save_full_charge_state,
            function_overrides={"Negative electrode volume change": PyBaMMFunctionHypothesis(
                graphite_volume_change_Ai2020, "PyBaMM OKane2022 Ai2020",
                "source_transfer_hypothesis", "Existing explicit volume-change transfer hypothesis.")},
            boundary=boundary, reference=reference,
            method_contract=load_nominal_rpt_method_contract(
                PROJECT_ROOT / config["source_contracts"]["method_contract"]),
            solver_factory=solver_factory, max_step_duration=solver_config["max_step_duration"],
            var_pts=solver_config["var_pts"], amount_tolerance_mol=domain["amount_tolerance_mol"],
            volume_tolerance_m3=domain["volume_tolerance_m3"],
            ec_partial_molar_volume_m3_mol=domain["ec_partial_molar_volume_m3_mol"],
            positive_current_candidate=True, material_volume_porosity_candidate=True,
            negative_jtot_atol_a_m2=1e-10, on_accepted_step=persist, publish_progress=progress,
        )
    from degradation.joule_mj1_trajectory import _public_value
    evidence = _public_value(trajectory)
    evidence["steps"] = [step if not step.get("accepted_for_continuation") else {
        key: value for key, value in step.items() if key != "record"}
        for step in evidence["steps"]]
    publish(output_dir / "trajectory.json", evidence)
    add_interval_capacity_diagnostics(comparisons, start, end)
    summary = {**metadata, "status": trajectory["status"],
        "accepted_cycle_count": trajectory["accepted_m_cycle_count"],
        "completed_through_cycle": trajectory["completed_through_cycle"],
        "rpt_comparisons": comparisons, "interval_completed": trajectory["status"] == "completed",
        "endpoint_comparison_failures": comparison_failures,
        "all_cells_intervals_complete": False}
    publish(output_dir / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return 0 if summary["interval_completed"] else 1
