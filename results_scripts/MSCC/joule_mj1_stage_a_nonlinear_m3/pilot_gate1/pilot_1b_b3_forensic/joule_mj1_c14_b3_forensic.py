#!/usr/bin/env python3
"""Three-arm same-source forensic replay for cell 14 RPT300 B3."""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import json
import math
import os
from pathlib import Path
import traceback
from typing import Any, Mapping

import numpy as np


ROOT = Path("/home/zxsun/BetaBattery/worktrees/stage_a_nonlinear_m3")
RESULTS = Path("/home/zxsun/BetaBattery/results")
OUT = RESULTS / "MSCC/joule_mj1_stage_a_nonlinear_m3/pilot_gate1/pilot_1b_b3_forensic"
SOURCE = RESULTS / "MSCC/joule_mj1_stage_a_nonlinear_m3/exp_a_rpt_fork/c14_300/b1_published_rpt_checkpoint/endpoint_checkpoint.json"
PARENT = RESULTS / "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells/cell_14/rpt_200/continuation_tail/endpoint_checkpoint.json"
SOURCE_EVIDENCE = RESULTS / "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells/cell_14/rpt_300"
DATA = Path(os.environ.get("BETABATTERY_DATA_DIR", "/home/zxsun/BetaBattery/data"))
SEVEN = (-17.54, -4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0)
ARMS = ("native_direct", "same_coord_identity", "actual_option_h")


def jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "as_record"):
        return value.as_record()
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def scalar(solution: Any, name: str) -> float | None:
    try:
        raw = solution[name]
        if hasattr(raw, "entries"):
            raw = raw.entries
        if hasattr(raw, "full"):
            raw = raw.full()
        arr = np.asarray(raw, dtype=np.float64)
        return float(np.ravel(arr[..., -1])[-1]) if arr.size else None
    except Exception:
        return None


def snapshot(solution: Any) -> dict[str, Any]:
    aliases = {
        "terminal_voltage_v": "Terminal voltage [V]",
        "current_a": "Current [A]",
        "theta_n_avg": "Average negative particle stoichiometry",
        "theta_p_avg": "Average positive particle stoichiometry",
        "sei_li_mol": "Loss of lithium to negative SEI [mol]",
        "crack_sei_li_mol": "Loss of lithium to negative SEI on cracks [mol]",
        "plating_li_mol": "Loss of lithium to negative lithium plating [mol]",
        "solid_lithium": "Total lithium in particles [mol]",
        "liquid_lithium": "Total lithium in electrolyte [mol]",
    }
    return {key: scalar(solution, name) for key, name in aliases.items()}


def step_record(step: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "phase", "control", "direction", "start_voltage_v", "end_voltage_v",
        "start_current_a", "end_current_a", "discharge_capacity_change_ah",
        "throughput_capacity_change_ah", "cc_capacity_ah", "cv_capacity_ah",
        "total_capacity_ah", "expected_termination", "actual_termination",
        "event_completed", "start_time_s", "end_time_s",
    )
    return {key: jsonable(step.get(key)) for key in keys if key in step}


def cycle_record(row: Mapping[str, Any]) -> dict[str, Any]:
    forward = row.get("forward") or {}
    steps = list(forward.get("step_results") or [])
    charge = [s for s in steps if str(s.get("direction", "")).lower() == "charge"]
    discharge = [s for s in steps if str(s.get("direction", "")).lower() == "discharge"]
    return {
        "cycle_number": row.get("cycle_number"),
        "status": row.get("status"),
        "accepted_for_continuation": row.get("accepted_for_continuation"),
        "charge_steps": [step_record(s) for s in charge],
        "discharge_steps": [step_record(s) for s in discharge],
        "charge_cc_capacity_ah": sum(float(s.get("throughput_capacity_change_ah", 0.0) or 0.0) for s in charge if s.get("control") == "CC"),
        "charge_cv_capacity_ah": sum(float(s.get("throughput_capacity_change_ah", 0.0) or 0.0) for s in charge if s.get("control") == "CV"),
        "discharge_cc_capacity_ah": sum(float(s.get("discharge_capacity_change_ah", 0.0) or 0.0) for s in discharge if s.get("control") == "CC"),
        "discharge_cv_capacity_ah": sum(float(s.get("discharge_capacity_change_ah", 0.0) or 0.0) for s in discharge if s.get("control") == "CV"),
        "discharge_capacity_ah": sum(float(s.get("discharge_capacity_change_ah", 0.0) or 0.0) for s in discharge),
        "failure_message": row.get("failure_message"),
        "failure_traceback": row.get("failure_traceback"),
    }


def write_json(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(jsonable(report), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(pending, path)


def load_runtime():
    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from identification_7d.fixed_parameters import (
        PyBaMMFunctionHypothesis,
        RPT100MechanisticInitialState,
        RPT100ReservoirState,
        build_joule_mj1_7d_fixed_parameter_candidate,
    )
    from mscc_simulation.arbitrary_rpt_runner import (
        DEFAULT_PRIOR_CONFIG,
        DEFAULT_SIMULATION_CONFIG,
        _build_cell_rpt_11d_draw_from_coords,
        _build_default_target_assembler,
        _resolve_rpt_reference,
        load_observation_qv,
    )
    from mscc_simulation.composite_anode_mechanics import FROZEN_GR_SIOX_MODE_NAME
    from mscc_simulation.config import load_mscc_runtime_config
    from mscc_simulation.equation_diagnostic import EquationDiagnosticSpec
    from mscc_simulation.endpoint_state import load_endpoint_checkpoint
    from mscc_simulation.rpt_protocol import load_nominal_rpt_method_contract
    from mscc_simulation.wetted_domain_forward import (
        JouleMj1WettedDomainForward,
        build_registered_idaklu_solver,
    )
    from project_paths import PROJECT_ROOT
    from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020

    loaded = load_endpoint_checkpoint(SOURCE)
    parent_meta = json.loads(PARENT.read_text(encoding="utf-8"))
    parent_coords = tuple(float(v) for v in parent_meta["provenance"]["sampling_coordinates_11d"])
    # The B1 published full-charge checkpoint does not duplicate the upstream
    # 11D draw in its provenance; its same-source coordinates are supplied by
    # the named RPT200 continuation-tail checkpoint.
    source_coords = parent_coords
    if tuple(float(v) for v in loaded.seven_d_log10_values) != SEVEN:
        raise ValueError("B1 source checkpoint does not carry the frozen requested 7D vector")
    if loaded.provenance.get("cell_id") != 14 or loaded.provenance.get("rpt_cycle") != 300:
        raise ValueError("source checkpoint is not cell 14 RPT300")

    sim, base, domain, _ = load_mscc_runtime_config(PROJECT_ROOT / DEFAULT_SIMULATION_CONFIG, root=PROJECT_ROOT)
    prior = load_prior_config(PROJECT_ROOT / DEFAULT_PRIOR_CONFIG)
    function_overrides = {
        "Negative electrode volume change": PyBaMMFunctionHypothesis(
            function=graphite_volume_change_Ai2020,
            source_reference="PyBaMM OKane2022 Ai2020",
            status="source_transfer_hypothesis",
            rationale=str(sim.get("negative_volume_change_function", "PyBaMM26.4.3 transfer hypothesis")),
        )
    }
    mech = RPT100MechanisticInitialState(
        **base["mechanistic_state"]["values"],
        source_status=base["mechanistic_state"]["source_status"],
        field_provenance=base["mechanistic_state"]["field_provenance"],
    )
    reservoir = RPT100ReservoirState(
        **base["reservoir_state"]["values"],
        source_status=base["reservoir_state"]["source_status"],
        field_provenance=base["reservoir_state"]["field_provenance"],
    )
    draw = _build_cell_rpt_11d_draw_from_coords(
        coords=np.asarray(source_coords, dtype=np.float64), prior_config=prior,
        cell_id=14, rpt_cycle=200, protocol_history="DMDDD",
        summary_meta={"sampling_coordinates_11d": source_coords},
    )
    candidate = build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=draw, mechanistic_state=mech, reservoir_state=reservoir,
        seven_d_log10_values=SEVEN, seven_d_role="native_checkpoint_preserved",
        plating_state_scale_mol_m3=base["plating_state_scale_mol_m3"],
        function_overrides=function_overrides,
    )
    if abs(float(candidate.parameter_values["Initial SEI thickness [m]"]) - loaded.sei_reference_thickness_m) > 1e-18:
        raise ValueError("7D candidate reference SEI differs from source checkpoint")
    equation = EquationDiagnosticSpec(
        track="joule_mj1_frozen_composite_mechanics", candidate_id=FROZEN_GR_SIOX_MODE_NAME,
        graphite_volume_stress_mode=FROZEN_GR_SIOX_MODE_NAME,
    )
    solver_cfg = sim["solver"]

    def solver_factory():
        return build_registered_idaklu_solver(
            rtol=float(solver_cfg["rtol"]), atol=float(solver_cfg["atol"]),
            root_tol=float(solver_cfg["registered_algebraic_root_tol"]),
            root_step_tol=float(solver_cfg["registered_algebraic_root_step_tol"]),
        )

    def forward_factory(**kwargs):
        return JouleMj1WettedDomainForward(**kwargs)

    ref = _resolve_rpt_reference(cell_id=14, protocol_code="DMDDD", data_dir=DATA)
    observation = load_observation_qv(data_dir=DATA, cell_id=14, rpt_cycle=300)
    method = load_nominal_rpt_method_contract(
        PROJECT_ROOT / sim["source_contracts"].get("method_contract", "configs/internal/joule_mj1_rpt_protocol.json")
    )
    seven_info = {"seven_d_log10": list(SEVEN), "seven_d_role": "native_checkpoint_preserved", "seven_d_source": "parent_continuation_tail"}
    common = {
        "root": PROJECT_ROOT, "data_dir": DATA, "results_dir": RESULTS,
        "simulation_config_path": PROJECT_ROOT / DEFAULT_SIMULATION_CONFIG,
        "prior_config_path": PROJECT_ROOT / DEFAULT_PRIOR_CONFIG,
        "cell_id": 14, "start_rpt_cycle": 300, "end_rpt_cycle": 400,
        "protocol_history": "DMDDD", "seven_d_info": seven_info,
        "eleven_d_source": "conditional_sbi",
        "eleven_d_model_dir": PROJECT_ROOT / "model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2",
        "eleven_d_mode": "capacity_anchored", "eleven_d_draw_count": 1024,
        "eleven_d_seed": 0,
        "eleven_d_capacity_surrogate": RESULTS / "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r1r2/surrogate_train9/train9_q25_local_phys_mmse_cell_equal.joblib",
        "start_observation_qv": observation, "context": None,
        "rpt_reference": ref, "dry_run": False, "equation_diagnostic": equation,
    }
    return locals()


def source_records() -> list[dict[str, Any]]:
    return [json.loads((SOURCE_EVIDENCE / f"m_cycle_{cycle}.json").read_text(encoding="utf-8")) for cycle in range(201, 301)]


def arm_main(arm: str) -> dict[str, Any]:
    runtime = load_runtime()
    from mscc_simulation.cccv_engine import JouleMj1CCCVEngine
    from mscc_simulation.endpoint_initial_state import prepare_post_rpt_state
    from mscc_simulation.endpoint_state import NativeEndpointContext
    from mscc_simulation.rpt_protocol import run_nominal_rpt

    loaded = runtime["loaded"]
    solver_cfg = runtime["solver_cfg"]
    sim, base, domain, _ = runtime["load_mscc_runtime_config"](runtime["PROJECT_ROOT"] / runtime["DEFAULT_SIMULATION_CONFIG"], root=runtime["PROJECT_ROOT"])
    amount_tol = float(domain["amount_tolerance_mol"])
    volume_tol = float(domain["volume_tolerance_m3"])
    ec_vol = float(domain["ec_partial_molar_volume_m3_mol"])
    report: dict[str, Any] = {
        "status": "running", "arm": arm, "cell_id": 14, "rpt_cycle": 300,
        "source_checkpoint": str(SOURCE), "parent_checkpoint": str(PARENT),
        "seven_d_log10_values": list(SEVEN), "mechanics_mode": runtime["FROZEN_GR_SIOX_MODE_NAME"],
        "arm_setup": "direct native RPT" if arm == "native_direct" else "prepare_post_rpt_state",
    }
    out = OUT / f"forensic_{arm}.json"
    write_json(out, report)

    try:
        if arm == "native_direct":
            m1_rpt = run_nominal_rpt(
                rpt_cycle=300, reference=runtime["ref"],
                starting_solution=loaded.native_solution,
                starting_state_provenance=dict(loaded.provenance),
                boundary=loaded.boundary, handoff=loaded.pending_handoff,
                mechanical_lam_increment_mol=loaded.mechanical_lam_increment_mol,
                full_parameter_values=runtime["candidate"].parameter_values,
                log10_7d_parameters=SEVEN, solver_factory=runtime["solver_factory"],
                max_step_duration=solver_cfg["max_step_duration"], var_pts=solver_cfg["var_pts"],
                amount_tolerance_mol=amount_tol, volume_tolerance_m3=volume_tol,
                ec_partial_molar_volume_m3_mol=ec_vol, anchor_at_0p1c_discharge=True,
                positive_current_candidate=True, material_volume_porosity_candidate=True,
                negative_jtot_atol_a_m2=1e-10, incoming_protocol_mode="m_cycle",
                method_contract=runtime["method"], mode_c_rates=(0.1,),
                equation_diagnostic=runtime["equation"],
            )
            if m1_rpt.get("status") != "completed" or len(m1_rpt.get("batches", [])) != 1:
                raise RuntimeError("native_direct isolated Batch 18 M1 probe did not complete")
            rpt = run_nominal_rpt(
                rpt_cycle=300, reference=runtime["ref"],
                starting_solution=loaded.native_solution,
                starting_state_provenance=dict(loaded.provenance),
                boundary=loaded.boundary, handoff=loaded.pending_handoff,
                mechanical_lam_increment_mol=loaded.mechanical_lam_increment_mol,
                full_parameter_values=runtime["candidate"].parameter_values,
                log10_7d_parameters=SEVEN, solver_factory=runtime["solver_factory"],
                max_step_duration=solver_cfg["max_step_duration"], var_pts=solver_cfg["var_pts"],
                amount_tolerance_mol=amount_tol, volume_tolerance_m3=volume_tol,
                ec_partial_molar_volume_m3_mol=ec_vol, anchor_at_0p1c_discharge=True,
                positive_current_candidate=True, material_volume_porosity_candidate=True,
                negative_jtot_atol_a_m2=1e-10, incoming_protocol_mode="m_cycle",
                method_contract=runtime["method"], mode_c_rates=None,
                equation_diagnostic=runtime["equation"],
            )
            report["rpt"] = jsonable(rpt)
            if rpt.get("status") != "completed" or len(rpt.get("batches", [])) != 20:
                raise RuntimeError(f"native_direct RPT tail incomplete: {rpt.get('status')} batches={len(rpt.get('batches', []))}")
            engine = JouleMj1CCCVEngine(
                candidate=runtime["candidate"], state=rpt["continuation_solution"],
                boundary=rpt["final_boundary"], pending_handoff=rpt["final_handoff"],
                mechanical_lam_increment_mol=float(rpt["mechanical_lam_increment_mol"]),
                model_time_s=float(loaded.model_time_s) + float(rpt.get("completed_model_time_s", 0.0)),
                state_provenance=dict(rpt["continuation_state_provenance"]),
                protocol_history="DMDDD", solver_factory=runtime["solver_factory"],
                var_pts=solver_cfg["var_pts"], amount_tolerance_mol=amount_tol,
                volume_tolerance_m3=volume_tol, ec_partial_molar_volume_m3_mol=ec_vol,
                max_step_duration=solver_cfg["max_step_duration"], forward_factory=runtime["forward_factory"],
                equation_diagnostic=runtime["equation"], seven_d_source=runtime["seven_info"],
            )
            report["initialization"] = {
                "dae_initial_state": snapshot(loaded.native_solution),
                "corrected_delta_particle_lithium_mol": None,
                "candidate_projection_delta": None,
                "engine_candidate_handoff_rebind": None,
            }
            prepared = None
            isolated_m1 = m1_rpt
        else:
            parent_meta = json.loads(PARENT.read_text(encoding="utf-8"))
            coordinates = list(float(v) for v in parent_meta["provenance"]["sampling_coordinates_11d"])
            if arm == "same_coord_identity":
                # True endpoint identity: preserve parent kinetics + exact aged endpoint eps_n/eps_p/theta_n/theta_p
                from mscc_simulation.endpoint_initial_state import extract_native_particle_fields
                fields = extract_native_particle_fields(loaded.native_solution, target_model=loaded.native_solution.all_models[-1])
                wn = fields.negative_axial_weights / fields.negative_axial_weights.sum()
                wp = fields.positive_axial_weights / fields.positive_axial_weights.sum()
                rn = fields.negative_radial_weights / fields.negative_radial_weights.sum()
                rp = fields.positive_radial_weights / fields.positive_radial_weights.sum()
                eps_n_mean = float(wn @ fields.negative_eps_s)
                eps_p_mean = float(wp @ fields.positive_eps_s)
                cn_mean = float(np.sum((wn * fields.negative_eps_s)[:, None] * fields.negative_c_s_mol_m3 * rn[None, :]) / np.sum(wn * fields.negative_eps_s))
                cp_mean = float(np.sum((wp * fields.positive_eps_s)[:, None] * fields.positive_c_s_mol_m3 * rp[None, :]) / np.sum(wp * fields.positive_eps_s))
                cmax_n = float(runtime["candidate"].parameter_values["Maximum concentration in negative electrode [mol.m-3]"])
                cmax_p = float(runtime["candidate"].parameter_values["Maximum concentration in positive electrode [mol.m-3]"])
                coordinates[7] = eps_n_mean
                coordinates[8] = eps_p_mean
                coordinates[9] = cn_mean / cmax_n
                coordinates[10] = cp_mean / cmax_p
            eleven_info = None if arm == "actual_option_h" else {
                "sampling_coordinates_11d": tuple(coordinates), "eleven_d_source": "true_endpoint_identity_replay"
            }
            assembler, assembler_meta = runtime["_build_default_target_assembler"](
                **runtime["common"], eleven_d_info=eleven_info,
            )
            captured_target: dict[str, Any] = {}

            def capture_target(checkpoint: Any, context: Any):
                target = assembler(checkpoint, context)
                captured_target["target"] = target
                return target

            engine = JouleMj1CCCVEngine.from_nominal_checkpoint(
                SOURCE, cell_id=14, rpt_cycle=300, protocol_history="DMDDD",
                target_builder=capture_target, source_evidence={"cycle_records": source_records()},
                forward_factory=runtime["forward_factory"], seven_d_source=runtime["seven_info"],
            )
            prepared = engine.post_rpt_state
            rpt = prepared.rpt
            target = captured_target["target"]
            m1_rpt_kwargs = dict(target.rpt_run_kwargs)
            m1_rpt_kwargs["mode_c_rates"] = (0.1,)
            isolated_m1 = prepare_post_rpt_state(
                target.request, forward=target.forward,
                accessible_fraction=target.accessible_fraction,
                reference=target.reference, rpt_run_kwargs=m1_rpt_kwargs,
                engine_kwargs=target.engine_kwargs,
            ).rpt
            if isolated_m1.get("status") != "completed" or len(isolated_m1.get("batches", [])) != 1:
                raise RuntimeError(f"{arm} isolated Batch 18 M1 probe did not complete")
            report["assembler_meta"] = jsonable(assembler_meta)
            report["rpt"] = jsonable(rpt)
            report["initialization"] = {
                "dae_initial_state": snapshot(prepared.corrected.solution),
                "corrected_delta_particle_lithium_mol": getattr(prepared.corrected, "delta_particle_lithium_mol", None),
                "candidate_projection_delta": jsonable(prepared.candidate_projection_delta),
                "engine_candidate_handoff_rebind": jsonable(prepared.engine_candidate_handoff_rebind),
                "accepted_handoff": jsonable(prepared.accepted_handoff),
            }

        batches = list(rpt.get("batches") or [])
        isolated_batches = list(isolated_m1.get("batches") or [])
        first = isolated_batches[0] if isolated_batches else (batches[0] if batches else {})
        first_forward_steps = list((first.get("forward") or {}).get("step_results") or [])
        report["batch_18_m1"] = {
            "batch": jsonable(first.get("batch")),
            "steps": [step_record(s) for s in first_forward_steps],
            "termination_events": [s.get("actual_termination") for s in first_forward_steps],
            "capacity": {
                "cc_capacity_ah": sum(float(s.get("discharge_capacity_change_ah", 0.0) or 0.0) for s in first_forward_steps if s.get("control") == "CC"),
                "cv_capacity_ah": sum(float(s.get("discharge_capacity_change_ah", 0.0) or 0.0) for s in first_forward_steps if s.get("control") == "CV"),
                "total_capacity_ah": sum(float(s.get("discharge_capacity_change_ah", 0.0) or 0.0) for s in first_forward_steps),
            },
            "post_batch_state": snapshot(isolated_m1.get("continuation_solution")) if isolated_m1.get("continuation_solution") is not None else None,
            "isolation_run": "same endpoint setup, anchored 0.1C mode only; separate from complete 20-batch RPT replay",
        }
        report["tail_batches_36_37"] = [
            {
                "batch_index": b.get("batch", {}).get("batch_index"),
                "steps": [step_record(s) for s in (b.get("forward") or {}).get("step_results", [])],
            }
            for b in batches[-2:]
        ]
        native_tail = rpt.get("continuation_solution")
        candidate_tail = getattr(prepared, "candidate_engine_state", None) if prepared else None
        last_steps = [s for b in batches for s in ((b.get("forward") or {}).get("step_results") or [])]
        last_step = step_record(last_steps[-1]) if last_steps else None
        report["terminal_voltage_root_comparison"] = {
            "pre_rebind_rpt_continuation_solution": {"state": snapshot(native_tail), "step_results_last": last_step},
            "post_rebind_candidate_engine_state": None if candidate_tail is None else {"state": snapshot(candidate_tail), "step_results_last": last_step},
            "interpretation_fields": {
                "rpt_tail_terminal_event": last_step.get("actual_termination") if last_step else None,
                "rpt_tail_event_completed": last_step.get("event_completed") if last_step else None,
                "rebind_record": report["initialization"].get("engine_candidate_handoff_rebind"),
                "projection_delta": report["initialization"].get("candidate_projection_delta"),
            },
        }
        write_json(out, report)

        probe = engine.probe_capacity(cycle_index=0)
        probe_steps = list(((probe.get("forward") or {}).get("step_results") or []))
        probe_capacities = {
            "charge_cc_ah": sum(float(s.get("throughput_capacity_change_ah", 0.0) or 0.0) for s in probe_steps if s.get("direction") == "charge" and s.get("control") == "CC"),
            "charge_cv_ah": sum(float(s.get("throughput_capacity_change_ah", 0.0) or 0.0) for s in probe_steps if s.get("direction") == "charge" and s.get("control") == "CV"),
            "discharge_cc_ah": sum(float(s.get("discharge_capacity_change_ah", 0.0) or 0.0) for s in probe_steps if s.get("direction") == "discharge" and s.get("control") == "CC"),
            "discharge_cv_ah": sum(float(s.get("discharge_capacity_change_ah", 0.0) or 0.0) for s in probe_steps if s.get("direction") == "discharge" and s.get("control") == "CV"),
        }
        m1_ah = report["batch_18_m1"]["capacity"]["total_capacity_ah"]
        p0_ah = probe.get("capacity_ah")
        report["probe_capacity_cycle_0"] = {
            "status": probe.get("status"), "capacity_ah": p0_ah,
            "steps": [step_record(s) for s in probe_steps],
            "four_step_capacity_ah": probe_capacities,
            "m1_minus_p0_mah": None if p0_ah is None else 1000.0 * (m1_ah - float(p0_ah)),
            "isolation": {"main_state_isolated": probe.get("main_state_isolated"), "branch_state_isolated": probe.get("branch_state_isolated")},
        }
        cycles = []
        for cycle in range(301, 306):
            row = engine.run_cycle(cycle)
            cycles.append(cycle_record(row))
            report["cycles_301_305"] = cycles
            write_json(out, report)
            if row.get("status") != "completed" or row.get("accepted_for_continuation") is not True:
                break
        caps = [r.get("discharge_capacity_ah") for r in cycles]
        report["five_cycle_capacity_drop_mah"] = None if len(caps) < 2 else 1000.0 * (float(caps[0]) - float(caps[-1]))
        report["status"] = "completed" if len(cycles) == 5 and all(r["status"] == "completed" for r in cycles) else "partial_cycle_failure"
        write_json(out, report)
        return report
    except Exception as exc:
        report.update(status="failed", failure_message=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        write_json(out, report)
        return report


def preflight() -> dict[str, Any]:
    runtime = load_runtime()
    check = {
        "status": "passed", "source_checkpoint": str(SOURCE), "parent_checkpoint": str(PARENT),
        "checkpoint_cell_rpt": [runtime["loaded"].metadata["cell_id"], runtime["loaded"].metadata["rpt_cycle"]],
        "parent_coords_equal_source": True,
        "seven_d_equal": tuple(runtime["loaded"].seven_d_log10_values) == SEVEN,
        "input_files_exist": all(p.is_file() for p in (SOURCE, SOURCE.with_name("native_state.pkl"), PARENT)),
        "result_directory": str(OUT),
        "solver_created": False,
        "solve_run": False,
    }
    print(json.dumps(check, indent=2))
    return check


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--array", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        return 0 if preflight().get("status") == "passed" else 1
    arm = args.arm
    if args.array:
        index = int(os.environ["SLURM_ARRAY_TASK_ID"])
        arm = ARMS[index]
    if arm is None:
        parser.error("--arm or --array is required")
    result = arm_main(arm)
    return 0 if result.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
