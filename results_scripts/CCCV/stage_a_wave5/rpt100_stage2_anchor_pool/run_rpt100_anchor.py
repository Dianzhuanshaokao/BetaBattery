#!/usr/bin/env python3
"""Run one pure-dev RPT100->200 7D anchor trajectory from a verified native RPT100 continuation_tail checkpoint."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/home/zxsun/BetaBattery")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
from cccv_simulation.composite_anode_mechanics import FROZEN_GR_SIOX_MODE_NAME
from cccv_simulation.config import load_p2d_runtime_config
from cccv_simulation.endpoint_state import NativeEndpointContext, load_endpoint_checkpoint
from identification_11d.endpoint_sbi import (
    EndpointRPTCondition,
    build_endpoint_state_mapping_request,
)
from cccv_simulation.endpoint_target import (
    DEFAULT_PRIOR_CONFIG,
    DEFAULT_SIMULATION_CONFIG,
    _build_cell_rpt_11d_draw_from_coords,
    _resolve_rpt_reference,
    load_observation_qv,
)
from cccv_simulation.equation_diagnostic import EquationDiagnosticSpec
from cccv_simulation.rpt_protocol import load_nominal_rpt_method_contract
from cccv_simulation.wetted_domain_forward import build_registered_idaklu_solver
from data_processing.mj1_raw_qv import load_config as load_prior_config
from identification_7d.fixed_parameters import (
    PyBaMMFunctionHypothesis,
    RPT100MechanisticInitialState,
    RPT100ReservoirState,
    build_endpoint_fixed_parameter_candidate,
    build_joule_mj1_7d_fixed_parameter_candidate,
)
from scripts import joule_mj1_cccv_interval as cli

FIXED_TAIL_6D = (-4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0)


def main() -> None:
    manifest_path = Path(sys.argv[1]).resolve()
    task_index = int(sys.argv[2])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    split = json.loads((ROOT / "configs/internal/sbi_0p1c_real_split.json").read_text(encoding="utf-8"))["cell_ids"]
    dev_set = {int(c) for c in split["development"]}
    val_set = {int(c) for c in split["validation"]}
    test_set = {int(c) for c in split["test"]}

    task = manifest["tasks"][task_index]
    cell_id = int(task["cell_id"])
    assert cell_id in dev_set and cell_id not in val_set and cell_id not in test_set, (
        f"Refusing non-development cell: {cell_id}"
    )
    d_sei = float(task["d_sei_log10"])
    anchor_index = int(task["anchor_index"])
    ckpt_path = Path(task["checkpoint_path"]).resolve()
    out_dir = Path(task["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=False)

    t0 = time.perf_counter()
    ck = load_endpoint_checkpoint(ckpt_path)
    prov = dict(ck.provenance)
    protocol_history = str(prov["protocol_code"])
    assert prov.get("cell_id") == cell_id and prov.get("rpt_cycle") == 100
    assert prov.get("completed_event") == "rpt100_two_mode_protocol_complete"
    assert prov.get("full_rpt_protocol_complete") is True
    assert prov.get("next_m_cycle") == 101
    assert prov.get("scope") == "conditioned_rpt100_tail"

    coords_11d = np.asarray(prov["sampling_coordinates_11d"], dtype=np.float64)
    prior_cfg = load_prior_config(ROOT / DEFAULT_PRIOR_CONFIG)
    sim_cfg, base_cfg, domain_cfg, _ = load_p2d_runtime_config(ROOT / DEFAULT_SIMULATION_CONFIG)
    solver_cfg = dict(sim_cfg["solver"])
    method_contract = load_nominal_rpt_method_contract(
        ROOT / sim_cfg["source_contracts"].get("method_contract", "configs/internal/joule_mj1_rpt_protocol.json")
    )

    mech_state = RPT100MechanisticInitialState(
        **base_cfg["mechanistic_state"]["values"],
        source_status=base_cfg["mechanistic_state"]["source_status"],
        field_provenance=base_cfg["mechanistic_state"]["field_provenance"],
    )
    res_state = RPT100ReservoirState(
        **base_cfg["reservoir_state"]["values"],
        source_status=base_cfg["reservoir_state"]["source_status"],
        field_provenance=base_cfg["reservoir_state"]["field_provenance"],
    )
    eleven_d_draw = _build_cell_rpt_11d_draw_from_coords(
        coords=coords_11d,
        prior_config=prior_cfg,
        cell_id=cell_id,
        rpt_cycle=100,
        protocol_history=protocol_history,
        summary_meta={"eleven_d_source": "p1_02_rpt100_capacity_bisected"},
    )
    from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020

    function_overrides = {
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
    seven_d_tuple = (d_sei, *FIXED_TAIL_6D)
    base_candidate = build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=eleven_d_draw,
        mechanistic_state=mech_state,
        reservoir_state=res_state,
        seven_d_log10_values=tuple(float(v) for v in ck.seven_d_log10_values),
        seven_d_role="native_checkpoint_preserved",
        plating_state_scale_mol_m3=base_cfg["plating_state_scale_mol_m3"],
        function_overrides=function_overrides,
    )
    data_dir = ROOT / "data"
    start_obs_qv = load_observation_qv(data_dir=data_dir, cell_id=cell_id, rpt_cycle=100)
    ctx = NativeEndpointContext.from_rpt_checkpoint(ck)
    req = build_endpoint_state_mapping_request(
        EndpointRPTCondition(observation_qv=start_obs_qv, native_context=ctx),
        coords_11d,
        prior_config=prior_cfg,
    )
    candidate = build_endpoint_fixed_parameter_candidate(
        source_parameter_values=base_candidate.parameter_values,
        sampling_parameter_names=tuple(req.sampling_parameter_names),
        physical_parameters_by_name=dict(req.physical_parameters_by_name),
        seven_d_log10_values=seven_d_tuple,
        seven_d_role="explicit_prior_draw",
        sei_reference_thickness_m=float(ck.sei_reference_thickness_m),
    )

    def solver_factory():
        return build_registered_idaklu_solver(
            rtol=float(solver_cfg["rtol"]),
            atol=float(solver_cfg["atol"]),
            root_tol=float(solver_cfg["registered_algebraic_root_tol"]),
            root_step_tol=float(solver_cfg["registered_algebraic_root_step_tol"]),
        )

    eq_diag = EquationDiagnosticSpec(
        track="joule_mj1_frozen_composite_mechanics",
        candidate_id=FROZEN_GR_SIOX_MODE_NAME,
        graphite_volume_stress_mode=FROZEN_GR_SIOX_MODE_NAME,
    )
    reference = _resolve_rpt_reference(
        cell_id=cell_id,
        protocol_code=protocol_history,
        data_dir=data_dir,
        rpt_reference=None,
    )
    end_obs_qv = load_observation_qv(data_dir=data_dir, cell_id=cell_id, rpt_cycle=200)

    engine = JouleMj1CCCVEngine(
        candidate=candidate,
        state=ck.native_solution,
        boundary=ck.boundary,
        pending_handoff=ck.pending_handoff,
        mechanical_lam_increment_mol=float(ck.mechanical_lam_increment_mol),
        model_time_s=float(ck.model_time_s),
        state_provenance=prov,
        protocol_history=protocol_history,
        solver_factory=solver_factory,
        var_pts=solver_cfg["var_pts"],
        amount_tolerance_mol=float(domain_cfg["amount_tolerance_mol"]),
        volume_tolerance_m3=float(domain_cfg["volume_tolerance_m3"]),
        ec_partial_molar_volume_m3_mol=float(domain_cfg["ec_partial_molar_volume_m3_mol"]),
        max_step_duration=solver_cfg["max_step_duration"],
        equation_diagnostic=eq_diag,
        seven_d_source={
            "seven_d_mode": "explicit_rpt100_anchor",
            "anchor_index": anchor_index,
            "d_sei_log10": d_sei,
            "seven_d_log10": list(seven_d_tuple),
            "parameter_truth_available": False,
            "verdict_emitted": False,
        },
    )

    report = engine.run_cycles(
        max_cycles=100,
        end_rpt_cycle=200,
        probe_every=1,
        run_terminal_rpt=False,
        full_two_mode_rpt=False,
        rpt_reference=reference,
        rpt_method_contract=method_contract,
        end_observation_qv=None,
        checkpoint_dir=None,
    )
    assert report.get("status") == "completed" and report.get("completed_cycles") == 100
    terminal, _ = engine.run_terminal_rpt(
        rpt_cycle=200,
        reference=reference,
        method_contract=method_contract,
        observation_qv=end_obs_qv,
        full_two_mode=True,
        checkpoint_dir=None,
    )
    report["terminal_rpt"] = terminal
    if terminal.get("status") != "completed":
        (out_dir / "cccv_interval_report.json").write_text(json.dumps(report, default=str) + "\n", encoding="utf-8")
        raise RuntimeError(f"terminal RPT failed: {terminal.get('status')} | {terminal.get('failure_message')}")
    tol_mol = float(domain_cfg["amount_tolerance_mol"])
    tol_vol = float(domain_cfg["volume_tolerance_m3"])
    report["conservation_tolerances"] = {"lithium_mol": tol_mol, "pore_volume_m3": tol_vol}
    report["start_rpt_cycle"] = 100
    report["end_rpt_cycle"] = 200
    m2 = cli._raw_m2(report, 100)
    cont_ok = bool(
        cli._continuous_conservation_pass(
            report, lithium_tolerance_mol=tol_mol, volume_tolerance_m3=tol_vol
        )
    )

    # Extract anchor summary telemetry
    probes = {
        int(p["cycle_index"]): float(p["capacity_ah"])
        for p in (report.get("capacity_probes") or [])
        if isinstance(p, dict) and p.get("status") == "completed" and cli._finite_number(p.get("capacity_ah"))
    }
    obs100 = json.loads((data_dir / f"LG_MJ1/observations/cell_{cell_id}/rpt_100/report.json").read_text(encoding="utf-8"))
    obs200 = json.loads((data_dir / f"LG_MJ1/observations/cell_{cell_id}/rpt_200/report.json").read_text(encoding="utf-8"))
    q100_obs = float(obs100["endpoint_capacity_ah"])
    q200_obs = float(obs200["endpoint_capacity_ah"])
    rpt100_res = float(prov["rpt100_capacity_bisection_residual_ah"])
    q100_sim = q100_obs + rpt100_res
    q200_sim = float(terminal["q_pred_end_ah"])

    p0 = probes[0]
    p20 = probes[20]
    p100 = probes[100]
    b0_ah = p0 - q100_sim
    dq_sim_ah = q200_sim - q100_sim
    dq_obs_ah = q200_obs - q100_obs
    dq_probe_0_100 = p100 - p0
    dq_probe_0_20 = p20 - p0
    alpha_20_raw = (p100 - p20) / dq_probe_0_100 if abs(dq_probe_0_100) > 1e-12 else None
    alpha_20_net = (q200_sim - p20) / (q200_sim - p0) if abs(q200_sim - p0) > 1e-12 else None

    cycles = report.get("cycle_records") or []
    li_res = [abs(float(c["whole_cell_lithium_balance_residual_mol"])) for c in cycles if cli._finite_number(c.get("whole_cell_lithium_balance_residual_mol"))]
    vol_res = [
        abs(float(c["boundary_update"]["diagnostics"]["physical_pore_volume_conservation_residual_m3"]))
        for c in cycles
        if isinstance(c.get("boundary_update"), dict)
        and isinstance(c["boundary_update"].get("diagnostics"), dict)
        and cli._finite_number(c["boundary_update"]["diagnostics"].get("physical_pore_volume_conservation_residual_m3"))
    ]
    mean_log10_sei = float(np.mean(np.log10(np.asarray(ck.native_solution["Negative SEI thickness [m]"].entries, dtype=np.float64)[..., -1].reshape(-1))))

    summary_rec: dict[str, Any] = {
        "status": "completed" if terminal.get("status") == "completed" else "terminal_rpt_failed",
        "cell_id": cell_id,
        "start_rpt_cycle": 100,
        "end_rpt_cycle": 200,
        "protocol_history": protocol_history,
        "protocol_code": protocol_history[1],
        "anchor_index": anchor_index,
        "d_sei_log10": d_sei,
        "seven_d_log10": list(seven_d_tuple),
        "checkpoint_path": str(ckpt_path),
        "mean_log10_neg_sei_m": mean_log10_sei,
        "sei_reference_thickness_m": float(ck.sei_reference_thickness_m),
        "accessible_fraction_start": float(ck.boundary.accessible_fraction),
        "q_rpt100_obs_ah": q100_obs,
        "q_rpt100_sim_ah": q100_sim,
        "rpt100_e0_mAh": rpt100_res * 1000.0,
        "q_rpt200_obs_ah": q200_obs,
        "q_terminal_rpt200_ah": q200_sim,
        "delta_q_sim_ah": dq_sim_ah,
        "delta_q_obs_ah": dq_obs_ah,
        "p0_ah": p0,
        "p20_ah": p20,
        "p100_ah": p100,
        "b0_ah": b0_ah,
        "b100_ah": q200_sim - p100,
        "dq_probe_0_20_ah": dq_probe_0_20,
        "dq_probe_0_100_ah": dq_probe_0_100,
        "alpha_20_raw": alpha_20_raw,
        "alpha_20_net": alpha_20_net,
        "m2": m2,
        "continuous_conservation_checks_passed": cont_ok,
        "cycle_count": len(cycles),
        "max_li_residual_mol": max(li_res) if li_res else None,
        "max_pore_volume_residual_m3": max(vol_res) if vol_res else None,
        "wetted_fraction_min": report.get("wetted_fraction_min"),
        "wall_time_s": time.perf_counter() - t0,
        "dev_cells_only": True,
        "validation_cells_read": 0,
        "test_cells_read": 0,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
        "release_ready": False,
    }
    (out_dir / "rpt100_anchor_summary.json").write_text(json.dumps(summary_rec, indent=2) + "\n", encoding="utf-8")
    (out_dir / "cccv_interval_report.json").write_text(json.dumps(report, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: summary_rec[k] for k in ("status", "cell_id", "protocol_code", "anchor_index", "d_sei_log10", "delta_q_sim_ah", "delta_q_obs_ah", "b0_ah", "alpha_20_net", "continuous_conservation_checks_passed", "wall_time_s")}))


if __name__ == "__main__":
    main()
