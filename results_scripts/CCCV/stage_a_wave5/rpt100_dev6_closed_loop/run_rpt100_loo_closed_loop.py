#!/usr/bin/env python3
"""Run one strict Leave-One-Cell-Out RPT100->200 closed-loop verification (K=0 open-loop or K=20 online causal)."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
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
from identification_11d.endpoint_sbi import (
    EndpointRPTCondition,
    build_endpoint_state_mapping_request,
)
from identification_7d.cccv_interval_model import (
    extract_cccv_7de_rpt100_features,
    load_cccv_interval_7d_model,
)
from identification_7d.fixed_parameters import (
    PyBaMMFunctionHypothesis,
    RPT100MechanisticInitialState,
    RPT100ReservoirState,
    build_endpoint_fixed_parameter_candidate,
    build_joule_mj1_7d_fixed_parameter_candidate,
)
from identification_7d.prior import apply_li2025_7d_parameters
from scripts import joule_mj1_cccv_interval as cli

FIXED_TAIL_6D = (-4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0)
ANCHORS = (-18.25, -17.85, -17.45, -17.00)
D_LO, D_HI = ANCHORS[0], ANCHORS[-1]
MAX_DOWNWARD_DEX_PER_CYCLE = 0.12


def _cubic_design_row(u: float, proto: str, q_start: float) -> list[float]:
    is_d = 1.0 if proto == "D" else 0.0
    is_h = 1.0 if proto == "H" else 0.0
    return [1.0, is_d, is_h, q_start, u, u * is_d, u * is_h, u * u, u * u * is_d, u * u * is_h, u * u * u]


def _fit_loo_rpt100_stage2(pool_manifest_path: Path, holdout_cell_id: int) -> tuple[np.ndarray, float]:
    """Fit RPT100 Stage-2 cubic_u polynomial and alpha_20_net STRICTLY on the 5 non-holdout dev cells."""
    pm = json.loads(pool_manifest_path.read_text(encoding="utf-8"))
    tr = []
    for t in pm["tasks"]:
        cid = int(t["cell_id"])
        if cid == holdout_cell_id:
            continue
        rec = json.loads((Path(t["output_dir"]) / "rpt100_anchor_summary.json").read_text(encoding="utf-8"))
        assert int(rec["cell_id"]) == cid and rec.get("dev_cells_only") is True
        tr.append(rec)
    assert len(tr) == 20, f"Expected 20 LOO training anchor runs, got {len(tr)}"
    X = np.asarray([
        _cubic_design_row((float(r["d_sei_log10"]) - D_LO) / (D_HI - D_LO), str(r["protocol_code"]), float(r["q_rpt100_sim_ah"]))
        for r in tr
    ], dtype=np.float64)
    y = np.asarray([float(r["delta_q_sim_ah"]) for r in tr], dtype=np.float64)
    lam = 1e-8
    reg = np.eye(X.shape[1], dtype=np.float64) * lam
    reg[0, 0] = 0.0
    w = np.linalg.solve(X.T @ X + reg, X.T @ y)
    alpha_20_net = float(statistics.mean(float(r["alpha_20_net"]) for r in tr))
    return w, alpha_20_net


def _eval_cubic(w: np.ndarray, u: float, proto: str, q_start: float) -> float:
    return float(np.dot(w, _cubic_design_row(u, proto, q_start)))


def _invert_cubic(w: np.ndarray, target_dq_ah: float, proto: str, q_start: float) -> tuple[float, float, bool]:
    """Invert strictly decreasing cubic_u(u) on u in [0, 1] -> log10(D_sei) in [-18.25, -17.00]."""
    y0 = _eval_cubic(w, 0.0, proto, q_start)
    y1 = _eval_cubic(w, 1.0, proto, q_start)
    assert y1 < y0, f"Non-decreasing Stage-2 cubic: y0={y0}, y1={y1}"
    if target_dq_ah >= y0:
        return D_LO, 0.0, True
    if target_dq_ah <= y1:
        return D_HI, 1.0, True
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _eval_cubic(w, mid, proto, q_start) > target_dq_ah:
            lo = mid
        else:
            hi = mid
    u = 0.5 * (lo + hi)
    return D_LO + u * (D_HI - D_LO), u, False


def _build_ramp(d0: float, d20: float) -> list[list[float]]:
    if d20 >= d0:
        return [[21, float(d20)]]
    drop = d0 - d20
    steps = max(1, int(math.ceil(drop / MAX_DOWNWARD_DEX_PER_CYCLE)))
    return [[21 + i, float(d0 - drop * (i + 1) / steps)] for i in range(steps)]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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
    assert cell_id in dev_set and cell_id not in val_set and cell_id not in test_set
    arm = str(task["arm"])
    assert arm in ("open_loop_k0", "online_causal_cycle_20")
    ckpt_path = Path(task["checkpoint_path"]).resolve()
    model_path = Path(task["seven_d_model_dir"]).resolve() / "joule_mj1_cccv_interval_model.json"
    assert _sha256(model_path) == task["seven_d_model_sha256"]
    out_dir = Path(task["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=False)

    t0 = time.perf_counter()
    ck = load_endpoint_checkpoint(ckpt_path)
    prov = dict(ck.provenance)
    protocol_history = str(prov["protocol_code"])
    seg2_proto = protocol_history[1]
    data_dir = ROOT / "data"

    # Strict LOO Stage-1 (other 55 dev cells) + Strict LOO Stage-2 (other 5 P1 dev cells)
    model_7de = load_cccv_interval_7d_model(model_path)
    obs100 = json.loads((data_dir / f"LG_MJ1/observations/cell_{cell_id}/rpt_100/report.json").read_text(encoding="utf-8"))
    obs200 = json.loads((data_dir / f"LG_MJ1/observations/cell_{cell_id}/rpt_200/report.json").read_text(encoding="utf-8"))
    q100_obs = float(obs100["endpoint_capacity_ah"])
    q200_obs = float(obs200["endpoint_capacity_ah"])
    m1_e0_ah = float(prov["rpt100_capacity_bisection_residual_ah"])
    q100_sim = q100_obs + m1_e0_ah

    f0 = extract_cccv_7de_rpt100_features(cell_id=cell_id, data_dir=data_dir, horizon_k=0)
    pred_dq_obs_k0 = float(model_7de.predict_rpt100_stage1_delta_q_obs_ah(f0, horizon_k=0))
    target_dq_sim_k0 = pred_dq_obs_k0 - m1_e0_ah

    w_s2, alpha_20_loo = _fit_loo_rpt100_stage2(Path(manifest["anchor_pool_manifest_path"]), cell_id)
    d_sei_k0, u_k0, sat_k0 = _invert_cubic(w_s2, target_dq_sim_k0, seg2_proto, q100_sim)
    assert D_LO <= d_sei_k0 <= D_HI, f"Out of registered Li2025 bounds: {d_sei_k0}"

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
    seven_d_k0 = (d_sei_k0, *FIXED_TAIL_6D)
    base_candidate = build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=eleven_d_draw,
        mechanistic_state=mech_state,
        reservoir_state=res_state,
        seven_d_log10_values=tuple(float(v) for v in ck.seven_d_log10_values),
        seven_d_role="native_checkpoint_preserved",
        plating_state_scale_mol_m3=base_cfg["plating_state_scale_mol_m3"],
        function_overrides=function_overrides,
    )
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
        seven_d_log10_values=seven_d_k0,
        seven_d_role="holdout_frozen_prediction_draw",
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
    )

    assim_telemetry: dict[str, Any] = {
        "assimilation_mode": arm,
        "assimilation_cycle_k": 20 if arm == "online_causal_cycle_20" else 0,
        "max_observed_retention_cycle": 120 if arm == "online_causal_cycle_20" else 100,
        "d_sei_k0_log10": d_sei_k0,
        "u_k0": u_k0,
        "sat_k0": sat_k0,
        "pred_dq_obs_k0_ah": pred_dq_obs_k0,
        "alpha_20_loo": alpha_20_loo,
    }
    schedule_by_cycle: dict[int, float] = {}
    updater = None
    if arm == "online_causal_cycle_20":
        def _updater(live_engine: Any, cycle_index: int, latest_probe: Any, probes: list[Any]) -> Any:
            if cycle_index == 20:
                p0 = [p for p in probes if int(p["cycle_index"]) == 0][0]
                p20 = latest_probe
                p0_ah = float(p0["capacity_ah"])
                p20_ah = float(p20["capacity_ah"])
                b0_ah = p0_ah - q100_sim
                f20 = extract_cccv_7de_rpt100_features(cell_id=cell_id, data_dir=data_dir, horizon_k=20)
                pred_dq_obs_k20 = float(model_7de.predict_rpt100_stage1_delta_q_obs_ah(f20, horizon_k=20))
                target_total_k20 = pred_dq_obs_k20 - m1_e0_ah
                target_rem = target_total_k20 - (p20_ah - q100_sim)
                target_cubic = b0_ah + target_rem / alpha_20_loo
                d20, u20, sat20 = _invert_cubic(w_s2, target_cubic, seg2_proto, q100_sim)
                sched = _build_ramp(d_sei_k0, d20)
                for cyc, val in sched:
                    schedule_by_cycle[int(cyc)] = float(val)
                assim_telemetry.update({
                    "b0_ah": b0_ah,
                    "p0_ah": p0_ah,
                    "p20_ah": p20_ah,
                    "pred_dq_obs_k20_ah": pred_dq_obs_k20,
                    "target_cubic_rpt_ah": target_cubic,
                    "d_sei_k20_log10": d20,
                    "u_k20": u20,
                    "sat_k20": sat20,
                    "d_sei_ramp_schedule": sched,
                    "outside_registered_li2025_prior": bool(max(d_sei_k0, d20) > -17.0),
                })
            next_c = cycle_index + 1
            if next_c not in schedule_by_cycle:
                return None
            new_d = schedule_by_cycle[next_c]
            new_vec = (new_d, *live_engine.log10_7d_parameters[1:])
            live_engine.parameter_values = apply_li2025_7d_parameters(
                live_engine.parameter_values, new_vec, allow_outside_registered_prior=False
            )
            live_engine.log10_7d_parameters = new_vec
            return {"status": "updated_for_next_cycle", "parameter_update_applies_at_cycle": next_c, "log10_d_sei": new_d}
        updater = _updater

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
        cycle_parameter_updater=updater,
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
    assert terminal.get("status") == "completed", terminal.get("failure_message")
    report["terminal_rpt"] = terminal
    tol_mol = float(domain_cfg["amount_tolerance_mol"])
    tol_vol = float(domain_cfg["volume_tolerance_m3"])
    report["conservation_tolerances"] = {"lithium_mol": tol_mol, "pore_volume_m3": tol_vol}
    report["start_rpt_cycle"] = 100
    report["end_rpt_cycle"] = 200
    m2 = cli._raw_m2(report, 100)
    cont_ok = bool(cli._continuous_conservation_pass(report, lithium_tolerance_mol=tol_mol, volume_tolerance_m3=tol_vol))

    probes = {
        int(p["cycle_index"]): float(p["capacity_ah"])
        for p in (report.get("capacity_probes") or [])
        if isinstance(p, dict) and p.get("status") == "completed" and cli._finite_number(p.get("capacity_ah"))
    }
    deltas = {k + 1: (probes[k + 1] - probes[k]) * 1000.0 for k in range(100) if k in probes and (k + 1) in probes}
    q200_sim = float(terminal["q_pred_end_ah"])
    e100_mAh = (q200_sim - q200_obs) * 1000.0
    m1_pass = abs(m1_e0_ah * 1000.0) < 5.0
    m3_pass = abs(e100_mAh) < 5.0
    joint_pass = bool(m1_pass and bool(m2.get("pass")) and m3_pass and cont_ok)

    cycles = report.get("cycle_records") or []
    li_res = [abs(float(c["whole_cell_lithium_balance_residual_mol"])) for c in cycles if cli._finite_number(c.get("whole_cell_lithium_balance_residual_mol"))]
    vol_res = [
        abs(float(c["boundary_update"]["diagnostics"]["physical_pore_volume_conservation_residual_m3"]))
        for c in cycles
        if isinstance(c.get("boundary_update"), dict)
        and isinstance(c["boundary_update"].get("diagnostics"), dict)
        and cli._finite_number(c["boundary_update"]["diagnostics"].get("physical_pore_volume_conservation_residual_m3"))
    ]

    summary_rec = {
        "status": "completed",
        "arm": arm,
        "cell_id": cell_id,
        "start_rpt_cycle": 100,
        "end_rpt_cycle": 200,
        "protocol_history": protocol_history,
        "protocol_code": seg2_proto,
        "m1_e0_mAh": m1_e0_ah * 1000.0,
        "m1_pass": m1_pass,
        "m2": m2,
        "handoff_20_to_21_delta_mAh": round(deltas[21], 4) if 21 in deltas else None,
        "max_adjacent_delta_mAh": round(max(deltas.values()), 4) if deltas else None,
        "non_decreasing_transitions": sum(1 for v in deltas.values() if v >= 0.0),
        "q_rpt200_obs_ah": q200_obs,
        "q_rpt200_sim_ah": q200_sim,
        "m3_e100_mAh": e100_mAh,
        "m3_pass": m3_pass,
        "continuous_conservation_checks_passed": cont_ok,
        "joint_pass": joint_pass,
        "cycle_count": len(cycles),
        "max_li_residual_mol": max(li_res) if li_res else None,
        "max_pore_volume_residual_m3": max(vol_res) if vol_res else None,
        "outside_registered_li2025_prior": bool(assim_telemetry.get("outside_registered_li2025_prior", False)),
        "assimilation": assim_telemetry,
        "wall_time_s": time.perf_counter() - t0,
        "dev_cells_only": True,
        "validation_cells_read": 0,
        "test_cells_read": 0,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
        "release_ready": False,
    }
    (out_dir / "rpt100_cl_summary.json").write_text(json.dumps(summary_rec, indent=2) + "\n", encoding="utf-8")
    (out_dir / "cccv_interval_report.json").write_text(json.dumps(report, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: summary_rec[k] for k in ("status", "arm", "cell_id", "protocol_code", "m1_e0_mAh", "m3_e100_mAh", "joint_pass", "handoff_20_to_21_delta_mAh", "wall_time_s")}))


if __name__ == "__main__":
    main()
