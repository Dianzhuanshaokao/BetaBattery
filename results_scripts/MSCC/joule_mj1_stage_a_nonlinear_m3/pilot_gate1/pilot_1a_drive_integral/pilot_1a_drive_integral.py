#!/usr/bin/env python3
"""Record zero-coupling wetted-domain trajectories and evaluate drive-integral gates."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import traceback

import numpy as np

ROOT = Path(os.environ.get("BETABATTERY_PROJECT_ROOT", "/home/zxsun/BetaBattery/worktrees/stage_a_nonlinear_m3")).resolve()
RESULTS = Path(os.environ.get("BETABATTERY_RESULTS_DIR", "/home/zxsun/BetaBattery/results")).resolve()
OUT = RESULTS / "MSCC/joule_mj1_stage_a_nonlinear_m3/pilot_gate1/pilot_1a_drive_integral"
DATA = Path(os.environ.get("BETABATTERY_DATA_DIR", "/home/zxsun/BetaBattery/data")).resolve()
CASES = {
    "c9_400": {"cell_id": 9, "history": "DMMHH", "previous_rpt": 300, "fork_rpt": 400},
    "c14_300": {"cell_id": 14, "history": "DMDDD", "previous_rpt": 200, "fork_rpt": 300},
    "c13_400": {"cell_id": 13, "history": "DMDDM", "previous_rpt": 300, "fork_rpt": 400},
}
TAU_F_H = (2.0, 4.0, 8.0)
TAU_S_H = (20.0, 40.0, 80.0)
ALPHAS = (0.02, 0.05, 0.10)
ACTIVE_ROLE = "initialisation"


def _positive_state_series(solution, var_name):
    models, states = solution.all_models, solution.all_ys
    if not models or len(models) != len(states):
        raise ValueError("solution model/state segments are unavailable or mismatched")
    pieces = []
    for model, state in zip(models, states, strict=True):
        matches = [(v, sl) for v, slices in model.y_slices.items() if getattr(v, "name", None) == var_name for sl in slices]
        if len(matches) != 1:
            raise ValueError(f"expected one native state slice for {var_name!r}")
        var, state_slice = matches[0]
        y = np.asarray(state, dtype=np.float64)
        if y.ndim == 1:
            y = y[:, None]
        inputs = (getattr(solution, "all_inputs", None) or [{}] * len(models))[len(pieces)]
        raw = y[state_slice, :]
        scale = np.asarray(var.scale.evaluate(inputs=inputs), dtype=np.float64)
        reference = np.asarray(var.reference.evaluate(inputs=inputs), dtype=np.float64)
        pieces.append(np.broadcast_to(reference, raw.shape) + np.broadcast_to(scale, raw.shape) * raw)
    result = np.concatenate(pieces, axis=1)
    if not np.isfinite(result).all():
        raise ValueError(f"native state {var_name!r} contains nonfinite values")
    return result


def extract_theta(solution, fraction, cmax):
    from configs.cell_specs.lg_mj1_spec import AREA, L_N
    from mscc_simulation.dryout_observables import extract_solution_electrode_solid_lithium_mol
    from mscc_simulation.dryout_observables import _normalized_axial_weights

    eps = _positive_state_series(solution, "Negative electrode active material volume fraction")
    theta_var = solution["R-averaged negative particle stoichiometry"]
    theta = np.asarray(theta_var.entries, dtype=np.float64)
    if theta.ndim == 1:
        theta = theta[:, None]
    if eps.shape != theta.shape or eps.shape[1] != len(solution.t):
        raise ValueError(f"native epsilon/theta/time shapes disagree: {eps.shape}, {theta.shape}, {len(solution.t)}")
    model = solution.all_models[-1]
    weights = _normalized_axial_weights(eps.shape[0], theta_var, submesh_name="negative electrode", model=model)
    fw = float(fraction)
    theta_bar = (weights @ (eps * theta)) / (weights @ eps)
    reconstructed = float(AREA) * float(L_N) * fw * float(cmax) * (weights @ (eps * theta))
    extracted = extract_solution_electrode_solid_lithium_mol(solution, "negative", accessible_fraction=fw)
    if not np.allclose(reconstructed, extracted, rtol=2e-11, atol=1e-15):
        raise ValueError(f"theta and solid-lithium extractors disagree: max_abs={np.max(np.abs(reconstructed-extracted)):.3g} mol")
    return theta_bar, np.full(theta_bar.shape, fw, dtype=np.float64), float(np.max(np.abs(reconstructed - extracted)))


def exact_filter_records(records, tau_s, z0):
    """Exact piecewise-linear exponential filter across consecutive constant-f_w solver segments."""
    z = float(z0)
    per_record_end = []
    for rec in records:
        t_s = rec["t"]
        theta = rec["theta"]
        fw = rec["fw"]
        for k in range(len(t_s) - 1):
            dt = float(t_s[k + 1] - t_s[k])
            if dt < -1e-12:
                raise ValueError(f"trajectory time decreased: dt={dt}")
            if dt <= 0.0:
                continue
            g = float(fw[k]) / float(tau_s)
            a = g * dt
            decay = math.exp(-a)
            one_minus = -math.expm1(-a)
            slope = (float(theta[k + 1]) - float(theta[k])) / dt
            # Exact integral of exp(-g*(dt-u)) * g * (theta_k + slope*u) du over [0, dt]
            if a < 1e-8:
                # Numerically stable Taylor expansion for small a
                z = decay * z + a * (float(theta[k]) + 0.5 * slope * dt) - 0.5 * a * a * (float(theta[k]) + (1.0 / 3.0) * slope * dt)
            else:
                z = decay * z + one_minus * float(theta[k]) + slope * (dt - one_minus / g)
        per_record_end.append(z)
    return float(z), per_record_end


def _weighted_mean(t, x):
    if len(t) < 2 or t[-1] <= t[0]:
        return None
    trapz_fn = getattr(np, "trapezoid", np.trapz)
    return float(trapz_fn(x, t) / (t[-1] - t[0]))


def _joined(records):
    t, theta, fw = [], [], []
    offset = 0.0
    for row in records:
        local = row["t"]
        if len(local) < 1:
            continue
        shifted = local - local[0] + offset
        start = 0 if not t else 1
        t.extend(shifted[start:].tolist())
        theta.extend(row["theta"][start:].tolist())
        fw.extend(row["fw"][start:].tolist())
        offset = float(shifted[-1])
    ta, th, fa = (np.asarray(v, dtype=np.float64) for v in (t, theta, fw))
    if len(ta) > 1 and np.any(np.diff(ta) < -1e-12):
        raise ValueError("stitched trajectory clock decreased")
    return ta, th, fa


def self_check():
    from mscc_simulation.endpoint_state import load_endpoint_checkpoint

    path = RESULTS / "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells/cell_14/rpt_200/continuation_tail/endpoint_checkpoint.json"
    cp = load_endpoint_checkpoint(path)
    sol = cp.native_solution
    model = sol.all_models[-1]
    from mscc_simulation.endpoint_initial_state import extract_native_particle_fields

    fields = extract_native_particle_fields(sol, target_model=model)
    theta = np.asarray(sol["R-averaged negative particle stoichiometry"].entries, dtype=np.float64)
    crav = np.asarray(sol["R-averaged negative particle concentration [mol.m-3]"].entries, dtype=np.float64)
    cmax_values = crav / theta
    cmax = float(np.mean(cmax_values))
    if not np.allclose(cmax_values, cmax, rtol=0.0, atol=1e-8):
        raise ValueError("checkpoint theta and concentration do not share one constant c_max")
    theta, fw, delta = extract_theta(sol, cp.pending_handoff.target_fraction, cmax)
    summary = {
        "checkpoint": str(path.with_name("native_state.pkl")),
        "solution_type": type(sol).__name__,
        "t_shape": list(sol.t.shape),
        "negative_eps_shape": list(fields.negative_eps_s.shape),
        "negative_cs_shape": list(fields.negative_c_s_mol_m3.shape),
        "theta_bar": float(theta[-1]),
        "fw": float(fw[-1]),
        "solid_lithium_extractor_max_abs_difference_mol": delta,
        "status": "passed",
    }
    print(json.dumps(summary, indent=2))


def _make_case(case_key):
    global ACTIVE_ROLE
    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from identification_7d.fixed_parameters import (
        PyBaMMFunctionHypothesis, RPT100MechanisticInitialState, RPT100ReservoirState,
        build_joule_mj1_7d_fixed_parameter_candidate,
    )
    from mscc_simulation.arbitrary_rpt_runner import (
        DEFAULT_PRIOR_CONFIG, DEFAULT_SIMULATION_CONFIG, _build_cell_rpt_11d_draw_from_coords,
        _resolve_rpt_reference, load_observation_qv,
    )
    from mscc_simulation.cccv_engine import JouleMj1CCCVEngine
    from mscc_simulation.composite_anode_mechanics import FROZEN_GR_SIOX_MODE_NAME
    from mscc_simulation.config import load_mscc_runtime_config
    from mscc_simulation.equation_diagnostic import EquationDiagnosticSpec
    import mscc_simulation.rpt_protocol as rpt_protocol
    from mscc_simulation.wetted_domain_forward import (
        JouleMj1WettedDomainForward, build_registered_idaklu_solver,
    )
    from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020

    case = CASES[case_key]
    cid, prev, rpt = case["cell_id"], case["previous_rpt"], case["fork_rpt"]
    ckpt = RESULTS / f"MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells/cell_{cid}/rpt_{prev}/continuation_tail/endpoint_checkpoint.json"
    meta = json.loads(ckpt.read_text(encoding="utf-8"))
    provenance = meta["provenance"]
    coords = tuple(float(x) for x in provenance["sampling_coordinates_11d"])
    seven = tuple(float(x) for x in meta["seven_d_log10_values"])
    lref = float(meta["sei_reference_thickness_m"])
    sim, base, domain, _ = load_mscc_runtime_config(ROOT / DEFAULT_SIMULATION_CONFIG, root=ROOT)
    prior = load_prior_config(ROOT / DEFAULT_PRIOR_CONFIG)
    overrides = {"Negative electrode volume change": PyBaMMFunctionHypothesis(
        function=graphite_volume_change_Ai2020, source_reference="PyBaMM OKane2022 Ai2020",
        status="source_transfer_hypothesis", rationale=str(sim.get("negative_volume_change_function", "PyBaMM26.4.3 transfer hypothesis")),
    )}
    mech = RPT100MechanisticInitialState(**base["mechanistic_state"]["values"],
        source_status=base["mechanistic_state"]["source_status"], field_provenance=base["mechanistic_state"]["field_provenance"])
    reservoir = RPT100ReservoirState(**base["reservoir_state"]["values"],
        source_status=base["reservoir_state"]["source_status"], field_provenance=base["reservoir_state"]["field_provenance"])
    draw = _build_cell_rpt_11d_draw_from_coords(coords=np.asarray(coords), prior_config=prior,
        cell_id=cid, rpt_cycle=prev, protocol_history=case["history"], summary_meta={"sampling_coordinates_11d": coords})
    candidate = build_joule_mj1_7d_fixed_parameter_candidate(eleven_d_draw=draw,
        mechanistic_state=mech, reservoir_state=reservoir, seven_d_log10_values=seven,
        seven_d_role="native_checkpoint_preserved", plating_state_scale_mol_m3=base["plating_state_scale_mol_m3"],
        function_overrides=overrides)
    if abs(float(candidate.parameter_values["Initial SEI thickness [m]"]) - lref) > 1e-18:
        raise ValueError("candidate L_SEI,ref differs from the continuation checkpoint")
    equation = EquationDiagnosticSpec(track="joule_mj1_frozen_composite_mechanics",
        candidate_id=FROZEN_GR_SIOX_MODE_NAME, graphite_volume_stress_mode=FROZEN_GR_SIOX_MODE_NAME)
    sc = sim["solver"]
    def solver_factory():
        return build_registered_idaklu_solver(rtol=float(sc["rtol"]), atol=float(sc["atol"]),
            root_tol=float(sc["registered_algebraic_root_tol"]), root_step_tol=float(sc["registered_algebraic_root_step_tol"]))

    class RecordingWettedDomainForward(JouleMj1WettedDomainForward):
        capture_batch = None
        def _run(self, **kwargs):
            result = super()._run(**kwargs)
            key = kwargs["key"]
            simulation = self._simulations.get(key)
            solution = getattr(simulation, "solution", None) if simulation is not None else None
            if solution is None:
                solution = result.get("continuation_solution")
            if solution is not None:
                theta_bar, fw, inventory_diff = extract_theta(
                    solution, self.handoff.target_fraction,
                    float(self.parameter_values["Maximum concentration in negative electrode [mol.m-3]"]),
                )
                timer = np.asarray(solution.t, dtype=np.float64).reshape(-1)
                if len(timer) != len(theta_bar):
                    raise ValueError(f"solution time/theta length mismatch for {key}: {len(timer)} vs {len(theta_bar)}")
                batch = getattr(self, "capture_batch", None)
                CAPTURE[ACTIVE_ROLE].append({
                    "key": key, "role": ACTIVE_ROLE, "cycle": int(kwargs["cycle_number"]),
                    "batch": batch, "t": timer.copy(), "theta": theta_bar.copy(), "fw": fw.copy(),
                    "inventory_diff_mol": inventory_diff,
                })
            return result

        def run_rpt_batch(self, *, batch, **kwargs):
            self.capture_batch = {k: batch.get(k) for k in ("batch_index", "mode_c_rate", "kind", "soc_index")}
            try:
                return super().run_rpt_batch(batch=batch, **kwargs)
            finally:
                self.capture_batch = None

    CAPTURE.clear()
    for role in ("parent", "b1_rpt", "b1", "b2"):
        CAPTURE[role] = []
    def factory(**kwargs):
        return RecordingWettedDomainForward(**kwargs)
    rpt_protocol.JouleMj1WettedDomainForward = RecordingWettedDomainForward
    amount_tol, volume_tol = float(domain["amount_tolerance_mol"]), float(domain["volume_tolerance_m3"])
    seven_info = {"seven_d_log10": list(seven), "seven_d_role": "native_checkpoint_preserved", "seven_d_source": "parent_continuation_tail"}
    parent = JouleMj1CCCVEngine.from_continuation_tail_checkpoint(ckpt, candidate=candidate,
        sampling_coordinates_11d=coords, protocol_history=case["history"], solver_factory=solver_factory,
        var_pts=sc["var_pts"], amount_tolerance_mol=amount_tol, volume_tolerance_m3=volume_tol,
        ec_partial_molar_volume_m3_mol=float(domain["ec_partial_molar_volume_m3_mol"]),
        max_step_duration=sc["max_step_duration"], forward_factory=factory, equation_diagnostic=equation,
        seven_d_source=seven_info)
    parent_rows = []
    for cycle in range(prev + 1, rpt + 1):
        ACTIVE_ROLE = "parent"
        row = parent.run_cycle(cycle)
        parent_rows.append(row)
        if row.get("status") != "completed" or row.get("accepted_for_continuation") is not True:
            raise RuntimeError(f"parent cycle {cycle} failed: {row.get('status')} {row.get('failure_message')}")

    from mscc_simulation.rpt_protocol import load_nominal_rpt_method_contract
    from mscc_simulation.arbitrary_rpt_runner import load_observation_qv
    reference = _resolve_rpt_reference(cell_id=cid, protocol_code=case["history"], data_dir=DATA)
    method = load_nominal_rpt_method_contract(ROOT / sim["source_contracts"].get("method_contract", "configs/internal/joule_mj1_rpt_protocol.json"))
    observation = load_observation_qv(data_dir=DATA, cell_id=cid, rpt_cycle=rpt)
    b1_rpt = parent.fork()
    ACTIVE_ROLE = "b1_rpt"
    rpt_record, _ = b1_rpt.run_terminal_rpt(rpt_cycle=rpt, reference=reference,
        method_contract=method, observation_qv=observation, full_two_mode=True,
        checkpoint_dir=None)
    if rpt_record.get("status") != "completed" or rpt_record.get("completed_batch_count") != 38 or rpt_record.get("completed_step_count") != 144:
        raise RuntimeError("B1 nominal RPT did not complete all 38 batches / 144 steps")

    def engine_from(state_engine, *, skip_rpt=False):
        prov = {**state_engine.state_provenance, "rpt_cycle": rpt}
        if not skip_rpt:
            prov["scope"] = "full_nominal_rpt"
        return JouleMj1CCCVEngine(candidate=candidate, state=state_engine.state,
            boundary=state_engine.boundary, pending_handoff=state_engine._pending_handoff,
            mechanical_lam_increment_mol=state_engine.mechanical_lam_increment_mol,
            model_time_s=state_engine.model_time_s,
            state_provenance=prov,
            protocol_history=case["history"], solver_factory=solver_factory, var_pts=sc["var_pts"],
            amount_tolerance_mol=amount_tol, volume_tolerance_m3=volume_tol,
            ec_partial_molar_volume_m3_mol=float(domain["ec_partial_molar_volume_m3_mol"]),
            max_step_duration=sc["max_step_duration"], forward_factory=factory,
            equation_diagnostic=equation, seven_d_source=seven_info,
            allow_diagnostic_rpt_boundary_skip=skip_rpt)
    b1 = engine_from(b1_rpt)
    b2 = engine_from(parent, skip_rpt=True)
    for role, engine in (("b1", b1), ("b2", b2)):
        ACTIVE_ROLE = role
        for cycle in range(rpt + 1, rpt + 21):
            row = engine.run_cycle(cycle)
            if row.get("status") != "completed" or row.get("accepted_for_continuation") is not True:
                raise RuntimeError(f"{role} cycle {cycle} failed: {row.get('status')} {row.get('failure_message')}")
    return case, parent_rows, rpt_record


CAPTURE = {}


def _evaluate(case_key, case, parent_rows, rpt_record):
    series = {key: _joined(CAPTURE[key]) for key in CAPTURE}
    parent_t, parent_theta, parent_fw = series["parent"]
    rpt_t, rpt_theta, rpt_fw = series["b1_rpt"]
    b1_t, b1_theta, b1_fw = series["b1"]
    b2_t, b2_theta, b2_fw = series["b2"]
    if len(parent_rows) != 100 or len(CAPTURE["parent"]) != 100:
        raise ValueError("parent trajectory must contain exactly 100 cycles")
    if len(CAPTURE["b1"]) != 20 or len(CAPTURE["b2"]) != 20:
        raise ValueError("B1/B2 trajectories must each contain exactly 20 cycles")
    if rpt_record.get("completed_batch_count") != 38 or rpt_record.get("completed_step_count") != 144:
        raise ValueError("RPT batch/step count mismatch")
    rpt_hours = (rpt_t[-1] - rpt_t[0]) / 3600.0
    if not 40.0 <= rpt_hours <= 50.0:
        raise ValueError(f"full RPT duration {rpt_hours:.6f} h outside expected 40–50 h")
    cycle_means = {}
    for i, row in enumerate(CAPTURE["parent"]):
        cycle_means[str(row["cycle"])] = _weighted_mean(row["t"], row["theta"])
    parent_last10 = [r for r in CAPTURE["parent"] if r["cycle"] >= case["fork_rpt"] - 9]
    p10_t, p10_th, _ = _joined(parent_last10)
    rpt_sections = {}
    for rate in (0.1, 0.5):
        for kind, label in (("pulse_point", "pulse"), ("full_charge", "full_charge"), ("full_discharge", "full_discharge")):
            rows = [r for r in CAPTURE["b1_rpt"] if r["batch"] and r["batch"]["mode_c_rate"] == rate and r["batch"]["kind"] == kind]
            key = f"{rate:g}C_{label}"
            tt, xx, _ = _joined(rows)
            rpt_sections[key] = _weighted_mean(tt, xx) if rows else None
    means = {
        "parent_100_cycles": _weighted_mean(parent_t, parent_theta),
        "parent_last_10_cycles": _weighted_mean(p10_t, p10_th),
        "parent_single_cycle_last5": {str(r["cycle"]): cycle_means[str(r["cycle"])] for r in CAPTURE["parent"][-5:]},
        "full_rpt": _weighted_mean(rpt_t, rpt_theta),
        "full_rpt_sections": rpt_sections,
        "b1_post_rpt_20_cycles": _weighted_mean(b1_t, b1_theta),
        "b2_skip_rpt_20_cycles": _weighted_mean(b2_t, b2_theta),
    }
    grids = []
    for tau_f_h in TAU_F_H:
        for tau_s_h in TAU_S_H:
            rows_z = []
            bounds_f = {}
            bounds_s = {}
            for z0 in (0.0, 1.0):
                zf_p, _ = exact_filter_records(CAPTURE["parent"], tau_f_h * 3600.0, z0)
                zs_p, _ = exact_filter_records(CAPTURE["parent"], tau_s_h * 3600.0, z0)
                if z0 == 0.0:
                    bounds_f["lo_z0_0"], bounds_s["lo_z0_0"] = zf_p, zs_p
                else:
                    bounds_f["hi_z0_1"], bounds_s["hi_z0_1"] = zf_p, zs_p
                zf_r, _ = exact_filter_records(CAPTURE["b1_rpt"], tau_f_h * 3600.0, zf_p)
                zs_r, _ = exact_filter_records(CAPTURE["b1_rpt"], tau_s_h * 3600.0, zs_p)
                zf_b1_end, zf_b1_cycs = exact_filter_records(CAPTURE["b1"], tau_f_h * 3600.0, zf_r)
                zs_b1_end, zs_b1_cycs = exact_filter_records(CAPTURE["b1"], tau_s_h * 3600.0, zs_r)
                zf_b2_end, zf_b2_cycs = exact_filter_records(CAPTURE["b2"], tau_f_h * 3600.0, zf_p)
                zs_b2_end, zs_b2_cycs = exact_filter_records(CAPTURE["b2"], tau_s_h * 3600.0, zs_p)
                # Total pool fraction z_tot = 0.5*(z_f + z_s), N_tot = alpha * 3500 mAh * z_tot
                zp_tot = 0.5 * (zf_p + zs_p)
                zr_tot = 0.5 * (zf_r + zs_r)
                zb1_c1 = 0.5 * (zf_b1_cycs[0] + zs_b1_cycs[0])
                zb2_c1 = 0.5 * (zf_b2_cycs[0] + zs_b2_cycs[0])
                zb1_c11 = 0.5 * (zf_b1_cycs[10] + zs_b1_cycs[10])
                zb1_c20 = 0.5 * (zf_b1_cycs[19] + zs_b1_cycs[19])
                d_rpt_tot = zr_tot - zp_tot
                d_c1_b1_minus_b2 = zb1_c1 - zb2_c1
                d_b1_20_tot = zb1_c20 - zr_tot
                d_b1_1_to_20 = zb1_c20 - zb1_c1
                # Implied active-Li change = -Delta(N_pool) -> E20_pool = ((N11-N1) - (10/19)*(N20-N1))
                e20_z = (zb1_c11 - zb1_c1) - (10.0 / 19.0) * (zb1_c20 - zb1_c1)
                pass_total = (d_rpt_tot < 0.0) and (d_c1_b1_minus_b2 < 0.0) and (d_b1_20_tot > 0.0)
                pass_each = (
                    (zf_r - zf_p < 0.0 and zs_r - zs_p < 0.0)
                    and (zf_b1_cycs[0] - zf_b2_cycs[0] < 0.0 and zs_b1_cycs[0] - zs_b2_cycs[0] < 0.0)
                    and (zf_b1_end - zf_r > 0.0 and zs_b1_end - zs_r > 0.0)
                )
                est_mah = {
                    str(a): {
                        "delta_N_rpt_mAh": 3500.0 * a * d_rpt_tot,
                        "N_b1_c1_minus_b2_c1_mAh": 3500.0 * a * d_c1_b1_minus_b2,
                        "implied_R1_mAh": -3500.0 * a * d_c1_b1_minus_b2,
                        "delta_N_b1_0_to_20_mAh": 3500.0 * a * d_b1_20_tot,
                        "delta_N_b1_1_to_20_mAh": 3500.0 * a * d_b1_1_to_20,
                        "implied_E20_mAh": 3500.0 * a * e20_z,
                    }
                    for a in ALPHAS
                }
                rows_z.append({
                    "z0": z0,
                    "z_parent_tot": zp_tot, "z_rpt_end_tot": zr_tot, "z_b1_c1_tot": zb1_c1, "z_b2_c1_tot": zb2_c1, "z_b1_c20_tot": zb1_c20,
                    "delta_z_rpt_components": [zf_r - zf_p, zs_r - zs_p],
                    "delta_z_rpt_tot": d_rpt_tot,
                    "z_b1_c1_minus_z_b2_c1_components": [zf_b1_cycs[0] - zf_b2_cycs[0], zs_b1_cycs[0] - zs_b2_cycs[0]],
                    "z_b1_c1_minus_z_b2_c1_tot": d_c1_b1_minus_b2,
                    "delta_z_b1_20_components": [zf_b1_end - zf_r, zs_b1_end - zs_r],
                    "delta_z_b1_20_tot": d_b1_20_tot,
                    "estimated_pool_mAh": est_mah,
                    "sign_pass_total_pool_all3": pass_total,
                    "sign_pass_each_component_all3": pass_each,
                })
            grids.append({
                "tau_f_h": tau_f_h, "tau_s_h": tau_s_h,
                "z_parent_bounds": {"fast": bounds_f, "slow": bounds_s},
                "by_z0": rows_z,
                "sign_pass_total_pool_both_z0": all(r["sign_pass_total_pool_all3"] for r in rows_z),
                "sign_pass_each_component_both_z0": all(r["sign_pass_each_component_all3"] for r in rows_z),
            })
    pass_case = any(r["sign_pass_total_pool_both_z0"] for r in grids)
    all_diffs = [r["inventory_diff_mol"] for rows in CAPTURE.values() for r in rows]
    trajectory_path = OUT / f"pilot_1a_{case_key}_trajectory.csv"
    with trajectory_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("role", "segment_key", "cycle", "batch_json", "local_t_s", "cumulative_t_s", "theta_bar", "f_w"))
        writer.writeheader()
        for role, records in CAPTURE.items():
            offset = 0.0
            for record in records:
                local = record["t"] - record["t"][0]
                cumulative = local + offset
                start = 0 if offset == 0.0 else 1
                batch_json = json.dumps(record["batch"], sort_keys=True) if record["batch"] else ""
                for j in range(start, len(local)):
                    writer.writerow({"role": role, "segment_key": record["key"], "cycle": record["cycle"],
                        "batch_json": batch_json, "local_t_s": f"{record['t'][j]:.12g}",
                        "cumulative_t_s": f"{cumulative[j]:.12g}", "theta_bar": f"{record['theta'][j]:.12g}",
                        "f_w": f"{record['fw'][j]:.12g}"})
                offset = float(cumulative[-1]) if len(cumulative) else offset
    return {
        "status": "completed", "case": case_key, "identity": case,
        "coupling_alpha": 0.0, "trajectory_definition": "theta_bar=sum(wx*eps_s_n*theta_rav)/sum(wx*eps_s_n)",
        "trajectory_counts": {k: len(CAPTURE[k]) for k in CAPTURE},
        "trajectory_duration_h": {k: float((v[0][-1]-v[0][0])/3600.0) for k,v in series.items()},
        "full_rpt_batch_count": rpt_record.get("completed_batch_count"), "full_rpt_step_count": rpt_record.get("completed_step_count"),
        "theta_inventory_extractor_max_abs_difference_mol": max(all_diffs),
        "dense_trajectory_csv": str(trajectory_path),
        "time_weighted_theta_means": means,
        "drive_integral_combinations": grids,
        "direction_gate_pass": pass_case,
        "sign_gate_definition": {"delta_z_rpt": "both fast/slow < 0", "z_b1_c1_minus_z_b2_c1": "both < 0", "delta_z_b1_20": "both > 0", "initial_bounds": "must pass for z0=0 and z0=1"},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=tuple(CASES))
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if not args.case:
        parser.error("--case is required unless --self-check is used")
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        case, parent_rows, rpt_record = _make_case(args.case)
        result = _evaluate(args.case, case, parent_rows, rpt_record)
    except Exception as exc:
        result = {"status": "failed", "case": args.case, "failure": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    target = OUT / f"pilot_1a_{args.case}.json"
    target.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "case": args.case, "output": str(target), "direction_gate_pass": result.get("direction_gate_pass")}, indent=2))
    if result["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
