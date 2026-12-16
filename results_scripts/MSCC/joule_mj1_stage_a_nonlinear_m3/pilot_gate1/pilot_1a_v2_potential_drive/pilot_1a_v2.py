#!/usr/bin/env python3
"""Pilot 1A-v2: zero-coupling local potential & cathodic-polarization conserved trapping pool screening."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import traceback
from typing import Any, Mapping

import numpy as np

ROOT = Path(os.environ.get("BETABATTERY_PROJECT_ROOT", "/home/zxsun/BetaBattery/worktrees/stage_a_nonlinear_m3")).resolve()
RESULTS = Path(os.environ.get("BETABATTERY_RESULTS_DIR", "/home/zxsun/BetaBattery/results")).resolve()
OUT = RESULTS / "MSCC/joule_mj1_stage_a_nonlinear_m3/pilot_gate1/pilot_1a_v2_potential_drive"
DATA = Path(os.environ.get("BETABATTERY_DATA_DIR", "/home/zxsun/BetaBattery/data")).resolve()

CASES = {
    "c9_400": {"cell_id": 9, "history": "DMMHH", "previous_rpt": 300, "fork_rpt": 400, "prev_proto": "H", "cur_proto": "H"},
    "c14_300": {"cell_id": 14, "history": "DMDDD", "previous_rpt": 200, "fork_rpt": 300, "prev_proto": "D", "cur_proto": "D"},
    "c13_400": {"cell_id": 13, "history": "DMDDM", "previous_rpt": 300, "fork_rpt": 400, "prev_proto": "D", "cur_proto": "M"},
}
DEV_ONLY_RETENTION_COLS = ("Unnamed: 0", "9", "13", "14")
TAU_F_H = (2.0, 4.0, 8.0)
TAU_S_H = (20.0, 40.0, 80.0)
ALL_TAUS_H = TAU_F_H + TAU_S_H
ALPHAS = (0.02, 0.05, 0.10)
CORNERS = ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0))

F_CONST = 96485.33212
R_GAS = 8.314462618
TEMP_K = 298.15
W_V = R_GAS * TEMP_K / (2.0 * F_CONST)
Q_NOM_C = 3.5 * 3600.0
KAPPA_MAH_PER_MOL = F_CONST / 3.6
STEP_HALVING_TOL_MAH = 0.1

ACTIVE_ROLE = "initialisation"
ACTIVE_PROTOCOL = None
CAPTURE: dict[str, list[dict[str, Any]]] = {}


class DataIncompleteError(RuntimeError):
    """Raised when a required driving variable is missing or non-finite."""


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    fn = getattr(np, "trapezoid", np.trapz)
    return float(fn(y, x))


def _expit(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(arr)
    pos = arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    exp_neg = np.exp(arr[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def anode_ocp_numpy(sto: Any) -> np.ndarray:
    """Exact NumPy equivalent of configs.cell_specs.lg_mj1_spec.anode_ocp_mj1."""
    x = np.asarray(sto, dtype=np.float64)
    a1, a2, a3, a4 = -2.09901437e00, 6.35384968e00, -2.38613565e02, 2.52002108e00
    a5, a6, a7, a8 = 6.37300924e00, 2.94020752e-01, -6.26748326e-06, 1.47679135e01
    b1, b2, b3 = 1.14019969e00, -2.57294592e01, 2.39521886e-02
    c1, c2, c3 = 1.95048580e03, -3.24696837e00, -1.40908634e00
    d1, d2, d3 = 3.03950221e-02, -2.57729087e01, -1.78695078e-01
    e1, e2, e3 = 2.54498737e02, -4.45357904e00, 2.11082141e00
    f1, f2, f3 = 4.73190072e02, -1.16490726e01, 1.12036418e00
    g1, g2, g3 = 3.53277403e02, -3.68393711e00, 3.44782030e00
    h1, h2, h3 = 6.29679262e02, -1.82156225e02, 2.17594241e-02
    h4, h5, h6 = -1.43068638e-02, 6.71986256e01, -4.69781321e-01
    return (
        a1 * np.exp(a2 * x)
        + a3
        + a4 * np.exp(a5 * x)
        + a6 * (x - 0.55) ** 2
        + a7 * np.exp(a8 * x)
        + b1 * np.tanh(b2 * (x + b3))
        + c1 * np.tanh(c2 * (x + c3))
        + d1 * np.tanh(d2 * (x + d3))
        + e1 * np.tanh(e2 * (x + e3))
        + f1 * np.tanh(f2 * (x + f3))
        + g1 * np.tanh(g2 * (x + g3))
        + h1 * np.tanh(h2 * (x + h3))
        + h4 * np.arctan(h5 * (x + h6))
    )


def compute_verified_u_star() -> tuple[float, float]:
    import pybamm
    from configs.cell_specs.lg_mj1_spec import anode_ocp_mj1

    sample = np.linspace(0.01, 0.90, 181)
    ref = np.asarray(anode_ocp_mj1(pybamm.Vector(sample)).evaluate(), dtype=np.float64).reshape(-1)
    ocp_err = float(np.max(np.abs(anode_ocp_numpy(sample) - ref)))
    if not math.isfinite(ocp_err) or ocp_err >= 1e-13:
        raise ValueError(f"NumPy vs PyBaMM anode_ocp_mj1 mismatch: {ocp_err:.3g} V")
    u_star_pybamm = float(anode_ocp_mj1(pybamm.Scalar(0.70)).evaluate())
    u_star_np = float(anode_ocp_numpy(np.asarray([0.70]))[0])
    if abs(u_star_pybamm - u_star_np) >= 1e-13:
        raise ValueError(f"U_star mismatch: {u_star_pybamm} vs {u_star_np}")
    return u_star_pybamm, ocp_err


def load_dev_observations() -> dict[str, dict[str, float]]:
    """Read ONLY the three dev case columns (9, 13, 14) from Retention.csv."""
    import pandas as pd

    csv_path = DATA / "LG_MJ1/raw/retention/Retention.csv"
    df = pd.read_csv(csv_path, usecols=list(DEV_ONLY_RETENTION_COLS), encoding="utf-8-sig")
    if set(df.columns) != set(DEV_ONLY_RETENTION_COLS):
        raise ValueError(f"Unexpected Retention.csv columns loaded: {list(df.columns)}")
    obs: dict[str, dict[str, float]] = {}
    for case_key, meta in CASES.items():
        col = str(meta["cell_id"])
        fork = int(meta["fork_rpt"])
        # Row 0 is protocol string header ('CYC'); rows 1..500 correspond to cycles 1..500.
        if str(df["Unnamed: 0"].iloc[0]).strip() != "CYC":
            raise ValueError(f"Expected row 0 == 'CYC' in Retention.csv, got {df['Unnamed: 0'].iloc[0]!r}")
        if str(df["Unnamed: 0"].iloc[fork]).strip() != str(fork):
            raise ValueError(f"Row index mismatch at cycle {fork}: got {df['Unnamed: 0'].iloc[fork]!r}")
        q_prev = float(df[col].iloc[fork])
        q1 = float(df[col].iloc[fork + 1])
        q11 = float(df[col].iloc[fork + 11])
        q20 = float(df[col].iloc[fork + 20])
        j_obs = 1000.0 * (q1 - q_prev)
        e20_obs = 1000.0 * ((q1 - q11) - (10.0 / 19.0) * (q1 - q20))
        if not all(math.isfinite(v) for v in (q_prev, q1, q11, q20, j_obs, e20_obs)):
            raise ValueError(f"Non-finite dev observation for {case_key}")
        obs[case_key] = {
            "q_prev_ah": q_prev,
            "q1_ah": q1,
            "q11_ah": q11,
            "q20_ah": q20,
            "J_obs_mAh": j_obs,
            "E20_obs_mAh": e20_obs,
        }
    return obs


def _positive_state_series(solution: Any, var_name: str) -> np.ndarray:
    models, states = solution.all_models, solution.all_ys
    if not models or len(models) != len(states):
        raise DataIncompleteError("solution model/state segments are unavailable or mismatched")
    pieces = []
    for idx, (model, state) in enumerate(zip(models, states, strict=True)):
        matches = [
            (v, sl)
            for v, slices in model.y_slices.items()
            if getattr(v, "name", None) == var_name
            for sl in slices
        ]
        if len(matches) != 1:
            raise DataIncompleteError(f"expected one native state slice for {var_name!r}, found {len(matches)}")
        var, state_slice = matches[0]
        y = np.asarray(state, dtype=np.float64)
        if y.ndim == 1:
            y = y[:, None]
        inputs = (getattr(solution, "all_inputs", None) or [{}] * len(models))[idx]
        raw = y[state_slice, :]
        scale = np.asarray(var.scale.evaluate(inputs=inputs), dtype=np.float64)
        reference = np.asarray(var.reference.evaluate(inputs=inputs), dtype=np.float64)
        pieces.append(np.broadcast_to(reference, raw.shape) + np.broadcast_to(scale, raw.shape) * raw)
    result = np.concatenate(pieces, axis=1)
    if not np.isfinite(result).all():
        raise DataIncompleteError(f"native state {var_name!r} contains nonfinite values")
    return result


def _as_2d(raw: Any, name: str, nt: int) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 1:
        if nt == 1:
            arr = arr[:, None]
        elif arr.shape[0] == nt:
            arr = arr[None, :]
        else:
            raise DataIncompleteError(f"{name} shape {arr.shape} incompatible with nt={nt}")
    if arr.ndim != 2 or arr.shape[1] != nt:
        raise DataIncompleteError(f"{name} shape {arr.shape} incompatible with nt={nt}")
    if not np.isfinite(arr).all():
        raise DataIncompleteError(f"{name} contains nonfinite values")
    return arr


def _as_1d(raw: Any, name: str, nt: int) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    if arr.shape != (nt,):
        raise DataIncompleteError(f"{name} shape {arr.shape} incompatible with nt={nt}")
    if not np.isfinite(arr).all():
        raise DataIncompleteError(f"{name} contains nonfinite values")
    return arr


def extract_step_drive(
    step_sol: Any,
    *,
    fraction: float,
    eps_s_n_ref: float,
    a_int_ref: float,
    u_star: float,
) -> dict[str, Any]:
    """Extract all required local driving fields and spatially integrated A(t), B(t) from one step Solution."""
    from configs.cell_specs.lg_mj1_spec import AREA, L_N
    from mscc_simulation.dryout_observables import _normalized_axial_weights

    t = np.asarray(step_sol.t, dtype=np.float64).reshape(-1)
    nt = int(t.shape[0])
    if nt < 1 or not np.isfinite(t).all():
        raise DataIncompleteError("step solution has empty or nonfinite time vector")
    if nt > 1 and np.any(np.diff(t) < -1e-12):
        raise DataIncompleteError("step solution time decreased")

    try:
        theta_s_var = step_sol["Negative particle surface stoichiometry"]
        theta_s = _as_2d(theta_s_var.entries, "Negative particle surface stoichiometry", nt)
        phi = _as_2d(step_sol["Negative electrode surface potential difference [V]"].entries, "Phi", nt)
        eta_sei = _as_2d(step_sol["Negative electrode SEI film overpotential [V]"].entries, "eta_sei", nt)
        r_n = _as_2d(step_sol["Negative particle radius [m]"].entries, "R_n", nt)
        current_a = _as_1d(step_sol["Current [A]"].entries, "Current [A]", nt)
        voltage_v = _as_1d(step_sol["Terminal voltage [V]"].entries, "Terminal voltage [V]", nt)
    except DataIncompleteError:
        raise
    except Exception as exc:
        raise DataIncompleteError(f"failed extracting required step variable: {type(exc).__name__}: {exc}") from exc

    eps_s_n = _positive_state_series(step_sol, "Negative electrode active material volume fraction")
    if eps_s_n.shape != theta_s.shape:
        raise DataIncompleteError(f"eps_s_n shape {eps_s_n.shape} != theta_s shape {theta_s.shape}")
    if phi.shape != theta_s.shape or eta_sei.shape != theta_s.shape or r_n.shape != theta_s.shape:
        raise DataIncompleteError("spatial shape mismatch among negative electrode step fields")

    nx = int(theta_s.shape[0])
    model = step_sol.all_models[-1]
    weights = _normalized_axial_weights(nx, theta_s_var, submesh_name="negative electrode", model=model)
    fw = float(fraction)
    if not math.isfinite(fw) or not (0.0 < fw <= 1.0):
        raise DataIncompleteError(f"invalid accessible fraction f_w={fw}")

    u_local = anode_ocp_numpy(theta_s)
    if not np.isfinite(u_local).all():
        raise DataIncompleteError("local anode OCP contains nonfinite values")
    eta_star = phi - u_local
    # Matches PyBaMM's exact symbolic Negative electrode reaction overpotential [V] = Phi - U_n + eta_sei.
    eta_rxn = eta_star + eta_sei

    da_int = fw * float(AREA) * float(L_N) * weights[:, None] * (3.0 * eps_s_n / r_n)
    area_ratio = da_int / float(a_int_ref)
    expected_ratio = fw * weights[:, None] * (eps_s_n / float(eps_s_n_ref))
    area_ratio_err = float(np.max(np.abs(area_ratio - expected_ratio)))
    if not math.isfinite(area_ratio_err) or area_ratio_err >= 1e-10:
        raise DataIncompleteError(f"area ratio identity failed: max_abs={area_ratio_err:.3g}")

    p = np.maximum(-eta_star, 0.0)
    ell = _expit(-(phi - float(u_star)) / W_V)
    g = (p * p) / (p * p + W_V * W_V)
    a_loc = theta_s * ell * g
    b_loc = (1.0 - theta_s) * (1.0 - ell)
    if not (np.isfinite(a_loc).all() and np.isfinite(b_loc).all()):
        raise DataIncompleteError("local capture/release rates a or b contain nonfinite values")

    A_t = np.sum(a_loc * area_ratio, axis=0)
    B_t = np.sum(b_loc * area_ratio, axis=0)
    if not (np.isfinite(A_t).all() and np.isfinite(B_t).all()):
        raise DataIncompleteError("spatially integrated A(t) or B(t) contains nonfinite values")

    dt_s = float(t[-1] - t[0]) if nt >= 2 else 0.0
    a_int = _trapz(A_t, t) if nt >= 2 and dt_s > 0.0 else 0.0
    b_int = _trapz(B_t, t) if nt >= 2 and dt_s > 0.0 else 0.0
    ab_int = a_int + b_int
    s_step = float(a_int / ab_int) if ab_int > 0.0 else None

    return {
        "t": t.copy(),
        "A": A_t.copy(),
        "B": B_t.copy(),
        "I_a": current_a.copy(),
        "V_v": voltage_v.copy(),
        "fw": fw,
        "dt_s": dt_s,
        "A_int": a_int,
        "B_int": b_int,
        "S_step": s_step,
        "area_ratio_max_err": area_ratio_err,
        "termination": str(getattr(step_sol, "termination", "")),
        "t_event": [float(x) for x in np.asarray(step_sol.t_event, dtype=np.float64).reshape(-1)]
        if getattr(step_sol, "t_event", None) is not None
        else [],
        "bounds": {
            "t_start_s": float(t[0]),
            "t_end_s": float(t[-1]),
            "I_start_a": float(current_a[0]),
            "I_end_a": float(current_a[-1]),
            "V_start_v": float(voltage_v[0]),
            "V_end_v": float(voltage_v[-1]),
            "theta_s_min": float(np.min(theta_s)),
            "theta_s_max": float(np.max(theta_s)),
            "Phi_min_v": float(np.min(phi)),
            "Phi_max_v": float(np.max(phi)),
            "U_n_min_v": float(np.min(u_local)),
            "U_n_max_v": float(np.max(u_local)),
            "eta_star_min_v": float(np.min(eta_star)),
            "eta_star_max_v": float(np.max(eta_star)),
            "eta_sei_min_v": float(np.min(eta_sei)),
            "eta_sei_max_v": float(np.max(eta_sei)),
            "eta_rxn_min_v": float(np.min(eta_rxn)),
            "eta_rxn_max_v": float(np.max(eta_rxn)),
            "ell_max": float(np.max(ell)),
            "g_max": float(np.max(g)),
            "a_max": float(np.max(a_loc)),
            "b_max": float(np.max(b_loc)),
            "A_max": float(np.max(A_t)),
            "B_max": float(np.max(B_t)),
        },
    }


def _advance_midpoint(z: float, a0: float, b0: float, a1: float, b1: float, dt: float, tau_s: float) -> float:
    am = 0.5 * (a0 + a1)
    bm = 0.5 * (b0 + b1)
    rate = am + bm
    if rate <= 0.0 or dt <= 0.0:
        return z
    x = rate * dt / tau_s
    eq = am / rate
    # Exact exponential update for constant midpoint rate: z' = eq + (z - eq)*exp(-x)
    return eq + (z - eq) * (1.0 + math.expm1(-x))


def integrate_step_record(rec: Mapping[str, Any], tau_s: float, z0: float, subdivisions: int = 1) -> float:
    """Advance z across ONE continuous step without bridging step boundaries."""
    t = rec["t"]
    A = rec["A"]
    B = rec["B"]
    z = float(z0)
    nt = len(t)
    if nt < 2:
        return z
    for k in range(nt - 1):
        dt = float(t[k + 1] - t[k])
        if dt < -1e-12:
            raise ValueError(f"step time decreased: dt={dt}")
        if dt <= 0.0:
            continue
        if subdivisions == 1:
            z = _advance_midpoint(z, float(A[k]), float(B[k]), float(A[k + 1]), float(B[k + 1]), dt, tau_s)
        else:
            sub_dt = dt / float(subdivisions)
            da = float(A[k + 1] - A[k])
            db = float(B[k + 1] - B[k])
            a_base = float(A[k])
            b_base = float(B[k])
            for j in range(subdivisions):
                u0 = j / float(subdivisions)
                u1 = (j + 1) / float(subdivisions)
                z = _advance_midpoint(z, a_base + u0 * da, b_base + u0 * db, a_base + u1 * da, b_base + u1 * db, sub_dt, tau_s)
    return float(z)


def integrate_step_sequence(
    records: list[dict[str, Any]],
    tau_s: float,
    z0: float,
    subdivisions: int = 1,
) -> tuple[float, list[float], dict[int, float]]:
    """Integrate a sequence of continuous step records, returning (z_end, per_step_dz, by_cycle_end)."""
    z = float(z0)
    per_step_dz: list[float] = []
    by_cycle_end: dict[int, float] = {}
    for rec in records:
        z_next = integrate_step_record(rec, tau_s, z, subdivisions=subdivisions)
        per_step_dz.append(z_next - z)
        z = z_next
        by_cycle_end[int(rec["cycle"])] = z
    return float(z), per_step_dz, by_cycle_end


def _segment_drive_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    a_int = float(sum(r["A_int"] for r in records))
    b_int = float(sum(r["B_int"] for r in records))
    dt_s = float(sum(r["dt_s"] for r in records))
    ab_int = a_int + b_int
    return {
        "step_count": len(records),
        "duration_s": dt_s,
        "duration_h": dt_s / 3600.0,
        "A_int_s": a_int,
        "B_int_s": b_int,
        "S": float(a_int / ab_int) if ab_int > 0.0 else None,
    }


def _cycle_discharge_capacity_ah(cycle_row: Mapping[str, Any]) -> dict[str, float | None]:
    steps = list((cycle_row.get("forward") or {}).get("step_results") or [])
    cc = 0.0
    cv = 0.0
    has_cc = False
    has_cv = False
    for step in steps:
        phase = str(step.get("phase", ""))
        val = step.get("discharge_capacity_change_ah")
        if val is None:
            continue
        fval = float(val)
        if not math.isfinite(fval):
            continue
        if phase == "discharge_CC":
            cc += fval
            has_cc = True
        elif phase == "discharge_CV":
            cv += fval
            has_cv = True
    tot = (cc if has_cc else 0.0) + (cv if has_cv else 0.0) if (has_cc or has_cv) else None
    return {
        "cc_ah": cc if has_cc else None,
        "cv_ah": cv if has_cv else None,
        "total_ah": tot,
    }


def self_check() -> None:
    from configs.cell_specs.lg_mj1_spec import AREA, L_N
    from mscc_simulation.dryout_observables import _normalized_axial_weights
    from mscc_simulation.endpoint_state import load_endpoint_checkpoint

    u_star, ocp_err = compute_verified_u_star()
    path = RESULTS / "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells/cell_14/rpt_200/continuation_tail/endpoint_checkpoint.json"
    cp = load_endpoint_checkpoint(path)
    meta = json.loads(path.read_text(encoding="utf-8"))
    eps_ref = float(meta["provenance"]["sampling_coordinates_11d"][7])
    sol = cp.native_solution
    r_ref = float(np.asarray(sol["Negative particle radius [m]"].entries, dtype=np.float64).reshape(-1)[0])
    a_int_ref = float(AREA) * float(L_N) * (3.0 * eps_ref / r_ref)

    step_data = extract_step_drive(
        sol,
        fraction=float(cp.pending_handoff.target_fraction),
        eps_s_n_ref=eps_ref,
        a_int_ref=a_int_ref,
        u_star=u_star,
    )
    # Synthetic multi-step ODE test with discontinuous jump between two steps (charge + rest)
    t1 = np.linspace(0.0, 3600.0, 121)
    a1 = 0.25 * (0.5 + 0.5 * np.sin(np.pi * t1 / 3600.0))
    b1 = 0.05 * (1.0 + 0.2 * np.cos(np.pi * t1 / 3600.0))
    t2 = np.linspace(0.0, 1800.0, 61)
    a2 = np.zeros_like(t2)
    b2 = 0.40 * np.ones_like(t2)
    recs = [
        {"t": t1, "A": a1, "B": b1, "cycle": 1, "A_int": _trapz(a1, t1), "B_int": _trapz(b1, t1), "dt_s": 3600.0},
        {"t": t2, "A": a2, "B": b2, "cycle": 1, "A_int": _trapz(a2, t2), "B_int": _trapz(b2, t2), "dt_s": 1800.0},
    ]
    z1, _, _ = integrate_step_sequence(recs, 2.0 * 3600.0, 0.25, subdivisions=1)
    z2, _, _ = integrate_step_sequence(recs, 2.0 * 3600.0, 0.25, subdivisions=2)
    c_mah = 0.5 * 0.10 * 3500.0  # worst alpha=0.10
    synth_diff_mah = abs(z1 - z2) * c_mah
    if synth_diff_mah >= 1e-2:
        raise AssertionError(f"synthetic 1x vs 2x ODE error too large: {synth_diff_mah:.6g} mAh")

    obs = load_dev_observations()
    summary = {
        "status": "passed",
        "checkpoint": str(path.with_name("native_state.pkl")),
        "ocp_numpy_pybamm_max_abs_error_v": ocp_err,
        "U_star_v": u_star,
        "W_V": W_V,
        "a_int_ref_m2": a_int_ref,
        "area_ratio_max_err": step_data["area_ratio_max_err"],
        "step_bounds_sample": step_data["bounds"],
        "synthetic_1x_vs_2x_error_mAh": synth_diff_mah,
        "development_observations": obs,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


def _run_case_simulation(case_key: str, u_star: float) -> dict[str, Any]:
    global ACTIVE_ROLE, ACTIVE_PROTOCOL
    from configs.cell_specs.lg_mj1_spec import AREA, L_N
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
        _resolve_rpt_reference,
        load_observation_qv,
    )
    from mscc_simulation.cccv_engine import JouleMj1CCCVEngine
    from mscc_simulation.composite_anode_mechanics import FROZEN_GR_SIOX_MODE_NAME
    from mscc_simulation.config import load_mscc_runtime_config
    from mscc_simulation.equation_diagnostic import EquationDiagnosticSpec
    import mscc_simulation.rpt_protocol as rpt_protocol
    from mscc_simulation.rpt_protocol import load_nominal_rpt_method_contract
    from mscc_simulation.wetted_domain_forward import (
        JouleMj1WettedDomainForward,
        build_registered_idaklu_solver,
    )
    from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020

    case = CASES[case_key]
    cid, prev, rpt = int(case["cell_id"]), int(case["previous_rpt"]), int(case["fork_rpt"])
    ckpt_prev = RESULTS / f"MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells/cell_{cid}/rpt_{prev}/continuation_tail/endpoint_checkpoint.json"
    ckpt_100 = RESULTS / f"MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells/cell_{cid}/rpt_100/continuation_tail/endpoint_checkpoint.json"
    meta = json.loads(ckpt_prev.read_text(encoding="utf-8"))
    meta_100 = json.loads(ckpt_100.read_text(encoding="utf-8"))
    provenance = meta["provenance"]
    coords = tuple(float(x) for x in provenance["sampling_coordinates_11d"])
    eps_s_n_ref = float(meta_100["provenance"]["sampling_coordinates_11d"][7])
    seven = tuple(float(x) for x in meta["seven_d_log10_values"])
    lref = float(meta["sei_reference_thickness_m"])

    sim, base, domain, _ = load_mscc_runtime_config(ROOT / DEFAULT_SIMULATION_CONFIG, root=ROOT)
    prior = load_prior_config(ROOT / DEFAULT_PRIOR_CONFIG)
    overrides = {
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
        coords=np.asarray(coords),
        prior_config=prior,
        cell_id=cid,
        rpt_cycle=prev,
        protocol_history=case["history"],
        summary_meta={"sampling_coordinates_11d": coords},
    )
    candidate = build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=draw,
        mechanistic_state=mech,
        reservoir_state=reservoir,
        seven_d_log10_values=seven,
        seven_d_role="native_checkpoint_preserved",
        plating_state_scale_mol_m3=base["plating_state_scale_mol_m3"],
        function_overrides=overrides,
    )
    if abs(float(candidate.parameter_values["Initial SEI thickness [m]"]) - lref) > 1e-18:
        raise ValueError("candidate L_SEI,ref differs from the continuation checkpoint")

    r_n_ref = float(candidate.parameter_values["Negative particle radius [m]"])
    a_int_ref = float(AREA) * float(L_N) * (3.0 * eps_s_n_ref / r_n_ref)

    equation = EquationDiagnosticSpec(
        track="joule_mj1_frozen_composite_mechanics",
        candidate_id=FROZEN_GR_SIOX_MODE_NAME,
        graphite_volume_stress_mode=FROZEN_GR_SIOX_MODE_NAME,
    )
    sc = sim["solver"]

    def solver_factory():
        return build_registered_idaklu_solver(
            rtol=float(sc["rtol"]),
            atol=float(sc["atol"]),
            root_tol=float(sc["registered_algebraic_root_tol"]),
            root_step_tol=float(sc["registered_algebraic_root_step_tol"]),
        )

    class RecordingWettedDomainForward(JouleMj1WettedDomainForward):
        capture_batch = None

        def _run(self, **kwargs):
            result = super()._run(**kwargs)
            key = kwargs["key"]
            specs = kwargs["specs"]
            starting_solution = kwargs.get("starting_solution")
            simulation = self._simulations.get(key)
            solution = getattr(simulation, "solution", None) if simulation is not None else None
            if solution is None:
                raise DataIncompleteError(f"missing simulation.solution for key={key!r}")
            step_solutions = self._new_cycle_steps(solution, None)
            if len(step_solutions) != len(specs):
                raise DataIncompleteError(
                    f"step solution count mismatch for key={key!r}: {len(step_solutions)} vs {len(specs)} specs"
                )
            batch = getattr(self, "capture_batch", None)
            for idx, (spec, step_sol) in enumerate(zip(specs, step_solutions, strict=True)):
                extracted = extract_step_drive(
                    step_sol,
                    fraction=float(self.handoff.target_fraction),
                    eps_s_n_ref=eps_s_n_ref,
                    a_int_ref=a_int_ref,
                    u_star=u_star,
                )
                CAPTURE[ACTIVE_ROLE].append({
                    "role": ACTIVE_ROLE,
                    "protocol": ACTIVE_PROTOCOL or kwargs.get("protocol_code"),
                    "key": key,
                    "cycle": int(kwargs["cycle_number"]),
                    "batch": dict(batch) if batch is not None else None,
                    "step_index": idx,
                    "phase": str(spec["phase"]),
                    **extracted,
                })
            return result

        def run_rpt_batch(self, *, batch, **kwargs):
            self.capture_batch = {k: batch.get(k) for k in ("batch_index", "mode_c_rate", "kind", "soc_index")}
            try:
                return super().run_rpt_batch(batch=batch, **kwargs)
            finally:
                self.capture_batch = None

    CAPTURE.clear()
    roles = ["parent", "b1_rpt", "b1", "b2"]
    if case_key == "c13_400":
        roles.extend(["ctrl_1cyc_D", "ctrl_1cyc_H"])
    for r in roles:
        CAPTURE[r] = []

    def factory(**kwargs):
        return RecordingWettedDomainForward(**kwargs)

    rpt_protocol.JouleMj1WettedDomainForward = RecordingWettedDomainForward
    amount_tol, volume_tol = float(domain["amount_tolerance_mol"]), float(domain["volume_tolerance_m3"])
    seven_info = {
        "seven_d_log10": list(seven),
        "seven_d_role": "native_checkpoint_preserved",
        "seven_d_source": "parent_continuation_tail",
    }

    parent = JouleMj1CCCVEngine.from_continuation_tail_checkpoint(
        ckpt_prev,
        candidate=candidate,
        sampling_coordinates_11d=coords,
        protocol_history=case["history"],
        solver_factory=solver_factory,
        var_pts=sc["var_pts"],
        amount_tolerance_mol=amount_tol,
        volume_tolerance_m3=volume_tol,
        ec_partial_molar_volume_m3_mol=float(domain["ec_partial_molar_volume_m3_mol"]),
        max_step_duration=sc["max_step_duration"],
        forward_factory=factory,
        equation_diagnostic=equation,
        seven_d_source=seven_info,
    )

    parent_caps: dict[int, dict[str, float | None]] = {}
    for cycle in range(prev + 1, rpt + 1):
        ACTIVE_ROLE = "parent"
        ACTIVE_PROTOCOL = case["prev_proto"]
        row = parent.run_cycle(cycle)
        if row.get("status") != "completed" or row.get("accepted_for_continuation") is not True:
            raise RuntimeError(f"parent cycle {cycle} failed: {row.get('status')} {row.get('failure_message')}")
        parent_caps[cycle] = _cycle_discharge_capacity_ah(row)

    reference = _resolve_rpt_reference(cell_id=cid, protocol_code=case["history"], data_dir=DATA)
    method = load_nominal_rpt_method_contract(
        ROOT / sim["source_contracts"].get("method_contract", "configs/internal/joule_mj1_rpt_protocol.json")
    )
    observation = load_observation_qv(data_dir=DATA, cell_id=cid, rpt_cycle=rpt)

    b1_rpt = parent.fork()
    ACTIVE_ROLE = "b1_rpt"
    ACTIVE_PROTOCOL = "RPT"
    rpt_record, _ = b1_rpt.run_terminal_rpt(
        rpt_cycle=rpt,
        reference=reference,
        method_contract=method,
        observation_qv=observation,
        full_two_mode=True,
        checkpoint_dir=None,
    )
    if (
        rpt_record.get("status") != "completed"
        or rpt_record.get("completed_batch_count") != 38
        or rpt_record.get("completed_step_count") != 144
    ):
        raise RuntimeError(
            f"B1 nominal RPT incomplete: status={rpt_record.get('status')}, "
            f"batches={rpt_record.get('completed_batch_count')}, steps={rpt_record.get('completed_step_count')}"
        )

    def engine_from(state_engine: Any, *, skip_rpt: bool = False, protocol_history: str | None = None):
        prov = {**state_engine.state_provenance, "rpt_cycle": rpt}
        if not skip_rpt:
            prov["scope"] = "full_nominal_rpt"
        return JouleMj1CCCVEngine(
            candidate=candidate,
            state=state_engine.state,
            boundary=state_engine.boundary,
            pending_handoff=state_engine._pending_handoff,
            mechanical_lam_increment_mol=state_engine.mechanical_lam_increment_mol,
            model_time_s=state_engine.model_time_s,
            state_provenance=prov,
            protocol_history=protocol_history or case["history"],
            solver_factory=solver_factory,
            var_pts=sc["var_pts"],
            amount_tolerance_mol=amount_tol,
            volume_tolerance_m3=volume_tol,
            ec_partial_molar_volume_m3_mol=float(domain["ec_partial_molar_volume_m3_mol"]),
            max_step_duration=sc["max_step_duration"],
            forward_factory=factory,
            equation_diagnostic=equation,
            seven_d_source=seven_info,
            allow_diagnostic_rpt_boundary_skip=skip_rpt,
        )

    b1 = engine_from(b1_rpt, skip_rpt=False)
    b2 = engine_from(parent, skip_rpt=True)
    b1_caps: dict[int, dict[str, float | None]] = {}
    b2_caps: dict[int, dict[str, float | None]] = {}
    for role, engine, cap_store in (("b1", b1, b1_caps), ("b2", b2, b2_caps)):
        ACTIVE_ROLE = role
        ACTIVE_PROTOCOL = case["cur_proto"]
        for offset, cycle in enumerate(range(rpt + 1, rpt + 21), start=1):
            row = engine.run_cycle(cycle)
            if row.get("status") != "completed" or row.get("accepted_for_continuation") is not True:
                raise RuntimeError(f"{role} cycle {cycle} failed: {row.get('status')} {row.get('failure_message')}")
            cap_store[offset] = _cycle_discharge_capacity_ah(row)

    ctrl_caps: dict[str, dict[str, float | None]] = {}
    if case_key == "c13_400":
        # M 1-cycle control strictly reuses B2 cycle 401 (exact same parent state, protocol M).
        ctrl_caps["M"] = dict(b2_caps[1])
        for proto, hist in (("D", "DMDDD"), ("H", "DMDDH")):
            ACTIVE_ROLE = f"ctrl_1cyc_{proto}"
            ACTIVE_PROTOCOL = proto
            ctrl_engine = engine_from(parent, skip_rpt=True, protocol_history=hist)
            row = ctrl_engine.run_cycle(rpt + 1)
            if row.get("status") != "completed" or row.get("accepted_for_continuation") is not True:
                raise RuntimeError(f"ctrl_1cyc_{proto} cycle {rpt + 1} failed: {row.get('status')} {row.get('failure_message')}")
            ctrl_caps[proto] = _cycle_discharge_capacity_ah(row)

    return {
        "case": case,
        "eps_s_n_ref": eps_s_n_ref,
        "r_n_ref_m": r_n_ref,
        "a_int_ref_m2": a_int_ref,
        "parent_caps": parent_caps,
        "b1_caps": b1_caps,
        "b2_caps": b2_caps,
        "ctrl_caps": ctrl_caps,
        "rpt_record": rpt_record,
    }


def _aggregate_flux_by_key(records: list[dict[str, Any]], dz_f: list[float], dz_s: list[float], c_mah: float, key_fn) -> dict[str, dict[str, float]]:
    acc: dict[str, list[float]] = {}
    for rec, df, ds in zip(records, dz_f, dz_s, strict=True):
        k = key_fn(rec)
        bucket = acc.setdefault(k, [0.0, 0.0, 0.0, 0])
        bucket[0] += df * c_mah
        bucket[1] += ds * c_mah
        bucket[2] += float(rec["dt_s"])
        bucket[3] += 1
    return {
        k: {
            "dN_f_mAh": v[0],
            "dN_s_mAh": v[1],
            "dN_tot_mAh": v[0] + v[1],
            "duration_s": v[2],
            "step_count": int(v[3]),
        }
        for k, v in sorted(acc.items())
    }


def _role_field_ranges(records: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    if not records:
        return {}
    keys_min = ("theta_s_min", "Phi_min_v", "U_n_min_v", "eta_star_min_v", "eta_sei_min_v", "eta_rxn_min_v")
    keys_max = ("theta_s_max", "Phi_max_v", "U_n_max_v", "eta_star_max_v", "eta_sei_max_v", "eta_rxn_max_v", "ell_max", "g_max", "a_max", "b_max", "A_max", "B_max")
    out: dict[str, Any] = {}
    for k in keys_min:
        out[k] = float(min(r["bounds"][k] for r in records))
    for k in keys_max:
        out[k] = float(max(r["bounds"][k] for r in records))
    return out


def _evaluate_case(case_key: str, sim_out: dict[str, Any], u_star: float, ocp_err: float) -> dict[str, Any]:
    case = sim_out["case"]
    rpt = int(case["fork_rpt"])
    rpt_record = sim_out["rpt_record"]

    parent_recs = CAPTURE["parent"]
    rpt_recs = CAPTURE["b1_rpt"]
    b1_recs = CAPTURE["b1"]
    b2_recs = CAPTURE["b2"]

    if len({r["cycle"] for r in parent_recs}) != 100:
        raise ValueError("parent trajectory must span exactly 100 cycles")
    if len({r["cycle"] for r in b1_recs}) != 20 or len({r["cycle"] for r in b2_recs}) != 20:
        raise ValueError("B1/B2 trajectories must each span exactly 20 cycles")
    if len(rpt_recs) != 144:
        raise ValueError(f"full RPT must capture exactly 144 step solutions, got {len(rpt_recs)}")

    rpt_stats = _segment_drive_stats(rpt_recs)
    if not (40.0 <= rpt_stats["duration_h"] <= 50.0):
        raise ValueError(f"full RPT duration {rpt_stats['duration_h']:.6f} h outside expected 40–50 h")

    # Baseline zero-coupling 1C CC+CV capacities and native metrics (J_0, R_0(1), E20_0)
    q_prev_0 = sim_out["parent_caps"][rpt]["total_ah"]
    q_b1_1 = sim_out["b1_caps"][1]["total_ah"]
    q_b1_11 = sim_out["b1_caps"][11]["total_ah"]
    q_b1_20 = sim_out["b1_caps"][20]["total_ah"]
    q_b2_1 = sim_out["b2_caps"][1]["total_ah"]
    if any(v is None for v in (q_prev_0, q_b1_1, q_b1_11, q_b1_20, q_b2_1)):
        raise ValueError("missing zero-coupling baseline 1C CC+CV discharge capacities")
    j0 = 1000.0 * (float(q_b1_1) - float(q_prev_0))
    r0_1 = 1000.0 * (float(q_b1_1) - float(q_b2_1))
    e20_0 = 1000.0 * ((float(q_b1_1) - float(q_b1_11)) - (10.0 / 19.0) * (float(q_b1_1) - float(q_b1_20)))

    # Cross-check against existing Exp A report if present
    exp_a_check = None
    exp_a_path = RESULTS / f"MSCC/joule_mj1_stage_a_nonlinear_m3/exp_a_rpt_fork/{case_key}/exp_a_report.json"
    if exp_a_path.is_file():
        er = json.loads(exp_a_path.read_text(encoding="utf-8"))
        em = er["metrics"]
        exp_a_check = {
            "exp_a_J0_mAh": float(em["J_mah"]["value"]),
            "exp_a_R0_1_mAh": float(em["R_mah"]["1"]["value"]),
            "exp_a_E20_0_mAh": float(em["E20_mah"]["value"]),
            "max_abs_diff_mAh": float(max(
                abs(j0 - float(em["J_mah"]["value"])),
                abs(r0_1 - float(em["R_mah"]["1"]["value"])),
                abs(e20_0 - float(em["E20_mah"]["value"])),
            )),
        }

    # Dev-only observations (strictly cells 9, 13, 14)
    obs = load_dev_observations()[case_key]
    j_obs = float(obs["J_obs_mAh"])
    e20_obs = float(obs["E20_obs_mAh"])

    # Segment drive statistics S = int A dt / int (A+B) dt
    parent_last10_recs = [r for r in parent_recs if r["cycle"] >= rpt - 9]
    parent_last1_recs = [r for r in parent_recs if r["cycle"] == rpt]
    b1_cyc1_recs = [r for r in b1_recs if r["cycle"] == rpt + 1]
    b2_cyc1_recs = [r for r in b2_recs if r["cycle"] == rpt + 1]

    rpt_sections: dict[str, Any] = {}
    for rate in (0.1, 0.5):
        for kind in ("pulse_point", "full_charge", "full_discharge"):
            sub = [r for r in rpt_recs if r["batch"] and r["batch"]["mode_c_rate"] == rate and r["batch"]["kind"] == kind]
            if sub:
                rpt_sections[f"{rate:g}C_{kind}"] = _segment_drive_stats(sub)
    rpt_by_phase: dict[str, Any] = {}
    for key_label in sorted({f"{r['batch']['mode_c_rate']:g}C_{r['batch']['kind']}_{r['phase']}" for r in rpt_recs}):
        sub = [r for r in rpt_recs if f"{r['batch']['mode_c_rate']:g}C_{r['batch']['kind']}_{r['phase']}" == key_label]
        rpt_by_phase[key_label] = _segment_drive_stats(sub)

    segment_drives: dict[str, Any] = {
        "parent_100": _segment_drive_stats(parent_recs),
        "parent_last_10": _segment_drive_stats(parent_last10_recs),
        "parent_last_1": _segment_drive_stats(parent_last1_recs),
        "full_rpt": rpt_stats,
        "full_rpt_sections": rpt_sections,
        "full_rpt_by_phase": rpt_by_phase,
        "b1_20": _segment_drive_stats(b1_recs),
        "b1_cyc1": _segment_drive_stats(b1_cyc1_recs),
        "b2_20": _segment_drive_stats(b2_recs),
        "b2_cyc1": _segment_drive_stats(b2_cyc1_recs),
    }
    if case_key == "c13_400":
        segment_drives["ctrl_1cyc_M"] = _segment_drive_stats(b2_cyc1_recs)
        segment_drives["ctrl_1cyc_D"] = _segment_drive_stats(CAPTURE["ctrl_1cyc_D"])
        segment_drives["ctrl_1cyc_H"] = _segment_drive_stats(CAPTURE["ctrl_1cyc_H"])

    # Integrate each single tau in ALL_TAUS_H for z0 in (0.0, 1.0) and subdivisions in (1, 2)
    single_tau: dict[tuple[float, float, int], dict[str, Any]] = {}
    for subdiv in (1, 2):
        for tau_h in ALL_TAUS_H:
            tau_s = tau_h * 3600.0
            for z0 in (0.0, 1.0):
                z_p, dz_p, _ = integrate_step_sequence(parent_recs, tau_s, z0, subdivisions=subdiv)
                z_r, dz_r, _ = integrate_step_sequence(rpt_recs, tau_s, z_p, subdivisions=subdiv)
                z_b1_end, dz_b1, b1_by_cyc = integrate_step_sequence(b1_recs, tau_s, z_r, subdivisions=subdiv)
                z_b2_end, dz_b2, b2_by_cyc = integrate_step_sequence(b2_recs, tau_s, z_p, subdivisions=subdiv)
                entry: dict[str, Any] = {
                    "z_parent_end": z_p,
                    "z_rpt_end": z_r,
                    "z_b1_by_offset": {off: b1_by_cyc[rpt + off] for off in range(1, 21)},
                    "z_b2_by_offset": {off: b2_by_cyc[rpt + off] for off in range(1, 21)},
                    "dz_parent": dz_p,
                    "dz_rpt": dz_r,
                    "dz_b1": dz_b1,
                    "dz_b2": dz_b2,
                }
                if case_key == "c13_400":
                    z_cd, dz_cd, _ = integrate_step_sequence(CAPTURE["ctrl_1cyc_D"], tau_s, z_p, subdivisions=subdiv)
                    z_ch, dz_ch, _ = integrate_step_sequence(CAPTURE["ctrl_1cyc_H"], tau_s, z_p, subdivisions=subdiv)
                    entry["z_ctrl_1cyc_D_end"] = z_cd
                    entry["z_ctrl_1cyc_H_end"] = z_ch
                    entry["dz_ctrl_1cyc_D"] = dz_cd
                    entry["dz_ctrl_1cyc_H"] = dz_ch
                single_tau[(tau_h, z0, subdiv)] = entry

    def eval_grid(subdiv: int) -> list[dict[str, Any]]:
        rows = []
        for alpha in ALPHAS:
            c_mol = alpha * Q_NOM_C / (2.0 * F_CONST)
            c_mah = c_mol * KAPPA_MAH_PER_MOL  # == 0.5 * alpha * 3500.0
            for tau_f_h in TAU_F_H:
                for tau_s_h in TAU_S_H:
                    corner_rows = []
                    for zf0, zs0 in CORNERS:
                        ef = single_tau[(tau_f_h, zf0, subdiv)]
                        es = single_tau[(tau_s_h, zs0, subdiv)]

                        nf_p = c_mah * ef["z_parent_end"]
                        ns_p = c_mah * es["z_parent_end"]
                        nf_r = c_mah * ef["z_rpt_end"]
                        ns_r = c_mah * es["z_rpt_end"]
                        nf_b1_1 = c_mah * ef["z_b1_by_offset"][1]
                        ns_b1_1 = c_mah * es["z_b1_by_offset"][1]
                        nf_b2_1 = c_mah * ef["z_b2_by_offset"][1]
                        ns_b2_1 = c_mah * es["z_b2_by_offset"][1]
                        nf_b1_11 = c_mah * ef["z_b1_by_offset"][11]
                        ns_b1_11 = c_mah * es["z_b1_by_offset"][11]
                        nf_b1_20 = c_mah * ef["z_b1_by_offset"][20]
                        ns_b1_20 = c_mah * es["z_b1_by_offset"][20]

                        n_p = nf_p + ns_p
                        n_r = nf_r + ns_r
                        n_b1_1 = nf_b1_1 + ns_b1_1
                        n_b2_1 = nf_b2_1 + ns_b2_1
                        n_b1_11 = nf_b1_11 + ns_b1_11
                        n_b1_20 = nf_b1_20 + ns_b1_20

                        dn_f_rpt = nf_r - nf_p
                        dn_s_rpt = ns_r - ns_p
                        diff_f_c1 = nf_b1_1 - nf_b2_1
                        diff_s_c1 = ns_b1_1 - ns_b2_1
                        dn_f_b1_20 = nf_b1_20 - nf_r
                        dn_s_b1_20 = ns_b1_20 - ns_r

                        sign_f_pass = (dn_f_rpt < 0.0) and (diff_f_c1 < 0.0) and (dn_f_b1_20 > 0.0)
                        sign_s_pass = (dn_s_rpt < 0.0) and (diff_s_c1 < 0.0) and (dn_s_b1_20 > 0.0)
                        sign_pass = sign_f_pass and sign_s_pass

                        j_hat = j0 + (n_p - n_b1_1)
                        r1_hat = r0_1 + (n_b2_1 - n_b1_1)
                        e20_hat = e20_0 + ((n_b1_11 - n_b1_1) - (10.0 / 19.0) * (n_b1_20 - n_b1_1))

                        mag_pass = (
                            (r1_hat > 0.0)
                            and (j_hat >= 20.0)
                            and (e20_hat >= 5.0)
                            and (abs(j_hat - j_obs) <= 10.0)
                            and (abs(e20_hat - e20_obs) <= 3.0)
                        )
                        corner_rows.append({
                            "corner": [zf0, zs0],
                            "z_parent_end": [ef["z_parent_end"], es["z_parent_end"]],
                            "z_rpt_end": [ef["z_rpt_end"], es["z_rpt_end"]],
                            "N_parent_end_mAh": n_p,
                            "N_rpt_end_mAh": n_r,
                            "N_b1_1_mAh": n_b1_1,
                            "N_b2_1_mAh": n_b2_1,
                            "N_b1_11_mAh": n_b1_11,
                            "N_b1_20_mAh": n_b1_20,
                            "dN_f_rpt_mAh": dn_f_rpt,
                            "dN_s_rpt_mAh": dn_s_rpt,
                            "N_f_b1_1_minus_b2_1_mAh": diff_f_c1,
                            "N_s_b1_1_minus_b2_1_mAh": diff_s_c1,
                            "dN_f_b1_20_mAh": dn_f_b1_20,
                            "dN_s_b1_20_mAh": dn_s_b1_20,
                            "J_hat_mAh": j_hat,
                            "R1_hat_mAh": r1_hat,
                            "E20_hat_mAh": e20_hat,
                            "J_err_mAh": j_hat - j_obs,
                            "E20_err_mAh": e20_hat - e20_obs,
                            "sign_f_pass": sign_f_pass,
                            "sign_s_pass": sign_s_pass,
                            "sign_pass": sign_pass,
                            "magnitude_pass": mag_pass,
                            "joint_pass": sign_pass and mag_pass,
                        })
                    # Step-by-step flux breakdown at corner (0, 0) for this grid point (and envelope spread across 4 corners)
                    ef0 = single_tau[(tau_f_h, 0.0, subdiv)]
                    es0 = single_tau[(tau_s_h, 0.0, subdiv)]
                    last1_idx = [i for i, r in enumerate(parent_recs) if r["cycle"] == rpt]
                    b1_c1_idx = [i for i, r in enumerate(b1_recs) if r["cycle"] == rpt + 1]
                    b2_c1_idx = [i for i, r in enumerate(b2_recs) if r["cycle"] == rpt + 1]
                    flux_breakdown: dict[str, Any] = {
                        "corner_reference": [0.0, 0.0],
                        "parent_last1_by_phase": _aggregate_flux_by_key(
                            [parent_recs[i] for i in last1_idx],
                            [ef0["dz_parent"][i] for i in last1_idx],
                            [es0["dz_parent"][i] for i in last1_idx],
                            c_mah,
                            lambda r: r["phase"],
                        ),
                        "rpt_by_section": _aggregate_flux_by_key(
                            rpt_recs,
                            ef0["dz_rpt"],
                            es0["dz_rpt"],
                            c_mah,
                            lambda r: f"{r['batch']['mode_c_rate']:g}C_{r['batch']['kind']}",
                        ),
                        "rpt_by_section_and_phase": _aggregate_flux_by_key(
                            rpt_recs,
                            ef0["dz_rpt"],
                            es0["dz_rpt"],
                            c_mah,
                            lambda r: f"{r['batch']['mode_c_rate']:g}C_{r['batch']['kind']}_{r['phase']}",
                        ),
                        "b1_cyc1_by_phase": _aggregate_flux_by_key(
                            [b1_recs[i] for i in b1_c1_idx],
                            [ef0["dz_b1"][i] for i in b1_c1_idx],
                            [es0["dz_b1"][i] for i in b1_c1_idx],
                            c_mah,
                            lambda r: r["phase"],
                        ),
                        "b1_20_by_phase": _aggregate_flux_by_key(
                            b1_recs,
                            ef0["dz_b1"],
                            es0["dz_b1"],
                            c_mah,
                            lambda r: r["phase"],
                        ),
                        "b2_cyc1_by_phase": _aggregate_flux_by_key(
                            [b2_recs[i] for i in b2_c1_idx],
                            [ef0["dz_b2"][i] for i in b2_c1_idx],
                            [es0["dz_b2"][i] for i in b2_c1_idx],
                            c_mah,
                            lambda r: r["phase"],
                        ),
                    }
                    if case_key == "c13_400":
                        flux_breakdown["ctrl_1cyc_D_by_phase"] = _aggregate_flux_by_key(
                            CAPTURE["ctrl_1cyc_D"], ef0["dz_ctrl_1cyc_D"], es0["dz_ctrl_1cyc_D"], c_mah, lambda r: r["phase"]
                        )
                        flux_breakdown["ctrl_1cyc_H_by_phase"] = _aggregate_flux_by_key(
                            CAPTURE["ctrl_1cyc_H"], ef0["dz_ctrl_1cyc_H"], es0["dz_ctrl_1cyc_H"], c_mah, lambda r: r["phase"]
                        )
                    rows.append({
                        "alpha": alpha,
                        "tau_f_h": tau_f_h,
                        "tau_s_h": tau_s_h,
                        "C_pool_mol": c_mol,
                        "C_pool_mAh": c_mah,
                        "by_corner": corner_rows,
                        "all4_sign_pass": all(c["sign_pass"] for c in corner_rows),
                        "all4_magnitude_pass": all(c["magnitude_pass"] for c in corner_rows),
                        "all4_joint_pass": all(c["joint_pass"] for c in corner_rows),
                        "J_hat_range_mAh": [min(c["J_hat_mAh"] for c in corner_rows), max(c["J_hat_mAh"] for c in corner_rows)],
                        "R1_hat_range_mAh": [min(c["R1_hat_mAh"] for c in corner_rows), max(c["R1_hat_mAh"] for c in corner_rows)],
                        "E20_hat_range_mAh": [min(c["E20_hat_mAh"] for c in corner_rows), max(c["E20_hat_mAh"] for c in corner_rows)],
                        "flux_breakdown": flux_breakdown,
                    })
        return rows

    grid_1x = eval_grid(1)
    grid_2x = eval_grid(2)

    # Step-halving verification across ALL 27 grid points x 4 corners x all tracked quantities
    tracked_keys = (
        "N_parent_end_mAh", "N_rpt_end_mAh", "N_b1_1_mAh", "N_b2_1_mAh", "N_b1_11_mAh", "N_b1_20_mAh",
        "dN_f_rpt_mAh", "dN_s_rpt_mAh", "N_f_b1_1_minus_b2_1_mAh", "N_s_b1_1_minus_b2_1_mAh",
        "dN_f_b1_20_mAh", "dN_s_b1_20_mAh", "J_hat_mAh", "R1_hat_mAh", "E20_hat_mAh",
    )
    max_halving_diff = 0.0
    verdicts_identical = True
    for g1, g2 in zip(grid_1x, grid_2x, strict=True):
        if (
            g1["all4_sign_pass"] != g2["all4_sign_pass"]
            or g1["all4_magnitude_pass"] != g2["all4_magnitude_pass"]
            or g1["all4_joint_pass"] != g2["all4_joint_pass"]
        ):
            verdicts_identical = False
        for c1, c2 in zip(g1["by_corner"], g2["by_corner"], strict=True):
            if (
                c1["sign_pass"] != c2["sign_pass"]
                or c1["magnitude_pass"] != c2["magnitude_pass"]
                or c1["joint_pass"] != c2["joint_pass"]
            ):
                verdicts_identical = False
            for k in tracked_keys:
                diff = abs(float(c1[k]) - float(c2[k]))
                if diff > max_halving_diff:
                    max_halving_diff = diff
    step_halving_pass = (max_halving_diff < STEP_HALVING_TOL_MAH) and verdicts_identical

    # Save per-step CSV preserving left/right boundaries, events, times, A/B integrals, and field bounds
    steps_csv_path = OUT / f"pilot_1a_v2_{case_key}_steps.csv"
    csv_fields = (
        "role", "protocol", "segment_key", "cycle", "batch_json", "step_index", "phase",
        "t_start_s", "t_end_s", "dt_s", "termination", "fw",
        "I_start_a", "I_end_a", "V_start_v", "V_end_v",
        "A_int_s", "B_int_s", "S_step",
        "theta_s_min", "theta_s_max", "Phi_min_v", "Phi_max_v",
        "U_n_min_v", "U_n_max_v", "eta_star_min_v", "eta_star_max_v",
        "eta_sei_min_v", "eta_sei_max_v", "eta_rxn_min_v", "eta_rxn_max_v",
        "ell_max", "g_max", "a_max", "b_max", "A_max", "B_max",
    )
    with steps_csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields)
        writer.writeheader()
        for role, recs in CAPTURE.items():
            for rec in recs:
                b = rec["bounds"]
                writer.writerow({
                    "role": role,
                    "protocol": rec["protocol"],
                    "segment_key": rec["key"],
                    "cycle": rec["cycle"],
                    "batch_json": json.dumps(rec["batch"], sort_keys=True) if rec["batch"] else "",
                    "step_index": rec["step_index"],
                    "phase": rec["phase"],
                    "t_start_s": f"{b['t_start_s']:.12g}",
                    "t_end_s": f"{b['t_end_s']:.12g}",
                    "dt_s": f"{rec['dt_s']:.12g}",
                    "termination": rec["termination"],
                    "fw": f"{rec['fw']:.12g}",
                    "I_start_a": f"{b['I_start_a']:.12g}",
                    "I_end_a": f"{b['I_end_a']:.12g}",
                    "V_start_v": f"{b['V_start_v']:.12g}",
                    "V_end_v": f"{b['V_end_v']:.12g}",
                    "A_int_s": f"{rec['A_int']:.12g}",
                    "B_int_s": f"{rec['B_int']:.12g}",
                    "S_step": "" if rec["S_step"] is None else f"{rec['S_step']:.12g}",
                    **{k: f"{b[k]:.12g}" for k in csv_fields[19:]},
                })

    # Save compact step-indexed trajectory archive (.npz) for reproducible post-hoc inspection
    npz_path = OUT / f"pilot_1a_v2_{case_key}_trajectory.npz"
    flat_t, flat_A, flat_B, flat_I, flat_V, step_offsets = [], [], [], [], [], [0]
    for role in CAPTURE:
        for rec in CAPTURE[role]:
            flat_t.append(rec["t"])
            flat_A.append(rec["A"])
            flat_B.append(rec["B"])
            flat_I.append(rec["I_a"])
            flat_V.append(rec["V_v"])
            step_offsets.append(step_offsets[-1] + len(rec["t"]))
    np.savez_compressed(
        npz_path,
        t=np.concatenate(flat_t),
        A=np.concatenate(flat_A),
        B=np.concatenate(flat_B),
        I_a=np.concatenate(flat_I),
        V_v=np.concatenate(flat_V),
        step_offsets=np.asarray(step_offsets, dtype=np.int64),
    )

    # Compact grid_2x summary (full 1x grid + 2x diff stats already checked)
    passing_sign = [
        {"alpha": g["alpha"], "tau_f_h": g["tau_f_h"], "tau_s_h": g["tau_s_h"]}
        for g in grid_1x
        if g["all4_sign_pass"]
    ]
    passing_joint = [
        {"alpha": g["alpha"], "tau_f_h": g["tau_f_h"], "tau_s_h": g["tau_s_h"]}
        for g in grid_1x
        if g["all4_joint_pass"]
    ]

    all_area_errs = [r["area_ratio_max_err"] for recs in CAPTURE.values() for r in recs]
    return {
        "status": "completed",
        "case": case_key,
        "identity": case,
        "constants": {
            "F_C_mol": F_CONST,
            "R_J_mol_K": R_GAS,
            "T_K": TEMP_K,
            "w_V": W_V,
            "U_star_V": u_star,
            "U_star_theta": 0.70,
            "ocp_numpy_pybamm_max_abs_error_v": ocp_err,
            "Q_nom_C": Q_NOM_C,
            "kappa_mAh_mol": KAPPA_MAH_PER_MOL,
            "eps_s_n_ref": sim_out["eps_s_n_ref"],
            "r_n_ref_m": sim_out["r_n_ref_m"],
            "A_int_ref_m2": sim_out["a_int_ref_m2"],
            "area_ratio_max_err": float(max(all_area_errs)),
        },
        "full_rpt_batch_count": rpt_record.get("completed_batch_count"),
        "full_rpt_step_count": rpt_record.get("completed_step_count"),
        "baseline_zero_coupling": {
            "q_prev_ah": q_prev_0,
            "q_b1_1_ah": q_b1_1,
            "q_b1_11_ah": q_b1_11,
            "q_b1_20_ah": q_b1_20,
            "q_b2_1_ah": q_b2_1,
            "J_0_mAh": j0,
            "R_0_1_mAh": r0_1,
            "E20_0_mAh": e20_0,
            "b1_cycle_capacities_ah": {str(k): v for k, v in sim_out["b1_caps"].items()},
            "b2_cycle_capacities_ah": {str(k): v for k, v in sim_out["b2_caps"].items()},
            "ctrl_1cyc_capacities_ah": sim_out["ctrl_caps"],
            "exp_a_baseline_crosscheck": exp_a_check,
        },
        "dev_observations": obs,
        "segment_drives": segment_drives,
        "raw_field_ranges_by_role": {role: _role_field_ranges(recs) for role, recs in CAPTURE.items()},
        "step_halving_check": {
            "max_abs_diff_mAh": max_halving_diff,
            "tolerance_mAh": STEP_HALVING_TOL_MAH,
            "verdicts_identical_1x_vs_2x": verdicts_identical,
            "pass": step_halving_pass,
        },
        "grid_1x": grid_1x,
        "passing_sign_grid_points_count": len(passing_sign),
        "passing_sign_grid_points": passing_sign,
        "passing_joint_grid_points_count": len(passing_joint),
        "passing_joint_grid_points": passing_joint,
        "case_gate_pass": step_halving_pass and len(passing_joint) > 0,
        "artifacts": {
            "steps_csv": str(steps_csv_path),
            "trajectory_npz": str(npz_path),
        },
    }


def aggregate_cases() -> dict[str, Any]:
    """Evaluate cross-case ordering, step-halving, sign, and magnitude gates across c9, c14, c13."""
    loaded: dict[str, dict[str, Any]] = {}
    for case_key in ("c9_400", "c14_300", "c13_400"):
        path = OUT / f"pilot_1a_v2_{case_key}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing case result: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "completed":
            raise RuntimeError(f"case {case_key} did not complete: status={payload.get('status')}")
        loaded[case_key] = payload

    # 1. Step-halving check across all 3 cases
    halving = {k: v["step_halving_check"] for k, v in loaded.items()}
    halving_all_pass = all(h["pass"] for h in halving.values())

    # 2. Ordering gate
    s_b1_m = loaded["c13_400"]["segment_drives"]["b1_20"]["S"]
    s_b1_d = loaded["c14_300"]["segment_drives"]["b1_20"]["S"]
    s_b1_h = loaded["c9_400"]["segment_drives"]["b1_20"]["S"]
    s_1c_m = loaded["c13_400"]["segment_drives"]["ctrl_1cyc_M"]["S"]
    s_1c_d = loaded["c13_400"]["segment_drives"]["ctrl_1cyc_D"]["S"]
    s_1c_h = loaded["c13_400"]["segment_drives"]["ctrl_1cyc_H"]["S"]
    s_rpt = {k: loaded[k]["segment_drives"]["full_rpt"]["S"] for k in ("c9_400", "c14_300", "c13_400")}
    max_s_rpt = max(s_rpt.values())
    min_s_m = min(s_b1_m, s_1c_m)

    b1_order_pass = (s_b1_m < s_b1_d < s_b1_h)
    ctrl_order_pass = (s_1c_m < s_1c_d < s_1c_h)
    rpt_half_m_pass = (max_s_rpt <= 0.5 * min_s_m)
    ordering_pass = b1_order_pass and ctrl_order_pass and rpt_half_m_pass

    # 3. Joint grid search across all 3 cases x all 4 initial corners
    by_key: dict[tuple[float, float, float], dict[str, dict[str, Any]]] = {}
    for case_key, payload in loaded.items():
        for row in payload["grid_1x"]:
            gk = (float(row["alpha"]), float(row["tau_f_h"]), float(row["tau_s_h"]))
            by_key.setdefault(gk, {})[case_key] = row

    joint_table = []
    common_sign_pass = []
    common_joint_pass = []
    for gk in sorted(by_key):
        alpha, tau_f_h, tau_s_h = gk
        per_case = by_key[gk]
        all3_sign = all(per_case[k]["all4_sign_pass"] for k in ("c9_400", "c14_300", "c13_400"))
        all3_mag = all(per_case[k]["all4_magnitude_pass"] for k in ("c9_400", "c14_300", "c13_400"))
        all3_joint = all3_sign and all3_mag

        all_corners = [c for k in ("c9_400", "c14_300", "c13_400") for c in per_case[k]["by_corner"]]
        max_abs_j_err = max(abs(c["J_err_mAh"]) for c in all_corners)
        max_abs_e20_err = max(abs(c["E20_err_mAh"]) for c in all_corners)
        min_r1 = min(c["R1_hat_mAh"] for c in all_corners)
        min_j = min(c["J_hat_mAh"] for c in all_corners)
        min_e20 = min(c["E20_hat_mAh"] for c in all_corners)
        rec = {
            "alpha": alpha,
            "tau_f_h": tau_f_h,
            "tau_s_h": tau_s_h,
            "all3_all4_sign_pass": all3_sign,
            "all3_all4_magnitude_pass": all3_mag,
            "all3_all4_joint_pass": all3_joint,
            "passing_cases_sign": sum(int(per_case[k]["all4_sign_pass"]) for k in ("c9_400", "c14_300", "c13_400")),
            "passing_cases_joint": sum(int(per_case[k]["all4_joint_pass"]) for k in ("c9_400", "c14_300", "c13_400")),
            "passing_case_corners_sign_of_12": sum(int(c["sign_pass"]) for c in all_corners),
            "passing_case_corners_joint_of_12": sum(int(c["joint_pass"]) for c in all_corners),
            "max_abs_J_err_mAh": max_abs_j_err,
            "max_abs_E20_err_mAh": max_abs_e20_err,
            "min_R1_hat_mAh": min_r1,
            "min_J_hat_mAh": min_j,
            "min_E20_hat_mAh": min_e20,
            "per_case_ranges": {
                k: {
                    "J_hat_mAh": per_case[k]["J_hat_range_mAh"],
                    "R1_hat_mAh": per_case[k]["R1_hat_range_mAh"],
                    "E20_hat_mAh": per_case[k]["E20_hat_range_mAh"],
                    "sign_pass": per_case[k]["all4_sign_pass"],
                    "mag_pass": per_case[k]["all4_magnitude_pass"],
                }
                for k in ("c9_400", "c14_300", "c13_400")
            },
        }
        joint_table.append(rec)
        if all3_sign:
            common_sign_pass.append(rec)
        if all3_joint:
            common_joint_pass.append(rec)

    verdict = "PASS" if (halving_all_pass and ordering_pass and len(common_joint_pass) >= 1) else "VETO"
    summary = {
        "verdict": verdict,
        "coupling_admission_granted": verdict == "PASS",
        "step_halving_all_pass": halving_all_pass,
        "step_halving_by_case": halving,
        "ordering_gate": {
            "pass": ordering_pass,
            "b1_20_S_M_D_H": {"M_c13": s_b1_m, "D_c14": s_b1_d, "H_c9": s_b1_h, "pass": b1_order_pass},
            "ctrl_1cyc_c13_S_M_D_H": {"M": s_1c_m, "D": s_1c_d, "H": s_1c_h, "pass": ctrl_order_pass},
            "rpt_S_by_case": s_rpt,
            "max_S_rpt": max_s_rpt,
            "min_S_M": min_s_m,
            "ratio_max_S_rpt_over_min_S_M": max_s_rpt / min_s_m if min_s_m > 0 else None,
            "rpt_le_half_M_pass": rpt_half_m_pass,
        },
        "common_sign_passing_count": len(common_sign_pass),
        "common_joint_passing_count": len(common_joint_pass),
        "common_joint_passing_points": common_joint_pass,
        "best_by_max_err": sorted(joint_table, key=lambda r: (not r["all3_all4_sign_pass"], r["max_abs_J_err_mAh"] / 10.0 + r["max_abs_E20_err_mAh"] / 3.0))[:10],
        "full_grid_summary": joint_table,
    }
    out_path = OUT / "pilot_1a_v2_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": verdict,
        "ordering_gate": summary["ordering_gate"],
        "step_halving_all_pass": halving_all_pass,
        "common_sign_passing_count": len(common_sign_pass),
        "common_joint_passing_count": len(common_joint_pass),
        "summary_json": str(out_path),
    }, indent=2, sort_keys=True))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=tuple(CASES))
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if args.aggregate:
        aggregate_cases()
        return
    if not args.case:
        parser.error("one of --case, --self-check, or --aggregate is required")
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        u_star, ocp_err = compute_verified_u_star()
        sim_out = _run_case_simulation(args.case, u_star)
        result = _evaluate_case(args.case, sim_out, u_star, ocp_err)
    except DataIncompleteError as exc:
        result = {
            "status": "data_incomplete",
            "case": args.case,
            "failure": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    except Exception as exc:
        result = {
            "status": "failed",
            "case": args.case,
            "failure": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    target = OUT / f"pilot_1a_v2_{args.case}.json"
    target.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "case": args.case,
        "output": str(target),
        "case_gate_pass": result.get("case_gate_pass"),
        "passing_sign_grid_points_count": result.get("passing_sign_grid_points_count"),
        "passing_joint_grid_points_count": result.get("passing_joint_grid_points_count"),
    }, indent=2, sort_keys=True))
    if result["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
