"""Analytical quasi-static capacity window Q_eq and pre-solve local features (Layer 2)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any

import numpy as np

from configs.cell_specs import lg_mj1_spec as mj1
from mscc_simulation.endpoint_initial_state import extract_native_particle_fields
from mscc_simulation.endpoint_state import NativeEndpointContext, load_endpoint_checkpoint


FEATURE_SET_NAMES = (
    "baseline_14d",
    "qeq_window",
    "qeq_local_compact",
    "qeq_local_phys",
)


def _eval_ocp_diff(theta_n: np.ndarray, theta_p: np.ndarray) -> np.ndarray:
    """Evaluate registered MJ1 equilibrium voltage U_p(theta_p) - U_n(theta_n)."""
    import pybamm

    tn = np.asarray(theta_n, dtype=np.float64)
    tp = np.asarray(theta_p, dtype=np.float64)
    u_p = np.asarray(mj1.cathode_ocp_mj1(pybamm.Array(tp)).evaluate(), dtype=np.float64).reshape(tp.shape)
    u_n = np.asarray(mj1.anode_ocp_mj1(pybamm.Array(tn)).evaluate(), dtype=np.float64).reshape(tn.shape)
    return u_p - u_n


def _bisect_ocv_root(
    *,
    target_v: float,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    feasible: np.ndarray,
    tn0: np.ndarray,
    tp0: np.ndarray,
    cn: np.ndarray,
    cp: np.ndarray,
    n_iter: int = 48,
) -> np.ndarray:
    """Vectorized bisection for monotonically decreasing U_p(tp(q)) - U_n(tn(q)) = target_v."""
    roots = np.full(len(q_lo), np.nan, dtype=np.float64)
    idx = np.flatnonzero(feasible)
    if idx.size == 0:
        return roots
    lo = q_lo[idx].copy()
    hi = q_hi[idx].copy()
    tn_i = tn0[idx]
    tp_i = tp0[idx]
    cn_i = cn[idx]
    cp_i = cp[idx]
    for _ in range(int(n_iter)):
        mid = 0.5 * (lo + hi)
        v_mid = _eval_ocp_diff(tn_i - mid / cn_i, tp_i + mid / cp_i)
        above = v_mid >= target_v
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    roots[idx] = 0.5 * (lo + hi)
    return roots


def compute_quasi_static_capacity_window(
    theta: np.ndarray,
    accessible_fraction: float | np.ndarray,
    *,
    stoich_margin: float = 0.0,
) -> dict[str, np.ndarray]:
    """Compute bipolar quasi-static capacity window Q_eq = q_2.5 - q_4.2 from pre-solve 11D coords."""
    coords = np.asarray(theta, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 11 or coords.shape[0] < 1:
        raise ValueError(f"theta must have shape (K, 11) with K >= 1, got {coords.shape}")
    if not np.isfinite(coords).all():
        raise ValueError("theta must contain only finite values")
    n = len(coords)
    frac = np.broadcast_to(np.asarray(accessible_fraction, dtype=np.float64), (n,)).copy()
    if not np.isfinite(frac).all() or np.any((frac <= 0.0) | (frac > 1.0)):
        raise ValueError("accessible_fraction must lie in (0, 1]")
    if not math.isfinite(float(stoich_margin)) or stoich_margin < 0.0 or stoich_margin >= 0.1:
        raise ValueError("stoich_margin must lie in [0, 0.1)")

    eps_n = coords[:, 7]
    eps_p = coords[:, 8]
    tn0 = coords[:, 9]
    tp0 = coords[:, 10]
    if np.any(eps_n <= 0.0) or np.any(eps_p <= 0.0):
        raise ValueError("active material volume fractions eps_s_n and eps_s_p must be positive")
    if np.any((tn0 < 0.0) | (tn0 > 1.0) | (tp0 < 0.0) | (tp0 > 1.0)):
        raise ValueError("initial stoichiometries theta_n0 and theta_p0 must lie in [0, 1]")
    r_f_vals = np.power(10.0, coords[:, 6])
    if not np.isfinite(r_f_vals).all() or np.any(r_f_vals <= 0.0):
        raise ValueError("R_f = 10**log10_r_f must be finite and strictly positive")

    scale_n = float(mj1.FARADAY * mj1.AREA * mj1.L_N * mj1.CS_MAX_N) / 3600.0
    scale_p = float(mj1.FARADAY * mj1.AREA * mj1.L_P * mj1.CS_MAX_P) / 3600.0
    cn = frac * eps_n * scale_n
    cp = frac * eps_p * scale_p

    lo_s = float(stoich_margin)
    hi_s = 1.0 - float(stoich_margin)
    q_min = np.maximum(-cp * (tp0 - lo_s), -cn * (hi_s - tn0))
    q_max = np.minimum(cn * (tn0 - lo_s), cp * (hi_s - tp0))

    v_q0 = _eval_ocp_diff(tn0, tp0)
    v_q_min = _eval_ocp_diff(tn0 - q_min / cn, tp0 + q_min / cp)
    v_q_max = _eval_ocp_diff(tn0 - q_max / cn, tp0 + q_max / cp)

    v_ub = float(mj1.V_CUT_UB)
    v_lb = float(mj1.V_CUT_LB)
    margin_42 = v_q_min - v_ub
    margin_25 = v_lb - v_q_max

    domain_ok = np.isfinite(v_q_min) & np.isfinite(v_q_max) & (q_max >= q_min)
    root_42_feasible = domain_ok & (v_q_min >= v_ub) & (v_q_max <= v_ub)
    root_25_feasible = domain_ok & (v_q_min >= v_lb) & (v_q_max <= v_lb)
    both_feasible = root_42_feasible & root_25_feasible

    q_42_raw = _bisect_ocv_root(
        target_v=v_ub,
        q_lo=q_min,
        q_hi=q_max,
        feasible=root_42_feasible,
        tn0=tn0,
        tp0=tp0,
        cn=cn,
        cp=cp,
    )
    q_25_raw = _bisect_ocv_root(
        target_v=v_lb,
        q_lo=q_min,
        q_hi=q_max,
        feasible=root_25_feasible,
        tn0=tn0,
        tp0=tp0,
        cn=cn,
        cp=cp,
    )
    q_eq_raw = q_25_raw - q_42_raw

    q_42_bounded = np.where(
        root_42_feasible,
        q_42_raw,
        np.where(v_q_min < v_ub, q_min, q_max),
    )
    q_25_bounded = np.where(
        root_25_feasible,
        q_25_raw,
        np.where(v_q_max > v_lb, q_max, q_min),
    )
    q_eq_bounded = q_25_bounded - q_42_bounded

    return {
        "c_n_ah": cn,
        "c_p_ah": cp,
        "q_min_ah": q_min,
        "q_max_ah": q_max,
        "v_at_q0_v": v_q0,
        "v_at_q_min_v": v_q_min,
        "v_at_q_max_v": v_q_max,
        "margin_42_v": margin_42,
        "margin_25_v": margin_25,
        "root_42_feasible": root_42_feasible,
        "root_25_feasible": root_25_feasible,
        "both_roots_feasible": both_feasible,
        "q_42_raw_ah": q_42_raw,
        "q_25_raw_ah": q_25_raw,
        "q_eq_raw_ah": q_eq_raw,
        "q_42_bounded_ah": q_42_bounded,
        "q_25_bounded_ah": q_25_bounded,
        "q_eq_bounded_ah": q_eq_bounded,
        "qmax_anode_limited": (cn * (tn0 - lo_s)) <= (cp * (hi_s - tp0)),
    }


def _last_state_scalar(last_state: Any, name: str) -> float:
    val = np.asarray(last_state[name].data, dtype=np.float64).reshape(-1)
    if val.size != 1 or not np.isfinite(val[0]):
        raise ValueError(f"native checkpoint scalar {name!r} is missing or non-finite")
    return float(val[0])


def _electrode_pre_solve_stats(
    eps_native: np.ndarray,
    c_native: np.ndarray,
    axial_weights: np.ndarray,
    radial_weights: np.ndarray,
    *,
    c_s_max: float,
) -> dict[str, float]:
    eps_arr = np.asarray(eps_native, dtype=np.float64)
    c_arr = np.asarray(c_native, dtype=np.float64)
    ax_arr = np.asarray(axial_weights, dtype=np.float64)
    rad_arr = np.asarray(radial_weights, dtype=np.float64)
    if (
        eps_arr.ndim != 1
        or eps_arr.size < 1
        or c_arr.ndim != 2
        or c_arr.shape[0] != eps_arr.size
        or c_arr.shape[1] < 1
        or ax_arr.shape != eps_arr.shape
        or rad_arr.shape != (c_arr.shape[1],)
    ):
        raise ValueError("native electrode field shapes are malformed")
    if (
        not np.isfinite(eps_arr).all()
        or not np.isfinite(c_arr).all()
        or not np.isfinite(ax_arr).all()
        or not np.isfinite(rad_arr).all()
        or not math.isfinite(float(c_s_max))
        or float(c_s_max) <= 0.0
    ):
        raise ValueError("native electrode fields and c_s_max must be finite and positive")
    if np.any(eps_arr <= 0.0) or np.any(eps_arr > 1.0):
        raise ValueError("native active material volume fraction must lie in (0, 1]")
    if np.any(ax_arr < 0.0) or float(ax_arr.sum()) <= 0.0:
        raise ValueError("native axial weights must be nonnegative with positive sum")
    if np.any(rad_arr < 0.0) or float(rad_arr.sum()) <= 0.0:
        raise ValueError("native radial weights must be nonnegative with positive sum")

    ax_w = ax_arr / float(ax_arr.sum())
    rad_w = rad_arr / float(rad_arr.sum())
    eps_mean = float(np.dot(ax_w, eps_arr))
    if not math.isfinite(eps_mean) or eps_mean <= 0.0:
        raise ValueError("native active material volume fraction mean must be positive")
    eps_w = (ax_w * eps_arr) / eps_mean
    c_rad_mean_x = c_arr @ rad_w
    c_surf_x = c_arr[:, -1]
    c_mean = float(np.dot(eps_w, c_rad_mean_x))
    delta_c_surf_mean = float(np.dot(eps_w, c_surf_x - c_rad_mean_x))
    return {
        "eps_native_mean": eps_mean,
        "eps_native_max": float(eps_arr.max()),
        "c_native_mean": c_mean,
        "c_native_min": float(c_arr.min()),
        "c_native_max": float(c_arr.max()),
        "delta_c_surf_mean": delta_c_surf_mean,
        "delta_theta_surf_mean": delta_c_surf_mean / float(c_s_max),
        "c_axial_std": float(np.sqrt(np.dot(eps_w, (c_rad_mean_x - c_mean) ** 2))),
    }


def extract_context_local_summary(ctx: NativeEndpointContext) -> dict[str, Any]:
    """Extract strictly pre-solve local fields and boundary scalars from a live NativeEndpointContext."""
    sol = ctx.native_solution
    last_state = getattr(sol, "last_state", None)
    if last_state is None or not getattr(sol, "all_models", None):
        raise ValueError("native endpoint context lacks a solved last_state or model")
    fraction = float(ctx.boundary.accessible_fraction)
    if not math.isfinite(fraction) or not (0.0 < fraction <= 1.0):
        raise ValueError(f"native accessible_fraction must lie in (0, 1], got {fraction!r}")
    sei_ref_m = float(ctx.sei_reference_thickness_m)
    if not math.isfinite(sei_ref_m) or sei_ref_m <= 0.0:
        raise ValueError(f"sei_reference_thickness_m must be finite and positive, got {sei_ref_m!r}")
    model = sol.all_models[-1]
    native = extract_native_particle_fields(sol, target_model=model)

    l_sei_m = _last_state_scalar(last_state, "X-averaged negative SEI thickness [m]")
    eps_e_n = _last_state_scalar(last_state, "X-averaged negative electrode porosity")
    eps_e_p = _last_state_scalar(last_state, "X-averaged positive electrode porosity")
    if l_sei_m <= 0.0:
        raise ValueError(f"native X-averaged negative SEI thickness must be positive, got {l_sei_m!r}")
    if not (0.0 < eps_e_n <= 1.0) or not (0.0 < eps_e_p <= 1.0):
        raise ValueError("native electrode porosities must lie in (0, 1]")

    n_stats = _electrode_pre_solve_stats(
        native.negative_eps_s,
        native.negative_c_s_mol_m3,
        native.negative_axial_weights,
        native.negative_radial_weights,
        c_s_max=float(mj1.CS_MAX_N),
    )
    p_stats = _electrode_pre_solve_stats(
        native.positive_eps_s,
        native.positive_c_s_mol_m3,
        native.positive_axial_weights,
        native.positive_radial_weights,
        c_s_max=float(mj1.CS_MAX_P),
    )
    return {
        "cell_id": int(ctx.cell_id),
        "rpt_cycle": int(ctx.rpt_cycle),
        "accessible_fraction": fraction,
        "sei_reference_thickness_m": sei_ref_m,
        "l_sei_m": l_sei_m,
        "l_sei_ratio_5nm": l_sei_m / 5e-9,
        "eps_e_n": eps_e_n,
        "eps_e_p": eps_e_p,
        "negative": n_stats,
        "positive": p_stats,
    }


def extract_checkpoint_local_summary(checkpoint_path: str | Path) -> dict[str, Any]:
    """Extract strictly pre-solve local fields and boundary scalars from a native checkpoint."""
    ckpt = load_endpoint_checkpoint(checkpoint_path)
    ctx = NativeEndpointContext.from_rpt_checkpoint(ckpt)
    return extract_context_local_summary(ctx)


def build_layer2_feature_matrix(
    theta: np.ndarray,
    checkpoint_summary: Mapping[str, Any],
    *,
    feature_set: str = "qeq_local_phys",
    qeq_window: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Assemble strictly pre-solve Layer-2 features for candidate 11D particles."""
    if feature_set not in FEATURE_SET_NAMES:
        raise ValueError(f"feature_set must be one of {FEATURE_SET_NAMES}, got {feature_set!r}")
    coords = np.asarray(theta, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 11 or coords.shape[0] < 1:
        raise ValueError(f"theta must have shape (K, 11) with K >= 1, got {coords.shape}")
    if not np.isfinite(coords).all():
        raise ValueError("theta must contain only finite values")
    if np.any(coords[:, 7] <= 0.0) or np.any(coords[:, 8] <= 0.0):
        raise ValueError("active material volume fractions eps_s_n and eps_s_p must be positive")
    r_f_vals = np.power(10.0, coords[:, 6])
    if not np.isfinite(r_f_vals).all() or np.any(r_f_vals <= 0.0):
        raise ValueError("R_f = 10**log10_r_f must be finite and strictly positive")
    k = len(coords)
    fraction = float(checkpoint_summary["accessible_fraction"])
    if not math.isfinite(fraction) or not (0.0 < fraction <= 1.0):
        raise ValueError(f"accessible_fraction must lie in (0, 1], got {fraction!r}")
    if "r_f_ohm_m2" in checkpoint_summary:
        r_f_override = float(checkpoint_summary["r_f_ohm_m2"])
        if not math.isfinite(r_f_override) or r_f_override <= 0.0:
            raise ValueError(f"r_f_ohm_m2 must be finite and positive, got {r_f_override!r}")

    if feature_set == "baseline_14d":
        from identification_11d.endpoint_evaluation import capacity_features

        return capacity_features(coords, fraction)

    qeq = (
        qeq_window
        if qeq_window is not None
        else compute_quasi_static_capacity_window(coords, fraction)
    )
    if not np.isfinite(qeq["q_eq_bounded_ah"]).all():
        raise ValueError("qeq_window contains non-finite q_eq_bounded_ah")
    base_qeq = np.column_stack(
        (
            coords,
            np.full(k, fraction, dtype=np.float64),
            qeq["q_eq_bounded_ah"],
            qeq["q_25_bounded_ah"],
            qeq["q_42_bounded_ah"],
            qeq["c_n_ah"],
            qeq["c_p_ah"],
            qeq["v_at_q0_v"],
            qeq["margin_42_v"],
            qeq["margin_25_v"],
            qeq["root_42_feasible"].astype(np.float64),
            qeq["root_25_feasible"].astype(np.float64),
        )
    )
    if feature_set == "qeq_window":
        if not np.isfinite(base_qeq).all():
            raise ValueError("base_qeq feature matrix contains non-finite values")
        return base_qeq

    n_st = checkpoint_summary["negative"]
    p_st = checkpoint_summary["positive"]
    l_sei_ratio = float(checkpoint_summary["l_sei_ratio_5nm"])
    l_sei_m = float(checkpoint_summary["l_sei_m"])
    eps_e_n = float(checkpoint_summary["eps_e_n"])
    eps_e_p = float(checkpoint_summary["eps_e_p"])
    if not math.isfinite(l_sei_m) or l_sei_m <= 0.0:
        raise ValueError(f"l_sei_m must be finite and positive, got {l_sei_m!r}")
    if not math.isfinite(l_sei_ratio) or l_sei_ratio <= 0.0:
        raise ValueError(f"l_sei_ratio_5nm must be finite and positive, got {l_sei_ratio!r}")
    if not math.isfinite(eps_e_n) or not (0.0 < eps_e_n <= 1.0):
        raise ValueError(f"eps_e_n must lie in (0, 1], got {eps_e_n!r}")
    if not math.isfinite(eps_e_p) or not (0.0 < eps_e_p <= 1.0):
        raise ValueError(f"eps_e_p must lie in (0, 1], got {eps_e_p!r}")
    for side_name, side_st in (("negative", n_st), ("positive", p_st)):
        eps_mean_val = float(side_st["eps_native_mean"])
        if not math.isfinite(eps_mean_val) or eps_mean_val <= 0.0:
            raise ValueError(f"{side_name}.eps_native_mean must be finite and positive")
        for stat_key in (
            "eps_native_max",
            "c_native_mean",
            "c_native_min",
            "c_native_max",
            "delta_theta_surf_mean",
            "c_axial_std",
        ):
            stat_val = float(side_st[stat_key])
            if not math.isfinite(stat_val):
                raise ValueError(f"{side_name}.{stat_key} must be finite")
    l_sei_nm = l_sei_m * 1e9

    log10_r_f_eff = coords[:, 6] + np.log10(l_sei_ratio)
    d_e_eff = coords[:, 4] * (eps_e_n ** float(mj1.BRUGGEMAN))
    sigma_e_eff = coords[:, 5] * (eps_e_n ** float(mj1.BRUGGEMAN))
    d_e_eff_p = coords[:, 4] * (eps_e_p ** float(mj1.BRUGGEMAN))

    vol_n = float(mj1.AREA) * fraction * float(mj1.L_N)
    vol_p = float(mj1.AREA) * fraction * float(mj1.L_P)
    delta_li_n = vol_n * (
        coords[:, 7] * float(mj1.CS_MAX_N) * coords[:, 9]
        - float(n_st["eps_native_mean"]) * float(n_st["c_native_mean"])
    )
    delta_li_p = vol_p * (
        coords[:, 8] * float(mj1.CS_MAX_P) * coords[:, 10]
        - float(p_st["eps_native_mean"]) * float(p_st["c_native_mean"])
    )
    delta_li_total = delta_li_n + delta_li_p

    if feature_set == "qeq_local_compact":
        return np.column_stack(
            (
                coords,
                np.full(k, fraction, dtype=np.float64),
                qeq["q_eq_bounded_ah"],
                qeq["q_25_bounded_ah"],
                qeq["q_42_bounded_ah"],
                qeq["c_n_ah"],
                qeq["c_p_ah"],
                qeq["v_at_q0_v"],
                qeq["margin_42_v"],
                qeq["margin_25_v"],
                np.full(k, float(n_st["delta_theta_surf_mean"]), dtype=np.float64),
                np.full(k, float(p_st["delta_theta_surf_mean"]), dtype=np.float64),
                log10_r_f_eff,
                np.full(k, eps_e_n, dtype=np.float64),
                d_e_eff,
                sigma_e_eff,
                delta_li_total,
            )
        )

    # Full qeq_local_phys feature set
    c_offset_n = float(mj1.CS_MAX_N) * coords[:, 9] - float(n_st["c_native_mean"])
    c_offset_p = float(mj1.CS_MAX_P) * coords[:, 10] - float(p_st["c_native_mean"])
    eps_after_max_n = float(n_st["eps_native_max"]) * (coords[:, 7] / float(n_st["eps_native_mean"]))
    eps_after_max_p = float(p_st["eps_native_max"]) * (coords[:, 8] / float(p_st["eps_native_mean"]))
    c_after_min_n = float(n_st["c_native_min"]) + c_offset_n
    c_after_max_n = float(n_st["c_native_max"]) + c_offset_n
    c_after_min_p = float(p_st["c_native_min"]) + c_offset_p
    c_after_max_p = float(p_st["c_native_max"]) + c_offset_p
    proj_feasible = (
        (eps_after_max_n <= 1.0 - float(mj1.EPSE_N))
        & (eps_after_max_p <= 1.0 - float(mj1.EPSE_P))
        & (c_after_min_n >= 0.0)
        & (c_after_max_n <= float(mj1.CS_MAX_N))
        & (c_after_min_p >= 0.0)
        & (c_after_max_p <= float(mj1.CS_MAX_P))
    ).astype(np.float64)

    log10_inv_tau_n = coords[:, 0] - 2.0 * np.log10(float(mj1.RP_N))
    log10_inv_tau_p = coords[:, 1] - 2.0 * np.log10(float(mj1.RP_P))
    i0_scale_n = coords[:, 2] + 0.5 * np.log10(np.clip(coords[:, 9] * (1.0 - coords[:, 9]), 1e-6, 0.25))
    i0_scale_p = coords[:, 3] + 0.5 * np.log10(np.clip(coords[:, 10] * (1.0 - coords[:, 10]), 1e-6, 0.25))

    return np.column_stack(
        (
            base_qeq,
            np.full(k, float(n_st["delta_theta_surf_mean"]), dtype=np.float64),
            np.full(k, float(p_st["delta_theta_surf_mean"]), dtype=np.float64),
            np.full(k, float(n_st["c_axial_std"]) / float(mj1.CS_MAX_N), dtype=np.float64),
            np.full(k, float(p_st["c_axial_std"]) / float(mj1.CS_MAX_P), dtype=np.float64),
            log10_r_f_eff,
            np.full(k, l_sei_nm, dtype=np.float64),
            np.full(k, eps_e_n, dtype=np.float64),
            np.full(k, eps_e_p, dtype=np.float64),
            d_e_eff,
            d_e_eff_p,
            sigma_e_eff,
            log10_inv_tau_n,
            log10_inv_tau_p,
            i0_scale_n,
            i0_scale_p,
            delta_li_n,
            delta_li_p,
            delta_li_total,
            proj_feasible,
        )
    )
