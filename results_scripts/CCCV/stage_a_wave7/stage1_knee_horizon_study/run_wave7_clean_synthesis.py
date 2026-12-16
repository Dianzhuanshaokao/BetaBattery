#!/usr/bin/env python3
"""Wave 7A clean synthesis: exact cccv_interval_model Ridge+ET weighting
for a0_base vs b1_base_tc4 across K={20,30,40,50} + bug-free Part 3
30-context double-LOO with First-Principles Parabolic SEI Inversion (Q0=100 mAh).
Strictly pure-dev (57 dev cells, val=0, test=0, zero new DFN solves).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

ROOT = Path("/home/zxsun/BetaBattery")
OUT_DIR = ROOT / "results/CCCV/stage_a_wave7/stage1_knee_horizon_study"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT_DIR))

import run_study as S  # noqa: E402
from identification_7d import cccv_interval_model as M  # noqa: E402

TC4_NAMES = ("tc_drift_slope", "tc_tail_slope", "tc_tail_accel", "tc_knee_onset")
LAMBDAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
ET_PARAMS = {
    "criterion": "absolute_error",
    "n_estimators": 60,
    "max_depth": 8,
    "min_samples_leaf": 2,
    "max_features": 0.6,
    "random_state": 0,
    "n_jobs": 1,
}
Q0_SEI_AH = 0.100  # 100 mAh physical start-RPT SEI equivalent capacity


def _std_fit(X: np.ndarray, w: np.ndarray):
    mu = np.sum(X * w[:, None], axis=0)
    sd = np.sqrt(np.sum(((X - mu) ** 2) * w[:, None], axis=0))
    sd = np.where(sd > 1e-12, sd, 1.0)
    return mu, sd


def _nested_ridge_et_exact(Xtr: np.ndarray, ytr: np.ndarray, ctr: np.ndarray, Xva: np.ndarray) -> np.ndarray:
    uniq = sorted(set(int(c) for c in ctr))
    folds = [set(uniq[i::5]) for i in range(5)]
    best_a, best_mae = 10.0, float("inf")
    for alpha in LAMBDAS:
        preds = np.zeros_like(ytr)
        for fcells in folds:
            m_va = np.isin(ctr, list(fcells))
            m_tr = ~m_va
            w = S._cell_weights(ctr[m_tr])
            mu, sd = _std_fit(Xtr[m_tr], w)
            r = Ridge(alpha=alpha)
            r.fit((Xtr[m_tr] - mu) / sd, ytr[m_tr], sample_weight=w * len(w))
            preds[m_va] = r.predict((Xtr[m_va] - mu) / sd)
        mae = float(np.mean(np.abs(preds - ytr)))
        if mae < best_mae:
            best_mae, best_a = mae, alpha
    w = S._cell_weights(ctr)
    mu, sd = _std_fit(Xtr, w)
    Ztr = (Xtr - mu) / sd
    Zva = (Xva - mu) / sd
    r = Ridge(alpha=best_a)
    r.fit(Ztr, ytr, sample_weight=w * len(w))
    resid = ytr - r.predict(Ztr)
    et = ExtraTreesRegressor(**ET_PARAMS)
    et.fit(Ztr, resid, sample_weight=w)
    return r.predict(Zva) + et.predict(Zva)


def run_loo_exact(rows: list[dict[str, Any]], K: int, add_tc4: bool) -> dict[str, Any]:
    X, names = S.feature_matrix(rows, K, "base")
    if add_tc4:
        extra = np.vstack([[r["_tc"][K][n] for n in TC4_NAMES] for r in rows])
        X = np.hstack([X, extra])
        names = names + list(TC4_NAMES)
    y, offset = S.target_and_offset(rows, K, "resid")
    cells = np.asarray([int(r["cell_id"]) for r in rows], dtype=int)
    starts = np.asarray([int(r["start_rpt_cycle"]) for r in rows], dtype=int)
    dq_obs = np.asarray([float(r["delta_q_obs_ah"]) for r in rows], dtype=np.float64)
    pred_dq = np.zeros(len(rows), dtype=np.float64)
    for cid in sorted(set(int(c) for c in cells)):
        va = cells == cid
        tr = ~va
        pred_dq[va] = _nested_ridge_et_exact(X[tr], y[tr], cells[tr], X[va]) - offset[va]
    err_mah = (pred_dq - dq_obs) * 1000.0
    sm = S.slice_metrics(err_mah, cells, starts, dq_obs)
    return {
        "n_features": len(names),
        "metrics": sm,
        "err_mah": err_mah,
        "pred_map": {(int(r["cell_id"]), int(r["start_rpt_cycle"])): float(pred_dq[i]) for i, r in enumerate(rows)},
    }


def _parabolic_forward(dq_0_k_mag: float, dq_stat_mag: float, K: int, q0: float = Q0_SEI_AH) -> float:
    """Predict remaining fade |dQ(K..100)| given accumulated fade |dQ(0..K)| and static |dQ_0_100(D_K)|."""
    f = (100.0 - float(K)) / 100.0
    val = (q0 + dq_0_k_mag) ** 2 + f * ((q0 + dq_stat_mag) ** 2 - q0 ** 2)
    return max(0.0, math.sqrt(max(val, 0.0)) - (q0 + dq_0_k_mag))


def _parabolic_required_static_fade(dq_0_k_mag: float, dq_target_total_mag: float, K: int, q0: float = Q0_SEI_AH) -> float:
    """Invert parabolic SEI law: given |dQ(0..K)| and desired total |dQ_target|, return required static |dQ_0_100(D_K)|."""
    f = (100.0 - float(K)) / 100.0
    if dq_target_total_mag <= dq_0_k_mag:
        return 0.0
    rhs = q0 ** 2 + (((q0 + dq_target_total_mag) ** 2 - (q0 + dq_0_k_mag) ** 2) / f)
    return max(0.0, math.sqrt(max(rhs, q0 ** 2)) - q0)


def _eval_cubic(u: float, base: float, lin: float, quad: float, cub: float) -> float:
    return float(base + lin * u + quad * (u ** 2) + cub * (u ** 3))


def run_bugfree_part3(rows: list[dict[str, Any]], pred_by_k: dict[int, dict[tuple[int, int], float]]) -> dict[str, Any]:
    """Bug-free 30-context double-LOO comparing single-update K=20/30/40/50 and dual-update K20->40/50
    using exact Parabolic SEI Physics (Q0=100 mAh) for both forward rollout and inversion."""
    fit7de = json.loads((ROOT / "results/CCCV/stage_a_wave4/model_7de_fit/seven_d_fit_report_7de.json").read_text())
    contexts = fit7de["double_loo"]["contexts"]
    row_index = {(int(r["cell_id"]), int(r["start_rpt_cycle"])): r for r in rows}

    modes = [
        ("single_K20_lin7725", "single", 20, None, "linear_7725"),
        ("single_K20_par100", "single", 20, None, "parabolic_100"),
        ("single_K30_par100", "single", 30, None, "parabolic_100"),
        ("single_K40_par100", "single", 40, None, "parabolic_100"),
        ("single_K50_par100", "single", 50, None, "parabolic_100"),
        ("dual_K20_40_par100", "dual", 20, 40, "parabolic_100"),
        ("dual_K20_50_par100", "dual", 20, 50, "parabolic_100"),
    ]
    out: dict[str, Any] = {"n_contexts": len(contexts), "q0_sei_mah": Q0_SEI_AH * 1000.0, "arms": {}}

    for name, kind, k1, k2, law in modes:
        recs = []
        for ctx in contexts:
            cid, rpt = int(ctx["cell_id"]), int(ctx["start_rpt_cycle"])
            key = (cid, rpt)
            pred = ctx["prediction"]
            obs_dq_mag = abs(float(row_index[key]["delta_q_obs_ah"]))
            base = float(pred["stage2_baseline_u0_ah"])
            lin = float(pred["stage2_linear_ah"])
            quad = float(pred["stage2_quadratic_ah"])
            cub = float(pred["stage2_cubic_ah"])
            # Note: cubic predicts signed delta_q_sim (negative!), so |dQ_static(u)| = -_eval_cubic(u)
            d_sei_k0 = float(pred["d_sei_k0_log10"])
            u_k0 = float(M.extended_dsei_log10_to_u(d_sei_k0))
            dq_stat_k0_mag = abs(_eval_cubic(u_k0, base, lin, quad, cub))

            # Simulate 0 -> k1 at d_sei_k0 using exact parabolic forward law (starting from dq_0_0 = 0):
            # (q0 + dq_0_k1)^2 - q0^2 = (k1/100) * ((q0 + dq_stat_k0)^2 - q0^2)
            dq_0_k1_mag = math.sqrt(Q0_SEI_AH ** 2 + (k1 / 100.0) * ((Q0_SEI_AH + dq_stat_k0_mag) ** 2 - Q0_SEI_AH ** 2)) - Q0_SEI_AH

            # Target at k1 from Stage-1 LOO
            target_k1_mag = abs(float(pred_by_k[k1][key]))
            if law == "linear_7725":
                req_stat_k1_mag = max(0.0, (target_k1_mag - dq_0_k1_mag) / 0.7725)
            else:
                req_stat_k1_mag = _parabolic_required_static_fade(dq_0_k1_mag, target_k1_mag, k1)
            inv1 = S._invert_cubic(-req_stat_k1_mag, base, lin, quad, cub)
            d_sei_1 = float(M.u_ext_to_dsei_log10(inv1["u"]))
            dq_stat_1_mag = abs(_eval_cubic(inv1["u"], base, lin, quad, cub))
            step1_dex = d_sei_1 - d_sei_k0

            if kind == "single":
                # Simulate remaining k1 -> 100 using parabolic forward physics
                dq_rem = _parabolic_forward(dq_0_k1_mag, dq_stat_1_mag, k1)
                sim_total_mag = dq_0_k1_mag + dq_rem
                final_dsei = d_sei_1
                max_down_step = step1_dex
                saturated_up = inv1["side"] == "upper"
                saturated_lo = inv1["side"] == "lower"
                step2_dex = 0.0
            else:
                # Dual update: advance k1 -> k2 at d_sei_1 using parabolic physics!
                f12 = (k2 - k1) / 100.0
                dq_0_k2_mag = math.sqrt((Q0_SEI_AH + dq_0_k1_mag) ** 2 + f12 * ((Q0_SEI_AH + dq_stat_1_mag) ** 2 - Q0_SEI_AH ** 2)) - Q0_SEI_AH
                # Now update at k2 using Stage-1 LOO at k2!
                target_k2_mag = abs(float(pred_by_k[k2][key]))
                req_stat_k2_mag = _parabolic_required_static_fade(dq_0_k2_mag, target_k2_mag, k2)
                inv2 = S._invert_cubic(-req_stat_k2_mag, base, lin, quad, cub)
                d_sei_2 = float(M.u_ext_to_dsei_log10(inv2["u"]))
                dq_stat_2_mag = abs(_eval_cubic(inv2["u"], base, lin, quad, cub))
                step2_dex = d_sei_2 - d_sei_1
                dq_rem = _parabolic_forward(dq_0_k2_mag, dq_stat_2_mag, k2)
                sim_total_mag = dq_0_k2_mag + dq_rem
                final_dsei = d_sei_2
                max_down_step = min(step1_dex, step2_dex)
                saturated_up = (inv1["side"] == "upper") or (inv2["side"] == "upper")
                saturated_lo = (inv1["side"] == "lower") or (inv2["side"] == "lower")

            # Signed error: (-sim_total_mag) - (-obs_dq_mag) = obs_dq_mag - sim_total_mag (positive = underpredict fade)
            err_mah = (obs_dq_mag - sim_total_mag) * 1000.0
            recs.append({
                "cell_id": cid, "start_rpt": rpt,
                "err_mah": err_mah,
                "step1_dex": step1_dex, "step2_dex": step2_dex,
                "final_dsei": final_dsei,
                "saturated_up": saturated_up, "saturated_lo": saturated_lo,
                "ramp_down": max_down_step < -0.12,
                "ramp_step2_down": step2_dex < -0.12,
            })

        errs = np.asarray([r["err_mah"] for r in recs], dtype=np.float64)
        m = S._metrics(errs)
        arm_summary = {
            "metrics": m,
            "upper_sat_rate": float(np.mean([r["saturated_up"] for r in recs])),
            "lower_sat_rate": float(np.mean([r["saturated_lo"] for r in recs])),
            "any_ramp_down_rate": float(np.mean([r["ramp_down"] for r in recs])),
            "step2_ramp_down_rate": float(np.mean([r["ramp_step2_down"] for r in recs])),
            "max_abs_step2_dex": float(max(abs(r["step2_dex"]) for r in recs)),
        }
        out["arms"][name] = arm_summary
        print(
            f"[part3_clean] {name:20s} MAE={m['mae_mah']:.3f} RMSE={m['rmse_mah']:.3f} "
            f"P90={m['p90_mah']:.2f} Max={m['max_mah']:.2f} <5={m['lt_5mAh']}/30 <10={m['lt_10mAh']}/30 "
            f"up_sat={arm_summary['upper_sat_rate']:.3f} lo_sat={arm_summary['lower_sat_rate']:.3f} "
            f"ramp={arm_summary['any_ramp_down_rate']:.3f} step2_ramp={arm_summary['step2_ramp_down_rate']:.3f}",
            flush=True,
        )
    return out


def main() -> int:
    t0 = time.time()
    rows, _ = S.build_stage1_rows()
    assert len(rows) == 170
    out: dict[str, Any] = {
        "dev_cells_only": True, "validation_cells_read": 0, "test_cells_read": 0,
        "roster_json_read": False, "cleaned_data_read": False, "zero_new_dfn_solves": True,
        "stage1_exact": {},
    }
    base_k20_err = None
    pred_base_by_k: dict[int, dict[tuple[int, int], float]] = {}
    pred_tc4_by_k: dict[int, dict[tuple[int, int], float]] = {}

    for K in (20, 30, 40, 50):
        res_base = run_loo_exact(rows, K, add_tc4=False)
        res_tc4 = run_loo_exact(rows, K, add_tc4=True)
        pred_base_by_k[K] = res_base["pred_map"]
        pred_tc4_by_k[K] = res_tc4["pred_map"]
        if K == 20:
            base_k20_err = res_base["err_mah"]
        p_base_vs_k20 = S._wilcoxon_paired(np.abs(res_base["err_mah"]), np.abs(base_k20_err)) if K > 20 else None
        p_tc4_vs_same = S._wilcoxon_paired(np.abs(res_tc4["err_mah"]), np.abs(res_base["err_mah"]))
        p_tc4_vs_k20 = S._wilcoxon_paired(np.abs(res_tc4["err_mah"]), np.abs(base_k20_err))
        out["stage1_exact"][str(K)] = {
            "a0_base": {
                "n_features": res_base["n_features"],
                "metrics": res_base["metrics"],
                "p_vs_k20": p_base_vs_k20,
            },
            "b1_base_tc4": {
                "n_features": res_tc4["n_features"],
                "metrics": res_tc4["metrics"],
                "p_vs_same_K": p_tc4_vs_same,
                "p_vs_k20": p_tc4_vs_k20,
            },
        }
        for lbl, res, pv in [
            ("a0_base", res_base, p_base_vs_k20),
            ("b1_base_tc4", res_tc4, p_tc4_vs_same),
        ]:
            m = res["metrics"]["all_170"]
            km = res["metrics"]["knee"]
            em = res["metrics"]["dev12_ext7"]
            print(
                f"[stage1_exact] K={K:2d} {lbl:12s} MAE={m['mae_mah']:.3f} RMSE={m['rmse_mah']:.3f} "
                f"P90={m['p90_mah']:.2f} Max={m['max_mah']:.2f} <5={m['lt_5mAh']}/170 <10={m['lt_10mAh']}/170 "
                f"knee={km['mae_mah']:.3f} ext7={em['mae_mah']:.2f} p={pv if pv is None else f'{pv:.4g}'}",
                flush=True,
            )

    out["part3_clean_base"] = run_bugfree_part3(rows, pred_base_by_k)
    print("\n--- Part 3 using b1_base_tc4 ---", flush=True)
    out["part3_clean_tc4"] = run_bugfree_part3(rows, pred_tc4_by_k)
    out["elapsed_s"] = round(time.time() - t0, 2)
    (OUT_DIR / "clean_synthesis_report.json").write_text(json.dumps(out, indent=2))
    print(f"DONE in {out['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
