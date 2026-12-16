#!/usr/bin/env python3
"""Evaluate 180-run 6-anchor pure-dev pool ([-17.75 .. -16.25]) & compare Stage-2 surrogate families."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path("/home/zxsun/BetaBattery")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts import joule_mj1_cccv_interval as cli
from identification_7d.cccv_interval_model import FEATURE_NAMES

POOL = ROOT / "results/CCCV/stage_a_wave3/seven_d_pool_extended_dsei"
REPORT_7DC = ROOT / "results/CCCV/stage_a_7dc_closed_loop/seven_d_fit_report_7dc.json"
ANCHORS = [-17.75, -17.50, -17.25, -17.00, -16.50, -16.25]


def _extract_delta_q(rep_path: Path) -> tuple[float, float, bool]:
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep.get("status") == "completed", f"Not completed: {rep_path}"
    m1_q = float(rep["m1_gate"]["q_sim_ah"])
    q_end = float(cli._m3_terminal_summary(rep.get("terminal_rpt"))["q_sim_ah"])
    tol = rep["conservation_tolerances"]
    cont_ok = cli._continuous_conservation_pass(
        rep,
        lithium_tolerance_mol=float(tol["lithium_mol"]),
        volume_tolerance_m3=float(tol["pore_volume_m3"]),
    )
    return q_end - m1_q, m1_q, bool(cont_ok)


def main() -> None:
    split = json.loads((ROOT / "configs/internal/sbi_0p1c_real_split.json").read_text())["cell_ids"]
    dev_set = set(split["development"])

    # Load 7D-C Stage-1 double-LOO predictions for exact apple-to-apple comparison
    r7dc = json.loads(REPORT_7DC.read_text())
    s1_map = {}
    for fold in r7dc["strict_double_loo"]["folds"]:
        for c in fold["contexts"]:
            key = (int(c["cell_id"]), int(c["start_rpt_cycle"]))
            p = c["prediction"]
            d_obs = float(p["m1_e0_ah"] + c["interpolated_actual_delta_q_sim_ah"] - c["actual_e100_ah"])
            s1_map[key] = {
                "target_delta_q_sim_ah": float(p["target_delta_q_sim_ah"]),
                "m1_e0_ah": float(p["m1_e0_ah"]),
                "obs_delta_q_ah": d_obs,
                "roster_groups": c["roster_groups"],
                "anc0_3_dq": [float(x) for x in c["actual_delta_q_sim_ah"]],
            }

    # Load Stage-2 context features via existing pool_h loader (only anc_0..3 needed for start features!)
    contexts_raw = cli._fit_7dc_stage2_contexts_from_pool(
        ROOT / "results/MSCC/joule_mj1_stage_a_closed_loop/seven_d_pool_7db_option_h",
    )
    feat_map = {(int(c["cell_id"]), int(c["start_rpt_cycle"])): c["features"] for c in contexts_raw}

    # Gather all 30 contexts x 6 anchors
    contexts = []
    monotone_ok = 0
    cont_ok_count = 0
    for d in sorted(POOL.iterdir()):
        if not (d.is_dir() and d.name.endswith("_anc_4")):
            continue
        prefix = d.name[:-6]
        m = json.loads((d / "run_manifest.json").read_text())
        cid, rpt = int(m["cell_id"]), int(m["start_rpt_cycle"])
        assert cid in dev_set
        dqs = list(s1_map[(cid, rpt)]["anc0_3_dq"])
        for anc_idx in (4, 5):
            dq, _, ok = _extract_delta_q(POOL / f"{prefix}_anc_{anc_idx}" / "cccv_interval_report.json")
            dqs.append(dq)
            cont_ok_count += int(ok)
        is_mono = all(dqs[i + 1] < dqs[i] for i in range(5))
        monotone_ok += int(is_mono)
        contexts.append({
            "cell_id": cid,
            "start_rpt": rpt,
            "prefix": prefix,
            "features": feat_map[(cid, rpt)],
            "dqs": dqs,
            **s1_map[(cid, rpt)],
        })

    print(f"Loaded {len(contexts)} dev contexts x 6 anchors = {len(contexts)*6} runs")
    print(f"Strictly monotone across all 6 anchors: {monotone_ok}/{len(contexts)}")
    print(f"New anc_4/anc_5 continuous conservation pass: {cont_ok_count}/{len(contexts)*2}")
    print(f"Max fade reach at anc_5 (-16.25): min={min(c['dqs'][-1]*1000 for c in contexts):.2f} mAh, max={max(c['dqs'][-1]*1000 for c in contexts):.2f} mAh")

    # Coordinate definitions
    d_arr = np.array(ANCHORS, dtype=float)
    sq = np.sqrt(10.0 ** d_arr)
    u_arr = (sq - sq[0]) / (sq[-1] - sq[0])  # [0, 1] over [-17.75, -16.25]
    s_arr = (d_arr - d_arr[0]) / (d_arr[-1] - d_arr[0])  # linear in log10(D_sei) [0, 1]

    cells = sorted({c["cell_id"] for c in contexts})
    X_raw = np.array([[float(c["features"][k]) for k in FEATURE_NAMES] for c in contexts], dtype=float)

    def eval_family(name: str, mode: str, lam_grid=(1e-4, 1e-3, 1e-2, 1e-1, 1.0)):
        proxy_errs_all = []
        proxy_errs_inreg = []
        e100_all = []
        e100_p1 = []
        sat_cnt = 0
        inv_fail = 0
        for held in cells:
            tr_idx = [i for i, c in enumerate(contexts) if c["cell_id"] != held]
            te_idx = [i for i, c in enumerate(contexts) if c["cell_id"] == held]
            mu = X_raw[tr_idx].mean(axis=0)
            sd = np.where(X_raw[tr_idx].std(axis=0) > 1e-12, X_raw[tr_idx].std(axis=0), 1.0)
            Z = (X_raw - mu) / sd

            def build_design(indices):
                rows_X, rows_y = [], []
                for idx in indices:
                    c = contexts[idx]
                    f = c["features"]
                    z = Z[idx]
                    is_d, is_h, z_sei, z_rpt, z_q = f["is_protocol_D"], f["is_protocol_H"], z[5], z[2], z[3]
                    for j in range(6):
                        u, s = u_arr[j], s_arr[j]
                        if mode == "quad_u":
                            phi = [1.0, *z, u, u * is_d, u * is_h, u * z_sei, u * u]
                            y = c["dqs"][j]
                        elif mode == "cubic_u":
                            phi = [1.0, *z, u, u * is_d, u * is_h, u * z_sei, u * u, (u * u) * is_d, (u * u) * is_h, (u * u) * z_sei, u ** 3]
                            y = c["dqs"][j]
                        elif mode == "log_quad_s":
                            phi = [1.0, *z, s, s * is_d, s * is_h, s * z_sei, s * z_rpt, s * s, (s * s) * is_d, (s * s) * is_h, (s * s) * z_sei]
                            y = math.log(-c["dqs"][j])
                        elif mode == "log_cubic_s":
                            phi = [1.0, *z, s, s * is_d, s * is_h, s * z_sei, s * z_rpt, s * z_q, s * s, (s * s) * is_d, (s * s) * is_h, (s * s) * z_sei, s ** 3]
                            y = math.log(-c["dqs"][j])
                        rows_X.append(phi)
                        rows_y.append(y)
                return np.array(rows_X), np.array(rows_y)

            # Simple inner LOO on train cells for lambda
            best_lam, best_score = lam_grid[0], 1e18
            tr_cells = sorted({contexts[i]["cell_id"] for i in tr_idx})
            for lam in lam_grid:
                inner_errs = []
                for ic in tr_cells:
                    itr = [i for i in tr_idx if contexts[i]["cell_id"] != ic]
                    ite = [i for i in tr_idx if contexts[i]["cell_id"] == ic]
                    A, b = build_design(itr)
                    P = np.eye(A.shape[1]) * lam
                    P[0, 0] = 0.0
                    w = np.linalg.solve(A.T @ A + P, A.T @ b)
                    At, bt = build_design(ite)
                    pred = At @ w
                    if mode.startswith("log_"):
                        pred_dq = -np.exp(pred)
                        true_dq = -np.exp(bt)
                    else:
                        pred_dq = pred
                        true_dq = bt
                    inner_errs.append(np.mean(np.abs(pred_dq - true_dq)))
                sc = float(np.mean(inner_errs))
                if sc < best_score:
                    best_score, best_lam = sc, lam

            A, b = build_design(tr_idx)
            P = np.eye(A.shape[1]) * best_lam
            P[0, 0] = 0.0
            w = np.linalg.solve(A.T @ A + P, A.T @ b)

            for idx in te_idx:
                c = contexts[idx]
                At, bt = build_design([idx])
                pred = At @ w
                pred_dq = -np.exp(pred) if mode.startswith("log_") else pred
                true_dq = np.array(c["dqs"])
                proxy_errs_all.extend(np.abs(pred_dq - true_dq) * 1000.0)
                proxy_errs_inreg.extend(np.abs(pred_dq[:4] - true_dq[:4]) * 1000.0)

                # Invert on fine grid [0, 1] in s or u to find exact root for target_delta_q_sim_ah
                grid = np.linspace(0.0, 1.0, 4001)
                f = c["features"]
                z = Z[idx]
                is_d, is_h, z_sei, z_rpt, z_q = f["is_protocol_D"], f["is_protocol_H"], z[5], z[2], z[3]
                if mode == "quad_u":
                    g_vals = np.array([np.dot(w, [1.0, *z, g, g*is_d, g*is_h, g*z_sei, g*g]) for g in grid])
                    d_grid = np.log10((sq[0] + grid * (sq[-1] - sq[0])) ** 2)
                elif mode == "cubic_u":
                    g_vals = np.array([np.dot(w, [1.0, *z, g, g*is_d, g*is_h, g*z_sei, g*g, g*g*is_d, g*g*is_h, g*g*z_sei, g**3]) for g in grid])
                    d_grid = np.log10((sq[0] + grid * (sq[-1] - sq[0])) ** 2)
                elif mode == "log_quad_s":
                    g_vals = -np.exp(np.array([np.dot(w, [1.0, *z, g, g*is_d, g*is_h, g*z_sei, g*z_rpt, g*g, g*g*is_d, g*g*is_h, g*g*z_sei]) for g in grid]))
                    d_grid = d_arr[0] + grid * (d_arr[-1] - d_arr[0])
                elif mode == "log_cubic_s":
                    g_vals = -np.exp(np.array([np.dot(w, [1.0, *z, g, g*is_d, g*is_h, g*z_sei, g*z_rpt, g*z_q, g*g, g*g*is_d, g*g*is_h, g*g*z_sei, g**3]) for g in grid]))
                    d_grid = d_arr[0] + grid * (d_arr[-1] - d_arr[0])
                if not np.all(np.diff(g_vals) < 0):
                    inv_fail += 1
                tgt = c["target_delta_q_sim_ah"]
                if tgt >= g_vals[0]:
                    d_sel = d_grid[0]
                    sat_cnt += 1
                elif tgt <= g_vals[-1]:
                    d_sel = d_grid[-1]
                    sat_cnt += 1
                else:
                    # g_vals is decreasing, interpolate -g_vals increasing
                    d_sel = float(np.interp(-tgt, -g_vals, d_grid))
                # Interpolate actual 6-anchor curve at d_sel in log10(D_sei)
                actual_interp = float(np.interp(d_sel, d_arr, true_dq))
                e100 = (c["m1_e0_ah"] + actual_interp - c["obs_delta_q_ah"]) * 1000.0
                e100_all.append(abs(e100))
                if "p1_6" in c["roster_groups"]:
                    e100_p1.append((c["cell_id"], c["start_rpt"], e100, d_sel))

        print(
            f"[{name:12s}] proxy6_MAE={np.mean(proxy_errs_all):5.2f} mAh | proxy4_MAE={np.mean(proxy_errs_inreg):5.2f} mAh | "
            f"doubleLOO30_MAE={np.mean(e100_all):5.2f} mAh (<5:{sum(x<5 for x in e100_all):2d}/30, <10:{sum(x<10 for x in e100_all):2d}/30, max={max(e100_all):5.2f}) | "
            f"sat={sat_cnt:2d} inv_fail={inv_fail} | p1_6_MAE={np.mean([abs(x[2]) for x in e100_p1]):5.2f} (<5:{sum(abs(x[2])<5 for x in e100_p1)}/6)"
        )

    for nm, md in [("quad_u", "quad_u"), ("cubic_u", "cubic_u"), ("log_quad_s", "log_quad_s"), ("log_cubic_s", "log_cubic_s")]:
        eval_family(nm, md)


if __name__ == "__main__":
    main()
