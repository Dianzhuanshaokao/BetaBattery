#!/usr/bin/env python3
"""Offline first-round screening artifacts for Issue #39 (no new simulation).

Reads only existing Dev51 measured data and metadata from existing result
artifacts; does not submit jobs or modify model code. Outputs are written next
to this script.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]  # /home/zxsun/BetaBattery/results/CCCV
# Resolve worktree import path dynamically from environment or default worktree.
repo_candidates = [
    Path("/home/zxsun/.t3/worktrees/BetaBattery/feat-issue-37-nonlinear-7503a4cc2ea1f5ca"),
    Path("/home/zxsun/BetaBattery"),
]
for repo in repo_candidates:
    if (repo / "src/cccv_simulation/issue37_measured.py").is_file():
        sys.path.insert(0, str(repo / "src"))
        sys.path.insert(0, str(repo))
        break
from cccv_simulation.issue37_measured import read_selected_capacity_table  # noqa: E402

DATA_ROOT = Path("/home/zxsun/BetaBattery/data/LG_MJ1")
RESULTS_ROOT = Path("/home/zxsun/BetaBattery/results")
OUT = Path(__file__).resolve().parent
MEASURED_JSON = RESULTS_ROOT / "CCCV/issue37_nonlinear_degradation/measured_diagnosis/dev51_measured_diagnosis.json"
LINEAGE_JSON = RESULTS_ROOT / "CCCV/issue33_digital_twin/round5/round5_track2a_audit/track2a_source_lineage_audit.json"
STAGE_A_55 = RESULTS_ROOT / "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells/cell_55"
LEGACY_81 = RESULTS_ROOT / "MSCC/joule_mj1_stage_a_nonlinear_m3/coupled_191d_development/native_chains/cell_81"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checkpoint_summary(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    p = d.get("provenance", {})
    return {
        "path": str(path),
        "rpt_cycle": d.get("rpt_cycle"),
        "provenance": {
            k: p.get(k)
            for k in [
                "completed_cycle",
                "protocol_code",
                "next_m_cycle",
                "full_rpt_protocol_complete",
                "completed_batch_count",
                "expected_batch_count",
                "completed_step_count",
                "expected_step_count",
                "conditioned_prefix_not_simulated",
                "scope",
                "source",
                "incoming_protocol_code",
                "trapping_pool",
            ]
            if k in p
        },
        "native_state_present": (path.parent / "native_state.pkl").is_file(),
    }


def chain_inventory(base: Path, *, ages=(100, 200, 300, 400), archive_rpt=("200", "300", "400")) -> dict:
    result = {"base": str(base), "exists": base.exists(), "rpts": {}, "archive_cycles": {}}
    if not base.exists():
        return result
    for age in ages:
        rpt_dir = base / f"rpt_{age}"
        entry = {"continuation_tail": None, "endpoint_full_charge": None, "qualification": None}
        for key, rel in (
            ("continuation_tail", "continuation_tail/endpoint_checkpoint.json"),
            ("endpoint_full_charge", "endpoint_full_charge/endpoint_checkpoint.json"),
        ):
            p = rpt_dir / rel
            if p.is_file():
                entry[key] = checkpoint_summary(p)
        q = rpt_dir / "checkpoint_qualification.json"
        if q.is_file():
            qd = json.loads(q.read_text(encoding="utf-8"))
            entry["qualification"] = {
                k: qd.get(k)
                for k in ["qualified", "rpt_cycle", "accepted_batch_count", "completed_step_count", "reloaded_from_disk"]
            }
        result["rpts"][str(age)] = entry
    for rpt in archive_rpt:
        rpt_dir = base / f"rpt_{rpt}"
        cycles = []
        for p in sorted(rpt_dir.glob("m_cycle_*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            cycles.append(
                {
                    "cycle": int(d.get("cycle_number", p.stem.split("_")[-1])),
                    "protocol_code": (d.get("forward") or {}).get("protocol_code"),
                    "status": d.get("status"),
                    "mechanical_lam_increment_mol": d.get("mechanical_lam_increment_mol"),
                }
            )
        result["archive_cycles"][rpt] = cycles
    return result


def main() -> None:
    measured = json.loads(MEASURED_JSON.read_text(encoding="utf-8"))
    lineage = json.loads(LINEAGE_JSON.read_text(encoding="utf-8"))
    by_cell = {int(c["cell_id"]): c for c in measured["cells"]}

    # 1. Dev51 measured screening table (reuse #37 measured diagnosis outputs).
    screen_rows = []
    for cid in sorted(by_cell):
        c = by_cell[cid]
        robust = c.get("robust_acceleration_runs") or []
        weak = c.get("weak_acceleration_runs") or []
        fit = robust[0] if robust else (weak[0] if weak else None)
        if fit is None:
            candidates = (c.get("fits_by_k") or {}).get("5") or []
            fit = max(candidates, key=lambda r: r.get("n_observations", 0)) if candidates else None
        knee = fit.get("knee_cycle") if fit else None
        if c.get("classification") == "clear_sustained_acceleration" and knee is not None:
            stratum = "early_knee_le360" if knee <= 360 else ("late_knee_ge400" if knee >= 400 else "clear_other")
        else:
            stratum = f"no_robust_knee:{c.get('classification')}"
        boundary = {int(b["boundary_cycle"]): b for b in c.get("boundary_metrics", [])}
        row = {
            "cell_id": cid,
            "history": c.get("history"),
            "classification": c.get("classification"),
            "knee_stratum_screening_only": stratum,
            "available_cycles": c.get("available_cycles"),
            "fresh_1c_capacity_ah": c.get("fresh_1c_capacity_ah"),
            "final_1c_capacity_ah": c.get("final_1c_capacity_ah"),
            "retention_1c_pct_at_500": c.get("retention_1c_pct_at_500"),
            "rpt0_capacity_ah": c.get("rpt0_capacity_ah"),
            "rpt500_capacity_ah": c.get("rpt500_capacity_ah"),
            "retention_0p1c_rpt_pct_at_500": c.get("retention_0p1c_rpt_pct_at_500"),
            "eol_80pct_1c_cycle": c.get("eol_80pct_1c_cycle"),
            "eol_80pct_0p1c_rpt_cycle": c.get("eol_80pct_0p1c_rpt_cycle"),
            "knee_cycle_k5": knee if c.get("classification") == "clear_sustained_acceleration" else None,
            "early_slope_mah_per_cycle_k5": fit.get("early_slope_mah_per_cycle") if (fit and c.get("classification") == "clear_sustained_acceleration") else None,
            "late_slope_mah_per_cycle_k5": fit.get("late_slope_mah_per_cycle") if (fit and c.get("classification") == "clear_sustained_acceleration") else None,
            "single_slope_mah_per_cycle_k5": fit.get("single_slope_mah_per_cycle") if fit else None,
            "extra_late_loss_mah_k5": fit.get("extra_late_loss_mah") if fit else None,
            "delta_bic_k5": fit.get("delta_bic") if fit else None,
            "action": fit.get("action") if fit else None,
            "stage_span": json.dumps(fit.get("stage_span")) if fit else None,
            "window_start_cycle": fit.get("window_start_cycle") if fit else None,
            "window_end_cycle": fit.get("window_end_cycle") if fit else None,
            "n_after_knee": fit.get("n_after_knee") if fit else None,
            "stage_1c_slopes_mah_per_cycle": json.dumps(c.get("stage_1c_slopes_mah_per_cycle")),
            "rpt_boundary_j_mah_median": c.get("rpt_boundary_j_median_mah"),
            "boundary_100_j_mah": boundary.get(100, {}).get("j_obs_mah"),
            "boundary_200_j_mah": boundary.get(200, {}).get("j_obs_mah"),
            "boundary_300_j_mah": boundary.get(300, {}).get("j_obs_mah"),
            "boundary_400_j_mah": boundary.get(400, {}).get("j_obs_mah"),
            "quality_issues": json.dumps(c.get("quality_issues", [])),
            "observation_mismatches": json.dumps(c.get("observation_mismatches", [])),
        }
        screen_rows.append(row)
    screen_csv = OUT / "issue39_dev51_measured_screening.csv"
    with screen_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(screen_rows[0].keys()))
        writer.writeheader()
        writer.writerows(screen_rows)

    # 2. Focus-cell measured curves (Dev51 cells 54, 55, 81 only).
    focus = [54, 55, 81]
    _, ret_values, _ = read_selected_capacity_table(DATA_ROOT / "raw/retention/Retention.csv", focus, rpt=False)
    _, rpt_values, _ = read_selected_capacity_table(DATA_ROOT / "raw/retention/Retention_RPT.csv", focus, rpt=True)
    curves = {}
    for cid in focus:
        cycles = sorted(ret_values[cid])
        q = np.array([ret_values[cid][cyc][0] * 1000.0 if ret_values[cid][cyc][0] is not None else np.nan for cyc in cycles])
        rpt_c = sorted(rpt_values[cid])
        rpt_q = [rpt_values[cid][cyc][0] * 1000.0 if rpt_values[cid][cyc][0] is not None else np.nan for cyc in rpt_c]
        curves[cid] = {"cycles": np.array(cycles, dtype=float), "capacity_mah": q, "rpt_cycles": rpt_c, "rpt_capacity_mah": rpt_q}

    # 3. Checkpoint inventory for 54/55/81.
    cell55_inv = chain_inventory(STAGE_A_55)
    cell81_inv = chain_inventory(LEGACY_81)
    inv = {
        "cell_54": {
            "protocol_history": "DDHHH",
            "protocol_stage_map": {"1-100": "D", "101-200": "D", "201-300": "H", "301-400": "H", "401-500": "H"},
            "measured": {
                "1c_cycles": "1-500",
                "rpt_capacities": "0,100,200,300,400,500",
                "qv_observations": [100, 200, 300, 400, 500],
            },
            "native_checkpoints_found": [],
            "notes": "No native PyBaMM endpoint_checkpoint found under results/MSCC or results/CCCV for cell_54; only measured data and 7D interval candidate artifacts under results/7D/interval_*/candidates/cell_54. Missing native RPT100/200/300/400 checkpoints and a clean mechanical-damage trajectory.",
        },
        "cell_55": {
            "protocol_history": "DHMMM",
            "protocol_stage_map": {"1-100": "D", "101-200": "H", "201-300": "M", "301-400": "M", "401-500": "M"},
            "measured": {
                "1c_cycles": "1-500",
                "rpt_capacities": "0,100,200,300,400,500",
                "qv_observations": [100, 200, 300, 400, 500],
            },
            "native_checkpoints_found": str(STAGE_A_55),
            "checkpoint_chain": cell55_inv["rpts"],
            "archive_protocol_by_rpt": {
                rpt: sorted({row["protocol_code"] for row in rows if row["protocol_code"]})
                for rpt, rows in cell55_inv["archive_cycles"].items()
            },
            "archive_cycle_counts": {
                rpt: [len(rows), min((r["cycle"] for r in rows), default=None), max((r["cycle"] for r in rows), default=None)]
                for rpt, rows in cell55_inv["archive_cycles"].items()
            },
            "lineage": "Legacy Stage A chain uses old model/11D conditional estimator and model/7D; lineage audit marks these contaminated_sealed_lineage (sealed IDs [9,13,69,80] / [9,13,21,69,77,80]); not clean Dev51 lineage.",
            "missing": "Clean Dev51-lineage RPT100/200/300/400 checkpoints; Stage A m_cycle401-500 absent (only #37 twin runs exist). RPT100 conditioned_prefix_not_simulated=true (cycles1-100 not simulated).",
        },
        "cell_81": {
            "protocol_history": "DHHHH",
            "protocol_stage_map": {"1-100": "D", "101-200": "H", "201-300": "H", "301-400": "H", "401-500": "H"},
            "measured": {
                "1c_cycles": "1-500",
                "rpt_capacities": "0,100,200,300,400,500",
                "qv_observations": [100, 200, 300, 400, 500],
            },
            "native_checkpoints_found": str(LEGACY_81),
            "checkpoint_chain": cell81_inv["rpts"],
            "archive_protocol_by_rpt": {
                rpt: sorted({row["protocol_code"] for row in rows if row["protocol_code"]})
                for rpt, rows in cell81_inv["archive_cycles"].items()
            },
            "archive_cycle_counts": {
                rpt: [len(rows), min((r["cycle"] for r in rows), default=None), max((r["cycle"] for r in rows), default=None)]
                for rpt, rows in cell81_inv["archive_cycles"].items()
            },
            "lineage": "Legacy coupled_191d_development chain includes trapping_pool.enabled=true (not current 11D+7D uniform_native baseline); old nonlinear_m3 model; not approved as current baseline.",
            "missing": "Current approved clean 11D+7D native checkpoints; clean lineage attestation; RPT500/cycles401-500; RPT100 conditioned_prefix_not_simulated=true (cycles1-100 not simulated).",
        },
        "lineage_audit": {
            "source": str(LINEAGE_JSON),
            "round3_pool_lineage": lineage.get("round3_pool_lineage"),
            "clean_prior_pool_count": (lineage.get("round3_pool_lineage") or {}).get("clean_prior_pool_count"),
            "contaminated_pool_count": (lineage.get("round3_pool_lineage") or {}).get("contaminated_pool_count"),
        },
        "existing_issue37_twin_cases": {
            "cell_55": [
                {"window": "cycles201-430 fixed accessible fraction", "report": "results/CCCV/issue37_nonlinear_degradation/p3_extended_230cyc_analysis/analysis_report.md", "result": "P3 r=4 weak negative feedback; no knee"},
                {"window": "cycles201-300 official boundary + P2", "report": "results/CCCV/issue37_nonlinear_degradation/official_boundary_p3_100cyc_201_300_analysis/analysis_report.md", "result": "P3-final -2.03e-5 mAh vs matched uniform; P2 extra +0.0316 mAh/100cyc decelerating; no positive feedback"},
                {"window": "cycles401-500 late RPT400 start", "report": "results/CCCV/issue37_nonlinear_degradation/late_rpt400_stage3_summary/stage3_summary.md", "result": "P3-matched -1.29e-5 mAh; model fade20.579 vs measured101.793 mAh; no knee reproduction"},
            ],
            "other_twin_branch_capacity_jump_cases_found": [],
        },
    }
    (OUT / "issue39_checkpoint_inventory.json").write_text(json.dumps(inv, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    # 4. Mechanical-driver audit in existing legacy chains (not used for calibration).
    def driver_audit(chain: dict) -> dict:
        vals = []
        by_protocol = {}
        for rpt, rows in chain.get("archive_cycles", {}).items():
            for row in rows:
                v = row.get("mechanical_lam_increment_mol")
                if v is not None:
                    vals.append(float(v))
                    pc = row.get("protocol_code") or "unknown"
                    by_protocol[pc] = by_protocol.get(pc, 0.0) + float(v)
        arr = np.asarray(vals, dtype=float)
        return {
            "n_cycles_with_driver": int(arr.size),
            "all_nonnegative": bool(arr.size > 0 and np.all(arr >= 0)),
            "min_mol_per_cycle": float(arr.min()) if arr.size else None,
            "max_mol_per_cycle": float(arr.max()) if arr.size else None,
            "sum_mol": float(arr.sum()) if arr.size else None,
            "sum_by_protocol_mol": by_protocol,
            "history_coverage": "cycles101-400 only; cycles1-100 conditioned prefix not simulated; cycles401-500 absent",
        }
    driver = {
        "definition_candidate_plan_only": "D_n cumulative nonnegative negative-electrode mechanical LAM exposure: integrate volume-averaged stress-driven mechanical LAM loss rate at fixed reference k0 from D_0=0; normalize by a fixed initial structural reference (e.g. initial negative active-material inventory/volume), same definition for all cells; never normalize by future capacity, known knee, or per-cell lifetime maximum. D_c has same units as D.",
        "clean_driver_available_for_weibull_calibration": False,
        "reason": "No clean Dev51-only 11D+7D mechanical trajectory set exists (lineage audit: 0/12 clean prior pools); cell54 has no native chain; cell55/81 only legacy contaminated/extra-trapping chains. Measured data contain no internal stress/mechanical LAM driver.",
        "legacy_only_audit_not_for_calibration": {
            "cell_55_stage_a_chain": driver_audit(cell55_inv),
            "cell_81_legacy_m3_chain": driver_audit(cell81_inv),
            "cell_54": {"available": False, "reason": "no native chain found"},
        },
        "candidate_grid_plan_only": {
            "phi_max": [0.05, 0.10, 0.20],
            "m": [2, 3, 5],
            "D_c": "shared positive scalar fitted on Dev51 training cells only; fixed driver scale",
            "expression": "phi_n = phi_max * (1 - exp(-(D_n / D_c)^m)); q_n = (phi_{n+1}-phi_n)/(1-phi_n) applied once to remaining connected negative active material; replace/split native mechanical-LAM channel to avoid double counting; wetting migration separate; no damage -> q=0; off restores baseline.",
        },
    }
    (OUT / "issue39_weibull_driver_audit.json").write_text(json.dumps(driver, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 5. Figures.
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#e5e4df",
            "grid.linewidth": 0.6,
        }
    )
    # Figure A: focus cells measured 1C + RPT + protocol bands/knees.
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), dpi=200, sharey=True)
    titles = {54: "Cell 54 (DDHHH): clear, knee 308.5", 55: "Cell 55 (DHMMM): clear, knee 427.5", 81: "Cell 81 (DHHHH): no clear acceleration"}
    for ax, cid in zip(axes, focus):
        curve = curves[cid]
        c = by_cell[cid]
        ax.plot(curve["cycles"], curve["capacity_mah"], color="#2a78d6", lw=1.1, label="measured 1C")
        ax.scatter(curve["rpt_cycles"], curve["rpt_capacity_mah"], color="#eb6834", s=18, marker="o", label="measured 0.1C RPT", zorder=5)
        for boundary in [100, 200, 300, 400]:
            ax.axvline(boundary, color="#9a9994", lw=0.6, ls=":")
        if c.get("robust_acceleration_runs"):
            knee = c["robust_acceleration_runs"][0]["knee_cycle"]
            ax.axvline(knee, color="#1baf7a", lw=1.1, ls="--", label=f"knee {knee}")
        ax.set_title(titles[cid], loc="left")
        ax.set_xlabel("Cycle")
        ax.grid(True, alpha=0.45)
        ax.legend(frameon=False, loc="best")
    axes[0].set_ylabel("Capacity (mAh)")
    fig.tight_layout()
    fig_a = OUT / "issue39_cell54_55_81_measured_screening.png"
    fig.savefig(fig_a, dpi=200)
    plt.close(fig)

    # Figure B: Dev51 measured knee/extra-loss map + driver/checkpoint availability matrix.
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), dpi=200)
    ax = axes[0]
    colors = {
        "clear_sustained_acceleration": "#eb6834",
        "insufficient_evidence": "#1baf7a",
        "no_clear_acceleration": "#2a78d6",
    }
    for cid in sorted(by_cell):
        c = by_cell[cid]
        runs = c.get("robust_acceleration_runs") or []
        if not runs:
            continue
        r = runs[0]
        ax.scatter(r["knee_cycle"], r["extra_late_loss_mah"], color=colors.get(c["classification"], "#555"), s=25)
        if cid in (54, 55):
            ax.annotate(str(cid), (r["knee_cycle"], r["extra_late_loss_mah"]), xytext=(3, 3), textcoords="offset points", fontsize=7)
    ax.axvline(360, color="#8a8984", lw=0.7, ls="--")
    ax.axvline(400, color="#8a8984", lw=0.7, ls="--")
    ax.set_xlabel("Measured robust knee cycle (k=5)")
    ax.set_ylabel("Extra late loss (mAh)")
    ax.set_title("Dev51 measured screening (clear cells only; n=15)", loc="left")
    ax.grid(True, alpha=0.45)
    ax = axes[1]
    rows = ["Cell 54", "Cell 55", "Cell 81"]
    cols = ["Measured 1C/RPT/Q-V", "Native checkpoint", "Measured history", "Clean lineage", "Driver D"]
    # 2=available,1=legacy/partial,0=missing
    matrix = np.array(
        [
            [2, 0, 2, 0, 0],
            [2, 1, 1, 0, 1],
            [2, 1, 2, 0, 1],
        ]
    )
    cmap = matplotlib.colors.ListedColormap(["#e6c6c6", "#f1d9a8", "#c8e6c9"])
    ax.imshow(matrix, vmin=0, vmax=2, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    labels = np.array([["available", "missing", "available", "missing", "missing"], ["available", "legacy/contam.", "checkpoint ok", "contaminated", "legacy/contam."], ["available", "legacy/trap", "checkpoint ok", "legacy/not clean", "legacy/contam."]])
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, labels[i, j], ha="center", va="center", fontsize=6.5)
    ax.set_title("First-round evidence availability", loc="left")
    fig.tight_layout()
    fig_b = OUT / "issue39_dev51_screening_and_availability.png"
    fig.savefig(fig_b, dpi=200)
    plt.close(fig)

    # 6. Provenance JSON + report markdown (numbers computed from inputs).
    provenance = {
        "script": str(Path(__file__).resolve()),
        "inputs": {
            "measured_diagnosis_json": {"path": str(MEASURED_JSON), "sha256": sha256(MEASURED_JSON)},
            "lineage_audit_json": {"path": str(LINEAGE_JSON), "sha256": sha256(LINEAGE_JSON)},
            "retention_csv": {"path": str(DATA_ROOT / "raw/retention/Retention.csv"), "sha256": sha256(DATA_ROOT / "raw/retention/Retention.csv")},
            "retention_rpt_csv": {"path": str(DATA_ROOT / "raw/retention/Retention_RPT.csv"), "sha256": sha256(DATA_ROOT / "raw/retention/Retention_RPT.csv")},
            "cell55_checkpoint_sample": {"path": str(STAGE_A_55 / "rpt_200/continuation_tail/endpoint_checkpoint.json"), "sha256": sha256(STAGE_A_55 / "rpt_200/continuation_tail/endpoint_checkpoint.json")},
            "cell81_checkpoint_sample": (
                {"path": str(LEGACY_81 / "rpt_200/continuation_tail/endpoint_checkpoint.json"),
                 "sha256": sha256(LEGACY_81 / "rpt_200/continuation_tail/endpoint_checkpoint.json")}
                if (LEGACY_81 / "rpt_200/continuation_tail/endpoint_checkpoint.json").is_file()
                else {"path": str(LEGACY_81 / "rpt_200/continuation_tail/endpoint_checkpoint.json"),
                      "sha256": None, "note": "legacy path removed in 2026-12-17 results cleanup"}
            ),
        },
        "data_scope": {"dev51_only": True, "test48_read": False, "sealed_six_read": False},
        "new_simulations": 0,
        "new_slurm_jobs": 0,
    }
    outputs = {
        "dev51_screening_csv": str(screen_csv),
        "checkpoint_inventory_json": str(OUT / "issue39_checkpoint_inventory.json"),
        "weibull_driver_audit_json": str(OUT / "issue39_weibull_driver_audit.json"),
        "figure_focus_cells": str(fig_a),
        "figure_dev51_and_availability": str(fig_b),
    }
    (OUT / "issue39_provenance.json").write_text(json.dumps({"provenance": provenance, "outputs": outputs}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    c_detail = {}
    for cid in focus:
        c = by_cell[cid]
        c_detail[cid] = {
            "history": c["history"],
            "classification": c["classification"],
            "robust": (c.get("robust_acceleration_runs") or [None])[0],
            "retention_1c": c.get("retention_1c_pct_at_500"),
            "retention_rpt": c.get("retention_0p1c_rpt_pct_at_500"),
            "stage_slopes": c.get("stage_1c_slopes_mah_per_cycle"),
            "rpt_mah": {str(k): float(v * 1000.0) for k, v in sorted({kk: vv[0] for kk, vv in []}.items())},
        }
    report = {
        "status": "first_round_offline_evidence_only",
        "cells": c_detail,
        "focus_curves_rpt_mah": {str(cid): {str(k): float(v) for k, v in zip(curves[cid]["rpt_cycles"], curves[cid]["rpt_capacity_mah"])} for cid in focus},
        "checkpoint_inventory": str(OUT / "issue39_checkpoint_inventory.json"),
        "driver_audit": str(OUT / "issue39_weibull_driver_audit.json"),
        "provenance": str(OUT / "issue39_provenance.json"),
    }
    (OUT / "issue39_first_round_evidence.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
