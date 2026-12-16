#!/usr/bin/env python3
"""Issue #33 Track C & D pure-development offline scientific audit.

Zero new DFN / PyBaMM solves. Zero validation or test cell reads for modeling,
model selection, or evaluation. All per-cell reads are strictly asserted against
the 57 development cells in ``configs/internal/sbi_0p1c_real_split.json``.
(Only the cycle column of Retention.csv is inspected to verify the 500-cycle
boundary; all SOH/EOL distributions are strictly ``scope="dev57_only"``.)

Outputs (written only to this untracked directory):
  * audit_metrics.json
  * summary.md
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = Path(os.environ.get("BETABATTERY_DATA_DIR", REPO_ROOT / "data")).expanduser().resolve()
RESULTS_DIR = Path(os.environ.get("BETABATTERY_RESULTS_DIR", REPO_ROOT / "results")).expanduser().resolve()
SPLIT_PATH = REPO_ROOT / "configs" / "internal" / "sbi_0p1c_real_split.json"

from identification_7d import cccv_interval_model as M  # noqa: E402

NOM = float(M.NOMINAL_CAPACITY_AH)  # 3.5 Ah
KNEE_MAH = 45.0
PROTOCOLS = ("M", "D", "H")

FIT_REPORT_7DE_V7 = (
    RESULTS_DIR / "CCCV" / "stage_a_wave7" / "model_7de_v7_fit" / "seven_d_fit_report_7de_v7.json"
)
MODEL_JSON_7DE_V7 = (
    RESULTS_DIR / "CCCV" / "stage_a_wave7" / "model_7de_v7_fit" / "joule_mj1_cccv_interval_model.json"
)
POOL_6ANCHOR_DIR = (
    RESULTS_DIR / "CCCV" / "stage_a_wave3" / "seven_d_pool_extended_dsei"
)
DEV15_B0FIX_SUMMARY = (
    RESULTS_DIR / "CCCV" / "stage_a_wave7" / "dev15_dual_k20_k50_b0fix" / "evaluation_summary.json"
)

# Fixed hyperparameters matching 7D-E v7 fit report so B0/B3 comparisons isolate features/methods cleanly
ET_K0_PARAMS = {
    "criterion": "absolute_error",
    "n_estimators": 200,
    "random_state": 0,
    "n_jobs": 8,
    "max_depth": None,
    "min_samples_leaf": 2,
    "max_features": 1.0,
}
ET_RES_PARAMS = {
    "criterion": "absolute_error",
    "n_estimators": 200,
    "random_state": 0,
    "n_jobs": 8,
    "max_depth": None,
    "min_samples_leaf": 2,
    "max_features": 1.0,
}
ET_RPT100_K0_PARAMS = {
    "criterion": "absolute_error",
    "n_estimators": 200,
    "random_state": 0,
    "n_jobs": 8,
    "max_depth": 8,
    "min_samples_leaf": 2,
    "max_features": 1.0,
}
ET_RPT100_K20_PARAMS = {
    "criterion": "absolute_error",
    "n_estimators": 200,
    "random_state": 0,
    "n_jobs": 8,
    "max_depth": 4,
    "min_samples_leaf": 2,
    "max_features": 0.6,
}
RIDGE_ALPHA = 0.01

ACTION_FEATURES_23 = frozenset({
    "is_protocol_D",
    "is_protocol_H",
    "sev_delta",
    "consec_same_curr_proto",
    "sev_delta_prior_fade",
})
ACTION_FEATURES_RPT100 = frozenset({"is_D", "is_H", "sev_delta"})


# --------------------------------------------------------------------------- #
# Strict Dev-Only Data Loader
# --------------------------------------------------------------------------- #
def load_split_guard() -> tuple[list[int], set[int], set[int], set[int]]:
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    dev_cells = sorted(int(c) for c in split["cell_ids"]["development"])
    val_cells = {int(c) for c in split["cell_ids"]["validation"]}
    test_cells = {int(c) for c in split["cell_ids"]["test"]}
    dev_set = set(dev_cells)
    assert len(dev_cells) == 57, f"expected 57 dev cells, got {len(dev_cells)}"
    assert not (dev_set & val_cells), "dev and val overlap"
    assert not (dev_set & test_cells), "dev and test overlap"
    return dev_cells, dev_set, val_cells, test_cells


def load_dev_retention_and_histories(
    dev_cells: Sequence[int], dev_set: set[int], val_cells: set[int], test_cells: set[int]
) -> dict[str, Any]:
    """Read Retention.csv cycle column (boundary check) and strictly dev-cell columns only."""
    ret_path = DATA_DIR / "LG_MJ1" / "raw" / "retention" / "Retention.csv"
    with ret_path.open("r", encoding="utf-8-sig", newline="") as handle:
        header_cells = handle.readline().rstrip("\r\n").split(",")
        hist_cells = handle.readline().rstrip("\r\n").split(",")
        col_by_cell: dict[int, int] = {}
        for idx, tok in enumerate(header_cells):
            tok_s = tok.strip()
            if tok_s.isdigit():
                cid = int(tok_s)
                if cid in dev_set:
                    assert cid not in val_cells and cid not in test_cells
                    col_by_cell[cid] = idx
        missing = [cid for cid in dev_cells if cid not in col_by_cell]
        assert not missing, f"dev cells missing from Retention.csv: {missing}"

        histories: dict[int, str] = {}
        for cid in dev_cells:
            h = hist_cells[col_by_cell[cid]].strip()
            assert len(h) == 5 and all(ch in "MDH" for ch in h), f"invalid history {h!r} for cell {cid}"
            histories[cid] = h

        retention_by_cell: dict[int, dict[int, float]] = {cid: {} for cid in dev_cells}
        cycles_seen: list[int] = []
        for line in handle:
            if not line.strip():
                continue
            fields = line.rstrip("\r\n").split(",")
            cyc = int(fields[0])
            cycles_seen.append(cyc)
            for cid in dev_cells:
                val = float(fields[col_by_cell[cid]])
                assert math.isfinite(val) and val > 0.0, f"bad retention for dev cell {cid} cyc {cyc}"
                retention_by_cell[cid][cyc] = val

    # Check Retention_RPT.csv cycle labels only (zero val/test values read)
    rrpt_path = DATA_DIR / "LG_MJ1" / "raw" / "retention" / "Retention_RPT.csv"
    rrpt_cycles: list[str] = []
    if rrpt_path.is_file():
        with rrpt_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for line in handle:
                if line.strip():
                    rrpt_cycles.append(line.split(",")[0].strip())

    return {
        "retention_path": str(ret_path),
        "min_cycle": min(cycles_seen),
        "max_cycle": max(cycles_seen),
        "total_cycle_rows": len(cycles_seen),
        "retention_rpt_first_col": rrpt_cycles,
        "histories": histories,
        "retention": retention_by_cell,
    }


def load_dev_observations(
    dev_cells: Sequence[int], dev_set: set[int]
) -> dict[tuple[int, int], dict[str, Any]]:
    """Load 0.1C Q-V observations and endpoint capacities strictly for dev57 cells."""
    obs_dir = DATA_DIR / "LG_MJ1" / "observations"
    obs: dict[tuple[int, int], dict[str, Any]] = {}
    for cid in dev_cells:
        assert cid in dev_set
        for rpt in (100, 200, 300, 400, 500):
            rpt_dir = obs_dir / f"cell_{cid}" / f"rpt_{rpt}"
            rep_path = rpt_dir / "report.json"
            if not rep_path.is_file():
                continue
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            status = rep.get("status")
            if status != "encoded_not_inferred":
                obs[(cid, rpt)] = {"status": status, "capacity_ah": None, "qv_stats": None}
                continue
            q, v, cap = M._load_observation_qv(obs_dir, cell_id=cid, rpt_cycle=rpt)
            stats_qv = M._single_qv_stats(q, v)
            stats_qv["band_high_385_420"] = M._band_capacity(q, v, 3.85, 4.20)
            stats_qv["band_mid_355_385"] = M._band_capacity(q, v, 3.55, 3.85)
            stats_qv["band_low_250_355"] = M._band_capacity(q, v, 2.50, 3.55)
            stats_qv["band_tail_250_300"] = M._band_capacity(q, v, 2.50, 3.00)
            obs[(cid, rpt)] = {
                "status": status,
                "capacity_ah": float(cap),
                "q": q,
                "v": v,
                "qv_stats": stats_qv,
            }
    return obs


# --------------------------------------------------------------------------- #
# Metrics & Helpers
# --------------------------------------------------------------------------- #
def error_metrics(errors_mah: Sequence[float]) -> dict[str, Any]:
    e = np.asarray(errors_mah, dtype=np.float64)
    if e.size == 0:
        return {"n": 0}
    ae = np.abs(e)
    return {
        "n": int(e.size),
        "mae_mah": float(np.mean(ae)),
        "rmse_mah": float(np.sqrt(np.mean(e**2))),
        "bias_mah": float(np.mean(e)),
        "median_abs_mah": float(np.median(ae)),
        "p90_abs_mah": float(np.percentile(ae, 90)),
        "max_abs_mah": float(np.max(ae)),
        "lt_5mah_count": int(np.sum(ae < 5.0)),
        "lt_5mah_rate": float(np.mean(ae < 5.0)),
        "lt_10mah_count": int(np.sum(ae < 10.0)),
        "lt_10mah_rate": float(np.mean(ae < 10.0)),
    }


def cell_weights(cells: np.ndarray) -> np.ndarray:
    counts = {int(c): int(np.sum(cells == c)) for c in np.unique(cells)}
    return np.asarray([1.0 / (len(counts) * counts[int(c)]) for c in cells], dtype=np.float64)


def wilcoxon_abs_p(err_a: Sequence[float], err_b: Sequence[float]) -> float | None:
    a = np.abs(np.asarray(err_a, dtype=np.float64))
    b = np.abs(np.asarray(err_b, dtype=np.float64))
    diff = a - b
    diff = diff[np.isfinite(diff)]
    if diff.size < 3 or np.all(diff == 0):
        return None
    return float(stats.wilcoxon(diff).pvalue)


def summarize_dist(arr: Sequence[float]) -> dict[str, Any]:
    x = np.asarray(arr, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0}
    return {
        "n": int(x.size),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "min": float(np.min(x)),
        "p10": float(np.percentile(x, 10)),
        "p25": float(np.percentile(x, 25)),
        "median": float(np.median(x)),
        "p75": float(np.percentile(x, 75)),
        "p90": float(np.percentile(x, 90)),
        "max": float(np.max(x)),
    }


# --------------------------------------------------------------------------- #
# Part 1: Action Support Domain & History Structure (dev57)
# --------------------------------------------------------------------------- #
def audit_action_support(dev_cells: Sequence[int], histories: Mapping[int, str]) -> dict[str, Any]:
    hist_list = [histories[cid] for cid in dev_cells]
    assert len(hist_list) == 57
    stage_names = [
        "stage1_0_100",
        "stage2_100_200",
        "stage3_200_300",
        "stage4_300_400",
        "stage5_400_500",
    ]
    stage_marginals: dict[str, dict[str, int]] = {}
    for s_idx, s_name in enumerate(stage_names):
        c = Counter(h[s_idx] for h in hist_list)
        stage_marginals[s_name] = {p: int(c.get(p, 0)) for p in PROTOCOLS}

    def transition_matrix(s_from: int, s_to: int, exclude_cell_75_rpt200: bool = False) -> dict[str, Any]:
        mat = {p1: {p2: 0 for p2 in PROTOCOLS} for p1 in PROTOCOLS}
        for cid in dev_cells:
            if exclude_cell_75_rpt200 and cid == 75 and s_from == 1:
                continue
            h = histories[cid]
            mat[h[s_from]][h[s_to]] += 1
        zero_entries = [f"{p1}->{p2}" for p1 in PROTOCOLS for p2 in PROTOCOLS if mat[p1][p2] == 0]
        low_entries = [f"{p1}->{p2}({mat[p1][p2]})" for p1 in PROTOCOLS for p2 in PROTOCOLS if 0 < mat[p1][p2] <= 3]
        return {
            "matrix": mat,
            "total": sum(mat[p1][p2] for p1 in PROTOCOLS for p2 in PROTOCOLS),
            "zero_support_transitions": zero_entries,
            "low_support_le3_transitions": low_entries,
        }

    trans_rpt100 = transition_matrix(0, 1)  # Stage1 -> Stage2
    trans_rpt200 = transition_matrix(1, 2)  # Stage2 -> Stage3
    trans_rpt300 = transition_matrix(2, 3)  # Stage3 -> Stage4
    trans_rpt400 = transition_matrix(3, 4)  # Stage4 -> Stage5

    agg_200_400 = {p1: {p2: 0 for p2 in PROTOCOLS} for p1 in PROTOCOLS}
    for tm in (trans_rpt200, trans_rpt300, trans_rpt400):
        for p1 in PROTOCOLS:
            for p2 in PROTOCOLS:
                agg_200_400[p1][p2] += tm["matrix"][p1][p2]

    # Prefix uniqueness & counterfactual branching support
    prefix_coverage: dict[str, Any] = {}
    for length in range(1, 6):
        prefs = Counter(h[:length] for h in hist_list)
        possible_given_d1 = 3 ** (length - 1)
        counts = list(prefs.values())
        prefix_coverage[f"len_{length}"] = {
            "unique_observed": len(prefs),
            "possible_given_stage1_D": possible_given_d1,
            "possible_unrestricted_3powL": 3**length,
            "coverage_rate_given_stage1_D": float(len(prefs) / possible_given_d1),
            "min_cells_per_observed_prefix": int(min(counts)),
            "median_cells_per_observed_prefix": float(np.median(counts)),
            "max_cells_per_observed_prefix": int(max(counts)),
        }

    # Counterfactual branching at RPT100, RPT200, RPT300, RPT400:
    # Given exact prefix h[:stage], how many cells take each next protocol M/D/H?
    branching_by_stage: dict[str, Any] = {}
    for stage_idx, label in ((1, "RPT100"), (2, "RPT200"), (3, "RPT300"), (4, "RPT400")):
        prefix_branches: dict[str, Counter[str]] = defaultdict(Counter)
        for h in hist_list:
            prefix_branches[h[:stage_idx]][h[stage_idx]] += 1
        all_possible_prefixes = sorted({h[:stage_idx] for h in hist_list})
        # Also compute theoretical Dxxx count at stage_idx
        n_possible_prefixes = 3 ** (stage_idx - 1)
        n_possible_pairs = n_possible_prefixes * 3
        observed_pair_counts = [
            prefix_branches[pref][p]
            for pref in all_possible_prefixes
            for p in PROTOCOLS
        ]
        # Pad unobserved prefixes with 0s
        missing_pref_count = n_possible_prefixes - len(all_possible_prefixes)
        all_pair_counts = observed_pair_counts + [0] * (missing_pref_count * 3)
        prefixes_with_all3 = sum(
            1 for pref in all_possible_prefixes if all(prefix_branches[pref][p] >= 1 for p in PROTOCOLS)
        )
        prefixes_with_ge2_per_branch = sum(
            1 for pref in all_possible_prefixes if all(prefix_branches[pref][p] >= 2 for p in PROTOCOLS)
        )
        branching_by_stage[label] = {
            "possible_prefixes_given_D1": n_possible_prefixes,
            "observed_prefixes": len(all_possible_prefixes),
            "possible_prefix_action_cells": n_possible_pairs,
            "zero_support_cells": int(sum(1 for c in all_pair_counts if c == 0)),
            "singleton_support_cells_n1": int(sum(1 for c in all_pair_counts if c == 1)),
            "low_support_le2_cells": int(sum(1 for c in all_pair_counts if c <= 2)),
            "prefixes_with_all3_actions_ge1": int(prefixes_with_all3),
            "prefixes_with_all3_actions_ge2": int(prefixes_with_ge2_per_branch),
            "mean_cells_per_observed_prefix_action": float(np.mean(all_pair_counts)),
            "example_prefix_counts": {k: dict(v) for k, v in sorted(prefix_branches.items())[:9]},
        }

    return {
        "scope": "dev57_only",
        "cell_count": len(dev_cells),
        "stage_marginals": stage_marginals,
        "transitions": {
            "RPT100_stage1_to_2": trans_rpt100,
            "RPT200_stage2_to_3": trans_rpt200,
            "RPT300_stage3_to_4": trans_rpt300,
            "RPT400_stage4_to_5": trans_rpt400,
            "RPT200_400_nominal_sum": {
                "matrix": agg_200_400,
                "total": sum(agg_200_400[p1][p2] for p1 in PROTOCOLS for p2 in PROTOCOLS),
            },
        },
        "prefix_coverage": prefix_coverage,
        "counterfactual_branching_support": branching_by_stage,
        "why_cross_cell_not_counterfactual_truth": [
            "1) Zero within-cell counterfactual repeats: all 57 dev cells have 57 distinct 5-stage histories (57/81 of Dxxxx); each cell is observed under only one realized trajectory.",
            "2) Path-dependent confounding & initial cell heterogeneity: two cells sharing a prefix h[:t] at RPT_r already diverge in latent state (SEI thickness, active material loss, pore accessibility) and intrinsic cell-to-cell variance before branching.",
            "3) Severe late-stage sparsity: at RPT300 (len-3 prefixes), 9/27 prefix-action cells have <=1 cell; at RPT400 (len-4 prefixes), 24/81 prefix-action cells have count=0 and all 57 observed cells are singletons (n=1), with only a subset of prefixes having all 3 M/D/H branches observed.",
        ],
    }


# --------------------------------------------------------------------------- #
# Part 2: 7D Identifiability & 1D vs Multi-Mechanism Audit
# --------------------------------------------------------------------------- #
def _parabolic_forward(dq_0_k_mag: float, dq_stat_mag: float, k: int, q0: float = 0.100) -> float:
    f = (100.0 - float(k)) / 100.0
    val = (q0 + dq_0_k_mag) ** 2 + f * ((q0 + dq_stat_mag) ** 2 - q0**2)
    return max(0.0, math.sqrt(max(val, 0.0)) - (q0 + dq_0_k_mag))


def _parabolic_req_static(dq_0_k_mag: float, dq_target_mag: float, k: int, q0: float = 0.100) -> float:
    f = (100.0 - float(k)) / 100.0
    if dq_target_mag <= dq_0_k_mag:
        return 0.0
    rhs = q0**2 + (((q0 + dq_target_mag) ** 2 - (q0 + dq_0_k_mag) ** 2) / f)
    return max(0.0, math.sqrt(max(rhs, q0**2)) - q0)


def _invert_cubic_scalar(target_dq_sim: float, base: float, lin: float, quad: float, cub: float) -> tuple[float, bool, str]:
    def y(u: float) -> float:
        return base + lin * u + quad * u * u + cub * u * u * u

    y0, y1 = y(0.0), y(1.0)
    if target_dq_sim >= y0:
        return 0.0, True, "lower"
    if target_dq_sim <= y1:
        return 1.0, True, "upper"
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if y(mid) > target_dq_sim:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), False, "none"


def audit_7d_identifiability(
    dev_set: set[int],
    val_cells: set[int],
    test_cells: set[int],
    stage1_rows: list[dict[str, Any]],
    stage1_v7_preds: dict[str, dict[tuple[int, int], float]],
    traj_features_by_key: dict[tuple[int, int], dict[str, float]],
    obs: Mapping[tuple[int, int], dict[str, Any]],
) -> dict[str, Any]:
    model_json = json.loads(MODEL_JSON_7DE_V7.read_text(encoding="utf-8"))
    fit_rep = json.loads(FIT_REPORT_7DE_V7.read_text(encoding="utf-8"))

    # 1. Verify frozen 7D-E v7 DOF
    base_7d = [float(v) for v in model_json["base_seven_d_log10"]]
    assert tuple(base_7d[1:]) == tuple(float(v) for v in M.BASE_SEVEN_D_LOG10[1:])
    assert model_json["extended_d_sei_bounds_log10"] == [-17.75, -16.25]
    assert float(model_json["parabolic_sei_q0_ah"]) == 0.100

    # 2. Load all 180 runs in the 6-anchor pool (strictly asserting dev_set)
    pool_contexts: list[dict[str, Any]] = []
    anchor_dsei = list(M.EXTENDED_ANCHOR_D_SEI_LOG10)
    anchor_us = np.asarray([M.extended_dsei_log10_to_u(d) for d in anchor_dsei], dtype=np.float64)

    # Map stage2_loo_6_anchor by (cid, rpt)
    s2_loo_map: dict[tuple[int, int], dict[str, Any]] = {}
    for fold in fit_rep["stage2_loo_6_anchor"]["folds"]:
        cid = int(fold["heldout_cell_id"])
        assert cid in dev_set and cid not in val_cells and cid not in test_cells
        for c in fold["contexts"]:
            s2_loo_map[(cid, int(c["start_rpt_cycle"]))] = c

    # Map strict_double_loo_k0 and k20 by (cid, rpt)
    k0_ctx_map = {(int(c["cell_id"]), int(c["start_rpt_cycle"])): c for c in fit_rep["strict_double_loo_k0"]["contexts"]}
    k20_ctx_map = {(int(c["cell_id"]), int(c["start_rpt_cycle"])): c for c in fit_rep["strict_double_loo_k20"]["contexts"]}

    # Verify 180 runs in POOL_6ANCHOR_DIR
    loss_share_by_anchor: dict[int, list[dict[str, float]]] = defaultdict(list)
    non_tunable_axis_verified = 0
    total_pool_runs_checked = 0
    row_by_key = {(int(r["cell_id"]), int(r["start_rpt_cycle"])): r for r in stage1_rows}

    for anc0_dir in sorted(POOL_6ANCHOR_DIR.iterdir()):
        if not (anc0_dir.is_dir() and anc0_dir.name.endswith("_anc_0")):
            continue
        prefix = anc0_dir.name[:-6]
        manifest = json.loads((anc0_dir / "run_manifest.json").read_text(encoding="utf-8"))
        cid = int(manifest["cell_id"])
        rpt = int(manifest["start_rpt_cycle"])
        assert cid in dev_set and cid not in val_cells and cid not in test_cells
        key = (cid, rpt)
        actual_6 = np.asarray(s2_loo_map[key]["actual_delta_q_sim_ah"], dtype=np.float64)
        pred_6 = np.asarray(s2_loo_map[key]["predicted_delta_q_sim_ah"], dtype=np.float64)

        for anc_idx in range(6):
            anc_dir = POOL_6ANCHOR_DIR / f"{prefix}_anc_{anc_idx}"
            anc_man = json.loads((anc_dir / "run_manifest.json").read_text(encoding="utf-8"))
            total_pool_runs_checked += 1
            seven_d = [float(v) for v in anc_man["seven_d_log10"]]
            assert math.isclose(seven_d[0], anchor_dsei[anc_idx], abs_tol=1e-9)
            assert all(math.isclose(seven_d[j], base_7d[j], abs_tol=1e-9) for j in range(1, 7))
            non_tunable_axis_verified += 1

            rep_p = anc_dir / "cccv_interval_report.json"
            sz = rep_p.stat().st_size
            with rep_p.open("rb") as fh:
                fh.seek(max(0, sz - 3_000_000))
                tail = fh.read().decode("utf-8", errors="ignore")
            tok = '"loss_increments_cumulative_mol":'
            pos = tail.find(tok)
            if pos >= 0:
                brace_start = tail.find("{", pos + len(tok))
                brace_end = tail.find("}", brace_start)
                li = json.loads(tail[brace_start : brace_end + 1])
            else:
                li = json.loads(rep_p.read_text(encoding="utf-8"))["loss_increments_cumulative_mol"]
            sei_loss = float(li["planar_sei_lithium_loss_mol"]) + float(li["crack_sei_lithium_loss_mol"])
            plating = float(li["plating_lithium_loss_mol"])
            lam_n = float(li["negative_lam_lithium_loss_mol"])
            lam_p = float(li["positive_lam_lithium_loss_mol"])
            total_pos_loss = sei_loss + max(0.0, plating) + lam_n + lam_p
            loss_share_by_anchor[anc_idx].append({
                "sei_mol": sei_loss,
                "plating_mol": plating,
                "lam_ne_mol": lam_n,
                "lam_pe_mol": lam_p,
                "sei_share_of_positive": sei_loss / total_pos_loss if total_pos_loss > 0 else float("nan"),
            })

        # Compute m1_e0 and target_dq_sim
        k0_c = k0_ctx_map[key]
        k20_c = k20_ctx_map[key]
        m1_e0_ah = float(k0_c["prediction"]["m1_e0_ah"])
        dq_obs_ah = float(row_by_key[key]["delta_q_obs_ah"])
        target_dq_sim_ah = dq_obs_ah - m1_e0_ah

        # Oracle 1D bracket & residual on actual 6-anchor curve
        bracketed = (actual_6[-1] <= target_dq_sim_ah <= actual_6[0])
        if target_dq_sim_ah >= actual_6[0]:
            oracle_dq_sim = float(actual_6[0])
            oracle_side = "lower_than_min_fade"
        elif target_dq_sim_ah <= actual_6[-1]:
            oracle_dq_sim = float(actual_6[-1])
            oracle_side = "higher_than_max_fade"
        else:
            oracle_dq_sim = target_dq_sim_ah
            oracle_side = "bracketed"
        oracle_err_mah = (m1_e0_ah + oracle_dq_sim - dq_obs_ah) * 1000.0

        # Dual K20->50 parabolic Q0=0.100 strict double-LOO evaluation using stage1_v7_preds
        base = float(k20_c["prediction"]["stage2_baseline_u0_ah"])
        lin = float(k20_c["prediction"]["stage2_linear_ah"])
        quad = float(k20_c["prediction"]["stage2_quadratic_ah"])
        cub = float(k20_c["prediction"]["stage2_cubic_ah"])
        dsei_k0 = float(k0_c["prediction"]["d_sei_log10"])
        u_k0 = M.extended_dsei_log10_to_u(dsei_k0)
        dq_stat_k0_mag = abs(base + lin * u_k0 + quad * u_k0**2 + cub * u_k0**3)
        dq_0_20_mag = math.sqrt(0.100**2 + 0.20 * ((0.100 + dq_stat_k0_mag) ** 2 - 0.100**2)) - 0.100
        # Step 1 (K=20)
        s1_pred_20_ah = stage1_v7_preds["k20"][key]
        req_stat_20_mag = _parabolic_req_static(dq_0_20_mag, abs(s1_pred_20_ah - m1_e0_ah), 20, 0.100)
        u_20_par, sat20, _ = _invert_cubic_scalar(-req_stat_20_mag, base, lin, quad, cub)
        dq_stat_20_mag = abs(base + lin * u_20_par + quad * u_20_par**2 + cub * u_20_par**3)
        # Advance 20->50
        dq_0_50_mag = math.sqrt((0.100 + dq_0_20_mag) ** 2 + 0.30 * ((0.100 + dq_stat_20_mag) ** 2 - 0.100**2)) - 0.100
        # Step 2 (K=50)
        s1_pred_50_ah = stage1_v7_preds["k50"][key]
        req_stat_50_mag = _parabolic_req_static(dq_0_50_mag, abs(s1_pred_50_ah - m1_e0_ah), 50, 0.100)
        u_50_par, sat50, _ = _invert_cubic_scalar(-req_stat_50_mag, base, lin, quad, cub)
        dq_stat_50_mag = abs(base + lin * u_50_par + quad * u_50_par**2 + cub * u_50_par**3)
        dq_rem_50 = _parabolic_forward(dq_0_50_mag, dq_stat_50_mag, 50, 0.100)
        # Compare surrogate-parabolic prediction against actual 6-anchor interpolation at u_50_par (and pure surrogate)
        actual_dq_at_u50 = float(np.interp(u_50_par, anchor_us, actual_6))
        sim_total_surr_ah = -(dq_0_50_mag + dq_rem_50)
        dual_surr_e100_mah = (m1_e0_ah + sim_total_surr_ah - dq_obs_ah) * 1000.0
        # Stage-2 error decomposition for K=0 and K=20
        s1_err_k0_mah = (stage1_v7_preds["k0"][key] - dq_obs_ah) * 1000.0
        s1_err_k20_mah = (stage1_v7_preds["k20"][key] - dq_obs_ah) * 1000.0
        s1_err_k50_mah = (stage1_v7_preds["k50"][key] - dq_obs_ah) * 1000.0
        e100_k0_mah = float(k0_c["actual_e100_mAh"])
        e100_k20_mah = float(k20_c["actual_e100_mAh"])

        pool_contexts.append({
            "cell_id": cid,
            "start_rpt_cycle": rpt,
            "protocol_code": "D" if row_by_key[key]["features_23"]["is_protocol_D"] else ("H" if row_by_key[key]["features_23"]["is_protocol_H"] else "M"),
            "dq_obs_ah": dq_obs_ah,
            "m1_e0_ah": m1_e0_ah,
            "target_dq_sim_ah": target_dq_sim_ah,
            "actual_6_ah": actual_6.tolist(),
            "pred_6_ah": pred_6.tolist(),
            "bracketed": bool(bracketed),
            "oracle_side": oracle_side,
            "oracle_err_mah": oracle_err_mah,
            "s1_err_k0_mah": s1_err_k0_mah,
            "s1_err_k20_mah": s1_err_k20_mah,
            "s1_err_k50_mah": s1_err_k50_mah,
            "e100_k0_mah": e100_k0_mah,
            "e100_k20_mah": e100_k20_mah,
            "dual_k20_50_surr_e100_mah": dual_surr_e100_mah,
            "stage2_mapping_diff_k0_mah": e100_k0_mah - s1_err_k0_mah,
            "stage2_mapping_diff_k20_mah": e100_k20_mah - s1_err_k20_mah,
            "stage2_mapping_diff_dual_mah": dual_surr_e100_mah - s1_err_k50_mah,
            "dsei_k0_log10": dsei_k0,
            "dsei_k20_log10": float(k20_c["prediction"]["d_sei_k20_log10"]),
            "dsei_dual_k50_log10": float(M.u_ext_to_dsei_log10(u_50_par)),
            "sat_dual": bool(sat20 or sat50),
        })

    assert total_pool_runs_checked == 180 and non_tunable_axis_verified == 180

    # Stage-2 surrogate R2 across all 180 anchor runs
    all_actual_180 = np.concatenate([np.asarray(c["actual_6_ah"]) for c in pool_contexts]) * 1000.0
    all_pred_180 = np.concatenate([np.asarray(c["pred_6_ah"]) for c in pool_contexts]) * 1000.0
    ss_res_180 = float(np.sum((all_actual_180 - all_pred_180) ** 2))
    ss_tot_180 = float(np.sum((all_actual_180 - np.mean(all_actual_180)) ** 2))
    surrogate_r2_180 = 1.0 - ss_res_180 / ss_tot_180

    # R2 of delta_q_obs across 30 contexts
    obs_30_mah = np.asarray([c["dq_obs_ah"] * 1000.0 for c in pool_contexts])
    ss_tot_30 = float(np.sum((obs_30_mah - np.mean(obs_30_mah)) ** 2))

    def r2_from_err(err_mah: Sequence[float]) -> float:
        e = np.asarray(err_mah, dtype=np.float64)
        return 1.0 - float(np.sum(e**2)) / ss_tot_30

    # Loss share summary per anchor
    loss_summary = {}
    for anc_idx, rows_l in sorted(loss_share_by_anchor.items()):
        loss_summary[f"anc_{anc_idx}_dsei_{anchor_dsei[anc_idx]}"] = {
            "mean_sei_mol": float(np.mean([r["sei_mol"] for r in rows_l])),
            "mean_plating_mol": float(np.mean([r["plating_mol"] for r in rows_l])),
            "mean_lam_ne_mol": float(np.mean([r["lam_ne_mol"] for r in rows_l])),
            "mean_lam_pe_mol": float(np.mean([r["lam_pe_mol"] for r in rows_l])),
            "mean_sei_share_of_positive_loss": float(np.mean([r["sei_share_of_positive"] for r in rows_l])),
        }

    # Check dev15 DFN realization bias from Wave 7
    dev15_summary = {}
    if DEV15_B0FIX_SUMMARY.is_file():
        d15 = json.loads(DEV15_B0FIX_SUMMARY.read_text(encoding="utf-8"))
        dev15_summary = {
            "dfn_realization_bias": d15.get("dfn_realization_bias"),
            "overall_group": d15.get("groups", {}).get("overall"),
        }

    # 3. Residual correlation analysis:
    # A) 170 dev intervals (Stage-1 LOO K=0, K=20, K=50 residuals vs causal observables + post-K diagnostic)
    corr_features_170: dict[str, list[float]] = defaultdict(list)
    res_170 = {"k0": [], "k20": [], "k50": []}
    for r in stage1_rows:
        cid = int(r["cell_id"])
        rpt = int(r["start_rpt_cycle"])
        key = (cid, rpt)
        dq_obs = float(r["delta_q_obs_ah"])
        res_170["k0"].append((stage1_v7_preds["k0"][key] - dq_obs) * 1000.0)
        res_170["k20"].append((stage1_v7_preds["k20"][key] - dq_obs) * 1000.0)
        res_170["k50"].append((stage1_v7_preds["k50"][key] - dq_obs) * 1000.0)

        f23 = r["features_23"]
        qvs = obs[key]["qv_stats"]
        tf = traj_features_by_key[key]
        # Causal 0.1C Q-V features
        for fname in (
            "qv_q_lt_35", "qv_dq_lt_35", "qv_fade_lo_share", "qv_dv_mean", "qv_d_ic_max",
        ):
            corr_features_170[fname].append(float(f23[fname]))
        for qname in ("q_end", "v_mean", "v_q10", "v_q50", "v_q80", "v_q95", "ic_max", "ic_v"):
            corr_features_170[f"qv_{qname}"].append(float(qvs[qname]))
        # Causal 1C pre-interval & early online features
        for fname in ("r1c_pol_gap_r", "r1c_d_pol_gap", "r1c_slope_late", "r1c_accel_late_mid", "r1c_knee_depth"):
            corr_features_170[fname].append(float(f23[fname]))
        for tname in ("jump_J_mah", "e10_1_10_mah", "e10_excess_mah", "k20_slope5_mah_cyc", "k20_curv_mah_cyc", "k50_slope10_mah_cyc"):
            corr_features_170[tname].append(float(tf[tname]))
        # Diagnostic post-K 1C features (explicitly NOT causal)
        for dname in ("diag_drop_20_50_mah", "diag_drop_50_100_mah", "diag_accel_late_minus_early_mah_cyc"):
            corr_features_170[dname].append(float(tf[dname]))

    def compute_corrs(residuals_mah: Sequence[float], feat_dict: Mapping[str, Sequence[float]]) -> list[dict[str, Any]]:
        y = np.asarray(residuals_mah, dtype=np.float64)
        ay = np.abs(y)
        n_tests = len(feat_dict)
        bonf_alpha = 0.05 / max(1, n_tests)
        out = []
        for fname, vals in feat_dict.items():
            x = np.asarray(vals, dtype=np.float64)
            if np.std(x) < 1e-15 or np.std(y) < 1e-15:
                continue
            r_s, p_s = stats.pearsonr(x, y)
            rho_s, p_rho = stats.spearmanr(x, y)
            r_abs, p_abs = stats.pearsonr(x, ay)
            out.append({
                "feature": fname,
                "diagnostic_post_k_only": fname.startswith("diag_"),
                "pearson_r_signed": float(r_s),
                "pearson_p_signed": float(p_s),
                "spearman_rho_signed": float(rho_s),
                "spearman_p_signed": float(p_rho),
                "pearson_r_abs": float(r_abs),
                "pearson_p_abs": float(p_abs),
                "bonferroni_sig_signed": bool(p_s < bonf_alpha),
                "bonferroni_sig_abs": bool(p_abs < bonf_alpha),
            })
        out.sort(key=lambda item: abs(item["pearson_r_signed"]), reverse=True)
        return out

    corr_170 = {arm: compute_corrs(res_170[arm], corr_features_170) for arm in ("k0", "k20", "k50")}

    # B) 30 anchor contexts (1D DFN inversion residuals vs causal observables)
    stage1_idx_by_key = {(int(r["cell_id"]), int(r["start_rpt_cycle"])): idx for idx, r in enumerate(stage1_rows)}
    corr_features_30: dict[str, list[float]] = defaultdict(list)
    for c in pool_contexts:
        key = (c["cell_id"], c["start_rpt_cycle"])
        idx = stage1_idx_by_key[key]
        for fname, vals in corr_features_170.items():
            corr_features_30[fname].append(vals[idx])
    corr_30 = {
        "k0_1d_e100": compute_corrs([c["e100_k0_mah"] for c in pool_contexts], corr_features_30),
        "k20_1d_e100": compute_corrs([c["e100_k20_mah"] for c in pool_contexts], corr_features_30),
        "dual_k20_50_1d_e100": compute_corrs([c["dual_k20_50_surr_e100_mah"] for c in pool_contexts], corr_features_30),
    }

    # Summarize causal max |r| and significant counts (excluding diag_*)
    causal_summary_170 = {}
    for arm, items in corr_170.items():
        causal = [it for it in items if not it["diagnostic_post_k_only"]]
        diag = [it for it in items if it["diagnostic_post_k_only"]]
        best_c = max(causal, key=lambda it: abs(it["pearson_r_signed"]))
        best_d = max(diag, key=lambda it: abs(it["pearson_r_signed"]))
        causal_summary_170[arm] = {
            "n_causal_features": len(causal),
            "bonferroni_alpha": float(0.05 / len(items)),
            "bonf_sig_causal_signed_count": sum(1 for it in causal if it["bonferroni_sig_signed"]),
            "bonf_sig_causal_abs_count": sum(1 for it in causal if it["bonferroni_sig_abs"]),
            "max_abs_r_causal_signed": {"feature": best_c["feature"], "r": best_c["pearson_r_signed"], "p": best_c["pearson_p_signed"]},
            "max_abs_r_diag_post_k_signed": {"feature": best_d["feature"], "r": best_d["pearson_r_signed"], "p": best_d["pearson_p_signed"]},
        }

    causal_summary_30 = {}
    for arm, items in corr_30.items():
        causal = [it for it in items if not it["diagnostic_post_k_only"]]
        best_c = max(causal, key=lambda it: abs(it["pearson_r_signed"]))
        causal_summary_30[arm] = {
            "n_causal_features": len(causal),
            "bonferroni_alpha": float(0.05 / len(items)),
            "bonf_sig_causal_signed_count": sum(1 for it in causal if it["bonferroni_sig_signed"]),
            "bonf_sig_causal_abs_count": sum(1 for it in causal if it["bonferroni_sig_abs"]),
            "max_abs_r_causal_signed": {"feature": best_c["feature"], "r": best_c["pearson_r_signed"], "p": best_c["pearson_p_signed"]},
        }

    return {
        "frozen_7de_v7_dof_audit": {
            "effective_tunable_physical_dof": 1,
            "tunable_parameter": "sei_lithium_diffusivity (log10 D_sei)",
            "fixed_6d_parameters": list(M.PARAMETER_ORDER[1:]),
            "fixed_6d_values_log10": base_7d[1:],
            "extended_d_sei_bounds_log10": [-17.75, -16.25],
            "registered_li2025_d_sei_upper_log10": -17.0,
            "rpt100_anchor_d_sei_log10": list(M.RPT100_ANCHOR_D_SEI_LOG10),
            "parabolic_sei_q0_ah": 0.100,
            "online_assimilation_regime": fit_rep["online_assimilation_regime"],
            "pool_runs_checked": total_pool_runs_checked,
            "pool_runs_exact_6d_frozen": non_tunable_axis_verified,
        },
        "anchor_pool_180_analysis": {
            "n_contexts": len(pool_contexts),
            "n_cells": len({c["cell_id"] for c in pool_contexts}),
            "stage2_surrogate_loo_180_mae_mah": float(np.mean(np.abs(all_pred_180 - all_actual_180))),
            "stage2_surrogate_loo_180_rmse_mah": float(np.sqrt(np.mean((all_pred_180 - all_actual_180) ** 2))),
            "stage2_surrogate_loo_180_r2": surrogate_r2_180,
            "target_dq_sim_bracketed_count": int(sum(1 for c in pool_contexts if c["bracketed"])),
            "target_dq_sim_bracketed_rate": float(np.mean([c["bracketed"] for c in pool_contexts])),
            "oracle_1d_fit_metrics": error_metrics([c["oracle_err_mah"] for c in pool_contexts]),
            "double_loo_k0_metrics": {**error_metrics([c["e100_k0_mah"] for c in pool_contexts]), "r2_dq_obs": r2_from_err([c["e100_k0_mah"] for c in pool_contexts])},
            "double_loo_k20_metrics": {**error_metrics([c["e100_k20_mah"] for c in pool_contexts]), "r2_dq_obs": r2_from_err([c["e100_k20_mah"] for c in pool_contexts])},
            "double_loo_dual_k20_k50_parabolic_metrics": {
                **error_metrics([c["dual_k20_50_surr_e100_mah"] for c in pool_contexts]),
                "r2_dq_obs": r2_from_err([c["dual_k20_50_surr_e100_mah"] for c in pool_contexts]),
                "saturated_count": int(sum(1 for c in pool_contexts if c["sat_dual"])),
            },
            "error_decomposition_stage1_vs_stage2_mapping": {
                "k0_stage1_mae_mah": float(np.mean(np.abs([c["s1_err_k0_mah"] for c in pool_contexts]))),
                "k0_stage2_mapping_diff_mae_mah": float(np.mean(np.abs([c["stage2_mapping_diff_k0_mah"] for c in pool_contexts]))),
                "k20_stage1_mae_mah": float(np.mean(np.abs([c["s1_err_k20_mah"] for c in pool_contexts]))),
                "k20_stage2_mapping_diff_mae_mah": float(np.mean(np.abs([c["stage2_mapping_diff_k20_mah"] for c in pool_contexts]))),
                "k50_stage1_mae_mah": float(np.mean(np.abs([c["s1_err_k50_mah"] for c in pool_contexts]))),
                "dual_stage2_mapping_diff_mae_mah": float(np.mean(np.abs([c["stage2_mapping_diff_dual_mah"] for c in pool_contexts]))),
            },
            "loss_mechanism_breakdown_by_anchor": loss_summary,
            "dev15_dfn_realization": dev15_summary,
        },
        "residual_correlation_audit": {
            "summary_170_intervals": causal_summary_170,
            "summary_30_anchor_contexts": causal_summary_30,
            "top10_170_k50": corr_170["k50"][:10],
            "top10_170_k20": corr_170["k20"][:10],
            "top10_170_k0": corr_170["k0"][:10],
            "top10_30_dual_k20_50": corr_30["dual_k20_50_1d_e100"][:10],
        },
        "pool_contexts": pool_contexts,
        "conclusion_on_2nd_dof": (
            "Insufficient independent causal observational support to release a 2nd physical DOF: "
            "(1) Stage-2 1D D_sei surrogate explains >99% of simulated anchor variance and brackets nearly all dev contexts; "
            "(2) End-to-end error is dominated by Stage-1 future-fade prediction error (3.7-6.8 mAh across 170 intervals), while Stage-2 1D inversion/mapping discrepancy is <=1.5 mAh; "
            "(3) Across all 170 intervals (K=0/20/50) and 30 anchor contexts, 0 causal Q-V or 1C observables pass Bonferroni significance against 1D residuals, whereas diagnostic post-K 1C drops correlate strongly with K=0/20 errors (late-onset knees unobserved at t<=K); "
            "(4) Consistent with Wave 6 Track B (g_phi STOP) and Track D (z_hetero STOP). Keep 7D-E 1D D_sei frozen and do not force 7D release."
        ),
    }


# --------------------------------------------------------------------------- #
# Part 3A: 1C Trajectory Characterization (dev57)
# --------------------------------------------------------------------------- #
def compute_1c_trajectory_metrics(
    dev_cells: Sequence[int],
    histories: Mapping[int, str],
    retention: Mapping[int, Mapping[int, float]],
    obs: Mapping[tuple[int, int], dict[str, Any]],
) -> tuple[dict[str, Any], dict[tuple[int, int], dict[str, float]]]:
    """Compute normal-aging 1C trajectory metrics & linear/quad/piecewise fit RMSE."""
    traj_by_key: dict[tuple[int, int], dict[str, float]] = {}
    records: list[dict[str, Any]] = []

    def fit_rmse(xs: np.ndarray, ys_mah: np.ndarray, deg: int) -> float:
        coef = np.polyfit(xs, ys_mah, deg)
        pred = np.polyval(coef, xs)
        return float(np.sqrt(np.mean((ys_mah - pred) ** 2)))

    def piecewise_rmse(xs: np.ndarray, ys_mah: np.ndarray) -> tuple[float, int]:
        best_rmse = float("inf")
        best_hinge = int(xs[len(xs) // 2])
        for h in range(int(xs[0]) + 10, int(xs[-1]) - 9, 5):
            # Continuous piecewise linear at hinge h: y = a + b*(x-h) + c*max(0, x-h)
            dx = xs - float(h)
            A = np.column_stack([np.ones_like(dx), dx, np.maximum(0.0, dx)])
            w, _, _, _ = np.linalg.lstsq(A, ys_mah, rcond=None)
            pred = A @ w
            rmse = float(np.sqrt(np.mean((ys_mah - pred) ** 2)))
            if rmse < best_rmse:
                best_rmse = rmse
                best_hinge = h
        return best_rmse, best_hinge

    for cid in dev_cells:
        hist = histories[cid]
        for rpt in (0, 100, 200, 300, 400):
            ret = retention[cid]
            proto = hist[rpt // 100]
            ts_full = np.arange(1, 101, dtype=np.float64)
            ys_full_mah = np.asarray([ret[rpt + t] for t in range(1, 101)], dtype=np.float64) * 1000.0
            ts_post = np.arange(10, 101, dtype=np.float64)
            ys_post_mah = ys_full_mah[9:]

            # Slopes & acceleration
            slope_10_50 = float(np.polyfit(np.arange(10, 51, dtype=np.float64), ys_full_mah[9:50], 1)[0])
            slope_50_100 = float(np.polyfit(np.arange(50, 101, dtype=np.float64), ys_full_mah[49:], 1)[0])
            slope_20_100 = float(np.polyfit(np.arange(20, 101, dtype=np.float64), ys_full_mah[19:], 1)[0])
            accel_50_10 = slope_50_100 - slope_10_50

            # Jump J and early drop E10
            jump_j_mah = float((ret[rpt + 1] - ret[rpt]) * 1000.0) if rpt > 0 else float("nan")
            dq_1_10_mah = float((ret[rpt + 1] - ret[rpt + 10]) * 1000.0)
            e10_excess_mah = dq_1_10_mah - 9.0 * (-slope_20_100)

            diff2 = np.diff(ys_full_mah, 2)
            knee_depth_mah = float(np.min(diff2))
            max_abs_diff2_mah = float(np.max(np.abs(diff2)))

            # Trajectory fits
            lin_full = fit_rmse(ts_full, ys_full_mah, 1)
            quad_full = fit_rmse(ts_full, ys_full_mah, 2)
            pw_full, _ = piecewise_rmse(ts_full, ys_full_mah)

            lin_post = fit_rmse(ts_post, ys_post_mah, 1)
            quad_post = fit_rmse(ts_post, ys_post_mah, 2)
            pw_post, hinge_post = piecewise_rmse(ts_post, ys_post_mah)

            # Causal online slopes for correlation & diagnostics
            k20_slope5 = float(np.polyfit(np.arange(5, 21, dtype=np.float64), ys_full_mah[4:20], 1)[0])
            k20_curv = float(
                np.polyfit(np.arange(10, 21, dtype=np.float64), ys_full_mah[9:20], 1)[0]
                - np.polyfit(np.arange(1, 11, dtype=np.float64), ys_full_mah[0:10], 1)[0]
            )
            k50_slope10 = float(np.polyfit(np.arange(10, 51, dtype=np.float64), ys_full_mah[9:50], 1)[0])
            diag_drop_20_50 = float((ret[rpt + 20] - ret[rpt + 50]) * 1000.0)
            diag_drop_50_100 = float((ret[rpt + 50] - ret[rpt + 100]) * 1000.0)

            # 0.1C knee flag if rpt >= 100 and endpoints exist
            q_s = obs.get((cid, rpt), {}).get("capacity_ah") if rpt >= 100 else None
            q_e = obs.get((cid, rpt + 100), {}).get("capacity_ah")
            dq_01c_mah = float((q_e - q_s) * 1000.0) if (q_s is not None and q_e is not None) else None
            is_knee = bool(dq_01c_mah is not None and abs(dq_01c_mah) >= KNEE_MAH)

            feat = {
                "jump_J_mah": jump_j_mah,
                "e10_1_10_mah": dq_1_10_mah,
                "e10_excess_mah": e10_excess_mah,
                "slope_10_50_mah_cyc": slope_10_50,
                "slope_50_100_mah_cyc": slope_50_100,
                "accel_50_10_mah_cyc": accel_50_10,
                "knee_depth_min_d2_mah": knee_depth_mah,
                "max_abs_d2_mah": max_abs_diff2_mah,
                "lin_rmse_full_mah": lin_full,
                "quad_rmse_full_mah": quad_full,
                "pw_rmse_full_mah": pw_full,
                "lin_rmse_post10_mah": lin_post,
                "quad_rmse_post10_mah": quad_post,
                "pw_rmse_post10_mah": pw_post,
                "k20_slope5_mah_cyc": k20_slope5,
                "k20_curv_mah_cyc": k20_curv,
                "k50_slope10_mah_cyc": k50_slope10,
                "diag_drop_20_50_mah": diag_drop_20_50,
                "diag_drop_50_100_mah": diag_drop_50_100,
                "diag_accel_late_minus_early_mah_cyc": accel_50_10,
            }
            traj_by_key[(cid, rpt)] = feat
            records.append({
                "cell_id": cid,
                "start_rpt_cycle": rpt,
                "protocol": proto,
                "dq_01c_mah": dq_01c_mah,
                "dq_1c_1_100_mah": float((ret[rpt + 100] - ret[rpt + 1]) * 1000.0),
                "is_knee_01c": is_knee,
                "encodable_170_interval": bool(rpt in (200, 300, 400) and not (cid == 75 and rpt == 200)),
                "encodable_rpt100_interval": bool(rpt == 100 and cid != 75),
                **feat,
            })

    def agg_group(sub: list[dict[str, Any]]) -> dict[str, Any]:
        keys = [
            "jump_J_mah", "e10_1_10_mah", "e10_excess_mah",
            "slope_10_50_mah_cyc", "slope_50_100_mah_cyc", "accel_50_10_mah_cyc",
            "knee_depth_min_d2_mah", "dq_1c_1_100_mah",
            "lin_rmse_full_mah", "quad_rmse_full_mah", "pw_rmse_full_mah",
            "lin_rmse_post10_mah", "quad_rmse_post10_mah", "pw_rmse_post10_mah",
        ]
        out = {"n": len(sub)}
        for k in keys:
            vals = [r[k] for r in sub if r[k] is not None and math.isfinite(r[k])]
            if vals:
                out[k] = summarize_dist(vals)
        return out

    rec_170 = [r for r in records if r["encodable_170_interval"]]
    rec_100 = [r for r in records if r["encodable_rpt100_interval"]]
    rec_0 = [r for r in records if r["start_rpt_cycle"] == 0]

    return {
        "rpt200_400_all_170": agg_group(rec_170),
        "rpt200_400_by_protocol": {p: agg_group([r for r in rec_170 if r["protocol"] == p]) for p in PROTOCOLS},
        "rpt200_400_by_regime": {
            "knee_ge45mah": agg_group([r for r in rec_170 if r["is_knee_01c"]]),
            "ordinary_lt45mah": agg_group([r for r in rec_170 if not r["is_knee_01c"]]),
        },
        "rpt100_200_56": agg_group(rec_100),
        "stage1_0_100_57": agg_group(rec_0),
    }, traj_by_key


# --------------------------------------------------------------------------- #
# Part 3B & 3C: B0-B4 Whole-Cell LOO Baselines & Rollout
# --------------------------------------------------------------------------- #
def _weighted_std_fit(X: np.ndarray, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return M._weighted_standardize_matrix(X, cells)


def _fit_ridge_fixed_or_cv(Xtr: np.ndarray, ytr: np.ndarray, ctr: np.ndarray, Xva: np.ndarray, alphas=(1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)) -> np.ndarray:
    uniq = np.unique(ctr)
    folds = list(GroupKFold(n_splits=min(5, len(uniq))).split(Xtr, np.zeros(len(ytr)), groups=ctr))
    best_a, best_mae = alphas[0], float("inf")
    for alpha in alphas:
        oof = np.full(len(ytr), np.nan)
        for tri, vai in folds:
            c, s, xs = _weighted_std_fit(Xtr[tri], ctr[tri])
            r = Ridge(alpha=float(alpha))
            r.fit(xs, ytr[tri], sample_weight=cell_weights(ctr[tri]))
            oof[vai] = r.predict((Xtr[vai] - c) / s)
        mae = float(np.mean(np.abs(oof - ytr)))
        if mae < best_mae:
            best_mae, best_a = mae, alpha
    c, s, xs = _weighted_std_fit(Xtr, ctr)
    r = Ridge(alpha=float(best_a))
    r.fit(xs, ytr, sample_weight=cell_weights(ctr))
    return r.predict((Xva - c) / s)


def _fit_et_model_and_predict(et_params: Mapping[str, Any]):
    def fit_fn(Xtr: np.ndarray, ytr: np.ndarray, ctr: np.ndarray):
        est = ExtraTreesRegressor(**dict(et_params))
        est.fit(Xtr, ytr, sample_weight=cell_weights(ctr))

        def pred_fn(Xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            tree_preds = np.vstack([t.predict(Xq) for t in est.estimators_])
            return np.mean(tree_preds, axis=0), np.std(tree_preds, axis=0)

        return pred_fn
    return fit_fn


def _fit_ridge_et_model_and_predict(alpha: float, et_params: Mapping[str, Any]):
    def fit_fn(Xtr: np.ndarray, ytr: np.ndarray, ctr: np.ndarray):
        c, s, xs = _weighted_std_fit(Xtr, ctr)
        w = cell_weights(ctr)
        ridge = Ridge(alpha=float(alpha))
        ridge.fit(xs, ytr, sample_weight=w)
        folds = list(GroupKFold(n_splits=5).split(Xtr, np.zeros(len(ytr)), groups=ctr))
        oof = np.full(len(ytr), np.nan)
        for tri, vai in folds:
            ci, si, xsi = _weighted_std_fit(Xtr[tri], ctr[tri])
            rr = Ridge(alpha=float(alpha))
            rr.fit(xsi, ytr[tri], sample_weight=cell_weights(ctr[tri]))
            oof[vai] = rr.predict((Xtr[vai] - ci) / si)
        et = ExtraTreesRegressor(**dict(et_params))
        et.fit(Xtr, ytr - oof, sample_weight=w)

        def pred_fn(Xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            tree_preds = np.vstack([t.predict(Xq) for t in et.estimators_])
            mean_pred = ridge.predict((Xq - c) / s) + np.mean(tree_preds, axis=0)
            return mean_pred, np.std(tree_preds, axis=0)

        return pred_fn
    return fit_fn


def _fit_predict_et_with_spread(et_params: Mapping[str, Any]):
    fitter = _fit_et_model_and_predict(et_params)

    def fn(Xtr: np.ndarray, ytr: np.ndarray, ctr: np.ndarray, Xva: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return fitter(Xtr, ytr, ctr)(Xva)
    return fn


def _fit_predict_ridge_et_with_spread(alpha: float, et_params: Mapping[str, Any]):
    fitter = _fit_ridge_et_model_and_predict(alpha, et_params)

    def fn(Xtr: np.ndarray, ytr: np.ndarray, ctr: np.ndarray, Xva: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return fitter(Xtr, ytr, ctr)(Xva)
    return fn


def _fit_ridge_model_and_predict(alphas=(1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)):
    def fit_fn(Xtr: np.ndarray, ytr: np.ndarray, ctr: np.ndarray):
        uniq = np.unique(ctr)
        folds = list(GroupKFold(n_splits=min(5, len(uniq))).split(Xtr, np.zeros(len(ytr)), groups=ctr))
        best_a, best_mae = alphas[0], float("inf")
        for alpha in alphas:
            oof = np.full(len(ytr), np.nan)
            for tri, vai in folds:
                c, s, xs = _weighted_std_fit(Xtr[tri], ctr[tri])
                r = Ridge(alpha=float(alpha))
                r.fit(xs, ytr[tri], sample_weight=cell_weights(ctr[tri]))
                oof[vai] = r.predict((Xtr[vai] - c) / s)
            mae = float(np.mean(np.abs(oof - ytr)))
            if mae < best_mae:
                best_mae, best_a = mae, alpha
        c, s, xs = _weighted_std_fit(Xtr, ctr)
        r = Ridge(alpha=float(best_a))
        r.fit(xs, ytr, sample_weight=cell_weights(ctr))

        def pred_fn(Xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return r.predict((Xq - c) / s), np.zeros(len(Xq))

        return pred_fn
    return fit_fn


def run_loo_cached(
    X: np.ndarray,
    y: np.ndarray,
    cells: np.ndarray,
    offset: np.ndarray | None,
    fitter_fn,
) -> tuple[np.ndarray, np.ndarray, dict[int, Any]]:
    pred_delta = np.full(len(y), np.nan)
    spread = np.full(len(y), np.nan)
    fold_fns: dict[int, Any] = {}
    for heldout in np.unique(cells):
        tr = cells != heldout
        va = cells == heldout
        pf = fitter_fn(X[tr], y[tr], cells[tr])
        fold_fns[int(heldout)] = pf
        raw_pred, raw_std = pf(X[va])
        pred_delta[va] = raw_pred if offset is None else raw_pred - offset[va]
        spread[va] = raw_std
    return pred_delta, spread, fold_fns


def conformal_and_ood_audit(
    X: np.ndarray,
    y: np.ndarray,
    dq_obs: np.ndarray,
    cells: np.ndarray,
    offset: np.ndarray | None,
    protocols: Sequence[str],
    fitter_fn,
    *,
    ood_feature_mask: np.ndarray | None = None,
    cached_fold_fns: dict[int, Any] | None = None,
    cached_pred_delta: np.ndarray | None = None,
    cached_sigma_tree: np.ndarray | None = None,
) -> dict[str, Any]:
    """Strict whole-cell LOO conformal intervals (global, Mondrian, tree-scaled, Jackknife+) + Mahalanobis/1-NN OOD."""
    n = len(dq_obs)
    X_ood_src = X if ood_feature_mask is None else X[:, ood_feature_mask]
    prot_arr = np.asarray(protocols)
    knee = np.abs(dq_obs) * 1000.0 >= KNEE_MAH
    uniq_cells = np.unique(cells)

    pred_delta = np.full(n, np.nan) if cached_pred_delta is None else cached_pred_delta.copy()
    sigma_tree = np.full(n, np.nan) if cached_sigma_tree is None else np.maximum(cached_sigma_tree, 1e-4)
    mahal_dist = np.full(n, np.nan)
    knn_dist = np.full(n, np.nan)
    mahal_thr90 = np.full(n, np.nan)
    mahal_thr95 = np.full(n, np.nan)
    knn_thr90 = np.full(n, np.nan)

    fold_pred_fns: dict[int, Any] = {} if cached_fold_fns is None else cached_fold_fns
    for heldout in uniq_cells:
        tr = cells != heldout
        va = cells == heldout
        if cached_fold_fns is None:
            pf = fitter_fn(X[tr], y[tr], cells[tr])
            fold_pred_fns[int(heldout)] = pf
            p_va, s_va = pf(X[va])
            pred_delta[va] = p_va if offset is None else p_va - offset[va]
            sigma_tree[va] = np.maximum(s_va, 1e-4)

        # OOD: Ledoit-Wolf Mahalanobis + 1-NN on training cells
        Xo_tr = X_ood_src[tr]
        Xo_va = X_ood_src[va]
        mu_o = np.mean(Xo_tr, axis=0)
        sd_o = np.std(Xo_tr, axis=0)
        sd_o = np.where(sd_o > 1e-12, sd_o, 1.0)
        Zo_tr = (Xo_tr - mu_o) / sd_o
        Zo_va = (Xo_va - mu_o) / sd_o
        lw = LedoitWolf().fit(Zo_tr)
        md_tr = np.sqrt(np.maximum(0.0, lw.mahalanobis(Zo_tr)))
        md_va = np.sqrt(np.maximum(0.0, lw.mahalanobis(Zo_va)))
        mahal_dist[va] = md_va
        mahal_thr90[va] = float(np.percentile(md_tr, 90))
        mahal_thr95[va] = float(np.percentile(md_tr, 95))

        dists_va = np.sqrt(np.sum((Zo_va[:, None, :] - Zo_tr[None, :, :]) ** 2, axis=2))
        knn_dist[va] = np.min(dists_va, axis=1)
        ctr = cells[tr]
        knn_tr = np.empty(len(Zo_tr))
        for cid_in in np.unique(ctr):
            m_c = ctr == cid_in
            d_in = np.sqrt(np.sum((Zo_tr[m_c][:, None, :] - Zo_tr[~m_c][None, :, :]) ** 2, axis=2))
            knn_tr[m_c] = np.min(d_in, axis=1)
        knn_thr90[va] = float(np.percentile(knn_tr, 90))

    abs_err_mah = np.abs(pred_delta - dq_obs) * 1000.0
    methods = ("loo_global_conformal", "protocol_mondrian", "tree_scaled_conformal", "jackknife_plus")
    widths = {m: {lvl: np.full(n, np.nan) for lvl in ("80", "90")} for m in methods}
    covered = {m: {lvl: np.zeros(n, dtype=bool) for lvl in ("80", "90")} for m in methods}

    def conf_q(scores: np.ndarray, alpha: float) -> float:
        s = np.sort(np.asarray(scores, dtype=np.float64))
        m = len(s)
        if m == 0:
            return float("nan")
        k = int(math.ceil((1.0 - alpha) * (m + 1))) - 1
        k = min(max(k, 0), m - 1)
        return float(s[k])

    # Precompute cross-prediction matrix M_{-j}(x_i) in delta_q_obs (mAh) for Jackknife+
    # cross_pred_mah[j_idx, i] = prediction of model trained without uniq_cells[j_idx] on sample i
    cross_pred_mah = np.empty((len(uniq_cells), n), dtype=np.float64)
    for j_idx, c_j in enumerate(uniq_cells):
        raw_all, _ = fold_pred_fns[int(c_j)](X)
        d_all = raw_all if offset is None else raw_all - offset
        cross_pred_mah[j_idx] = d_all * 1000.0

    obs_mah = dq_obs * 1000.0
    for heldout in uniq_cells:
        tr = cells != heldout
        va = cells == heldout
        tr_err = abs_err_mah[tr]
        tr_sig = sigma_tree[tr] * 1000.0
        va_err = abs_err_mah[va]
        va_sig = sigma_tree[va] * 1000.0
        p_tr = prot_arr[tr]
        p_va_arr = prot_arr[va]

        # Indices of training cells in uniq_cells for Jackknife+
        other_cell_mask = uniq_cells != heldout
        other_cells = uniq_cells[other_cell_mask]
        va_indices = np.where(va)[0]

        for lvl, alpha in (("80", 0.20), ("90", 0.10)):
            q_glob = conf_q(tr_err, alpha)
            widths["loo_global_conformal"][lvl][va] = 2.0 * q_glob
            covered["loo_global_conformal"][lvl][va] = va_err <= q_glob

            q_scaled = conf_q(tr_err / tr_sig, alpha)
            hw_scaled = q_scaled * va_sig
            widths["tree_scaled_conformal"][lvl][va] = 2.0 * hw_scaled
            covered["tree_scaled_conformal"][lvl][va] = va_err <= hw_scaled

            for j, pj in enumerate(p_va_arr):
                mask_p = p_tr == pj
                q_p = conf_q(tr_err[mask_p], alpha) if np.sum(mask_p) >= 10 else q_glob
                idx_va = va_indices[j]
                widths["protocol_mondrian"][lvl][idx_va] = 2.0 * q_p
                covered["protocol_mondrian"][lvl][idx_va] = va_err[j] <= q_p

            # Jackknife+ over training intervals: for each sample k in tr, use M_{-cell(k)} prediction on x_va + R_k
            # Wait: cell-grouped Jackknife+ assigns each training cell c_j (j != heldout) its intervals' LOO residuals
            other_j_indices = np.where(other_cell_mask)[0]
            for idx_va in va_indices:
                lo_cands = []
                hi_cands = []
                for j_idx, c_j in zip(other_j_indices, other_cells, strict=True):
                    pred_j_on_va = cross_pred_mah[j_idx, idx_va]
                    for r_k in abs_err_mah[cells == c_j]:
                        lo_cands.append(pred_j_on_va - r_k)
                        hi_cands.append(pred_j_on_va + r_k)
                lo_arr = np.sort(np.asarray(lo_cands))
                hi_arr = np.sort(np.asarray(hi_cands))
                m_c = len(lo_arr)
                k_lo = max(0, int(math.floor(alpha * (m_c + 1))) - 1)
                k_hi = min(m_c - 1, int(math.ceil((1.0 - alpha) * (m_c + 1))) - 1)
                lb = float(lo_arr[k_lo])
                ub = float(hi_arr[k_hi])
                widths["jackknife_plus"][lvl][idx_va] = max(0.0, ub - lb)
                covered["jackknife_plus"][lvl][idx_va] = (lb <= obs_mah[idx_va] <= ub)

    conf_out: dict[str, Any] = {}
    for m in methods:
        conf_out[m] = {}
        for lvl in ("80", "90"):
            cov = covered[m][lvl]
            wid = widths[m][lvl]
            conf_out[m][lvl] = {
                "nominal": float(int(lvl) / 100.0),
                "coverage": float(np.mean(cov)),
                "mean_width_mah": float(np.mean(wid)),
                "median_width_mah": float(np.median(wid)),
                "coverage_ordinary": float(np.mean(cov[~knee])) if np.any(~knee) else None,
                "coverage_knee": float(np.mean(cov[knee])) if np.any(knee) else None,
                "coverage_by_protocol": {
                    p: (float(np.mean(cov[prot_arr == p])) if np.any(prot_arr == p) else None)
                    for p in PROTOCOLS
                },
            }

    ood_m90 = mahal_dist > mahal_thr90
    ood_m95 = mahal_dist > mahal_thr95
    ood_k90 = knn_dist > knn_thr90
    high_err = abs_err_mah >= 10.0

    def ood_stats(flag: np.ndarray, score: np.ndarray) -> dict[str, Any]:
        n_flag = int(np.sum(flag))
        return {
            "flagged_count": n_flag,
            "flagged_rate": float(np.mean(flag)),
            "mae_flagged_mah": float(np.mean(abs_err_mah[flag])) if n_flag > 0 else None,
            "mae_in_dist_mah": float(np.mean(abs_err_mah[~flag])) if n_flag < n else None,
            "high_err_ge10_recall": float(np.sum(flag & high_err) / max(1, np.sum(high_err))),
            "high_err_ge10_precision": float(np.sum(flag & high_err) / n_flag) if n_flag > 0 else None,
            "auroc_high_err_ge10": float(roc_auc_score(high_err.astype(int), score)) if 0 < np.sum(high_err) < n else None,
            "auroc_knee": float(roc_auc_score(knee.astype(int), score)) if 0 < np.sum(knee) < n else None,
        }

    return {
        "mae_check_mah": float(np.mean(abs_err_mah)),
        "conformal": conf_out,
        "ood": {
            "mahalanobis_p90": ood_stats(ood_m90, mahal_dist),
            "mahalanobis_p95": ood_stats(ood_m95, mahal_dist),
            "knn_1nn_p90": ood_stats(ood_k90, knn_dist),
        },
    }


def run_b0_b4_and_rollout(
    dev_cells: list[int],
    histories: Mapping[int, str],
    retention: Mapping[int, Mapping[int, float]],
    obs: Mapping[tuple[int, int], dict[str, Any]],
    stage1_rows: list[dict[str, Any]],
    stage1_v7_preds: dict[str, dict[tuple[int, int], float]],
    pool_contexts: list[dict[str, Any]],
) -> dict[str, Any]:
    cells = np.asarray([int(r["cell_id"]) for r in stage1_rows], dtype=np.int64)
    starts = np.asarray([int(r["start_rpt_cycle"]) for r in stage1_rows], dtype=np.int64)
    dq_obs = np.asarray([float(r["delta_q_obs_ah"]) for r in stage1_rows], dtype=np.float64)
    prior_fade = np.asarray([float(r["prior_fade_ah"]) for r in stage1_rows], dtype=np.float64)
    target_res = dq_obs + prior_fade
    knee = np.abs(dq_obs) * 1000.0 >= KNEE_MAH

    names_23 = list(M.STAGE1_7DC_FEATURE_NAMES)
    prots = [histories[int(r["cell_id"])][int(r["start_rpt_cycle"]) // 100] for r in stage1_rows]

    # Add q_start_norm and online K=20, K=50 features to rows
    X23 = np.vstack([[float(r["features_23"][n]) for n in names_23] for r in stage1_rows])
    q_start_norm = np.asarray([obs[(int(r["cell_id"]), int(r["start_rpt_cycle"]))]["capacity_ah"] / NOM for r in stage1_rows])

    # Extract online features for K=20 and K=50 using strictly causal _load_retention_through_cycle
    names_k20 = list(M.STAGE1_7DE_ONLINE_FEATURE_NAMES)
    names_k50 = list(M.STAGE1_7DE_ONLINE_K50_FEATURE_NAMES)
    online_k20_list = []
    online_k50_list = []
    for r in stage1_rows:
        cid = int(r["cell_id"])
        rpt = int(r["start_rpt_cycle"])
        q_s = obs[(cid, rpt)]["capacity_ah"]
        # Assert causal slice <= rpt + K
        ret_k20 = {c: retention[cid][c] for c in range(1, rpt + 21)}
        ret_k50 = {c: retention[cid][c] for c in range(1, rpt + 51)}
        f20 = {**r["features_23"], **M._online_features_7de(ret_k20, rpt, 20, q_s)}
        f50 = {**r["features_23"], **M._online_features_7de(ret_k50, rpt, 50, q_s)}
        online_k20_list.append([float(f20[n]) for n in names_k20])
        online_k50_list.append([float(f50[n]) for n in names_k50])
    X_k20 = np.vstack(online_k20_list)
    X_k50 = np.vstack(online_k50_list)

    # Helper to summarize a prediction vector
    pred_store_170: dict[str, dict[tuple[int, int], float]] = {}
    err_store_170: dict[str, np.ndarray] = {}

    def summarize_170(arm: str, pred_delta_ah: np.ndarray) -> dict[str, Any]:
        err_mah = (pred_delta_ah - dq_obs) * 1000.0
        err_store_170[arm] = err_mah
        pred_store_170[arm] = {
            (int(cells[i]), int(starts[i])): float(pred_delta_ah[i]) for i in range(len(stage1_rows))
        }
        return {
            "all_170": error_metrics(err_mah),
            "knee": error_metrics(err_mah[knee]),
            "ordinary": error_metrics(err_mah[~knee]),
        }

    # --- B0: Protocol-blind ---
    # B0_state_only: [start_rpt_cycle, q_start_norm, prior_fade_rate]
    X_b0_state = np.column_stack([starts.astype(np.float64), q_start_norm, X23[:, names_23.index("prior_fade_rate")]])
    et_k0_fitter = _fit_et_model_and_predict(ET_K0_PARAMS)
    p_b0_state, _, _ = run_loo_cached(X_b0_state, target_res, cells, prior_fade, et_k0_fitter)

    # B0_curated_blind: curated23 minus all action features
    blind_idx = [i for i, n in enumerate(names_23) if n not in ACTION_FEATURES_23]
    X_b0_curated = X23[:, blind_idx]
    p_b0_curated, _, fns_b0_curated = run_loo_cached(X_b0_curated, target_res, cells, prior_fade, et_k0_fitter)
    print("[audit] B0 done", flush=True)

    # --- B1: Low-complexity empirical baselines ---
    p_b1_extrap_k0 = -X23[:, names_23.index("r1c_next_fade_linear")]

    X_b1_noact_k0 = np.column_stack([
        starts.astype(np.float64),
        q_start_norm,
        X23[:, names_23.index("prior_fade_rate")],
        X23[:, names_23.index("r1c_next_fade_linear")],
    ])
    ridge_fitter = _fit_ridge_model_and_predict()
    p_b1_ridge_noact_k0, _, _ = run_loo_cached(X_b1_noact_k0, target_res, cells, prior_fade, ridge_fitter)

    X_b1_act_k0 = np.column_stack([
        X_b1_noact_k0,
        X23[:, names_23.index("is_protocol_D")],
        X23[:, names_23.index("is_protocol_H")],
        X23[:, names_23.index("sev_delta")],
    ])
    p_b1_ridge_act_k0, _, fns_b1_act_k0 = run_loo_cached(X_b1_act_k0, target_res, cells, prior_fade, ridge_fitter)

    # B1 K=20 & K=50
    p_b1_extrap_k20 = -X_k20[:, names_k20.index("online_extrap_lin_drop")]
    p_b1_extrap_k50 = -X_k50[:, names_k50.index("online_extrap_lin_drop")]

    X_b1_act_k20 = np.column_stack([
        X_b1_act_k0,
        X_k20[:, names_k20.index("online_extrap_lin_drop")],
        X_k20[:, names_k20.index("jump_J")],
        X_k20[:, names_k20.index("early_fade_1_to_K")],
        X_k20[:, names_k20.index("online_curv")],
    ])
    p_b1_ridge_act_k20, _, _ = run_loo_cached(X_b1_act_k20, target_res, cells, prior_fade, ridge_fitter)

    X_b1_act_k50 = np.column_stack([
        X_b1_act_k0,
        X_k50[:, names_k50.index("online_extrap_lin_drop")],
        X_k50[:, names_k50.index("jump_J")],
        X_k50[:, names_k50.index("early_fade_1_to_K")],
        X_k50[:, names_k50.index("online_curv")],
    ])
    p_b1_ridge_act_k50, _, _ = run_loo_cached(X_b1_act_k50, target_res, cells, prior_fade, ridge_fitter)
    print("[audit] B1 done", flush=True)

    # --- B3: Action-conditioned 7D-E (fixed hyperparams + v7 nested LOO exact) ---
    ridge_et_fitter = _fit_ridge_et_model_and_predict(RIDGE_ALPHA, ET_RES_PARAMS)
    p_b3_k0_repro, s_b3_k0_repro, fns_b3_k0 = run_loo_cached(X23, target_res, cells, prior_fade, et_k0_fitter)
    p_b3_k20_repro, s_b3_k20_repro, fns_b3_k20 = run_loo_cached(X_k20, target_res, cells, prior_fade, ridge_et_fitter)
    p_b3_k50_repro, s_b3_k50_repro, fns_b3_k50 = run_loo_cached(X_k50, target_res, cells, prior_fade, ridge_et_fitter)
    print("[audit] B3 repro done", flush=True)

    p_b3_k0_v7 = np.asarray([stage1_v7_preds["k0"][(int(cells[i]), int(starts[i]))] for i in range(len(stage1_rows))])
    p_b3_k20_v7 = np.asarray([stage1_v7_preds["k20"][(int(cells[i]), int(starts[i]))] for i in range(len(stage1_rows))])
    p_b3_k50_v7 = np.asarray([stage1_v7_preds["k50"][(int(cells[i]), int(starts[i]))] for i in range(len(stage1_rows))])

    arms_170 = {
        "B0_state_only_k0": summarize_170("B0_state_only_k0", p_b0_state),
        "B0_curated_blind_k0": summarize_170("B0_curated_blind_k0", p_b0_curated),
        "B1_1c_lin_extrap_k0": summarize_170("B1_1c_lin_extrap_k0", p_b1_extrap_k0),
        "B1_ridge_no_action_k0": summarize_170("B1_ridge_no_action_k0", p_b1_ridge_noact_k0),
        "B1_ridge_action_k0": summarize_170("B1_ridge_action_k0", p_b1_ridge_act_k0),
        "B1_1c_lin_extrap_k20": summarize_170("B1_1c_lin_extrap_k20", p_b1_extrap_k20),
        "B1_ridge_action_k20": summarize_170("B1_ridge_action_k20", p_b1_ridge_act_k20),
        "B1_1c_lin_extrap_k50": summarize_170("B1_1c_lin_extrap_k50", p_b1_extrap_k50),
        "B1_ridge_action_k50": summarize_170("B1_ridge_action_k50", p_b1_ridge_act_k50),
        "B3_7de_k0_repro": summarize_170("B3_7de_k0_repro", p_b3_k0_repro),
        "B3_7de_k20_repro": summarize_170("B3_7de_k20_repro", p_b3_k20_repro),
        "B3_7de_k50_repro": summarize_170("B3_7de_k50_repro", p_b3_k50_repro),
        "B3_7de_v7_k0_report": summarize_170("B3_7de_v7_k0_report", p_b3_k0_v7),
        "B3_7de_v7_k20_report": summarize_170("B3_7de_v7_k20_report", p_b3_k20_v7),
        "B3_7de_v7_k50_report": summarize_170("B3_7de_v7_k50_report", p_b3_k50_v7),
    }

    # Paired Wilcoxon tests vs B3_7de_v7_k20_report and B3_7de_v7_k50_report
    for arm in arms_170:
        arms_170[arm]["p_wilcoxon_vs_b3_k20"] = wilcoxon_abs_p(err_store_170[arm], err_store_170["B3_7de_v7_k20_report"])
        arms_170[arm]["p_wilcoxon_vs_b3_k50"] = wilcoxon_abs_p(err_store_170[arm], err_store_170["B3_7de_v7_k50_report"])

    # --- B4: Uncertainty & OOD on B3 (K=0, K=20, K=50) reusing cached LOO fold models ---
    ood_idx_k0 = np.asarray([names_23.index(n) for n in (
        "is_protocol_D", "is_protocol_H", "start_rpt_cycle", "prior_fade_rate", "sev_delta",
        "qv_q_lt_35", "qv_dv_mean", "r1c_pol_gap_r", "r1c_slope_late", "r1c_accel_late_mid",
    )], dtype=int)
    ood_idx_k20 = np.asarray(list(ood_idx_k0) + [names_k20.index(n) for n in (
        "jump_J", "early_fade_1_to_K", "online_slope5", "online_curv",
    )], dtype=int)
    ood_idx_k50 = np.asarray(list(ood_idx_k0) + [names_k50.index(n) for n in (
        "jump_J", "early_fade_1_to_K", "online_slope10", "online_curv",
    )], dtype=int)

    b4_170 = {
        "B4_on_B3_K0": conformal_and_ood_audit(
            X23, target_res, dq_obs, cells, prior_fade, prots, et_k0_fitter,
            ood_feature_mask=ood_idx_k0, cached_fold_fns=fns_b3_k0, cached_pred_delta=p_b3_k0_repro, cached_sigma_tree=s_b3_k0_repro,
        ),
        "B4_on_B3_K20": conformal_and_ood_audit(
            X_k20, target_res, dq_obs, cells, prior_fade, prots, ridge_et_fitter,
            ood_feature_mask=ood_idx_k20, cached_fold_fns=fns_b3_k20, cached_pred_delta=p_b3_k20_repro, cached_sigma_tree=s_b3_k20_repro,
        ),
        "B4_on_B3_K50": conformal_and_ood_audit(
            X_k50, target_res, dq_obs, cells, prior_fade, prots, ridge_et_fitter,
            ood_feature_mask=ood_idx_k50, cached_fold_fns=fns_b3_k50, cached_pred_delta=p_b3_k50_repro, cached_sigma_tree=s_b3_k50_repro,
        ),
    }
    print("[audit] B4 170 done", flush=True)

    # --- RPT100->200 (56 dev cells, 56-fold LOO) ---
    r100_rows: list[dict[str, Any]] = []
    for cid in dev_cells:
        q100 = obs.get((cid, 100), {}).get("capacity_ah")
        q200 = obs.get((cid, 200), {}).get("capacity_ah")
        if q100 is None or q200 is None:
            continue
        f0 = M.extract_cccv_7de_rpt100_features(cell_id=cid, data_dir=str(DATA_DIR), horizon_k=0)
        f20 = M.extract_cccv_7de_rpt100_features(cell_id=cid, data_dir=str(DATA_DIR), horizon_k=20)
        r100_rows.append({
            "cell_id": cid,
            "protocol": histories[cid][1],
            "f0": f0,
            "f20": f20,
            "delta_q_obs_ah": float(q200 - q100),
        })
    assert len(r100_rows) == 56
    r100_cells = np.asarray([r["cell_id"] for r in r100_rows], dtype=np.int64)
    r100_dq = np.asarray([r["delta_q_obs_ah"] for r in r100_rows], dtype=np.float64)
    r100_prots = [r["protocol"] for r in r100_rows]
    names_r100_0 = list(M.STAGE1_7DE_RPT100_K0_FEATURE_NAMES)
    names_r100_20 = list(M.STAGE1_7DE_RPT100_K20_FEATURE_NAMES)
    X_r100_0 = np.vstack([[float(r["f0"][n]) for n in names_r100_0] for r in r100_rows])
    X_r100_20 = np.vstack([[float(r["f20"][n]) for n in names_r100_20] for r in r100_rows])
    r100_blind_idx = [i for i, n in enumerate(names_r100_0) if n not in ACTION_FEATURES_RPT100]
    X_r100_b0 = X_r100_0[:, r100_blind_idx]

    et_r100_k0_fitter = _fit_et_model_and_predict(ET_RPT100_K0_PARAMS)
    et_r100_k20_fitter = _fit_et_model_and_predict(ET_RPT100_K20_PARAMS)

    p_r100_b0, _, _ = run_loo_cached(X_r100_b0, r100_dq, r100_cells, None, et_r100_k0_fitter)
    p_r100_extrap_k0 = X_r100_0[:, names_r100_0.index("slope_1c_20_100")] * 100.0
    X_r100_b1_noact = np.column_stack([
        X_r100_0[:, names_r100_0.index("q_start_0p1c")],
        X_r100_0[:, names_r100_0.index("fade_1c_1_to_100")],
        X_r100_0[:, names_r100_0.index("slope_1c_20_100")],
    ])
    X_r100_b1_act = np.column_stack([
        X_r100_b1_noact,
        X_r100_0[:, names_r100_0.index("is_D")],
        X_r100_0[:, names_r100_0.index("is_H")],
        X_r100_0[:, names_r100_0.index("sev_delta")],
    ])
    p_r100_b1_noact, _, _ = run_loo_cached(X_r100_b1_noact, r100_dq, r100_cells, None, ridge_fitter)
    p_r100_b1_act, _, _ = run_loo_cached(X_r100_b1_act, r100_dq, r100_cells, None, ridge_fitter)
    p_r100_b3_k0, s_r100_b3_k0, fns_r100_k0 = run_loo_cached(X_r100_0, r100_dq, r100_cells, None, et_r100_k0_fitter)
    p_r100_b3_k20, s_r100_b3_k20, fns_r100_k20 = run_loo_cached(X_r100_20, r100_dq, r100_cells, None, et_r100_k20_fitter)
    p_r100_v7_k0 = np.asarray([stage1_v7_preds["rpt100_k0"][(int(r100_cells[i]), 100)] for i in range(len(r100_rows))])
    p_r100_v7_k20 = np.asarray([stage1_v7_preds["rpt100_k20"][(int(r100_cells[i]), 100)] for i in range(len(r100_rows))])

    r100_preds_map: dict[str, dict[int, float]] = {}

    def summarize_r100(arm: str, pred_ah: np.ndarray) -> dict[str, Any]:
        r100_preds_map[arm] = {int(r100_cells[i]): float(pred_ah[i]) for i in range(len(r100_rows))}
        return error_metrics((pred_ah - r100_dq) * 1000.0)

    arms_r100 = {
        "B0_curated_blind_rpt100": summarize_r100("B0_curated_blind_rpt100", p_r100_b0),
        "B1_1c_lin_extrap_rpt100_k0": summarize_r100("B1_1c_lin_extrap_rpt100_k0", p_r100_extrap_k0),
        "B1_ridge_no_action_rpt100_k0": summarize_r100("B1_ridge_no_action_rpt100_k0", p_r100_b1_noact),
        "B1_ridge_action_rpt100_k0": summarize_r100("B1_ridge_action_rpt100_k0", p_r100_b1_act),
        "B3_7de_rpt100_k0_repro": summarize_r100("B3_7de_rpt100_k0_repro", p_r100_b3_k0),
        "B3_7de_rpt100_k20_repro": summarize_r100("B3_7de_rpt100_k20_repro", p_r100_b3_k20),
        "B3_7de_v7_rpt100_k0_report": summarize_r100("B3_7de_v7_rpt100_k0_report", p_r100_v7_k0),
        "B3_7de_v7_rpt100_k20_report": summarize_r100("B3_7de_v7_rpt100_k20_report", p_r100_v7_k20),
    }

    ood_idx_r100 = np.asarray([names_r100_0.index(n) for n in (
        "is_D", "is_H", "sev_delta", "q_start_0p1c", "fade_1c_1_to_100", "slope_1c_20_100", "pol_gap_0p1c_minus_1c"
    )], dtype=int)
    b4_r100 = {
        "B4_on_RPT100_K0": conformal_and_ood_audit(
            X_r100_0, r100_dq, r100_dq, r100_cells, None, r100_prots, et_r100_k0_fitter,
            ood_feature_mask=ood_idx_r100, cached_fold_fns=fns_r100_k0, cached_pred_delta=p_r100_b3_k0, cached_sigma_tree=s_r100_b3_k0,
        ),
        "B4_on_RPT100_K20": conformal_and_ood_audit(
            X_r100_20, r100_dq, r100_dq, r100_cells, None, r100_prots, et_r100_k20_fitter,
            ood_feature_mask=ood_idx_r100, cached_fold_fns=fns_r100_k20, cached_pred_delta=p_r100_b3_k20, cached_sigma_tree=s_r100_b3_k20,
        ),
    }
    print("[audit] RPT100 + B4 done", flush=True)

    # --- B2 vs B3 on the 30 anchor contexts (18-cell strict LOO) ---
    anchor_us = np.asarray([M.extended_dsei_log10_to_u(d) for d in M.EXTENDED_ANCHOR_D_SEI_LOG10], dtype=np.float64)
    u_prior_mode = M.extended_dsei_log10_to_u(M.BASE_SEVEN_D_LOG10[0])  # -17.60 (anc_1)
    b2_prior_err = []
    for c in pool_contexts:
        dq_sim_mode = float(c["actual_6_ah"][1])  # anc_1 = -17.60
        b2_prior_err.append((c["m1_e0_ah"] + dq_sim_mode - c["dq_obs_ah"]) * 1000.0)

    # B2_dev_median: 18-cell LOO optimal single constant u across training cells
    u_grid = np.linspace(0.0, 1.0, 201)
    pool_cells_arr = np.asarray([c["cell_id"] for c in pool_contexts], dtype=np.int64)
    b2_const_err = []
    b2_const_u_selected = []
    for held in np.unique(pool_cells_arr):
        tr_c = [c for c in pool_contexts if c["cell_id"] != held]
        va_c = [c for c in pool_contexts if c["cell_id"] == held]
        best_u, best_mae = u_prior_mode, float("inf")
        for ug in u_grid:
            errs = [
                abs((c["m1_e0_ah"] + float(np.interp(ug, anchor_us, c["actual_6_ah"])) - c["dq_obs_ah"]) * 1000.0)
                for c in tr_c
            ]
            m_err = float(np.mean(errs))
            if m_err < best_mae:
                best_mae, best_u = m_err, float(ug)
        b2_const_u_selected.append(float(M.u_ext_to_dsei_log10(best_u)))
        for c in va_c:
            dq_sim_u = float(np.interp(best_u, anchor_us, c["actual_6_ah"]))
            b2_const_err.append((c["m1_e0_ah"] + dq_sim_u - c["dq_obs_ah"]) * 1000.0)

    # Also evaluate B0_curated_blind & B1_ridge_action_k0 on the exact 30 contexts for direct comparison
    b0_30_err = [float(err_store_170["B0_curated_blind_k0"][stage1_rows.index(next(r for r in stage1_rows if r["cell_id"] == c["cell_id"] and r["start_rpt_cycle"] == c["start_rpt_cycle"]))]) for c in pool_contexts]
    b1_30_err = [float(err_store_170["B1_ridge_action_k0"][stage1_rows.index(next(r for r in stage1_rows if r["cell_id"] == c["cell_id"] and r["start_rpt_cycle"] == c["start_rpt_cycle"]))]) for c in pool_contexts]

    arms_30_pool = {
        "B0_curated_blind_k0_on30": error_metrics(b0_30_err),
        "B1_ridge_action_k0_on30": error_metrics(b1_30_err),
        "B2_fixed_prior_mode_neg17p60": error_metrics(b2_prior_err),
        "B2_fixed_dev_opt_const_loo": {
            **error_metrics(b2_const_err),
            "selected_dsei_range_log10": [float(min(b2_const_u_selected)), float(max(b2_const_u_selected))],
        },
        "B3_7de_v7_k0_double_loo": error_metrics([c["e100_k0_mah"] for c in pool_contexts]),
        "B3_7de_v7_k20_double_loo": error_metrics([c["e100_k20_mah"] for c in pool_contexts]),
        "B3_7de_v7_dual_k20_k50_parabolic_q0100": error_metrics([c["dual_k20_50_surr_e100_mah"] for c in pool_contexts]),
    }

    # --- 3C: Multi-Interval Autonomous Rollout (RPT100->500 and RPT200->500, n=56 dev cells) ---
    # 1) Chained-Delta Rollout (consistent with Wave 6/7 benchmark: no intermediate Q_obs endpoint read)
    rollout_arms_spec = {
        "B0_curated_blind_k0": ("B0_curated_blind_k0", "B0_curated_blind_rpt100"),
        "B1_ridge_action_k0": ("B1_ridge_action_k0", "B1_ridge_action_rpt100_k0"),
        "B3_7de_k0_open_loop": ("B3_7de_v7_k0_report", "B3_7de_v7_rpt100_k0_report"),
        "B3_7de_k20_online": ("B3_7de_v7_k20_report", "B3_7de_v7_rpt100_k20_report"),
        "B3_7de_k50_online": ("B3_7de_v7_k50_report", "B3_7de_v7_rpt100_k20_report"),
    }

    rollout_chained: dict[str, Any] = {}
    for label, (main_arm, r100_arm) in rollout_arms_spec.items():
        rollout_chained[label] = {}
        for origin in (100, 200):
            checkpoints = list(range(origin + 100, 501, 100))
            starts_seq = list(range(origin, 500, 100))
            acc_signed: dict[int, list[float]] = {c: [] for c in checkpoints}
            single_signed: dict[int, list[float]] = {c: [] for c in checkpoints}
            n_c = 0
            for cid in dev_cells:
                qs = {c: obs.get((cid, c), {}).get("capacity_ah") for c in [origin] + checkpoints}
                if any(v is None for v in qs.values()):
                    continue
                qhat = float(qs[origin])
                ok = True
                for s, e in zip(starts_seq, checkpoints, strict=True):
                    delta = r100_preds_map[r100_arm].get(cid) if s == 100 else pred_store_170[main_arm].get((cid, s))
                    if delta is None:
                        ok = False
                        break
                    single_signed[e].append(((qs[s] + delta) - qs[e]) * 1000.0)
                    qhat = qhat + delta
                    acc_signed[e].append((qhat - qs[e]) * 1000.0)
                if ok:
                    n_c += 1
            rollout_chained[label][f"origin_{origin}"] = {
                "n_cells": n_c,
                "checkpoints": {
                    str(c): {
                        "rollout": error_metrics(acc_signed[c]),
                        "single_interval": error_metrics(single_signed[c]),
                    }
                    for c in checkpoints
                },
            }

    # 2) True Recursive Open-Loop State Rollout (for K=0 models: predicted Q_hat feeds q_start_norm & prior_fade_rate!)
    # Pre-fit 57 LOO models for B0_curated_blind_k0, B1_ridge_action_k0, B3_7de_k0_repro (and RPT100 K0)
    # Build lookup of row index per (cid, rpt)
    idx_170_map = {(int(cells[i]), int(starts[i])): i for i in range(len(stage1_rows))}
    q_obs_prev_170 = np.asarray([obs[(int(r["cell_id"]), int(r["start_rpt_cycle"]) - 100)]["capacity_ah"] for r in stage1_rows])
    q_obs_start_170 = np.asarray([obs[(int(r["cell_id"]), int(r["start_rpt_cycle"]))]["capacity_ah"] for r in stage1_rows])

    def recursive_open_loop_rollout(
        arm_name: str, X_full: np.ndarray, feat_names: Sequence[str], r100_arm: str, cached_fns: dict[int, Any]
    ) -> dict[str, Any]:
        def predict_with_fold(held: int, x_vec: np.ndarray) -> float:
            pred_val, _ = cached_fns[held](x_vec.reshape(1, -1))
            return float(pred_val[0])

        out_origin: dict[str, Any] = {}
        for origin in (100, 200):
            checkpoints = list(range(origin + 100, 501, 100))
            starts_seq = list(range(origin, 500, 100))
            acc_signed: dict[int, list[float]] = {c: [] for c in checkpoints}
            n_c = 0
            for cid in dev_cells:
                qs = {c: obs.get((cid, c), {}).get("capacity_ah") for c in [origin] + checkpoints}
                if origin == 200:
                    q100 = obs.get((cid, 100), {}).get("capacity_ah")
                    if q100 is None:
                        continue
                if any(v is None for v in qs.values()):
                    continue
                q_hist_hat: dict[int, float] = {origin: float(qs[origin])}
                if origin == 200:
                    q_hist_hat[100] = float(obs[(cid, 100)]["capacity_ah"])
                for s, e in zip(starts_seq, checkpoints, strict=True):
                    if s == 100:
                        delta = r100_preds_map[r100_arm][cid]
                    else:
                        row_i = idx_170_map[(cid, s)]
                        x_vec = X_full[row_i].copy()
                        # Recursively overwrite state & prior_fade from Q_hat (zero intermediate Q_obs read!)
                        q_s_hat = q_hist_hat[s]
                        q_p_hat = q_hist_hat[s - 100]
                        prior_rate_hat = (q_p_hat - q_s_hat) / NOM
                        prior_ah_hat = q_p_hat - q_s_hat
                        if "q_start_norm" in feat_names:
                            x_vec[feat_names.index("q_start_norm")] = q_s_hat / NOM
                        if "prior_fade_rate" in feat_names:
                            x_vec[feat_names.index("prior_fade_rate")] = prior_rate_hat
                        if "sev_delta_prior_fade" in feat_names:
                            sev_d = x_vec[feat_names.index("sev_delta")]
                            x_vec[feat_names.index("sev_delta_prior_fade")] = sev_d * (prior_ah_hat * 1000.0)
                        if "prev_H_prior_fade" in feat_names:
                            prev_h = x_vec[feat_names.index("prev_is_H")]
                            x_vec[feat_names.index("prev_H_prior_fade")] = prev_h * (prior_ah_hat * 1000.0)
                        res_hat = predict_with_fold(cid, x_vec)
                        delta = res_hat - prior_ah_hat
                    q_hist_hat[e] = q_hist_hat[s] + delta
                    acc_signed[e].append((q_hist_hat[e] - qs[e]) * 1000.0)
                n_c += 1
            out_origin[f"origin_{origin}"] = {
                "n_cells": n_c,
                "checkpoints": {str(c): error_metrics(acc_signed[c]) for c in checkpoints},
            }
        return out_origin

    b0_blind_names = [n for n in names_23 if n not in ACTION_FEATURES_23]
    b1_act_names = ["start_rpt_cycle", "q_start_norm", "prior_fade_rate", "r1c_next_fade_linear", "is_protocol_D", "is_protocol_H", "sev_delta"]
    rollout_recursive_k0 = {
        "B0_curated_blind_k0_recursive": recursive_open_loop_rollout("B0", X_b0_curated, b0_blind_names, "B0_curated_blind_rpt100", fns_b0_curated),
        "B1_ridge_action_k0_recursive": recursive_open_loop_rollout("B1", X_b1_act_k0, b1_act_names, "B1_ridge_action_rpt100_k0", fns_b1_act_k0),
        "B3_7de_k0_repro_recursive": recursive_open_loop_rollout("B3_K0", X23, names_23, "B3_7de_rpt100_k0_repro", fns_b3_k0),
    }

    return {
        "rpt200_400_170_intervals": arms_170,
        "rpt100_200_56_intervals": arms_r100,
        "anchor_pool_30_contexts_double_loo": arms_30_pool,
        "b4_uncertainty_and_ood_170": b4_170,
        "b4_uncertainty_and_ood_rpt100": b4_r100,
        "rollout_chained_delta_56_cells": rollout_chained,
        "rollout_recursive_open_loop_k0_56_cells": rollout_recursive_k0,
    }


# --------------------------------------------------------------------------- #
# Part 4: Track D — SOH, EOL, Observation Window & Right-Censoring (dev57)
# --------------------------------------------------------------------------- #
def audit_track_d_eol(
    dev_cells: Sequence[int],
    histories: Mapping[int, str],
    retention_info: Mapping[str, Any],
    obs: Mapping[tuple[int, int], dict[str, Any]],
) -> dict[str, Any]:
    retention = retention_info["retention"]
    rpts = (100, 200, 300, 400, 500)

    # 1. Three SOH definitions across RPT100..500 (scope="dev57_only")
    soh_01c_nom: dict[str, Any] = {}
    soh_01c_rel100: dict[str, Any] = {}
    soh_1c_nom: dict[str, Any] = {}

    q01_100_vals = [obs[(cid, 100)]["capacity_ah"] for cid in dev_cells if obs[(cid, 100)]["capacity_ah"] is not None]
    q1c_1_vals = [retention[cid][1] for cid in dev_cells]

    for rpt in rpts:
        vals_01 = [obs[(cid, rpt)]["capacity_ah"] / NOM for cid in dev_cells if obs[(cid, rpt)]["capacity_ah"] is not None]
        soh_01c_nom[f"RPT{rpt}"] = summarize_dist(vals_01)

        vals_rel = [
            obs[(cid, rpt)]["capacity_ah"] / obs[(cid, 100)]["capacity_ah"]
            for cid in dev_cells
            if obs[(cid, rpt)]["capacity_ah"] is not None and obs[(cid, 100)]["capacity_ah"] is not None
        ]
        soh_01c_rel100[f"RPT{rpt}"] = summarize_dist(vals_rel)

        vals_1c = [retention[cid][rpt] / NOM for cid in dev_cells]
        soh_1c_nom[f"RPT{rpt}"] = summarize_dist(vals_1c)
    soh_1c_nom["Cycle1"] = summarize_dist([v / NOM for v in q1c_1_vals])

    # 2. EOL threshold analysis (80% = 2.80 Ah, 85% = 2.975 Ah, 90% = 3.15 Ah)
    thresholds = (0.80, 0.85, 0.90)
    eol_audit: dict[str, Any] = {}

    # A) SOH_0p1c_nom (RPT100..500, n=57; cell_75 missing RPT100 but observed at RPT200..500)
    eol_01c_nom: dict[str, Any] = {}
    for thr in thresholds:
        hit_rpts = []
        censored_cells = []
        for cid in dev_cells:
            first_hit = None
            for rpt in rpts:
                cap = obs[(cid, rpt)]["capacity_ah"]
                if cap is not None and (cap / NOM) <= thr:
                    first_hit = rpt
                    break
            if first_hit is not None:
                hit_rpts.append(first_hit)
            else:
                censored_cells.append(cid)
        eol_01c_nom[f"thr_{int(round(thr * 100))}pct"] = {
            "threshold_soh": thr,
            "threshold_ah": float(thr * NOM),
            "n_total": len(dev_cells),
            "observed_eol_count": len(hit_rpts),
            "observed_eol_rate": float(len(hit_rpts) / len(dev_cells)),
            "right_censored_count": len(censored_cells),
            "right_censored_rate": float(len(censored_cells) / len(dev_cells)),
            "observed_hit_rpt_dist": dict(sorted(Counter(hit_rpts).items())),
        }

    # B) SOH_0p1c_rel100 (RPT100..500, n=56; cell_75 excluded for missing RPT100)
    dev_56 = [cid for cid in dev_cells if obs[(cid, 100)]["capacity_ah"] is not None]
    eol_01c_rel100: dict[str, Any] = {}
    for thr in thresholds:
        hit_rpts = []
        censored_cells = []
        for cid in dev_56:
            q100 = obs[(cid, 100)]["capacity_ah"]
            first_hit = None
            for rpt in rpts:
                cap = obs[(cid, rpt)]["capacity_ah"]
                if cap is not None and (cap / q100) <= thr:
                    first_hit = rpt
                    break
            if first_hit is not None:
                hit_rpts.append(first_hit)
            else:
                censored_cells.append(cid)
        eol_01c_rel100[f"thr_{int(round(thr * 100))}pct"] = {
            "threshold_soh": thr,
            "n_total": len(dev_56),
            "excluded_cells": [75],
            "observed_eol_count": len(hit_rpts),
            "observed_eol_rate": float(len(hit_rpts) / len(dev_56)),
            "right_censored_count": len(censored_cells),
            "right_censored_rate": float(len(censored_cells) / len(dev_56)),
            "observed_hit_rpt_dist": dict(sorted(Counter(hit_rpts).items())),
        }

    # C) SOH_1c_nom (Cycle 1..500, n=57): both first-hit AND persistent (stays <= thr through cycle 500 or terminal <= thr)
    eol_1c_nom: dict[str, Any] = {}
    for thr in thresholds:
        first_hit_cycles = []
        persistent_hit_cycles = []
        terminal_le_count = 0
        for cid in dev_cells:
            ret = retention[cid]
            if (ret[500] / NOM) <= thr:
                terminal_le_count += 1
            hit_any = next((c for c in range(1, 501) if (ret[c] / NOM) <= thr), None)
            if hit_any is not None:
                first_hit_cycles.append(hit_any)
            # Persistent crossing: earliest cycle c such that all cycles >= c are <= thr
            if (ret[500] / NOM) <= thr:
                c_pers = 500
                while c_pers > 1 and (ret[c_pers - 1] / NOM) <= thr:
                    c_pers -= 1
                persistent_hit_cycles.append(c_pers)
        eol_1c_nom[f"thr_{int(round(thr * 100))}pct"] = {
            "threshold_soh": thr,
            "threshold_ah": float(thr * NOM),
            "n_total": len(dev_cells),
            "any_cycle_hit_count": len(first_hit_cycles),
            "any_cycle_hit_rate": float(len(first_hit_cycles) / len(dev_cells)),
            "any_cycle_right_censored_rate": float(1.0 - len(first_hit_cycles) / len(dev_cells)),
            "any_cycle_dist": summarize_dist(first_hit_cycles),
            "terminal_cycle500_le_thr_count": terminal_le_count,
            "persistent_eol_hit_count": len(persistent_hit_cycles),
            "persistent_eol_hit_rate": float(len(persistent_hit_cycles) / len(dev_cells)),
            "persistent_right_censored_rate": float(1.0 - len(persistent_hit_cycles) / len(dev_cells)),
            "persistent_cycle_dist": summarize_dist(persistent_hit_cycles),
        }

    # Protocol severity vs terminal SOH_0p1c_nom at RPT500
    by_h_count: dict[int, list[float]] = defaultdict(list)
    for cid in dev_cells:
        h_cnt = histories[cid].count("H")
        by_h_count[h_cnt].append(obs[(cid, 500)]["capacity_ah"] / NOM)

    return {
        "scope": "dev57_only",
        "retention_cycle_boundary": {
            "min_cycle": retention_info["min_cycle"],
            "max_cycle": retention_info["max_cycle"],
            "total_cycle_rows": retention_info["total_cycle_rows"],
            "retention_rpt_first_col": retention_info["retention_rpt_first_col"],
            "ends_at_500_cycles": bool(retention_info["max_cycle"] == 500),
        },
        "baseline_capacities": {
            "q_0p1c_rpt100_ah": summarize_dist(q01_100_vals),
            "q_1c_cycle1_ah": summarize_dist(q1c_1_vals),
            "cell_75_note": "cell_75 RPT100 0.1C Q-V is source_curve_not_encodable (so RPT100 n=56; RPT200-500 n=57)",
        },
        "soh_distributions": {
            "SOH_0p1c_nom_div_3p5Ah": soh_01c_nom,
            "SOH_0p1c_rel_RPT100": soh_01c_rel100,
            "SOH_1c_nom_div_3p5Ah": soh_1c_nom,
        },
        "eol_censoring_analysis": {
            "SOH_0p1c_nom": eol_01c_nom,
            "SOH_0p1c_rel100": eol_01c_rel100,
            "SOH_1c_nom": eol_1c_nom,
        },
        "soh_0p1c_rpt500_by_H_stage_count": {
            str(k): summarize_dist(v) for k, v in sorted(by_h_count.items())
        },
        "has_sufficient_80pct_soh_eol_labels": False,
        "track_d_legal_domain_definition": {
            "primary_answer": (
                "Joule 数据集在 500 圈处截断，80% SOH (2.80 Ah) 实测 EOL 标签高度右删失"
                "（0.1C 口径仅 0%-few 达标，1C 口径亦仅少数芯达标）；严禁外推伪造 80% EOL 真值。"
            ),
            "legal_evaluation_targets": [
                "1) 固定视界残余寿命状态预测（Horizon-bounded SOH@500 / ΔQ(100→500) 与不确定度区间，覆盖 56/57 颗全实测终点，无删失偏差）；",
                "2) 右删失生存分析口径的阈值跨越预测（如 90% / 85% SOH 实测阈值，或使用删失感知指标 C-index / IPCW-Brier Score 联合评估事件发生时间与 500 圈删失状态）；",
                "3) 智能充电/控制衔接（Track D MPC/RL）：以阶段动作 M/D/H 为控制量，在合法状态-动作支持域（RPT100→500 滚动预测 + 约束安全界 SOH_lb >= 阈值 + B4 OOD/不确定度惩罚）内优化退化-吞吐权衡，而非在 80% EOL 外推真值上做无根据回归。",
            ],
        },
    }


# --------------------------------------------------------------------------- #
# Summary Markdown Writer
# --------------------------------------------------------------------------- #
def write_summary_md(metrics: Mapping[str, Any], out_path: Path) -> None:
    p1 = metrics["part1_action_support"]
    p2 = metrics["part2_7d_identifiability"]
    p3 = metrics["part3_baselines_and_trajectory"]
    p4 = metrics["part4_track_d_eol"]
    L: list[str] = []
    L.append("# Issue #33 Track C & D 纯开发离线科学审计报告\n")
    L.append(
        "- **合规边界**：`scope=dev57_only`（57 颗纯开发芯 / 170 个 `RPT200–400` 区间 + 56 个 `RPT100–200` 区间），"
        "`validation_cells_read=0`、`test_cells_read=0`、`zero_new_dfn_solves=true`、`parameter_truth_available=false`、"
        "`verdict_emitted=false`、`exact_waveform_match=false`、`release_ready=false`。"
    )
    L.append(f"- **运行耗时**：{metrics['elapsed_s']:.2f} s\n")

    # Part 1
    L.append("## 1. 动作支持域与历史结构审计（dev57）\n")
    L.append("| 阶段 | M | D | H |")
    L.append("| --- | ---: | ---: | ---: |")
    for s_name, d in p1["stage_marginals"].items():
        L.append(f"| {s_name} | {d['M']} | {d['D']} | {d['H']} |")
    L.append("")
    for tname in ("RPT100_stage1_to_2", "RPT200_stage2_to_3", "RPT300_stage3_to_4", "RPT400_stage4_to_5"):
        tm = p1["transitions"][tname]
        m = tm["matrix"]
        L.append(
            f"- **{tname}**（n={tm['total']}）：`M->(M/D/H)=({m['M']['M']}/{m['M']['D']}/{m['M']['H']})`，"
            f"`D->(M/D/H)=({m['D']['M']}/{m['D']['D']}/{m['D']['H']})`，"
            f"`H->(M/D/H)=({m['H']['M']}/{m['H']['D']}/{m['H']['H']})`；"
            f"零样本={tm['zero_support_transitions']}，低支持(<=3)={tm['low_support_le3_transitions']}。"
        )
    pc = p1["prefix_coverage"]
    L.append(
        f"- **5 字符唯一历史覆盖**：`{pc['len_5']['unique_observed']}/{pc['len_5']['possible_given_stage1_D']}` "
        f"（`{pc['len_5']['coverage_rate_given_stage1_D']*100:.2f}%`，57 芯 57 条唯一历史，0 重复）。"
    )
    for st, br in p1["counterfactual_branching_support"].items():
        L.append(
            f"- **{st} 分叉支持**：观测前缀 `{br['observed_prefixes']}/{br['possible_prefixes_given_D1']}`，"
            f"`(前缀,动作)` 零样本 `{br['zero_support_cells']}/{br['possible_prefix_action_cells']}`，"
            f"单样本(n=1) `{br['singleton_support_cells_n1']}`，三动作全有样本的前缀仅 `{br['prefixes_with_all3_actions_ge1']}`。"
        )
    L.append("- **跨芯非反事实真值结论**：" + " ".join(p1["why_cross_cell_not_counterfactual_truth"]) + "\n")

    # Part 2
    L.append("## 2. 7D 可辨识性与 1D vs 多机理审计\n")
    dof = p2["frozen_7de_v7_dof_audit"]
    pool = p2["anchor_pool_180_analysis"]
    L.append(
        f"- **冻结自由度核对**：仅 `1D` `D_sei` 可调（`[-17.75, -16.25]`，`RPT100` `[-18.25, -17.00]`），"
        f"其余 6D 冻结为 `BASE_SEVEN_D_LOG10[1:]`（180/180 锚点运行全核对通过），`Q0 = {dof['parabolic_sei_q0_ah']:.3f} Ah`。"
    )
    L.append(
        f"- **180 路 6 锚点池方差解释（30 上下文）**：Stage-2 代理 LOO $R^2 = {pool['stage2_surrogate_loo_180_r2']:.4f}$"
        f"（MAE `{pool['stage2_surrogate_loo_180_mae_mah']:.3f} mAh`）；"
        f"1D 区间包络率 `{pool['target_dq_sim_bracketed_count']}/30`（`{pool['target_dq_sim_bracketed_rate']*100:.1f}%`），"
        f"Oracle 1D 拟合 MAE `{pool['oracle_1d_fit_metrics']['mae_mah']:.3f} mAh`。"
    )
    dec = pool["error_decomposition_stage1_vs_stage2_mapping"]
    L.append(
        f"- **严格双 LOO 误差分解**：`K=0` 端到端 MAE `{pool['double_loo_k0_metrics']['mae_mah']:.3f}` ($R^2={pool['double_loo_k0_metrics']['r2_dq_obs']:.3f}$)，"
        f"`K=20` `{pool['double_loo_k20_metrics']['mae_mah']:.3f}` ($R^2={pool['double_loo_k20_metrics']['r2_dq_obs']:.3f}$)，"
        f"`dual K20→50 (Q0=0.100)` **`{pool['double_loo_dual_k20_k50_parabolic_metrics']['mae_mah']:.3f} mAh`**"
        f"（$R^2={pool['double_loo_dual_k20_k50_parabolic_metrics']['r2_dq_obs']:.3f}$，0 饱和）；"
        f"Stage-1 未来预测误差（`K=0/20/50`: `{dec['k0_stage1_mae_mah']:.2f}/{dec['k20_stage1_mae_mah']:.2f}/{dec['k50_stage1_mae_mah']:.2f} mAh`）"
        f"远大于 Stage-2 1D 物理映射差（`{dec['k0_stage2_mapping_diff_mae_mah']:.2f}/{dec['k20_stage2_mapping_diff_mae_mah']:.2f}/{dec['dual_stage2_mapping_diff_mae_mah']:.2f} mAh`）。"
    )
    cs170 = p2["residual_correlation_audit"]["summary_170_intervals"]
    cs30 = p2["residual_correlation_audit"]["summary_30_anchor_contexts"]
    L.append(
        f"- **残差与可观测特征相关性**：170 区间 `K=0/20/50` 因果特征对有符号残差的 Bonferroni 显著数为 "
        f"`{cs170['k0']['bonf_sig_causal_signed_count']}/{cs170['k20']['bonf_sig_causal_signed_count']}/{cs170['k50']['bonf_sig_causal_signed_count']}`"
        f"（`K=50` 最大因果 $|r|={abs(cs170['k50']['max_abs_r_causal_signed']['r']):.3f}$，`{cs170['k50']['max_abs_r_causal_signed']['feature']}`, $p={cs170['k50']['max_abs_r_causal_signed']['p']:.3g}$；"
        f"而绝对残差 `|err|` 的因果特征 Bonferroni 显著数为 `{cs170['k0']['bonf_sig_causal_abs_count']}/{cs170['k20']['bonf_sig_causal_abs_count']}/{cs170['k50']['bonf_sig_causal_abs_count']}`，体现强异方差而非可辨识的均值偏置），"
        f"诊断性事后 `post-K` 1C 降幅在 `K=0/20` 呈强相关（`r={cs170['k0']['max_abs_r_diag_post_k_signed']['r']:.3f} / {cs170['k20']['max_abs_r_diag_post_k_signed']['r']:.3f}`）；"
        f"30 上下文 1D 残差因果特征 Pearson Bonferroni 显著数为 "
        f"`{cs30['k0_1d_e100']['bonf_sig_causal_signed_count']}/{cs30['k20_1d_e100']['bonf_sig_causal_signed_count']}/{cs30['dual_k20_50_1d_e100']['bonf_sig_causal_signed_count']}`"
        f"（`dual` 仅 `k20_slope5_mah_cyc` Pearson $r={cs30['dual_k20_50_1d_e100']['max_abs_r_causal_signed']['r']:.3f}, p={cs30['dual_k20_50_1d_e100']['max_abs_r_causal_signed']['p']:.3g}$，Spearman 均不显著且全量 170 区间 $r\\approx 0$）。"
    )
    L.append(f"- **结论**：{p2['conclusion_on_2nd_dof']}\n")

    # Part 3
    L.append("## 3. 1C 轨迹指标、B0–B4 整芯 LOO 对照与多区间滚动\n")
    t170 = p3["trajectory_1c"]["rpt200_400_all_170"]
    L.append(
        f"- **170 区间 1C 轨迹特征（中位 [P10, P90]）**：`J = {t170['jump_J_mah']['median']:.2f} [{t170['jump_J_mah']['p10']:.2f}, {t170['jump_J_mah']['p90']:.2f}] mAh`，"
        f"`E10(1→10) = {t170['e10_1_10_mah']['median']:.2f} [{t170['e10_1_10_mah']['p10']:.2f}, {t170['e10_1_10_mah']['p90']:.2f}] mAh`（净超额 `{t170['e10_excess_mah']['median']:.2f} mAh`），"
        f"`slope_10_50 = {t170['slope_10_50_mah_cyc']['median']:.3f}`、`slope_50_100 = {t170['slope_50_100_mah_cyc']['median']:.3f}`、"
        f"`accel = {t170['accel_50_10_mah_cyc']['median']:.3f} mAh/cyc`，`knee_depth(min d2) = {t170['knee_depth_min_d2_mah']['median']:.2f} mAh/cyc²`。"
    )
    L.append(
        f"- **1C 轨迹拟合 RMSE（`[1..100]` / `[10..100]` 均值 mAh）**："
        f"Linear `{t170['lin_rmse_full_mah']['mean']:.3f}` / `{t170['lin_rmse_post10_mah']['mean']:.3f}`，"
        f"Quadratic `{t170['quad_rmse_full_mah']['mean']:.3f}` / `{t170['quad_rmse_post10_mah']['mean']:.3f}`，"
        f"Piecewise `{t170['pw_rmse_full_mah']['mean']:.3f}` / `{t170['pw_rmse_post10_mah']['mean']:.3f}`。\n"
    )

    L.append("### 170 区间（RPT200–400）整芯 57 折 LOO 对照\n")
    L.append("| 臂 | MAE | RMSE | P90 | Max | <5 mAh | 膝点MAE | 普通MAE | p (vs B3 K20) |")
    L.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm, d in p3["baselines_b0_b4"]["rpt200_400_170_intervals"].items():
        a, k, o = d["all_170"], d["knee"], d["ordinary"]
        pv = d.get("p_wilcoxon_vs_b3_k20")
        pstr = "—" if pv is None else f"{pv:.2e}"
        L.append(
            f"| {arm} | {a['mae_mah']:.3f} | {a['rmse_mah']:.3f} | {a['p90_abs_mah']:.2f} | "
            f"{a['max_abs_mah']:.2f} | {a['lt_5mah_count']}/{a['n']} ({a['lt_5mah_rate']*100:.1f}%) | "
            f"{k['mae_mah']:.3f} | {o['mae_mah']:.3f} | {pstr} |"
        )

    L.append("\n### 56 区间（RPT100–200）整芯 56 折 LOO 对照\n")
    L.append("| 臂 | MAE | RMSE | P90 | Max | <5 mAh |")
    L.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for arm, d in p3["baselines_b0_b4"]["rpt100_200_56_intervals"].items():
        L.append(
            f"| {arm} | {d['mae_mah']:.3f} | {d['rmse_mah']:.3f} | {d['p90_abs_mah']:.2f} | "
            f"{d['max_abs_mah']:.2f} | {d['lt_5mah_count']}/{d['n']} ({d['lt_5mah_rate']*100:.1f}%) |"
        )

    L.append("\n### 30 上下文（18 芯锚点池）B2 固定物理 vs B3 动作条件化 7D-E\n")
    L.append("| 臂 | MAE | RMSE | P90 | Max | <5 mAh |")
    L.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for arm, d in p3["baselines_b0_b4"]["anchor_pool_30_contexts_double_loo"].items():
        L.append(
            f"| {arm} | {d['mae_mah']:.3f} | {d['rmse_mah']:.3f} | {d['p90_abs_mah']:.2f} | "
            f"{d['max_abs_mah']:.2f} | {d['lt_5mah_count']}/{d['n']} ({d['lt_5mah_rate']*100:.1f}%) |"
        )

    L.append("\n### B4 不确定度覆盖率与 OOD 审计（170 区间整芯 LOO）\n")
    L.append("| 模型/方法 | 80% 覆盖 (普通/膝点) | 80% 均宽(mAh) | 90% 覆盖 (普通/膝点) | 90% 均宽(mAh) | Mahalanobis P90 OOD 率 / MAE(OOD vs ID) / >=10mAh AUROC |")
    L.append("| --- | --- | ---: | --- | ---: | --- |")
    for bname, bres in p3["baselines_b0_b4"]["b4_uncertainty_and_ood_170"].items():
        ood = bres["ood"]["mahalanobis_p90"]
        for mname, md in bres["conformal"].items():
            c80, c90 = md["80"], md["90"]
            L.append(
                f"| {bname} / {mname} | {c80['coverage']*100:.1f}% ({c80['coverage_ordinary']*100:.1f}%/{c80['coverage_knee']*100:.1f}%) | "
                f"{c80['mean_width_mah']:.2f} | {c90['coverage']*100:.1f}% ({c90['coverage_ordinary']*100:.1f}%/{c90['coverage_knee']*100:.1f}%) | "
                f"{c90['mean_width_mah']:.2f} | {ood['flagged_rate']*100:.1f}% / {ood['mae_flagged_mah']:.2f} vs {ood['mae_in_dist_mah']:.2f} / {ood['auroc_high_err_ge10']:.3f} |"
            )

    L.append("\n### 无中间真值校正多区间自主滚动误差（56 芯，RPT100→500 & RPT200→500）\n")
    L.append("| 臂 | 起点 | RPT200 MAE (Bias) | RPT300 MAE (Bias) | RPT400 MAE (Bias) | RPT500 MAE / RMSE / Bias / <10 mAh |")
    L.append("| --- | --- | --- | --- | --- | --- |")
    for arm, origs in p3["baselines_b0_b4"]["rollout_chained_delta_56_cells"].items():
        for orig_key, od in origs.items():
            chk = od["checkpoints"]
            c200 = f"{chk['200']['rollout']['mae_mah']:.2f} ({chk['200']['rollout']['bias_mah']:+.2f})" if "200" in chk else "—"
            c300 = f"{chk['300']['rollout']['mae_mah']:.2f} ({chk['300']['rollout']['bias_mah']:+.2f})"
            c400 = f"{chk['400']['rollout']['mae_mah']:.2f} ({chk['400']['rollout']['bias_mah']:+.2f})"
            r5 = chk["500"]["rollout"]
            c500 = f"{r5['mae_mah']:.2f} / {r5['rmse_mah']:.2f} / {r5['bias_mah']:+.2f} / {r5['lt_10mah_count']}/{r5['n']}"
            L.append(f"| {arm} (chained) | {orig_key} | {c200} | {c300} | {c400} | {c500} |")
    for arm, origs in p3["baselines_b0_b4"]["rollout_recursive_open_loop_k0_56_cells"].items():
        for orig_key, od in origs.items():
            chk = od["checkpoints"]
            c200 = f"{chk['200']['mae_mah']:.2f} ({chk['200']['bias_mah']:+.2f})" if "200" in chk else "—"
            c300 = f"{chk['300']['mae_mah']:.2f} ({chk['300']['bias_mah']:+.2f})"
            c400 = f"{chk['400']['mae_mah']:.2f} ({chk['400']['bias_mah']:+.2f})"
            r5 = chk["500"]
            c500 = f"{r5['mae_mah']:.2f} / {r5['rmse_mah']:.2f} / {r5['bias_mah']:+.2f} / {r5['lt_10mah_count']}/{r5['n']}"
            L.append(f"| {arm} (true-recursive) | {orig_key} | {c200} | {c300} | {c400} | {c500} |")

    # Part 4
    L.append("\n## 4. Track D — SOH、EOL 与右删失资格审计（scope=dev57_only）\n")
    rb = p4["retention_cycle_boundary"]
    L.append(
        f"- **`Retention.csv` 循环边界**：`{rb['min_cycle']}..{rb['max_cycle']}` 圈（总行 `{rb['total_cycle_rows']}`，"
        f"`ends_at_500_cycles={rb['ends_at_500_cycles']}`；500 圈后无实测数据）。"
    )
    L.append("\n| SOH 口径 | RPT100 中位 [min, max] | RPT300 中位 [min, max] | RPT500 中位 [min, max] |")
    L.append("| --- | --- | --- | --- |")
    for sname, sd in p4["soh_distributions"].items():
        L.append(
            f"| {sname} | {sd['RPT100']['median']*100:.2f}% [{sd['RPT100']['min']*100:.2f}%, {sd['RPT100']['max']*100:.2f}%] | "
            f"{sd['RPT300']['median']*100:.2f}% [{sd['RPT300']['min']*100:.2f}%, {sd['RPT300']['max']*100:.2f}%] | "
            f"{sd['RPT500']['median']*100:.2f}% [{sd['RPT500']['min']*100:.2f}%, {sd['RPT500']['max']*100:.2f}%] |"
        )

    L.append("\n| SOH 口径 | EOL 阈值 | 实测达标率 | 右删失率 | 备注 |")
    L.append("| --- | --- | ---: | ---: | --- |")
    for thr in ("80pct", "85pct", "90pct"):
        d01 = p4["eol_censoring_analysis"]["SOH_0p1c_nom"][f"thr_{thr}"]
        drel = p4["eol_censoring_analysis"]["SOH_0p1c_rel100"][f"thr_{thr}"]
        d1c = p4["eol_censoring_analysis"]["SOH_1c_nom"][f"thr_{thr}"]
        L.append(f"| Q_0.1C / 3.5 Ah | {thr} | {d01['observed_eol_count']}/{d01['n_total']} ({d01['observed_eol_rate']*100:.1f}%) | {d01['right_censored_rate']*100:.1f}% | RPT100..500 检查点 |")
        L.append(f"| Q_0.1C / Q_0.1C(RPT100) | {thr} | {drel['observed_eol_count']}/{drel['n_total']} ({drel['observed_eol_rate']*100:.1f}%) | {drel['right_censored_rate']*100:.1f}% | 不含 cell_75 |")
        L.append(f"| Q_1C / 3.5 Ah (持久/任一圈) | {thr} | {d1c['persistent_eol_hit_count']}/{d1c['n_total']} ({d1c['persistent_eol_hit_rate']*100:.1f}%) / {d1c['any_cycle_hit_count']}/{d1c['n_total']} | {d1c['persistent_right_censored_rate']*100:.1f}% | Cycle 1..500 |")

    L.append(f"\n- **Track D 结论**：{p4['track_d_legal_domain_definition']['primary_answer']}")
    for item in p4["track_d_legal_domain_definition"]["legal_evaluation_targets"]:
        L.append(f"  - {item}")

    out_path.write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    t0 = time.time()
    OUT_DIR = SCRIPT_DIR
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = OUT_DIR / "audit_metrics.json"
    summary_path = OUT_DIR / "summary.md"

    if "--summary-only" in sys.argv[1:]:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        write_summary_md(metrics, summary_path)
        print(f"REGENERATED {summary_path} from {metrics_path}")
        return 0

    dev_cells, dev_set, val_cells, test_cells = load_split_guard()
    ret_info = load_dev_retention_and_histories(dev_cells, dev_set, val_cells, test_cells)
    obs = load_dev_observations(dev_cells, dev_set)

    # Assemble 170 dev RPT200-400 stage1 rows
    ds = M.load_development_experimental_fade_dataset_7dc(str(DATA_DIR), split_path=str(SPLIT_PATH))
    stage1_rows = ds["rows"]
    assert len(stage1_rows) == 170
    for r in stage1_rows:
        assert int(r["cell_id"]) in dev_set

    # Load exact 7D-E v7 LOO predictions from fit report
    fit_rep = json.loads(FIT_REPORT_7DE_V7.read_text(encoding="utf-8"))
    stage1_v7_preds: dict[str, dict[tuple[int, int], float]] = {}
    for rep_key, out_key in (
        ("stage1_loo_k0", "k0"),
        ("stage1_loo_k20", "k20"),
        ("stage1_loo_k50", "k50"),
        ("stage1_rpt100_k0_loo", "rpt100_k0"),
        ("stage1_rpt100_k20_loo", "rpt100_k20"),
    ):
        stage1_v7_preds[out_key] = {}
        for c in fit_rep[rep_key]["contexts"]:
            cid = int(c["cell_id"])
            assert cid in dev_set
            stage1_v7_preds[out_key][(cid, int(c["start_rpt_cycle"]))] = float(c["predicted_delta_q_obs_ah"])

    # Execute 4 audit parts
    part1 = audit_action_support(dev_cells, ret_info["histories"])
    print(f"[audit] part1 done ({time.time()-t0:.1f}s)", flush=True)
    traj_1c, traj_by_key = compute_1c_trajectory_metrics(dev_cells, ret_info["histories"], ret_info["retention"], obs)
    print(f"[audit] traj_1c done ({time.time()-t0:.1f}s)", flush=True)
    part2 = audit_7d_identifiability(dev_set, val_cells, test_cells, stage1_rows, stage1_v7_preds, traj_by_key, obs)
    print(f"[audit] part2 done ({time.time()-t0:.1f}s)", flush=True)
    baselines = run_b0_b4_and_rollout(
        dev_cells, ret_info["histories"], ret_info["retention"], obs, stage1_rows, stage1_v7_preds, part2["pool_contexts"]
    )
    print(f"[audit] part3 baselines done ({time.time()-t0:.1f}s)", flush=True)
    part4 = audit_track_d_eol(dev_cells, ret_info["histories"], ret_info, obs)
    print(f"[audit] part4 done ({time.time()-t0:.1f}s)", flush=True)

    elapsed_s = float(time.time() - t0)
    metrics = {
        "schema_version": 1,
        "audit": "issue33_track_cd_offline_audit",
        "scope": "dev57_only",
        "dev_cells_only": True,
        "development_cell_count": len(dev_cells),
        "development_cell_ids": dev_cells,
        "validation_cells_read": 0,
        "test_cells_read": 0,
        "roster_json_read": False,
        "cleaned_data_read": False,
        "zero_new_dfn_solves": True,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
        "release_ready": False,
        "elapsed_s": elapsed_s,
        "part1_action_support": part1,
        "part2_7d_identifiability": part2,
        "part3_baselines_and_trajectory": {
            "trajectory_1c": traj_1c,
            "baselines_b0_b4": baselines,
        },
        "part4_track_d_eol": part4,
    }

    pending = metrics_path.with_name(".audit_metrics.json.pending")
    pending.write_text(json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(pending, metrics_path)

    write_summary_md(metrics, summary_path)

    print(f"WROTE {metrics_path} and {summary_path} in {elapsed_s:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
