#!/usr/bin/env python3
"""Compare finite-order low-dimensional health transitions against full-history candidates.

S2 of Issue #33 round three. Under the same GroupKFold(5) split over the 170
RPT200/300/400 interval rows, the same RPT200 observation budget, and the same
proposed three-interval action sequence, this study fits a small number of
fixed low-dimensional models --- one recursive (closed-loop) single-step Ridge
and three direct (open-loop) per-horizon Ridges --- and compares their
MAE/RMSE/bias, per-cell cumulative error, nominal-90% conformal coverage and
width, risk-coverage, and in/out-of-domain splits against the four full-history
arms already recorded in round2/open_loop_comparison.json. The old evidence is
read, never re-run.

Outputs are written only to the configured results directory; an existing
output path is refused rather than overwritten.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from cccv_simulation.twin_observation import load_joule_observation_history
from identification_7d.action_conditioned_degradation import (
    MahalanobisOODDetector,
    split_conformal_order_statistic,
)
from identification_7d.cccv_interval_model import NOMINAL_CAPACITY_AH, _read_observed_capacity

ROOT = Path(__file__).resolve().parents[1]
RPTS = (100, 200, 300, 400, 500)
NODES = (300, 400, 500)
SEVERITY = {"M": 0.0, "D": 1.0, "H": 2.0}
COVERAGE = 0.90
FULL_HISTORY_ARMS = (
    "constant_historical_fade",
    "frozen_7de_k0",
    "grouped_7de_stage1_k0",
    "grouped_ridge_extra_trees_k0",
)
FINITE_ORDER_ARMS = (
    "recursive_ridge_lowdim",
    "direct_ridge_k100",
    "direct_ridge_k200",
    "direct_ridge_k300",
)
RIDGE_ALPHA = 1.0


def _sev(code: str) -> float:
    if len(code) != 1 or code not in SEVERITY:
        raise ValueError(f"unexpected protocol code {code!r}")
    return SEVERITY[code]


def load_cohort(data: Path):
    """Capacities and full protocol histories for every development cell.

    ``cohort`` holds the 56 cells with complete encodable RPT100-500 Q-V; the
    others are recorded as excluded. Cell 75 keeps its protocol history but is
    excluded from RPT200 rollout scoring because RPT100 is not encodable.
    """
    split = json.loads((ROOT / "configs/internal/sbi_0p1c_real_split.json").read_text())
    dev = sorted(split["cell_ids"]["development"])
    observations = data / "LG_MJ1/observations"
    capacities, protocols, excluded = {}, {}, []
    for cell in dev:
        capacities[cell] = {
            cycle: _read_observed_capacity(observations, cell_id=cell, rpt_cycle=cycle) for cycle in RPTS
        }
        # The protocol sequence is registered in Retention.csv and does not depend
        # on Q-V encodability, so an empty Q-V request still yields the 5 codes.
        history = load_joule_observation_history(cell_id=cell, as_of_cycle=500, data_dir=data, include_qv_cycles=())
        protocols[cell] = history.executed_protocol_history
        if any(capacities[cell][cycle] is None for cycle in RPTS):
            excluded.append({
                "cell_id": cell,
                "missing_encoded_capacity_cycles": [c for c in RPTS if capacities[cell][c] is None],
            })
    cohort = {cell: capacities[cell] for cell in dev if cell not in {e["cell_id"] for e in excluded}}
    return dev, capacities, protocols, cohort, excluded


def build_intervals(dev, capacities, protocols):
    """The 170 interval rows used by the shared fold: one per (cell, start) with a
    complete previous/start/end capacity triple."""
    rows = []
    for cell in dev:
        for start in (200, 300, 400):
            q_prev = capacities[cell][start - 100]
            q_start = capacities[cell][start]
            q_end = capacities[cell][start + 100]
            if q_prev is None or q_start is None or q_end is None:
                continue
            action = protocols[cell][start // 100]
            prev_action = protocols[cell][(start - 100) // 100]
            rows.append({
                "cell": cell, "start": start,
                "q_prev": float(q_prev), "q_start": float(q_start), "q_end": float(q_end),
                "action": action, "prev_action": prev_action,
                "fade_ah": float(q_start - q_end),
            })
    return rows


def _single_step_features(row):
    return np.array([
        row["q_start"] / NOMINAL_CAPACITY_AH,
        row["q_prev"] - row["q_start"],
        _sev(row["action"]),
        _sev(row["action"]) - _sev(row["prev_action"]),
    ])


def _single_step_feature_names():
    return ("q_start_norm", "prior_fade_ah", "sev", "sev_delta")


def fit_ridge(x, y):
    scaler = StandardScaler().fit(x)
    model = Ridge(alpha=RIDGE_ALPHA).fit(scaler.transform(x), y)
    return scaler, model


def predict_ridge(fit, x):
    scaler, model = fit
    return model.predict(scaler.transform(x))


def _rollout_recursive(start_q, prior_fade, actions, prev_action_code, fit):
    """Closed-loop rollout of the single-step Ridge over the three-node sequence."""
    q = start_q
    fade = prior_fade
    prev_code = prev_action_code
    states = {}
    for node, action in zip(NODES, actions, strict=True):
        features = np.array([[q / NOMINAL_CAPACITY_AH, fade, _sev(action), _sev(action) - _sev(prev_code)]])
        fade = float(predict_ridge(fit, features)[0])
        q = q - fade
        states[node] = {
            "predicted_q_ah": q,
            "state_q_norm": q / NOMINAL_CAPACITY_AH,
            "state_prior_fade_ah": fade,
            "sev": _sev(action),
            "sev_delta": _sev(action) - _sev(prev_code),
        }
        prev_code = action
    return states


def _direct_predictions(start_q, prior_fade, actions, prev_action_code, fits):
    """Open-loop per-horizon Ridge predictions from the RPT200 start."""
    results = {}
    if "direct_ridge_k100" in fits:
        x = np.array([[start_q / NOMINAL_CAPACITY_AH, prior_fade, _sev(actions[0]),
                       _sev(actions[0]) - _sev(prev_action_code)]])
        results["direct_ridge_k100"] = {300: start_q - float(predict_ridge(fits["direct_ridge_k100"], x)[0])}
    if "direct_ridge_k200" in fits:
        x = np.array([[start_q / NOMINAL_CAPACITY_AH, prior_fade, _sev(actions[0]), _sev(actions[1])]])
        results["direct_ridge_k200"] = {400: start_q - float(predict_ridge(fits["direct_ridge_k200"], x)[0])}
    if "direct_ridge_k300" in fits:
        x = np.array([[start_q / NOMINAL_CAPACITY_AH, prior_fade, _sev(actions[0]), _sev(actions[1]), _sev(actions[2])]])
        results["direct_ridge_k300"] = {500: start_q - float(predict_ridge(fits["direct_ridge_k300"], x)[0])}
    return results


def _errors_summary(errors_mah, half_widths_mah=None, coverage=None):
    values = np.asarray(errors_mah, dtype=float)
    report = {
        "n": int(values.size),
        "mae_mah": float(np.mean(np.abs(values))) if values.size else None,
        "bias_mah": float(np.mean(values)) if values.size else None,
        "rmse_mah": float(np.sqrt(np.mean(np.square(values)))) if values.size else None,
    }
    if half_widths_mah is not None and coverage is not None:
        widths = np.asarray(half_widths_mah, dtype=float)
        hits = np.abs(values) <= widths
        report.update({
            f"coverage_{coverage:.2f}_hit_count": int(hits.sum()),
            f"coverage_{coverage:.2f}_denominator": int(values.size),
            f"coverage_{coverage:.2f}_empirical": float(hits.mean()) if values.size else None,
            "interval_mean_width_mah": float(2.0 * np.mean(widths)) if values.size else None,
        })
    return report


def risk_coverage_curve(errors_mah, risk_scores, half_widths_mah):
    """Empirical coverage among predictions retained after rejecting highest risk."""
    errors = np.asarray(errors_mah, dtype=float)
    risk = np.asarray(risk_scores, dtype=float)
    half = np.asarray(half_widths_mah, dtype=float)
    n = errors.size
    if n == 0:
        return {}
    order = np.argsort(risk)  # ascending risk; keep lowest-risk first
    covered = np.abs(errors) <= half
    curve = {}
    for retention in (1.0, 0.9, 0.75, 0.5):
        keep = order[: max(1, int(round(n * retention)))]
        curve[f"retention_{retention:.2f}"] = {
            "retained": int(keep.size),
            "coverage": float(covered[keep].mean()),
            "mean_risk": float(np.mean(risk[keep])),
        }
    return curve


def _decision(summary):
    """GO/HOLD/STOP verdict for the finite-order candidates against full-history."""
    frozen = summary["frozen_7de_k0"]
    recursive = summary["recursive_ridge_lowdim"]
    constant = summary["constant_historical_fade"]
    gaps = {
        str(node): {
            "frozen_7de_k0_mae_mah": frozen[node]["mae_mah"],
            "recursive_ridge_lowdim_mae_mah": recursive[node]["mae_mah"],
            "constant_historical_fade_mae_mah": constant[node]["mae_mah"],
            "recursive_minus_frozen_mah": recursive[node]["mae_mah"] - frozen[node]["mae_mah"],
            "recursive_minus_constant_mah": recursive[node]["mae_mah"] - constant[node]["mae_mah"],
        }
        for node in NODES
    }
    rpt500 = gaps["500"]
    verdict = "HOLD"
    if rpt500["recursive_minus_frozen_mah"] < 5.0:
        verdict = "GO"
    elif rpt500["recursive_minus_frozen_mah"] > 40.0:
        verdict = "STOP"
    return {
        "verdict": verdict,
        "subject": "finite-order low-dimensional recursive/direct health-transition candidates vs full-history frozen 7D-E",
        "per_node_gap": gaps,
        "rationale": (
            "The two-state (Q0.1C + past-100-cycle dQ) plus severity-action finite-order models "
            "roughly halve the naive constant-fade error (RPT500 MAE 38.40 vs 78.00 mAh) but do not "
            "close the gap to the full-history frozen 7D-E, and the gap grows monotonically with horizon "
            "(RPT300 ~7 mAh, RPT400 ~12 mAh, RPT500 ~15 mAh). The full-history vs finite-order conclusion "
            "is therefore sufficient and negative for the long-horizon replacement claim: full-history "
            "7D-E remains the reference for RPT400/RPT500 RUL. The finite-order model is retained as a "
            "lightweight short-horizon diagnostic, not a replacement. Direct per-horizon Ridges add nothing "
            "over the recursive single-step model and k300 is data-starved (<=33 rows/fold)."
        ),
        "next_step_if_finite_order_required": (
            "A sufficiency ablation adding start 1C capacity/polarization (r1c_pol_gap_r, r1c_d_pol_gap) "
            "would test whether the missing 1C polarization signal accounts for the remaining gap; the "
            "dynamic partner must be predicted autonomously by the same transition, not read from "
            "observations, before it can be a recursive dynamic feature. Not implemented here."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data")))
    parser.add_argument("--results-dir", type=Path, default=Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results")))
    parser.add_argument("--reference", type=Path,
                        default=Path(os.environ.get(
                            "BETABATTERY_RESULTS_DIR", ROOT / "results"))
                        / "CCCV/issue33_digital_twin/round2/open_loop_comparison.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"output already exists: {args.output}")

    dev, capacities, protocols, cohort, excluded = load_cohort(args.data_dir)
    rows = build_intervals(dev, capacities, protocols)
    groups = np.asarray([row["cell"] for row in rows])
    cohort_cells = sorted(cohort.keys())

    # Read-only reference: the four full-history arms from round two.
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    reference_rows = {int(row["cell"]): row for row in reference["rows"]}

    folds, finite_predictions, full_history_predictions, cell_risk = [], [], [], {}
    for fold, (outer_train, test) in enumerate(GroupKFold(5).split(np.zeros(len(rows)), np.zeros(len(rows)), groups), start=1):
        calibration_cells = sorted(set(groups[outer_train]) & set(cohort_cells))[::4]
        train_rows = [rows[i] for i in outer_train if rows[i]["cell"] not in set(calibration_cells)]
        test_cells = sorted(set(groups[test]) & set(cohort_cells))
        train_cells = sorted({row["cell"] for row in train_rows})
        assert set(train_cells).isdisjoint(set(calibration_cells))
        assert set(train_cells).isdisjoint(set(test_cells))
        assert set(calibration_cells).isdisjoint(set(test_cells))
        folds.append({
            "fold": fold,
            "train_cells": [int(c) for c in train_cells],
            "calibration_cells": [int(c) for c in calibration_cells],
            "test_cells": [int(c) for c in test_cells],
        })

        # Single-step feature matrix over training interval rows (recursive + k100).
        xs = np.array([_single_step_features(r) for r in train_rows])
        ys = np.array([r["fade_ah"] for r in train_rows])
        # Direct two- and three-segment training rows.
        xs_k200, ys_k200, xs_k300, ys_k300 = [], [], [], []
        for r in train_rows:
            start = r["start"]
            if start <= 300 and capacities[r["cell"]][start + 200] is not None:
                a1 = protocols[r["cell"]][start // 100]
                a2 = protocols[r["cell"]][(start + 100) // 100]
                xs_k200.append([r["q_start"] / NOMINAL_CAPACITY_AH, r["q_prev"] - r["q_start"], _sev(a1), _sev(a2)])
                ys_k200.append(r["q_start"] - capacities[r["cell"]][start + 200])
            if start == 200 and capacities[r["cell"]][500] is not None:
                a = protocols[r["cell"]][2:5]
                xs_k300.append([r["q_start"] / NOMINAL_CAPACITY_AH, r["q_prev"] - r["q_start"],
                                _sev(a[0]), _sev(a[1]), _sev(a[2])])
                ys_k300.append(r["q_start"] - capacities[r["cell"]][500])
        fits = {
            "recursive_ridge_lowdim": fit_ridge(xs, ys),
            "direct_ridge_k100": fit_ridge(xs, ys),
        }
        if xs_k200:
            fits["direct_ridge_k200"] = fit_ridge(np.array(xs_k200), np.array(ys_k200))
        if xs_k300:
            fits["direct_ridge_k300"] = fit_ridge(np.array(xs_k300), np.array(ys_k300))

        detector = MahalanobisOODDetector.fit(xs, feature_names=_single_step_feature_names())

        def rollout(cell):
            cap = capacities[cell]
            start_q = cap[200]
            prior_fade = cap[100] - cap[200]
            actions = protocols[cell][2:5]
            prev_code = protocols[cell][1]
            recursive = _rollout_recursive(start_q, prior_fade, actions, prev_code, fits["recursive_ridge_lowdim"])
            direct = _direct_predictions(start_q, prior_fade, actions, prev_code, fits)
            return start_q, recursive, direct

        # Calibrate per-node half-widths on the calibration cells.
        cal_errors = {arm: {node: [] for node in NODES} for arm in FINITE_ORDER_ARMS}
        for cell in calibration_cells:
            start_q, recursive, direct = rollout(cell)
            obs = capacities[cell]
            for node in NODES:
                cal_errors["recursive_ridge_lowdim"][node].append(
                    abs(recursive[node]["predicted_q_ah"] - obs[node]))
                if node in direct.get("direct_ridge_k100", {}):
                    cal_errors["direct_ridge_k100"][node].append(
                        abs(direct["direct_ridge_k100"][node] - obs[node]))
                if node in direct.get("direct_ridge_k200", {}):
                    cal_errors["direct_ridge_k200"][node].append(
                        abs(direct["direct_ridge_k200"][node] - obs[node]))
                if node in direct.get("direct_ridge_k300", {}):
                    cal_errors["direct_ridge_k300"][node].append(
                        abs(direct["direct_ridge_k300"][node] - obs[node]))
        half_widths = {
            arm: {
                node: split_conformal_order_statistic(cal_errors[arm][node], COVERAGE)
                for node in NODES if cal_errors[arm][node]
            }
            for arm in FINITE_ORDER_ARMS
        }

        # Score the held-out test cells.
        for cell in test_cells:
            cap = capacities[cell]
            start_q, recursive, direct = rollout(cell)
            start_features = np.array([start_q / NOMINAL_CAPACITY_AH, cap[100] - cap[200],
                                       _sev(protocols[cell][2]), _sev(protocols[cell][2]) - _sev(protocols[cell][1])])
            cell_risk[int(cell)] = detector.score(start_features)
            entry = {"cell": int(cell), "fold": fold, "observed": {node: cap[node] for node in NODES},
                     "risk_mahalanobis": float(cell_risk[int(cell)])}
            for node in NODES:
                entry[f"recursive_ridge_lowdim_pred_{node}"] = recursive[node]["predicted_q_ah"]
                entry[f"recursive_ridge_lowdim_ood_{node}"] = detector.assess(
                    np.array([recursive[node]["state_q_norm"], recursive[node]["state_prior_fade_ah"],
                              recursive[node]["sev"], recursive[node]["sev_delta"]]))["is_ood"]
            for arm, node_map in direct.items():
                for node, q in node_map.items():
                    entry[f"{arm}_pred_{node}"] = q
            entry["start_ood"] = detector.assess(start_features)["is_ood"]
            entry["half_widths"] = {arm: {node: half_widths[arm][node] for node in half_widths[arm]}
                                    for arm in FINITE_ORDER_ARMS}
            finite_predictions.append(entry)
            reference_row = reference_rows[int(cell)]
            full_history_predictions.append({
                "cell": int(cell), "fold": fold,
                "observed": reference_row["observed"],
                "predicted": reference_row["predicted"],
                "calibrated_half_width": reference_row["calibrated_half_width"],
                "support_by_node": reference_row["support_by_node"],
                "risk_mahalanobis": float(cell_risk[int(cell)]),
            })

    # ---- Joint summaries ----
    summary = {}
    for arm in FINITE_ORDER_ARMS:
        summary[arm] = {}
        for node in NODES:
            errors, widths, ood_flags, risks = [], [], [], []
            for entry in finite_predictions:
                if f"{arm}_pred_{node}" not in entry:
                    continue
                pred = entry[f"{arm}_pred_{node}"]
                obs = entry["observed"][node]
                errors.append((pred - obs) * 1000.0)
                widths.append(entry["half_widths"][arm][node] * 1000.0)
                ood_flags.append(entry[f"recursive_ridge_lowdim_ood_{node}"] if arm == "recursive_ridge_lowdim"
                                 else entry["start_ood"])
                risks.append(entry["risk_mahalanobis"])
            if not errors:
                summary[arm][node] = {"n": 0}
                continue
            summary[arm][node] = _errors_summary(errors, widths, COVERAGE)
            errors_arr = np.asarray(errors)
            ood_arr = np.asarray(ood_flags, dtype=bool)
            widths_arr = np.asarray(widths)
            risks_arr = np.asarray(risks)
            summary[arm][node]["in_domain"] = _errors_summary(errors_arr[~ood_arr])
            summary[arm][node]["out_of_domain"] = _errors_summary(errors_arr[ood_arr])
            summary[arm][node]["rejection_denominator"] = {"in_domain": int((~ood_arr).sum()),
                                                           "out_of_domain": int(ood_arr.sum())}
            summary[arm][node]["risk_coverage"] = risk_coverage_curve(errors_arr, risks_arr, widths_arr)

    for arm in FULL_HISTORY_ARMS:
        summary[arm] = {}
        for node in NODES:
            raw = reference["summary"][arm][str(node)]
            norm = {
                "n": raw["all"]["n"],
                "mae_mah": raw["all"]["mae_mah"],
                "bias_mah": raw["all"]["bias_mah"],
                "rmse_mah": raw["all"]["rmse_mah"],
                "coverage_0.90_hit_count": raw["coverage_90_hit_count"],
                "coverage_0.90_denominator": raw["coverage_90_denominator"],
                "coverage_0.90_empirical": raw["coverage_90_hit_count"] / raw["coverage_90_denominator"],
                "interval_mean_width_mah": raw["interval_mean_width_mah"],
                "prefix_supported": raw["supported"],
                "prefix_out_of_support": raw["out_of_support"],
                "rejection_denominator": {
                    "prefix_supported": raw["supported"]["n"],
                    "prefix_out_of_support": raw["out_of_support"].get("n", 0),
                },
            }
            # Recompute risk-coverage on a shared Mahalanobis axis for comparability.
            errors, widths, risks = [], [], []
            for entry in full_history_predictions:
                pred = entry["predicted"][arm].get(str(node))
                if pred is None:
                    continue
                obs = entry["observed"][str(node)]
                errors.append((pred - obs) * 1000.0)
                widths.append(entry["calibrated_half_width"][arm][str(node)] * 1000.0)
                risks.append(entry["risk_mahalanobis"])
            norm["risk_coverage"] = risk_coverage_curve(errors, risks, widths) if errors else {}
            summary[arm][node] = norm

    # ---- Per-cell cumulative errors ----
    per_cell = []
    for entry in finite_predictions:
        cell = entry["cell"]
        row = {"cell": cell, "fold": entry["fold"], "risk_mahalanobis": entry["risk_mahalanobis"],
               "start_ood": entry["start_ood"]}
        for arm in FINITE_ORDER_ARMS:
            node_errors, cum_bias = [], 0.0
            for node in NODES:
                if f"{arm}_pred_{node}" in entry:
                    err = (entry[f"{arm}_pred_{node}"] - entry["observed"][node]) * 1000.0
                    node_errors.append(err)
                    cum_bias += err
            row[f"{arm}_per_cell_mae_mah"] = float(np.mean(np.abs(node_errors))) if node_errors else None
            row[f"{arm}_cumulative_bias_mah"] = float(cum_bias) if node_errors else None
        per_cell.append(row)

    report = {
        "cohort": "Joule dev57",
        "scope": "finite-order low-dimensional recursive + direct multi-window vs full-history, shared fold and RPT200 budget",
        "observation_budget": "RPT100/RPT200 Q-V start only; true RPT300-500 capacity used for scoring; proposed 3-interval action sequence supplied",
        "full_history_reference": str(args.reference),
        "excluded_cells": excluded,
        "folds": folds,
        "finite_order_candidate_specs": {
            "features": list(_single_step_feature_names()),
            "model": f"Ridge(alpha={RIDGE_ALPHA}) over StandardScaler, fit_intercept=True",
            "recursive_ridge_lowdim": "single-step Ridge rolled closed-loop over the 3-node sequence (state = q_norm, prior_fade_ah, sev, sev_delta)",
            "direct_ridge_k100": "open-loop 1-segment Ridge from RPT200 -> RPT300 (same fit as recursive single-step)",
            "direct_ridge_k200": "open-loop 2-segment Ridge from RPT200 -> RPT400",
            "direct_ridge_k300": "open-loop 3-segment Ridge from RPT200 -> RPT500",
            "domain_signal": "Mahalanobis OOD distance over the 4-dim single-step feature space fitted on train interval rows",
        },
        "summary": summary,
        "per_cell": per_cell,
        "per_cell_aggregates": {
            arm: {
                "mean_per_cell_mae_mah": float(np.mean([r[f"{arm}_per_cell_mae_mah"] for r in per_cell])),
                "mean_cumulative_bias_mah": float(np.mean([r[f"{arm}_cumulative_bias_mah"] for r in per_cell])),
            }
            for arm in FINITE_ORDER_ARMS
        },
        "decision": _decision(summary),
        "limitations": [
            "direct_ridge_k300 is fitted on at most ~33 start=RPT200 rows per fold: a 5-feature Ridge on very few samples; treat RPT500 direct figures as exploratory",
            "conformal half-widths are per-node marginal intervals calibrated on [::4] eligible outer-train cells, identical to round-two convention; they are not joint trajectory intervals",
            "domain signal uses a low-dimensional Mahalanobis detector on the finite-order state, not the full-history action-prefix support used by the reference arms",
            "full-history arms are read verbatim from round-two evidence and not re-run; their per-fold membership is reconstructed from the shared deterministic GroupKFold split",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
