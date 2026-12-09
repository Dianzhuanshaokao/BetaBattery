#!/usr/bin/env python3
"""Compare finite-order low-dimensional health transitions against full-history candidates.

S2 of Issue #33 round three. Under the same GroupKFold(5) split over the 170
RPT200/300/400 interval rows, the same RPT200 observation budget, and the same
proposed three-interval action sequence, this study compares autonomous Ridge
rollouts with and without older-action information and direct fixed-window
Ridges. It compares their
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
    "recursive_ridge_with_older_actions",
    "direct_ridge_k100",
    "direct_ridge_k200",
    "direct_ridge_k300",
)
RECURSIVE_ARMS = FINITE_ORDER_ARMS[:2]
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
    capacities, protocols, retention, excluded = {}, {}, {}, []
    for cell in dev:
        capacities[cell] = {
            cycle: _read_observed_capacity(observations, cell_id=cell, rpt_cycle=cycle) for cycle in RPTS
        }
        # The protocol sequence is registered in Retention.csv and does not depend
        # on Q-V encodability, so an empty Q-V request still yields the 5 codes.
        history = load_joule_observation_history(cell_id=cell, as_of_cycle=500, data_dir=data, include_qv_cycles=())
        protocols[cell] = history.executed_protocol_history
        retention[cell] = {cycle: history.retention_1c_ah[cycle] for cycle in (100, 200, 300, 400)}
        if any(capacities[cell][cycle] is None for cycle in RPTS):
            excluded.append({
                "cell_id": cell,
                "missing_encoded_capacity_cycles": [c for c in RPTS if capacities[cell][c] is None],
            })
    cohort = {cell: capacities[cell] for cell in dev if cell not in {e["cell_id"] for e in excluded}}
    return dev, capacities, protocols, retention, cohort, excluded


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
            rows.append({
                "cell": cell, "start": start,
                "q_prev": float(q_prev), "q_start": float(q_start), "q_end": float(q_end),
                "action": action, "executed_prefix": protocols[cell][:start // 100],
                "fade_ah": float(q_start - q_end),
            })
    return rows


def _single_step_features(q, fade, action, executed_prefix, include_older_actions=False):
    action_severity = _sev(action)
    features = [q / NOMINAL_CAPACITY_AH, fade, action_severity, action_severity - _sev(executed_prefix[-1])]
    if include_older_actions:
        features.append(float(np.mean([_sev(code) for code in executed_prefix[:-1]])))
    return features


SINGLE_STEP_FEATURES = ("q_start_norm", "prior_fade_ah", "sev", "sev_delta")


def fit_ridge(x, y):
    scaler = StandardScaler().fit(x)
    model = Ridge(alpha=RIDGE_ALPHA).fit(scaler.transform(x), y)
    return scaler, model


def predict_ridge(fit, x):
    scaler, model = fit
    return model.predict(scaler.transform(x))


def _rollout_recursive(start_q, prior_fade, actions, executed_prefix, fit, include_older_actions=False):
    """Propagate predicted capacity and fade without updating from observations."""
    q = start_q
    fade = prior_fade
    states = {}
    for node, action in zip(NODES, actions, strict=True):
        features = _single_step_features(q, fade, action, executed_prefix, include_older_actions)
        fade = float(predict_ridge(fit, [features])[0])
        q = q - fade
        states[node] = (q, features)
        executed_prefix = (*executed_prefix, action)
    return states


def _direct_features(start_q, prior_fade, actions):
    return [start_q / NOMINAL_CAPACITY_AH, prior_fade, *map(_sev, actions)]


def evaluate_polarization_ablation(rows, folds, retention, predictions):
    """Test known 1C capacity gaps at the start of a single prediction interval."""
    def features(row):
        last, current = row["start"] - 100, row["start"]
        retention_at_start = retention[row["cell"]]
        gap = row["q_start"] - retention_at_start[current]
        prior_gap = row["q_prev"] - retention_at_start[last]
        base = _single_step_features(row["q_start"], row["q_prev"] - row["q_start"],
                                     row["action"], row["executed_prefix"])
        return [*base, gap, gap - prior_gap]

    anchors = {row["cell"]: row for row in rows if row["start"] == 200}
    controls = {row["cell"]: row["predictions"][RECURSIVE_ARMS[0]][300] for row in predictions}
    scores = []
    for fold in folds:
        train_cells = set(fold["train_cells"])
        fit_rows = [row for row in rows if row["cell"] in train_cells]
        model = fit_ridge([features(row) for row in fit_rows], [row["fade_ah"] for row in fit_rows])

        def signed_errors(cells):
            selected = [anchors[cell] for cell in cells]
            predicted_fades = predict_ridge(model, [features(row) for row in selected])
            return [float((row["fade_ah"] - fade) * 1000.0)
                    for row, fade in zip(selected, predicted_fades, strict=True)]

        half_width = split_conformal_order_statistic(np.abs(signed_errors(fold["calibration_cells"])), COVERAGE)
        for cell, error in zip(fold["test_cells"], signed_errors(fold["test_cells"]), strict=True):
            scores.append({"cell": cell, "fold": fold["fold"], "error_mah": error, "half_width_mah": half_width,
                           "base_error_mah": (controls[cell]["predicted_q_ah"] - anchors[cell]["q_end"]) * 1000.0,
                           "base_half_width_mah": controls[cell]["half_width_ah"] * 1000.0})
    errors = [row["error_mah"] for row in scores]
    controls = [row["base_error_mah"] for row in scores]
    differences = np.abs(errors) - np.abs(controls)
    return {
        "scope": "held-out RPT200 to RPT300, initial gaps from 0.1C RPT and 1C ageing capacities",
        "base": _errors_summary(controls, [row["base_half_width_mah"] for row in scores], COVERAGE),
        "with_initial_gaps": _errors_summary(errors, [row["half_width_mah"] for row in scores], COVERAGE),
        "paired_mae_difference_mah": float(differences.mean()),
        "improved_cells": int((differences < 0).sum()),
        "per_cell": scores,
    }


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
    """Selective error and empirical interval coverage at fixed retention rates."""
    errors = np.asarray(errors_mah, dtype=float)
    risk = np.asarray(risk_scores, dtype=float)
    half = np.asarray(half_widths_mah, dtype=float)
    n = errors.size
    if n == 0:
        return {}
    order = np.argsort(risk, kind="stable")
    covered = np.abs(errors) <= half
    curve = {}
    for retention in (1.0, 0.9, 0.75, 0.5):
        keep = order[: max(1, int(round(n * retention)))]
        curve[f"retention_{retention:.2f}"] = {
            "retained": int(keep.size),
            "interval_coverage": float(covered[keep].mean()),
            "mae_mah": float(np.abs(errors[keep]).mean()),
            "rmse_mah": float(np.sqrt(np.square(errors[keep]).mean())),
            "mean_risk": float(np.mean(risk[keep])),
        }
    return curve


def _decision(summary):
    """Record paired gaps against the corresponding held-out reference."""
    grouped = summary["grouped_7de_stage1_k0"]
    recursive = summary["recursive_ridge_lowdim"]
    constant = summary["constant_historical_fade"]
    gaps = {
        str(node): {
            "grouped_7de_stage1_k0_mae_mah": grouped[node]["mae_mah"],
            "recursive_ridge_lowdim_mae_mah": recursive[node]["mae_mah"],
            "constant_historical_fade_mae_mah": constant[node]["mae_mah"],
            "recursive_minus_grouped_7de_mah": recursive[node]["mae_mah"] - grouped[node]["mae_mah"],
            "recursive_minus_constant_mah": recursive[node]["mae_mah"] - constant[node]["mae_mah"],
            "older_actions_minus_lowdim_mah": (
                summary["recursive_ridge_with_older_actions"][node]["mae_mah"] - recursive[node]["mae_mah"]
            ),
        }
        for node in NODES
    }
    return {
        "subject": "finite-order candidates vs grouped Stage1 K0 reference and empirical baseline",
        "per_node_gap": gaps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data")))
    parser.add_argument("--results-dir", type=Path, default=Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results")))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--polarization-output", type=Path)
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if args.polarization_output is not None and (
        args.polarization_output.exists() or args.polarization_output.resolve() == args.output.resolve()
    ):
        parser.error("polarization output must be a distinct new file")

    dev, capacities, protocols, retention, cohort, excluded = load_cohort(args.data_dir)
    rows = build_intervals(dev, capacities, protocols)
    groups = np.asarray([row["cell"] for row in rows])
    cohort_cells = sorted(cohort.keys())

    # Read-only reference: the four full-history arms from round two.
    reference_path = args.reference or args.results_dir / "CCCV/issue33_digital_twin/round2/open_loop_comparison.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    reference_rows = {int(row["cell"]): row for row in reference["rows"]}
    if set(reference_rows) != set(cohort_cells):
        raise ValueError("archived comparison cells differ from the matched cohort")

    folds, finite_predictions, full_history_predictions = [], [], []
    for fold, (outer_train, test) in enumerate(GroupKFold(5).split(np.zeros(len(rows)), np.zeros(len(rows)), groups), start=1):
        calibration_cells = sorted(set(groups[outer_train]) & set(cohort_cells))[::4]
        train_rows = [rows[i] for i in outer_train if rows[i]["cell"] not in set(calibration_cells)]
        test_cells = sorted(set(groups[test]) & set(cohort_cells))
        train_cells = sorted({row["cell"] for row in train_rows})
        assert set(train_cells).isdisjoint(set(calibration_cells))
        assert set(train_cells).isdisjoint(set(test_cells))
        assert set(calibration_cells).isdisjoint(set(test_cells))
        fold_report = {
            "fold": fold,
            "train_cells": [int(c) for c in train_cells],
            "calibration_cells": [int(c) for c in calibration_cells],
            "test_cells": [int(c) for c in test_cells],
        }
        folds.append(fold_report)

        # Single-step feature matrix over training interval rows (recursive + k100).
        x_train = {
            arm: np.array([_single_step_features(r["q_start"], r["q_prev"] - r["q_start"], r["action"],
                                                r["executed_prefix"], include_older_actions=(arm == RECURSIVE_ARMS[1]))
                           for r in train_rows])
            for arm in RECURSIVE_ARMS
        }
        ys = np.array([r["fade_ah"] for r in train_rows])
        fits = {arm: fit_ridge(x, ys) for arm, x in x_train.items()}
        direct_arms = {400: "direct_ridge_k200", 500: "direct_ridge_k300"}
        for node, arm in direct_arms.items():
            horizon = node - 200
            features, targets = [], []
            for row in train_rows:
                start = row["start"]
                end_q = capacities[row["cell"]].get(start + horizon)
                if end_q is None:
                    continue
                actions = protocols[row["cell"]][start // 100:(start + horizon) // 100]
                features.append(_direct_features(row["q_start"], row["q_prev"] - row["q_start"], actions))
                targets.append(row["q_start"] - end_q)
            x_train[arm] = np.asarray(features)
            fits[arm] = fit_ridge(x_train[arm], np.asarray(targets))
        fold_report["training_rows_by_fit"] = {arm: len(x) for arm, x in x_train.items()}
        detectors = {arm: MahalanobisOODDetector.fit(x) for arm, x in x_train.items()}
        detectors["direct_ridge_k100"] = detectors[RECURSIVE_ARMS[0]]

        def rollout(cell):
            cap = capacities[cell]
            start_q = cap[200]
            prior_fade = cap[100] - cap[200]
            actions = protocols[cell][2:5]
            prefix = protocols[cell][:2]
            predictions = {
                arm: _rollout_recursive(start_q, prior_fade, actions, prefix, fits[arm],
                                        include_older_actions=(arm == RECURSIVE_ARMS[1]))
                for arm in RECURSIVE_ARMS
            }
            predictions["direct_ridge_k100"] = {300: predictions[RECURSIVE_ARMS[0]][300]}
            for node, arm in direct_arms.items():
                features = _direct_features(start_q, prior_fade, actions[:(node - 200) // 100])
                predictions[arm] = {node: (start_q - float(predict_ridge(fits[arm], [features])[0]), features)}
            return predictions

        # Calibrate per-node half-widths on the calibration cells.
        cal_errors = {arm: {node: [] for node in NODES} for arm in FINITE_ORDER_ARMS}
        for cell in calibration_cells:
            obs = capacities[cell]
            for arm, nodes in rollout(cell).items():
                for node, (q_pred, _) in nodes.items():
                    cal_errors[arm][node].append(abs(q_pred - obs[node]))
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
            reference_row = reference_rows[int(cell)]
            if tuple(reference_row["proposed_actions"]) != protocols[cell][2:5] or any(
                not np.isclose(reference_row["observed"][str(node)], cap[node], rtol=0.0, atol=1e-9)
                for node in NODES
            ):
                raise ValueError(f"archived comparison inputs differ for cell {cell}")
            predictions = {}
            for arm, nodes in rollout(cell).items():
                predictions[arm] = {}
                for node, (q_pred, features) in nodes.items():
                    support = detectors[arm].assess(features)
                    predictions[arm][node] = {
                        "predicted_q_ah": q_pred,
                        "half_width_ah": half_widths[arm][node],
                        "feature_distance_over_threshold": float(
                            support["mahalanobis_distance"] / support["mahalanobis_threshold"]
                        ),
                        "feature_ood": support["is_ood"],
                        "strict_prefix_reachable": reference_row["support_by_node"][str(node)]["prefix_supported_through_node"],
                    }
            root_risk = predictions[RECURSIVE_ARMS[0]][300]["feature_distance_over_threshold"]
            finite_predictions.append({
                "cell": int(cell), "fold": fold, "observed": {node: cap[node] for node in NODES},
                "proposed_actions": list(protocols[cell][2:5]), "predictions": predictions,
            })
            full_history_predictions.append({
                "cell": int(cell), "fold": fold,
                "observed": reference_row["observed"],
                "predicted": reference_row["predicted"],
                "calibrated_half_width": reference_row["calibrated_half_width"],
                "support_by_node": reference_row["support_by_node"],
                "initial_lowdim_distance_over_threshold": root_risk,
            })

    # ---- Joint summaries ----
    summary = {}
    for arm in FINITE_ORDER_ARMS:
        summary[arm] = {}
        for node in NODES:
            errors, widths, ood_flags, risks, strict_prefix = [], [], [], [], []
            for entry in finite_predictions:
                prediction = entry["predictions"][arm].get(node)
                if prediction is None:
                    continue
                errors.append((prediction["predicted_q_ah"] - entry["observed"][node]) * 1000.0)
                widths.append(prediction["half_width_ah"] * 1000.0)
                ood_flags.append(prediction["feature_ood"])
                risks.append(prediction["feature_distance_over_threshold"])
                strict_prefix.append(prediction["strict_prefix_reachable"])
            if not errors:
                summary[arm][node] = {"n": 0}
                continue
            summary[arm][node] = _errors_summary(errors, widths, COVERAGE)
            errors_arr = np.asarray(errors)
            ood_arr = np.asarray(ood_flags, dtype=bool)
            widths_arr = np.asarray(widths)
            risks_arr = np.asarray(risks)
            summary[arm][node]["in_domain"] = _errors_summary(errors_arr[~ood_arr], widths_arr[~ood_arr], COVERAGE)
            summary[arm][node]["out_of_domain"] = _errors_summary(errors_arr[ood_arr], widths_arr[ood_arr], COVERAGE)
            prefix_arr = np.asarray(strict_prefix, dtype=bool)
            summary[arm][node]["prefix_supported"] = _errors_summary(errors_arr[prefix_arr])
            summary[arm][node]["prefix_out_of_support"] = _errors_summary(errors_arr[~prefix_arr])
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
            # The archive records prefix support only. Use the initial health-state distance as an auxiliary ranking.
            errors, widths, risks = [], [], []
            for entry in full_history_predictions:
                pred = entry["predicted"][arm].get(str(node))
                if pred is None:
                    continue
                obs = entry["observed"][str(node)]
                errors.append((pred - obs) * 1000.0)
                widths.append(entry["calibrated_half_width"][arm][str(node)] * 1000.0)
                risks.append(entry["initial_lowdim_distance_over_threshold"])
            norm["risk_coverage"] = risk_coverage_curve(errors, risks, widths) if errors else {}
            summary[arm][node] = norm

    # ---- Per-cell cumulative errors ----
    per_cell = []
    for entry in finite_predictions:
        cell = entry["cell"]
        row = dict(entry)
        node_predictions = {
            arm: {node: prediction["predicted_q_ah"] for node, prediction in nodes.items()}
            for arm, nodes in entry["predictions"].items()
        }
        for arm in FULL_HISTORY_ARMS:
            node_predictions[arm] = {int(node): q for node, q in reference_rows[cell]["predicted"][arm].items()}
        for arm, nodes in node_predictions.items():
            node_errors = [(q_pred - entry["observed"][node]) * 1000.0 for node, q_pred in nodes.items()]
            row[f"{arm}_per_cell_mae_mah"] = float(np.mean(np.abs(node_errors)))
            row[f"{arm}_cumulative_absolute_error_mah"] = float(np.sum(np.abs(node_errors)))
            row[f"{arm}_cumulative_bias_mah"] = float(np.sum(node_errors))
        per_cell.append(row)

    older_history_delta = {}
    for node in NODES:
        paired = []
        for entry in finite_predictions:
            recent, extended = (entry["predictions"][arm][node]["predicted_q_ah"] for arm in RECURSIVE_ARMS)
            truth = entry["observed"][node]
            paired.append((entry["fold"], (abs(extended - truth) - abs(recent - truth)) * 1000.0))
        older_history_delta[node] = {
            "mean_absolute_error_difference_mah": float(np.mean([delta for _, delta in paired])),
            "cells_improved": sum(delta < 0 for _, delta in paired),
            "comparison_cells": len(paired),
            "mean_difference_by_fold_mah": {
                plan["fold"]: float(np.mean([delta for fold, delta in paired if fold == plan["fold"]]))
                for plan in folds
            },
        }

    report = {
        "cohort": "Joule dev57",
        "scope": "finite-order low-dimensional recursive + direct multi-window vs full-history, shared fold and RPT200 budget",
        "observation_budget": "RPT100/RPT200 Q-V start only; true RPT300-500 capacity used for scoring; proposed 3-interval action sequence supplied",
        "full_history_reference": str(reference_path),
        "expected_cells": len(dev),
        "scored_cells": len(per_cell),
        "failed_predictions": 0,
        "release_ready": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
        "excluded_cells": excluded,
        "folds": folds,
        "finite_order_candidate_specs": {
            "features": list(SINGLE_STEP_FEATURES),
            "model": f"Ridge(alpha={RIDGE_ALPHA}) over StandardScaler, fit_intercept=True",
            "recursive_ridge_lowdim": "single-step Ridge rolled forward over three intervals using predicted capacity and fade",
            "recursive_ridge_with_older_actions": "same Ridge with mean severity of earlier actions, excluding the immediately previous action",
            "direct_ridge_k100": "open-loop 1-segment Ridge from RPT200 -> RPT300 (same fit as recursive single-step)",
            "direct_ridge_k200": "open-loop 2-segment Ridge from RPT200 -> RPT400",
            "direct_ridge_k300": "open-loop 3-segment Ridge from RPT200 -> RPT500",
            "domain_signal": "Mahalanobis distance over each fit's inputs, normalized by its training-only threshold",
        },
        "summary": summary,
        "per_cell": per_cell,
        "per_cell_aggregates": {
            arm: {
                "mean_per_cell_mae_mah": float(np.mean([r[f"{arm}_per_cell_mae_mah"] for r in per_cell])),
                "mean_cumulative_absolute_error_mah": float(np.mean([r[f"{arm}_cumulative_absolute_error_mah"] for r in per_cell])),
                "mean_cumulative_bias_mah": float(np.mean([r[f"{arm}_cumulative_bias_mah"] for r in per_cell])),
            }
            for arm in (*FINITE_ORDER_ARMS, *FULL_HISTORY_ARMS)
        },
        "paired_older_history_ablation": older_history_delta,
        "matched_error_gaps": _decision(summary),
        "limitations": [
            "the direct 300-cycle fit uses one starting row per eligible fit cell; the training sample sizes are reported per fold",
            "conformal half-widths are per-node marginal intervals calibrated on [::4] eligible outer-train cells, identical to round-two convention; they are not joint trajectory intervals",
            "feature distance is a diagnostic on each finite-order arm's actual input; retained-error curves for reference arms use a shared initial health-state distance",
            "the same strict prefix support is also reported for each arm; low-dimensional feature support carries no production action eligibility",
            "full-history arms are read verbatim from round-two evidence and not re-run; their per-fold membership is reconstructed from the shared deterministic GroupKFold split",
            "the older-action ablation is a descriptive paired comparison of one encoding and cannot establish state sufficiency",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    if args.polarization_output is not None:
        ablation = evaluate_polarization_ablation(rows, folds, retention, finite_predictions)
        with args.polarization_output.open("x", encoding="utf-8") as handle:
            json.dump(ablation, handle, indent=2, allow_nan=False)
            handle.write("\n")


if __name__ == "__main__":
    main()
