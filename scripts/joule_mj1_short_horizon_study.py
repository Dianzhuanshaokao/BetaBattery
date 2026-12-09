#!/usr/bin/env python3
"""Evaluate one RPT200 interval with training-fold action and feature gates."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

from cccv_simulation.early_rul_control import TwinControlAction, TwinSafetyConstraints
from cccv_simulation.twin_observation import load_joule_observation_history
from identification_7d.action_conditioned_degradation import (
    LEGAL_ACTIONS,
    POLICY_OK,
    ActionSupportDomain,
    MahalanobisOODDetector,
    split_conformal_order_statistic,
)
from identification_7d.cccv_interval_model import (
    NOMINAL_CAPACITY_AH,
    STAGE1_7DC_FEATURE_NAMES,
    _read_observed_capacity,
    compute_cccv_7dc_start_features_from_history,
    load_cccv_interval_7d_model,
)


ROOT = Path(__file__).resolve().parents[1]
RPTS = (100, 200, 300, 400, 500)


def _load_rows(data: Path):
    split = json.loads((ROOT / "configs/internal/sbi_0p1c_real_split.json").read_text())
    dev = sorted(split["cell_ids"]["development"])
    features, groups, targets, anchors, exclusions, protocols = [], [], [], {}, [], {}
    observations = data / "LG_MJ1/observations"
    for cell in dev:
        capacities = {cycle: _read_observed_capacity(observations, cell_id=cell, rpt_cycle=cycle) for cycle in RPTS}
        history = load_joule_observation_history(
            cell_id=cell, as_of_cycle=500, data_dir=data,
            include_qv_cycles=tuple(cycle for cycle, q in capacities.items() if q is not None),
        )
        protocols[cell] = history.executed_protocol_history
        for start in (200, 300, 400):
            if all(capacities[cycle] is not None for cycle in (start - 100, start, start + 100)):
                action = history.executed_protocol_history[start // 100]
                values = compute_cccv_7dc_start_features_from_history(
                    history.causal_slice(start), start_rpt_cycle=start, proposed_protocol_code=action,
                )
                features.append(values)
                targets.append(capacities[start + 100] - capacities[start])
                groups.append(cell)
        missing = [cycle for cycle in RPTS if capacities[cycle] is None]
        if missing:
            exclusions.append({"cell_id": cell, "missing_encoded_capacity_cycles": missing})
        else:
            # Only the RPT200 slice and its start capacity are used by the candidate generator.
            anchors[cell] = (history.causal_slice(200), capacities[200], capacities[300], protocols[cell][2])
    return features, np.asarray(groups), np.asarray(targets), anchors, exclusions, protocols


def _matrix(features):
    return np.array([[row[name] for name in STAGE1_7DC_FEATURE_NAMES] for row in features])


def evaluate(data: Path, results: Path):
    rows, groups, target, anchors, exclusions, protocols = _load_rows(data)
    params = dict(load_cccv_interval_7d_model(
        results / "CCCV/stage_a_wave7/model_7de_v7_fit/joule_mj1_cccv_interval_model.json"
    ).stage1_k0_selected_params)
    params["n_jobs"] = 1
    x = _matrix(rows)
    prior = x[:, STAGE1_7DC_FEATURE_NAMES.index("prior_fade_rate")] * NOMINAL_CAPACITY_AH
    guard = TwinSafetyConstraints()
    evaluations, folds = [], []
    for fold, (outer_train, test) in enumerate(GroupKFold(5).split(x, target, groups), start=1):
        calibration = sorted(set(groups[outer_train]) & anchors.keys())[::4]
        train = outer_train[~np.isin(groups[outer_train], calibration)]
        heldout = sorted(set(groups[test]) & anchors.keys())
        train_cells = sorted(set(groups[train]))
        assert not (set(train_cells) & set(calibration + heldout)) and not (set(calibration) & set(heldout))
        model = ExtraTreesRegressor(**params).fit(x[train], target[train] + prior[train])
        detector = MahalanobisOODDetector.fit([rows[i] for i in train], feature_names=STAGE1_7DC_FEATURE_NAMES)
        domain = ActionSupportDomain.from_histories([protocols[c] for c in train_cells], ood_detector=detector)

        def at_anchor(history, action):
            features = compute_cccv_7dc_start_features_from_history(
                history, start_rpt_cycle=200, proposed_protocol_code=action,
            )
            delta = float(model.predict(_matrix([features]))[0]) - features["prior_fade_rate"] * NOMINAL_CAPACITY_AH
            return max(1e-4, -delta), features

        scores = []
        for cell in calibration:
            history, start_q, end_q, action = anchors[cell]
            fade, _ = at_anchor(history, action)
            scores.append(abs(start_q - end_q - fade))
        radius = split_conformal_order_statistic(scores, 0.90)
        folds.append({
            "fold": fold, "train_cells": [int(c) for c in train_cells],
            "calibration_cells": [int(c) for c in calibration],
            "heldout_cells": [int(c) for c in heldout], "calibration_half_width_ah": radius,
        })
        for cell in heldout:
            history, start_q, end_q, actual_action = anchors[cell]
            candidates = {}
            for action in LEGAL_ACTIONS:
                fade, features = at_anchor(history, action)
                support = domain.assess_action_and_feature_support(
                    history.executed_protocol_history, action, 200, features=features,
                )
                supported = support["policy"] == POLICY_OK
                upper_fade = fade + radius
                admissible = (supported and upper_fade <= guard.max_single_interval_fade_ah
                              and (start_q - upper_fade) / NOMINAL_CAPACITY_AH >= guard.min_soh_lower_bound)
                candidates[action] = {
                    "domain": support, "supported": supported, "proxy_constraints_pass": admissible,
                    "diagnostic_fade_ah": fade,
                    "interval_fade_ah": [fade - radius, upper_fade] if supported else None,
                    "nominal_charge_time_proxy_min": TwinControlAction(action).nominal_charge_time_proxy_min,
                }
            available = [action for action, row in candidates.items() if row["proxy_constraints_pass"]]
            choice = min(available, key=lambda action: (
                candidates[action]["nominal_charge_time_proxy_min"], candidates[action]["interval_fade_ah"][1],
            ), default=None)
            actual = candidates[actual_action]
            measured = start_q - end_q
            evaluations.append({
                "cell_id": int(cell), "fold": fold, "as_of_cycle": 200, "target_cycle": 300,
                "candidates": candidates, "choice": choice, "actual_action": actual_action,
                "observed_fade_ah": measured, "observed_action_error_ah": actual["diagnostic_fade_ah"] - measured,
                "observed_action_covered": (actual["interval_fade_ah"][0] <= measured <= actual["interval_fade_ah"][1]
                                            if actual["supported"] else None),
            })
    common = [row for row in evaluations if all(item["proxy_constraints_pass"] for item in row["candidates"].values())]
    in_domain = [row for row in evaluations if row["candidates"][row["actual_action"]]["supported"]]
    return {
        "cohort": "Joule dev57", "expected_cells": len(protocols), "scored_cells": len(evaluations),
        "excluded": exclusions, "observation_budget": "RPT200 initial observations; true RPT300 used for factual-action scoring",
        "coverage_scope": "nominal 90% marginal intervals from independent calibration cells; conditional coverage is empirical",
        "folds": folds, "rows": evaluations,
        "candidate_support_count": {a: sum(r["candidates"][a]["supported"] for r in evaluations) for a in LEGAL_ACTIONS},
        "candidate_admissible_count": {
            a: sum(r["candidates"][a]["proxy_constraints_pass"] for r in evaluations) for a in LEGAL_ACTIONS
        },
        "choice_counts": dict(Counter(r["choice"] or "abstain" for r in evaluations)),
        "common_admissible_cells": [row["cell_id"] for row in common],
        "paired_proxy_costs": {
            a: {
                "mean_fade_mah": float(np.mean([r["candidates"][a]["diagnostic_fade_ah"] for r in common]) * 1000),
                "mean_nominal_time_min": float(np.mean([r["candidates"][a]["nominal_charge_time_proxy_min"] for r in common])),
            } for a in LEGAL_ACTIONS
        } if common else None,
        "observed_path_in_domain": {
            "scored_cells": len(in_domain), "covered_cells": sum(r["observed_action_covered"] for r in in_domain),
            "mae_mah": float(np.mean([abs(r["observed_action_error_ah"]) for r in in_domain]) * 1000) if in_domain else None,
        },
    }


def assess_milestones(report, data: Path):
    """Score first recorded threshold passage in the 200–300 cycle window."""
    observations = data / "LG_MJ1/observations"
    evaluation = {threshold: [] for threshold in (0.80, 0.85, 0.90)}
    for row in report["rows"]:
        previous, start, end = (
            _read_observed_capacity(observations, cell_id=row["cell_id"], rpt_cycle=cycle)
            for cycle in (100, 200, 300)
        )
        actual = row["candidates"][row["actual_action"]]
        for threshold, entries in evaluation.items():
            limit = threshold * NOMINAL_CAPACITY_AH
            if min(previous, start) <= limit:
                continue
            interval = actual["interval_fade_ah"]
            predicted = None
            if interval is not None:
                lower_q, upper_q = start - interval[1], start - interval[0]
                if upper_q <= limit:
                    predicted = True
                elif lower_q > limit:
                    predicted = False
            entries.append((end <= limit, predicted))
    return {
        f"{threshold:.2f}": {
            "expected_cohort": report["expected_cells"],
            "eligible_at_rpt200": len(entries),
            "interval_censored_crossings_by_rpt300": sum(event for event, _ in entries),
            "right_censored_at_rpt300": sum(not event for event, _ in entries),
            "with_directional_prediction": sum(predicted is not None for _, predicted in entries),
            "correct_directional_predictions": sum(event == predicted for event, predicted in entries),
        }
        for threshold, entries in evaluation.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data")))
    parser.add_argument("--results-dir", type=Path, default=Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results")))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--milestones-output", type=Path)
    args = parser.parse_args()
    outputs = [args.output] if args.milestones_output is None else [args.output, args.milestones_output]
    if len({path.resolve() for path in outputs}) != len(outputs):
        parser.error("short-horizon and milestone outputs must be different files")
    if any(path.exists() for path in outputs):
        parser.error("output already exists")
    report = evaluate(args.data_dir, args.results_dir)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    if args.milestones_output is not None:
        with args.milestones_output.open("x", encoding="utf-8") as handle:
            json.dump(assess_milestones(report, args.data_dir), handle, indent=2, allow_nan=False)
            handle.write("\n")


if __name__ == "__main__":
    main()
