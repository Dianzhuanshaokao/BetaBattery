"""Compare RPT200-to-500 development rollouts with the same observation budget."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

from cccv_simulation.early_rul_control import (
    IntervalStepPrediction,
    SOHDefinition,
    audit_eol_label_eligibility,
    make_frozen_7de_transition,
    propagate_multi_interval_soh,
)
from cccv_simulation.twin_observation import load_joule_observation_history
from identification_7d.action_conditioned_degradation import ActionSupportDomain, split_conformal_order_statistic
from identification_7d.cccv_interval_model import NOMINAL_CAPACITY_AH, _read_observed_capacity, load_cccv_interval_7d_model

from evaluate_grouped_intervals import DATA, ROOT, RESULTS, candidate_predict, features_and_targets, fit_candidate


NODES = (300, 400, 500)
ARMS = ("constant_historical_fade", "frozen_7de_k0", "grouped_7de_stage1_k0", "grouped_ridge_extra_trees_k0")


class HeldoutCandidate:
    def __init__(self, model, names, *, residual_target=False):
        self.model = model
        self.names = names
        self.residual_target = residual_target

    def predict_stage1_only(self, features, *, start_rpt_cycle, horizon_k):
        if horizon_k != 0:
            raise ValueError("this candidate was fitted for the K=0 comparison")
        x = np.array([[features[name] for name in self.names]])
        if self.residual_target:
            estimate = self.model.predict(x) - features["prior_fade_rate"] * NOMINAL_CAPACITY_AH
        else:
            estimate, _ = candidate_predict(self.model, x)
        return {"predicted_delta_q_obs_ah": float(estimate[0])}


def load_cohort(development):
    cohort, missing = {}, []
    for cell in sorted(development):
        observations = DATA / f"LG_MJ1/observations/cell_{cell}"
        valid_cycles = []
        for cycle in range(100, 501, 100):
            report = observations / f"rpt_{cycle}/report.json"
            if report.is_file() and json.loads(report.read_text())["status"] == "encoded_not_inferred":
                valid_cycles.append(cycle)
        if valid_cycles != list(range(100, 501, 100)):
            missing.append({"cell": cell, "missing_rpt_qv": sorted(set(range(100, 501, 100)) - set(valid_cycles))})
            continue
        history = load_joule_observation_history(cell_id=cell, as_of_cycle=500, data_dir=DATA)
        cohort[cell] = history
    return cohort, missing


def run_predictions(history, frozen, grouped_7de, candidate, support):
    base = history.causal_slice(200)
    actions = history.executed_protocol_history[2:5]
    q0 = base.qv_observations[200].endpoint_capacity_ah
    prior_fade = base.qv_observations[100].endpoint_capacity_ah - q0

    def constant(step):
        return IntervalStepPrediction(prior_fade, 0.0)

    # Diagnostic scoring uses the same explicit proposed sequence for all arms.
    # The fold support assessment is reported separately from each point forecast.
    transitions = {
        ARMS[0]: constant,
        ARMS[1]: make_frozen_7de_transition(
            model=frozen, base_history=base, base_start_cycle=200, support_domain=support,
            allow_unsupported_diagnostic=True,
        ),
        ARMS[2]: make_frozen_7de_transition(
            model=grouped_7de, base_history=base, base_start_cycle=200, support_domain=support,
            allow_unsupported_diagnostic=True,
        ),
        ARMS[3]: make_frozen_7de_transition(
            model=candidate, base_history=base, base_start_cycle=200, support_domain=support,
            allow_unsupported_diagnostic=True,
        ),
    }
    forecasts = {
        arm: propagate_multi_interval_soh(
            initial_q_ah=q0, start_cycle=200, action_sequence=actions, transition_fn=transition,
            initial_prior_fade_ah=prior_fade, initial_action_history=base.executed_protocol_history,
        )
        for arm, transition in transitions.items()
    }
    prefix = base.executed_protocol_history
    support_by_node = {}
    reachable = True
    for cycle, action in zip(NODES, actions, strict=True):
        report = support.assess_action_and_feature_support(prefix, action, cycle - 100)
        reachable = reachable and report["policy"] == "ok"
        support_by_node[cycle] = {
            "prefix_count": report["prefix_count"], "transition_count": report["transition_count"],
            "prefix_supported_through_node": reachable,
        }
        prefix = (*prefix, action)

    return {
        "proposed_actions": list(actions),
        "support_by_node": support_by_node,
        "observed": {cycle: history.qv_observations[cycle].endpoint_capacity_ah for cycle in NODES},
        "predicted": {
            arm: {point.cycle: point.q_mean_ah for point in forecast.forecasts if point.cycle in NODES}
            for arm, forecast in forecasts.items()
        },
    }


def summarize(rows, arm, cycle):
    all_errors, widths, covered = [], [], []
    by_support = {"supported": [], "out_of_support": []}
    for row in rows:
        estimate = row["predicted"][arm].get(cycle)
        width = row["calibrated_half_width"][arm].get(cycle)
        if estimate is None or width is None:
            continue
        error = (estimate - row["observed"][cycle]) * 1000.0
        width *= 1000.0
        all_errors.append(error)
        widths.append(2 * width)
        covered.append(abs(error) <= width)
        category = "supported" if row["support_by_node"][cycle]["prefix_supported_through_node"] else "out_of_support"
        by_support[category].append(error)
    def errors(values):
        return {
            "n": len(values), "mae_mah": mean(map(abs, values)), "bias_mah": mean(values),
            "rmse_mah": float(np.sqrt(np.mean(np.square(values)))),
        } if values else {"n": 0}
    return {
        "attempted_cells": len(rows),
        "failed_cells": len(rows) - len(all_errors),
        "all": errors(all_errors),
        **{key: errors(v) for key, v in by_support.items()},
        "coverage_90_hit_count": sum(covered),
        "coverage_90_denominator": len(covered),
        "interval_mean_width_mah": mean(widths) if widths else None,
    }


def audit_rpt_censoring(development):
    observations = DATA / "LG_MJ1/observations"
    series = {}
    for cell in development:
        values = {
            cycle: _read_observed_capacity(observations, cell_id=cell, rpt_cycle=cycle)
            for cycle in range(100, 501, 100)
        }
        series[cell] = {cycle: q for cycle, q in values.items() if q is not None}
    return {
        definition.value: {
            str(threshold): audit_eol_label_eligibility(
                series, soh_definition=definition, eol_threshold=threshold,
            ).to_dict(include_records=True)
            for threshold in (0.8, 0.85, 0.9)
        }
        for definition in (SOHDefinition.Q0P1C_OVER_NOMINAL_3P5AH, SOHDefinition.Q0P1C_OVER_RPT100)
    }


def main(output_path=None):
    dev = json.loads((ROOT / "configs/internal/sbi_0p1c_real_split.json").read_text())["cell_ids"]["development"]
    cohort, missing = load_cohort(dev)
    features, groups, target, _ = features_and_targets(dev, horizons=(0,))
    rows = features[0]
    names = tuple(rows[0])
    x = np.array([[row[name] for name in names] for row in rows])
    frozen_7de = load_cccv_interval_7d_model(
        RESULTS / "CCCV/stage_a_wave7/model_7de_v7_fit/joule_mj1_cccv_interval_model.json"
    )
    result = []
    for outer_train, test in GroupKFold(5).split(x, target, groups):
        calibrate = sorted(set(groups[outer_train]) & cohort.keys())[::4]
        train = outer_train[~np.isin(groups[outer_train], calibrate)]
        cells = sorted(set(groups[test]) & cohort.keys())
        assert set(groups[train]).isdisjoint(calibrate + cells)
        candidate = HeldoutCandidate(fit_candidate(x[train], target[train]), names)
        prior_fade = x[train, names.index("prior_fade_rate")] * NOMINAL_CAPACITY_AH
        params = {**frozen_7de.stage1_k0_selected_params, "n_jobs": 1}
        fitted_7de = ExtraTreesRegressor(**params).fit(x[train], target[train] + prior_fade)
        grouped_7de = HeldoutCandidate(fitted_7de, names, residual_target=True)
        support = ActionSupportDomain.from_histories([
            cohort[c].executed_protocol_history for c in sorted(set(groups[train]) & cohort.keys())
        ])
        calibration = [run_predictions(cohort[c], frozen_7de, grouped_7de, candidate, support) for c in calibrate]
        widths = {
            arm: {
                cycle: split_conformal_order_statistic(
                    [abs(r["predicted"][arm][cycle] - r["observed"][cycle]) for r in calibration], 0.90,
                )
                for cycle in NODES
            }
            for arm in ARMS
        }
        for cell in cells:
            entry = run_predictions(cohort[cell], frozen_7de, grouped_7de, candidate, support)
            result.append({"cell": int(cell), **entry, "calibrated_half_width": widths})
    output = {
        "observation_budget": "only RPT100/RPT200 Q-V and retention through RPT200, proposed action sequence supplied",
        "excluded_cells": missing,
        "scope": "dev56 matched information replay",
        "frozen_training_scope": "frozen 7D-E uses all-development fit; retrospective reference",
        "grouped_model_training_scope": "both fitted Stage1 comparators use the same disjoint fitting, calibration and evaluation cells",
        "rpt_threshold_censoring": audit_rpt_censoring(dev),
        "native_reference": {
            "evidence_path": "CCCV/issue33_digital_twin/track_b_full_rollout/rollout_report.json",
            "range": "cell_8 RPT100–300 with frozen native 7D, simulated M→H",
        },
        "summary": {arm: {cycle: summarize(result, arm, cycle) for cycle in NODES} for arm in ARMS},
        "rows": result,
    }
    path = Path(output_path) if output_path is not None else RESULTS / "CCCV/issue33_digital_twin/round2/open_loop_comparison.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    main(parser.parse_args().output)
