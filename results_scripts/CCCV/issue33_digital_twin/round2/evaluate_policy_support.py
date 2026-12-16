"""Re-evaluate the existing dev56 M/D/H enumeration under the domain gate."""

from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
from statistics import mean

from cccv_simulation.early_rul_control import (
    TwinChargingControlEnv,
    TwinRewardSpec,
    TwinSafetyConstraints,
    enumerate_mdh_policies,
    make_frozen_7de_transition,
)
from identification_7d.action_conditioned_degradation import ActionSupportDomain, MahalanobisOODDetector
from identification_7d.cccv_interval_model import load_cccv_interval_7d_model

from evaluate_grouped_intervals import ROOT, RESULTS, features_and_targets
from evaluate_open_loop import load_cohort


POLICIES = ("seq_HDH", "always_M", "always_D", "always_H")


def compare(cohort, model, support, safety, reward):
    per_cell = {}
    for cell, history in cohort.items():
        base = history.causal_slice(200)
        initial_q = base.qv_observations[200].endpoint_capacity_ah
        prior_fade = base.qv_observations[100].endpoint_capacity_ah - initial_q
        transition = make_frozen_7de_transition(
            model=model, base_history=base, base_start_cycle=200, support_domain=support,
        )

        def factory():
            env = TwinChargingControlEnv(transition_fn=transition, safety_constraints=safety, reward_spec=reward)
            state, _ = env.reset(
                initial_q_ah=initial_q, start_cycle=200, horizon_intervals=3,
                initial_action_history=base.executed_protocol_history, initial_prior_fade_ah=prior_fade,
            )
            return env, state

        report = enumerate_mdh_policies(factory, horizon_intervals=3, reward_spec=reward, safety_constraints=safety)
        per_cell[cell] = report

    rows = defaultdict(list)
    rejections = defaultdict(list)
    best = Counter()
    for cell, report in per_cell.items():
        best[report.best_reward_policy.policy_id if report.best_reward_policy is not None else "no_eligible_policy"] += 1
        for policy in (*report.enumerated_policies, *report.rule_baselines):
            rows[policy.policy_id].append((cell, policy))
        for rejected in report.rejected_policies:
            rejections[rejected.policy_id].append({"cell": cell, **rejected.to_dict()})
    policies = {}
    for key in sorted(rows.keys() | rejections.keys()):
        entries = rows[key]
        eligible = [(cell, r) for cell, r in entries if r.constraint_satisfied and r.steps_completed == 3]
        policies[key] = {
            "attempted_cells": len(entries) + len(rejections[key]),
            "action_support_rejected_cells": len(rejections[key]),
            "other_ineligible_cells": len(entries) - len(eligible),
            "eligible_cells": [cell for cell, _ in eligible],
            "eligible_mean_reward": mean([r.total_reward for _, r in eligible]) if eligible else None,
            "eligible_mean_terminal_soh": mean([r.terminal_soh_mean for _, r in eligible]) if eligible else None,
        }
    shared = set.intersection(*(set(policies[key]["eligible_cells"]) for key in POLICIES))
    ranking = sorted(
        (
            {"policy": key, "mean_reward": mean(r.total_reward for cell, r in rows[key] if cell in shared)}
            for key in POLICIES
        ),
        key=lambda v: v["mean_reward"], reverse=True,
    ) if shared else []
    return {
        "n_cells": len(cohort),
        "best_feasible_enumerated_counts": dict(best),
        "policies": policies,
        "rejections": {key: rejected for key, rejected in rejections.items() if rejected},
        "common_comparison_cells": sorted(shared),
        "common_cell_ranking": ranking,
    }


def main(output_path=None):
    split = json.loads((ROOT / "configs/internal/sbi_0p1c_real_split.json").read_text())
    dev = split["cell_ids"]["development"]
    cohort, excluded = load_cohort(dev)
    model = load_cccv_interval_7d_model(
        RESULTS / "CCCV/stage_a_wave7/model_7de_v7_fit/joule_mj1_cccv_interval_model.json"
    )
    previous = json.loads(
        (RESULTS / "CCCV/issue33_digital_twin/track_d_early_rul/baseline_comparison.json").read_text()
    )["mdh_counterfactual_decision_rpt200_to_500"]
    safety = TwinSafetyConstraints(**previous["safety_constraints"])
    reward = TwinRewardSpec(**previous["reward_spec"])
    features, _, _, _ = features_and_targets(dev, horizons=(0,))
    detector = MahalanobisOODDetector.fit(features[0])
    histories = [h.executed_protocol_history for h in cohort.values()]
    output = {
        "cohort": "dev56 retrospective policy comparison",
        "excluded": excluded,
        "prior_exploratory_results": {
            **{policy: previous["rule_baselines"][policy] for policy in POLICIES[1:]},
            "seq_HDH": next(r for r in previous["all_enumerated_policies"] if r["policy_id"] == "seq_HDH"),
        },
    }
    for case, ood in (("full_prefix", None), ("full_prefix_and_feature_support", detector)):
        domain = ActionSupportDomain.from_histories(histories, ood_detector=ood)
        output[case] = compare(cohort, model, domain, safety, reward)
    path = Path(output_path) if output_path is not None else RESULTS / "CCCV/issue33_digital_twin/round2/policy_support_comparison.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    main(parser.parse_args().output)
