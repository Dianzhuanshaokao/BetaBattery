#!/usr/bin/env python3
"""S1 support-domain failure diagnosis (Issue #33 round 3).

Why the production ``ActionSupportDomain`` + Mahalanobis feature gate rejects the
56-cell three-segment enumeration. This script is a lightweight, single-thread,
offline diagnostic (no DFN solve, no HPC, no threshold tuning).

It reuses the exact outer whole-cell ``GroupKFold(5)`` / train / calibration /
heldout partition of ``scripts/joule_mj1_short_horizon_study.py`` (S4) and the
same train-fold ``MahalanobisOODDetector`` + ``ActionSupportDomain`` construction,
so every denominator lines up with S4 (56 scored cells; cell 75 missing RPT100).

Per fold it emits three pieces of evidence, none of which re-opens the hard gate:

1. **Action/prefix support structure** at RPT100/200/300/400: the train-fold
   transition matrix (last one segment / action transfer), the last-two-segment
   suffix counts, and the exact full-prefix multiplicity (exact path multiplicity,
   including which prefixes are structurally single-sample ``count == 1``).

2. **Paired factual vs frozen-anchor OOD** per heldout cell at RPT200/300/400:
   the *factual* start features are computed from real Q-V / 1C retention at the
   true node and true action (posterior diagnosis only). The *recursive* features
   hold the RPT200 Q-V / 1C fine features frozen and only update protocol /
   cycle / prior-fade state while chaining the prior fade through the frozen
   Stage1 K0 refit on each training fold. Held-out diagnostic ablations refresh
   the Q-V/1C feature block or the prior-fade inputs separately for scoring
   feature distance. Neither ablation feeds future data into a forecast.

3. **RPT200 root three-segment enumeration** over all 27 ``M/D/H``^3 candidate
   sequences with no real future input: first-reject segment under
   exact-only / OOD-only / joint predicates, per-1/2/3-segment full-path
   selectable rate, and the dominant Mahalanobis feature.

RPT100 uses its P1 feature schema and a separate training-fold detector. No
fresh Q-V state is available for an autonomous trajectory into RPT100.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

from cccv_simulation.twin_observation import load_joule_observation_history
from identification_7d.action_conditioned_degradation import (
    LEGAL_ACTIONS,
    ActionSupportDomain,
    MahalanobisOODDetector,
)
from identification_7d.cccv_interval_model import (
    NOMINAL_CAPACITY_AH,
    RPT100_BASE_FEATURE_NAMES_7DE,
    STAGE1_7DC_FEATURE_NAMES,
    _read_observed_capacity,
    compute_cccv_7dc_start_features_from_history,
    compute_cccv_7de_rpt100_features_from_history,
    load_cccv_interval_7d_model,
)

ROOT = Path(__file__).resolve().parents[1]
RPTS = (100, 200, 300, 400, 500)
SEV_MAP = {"M": 0.0, "D": 1.0, "H": 2.0}
REJECT_MULTIPLIER = 2.0  # ActionSupportDomain default: > multiplier*threshold is a hard reject
FADE_FEATURES = ("prior_fade_rate", "prev_H_prior_fade", "sev_delta_prior_fade")
DIAGNOSTIC_FEATURES = tuple(name for name in STAGE1_7DC_FEATURE_NAMES if name.startswith(("qv_", "r1c_")))


def _matrix(features):
    return np.array([[row[name] for name in STAGE1_7DC_FEATURE_NAMES] for row in features])


def _load_cohort(data: Path):
    """Mirror ``joule_mj1_short_horizon_study._load_rows`` and also keep factual features."""
    split = json.loads((ROOT / "configs/internal/sbi_0p1c_real_split.json").read_text())
    dev = sorted(split["cell_ids"]["development"])
    features, groups, targets, anchors, exclusions, protocols, factual = [], [], [], {}, [], {}, {}
    observations = data / "LG_MJ1/observations"
    for cell in dev:
        capacities = {cycle: _read_observed_capacity(observations, cell_id=cell, rpt_cycle=cycle)
                      for cycle in RPTS}
        history = load_joule_observation_history(
            cell_id=cell, as_of_cycle=500, data_dir=data,
            include_qv_cycles=tuple(cycle for cycle, q in capacities.items() if q is not None),
        )
        protocols[cell] = history.executed_protocol_history
        factual[cell] = {}
        if capacities[100] is not None:
            factual[cell][100] = compute_cccv_7de_rpt100_features_from_history(
                history.causal_slice(100), proposed_protocol_code=protocols[cell][1],
            )
        for start in (200, 300, 400):
            if all(capacities[cycle] is not None for cycle in (start - 100, start, start + 100)):
                action = history.executed_protocol_history[start // 100]
                values = compute_cccv_7dc_start_features_from_history(
                    history.causal_slice(start), start_rpt_cycle=start, proposed_protocol_code=action,
                )
                features.append(values)
                targets.append(capacities[start + 100] - capacities[start])
                groups.append(cell)
                factual[cell][start] = values
        missing = [cycle for cycle in RPTS if capacities[cycle] is None]
        if missing:
            exclusions.append({"cell_id": cell, "missing_encoded_capacity_cycles": missing})
        else:
            anchors[cell] = history.causal_slice(200)
    return features, np.asarray(groups), np.asarray(targets), anchors, exclusions, protocols, factual


def _ood(detector: MahalanobisOODDetector, features: dict) -> dict:
    """Mahalanobis distance + per-feature squared-distance contributions."""
    names = tuple(detector.feature_names)
    vector = np.asarray([features[name] for name in names], dtype=np.float64)
    center = np.asarray(detector.center, dtype=np.float64)
    scale = np.asarray(detector.scale, dtype=np.float64)
    inv = np.asarray(detector.inv_cov, dtype=np.float64)
    z = (vector - center) / scale
    grad = inv @ z
    distance = float(np.sqrt(max(float(z @ grad), 0.0)))
    contribution = z * grad  # sums to distance**2
    order = np.argsort(-np.abs(contribution))
    threshold = float(detector.threshold)
    if distance > REJECT_MULTIPLIER * threshold:
        severity = "severe_ood"
    elif distance > threshold:
        severity = "ood"
    else:
        severity = "in_domain"
    return {
        "mahalanobis_distance": distance,
        "mahalanobis_threshold": threshold,
        "is_ood": distance > threshold,
        "severity": severity,
        "dominant_feature": names[order[0]],
        "top_contributors": [
            {"feature": names[i], "signed_contribution": float(contribution[i]), "z": float(z[i])}
            for i in order[:3]
        ],
    }


def _recursive_features(anchor, *, action, start_rpt_cycle, prev_proto, prior_fade_ah, full_prefix):
    """Hold RPT200 Q-V/1C fine features frozen; update protocol/cycle/fade state.

    Replicates the recursive counterfactual branch of
    ``early_rul_control.make_frozen_7de_transition``.
    """
    feats = dict(anchor)
    prior_fade_mah = prior_fade_ah * 1000.0
    sev_delta = SEV_MAP[action] - SEV_MAP[prev_proto]
    consec = 0
    for code in reversed(full_prefix):
        if code != action:
            break
        consec += 1
    feats["is_protocol_D"] = float(action == "D")
    feats["is_protocol_H"] = float(action == "H")
    feats["start_rpt_cycle"] = float(min(start_rpt_cycle, 400))
    feats["prior_fade_rate"] = float(prior_fade_ah / NOMINAL_CAPACITY_AH)
    feats["prev_is_D"] = float(prev_proto == "D")
    feats["prev_is_H"] = float(prev_proto == "H")
    feats["sev_delta"] = float(sev_delta)
    feats["consec_same_curr_proto"] = float(consec)
    feats["prev_H_prior_fade"] = float(prev_proto == "H") * prior_fade_mah
    feats["sev_delta_prior_fade"] = float(sev_delta * prior_fade_mah)
    return feats


def _recursive_nodes(base_history, predict_delta, seq):
    """Frozen RPT200 anchor recursion for a 3-action sequence."""
    anchor = compute_cccv_7dc_start_features_from_history(base_history, start_rpt_cycle=200, proposed_protocol_code="M")
    q0 = float(base_history.qv_observations[200].endpoint_capacity_ah)
    prior_fade = float(base_history.qv_observations[100].endpoint_capacity_ah) - q0
    base_prefix = tuple(base_history.executed_protocol_history)
    full_prefix = list(base_prefix)
    q = q0
    nodes = []
    for i, action in enumerate(seq):
        start = 200 + 100 * i
        if i == 0:
            feats = compute_cccv_7dc_start_features_from_history(base_history, start_rpt_cycle=200, proposed_protocol_code=action)
        else:
            feats = _recursive_features(
                anchor, action=action, start_rpt_cycle=start,
                prev_proto=full_prefix[-1], prior_fade_ah=prior_fade, full_prefix=tuple(full_prefix),
            )
        delta = predict_delta(feats)
        fade = max(1e-4, -delta)
        q -= fade
        nodes.append({"start_rpt_cycle": start, "action": action, "features": feats,
                      "predicted_fade_ah": fade, "predicted_q_ah": q})
        full_prefix.append(action)
        prior_fade = fade
    return nodes


def _support_diagnostics(domain, train_histories, train_cells):
    """Train-fold action/prefix support at RPT100/200/300/400."""
    transition_support = {
        key: {frm: dict(to) for frm, to in matrix.items()}
        for key, matrix in domain.transition_matrices.items()
    }
    prefix_support = {
        f"len_{length}": {"".join(prefix): int(count) for prefix, count in counts.items()}
        for length, counts in domain.prefix_support_counts.items()
    }
    single_sample = {
        f"len_{length}": sorted("".join(p) for p, n in counts.items() if n == 1)
        for length, counts in domain.prefix_support_counts.items()
    }
    suffix_2 = {}
    for n in range(2, 5):  # RPT200/300/400 node indices
        counter = Counter()
        for codes in train_histories:
            if n < len(codes):
                counter[(codes[n - 2], codes[n - 1], codes[n])] += 1
        suffix_2[f"RPT{n * 100}"] = {"".join(k): int(v) for k, v in sorted(counter.items())}
    return {
        "n_train_cells": len(train_cells),
        "transition_support": transition_support,
        "prefix_support": prefix_support,
        "suffix_2_support": suffix_2,
        "single_sample_prefixes": single_sample,
    }


def _exact_first_reject(domain, base_prefix, seq):
    """First segment (1-based) where the exact action/prefix support is zero."""
    history = list(base_prefix)
    for i, action in enumerate(seq):
        start = 200 + 100 * i
        support = domain.assess_action_and_feature_support(history, action, start)
        transition_count = support["transition_count"]
        prefix_count = support["prefix_count"]
        if transition_count == 0 or prefix_count == 0:
            reason = "zero_transition" if transition_count == 0 else "zero_prefix"
            if transition_count == 0 and prefix_count == 0:
                reason = "zero_transition_and_prefix"
            return i + 1, reason
        history.append(action)
    return None, None


def _candidate_enumeration(base_history, domain, detector, predict_delta):
    base_prefix = tuple(base_history.executed_protocol_history)
    sequences = [(a, b, c) for a in LEGAL_ACTIONS for b in LEGAL_ACTIONS for c in LEGAL_ACTIONS]
    rows = []
    for seq in sequences:
        nodes = _recursive_nodes(base_history, predict_delta, seq)
        exact_seg, exact_reason = _exact_first_reject(domain, base_prefix, seq)
        ood_seg, joint_seg, joint_reason, dominant = None, None, None, None
        for i, node in enumerate(nodes):
            ood = _ood(detector, node["features"])
            exact_here = exact_seg == i + 1
            ood_here = ood["is_ood"]
            if ood_seg is None and ood_here:
                ood_seg = i + 1
            if joint_seg is None and (exact_here or ood_here):
                joint_seg = i + 1
                if ood_here:
                    dominant = ood["dominant_feature"]
                joint_reason = exact_reason if exact_here else "ood"
                if exact_here and ood_here:
                    joint_reason = "exact_and_ood"
        rows.append({
            "sequence": "".join(seq),
            "exact_first_reject_segment": exact_seg,
            "exact_reject_reason": exact_reason,
            "ood_first_reject_segment": ood_seg,
            "joint_first_reject_segment": joint_seg,
            "joint_reject_reason": joint_reason,
            "joint_first_reject_dominant_feature": dominant,
        })
    return rows


def _selectable_rates(rows, predicate_key):
    """Fraction of 27 sequences that survive through exactly ``segments`` segments."""
    segs = [row[predicate_key] for row in rows]
    rates = {}
    for s in (1, 2, 3):
        rates[s] = sum(1 for seg in segs if seg is None or seg > s) / len(rows)
    return rates


def evaluate(data: Path, results: Path):
    features, groups, target, anchors, exclusions, protocols, factual = _load_cohort(data)
    params = dict(load_cccv_interval_7d_model(
        results / "CCCV/stage_a_wave7/model_7de_v7_fit/joule_mj1_cccv_interval_model.json"
    ).stage1_k0_selected_params)
    params["n_jobs"] = 1
    x = _matrix(features)
    prior = x[:, STAGE1_7DC_FEATURE_NAMES.index("prior_fade_rate")] * NOMINAL_CAPACITY_AH
    entire_design = Counter("".join(sequence) for sequence in protocols.values())
    folds, cell_rows = [], []
    for fold, (outer_train, test) in enumerate(GroupKFold(5).split(x, target, groups), start=1):
        calibration = sorted(set(groups[outer_train]) & anchors.keys())[::4]
        train = outer_train[~np.isin(groups[outer_train], calibration)]
        heldout = sorted(set(groups[test]) & anchors.keys())
        train_cells = sorted(set(groups[train]))
        assert not (set(train_cells) & set(calibration + heldout))
        assert not (set(calibration) & set(heldout))
        model = ExtraTreesRegressor(**params).fit(x[train], target[train] + prior[train])

        @lru_cache(maxsize=4096)
        def predict_residual(vector):
            return float(model.predict(np.asarray([vector]))[0])

        def predict_delta(row):
            vector = tuple(row[name] for name in STAGE1_7DC_FEATURE_NAMES)
            return predict_residual(vector) - row["prior_fade_rate"] * NOMINAL_CAPACITY_AH

        detector = MahalanobisOODDetector.fit([features[i] for i in train], feature_names=STAGE1_7DC_FEATURE_NAMES)
        p1_detector = MahalanobisOODDetector.fit(
            [factual[cell][100] for cell in train_cells if 100 in factual[cell]],
            feature_names=RPT100_BASE_FEATURE_NAMES_7DE,
        )
        domain = ActionSupportDomain.from_histories([protocols[c] for c in train_cells], ood_detector=detector)
        support = _support_diagnostics(domain, [protocols[c] for c in train_cells], train_cells)
        folds.append({
            "fold": fold,
            "train_cells": [int(c) for c in train_cells],
            "calibration_cells": [int(c) for c in calibration],
            "heldout_cells": [int(c) for c in heldout],
            "support": support,
        })
        for cell in heldout:
            base = anchors[cell]
            codes = protocols[cell]
            seq = tuple(codes[2:5])
            nodes = _recursive_nodes(base, predict_delta, seq)
            paired = []
            for i, node in enumerate(nodes):
                start = node["start_rpt_cycle"]
                fact = factual[cell][start]
                rec = node["features"]
                prefix = codes[:start // 100]
                complete = domain.assess_action_and_feature_support(prefix, seq[i], start)
                paired.append({
                    "rpt": start,
                    "factual_prefix_count": complete["prefix_count"],
                    "factual": _ood(detector, fact),
                    "recursive": _ood(detector, rec),
                    "refresh_diagnostics_only": _ood(detector, {**rec, **{key: fact[key] for key in DIAGNOSTIC_FEATURES}}),
                    "refresh_fade_only": _ood(detector, {**rec, **{key: fact[key] for key in FADE_FEATURES}}),
                })
            enum_rows = _candidate_enumeration(base, domain, detector, predict_delta)
            cell_rows.append({
                "cell_id": int(cell),
                "fold": fold,
                "factual_prefix": "".join(seq),
                "p1_rpt100_factual": _ood(p1_detector, factual[cell][100]),
                "paired_ood": paired,
                "candidate_summary": {
                    "selectable_rate": {
                        "exact": _selectable_rates(enum_rows, "exact_first_reject_segment"),
                        "ood": _selectable_rates(enum_rows, "ood_first_reject_segment"),
                        "joint": _selectable_rates(enum_rows, "joint_first_reject_segment"),
                    },
                    "first_reject_counts": {
                        "exact": dict(Counter(row["exact_first_reject_segment"] for row in enum_rows)),
                        "ood": dict(Counter(row["ood_first_reject_segment"] for row in enum_rows)),
                        "joint": dict(Counter(row["joint_first_reject_segment"] for row in enum_rows)),
                    },
                    "joint_reject_reason_counts": dict(Counter(row["joint_reject_reason"] for row in enum_rows)),
                    "dominant_feature_counts": dict(
                        Counter(row["joint_first_reject_dominant_feature"] for row in enum_rows if row["joint_first_reject_dominant_feature"])
                    ),
                },
                "candidate_sequences": enum_rows,
            })
    return {
        "cohort": "Joule dev57",
        "task": "S1 support-domain failure diagnosis (Issue #33 round 3)",
        "expected_cells": len(protocols),
        "scored_cells": len(anchors),
        "excluded": exclusions,
        "scope": (
            "RPT100-400 action/prefix support + causal factual and recursive feature OOD; fixed original "
            "ActionSupportDomain gate (transition + full-prefix + Mahalanobis 0.90 quantile), no threshold tuning"
        ),
        "observation_budget": (
            "factual features use real Q-V/1C retention at RPT200/300/400 for posterior diagnosis only; "
            "recursive features hold RPT200 Q-V/1C features frozen and chain prior fade through training-fold Stage1"
        ),
        "design_full_path_counts": dict(sorted(entire_design.items())),
        "folds": folds,
        "rows": cell_rows,
        "summary": _summarize(cell_rows, folds),
    }


def _merge_reason_counts(cell_rows):
    merged = Counter()
    for row in cell_rows:
        for reason, count in row["candidate_summary"]["joint_reject_reason_counts"].items():
            if reason is not None:
                merged[reason] += int(count)
    return merged


def _summarize(cell_rows, folds):
    n_cells = len(cell_rows)
    n_seq = n_cells * 27

    def aggregate(predicate_key):
        segs = []
        for row in cell_rows:
            for s in row["candidate_sequences"]:
                segs.append(s[predicate_key])
        counts = Counter(segs)
        horizon_counts = {}
        for steps in (1, 2, 3):
            surviving = [
                {candidate["sequence"][:steps] for candidate in row["candidate_sequences"]
                 if candidate[predicate_key] is None or candidate[predicate_key] > steps}
                for row in cell_rows
            ]
            horizon_counts[steps] = {
                "attempted_paths": n_cells * 3**steps,
                "selectable_paths": sum(len(paths) for paths in surviving),
                "cells_with_selectable_path": sum(bool(paths) for paths in surviving),
            }
        return {
            "first_reject_segment_counts": {str(k): int(v) for k, v in sorted(counts.items(), key=lambda kv: (kv[0] is None, kv[0]))},
            "survive_all_count": int(counts[None]),
            "distinct_candidate_prefixes_by_horizon": horizon_counts,
            "selectable_rate": {
                "1_segment": sum(1 for seg in segs if seg is None or seg > 1) / n_seq,
                "2_segment": sum(1 for seg in segs if seg is None or seg > 2) / n_seq,
                "3_segment": sum(1 for seg in segs if seg is None or seg > 3) / n_seq,
            },
        }

    paired_divergence = {"rpt300": defaultdict(int), "rpt400": defaultdict(int)}
    for row in cell_rows:
        for node in row["paired_ood"]:
            if node["rpt"] not in (300, 400):
                continue
            f_ood, r_ood = node["factual"]["is_ood"], node["recursive"]["is_ood"]
            key = "both_ood" if (f_ood and r_ood) else (
                "factual_only_ood" if f_ood else ("recursive_only_ood" if r_ood else "neither")
            )
            paired_divergence[f"rpt{node['rpt']}"][key] += 1

    sides = ("factual", "recursive", "refresh_diagnostics_only", "refresh_fade_only")
    distance_scale = {side: defaultdict(int) for side in sides}
    paired_by_rpt = {rpt: {side: Counter() for side in sides} for rpt in (200, 300, 400)}
    for row in cell_rows:
        for node in row["paired_ood"]:
            for side in sides:
                severity = node[side]["severity"]
                distance_scale[side][severity] += 1
                paired_by_rpt[node["rpt"]][side][severity] += 1

    # single-sample structural prefix inventory (union across folds, len_3..len_5)
    single_sample = Counter()
    for fold in folds:
        for length in ("len_3", "len_4", "len_5"):
            for prefix in fold["support"]["single_sample_prefixes"].get(length, ()):
                single_sample[prefix] += 1

    return {
        "denominators": {
            "scored_cells": n_cells,
            "candidate_sequences": n_seq,
            "paired_nodes": n_cells * 3,
        },
        "candidate_first_reject": {
            "exact_only": aggregate("exact_first_reject_segment"),
            "ood_only": aggregate("ood_first_reject_segment"),
            "joint": aggregate("joint_first_reject_segment"),
        },
        "joint_reject_reason_counts": dict(_merge_reason_counts(cell_rows)),
        "paired_factual_vs_recursive_ood_divergence": {
            key: dict(counts) for key, counts in paired_divergence.items()
        },
        "paired_distance_scale": {
            side: dict(counts) for side, counts in distance_scale.items()
        },
        "paired_ood_by_rpt": paired_by_rpt,
        "p1_rpt100_factual_ood": {
            "counts": dict(Counter(row["p1_rpt100_factual"]["severity"] for row in cell_rows)),
            "recursive_status": "unavailable_without_fresh_qv_anchor",
            "scope": "P1 feature schema, separate training-fold detector",
        },
        "factual_full_prefix_support_by_rpt": {
            rpt: sum(node["factual_prefix_count"] > 0 for row in cell_rows for node in row["paired_ood"] if node["rpt"] == rpt)
            for rpt in (200, 300, 400)
        },
        "single_sample_prefix_inventory": {
            "distinct_single_sample_prefixes": len(single_sample),
            "prefixes": dict(single_sample.most_common(40)),
        },
        "interpretation_notes": [
            "structural single-sample: a candidate prefix whose train-fold multiplicity is exactly 1 "
            "(see single_sample_prefix_inventory); not necessarily zero support, but no replication.",
            "Refresh ablations are posterior input substitutions for scoring distance. They do not update the rollout.",
            "Correlated Mahalanobis contributions are descriptive. Severe OOD alone cannot diagnose detector misspecification or action response.",
            "The production gate is unchanged.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data")))
    parser.add_argument("--results-dir", type=Path, default=Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results")))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite existing scientific output: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = evaluate(args.data_dir, args.results_dir)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
