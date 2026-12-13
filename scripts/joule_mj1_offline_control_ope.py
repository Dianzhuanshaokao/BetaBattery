#!/usr/bin/env python3
"""Recompute dev57 RPT200 A0/A1/A2 and audit offline-policy identifiability."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

from cccv_simulation.early_rul_control import (
    ActionSupportRejected,
    IntervalStepInput,
    PropagationRegime,
    TwinControlAction,
    TwinRewardSpec,
    TwinSafetyConstraints,
    make_frozen_7de_transition,
)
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
from scripts.joule_mj1_short_horizon_study import ROOT, _load_rows, _matrix


RPT_START = 200
RPT_END = 300
COVERAGE = 0.90
ENSEMBLE_MEMBERS = 5
ENSEMBLE_SEED = 3301
ENSEMBLE_SCALE_FLOOR_AH = 1e-6
EXPECTED_DEV_CELLS = 57
EXPECTED_FEATURE_CELLS = 56


class _CapturingActionSupportDomain(ActionSupportDomain):
    """Capture the actual feature vector passed through the production gate."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_features: dict[str, float] | None = None

    def assess_action_and_feature_support(self, executed_history, proposed_action, start_rpt_cycle, features=None):
        if isinstance(features, Mapping):
            self.last_features = {str(key): float(value) for key, value in features.items()}
        elif features is None:
            self.last_features = None
        else:
            self.last_features = {str(i): float(value) for i, value in enumerate(features)}
        return super().assess_action_and_feature_support(
            executed_history, proposed_action, start_rpt_cycle, features=features
        )


class _SupportOnlyModel:
    """Minimal model adapter so this script can exercise the production gate."""

    def predict_stage1_only(self, *_args, **_kwargs):
        return {"predicted_delta_q_obs_ah": -1e-4}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _native(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_native(item) for item in value.tolist()]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _native(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_native(item) for item in value]
    return value


def _feature_vector(features: Mapping[str, float]) -> np.ndarray:
    return _matrix([features])


def _predict_fade(model: ExtraTreesRegressor, features: Mapping[str, float]) -> float:
    prior = float(features["prior_fade_rate"]) * NOMINAL_CAPACITY_AH
    delta = float(model.predict(_feature_vector(features))[0]) - prior
    return max(1e-4, -delta)


def _fit_group_bootstrap_ensemble(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    train_indices: np.ndarray,
    train_cells: Sequence[int],
    params: Mapping[str, Any],
    fold: int,
) -> list[ExtraTreesRegressor]:
    """Fit fixed-size, cell-bootstrap ExtraTrees members within one outer train fold."""
    train_cells = tuple(sorted(int(cell) for cell in train_cells))
    rows_per_cell = Counter(int(groups[index]) for index in train_indices)
    ensemble: list[ExtraTreesRegressor] = []
    rng = np.random.default_rng(ENSEMBLE_SEED + fold)
    for member in range(ENSEMBLE_MEMBERS):
        sampled = rng.choice(train_cells, size=len(train_cells), replace=True)
        multiplicity = Counter(int(cell) for cell in sampled)
        indices = np.asarray(
            [index for index in train_indices if int(groups[index]) in multiplicity], dtype=int
        )
        weights = np.asarray(
            [multiplicity[int(groups[index])] / rows_per_cell[int(groups[index])] for index in indices],
            dtype=np.float64,
        )
        member_params = dict(params)
        member_params["n_jobs"] = 1
        member_params["random_state"] = ENSEMBLE_SEED + 100 * fold + member
        model = ExtraTreesRegressor(**member_params)
        model.fit(x[indices], y[indices], sample_weight=weights)
        ensemble.append(model)
    return ensemble


def _predict_ensemble_fades(
    ensemble: Sequence[ExtraTreesRegressor], features: Mapping[str, float]
) -> np.ndarray:
    prior = float(features["prior_fade_rate"]) * NOMINAL_CAPACITY_AH
    x = _feature_vector(features)
    return np.asarray(
        [max(1e-4, -(float(model.predict(x)[0]) - prior)) for model in ensemble],
        dtype=np.float64,
    )


def _features_match(left: Mapping[str, float] | None, right: Mapping[str, float]) -> bool:
    return (
        left is not None
        and set(left) == set(right)
        and all(np.isclose(float(left[key]), float(right[key]), rtol=0.0, atol=0.0) for key in right)
    )


def _support_parity(
    *,
    domain: _CapturingActionSupportDomain,
    history,
    features: Mapping[str, float],
    start_q_ah: float,
    action: str,
    transition,
) -> dict[str, Any]:
    prefix = tuple(history.executed_protocol_history)
    direct = domain.assess_action_and_feature_support(prefix, action, RPT_START, features=features)
    step = IntervalStepInput(
        current_q_ah=float(start_q_ah),
        action=TwinControlAction(action),
        start_cycle=RPT_START,
        end_cycle=RPT_END,
        step_index=0,
        regime=PropagationRegime.FULLY_OPEN_LOOP_K0,
        executed_actions=prefix,
        prior_fade_ah=float(features["prior_fade_rate"]) * NOMINAL_CAPACITY_AH,
    )
    try:
        prediction = transition(step)
        production = dict(prediction.metadata["action_support"])
        production_eligible = bool(prediction.metadata["decision_eligible"])
    except ActionSupportRejected as exc:
        production = dict(exc.support_diagnostics)
        production_eligible = False
    production_features = domain.last_features
    core_fields_match = all(
        direct.get(key) == production.get(key)
        for key in ("policy", "transition_count", "prefix_count", "prefix_observed")
    )
    feature_match = _features_match(production_features, features)
    if production_eligible != bool(production.get("in_action_support")):
        core_fields_match = False
    return {
        "strict_support": bool(direct.get("policy") == POLICY_OK and direct.get("in_action_support")),
        "policy": direct.get("policy"),
        "transition_count": direct.get("transition_count"),
        "prefix_count": direct.get("prefix_count"),
        "mahalanobis_distance": direct.get("mahalanobis_distance"),
        "mahalanobis_threshold": direct.get("mahalanobis_threshold"),
        "production_decision_eligible": production_eligible,
        "production_policy": production.get("policy"),
        "production_core_fields_match": core_fields_match,
        "production_feature_input_match": feature_match,
    }


def _metrics(rows: Sequence[Mapping[str, Any]], prediction_key: str) -> dict[str, Any]:
    if not rows:
        return {"n": 0, "mae_mAh": None, "rmse_mAh": None, "mean_error_mAh": None,
                "coverage": None, "mean_width_mAh": None, "interval_score_mAh": None}
    actual = np.asarray([float(row["observed_capacity_loss_ah"]) for row in rows])
    prediction = np.asarray([float(row[f"{prediction_key}_predicted_fade_ah"]) for row in rows])
    lower = np.asarray([float(row[f"{prediction_key}_lower_ah"]) for row in rows])
    upper = np.asarray([float(row[f"{prediction_key}_upper_ah"]) for row in rows])
    error = prediction - actual
    alpha = 1.0 - COVERAGE
    interval_score = (upper - lower).copy()
    interval_score += (2.0 / alpha) * np.maximum(lower - actual, 0.0)
    interval_score += (2.0 / alpha) * np.maximum(actual - upper, 0.0)
    return {
        "n": int(len(rows)),
        "mae_mAh": float(np.mean(np.abs(error)) * 1000.0),
        "rmse_mAh": float(np.sqrt(np.mean(error**2)) * 1000.0),
        "mean_error_mAh": float(np.mean(error) * 1000.0),
        "coverage": float(np.mean((actual >= lower) & (actual <= upper))),
        "mean_width_mAh": float(np.mean(upper - lower) * 1000.0),
        "median_width_mAh": float(np.median(upper - lower) * 1000.0),
        "interval_score_mAh": float(np.mean(interval_score) * 1000.0),
        "nominal_coverage": COVERAGE,
    }


def _metrics_by_fold(rows: Sequence[Mapping[str, Any]], prediction_key: str) -> dict[str, Any]:
    return {
        str(fold): _metrics([row for row in rows if row["fold"] == fold], prediction_key)
        for fold in range(1, 6)
    }


def _paired_risk_coverage(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Score both predictors on the same factual cells retained by A2 interval width."""
    if not rows:
        return []
    order = sorted(rows, key=lambda row: (
        float(row["a2_upper_ah"]) - float(row["a2_lower_ah"]), row["cell_id"],
    ))
    pairs = []
    for fraction in (0.50, 0.75, 0.90, 1.0):
        retained = order[:math.ceil(fraction * len(order))]
        pairs.append({
            "target_retention": fraction,
            "retained": len(retained),
            "eligible_denominator": len(order),
            "retained_cell_ids": [row["cell_id"] for row in retained],
            "a1": _metrics(retained, "a0"),
            "a2": _metrics(retained, "a2"),
        })
    return pairs


def _utility(action: str, predicted_fade_ah: float, reward_spec: TwinRewardSpec) -> float:
    return reward_spec.compute(
        action=TwinControlAction(action),
        fade_ah=float(predicted_fade_ah),
        cumulative_uncertainty_ah=0.0,
        reference_capacity_ah=NOMINAL_CAPACITY_AH,
        violation_count=0,
    )


def _write_json_exclusive(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(_native(payload), handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def _write_jsonl_exclusive(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_native(row), ensure_ascii=False, allow_nan=False) + "\n")


def _write_text_exclusive(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def _summary_markdown(report: Mapping[str, Any]) -> str:
    a0 = report["A0_factual_prediction"]
    a1 = report["A1_legacy_fastest_rule"]
    a2 = report["A2_conservative_ensemble"]
    ope = report["OPE_identifiability"]
    old = report["historical_round3_reference"]
    a0_all = a0["all_scored_factual_actions"]
    a0_domain = a0["production_decision_eligible_factual_actions"]
    a2_common = a2["common_factual_support_metrics"]
    return f"""# R4-A 真实数据锚与 OPE 审计

## 结论

- A0/A1/A2 只评估 dev57 的 RPT200→RPT300。57 芯保留在行为账本中；56 芯有可用 RPT200 特征。cell75 的 RPT200→300 实测容量标签和实际动作仍保留，但其 RPT100 曲线因 capacity reset、nonzero capacity start 不可编码，因此无起点特征、无模型预测；旧折号为 fold 2。
- A1 旧最快规则与轮三结果逐芯复算一致。门控与预测诊断不构成新动作的实测收益。
- A2 是模型内保守候选排序。其 ensemble 区间只在实际行为动作的校准残差上校准；将它用于其他支持动作需要跨动作误差可迁移假设，不能视作反事实覆盖保证。
- OPE **HOLD**：实际动作 propensity / 随机分配机制 / 条件可交换性未建立。没有 IPS、DR、FQE、IQL、CQL、策略改进下界，也没有把预测效用当成观察标签。

## A0：事实行为预测

以固定 7D-E v7 Stage1 配方在历史五折中训练，真实 RPT200→300 的 0.1C 容量损失只作 held-out 标签；名义充电时长是 TwinControlAction 注册代理。

- 总分母：{a0['expected_cells']}；标签可用：{a0['label_observed_cells']}；特征/预测：{a0['predicted_cells']}。
- 56 个事实动作预测：MAE {a0_all['mae_mAh']:.3f} mAh，RMSE {a0_all['rmse_mAh']:.3f} mAh，90% 经验覆盖 {a0_all['coverage']:.3f}，均宽 {a0_all['mean_width_mAh']:.3f} mAh，interval score {a0_all['interval_score_mAh']:.3f} mAh。
- 生产支持且 K0 decision-eligible 的事实动作：{a0_domain['n']}，MAE {a0_domain['mae_mAh']:.3f} mAh，覆盖 {a0_domain['coverage']:.3f}，均宽 {a0_domain['mean_width_mAh']:.3f} mAh，interval score {a0_domain['interval_score_mAh']:.3f} mAh。

## A1：轮三旧最快规则复算

- 严格支持 M/D/H：{a1['strict_support_count']}；代理约束数值通过：{a1['proxy_constraint_pass_count']}；支持与代理约束联合可选：{a1['admissible_count']}。
- 选择：{a1['choice_counts']}；至少一个可选 {a1['cells_with_any_choice']}/{a1['decision_denominator']}，三动作共同可选 {a1['common_all_three_cells']}/{a1['decision_denominator']}。
- 事实动作生产资格：{a1['factual_decision_eligible_count']}/{a1['feature_scored_cells']}；生产支持输入/判定与离线对照逐候选相符：{report['production_gate_parity']['matched_candidates']}/{report['production_gate_parity']['candidate_count']}。
- 轮三参考为支持计数 {old['candidate_support_count']}、选择 {old['choice_counts']}、域内事实 MAE {old['observed_path_in_domain']['mae_mah']:.3f} mAh；本轮逐芯 A1 重建匹配。

## A2：折内整芯 ensemble 悲观规则

- 固定每折 {a2['ensemble_members']} 个整芯 bootstrap ExtraTrees 成员；calibration 芯独立于训练芯。90% 缩放 conformal 分位仅由 calibration 芯拟合。
- 保守上界只用于支持动作的容量/SoH 代理约束；utility 复用 TwinRewardSpec 的时间/容量项，不再扣 uncertainty，避免重复惩罚。
- 选择：{a2['choice_counts']}；弃权 {a2['abstention_count']}/{a2['decision_denominator']}；A1/A2 都选择的芯 {a2['common_selected_cells']}，选中动作一致 {a2['same_action_on_common_selected']}。
- 在同一事实支持芯集 `{a2_common['a1']['n']}` 上，A1/A2 的事实预测风险分别为 MAE {a2_common['a1']['mae_mAh']:.3f}/{a2_common['a2']['mae_mAh']:.3f} mAh、90% 覆盖 {a2_common['a1']['coverage']:.3f}/{a2_common['a2']['coverage']:.3f}、均宽 {a2_common['a1']['mean_width_mAh']:.3f}/{a2_common['a2']['mean_width_mAh']:.3f} mAh。
- A2 选中动作的平均 **model-internal** utility 为 {a2['model_internal_utility']['a2_selected_mean'] if a2['model_internal_utility']['a2_selected_mean'] is not None else 'NA'}；仅是代理预测排名，未观察到候选动作的反事实结果。

## OPE 可识别性

- dev57 在 RPT200 的事实动作边际频数：{ope['descriptive_empirical_action_counts']}。按已执行前缀分层的频数仅是观测设计比例，**不是实际 propensity**。
- {ope['observed_prefix_count']} 个已观测前缀中，{ope['prefixes_with_all_three_actions']} 个有 M/D/H 三动作观测；这不证明分配随机或无混杂。
- 缺少已核实的分配随机化/概率、实验顺序日志及条件可交换性依据；单芯仅观察一个事实动作。cell75 的 RPT100 编码缺失涉及状态特征纳入，缺失机制未知。源 Q–V 不包含实际电流/时间，因此 charge time 仍为代理。
- 决定：**{ope['decision']}**；不报告策略收益、改进下界或 OPE 估计值。若要继续 OPE，需要可核对的原始分配机制/概率及可辩护的混杂控制。

## 方法与复现

- 训练/校准/外折严格使用历史 dev57→56 五折；不读取 val/test 或 test48。历史 7D-E v7 超参数作为固定配方复用，相关全 dev 历史选择不等同完全嵌套泛化。
- A2 的模型间差异是折内 bootstrap 分歧 proxy，不是参数后验；事实动作 calibration 对非事实候选动作的迁移是假设，报告中不将它写作真实反事实覆盖。
- Joule 原论文：[Kim et al., *Joule* (2026), DOI 10.1016/j.joule.2026.102343](https://doi.org/10.1016/j.joule.2026.102343)；官方数据页：[Mendeley Data 10.17632/p5vbbytz3x.1](https://data.mendeley.com/datasets/p5vbbytz3x/1)。可访问的文章/数据元数据记载 81 颗 MJ1 与动态使用数据，但未提供本分析可核验的个体随机分配概率。
- 完整逐芯预测、候选判定、来源哈希及命令见 `report.json`；仅含事实动作、前缀、实测容量标签与时间代理的行为账本见 `behavior_dataset.jsonl`。
"""


def evaluate(data_dir: Path, results_dir: Path, legacy_report_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows, groups, targets, anchors, exclusions, protocols = _load_rows(data_dir)
    if len(protocols) != EXPECTED_DEV_CELLS or len(anchors) != EXPECTED_FEATURE_CELLS:
        raise ValueError(
            f"expected dev57 with 56 complete RPT200 anchors, got {len(protocols)} and {len(anchors)}"
        )
    if len(rows) != 170:
        raise ValueError(f"expected 170 grouped interval rows for historical folds, got {len(rows)}")

    split_path = ROOT / "configs/internal/sbi_0p1c_real_split.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if len(split["cell_ids"]["development"]) != EXPECTED_DEV_CELLS:
        raise ValueError("development split changed; refusing to alter the frozen denominator")
    legacy = json.loads(legacy_report_path.read_text(encoding="utf-8"))
    if legacy.get("expected_cells") != EXPECTED_DEV_CELLS or legacy.get("scored_cells") != EXPECTED_FEATURE_CELLS:
        raise ValueError("round-three short-horizon cohort differs from the registered dev57→56 cohort")
    grouped_path = results_dir / "CCCV/issue33_digital_twin/round3/support/grouped_support_domain_diagnosis.json"
    grouped_support = json.loads(grouped_path.read_text(encoding="utf-8"))
    grouped_summary = grouped_support["summary"]

    model_path = results_dir / "CCCV/stage_a_wave7/model_7de_v7_fit/joule_mj1_cccv_interval_model.json"
    fitted = load_cccv_interval_7d_model(model_path)
    params = dict(fitted.stage1_k0_selected_params)
    params["n_jobs"] = 1
    x = _matrix(rows)
    prior = x[:, STAGE1_7DC_FEATURE_NAMES.index("prior_fade_rate")] * NOMINAL_CAPACITY_AH
    train_target = np.asarray(targets, dtype=np.float64) + prior
    guard = TwinSafetyConstraints()
    reward_spec = TwinRewardSpec(uncertainty_penalty_weight=0.0)

    # Reconstruct the same GroupKFold over the exact historical 170-row order.
    folds_by_id: dict[int, dict[str, Any]] = {}
    fold_by_cell: dict[int, int] = {}
    for fold_id, (outer_train, heldout_idx) in enumerate(
        GroupKFold(5).split(x, targets, groups), start=1
    ):
        old_fold = legacy["folds"][fold_id - 1]
        outer_train_cells = set(int(cell) for cell in groups[outer_train])
        outer_test_cells = set(int(cell) for cell in groups[heldout_idx])
        expected_visible_holdout = sorted(outer_test_cells & set(anchors))
        if expected_visible_holdout != old_fold["heldout_cells"]:
            raise ValueError(f"fold {fold_id} heldout anchors no longer match round-three IDs")
        if fold_id in folds_by_id:
            raise AssertionError("duplicate fold id")
        for cell in outer_test_cells:
            if cell in fold_by_cell:
                raise ValueError(f"cell {cell} appears in multiple heldout folds")
            fold_by_cell[cell] = fold_id
        calibration_cells = sorted(outer_train_cells & set(anchors))[::4]
        if calibration_cells != old_fold["calibration_cells"]:
            raise ValueError(f"fold {fold_id} calibration cells differ from historical IDs")
        train_cells = sorted(outer_train_cells - set(calibration_cells))
        if train_cells != old_fold["train_cells"]:
            raise ValueError(f"fold {fold_id} training cells differ from historical IDs")
        folds_by_id[fold_id] = {
            "outer_train_cells": sorted(outer_train_cells),
            "outer_test_cells": sorted(outer_test_cells),
            "heldout_feature_cells": expected_visible_holdout,
            "train_cells": train_cells,
            "calibration_cells": calibration_cells,
            "historical_calibration_half_width_ah": old_fold["calibration_half_width_ah"],
        }
    if set(fold_by_cell) != set(protocols):
        raise ValueError("reconstructed folds do not cover all 57 development cells")
    legacy_row_folds = {int(row["cell_id"]): int(row["fold"]) for row in legacy["rows"]}
    if any(fold_by_cell[cell] != fold for cell, fold in legacy_row_folds.items()):
        raise ValueError("cell fold IDs differ from round-three short_horizon.json")

    if len(exclusions) != 1 or exclusions[0]["cell_id"] != 75:
        raise ValueError(f"unexpected feature exclusions: {exclusions}")
    cell75_report_path = data_dir / "LG_MJ1/observations/cell_75/rpt_100/report.json"
    cell75_report = json.loads(cell75_report_path.read_text(encoding="utf-8"))
    if cell75_report.get("status") != "source_curve_not_encodable":
        raise ValueError("cell75 source non-encodability report changed")
    if fold_by_cell[75] != 2:
        raise ValueError(f"cell75 fold assignment changed: expected fold 2, got {fold_by_cell[75]}")

    capacities: dict[int, tuple[float | None, float | None]] = {}
    behavior_rows: list[dict[str, Any]] = []
    for cell in sorted(protocols):
        q200 = _read_observed_capacity(data_dir / "LG_MJ1/observations", cell_id=cell, rpt_cycle=RPT_START)
        q300 = _read_observed_capacity(data_dir / "LG_MJ1/observations", cell_id=cell, rpt_cycle=RPT_END)
        capacities[cell] = (q200, q300)
        action = protocols[cell][RPT_START // 100]
        observed_loss = None if q200 is None or q300 is None else float(q200 - q300)
        behavior_rows.append({
            "cell_id": int(cell),
            "outer_fold": int(fold_by_cell[cell]),
            "decision_cycle": RPT_START,
            "target_cycle": RPT_END,
            "executed_prefix_before_action": "".join(protocols[cell][:RPT_START // 100]),
            "observed_factual_action": action,
            "observed_capacity_rpt200_ah": q200,
            "observed_capacity_rpt300_ah": q300,
            "observed_capacity_loss_ah_label_only": observed_loss,
            "label_role": "observed_0p1c_rpt_capacity_outcome_not_a_feature_or_counterfactual",
            "nominal_charge_time_proxy_min": TwinControlAction(action).nominal_charge_time_proxy_min,
            "charge_time_is_measured": False,
            "actual_action_propensity": None,
            "actual_action_propensity_status": "unknown_not_inferred_from_empirical_frequency",
            "feature_eligible": cell in anchors,
            "feature_exclusion": (
                {
                    "missing_encoded_capacity_cycles": [100],
                    "quality_notes": cell75_report.get("quality_notes", []),
                    "status": cell75_report.get("status"),
                    "error": cell75_report.get("error"),
                } if cell == 75 else None
            ),
        })
    if any(row["observed_capacity_loss_ah_label_only"] is None for row in behavior_rows):
        raise ValueError("an expected dev57 RPT200→300 observed capacity label is missing")

    action_counts = Counter(protocols[cell][RPT_START // 100] for cell in protocols)
    prefix_action_counts: dict[str, Counter] = defaultdict(Counter)
    for cell, history in protocols.items():
        prefix_action_counts["".join(history[:RPT_START // 100])][history[RPT_START // 100]] += 1

    legacy_rows_by_cell = {int(row["cell_id"]): row for row in legacy["rows"]}
    factual_rows: list[dict[str, Any]] = []
    fold_summaries: list[dict[str, Any]] = []
    support_parity_matches = 0
    support_parity_count = 0
    a1_support_counts = Counter()
    a1_proxy_counts = Counter()
    a1_admissible_counts = Counter()
    a2_support_counts = Counter()
    a2_proxy_counts = Counter()
    a2_admissible_counts = Counter()
    a1_choice_counts = Counter()
    a2_choice_counts = Counter()
    a1_common_cells: list[int] = []
    a1_any_cells: list[int] = []
    a2_common_cells: list[int] = []
    a2_any_cells: list[int] = []
    factual_eligible_count = 0

    for fold_id, fold in folds_by_id.items():
        train_cells = fold["train_cells"]
        calibration_cells = fold["calibration_cells"]
        train_indices = np.asarray(
            [index for index, cell in enumerate(groups) if int(cell) in set(train_cells)], dtype=int
        )
        if not len(train_indices):
            raise ValueError(f"fold {fold_id} has no training rows")
        model = ExtraTreesRegressor(**params)
        model.fit(x[train_indices], train_target[train_indices])
        ensemble = _fit_group_bootstrap_ensemble(
            x, train_target, groups, train_indices, train_cells, params, fold_id
        )

        calibration_a1: list[float] = []
        calibration_a2: list[float] = []
        for cell in calibration_cells:
            history, q_start, q_end, action = anchors[cell]
            features = compute_cccv_7dc_start_features_from_history(
                history, start_rpt_cycle=RPT_START, proposed_protocol_code=action
            )
            actual_loss = float(q_start - q_end)
            single_fade = _predict_fade(model, features)
            member_fades = _predict_ensemble_fades(ensemble, features)
            member_mean = float(np.mean(member_fades))
            member_sd = float(np.std(member_fades, ddof=1))
            calibration_a1.append(abs(actual_loss - single_fade))
            calibration_a2.append(
                abs(actual_loss - member_mean) / max(member_sd, ENSEMBLE_SCALE_FLOOR_AH)
            )
        radius_a1 = split_conformal_order_statistic(calibration_a1, COVERAGE)
        scale_quantile_a2 = split_conformal_order_statistic(calibration_a2, COVERAGE)

        detector = MahalanobisOODDetector.fit(
            [rows[index] for index in train_indices], feature_names=STAGE1_7DC_FEATURE_NAMES
        )
        domain = _CapturingActionSupportDomain.from_histories(
            [protocols[cell] for cell in train_cells], ood_detector=detector
        )
        fold_test_cells = fold["heldout_feature_cells"]
        for cell in fold_test_cells:
            history, q_start, q_end, actual_action = anchors[cell]
            transition = make_frozen_7de_transition(
                model=_SupportOnlyModel(),
                base_history=history,
                base_start_cycle=RPT_START,
                support_domain=domain,
            )
            candidates: dict[str, dict[str, Any]] = {}
            for action in LEGAL_ACTIONS:
                features = compute_cccv_7dc_start_features_from_history(
                    history, start_rpt_cycle=RPT_START, proposed_protocol_code=action
                )
                support = _support_parity(
                    domain=domain,
                    history=history,
                    features=features,
                    start_q_ah=float(q_start),
                    action=action,
                    transition=transition,
                )
                support_parity_count += 1
                support_matches = bool(
                    support["production_core_fields_match"]
                    and support["production_feature_input_match"]
                    and support["strict_support"] == support["production_decision_eligible"]
                )
                support_parity_matches += int(support_matches)
                if not support_matches:
                    raise AssertionError(
                        f"fold {fold_id}, cell {cell}, action {action}: offline and production gates differ"
                    )

                fade_a1 = _predict_fade(model, features)
                lower_a1, upper_a1 = fade_a1 - radius_a1, fade_a1 + radius_a1
                numeric_proxy_pass_a1 = bool(
                    upper_a1 <= guard.max_single_interval_fade_ah
                    and (float(q_start) - upper_a1) / NOMINAL_CAPACITY_AH >= guard.min_soh_lower_bound
                )
                strict_support = support["strict_support"]
                admissible_a1 = strict_support and numeric_proxy_pass_a1
                member_fades = _predict_ensemble_fades(ensemble, features)
                fade_a2 = float(np.mean(member_fades))
                sd_a2 = float(np.std(member_fades, ddof=1))
                scale_a2 = max(sd_a2, ENSEMBLE_SCALE_FLOOR_AH)
                lower_a2 = fade_a2 - scale_quantile_a2 * scale_a2
                upper_a2 = fade_a2 + scale_quantile_a2 * scale_a2
                numeric_proxy_pass_a2 = bool(
                    upper_a2 <= guard.max_single_interval_fade_ah
                    and (float(q_start) - upper_a2) / NOMINAL_CAPACITY_AH >= guard.min_soh_lower_bound
                )
                admissible_a2 = strict_support and numeric_proxy_pass_a2
                model_utility = _utility(action, fade_a2, reward_spec) if strict_support else None

                a1_support_counts[action] += int(strict_support)
                a1_proxy_counts[action] += int(numeric_proxy_pass_a1)
                a1_admissible_counts[action] += int(admissible_a1)
                a2_support_counts[action] += int(strict_support)
                a2_proxy_counts[action] += int(numeric_proxy_pass_a2)
                a2_admissible_counts[action] += int(admissible_a2)
                candidates[action] = {
                    "strict_support": support,
                    "proxy_constraints_a1": {
                        "passes_numerical_proxy_limits": numeric_proxy_pass_a1,
                        "upper_fade_within_max_ah": upper_a1 <= guard.max_single_interval_fade_ah,
                        "soh_lower_bound_passes": (
                            (float(q_start) - upper_a1) / NOMINAL_CAPACITY_AH >= guard.min_soh_lower_bound
                        ),
                        "max_single_interval_fade_ah": guard.max_single_interval_fade_ah,
                        "min_soh_lower_bound": guard.min_soh_lower_bound,
                    },
                    "proxy_constraints_a2": {
                        "passes_numerical_proxy_limits": numeric_proxy_pass_a2,
                        "upper_fade_within_max_ah": upper_a2 <= guard.max_single_interval_fade_ah,
                        "soh_lower_bound_passes": (
                            (float(q_start) - upper_a2) / NOMINAL_CAPACITY_AH >= guard.min_soh_lower_bound
                        ),
                        "max_single_interval_fade_ah": guard.max_single_interval_fade_ah,
                        "min_soh_lower_bound": guard.min_soh_lower_bound,
                    },
                    "admissible_for_a1": admissible_a1,
                    "admissible_for_a2": admissible_a2,
                    "prediction_a1": {
                        "predicted_fade_ah": fade_a1,
                        "interval_90_ah": [lower_a1, upper_a1],
                        "interval_width_ah": 2.0 * radius_a1,
                        "nominal_time_proxy_min": TwinControlAction(action).nominal_charge_time_proxy_min,
                    },
                    "prediction_a2": {
                        "ensemble_mean_fade_ah": fade_a2,
                        "ensemble_sd_ah": sd_a2,
                        "interval_scale_ah": scale_a2,
                        "scaled_conformal_q90": scale_quantile_a2,
                        "interval_90_ah": [lower_a2, upper_a2],
                        "interval_width_ah": 2.0 * scale_quantile_a2 * scale_a2,
                        "nominal_time_proxy_min": TwinControlAction(action).nominal_charge_time_proxy_min,
                        "model_internal_utility": model_utility,
                        "utility_is_observed_label": False,
                    },
                }

            available_a1 = [action for action in LEGAL_ACTIONS if candidates[action]["admissible_for_a1"]]
            choice_a1 = min(
                available_a1,
                key=lambda action: (
                    candidates[action]["prediction_a1"]["nominal_time_proxy_min"],
                    candidates[action]["prediction_a1"]["interval_90_ah"][1],
                ),
                default=None,
            )
            available_a2 = [action for action in LEGAL_ACTIONS if candidates[action]["admissible_for_a2"]]
            choice_a2 = max(
                available_a2,
                key=lambda action: (
                    candidates[action]["prediction_a2"]["model_internal_utility"],
                    -candidates[action]["prediction_a2"]["interval_90_ah"][1],
                    -candidates[action]["prediction_a2"]["nominal_time_proxy_min"],
                    -LEGAL_ACTIONS.index(action),
                ),
                default=None,
            )
            if choice_a1 is None:
                a1_choice_counts["abstain"] += 1
            else:
                a1_choice_counts[choice_a1] += 1
                a1_any_cells.append(int(cell))
            if choice_a2 is None:
                a2_choice_counts["abstain"] += 1
            else:
                a2_choice_counts[choice_a2] += 1
                a2_any_cells.append(int(cell))
            if all(candidates[action]["admissible_for_a1"] for action in LEGAL_ACTIONS):
                a1_common_cells.append(int(cell))
            if all(candidates[action]["admissible_for_a2"] for action in LEGAL_ACTIONS):
                a2_common_cells.append(int(cell))

            target_loss = float(q_start - q_end)
            actual = candidates[actual_action]
            actual_support = actual["strict_support"]
            production_eligible = bool(actual_support["production_decision_eligible"])
            factual_eligible_count += int(production_eligible)
            row = {
                "cell_id": int(cell),
                "fold": int(fold_id),
                "as_of_cycle": RPT_START,
                "target_cycle": RPT_END,
                "target_role": "observed_0p1c_rpt_capacity_loss_for_the_factual_action_only",
                "observed_capacity_loss_ah": target_loss,
                "actual_factual_action": actual_action,
                "actual_action_time_proxy_min": TwinControlAction(actual_action).nominal_charge_time_proxy_min,
                "a0_predicted_fade_ah": actual["prediction_a1"]["predicted_fade_ah"],
                "a0_lower_ah": actual["prediction_a1"]["interval_90_ah"][0],
                "a0_upper_ah": actual["prediction_a1"]["interval_90_ah"][1],
                "a2_predicted_fade_ah": actual["prediction_a2"]["ensemble_mean_fade_ah"],
                "a2_lower_ah": actual["prediction_a2"]["interval_90_ah"][0],
                "a2_upper_ah": actual["prediction_a2"]["interval_90_ah"][1],
                "a0_signed_error_ah": actual["prediction_a1"]["predicted_fade_ah"] - target_loss,
                "a2_signed_error_ah": actual["prediction_a2"]["ensemble_mean_fade_ah"] - target_loss,
                "factual_qualification": {
                    "strict_action_support": actual_support["strict_support"],
                    "production_decision_eligible_k0": production_eligible,
                    "a1_proxy_constraints_pass": actual["proxy_constraints_a1"]["passes_numerical_proxy_limits"],
                    "a1_admissible": actual["admissible_for_a1"],
                    "a2_proxy_constraints_pass": actual["proxy_constraints_a2"]["passes_numerical_proxy_limits"],
                    "a2_admissible": actual["admissible_for_a2"],
                    "production_policy": actual_support["production_policy"],
                },
                "a1_choice": choice_a1,
                "a2_choice": choice_a2,
                "candidates": candidates,
            }
            factual_rows.append(row)

            # Preserve the existing A1 rule and compare its predictions to the archived row.
            old = legacy_rows_by_cell[cell]
            if int(old["fold"]) != fold_id or old["choice"] != choice_a1:
                raise AssertionError(f"A1 choice/fold mismatch with round-three row for cell {cell}")
            if old["actual_action"] != actual_action:
                raise AssertionError(f"A1 factual action mismatch for cell {cell}")
            if not np.isclose(old["observed_fade_ah"], target_loss, rtol=0.0, atol=1e-12):
                raise AssertionError(f"A1 observed capacity loss mismatch for cell {cell}")
            if not np.isclose(
                old["observed_action_error_ah"], row["a0_signed_error_ah"], rtol=0.0, atol=1e-12
            ):
                raise AssertionError(f"A1 factual prediction mismatch for cell {cell}")
            for action in LEGAL_ACTIONS:
                old_candidate = old["candidates"][action]
                new_candidate = candidates[action]
                if old_candidate["supported"] != new_candidate["strict_support"]["strict_support"]:
                    raise AssertionError(f"A1 support mismatch for cell {cell}, action {action}")
                if old_candidate["proxy_constraints_pass"] != new_candidate["admissible_for_a1"]:
                    raise AssertionError(f"A1 proxy/admissibility mismatch for cell {cell}, action {action}")
                if not np.isclose(
                    old_candidate["diagnostic_fade_ah"],
                    new_candidate["prediction_a1"]["predicted_fade_ah"],
                    rtol=0.0,
                    atol=1e-12,
                ):
                    raise AssertionError(f"A1 prediction mismatch for cell {cell}, action {action}")
                old_interval = old_candidate["interval_fade_ah"]
                new_interval = new_candidate["prediction_a1"]["interval_90_ah"]
                if old_interval is not None and not np.allclose(
                    old_interval, new_interval, rtol=0.0, atol=1e-12
                ):
                    raise AssertionError(f"A1 interval mismatch for cell {cell}, action {action}")
        fold_summaries.append({
            "fold": int(fold_id),
            "train_cells": train_cells,
            "calibration_cells": calibration_cells,
            "heldout_cells": fold_test_cells,
            "heldout_group_cells_including_feature_exclusions": fold["outer_test_cells"],
            "cell75_in_fold": 75 in fold["outer_test_cells"],
            "training_interval_rows": int(len(train_indices)),
            "a1_calibration_cells": int(len(calibration_a1)),
            "a2_calibration_cells": int(len(calibration_a2)),
            "a1_radius_90_ah": float(radius_a1),
            "a2_scaled_q90": float(scale_quantile_a2),
            "historical_a1_radius_90_ah": float(fold["historical_calibration_half_width_ah"]),
        })

    if support_parity_matches != support_parity_count or support_parity_count != EXPECTED_FEATURE_CELLS * len(LEGAL_ACTIONS):
        raise AssertionError("production support parity was not established for all RPT200 candidate actions")

    # RPT200→300 labels exist for cell75, although its missing RPT100 feature bars prediction.
    assert len(behavior_rows) == EXPECTED_DEV_CELLS
    assert len(factual_rows) == EXPECTED_FEATURE_CELLS
    assert len({row["cell_id"] for row in factual_rows}) == EXPECTED_FEATURE_CELLS
    a0_all = _metrics(factual_rows, "a0")
    a2_all = _metrics(factual_rows, "a2")
    common_factual_support = [
        row for row in factual_rows if row["factual_qualification"]["production_decision_eligible_k0"]
    ]
    a0_common = _metrics(common_factual_support, "a0")
    a2_common = _metrics(common_factual_support, "a2")
    legacy_domain_rows = [
        row for row in factual_rows if row["factual_qualification"]["strict_action_support"]
    ]
    if len(legacy_domain_rows) != legacy["observed_path_in_domain"]["scored_cells"]:
        raise AssertionError("current factual support denominator differs from historical A1")
    if not np.isclose(
        a0_common["mae_mAh"], legacy["observed_path_in_domain"]["mae_mah"],
        rtol=0.0, atol=1e-9,
    ):
        raise AssertionError(
            f"A1 in-domain factual MAE differs from round-three record: "
            f"new={a0_common['mae_mAh']}, old={legacy['observed_path_in_domain']['mae_mah']}"
        )

    a1_choice_counts["abstain"] += 0
    a2_choice_counts["abstain"] += 0
    common_selected = [row for row in factual_rows if row["a1_choice"] and row["a2_choice"]]
    a1_selected_utilities: list[float] = []
    a2_selected_utilities: list[float] = []
    for row in factual_rows:
        if row["a1_choice"]:
            a1_selected_utilities.append(
                float(row["candidates"][row["a1_choice"]]["prediction_a2"]["model_internal_utility"])
            )
        if row["a2_choice"]:
            a2_selected_utilities.append(
                float(row["candidates"][row["a2_choice"]]["prediction_a2"]["model_internal_utility"])
            )

    grouped_factual_prefix = grouped_summary["factual_full_prefix_support_by_rpt"]
    prefix_table: list[dict[str, Any]] = []
    for prefix in sorted(prefix_action_counts):
        counts = prefix_action_counts[prefix]
        total = sum(counts.values())
        prefix_table.append({
            "executed_prefix_before_action": prefix,
            "n_cells": int(total),
            "observed_action_counts": {action: int(counts.get(action, 0)) for action in LEGAL_ACTIONS},
            "observed_fractions_descriptive_only": {
                action: float(counts.get(action, 0) / total) for action in LEGAL_ACTIONS
            },
            "fraction_is_actual_propensity": False,
        })
    grouped_support_reference = {
        "artifact": str(grouped_path),
        "artifact_sha256": _sha256(grouped_path),
        "scope": grouped_support.get("scope"),
        "expected_cells": grouped_support.get("expected_cells"),
        "scored_cells": grouped_support.get("scored_cells"),
        "factual_full_prefix_support_by_rpt": grouped_factual_prefix,
        "single_sample_prefix_count": grouped_summary["single_sample_prefix_inventory"]["distinct_single_sample_prefixes"],
        "rpt200_joint_one_segment_selectable_paths": grouped_summary["candidate_first_reject"]["joint"]["distinct_candidate_prefixes_by_horizon"]["1"]["selectable_paths"],
        "used_as_historical_reference_only": True,
    }

    input_paths = {
        "development_split": split_path,
        "historical_short_horizon": legacy_report_path,
        "grouped_support_reference": grouped_path,
        "wave7_v7_model_recipe": model_path,
        "observation_manifest": data_dir / "LG_MJ1/observations/manifest.json",
        "retention_source": data_dir / "LG_MJ1/raw/retention/Retention.csv",
        "cell75_rpt100_report": cell75_report_path,
    }
    report = {
        "task": "Issue #33 R4-A real-data anchor and OPE identifiability",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": {
            "name": "Joule dev57 RPT200→RPT300",
            "expected_cells": EXPECTED_DEV_CELLS,
            "observed_labels": len(behavior_rows),
            "feature_scored_cells": len(factual_rows),
            "feature_exclusions": exclusions,
            "cell75_fold": int(fold_by_cell[75]),
            "cell75_source_reason": {
                "quality_notes": cell75_report.get("quality_notes", []),
                "status": cell75_report.get("status"),
                "error": cell75_report.get("error"),
            },
            "validation_test_data_used": False,
            "test48_used": False,
        },
        "input_hashes_sha256": {key: _sha256(path) for key, path in input_paths.items()},
        "folds": fold_summaries,
        "model_recipe": {
            "estimator": "ExtraTreesRegressor",
            "parameters": params,
            "parameter_source": str(model_path),
            "parameter_selection_note": (
                "Frozen Wave7 v7 historical Stage1 parameters. The historical recipe was selected on full dev; "
                "this run does not retune on outer heldout labels and is not a fully nested hyperparameter estimate."
            ),
            "prediction_target": "delta_q_obs_ah + prior_fade_ah; report fade=max(0.0001,-predicted_delta)",
        },
        "historical_round3_reference": {
            "artifact": str(legacy_report_path),
            "artifact_sha256": _sha256(legacy_report_path),
            "candidate_support_count": legacy["candidate_support_count"],
            "candidate_admissible_count": legacy["candidate_admissible_count"],
            "choice_counts": legacy["choice_counts"],
            "common_admissible_cells": legacy["common_admissible_cells"],
            "observed_path_in_domain": legacy["observed_path_in_domain"],
            "reproduction": "exact fold/action/point-error match within 1e-12; old interval bounds and choices rechecked",
        },
        "grouped_support_reference": grouped_support_reference,
        "production_gate_parity": {
            "candidate_count": support_parity_count,
            "matched_candidates": support_parity_matches,
            "shared_history_input": "same as_of RPT200 causal history, same executed prefix and proposed action",
            "shared_feature_input": "identical 23 ordered STAGE1_7DC features generated by compute_cccv_7dc_start_features_from_history",
            "shared_fold_support_domain": "training-fold only ActionSupportDomain and Mahalanobis detector",
        },
        "A0_factual_prediction": {
            "expected_cells": EXPECTED_DEV_CELLS,
            "label_observed_cells": len(behavior_rows),
            "predicted_cells": len(factual_rows),
            "label_role": "measured 0.1C RPT capacity loss on the observed factual action only",
            "time_role": "registered nominal M/D/H charge-time proxy, not measured time",
            "all_scored_factual_actions": a0_all,
            "production_decision_eligible_factual_actions": a0_common,
            "per_fold": _metrics_by_fold(factual_rows, "a0"),
            "paired_factual_predictions": [
                {
                    "cell_id": row["cell_id"],
                    "fold": row["fold"],
                    "actual_action": row["actual_factual_action"],
                    "observed_capacity_loss_ah": row["observed_capacity_loss_ah"],
                    "predicted_capacity_loss_ah": row["a0_predicted_fade_ah"],
                    "signed_error_mah": row["a0_signed_error_ah"] * 1000.0,
                    "production_decision_eligible": row["factual_qualification"]["production_decision_eligible_k0"],
                }
                for row in factual_rows
            ],
        },
        "A1_A2_candidate_diagnostics": factual_rows,
        "A1_legacy_fastest_rule": {
            "rule": "among strict-support actions passing the nominal 90% fade/SoH proxy constraints, choose minimum nominal time; tie-break on upper fade bound",
            "strict_support_count": {a: int(a1_support_counts[a]) for a in LEGAL_ACTIONS},
            "proxy_constraint_pass_count": {a: int(a1_proxy_counts[a]) for a in LEGAL_ACTIONS},
            "admissible_count": {a: int(a1_admissible_counts[a]) for a in LEGAL_ACTIONS},
            "choice_counts": {**{a: int(a1_choice_counts[a]) for a in LEGAL_ACTIONS}, "abstain": int(a1_choice_counts["abstain"])},
            "cells_with_any_choice": len(a1_any_cells),
            "decision_denominator": EXPECTED_FEATURE_CELLS,
            "common_all_three_cells": len(a1_common_cells),
            "common_all_three_cell_ids": a1_common_cells,
            "factual_decision_eligible_count": factual_eligible_count,
            "feature_scored_cells": EXPECTED_FEATURE_CELLS,
            "legacy_match": True,
        },
        "A2_conservative_ensemble": {
            "ensemble_members": ENSEMBLE_MEMBERS,
            "resampling": "outer-training cells bootstrap with replacement; each selected cell has equal total sample weight across its available interval rows",
            "bootstrap_seed_base": ENSEMBLE_SEED,
            "independent_calibration": "same historical calibration cells, excluded from every ensemble fit and support detector fit",
            "calibration": {
                "nominal_coverage": COVERAGE,
                "nonconformity": "abs(factual observed loss - ensemble mean predicted loss) / max(ensemble SD, 1e-6 Ah)",
                "calibration_domain": "actual behavior actions only",
            },
            "conservative_rule": {
                "eligible": "strict production support AND upper end of calibrated ensemble interval passes TwinSafetyConstraints proxy limits",
                "selection": "max TwinRewardSpec time/capacity utility; deterministic tie-break by lower upper-fade then nominal time",
                "charge_speed_weight": reward_spec.charge_speed_weight,
                "fade_penalty_weight": reward_spec.fade_penalty_weight,
                "uncertainty_penalty_weight": 0.0,
                "uncertainty_handling": "calibrated upper bound enters constraints once; no additional uncertainty penalty",
                "nominal_charge_times_min": {a: TwinControlAction(a).nominal_charge_time_proxy_min for a in LEGAL_ACTIONS},
            },
            "strict_support_count": {a: int(a2_support_counts[a]) for a in LEGAL_ACTIONS},
            "proxy_constraint_pass_count": {a: int(a2_proxy_counts[a]) for a in LEGAL_ACTIONS},
            "admissible_count": {a: int(a2_admissible_counts[a]) for a in LEGAL_ACTIONS},
            "choice_counts": {**{a: int(a2_choice_counts[a]) for a in LEGAL_ACTIONS}, "abstain": int(a2_choice_counts["abstain"])},
            "abstention_count": int(a2_choice_counts["abstain"]),
            "decision_denominator": EXPECTED_FEATURE_CELLS,
            "cells_with_any_choice": len(a2_any_cells),
            "common_all_three_cells": len(a2_common_cells),
            "common_selected_cells": len(common_selected),
            "same_action_on_common_selected": sum(row["a1_choice"] == row["a2_choice"] for row in common_selected),
            "model_internal_utility": {
                "a1_selected_mean": float(np.mean(a1_selected_utilities)) if a1_selected_utilities else None,
                "a2_selected_mean": float(np.mean(a2_selected_utilities)) if a2_selected_utilities else None,
                "a2_selected_by_cell": [
                    {"cell_id": row["cell_id"], "action": row["a2_choice"],
                     "utility": row["candidates"][row["a2_choice"]]["prediction_a2"]["model_internal_utility"]}
                    for row in factual_rows if row["a2_choice"]
                ],
                "observed_label": False,
            },
            "all_scored_factual_actions": a2_all,
            "common_factual_support_metrics": {"a1": a0_common, "a2": a2_common},
            "paired_risk_coverage": {
                "ranking": "A2 held-out interval width ascending, then cell_id; factual outcomes do not enter ranking",
                "scope": "common factual support; fixed retention levels are diagnostics",
                "points": _paired_risk_coverage(common_factual_support),
            },
            "per_fold": _metrics_by_fold(factual_rows, "a2"),
            "assumptions_and_limits": [
                "ensemble SD is a cell-bootstrap model-disagreement proxy, not a posterior or guaranteed epistemic interval",
                "calibration uses only actual behavior actions; transfer of calibration to alternative actions is unverified",
                "predicted utility is model-internal and is never inserted into the factual behavior label",
                "nominal charge time is a proxy because the source contains no measured charge-time/current/step sequence",
            ],
        },
        "OPE_identifiability": {
            "decision": "HOLD",
            "causal_policy_value_identified": False,
            "actual_action_propensity": "unknown",
            "randomized_assignment_documented": "unverified in the article/data metadata and released records inspected",
            "original_design_context": "the Joule paper and official dataset describe 81 MJ1 dynamic-use sequences; no individual assignment probability or randomization record was available in inspected metadata/data",
            "mechanism_sources_checked": [
                {
                    "source": "Joule original paper",
                    "doi": "10.1016/j.joule.2026.102343",
                    "url": "https://doi.org/10.1016/j.joule.2026.102343",
                    "result": "identifies study and battery-method context; no per-cell propensity was verifiable from accessible metadata/methods",
                },
                {
                    "source": "official Mendeley dataset record",
                    "doi": "10.17632/p5vbbytz3x.1",
                    "url": "https://data.mendeley.com/datasets/p5vbbytz3x/1",
                    "result": "records 81-cell dataset context and RPT data, without a per-cell randomized assignment probability",
                },
            ],
            "conditional_exchangeability": "not established; cell-level heterogeneity and testing/order factors may remain confounded",
            "one_factual_action_per_cell_interval": True,
            "descriptive_empirical_action_counts": {a: int(action_counts.get(a, 0)) for a in LEGAL_ACTIONS},
            "observed_prefix_count": len(prefix_table),
            "prefixes_with_all_three_actions": sum(
                all(item["observed_action_counts"][a] > 0 for a in LEGAL_ACTIONS) for item in prefix_table
            ),
            "prefix_action_counts_descriptive_not_propensity": prefix_table,
            "overlap_reference": grouped_support_reference,
            "missingness": {
                "expected_development_cells": EXPECTED_DEV_CELLS,
                "observed_rpt200_to_300_labels": len(behavior_rows),
                "feature_complete_cells": EXPECTED_FEATURE_CELLS,
                "cell75_missing_feature_reason": cell75_report.get("error"),
                "cell75_quality_notes": cell75_report.get("quality_notes", []),
                "missingness_mechanism": "unknown; retain 57 denominator and report complete-case feature gate",
            },
            "potential_unmeasured_confounding": [
                "cell-to-cell manufacturing/state differences not fully represented by RPT200 features",
                "protocol assignment/order or chamber/test-run effects not accompanied by an auditable allocation log",
                "the development split and RPT100 encoding exclusion are not evidence of random sampling",
            ],
            "estimators_not_run": ["IPS", "DR", "FQE", "IQL", "CQL"],
            "effective_sample_size": None,
            "policy_improvement_lower_bound": None,
            "hold_reason": "no verifiable behavior propensity/randomization and no defensible ignorability evidence; empirical overlap alone is insufficient",
        },
        "data_boundaries": {
            "source": "Joule LG_MJ1 dev57 only",
            "observed_outcome": "real 0.1C RPT200-to-RPT300 capacity change for factual protocol action",
            "charge_time": "nominal action proxy only; not measured",
            "no_val_test_or_test48": True,
            "no_new_dfn": True,
            "real_cell_counterfactual_outcomes": False,
        },
    }
    return report, behavior_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path,
        default=Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data")),
    )
    parser.add_argument(
        "--results-dir", type=Path,
        default=Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results")),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--legacy-report", type=Path)
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    results_dir = args.results_dir.resolve()
    output_dir = args.output_dir.resolve()
    legacy_report = (
        args.legacy_report.resolve() if args.legacy_report is not None
        else results_dir / "CCCV/issue33_digital_twin/round3/short_horizon.json"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [output_dir / "report.json", output_dir / "behavior_dataset.jsonl", output_dir / "summary.md"]
    if any(path.exists() for path in outputs):
        parser.error("R4-A output exists; choose a new output directory and do not overwrite results")

    report, behavior_rows = evaluate(data_dir, results_dir, legacy_report)
    report["run"] = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "data_dir": str(data_dir),
        "results_dir": str(results_dir),
        "output_dir": str(output_dir),
        "source_git_head": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip(),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
    }
    _write_json_exclusive(outputs[0], report)
    _write_jsonl_exclusive(outputs[1], behavior_rows)
    _write_text_exclusive(outputs[2], _summary_markdown(report))
    print(json.dumps({
        "report": str(outputs[0]),
        "behavior_dataset": str(outputs[1]),
        "summary": str(outputs[2]),
        "A0_all": report["A0_factual_prediction"]["all_scored_factual_actions"],
        "A0_in_domain": report["A0_factual_prediction"]["production_decision_eligible_factual_actions"],
        "A1_choice_counts": report["A1_legacy_fastest_rule"]["choice_counts"],
        "A2_choice_counts": report["A2_conservative_ensemble"]["choice_counts"],
        "OPE": report["OPE_identifiability"]["decision"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
