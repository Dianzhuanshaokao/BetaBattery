"""Action-conditioned degradation prediction wrapper and scientific trajectory metrics.

This module wraps the existing 1D ``D_sei`` ``CCCVInterval7DEModel`` (7D-E v7) with
the two pieces of Issue #33 Track C that do not belong inside the model itself:

1. an *action support domain* plus a *Mahalanobis out-of-distribution detector* that
   fail closed on unobserved actions and on features outside the pure-dev support, and
2. a *tree-scaled split/LOO conformal* uncertainty layer plus the scientific trajectory
   / multi-interval / conformal-coverage evaluation metrics.

The wrapper is deliberately a thin orchestration layer. It does **not** run a DFN
solve and it does **not** infer parameter truth. The single active physical axis is
``log10(D_sei)``; the remaining six 7D coordinates stay frozen at
``BASE_SEVEN_D_LOG10[1:]`` (``second_mechanism_supported=False``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np

from cccv_simulation.twin_observation import ObservationSource, TwinBeliefState, TwinObservationHistory
from identification_7d.cccv_interval_model import (
    CCCVInterval7DEModel,
    PARABOLIC_SEI_Q0_AH_7DE,
)

LEGAL_ACTIONS = ("M", "D", "H")

# --- explicit scientific-limitation declaration for the 7D-E v7 baseline ----------
ACTIVE_PHYSICAL_AXES = ("log10_D_sei",)
FIXED_PHYSICAL_AXES = 6
SECOND_MECHANISM_SUPPORTED = False
PARAMETER_TRUTH_AVAILABLE = False
VERDICT_EMITTED = False

# Reject / fallback policy values.
POLICY_OK = "ok"
POLICY_REJECT_UNOBSERVED_ACTION = "reject_unobserved_action"
POLICY_CONSERVATIVE_FALLBACK = "conservative_fallback_with_inflated_uncertainty"
POLICY_REJECT = "reject"

_TRANSITION_KEY_BY_RPT = {
    100: "RPT100_stage1_to_2",
    200: "RPT200_stage2_to_3",
    300: "RPT300_stage3_to_4",
    400: "RPT400_stage4_to_5",
}


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _as_vector(values: Mapping[str, float] | Sequence[float], names: Sequence[str] | None) -> np.ndarray:
    if isinstance(values, Mapping):
        if not names:
            raise ValueError("named features require the fitted feature names")
        if set(values) != set(names):
            missing = sorted(set(names) - set(values))
            extra = sorted(set(values) - set(names))
            raise ValueError(f"features differ from registered order; missing={missing}, extra={extra}")
        vector = np.asarray([values[name] for name in names], dtype=np.float64)
    else:
        vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise ValueError("feature vector must be a finite 1-D array")
    return vector


def split_conformal_order_statistic(scores: Sequence[float], coverage: float) -> float:
    """Return the finite split-conformal order statistic for these calibration scores."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("calibration scores must be a nonempty finite vector")
    if not 0.0 < coverage < 1.0:
        raise ValueError("nominal coverage must lie strictly in (0, 1)")
    rank = math.ceil((values.size + 1) * coverage)
    if rank > values.size:
        raise ValueError("insufficient calibration scores for a finite interval at this coverage")
    return float(np.partition(values, rank - 1)[rank - 1])


class MahalanobisOODDetector:
    """Regularized-inverse-covariance Mahalanobis outlier detector over dev features.

    Features are standardized internally before the covariance is inverted so the
    detector is scale-invariant across heterogeneous feature ranges (e.g. cycle
    counts versus protocol indicators).
    """

    def __init__(
        self,
        center: np.ndarray,
        scale: np.ndarray,
        inv_cov: np.ndarray,
        threshold: float,
        feature_names: tuple[str, ...] = (),
    ) -> None:
        self.center = np.asarray(center, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.inv_cov = np.asarray(inv_cov, dtype=np.float64)
        self.threshold = float(threshold)
        self.feature_names = tuple(feature_names)

    @classmethod
    def fit(
        cls,
        feature_vectors: Sequence[Mapping[str, float] | Sequence[float]],
        *,
        feature_names: Sequence[str] = (),
        threshold_quantile: float = 0.90,
        regularization: float = 1e-6,
    ) -> "MahalanobisOODDetector":
        """Fit center/scale/inv-covariance and the ``threshold_quantile`` distance threshold."""
        if not 0.0 < threshold_quantile < 1.0:
            raise ValueError("threshold_quantile must lie strictly in (0, 1)")
        if len(feature_vectors) < 2:
            raise ValueError("at least two feature vectors are required to fit the OOD detector")
        names = tuple(feature_names)
        if not names and isinstance(feature_vectors[0], Mapping):
            names = tuple(feature_vectors[0])
        matrix = np.vstack([_as_vector(v, names) for v in feature_vectors])
        center = matrix.mean(axis=0)
        scale = matrix.std(axis=0)
        scale[scale == 0.0] = 1.0
        standardized = (matrix - center) / scale
        covariance = (standardized.T @ standardized) / (standardized.shape[0] - 1)
        covariance = covariance + float(regularization) * np.eye(covariance.shape[0])
        inv_cov = np.linalg.inv(covariance)
        distances = np.sqrt(np.einsum("ij,jk,ik->i", standardized, inv_cov, standardized))
        threshold = float(np.quantile(distances, threshold_quantile))
        return cls(center, scale, inv_cov, threshold, names)

    def score(self, features: Mapping[str, float] | Sequence[float]) -> float:
        """Mahalanobis distance of ``features`` under the fitted dev distribution."""
        vector = _as_vector(features, self.feature_names or None)
        if vector.shape != self.center.shape:
            raise ValueError(
                f"expected {self.center.shape[0]} features, got {vector.shape[0]}"
            )
        standardized = (vector - self.center) / self.scale
        return float(np.sqrt(standardized @ self.inv_cov @ standardized))

    def assess(self, features: Mapping[str, float] | Sequence[float]) -> dict[str, Any]:
        distance = self.score(features)
        return {
            "mahalanobis_distance": distance,
            "mahalanobis_threshold": self.threshold,
            "is_ood": bool(distance > self.threshold),
        }


class ActionSupportDomain:
    """Registered pure-dev action support: legal actions, stage transitions, prefixes, OOD.

    The transition matrices record ``from -> to`` counts per RPT stage boundary. A
    legal action whose transition or required full-prefix evidence is absent is
    treated as unsupported (conservative fallback), while an action code outside
    ``M/D/H`` is hard-rejected without ever touching the nominal assimilation model.
    """

    def __init__(
        self,
        legal_actions: Sequence[str],
        transition_matrices: Mapping[str, Mapping[str, Mapping[str, int]]],
        prefix_support_counts: Mapping[int, Mapping[tuple[str, ...], int]] | None = None,
        ood_detector: MahalanobisOODDetector | None = None,
        reject_multiplier: float = 2.0,
    ) -> None:
        self.legal_actions = tuple(legal_actions)
        if self.legal_actions != LEGAL_ACTIONS:
            raise ValueError("legal actions must be M, D, H in that order")
        normalized: dict[str, dict[str, dict[str, int]]] = {}
        for key, table in transition_matrices.items():
            matrix = table.get("matrix", table) if isinstance(table, Mapping) else table
            normalized[key] = {frm: dict(to) for frm, to in matrix.items()}
        self.transition_matrices = normalized
        self.prefix_support_counts = (
            {int(k): {tuple(p): int(n) for p, n in v.items()} for k, v in prefix_support_counts.items()}
            if prefix_support_counts is not None
            else {}
        )
        # Omitting the table is an explicit transition-only contract. Supplying an
        # empty/partial table requires exact prefix evidence and fails closed when
        # the queried prefix count is unavailable.
        self.prefix_support_required = prefix_support_counts is not None
        self.ood_detector = ood_detector
        self.reject_multiplier = float(reject_multiplier)

    @classmethod
    def from_histories(
        cls,
        histories: Sequence[Sequence[str]],
        *,
        ood_detector: MahalanobisOODDetector | None = None,
        reject_multiplier: float = 2.0,
    ) -> "ActionSupportDomain":
        """Register full transition matrices and prefix support counts from pure-dev histories."""
        matrices: dict[str, dict[str, dict[str, int]]] = {
            key: {f: {t: 0 for t in LEGAL_ACTIONS} for f in LEGAL_ACTIONS}
            for key in _TRANSITION_KEY_BY_RPT.values()
        }
        prefix_counts: dict[int, dict[tuple[str, ...], int]] = {length: {} for length in range(1, 6)}
        for seq in histories:
            codes = tuple(seq)
            if any(code not in LEGAL_ACTIONS for code in codes):
                raise ValueError("registered histories must contain M/D/H codes")
            for length in range(1, min(len(codes), 5) + 1):
                pref = codes[:length]
                prefix_counts[length][pref] = prefix_counts[length].get(pref, 0) + 1
            for rpt, key in _TRANSITION_KEY_BY_RPT.items():
                idx = rpt // 100
                if idx < len(codes) and idx - 1 >= 0:
                    frm, to = codes[idx - 1], codes[idx]
                    matrices[key][frm][to] += 1
        return cls(LEGAL_ACTIONS, matrices, prefix_counts, ood_detector, reject_multiplier)

    @classmethod
    def from_audit_part1(
        cls,
        part1: Mapping[str, Any],
        *,
        ood_detector: MahalanobisOODDetector | None = None,
        reject_multiplier: float = 2.0,
    ) -> "ActionSupportDomain":
        """Register an offline-audit domain; absent exact prefix counts stay unknown."""
        transitions = part1.get("transitions", {})
        matrices = {
            key: dict(table.get("matrix", {}))
            for key, table in transitions.items()
            if key in _TRANSITION_KEY_BY_RPT.values()
        }
        prefix_counts: dict[int, dict[tuple[str, ...], int]] = {}
        for key, value in (part1.get("prefix_coverage", {}) or {}).items():
            # prefix_coverage keys are "len_1".."len_5" with summary fields, not raw counts,
            # so only numeric prefix-length keys carrying a counts mapping are kept.
            if not str(key).startswith("len_"):
                continue
            counts = value.get("prefix_counts") if isinstance(value, Mapping) else None
            if isinstance(counts, Mapping):
                length = int(str(key).split("_")[1])
                prefix_counts[length] = {tuple(k): int(v) for k, v in counts.items()}
        # Even when the archived audit has only summary coverage, retain the fact
        # that its domain requires full-prefix evidence; missing counts are unknown,
        # not an observed transition-only action.
        return cls(LEGAL_ACTIONS, matrices, prefix_counts, ood_detector, reject_multiplier)

    def _transition_key(self, start_rpt_cycle: int) -> str | None:
        return _TRANSITION_KEY_BY_RPT.get(start_rpt_cycle)

    def assess_action_and_feature_support(
        self,
        executed_history: Sequence[str],
        proposed_action: str,
        start_rpt_cycle: int,
        features: Mapping[str, float] | Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Assess whether ``proposed_action`` is supported for ``executed_history`` @ ``start_rpt_cycle``.

        Rules (fail-closed):

        * an action code outside ``{"M", "D", "H"}`` -> ``reject_unobserved_action``;
        * a legal action with a zero-sample transition or required full-prefix count ->
          ``conservative_fallback_with_inflated_uncertainty``;
        * a legal, observed transition whose feature Mahalanobis distance exceeds the
          threshold -> ``conservative_fallback_with_inflated_uncertainty``, or ``reject``
          when it exceeds ``reject_multiplier * threshold``.
        """
        history = tuple(executed_history)
        if any(len(code) != 1 or code not in LEGAL_ACTIONS for code in history):
            raise ValueError("executed history must contain single-character M/D/H codes")
        if isinstance(start_rpt_cycle, bool) or not isinstance(start_rpt_cycle, int):
            raise ValueError("start_rpt_cycle must be an integer")

        base = {
            "proposed_action": proposed_action,
            "executed_history": history,
            "start_rpt_cycle": int(start_rpt_cycle),
            "action_known": proposed_action in LEGAL_ACTIONS,
            "transition_observed": None,
            "transition_count": None,
            "mahalanobis_distance": None,
            "mahalanobis_threshold": None,
            "feature_support_checked": False,
        }

        # 1) Unknown action code: hard reject, never call the nominal assimilation model.
        if proposed_action not in LEGAL_ACTIONS:
            return {
                **base,
                "in_action_support": False,
                "is_ood": True,
                "policy": POLICY_REJECT_UNOBSERVED_ACTION,
                "reason": (
                    f"proposed action {proposed_action!r} is not an observed nominal M/D/H action; "
                    "refusing to invoke the nominal assimilation model on an unobserved action"
                ),
            }

        if start_rpt_cycle not in _TRANSITION_KEY_BY_RPT or len(history) != start_rpt_cycle // 100:
            return {
                **base,
                "in_action_support": False,
                "is_ood": True,
                "policy": POLICY_REJECT,
                "reason": "action support requires the complete executed prefix at a registered RPT100–400 start",
            }

        # 2) Legal action: check full prefix and stage transition support.
        transition_key = self._transition_key(start_rpt_cycle)
        from_action = history[-1] if history else None
        transition_count: int | None = None
        if transition_key is not None and from_action is not None:
            table = self.transition_matrices.get(transition_key, {})
            transition_count = int(table.get(from_action, {}).get(proposed_action, 0))

        full_prefix = (*history, proposed_action)
        prefix_count: int | None = None
        if len(full_prefix) in self.prefix_support_counts:
            prefix_count = int(self.prefix_support_counts[len(full_prefix)].get(full_prefix, 0))
        prefix_supported = (
            not self.prefix_support_required
            or (prefix_count is not None and prefix_count > 0)
        )
        action_supported = transition_count != 0 and prefix_supported

        # 3) Feature Mahalanobis OOD.
        mahalanobis: float | None = None
        threshold: float | None = None
        feature_ood = False
        if features is not None and self.ood_detector is not None:
            mahalanobis = self.ood_detector.score(features)
            threshold = self.ood_detector.threshold
            feature_ood = mahalanobis > threshold

        base.update({
            "transition_count": transition_count,
            "transition_observed": None if transition_count is None else transition_count > 0,
            "prefix_count": prefix_count,
            "prefix_observed": None if prefix_count is None else prefix_count > 0,
            "mahalanobis_distance": mahalanobis,
            "mahalanobis_threshold": threshold,
            "feature_support_checked": mahalanobis is not None,
        })

        if self.ood_detector is not None and features is None:
            return {
                **base,
                "in_action_support": action_supported,
                "is_ood": True,
                "policy": POLICY_REJECT,
                "reason": "fitted feature support requires a feature vector",
            }

        if feature_ood and mahalanobis is not None and threshold is not None:
            if mahalanobis > self.reject_multiplier * threshold:
                return {
                    **base,
                    "in_action_support": action_supported,
                    "is_ood": True,
                    "policy": POLICY_REJECT,
                    "reason": (
                        f"feature Mahalanobis distance {mahalanobis:.3f} exceeds "
                        f"{self.reject_multiplier:g}x the dev threshold {threshold:.3f}"
                    ),
                }
            return {
                **base,
                "in_action_support": action_supported,
                "is_ood": True,
                "policy": POLICY_CONSERVATIVE_FALLBACK,
                "reason": (
                    f"feature Mahalanobis distance {mahalanobis:.3f} exceeds dev threshold {threshold:.3f}"
                ),
            }

        if transition_count == 0:
            return {
                **base,
                "in_action_support": False,
                "is_ood": True,
                "policy": POLICY_CONSERVATIVE_FALLBACK,
                "reason": (
                    f"transition {from_action}->{proposed_action} @ {transition_key} has zero dev samples; "
                    "falling back with inflated uncertainty"
                ),
            }

        if self.prefix_support_required and prefix_count is None:
            return {
                **base,
                "in_action_support": False,
                "is_ood": True,
                "policy": POLICY_CONSERVATIVE_FALLBACK,
                "reason": (
                    f"full-prefix support count for {''.join(full_prefix)} @ RPT{start_rpt_cycle} "
                    "is unavailable; falling back with inflated uncertainty"
                ),
            }

        if prefix_count == 0:
            return {
                **base,
                "in_action_support": False,
                "is_ood": True,
                "policy": POLICY_CONSERVATIVE_FALLBACK,
                "reason": (
                    f"full prefix {''.join(history)}->{proposed_action} @ RPT{start_rpt_cycle} "
                    "has zero dev samples; falling back with inflated uncertainty"
                ),
            }

        return {
            **base,
            "in_action_support": True,
            "is_ood": False,
            "policy": POLICY_OK,
            "reason": ("action and features are within the registered dev support"
                       if mahalanobis is not None else "action is supported; feature support is uncalibrated"),
        }


@dataclass
class TreeScaledConformalCalibration:
    """Interval-level split-conformal calibration with a separately fitted scale.

    The nonconformity score is ``|residual| / local_scale`` where ``local_scale`` is
    the per-sample standard deviation of the individual tree predictions (a cheap
    heteroscedasticity proxy). Calibration quantiles ``q_80``/``q_90`` are frozen at
    fit time; prediction returns ``point ± q * local_scale``. Callers must also
    hold evaluation cells out of both fitted stages. Repeated intervals within
    each cell do not give an independent score per cell.
    """

    center: np.ndarray = field(compare=False, repr=False)
    scale: np.ndarray = field(compare=False, repr=False)
    trees: list[Any] = field(compare=False, repr=False)
    quantiles: Mapping[float, float]
    scale_floor: float
    ood_inflation_factor: float = 2.0
    feature_names: tuple[str, ...] = ()

    @classmethod
    def fit(
        cls,
        calibration_features: Sequence[Mapping[str, float] | Sequence[float]],
        calibration_residuals_ah: Sequence[float],
        *,
        scale_features: Sequence[Mapping[str, float] | Sequence[float]],
        scale_residuals_ah: Sequence[float],
        scale_cell_ids: Sequence[int],
        calibration_cell_ids: Sequence[int],
        feature_names: Sequence[str] = (),
        nominal_coverages: Sequence[float] = (0.80, 0.90),
        n_estimators: int = 64,
        random_state: int = 0,
        ood_inflation_factor: float = 2.0,
    ) -> "TreeScaledConformalCalibration":
        """Fit the scale on training cells and score held-out calibration cells."""
        from sklearn.ensemble import RandomForestRegressor

        if len(scale_cell_ids) != len(scale_features) or len(calibration_cell_ids) != len(calibration_features):
            raise ValueError("cell identifiers must align with the scale and calibration samples")
        if set(scale_cell_ids) & set(calibration_cell_ids):
            raise ValueError("scale training and calibration require disjoint cells")
        if len(scale_features) < 2 or not len(calibration_features):
            raise ValueError("tree scale needs at least two training samples and nonempty calibration data")
        names = tuple(feature_names)
        if not names and isinstance(scale_features[0], Mapping):
            names = tuple(scale_features[0])
        training = np.vstack([_as_vector(v, names) for v in scale_features])
        calibration = np.vstack([_as_vector(v, names) for v in calibration_features])
        train_residuals = np.asarray(scale_residuals_ah, dtype=np.float64)
        cal_residuals = np.asarray(calibration_residuals_ah, dtype=np.float64)
        if (
            calibration.shape[1] != training.shape[1]
            or train_residuals.shape != (training.shape[0],)
            or cal_residuals.shape != (calibration.shape[0],)
            or not np.isfinite(train_residuals).all()
            or not np.isfinite(cal_residuals).all()
        ):
            raise ValueError("scale and calibration residuals must be finite and align with features")
        center = training.mean(axis=0)
        scale = training.std(axis=0)
        scale[scale == 0.0] = 1.0
        standardized = (training - center) / scale
        forest = RandomForestRegressor(
            n_estimators=int(n_estimators), random_state=int(random_state), n_jobs=1
        ).fit(standardized, train_residuals)
        per_tree = np.column_stack([tree.predict(standardized) for tree in forest.estimators_])
        floor = max(float(np.quantile(per_tree.std(axis=1), 0.25)), np.finfo(float).eps)
        standardized_cal = (calibration - center) / scale
        cal_trees = np.column_stack([tree.predict(standardized_cal) for tree in forest.estimators_])
        scores = np.abs(cal_residuals) / np.maximum(cal_trees.std(axis=1), floor)
        quantiles = {
            float(coverage): split_conformal_order_statistic(scores, float(coverage))
            for coverage in nominal_coverages
        }
        return cls(center, scale, list(forest.estimators_), quantiles, floor, ood_inflation_factor, names)

    def local_scale(self, features: Mapping[str, float] | Sequence[float]) -> float:
        vector = _as_vector(features, self.feature_names)
        if vector.shape != self.center.shape:
            raise ValueError(f"expected {self.center.shape[0]} features, got {vector.shape[0]}")
        standardized = (vector - self.center) / self.scale
        per_tree = np.asarray([float(tree.predict(standardized.reshape(1, -1))[0]) for tree in self.trees])
        return float(max(per_tree.std(), self.scale_floor))

    def intervals(
        self,
        point_prediction_ah: float,
        features: Mapping[str, float] | Sequence[float],
        *,
        ood: bool = False,
    ) -> dict[str, float]:
        point = _finite(point_prediction_ah, "point_prediction_ah")
        scale = self.local_scale(features)
        if ood:
            scale = scale * float(self.ood_inflation_factor)
        result: dict[str, float] = {"uncertainty_scale_ah": scale}
        for coverage, quantile in self.quantiles.items():
            key = f"{100 * coverage:g}"
            half = float(quantile) * scale
            result[f"lower_{key}_ah"] = point - half
            result[f"upper_{key}_ah"] = point + half
        return result


class ActionConditionedDegradationPredictor:
    """Action-conditioned wrapper over :class:`CCCVInterval7DEModel`.

    ``horizon_k == 0`` is *autonomous open loop* (counterfactual actions allowed; no
    future observation is read). ``horizon_k in (20, 50)`` is *online real-observation
    assimilation* and requires a real observation from the actually executed action —
    a simulated observation, or a retention value from a different action, is refused.
    """

    active_physical_axes: tuple[str, ...] = ACTIVE_PHYSICAL_AXES
    fixed_physical_axes: int = FIXED_PHYSICAL_AXES
    second_mechanism_supported: bool = SECOND_MECHANISM_SUPPORTED
    parameter_truth_available: bool = PARAMETER_TRUTH_AVAILABLE
    verdict_emitted: bool = VERDICT_EMITTED

    def __init__(
        self,
        model: CCCVInterval7DEModel | None,
        support_domain: ActionSupportDomain,
        conformal: TreeScaledConformalCalibration | None = None,
        *,
        point_predictor: Any | None = None,
    ) -> None:
        self.model = model
        self.support_domain = support_domain
        self.conformal = conformal
        self._point_predictor = point_predictor or self._default_point_predictor
        self.parabolic_sei_q0_ah = float(
            model.parabolic_sei_q0_ah if model is not None else PARABOLIC_SEI_Q0_AH_7DE
        )

    def _default_point_predictor(self, *, stage1_features, stage2_features, m1_e0_ah, horizon_k, online_observation, d_sei_prev_log10) -> float:
        if self.model is None:
            raise ValueError("point prediction requires a wrapped CCCVInterval7DEModel")
        if horizon_k == 0:
            outcome = self.model.predict(
                stage1_features, stage2_features=stage2_features, m1_e0_ah=m1_e0_ah
            )
            return float(outcome["predicted_delta_q_obs_ah"])
        outcome = self.model.update_at_checkpoint(
            stage1_features=stage1_features,
            stage2_features=stage2_features,
            m1_e0_ah=m1_e0_ah,
            q_m1_ah=online_observation["q_m1_ah"],
            q_probe_0_ah=online_observation["q_probe_0_ah"],
            q_probe_k_ah=online_observation["q_probe_k_ah"],
            d_sei_prev_log10=d_sei_prev_log10,
            horizon_k=horizon_k,
            q0_ah=self.parabolic_sei_q0_ah,
        )
        return float(outcome["predicted_delta_q_obs_k_ah"])

    def predict(
        self,
        *,
        stage1_features: Mapping[str, float] | Sequence[float],
        stage2_features: Mapping[str, float] | Sequence[float],
        start_rpt_cycle: int,
        proposed_action: str,
        executed_history: Sequence[str],
        m1_e0_ah: float,
        horizon_k: int = 0,
        online_observation: Mapping[str, Any] | None = None,
        belief_state: TwinBeliefState | None = None,
        observation_history: TwinObservationHistory | None = None,
        execution_history: TwinObservationHistory | None = None,
        d_sei_prev_log10: float | None = None,
        feature_support_vector: Mapping[str, float] | Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Produce an action-conditioned prediction with optional conformal intervals.

        ``point_prediction_ah`` is the predicted 100-cycle 0.1C fade ``delta_q_obs``
        (negative for a fade) matching the Stage-1 target of the wrapped 7D-E model.
        """
        if horizon_k not in (0, 20, 50):
            raise ValueError("horizon_k must be 0, 20, or 50")

        regime = "autonomous_open_loop" if horizon_k == 0 else "real_observation_assimilation"

        if regime == "real_observation_assimilation":
            if online_observation is None:
                raise ValueError("online real-observation assimilation requires an online_observation")
            if online_observation.get("require_real_observation", True) is not True:
                raise ValueError("online real-observation assimilation requires require_real_observation=True")
            observed_action = online_observation.get("observed_action")
            if observed_action != proposed_action:
                raise ValueError(
                    "online observation must come from the actually executed action "
                    f"({observed_action!r} != proposed {proposed_action!r}); "
                    "refusing to feed another action's real retention into a counterfactual branch"
                )
            if online_observation.get("observation_source") != ObservationSource.REAL.value:
                raise ValueError(
                    "online real-observation assimilation requires explicit "
                    "observation_source='real_observation'"
                )
            if d_sei_prev_log10 is None:
                raise ValueError("online assimilation requires a starting d_sei_prev_log10")
            if belief_state is None or observation_history is None or execution_history is None:
                raise ValueError("online assimilation requires a trajectory-bound belief, observation and execution history")
            belief_state._validate_native_reference()
            end_cycle = start_rpt_cycle + horizon_k
            if belief_state.current_cycle != end_cycle:
                raise ValueError("online assimilation requires the belief at the assimilation checkpoint")
            current_d_sei = belief_state.d_sei_log10
            if current_d_sei is None and belief_state.seven_d_log10:
                current_d_sei = belief_state.seven_d_log10[0]
            if current_d_sei is not None and float(d_sei_prev_log10) != current_d_sei:
                raise ValueError("starting D_sei differs from the current belief")
            from cccv_simulation.twin_observation import validate_real_observation_window
            from identification_7d.cccv_interval_model import compute_cccv_7de_online_features_from_history

            causal_observation = validate_real_observation_window(
                observation_history,
                cell_id=belief_state.cell_id,
                trajectory_id=belief_state.trajectory_id,
                counterfactual=belief_state.counterfactual,
                start_cycle=start_rpt_cycle,
                end_cycle=end_cycle,
                proposed_action=proposed_action,
                executed_history=execution_history,
            )
            if causal_observation.causal_slice(start_rpt_cycle).executed_protocol_history != tuple(executed_history):
                raise ValueError("statistical action prefix differs from actual execution history")
            stage1_features = compute_cccv_7de_online_features_from_history(
                causal_observation, start_rpt_cycle=start_rpt_cycle,
                proposed_protocol_code=proposed_action, horizon_k=horizon_k,
            )
            # The support query must describe this observed checkpoint, not a supplied proxy.
            feature_support_vector = stage1_features if self.support_domain.ood_detector is not None else None

        ood_report = self.support_domain.assess_action_and_feature_support(
            executed_history, proposed_action, start_rpt_cycle, features=feature_support_vector
        )
        if ood_report["policy"] in (POLICY_REJECT_UNOBSERVED_ACTION, POLICY_REJECT):
            return {
                "point_prediction_ah": None,
                "lower_80_ah": None,
                "upper_80_ah": None,
                "lower_90_ah": None,
                "upper_90_ah": None,
                "uncertainty_scale_ah": None,
                "ood_report": ood_report,
                "assimilation_regime": "rejected" if ood_report["policy"] == POLICY_REJECT else "rejected_unobserved_action",
                "fallback_applied": True,
                "prediction_domain": "rejected",
                "decision_eligible": False,
                "metadata": self.metadata(),
            }

        fallback = ood_report["policy"] == POLICY_CONSERVATIVE_FALLBACK
        if fallback and self.conformal is None:
            return {
                "point_prediction_ah": None,
                "lower_80_ah": None,
                "upper_80_ah": None,
                "lower_90_ah": None,
                "upper_90_ah": None,
                "uncertainty_scale_ah": None,
                "ood_report": ood_report,
                "assimilation_regime": "rejected_no_fallback_calibrator",
                "fallback_applied": True,
                "prediction_domain": "rejected",
                "decision_eligible": False,
                "metadata": self.metadata(),
            }

        point = float(
            self._point_predictor(
                stage1_features=stage1_features,
                stage2_features=stage2_features,
                m1_e0_ah=m1_e0_ah,
                horizon_k=horizon_k,
                online_observation=online_observation,
                d_sei_prev_log10=d_sei_prev_log10,
            )
        )

        intervals: dict[str, float] = {
            "lower_80_ah": None, "upper_80_ah": None,
            "lower_90_ah": None, "upper_90_ah": None,
            "uncertainty_scale_ah": None,
        }
        if self.conformal is not None:
            vector = feature_support_vector if feature_support_vector is not None else stage1_features
            intervals.update(self.conformal.intervals(point, vector, ood=bool(ood_report["is_ood"])))

        return {
            "point_prediction_ah": point,
            **intervals,
            "ood_report": ood_report,
            "assimilation_regime": regime,
            "fallback_applied": fallback,
            "prediction_domain": "out_of_domain_proxy" if fallback else "in_action_support",
            "decision_eligible": not fallback and horizon_k == 0,
            "decision_cycle": start_rpt_cycle,
            "issued_at_cycle": start_rpt_cycle + horizon_k,
            "target_cycle": start_rpt_cycle + 100,
            "metadata": self.metadata(),
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "active_physical_axes": list(self.active_physical_axes),
            "fixed_physical_axes": int(self.fixed_physical_axes),
            "parabolic_sei_q0_ah": self.parabolic_sei_q0_ah,
            "second_mechanism_supported": bool(self.second_mechanism_supported),
            "parameter_truth_available": bool(self.parameter_truth_available),
            "verdict_emitted": bool(self.verdict_emitted),
        }


# --- scientific trajectory / evaluation metrics ------------------------------------


def evaluate_1c_cycle_trajectory(
    cycle_capacities_1c: Mapping[int, float],
    *,
    start_rpt_cycle: int,
    predicted_curve: Mapping[int, float] | None = None,
    include_rpt_jump: bool = True,
) -> dict[str, Any]:
    """Compute normal-aging 1C trajectory metrics over the 100 cycles after an RPT.

    Inputs are 1C retention capacities in **Ah** keyed by cycle number; outputs are
    reported in mAh / mAh-per-cycle / mAh-per-cycle² to match the offline audit.

    The function does **not** require monotonic fade (reversible recovery such as
    ``Q[r+1] > Q[r]`` is accepted and yields a positive ``jump_J_mah``) and does **not**
    fabricate any 0.1C per-cycle supervision labels.
    """
    if isinstance(start_rpt_cycle, bool) or not isinstance(start_rpt_cycle, int) or start_rpt_cycle < 0:
        raise ValueError("start_rpt_cycle must be a nonnegative integer")

    def capacity(cycle: int) -> float:
        if cycle not in cycle_capacities_1c:
            raise ValueError(f"1C retention capacity for cycle {cycle} is required")
        value = _finite(cycle_capacities_1c[cycle], f"1C capacity at cycle {cycle}")
        if value <= 0.0:
            raise ValueError(f"1C capacity at cycle {cycle} must be positive")
        return value

    xs_full = np.arange(1, 101, dtype=np.float64)
    ys_full_mah = np.asarray([capacity(start_rpt_cycle + int(t)) for t in xs_full]) * 1000.0
    xs_post = np.arange(10, 101, dtype=np.float64)
    ys_post_mah = ys_full_mah[9:]

    slope_10_50 = float(np.polyfit(np.arange(10, 51, dtype=np.float64), ys_full_mah[9:50], 1)[0])
    slope_50_100 = float(np.polyfit(np.arange(50, 101, dtype=np.float64), ys_full_mah[49:], 1)[0])
    slope_20_100 = float(np.polyfit(np.arange(20, 101, dtype=np.float64), ys_full_mah[19:], 1)[0])
    accel = slope_50_100 - slope_10_50

    jump_j_mah = (
        (capacity(start_rpt_cycle + 1) - capacity(start_rpt_cycle)) * 1000.0
        if include_rpt_jump and start_rpt_cycle > 0
        else None
    )
    e10_mah = (capacity(start_rpt_cycle + 1) - capacity(start_rpt_cycle + 10)) * 1000.0
    e10_excess_mah = e10_mah - 9.0 * (-slope_20_100)

    diff2 = np.diff(ys_full_mah, 2)
    knee_depth_mah = float(np.min(diff2))

    def fit_rmse(xs: np.ndarray, ys: np.ndarray, degree: int) -> float:
        coef = np.polyfit(xs, ys, degree)
        pred = np.polyval(coef, xs)
        return float(np.sqrt(np.mean((ys - pred) ** 2)))

    def piecewise_rmse(xs: np.ndarray, ys: np.ndarray) -> tuple[float, int]:
        best_rmse = float("inf")
        best_hinge = int(xs[len(xs) // 2])
        for hinge in range(int(xs[0]) + 10, int(xs[-1]) - 9, 5):
            dx = xs - float(hinge)
            design = np.column_stack([np.ones_like(dx), dx, np.maximum(0.0, dx)])
            weights, *_ = np.linalg.lstsq(design, ys, rcond=None)
            rmse = float(np.sqrt(np.mean((design @ weights - ys) ** 2)))
            if rmse < best_rmse:
                best_rmse = rmse
                best_hinge = hinge
        return best_rmse, best_hinge

    lin_full = fit_rmse(xs_full, ys_full_mah, 1)
    quad_full = fit_rmse(xs_full, ys_full_mah, 2)
    pw_full, pw_hinge_full = piecewise_rmse(xs_full, ys_full_mah)
    lin_post = fit_rmse(xs_post, ys_post_mah, 1)
    quad_post = fit_rmse(xs_post, ys_post_mah, 2)
    pw_post, pw_hinge_post = piecewise_rmse(xs_post, ys_post_mah)

    result: dict[str, Any] = {
        "start_rpt_cycle": int(start_rpt_cycle),
        "jump_J_mah": None if jump_j_mah is None else float(jump_j_mah),
        "e10_mah": float(e10_mah),
        "e10_excess_mah": float(e10_excess_mah),
        "slope_10_50_mah_cyc": slope_10_50,
        "slope_50_100_mah_cyc": slope_50_100,
        "accel_mah_cyc": accel,
        "quadratic_curvature_mah_cyc2": float(2.0 * np.polyfit(xs_full, ys_full_mah, 2)[0]),
        "knee_depth_min_d2_mah": knee_depth_mah,
        "linear_rmse_full_mah": lin_full,
        "quadratic_rmse_full_mah": quad_full,
        "piecewise_rmse_full_mah": pw_full,
        "piecewise_hinge_full_cycle": pw_hinge_full,
        "linear_rmse_post10_mah": lin_post,
        "quadratic_rmse_post10_mah": quad_post,
        "piecewise_rmse_post10_mah": pw_post,
        "piecewise_hinge_post10_cycle": pw_hinge_post,
    }

    if predicted_curve is not None:
        predicted = np.asarray(
            [_finite(predicted_curve[start_rpt_cycle + int(t)], f"predicted 1C capacity at cycle {start_rpt_cycle + t}")
             for t in xs_full],
            dtype=np.float64,
        ) * 1000.0
        error = predicted - ys_full_mah
        result["predicted_mae_mah"] = float(np.mean(np.abs(error)))
        result["predicted_rmse_mah"] = float(np.sqrt(np.mean(error ** 2)))

    return result


def evaluate_multi_interval_rollout_errors(
    predicted_by_rpt: Mapping[int, float | Sequence[float]],
    observed_by_rpt: Mapping[int, float | Sequence[float]],
) -> dict[str, Any]:
    """Cumulative multi-interval rollout errors with **no** intermediate-truth correction.

    ``predicted_by_rpt`` / ``observed_by_rpt`` map an RPT node to a scalar or to a
    per-cell sequence of terminal 0.1C capacities in Ah. Errors are accumulated node
    by node (each node's prediction is made from the origin, without re-anchoring on
    the previous node's truth), so the final node's error is the cumulative drift.
    """
    nodes = sorted({int(k) for k in predicted_by_rpt} | {int(k) for k in observed_by_rpt})
    if not nodes:
        raise ValueError("at least one RPT node is required")

    def series(values: Mapping[int, float | Sequence[float]], node: int) -> np.ndarray:
        value = values[node]
        if np.isscalar(value):
            return np.asarray([float(value)], dtype=np.float64)
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            raise ValueError(f"node {node} has an empty value sequence")
        return arr

    per_node: list[dict[str, Any]] = []
    for node in nodes:
        predicted = series(predicted_by_rpt, node)
        observed = series(observed_by_rpt, node)
        if predicted.shape != observed.shape:
            raise ValueError(f"predicted/observed shapes differ at node {node}")
        error = predicted - observed
        per_node.append({
            "node": node,
            "n": int(error.size),
            "mae_ah": float(np.mean(np.abs(error))),
            "rmse_ah": float(np.sqrt(np.mean(error ** 2))),
            "bias_ah": float(np.mean(error)),
            "median_error_ah": float(np.median(error)),
        })

    terminal = per_node[-1]
    terminal_errors = series(predicted_by_rpt, terminal["node"]) - series(observed_by_rpt, terminal["node"])
    return {
        "nodes": nodes,
        "origin": nodes[0],
        "terminal_node": terminal["node"],
        "per_node": per_node,
        "node_mae_ah": float(np.mean([row["mae_ah"] for row in per_node])),
        "node_rmse_ah": float(np.mean([row["rmse_ah"] for row in per_node])),
        "node_bias_ah": float(np.mean([row["bias_ah"] for row in per_node])),
        "terminal_cumulative_error_ah": float(np.mean(terminal_errors)),
        "terminal_mae_ah": terminal["mae_ah"],
        "terminal_rmse_ah": terminal["rmse_ah"],
        "terminal_bias_ah": terminal["bias_ah"],
        "terminal_within_10mah_rate": float(np.mean(np.abs(terminal_errors) < 0.010)),
        "no_intermediate_truth_correction": True,
    }


def evaluate_conformal_coverage(
    y_true: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    *,
    nominal_coverage: float,
    subgroup_mask: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Overall and subgroup (knee/ordinary) empirical coverage plus interval widths."""
    truth = np.asarray(y_true, dtype=np.float64).reshape(-1)
    lo = np.asarray(lower, dtype=np.float64).reshape(-1)
    hi = np.asarray(upper, dtype=np.float64).reshape(-1)
    if not (truth.shape == lo.shape == hi.shape) or truth.size == 0:
        raise ValueError("y_true, lower, upper must be non-empty arrays of equal length")
    if not np.all(np.isfinite(truth)) or not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)):
        raise ValueError("coverage inputs must be finite")
    if not 0.0 < nominal_coverage < 1.0:
        raise ValueError("nominal_coverage must lie strictly in (0, 1)")

    covered = (truth >= lo) & (truth <= hi)
    width = hi - lo

    result: dict[str, Any] = {
        "nominal_coverage": float(nominal_coverage),
        "n": int(truth.size),
        "coverage": float(np.mean(covered)),
        "mean_width_ah": float(np.mean(width)),
        "median_width_ah": float(np.median(width)),
    }
    if subgroup_mask is not None:
        mask = np.asarray(subgroup_mask, dtype=bool).reshape(-1)
        if mask.shape != truth.shape:
            raise ValueError("subgroup_mask must align with y_true")
        knee = mask
        ordinary = ~mask
        if np.any(knee):
            result["coverage_knee"] = float(np.mean(covered[knee]))
            result["n_knee"] = int(np.sum(knee))
            result["mean_width_knee_ah"] = float(np.mean(width[knee]))
        if np.any(ordinary):
            result["coverage_ordinary"] = float(np.mean(covered[ordinary]))
            result["n_ordinary"] = int(np.sum(ordinary))
            result["mean_width_ordinary_ah"] = float(np.mean(width[ordinary]))
    return result


__all__ = [
    "ACTIVE_PHYSICAL_AXES",
    "ActionConditionedDegradationPredictor",
    "ActionSupportDomain",
    "FIXED_PHYSICAL_AXES",
    "LEGAL_ACTIONS",
    "MahalanobisOODDetector",
    "PARAMETER_TRUTH_AVAILABLE",
    "POLICY_CONSERVATIVE_FALLBACK",
    "POLICY_OK",
    "POLICY_REJECT",
    "POLICY_REJECT_UNOBSERVED_ACTION",
    "SECOND_MECHANISM_SUPPORTED",
    "TreeScaledConformalCalibration",
    "VERDICT_EMITTED",
    "evaluate_1c_cycle_trajectory",
    "evaluate_conformal_coverage",
    "evaluate_multi_interval_rollout_errors",
]
