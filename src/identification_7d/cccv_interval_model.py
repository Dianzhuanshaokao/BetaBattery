"""CCCV interval 7D candidate selection from start-only features.

The fitted response is the signed terminal capacity residual in Ah,
``Q_sim - Q_obs``.  The model selects among the fixed 23-point 7D grid; it
does not estimate continuous parameter truth.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from identification_7d.prior import PARAMETER_ORDER, decode_li2025_7d


FEATURE_NAMES = (
    "is_protocol_D",
    "is_protocol_H",
    "start_rpt_cycle",
    "q_start_norm",
    "prior_fade_rate",
    "mean_log10_l_sei_m",
    "accessible_wetted_fraction",
)
FEATURE_COUNT = len(FEATURE_NAMES)
NOMINAL_CAPACITY_AH = 3.5
BASE_SEVEN_D_LOG10 = (-17.60, -4.522879, -7.0, -10.0, -17.525828, -8.40, -25.00)
TUNED_AXES = (0, 1, 5, 6)
# The registered 7D order keeps positive LAM beta_p at index 4 and negative
# LAM beta_n at index 5; the coarse grid varies beta_n, not beta_p.
TUNED_AXIS_NAMES = tuple(PARAMETER_ORDER[index] for index in TUNED_AXES)
TUNED_BOUNDS = {
    0: (-17.75, -17.00),
    1: (-4.522879, -4.282255),
    5: (-9.00, -8.00),
    6: (-25.00, -22.00),
}
DEFAULT_LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
MODEL_FILENAME = "joule_mj1_cccv_interval_model.json"
MODEL_KIND = "joule_mj1_cccv_shared_slope_ridge_v1"


def _candidate_grid() -> tuple[tuple[float, ...], ...]:
    if TUNED_AXIS_NAMES != (
        "sei_lithium_diffusivity",
        "inner_outer_sei_partial_molar_volume",
        "negative_lam_rate",
        "negative_cracking_rate_factor",
    ):
        raise RuntimeError("registered 7D prior axis order changed for the CCCV coarse grid")
    base = tuple(float(value) for value in BASE_SEVEN_D_LOG10)
    bounds = tuple(TUNED_BOUNDS[index] for index in TUNED_AXES)

    def normalized(values: Sequence[float]) -> tuple[float, ...]:
        return tuple(
            round((float(values[index]) - lower) / (upper - lower), 12)
            for index, (lower, upper) in zip(TUNED_AXES, bounds, strict=True)
        )

    def vector(u4: Sequence[float]) -> tuple[float, ...]:
        result = list(base)
        for index, coordinate, (lower, upper) in zip(
            TUNED_AXES, u4, bounds, strict=True
        ):
            result[index] = lower + float(coordinate) * (upper - lower)
        candidate = tuple(float(value) for value in result)
        decode_li2025_7d(candidate)
        return candidate

    points: list[tuple[float, ...]] = []
    seen: set[str] = set()

    def add(u4: Sequence[float]) -> None:
        candidate = vector(u4)
        key = ",".join(format(value, ".12g") for value in candidate)
        if key not in seen:
            seen.add(key)
            points.append(candidate)

    add(normalized(base))
    for axis in range(4):
        for boundary in (0.0, 1.0):
            neighbor = list(normalized(base))
            neighbor[axis] = boundary
            add(neighbor)
    from itertools import product

    for corner in product((0.0, 1.0), repeat=4):
        add(corner)
    if len(points) != 23:
        raise RuntimeError(f"registered coarse 7D grid must contain 23 unique points, got {len(points)}")
    return tuple(points)


CANDIDATE_GRID = _candidate_grid()
CANDIDATE_GRID_SHA256 = hashlib.sha256(
    json.dumps(CANDIDATE_GRID, separators=(",", ":"), ensure_ascii=True).encode("ascii")
).hexdigest()


def extract_cccv_7d_start_features(
    *,
    protocol_code: str,
    start_rpt_cycle: int,
    observed_capacities_ah: Mapping[int | str, float],
    mean_log10_l_sei_m: float,
    accessible_wetted_fraction: float,
) -> dict[str, float]:
    """Extract the seven fixed features from the start RPT and its predecessor.

    The function accepts no end-RPT identity or observation. For an RPT100
    start, the predecessor capacity is unavailable in this dataset and the
    caller must use a later start rather than inventing Q_obs(0).
    """
    if protocol_code not in ("M", "D", "H"):
        raise ValueError("protocol_code must be M, D, or H")
    if isinstance(start_rpt_cycle, bool) or not isinstance(start_rpt_cycle, int):
        raise ValueError("start_rpt_cycle must be an integer")
    if start_rpt_cycle not in (200, 300, 400):
        raise ValueError("start-only fade features require a registered RPT200-400 start")

    def capacity(cycle: int) -> float:
        try:
            value = float(observed_capacities_ah[cycle])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"observed capacity for RPT{cycle} is required") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"observed capacity for RPT{cycle} must be finite and positive")
        return value

    q_start = capacity(start_rpt_cycle)
    q_previous = capacity(start_rpt_cycle - 100)
    sei = float(mean_log10_l_sei_m)
    wetted = float(accessible_wetted_fraction)
    if not math.isfinite(sei):
        raise ValueError("mean_log10_l_sei_m must be finite")
    if not math.isfinite(wetted) or not 0.0 < wetted <= 1.0:
        raise ValueError("accessible_wetted_fraction must lie in (0, 1]")
    features = {
        "is_protocol_D": float(protocol_code == "D"),
        "is_protocol_H": float(protocol_code == "H"),
        "start_rpt_cycle": float(start_rpt_cycle),
        "q_start_norm": q_start / NOMINAL_CAPACITY_AH,
        "prior_fade_rate": (q_previous - q_start) / NOMINAL_CAPACITY_AH,
        "mean_log10_l_sei_m": sei,
        "accessible_wetted_fraction": wetted,
    }
    if tuple(features) != FEATURE_NAMES:
        raise RuntimeError("CCCV feature ordering changed")
    return features


def _feature_vector(features: Mapping[str, float] | Sequence[float]) -> np.ndarray:
    if isinstance(features, Mapping):
        if set(features) != set(FEATURE_NAMES):
            missing = sorted(set(FEATURE_NAMES) - set(features))
            extra = sorted(set(features) - set(FEATURE_NAMES))
            raise ValueError(f"features must match the registered order; missing={missing}, extra={extra}")
        values = [features[name] for name in FEATURE_NAMES]
    else:
        values = features
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (FEATURE_COUNT,) or not np.isfinite(result).all():
        raise ValueError(f"expected {FEATURE_COUNT} finite start features")
    return result


def _normalize_contexts(contexts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not contexts:
        raise ValueError("at least one complete training context is required")
    normalized: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for row in contexts:
        cell_id = row.get("cell_id")
        start_rpt = row.get("start_rpt_cycle", row.get("start_rpt"))
        if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
            raise ValueError("training context cell_id must be a positive integer")
        if isinstance(start_rpt, bool) or not isinstance(start_rpt, int):
            raise ValueError("training context start_rpt_cycle must be an integer")
        key = (cell_id, start_rpt)
        if key in seen:
            raise ValueError(f"duplicate training context {key}")
        seen.add(key)
        raw_features = row.get("features", row.get("start_features"))
        features = _feature_vector(raw_features)
        errors = np.asarray(row.get("errors_ah"), dtype=np.float64)
        if errors.shape != (len(CANDIDATE_GRID),) or not np.isfinite(errors).all():
            raise ValueError(f"context {key} must have 23 finite candidate errors in Ah")
        normalized.append({
            "cell_id": cell_id,
            "start_rpt_cycle": start_rpt,
            "features": features,
            "errors_ah": errors,
        })
    return normalized


def _cell_weights(contexts: Sequence[Mapping[str, Any]]) -> np.ndarray:
    counts: dict[int, int] = {}
    for row in contexts:
        counts[int(row["cell_id"])] = counts.get(int(row["cell_id"]), 0) + 1
    n_cells = len(counts)
    return np.asarray(
        [1.0 / (n_cells * counts[int(row["cell_id"])]) for row in contexts],
        dtype=np.float64,
    )


def _standardize(contexts: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.vstack([row["features"] for row in contexts])
    weights = _cell_weights(contexts)
    center = np.sum(x * weights[:, None], axis=0)
    variance = np.sum(((x - center) ** 2) * weights[:, None], axis=0)
    scale = np.sqrt(variance)
    zero_variance = variance == 0.0
    scale[zero_variance] = 1.0
    standardized = (x - center) / scale
    standardized[:, zero_variance] = 0.0
    return center, scale, standardized


def _fit_coefficients(
    contexts: Sequence[Mapping[str, Any]],
    *,
    regularization: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    center, scale, standardized = _standardize(contexts)
    n_contexts = len(contexts)
    n_candidates = len(CANDIDATE_GRID)
    n_parameters = n_candidates + FEATURE_COUNT
    design = np.zeros((n_contexts * n_candidates, n_parameters), dtype=np.float64)
    targets = np.zeros(n_contexts * n_candidates, dtype=np.float64)
    base_weights = _cell_weights(contexts)
    sample_weights = np.zeros(n_contexts * n_candidates, dtype=np.float64)
    for context_index, row in enumerate(contexts):
        for candidate_index in range(n_candidates):
            sample_index = context_index * n_candidates + candidate_index
            design[sample_index, candidate_index] = 1.0
            design[sample_index, n_candidates:] = standardized[context_index]
            targets[sample_index] = row["errors_ah"][candidate_index]
            sample_weights[sample_index] = base_weights[context_index] / n_candidates
    weighted = design * sample_weights[:, None]
    gram = design.T @ weighted
    rhs = design.T @ (sample_weights * targets)
    gram[n_candidates:, n_candidates:] += float(regularization) * np.eye(FEATURE_COUNT)
    coefficients = np.linalg.solve(gram, rhs)
    return center, scale, coefficients[:n_candidates], coefficients[n_candidates:]


def _predict_residuals(
    features: Mapping[str, float] | Sequence[float],
    *,
    center: np.ndarray,
    scale: np.ndarray,
    intercepts: np.ndarray,
    slopes: np.ndarray,
) -> np.ndarray:
    vector = _feature_vector(features)
    return intercepts + slopes @ ((vector - center) / scale)


def _weighted_cell_mae(
    contexts: Sequence[Mapping[str, Any]],
    predictions: Sequence[np.ndarray],
) -> float:
    by_cell: dict[int, list[float]] = {}
    for row, predicted in zip(contexts, predictions, strict=True):
        by_cell.setdefault(int(row["cell_id"]), []).append(
            float(np.mean(np.abs(predicted - row["errors_ah"])))
        )
    return float(np.mean([np.mean(values) for values in by_cell.values()]))


def _select_regularization(
    contexts: Sequence[Mapping[str, Any]], lambdas: Sequence[float]
) -> tuple[float, list[dict[str, float]]]:
    cell_ids = sorted({int(row["cell_id"]) for row in contexts})
    if len(cell_ids) < 2:
        raise ValueError("cell-group cross-validation requires at least two training cells")
    values = sorted({float(value) for value in lambdas})
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("ridge lambdas must be finite and positive")
    scores: list[dict[str, float]] = []
    for regularization in values:
        heldout_predictions: list[np.ndarray] = []
        heldout_contexts: list[Mapping[str, Any]] = []
        for heldout_cell in cell_ids:
            training = [row for row in contexts if int(row["cell_id"]) != heldout_cell]
            validation = [row for row in contexts if int(row["cell_id"]) == heldout_cell]
            center, scale, intercepts, slopes = _fit_coefficients(
                training, regularization=regularization
            )
            for row in validation:
                heldout_contexts.append(row)
                heldout_predictions.append(
                    _predict_residuals(
                        row["features"], center=center, scale=scale,
                        intercepts=intercepts, slopes=slopes,
                    )
                )
        scores.append({
            "lambda": regularization,
            "cell_weighted_mae_ah": _weighted_cell_mae(heldout_contexts, heldout_predictions),
        })
    selected = min(scores, key=lambda row: (row["cell_weighted_mae_ah"], -row["lambda"]))
    return float(selected["lambda"]), scores


def cross_cell_constant_baseline(
    contexts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    rows = _normalize_contexts(contexts)
    per_cell: dict[int, list[np.ndarray]] = {}
    for row in rows:
        per_cell.setdefault(int(row["cell_id"]), []).append(row["errors_ah"])
    scores = np.mean(
        [
            np.mean([np.abs(error) for error in per_cell[cell_id]], axis=0)
            for cell_id in sorted(per_cell)
        ],
        axis=0,
    )
    selected = int(np.argmin(scores))
    return {
        "candidate_index": selected,
        "seven_d_log10": list(CANDIDATE_GRID[selected]),
        "mean_cell_abs_error_ah_by_candidate": scores.tolist(),
    }


@dataclass(frozen=True)
class CCCVInterval7DModel:
    center: tuple[float, ...]
    scale: tuple[float, ...]
    intercepts_ah: tuple[float, ...]
    slopes_ah: tuple[float, ...]
    regularization: float
    lambda_cv_scores: tuple[Mapping[str, float], ...]
    training_cell_ids: tuple[int, ...]
    training_context_count: int

    @classmethod
    def fit(
        cls,
        contexts: Sequence[Mapping[str, Any]],
        *,
        lambdas: Sequence[float] = DEFAULT_LAMBDAS,
    ) -> "CCCVInterval7DModel":
        rows = _normalize_contexts(contexts)
        selected, scores = _select_regularization(rows, lambdas)
        center, scale, intercepts, slopes = _fit_coefficients(
            rows, regularization=selected
        )
        return cls(
            center=tuple(float(value) for value in center),
            scale=tuple(float(value) for value in scale),
            intercepts_ah=tuple(float(value) for value in intercepts),
            slopes_ah=tuple(float(value) for value in slopes),
            regularization=selected,
            lambda_cv_scores=tuple(scores),
            training_cell_ids=tuple(sorted({int(row["cell_id"]) for row in rows})),
            training_context_count=len(rows),
        )

    def predict(self, features: Mapping[str, float] | Sequence[float]) -> dict[str, Any]:
        residuals = _predict_residuals(
            features,
            center=np.asarray(self.center),
            scale=np.asarray(self.scale),
            intercepts=np.asarray(self.intercepts_ah),
            slopes=np.asarray(self.slopes_ah),
        )
        selected = int(np.argmin(np.abs(residuals)))
        return {
            "predicted_residuals_ah": residuals.tolist(),
            "selected_candidate_index": selected,
            "seven_d_log10": list(CANDIDATE_GRID[selected]),
            "candidate_grid_sha256": CANDIDATE_GRID_SHA256,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "model_kind": MODEL_KIND,
            "feature_order": list(FEATURE_NAMES),
            "seven_d_parameter_order": list(PARAMETER_ORDER),
            "candidate_axis_order": list(TUNED_AXIS_NAMES),
            "candidate_grid": [list(row) for row in CANDIDATE_GRID],
            "candidate_grid_sha256": CANDIDATE_GRID_SHA256,
            "target": "Q_sim_end - Q_obs_end",
            "target_unit": "Ah",
            "standardization": {
                "fit_scope": "training cells only; equal total weight per cell",
                "center": list(self.center),
                "scale": list(self.scale),
                "zero_variance_rule": "centered to zero with scale 1",
            },
            "shared_slope_ridge": {
                "candidate_intercepts_ah": list(self.intercepts_ah),
                "shared_slopes_ah": list(self.slopes_ah),
                "lambda": self.regularization,
                "lambda_cv_scores": [dict(row) for row in self.lambda_cv_scores],
                "lambda_selection": "cell-group CV; minimum equal-cell MAE; ties choose larger lambda",
            },
            "training_cell_ids": list(self.training_cell_ids),
            "training_context_count": self.training_context_count,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return destination

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CCCVInterval7DModel":
        if payload.get("schema_version") != 1 or payload.get("model_kind") != MODEL_KIND:
            raise ValueError("unsupported CCCV interval 7D model schema")
        if tuple(payload.get("feature_order", ())) != FEATURE_NAMES:
            raise ValueError("CCCV interval model feature order differs from the registered order")
        if tuple(payload.get("seven_d_parameter_order", ())) != PARAMETER_ORDER:
            raise ValueError("CCCV interval model 7D parameter order differs from the registered prior")
        if tuple(payload.get("candidate_axis_order", ())) != TUNED_AXIS_NAMES:
            raise ValueError("CCCV interval model candidate axes differ from the registered coarse grid")
        if payload.get("candidate_grid_sha256") != CANDIDATE_GRID_SHA256:
            raise ValueError("CCCV interval model candidate grid hash differs from the registered grid")
        grid = tuple(tuple(float(value) for value in row) for row in payload.get("candidate_grid", ()))
        if grid != CANDIDATE_GRID:
            raise ValueError("CCCV interval model candidate grid differs from the registered grid")
        standardization = payload["standardization"]
        fit = payload["shared_slope_ridge"]
        model = cls(
            center=tuple(float(value) for value in standardization["center"]),
            scale=tuple(float(value) for value in standardization["scale"]),
            intercepts_ah=tuple(float(value) for value in fit["candidate_intercepts_ah"]),
            slopes_ah=tuple(float(value) for value in fit["shared_slopes_ah"]),
            regularization=float(fit["lambda"]),
            lambda_cv_scores=tuple(dict(row) for row in fit["lambda_cv_scores"]),
            training_cell_ids=tuple(int(value) for value in payload["training_cell_ids"]),
            training_context_count=int(payload["training_context_count"]),
        )
        if (
            len(model.center) != FEATURE_COUNT
            or len(model.scale) != FEATURE_COUNT
            or len(model.slopes_ah) != FEATURE_COUNT
            or len(model.intercepts_ah) != len(CANDIDATE_GRID)
            or any(not math.isfinite(value) for value in (*model.center, *model.scale, *model.slopes_ah, *model.intercepts_ah))
            or any(value <= 0.0 for value in model.scale)
        ):
            raise ValueError("CCCV interval model coefficients or scales are invalid")
        return model

    @classmethod
    def load(cls, path: str | Path) -> "CCCVInterval7DModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("CCCV interval 7D model JSON must be an object")
        return cls.from_dict(payload)


def evaluate_loo_folds(
    contexts: Sequence[Mapping[str, Any]],
    *,
    lambdas: Sequence[float] = DEFAULT_LAMBDAS,
) -> dict[str, Any]:
    """Evaluate cell-group leave-one-out predictions against a constant grid choice."""
    rows = _normalize_contexts(contexts)
    cell_ids = sorted({int(row["cell_id"]) for row in rows})
    if len(cell_ids) < 3:
        raise ValueError("leave-one-cell-out evaluation requires at least three cells")
    folds = []
    selected_abs: list[list[float]] = []
    baseline_abs: list[list[float]] = []
    for heldout_cell in cell_ids:
        training = [row for row in rows if int(row["cell_id"]) != heldout_cell]
        validation = [row for row in rows if int(row["cell_id"]) == heldout_cell]
        model = CCCVInterval7DModel.fit(training, lambdas=lambdas)
        baseline = cross_cell_constant_baseline(training)
        validation_contexts = []
        fold_selected_abs = []
        fold_baseline_abs = []
        for row in validation:
            prediction = model.predict(row["features"])
            chosen = int(prediction["selected_candidate_index"])
            baseline_index = int(baseline["candidate_index"])
            chosen_error = float(row["errors_ah"][chosen])
            baseline_error = float(row["errors_ah"][baseline_index])
            fold_selected_abs.append(abs(chosen_error))
            fold_baseline_abs.append(abs(baseline_error))
            validation_contexts.append({
                "start_rpt_cycle": int(row["start_rpt_cycle"]),
                "features": row["features"].tolist(),
                "actual_residuals_ah": row["errors_ah"].tolist(),
                "predicted_residuals_ah": prediction["predicted_residuals_ah"],
                "selected_candidate_index": chosen,
                "selected_seven_d_log10": prediction["seven_d_log10"],
                "selected_actual_error_ah": chosen_error,
                "baseline_candidate_index": baseline_index,
                "baseline_seven_d_log10": baseline["seven_d_log10"],
                "baseline_actual_error_ah": baseline_error,
            })
        selected_abs.append(fold_selected_abs)
        baseline_abs.append(fold_baseline_abs)
        folds.append({
            "heldout_cell_id": heldout_cell,
            "selected_lambda": model.regularization,
            "model_mae_ah": float(np.mean(fold_selected_abs)),
            "constant_baseline_mae_ah": float(np.mean(fold_baseline_abs)),
            "contexts": validation_contexts,
        })
    return {
        "folds": folds,
        "cell_weighted_model_mae_ah": float(np.mean([np.mean(values) for values in selected_abs])),
        "cell_weighted_constant_baseline_mae_ah": float(np.mean([np.mean(values) for values in baseline_abs])),
        "candidate_grid_sha256": CANDIDATE_GRID_SHA256,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


__all__ = [
    "BASE_SEVEN_D_LOG10",
    "CANDIDATE_GRID",
    "CANDIDATE_GRID_SHA256",
    "CCCVInterval7DModel",
    "DEFAULT_LAMBDAS",
    "FEATURE_NAMES",
    "MODEL_FILENAME",
    "cross_cell_constant_baseline",
    "evaluate_loo_folds",
    "extract_cccv_7d_start_features",
]
