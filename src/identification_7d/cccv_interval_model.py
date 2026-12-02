"""CCCV interval 7D candidate selection from start-only features.

The fitted response is the signed terminal capacity residual in Ah,
``Q_sim - Q_obs``.  The model selects among the fixed 23-point 7D grid; it
does not estimate continuous parameter truth.
"""

from __future__ import annotations

from dataclasses import dataclass
import csv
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
MODEL_KIND_7DB = "joule_mj1_cccv_7db_continuous_dsei_v1"
STAGE1_FEATURE_NAMES = FEATURE_NAMES[:5]
STAGE1_FEATURE_COUNT = len(STAGE1_FEATURE_NAMES)
ANCHOR_D_SEI_LOG10 = (-17.75, -17.60, -17.30, -17.00)
SQRT_D_SEI_MIN = 10.0 ** (0.5 * ANCHOR_D_SEI_LOG10[0])
SQRT_D_SEI_MAX = 10.0 ** (0.5 * ANCHOR_D_SEI_LOG10[-1])
STAGE1_GBR_PARAMS = {
    "loss": "absolute_error",
    "n_estimators": 100,
    "max_depth": 3,
    "learning_rate": 0.1,
    "random_state": 0,
}


def _anchor_grid_7db() -> tuple[tuple[float, ...], ...]:
    anchors: list[tuple[float, ...]] = []
    for d_sei in ANCHOR_D_SEI_LOG10:
        candidate = (float(d_sei), *(float(v) for v in BASE_SEVEN_D_LOG10[1:]))
        decode_li2025_7d(candidate)
        anchors.append(candidate)
    return tuple(anchors)


ANCHOR_GRID_7DB = _anchor_grid_7db()
ANCHOR_GRID_7DB_SHA256 = hashlib.sha256(
    json.dumps(ANCHOR_GRID_7DB, separators=(",", ":"), ensure_ascii=True).encode("ascii")
).hexdigest()


def dsei_log10_to_u(d_sei_log10: float) -> float:
    """Normalize sqrt(D_sei) onto [0, 1] over the registered 7D-B anchor span."""
    val = float(d_sei_log10)
    if not math.isfinite(val):
        raise ValueError("d_sei_log10 must be finite")
    return float((10.0 ** (0.5 * val) - SQRT_D_SEI_MIN) / (SQRT_D_SEI_MAX - SQRT_D_SEI_MIN))


def u_to_dsei_log10(u: float) -> float:
    """Map normalized u in [0, 1] back to log10(D_sei)."""
    val = float(u)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"normalized sqrt(D_sei) coordinate u must lie in [0, 1], got {u!r}")
    sqrt_d = SQRT_D_SEI_MIN + val * (SQRT_D_SEI_MAX - SQRT_D_SEI_MIN)
    return float(2.0 * math.log10(sqrt_d))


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


def load_development_experimental_fade_dataset(
    data_dir: str | Path,
    *,
    split_path: str | Path,
    exclude_cell_ids: Sequence[int] = (),
) -> dict[str, Any]:
    """Load strictly causal Stage-1 development fade intervals from observations/ only.

    Reads only ``configs/internal/sbi_0p1c_real_split.json`` (development split)
    and ``data/LG_MJ1/observations/records.csv`` + per-RPT ``report.json``.
    Never accesses ``cleaned/``, DCIR, fresh Q0, validation cells, or test cells.
    """
    obs_dir = Path(data_dir).expanduser().resolve() / "LG_MJ1" / "observations"
    records_path = obs_dir / "records.csv"
    if not records_path.is_file():
        raise FileNotFoundError(f"observations records.csv not found: {records_path}")
    split_payload = json.loads(Path(split_path).expanduser().resolve().read_text(encoding="utf-8"))
    cell_sets = split_payload.get("cell_ids", {})
    dev_cells = sorted(int(v) for v in cell_sets.get("development", []))
    val_cells = set(int(v) for v in cell_sets.get("validation", []))
    test_cells = set(int(v) for v in cell_sets.get("test", []))
    if not dev_cells or (set(dev_cells) & val_cells) or (set(dev_cells) & test_cells):
        raise ValueError("registered split has empty or overlapping development cell ids")
    excluded = {int(v) for v in exclude_cell_ids}
    allowed_cells = [cid for cid in dev_cells if cid not in excluded]
    allowed_set = set(allowed_cells)

    by_cell_rpt: dict[tuple[int, int], dict[str, Any]] = {}
    history_by_cell: dict[int, str] = {}
    with records_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            cid = int(row["cell_id"])
            if cid not in allowed_set:
                continue
            rpt = int(row["nominal_checkpoint_cycles"])
            key = (cid, rpt)
            if key in by_cell_rpt:
                raise ValueError(f"duplicate observations record for {key}")
            by_cell_rpt[key] = row
            member = str(row.get("source_member") or "")
            history = Path(member).parts[0] if member else ""
            if len(history) == 5 and all(code in "MDH" for code in history):
                history_by_cell.setdefault(cid, history)

    def read_obs_capacity(cid: int, rpt: int) -> float | None:
        rec = by_cell_rpt.get((cid, rpt))
        if rec is None or str(rec.get("status") or "") != "encoded_not_inferred":
            return None
        rel = str(rec.get("report") or "")
        if not rel:
            return None
        report_path = obs_dir / rel
        if not report_path.is_file():
            return None
        raw = json.loads(report_path.read_text(encoding="utf-8")).get("endpoint_capacity_ah")
        try:
            cap = float(raw)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(cap) or not (0.0 < cap <= NOMINAL_CAPACITY_AH):
            return None
        return cap

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for cid in allowed_cells:
        history = history_by_cell.get(cid)
        if history is None:
            raise ValueError(f"development cell {cid} lacks a registered 5-stage M/D/H history in observations/records.csv")
        for rpt in (200, 300, 400):
            q_prev = read_obs_capacity(cid, rpt - 100)
            q_start = read_obs_capacity(cid, rpt)
            q_end = read_obs_capacity(cid, rpt + 100)
            if q_prev is None or q_start is None or q_end is None:
                skipped.append({
                    "cell_id": cid,
                    "start_rpt_cycle": rpt,
                    "end_rpt_cycle": rpt + 100,
                    "reason": "missing_or_unencodable_observation_capacity",
                })
                continue
            code = history[rpt // 100]
            if code not in ("M", "D", "H"):
                raise ValueError(f"invalid protocol code {code!r} for cell {cid} @ RPT{rpt}")
            rows.append({
                "cell_id": cid,
                "start_rpt_cycle": rpt,
                "end_rpt_cycle": rpt + 100,
                "protocol_code": code,
                "features_5d": [
                    float(code == "D"),
                    float(code == "H"),
                    float(rpt),
                    q_start / NOMINAL_CAPACITY_AH,
                    (q_prev - q_start) / NOMINAL_CAPACITY_AH,
                ],
                "delta_q_obs_ah": float(q_end - q_start),
            })
    return {
        "rows": rows,
        "cell_ids": sorted({int(r["cell_id"]) for r in rows}),
        "interval_count": len(rows),
        "skipped_intervals": skipped,
        "excluded_cell_ids": sorted(excluded),
        "source": str(records_path),
    }


def _stage1_feature_vector(features: Mapping[str, float] | Sequence[float]) -> np.ndarray:
    if isinstance(features, Mapping):
        missing = [name for name in STAGE1_FEATURE_NAMES if name not in features]
        if missing:
            raise ValueError(f"Stage-1 features missing required keys: {missing}")
        values = [features[name] for name in STAGE1_FEATURE_NAMES]
    else:
        arr = np.asarray(features, dtype=np.float64).reshape(-1)
        if arr.size not in (STAGE1_FEATURE_COUNT, FEATURE_COUNT):
            raise ValueError(
                f"expected {STAGE1_FEATURE_COUNT} or {FEATURE_COUNT} features for Stage-1, got {arr.size}"
            )
        values = arr[:STAGE1_FEATURE_COUNT]
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (STAGE1_FEATURE_COUNT,) or not np.isfinite(result).all():
        raise ValueError(f"expected {STAGE1_FEATURE_COUNT} finite Stage-1 features")
    return result


def _serialize_gbr_l1(estimator: Any) -> dict[str, Any]:
    init_const = float(np.asarray(estimator.init_.constant_, dtype=np.float64).reshape(-1)[0])
    trees: list[dict[str, Any]] = []
    for stage in estimator.estimators_:
        tree = stage[0].tree_
        trees.append({
            "children_left": [int(v) for v in tree.children_left.tolist()],
            "children_right": [int(v) for v in tree.children_right.tolist()],
            "feature": [int(v) for v in tree.feature.tolist()],
            "threshold": [float(v) for v in tree.threshold.tolist()],
            "value": [float(v) for v in tree.value.reshape(-1).tolist()],
        })
    return {
        "estimator_kind": "GradientBoostingRegressor",
        "params": dict(STAGE1_GBR_PARAMS),
        "feature_order": list(STAGE1_FEATURE_NAMES),
        "init_constant_ah": init_const,
        "learning_rate": float(estimator.learning_rate),
        "trees": trees,
    }


def _validate_gbr_l1_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    if payload.get("estimator_kind") != "GradientBoostingRegressor":
        raise ValueError("unsupported Stage-1 estimator_kind")
    if tuple(payload.get("feature_order", ())) != STAGE1_FEATURE_NAMES:
        raise ValueError("Stage-1 GBR feature_order differs from registered order")
    init_c = float(payload["init_constant_ah"])
    lr = float(payload["learning_rate"])
    trees = payload.get("trees")
    if not math.isfinite(init_c) or not math.isfinite(lr) or lr <= 0.0:
        raise ValueError("invalid Stage-1 GBR scalar metadata")
    if not isinstance(trees, list) or not trees:
        raise ValueError("Stage-1 GBR payload must contain at least one tree")
    clean_trees: list[dict[str, Any]] = []
    for tree in trees:
        cl = [int(v) for v in tree["children_left"]]
        cr = [int(v) for v in tree["children_right"]]
        feat = [int(v) for v in tree["feature"]]
        thr = [float(v) for v in tree["threshold"]]
        val = [float(v) for v in tree["value"]]
        n = len(cl)
        if n == 0 or not (len(cr) == len(feat) == len(thr) == len(val) == n):
            raise ValueError("malformed Stage-1 GBR tree array lengths")
        if any(not math.isfinite(v) for v in val):
            raise ValueError("Stage-1 GBR tree contains non-finite leaf values")
        clean_trees.append({
            "children_left": cl,
            "children_right": cr,
            "feature": feat,
            "threshold": thr,
            "value": val,
        })
    return {
        "estimator_kind": "GradientBoostingRegressor",
        "params": dict(payload.get("params", STAGE1_GBR_PARAMS)),
        "feature_order": list(STAGE1_FEATURE_NAMES),
        "init_constant_ah": init_c,
        "learning_rate": lr,
        "trees": clean_trees,
    }


def _predict_gbr_l1_scalar(payload: Mapping[str, Any], x5: np.ndarray) -> float:
    x_f32 = np.asarray(x5, dtype=np.float32)
    total = float(payload["init_constant_ah"])
    lr = float(payload["learning_rate"])
    for tree in payload["trees"]:
        node = 0
        cl = tree["children_left"]
        cr = tree["children_right"]
        feat = tree["feature"]
        thr = tree["threshold"]
        while cl[node] != cr[node]:
            # sklearn DecisionTreeRegressor uses float32 feature comparison <= threshold (float64)
            if float(x_f32[feat[node]]) <= thr[node]:
                node = cl[node]
            else:
                node = cr[node]
        total += lr * float(tree["value"][node])
    return float(total)


def _fit_stage1_gbr_l1(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    from sklearn.ensemble import GradientBoostingRegressor

    if not rows:
        raise ValueError("Stage-1 experimental fade fitting requires at least one interval")
    counts: dict[int, int] = {}
    for row in rows:
        cid = int(row["cell_id"])
        counts[cid] = counts.get(cid, 0) + 1
    n_cells = len(counts)
    X = np.vstack([_stage1_feature_vector(row["features_5d"]) for row in rows])
    y = np.asarray([float(row["delta_q_obs_ah"]) for row in rows], dtype=np.float64)
    if not np.isfinite(y).all():
        raise ValueError("Stage-1 delta_q_obs_ah contains non-finite values")
    weights = np.asarray(
        [1.0 / (n_cells * counts[int(row["cell_id"])]) for row in rows],
        dtype=np.float64,
    )
    estimator = GradientBoostingRegressor(**STAGE1_GBR_PARAMS)
    estimator.fit(X, y, sample_weight=weights)
    return _serialize_gbr_l1(estimator)


def _normalize_stage2_contexts(contexts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not contexts:
        raise ValueError("at least one Stage-2 context is required")
    n_anchors = len(ANCHOR_D_SEI_LOG10)
    normalized: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for row in contexts:
        cell_id = row.get("cell_id")
        start_rpt = row.get("start_rpt_cycle", row.get("start_rpt"))
        if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
            raise ValueError("Stage-2 context cell_id must be a positive integer")
        if isinstance(start_rpt, bool) or not isinstance(start_rpt, int):
            raise ValueError("Stage-2 context start_rpt_cycle must be an integer")
        key = (cell_id, start_rpt)
        if key in seen:
            raise ValueError(f"duplicate Stage-2 context {key}")
        seen.add(key)
        features = _feature_vector(row.get("features", row.get("start_features")))
        delta_q_sim = np.asarray(row.get("delta_q_sim_ah"), dtype=np.float64)
        if delta_q_sim.shape != (n_anchors,) or not np.isfinite(delta_q_sim).all():
            raise ValueError(
                f"Stage-2 context {key} must have {n_anchors} finite anchor delta_q_sim_ah values"
            )
        entry: dict[str, Any] = {
            "cell_id": cell_id,
            "start_rpt_cycle": start_rpt,
            "features": features,
            "delta_q_sim_ah": delta_q_sim,
        }
        if row.get("m1_e0_ah") is not None:
            e0_val = float(row["m1_e0_ah"])
            if not math.isfinite(e0_val):
                raise ValueError(f"Stage-2 context {key} has non-finite m1_e0_ah")
            entry["m1_e0_ah"] = e0_val
        if row.get("delta_q_obs_ah") is not None:
            obs_val = float(row["delta_q_obs_ah"])
            if not math.isfinite(obs_val):
                raise ValueError(f"Stage-2 context {key} has non-finite delta_q_obs_ah")
            entry["delta_q_obs_ah"] = obs_val
        normalized.append(entry)
    return normalized


def _fit_stage2_coefficients(
    contexts: Sequence[Mapping[str, Any]],
    *,
    regularization: float,
) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
    center, scale, standardized = _standardize(contexts)
    anchor_us = np.asarray([dsei_log10_to_u(d) for d in ANCHOR_D_SEI_LOG10], dtype=np.float64)
    n_contexts = len(contexts)
    n_anchors = len(anchor_us)
    n_params = 2 + FEATURE_COUNT  # [a, b, w_0..w_6]
    design = np.zeros((n_contexts * n_anchors, n_params), dtype=np.float64)
    targets = np.zeros(n_contexts * n_anchors, dtype=np.float64)
    base_weights = _cell_weights(contexts)
    sample_weights = np.zeros(n_contexts * n_anchors, dtype=np.float64)
    for ctx_idx, row in enumerate(contexts):
        for anc_idx, u_val in enumerate(anchor_us):
            k = ctx_idx * n_anchors + anc_idx
            design[k, 0] = 1.0
            design[k, 1] = u_val
            design[k, 2:] = standardized[ctx_idx]
            targets[k] = float(row["delta_q_sim_ah"][anc_idx])
            sample_weights[k] = base_weights[ctx_idx] / n_anchors
    weighted = design * sample_weights[:, None]
    gram = design.T @ weighted
    rhs = design.T @ (sample_weights * targets)
    gram[2:, 2:] += float(regularization) * np.eye(FEATURE_COUNT)
    coeff = np.linalg.solve(gram, rhs)
    return center, scale, float(coeff[0]), float(coeff[1]), coeff[2:]


def _predict_stage2_delta_q_sim(
    features: Mapping[str, float] | Sequence[float],
    *,
    u: float | np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    intercept_a: float,
    slope_b: float,
    weights_w: np.ndarray,
) -> np.ndarray | float:
    x = _feature_vector(features)
    z = (x - center) / scale
    base = float(intercept_a + weights_w @ z)
    if isinstance(u, np.ndarray):
        return base + float(slope_b) * u
    return float(base + float(slope_b) * float(u))


def _weighted_stage2_sim_mae(
    contexts: Sequence[Mapping[str, Any]],
    predictions: Sequence[np.ndarray],
) -> float:
    by_cell: dict[int, list[float]] = {}
    for row, pred in zip(contexts, predictions, strict=True):
        by_cell.setdefault(int(row["cell_id"]), []).append(
            float(np.mean(np.abs(pred - row["delta_q_sim_ah"])))
        )
    return float(np.mean([np.mean(values) for values in by_cell.values()]))


def _select_stage2_regularization(
    contexts: Sequence[Mapping[str, Any]],
    lambdas: Sequence[float] = DEFAULT_LAMBDAS,
) -> tuple[float, list[dict[str, float]]]:
    cell_ids = sorted({int(row["cell_id"]) for row in contexts})
    if len(cell_ids) < 2:
        raise ValueError("Stage-2 nested cell-group CV requires at least two cells")
    values = sorted({float(v) for v in lambdas})
    if not values or any(not math.isfinite(v) or v <= 0.0 for v in values):
        raise ValueError("Stage-2 ridge lambdas must be finite and positive")
    anchor_us = np.asarray([dsei_log10_to_u(d) for d in ANCHOR_D_SEI_LOG10], dtype=np.float64)
    scores: list[dict[str, float]] = []
    for reg in values:
        heldout_preds: list[np.ndarray] = []
        heldout_ctxs: list[Mapping[str, Any]] = []
        for heldout_cell in cell_ids:
            training = [r for r in contexts if int(r["cell_id"]) != heldout_cell]
            validation = [r for r in contexts if int(r["cell_id"]) == heldout_cell]
            center, scale, a, b, w = _fit_stage2_coefficients(training, regularization=reg)
            for row in validation:
                heldout_ctxs.append(row)
                pred = _predict_stage2_delta_q_sim(
                    row["features"],
                    u=anchor_us,
                    center=center,
                    scale=scale,
                    intercept_a=a,
                    slope_b=b,
                    weights_w=w,
                )
                heldout_preds.append(np.asarray(pred, dtype=np.float64))
        scores.append({
            "lambda": reg,
            "cell_weighted_sim_mae_ah": _weighted_stage2_sim_mae(heldout_ctxs, heldout_preds),
        })
    selected = min(scores, key=lambda item: (item["cell_weighted_sim_mae_ah"], -item["lambda"]))
    return float(selected["lambda"]), scores


@dataclass(frozen=True)
class CCCVInterval7DBModel:
    """Two-stage physics-decoupled continuous D_sei inversion model (7D-B)."""

    stage1_gbr: Mapping[str, Any]
    stage1_training_cell_ids: tuple[int, ...]
    stage1_training_interval_count: int
    stage1_skipped_intervals: tuple[Mapping[str, Any], ...]
    stage2_center: tuple[float, ...]
    stage2_scale: tuple[float, ...]
    stage2_intercept_a_ah: float
    stage2_slope_b_ah: float
    stage2_weights_w_ah: tuple[float, ...]
    stage2_regularization: float
    stage2_lambda_cv_scores: tuple[Mapping[str, float], ...]
    stage2_training_cell_ids: tuple[int, ...]
    stage2_training_context_count: int

    @classmethod
    def fit(
        cls,
        stage1_rows: Sequence[Mapping[str, Any]],
        stage2_contexts: Sequence[Mapping[str, Any]],
        *,
        lambdas: Sequence[float] = DEFAULT_LAMBDAS,
        stage1_skipped_intervals: Sequence[Mapping[str, Any]] = (),
    ) -> "CCCVInterval7DBModel":
        s1_payload = _fit_stage1_gbr_l1(stage1_rows)
        s2_rows = _normalize_stage2_contexts(stage2_contexts)
        selected_lambda, cv_scores = _select_stage2_regularization(s2_rows, lambdas)
        center, scale, a, b, w = _fit_stage2_coefficients(s2_rows, regularization=selected_lambda)
        if not math.isfinite(b) or b >= 0.0:
            raise ValueError(
                f"Stage-2 D_sei response slope b must be strictly negative, got {b!r}"
            )
        return cls(
            stage1_gbr=s1_payload,
            stage1_training_cell_ids=tuple(sorted({int(r["cell_id"]) for r in stage1_rows})),
            stage1_training_interval_count=len(stage1_rows),
            stage1_skipped_intervals=tuple(dict(item) for item in stage1_skipped_intervals),
            stage2_center=tuple(float(v) for v in center),
            stage2_scale=tuple(float(v) for v in scale),
            stage2_intercept_a_ah=float(a),
            stage2_slope_b_ah=float(b),
            stage2_weights_w_ah=tuple(float(v) for v in w),
            stage2_regularization=float(selected_lambda),
            stage2_lambda_cv_scores=tuple(cv_scores),
            stage2_training_cell_ids=tuple(sorted({int(r["cell_id"]) for r in s2_rows})),
            stage2_training_context_count=len(s2_rows),
        )

    def predict_stage1_delta_q_obs_ah(
        self, features: Mapping[str, float] | Sequence[float]
    ) -> float:
        x5 = _stage1_feature_vector(features)
        return _predict_gbr_l1_scalar(self.stage1_gbr, x5)

    def predict_stage2_delta_q_sim_ah(
        self, features: Mapping[str, float] | Sequence[float], *, u: float | np.ndarray
    ) -> float | np.ndarray:
        return _predict_stage2_delta_q_sim(
            features,
            u=u,
            center=np.asarray(self.stage2_center, dtype=np.float64),
            scale=np.asarray(self.stage2_scale, dtype=np.float64),
            intercept_a=self.stage2_intercept_a_ah,
            slope_b=self.stage2_slope_b_ah,
            weights_w=np.asarray(self.stage2_weights_w_ah, dtype=np.float64),
        )

    def predict(
        self,
        features: Mapping[str, float] | Sequence[float],
        *,
        m1_e0_ah: float,
    ) -> dict[str, Any]:
        e0 = float(m1_e0_ah)
        if not math.isfinite(e0):
            raise ValueError("m1_e0_ah must be finite")
        if not math.isfinite(self.stage2_slope_b_ah) or self.stage2_slope_b_ah >= 0.0:
            raise ValueError("Stage-2 slope b must be strictly negative")
        x7 = _feature_vector(features)
        delta_q_obs_hat_ah = self.predict_stage1_delta_q_obs_ah(x7[:STAGE1_FEATURE_COUNT])
        target_delta_q_sim_ah = float(delta_q_obs_hat_ah - e0)
        baseline_u0_ah = float(self.predict_stage2_delta_q_sim_ah(x7, u=0.0))
        u_raw = float((target_delta_q_sim_ah - baseline_u0_ah) / self.stage2_slope_b_ah)
        if u_raw < 0.0:
            u_clamped = 0.0
            saturated = True
            saturation_side = "lower"
        elif u_raw > 1.0:
            u_clamped = 1.0
            saturated = True
            saturation_side = "upper"
        else:
            u_clamped = u_raw
            saturated = False
            saturation_side = "none"
        d_sei_log10 = u_to_dsei_log10(u_clamped)
        seven_d_log10 = [float(d_sei_log10), *(float(v) for v in BASE_SEVEN_D_LOG10[1:])]
        decode_li2025_7d(seven_d_log10)
        predicted_delta_q_sim_ah = float(self.predict_stage2_delta_q_sim_ah(x7, u=u_clamped))
        return {
            "model_kind": MODEL_KIND_7DB,
            "seven_d_log10": seven_d_log10,
            "d_sei_log10": float(d_sei_log10),
            "anchor_grid_sha256": ANCHOR_GRID_7DB_SHA256,
            "predicted_delta_q_obs_ah": float(delta_q_obs_hat_ah),
            "m1_e0_ah": float(e0),
            "target_delta_q_sim_ah": float(target_delta_q_sim_ah),
            "predicted_delta_q_sim_ah": float(predicted_delta_q_sim_ah),
            "stage2_baseline_u0_ah": float(baseline_u0_ah),
            "stage2_slope_b_ah": float(self.stage2_slope_b_ah),
            "u_raw": float(u_raw),
            "u_clamped": float(u_clamped),
            "saturated": bool(saturated),
            "saturation_side": saturation_side,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "model_kind": MODEL_KIND_7DB,
            "seven_d_parameter_order": list(PARAMETER_ORDER),
            "base_seven_d_log10": [float(v) for v in BASE_SEVEN_D_LOG10],
            "anchor_d_sei_log10": [float(v) for v in ANCHOR_D_SEI_LOG10],
            "anchor_grid": [list(row) for row in ANCHOR_GRID_7DB],
            "anchor_grid_sha256": ANCHOR_GRID_7DB_SHA256,
            "sqrt_d_sei_bounds": {
                "min": float(SQRT_D_SEI_MIN),
                "max": float(SQRT_D_SEI_MAX),
            },
            "stage1": {
                "target": "Q_obs(r+100) - Q_obs(r)",
                "target_unit": "Ah",
                "feature_order": list(STAGE1_FEATURE_NAMES),
                "source_policy": "observations_only_no_cleaned_no_dcir_no_fresh_q0",
                "weighting": "equal total weight per development cell",
                "training_cell_ids": list(self.stage1_training_cell_ids),
                "training_cell_count": len(self.stage1_training_cell_ids),
                "training_interval_count": self.stage1_training_interval_count,
                "skipped_intervals": [dict(item) for item in self.stage1_skipped_intervals],
                "gbr_l1": dict(self.stage1_gbr),
            },
            "stage2": {
                "target": "Q_sim(end) - Q_sim_M1(start)",
                "target_unit": "Ah",
                "feature_order": list(FEATURE_NAMES),
                "standardization": {
                    "fit_scope": "training cells only; equal total weight per cell",
                    "center": list(self.stage2_center),
                    "scale": list(self.stage2_scale),
                    "zero_variance_rule": "centered to zero with scale 1",
                },
                "intercept_a_ah": float(self.stage2_intercept_a_ah),
                "slope_b_ah": float(self.stage2_slope_b_ah),
                "weights_w_ah": list(self.stage2_weights_w_ah),
                "lambda": float(self.stage2_regularization),
                "lambda_cv_scores": [dict(row) for row in self.stage2_lambda_cv_scores],
                "lambda_selection": "nested cell-group LOO; minimum cell-weighted sim MAE; ties choose larger lambda",
                "training_cell_ids": list(self.stage2_training_cell_ids),
                "training_cell_count": len(self.stage2_training_cell_ids),
                "training_context_count": self.stage2_training_context_count,
                "anchor_count_per_context": len(ANCHOR_D_SEI_LOG10),
            },
            "training_cell_ids": list(self.stage2_training_cell_ids),
            "training_context_count": self.stage2_training_context_count,
            "inversion_rule": "solve a + b*u + w^T*z = delta_q_obs_hat - m1_e0_ah; clamp u to [0, 1] and record saturation",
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
    def from_dict(cls, payload: Mapping[str, Any]) -> "CCCVInterval7DBModel":
        if payload.get("schema_version") != 2 or payload.get("model_kind") != MODEL_KIND_7DB:
            raise ValueError("unsupported CCCV 7D-B model schema")
        if tuple(payload.get("seven_d_parameter_order", ())) != PARAMETER_ORDER:
            raise ValueError("7D-B model parameter order differs from registered prior")
        if payload.get("anchor_grid_sha256") != ANCHOR_GRID_7DB_SHA256:
            raise ValueError("7D-B model anchor grid hash differs from registered 4-anchor grid")
        grid = tuple(tuple(float(v) for v in row) for row in payload.get("anchor_grid", ()))
        if grid != ANCHOR_GRID_7DB:
            raise ValueError("7D-B model anchor grid differs from registered 4-anchor grid")
        s1 = payload["stage1"]
        if tuple(s1.get("feature_order", ())) != STAGE1_FEATURE_NAMES:
            raise ValueError("7D-B Stage-1 feature order differs from registered order")
        gbr = _validate_gbr_l1_payload(s1["gbr_l1"])
        s2 = payload["stage2"]
        if tuple(s2.get("feature_order", ())) != FEATURE_NAMES:
            raise ValueError("7D-B Stage-2 feature order differs from registered order")
        std = s2["standardization"]
        slope_b = float(s2["slope_b_ah"])
        if not math.isfinite(slope_b) or slope_b >= 0.0:
            raise ValueError("7D-B Stage-2 slope b must be finite and strictly negative")
        model = cls(
            stage1_gbr=gbr,
            stage1_training_cell_ids=tuple(int(v) for v in s1["training_cell_ids"]),
            stage1_training_interval_count=int(s1["training_interval_count"]),
            stage1_skipped_intervals=tuple(dict(item) for item in s1.get("skipped_intervals", ())),
            stage2_center=tuple(float(v) for v in std["center"]),
            stage2_scale=tuple(float(v) for v in std["scale"]),
            stage2_intercept_a_ah=float(s2["intercept_a_ah"]),
            stage2_slope_b_ah=slope_b,
            stage2_weights_w_ah=tuple(float(v) for v in s2["weights_w_ah"]),
            stage2_regularization=float(s2["lambda"]),
            stage2_lambda_cv_scores=tuple(dict(row) for row in s2["lambda_cv_scores"]),
            stage2_training_cell_ids=tuple(int(v) for v in s2["training_cell_ids"]),
            stage2_training_context_count=int(s2["training_context_count"]),
        )
        if (
            len(model.stage2_center) != FEATURE_COUNT
            or len(model.stage2_scale) != FEATURE_COUNT
            or len(model.stage2_weights_w_ah) != FEATURE_COUNT
            or any(
                not math.isfinite(v)
                for v in (
                    *model.stage2_center,
                    *model.stage2_scale,
                    *model.stage2_weights_w_ah,
                    model.stage2_intercept_a_ah,
                    model.stage2_slope_b_ah,
                )
            )
            or any(v <= 0.0 for v in model.stage2_scale)
        ):
            raise ValueError("7D-B Stage-2 coefficients or scales are invalid")
        return model

    @classmethod
    def load(cls, path: str | Path) -> "CCCVInterval7DBModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("CCCV 7D-B model JSON must be an object")
        return cls.from_dict(payload)


def load_cccv_interval_7d_model(
    path: str | Path,
) -> CCCVInterval7DModel | CCCVInterval7DBModel:
    """Load either a legacy v1 23-point model or a 7D-B continuous D_sei model."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("CCCV interval 7D model JSON must be an object")
    kind = payload.get("model_kind")
    if kind == MODEL_KIND_7DB:
        return CCCVInterval7DBModel.from_dict(payload)
    if kind == MODEL_KIND:
        return CCCVInterval7DModel.from_dict(payload)
    raise ValueError(f"unsupported CCCV interval 7D model_kind: {kind!r}")


def evaluate_7db_loo_folds(
    stage1_rows: Sequence[Mapping[str, Any]],
    stage2_contexts: Sequence[Mapping[str, Any]],
    *,
    lambdas: Sequence[float] = DEFAULT_LAMBDAS,
    stage1_skipped_intervals: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Strict leave-one-cell-out evaluation excluding held-out cell from BOTH Stage 1 & Stage 2."""
    s2_rows = _normalize_stage2_contexts(stage2_contexts)
    cell_ids = sorted({int(r["cell_id"]) for r in s2_rows})
    if len(cell_ids) < 3:
        raise ValueError("7D-B leave-one-cell-out evaluation requires at least three Stage-2 cells")
    anchor_us = np.asarray([dsei_log10_to_u(d) for d in ANCHOR_D_SEI_LOG10], dtype=np.float64)
    folds: list[dict[str, Any]] = []
    cell_sim_maes: list[float] = []
    cell_e100_interp_abs: list[float] = []
    all_negative_slope = True
    for heldout_cell in cell_ids:
        tr_s1 = [r for r in stage1_rows if int(r["cell_id"]) != heldout_cell]
        tr_s2 = [r for r in s2_rows if int(r["cell_id"]) != heldout_cell]
        val_s2 = [r for r in s2_rows if int(r["cell_id"]) == heldout_cell]
        model = CCCVInterval7DBModel.fit(
            tr_s1,
            tr_s2,
            lambdas=lambdas,
            stage1_skipped_intervals=stage1_skipped_intervals,
        )
        if model.stage2_slope_b_ah >= 0.0:
            all_negative_slope = False
        fold_sim_maes: list[float] = []
        fold_e100_abs: list[float] = []
        ctx_records: list[dict[str, Any]] = []
        for row in val_s2:
            pred_anchors = np.asarray(
                model.predict_stage2_delta_q_sim_ah(row["features"], u=anchor_us),
                dtype=np.float64,
            )
            sim_mae_ah = float(np.mean(np.abs(pred_anchors - row["delta_q_sim_ah"])))
            fold_sim_maes.append(sim_mae_ah)
            ctx_rec: dict[str, Any] = {
                "start_rpt_cycle": int(row["start_rpt_cycle"]),
                "actual_delta_q_sim_ah": row["delta_q_sim_ah"].tolist(),
                "predicted_delta_q_sim_ah": pred_anchors.tolist(),
                "stage2_sim_mae_ah": sim_mae_ah,
            }
            if "m1_e0_ah" in row:
                pred = model.predict(row["features"], m1_e0_ah=float(row["m1_e0_ah"]))
                ctx_rec["prediction"] = pred
                if "delta_q_obs_ah" in row:
                    # Piecewise linear interpolation in u across the 4 actual anchors
                    u_c = float(pred["u_clamped"])
                    actual_dq_interp = float(np.interp(u_c, anchor_us, row["delta_q_sim_ah"]))
                    e100_interp_ah = float(row["m1_e0_ah"] + actual_dq_interp - row["delta_q_obs_ah"])
                    ctx_rec["interpolated_actual_delta_q_sim_ah"] = actual_dq_interp
                    ctx_rec["interpolated_e100_ah"] = e100_interp_ah
                    ctx_rec["interpolated_e100_mAh"] = float(e100_interp_ah * 1000.0)
                    fold_e100_abs.append(abs(e100_interp_ah))
            ctx_records.append(ctx_rec)
        cell_sim_mae = float(np.mean(fold_sim_maes))
        cell_sim_maes.append(cell_sim_mae)
        if fold_e100_abs:
            cell_e100_interp_abs.append(float(np.mean(fold_e100_abs)))
        folds.append({
            "heldout_cell_id": heldout_cell,
            "stage1_training_cell_count": len(model.stage1_training_cell_ids),
            "stage1_heldout_excluded": heldout_cell not in model.stage1_training_cell_ids,
            "stage2_training_cell_count": len(model.stage2_training_cell_ids),
            "stage2_heldout_excluded": heldout_cell not in model.stage2_training_cell_ids,
            "stage2_selected_lambda": model.stage2_regularization,
            "stage2_slope_b_ah": model.stage2_slope_b_ah,
            "stage2_sim_mae_ah": cell_sim_mae,
            "stage2_sim_mae_mAh": float(cell_sim_mae * 1000.0),
            "contexts": ctx_records,
        })
    mean_sim_mae_ah = float(np.mean(cell_sim_maes))
    return {
        "model_kind": MODEL_KIND_7DB,
        "anchor_grid_sha256": ANCHOR_GRID_7DB_SHA256,
        "folds": folds,
        "stage2_cell_weighted_sim_mae_ah": mean_sim_mae_ah,
        "stage2_cell_weighted_sim_mae_mAh": float(mean_sim_mae_ah * 1000.0),
        "stage2_sim_mae_lt_5mah": bool(mean_sim_mae_ah < 0.005),
        "all_folds_negative_slope": bool(all_negative_slope),
        "cell_weighted_interpolated_e100_mae_ah": (
            float(np.mean(cell_e100_interp_abs)) if cell_e100_interp_abs else None
        ),
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


__all__ = [
    "ANCHOR_D_SEI_LOG10",
    "ANCHOR_GRID_7DB",
    "ANCHOR_GRID_7DB_SHA256",
    "BASE_SEVEN_D_LOG10",
    "CANDIDATE_GRID",
    "CANDIDATE_GRID_SHA256",
    "CCCVInterval7DBModel",
    "CCCVInterval7DModel",
    "DEFAULT_LAMBDAS",
    "FEATURE_NAMES",
    "MODEL_FILENAME",
    "MODEL_KIND",
    "MODEL_KIND_7DB",
    "STAGE1_FEATURE_NAMES",
    "STAGE1_GBR_PARAMS",
    "cross_cell_constant_baseline",
    "dsei_log10_to_u",
    "evaluate_7db_loo_folds",
    "evaluate_loo_folds",
    "extract_cccv_7d_start_features",
    "load_cccv_interval_7d_model",
    "load_development_experimental_fade_dataset",
    "u_to_dsei_log10",
]
