"""Reference alignment and masked Student-t likelihood for MJ1 degradation data."""

from __future__ import annotations

from math import lgamma, log, pi

import numpy as np
import pandas as pd

from calibration.mj1_degradation_observations import (
    DEGRADATION_FEATURE_NAMES,
    FEATURE_MASK_NAMES,
)


def relative_observations(observations: pd.DataFrame):
    """Return per-cell relative values, explicit masks, and reference records."""
    frame = observations.reset_index(drop=True).copy()
    required = {"cell_id", "rpt_id", *DEGRADATION_FEATURE_NAMES, *FEATURE_MASK_NAMES.values()}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"observations are missing columns: {sorted(missing)}")

    values = frame[list(DEGRADATION_FEATURE_NAMES)].to_numpy(dtype=float)
    mask = frame[[FEATURE_MASK_NAMES[name] for name in DEGRADATION_FEATURE_NAMES]].to_numpy()
    if mask.dtype != bool:
        raise ValueError("observation masks must be boolean")
    if not np.array_equal(mask, np.isfinite(values)):
        raise ValueError("observation mask/value disagreement")

    relative = np.full_like(values, np.nan)
    references = {}
    sort_columns = ["timestamp_start_s", "rpt_id"] if "timestamp_start_s" in frame else ["rpt_id"]
    for cell_id, group in frame.groupby("cell_id", sort=True):
        ordered = group.sort_values(sort_columns)
        references[str(int(cell_id))] = {}
        for feature_idx, feature in enumerate(DEGRADATION_FEATURE_NAMES):
            valid_rows = ordered[ordered[FEATURE_MASK_NAMES[feature]]]
            if valid_rows.empty:
                raise ValueError(f"Cell {int(cell_id)} has no observation for {feature}")
            reference_row = valid_rows.iloc[0]
            reference_value = float(reference_row[feature])
            indices = valid_rows.index.to_numpy(dtype=int)
            if feature == "resistance_ohm":
                if reference_value <= 0:
                    raise ValueError(f"Cell {int(cell_id)} resistance reference must be positive")
                relative[indices, feature_idx] = (
                    values[indices, feature_idx] / reference_value - 1.0
                )
                transform = "value/reference-1"
            else:
                relative[indices, feature_idx] = values[indices, feature_idx] - reference_value
                transform = "value-reference"
            references[str(int(cell_id))][feature] = {
                "rpt_id": int(reference_row["rpt_id"]),
                **({"rpt_label": str(reference_row["rpt_label"])}
                   if "rpt_label" in frame.columns else {}),
                "value": reference_value,
                "transform": transform,
            }
    return relative, mask, references


def channel_spans(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return q95-q05 numerical normalization for each observed channel."""
    values = np.asarray(values, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if values.shape != mask.shape or values.ndim != 2:
        raise ValueError("values and mask must be matching two-dimensional arrays")
    spans = []
    for feature_idx in range(values.shape[1]):
        observed = values[mask[:, feature_idx], feature_idx]
        if not len(observed) or not np.isfinite(observed).all():
            raise ValueError(f"feature {feature_idx} has no finite observations")
        span = float(np.quantile(observed, 0.95) - np.quantile(observed, 0.05))
        if span <= 0:
            span = max(float(np.max(np.abs(observed))), 1.0)
        spans.append(span)
    return np.asarray(spans, dtype=float)


def masked_student_t_nll(
    prediction: np.ndarray,
    observation: np.ndarray,
    mask: np.ndarray,
    *,
    scales: np.ndarray,
    dof: float,
    channel_weights: np.ndarray | None = None,
) -> dict:
    """Average Student-t NLL per channel, then combine normalized channel weights."""
    prediction = np.asarray(prediction, dtype=float)
    observation = np.asarray(observation, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    scales = np.asarray(scales, dtype=float)
    if prediction.shape != observation.shape or observation.shape != mask.shape:
        raise ValueError("prediction, observation, and mask shapes must match")
    if observation.ndim != 2 or observation.shape[1] != len(DEGRADATION_FEATURE_NAMES):
        raise ValueError("likelihood expects the five-channel degradation contract")
    if scales.shape != (observation.shape[1],) or not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("scales must be one finite positive value per channel")
    if not np.isfinite(dof) or dof <= 0:
        raise ValueError("Student-t degrees of freedom must be finite and positive")

    counts = mask.sum(axis=0).astype(int)
    if np.any(counts == 0):
        raise ValueError("every degradation channel needs at least one observation")
    weights = (
        np.ones(observation.shape[1], dtype=float)
        if channel_weights is None
        else np.asarray(channel_weights, dtype=float)
    )
    if weights.shape != counts.shape or not np.all(np.isfinite(weights) & (weights >= 0)):
        raise ValueError("channel weights must be finite and nonnegative")
    if weights.sum() <= 0:
        raise ValueError("at least one channel weight must be positive")
    weights = weights / weights.sum()

    constant = lgamma((dof + 1.0) / 2.0) - lgamma(dof / 2.0) - 0.5 * log(dof * pi)
    channel_nll = []
    for feature_idx in range(observation.shape[1]):
        selected = mask[:, feature_idx]
        observed = observation[selected, feature_idx]
        predicted = prediction[selected, feature_idx]
        if not np.isfinite(observed).all() or not np.isfinite(predicted).all():
            raise ValueError(f"channel {feature_idx} has nonfinite observed entries")
        scale = scales[feature_idx]
        residual = (predicted - observed) / scale
        log_prob = constant - log(scale) - 0.5 * (dof + 1.0) * np.log1p(residual**2 / dof)
        channel_nll.append(float(-np.mean(log_prob)))

    total = float(np.dot(weights, np.asarray(channel_nll)))
    return {
        "total_nll": total,
        "channel_nll": channel_nll,
        "counts": counts.tolist(),
        "weights": weights.tolist(),
        "scales": scales.tolist(),
        "dof": float(dof),
    }
