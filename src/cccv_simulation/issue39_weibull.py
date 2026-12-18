"""Issue #39 independent Weibull local-disconnection research utilities.

Pure, independently testable math for nonnegative mechanical damage histories,
Weibull disconnected-fraction screening, conditional per-step disconnection q,
single-channel material ledger (no double counting), shared-Dc calibration, and
whole-cell holdout/false-positive/miss evaluation.  This module does not run a
DFN, submit jobs, or modify formal model defaults.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np


class WeibullModelError(ValueError):
    """Raised for invalid damage histories or parameter inputs."""


@dataclass(frozen=True)
class DamageHistory:
    """Nonnegative cumulative damage driver history for one cell.

    delta_damage[i] is the driver increment ending at cycle end_cycles[i].
    D_0 = 0 is prepended at start_cycle.  reference_scale is a fixed structural
    normalization fixed before looking at future data (finite positive).
    """

    cell_id: int
    start_cycle: int
    end_cycles: tuple[int, ...]
    delta_damage: tuple[float, ...]
    reference_scale: float

    def __post_init__(self) -> None:
        if int(self.cell_id) != self.cell_id or self.cell_id < 0:
            raise WeibullModelError("cell_id must be a nonnegative integer")
        if not isinstance(self.start_cycle, int) or self.start_cycle < 0:
            raise WeibullModelError("start_cycle must be a nonnegative integer")
        if not self.end_cycles or len(self.end_cycles) != len(self.delta_damage):
            raise WeibullModelError("end_cycles and delta_damage must have equal nonzero length")
        if any(int(c) != c for c in self.end_cycles):
            raise WeibullModelError("end_cycles must be integers")
        if any(b <= a for a, b in zip((self.start_cycle,) + tuple(self.end_cycles[:-1]), self.end_cycles)):
            raise WeibullModelError("end_cycles must be strictly increasing after start_cycle")
        if any(not math.isfinite(float(v)) or float(v) < 0.0 for v in self.delta_damage):
            raise WeibullModelError("delta_damage must be finite and nonnegative")
        scale = float(self.reference_scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise WeibullModelError("reference_scale must be finite and positive")

    @property
    def cycles(self) -> np.ndarray:
        return np.concatenate(([self.start_cycle], np.asarray(self.end_cycles, dtype=float)))

    def cumulative_damage(self, *, upto_cycle: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return (cycle, D) including D_0=0; never reads future increments."""

        cycles = [int(self.start_cycle)]
        damage = [0.0]
        running = 0.0
        for end_cycle, increment in zip(self.end_cycles, self.delta_damage):
            if upto_cycle is not None and int(end_cycle) > int(upto_cycle):
                break
            running += float(increment) / float(self.reference_scale)
            cycles.append(int(end_cycle))
            damage.append(running)
        return np.asarray(cycles, dtype=float), np.asarray(damage, dtype=float)

    def truncated(self, upto_cycle: int) -> "DamageHistory":
        end_cycles = []
        deltas = []
        for end_cycle, increment in zip(self.end_cycles, self.delta_damage):
            if int(end_cycle) > int(upto_cycle):
                break
            end_cycles.append(end_cycle)
            deltas.append(increment)
        return DamageHistory(
            cell_id=self.cell_id,
            start_cycle=self.start_cycle,
            end_cycles=tuple(end_cycles),
            delta_damage=tuple(deltas),
            reference_scale=self.reference_scale,
        )

    def damage_at_cycle(self, cycle: float) -> float:
        """Last cumulative D at or before cycle (causal, no interpolation forward)."""

        c, d = self.cumulative_damage(upto_cycle=int(math.floor(float(cycle))))
        if c.size == 0:
            raise WeibullModelError("no damage history at or before requested cycle")
        return float(d[-1])


def audit_damage_histories(
    histories: Mapping[int, DamageHistory],
    *,
    required_cells: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Audit nonnegativity, monotonicity, gaps, and reference-scale presence."""

    entries: dict[str, Any] = {}
    missing = []
    cells = sorted(int(c) for c in histories)
    if required_cells is not None:
        for cell in required_cells:
            if int(cell) not in set(cells):
                missing.append(int(cell))
    for cell in cells:
        history = histories[cell]
        cycles = history.cycles
        gaps = [
            {"from_cycle": int(cycles[i]), "to_cycle": int(cycles[i + 1]), "gap": int(cycles[i + 1] - cycles[i] - 1)}
            for i in range(cycles.size - 1)
            if cycles[i + 1] - cycles[i] > 1
        ]
        deltas = np.asarray(history.delta_damage, dtype=float)
        entries[str(cell)] = {
            "n_transitions": int(deltas.size),
            "start_cycle": int(history.start_cycle),
            "end_cycle": int(history.end_cycles[-1]),
            "all_nonnegative": bool(np.all(deltas >= 0.0)),
            "all_finite": bool(np.all(np.isfinite(deltas))),
            "sum_increment": float(deltas.sum()),
            "normalized_total_damage": float(deltas.sum() / history.reference_scale),
            "reference_scale": float(history.reference_scale),
            "cycle_gaps": gaps,
            "has_history_gaps": bool(gaps),
        }
    return {
        "cells": entries,
        "missing_required_cells": missing,
        "all_nonnegative": bool(all(v["all_nonnegative"] for v in entries.values())),
        "cells_with_history_gaps": [int(c) for c, v in entries.items() if v["has_history_gaps"]],
        "cells_missing": missing,
    }


def history_from_records(
    cell_id: int,
    records: Sequence[Mapping[str, Any]],
    *,
    reference_scale: float,
    start_cycle: int = 0,
) -> DamageHistory:
    """Build a validated history from explicit (cycle, delta_damage) records."""

    if not records:
        raise WeibullModelError("records must be nonempty")
    cycles = []
    deltas = []
    for record in records:
        if "cycle" not in record or "delta_damage" not in record:
            raise WeibullModelError("record must contain cycle and delta_damage")
        cycles.append(int(record["cycle"]))
        deltas.append(float(record["delta_damage"]))
    return DamageHistory(
        cell_id=int(cell_id),
        start_cycle=int(start_cycle),
        end_cycles=tuple(cycles),
        delta_damage=tuple(deltas),
        reference_scale=float(reference_scale),
    )


def weibull_disconnected_fraction(
    damage: Any,
    *,
    dc: float,
    m: float,
    phi_max: float,
) -> np.ndarray:
    """φ_n = φ_max * [1 - exp(-(D_n/D_c)^m)] for D_n >= 0."""

    dc = float(dc)
    m = float(m)
    phi_max = float(phi_max)
    if not math.isfinite(dc) or dc <= 0.0:
        raise WeibullModelError("dc must be positive finite")
    if not math.isfinite(m) or m <= 0.0:
        raise WeibullModelError("m must be positive finite")
    if not math.isfinite(phi_max) or not 0.0 <= phi_max < 1.0:
        raise WeibullModelError("phi_max must lie in [0, 1)")
    array = np.asarray(damage, dtype=float)
    if np.any(~np.isfinite(array)) or np.any(array < 0.0):
        raise WeibullModelError("damage must be finite and nonnegative")
    phi = phi_max * (1.0 - np.exp(-np.power(array / dc, m)))
    return np.clip(phi, 0.0, phi_max)


def conditional_disconnection_increment(phi_previous: Any, phi_next: Any) -> Any:
    """q_n = (phi_{n+1} - phi_n) / (1 - phi_n)."""

    prev = np.asarray(phi_previous, dtype=float)
    nxt = np.asarray(phi_next, dtype=float)
    if np.any(~np.isfinite(prev)) or np.any(~np.isfinite(nxt)):
        raise WeibullModelError("phi values must be finite")
    if np.any(prev < 0.0) or np.any(prev >= 1.0) or np.any(nxt < 0.0) or np.any(nxt >= 1.0):
        raise WeibullModelError("phi values must lie in [0, 1)")
    if np.any(nxt < prev - 1e-15):
        raise WeibullModelError("phi must be nondecreasing")
    nxt_safe = np.maximum(nxt, prev)
    result = np.zeros_like(prev, dtype=float)
    mask = prev < 1.0
    result[mask] = (nxt_safe[mask] - prev[mask]) / (1.0 - prev[mask])
    result = np.where(np.abs(result) < 1e-15, 0.0, result)
    if prev.ndim == 0:
        return float(result)
    return result


def survival_product(q_values: Sequence[float]) -> float:
    """Product of (1 - q_k), which must equal 1 - phi_final/phi_max channel survival."""

    product = 1.0
    for value in q_values:
        q = float(value)
        if not math.isfinite(q) or q < 0.0 or q > 1.0:
            raise WeibullModelError("q values must lie in [0, 1]")
        product *= 1.0 - q
    return float(product)


class DoubleCountingError(WeibullModelError):
    """Raised when Weibull disconnection is stacked on top of an unreplaced LAM channel."""


@dataclass
class DisconnectionLedger:
    """Single-channel active-material ledger: connected + disconnected conserved."""

    reference_active_mol: float
    connected_mol: float
    disconnected_mol: float

    def __post_init__(self) -> None:
        self.reference_active_mol = float(self.reference_active_mol)
        self.connected_mol = float(self.connected_mol)
        self.disconnected_mol = float(self.disconnected_mol)
        if any(
            not math.isfinite(v) or v < 0.0
            for v in (self.reference_active_mol, self.connected_mol, self.disconnected_mol)
        ):
            raise WeibullModelError("ledger amounts must be finite and nonnegative")
        if self.reference_active_mol <= 0.0:
            raise WeibullModelError("reference active amount must be positive")
        if not math.isclose(
            self.connected_mol + self.disconnected_mol,
            self.reference_active_mol,
            rel_tol=1e-10,
            abs_tol=1e-12,
        ):
            raise WeibullModelError("connected + disconnected must equal reference active amount")

    @property
    def phi(self) -> float:
        return float(self.disconnected_mol / self.reference_active_mol)

    def apply_q(
        self,
        q: float,
        *,
        mechanical_lam_channel_replaced: bool,
        separate_lam_loss_mol: float = 0.0,
    ) -> dict[str, float]:
        """Move connected -> disconnected once; reject double counting with LAM."""

        if mechanical_lam_channel_replaced is not True:
            raise DoubleCountingError(
                "Weibull disconnection must replace/split the mechanical-LAM channel; "
                "stacking a second LAM loss is prohibited"
            )
        if not math.isfinite(float(separate_lam_loss_mol)) or float(separate_lam_loss_mol) != 0.0:
            raise DoubleCountingError("separate additional LAM loss is prohibited for this channel")
        q = float(q)
        if not math.isfinite(q) or q < 0.0 or q > 1.0:
            raise WeibullModelError("q must lie in [0, 1]")
        total_before = self.connected_mol + self.disconnected_mol
        removed = self.connected_mol * q
        self.connected_mol -= removed
        self.disconnected_mol += removed
        total_after = self.connected_mol + self.disconnected_mol
        if not math.isclose(total_before, total_after, rel_tol=1e-12, abs_tol=1e-15):
            raise WeibullModelError("connected+disconnected conservation violated")
        return {
            "q": q,
            "removed_mol": float(removed),
            "connected_mol": float(self.connected_mol),
            "disconnected_mol": float(self.disconnected_mol),
            "phi": self.phi,
        }

    def apply_phi_step(
        self,
        phi_previous: float,
        phi_next: float,
        *,
        mechanical_lam_channel_replaced: bool = True,
    ) -> dict[str, float]:
        q = float(conditional_disconnection_increment(phi_previous, phi_next))
        result = self.apply_q(
            q,
            mechanical_lam_channel_replaced=mechanical_lam_channel_replaced,
        )
        if not math.isclose(result["phi"], float(phi_next), rel_tol=1e-10, abs_tol=1e-12):
            raise WeibullModelError("ledger phi does not match requested phi_next")
        return result


def predict_knee_cycle(
    history: DamageHistory,
    *,
    dc: float,
    m: float,
    phi_max: float,
    threshold_fraction: float = 0.5,
    horizon_cycle: int | None = None,
) -> float | None:
    """First cycle where phi reaches threshold_fraction*phi_max; stops at crossing."""

    threshold_fraction = float(threshold_fraction)
    if not math.isfinite(threshold_fraction) or not 0.0 < threshold_fraction < 1.0:
        raise WeibullModelError("threshold_fraction must lie in (0, 1)")
    threshold = threshold_fraction * float(phi_max)
    cumulative = 0.0
    if threshold <= 0.0:
        return float(history.start_cycle)
    for end_cycle, increment in zip(history.end_cycles, history.delta_damage):
        if horizon_cycle is not None and int(end_cycle) > int(horizon_cycle):
            return None
        cumulative += float(increment) / float(history.reference_scale)
        phi = float(weibull_disconnected_fraction(cumulative, dc=dc, m=m, phi_max=phi_max))
        if phi >= threshold:
            return float(end_cycle)
    return None


def fit_shared_dc(
    histories: Mapping[int, DamageHistory],
    observed_knee_cycles: Mapping[int, float | None],
    *,
    train_cells: Sequence[int],
    m: float,
    phi_max: float,
    threshold_fraction: float = 0.5,
    horizon_cycle: int | None = None,
) -> dict[str, Any]:
    """Fit one shared Dc on training cells using observed knees only.

    Offline screening proxy: at an observed knee cycle, the Weibull fraction is
    assumed to reach threshold_fraction*phi_max.  For each training cell with
    an observed knee this yields an implied Dc; the shared Dc is the geometric
    mean (equivalent to least squares in log damage ratio).  No holdout or future
    post-knee data are used.
    """

    threshold_fraction = float(threshold_fraction)
    if not math.isfinite(threshold_fraction) or not 0.0 < threshold_fraction < 1.0:
        raise WeibullModelError("threshold_fraction must lie in (0, 1)")
    m = float(m)
    phi_max = float(phi_max)
    if not math.isfinite(m) or m <= 0.0:
        raise WeibullModelError("m must be positive finite")
    if not math.isfinite(phi_max) or not 0.0 < phi_max < 1.0:
        raise WeibullModelError("phi_max must lie in (0, 1)")
    train_cells = [int(c) for c in train_cells]
    if not train_cells:
        raise WeibullModelError("train_cells must be nonempty")
    constant = (-math.log(1.0 - threshold_fraction)) ** (1.0 / m)
    implied = []
    used_cells = []
    for cell in train_cells:
        if cell not in histories:
            raise WeibullModelError(f"missing training damage history for cell {cell}")
        knee = observed_knee_cycles.get(cell)
        if knee is None:
            continue
        if horizon_cycle is not None and float(knee) > float(horizon_cycle):
            continue
        damage = histories[cell].damage_at_cycle(float(knee))
        if not math.isfinite(damage) or damage <= 0.0:
            raise WeibullModelError(f"training cell {cell} has zero damage at observed knee")
        implied.append(damage / constant)
        used_cells.append(cell)
    if not implied:
        raise WeibullModelError("no training cells with observed knees in calibration window")
    log_implied = np.log(np.asarray(implied, dtype=float))
    log_dc = float(np.mean(log_implied))
    dc = float(math.exp(log_dc))
    residuals = log_implied - log_dc
    return {
        "dc": dc,
        "m": m,
        "phi_max": phi_max,
        "threshold_fraction": threshold_fraction,
        "train_cells_used": used_cells,
        "implied_dc_by_cell": {str(c): float(v) for c, v in zip(used_cells, implied)},
        "log_residual_mean_abs": float(np.mean(np.abs(residuals))),
        "log_residual_rmse": float(np.sqrt(np.mean(residuals**2))),
        "constant_threshold_damage_per_dc": float(constant),
    }


def evaluate_whole_cell_holdout(
    histories: Mapping[int, DamageHistory],
    observed_knee_cycles: Mapping[int, float | None],
    *,
    train_cells: Sequence[int],
    holdout_cells: Sequence[int],
    m: float,
    phi_max: float,
    threshold_fraction: float = 0.5,
    horizon_cycle: int | None = None,
    baseline_predictions: Mapping[int, float | None] | None = None,
) -> dict[str, Any]:
    """Fit shared Dc on train cells and score whole-cell holdout predictions."""

    train = [int(c) for c in train_cells]
    holdout = [int(c) for c in holdout_cells]
    if set(train) & set(holdout):
        raise WeibullModelError("train_cells and holdout_cells must be disjoint")
    fit = fit_shared_dc(
        histories,
        observed_knee_cycles,
        train_cells=train,
        m=m,
        phi_max=phi_max,
        threshold_fraction=threshold_fraction,
        horizon_cycle=horizon_cycle,
    )

    def score(predictions: Mapping[int, float | None]) -> dict[str, Any]:
        rows = []
        observed_jump = []
        predicted_jump = []
        errors = []
        false_positives = []
        misses = []
        true_negatives = []
        for cell in holdout:
            observed = observed_knee_cycles.get(cell)
            predicted = predictions.get(cell)
            row = {
                "cell_id": cell,
                "observed_knee_cycle": observed,
                "predicted_knee_cycle": predicted,
            }
            if observed is not None:
                observed_jump.append(cell)
                if predicted is None:
                    misses.append(cell)
                    row["outcome"] = "miss"
                else:
                    error = float(predicted) - float(observed)
                    errors.append(error)
                    row["outcome"] = "detected"
                    row["signed_error_cycles"] = error
                    row["abs_error_cycles"] = abs(error)
            else:
                if predicted is not None:
                    false_positives.append(cell)
                    row["outcome"] = "false_positive"
                else:
                    true_negatives.append(cell)
                    row["outcome"] = "true_negative"
            rows.append(row)
        n_jump = len(observed_jump)
        n_no_jump = len(holdout) - n_jump
        return {
            "rows": rows,
            "n_holdout_cells": len(holdout),
            "n_observed_jump": n_jump,
            "n_observed_no_jump": n_no_jump,
            "detected": len(errors),
            "misses": misses,
            "false_positives": false_positives,
            "true_negatives": true_negatives,
            "miss_rate": float(len(misses) / n_jump) if n_jump else None,
            "false_positive_rate": float(len(false_positives) / n_no_jump) if n_no_jump else None,
            "mean_signed_error_cycles": float(np.mean(errors)) if errors else None,
            "mean_abs_error_cycles": float(np.mean(np.abs(errors))) if errors else None,
            "rmse_cycles": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        }

    predictions: dict[int, float | None] = {}
    for cell in holdout:
        if cell not in histories:
            raise WeibullModelError(f"missing holdout damage history for cell {cell}")
        predictions[cell] = predict_knee_cycle(
            histories[cell],
            dc=fit["dc"],
            m=m,
            phi_max=phi_max,
            threshold_fraction=threshold_fraction,
            horizon_cycle=horizon_cycle,
        )
    result = {
        "fit": fit,
        "predictions": {str(c): predictions[c] for c in holdout},
        "holdout": score(predictions),
    }
    if baseline_predictions is not None:
        baseline = {int(c): baseline_predictions.get(int(c)) for c in holdout}
        result["baseline_holdout"] = score(baseline)
    return result
