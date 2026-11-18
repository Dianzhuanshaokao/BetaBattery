"""Track A SEI-focused 7D MSCC Bayesian particle filter and closed-loop RPT updater.

Implements the small-batch Track A workflow (§4.1 of
``joule_mj1_7d_mscc_interval_contract.md``) following the 5-cycle (`47606`) and
100-cycle (`47609/47610`) identifiability precheck findings:

1. Strictly partitions the 7D Li et al. (2025) log10 degradation coordinates into:
   - Identifiable 2D SEI subspace:
     ``("sei_lithium_diffusivity", "inner_outer_sei_partial_molar_volume")``;
   - Prior-dominated 5D weak subspace:
     ``("dead_lithium_decay_constant", "plating_rate_constant",
     "positive_lam_rate", "negative_lam_rate", "negative_cracking_rate_factor")``.
2. Contracts posterior uncertainty ONLY on the 2 identifiable SEI parameters via
   zero-oracle MSCC external observables and real RPT checkpoints
   (``real_rpt`` / ``real_p2d_anchor``), while preserving exact unweighted
   registered triangular prior statistics on all 5 weak dimensions.
3. Connects into :class:`twin.posterior.TwinEstimator` via
   :class:`TrackAClosedLoopCoordinator` (surrogate steps propagate only, never
   contract posterior; real RPT steps assimilate both SEI 2D weights and masked
   P2D physical state with monotonic LLI/LAM anchor clamping and full RNG
   checkpoint serialization).
4. Supports both in-process sequential execution and sharded 1-CPU Slurm array
   execution (``prepare_track_a_ensemble`` -> ``run_track_a_particle`` ->
   ``aggregate_track_a_update``).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import traceback
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from identification_7d.mscc_precheck import (
    DEFAULT_OBS_NOISE_SCALES,
    OBSERVABLE_NAMES,
    _default_real_engine_builder,
    _latin_hypercube,
    _scan_oracle_keys,
    _triangular_mean_and_std,
    _triangular_ppf,
    extract_mscc_external_observables,
)
from mscc_simulation.arbitrary_rpt_runner import (
    expand_action_schedule,
    validate_adjacent_rpt_pair,
)
from mscc_simulation.endpoint_continuation import write_json_atomic
from identification_7d.prior import (
    DEFAULT_PRIOR_PATH,
    PARAMETER_ORDER,
    TriangularLogParameter,
    load_li2025_7d_prior,
)
from project_paths import PROJECT_ROOT, data_root, results_root
from twin.posterior import (
    ALLOWED_OBSERVATION_SOURCES,
    TwinBeliefState,
    TwinEstimator,
    _systematic_resample,
    _validate_real_observation_source,
)


IDENTIFIABLE_SEI_PARAMETER_NAMES: tuple[str, ...] = (
    "sei_lithium_diffusivity",
    "inner_outer_sei_partial_molar_volume",
)
PRIOR_DOMINATED_WEAK_PARAMETER_NAMES: tuple[str, ...] = (
    "dead_lithium_decay_constant",
    "plating_rate_constant",
    "positive_lam_rate",
    "negative_lam_rate",
    "negative_cracking_rate_factor",
)
SEI_PARAM_INDICES: tuple[int, ...] = tuple(
    PARAMETER_ORDER.index(name) for name in IDENTIFIABLE_SEI_PARAMETER_NAMES
)
WEAK_PARAM_INDICES: tuple[int, ...] = tuple(
    PARAMETER_ORDER.index(name) for name in PRIOR_DOMINATED_WEAK_PARAMETER_NAMES
)

# Non-redundant subset of MSCC + terminal 0.1C external observables.
# Explicitly omits mean_mscc_charge_time_s (duplicate of mean_charge_time_s when
# early_cv=0), capacity_fade_ah (collinear with end_discharge_capacity_ah), and
# near-constant isothermal/CV-clamped scalars.
DEFAULT_TRACK_A_SEI_OBSERVABLES: tuple[str, ...] = (
    "mean_charge_time_s",
    "mean_return_discharge_time_s",
    "cv_time_fraction",
    "charge_time_drift_s",
    "min_return_voltage_v",
    "end_discharge_capacity_ah",
    "end_charge_capacity_ah",
    "early_cv_fraction",
)

FIVE_D_CHANNEL_NAMES: tuple[str, ...] = ("SOH", "R", "LLI", "LAM_NE", "LAM_PE")
FIVE_D_OBSERVABLE_KEYS: tuple[str, ...] = (
    "end_5d_soh",
    "end_5d_r_ohm",
    "end_5d_lli_pct",
    "end_5d_lam_ne_pct",
    "end_5d_lam_pe_pct",
)

# Uncalibrated resolution scales for auxiliary masked checkpoint channels
# (sensitivity/ranking rulers only, never calibrated hardware noise models).
DEFAULT_AUX_OBS_NOISE_SCALES: dict[str, float] = {
    "end_5d_soh": 0.30,
    "end_5d_r_ohm": 0.001,
    "end_5d_lli_pct": 0.25,
    "end_5d_lam_ne_pct": 0.25,
    "end_5d_lam_pe_pct": 0.25,
    "end_pulse_r_ohm": 0.001,
    "end_qv_voltage_rmse_v": 0.015,
}

VALID_WEAK_EVAL_POLICIES: frozenset[str] = frozenset(
    {"fixed_prior_mode", "independent_prior_draw", "joint_prior_draw"}
)
_PULSE_PROTOCOL_KEYS: tuple[str, ...] = (
    "rate_c",
    "prep_c_rate",
    "nominal_soc_pct",
    "rest1_s",
    "rest2_s",
    "pulse_duration_s",
)


def _is_finite_number(val: Any) -> bool:
    try:
        return bool(np.isfinite(float(val)))
    except (TypeError, ValueError):
        return False


def _weighted_quantiles(values_1d: np.ndarray, weights: np.ndarray, probs: Sequence[float]) -> list[float]:
    order = np.argsort(values_1d, kind="mergesort")
    sorted_vals = values_1d[order]
    sorted_w = weights[order]
    cdf = np.cumsum(sorted_w)
    if cdf[-1] <= 0.0:
        return [float(np.quantile(values_1d, p)) for p in probs]
    cdf = cdf / cdf[-1]
    # Center mass within each step so small-M discrete quantiles align cleanly.
    mid_cdf = cdf - 0.5 * (sorted_w / np.sum(sorted_w))
    return [float(np.interp(float(p), mid_cdf, sorted_vals)) for p in probs]


def _compute_subspace_summary(
    values: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, list[float]]]:
    w = np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        raise ValueError("particle weights sum must be strictly positive")
    w = w / w_sum
    mean = np.sum(w[:, None] * values, axis=0)
    var = np.sum(w[:, None] * np.square(values - mean[None, :]), axis=0)
    std = np.sqrt(np.maximum(var, 0.0))
    q05: list[float] = []
    q50: list[float] = []
    q95: list[float] = []
    for col in range(values.shape[1]):
        qv = _weighted_quantiles(values[:, col], w, (0.05, 0.50, 0.95))
        q05.append(qv[0])
        q50.append(qv[1])
        q95.append(qv[2])
    return mean, std, {"q05": q05, "q50": q50, "q95": q95}


def _prior_theoretical_stats(
    specs: Sequence[TriangularLogParameter],
) -> tuple[np.ndarray, np.ndarray]:
    means: list[float] = []
    stds: list[float] = []
    for spec in specs:
        m, s = _triangular_mean_and_std(spec)
        means.append(m)
        stds.append(s)
    return np.asarray(means, dtype=np.float64), np.asarray(stds, dtype=np.float64)


def _assemble_factorized_stats(
    *,
    sei_particles: np.ndarray,
    sei_weights: np.ndarray,
    weak_particles: np.ndarray,
    prior_std_log10: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, dict[str, float]]]:
    """Compute joint 7D summary strictly separating weighted SEI and unweighted weak prior."""
    sei_mean, sei_std, sei_q = _compute_subspace_summary(sei_particles, sei_weights)
    weak_uniform = np.full(len(weak_particles), 1.0 / max(len(weak_particles), 1), dtype=np.float64)
    weak_mean, weak_std, weak_q = _compute_subspace_summary(weak_particles, weak_uniform)

    mean_7d = np.empty(len(PARAMETER_ORDER), dtype=np.float64)
    std_7d = np.empty(len(PARAMETER_ORDER), dtype=np.float64)
    mean_7d[list(SEI_PARAM_INDICES)] = sei_mean
    std_7d[list(SEI_PARAM_INDICES)] = sei_std
    mean_7d[list(WEAK_PARAM_INDICES)] = weak_mean
    std_7d[list(WEAK_PARAM_INDICES)] = weak_std
    ratio_7d = std_7d / np.maximum(prior_std_log10, 1e-12)

    quantiles_by_param: dict[str, dict[str, float]] = {}
    for local_i, global_i in enumerate(SEI_PARAM_INDICES):
        name = PARAMETER_ORDER[global_i]
        quantiles_by_param[name] = {
            k: float(sei_q[k][local_i]) for k in ("q05", "q50", "q95")
        }
    for local_i, global_i in enumerate(WEAK_PARAM_INDICES):
        name = PARAMETER_ORDER[global_i]
        quantiles_by_param[name] = {
            k: float(weak_q[k][local_i]) for k in ("q05", "q50", "q95")
        }
    return mean_7d, std_7d, ratio_7d, quantiles_by_param


@dataclass
class TrackASeiBeliefState:
    """Factorized 7D parameter posterior: 2D SEI particles + preserved 5D prior."""

    parameter_names: tuple[str, ...]
    identifiable_parameter_names: tuple[str, ...]
    prior_dominated_parameter_names: tuple[str, ...]
    sei_particles_log10: np.ndarray
    sei_weights: np.ndarray
    weak_particles_log10: np.ndarray
    prior_mean_log10: np.ndarray
    prior_std_log10: np.ndarray
    posterior_mean_log10: np.ndarray
    posterior_std_log10: np.ndarray
    posterior_prior_std_ratio: np.ndarray
    quantiles_log10: dict[str, dict[str, float]]
    interval_count: int
    ess_history: list[float]
    resample_count: int
    observable_names: tuple[str, ...]
    obs_noise_scales: dict[str, float]
    noise_scales_version: str
    noise_calibrated_from_hardware: bool
    weak_eval_policy: str
    lineage: dict[str, Any]
    identifiable_subspace_only: bool = True
    weak_dimensions_contracted: bool = False
    parameter_truth_available: bool = False
    verdict_emitted: bool = False

    @classmethod
    def from_particle_array(
        cls,
        *,
        particles_log10: np.ndarray,
        prior_specs: Sequence[TriangularLogParameter],
        sei_weights: np.ndarray | None = None,
        observable_names: Sequence[str] = DEFAULT_TRACK_A_SEI_OBSERVABLES,
        obs_noise_scales: Mapping[str, float] | None = None,
        noise_scales_version: str = "uncalibrated_fisher_ruler_fallback",
        noise_calibrated_from_hardware: bool = False,
        weak_eval_policy: str = "fixed_prior_mode",
        lineage: Mapping[str, Any] | None = None,
    ) -> "TrackASeiBeliefState":
        pts = np.asarray(particles_log10, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != len(PARAMETER_ORDER):
            raise ValueError(
                f"particles_log10 must have shape (M, {len(PARAMETER_ORDER)}), got {pts.shape}"
            )
        n_particles = pts.shape[0]
        if n_particles < 2:
            raise ValueError("particles_log10 must contain at least 2 particles")
        if sei_weights is None:
            weights = np.full(n_particles, 1.0 / n_particles, dtype=np.float64)
        else:
            weights = np.asarray(sei_weights, dtype=np.float64)
            weights = np.maximum(weights, 0.0)
            weights /= float(np.sum(weights))

        sei_pts = pts[:, list(SEI_PARAM_INDICES)].copy()
        weak_pts = pts[:, list(WEAK_PARAM_INDICES)].copy()
        prior_mean, prior_std = _prior_theoretical_stats(prior_specs)
        mean_7d, std_7d, ratio_7d, quantiles = _assemble_factorized_stats(
            sei_particles=sei_pts,
            sei_weights=weights,
            weak_particles=weak_pts,
            prior_std_log10=prior_std,
        )
        resolved_scales = {
            **DEFAULT_OBS_NOISE_SCALES,
            **DEFAULT_AUX_OBS_NOISE_SCALES,
            **{str(k): float(v) for k, v in (obs_noise_scales or {}).items()},
        }
        return cls(
            parameter_names=PARAMETER_ORDER,
            identifiable_parameter_names=IDENTIFIABLE_SEI_PARAMETER_NAMES,
            prior_dominated_parameter_names=PRIOR_DOMINATED_WEAK_PARAMETER_NAMES,
            sei_particles_log10=sei_pts,
            sei_weights=weights,
            weak_particles_log10=weak_pts,
            prior_mean_log10=prior_mean,
            prior_std_log10=prior_std,
            posterior_mean_log10=mean_7d,
            posterior_std_log10=std_7d,
            posterior_prior_std_ratio=ratio_7d,
            quantiles_log10=quantiles,
            interval_count=0,
            ess_history=[],
            resample_count=0,
            observable_names=tuple(observable_names),
            obs_noise_scales=resolved_scales,
            noise_scales_version=str(noise_scales_version),
            noise_calibrated_from_hardware=bool(noise_calibrated_from_hardware),
            weak_eval_policy=str(weak_eval_policy),
            lineage=dict(lineage or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter_names": list(self.parameter_names),
            "identifiable_parameter_names": list(self.identifiable_parameter_names),
            "prior_dominated_parameter_names": list(self.prior_dominated_parameter_names),
            "sei_particles_log10": self.sei_particles_log10.tolist(),
            "sei_weights": self.sei_weights.tolist(),
            "weak_particles_log10": self.weak_particles_log10.tolist(),
            "prior_mean_log10": self.prior_mean_log10.tolist(),
            "prior_std_log10": self.prior_std_log10.tolist(),
            "posterior_mean_log10": self.posterior_mean_log10.tolist(),
            "posterior_std_log10": self.posterior_std_log10.tolist(),
            "posterior_prior_std_ratio": self.posterior_prior_std_ratio.tolist(),
            "quantiles_log10": {k: dict(v) for k, v in self.quantiles_log10.items()},
            "interval_count": int(self.interval_count),
            "ess_history": [float(v) for v in self.ess_history],
            "resample_count": int(self.resample_count),
            "observable_names": list(self.observable_names),
            "obs_noise_scales": {k: float(v) for k, v in self.obs_noise_scales.items()},
            "noise_scales_version": self.noise_scales_version,
            "noise_calibrated_from_hardware": bool(self.noise_calibrated_from_hardware),
            "weak_eval_policy": self.weak_eval_policy,
            "lineage": dict(self.lineage),
            "identifiable_subspace_only": True,
            "weak_dimensions_contracted": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrackASeiBeliefState":
        param_names = tuple(data["parameter_names"])
        if param_names != PARAMETER_ORDER:
            raise ValueError(
                f"TrackASeiBeliefState parameter_names must match {PARAMETER_ORDER}; got {param_names}"
            )
        return cls(
            parameter_names=param_names,
            identifiable_parameter_names=tuple(data["identifiable_parameter_names"]),
            prior_dominated_parameter_names=tuple(data["prior_dominated_parameter_names"]),
            sei_particles_log10=np.asarray(data["sei_particles_log10"], dtype=np.float64),
            sei_weights=np.asarray(data["sei_weights"], dtype=np.float64),
            weak_particles_log10=np.asarray(data["weak_particles_log10"], dtype=np.float64),
            prior_mean_log10=np.asarray(data["prior_mean_log10"], dtype=np.float64),
            prior_std_log10=np.asarray(data["prior_std_log10"], dtype=np.float64),
            posterior_mean_log10=np.asarray(data["posterior_mean_log10"], dtype=np.float64),
            posterior_std_log10=np.asarray(data["posterior_std_log10"], dtype=np.float64),
            posterior_prior_std_ratio=np.asarray(data["posterior_prior_std_ratio"], dtype=np.float64),
            quantiles_log10={
                str(k): {str(qk): float(qv) for qk, qv in qmap.items()}
                for k, qmap in data["quantiles_log10"].items()
            },
            interval_count=int(data["interval_count"]),
            ess_history=[float(v) for v in data.get("ess_history", ())],
            resample_count=int(data.get("resample_count", 0)),
            observable_names=tuple(data["observable_names"]),
            obs_noise_scales={str(k): float(v) for k, v in data["obs_noise_scales"].items()},
            noise_scales_version=str(data["noise_scales_version"]),
            noise_calibrated_from_hardware=bool(data.get("noise_calibrated_from_hardware", False)),
            weak_eval_policy=str(data.get("weak_eval_policy", "fixed_prior_mode")),
            lineage=dict(data.get("lineage", {})),
            identifiable_subspace_only=bool(data.get("identifiable_subspace_only", True)),
            weak_dimensions_contracted=bool(data.get("weak_dimensions_contracted", False)),
            parameter_truth_available=False,
            verdict_emitted=False,
        )


def _sample_triangular_subspace_lhs(
    specs: Sequence[TriangularLogParameter],
    *,
    n_rows: int,
    rng: np.random.Generator,
) -> np.ndarray:
    u = _latin_hypercube(n_rows, len(specs), rng)
    out = np.empty((n_rows, len(specs)), dtype=np.float64)
    for col, spec in enumerate(specs):
        out[:, col] = _triangular_ppf(u[:, col], spec.lower, spec.mode, spec.upper)
    return out


def _rejuvenate_sei_bounded_liu_west(
    sei_particles: np.ndarray,
    weights: np.ndarray,
    *,
    sei_specs: Sequence[TriangularLogParameter],
    sei_prior_std: np.ndarray,
    rng: np.random.Generator,
    ess: float,
    liu_west_bandwidth: float = 0.15,
    rejuvenation_ess_floor: float | None = None,
) -> np.ndarray:
    """Systematic resample + bounded Liu-West kernel smoothing on the 2D SEI subspace."""
    n_particles, n_sei = sei_particles.shape
    lowers = np.array([spec.lower for spec in sei_specs], dtype=np.float64)
    uppers = np.array([spec.upper for spec in sei_specs], dtype=np.float64)

    mean = np.sum(weights[:, None] * sei_particles, axis=0)
    centered = sei_particles - mean[None, :]
    cov = (centered * weights[:, None]).T @ centered
    cov = 0.5 * (cov + cov.T)

    floor_ess = rejuvenation_ess_floor if rejuvenation_ess_floor is not None else max(3.0, 0.05 * n_particles)
    bandwidth = float(liu_west_bandwidth)
    if ess < floor_ess:
        bandwidth = max(bandwidth, 0.25)
        min_std = 0.10 * sei_prior_std / math.sqrt(max(n_particles, 1) ** 0.5)
        diag_floor = np.square(np.maximum(min_std, 1e-4))
        for j in range(n_sei):
            if cov[j, j] < diag_floor[j]:
                cov[j, j] = diag_floor[j]

    bandwidth = float(np.clip(bandwidth, 0.01, 0.45))
    shrink = math.sqrt(max(1.0 - bandwidth * bandwidth, 1e-6))

    evals, evecs = np.linalg.eigh(cov)
    chol = evecs @ np.diag(np.sqrt(np.maximum(evals, 1e-12)))

    indices = _systematic_resample(weights, rng)
    resampled = sei_particles[indices].copy()
    centers = shrink * resampled + (1.0 - shrink) * mean[None, :]

    jittered = np.empty_like(resampled)
    for row_i in range(n_particles):
        accepted = None
        base = centers[row_i]
        for _attempt in range(32):
            candidate = base + bandwidth * (chol @ rng.normal(size=n_sei))
            if np.all(candidate >= lowers) and np.all(candidate <= uppers):
                accepted = candidate
                break
        if accepted is None:
            accepted = np.clip(base, lowers, uppers)
        jittered[row_i] = accepted
    return jittered


def _validate_pulse_r_protocol(
    obs_pulse: Mapping[str, Any],
    pred_pulse: Mapping[str, Any],
) -> None:
    obs_src = str(obs_pulse.get("source") or "").lower()
    pred_src = str(pred_pulse.get("source") or "").lower()
    if ("vito" in obs_src and "joule" in pred_src) or ("joule" in obs_src and "vito" in pred_src):
        raise ValueError(
            f"Refusing mismatched pulse resistance sources: obs={obs_src!r}, pred={pred_src!r}"
        )
    for key in _PULSE_PROTOCOL_KEYS:
        ov = obs_pulse.get(key)
        pv = pred_pulse.get(key)
        if ov is None or pv is None:
            raise ValueError(f"pulse resistance missing protocol metadata key {key!r}")
        if not math.isclose(float(ov), float(pv), rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"pulse resistance protocol mismatch on {key!r}: obs={ov!r} vs pred={pv!r}"
            )


def _extract_valid_5d_channels(
    observed_5d: Sequence[float] | None,
    observed_5d_mask: Sequence[bool] | None,
    particle_predictions: Sequence[Mapping[str, Any]],
) -> list[tuple[int, str, str, float]]:
    if observed_5d is None:
        return []
    if observed_5d_mask is None:
        raise ValueError("observed_5d_mask must be explicitly supplied alongside observed_5d")
    vals = list(observed_5d)
    mask = [bool(m) for m in observed_5d_mask]
    if len(vals) != len(FIVE_D_CHANNEL_NAMES) or len(mask) != len(FIVE_D_CHANNEL_NAMES):
        raise ValueError(f"observed_5d and observed_5d_mask must have length {len(FIVE_D_CHANNEL_NAMES)}")

    active: list[tuple[int, str, str, float]] = []
    for idx, (ch_name, obs_key, is_masked, raw_v) in enumerate(
        zip(FIVE_D_CHANNEL_NAMES, FIVE_D_OBSERVABLE_KEYS, mask, vals)
    ):
        if not is_masked or not _is_finite_number(raw_v):
            continue
        has_pred = any(
            rec.get("status") == "completed"
            and isinstance(rec.get("end_5d"), Sequence)
            and len(rec["end_5d"]) == len(FIVE_D_CHANNEL_NAMES)
            and _is_finite_number(rec["end_5d"][idx])
            for rec in particle_predictions
        )
        if has_pred:
            active.append((idx, ch_name, obs_key, float(raw_v)))
    return active


def _gaussian_log_likelihood_term(observed: float, predicted: float, sigma: float) -> float:
    safe_sigma = max(float(sigma), 1e-12)
    diff = (float(observed) - float(predicted)) / safe_sigma
    return -0.5 * (diff * diff + math.log(2.0 * math.pi * safe_sigma * safe_sigma))


def _resolve_likelihood_channels(
    *,
    observed_observables: Mapping[str, Any],
    particle_predictions: Sequence[Mapping[str, Any]],
    requested_obs: tuple[str, ...],
    observed_5d: Sequence[float] | None,
    observed_5d_mask: Sequence[bool] | None,
    observed_pulse_r: Mapping[str, Any] | None,
    end_qv: np.ndarray | Sequence[Sequence[float]] | None,
    end_qv_mask: bool,
) -> tuple[list[str], list[tuple[int, str, str, float]], bool, bool, np.ndarray | None]:
    active_scalar_channels = [
        name
        for name in requested_obs
        if name in observed_observables
        and _is_finite_number(observed_observables[name])
        and any(
            rec.get("status") == "completed"
            and isinstance(rec.get("y_obs"), Mapping)
            and name in rec["y_obs"]
            and _is_finite_number(rec["y_obs"][name])
            for rec in particle_predictions
        )
    ]
    active_5d = _extract_valid_5d_channels(observed_5d, observed_5d_mask, particle_predictions)

    use_pulse = False
    if observed_pulse_r is not None and bool(observed_pulse_r.get("mask", False)):
        if not _is_finite_number(observed_pulse_r.get("resistance_ohm")):
            raise ValueError("observed_pulse_r masked True requires finite resistance_ohm")
        for rec in particle_predictions:
            pred_pulse = rec.get("end_pulse_r")
            if (
                rec.get("status") == "completed"
                and isinstance(pred_pulse, Mapping)
                and bool(pred_pulse.get("mask", True))
            ):
                _validate_pulse_r_protocol(observed_pulse_r, pred_pulse)
                use_pulse = True

    use_end_qv = False
    obs_qv_arr: np.ndarray | None = None
    if end_qv is not None and bool(end_qv_mask):
        obs_qv_arr = np.asarray(end_qv, dtype=np.float64)
        if obs_qv_arr.shape != (100, 2) or not np.isfinite(obs_qv_arr).all():
            raise ValueError(
                f"end_qv with mask=True must have finite shape (100, 2), got {obs_qv_arr.shape}"
            )
        if any(
            rec.get("status") == "completed" and rec.get("end_qv") is not None
            for rec in particle_predictions
        ):
            use_end_qv = True

    if not active_scalar_channels and not active_5d and not use_pulse and not use_end_qv:
        raise ValueError("No finite masked observable channels available for Track A update.")
    return active_scalar_channels, active_5d, use_pulse, use_end_qv, obs_qv_arr


def _score_one_particle(
    rec: Mapping[str, Any],
    *,
    observed_observables: Mapping[str, Any],
    scales: Mapping[str, float],
    active_scalar_channels: Sequence[str],
    active_5d: Sequence[tuple[int, str, str, float]],
    use_pulse: bool,
    observed_pulse_r: Mapping[str, Any] | None,
    use_end_qv: bool,
    obs_qv_arr: np.ndarray | None,
) -> float | None:
    if rec.get("status") != "completed":
        return None
    y_pred = rec.get("y_obs") if isinstance(rec.get("y_obs"), Mapping) else {}
    ll = 0.0
    for ch in active_scalar_channels:
        if ch not in y_pred or not _is_finite_number(y_pred[ch]):
            return None
        ll += _gaussian_log_likelihood_term(float(observed_observables[ch]), float(y_pred[ch]), scales[ch])
    if active_5d:
        p5d = rec.get("end_5d")
        if not isinstance(p5d, Sequence) or len(p5d) != len(FIVE_D_CHANNEL_NAMES):
            return None
        for ch_idx, _ch_name, obs_key, obs_val in active_5d:
            if not _is_finite_number(p5d[ch_idx]):
                return None
            ll += _gaussian_log_likelihood_term(obs_val, float(p5d[ch_idx]), scales[obs_key])
    if use_pulse:
        pred_pulse = rec.get("end_pulse_r")
        if (
            not isinstance(pred_pulse, Mapping)
            or not bool(pred_pulse.get("mask", True))
            or not _is_finite_number(pred_pulse.get("resistance_ohm"))
        ):
            return None
        ll += _gaussian_log_likelihood_term(
            float(observed_pulse_r["resistance_ohm"]),  # type: ignore[index]
            float(pred_pulse["resistance_ohm"]),
            scales["end_pulse_r_ohm"],
        )
    if use_end_qv and obs_qv_arr is not None:
        pred_qv_raw = rec.get("end_qv")
        if pred_qv_raw is None:
            return None
        pred_qv = np.asarray(pred_qv_raw, dtype=np.float64)
        if pred_qv.shape != (100, 2) or not np.isfinite(pred_qv).all():
            return None
        rmse_v = float(np.sqrt(np.mean(np.square(1.7 * (obs_qv_arr[:, 1] - pred_qv[:, 1])))))
        ll += _gaussian_log_likelihood_term(0.0, rmse_v, scales["end_qv_voltage_rmse_v"])
    return ll if math.isfinite(ll) else None


def _evaluate_particle_log_likelihoods(
    *,
    particle_predictions: Sequence[Mapping[str, Any]],
    observed_observables: Mapping[str, Any],
    scales: Mapping[str, float],
    active_scalar_channels: Sequence[str],
    active_5d: Sequence[tuple[int, str, str, float]],
    use_pulse: bool,
    observed_pulse_r: Mapping[str, Any] | None,
    use_end_qv: bool,
    obs_qv_arr: np.ndarray | None,
) -> tuple[np.ndarray, list[int]]:
    log_likelihood = np.full(len(particle_predictions), -np.inf, dtype=np.float64)
    failed_indices: list[int] = []
    for i, rec in enumerate(particle_predictions):
        ll = _score_one_particle(
            rec,
            observed_observables=observed_observables,
            scales=scales,
            active_scalar_channels=active_scalar_channels,
            active_5d=active_5d,
            use_pulse=use_pulse,
            observed_pulse_r=observed_pulse_r,
            use_end_qv=use_end_qv,
            obs_qv_arr=obs_qv_arr,
        )
        if ll is None:
            failed_indices.append(i)
        else:
            log_likelihood[i] = ll
    return log_likelihood, failed_indices


class TrackASeiParticleFilter:
    """SEI-focused 2D Bayesian particle filter over registered 7D prior coordinates.

    Only ``sei_lithium_diffusivity`` and ``inner_outer_sei_partial_molar_volume``
    receive likelihood contraction from zero-oracle MSCC/RPT observations. The five
    weak non-SEI axes preserve unweighted registered triangular prior uncertainty.
    """

    def __init__(
        self,
        *,
        n_particles: int = 32,
        seed: int = 2026,
        prior_path: str | Path = DEFAULT_PRIOR_PATH,
        observable_names: Sequence[str] = DEFAULT_TRACK_A_SEI_OBSERVABLES,
        obs_noise_scales: Mapping[str, float] | None = None,
        noise_scales_version: str | None = None,
        noise_calibrated_from_hardware: bool = False,
        ess_threshold_ratio: float = 0.5,
        liu_west_bandwidth: float = 0.15,
        weak_eval_policy: str = "fixed_prior_mode",
        lineage: Mapping[str, Any] | None = None,
    ) -> None:
        self.n_particles = int(n_particles)
        if self.n_particles < 4:
            raise ValueError("n_particles must be at least 4")
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self.prior_path = Path(prior_path).expanduser().resolve()
        self.prior_specs = load_li2025_7d_prior(self.prior_path)
        self.sei_specs = tuple(self.prior_specs[idx] for idx in SEI_PARAM_INDICES)
        self.weak_specs = tuple(self.prior_specs[idx] for idx in WEAK_PARAM_INDICES)

        obs_tuple = tuple(str(name) for name in observable_names)
        if not obs_tuple:
            raise ValueError("observable_names must contain at least one channel")
        for name in obs_tuple:
            if name not in OBSERVABLE_NAMES:
                raise ValueError(f"Unknown MSCC external observable {name!r}; expected in {OBSERVABLE_NAMES}")
        self.observable_names = obs_tuple

        scales = {**DEFAULT_OBS_NOISE_SCALES, **DEFAULT_AUX_OBS_NOISE_SCALES}
        if obs_noise_scales is not None:
            for k, v in obs_noise_scales.items():
                val = float(v)
                if not np.isfinite(val) or val <= 0.0:
                    raise ValueError(f"Invalid obs_noise_scales[{k!r}]={val}; must be finite > 0")
                scales[str(k)] = val
            self.noise_scales_version = str(
                noise_scales_version or "explicit_configured_scales_unverified_hardware"
            )
        else:
            self.noise_scales_version = str(
                noise_scales_version or "uncalibrated_fisher_ruler_fallback"
            )
        self.obs_noise_scales = scales
        self.noise_calibrated_from_hardware = bool(noise_calibrated_from_hardware)

        self.ess_threshold_ratio = float(ess_threshold_ratio)
        if not (0.0 < self.ess_threshold_ratio <= 1.0):
            raise ValueError("ess_threshold_ratio must lie in (0, 1]")
        self.liu_west_bandwidth = float(liu_west_bandwidth)
        if weak_eval_policy not in VALID_WEAK_EVAL_POLICIES:
            raise ValueError(
                f"weak_eval_policy must be in {sorted(VALID_WEAK_EVAL_POLICIES)}, got {weak_eval_policy!r}"
            )
        self.weak_eval_policy = str(weak_eval_policy)
        self.base_lineage = dict(lineage or {})

    def initialize(self) -> TrackASeiBeliefState:
        """Initialize stratified LHS particles on both 2D SEI and 5D weak prior axes."""
        sei_pts = _sample_triangular_subspace_lhs(
            self.sei_specs, n_rows=self.n_particles, rng=self._rng
        )
        weak_pts = _sample_triangular_subspace_lhs(
            self.weak_specs, n_rows=self.n_particles, rng=self._rng
        )
        weights = np.full(self.n_particles, 1.0 / self.n_particles, dtype=np.float64)
        prior_mean, prior_std = _prior_theoretical_stats(self.prior_specs)
        mean_7d, std_7d, ratio_7d, quantiles = _assemble_factorized_stats(
            sei_particles=sei_pts,
            sei_weights=weights,
            weak_particles=weak_pts,
            prior_std_log10=prior_std,
        )
        lineage = {
            **self.base_lineage,
            "rng_seed": self.seed,
            "n_particles": self.n_particles,
            "prior_source": str(self.prior_path),
            "last_update_source": "initialize",
        }
        return TrackASeiBeliefState(
            parameter_names=PARAMETER_ORDER,
            identifiable_parameter_names=IDENTIFIABLE_SEI_PARAMETER_NAMES,
            prior_dominated_parameter_names=PRIOR_DOMINATED_WEAK_PARAMETER_NAMES,
            sei_particles_log10=sei_pts,
            sei_weights=weights,
            weak_particles_log10=weak_pts,
            prior_mean_log10=prior_mean,
            prior_std_log10=prior_std,
            posterior_mean_log10=mean_7d,
            posterior_std_log10=std_7d,
            posterior_prior_std_ratio=ratio_7d,
            quantiles_log10=quantiles,
            interval_count=0,
            ess_history=[],
            resample_count=0,
            observable_names=self.observable_names,
            obs_noise_scales=dict(self.obs_noise_scales),
            noise_scales_version=self.noise_scales_version,
            noise_calibrated_from_hardware=self.noise_calibrated_from_hardware,
            weak_eval_policy=self.weak_eval_policy,
            lineage=lineage,
        )

    def sample_forward_particles(
        self,
        belief: TrackASeiBeliefState,
        *,
        weak_eval_policy: str | None = None,
    ) -> np.ndarray:
        """Return ``(M, 7)`` coordinates ordered by ``PARAMETER_ORDER`` for interval P2D runs."""
        policy = str(weak_eval_policy or self.weak_eval_policy)
        if policy not in VALID_WEAK_EVAL_POLICIES:
            raise ValueError(f"Unknown weak_eval_policy {policy!r}")
        m = belief.sei_particles_log10.shape[0]
        out = np.empty((m, len(PARAMETER_ORDER)), dtype=np.float64)
        for local_i, global_i in enumerate(SEI_PARAM_INDICES):
            out[:, global_i] = belief.sei_particles_log10[:, local_i]

        if policy == "fixed_prior_mode":
            for spec, global_i in zip(self.weak_specs, WEAK_PARAM_INDICES):
                out[:, global_i] = float(spec.mode)
        elif policy == "independent_prior_draw":
            perm = self._rng.permutation(m)
            for local_i, global_i in enumerate(WEAK_PARAM_INDICES):
                out[:, global_i] = belief.weak_particles_log10[perm, local_i]
        else:  # joint_prior_draw preserves existing weak pairing as-is
            for local_i, global_i in enumerate(WEAK_PARAM_INDICES):
                out[:, global_i] = belief.weak_particles_log10[:, local_i]
        return out

    def sample_joint_7d_draws(
        self,
        belief: TrackASeiBeliefState,
        *,
        n_draws: int,
    ) -> np.ndarray:
        """Draw ``(n_draws, 7)`` joint samples combining weighted SEI posterior + 5D prior."""
        k = int(n_draws)
        if k <= 0:
            raise ValueError(f"n_draws must be positive, got {k!r}")
        w = np.asarray(belief.sei_weights, dtype=np.float64)
        w = np.maximum(w, 0.0)
        w /= float(np.sum(w))
        sei_idx = self._rng.choice(len(w), size=k, replace=True, p=w)
        weak_draws = _sample_triangular_subspace_lhs(self.weak_specs, n_rows=k, rng=self._rng)
        out = np.empty((k, len(PARAMETER_ORDER)), dtype=np.float64)
        for local_i, global_i in enumerate(SEI_PARAM_INDICES):
            out[:, global_i] = belief.sei_particles_log10[sei_idx, local_i]
        for local_i, global_i in enumerate(WEAK_PARAM_INDICES):
            out[:, global_i] = weak_draws[:, local_i]
        return out

    def update(
        self,
        belief: TrackASeiBeliefState,
        *,
        observed_observables: Mapping[str, Any],
        particle_predictions: Sequence[Mapping[str, Any]],
        observation_source: str = "unspecified",
        active_observables: Sequence[str] | None = None,
        obs_noise_scales: Mapping[str, float] | None = None,
        observed_5d: Sequence[float] | None = None,
        observed_5d_mask: Sequence[bool] | None = None,
        observed_pulse_r: Mapping[str, Any] | None = None,
        end_qv: np.ndarray | Sequence[Sequence[float]] | None = None,
        end_qv_mask: bool = False,
        resample: bool = True,
    ) -> tuple[TrackASeiBeliefState, dict[str, Any]]:
        """Update only the 2D SEI posterior at one real RPT / real P2D checkpoint."""
        source = _validate_real_observation_source(
            observation_source, caller="TrackASeiParticleFilter.update"
        )
        _scan_oracle_keys(observed_observables, path="observed_observables")
        if observed_pulse_r is not None:
            _scan_oracle_keys(observed_pulse_r, path="observed_pulse_r")

        n_particles = belief.sei_particles_log10.shape[0]
        if len(particle_predictions) != n_particles:
            raise ValueError(
                f"Expected {n_particles} particle predictions, got {len(particle_predictions)}"
            )
        for idx, pred in enumerate(particle_predictions):
            if pred.get("y_obs") is not None:
                _scan_oracle_keys(pred["y_obs"], path=f"particle_predictions[{idx}].y_obs")

        if not any(rec.get("status") == "completed" for rec in particle_predictions):
            raise RuntimeError(
                f"Zero completed particles in batch ({n_particles}/{n_particles} failed)."
            )

        scales = {**self.obs_noise_scales, **{str(k): float(v) for k, v in (obs_noise_scales or {}).items()}}
        (
            active_scalar_channels,
            active_5d,
            use_pulse,
            use_end_qv,
            obs_qv_arr,
        ) = _resolve_likelihood_channels(
            observed_observables=observed_observables,
            particle_predictions=particle_predictions,
            requested_obs=tuple(active_observables) if active_observables is not None else belief.observable_names,
            observed_5d=observed_5d,
            observed_5d_mask=observed_5d_mask,
            observed_pulse_r=observed_pulse_r,
            end_qv=end_qv,
            end_qv_mask=end_qv_mask,
        )

        log_likelihood, failed_indices = _evaluate_particle_log_likelihoods(
            particle_predictions=particle_predictions,
            observed_observables=observed_observables,
            scales=scales,
            active_scalar_channels=active_scalar_channels,
            active_5d=active_5d,
            use_pulse=use_pulse,
            observed_pulse_r=observed_pulse_r,
            use_end_qv=use_end_qv,
            obs_qv_arr=obs_qv_arr,
        )

        finite_mask = np.isfinite(log_likelihood) & (np.asarray(belief.sei_weights, dtype=np.float64) > 0.0)
        if not np.any(finite_mask):
            raise RuntimeError(
                f"Zero completed particles yielded finite likelihood (failed={len(failed_indices)}/{n_particles})."
            )

        prior_w = np.asarray(belief.sei_weights, dtype=np.float64)
        log_post = np.full(n_particles, -np.inf, dtype=np.float64)
        log_post[finite_mask] = np.log(np.maximum(prior_w[finite_mask], 1e-300)) + log_likelihood[finite_mask]
        max_lp = float(np.max(log_post[finite_mask]))
        post_w = np.zeros(n_particles, dtype=np.float64)
        post_w[finite_mask] = np.exp(log_post[finite_mask] - max_lp)
        post_w /= float(np.sum(post_w))
        ess = float(1.0 / np.sum(np.square(post_w)))

        exact_sei_mean, exact_sei_std, exact_sei_q = _compute_subspace_summary(
            belief.sei_particles_log10, post_w
        )

        new_sei_pts = belief.sei_particles_log10.copy()
        new_weights = post_w.copy()
        resample_count = int(belief.resample_count)
        did_resample = False
        if resample and ess < self.ess_threshold_ratio * n_particles:
            sei_prior_std = belief.prior_std_log10[list(SEI_PARAM_INDICES)]
            new_sei_pts = _rejuvenate_sei_bounded_liu_west(
                new_sei_pts,
                new_weights,
                sei_specs=self.sei_specs,
                sei_prior_std=sei_prior_std,
                rng=self._rng,
                ess=ess,
                liu_west_bandwidth=self.liu_west_bandwidth,
            )
            new_weights = np.full(n_particles, 1.0 / n_particles, dtype=np.float64)
            resample_count += 1
            did_resample = True

        # Weak 5D particle bank MUST NOT be resampled or reweighted by SEI likelihood.
        weak_pts = belief.weak_particles_log10.copy()
        mean_7d, std_7d, ratio_7d, quantiles = _assemble_factorized_stats(
            sei_particles=new_sei_pts,
            sei_weights=new_weights,
            weak_particles=weak_pts,
            prior_std_log10=belief.prior_std_log10,
        )

        likelihood_channels = list(active_scalar_channels) + [obs_key for _, _, obs_key, _ in active_5d]
        if use_pulse:
            likelihood_channels.append("end_pulse_r_ohm")
        if use_end_qv:
            likelihood_channels.append("end_qv_voltage_rmse_v")

        new_lineage = {
            **belief.lineage,
            "last_update_source": source,
            "likelihood_channels": likelihood_channels,
            "failed_particle_count": len(failed_indices),
            "did_resample": did_resample,
        }
        updated_belief = TrackASeiBeliefState(
            parameter_names=belief.parameter_names,
            identifiable_parameter_names=belief.identifiable_parameter_names,
            prior_dominated_parameter_names=belief.prior_dominated_parameter_names,
            sei_particles_log10=new_sei_pts,
            sei_weights=new_weights,
            weak_particles_log10=weak_pts,
            prior_mean_log10=belief.prior_mean_log10.copy(),
            prior_std_log10=belief.prior_std_log10.copy(),
            posterior_mean_log10=mean_7d,
            posterior_std_log10=std_7d,
            posterior_prior_std_ratio=ratio_7d,
            quantiles_log10=quantiles,
            interval_count=int(belief.interval_count) + 1,
            ess_history=[*belief.ess_history, ess],
            resample_count=resample_count,
            observable_names=belief.observable_names,
            obs_noise_scales=scales,
            noise_scales_version=self.noise_scales_version,
            noise_calibrated_from_hardware=self.noise_calibrated_from_hardware,
            weak_eval_policy=belief.weak_eval_policy,
            lineage=new_lineage,
        )
        summary = {
            "status": "updated",
            "observation_source": source,
            "interval_index": updated_belief.interval_count,
            "ess": ess,
            "did_resample": did_resample,
            "failed_particle_indices": failed_indices,
            "likelihood_channels": likelihood_channels,
            "exact_weighted_sei_mean": exact_sei_mean.tolist(),
            "exact_weighted_sei_std": exact_sei_std.tolist(),
            "exact_weighted_sei_quantiles": exact_sei_q,
            "posterior_mean_log10": mean_7d.tolist(),
            "posterior_std_log10": std_7d.tolist(),
            "posterior_prior_std_ratio": ratio_7d.tolist(),
            "identifiable_subspace_only": True,
            "weak_dimensions_contracted": False,
            "noise_calibrated_from_hardware": self.noise_calibrated_from_hardware,
            "noise_scales_version": self.noise_scales_version,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
        return updated_belief, summary

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_particles": self.n_particles,
            "seed": self.seed,
            "prior_path": str(self.prior_path),
            "observable_names": list(self.observable_names),
            "obs_noise_scales": dict(self.obs_noise_scales),
            "noise_scales_version": self.noise_scales_version,
            "noise_calibrated_from_hardware": self.noise_calibrated_from_hardware,
            "ess_threshold_ratio": self.ess_threshold_ratio,
            "liu_west_bandwidth": self.liu_west_bandwidth,
            "weak_eval_policy": self.weak_eval_policy,
            "base_lineage": dict(self.base_lineage),
            "rng_state": self._rng.bit_generator.state,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrackASeiParticleFilter":
        filt = cls(
            n_particles=int(data["n_particles"]),
            seed=int(data["seed"]),
            prior_path=data.get("prior_path", DEFAULT_PRIOR_PATH),
            observable_names=data.get("observable_names", DEFAULT_TRACK_A_SEI_OBSERVABLES),
            obs_noise_scales=data.get("obs_noise_scales"),
            noise_scales_version=data.get("noise_scales_version"),
            noise_calibrated_from_hardware=bool(data.get("noise_calibrated_from_hardware", False)),
            ess_threshold_ratio=float(data.get("ess_threshold_ratio", 0.5)),
            liu_west_bandwidth=float(data.get("liu_west_bandwidth", 0.15)),
            weak_eval_policy=str(data.get("weak_eval_policy", "fixed_prior_mode")),
            lineage=data.get("base_lineage"),
        )
        rng_state = data.get("rng_state")
        if rng_state is not None:
            filt._rng.bit_generator.state = rng_state
        return filt


class TrackAClosedLoopCoordinator:
    """Closed-loop digital twin orchestrator decoupling 11D context, 7D SEI filter, and 9D TwinEstimator."""

    def __init__(
        self,
        *,
        sei_filter: TrackASeiParticleFilter,
        sei_belief: TrackASeiBeliefState,
        twin_estimator: TwinEstimator | None = None,
        twin_belief: TwinBeliefState | None = None,
        eleven_d_context: Mapping[str, Any] | None = None,
    ) -> None:
        self.sei_filter = sei_filter
        self.sei_belief = sei_belief
        self.twin_estimator = twin_estimator
        self.twin_belief = twin_belief
        # Copy cleanly so 7D interval updates cannot mutate intrinsic 11D parameters.
        self.eleven_d_context = dict(eleven_d_context or {})

    def propagate_surrogate_cycle(
        self,
        proposed_next_mean: Mapping[str, float],
        *,
        proposed_next_std: Mapping[str, float] | None = None,
    ) -> TwinBeliefState:
        """Advance physical 9D belief over an inter-RPT surrogate cycle without shrinking posteriors."""
        if self.twin_estimator is None or self.twin_belief is None:
            raise RuntimeError("TwinEstimator and TwinBeliefState must be initialized before propagation")
        self.twin_belief = self.twin_estimator.predict(
            self.twin_belief,
            dict(proposed_next_mean),
            proposed_next_std=dict(proposed_next_std) if proposed_next_std is not None else None,
        )
        return self.twin_belief

    def assimilate_rpt_interval(
        self,
        *,
        observed_observables: Mapping[str, Any],
        particle_predictions: Sequence[Mapping[str, Any]],
        observation_source: str,
        active_observables: Sequence[str] | None = None,
        obs_noise_scales: Mapping[str, float] | None = None,
        observed_5d: Sequence[float] | None = None,
        observed_5d_mask: Sequence[bool] | None = None,
        observed_pulse_r: Mapping[str, Any] | None = None,
        end_qv: np.ndarray | Sequence[Sequence[float]] | None = None,
        end_qv_mask: bool = False,
        observed_p2d_state: Mapping[str, float] | None = None,
        observed_p2d_std: Mapping[str, float] | None = None,
        resample: bool = True,
    ) -> dict[str, Any]:
        """Assimilate a genuine RPT / P2D anchor checkpoint into SEI 2D and Twin 9D beliefs."""
        source = _validate_real_observation_source(
            observation_source, caller="TrackAClosedLoopCoordinator.assimilate_rpt_interval"
        )
        if self.twin_estimator is not None and self.twin_belief is not None:
            completed_states = [
                rec["p2d_state"]
                for rec in particle_predictions
                if rec.get("status") == "completed" and isinstance(rec.get("p2d_state"), Mapping)
            ]
            if completed_states:
                ensemble_mean: dict[str, float] = {}
                ensemble_std: dict[str, float] = {}
                for key in self.twin_estimator.state_feature_names:
                    vals = [
                        float(st[key])
                        for st in completed_states
                        if key in st and _is_finite_number(st[key])
                    ]
                    if vals:
                        ensemble_mean[key] = float(np.mean(vals))
                        ensemble_std[key] = float(np.std(vals))
                if ensemble_mean:
                    self.twin_belief = self.twin_estimator.predict(
                        self.twin_belief,
                        ensemble_mean,
                        proposed_next_std=ensemble_std,
                    )

        updated_sei, sei_summary = self.sei_filter.update(
            self.sei_belief,
            observed_observables=observed_observables,
            particle_predictions=particle_predictions,
            observation_source=source,
            active_observables=active_observables,
            obs_noise_scales=obs_noise_scales,
            observed_5d=observed_5d,
            observed_5d_mask=observed_5d_mask,
            observed_pulse_r=observed_pulse_r,
            end_qv=end_qv,
            end_qv_mask=end_qv_mask,
            resample=resample,
        )
        self.sei_belief = updated_sei

        twin_report: dict[str, Any] | None = None
        if self.twin_estimator is not None and self.twin_belief is not None and observed_p2d_state is not None:
            _scan_oracle_keys(observed_p2d_state, path="observed_p2d_state")
            self.twin_belief = self.twin_estimator.update(
                self.twin_belief,
                dict(observed_p2d_state),
                observation_source=source,
                observation_std=dict(observed_p2d_std) if observed_p2d_std is not None else None,
            )
            twin_report = {
                "mean": dict(self.twin_belief.mean),
                "std": dict(self.twin_belief.std),
                "anchors": dict(self.twin_belief.anchors),
                "rpt_count": int(self.twin_belief.rpt_count),
                "ess": float(self.twin_belief.ess_history[-1]) if self.twin_belief.ess_history else None,
                "residual_source_counts": dict(self.twin_estimator.residual_model.update_counts_by_source),
            }

        return {
            "status": "assimilated",
            "observation_source": source,
            "sei_update": sei_summary,
            "twin_update": twin_report,
            "eleven_d_context_untouched": True,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "eleven_d_context": dict(self.eleven_d_context),
            "sei_filter": self.sei_filter.to_dict(),
            "sei_belief": self.sei_belief.to_dict(),
            "twin_estimator": self.twin_estimator.to_dict() if self.twin_estimator is not None else None,
            "twin_belief": self.twin_belief.to_dict() if self.twin_belief is not None else None,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrackAClosedLoopCoordinator":
        sei_filter = TrackASeiParticleFilter.from_dict(data["sei_filter"])
        sei_belief = TrackASeiBeliefState.from_dict(data["sei_belief"])
        twin_est_data = data.get("twin_estimator")
        twin_belief_data = data.get("twin_belief")
        twin_est = TwinEstimator.from_dict(dict(twin_est_data)) if twin_est_data is not None else None
        twin_belief = TwinBeliefState.from_dict(dict(twin_belief_data)) if twin_belief_data is not None else None
        return cls(
            sei_filter=sei_filter,
            sei_belief=sei_belief,
            twin_estimator=twin_est,
            twin_belief=twin_belief,
            eleven_d_context=data.get("eleven_d_context"),
        )

    def save_checkpoint(self, path: str | Path) -> None:
        write_json_atomic(Path(path).expanduser().resolve(), self.to_dict())

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> "TrackAClosedLoopCoordinator":
        payload = json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8"))
        return cls.from_dict(payload)


def _resolve_track_a_paths(
    *,
    data_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    simulation_config_path: str | Path | None = None,
    prior_config_path: str | Path | None = None,
    eleven_d_prior_config_path: str | Path | None = None,
) -> tuple[Path, Path, Path, Path, Path]:
    return (
        Path(data_dir or data_root()).expanduser().resolve(),
        Path(results_dir or results_root()).expanduser().resolve(),
        Path(simulation_config_path or (PROJECT_ROOT / "configs" / "mscc_simulation.json")).resolve(),
        Path(prior_config_path or DEFAULT_PRIOR_PATH).resolve(),
        Path(eleven_d_prior_config_path or (PROJECT_ROOT / "configs" / "sbi_0p1c_prior.json")).resolve(),
    )


def prepare_track_a_ensemble(
    *,
    output_dir: str | Path,
    cell_id: int,
    start_rpt_cycle: int,
    end_rpt_cycle: int,
    action: Sequence[float] | None = None,
    action_schedule: Sequence[Sequence[float]] | None = None,
    cycles: int | None = None,
    n_particles: int = 32,
    seed: int = 2026,
    weak_eval_policy: str = "fixed_prior_mode",
    checkpoint_path: str | Path | None = None,
    resume_checkpoint_path: str | Path | None = None,
    prior_config_path: str | Path | None = None,
    init_twin: bool = False,
    twin_init_soh: float | None = None,
    eleven_d_source: str = "conditional_sbi",
    eleven_d_model_dir: str | Path | None = None,
    eleven_d_info: Mapping[str, Any] | None = None,
    start_observation_qv: Any | None = None,
    protocol_history: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Generate ``track_a_design.json`` for sequential or 1-CPU parallel Track A particle replay."""
    cid, start_rpt, end_rpt = validate_adjacent_rpt_pair(cell_id, start_rpt_cycle, end_rpt_cycle)
    schedule = expand_action_schedule(action=action, action_schedule=action_schedule, cycles=cycles)
    out_path = Path(output_dir).expanduser().resolve()
    if out_path.exists() and not dry_run:
        raise FileExistsError(f"Refusing to overwrite existing Track A output directory: {out_path}")

    resolved_prior = Path(prior_config_path or DEFAULT_PRIOR_PATH).resolve()
    if resume_checkpoint_path is not None:
        coordinator = TrackAClosedLoopCoordinator.load_checkpoint(resume_checkpoint_path)
        sei_filter = coordinator.sei_filter
        sei_belief = coordinator.sei_belief
        if sei_belief.sei_particles_log10.shape[0] != n_particles:
            resampled = sei_filter.sample_joint_7d_draws(sei_belief, n_draws=n_particles)
            sei_belief = TrackASeiBeliefState.from_particle_array(
                particles_log10=resampled,
                prior_specs=sei_filter.prior_specs,
                observable_names=sei_filter.observable_names,
                obs_noise_scales=sei_filter.obs_noise_scales,
                noise_scales_version=sei_filter.noise_scales_version,
                noise_calibrated_from_hardware=sei_filter.noise_calibrated_from_hardware,
                weak_eval_policy=weak_eval_policy,
                lineage={**sei_belief.lineage, "resumed_from": str(resume_checkpoint_path)},
            )
            coordinator.sei_belief = sei_belief
    else:
        sei_filter = TrackASeiParticleFilter(
            n_particles=n_particles,
            seed=seed,
            prior_path=resolved_prior,
            weak_eval_policy=weak_eval_policy,
            lineage={"cell_id": cid, "start_rpt_cycle": start_rpt, "end_rpt_cycle": end_rpt},
        )
        sei_belief = sei_filter.initialize()
        twin_est: TwinEstimator | None = None
        twin_bel: TwinBeliefState | None = None
        if init_twin:
            from lifecycle.contracts import P2D_STATE_KEYS

            twin_est = TwinEstimator(
                feature_names=P2D_STATE_KEYS,
                process_noise={
                    "soh": 0.25,
                    "resistance_ohm": 0.001,
                    "temperature_k": 0.2,
                    "throughput_ah": 1.0,
                    "lli_pct": 0.15,
                    "lam_ne_pct": 0.15,
                    "lam_pe_pct": 0.15,
                    "soh_trend": 0.05,
                    "resistance_trend": 0.0005,
                },
                observation_noise={"soh": 0.30, "temperature_k": 0.50},
                rng_seed=int(sei_filter.seed),
                lineage={"cell_id": cid, "start_rpt_cycle": start_rpt, "end_rpt_cycle": end_rpt},
            )
            init_soh_val = float(twin_init_soh) if twin_init_soh is not None else 90.0
            twin_bel = twin_est.initialize(
                initial_mean={"soh": init_soh_val, "temperature_k": 298.15},
                initial_std={"soh": 0.5, "temperature_k": 0.2},
            )
        coordinator = TrackAClosedLoopCoordinator(
            sei_filter=sei_filter,
            sei_belief=sei_belief,
            twin_estimator=twin_est,
            twin_belief=twin_bel,
            eleven_d_context={"cell_id": cid, "start_rpt_cycle": start_rpt, "end_rpt_cycle": end_rpt},
        )

    theta_matrix = sei_filter.sample_forward_particles(sei_belief, weak_eval_policy=weak_eval_policy)
    schedule_list = [[float(v) for v in act] for act in schedule]
    resolved_endpoint_ckpt = (
        str(Path(checkpoint_path).expanduser().resolve()) if checkpoint_path is not None else None
    )
    resolved_11d_model = (
        str(Path(eleven_d_model_dir).expanduser().resolve()) if eleven_d_model_dir is not None else None
    )
    serializable_11d_info = dict(eleven_d_info) if eleven_d_info is not None else None
    serializable_start_qv = (
        np.asarray(start_observation_qv, dtype=np.float32).tolist()
        if start_observation_qv is not None
        else None
    )
    if serializable_11d_info is not None or resolved_11d_model is not None:
        coordinator.eleven_d_context = {
            **coordinator.eleven_d_context,
            "cell_id": cid,
            "start_rpt_cycle": start_rpt,
            "end_rpt_cycle": end_rpt,
            "eleven_d_source": eleven_d_source,
            "eleven_d_model_dir": resolved_11d_model,
            "eleven_d_info": serializable_11d_info,
        }
    particle_designs = [
        {
            "particle_index": int(i),
            "sample_index": int(i),
            "sample_role": "track_a_particle",
            "cell_id": cid,
            "start_rpt_cycle": start_rpt,
            "end_rpt_cycle": end_rpt,
            "checkpoint_path": resolved_endpoint_ckpt,
            "theta_log10": [float(v) for v in theta_matrix[i]],
            "action_schedule": schedule_list,
            "eleven_d_source": eleven_d_source,
            "eleven_d_model_dir": resolved_11d_model,
            "eleven_d_info": serializable_11d_info,
            "start_observation_qv": serializable_start_qv,
            "protocol_history": protocol_history,
        }
        for i in range(theta_matrix.shape[0])
    ]
    design = {
        "schema_version": 1,
        "purpose": "track_a_sei_particle_filter",
        "cell_id": cid,
        "start_rpt_cycle": start_rpt,
        "end_rpt_cycle": end_rpt,
        "n_particles": int(theta_matrix.shape[0]),
        "cycles": len(schedule_list),
        "seed": int(sei_filter.seed),
        "weak_eval_policy": weak_eval_policy,
        "prior_source": str(resolved_prior),
        "resume_checkpoint_path": str(resume_checkpoint_path) if resume_checkpoint_path else None,
        "initial_coordinator": coordinator.to_dict(),
        "particles": particle_designs,
        "identifiable_subspace_only": True,
        "weak_dimensions_contracted": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    if dry_run:
        return {
            "status": "dry_run",
            "cell_id": cid,
            "start_rpt_cycle": start_rpt,
            "end_rpt_cycle": end_rpt,
            "n_particles": int(theta_matrix.shape[0]),
            "cycles": len(schedule_list),
            "weak_eval_policy": weak_eval_policy,
            "identifiable_parameter_names": list(IDENTIFIABLE_SEI_PARAMETER_NAMES),
            "prior_dominated_parameter_names": list(PRIOR_DOMINATED_WEAK_PARAMETER_NAMES),
            "output_dir": str(out_path),
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    out_path.mkdir(parents=True, exist_ok=False)
    (out_path / "particles").mkdir(parents=True, exist_ok=True)
    write_json_atomic(out_path / "track_a_design.json", design)
    return {
        "status": "design_prepared",
        "cell_id": cid,
        "start_rpt_cycle": start_rpt,
        "end_rpt_cycle": end_rpt,
        "n_particles": int(theta_matrix.shape[0]),
        "cycles": len(schedule_list),
        "output_dir": str(out_path),
        "design_path": str(out_path / "track_a_design.json"),
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _execute_particle_forward(
    sample: Mapping[str, Any],
    *,
    builder: Callable[[Mapping[str, Any]], Any],
) -> dict[str, Any]:
    idx = int(sample["particle_index"])
    try:
        engine = builder(sample)
        cycle_records: list[dict[str, Any]] = []
        status = "completed"
        reason = "completed"
        for action in sample["action_schedule"]:
            raw_res = engine.run_cycle(action)
            rec = raw_res.as_record() if hasattr(raw_res, "as_record") else dict(raw_res)
            cycle_records.append(rec)
            if rec.get("status") != "completed":
                status = str(rec.get("status", "solver_failure"))
                reason = str(rec.get("terminal_reason", "cycle_failed"))
                break

        y_obs: dict[str, float] | None = None
        end_qv: list[list[float]] | None = None
        p2d_state: dict[str, float] | None = None
        if status == "completed":
            diag = engine.run_0p1c_capacity_qv_diagnostic()
            if diag.get("status", "completed") != "completed":
                status = str(diag.get("status", "solver_failure"))
                reason = str(diag.get("terminal_reason", "diagnostic_failed"))
            else:
                start_cap = float(
                    getattr(engine, "_baseline_0p1c_discharge_capacity_ah", None)
                    or getattr(engine, "_zero_anchor_discharge_capacity_ah", 3.5)
                    or 3.5
                )
                y_obs = extract_mscc_external_observables(
                    cycle_records=cycle_records,
                    end_0p1c_diagnostic=diag,
                    start_capacity_ah=start_cap,
                )
                qv_summary = diag.get("qv_summary") or {}
                if qv_summary.get("model_encoded_qv") is not None:
                    qv_arr = np.asarray(qv_summary["model_encoded_qv"], dtype=np.float64)
                    if qv_arr.shape == (100, 2) and np.isfinite(qv_arr).all():
                        end_qv = qv_arr.tolist()
                nom_soh = diag.get("nominal_soh")
                p2d_state = {
                    "soh": 100.0 * float(nom_soh) if nom_soh is not None else 100.0 * y_obs["end_discharge_capacity_ah"] / 3.5,
                    "temperature_k": float(y_obs["max_temperature_k"]),
                }
        return {
            "particle_index": idx,
            "theta_log10": list(sample["theta_log10"]),
            "status": status,
            "terminal_reason": reason,
            "y_obs": y_obs,
            "end_qv": end_qv,
            "p2d_state": p2d_state,
        }
    except Exception as exc:
        return {
            "particle_index": idx,
            "theta_log10": list(sample["theta_log10"]),
            "status": "exception",
            "terminal_reason": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "y_obs": None,
            "end_qv": None,
            "p2d_state": None,
        }


def run_track_a_particle(
    *,
    output_dir: str | Path,
    particle_index: int,
    engine_builder: Callable[[Mapping[str, Any]], Any] | None = None,
    data_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    simulation_config_path: str | Path | None = None,
    eleven_d_prior_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute one prepared Track A P2D particle on 1 CPU and save atomically."""
    if isinstance(particle_index, bool) or not isinstance(particle_index, int):
        raise ValueError(f"particle_index must be an integer, got {particle_index!r}")
    out_path = Path(output_dir).expanduser().resolve()
    design_path = out_path / "track_a_design.json"
    if not design_path.is_file():
        raise FileNotFoundError(f"Prepared Track A design not found: {design_path}")
    design = json.loads(design_path.read_text(encoding="utf-8"))
    particles = design["particles"]
    if particle_index < 0 or particle_index >= len(particles):
        raise IndexError(f"particle_index {particle_index} out of range [0, {len(particles) - 1}]")

    particle_out = out_path / "particles" / f"particle_{particle_index:03d}.json"
    if particle_out.exists():
        raise FileExistsError(f"Refusing to overwrite existing particle record: {particle_out}")

    resolved_data, resolved_results, resolved_sim_cfg, _, resolved_11d_cfg = _resolve_track_a_paths(
        data_dir=data_dir,
        results_dir=results_dir,
        simulation_config_path=simulation_config_path,
        eleven_d_prior_config_path=eleven_d_prior_config_path,
    )
    builder = engine_builder or (
        lambda sample: _default_real_engine_builder(
            sample,
            data_dir=resolved_data,
            results_dir=resolved_results,
            simulation_config_path=resolved_sim_cfg,
            eleven_d_prior_config_path=resolved_11d_cfg,
        )
    )
    record = _execute_particle_forward(particles[particle_index], builder=builder)
    write_json_atomic(particle_out, record)
    return record


def aggregate_track_a_update(
    *,
    output_dir: str | Path,
    target_observation: Mapping[str, Any] | None = None,
    target_observation_path: str | Path | None = None,
    observation_source: str | None = None,
) -> dict[str, Any]:
    """Aggregate sharded Track A particle forwards, update SEI 2D posterior, and save checkpoint."""
    out_path = Path(output_dir).expanduser().resolve()
    design_path = out_path / "track_a_design.json"
    if not design_path.is_file():
        raise FileNotFoundError(f"Prepared Track A design not found: {design_path}")
    summary_path = out_path / "track_a_summary.json"
    if summary_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing Track A summary: {summary_path}")

    if target_observation is None and target_observation_path is not None:
        target_observation = json.loads(
            Path(target_observation_path).expanduser().resolve().read_text(encoding="utf-8")
        )
    if target_observation is None:
        raise ValueError("Provide target_observation or target_observation_path to aggregate Track A update")

    design = json.loads(design_path.read_text(encoding="utf-8"))
    n_particles = int(design["n_particles"])
    records: list[dict[str, Any]] = []
    missing: list[int] = []
    for idx in range(n_particles):
        p_path = out_path / "particles" / f"particle_{idx:03d}.json"
        if not p_path.is_file():
            missing.append(idx)
        else:
            records.append(json.loads(p_path.read_text(encoding="utf-8")))
    if missing:
        raise FileNotFoundError(
            f"Cannot aggregate Track A update: missing {len(missing)}/{n_particles} particle files "
            f"(first missing indices: {missing[:10]})"
        )

    coordinator = TrackAClosedLoopCoordinator.from_dict(design["initial_coordinator"])
    source = str(observation_source or target_observation.get("observation_source") or "unspecified")
    observables = target_observation.get("observables", target_observation.get("y_obs", {}))
    report = coordinator.assimilate_rpt_interval(
        observed_observables=observables,
        particle_predictions=records,
        observation_source=source,
        active_observables=target_observation.get("active_observables"),
        obs_noise_scales=target_observation.get("obs_noise_scales"),
        observed_5d=target_observation.get("observed_5d"),
        observed_5d_mask=target_observation.get("observed_5d_mask"),
        observed_pulse_r=target_observation.get("observed_pulse_r"),
        end_qv=target_observation.get("end_qv"),
        end_qv_mask=bool(target_observation.get("end_qv_mask", False)),
        observed_p2d_state=target_observation.get("observed_p2d_state"),
        observed_p2d_std=target_observation.get("observed_p2d_std"),
    )

    coordinator.save_checkpoint(out_path / "track_a_checkpoint.json")
    write_json_atomic(out_path / "track_a_particles.json", records)
    sei_up = report["sei_update"]
    summary = {
        "schema_version": 1,
        "purpose": "track_a_sei_particle_filter_update",
        "cell_id": int(design["cell_id"]),
        "start_rpt_cycle": int(design["start_rpt_cycle"]),
        "end_rpt_cycle": int(design["end_rpt_cycle"]),
        "n_particles": n_particles,
        "completed_particles": sum(1 for r in records if r.get("status") == "completed"),
        "failed_particles": len(sei_up["failed_particle_indices"]),
        "checkpoint_path": str(out_path / "track_a_checkpoint.json"),
        **sei_up,
        "twin_update": report["twin_update"],
    }
    write_json_atomic(summary_path, summary)
    return summary


def run_track_a_interval(
    *,
    output_dir: str | Path,
    cell_id: int,
    start_rpt_cycle: int,
    end_rpt_cycle: int,
    action: Sequence[float] | None = None,
    action_schedule: Sequence[Sequence[float]] | None = None,
    cycles: int | None = None,
    n_particles: int = 32,
    seed: int = 2026,
    weak_eval_policy: str = "fixed_prior_mode",
    checkpoint_path: str | Path | None = None,
    resume_checkpoint_path: str | Path | None = None,
    target_observation: Mapping[str, Any] | None = None,
    target_observation_path: str | Path | None = None,
    observation_source: str | None = None,
    engine_builder: Callable[[Mapping[str, Any]], Any] | None = None,
    data_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    simulation_config_path: str | Path | None = None,
    prior_config_path: str | Path | None = None,
    eleven_d_prior_config_path: str | Path | None = None,
    init_twin: bool = False,
    twin_init_soh: float | None = None,
    eleven_d_source: str = "conditional_sbi",
    eleven_d_model_dir: str | Path | None = None,
    eleven_d_info: Mapping[str, Any] | None = None,
    start_observation_qv: Any | None = None,
    protocol_history: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run full prepare -> sequential particles -> aggregate Track A interval update."""
    resolved_target = target_observation
    if not dry_run:
        if resolved_target is None and target_observation_path is not None:
            resolved_target = json.loads(
                Path(target_observation_path).expanduser().resolve().read_text(encoding="utf-8")
            )
        if resolved_target is None:
            raise ValueError(
                "Provide target_observation or target_observation_path before running Track A interval."
            )
        _validate_real_observation_source(
            str(observation_source or resolved_target.get("observation_source") or "unspecified"),
            caller="run_track_a_interval",
        )

    prep = prepare_track_a_ensemble(
        output_dir=output_dir,
        cell_id=cell_id,
        start_rpt_cycle=start_rpt_cycle,
        end_rpt_cycle=end_rpt_cycle,
        action=action,
        action_schedule=action_schedule,
        cycles=cycles,
        n_particles=n_particles,
        seed=seed,
        weak_eval_policy=weak_eval_policy,
        checkpoint_path=checkpoint_path,
        resume_checkpoint_path=resume_checkpoint_path,
        prior_config_path=prior_config_path,
        init_twin=init_twin,
        twin_init_soh=twin_init_soh,
        eleven_d_source=eleven_d_source,
        eleven_d_model_dir=eleven_d_model_dir,
        eleven_d_info=eleven_d_info,
        start_observation_qv=start_observation_qv,
        protocol_history=protocol_history,
        dry_run=dry_run,
    )
    if dry_run:
        return prep
    for idx in range(int(prep["n_particles"])):
        run_track_a_particle(
            output_dir=output_dir,
            particle_index=idx,
            engine_builder=engine_builder,
            data_dir=data_dir,
            results_dir=results_dir,
            simulation_config_path=simulation_config_path,
            eleven_d_prior_config_path=eleven_d_prior_config_path,
        )
    return aggregate_track_a_update(
        output_dir=output_dir,
        target_observation=resolved_target,
        observation_source=observation_source,
    )


def infer_adjacent_rpt_track_a_seven_d(
    *,
    track_a_checkpoint_path: str | Path | None = None,
    coordinator: TrackAClosedLoopCoordinator | None = None,
    prior_config_path: str | Path | None = None,
    seven_d_mode: str = "posterior_mean",
    weak_eval_policy: str = "fixed_prior_mode",
    n_particles: int = 32,
    seed: int = 1106,
    draw_index: int = 0,
) -> dict[str, Any]:
    """Extract a 7D log10 parameter vector from Track A SEI-2D belief + 5D prior."""
    if seven_d_mode not in {"posterior_mean", "draw"}:
        raise ValueError(f"seven_d_mode must be 'posterior_mean' or 'draw', got {seven_d_mode!r}")
    if weak_eval_policy not in VALID_WEAK_EVAL_POLICIES:
        raise ValueError(f"Unknown weak_eval_policy {weak_eval_policy!r}")
    if isinstance(draw_index, bool) or not isinstance(draw_index, int) or draw_index < 0:
        raise ValueError(f"draw_index must be a non-negative integer, got {draw_index!r}")
    if isinstance(n_particles, bool) or not isinstance(n_particles, int) or n_particles < 1:
        raise ValueError(f"n_particles must be >= 1, got {n_particles!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    resolved_ckpt = (
        Path(track_a_checkpoint_path).expanduser().resolve()
        if track_a_checkpoint_path is not None
        else None
    )
    if coordinator is not None:
        active_coord = coordinator
    elif resolved_ckpt is not None:
        active_coord = TrackAClosedLoopCoordinator.load_checkpoint(resolved_ckpt)
    else:
        resolved_prior = Path(prior_config_path or DEFAULT_PRIOR_PATH).expanduser().resolve()
        sei_filter = TrackASeiParticleFilter(
            n_particles=int(n_particles),
            seed=int(seed),
            prior_path=resolved_prior,
            weak_eval_policy=weak_eval_policy,
        )
        active_coord = TrackAClosedLoopCoordinator(
            sei_filter=sei_filter,
            sei_belief=sei_filter.initialize(),
        )

    sei_filter = active_coord.sei_filter
    belief = active_coord.sei_belief
    if seven_d_mode == "posterior_mean":
        chosen = np.asarray(belief.posterior_mean_log10, dtype=np.float64).copy()
        seven_d_role = "track_a_sei2d_posterior_mean"
        mean_role: str | None = "track_a_sei2d_factorized_summary"
    else:
        n_req = max(int(belief.sei_particles_log10.shape[0]), int(draw_index) + 1)
        draws = sei_filter.sample_joint_7d_draws(belief, n_draws=n_req)
        chosen = np.asarray(draws[int(draw_index)], dtype=np.float64).copy()
        seven_d_role = "track_a_posterior_draw"
        mean_role = None

    if weak_eval_policy == "fixed_prior_mode":
        for spec, global_i in zip(sei_filter.weak_specs, WEAK_PARAM_INDICES):
            chosen[global_i] = float(spec.mode)

    if chosen.shape != (len(PARAMETER_ORDER),) or not np.isfinite(chosen).all():
        raise ValueError(f"inferred Track A 7D vector must be 7 finite scalars, got {chosen!r}")

    source_kind = (
        "track_a_checkpoint"
        if resolved_ckpt is not None or int(belief.interval_count) > 0
        else "track_a_registered_7d_prior"
    )
    return {
        "seven_d_log10": [float(v) for v in chosen],
        "seven_d_source": "track_a",
        "seven_d_source_kind": source_kind,
        "seven_d_mode": seven_d_mode,
        "seven_d_role": seven_d_role,
        "posterior_mean_role": mean_role,
        "weak_eval_policy": weak_eval_policy,
        "identifiable_subspace_only": True,
        "weak_dimensions_contracted": False,
        "noise_scales_version": str(belief.noise_scales_version),
        "noise_calibrated_from_hardware": bool(belief.noise_calibrated_from_hardware),
        "interval_count": int(belief.interval_count),
        "num_samples": int(belief.sei_particles_log10.shape[0]),
        "accepted_sample_count": int(belief.sei_particles_log10.shape[0]),
        "draw_index": int(draw_index) if seven_d_mode == "draw" else None,
        "seed": int(sei_filter.seed),
        "track_a_checkpoint_path": str(resolved_ckpt) if resolved_ckpt is not None else None,
        "prior_source": str(sei_filter.prior_path),
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
