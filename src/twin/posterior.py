from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


DEFAULT_MONOTONIC_DEGRADATION_KEYS: tuple[str, ...] = (
    "lli_pct",
    "lam_ne_pct",
    "lam_pe_pct",
)
NON_NEGATIVE_STATE_KEYS: tuple[str, ...] = (
    *DEFAULT_MONOTONIC_DEGRADATION_KEYS,
    "throughput_ah",
)
ALLOWED_OBSERVATION_SOURCES: frozenset[str] = frozenset({"real_rpt", "real_p2d_anchor"})


def _is_finite_number(value: Any) -> bool:
    if value is None:
        return False
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _validate_real_observation_source(source: str, *, caller: str) -> str:
    if not isinstance(source, str) or source not in ALLOWED_OBSERVATION_SOURCES:
        raise ValueError(
            f"{caller} requires observation_source in {sorted(ALLOWED_OBSERVATION_SOURCES)}; "
            f"got {source!r}. Refusing surrogate or unspecified observation update."
        )
    return source


def _weighted_mean_and_std(
    particles: np.ndarray,
    weights: np.ndarray,
    std_floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    mean = np.sum(weights[:, None] * particles, axis=0)
    centered = particles - mean[None, :]
    var = np.sum(weights[:, None] * (centered * centered), axis=0)
    std = np.maximum(np.sqrt(np.maximum(var, 0.0)), float(std_floor))
    return mean, std


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = int(len(weights))
    positions = (float(rng.uniform(0.0, 1.0)) + np.arange(n, dtype=np.float64)) / float(n)
    cumulative = np.cumsum(weights)
    cumulative[-1] = 1.0
    return np.searchsorted(cumulative, positions, side="right").clip(0, n - 1)


def _orthogonal_centered_noise(
    dx: np.ndarray,
    weights: np.ndarray,
    target_std: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if target_std <= 0.0:
        return np.zeros_like(dx)
    var_dx = float(np.sum(weights * dx * dx))
    for _ in range(3):
        raw = rng.normal(0.0, 1.0, size=len(dx))
        raw -= float(np.sum(weights * raw))
        if var_dx > 1e-24:
            proj = float(np.sum(weights * dx * raw)) / var_dx
            raw -= proj * dx
            raw -= float(np.sum(weights * raw))
        norm = float(np.sqrt(np.sum(weights * raw * raw)))
        if norm > 1e-12:
            return raw * (float(target_std) / norm)
    return np.zeros_like(dx)


@dataclass
class TwinBeliefState:
    mean: dict[str, float]
    std: dict[str, float]
    particles: np.ndarray | None = None
    weights: np.ndarray | None = None
    state_feature_names: tuple[str, ...] = ()
    anchors: dict[str, float] = field(default_factory=dict)
    step_count: int = 0
    rpt_count: int = 0
    ess_history: list[float] = field(default_factory=list)
    lineage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": {k: float(v) for k, v in self.mean.items()},
            "std": {k: float(v) for k, v in self.std.items()},
            "particles": self.particles.tolist() if self.particles is not None else None,
            "weights": self.weights.tolist() if self.weights is not None else None,
            "state_feature_names": list(self.state_feature_names),
            "anchors": {k: float(v) for k, v in self.anchors.items()},
            "step_count": int(self.step_count),
            "rpt_count": int(self.rpt_count),
            "ess_history": [float(v) for v in self.ess_history],
            "lineage": dict(self.lineage),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TwinBeliefState:
        raw_particles = data.get("particles")
        raw_weights = data.get("weights")
        return cls(
            mean={k: float(v) for k, v in dict(data.get("mean", {})).items()},
            std={k: float(v) for k, v in dict(data.get("std", {})).items()},
            particles=(
                np.asarray(raw_particles, dtype=np.float64) if raw_particles is not None else None
            ),
            weights=np.asarray(raw_weights, dtype=np.float64) if raw_weights is not None else None,
            state_feature_names=tuple(data.get("state_feature_names", ())),
            anchors={k: float(v) for k, v in dict(data.get("anchors", {})).items()},
            step_count=int(data.get("step_count", 0)),
            rpt_count=int(data.get("rpt_count", 0)),
            ess_history=[float(v) for v in data.get("ess_history", [])],
            lineage=dict(data.get("lineage", {})),
        )


class ResidualModel:
    def __init__(
        self,
        feature_names: list[str],
        alpha: float = 0.1,
        initial_bias: dict[str, float] | None = None,
        initial_scale: dict[str, float] | None = None,
        last_update_source: str | None = None,
        update_counts_by_source: dict[str, int] | None = None,
    ):
        self.feature_names = list(feature_names)
        self.alpha = float(alpha)
        self.bias = {name: float((initial_bias or {}).get(name, 0.0)) for name in self.feature_names}
        self.scale = {name: float((initial_scale or {}).get(name, 0.0)) for name in self.feature_names}
        self.last_update_source = last_update_source
        self.update_counts_by_source = {
            str(k): int(v) for k, v in dict(update_counts_by_source or {}).items()
        }

    def update(
        self,
        predicted: dict[str, float],
        observed: dict[str, float],
        *,
        source: str = "real_p2d_anchor",
    ) -> None:
        if source not in ALLOWED_OBSERVATION_SOURCES:
            raise ValueError(
                f"ResidualModel.update requires source in {sorted(ALLOWED_OBSERVATION_SOURCES)}; "
                f"got {source!r}"
            )
        updated_any = False
        for name in self.feature_names:
            if name == "uncertainty_score" or name not in predicted or name not in observed:
                continue
            if not (_is_finite_number(predicted[name]) and _is_finite_number(observed[name])):
                continue
            residual = float(observed[name]) - float(predicted[name])
            self.bias[name] = (1 - self.alpha) * self.bias[name] + self.alpha * residual
            spread = abs(residual - self.bias[name])
            self.scale[name] = (1 - self.alpha) * self.scale[name] + self.alpha * spread
            updated_any = True
        if updated_any:
            self.last_update_source = source
            self.update_counts_by_source[source] = self.update_counts_by_source.get(source, 0) + 1

    def apply(self, predicted: dict[str, float]) -> dict[str, float]:
        return {
            name: float(predicted.get(name, 0.0) + self.bias.get(name, 0.0))
            for name in self.feature_names
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "alpha": self.alpha,
            "bias": dict(self.bias),
            "scale": dict(self.scale),
            "last_update_source": self.last_update_source,
            "update_counts_by_source": dict(self.update_counts_by_source),
        }

    def save_to_json(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any], alpha: float = 0.1) -> ResidualModel:
        feature_names = data.get("feature_names") or data.get("features")
        bias = data.get("mean_bias") or data.get("bias", {})
        scale = data.get("std_bias") or data.get("scale", {})
        if not feature_names:
            feature_names = sorted(list(bias.keys()))
        return cls(
            feature_names=list(feature_names),
            alpha=float(data.get("alpha", alpha)),
            initial_bias=bias,
            initial_scale=scale,
            last_update_source=data.get("last_update_source"),
            update_counts_by_source=data.get("update_counts_by_source"),
        )

    @classmethod
    def load_from_json(cls, path: Path | str, alpha: float = 0.1) -> ResidualModel:
        p = Path(path)
        with open(p, "r") as f:
            data = json.load(f)
        return cls.from_dict(data, alpha=alpha)


class TwinEstimator:
    def __init__(
        self,
        feature_names: Sequence[str],
        process_noise: Mapping[str, float],
        posterior_std_floor: float = 1e-4,
        residual_model: ResidualModel | None = None,
        rng_seed: int = 0,
        *,
        n_particles: int = 256,
        ess_threshold_ratio: float = 0.5,
        observation_noise: Mapping[str, float] | None = None,
        uncertainty_scales: Mapping[str, float] | None = None,
        uncertainty_scales_version: str | None = None,
        lineage: Mapping[str, Any] | None = None,
    ):
        self.feature_names = list(feature_names)
        self.state_feature_names = tuple(
            name for name in self.feature_names if name != "uncertainty_score"
        )
        if not self.state_feature_names:
            raise ValueError("TwinEstimator requires at least one physical state feature")
        self.process_noise = {name: float(process_noise.get(name, 0.0)) for name in self.feature_names}
        self.posterior_std_floor = float(posterior_std_floor)
        if self.posterior_std_floor <= 0.0:
            raise ValueError("posterior_std_floor must be strictly positive")
        self.n_particles = int(n_particles)
        if self.n_particles < 4:
            raise ValueError("n_particles must be at least 4")
        self.ess_threshold_ratio = float(ess_threshold_ratio)
        if not (0.0 < self.ess_threshold_ratio <= 1.0):
            raise ValueError("ess_threshold_ratio must lie in (0, 1]")
        self.observation_noise = {
            name: float(observation_noise[name])
            for name in self.state_feature_names
            if observation_noise is not None and name in observation_noise
        }
        self.rng_seed = int(rng_seed)
        self.residual_model = residual_model or ResidualModel(feature_names=self.feature_names)
        self._rng = np.random.default_rng(self.rng_seed)

        if uncertainty_scales is not None:
            missing = [name for name in self.state_feature_names if name not in uncertainty_scales]
            if missing:
                raise ValueError(f"uncertainty_scales missing physical state keys: {missing}")
            validated_scales: dict[str, float] = {}
            for name in self.state_feature_names:
                val = float(uncertainty_scales[name])
                if not np.isfinite(val) or val <= 0.0:
                    raise ValueError(
                        f"Invalid uncertainty_scales[{name!r}]={val}; must be finite and > 0"
                    )
                validated_scales[name] = val
            self.uncertainty_scales: dict[str, float] | None = validated_scales
            self.scales_calibrated = True
            self.uncertainty_scales_version = (
                str(uncertainty_scales_version)
                if uncertainty_scales_version
                else "user_supplied_v1"
            )
        else:
            self.uncertainty_scales = None
            self.scales_calibrated = False
            self.uncertainty_scales_version = (
                str(uncertainty_scales_version)
                if uncertainty_scales_version
                else "uncalibrated_unit_fallback"
            )
        self.base_lineage = dict(lineage or {})

    def _effective_scales(self) -> dict[str, float]:
        if self.uncertainty_scales is not None:
            return self.uncertainty_scales
        return {name: 1.0 for name in self.state_feature_names}

    def compute_uncertainty_score(self, std_dict: Mapping[str, float]) -> float:
        scales = self._effective_scales()
        normalized_sq = [
            (max(float(std_dict.get(name, 0.0)), 0.0) / scales[name]) ** 2
            for name in self.state_feature_names
        ]
        return float(np.sqrt(np.mean(normalized_sq)))

    def _sync_dicts(
        self,
        particles: np.ndarray,
        weights: np.ndarray,
    ) -> tuple[dict[str, float], dict[str, float]]:
        mean_vec, std_vec = _weighted_mean_and_std(particles, weights, self.posterior_std_floor)
        mean = {name: float(mean_vec[j]) for j, name in enumerate(self.state_feature_names)}
        std = {name: float(std_vec[j]) for j, name in enumerate(self.state_feature_names)}
        if "uncertainty_score" in self.feature_names:
            mean["uncertainty_score"] = self.compute_uncertainty_score(std)
            std["uncertainty_score"] = 0.0
        return mean, std

    def _ensure_particles(self, belief: TwinBeliefState) -> tuple[np.ndarray, np.ndarray]:
        if (
            belief.particles is not None
            and belief.weights is not None
            and tuple(belief.state_feature_names) == self.state_feature_names
            and belief.particles.shape == (self.n_particles, len(self.state_feature_names))
            and belief.weights.shape == (self.n_particles,)
        ):
            weights = np.asarray(belief.weights, dtype=np.float64)
            weights = np.maximum(weights, 0.0)
            weight_sum = float(np.sum(weights))
            if weight_sum > 0.0:
                return np.asarray(belief.particles, dtype=np.float64).copy(), weights / weight_sum

        n_dims = len(self.state_feature_names)
        particles = np.empty((self.n_particles, n_dims), dtype=np.float64)
        for j, name in enumerate(self.state_feature_names):
            loc = float(belief.mean.get(name, 0.0))
            scale = max(float(belief.std.get(name, self.posterior_std_floor)), self.posterior_std_floor)
            col = loc + self._rng.normal(0.0, scale, size=self.n_particles)
            if name in NON_NEGATIVE_STATE_KEYS:
                floor = max(0.0, float(belief.anchors.get(name, 0.0)))
                col = np.maximum(col, floor)
            particles[:, j] = col
        weights = np.full(self.n_particles, 1.0 / self.n_particles, dtype=np.float64)
        return particles, weights

    def initialize(
        self,
        initial_mean: dict[str, float],
        initial_std: dict[str, float] | None = None,
    ) -> TwinBeliefState:
        n_dims = len(self.state_feature_names)
        particles = np.empty((self.n_particles, n_dims), dtype=np.float64)
        weights = np.full(self.n_particles, 1.0 / self.n_particles, dtype=np.float64)
        for j, name in enumerate(self.state_feature_names):
            loc = float(initial_mean.get(name, 0.0))
            scale = max(
                float((initial_std or {}).get(name, self.process_noise.get(name, 0.01))),
                self.posterior_std_floor,
            )
            col = loc + _orthogonal_centered_noise(
                np.zeros(self.n_particles, dtype=np.float64),
                weights,
                scale,
                self._rng,
            )
            if name in NON_NEGATIVE_STATE_KEYS:
                col = np.maximum(col, 0.0)
            particles[:, j] = col

        mean, std = self._sync_dicts(particles, weights)
        lineage = {
            **self.base_lineage,
            "rng_seed": self.rng_seed,
            "n_particles": self.n_particles,
            "ess_threshold_ratio": self.ess_threshold_ratio,
            "resample_count": 0,
            "last_update_source": "initialize",
            "uncertainty_scales_version": self.uncertainty_scales_version,
            "scales_calibrated": self.scales_calibrated,
        }
        return TwinBeliefState(
            mean=mean,
            std=std,
            particles=particles,
            weights=weights,
            state_feature_names=self.state_feature_names,
            anchors={},
            step_count=0,
            rpt_count=0,
            ess_history=[],
            lineage=lineage,
        )

    def sample_episode_context(self, belief: TwinBeliefState) -> dict[str, float]:
        if (
            belief.particles is not None
            and belief.weights is not None
            and len(belief.particles) > 0
            and tuple(belief.state_feature_names) == self.state_feature_names
        ):
            weights = np.maximum(np.asarray(belief.weights, dtype=np.float64), 0.0)
            weights /= float(np.sum(weights))
            idx = int(self._rng.choice(len(belief.particles), p=weights))
            row = belief.particles[idx]
            sampled = {
                name: float(row[j]) for j, name in enumerate(self.state_feature_names)
            }
            if "uncertainty_score" in self.feature_names:
                sampled["uncertainty_score"] = float(belief.mean.get("uncertainty_score", 0.0))
            return sampled
        return {
            name: float(
                self._rng.normal(
                    loc=belief.mean[name],
                    scale=max(belief.std.get(name, self.posterior_std_floor), self.posterior_std_floor),
                )
            )
            for name in self.feature_names
        }

    def predict(
        self,
        belief: TwinBeliefState,
        proposed_next_mean: dict[str, float],
        *,
        proposed_next_std: dict[str, float] | None = None,
    ) -> TwinBeliefState:
        corrected = self.residual_model.apply(proposed_next_mean)
        particles, weights = self._ensure_particles(belief)

        for j, name in enumerate(self.state_feature_names):
            prev_mean_j = float(belief.mean.get(name, np.sum(weights * particles[:, j])))
            target_j = float(corrected.get(name, prev_mean_j))
            delta_j = target_j - prev_mean_j
            if name in DEFAULT_MONOTONIC_DEGRADATION_KEYS or name == "throughput_ah":
                delta_j = max(0.0, delta_j)

            proc_sigma = max(float(self.process_noise.get(name, 0.0)), 0.0)
            extra_sigma = (
                max(float(proposed_next_std.get(name, 0.0)), 0.0)
                if proposed_next_std is not None
                else 0.0
            )
            total_sigma = float(np.hypot(proc_sigma, extra_sigma))
            prev_col = particles[:, j]
            dx = prev_col - float(np.sum(weights * prev_col))
            eps = _orthogonal_centered_noise(dx, weights, total_sigma, self._rng)
            next_col = prev_col + delta_j + eps
            if name in NON_NEGATIVE_STATE_KEYS:
                anchor_floor = (
                    float(belief.anchors.get(name, 0.0))
                    if name in DEFAULT_MONOTONIC_DEGRADATION_KEYS
                    else 0.0
                )
                next_col = np.maximum(next_col, max(0.0, anchor_floor))
            if name in DEFAULT_MONOTONIC_DEGRADATION_KEYS or name == "throughput_ah":
                deficit = prev_mean_j - float(np.sum(weights * next_col))
                if deficit > 0.0:
                    next_col = next_col + deficit
            particles[:, j] = next_col

        mean, std = self._sync_dicts(particles, weights)
        for j, name in enumerate(self.state_feature_names):
            if name in DEFAULT_MONOTONIC_DEGRADATION_KEYS or name == "throughput_ah":
                prev_val = float(belief.mean.get(name, 0.0))
                if mean[name] < prev_val:
                    particles[:, j] = particles[:, j] + (prev_val - mean[name])
                    mean[name] = prev_val
        lineage = {
            **belief.lineage,
            "last_update_source": "propagate",
        }
        return TwinBeliefState(
            mean=mean,
            std=std,
            particles=particles,
            weights=weights,
            state_feature_names=self.state_feature_names,
            anchors=dict(belief.anchors),
            step_count=int(belief.step_count) + 1,
            rpt_count=int(belief.rpt_count),
            ess_history=list(belief.ess_history),
            lineage=lineage,
        )

    def update(
        self,
        prediction: TwinBeliefState,
        observation: dict[str, float],
        *,
        observation_source: str = "unspecified",
        observation_std: dict[str, float] | None = None,
    ) -> TwinBeliefState:
        source = _validate_real_observation_source(observation_source, caller="TwinEstimator.update")
        particles, prior_weights = self._ensure_particles(prediction)

        observed_channels: list[tuple[int, str, float]] = [
            (j, name, float(observation[name]))
            for j, name in enumerate(self.state_feature_names)
            if name in observation and _is_finite_number(observation[name])
        ]
        if not observed_channels:
            raise ValueError(
                "TwinEstimator.update received no finite observed physical state channels."
            )

        log_likelihood = np.zeros(self.n_particles, dtype=np.float64)
        for j, name, obs_val in observed_channels:
            default_obs_std = self.observation_noise.get(
                name,
                self.process_noise.get(name, self.posterior_std_floor),
            )
            obs_sigma = float((observation_std or {}).get(name, default_obs_std))
            obs_sigma = max(obs_sigma, self.posterior_std_floor)
            diff = (obs_val - particles[:, j]) / obs_sigma
            log_likelihood += -0.5 * (diff * diff + np.log(2.0 * np.pi * obs_sigma * obs_sigma))

        log_weights = np.log(np.maximum(prior_weights, 1e-300)) + log_likelihood
        log_weights -= float(np.max(log_weights))
        post_weights = np.exp(log_weights)
        post_weights /= float(np.sum(post_weights))
        ess = float(1.0 / np.sum(post_weights * post_weights))

        for j, name in enumerate(self.state_feature_names):
            if name in NON_NEGATIVE_STATE_KEYS:
                floor = (
                    float(prediction.anchors.get(name, 0.0))
                    if name in DEFAULT_MONOTONIC_DEGRADATION_KEYS
                    else 0.0
                )
                particles[:, j] = np.maximum(particles[:, j], max(0.0, floor))

        resample_count = int(prediction.lineage.get("resample_count", 0))
        rejuvenated = False
        rejuvenation_ess_floor = max(4.0, 0.05 * self.n_particles)
        if ess < rejuvenation_ess_floor:
            # Real RPT landed in extreme tail outside prior particle hull: draw Gaussian-proposal
            # posterior particles on observed channels to avoid artificial +3 sigma truncation.
            rejuvenated = True
            if ess < self.ess_threshold_ratio * self.n_particles:
                indices = _systematic_resample(post_weights, self._rng)
                particles = particles[indices].copy()
                resample_count += 1
            for j, name, obs_val in observed_channels:
                prior_mean_j = float(prediction.mean.get(name, np.mean(particles[:, j])))
                prior_std_j = max(float(prediction.std.get(name, self.posterior_std_floor)), self.posterior_std_floor)
                default_obs_std = self.observation_noise.get(
                    name,
                    self.process_noise.get(name, self.posterior_std_floor),
                )
                obs_sigma = max(
                    float((observation_std or {}).get(name, default_obs_std)),
                    self.posterior_std_floor,
                )
                prior_prec = 1.0 / (prior_std_j * prior_std_j)
                obs_prec = 1.0 / (obs_sigma * obs_sigma)
                post_var = 1.0 / (prior_prec + obs_prec)
                post_mean_j = post_var * (prior_mean_j * prior_prec + obs_val * obs_prec)
                post_std_j = max(float(np.sqrt(post_var)), self.posterior_std_floor)
                uniform_w = np.full(self.n_particles, 1.0 / self.n_particles, dtype=np.float64)
                col = post_mean_j + _orthogonal_centered_noise(
                    np.zeros(self.n_particles, dtype=np.float64),
                    uniform_w,
                    post_std_j,
                    self._rng,
                )
                if name in NON_NEGATIVE_STATE_KEYS:
                    floor = (
                        float(prediction.anchors.get(name, 0.0))
                        if name in DEFAULT_MONOTONIC_DEGRADATION_KEYS
                        else 0.0
                    )
                    col = np.maximum(col, max(0.0, floor))
                particles[:, j] = col
            post_weights = np.full(self.n_particles, 1.0 / self.n_particles, dtype=np.float64)
        elif ess < self.ess_threshold_ratio * self.n_particles:
            indices = _systematic_resample(post_weights, self._rng)
            particles = particles[indices].copy()
            post_weights = np.full(self.n_particles, 1.0 / self.n_particles, dtype=np.float64)
            resample_count += 1

        mean, std = self._sync_dicts(particles, post_weights)
        new_anchors = dict(prediction.anchors)
        observed_names = {name for _, name, _ in observed_channels}
        for name in DEFAULT_MONOTONIC_DEGRADATION_KEYS:
            prev_anchor = prediction.anchors.get(name)
            if name in observed_names or prev_anchor is not None:
                floor = float(prev_anchor) if prev_anchor is not None else 0.0
                clamped_mean = max(floor, float(mean[name]))
                mean[name] = clamped_mean
                new_anchors[name] = clamped_mean

        self.residual_model.update(prediction.mean, observation, source=source)

        ess_history = [*prediction.ess_history, ess]
        lineage = {
            **prediction.lineage,
            "rng_seed": self.rng_seed,
            "n_particles": self.n_particles,
            "ess_threshold_ratio": self.ess_threshold_ratio,
            "resample_count": resample_count,
            "last_update_source": source,
            "last_rpt_step": int(prediction.step_count),
            "observed_channels": [name for _, name, _ in observed_channels],
            "rejuvenated": rejuvenated,
            "uncertainty_scales_version": self.uncertainty_scales_version,
            "scales_calibrated": self.scales_calibrated,
        }
        return TwinBeliefState(
            mean=mean,
            std=std,
            particles=particles,
            weights=post_weights,
            state_feature_names=self.state_feature_names,
            anchors=new_anchors,
            step_count=int(prediction.step_count),
            rpt_count=int(prediction.rpt_count) + 1,
            ess_history=ess_history,
            lineage=lineage,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "process_noise": dict(self.process_noise),
            "posterior_std_floor": self.posterior_std_floor,
            "n_particles": self.n_particles,
            "ess_threshold_ratio": self.ess_threshold_ratio,
            "observation_noise": dict(self.observation_noise),
            "uncertainty_scales": (
                dict(self.uncertainty_scales) if self.uncertainty_scales is not None else None
            ),
            "uncertainty_scales_version": self.uncertainty_scales_version,
            "rng_seed": self.rng_seed,
            "rng_state": self._rng.bit_generator.state,
            "residual_model": self.residual_model.to_dict(),
            "base_lineage": dict(self.base_lineage),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TwinEstimator:
        residual_data = data.get("residual_model")
        residual_model = ResidualModel.from_dict(residual_data) if residual_data else None
        est = cls(
            feature_names=list(data["feature_names"]),
            process_noise=dict(data.get("process_noise", {})),
            posterior_std_floor=float(data.get("posterior_std_floor", 1e-4)),
            residual_model=residual_model,
            rng_seed=int(data.get("rng_seed", 0)),
            n_particles=int(data.get("n_particles", 256)),
            ess_threshold_ratio=float(data.get("ess_threshold_ratio", 0.5)),
            observation_noise=data.get("observation_noise"),
            uncertainty_scales=data.get("uncertainty_scales"),
            uncertainty_scales_version=data.get("uncertainty_scales_version"),
            lineage=data.get("base_lineage"),
        )
        rng_state = data.get("rng_state")
        if rng_state is not None:
            est._rng.bit_generator.state = rng_state
        return est
