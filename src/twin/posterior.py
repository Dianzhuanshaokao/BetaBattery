from __future__ import annotations

from dataclasses import dataclass

import numpy as np


from pathlib import Path
from typing import Any
import json


@dataclass
class TwinBeliefState:
    mean: dict[str, float]
    std: dict[str, float]


class ResidualModel:
    def __init__(
        self,
        feature_names: list[str],
        alpha: float = 0.1,
        initial_bias: dict[str, float] | None = None,
        initial_scale: dict[str, float] | None = None,
    ):
        self.feature_names = list(feature_names)
        self.alpha = float(alpha)
        self.bias = {name: float((initial_bias or {}).get(name, 0.0)) for name in self.feature_names}
        self.scale = {name: float((initial_scale or {}).get(name, 0.0)) for name in self.feature_names}

    def update(self, predicted: dict[str, float], observed: dict[str, float]) -> None:
        for name in self.feature_names:
            if name not in predicted or name not in observed:
                continue
            residual = float(observed[name] - predicted[name])
            self.bias[name] = (1 - self.alpha) * self.bias[name] + self.alpha * residual
            spread = abs(residual - self.bias[name])
            self.scale[name] = (1 - self.alpha) * self.scale[name] + self.alpha * spread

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
        feature_names: list[str],
        process_noise: dict[str, float],
        posterior_std_floor: float = 1e-4,
        residual_model: ResidualModel | None = None,
        rng_seed: int = 0,
    ):
        self.feature_names = feature_names
        self.process_noise = {name: float(process_noise.get(name, 0.0)) for name in feature_names}
        self.posterior_std_floor = float(posterior_std_floor)
        self.residual_model = residual_model or ResidualModel(feature_names=feature_names)
        self._rng = np.random.default_rng(rng_seed)

    def initialize(self, initial_mean: dict[str, float], initial_std: dict[str, float] | None = None) -> TwinBeliefState:
        std = {
            name: max(float((initial_std or {}).get(name, self.process_noise.get(name, 0.01))), self.posterior_std_floor)
            for name in self.feature_names
        }
        mean = {name: float(initial_mean.get(name, 0.0)) for name in self.feature_names}
        return TwinBeliefState(mean=mean, std=std)

    def sample_episode_context(self, belief: TwinBeliefState) -> dict[str, float]:
        return {
            name: float(self._rng.normal(loc=belief.mean[name], scale=max(belief.std[name], self.posterior_std_floor)))
            for name in self.feature_names
        }

    def predict(self, belief: TwinBeliefState, proposed_next_mean: dict[str, float]) -> TwinBeliefState:
        corrected = self.residual_model.apply(proposed_next_mean)
        mean = {name: float(corrected.get(name, belief.mean.get(name, 0.0))) for name in self.feature_names}
        std = {
            name: float(np.sqrt(max(belief.std.get(name, 0.0), 0.0) ** 2 + self.process_noise.get(name, 0.0) ** 2))
            for name in self.feature_names
        }
        return TwinBeliefState(mean=mean, std=std)

    def update(self, prediction: TwinBeliefState, observation: dict[str, float]) -> TwinBeliefState:
        posterior_mean: dict[str, float] = {}
        posterior_std: dict[str, float] = {}

        for name in self.feature_names:
            prior_mean = float(prediction.mean[name])
            prior_std = max(float(prediction.std[name]), self.posterior_std_floor)
            obs = observation.get(name)

            if obs is None:
                posterior_mean[name] = prior_mean
                posterior_std[name] = prior_std
                continue

            obs_var = max(self.process_noise.get(name, prior_std), self.posterior_std_floor) ** 2
            prior_var = prior_std**2
            kalman_gain = prior_var / (prior_var + obs_var)
            posterior_mean[name] = float(prior_mean + kalman_gain * (float(obs) - prior_mean))
            posterior_std[name] = float(max(np.sqrt((1 - kalman_gain) * prior_var), self.posterior_std_floor))

        self.residual_model.update(prediction.mean, observation)
        return TwinBeliefState(mean=posterior_mean, std=posterior_std)
