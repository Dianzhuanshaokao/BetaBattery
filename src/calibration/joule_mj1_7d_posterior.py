"""Thin, explicitly gated wrapper for an already-built 7D conditional posterior.

This module does not build a prior, train a network, load weights, or sample during
construction. It accepts raw 488D difference observations, applies the registered
shared-base Cholesky transform, and forwards the resulting float32 condition to the
caller-provided sbi posterior. The posterior event remains the seven registered
log10 coordinates; physical-unit decoding belongs to the caller.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path

import numpy as np
import torch


_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs/joule_mj1_7d_training.json"
_SCENARIOS = frozenset({"low", "base", "high"})
_PARAMETER_DIMENSION = 7
_OBSERVATION_DIMENSION = 488


def _execution_policy(config: Mapping | None) -> tuple[bool, str | None]:
    """Read only the posterior execution gate; all other training policy is external."""
    if config is None:
        payload = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    elif isinstance(config, Mapping):
        payload = config
    else:
        raise ValueError("config must be a mapping")
    if not isinstance(payload, Mapping):
        raise ValueError("posterior config must be a mapping")

    authorized = payload.get("posterior_execution_authorized")
    if type(authorized) is not bool:
        raise ValueError("posterior_execution_authorized must be an explicit boolean")
    authorization = payload.get("posterior_execution_authorization")
    if authorization is not None and (
        not isinstance(authorization, str) or not authorization.strip()
    ):
        raise ValueError("posterior_execution_authorization must be a non-empty name or null")
    if authorized and authorization is None:
        raise ValueError(
            "authorized posterior execution requires a named authorization"
        )
    return authorized, authorization


def _posterior_device(posterior) -> torch.device:
    """Use the already-built estimator's device, falling back to its declared device."""
    estimator = getattr(posterior, "posterior_estimator", None)
    try:
        return next(estimator.parameters()).device
    except (AttributeError, StopIteration, TypeError):
        declared = getattr(posterior, "device", None)
        return torch.device("cpu" if declared is None else declared)


class JouleMj1SevenDPosterior:
    """Single-scenario adapter around a caller-built sbi posterior.

    Each instance is tied to exactly one of low, base or high. It reuses the caller's
    base-scenario Cholesky array for every condition and never pools scenarios.
    Sample and log_prob are blocked by the registered execution gate unless it contains
    both an explicit true flag and a non-empty authorization name. Supplying a test
    contract is intended only for fake-posterior tests.
    """

    def __init__(
        self,
        posterior,
        *,
        scenario: str,
        base_cholesky: np.ndarray,
        config: Mapping | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        if not callable(getattr(posterior, "sample", None)) or not callable(
            getattr(posterior, "log_prob", None)
        ):
            raise TypeError("posterior must provide sample and log_prob methods")
        if not isinstance(scenario, str) or scenario not in _SCENARIOS:
            raise ValueError("scenario must be one of low, base, or high")
        posterior_scenario = getattr(posterior, "scenario", None)
        if posterior_scenario is not None and posterior_scenario != scenario:
            raise ValueError("posterior scenario does not match this inference object")
        if base_cholesky is None:
            raise ValueError("the shared base-scenario Cholesky factor must be supplied")

        factor = np.asarray(base_cholesky, dtype=np.float64)
        if (
            factor.shape != (_OBSERVATION_DIMENSION, _OBSERVATION_DIMENSION)
            or not np.isfinite(factor).all()
            or np.any(np.triu(factor, k=1) != 0.0)
            or np.any(np.diag(factor) <= 0.0)
        ):
            raise ValueError(
                "base_cholesky must be a finite lower-triangular 488x488 factor"
            )

        self._posterior = posterior
        self._scenario = scenario
        # np.asarray keeps the same object for the registered float64 cache; do not
        # copy or rebuild the factor for each scenario or observation.
        self._base_cholesky = factor
        (
            self._posterior_execution_authorized,
            self._posterior_execution_authorization,
        ) = _execution_policy(config)
        self._device = torch.device(device) if device is not None else _posterior_device(posterior)

    @property
    def scenario(self) -> str:
        """The fixed discrepancy scenario for this inference object."""
        return self._scenario

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def base_cholesky(self) -> np.ndarray:
        """The shared base factor supplied by the caller."""
        return self._base_cholesky

    @property
    def parameter_coordinates(self) -> str:
        """The posterior event is the registered seven-dimensional log10 vector."""
        return "log10"

    @property
    def posterior_execution_authorized(self) -> bool:
        return self._posterior_execution_authorized

    @property
    def posterior_execution_authorization(self) -> str | None:
        return self._posterior_execution_authorization

    def _require_execution_authorized(self) -> None:
        if (
            not self._posterior_execution_authorized
            or not self._posterior_execution_authorization
        ):
            raise PermissionError(
                "posterior execution requires posterior_execution_authorized=true "
                "and a non-empty named posterior_execution_authorization"
            )

    @staticmethod
    def _validate_forward_kwargs(kwargs: Mapping) -> None:
        if "x" in kwargs or "scenario" in kwargs:
            raise ValueError(
                "condition x and scenario are fixed by this wrapper; pass raw_observation"
            )

    def _condition(self, raw_observation) -> torch.Tensor:
        values = np.asanyarray(raw_observation)
        if values.shape not in (
            (_OBSERVATION_DIMENSION,),
            (1, _OBSERVATION_DIMENSION),
        ):
            raise ValueError(
                "one raw 488D difference observation is required per posterior call"
            )

        from calibration.joule_mj1_7d_training import whiten_difference_observation

        whitened = whiten_difference_observation(
            values, base_cholesky=self._base_cholesky
        )
        whitened = np.asarray(whitened)
        if whitened.shape == (_OBSERVATION_DIMENSION,):
            whitened = whitened[np.newaxis, :]
        if (
            whitened.shape != (1, _OBSERVATION_DIMENSION)
            or whitened.dtype != np.dtype(np.float32)
            or not np.isfinite(whitened).all()
        ):
            raise ValueError(
                "whitening must return one finite float32 condition with shape (1, 488)"
            )
        return torch.as_tensor(whitened, dtype=torch.float32, device=self._device)

    def sample(self, sample_shape=torch.Size(), *, raw_observation, **kwargs):
        """Forward one condition to sbi without squeezing or decoding the log10 event."""
        self._require_execution_authorized()
        self._validate_forward_kwargs(kwargs)
        condition = self._condition(raw_observation)
        samples = self._posterior.sample(
            sample_shape=sample_shape, x=condition, **kwargs
        )
        sample_shape_out = tuple(getattr(samples, "shape", ()))
        if not sample_shape_out or sample_shape_out[-1] != _PARAMETER_DIMENSION:
            raise ValueError("posterior samples must retain the seven-dimensional log10 event")
        return samples

    def log_prob(self, theta, *, raw_observation, **kwargs):
        """Forward log10 parameter rows and one shared condition to sbi."""
        self._require_execution_authorized()
        self._validate_forward_kwargs(kwargs)
        parameters = torch.as_tensor(theta, dtype=torch.float32, device=self._device)
        if parameters.ndim == 1:
            parameters = parameters.unsqueeze(0)
        if (
            parameters.ndim != 2
            or parameters.shape[-1] != _PARAMETER_DIMENSION
            or parameters.shape[0] < 1
        ):
            raise ValueError("theta must have shape (7,) or (N, 7) in log10 coordinates")

        condition = self._condition(raw_observation)
        # DirectPosterior.log_prob broadcasts its one-row condition over theta rows.
        # Preserve that supported single-observation shape; do not expand x to N rows.
        log_prob = self._posterior.log_prob(parameters, x=condition, **kwargs)
        if tuple(getattr(log_prob, "shape", ())) != (parameters.shape[0],):
            raise ValueError("posterior log_prob must return one value per parameter row")
        return log_prob
