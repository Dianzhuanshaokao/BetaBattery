"""Endpoint-conditioned 11D SBI input and mapping-request interface.

This module validates a registered endpoint Q-V condition and converts one
complete 11D model-coordinate candidate to the shared endpoint state-mapping
request. It does not map or alter a native state, load a posterior estimator,
or call a P2D forward model.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from calibration.sbi_0p1c_prior import decode_parameters

if TYPE_CHECKING:
    from degradation.joule_mj1_endpoint_state import (
        EndpointStateMappingRequest,
        NativeEndpointContext,
    )


ENDPOINT_OBSERVATION_SHAPE = (100, 2)
ENDPOINT_OBSERVATION_DTYPE = np.dtype(np.float32)
ENDPOINT_OBSERVATION_CHANNELS = ("Q_Ah/3.5", "(V_V-2.5)/1.7")


@dataclass(frozen=True)
class EndpointRPTCondition:
    """One measured endpoint Q-V curve paired with its same-phase native state.

    ``native_context`` is the sole declared owner of endpoint source identity
    and phase, state, boundary, LAM, handoff, clock, SOC anchor, and fixed 7D
    context. This pairs an observation to that declaration, but does not
    independently verify the raw observation file, source-match status, or
    measured Q=0 event. The wrapper itself is not evidence that those claims
    were verified, and it never copies the native PyBaMM solution.
    """

    observation_qv: np.ndarray
    native_context: NativeEndpointContext

    def __post_init__(self) -> None:
        if self.native_context is None:
            raise ValueError("same-phase native endpoint context is required")
        if (
            isinstance(getattr(self.native_context, "cell_id", None), bool)
            or not isinstance(getattr(self.native_context, "cell_id", None), Integral)
            or getattr(self.native_context, "cell_id") < 1
            or isinstance(getattr(self.native_context, "rpt_cycle", None), bool)
            or not isinstance(getattr(self.native_context, "rpt_cycle", None), Integral)
            or getattr(self.native_context, "rpt_cycle") < 1
            or not isinstance(getattr(self.native_context, "source_phase", None), str)
            or not getattr(self.native_context, "source_phase").strip()
        ):
            raise ValueError("native endpoint context must identify a positive cell/RPT and source phase")

        values = np.asarray(self.observation_qv)
        if values.shape != ENDPOINT_OBSERVATION_SHAPE:
            raise ValueError("endpoint Q-V observation must have shape (100, 2)")
        if values.dtype != ENDPOINT_OBSERVATION_DTYPE:
            raise ValueError("endpoint Q-V observation must be float32")
        if not np.isfinite(values).all():
            raise ValueError("endpoint Q-V observation must be finite")
        q = values[:, 0]
        if q[0] != 0.0 or q[-1] <= 0.0 or np.any(np.diff(q) <= 0.0):
            raise ValueError("endpoint Q-V capacity must rise from zero to its source endpoint")
        expected_q = np.linspace(0.0, float(q[-1]), 100, dtype=np.float32)
        tolerance = 2.0 * np.finfo(np.float32).eps * max(1.0, float(q[-1]))
        if not np.allclose(q, expected_q, rtol=0.0, atol=tolerance):
            raise ValueError("endpoint Q-V capacity must use the registered uniform source-Q grid")

        isolated = np.array(values, dtype=np.float32, copy=True, order="C")
        isolated.setflags(write=False)
        object.__setattr__(self, "observation_qv", isolated)

    @property
    def observation_channels(self) -> tuple[str, str]:
        return ENDPOINT_OBSERVATION_CHANNELS


@dataclass(frozen=True)
class Endpoint11DCandidate:
    """A full 11-axis sampling vector and its registered physical decoding."""

    parameter_names: tuple[str, ...]
    sampling_coordinates_11d: tuple[float, ...]
    physical_parameters_by_name: Mapping[str, float]


def decode_endpoint_11d_candidate(
    sampling_coordinates_11d: Sequence[float],
    *,
    prior_config: Mapping[str, Any],
) -> Endpoint11DCandidate:
    """Decode all eleven registered coordinates after joint-domain validation."""
    if isinstance(sampling_coordinates_11d, (str, bytes)):
        raise ValueError("11D candidate must be a complete coordinate sequence")
    try:
        coordinates = np.asarray(sampling_coordinates_11d, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("11D candidate must contain eleven finite coordinates") from exc
    if coordinates.shape != (11,) or not np.isfinite(coordinates).all():
        raise ValueError("11D candidate must contain eleven finite coordinates")
    parameters = prior_config.get("prior", {}).get("parameters")
    if not isinstance(parameters, list) or len(parameters) != 11:
        raise ValueError("registered 11D prior config must define eleven ordered parameters")
    if prior_config["prior"].get("kind") != "joint_uniform_conditioned_author_box":
        raise ValueError("endpoint SBI requires the registered joint physical 11D prior")
    names = tuple(parameter.get("name") for parameter in parameters)
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != 11:
        raise ValueError("registered 11D prior parameter names must be unique and ordered")

    coordinates = coordinates.copy()
    physical = decode_parameters(coordinates, prior_config)
    if physical.shape != (11,) or not np.isfinite(physical).all():
        raise ValueError("registered 11D decoder returned an invalid physical vector")
    return Endpoint11DCandidate(
        parameter_names=names,
        sampling_coordinates_11d=tuple(float(value) for value in coordinates),
        physical_parameters_by_name={
            name: float(value) for name, value in zip(names, physical, strict=True)
        },
    )


def build_endpoint_state_mapping_request(
    condition: EndpointRPTCondition,
    sampling_coordinates_11d: Sequence[float],
    *,
    prior_config: Mapping[str, Any],
) -> EndpointStateMappingRequest:
    """Package the complete decoded 11D candidate for the endpoint mapper.

    The mapper is owned by ``degradation.joule_mj1_endpoint_state``. This
    function only creates its request; it never edits source arrays, applies an
    identity mapping, constructs a default mapper, or runs a forward model.
    """
    if not isinstance(condition, EndpointRPTCondition):
        raise TypeError("condition must be an EndpointRPTCondition")
    candidate = decode_endpoint_11d_candidate(
        sampling_coordinates_11d,
        prior_config=prior_config,
    )
    from degradation.joule_mj1_endpoint_state import EndpointStateMappingRequest

    return EndpointStateMappingRequest(
        native_context=condition.native_context,
        observation_qv=condition.observation_qv,
        sampling_parameter_names=candidate.parameter_names,
        sampling_coordinates_11d=candidate.sampling_coordinates_11d,
        physical_parameters_by_name=dict(candidate.physical_parameters_by_name),
    )
