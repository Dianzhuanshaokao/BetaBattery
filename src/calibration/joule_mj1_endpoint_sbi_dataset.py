"""Endpoint-conditioned 11D SBI training-row factory.

What this module builds
-----------------------
One row is a ``(theta, x)`` pair for an endpoint-conditioned posterior:

* ``theta`` is the complete 11-dimensional sampling coordinate vector of an
  explicit candidate. It is used exactly as registered; no coordinate is
  frozen, clipped or replaced by a snapshot/posterior mean.
* ``x`` is the model-encoded RPT200 0.1C CC-CV discharge Q-V curve obtained
  from that candidate after :func:`degradation.joule_mj1_endpoint_initial_state.
  build_endpoint_corrected_state` maps the saved native full-charge checkpoint
  with the explicit eps_s/theta projection.
* ``condition`` is the fixed native endpoint context (same cell/RPT/phase),
  the fixed log10 7D vector carried by the checkpoint (normally the interval
  posterior mean), the accessible-domain fraction, the explicit hidden-state/
  transfer hypotheses retained in the checkpoint boundary/handoff/mechanical
  LAM, and the native inventories *before* correction. The measured Q-V curve
  used to declare the endpoint condition is retained separately and is not a
  training observation.

Why a separate endpoint format instead of ``sbi_0p1c_*``
--------------------------------------------------------
The conventions that can be shared are shared verbatim: ``theta`` is the
registered 11-axis sampling vector, ``x`` is the row-major flattened 200D
``(100, 2)`` float32 encoding of the same CC-CV Q-V contract, splits are a
seeded 90/10 permutation over successful candidate IDs, and only completed
forward solves become rows while every attempt is retained by candidate ID.

The formats are not interchangeable because the endpoint dataset also carries
a per-row native-condition feature vector and a single fixed native context
that conditions the whole dataset. ``sbi_0p1c_training.load_frozen_dataset``
deliberately rejects this manifest status, so an endpoint dataset cannot be
mistaken for the independent-prior SBI_0.1C dataset. The endpoint dataset uses
caller-supplied explicit candidates rather than re-sampling the prior, and its
observation is a model forward from a corrected endpoint state rather than a
fresh uniform-state 0.1C discharge.

What is fake in tests
---------------------
The regression suite injects a fake state builder, forward factory and runner.
No PyBaMM model is solved there. This module never integrates a P2D model: the
caller supplies the RPT200 0.1C CC-CV runner and owns the actual solve.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import tempfile
import time
import traceback
from types import MappingProxyType
from typing import Any

import numpy as np

from calibration.joule_mj1_7d_interval_dataset import concatenate_cc_cv_discharge_steps
from calibration.joule_mj1_endpoint_sbi import (
    ENDPOINT_OBSERVATION_CHANNELS,
    ENDPOINT_OBSERVATION_DTYPE,
    ENDPOINT_OBSERVATION_SHAPE,
    EndpointRPTCondition,
    build_endpoint_state_mapping_request,
    decode_endpoint_11d_candidate,
)
from calibration.sbi_0p1c_observation import encode_qv, validate_output_root
from degradation.joule_mj1_endpoint_initial_state import build_endpoint_corrected_state
from degradation.joule_mj1_endpoint_state import (
    EndpointStateMappingRequest,
    EndpointStateProjectionInfeasible,
)


ENDPOINT_SBI_EXPERIMENT = "SBI_endpoint_conditioned"
ENDPOINT_SBI_DATASET_STATUS = "endpoint_conditioned_simulation_dataset_complete"
DEFAULT_RPT_CYCLE = 200
DEFAULT_VALIDATION_FRACTION = 0.1
FIXED_SEVEN_D_ROLE = "interval_posterior_mean"
OBSERVATION_POINTS = 100
NOMINAL_CAPACITY_AH = 3.5
LOWER_VOLTAGE_V = 2.5
UPPER_VOLTAGE_V = 4.2

NATIVE_INVENTORY_NAMES = (
    "negative_particles_mol",
    "positive_particles_mol",
    "planar_sei_mol",
    "crack_sei_mol",
    "plated_mol",
    "dead_mol",
    "electrolyte_lithium_mol",
)
SOURCE_IDENTITY_FEATURE_NAMES = (
    "material_volume_porosity_candidate",
    "positive_current_candidate",
)
_STATIC_CONDITION_FEATURE_NAMES = (
    "cell_id",
    "rpt_cycle",
    "model_time_s",
    "mechanical_lam_increment_mol",
    "sei_reference_thickness_m",
    "accessible_fraction",
    "soc_zero_anchor_available",
    "soc_zero_anchor_discharge_capacity_ah",
)
_SEVEN_D_FEATURE_NAMES = tuple(f"seven_d_log10_{index}" for index in range(7))
_NATIVE_INVENTORY_FEATURE_NAMES = tuple(
    f"native_inventory_{name}" for name in NATIVE_INVENTORY_NAMES
)
CONDITION_FEATURE_NAMES = (
    _STATIC_CONDITION_FEATURE_NAMES
    + _SEVEN_D_FEATURE_NAMES
    + _NATIVE_INVENTORY_FEATURE_NAMES
    + SOURCE_IDENTITY_FEATURE_NAMES
)

TERMINAL_STATUSES = frozenset(
    {"completed", "forward_failed", "state_mapping_failed", "configuration_error"}
)


class EndpointForwardFailure(RuntimeError):
    """One candidate's injected RPT200 0.1C forward runner did not complete."""


class EndpointSbiDatasetError(RuntimeError):
    """A configuration/mapping error stopped the dataset before publication."""

    def __init__(self, message: str, *, attempts: Sequence[Mapping[str, Any]]):
        super().__init__(message)
        self.attempts = tuple(attempts)


def _finite_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real value")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real value")
    return result


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a nonnegative integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return result


def _positive_int(value: Any, name: str) -> int:
    result = _nonnegative_int(value, name)
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _readonly_float_array(value: Any, *, name: str, shape: tuple[int, ...]) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64).copy()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array") from exc
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    array.setflags(write=False)
    return array


def _readonly_observation(value: Any, *, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float32).copy()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array") from exc
    if array.shape != ENDPOINT_OBSERVATION_SHAPE:
        raise ValueError(f"{name} must have shape {ENDPOINT_OBSERVATION_SHAPE}")
    if array.dtype != ENDPOINT_OBSERVATION_DTYPE:
        raise ValueError(f"{name} must be float32")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    array.setflags(write=False)
    return array


def _validate_observation_contract(config: Mapping[str, Any]) -> None:
    observation = config.get("observation")
    protocol = config.get("protocol")
    if not isinstance(observation, Mapping) or not isinstance(protocol, Mapping):
        raise ValueError("endpoint SBI requires the registered observation and protocol config")
    if (
        observation.get("points") != OBSERVATION_POINTS
        or observation.get("shape") != list(ENDPOINT_OBSERVATION_SHAPE)
        or observation.get("dtype") != ENDPOINT_OBSERVATION_DTYPE.name
        or tuple(observation.get("channels", ())) != tuple(ENDPOINT_OBSERVATION_CHANNELS)
        or observation.get("network_flattened_dimension") != 200
        or any(
            observation.get(key) is not False
            for key in ("time_reconstructed", "experimental_noise_added", "clipping")
        )
    ):
        raise ValueError("endpoint SBI requires the registered 100x2 float32 Q-V encoding")
    if (
        protocol.get("nominal_capacity_ah") != NOMINAL_CAPACITY_AH
        or protocol.get("lower_voltage_v") != LOWER_VOLTAGE_V
        or protocol.get("upper_voltage_v") != UPPER_VOLTAGE_V
        or protocol.get("mode") != "CC-CV"
    ):
        raise ValueError("endpoint SBI requires the registered nominal MJ1 CC-CV protocol")


@dataclass(frozen=True)
class EndpointSbiCandidate:
    """One explicit complete 11D candidate, sampling coordinates and physical values.

    ``physical_parameters_by_name`` must be produced by the registered decoder
    for ``sampling_coordinates_11d``. The dataset builder re-decodes the
    coordinates and rejects a mismatch; the physical values are retained as
    explicit row metadata, not re-derived at train time.
    """

    candidate_id: int
    sampling_coordinates_11d: tuple[float, ...]
    physical_parameters_by_name: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "candidate_id", _nonnegative_int(self.candidate_id, "candidate_id")
        )
        coordinates = tuple(
            _finite_real(value, "sampling_coordinates_11d")
            for value in self.sampling_coordinates_11d
        )
        if len(coordinates) != 11:
            raise ValueError("sampling_coordinates_11d must retain all eleven axes")
        if not isinstance(self.physical_parameters_by_name, Mapping):
            raise TypeError("physical_parameters_by_name must be a mapping")
        physical = {
            str(name): _finite_real(value, f"physical_parameters_by_name[{name!r}]")
            for name, value in self.physical_parameters_by_name.items()
        }
        if len(physical) != 11 or any(not name.strip() for name in physical):
            raise ValueError(
                "physical_parameters_by_name must contain all eleven registered physical values"
            )
        object.__setattr__(self, "sampling_coordinates_11d", coordinates)
        object.__setattr__(self, "physical_parameters_by_name", MappingProxyType(physical))


def build_endpoint_sbi_candidate(
    candidate_id: int,
    sampling_coordinates_11d: Sequence[float],
    *,
    prior_config: Mapping[str, Any],
) -> EndpointSbiCandidate:
    """Decode the registered 11D candidate and retain both coordinate forms."""
    decoded = decode_endpoint_11d_candidate(
        sampling_coordinates_11d, prior_config=prior_config
    )
    return EndpointSbiCandidate(
        candidate_id=candidate_id,
        sampling_coordinates_11d=decoded.sampling_coordinates_11d,
        physical_parameters_by_name=decoded.physical_parameters_by_name,
    )


def _check_candidate_against_decoder(
    candidate: EndpointSbiCandidate, prior_config: Mapping[str, Any]
) -> tuple[str, ...]:
    decoded = decode_endpoint_11d_candidate(
        candidate.sampling_coordinates_11d, prior_config=prior_config
    )
    names = tuple(decoded.parameter_names)
    if set(candidate.physical_parameters_by_name) != set(names):
        raise ValueError(
            "candidate physical parameter names do not match the registered decoder"
        )
    for name in names:
        if candidate.physical_parameters_by_name[name] != decoded.physical_parameters_by_name[name]:
            raise ValueError(
                f"candidate physical value {name!r} does not match the registered decoder"
            )
    return names


@dataclass(frozen=True)
class EndpointRPTRunnerRequest:
    """Everything a caller-injected RPT200 0.1C CC-CV runner may need.

    The runner must start from ``corrected_state.solution`` (the t=0 native
    full-charge state after the explicit endpoint projection), run the RPT200
    0.1C CC-CV discharge, and return ``{"status": "completed",
    "step_results": [...]}`` where each step exposes
    ``discharge_capacity_ah`` and ``terminal_voltage_v``. It may raise
    :class:`EndpointForwardFailure` for solver or protocol failures. It must
    not retry, replace candidates or mutate the corrected state.
    """

    mapping_request: EndpointStateMappingRequest
    corrected_state: Any = field(repr=False)
    forward: Any = field(repr=False)
    candidate: EndpointSbiCandidate = field(repr=False)
    accessible_fraction: float
    rpt_cycle: int
    seven_d_log10_values: tuple[float, ...]
    corrected_state_inputs: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.mapping_request, EndpointStateMappingRequest):
            raise TypeError("mapping_request must be an EndpointStateMappingRequest")
        if self.corrected_state is None or self.forward is None:
            raise ValueError("corrected_state and forward are required")
        if not isinstance(self.candidate, EndpointSbiCandidate):
            raise TypeError("candidate must be an EndpointSbiCandidate")
        fraction = _finite_real(self.accessible_fraction, "accessible_fraction")
        if not 0.0 < fraction <= 1.0:
            raise ValueError("accessible_fraction must lie in (0, 1]")
        rpt_cycle = _positive_int(self.rpt_cycle, "rpt_cycle")
        seven_d = tuple(
            _finite_real(value, "seven_d_log10_values")
            for value in self.seven_d_log10_values
        )
        if len(seven_d) != 7:
            raise ValueError("seven_d_log10_values must contain all seven coordinates")
        if self.corrected_state_inputs is not None and not isinstance(
            self.corrected_state_inputs, Mapping
        ):
            raise TypeError("corrected_state_inputs must be a mapping or None")
        object.__setattr__(self, "accessible_fraction", fraction)
        object.__setattr__(self, "rpt_cycle", rpt_cycle)
        object.__setattr__(self, "seven_d_log10_values", seven_d)

    @property
    def candidate_id(self) -> int:
        return int(self.candidate.candidate_id)


@dataclass(frozen=True)
class EndpointSbiSample:
    """One successfully completed ``(theta, x)`` row plus its diagnostics."""

    candidate_id: int
    sampling_coordinates_11d: tuple[float, ...]
    physical_parameters_by_name: Mapping[str, float]
    observation_qv: np.ndarray = field(repr=False)
    condition_features: np.ndarray = field(repr=False)
    diagnostics: Mapping[str, Any] = field(repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "candidate_id", _nonnegative_int(self.candidate_id, "candidate_id")
        )
        coordinates = tuple(
            _finite_real(value, "sampling_coordinates_11d")
            for value in self.sampling_coordinates_11d
        )
        if len(coordinates) != 11:
            raise ValueError("sampling_coordinates_11d must retain all eleven axes")
        if not isinstance(self.physical_parameters_by_name, Mapping):
            raise TypeError("physical_parameters_by_name must be a mapping")
        physical = {
            str(name): _finite_real(value, f"physical_parameters_by_name[{name!r}]")
            for name, value in self.physical_parameters_by_name.items()
        }
        features = np.asarray(self.condition_features, dtype=np.float64).copy()
        if features.shape != (len(CONDITION_FEATURE_NAMES),):
            raise ValueError("condition_features must match the registered feature vector")
        if np.isinf(features).any():
            raise ValueError("condition_features may be finite or NaN, never infinite")
        features.setflags(write=False)
        if not isinstance(self.diagnostics, Mapping):
            raise TypeError("diagnostics must be a mapping")
        object.__setattr__(self, "sampling_coordinates_11d", coordinates)
        object.__setattr__(self, "physical_parameters_by_name", MappingProxyType(physical))
        object.__setattr__(
            self, "observation_qv", _readonly_observation(self.observation_qv, name="observation_qv")
        )
        object.__setattr__(self, "condition_features", features)
        object.__setattr__(self, "diagnostics", MappingProxyType(deepcopy(dict(self.diagnostics))))


def _condition_feature_values(
    *,
    context: Any,
    accessible_fraction: float,
    inventories_before: Mapping[str, float],
) -> np.ndarray:
    missing = [name for name in NATIVE_INVENTORY_NAMES if name not in inventories_before]
    if missing:
        raise ValueError(f"corrected state lacks native inventories: {missing}")
    anchor = context.soc_zero_anchor_discharge_capacity_ah
    provenance = context.source_state_provenance
    flags = []
    for name in SOURCE_IDENTITY_FEATURE_NAMES:
        if name not in provenance:
            flags.append(math.nan)
            continue
        value = provenance[name]
        if type(value) is not bool:
            raise ValueError(f"native source identity {name!r} must be a bool")
        flags.append(float(value))
    values = [
        float(context.cell_id),
        float(context.rpt_cycle),
        float(context.model_time_s),
        float(context.mechanical_lam_increment_mol),
        float(context.sei_reference_thickness_m),
        float(accessible_fraction),
        0.0 if anchor is None else 1.0,
        math.nan if anchor is None else float(anchor),
        *[float(value) for value in context.seven_d_log10_values],
        *[float(inventories_before[name]) for name in NATIVE_INVENTORY_NAMES],
        *flags,
    ]
    if len(values) != len(CONDITION_FEATURE_NAMES):
        raise ValueError("native-condition feature layout changed")
    return np.asarray(values, dtype=np.float64)


def _native_condition_record(
    *,
    context: Any,
    accessible_fraction: float,
    seven_d_role: str,
    rpt_cycle: int,
    inventories_before: Mapping[str, float],
) -> dict[str, Any]:
    anchor = context.soc_zero_anchor_discharge_capacity_ah
    provenance = context.source_state_provenance
    return {
        "cell_id": int(context.cell_id),
        "rpt_cycle": int(context.rpt_cycle),
        "source_phase": context.source_phase,
        "source_status": context.source_status,
        "source_member": context.source_member,
        "model_time_s": float(context.model_time_s),
        "soc_zero_anchor_discharge_capacity_ah": (
            None if anchor is None else float(anchor)
        ),
        "mechanical_lam_increment_mol": float(context.mechanical_lam_increment_mol),
        "sei_reference_thickness_m": float(context.sei_reference_thickness_m),
        "seven_d_log10_values": [float(value) for value in context.seven_d_log10_values],
        "seven_d_role": seven_d_role,
        "accessible_fraction": float(accessible_fraction),
        "forward_rpt_cycle": int(rpt_cycle),
        "native_inventories_before": {
            name: float(inventories_before[name]) for name in NATIVE_INVENTORY_NAMES
        },
        "material_volume_porosity_candidate": provenance.get(
            "material_volume_porosity_candidate"
        ),
        "positive_current_candidate": provenance.get("positive_current_candidate"),
        "state_phase": (
            "pre_0.1C_full_discharge" if anchor is None else "post_discharge_anchored"
        ),
        "hidden_state_hypothesis": (
            "checkpoint boundary, pending handoff and mechanical LAM are retained as "
            "explicit transfer hypotheses; they are not reidentified from RPT200"
        ),
        "source_identity_verified": False,
        "measured_q0_event_verified": False,
    }


def _encode_model_observation(
    step_results: Any, config: Mapping[str, Any]
) -> tuple[np.ndarray, dict[str, Any]]:
    if step_results is None or isinstance(step_results, (str, bytes)):
        raise ValueError("runner step_results must be a sequence of CC-CV steps")
    capacity, voltage, concatenation = concatenate_cc_cv_discharge_steps(step_results)
    capacity = np.asarray(capacity, dtype=np.float64)
    voltage = np.asarray(voltage, dtype=np.float64)
    capacity = capacity - capacity[0]
    if capacity[0] != 0.0 or capacity[-1] <= 0.0 or np.any(np.diff(capacity) <= 0):
        raise ValueError("endpoint RPT discharge capacity must start at zero and increase")
    observation = np.asarray(encode_qv(capacity, voltage, config), dtype=np.float32)
    if (
        observation.shape != ENDPOINT_OBSERVATION_SHAPE
        or observation.dtype != ENDPOINT_OBSERVATION_DTYPE
        or not np.isfinite(observation).all()
    ):
        raise ValueError("encoded model observation violates the registered Q-V contract")
    return observation, dict(concatenation)


def _attempt_record(
    candidate: EndpointSbiCandidate, *, status: str, elapsed_s: float
) -> dict[str, Any]:
    return {
        "candidate_id": int(candidate.candidate_id),
        "status": status,
        "sampling_coordinates_11d": list(candidate.sampling_coordinates_11d),
        "physical_parameters_by_name": dict(candidate.physical_parameters_by_name),
        "elapsed_s": float(elapsed_s),
    }


def _candidate_sort_key(candidate: EndpointSbiCandidate) -> int:
    return int(candidate.candidate_id)


@dataclass(frozen=True)
class EndpointSbiDataset:
    """Success-only endpoint-conditioned rows plus all attempts and the fixed condition."""

    candidate_ids: np.ndarray = field(repr=False)
    sampling_coordinates: np.ndarray = field(repr=False)
    physical_parameters: np.ndarray = field(repr=False)
    parameter_names: tuple[str, ...]
    observations: np.ndarray = field(repr=False)
    condition_features: np.ndarray = field(repr=False)
    condition_feature_names: tuple[str, ...]
    native_condition: Mapping[str, Any] = field(repr=False)
    measured_condition_qv: np.ndarray = field(repr=False)
    train_ids: np.ndarray = field(repr=False)
    validation_ids: np.ndarray = field(repr=False)
    attempts: tuple[Mapping[str, Any], ...] = field(repr=False)
    diagnostics: tuple[Mapping[str, Any], ...] = field(repr=False)
    metadata: Mapping[str, Any] = field(repr=False)

    def __post_init__(self) -> None:
        candidate_ids = np.asarray(self.candidate_ids, dtype=np.int64).copy()
        if candidate_ids.ndim != 1 or candidate_ids.size < 1:
            raise ValueError("candidate_ids must be a non-empty one-dimensional array")
        if np.any(np.diff(candidate_ids) <= 0):
            raise ValueError("candidate_ids must be strictly increasing")
        count = candidate_ids.size

        sampling = _readonly_float_array(
            self.sampling_coordinates, name="sampling_coordinates", shape=(count, 11)
        )
        physical = _readonly_float_array(
            self.physical_parameters, name="physical_parameters", shape=(count, 11)
        )
        observations = np.asarray(self.observations, dtype=np.float32).copy()
        if observations.shape != (count, *ENDPOINT_OBSERVATION_SHAPE):
            raise ValueError("observations must be (N, 100, 2) float32")
        if observations.dtype != ENDPOINT_OBSERVATION_DTYPE or not np.isfinite(observations).all():
            raise ValueError("observations must be finite float32")
        observations.setflags(write=False)

        names = tuple(self.parameter_names)
        if len(names) != 11 or len(set(names)) != 11 or any(not name.strip() for name in names):
            raise ValueError("parameter_names must name all eleven unique coordinates")
        feature_names = tuple(self.condition_feature_names)
        if feature_names != CONDITION_FEATURE_NAMES:
            raise ValueError("condition_feature_names do not match the registered layout")
        features = np.asarray(self.condition_features, dtype=np.float64).copy()
        if features.shape != (count, len(CONDITION_FEATURE_NAMES)):
            raise ValueError("condition_features must be (N, C)")
        if np.isinf(features).any():
            raise ValueError("condition_features may be finite or NaN, never infinite")
        features.setflags(write=False)

        if not isinstance(self.native_condition, Mapping):
            raise TypeError("native_condition must be a mapping")
        measured = _readonly_observation(
            self.measured_condition_qv, name="measured_condition_qv"
        )
        _validate_split(self.train_ids, self.validation_ids, candidate_ids)
        attempts = tuple(dict(item) for item in self.attempts)
        for attempt in attempts:
            if not isinstance(attempt, Mapping):
                raise TypeError("attempts must be mappings")
            if attempt.get("status") not in TERMINAL_STATUSES:
                raise ValueError("attempt status is not terminal")
        completed = {
            int(attempt["candidate_id"])
            for attempt in attempts
            if attempt.get("status") == "completed"
        }
        if completed != set(int(value) for value in candidate_ids):
            raise ValueError("completed attempts must match the successful candidate IDs")
        diagnostics = tuple(dict(item) for item in self.diagnostics)
        if len(diagnostics) != count:
            raise ValueError("diagnostics must align with the successful rows")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        if self.metadata.get("status") != ENDPOINT_SBI_DATASET_STATUS:
            raise ValueError("metadata does not declare the endpoint SBI dataset status")
        if self.metadata.get("experiment") != ENDPOINT_SBI_EXPERIMENT:
            raise ValueError("metadata does not declare the endpoint SBI experiment")

        object.__setattr__(self, "candidate_ids", candidate_ids)
        object.__setattr__(self, "sampling_coordinates", sampling)
        object.__setattr__(self, "physical_parameters", physical)
        object.__setattr__(self, "observations", observations)
        object.__setattr__(self, "condition_features", features)
        object.__setattr__(self, "parameter_names", names)
        object.__setattr__(self, "condition_feature_names", feature_names)
        object.__setattr__(
            self, "native_condition", MappingProxyType(deepcopy(dict(self.native_condition)))
        )
        object.__setattr__(self, "measured_condition_qv", measured)
        object.__setattr__(self, "attempts", attempts)
        object.__setattr__(
            self,
            "diagnostics",
            tuple(MappingProxyType(deepcopy(item)) for item in diagnostics),
        )
        object.__setattr__(
            self, "metadata", MappingProxyType(deepcopy(dict(self.metadata)))
        )

    @property
    def success_count(self) -> int:
        return int(self.candidate_ids.size)

    @property
    def train_count(self) -> int:
        return int(self.train_ids.size)

    @property
    def validation_count(self) -> int:
        return int(self.validation_ids.size)

    def flattened_observations(self) -> np.ndarray:
        return np.ascontiguousarray(
            self.observations.reshape(self.success_count, -1), dtype=np.float32
        )

    def train_rows(self) -> np.ndarray:
        return _map_ids_to_rows(self.candidate_ids, self.train_ids)

    def validation_rows(self) -> np.ndarray:
        return _map_ids_to_rows(self.candidate_ids, self.validation_ids)


def _validate_split(
    train_ids: Any, validation_ids: Any, candidate_ids: np.ndarray
) -> None:
    train = np.asarray(train_ids, dtype=np.int64)
    validation = np.asarray(validation_ids, dtype=np.int64)
    for name, values in (("train_ids", train), ("validation_ids", validation)):
        if values.ndim != 1 or values.dtype != np.int64:
            raise ValueError(f"{name} must be a one-dimensional int64 array")
        if len(np.unique(values)) != values.size:
            raise ValueError(f"{name} contains duplicate candidate IDs")
    if np.intersect1d(train, validation).size:
        raise ValueError("train and validation candidate IDs overlap")
    if not np.array_equal(np.sort(np.concatenate((train, validation))), candidate_ids):
        raise ValueError("train and validation IDs must partition the successful candidates")


def _map_ids_to_rows(candidate_ids: np.ndarray, ids: Any) -> np.ndarray:
    values = np.asarray(ids, dtype=np.int64)
    rows = np.searchsorted(candidate_ids, values)
    if np.any(rows >= candidate_ids.size) or not np.array_equal(candidate_ids[rows], values):
        raise ValueError("candidate IDs are not present in this dataset")
    return rows.astype(np.int64)


def build_endpoint_sbi_dataset(
    condition: EndpointRPTCondition,
    candidates: Sequence[EndpointSbiCandidate],
    *,
    prior_config: Mapping[str, Any],
    forward_factory: Callable[[EndpointSbiCandidate], Any],
    runner: Callable[[EndpointRPTRunnerRequest], Mapping[str, Any]],
    accessible_fraction: float,
    corrected_state_inputs: Mapping[str, Any] | None = None,
    seven_d_role: str = FIXED_SEVEN_D_ROLE,
    rpt_cycle: int = DEFAULT_RPT_CYCLE,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    split_seed: int = 0,
) -> EndpointSbiDataset:
    """Build success-only endpoint-conditioned rows from explicit 11D candidates.

    ``forward_factory(candidate)`` must return the target forward whose
    ``parameter_values`` carry that candidate's physical 11D values and the
    fixed 7D/hidden-state hypotheses. ``runner(request)`` executes the RPT200
    0.1C CC-CV discharge from the corrected state. No retry or failure
    replacement is performed; every attempt is retained.
    """
    if not isinstance(condition, EndpointRPTCondition):
        raise TypeError("condition must be an EndpointRPTCondition")
    if not isinstance(prior_config, Mapping):
        raise TypeError("prior_config must be a mapping")
    _validate_observation_contract(prior_config)
    if not callable(forward_factory):
        raise TypeError("forward_factory must be callable")
    if not callable(runner):
        raise TypeError("runner must be callable")
    fraction = _finite_real(accessible_fraction, "accessible_fraction")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("accessible_fraction must lie in (0, 1]")
    rpt = _positive_int(rpt_cycle, "rpt_cycle")
    _nonnegative_int(split_seed, "split_seed")
    if isinstance(validation_fraction, (bool, np.bool_)) or not isinstance(
        validation_fraction, Real
    ):
        raise ValueError("validation_fraction must be the registered 0.1")
    if float(validation_fraction) != DEFAULT_VALIDATION_FRACTION:
        raise ValueError("endpoint SBI reuses the confirmed 90/10 split")
    if corrected_state_inputs is not None and not isinstance(corrected_state_inputs, Mapping):
        raise TypeError("corrected_state_inputs must be a mapping or None")
    if not isinstance(seven_d_role, str) or not seven_d_role.strip():
        raise ValueError("seven_d_role must identify the fixed 7D declaration")

    candidate_list = list(candidates)
    if not candidate_list:
        raise ValueError("at least one explicit 11D candidate is required")
    seen: set[int] = set()
    parameter_names: tuple[str, ...] | None = None
    for candidate in candidate_list:
        if not isinstance(candidate, EndpointSbiCandidate):
            raise TypeError("candidates must be EndpointSbiCandidate instances")
        if candidate.candidate_id in seen:
            raise ValueError("candidate IDs must be unique")
        seen.add(candidate.candidate_id)
        names = _check_candidate_against_decoder(candidate, prior_config)
        if parameter_names is None:
            parameter_names = names
        elif names != parameter_names:
            raise ValueError("candidate parameter axis order changed between rows")
    assert parameter_names is not None

    context = condition.native_context
    seven_d = tuple(
        _finite_real(value, "seven_d_log10_values")
        for value in context.seven_d_log10_values
    )
    if len(seven_d) != 7:
        raise ValueError("native endpoint context must carry all seven 7D coordinates")

    samples: list[EndpointSbiSample] = []
    diagnostics: list[Mapping[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    native_condition: dict[str, Any] | None = None
    condition_feature_template: np.ndarray | None = None

    for candidate in candidate_list:
        started = time.perf_counter()
        attempt = _attempt_record(candidate, status="pending", elapsed_s=0.0)
        try:
            forward = forward_factory(candidate)
            request = build_endpoint_state_mapping_request(
                condition,
                candidate.sampling_coordinates_11d,
                prior_config=prior_config,
            )
        except Exception as exc:  # configuration/interface error: stop before publication
            attempt.update(
                status="configuration_error",
                error=str(exc),
                traceback=traceback.format_exc(),
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            attempts.append(attempt)
            raise EndpointSbiDatasetError(
                "endpoint SBI candidate setup failed; dataset not published", attempts=attempts
            ) from exc

        try:
            corrected = build_endpoint_corrected_state(
                request,
                forward=forward,
                accessible_fraction=fraction,
                inputs=corrected_state_inputs,
                seven_d_role=seven_d_role,
            )
        except EndpointStateProjectionInfeasible as exc:
            attempt.update(
                status="state_mapping_failed",
                error=str(exc),
                traceback=traceback.format_exc(),
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            attempts.append(attempt)
            continue
        except Exception as exc:
            attempt.update(
                status="configuration_error",
                error=str(exc),
                traceback=traceback.format_exc(),
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            attempts.append(attempt)
            raise EndpointSbiDatasetError(
                "endpoint state mapping failed; dataset not published", attempts=attempts
            ) from exc

        runner_request = EndpointRPTRunnerRequest(
            mapping_request=request,
            corrected_state=corrected,
            forward=forward,
            candidate=candidate,
            accessible_fraction=fraction,
            rpt_cycle=rpt,
            seven_d_log10_values=seven_d,
            corrected_state_inputs=corrected_state_inputs,
        )
        try:
            result = runner(runner_request)
        except EndpointForwardFailure as exc:
            attempt.update(
                status="forward_failed",
                error=str(exc),
                traceback=traceback.format_exc(),
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            attempts.append(attempt)
            continue
        except Exception as exc:
            attempt.update(
                status="configuration_error",
                error=str(exc),
                traceback=traceback.format_exc(),
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            attempts.append(attempt)
            raise EndpointSbiDatasetError(
                "injected endpoint RPT runner raised a configuration error", attempts=attempts
            ) from exc

        if not isinstance(result, Mapping):
            attempt.update(
                status="configuration_error",
                error="injected endpoint RPT runner must return a mapping",
                traceback=None,
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            attempts.append(attempt)
            raise EndpointSbiDatasetError(
                "injected endpoint RPT runner returned a non-mapping result", attempts=attempts
            )
        if result.get("status") != "completed":
            attempt.update(
                status="forward_failed",
                error=str(
                    result.get(
                        "failure_message",
                        "injected endpoint RPT runner reported a non-completed status",
                    )
                ),
                traceback=None,
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            attempts.append(attempt)
            continue
        if "step_results" not in result:
            attempt.update(
                status="configuration_error",
                error="injected endpoint RPT runner result lacks step_results",
                traceback=None,
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            attempts.append(attempt)
            raise EndpointSbiDatasetError(
                "injected endpoint RPT runner result has no step_results", attempts=attempts
            )

        try:
            observation, concatenation = _encode_model_observation(
                result["step_results"], prior_config
            )
        except Exception as exc:
            attempt.update(
                status="forward_failed",
                error=f"invalid model Q-V: {exc}",
                traceback=traceback.format_exc(),
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            attempts.append(attempt)
            continue

        inventories_before = getattr(corrected, "inventories_before", None)
        if not isinstance(inventories_before, Mapping):
            attempt.update(
                status="configuration_error",
                error="corrected state must expose native inventories_before",
                traceback=None,
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            attempts.append(attempt)
            raise EndpointSbiDatasetError(
                "corrected state lacks native inventories", attempts=attempts
            )
        try:
            features = _condition_feature_values(
                context=context,
                accessible_fraction=fraction,
                inventories_before=inventories_before,
            )
            record = _native_condition_record(
                context=context,
                accessible_fraction=fraction,
                seven_d_role=seven_d_role,
                rpt_cycle=rpt,
                inventories_before=inventories_before,
            )
        except Exception as exc:
            attempt.update(
                status="configuration_error",
                error=str(exc),
                traceback=traceback.format_exc(),
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            attempts.append(attempt)
            raise EndpointSbiDatasetError(
                "native endpoint condition features are invalid", attempts=attempts
            ) from exc
        if native_condition is None:
            native_condition = record
            condition_feature_template = features
        elif record != native_condition:
            attempt.update(
                status="configuration_error",
                error="native endpoint condition changed between candidates",
                traceback=None,
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            attempts.append(attempt)
            raise EndpointSbiDatasetError(
                "one endpoint dataset must have one fixed native condition", attempts=attempts
            )
        assert condition_feature_template is not None

        corrected_diagnostics = _corrected_state_diagnostics(corrected)
        runner_diagnostics = result.get("diagnostics") or {}
        if not isinstance(runner_diagnostics, Mapping):
            attempt.update(
                status="configuration_error",
                error="runner diagnostics must be a mapping",
                traceback=None,
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            attempts.append(attempt)
            raise EndpointSbiDatasetError(
                "runner diagnostics must be a mapping", attempts=attempts
            )
        sample_diagnostics = {
            "corrected_state": corrected_diagnostics,
            "cc_cv_concatenation": concatenation,
            "runner_diagnostics": dict(runner_diagnostics),
        }
        samples.append(
            EndpointSbiSample(
                candidate_id=candidate.candidate_id,
                sampling_coordinates_11d=candidate.sampling_coordinates_11d,
                physical_parameters_by_name=candidate.physical_parameters_by_name,
                observation_qv=observation,
                condition_features=condition_feature_template.copy(),
                diagnostics=sample_diagnostics,
            )
        )
        diagnostics.append(sample_diagnostics)
        attempt.update(status="completed", diagnostics=dict(runner_diagnostics))
        attempt["elapsed_s"] = time.perf_counter() - started
        attempts.append(attempt)

    if not samples or native_condition is None or condition_feature_template is None:
        raise EndpointSbiDatasetError(
            "no endpoint SBI candidate completed; no training dataset exists",
            attempts=attempts,
        )

    order = sorted(range(len(samples)), key=lambda index: _candidate_sort_key(samples[index]))
    samples = [samples[index] for index in order]
    diagnostics = [diagnostics[index] for index in order]

    candidate_ids = np.asarray([sample.candidate_id for sample in samples], dtype=np.int64)
    sampling_coordinates = np.asarray(
        [sample.sampling_coordinates_11d for sample in samples], dtype=np.float64
    )
    physical_parameters = np.asarray(
        [
            [sample.physical_parameters_by_name[name] for name in parameter_names]
            for sample in samples
        ],
        dtype=np.float64,
    )
    observations = np.asarray(
        [sample.observation_qv for sample in samples], dtype=np.float32
    ).reshape(-1, *ENDPOINT_OBSERVATION_SHAPE)
    condition_features = np.asarray(
        [sample.condition_features for sample in samples], dtype=np.float64
    )
    diagnostics_array = tuple(sample.diagnostics for sample in samples)

    permutation = np.random.default_rng(int(split_seed)).permutation(candidate_ids)
    train_count = 9 * int(candidate_ids.size) // 10
    train_ids = np.asarray(permutation[:train_count], dtype=np.int64)
    validation_ids = np.asarray(permutation[train_count:], dtype=np.int64)

    statuses = [attempt["status"] for attempt in attempts]
    metadata = {
        "experiment": ENDPOINT_SBI_EXPERIMENT,
        "dataset_role": "Joule-adapted",
        "status": ENDPOINT_SBI_DATASET_STATUS,
        "candidate_count": len(candidate_list),
        "completed_count": len(samples),
        "forward_failed_count": statuses.count("forward_failed"),
        "state_mapping_failed_count": statuses.count("state_mapping_failed"),
        "configuration_error_count": statuses.count("configuration_error"),
        "parameter_names": list(parameter_names),
        "coordinate_log10_flags": [
            bool(item["log10"]) for item in prior_config["prior"]["parameters"]
        ],
        "coordinate_semantics": (
            "theta is the registered 11D sampling vector, never decoded to physical "
            "units at train time; physical_parameters is the explicit decoded metadata"
        ),
        "observation_source": "caller_injected_RPT200_0.1C_CC_CV_model_forward",
        "observation_encoding": {
            "shape": list(ENDPOINT_OBSERVATION_SHAPE),
            "dtype": ENDPOINT_OBSERVATION_DTYPE.name,
            "channels": list(ENDPOINT_OBSERVATION_CHANNELS),
            "points": OBSERVATION_POINTS,
            "network_flattened_dimension": 200,
            "flatten_order": "row-major over (100, 2)",
            "time_reconstructed": False,
            "experimental_noise_added": False,
            "clipping": False,
        },
        "condition_feature_names": list(CONDITION_FEATURE_NAMES),
        "condition_features_exclude_target_theta": True,
        "measured_condition_observation_is_not_training_x": True,
        "solver_success_conditioned_dataset": True,
        "failure_selection_effect": (
            "success-only rows; every attempted candidate and failure is retained by "
            "candidate ID; no retry, refill or candidate replacement"
        ),
        "parameter_truth_available": False,
        "posterior_generated": False,
        "training_started": False,
        "scientific_acceptance": False,
        "fixed_7d_source": "native_endpoint_context.seven_d_log10_values",
        "seven_d_role": seven_d_role,
        "hidden_state_hypothesis": (
            "checkpoint boundary, pending handoff and mechanical LAM are explicit "
            "transfer hypotheses, not reidentified endpoint quantities"
        ),
        "split": {
            "validation_fraction": DEFAULT_VALIDATION_FRACTION,
            "split_seed": int(split_seed),
            "train_count": int(train_ids.size),
            "validation_count": int(validation_ids.size),
            "ready_for_training": 0 < int(train_ids.size) < int(candidate_ids.size),
        },
        "separate_format_reason": (
            "This dataset conditions every row on one fixed native endpoint context and "
            "carries per-row native-condition features. sbi_0p1c_training represents the "
            "independent-prior SBI_0.1C dataset, whose manifest status this module does not "
            "reuse; theta/x/dtype/split/candidate-ID conventions are shared, but the "
            "conditioning and candidate source are not interchangeable."
        ),
    }
    return EndpointSbiDataset(
        candidate_ids=candidate_ids,
        sampling_coordinates=sampling_coordinates,
        physical_parameters=physical_parameters,
        parameter_names=parameter_names,
        observations=observations,
        condition_features=condition_features,
        condition_feature_names=CONDITION_FEATURE_NAMES,
        native_condition=native_condition,
        measured_condition_qv=condition.observation_qv,
        train_ids=train_ids,
        validation_ids=validation_ids,
        attempts=tuple(attempts),
        diagnostics=diagnostics_array,
        metadata=metadata,
    )


def _corrected_state_diagnostics(corrected: Any) -> dict[str, Any]:
    diagnostics = {
        "state_kind": getattr(corrected, "state_kind", None),
        "delta_particle_lithium_mol": float(
            getattr(corrected, "delta_particle_lithium_mol")
        ),
    }
    for name in ("inventories_before", "inventories_after"):
        values = getattr(corrected, name, None)
        if isinstance(values, Mapping):
            diagnostics[name] = {
                key: float(value) for key, value in values.items()
            }
    provenance = getattr(corrected, "provenance", None)
    if isinstance(provenance, Mapping):
        diagnostics["mapping_name"] = provenance.get("mapping_name")
        diagnostics["mapping_source"] = provenance.get("source")
    return diagnostics


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{path.name}.pending")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def save_endpoint_sbi_dataset(dataset: EndpointSbiDataset, output_root: str | Path) -> Path:
    """Publish the endpoint dataset atomically; an existing root is never overwritten.

    The measured condition Q-V is stored separately from the model training
    observations. No content hash or approval gate is added.
    """
    if not isinstance(dataset, EndpointSbiDataset):
        raise TypeError("dataset must be an EndpointSbiDataset")
    output = validate_output_root(output_root)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output.name}_staging_", dir=output.parent
    ) as staging:
        stage = Path(staging)
        np.savez_compressed(
            stage / "completed_samples.npz",
            candidate_ids=dataset.candidate_ids,
            theta=dataset.sampling_coordinates,
            physical_parameters=dataset.physical_parameters,
            parameter_names=np.asarray(dataset.parameter_names, dtype="U64"),
            observations=dataset.observations,
            condition_features=dataset.condition_features,
            condition_feature_names=np.asarray(
                dataset.condition_feature_names, dtype="U64"
            ),
        )
        np.save(stage / "train_ids.npy", dataset.train_ids)
        np.save(stage / "validation_ids.npy", dataset.validation_ids)
        np.save(stage / "measured_condition_qv.npy", dataset.measured_condition_qv)
        _write_json(stage / "attempts.json", [dict(item) for item in dataset.attempts])
        _write_json(
            stage / "sample_diagnostics.json", [dict(item) for item in dataset.diagnostics]
        )
        _write_json(stage / "native_condition.json", dict(dataset.native_condition))
        _write_json(stage / "manifest.json", dict(dataset.metadata))
        if output.exists():
            raise FileExistsError(f"refusing to overwrite {output}")
        stage.rename(output)
    return output


def load_endpoint_sbi_dataset(root: str | Path) -> EndpointSbiDataset:
    """Load one published endpoint dataset and revalidate its format."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != ENDPOINT_SBI_DATASET_STATUS:
        raise ValueError("not an endpoint-conditioned SBI dataset manifest")
    if manifest.get("experiment") != ENDPOINT_SBI_EXPERIMENT:
        raise ValueError("not an endpoint-conditioned SBI experiment")
    with np.load(root / "completed_samples.npz", allow_pickle=False) as data:
        candidate_ids = data["candidate_ids"]
        sampling_coordinates = data["theta"]
        physical_parameters = data["physical_parameters"]
        parameter_names = tuple(str(value) for value in data["parameter_names"])
        observations = data["observations"]
        condition_features = data["condition_features"]
        condition_feature_names = tuple(
            str(value) for value in data["condition_feature_names"]
        )
    train_ids = np.load(root / "train_ids.npy", allow_pickle=False)
    validation_ids = np.load(root / "validation_ids.npy", allow_pickle=False)
    measured_condition_qv = np.load(root / "measured_condition_qv.npy", allow_pickle=False)
    attempts = tuple(json.loads((root / "attempts.json").read_text(encoding="utf-8")))
    diagnostics = tuple(
        json.loads((root / "sample_diagnostics.json").read_text(encoding="utf-8"))
    )
    native_condition = json.loads(
        (root / "native_condition.json").read_text(encoding="utf-8")
    )
    return EndpointSbiDataset(
        candidate_ids=candidate_ids,
        sampling_coordinates=sampling_coordinates,
        physical_parameters=physical_parameters,
        parameter_names=parameter_names,
        observations=observations,
        condition_features=condition_features,
        condition_feature_names=condition_feature_names,
        native_condition=native_condition,
        measured_condition_qv=measured_condition_qv,
        train_ids=train_ids,
        validation_ids=validation_ids,
        attempts=attempts,
        diagnostics=diagnostics,
        metadata=manifest,
    )
