"""Explicit endpoint-state mapping contracts and particle-field projection.

This module captures a same-source native engine context and the complete 11D
endpoint candidate. It does not map a native PyBaMM Solution or create a solved
state. A concrete state mapper remains an explicit caller dependency.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
from numbers import Real
import os
from pathlib import Path
import pickle
from types import MappingProxyType
from typing import Any, ClassVar

import cloudpickle
import numpy as np


class EndpointStateMappingUnavailable(NotImplementedError):
    """Raised when no explicit scientific endpoint-state mapper is supplied."""


class EndpointStateProjectionInfeasible(ValueError):
    """Raised when the requested particle-field projection violates bounds."""


def _finite_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real value")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real value")
    return result


def _readonly_float_array(value: Any, *, name: str, dtype: Any | None = None) -> np.ndarray:
    try:
        result = np.asarray(value, dtype=dtype).copy()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    result.setflags(write=False)
    return result


def _finite_named_values(values: Mapping[str, Any], *, name: str) -> Mapping[str, float]:
    if not isinstance(values, Mapping):
        raise TypeError(f"{name} must be a mapping")
    copied = {str(key): _finite_real(value, f"{name}[{key!r}]") for key, value in values.items()}
    return MappingProxyType(copied)


_CHECKPOINT_STATE_FILE = "native_state.pkl"
_CHECKPOINT_METADATA_FILE = "endpoint_checkpoint.json"
_CHECKPOINT_SERIALIZATION = "cloudpickle_trusted_local_pybamm_last_state"
_CHECKPOINT_REQUIRED_KEYS = (
    "cell_id",
    "rpt_cycle",
    "batch",
    "solution",
    "boundary",
    "handoff",
    "mechanical_lam_increment_mol",
    "provenance",
    "model_time_s",
    "seven_d_log10_values",
    "sei_reference_thickness_m",
)


@dataclass(frozen=True)
class EndpointCheckpoint:
    """Native RPT full-charge state plus explicit accounting and provenance.

    The native solution, boundary, and pending handoff are retained as opaque
    local objects. The checkpoint does not certify source matching or that the
    state is a valid continuation state.
    """

    native_solution: Any = field(repr=False, compare=False)
    boundary: Any = field(repr=False, compare=False)
    pending_handoff: Any = field(repr=False, compare=False)
    mechanical_lam_increment_mol: float
    model_time_s: float
    seven_d_log10_values: tuple[float, ...]
    sei_reference_thickness_m: float
    provenance: Mapping[str, Any] = field(repr=False, compare=False)
    metadata: Mapping[str, Any] = field(repr=False, compare=False)
    anode_overhang: Any | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.native_solution is None or self.boundary is None or self.pending_handoff is None:
            raise ValueError("native solution, boundary, and pending handoff are required")
        for name in ("mechanical_lam_increment_mol", "model_time_s", "sei_reference_thickness_m"):
            value = _finite_real(getattr(self, name), name)
            if name == "sei_reference_thickness_m" and value <= 0:
                raise ValueError(f"{name} must be positive")
            if name in ("mechanical_lam_increment_mol", "model_time_s") and value < 0:
                raise ValueError(f"{name} must be nonnegative")
            object.__setattr__(self, name, value)
        seven_d = tuple(
            _finite_real(value, "seven_d_log10_values") for value in self.seven_d_log10_values
        )
        if len(seven_d) != 7:
            raise ValueError("seven_d_log10_values must contain all seven coordinates")
        object.__setattr__(self, "seven_d_log10_values", seven_d)
        if not isinstance(self.provenance, Mapping):
            raise TypeError("provenance must be a mapping")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(self, "provenance", MappingProxyType(deepcopy(dict(self.provenance))))
        object.__setattr__(self, "metadata", MappingProxyType(deepcopy(dict(self.metadata))))


def save_endpoint_checkpoint(directory: str | Path, payload: Mapping[str, Any]) -> Path:
    """Persist one native endpoint state and its plain metadata.

    The directory is caller-chosen; existing checkpoint metadata is never
    overwritten. The returned path is the JSON metadata file.
    """
    if not isinstance(payload, Mapping):
        raise TypeError("endpoint checkpoint payload must be a mapping")
    missing = [key for key in _CHECKPOINT_REQUIRED_KEYS if key not in payload]
    if missing:
        raise ValueError(f"endpoint checkpoint payload is missing keys: {missing}")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metadata_path = directory / _CHECKPOINT_METADATA_FILE
    if metadata_path.exists():
        raise FileExistsError(f"endpoint checkpoint already exists: {metadata_path}")
    state_path = directory / _CHECKPOINT_STATE_FILE
    with state_path.open("wb") as handle:
        cloudpickle.dump(
            {
                "solution": payload["solution"],
                "boundary": payload["boundary"],
                "handoff": payload["handoff"],
            },
            handle,
        )
    metadata = {
        key: payload[key]
        for key in (
            "cell_id",
            "rpt_cycle",
            "batch",
            "provenance",
            "mechanical_lam_increment_mol",
            "model_time_s",
            "seven_d_log10_values",
            "sei_reference_thickness_m",
        )
    }
    overhang = payload.get("anode_overhang")
    if overhang is not None:
        if callable(getattr(overhang, "to_dict", None)):
            overhang = overhang.to_dict()
        if not isinstance(overhang, Mapping):
            raise TypeError("anode_overhang must be a mapping or serializable state")
        metadata["anode_overhang"] = dict(overhang)
    metadata["state_serialization"] = _CHECKPOINT_SERIALIZATION
    pending = metadata_path.with_name(f".{metadata_path.name}.pending")
    pending.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(pending, metadata_path)
    return metadata_path


_LEGACY_CHECKPOINT_MODULE_MAP: dict[str, str] = {
    "degradation": "cccv_simulation",
    "degradation.joule_mj1_7d_fixed_parameters": "identification_7d.fixed_parameters",
    "degradation.li2025_7d_parameters": "identification_7d.prior",
    "degradation.joule_mj1_dryout_bridge": "cccv_simulation.dryout_bridge",
    "degradation.joule_mj1_dryout_observables": "cccv_simulation.dryout_observables",
    "degradation.joule_mj1_porosity": "cccv_simulation.porosity",
    "degradation.joule_mj1_positive_current": "cccv_simulation.positive_current",
    "degradation.joule_mj1_spatial_average": "cccv_simulation.spatial_average",
    "degradation.joule_mj1_volume_observation": "cccv_simulation.volume_observation",
    "degradation.joule_mj1_wetted_domain": "cccv_simulation.wetted_domain",
    "degradation.joule_mj1_wetted_domain_boundary": "cccv_simulation.wetted_domain_boundary",
    "degradation.joule_mj1_wetted_domain_forward": "cccv_simulation.wetted_domain_forward",
    "degradation.joule_mj1_wetting": "cccv_simulation.wetting",
    "degradation.joule_mj1_endpoint_state": "cccv_simulation.endpoint_state",
    "degradation.joule_mj1_endpoint_initial_state": "cccv_simulation.endpoint_initial_state",
    "degradation.joule_mj1_endpoint_continuation": "cccv_simulation.endpoint_continuation",
    "degradation.joule_mj1_rpt": "cccv_simulation.rpt_protocol",
    "degradation.joule_mj1_protocol": "cccv_simulation.rpt_protocol",
    "degradation.joule_mj1_trajectory": "cccv_simulation.rpt_protocol",
    "calibration": "identification_11d",
    "calibration.joule_mj1_endpoint_sbi": "identification_11d.endpoint_sbi",
    "calibration.joule_mj1_endpoint_sbi_condition": "identification_11d.endpoint_condition",
    "calibration.joule_mj1_endpoint_sbi_shared": "identification_11d.endpoint_shared",
}


class _CheckpointUnpickler(pickle.Unpickler):
    """Resolve historical names for trusted local CCCV checkpoints."""

    def find_class(self, module: str, name: str) -> Any:
        # Phase 3 checkpoints predate the package rename.
        if module == "mscc_simulation" or module.startswith("mscc_simulation."):
            module = "cccv_simulation" + module.removeprefix("mscc_simulation")
        return super().find_class(_LEGACY_CHECKPOINT_MODULE_MAP.get(module, module), name)


def load_endpoint_checkpoint(path: str | Path) -> EndpointCheckpoint:
    """Read one locally trusted endpoint checkpoint without source certification."""
    metadata_path = Path(path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, Mapping):
        raise ValueError("endpoint checkpoint metadata must be a JSON object")
    if metadata.get("state_serialization") != _CHECKPOINT_SERIALIZATION:
        raise ValueError("endpoint checkpoint has an unregistered state serialization")
    missing = [
        key
        for key in (
            "mechanical_lam_increment_mol",
            "model_time_s",
            "seven_d_log10_values",
            "sei_reference_thickness_m",
            "provenance",
        )
        if key not in metadata
    ]
    if missing:
        raise ValueError(f"endpoint checkpoint metadata is missing keys: {missing}")
    state_path = metadata_path.with_name(_CHECKPOINT_STATE_FILE)
    with state_path.open("rb") as handle:
        state = _CheckpointUnpickler(handle).load()
    if not isinstance(state, Mapping) or set(state) != {"solution", "boundary", "handoff"}:
        raise ValueError("endpoint checkpoint native state is incomplete")
    overhang = metadata.get("anode_overhang")
    if overhang is not None:
        if not isinstance(overhang, Mapping):
            raise ValueError("checkpoint anode_overhang metadata must be an object")
        from cccv_simulation.anode_overhang import AnodeOverhangState

        overhang = AnodeOverhangState.from_dict(overhang)
    return EndpointCheckpoint(
        native_solution=state["solution"],
        boundary=state["boundary"],
        pending_handoff=state["handoff"],
        mechanical_lam_increment_mol=metadata["mechanical_lam_increment_mol"],
        model_time_s=metadata["model_time_s"],
        seven_d_log10_values=tuple(metadata["seven_d_log10_values"]),
        sei_reference_thickness_m=metadata["sei_reference_thickness_m"],
        provenance=metadata.get("provenance", {}),
        metadata=metadata,
        anode_overhang=overhang,
    )


@dataclass(frozen=True)
class NativeEndpointContext:
    """Read-only references and accounting captured from an engine endpoint.

    ``native_solution``, ``boundary`` and ``pending_handoff`` are retained by
    object identity. Small accounting and provenance values are copied. This
    container does not certify that its engine-held object is a valid
    continuation state or that input/Q-V provenance is source-matched. Cold
    parameter initialization remains distinguishable through raw provenance.
    """

    source_identity_verified: ClassVar[bool] = False
    measured_q0_event_verified: ClassVar[bool] = False

    cell_id: int
    rpt_cycle: int
    source_phase: str
    source_status: str | None
    source_member: str | None
    native_solution: Any = field(repr=False, compare=False)
    boundary: Any = field(repr=False, compare=False)
    mechanical_lam_increment_mol: float
    pending_handoff: Any = field(repr=False, compare=False)
    soc_zero_anchor_discharge_capacity_ah: float | None
    model_time_s: float
    seven_d_log10_values: tuple[float, ...]
    sei_reference_thickness_m: float
    source_state_provenance: Mapping[str, Any] = field(repr=False, compare=False)
    source_input_metadata: Mapping[str, Any] = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        for name in ("cell_id", "rpt_cycle"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.source_phase, str) or not self.source_phase.strip():
            raise ValueError("source_phase must identify the native endpoint phase")
        if self.source_status is not None and not isinstance(self.source_status, str):
            raise TypeError("source_status must preserve the engine state-kind string or None")
        if self.source_member is not None and (
            not isinstance(self.source_member, str) or not self.source_member.strip()
        ):
            raise ValueError("source_member must be a nonempty string or None")
        if self.native_solution is None or self.boundary is None or self.pending_handoff is None:
            raise ValueError("native solution, boundary, and pending handoff are required")

        for name in (
            "mechanical_lam_increment_mol",
            "soc_zero_anchor_discharge_capacity_ah",
            "model_time_s",
            "sei_reference_thickness_m",
        ):
            value = getattr(self, name)
            if name == "soc_zero_anchor_discharge_capacity_ah" and value is None:
                continue
            value = _finite_real(value, name)
            if name == "sei_reference_thickness_m" and value <= 0:
                raise ValueError(f"{name} must be positive")
            if name in ("mechanical_lam_increment_mol", "model_time_s") and value < 0:
                raise ValueError(f"{name} must be nonnegative")
            object.__setattr__(self, name, value)

        seven_d = tuple(_finite_real(value, "seven_d_log10_values") for value in self.seven_d_log10_values)
        if len(seven_d) != 7:
            raise ValueError("seven_d_log10_values must contain all seven coordinates")
        object.__setattr__(self, "seven_d_log10_values", seven_d)
        if not isinstance(self.source_state_provenance, Mapping):
            raise TypeError("source_state_provenance must be a mapping")
        if not isinstance(self.source_input_metadata, Mapping):
            raise TypeError("source_input_metadata must be a mapping")
        object.__setattr__(
            self,
            "source_state_provenance",
            MappingProxyType(deepcopy(dict(self.source_state_provenance))),
        )
        object.__setattr__(
            self,
            "source_input_metadata",
            MappingProxyType(deepcopy(dict(self.source_input_metadata))),
        )

    @classmethod
    def from_rpt_checkpoint(
        cls,
        checkpoint: EndpointCheckpoint,
        *,
        source_input_metadata: Mapping[str, Any] | None = None,
    ) -> "NativeEndpointContext":
        """Build a pre-discharge context from a saved full-charge checkpoint.

        The SOC zero anchor is deliberately ``None``: it is established only
        after the following 0.1C complete discharge. The checkpoint's event and
        state kind remain declarations, not source-match evidence.
        """
        if not isinstance(checkpoint, EndpointCheckpoint):
            raise TypeError("checkpoint must be an EndpointCheckpoint")
        provenance = checkpoint.provenance
        event = provenance.get("completed_event")
        if not isinstance(event, str) or not event.strip():
            raise ValueError("endpoint checkpoint provenance has no completed event")
        return cls(
            cell_id=provenance.get("cell_id"),
            rpt_cycle=provenance.get("rpt_cycle"),
            source_phase=event,
            source_status=(
                None if provenance.get("state_kind") is None
                else str(provenance["state_kind"])
            ),
            source_member=provenance.get("source_member"),
            native_solution=checkpoint.native_solution,
            boundary=checkpoint.boundary,
            mechanical_lam_increment_mol=checkpoint.mechanical_lam_increment_mol,
            pending_handoff=checkpoint.pending_handoff,
            soc_zero_anchor_discharge_capacity_ah=None,
            model_time_s=checkpoint.model_time_s,
            seven_d_log10_values=checkpoint.seven_d_log10_values,
            sei_reference_thickness_m=checkpoint.sei_reference_thickness_m,
            source_state_provenance=provenance,
            source_input_metadata=(
                checkpoint.metadata
                if source_input_metadata is None
                else source_input_metadata
            ),
        )

    @classmethod
    def from_engine(cls, engine: Any) -> "NativeEndpointContext":
        """Read one engine endpoint and its existing accounting metadata.

        This retains the engine's state object without copying or advancing it.
        The source identities and phase are raw engine declarations, not
        external source-match evidence. Missing metadata or references fail
        explicitly; no source value is inferred from a later phase or default.
        """
        native_solution = getattr(engine, "_state", None)
        boundary = getattr(engine, "boundary", None)
        pending_handoff = getattr(engine, "_pending_handoff", None)
        provenance = getattr(engine, "_state_provenance", None)
        source_inputs = getattr(engine, "input_source", None)
        if native_solution is None or boundary is None or pending_handoff is None:
            raise ValueError("engine endpoint context lacks state, boundary, or pending handoff")
        if not isinstance(provenance, Mapping) or not isinstance(source_inputs, Mapping):
            raise ValueError("engine lacks native state or input provenance")
        source_phase = provenance.get("phase")
        if not isinstance(source_phase, str) or not source_phase.strip():
            raise ValueError("engine state provenance has no explicit source phase")

        cell_id = provenance.get("cell_id")
        rpt_cycle = provenance.get("rpt_cycle")
        if isinstance(cell_id, bool) or not isinstance(cell_id, int):
            raise ValueError("native state provenance has no integer cell_id")
        if isinstance(rpt_cycle, bool) or not isinstance(rpt_cycle, int):
            raise ValueError("native state provenance has no integer rpt_cycle")
        if "cell_id" in source_inputs and source_inputs["cell_id"] != cell_id:
            raise ValueError("native state and declared input cell_id differ")
        if "rpt_cycle" in source_inputs and source_inputs["rpt_cycle"] != rpt_cycle:
            raise ValueError("native state and declared input rpt_cycle differ")

        source_member = provenance.get("source_member")
        if (
            "source_member" in provenance
            and "source_member" in source_inputs
            and provenance["source_member"] != source_inputs["source_member"]
        ):
            raise ValueError("native state and input source_member differ")

        try:
            sei_reference = engine.parameter_values["Initial SEI thickness [m]"]
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError("engine has no registered Initial SEI thickness reference") from exc
        anchor = getattr(engine, "_zero_anchor_discharge_capacity_ah", None)
        if anchor is None:
            raise ValueError("engine has no finite soc_zero_anchor_discharge_capacity_ah")

        return cls(
            cell_id=cell_id,
            rpt_cycle=rpt_cycle,
            source_phase=source_phase,
            source_status=(
                None if provenance.get("state_kind") is None
                else str(provenance["state_kind"])
            ),
            source_member=source_member,
            native_solution=native_solution,
            boundary=boundary,
            mechanical_lam_increment_mol=getattr(engine, "mechanical_lam_increment_mol"),
            pending_handoff=pending_handoff,
            soc_zero_anchor_discharge_capacity_ah=anchor,
            model_time_s=getattr(engine, "_model_time_s"),
            seven_d_log10_values=getattr(engine, "log10_7d_parameters"),
            sei_reference_thickness_m=sei_reference,
            source_state_provenance=provenance,
            source_input_metadata=source_inputs,
        )


@dataclass(frozen=True)
class EndpointStateMappingRequest:
    """Unapplied endpoint-SBI candidate with all eleven coordinates retained."""

    native_context: NativeEndpointContext
    observation_qv: np.ndarray = field(repr=False, compare=False)
    sampling_parameter_names: tuple[str, ...]
    sampling_coordinates_11d: tuple[float, ...]
    physical_parameters_by_name: Mapping[str, float]

    def __post_init__(self) -> None:
        if not isinstance(self.native_context, NativeEndpointContext):
            raise TypeError("native_context must be a NativeEndpointContext")
        names = tuple(self.sampling_parameter_names)
        if len(names) != 11 or len(set(names)) != 11 or any(
            not isinstance(name, str) or not name.strip() for name in names
        ):
            raise ValueError("sampling_parameter_names must name all eleven unique coordinates")
        coordinates = tuple(
            _finite_real(value, "sampling_coordinates_11d")
            for value in self.sampling_coordinates_11d
        )
        if len(coordinates) != 11:
            raise ValueError("sampling_coordinates_11d must retain all eleven axes")
        physical = _finite_named_values(
            self.physical_parameters_by_name, name="physical_parameters_by_name"
        )
        if set(physical) != set(names):
            raise ValueError(
                "physical_parameters_by_name must use the same complete eleven names "
                "as sampling_parameter_names"
            )
        qv = _readonly_float_array(self.observation_qv, name="observation_qv")
        if qv.shape != (100, 2) or qv.dtype != np.float32:
            raise ValueError("observation_qv must be encoded float32 with shape (100, 2)")
        object.__setattr__(self, "sampling_parameter_names", names)
        object.__setattr__(self, "sampling_coordinates_11d", coordinates)
        object.__setattr__(self, "physical_parameters_by_name", physical)
        object.__setattr__(self, "observation_qv", qv)


@dataclass(frozen=True)
class EndpointStateMappingResult:
    """Payload from an explicit mapper; it is not a solved native Solution."""

    request: EndpointStateMappingRequest = field(repr=False, compare=False)
    mapping_name: str
    mapped_initial_conditions: Mapping[str, Any] = field(repr=False, compare=False)
    inventories_before: Mapping[str, float] | None = None
    inventories_after: Mapping[str, float] | None = None
    external_correction_delta: Mapping[str, float] | None = None
    state_transition_kind: ClassVar[str] = "explicit_endpoint_state_mapping"

    def __post_init__(self) -> None:
        if not isinstance(self.request, EndpointStateMappingRequest):
            raise TypeError("result request must be an EndpointStateMappingRequest")
        if not isinstance(self.mapping_name, str) or not self.mapping_name.strip():
            raise ValueError("mapping_name must explicitly identify the mapper")
        if not isinstance(self.mapped_initial_conditions, Mapping) or not self.mapped_initial_conditions:
            raise ValueError("mapped_initial_conditions must contain explicit mapper output")
        object.__setattr__(
            self, "mapped_initial_conditions", MappingProxyType(dict(self.mapped_initial_conditions))
        )
        for name in (
            "inventories_before",
            "inventories_after",
            "external_correction_delta",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _finite_named_values(value, name=name))


@dataclass(frozen=True)
class EndpointParticleFieldProjection:
    """Array-only proposed particle ICs and the separate particle-Li delta."""

    eps_s_before: np.ndarray = field(repr=False, compare=False)
    eps_s_after: np.ndarray = field(repr=False, compare=False)
    c_s_before_mol_m3: np.ndarray = field(repr=False, compare=False)
    c_s_after_mol_m3: np.ndarray = field(repr=False, compare=False)
    c_offset_mol_m3: float
    eps_s_native_volume_mean: float
    eps_s_target_volume_mean: float
    c_s_native_mean_under_target_eps_mol_m3: float
    theta_target: float
    c_s_max_mol_m3: float
    eps_s_upper: float
    geometric_area_m2: float
    accessible_fraction: float
    electrode_thickness_m: float
    particle_radius_m: float
    particle_lithium_before_mol: float
    particle_lithium_after_mol: float
    delta_particle_lithium_mol: float
    state_transition_kind: ClassVar[str] = "particle_field_projection_payload_only"

    def __post_init__(self) -> None:
        for name in ("eps_s_before", "eps_s_after", "c_s_before_mol_m3", "c_s_after_mol_m3"):
            array = _readonly_float_array(getattr(self, name), name=name)
            object.__setattr__(self, name, array)
        for name in (
            "c_offset_mol_m3",
            "eps_s_native_volume_mean",
            "eps_s_target_volume_mean",
            "c_s_native_mean_under_target_eps_mol_m3",
            "theta_target",
            "c_s_max_mol_m3",
            "eps_s_upper",
            "geometric_area_m2",
            "accessible_fraction",
            "electrode_thickness_m",
            "particle_radius_m",
            "particle_lithium_before_mol",
            "particle_lithium_after_mol",
            "delta_particle_lithium_mol",
        ):
            object.__setattr__(self, name, _finite_real(getattr(self, name), name))


def project_particle_fields(
    native_eps_s: Any,
    native_c_s_mol_m3: Any,
    *,
    axial_volume_weights: Any,
    radial_volume_weights: Any,
    eps_s_target: float,
    theta_target: float,
    c_s_max_mol_m3: float,
    eps_s_upper: float,
    geometric_area_m2: float,
    accessible_fraction: float,
    electrode_thickness_m: float,
    particle_radius_m: float,
) -> EndpointParticleFieldProjection:
    """Project ``(x, r)`` particle fields without creating or advancing a model.

    The EPS profile is scaled pointwise to the requested axial volume mean.
    Solid concentration receives one constant offset so its mean under the new
    EPS and radial/axial volume weights equals ``c_s_max * theta_target``.
    Bounds are checked explicitly; no clipping or external-pool reallocation is
    performed. The returned arrays are IC payloads only, not a Solution.
    Radius is recorded as a frozen geometry input; ``radial_volume_weights``
    already encode the caller's spherical-volume quadrature.
    """
    eps_native = _readonly_float_array(native_eps_s, name="native_eps_s")
    c_native = _readonly_float_array(native_c_s_mol_m3, name="native_c_s_mol_m3")
    x_weights = _readonly_float_array(axial_volume_weights, name="axial_volume_weights")
    r_weights = _readonly_float_array(radial_volume_weights, name="radial_volume_weights")
    if eps_native.ndim != 1 or x_weights.shape != eps_native.shape:
        raise ValueError("native_eps_s and axial_volume_weights must be matching (x,) arrays")
    if r_weights.ndim != 1:
        raise ValueError("radial_volume_weights must be a one-dimensional (r,) array")
    if c_native.ndim != 2 or c_native.shape != (eps_native.size, r_weights.size):
        raise ValueError("native_c_s_mol_m3 must have shape (x, r) matching the volume weights")
    if np.any(x_weights < 0) or float(x_weights.sum()) <= 0:
        raise ValueError("axial volume weights must be nonnegative with positive total weight")
    if np.any(r_weights < 0) or float(r_weights.sum()) <= 0:
        raise ValueError("radial volume weights must be nonnegative with positive total weight")

    eps_target = _finite_real(eps_s_target, "eps_s_target")
    theta = _finite_real(theta_target, "theta_target")
    c_max = _finite_real(c_s_max_mol_m3, "c_s_max_mol_m3")
    eps_upper = _finite_real(eps_s_upper, "eps_s_upper")
    area = _finite_real(geometric_area_m2, "geometric_area_m2")
    fraction = _finite_real(accessible_fraction, "accessible_fraction")
    thickness = _finite_real(electrode_thickness_m, "electrode_thickness_m")
    radius = _finite_real(particle_radius_m, "particle_radius_m")
    if eps_target <= 0 or eps_upper <= 0 or eps_upper > 1.0:
        raise ValueError("active material target must be positive and eps_s_upper must lie in (0, 1]")
    if not 0.0 <= theta <= 1.0:
        raise EndpointStateProjectionInfeasible("theta_target must lie in [0, 1]")
    if c_max <= 0 or area <= 0 or thickness <= 0 or radius <= 0:
        raise ValueError(
            "c_s_max_mol_m3, geometric_area_m2, electrode_thickness_m, "
            "and particle_radius_m must be positive"
        )
    if not 0.0 < fraction <= 1.0:
        raise ValueError("accessible_fraction must lie in (0, 1]")
    if np.any(eps_native < 0) or np.any(eps_native > eps_upper):
        raise EndpointStateProjectionInfeasible("native eps_s profile is outside its physical bounds")
    if np.any(c_native < 0) or np.any(c_native > c_max):
        raise EndpointStateProjectionInfeasible("native c_s profile is outside [0, c_s_max]")

    x_weights = x_weights / float(x_weights.sum())
    r_weights = r_weights / float(r_weights.sum())
    eps_mean = float(np.dot(x_weights, eps_native))
    if eps_mean <= 0:
        raise EndpointStateProjectionInfeasible("native eps_s volume mean must be positive")
    eps_after = eps_native * (eps_target / eps_mean)
    if np.any(eps_after < 0) or np.any(eps_after > eps_upper):
        raise EndpointStateProjectionInfeasible(
            "scaled eps_s profile exceeds its physical upper bound"
        )

    native_particle_means = c_native @ r_weights
    c_native_mean_under_target_eps = float(np.dot(x_weights * eps_after, native_particle_means) / eps_target)
    c_offset = c_max * theta - c_native_mean_under_target_eps
    c_after = c_native + c_offset
    if np.any(c_after < 0) or np.any(c_after > c_max):
        raise EndpointStateProjectionInfeasible(
            "constant theta offset puts at least one c_s value outside [0, c_s_max]"
        )

    volume_m3 = area * fraction * thickness
    particle_lithium_before = volume_m3 * float(
        np.dot(x_weights * eps_native, native_particle_means)
    )
    particle_lithium_after = volume_m3 * float(
        np.dot(x_weights * eps_after, c_after @ r_weights)
    )
    return EndpointParticleFieldProjection(
        eps_s_before=eps_native,
        eps_s_after=eps_after,
        c_s_before_mol_m3=c_native,
        c_s_after_mol_m3=c_after,
        c_offset_mol_m3=c_offset,
        eps_s_native_volume_mean=eps_mean,
        eps_s_target_volume_mean=float(np.dot(x_weights, eps_after)),
        c_s_native_mean_under_target_eps_mol_m3=c_native_mean_under_target_eps,
        theta_target=theta,
        c_s_max_mol_m3=c_max,
        eps_s_upper=eps_upper,
        geometric_area_m2=area,
        accessible_fraction=fraction,
        electrode_thickness_m=thickness,
        particle_radius_m=radius,
        particle_lithium_before_mol=particle_lithium_before,
        particle_lithium_after_mol=particle_lithium_after,
        delta_particle_lithium_mol=particle_lithium_after - particle_lithium_before,
    )


def apply_endpoint_state_mapping(
    request: EndpointStateMappingRequest,
    *,
    mapper: Callable[[EndpointStateMappingRequest], EndpointStateMappingResult] | None = None,
) -> EndpointStateMappingResult:
    """Call only an explicitly supplied mapper and bind its result to request."""
    if mapper is None:
        raise EndpointStateMappingUnavailable(
            "native endpoint mapping is not implemented; no identity or uniform fallback is available"
        )
    if not callable(mapper):
        raise TypeError("mapper must be a callable explicit endpoint-state mapping")
    result = mapper(request)
    if not isinstance(result, EndpointStateMappingResult):
        raise TypeError("endpoint mapper must return EndpointStateMappingResult")
    if result.request is not request:
        raise ValueError("endpoint mapper result must retain the same mapping request")
    return result
