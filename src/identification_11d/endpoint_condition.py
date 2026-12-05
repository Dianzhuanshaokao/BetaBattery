"""Full native differential state and frozen condition scaling for endpoint SBI.

This module extracts a fixed 188D, same-phase physical condition from an
existing ``NativeEndpointContext``. It does not build a model, alter a state,
recompute algebraic variables, or call a solver. The caller owns DAE
consistent-state construction and all forward execution.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
import re
from types import MappingProxyType
from typing import Any

import numpy as np

from cccv_simulation.dryout_bridge import DryoutBoundary
from cccv_simulation.endpoint_state import NativeEndpointContext
from cccv_simulation.wetted_domain import SolidLithiumInventory
from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary
from cccv_simulation.wetted_domain_forward import WettedDomainHandoff


EXPECTED_SOURCE_PHASE = "rpt200_full_charge_after_soc_pulses"
MULTI_RPT_SOURCE_PHASES: tuple[str, ...] = (
    "rpt200_full_charge_after_soc_pulses",
    "rpt300_full_charge_after_soc_pulses",
    "rpt400_full_charge_after_soc_pulses",
)
EXPECTED_DIFFERENTIAL_STATE_DIMENSION = 152
EXPECTED_ALGEBRAIC_STATE_DIMENSION = 29
EXPECTED_CONDITION_DIMENSION = 188
CONDITION_SCHEMA_VERSION = 1
DEFAULT_NEAR_CONSTANT_STD_THRESHOLD = 1e-10
SUPPORTED_PROJECTION_MODES = ("identity", "svd")

_UNIT_SUFFIX = re.compile(r"\[([^\]]+)\]$")
_SEVEN_D_NAMES = tuple(f"seven_d_log10_{index}" for index in range(7))
_CANDIDATE_SETTING_NAMES = (
    "material_volume_porosity_candidate",
    "positive_current_candidate",
)
_SOLID_LITHIUM_FIELDS = (
    "negative_particles_mol",
    "positive_particles_mol",
    "planar_sei_mol",
    "crack_sei_mol",
    "plated_mol",
    "dead_mol",
)
_DRYOUT_LOCAL_FIELDS = (
    ("pore_volume_m3", "m^3"),
    ("jelly_roll_liquid_volume_m3", "m^3"),
    ("reservoir_volume_m3", "m^3"),
    ("jelly_roll_lithium_mol", "mol"),
    ("jelly_roll_ec_mol", "mol"),
    ("reservoir_lithium_mol", "mol"),
    ("reservoir_ec_mol", "mol"),
    ("effective_wetted_fraction", "1"),
)


class EndpointConditionUnsupported(ValueError):
    """Raised when a native context does not match the fixed RPT200 layout."""


def _finite_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise EndpointConditionUnsupported(f"{name} must be a finite real value")
    result = float(value)
    if not math.isfinite(result):
        raise EndpointConditionUnsupported(f"{name} must be a finite real value")
    return result


def _jsonable(value: Any, *, name: str) -> Any:
    """Copy fixed layout metadata into plain JSON values without repr fallbacks."""
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise EndpointConditionUnsupported(f"{name} contains a nonfinite float")
        return value
    if isinstance(value, np.generic):
        return _jsonable(value.item(), name=name)
    if isinstance(value, np.ndarray):
        if not np.isfinite(value).all():
            raise EndpointConditionUnsupported(f"{name} contains a nonfinite array")
        return [_jsonable(item, name=name) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable(item, name=f"{name}.{key}")
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_jsonable(item, name=name) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_jsonable(item, name=name) for item in value)
    enum_value = getattr(value, "value", None)
    if enum_value is not None:
        return _jsonable(enum_value, name=name)
    raise EndpointConditionUnsupported(
        f"{name} contains unsupported metadata type {type(value).__name__}"
    )


def _variable_name(variable: Any) -> str:
    name = getattr(variable, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise EndpointConditionUnsupported("native differential variable has no stable name")
    return name


def _unit_from_name(name: str) -> str:
    match = _UNIT_SUFFIX.search(name)
    return match.group(1) if match is not None else "1"


def _model_mesh(model: Any) -> Any:
    mesh = getattr(model, "mesh", None)
    if mesh is None:
        discretisation = getattr(
            getattr(model, "symbol_processor", None), "discretisation", None
        )
        mesh = getattr(discretisation, "mesh", None)
    if mesh is None or not callable(getattr(mesh, "keys", None)):
        raise EndpointConditionUnsupported("native model has no readable discretisation mesh")
    return mesh


def _mesh_point_count(mesh: Any, domain_name: str) -> int | None:
    try:
        domain = mesh[domain_name]
    except (KeyError, TypeError):
        return None
    count = getattr(domain, "npts", None)
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
        nodes = np.asarray(getattr(domain, "nodes", ())).reshape(-1)
        count = int(nodes.size) if nodes.size else None
    return None if count is None else int(count)


def _mesh_signature(model: Any) -> tuple[tuple[str, int, tuple[float, ...], tuple[float, ...]], ...]:
    mesh = _model_mesh(model)
    base_domains = getattr(mesh, "base_domains", None)
    if isinstance(base_domains, (tuple, list)) and base_domains:
        domain_names = [str(name) for name in base_domains]
    else:
        domain_names = []
        for key in mesh.keys():
            if isinstance(key, tuple):
                if len(key) != 1:
                    continue
                domain_names.append(str(key[0]))
            else:
                domain_names.append(str(key))
        domain_names = sorted(set(domain_names))
    result = []
    for domain_name in domain_names:
        try:
            domain = mesh[domain_name]
        except (KeyError, TypeError) as exc:
            raise EndpointConditionUnsupported(
                f"native mesh base domain {domain_name!r} is unavailable"
            ) from exc
        nodes = np.asarray(getattr(domain, "nodes", ()), dtype=np.float64).reshape(-1)
        edges = np.asarray(getattr(domain, "edges", ()), dtype=np.float64).reshape(-1)
        count = _mesh_point_count(mesh, domain_name)
        if count is None:
            raise EndpointConditionUnsupported(f"native mesh domain {domain_name!r} has no point count")
        # A zero-dimensional/single-point mesh has no spatial coordinates to
        # compare; its point count and domain identity still define its layout.
        if count > 1 and (not nodes.size or not edges.size):
            raise EndpointConditionUnsupported(
                f"native mesh domain {domain_name!r} lacks fixed nodes and edges"
            )
        if not np.isfinite(nodes).all() or not np.isfinite(edges).all():
            raise EndpointConditionUnsupported(
                f"native mesh domain {domain_name!r} has nonfinite coordinates"
            )
        result.append(
            (
                domain_name,
                count,
                tuple(float(value) for value in nodes),
                tuple(float(value) for value in edges),
            )
        )
    if not result:
        raise EndpointConditionUnsupported("native model mesh has no domains")
    return tuple(result)


def _domain_axes(variable: Any) -> tuple[tuple[str, tuple[str, ...]], ...]:
    domains = getattr(variable, "domains", None)
    if not isinstance(domains, Mapping):
        return ()
    result = []
    for axis in ("primary", "secondary", "tertiary", "quaternary"):
        raw = domains.get(axis, ())
        if isinstance(raw, str):
            names = (raw,)
        elif isinstance(raw, (tuple, list)):
            names = tuple(str(item) for item in raw)
        else:
            names = ()
        if names:
            result.append((axis, names))
    return tuple(result)


def _field_shape(variable: Any, mesh: Any, value_count: int) -> tuple[int, ...]:
    axes = []
    for _, domain_names in _domain_axes(variable):
        counts = [_mesh_point_count(mesh, name) for name in domain_names]
        if any(count is None for count in counts):
            return (value_count,)
        axes.append(sum(int(count) for count in counts if count is not None))
    if axes and math.prod(axes) == value_count:
        return tuple(axes)
    return (value_count,)


def _slices_for(variable: Any, y_slices: Mapping[Any, Any]) -> tuple[slice, ...]:
    try:
        raw_slices = y_slices.get(variable)
    except TypeError:
        raw_slices = None
    if raw_slices is None:
        name = _variable_name(variable)
        matches = [
            slices for key, slices in y_slices.items()
            if getattr(key, "name", None) == name
        ]
        if len(matches) != 1:
            raise EndpointConditionUnsupported(
                f"native y_slices do not uniquely identify {name!r}"
            )
        raw_slices = matches[0]
    if isinstance(raw_slices, slice):
        raw_slices = (raw_slices,)
    if not isinstance(raw_slices, (tuple, list)) or not raw_slices:
        raise EndpointConditionUnsupported(
            f"native y_slices for {_variable_name(variable)!r} are empty"
        )
    slices = []
    for item in raw_slices:
        if not isinstance(item, slice):
            raise EndpointConditionUnsupported("native y_slices contain a non-slice entry")
        start = 0 if item.start is None else item.start
        stop = item.stop
        step = 1 if item.step is None else item.step
        if (
            isinstance(start, bool)
            or not isinstance(start, (int, np.integer))
            or isinstance(stop, bool)
            or not isinstance(stop, (int, np.integer))
            or isinstance(step, bool)
            or not isinstance(step, (int, np.integer))
            or int(step) != 1
            or int(start) < 0
            or int(stop) <= int(start)
        ):
            raise EndpointConditionUnsupported("native y_slices contain an invalid state range")
        slices.append(slice(int(start), int(stop)))
    return tuple(sorted(slices, key=lambda item: item.start))


def _equation_blocks(
    equation_map: Any,
    y_slices: Mapping[Any, Any],
    mesh: Any,
    *,
    start: int,
    stop: int,
    kind: str,
) -> list[dict[str, Any]]:
    if not isinstance(equation_map, Mapping) or not equation_map:
        raise EndpointConditionUnsupported(f"native model {kind} equation map is unavailable")
    coverage = np.zeros(stop - start, dtype=np.int16)
    blocks = []
    names = set()
    for variable in equation_map:
        name = _variable_name(variable)
        if name in names:
            raise EndpointConditionUnsupported(f"native {kind} variable {name!r} is duplicated")
        names.add(name)
        slices = _slices_for(variable, y_slices)
        indices = []
        for state_slice in slices:
            if state_slice.start < start or state_slice.stop > stop:
                raise EndpointConditionUnsupported(
                    f"native {kind} field {name!r} crosses its state range"
                )
            indices.extend(range(state_slice.start, state_slice.stop))
        if len(indices) != len(set(indices)):
            raise EndpointConditionUnsupported(f"native {kind} field {name!r} overlaps itself")
        coverage[np.asarray(indices, dtype=np.int64) - start] += 1
        blocks.append(
            {
                "variable": variable,
                "name": name,
                "unit": _unit_from_name(name),
                "shape": _field_shape(variable, mesh, len(indices)),
                "domains": _domain_axes(variable),
                "slices": slices,
                "state_indices": tuple(indices),
            }
        )
    missing = int(np.count_nonzero(coverage == 0))
    overlapping = int(np.count_nonzero(coverage > 1))
    if missing or overlapping:
        raise EndpointConditionUnsupported(
            f"native {kind} y_slices do not uniquely cover their axis "
            f"(missing={missing}, overlap={overlapping})"
        )
    return blocks


def _evaluate_scale_reference(
    variable: Any,
    raw: np.ndarray,
    inputs: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    try:
        scale_expr = variable.scale
        reference_expr = variable.reference
        scale_value = (
            scale_expr.evaluate(inputs=inputs)
            if callable(getattr(scale_expr, "evaluate", None))
            else scale_expr
        )
        reference_value = (
            reference_expr.evaluate(inputs=inputs)
            if callable(getattr(reference_expr, "evaluate", None))
            else reference_expr
        )
        scale = np.asarray(scale_value, dtype=np.float64).reshape(-1)
        reference = np.asarray(reference_value, dtype=np.float64).reshape(-1)
    except Exception as exc:
        raise EndpointConditionUnsupported(
            f"native {variable.name!r} scale/reference cannot be evaluated from source inputs: {exc}"
        ) from exc
    if scale.size == 1:
        scale = np.full(raw.shape, float(scale[0]), dtype=np.float64)
    if reference.size == 1:
        reference = np.full(raw.shape, float(reference[0]), dtype=np.float64)
    if scale.shape != raw.shape or reference.shape != raw.shape:
        raise EndpointConditionUnsupported(
            f"native {variable.name!r} scale/reference do not match its differential slice"
        )
    if not np.isfinite(scale).all() or not np.isfinite(reference).all():
        raise EndpointConditionUnsupported(
            f"native {variable.name!r} scale/reference are nonfinite"
        )
    return scale, reference


def _boundary_features(boundary: AccessibleDomainBoundary) -> tuple[tuple[str, float, str], ...]:
    if not isinstance(boundary.local, DryoutBoundary) or not isinstance(
        boundary.dry_solid_increment, SolidLithiumInventory
    ):
        raise EndpointConditionUnsupported("native accessible boundary is incomplete")
    values = [
        ("boundary.accessible_fraction", boundary.accessible_fraction, "1"),
        ("boundary.dry_pore_volume_m3", boundary.dry_pore_volume_m3, "m^3"),
    ]
    values.extend(
        (f"boundary.local.{name}", getattr(boundary.local, name), unit)
        for name, unit in _DRYOUT_LOCAL_FIELDS
    )
    values.extend(
        (
            f"boundary.dry_solid_increment.{name}",
            getattr(boundary.dry_solid_increment, name),
            "mol",
        )
        for name in _SOLID_LITHIUM_FIELDS
    )
    return tuple((name, _finite_real(value, name), unit) for name, value, unit in values)


def _handoff_features(handoff: WettedDomainHandoff) -> tuple[tuple[str, float, str], ...]:
    if not isinstance(handoff.target_solid_lithium, SolidLithiumInventory):
        raise EndpointConditionUnsupported("native pending handoff lacks target solid-Li ledger")
    values = [
        ("handoff.source_fraction", handoff.source_fraction, "1"),
        ("handoff.target_fraction", handoff.target_fraction, "1"),
        ("handoff.source_liquid_lithium_mol", handoff.source_liquid_lithium_mol, "mol"),
        ("handoff.target_liquid_lithium_mol", handoff.target_liquid_lithium_mol, "mol"),
        ("handoff.target_pore_volume_m3", handoff.target_pore_volume_m3, "m^3"),
    ]
    values.extend(
        (
            f"handoff.target_solid_lithium.{name}",
            getattr(handoff.target_solid_lithium, name),
            "mol",
        )
        for name in _SOLID_LITHIUM_FIELDS
    )
    return tuple((name, _finite_real(value, name), unit) for name, value, unit in values)


def _append_scalar_features(
    values: list[float],
    names: list[str],
    units: list[str],
    blocks: list[EndpointConditionBlock],
    *,
    block_name: str,
    items: Sequence[tuple[str, float, str]],
    source: str,
) -> None:
    start = len(values)
    for name, value, unit in items:
        values.append(_finite_real(value, name))
        names.append(name)
        units.append(unit)
    distinct_units = {item[2] for item in items}
    blocks.append(
        EndpointConditionBlock(
            name=block_name,
            start=start,
            stop=len(values),
            shape=(len(items),) if len(items) > 1 else (),
            unit=next(iter(distinct_units)) if len(distinct_units) == 1 else "mixed",
            source=source,
        )
    )


@dataclass(frozen=True)
class EndpointConditionBlock:
    """Named slice of the 188D condition and its physical source metadata."""

    name: str
    start: int
    stop: int
    shape: tuple[int, ...]
    unit: str
    source: str
    state_indices: tuple[int, ...] = ()
    scale_values: tuple[float, ...] = ()
    reference_values: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "start": self.start,
            "stop": self.stop,
            "shape": list(self.shape),
            "unit": self.unit,
            "source": self.source,
            "state_indices": list(self.state_indices),
            "scale_values": list(self.scale_values),
            "reference_values": list(self.reference_values),
        }


@dataclass(frozen=True)
class EndpointNativeCondition:
    """Raw physical 188D condition plus nonnumeric provenance/layout metadata."""

    values: np.ndarray = field(repr=False)
    field_names: tuple[str, ...]
    field_units: tuple[str, ...]
    blocks: tuple[EndpointConditionBlock, ...]
    context_metadata: Mapping[str, Any] = field(repr=False)
    layout_signature: Mapping[str, Any] = field(repr=False)

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.float64).copy()
        names = tuple(self.field_names)
        units = tuple(self.field_units)
        blocks = tuple(self.blocks)
        if values.shape != (EXPECTED_CONDITION_DIMENSION,) or not np.isfinite(values).all():
            raise EndpointConditionUnsupported("native physical condition must be finite 188D")
        if len(names) != EXPECTED_CONDITION_DIMENSION or len(set(names)) != len(names):
            raise EndpointConditionUnsupported("native condition needs 188 unique field names")
        if len(units) != EXPECTED_CONDITION_DIMENSION or any(not unit for unit in units):
            raise EndpointConditionUnsupported("native condition units must match all fields")
        for block in blocks:
            if block.start < 0 or block.stop > EXPECTED_CONDITION_DIMENSION or block.stop <= block.start:
                raise EndpointConditionUnsupported("condition block is outside the 188D vector")
            if block.state_indices and len(block.state_indices) != len(block.scale_values):
                raise EndpointConditionUnsupported("state block scale values do not match state indices")
            if block.state_indices and len(block.state_indices) != len(block.reference_values):
                raise EndpointConditionUnsupported("state block references do not match state indices")
        if not isinstance(self.context_metadata, Mapping) or not isinstance(
            self.layout_signature, Mapping
        ):
            raise TypeError("context metadata and layout signature must be mappings")
        values.setflags(write=False)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "field_names", names)
        object.__setattr__(self, "field_units", units)
        object.__setattr__(self, "blocks", blocks)
        object.__setattr__(self, "context_metadata", MappingProxyType(dict(self.context_metadata)))
        object.__setattr__(self, "layout_signature", MappingProxyType(dict(self.layout_signature)))

    @property
    def dimension(self) -> int:
        return int(self.values.size)

    @property
    def cell_id(self) -> int:
        return int(self.context_metadata["cell_id"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": CONDITION_SCHEMA_VERSION,
            "values_raw_physical": self.values.tolist(),
            "field_names": list(self.field_names),
            "field_units": list(self.field_units),
            "blocks": [block.to_dict() for block in self.blocks],
            "context_metadata": _jsonable(self.context_metadata, name="context_metadata"),
            "layout_signature": _jsonable(self.layout_signature, name="layout_signature"),
        }


def extract_endpoint_native_condition(
    context: NativeEndpointContext,
    *,
    allowed_source_phases: Sequence[str] | None = None,
    allow_any_full_charge_cycle: bool = False,
) -> EndpointNativeCondition:
    """Extract one same-phase physical 188D condition from native context."""
    if not isinstance(context, NativeEndpointContext):
        raise TypeError("context must be a NativeEndpointContext")
    allowed_phases = (
        tuple(str(phase) for phase in allowed_source_phases)
        if allowed_source_phases is not None
        else (EXPECTED_SOURCE_PHASE,)
    )
    phase_ok = bool(allowed_phases and context.source_phase in allowed_phases)
    if (
        not phase_ok
        and allow_any_full_charge_cycle
        and isinstance(context.source_phase, str)
        and context.source_phase.endswith("_full_charge_after_soc_pulses")
    ):
        phase_ok = True
    if not phase_ok:
        if len(allowed_phases) == 1:
            raise EndpointConditionUnsupported(
                f"v1 requires fixed source phase {allowed_phases[0]!r}"
            )
        raise EndpointConditionUnsupported(
            f"unsupported source phase {context.source_phase!r}; allowed {allowed_phases!r}"
        )
    if context.source_status != "pybamm_solution":
        raise EndpointConditionUnsupported("v1 requires a native PyBaMM Solution")
    if not isinstance(context.boundary, AccessibleDomainBoundary):
        raise EndpointConditionUnsupported("explicit accessible boundary is required; no default is created")
    if not isinstance(context.pending_handoff, WettedDomainHandoff):
        raise EndpointConditionUnsupported(
            "explicit pending handoff is required; no identity handoff is created"
        )
    if len(context.seven_d_log10_values) != 7:
        raise EndpointConditionUnsupported("native context must include all seven log10 7D values")

    candidate_settings = {}
    for name in _CANDIDATE_SETTING_NAMES:
        value = context.source_state_provenance.get(name)
        if type(value) is not bool:
            raise EndpointConditionUnsupported(
                f"source provenance must declare candidate settings bool {name!r}"
            )
        candidate_settings[name] = value

    solution = context.native_solution
    if not getattr(solution, "all_models", None) or not getattr(solution, "all_ys", None):
        raise EndpointConditionUnsupported("native context lacks a solved Solution model/state")
    if not getattr(solution, "all_inputs", None):
        raise EndpointConditionUnsupported("native Solution has no input mapping")
    model = solution.all_models[-1]
    y_slices = getattr(model, "y_slices", None)
    rhs = getattr(model, "rhs", None)
    algebraic = getattr(model, "algebraic", None)
    if not isinstance(y_slices, Mapping):
        raise EndpointConditionUnsupported("native model has no y_slices")
    try:
        differential_dimension = int(model.len_rhs)
        algebraic_dimension = int(model.len_alg)
        total_dimension = int(model.len_rhs_and_alg)
    except (AttributeError, TypeError, ValueError) as exc:
        raise EndpointConditionUnsupported("native model has no discretised DAE dimensions") from exc
    if (
        differential_dimension != EXPECTED_DIFFERENTIAL_STATE_DIMENSION
        or algebraic_dimension != EXPECTED_ALGEBRAIC_STATE_DIMENSION
        or total_dimension != differential_dimension + algebraic_dimension
    ):
        raise EndpointConditionUnsupported(
            "native model differs from fixed v1 layout: 152 differential + 29 algebraic"
        )

    y_history = np.asarray(solution.all_ys[-1], dtype=np.float64)
    if y_history.ndim == 2:
        raw_state = y_history[:, -1]
    elif y_history.ndim == 1:
        raw_state = y_history
    else:
        raise EndpointConditionUnsupported("native last y must be a vector or state-by-time matrix")
    if raw_state.size != total_dimension or not np.isfinite(raw_state).all():
        raise EndpointConditionUnsupported("native last y is nonfinite or has mismatched state size")
    source_inputs = solution.all_inputs[-1]
    if not isinstance(source_inputs, Mapping):
        raise EndpointConditionUnsupported("native Solution source inputs are unavailable")

    mesh = _model_mesh(model)
    mesh_signature = _mesh_signature(model)
    differential_blocks = _equation_blocks(
        rhs,
        y_slices,
        mesh,
        start=0,
        stop=differential_dimension,
        kind="differential",
    )
    algebraic_blocks = _equation_blocks(
        algebraic,
        y_slices,
        mesh,
        start=differential_dimension,
        stop=total_dimension,
        kind="algebraic",
    )

    physical_diff = np.empty(differential_dimension, dtype=np.float64)
    state_names: list[str | None] = [None] * differential_dimension
    state_units: list[str | None] = [None] * differential_dimension
    state_scales = np.empty(differential_dimension, dtype=np.float64)
    state_references = np.empty(differential_dimension, dtype=np.float64)
    state_coverage = np.zeros(differential_dimension, dtype=np.int16)
    for block in differential_blocks:
        variable = block["variable"]
        indices = block["state_indices"]
        raw = raw_state[np.asarray(indices, dtype=np.int64)]
        scale, reference = _evaluate_scale_reference(variable, raw, source_inputs)
        physical = reference + scale * raw
        if not np.isfinite(physical).all():
            raise EndpointConditionUnsupported(
                f"native differential field {block['name']!r} has nonfinite physical values"
            )
        for local_index, state_index in enumerate(indices):
            physical_diff[state_index] = physical[local_index]
            state_names[state_index] = (
                f"native_differential_state.{block['name']}[{local_index}]"
            )
            state_units[state_index] = block["unit"]
            state_scales[state_index] = scale[local_index]
            state_references[state_index] = reference[local_index]
            state_coverage[state_index] += 1
    if np.any(state_coverage != 1) or any(name is None for name in state_names):
        raise EndpointConditionUnsupported(
            "native differential y_slices must uniquely cover every state coordinate"
        )

    values = [float(value) for value in physical_diff]
    field_names = [str(name) for name in state_names]
    field_units = [str(unit) for unit in state_units]
    blocks: list[EndpointConditionBlock] = []
    for block in sorted(differential_blocks, key=lambda item: min(item["state_indices"])):
        indices = block["state_indices"]
        blocks.append(
            EndpointConditionBlock(
                name=f"native_differential_state.{block['name']}",
                start=min(indices),
                stop=max(indices) + 1,
                shape=tuple(block["shape"]),
                unit=block["unit"],
                source="native Solution y_slices; physical=reference+scale*raw",
                state_indices=tuple(indices),
                scale_values=tuple(float(state_scales[index]) for index in indices),
                reference_values=tuple(float(state_references[index]) for index in indices),
            )
        )

    seven_d_items = tuple(
        (name, _finite_real(value, name), "log10-coordinate")
        for name, value in zip(_SEVEN_D_NAMES, context.seven_d_log10_values, strict=True)
    )
    _append_scalar_features(
        values, field_names, field_units, blocks,
        block_name="seven_d_log10_values", items=seven_d_items,
        source="NativeEndpointContext.seven_d_log10_values",
    )
    _append_scalar_features(
        values, field_names, field_units, blocks,
        block_name="sei_reference_thickness_m",
        items=(("sei_reference_thickness_m", context.sei_reference_thickness_m, "m"),),
        source="NativeEndpointContext.sei_reference_thickness_m",
    )
    _append_scalar_features(
        values, field_names, field_units, blocks,
        block_name="mechanical_lam_increment_mol",
        items=(("mechanical_lam_increment_mol", context.mechanical_lam_increment_mol, "mol"),),
        source="NativeEndpointContext.mechanical_lam_increment_mol",
    )
    _append_scalar_features(
        values, field_names, field_units, blocks,
        block_name="boundary",
        items=_boundary_features(context.boundary),
        source="NativeEndpointContext.boundary",
    )
    _append_scalar_features(
        values, field_names, field_units, blocks,
        block_name="pending_handoff",
        items=_handoff_features(context.pending_handoff),
        source="NativeEndpointContext.pending_handoff",
    )
    if len(values) != EXPECTED_CONDITION_DIMENSION:
        raise EndpointConditionUnsupported(
            f"assembled native condition has {len(values)} coordinates; expected 188"
        )

    model_options = getattr(model, "options", None)
    if not isinstance(model_options, Mapping):
        try:
            model_options = dict(model_options)
        except (TypeError, ValueError) as exc:
            raise EndpointConditionUnsupported("native model options are unavailable") from exc
    layout_signature = {
        "schema_version": CONDITION_SCHEMA_VERSION,
        "source_phase": context.source_phase,
        "source_status": context.source_status,
        "model_type": f"{type(model).__module__}.{type(model).__qualname__}",
        "model_options": _jsonable(model_options, name="model_options"),
        "candidate_settings": dict(sorted(candidate_settings.items())),
        "mesh_signature": _jsonable(mesh_signature, name="mesh_signature"),
        "differential_dimension": differential_dimension,
        "algebraic_dimension": algebraic_dimension,
        "differential_fields": [
            {
                "name": block["name"],
                "unit": block["unit"],
                "shape": list(block["shape"]),
                "state_indices": list(block["state_indices"]),
                "domains": _jsonable(block["domains"], name="differential domains"),
            }
            for block in sorted(differential_blocks, key=lambda item: min(item["state_indices"]))
        ],
        "algebraic_fields": [
            {
                "name": block["name"],
                "unit": block["unit"],
                "shape": list(block["shape"]),
                "state_indices": list(block["state_indices"]),
                "domains": _jsonable(block["domains"], name="algebraic domains"),
            }
            for block in sorted(algebraic_blocks, key=lambda item: min(item["state_indices"]))
        ],
    }
    metadata = {
        "cell_id": int(context.cell_id),
        "rpt_cycle": int(context.rpt_cycle),
        "source_phase": context.source_phase,
        "source_status": context.source_status,
        "source_member": context.source_member,
        "source_protocol_history": context.source_state_provenance.get("protocol_code"),
        "full_rpt_protocol_complete": context.source_state_provenance.get(
            "full_rpt_protocol_complete"
        ),
        "model_time_s": float(context.model_time_s),
        "soc_zero_anchor_discharge_capacity_ah": context.soc_zero_anchor_discharge_capacity_ah,
        "source_identity_verified": bool(context.source_identity_verified),
        "measured_q0_event_verified": bool(context.measured_q0_event_verified),
        "candidate_settings": dict(candidate_settings),
    }
    return EndpointNativeCondition(
        values=np.asarray(values, dtype=np.float64),
        field_names=tuple(field_names),
        field_units=tuple(field_units),
        blocks=tuple(blocks),
        context_metadata=metadata,
        layout_signature=layout_signature,
    )


@dataclass(frozen=True)
class EndpointConditionScaler:
    """Frozen train-cell-equal mean/std transform for the native block only."""

    field_names: tuple[str, ...]
    field_units: tuple[str, ...]
    blocks: tuple[EndpointConditionBlock, ...]
    training_cell_ids: tuple[int, ...]
    mean: np.ndarray = field(repr=False)
    std: np.ndarray = field(repr=False)
    scale: np.ndarray = field(repr=False)
    constant_mask: np.ndarray = field(repr=False)
    layout_signature: Mapping[str, Any] = field(repr=False)
    near_constant_mask: np.ndarray | None = field(default=None, repr=False)
    near_constant_std_threshold: float = field(
        default=DEFAULT_NEAR_CONSTANT_STD_THRESHOLD, repr=False
    )
    allowed_source_phases: tuple[str, ...] | None = field(default=None, repr=False)
    excluded_field_names: tuple[str, ...] = field(default=(), repr=False)
    excluded_mask: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        names = tuple(self.field_names)
        units = tuple(self.field_units)
        ids = tuple(int(value) for value in self.training_cell_ids)
        allowed_phases: tuple[str, ...] | None = None
        if self.allowed_source_phases is not None:
            allowed_phases = tuple(str(phase) for phase in self.allowed_source_phases)
            if not allowed_phases or any(not phase for phase in allowed_phases) or len(set(allowed_phases)) != len(allowed_phases):
                raise EndpointConditionUnsupported("allowed_source_phases must contain unique non-empty phase strings")
        excluded = tuple(str(name) for name in self.excluded_field_names)
        if len(set(excluded)) != len(excluded):
            raise EndpointConditionUnsupported("excluded_field_names must not contain duplicates")
        unknown_excluded = [name for name in excluded if name not in set(names)]
        if unknown_excluded:
            raise EndpointConditionUnsupported(
                "excluded_field_names are outside the feature schema: " + ", ".join(unknown_excluded)
            )
        excluded_set = set(excluded)
        excluded_mask = np.asarray([name in excluded_set for name in names], dtype=bool)
        if excluded_mask.shape != (len(names),):
            raise EndpointConditionUnsupported("excluded_mask shape mismatch")
        excluded_mask.setflags(write=False)
        arrays = {}
        for name in ("mean", "std", "scale"):
            values = np.asarray(getattr(self, name), dtype=np.float64).copy()
            if values.shape != (EXPECTED_CONDITION_DIMENSION,) or not np.isfinite(values).all():
                raise EndpointConditionUnsupported(f"scaler {name} must be finite 188D")
            values.setflags(write=False)
            arrays[name] = values
        constant = np.asarray(self.constant_mask, dtype=bool).copy()
        if constant.shape != (EXPECTED_CONDITION_DIMENSION,):
            raise EndpointConditionUnsupported("scaler constant mask must be 188D")
        if self.near_constant_mask is None:
            near_constant = np.zeros(EXPECTED_CONDITION_DIMENSION, dtype=bool)
        else:
            near_constant = np.asarray(self.near_constant_mask, dtype=bool).copy()
        if near_constant.shape != (EXPECTED_CONDITION_DIMENSION,):
            raise EndpointConditionUnsupported("scaler near_constant mask must be 188D")
        if np.any(constant & near_constant):
            raise EndpointConditionUnsupported("features cannot be both exact constant and near-constant")
        if isinstance(self.near_constant_std_threshold, (bool, np.bool_)):
            raise EndpointConditionUnsupported("near_constant_std_threshold must be non-negative float")
        threshold = float(self.near_constant_std_threshold)
        if not math.isfinite(threshold) or threshold < 0.0:
            raise EndpointConditionUnsupported("near_constant_std_threshold must be finite and non-negative")
        if not np.all(arrays["scale"] > 0):
            raise EndpointConditionUnsupported("effective scaler divisor must be positive")
        if len(names) != EXPECTED_CONDITION_DIMENSION or len(units) != EXPECTED_CONDITION_DIMENSION:
            raise EndpointConditionUnsupported("scaler feature schema must be 188D")
        if len(ids) < 2 or len(set(ids)) != len(ids):
            raise EndpointConditionUnsupported("scaler requires at least two unique training cells")
        if not isinstance(self.layout_signature, Mapping):
            raise TypeError("scaler layout_signature must be a mapping")
        constant.setflags(write=False)
        near_constant.setflags(write=False)
        object.__setattr__(self, "field_names", names)
        object.__setattr__(self, "field_units", units)
        object.__setattr__(self, "blocks", tuple(self.blocks))
        object.__setattr__(self, "training_cell_ids", ids)
        object.__setattr__(self, "constant_mask", constant)
        object.__setattr__(self, "near_constant_mask", near_constant)
        object.__setattr__(self, "near_constant_std_threshold", threshold)
        object.__setattr__(self, "allowed_source_phases", allowed_phases)
        object.__setattr__(self, "excluded_field_names", excluded)
        object.__setattr__(self, "excluded_mask", excluded_mask)
        object.__setattr__(self, "layout_signature", MappingProxyType(dict(self.layout_signature)))
        for name, values in arrays.items():
            object.__setattr__(self, name, values)

    @property
    def constant_columns(self) -> tuple[str, ...]:
        return tuple(
            name for name, constant in zip(self.field_names, self.constant_mask, strict=True)
            if bool(constant)
        )

    @property
    def near_constant_columns(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, near_constant in zip(
                self.field_names, self.near_constant_mask, strict=True
            )
            if bool(near_constant)
        )

    @property
    def transformed_dtype(self) -> str:
        return "float32"

    def transform(self, condition: EndpointNativeCondition) -> np.ndarray:
        if not isinstance(condition, EndpointNativeCondition):
            raise TypeError("condition must be an EndpointNativeCondition")
        if (
            condition.field_names != self.field_names
            or condition.field_units != self.field_units
            or not _layout_signatures_compatible(
                condition.layout_signature,
                self.layout_signature,
                allowed_source_phases=self.allowed_source_phases,
            )
        ):
            raise EndpointConditionUnsupported(
                "query field layout, phase, grid or candidate settings differ from training"
            )
        raw = np.asarray(condition.values, dtype=np.float64).copy()
        if np.any(self.excluded_mask):
            raw[self.excluded_mask] = 0.0
        changed_constant = self.constant_mask & (~self.excluded_mask) & (raw != self.mean)
        if np.any(changed_constant):
            columns = [self.field_names[index] for index in np.flatnonzero(changed_constant)]
            raise EndpointConditionUnsupported(
                "query differs from an exactly constant training feature: " + ", ".join(columns)
            )
        transformed = (raw - self.mean) / self.scale
        if not np.isfinite(transformed).all():
            raise EndpointConditionUnsupported("transformed native condition is nonfinite")
        return np.asarray(transformed, dtype=np.float32)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": CONDITION_SCHEMA_VERSION,
            "method": "training-cell-equal population mean/std, native block only",
            "condition_dimension": EXPECTED_CONDITION_DIMENSION,
            "training_cell_ids": list(self.training_cell_ids),
            "field_names": list(self.field_names),
            "field_units": list(self.field_units),
            "blocks": [block.to_dict() for block in self.blocks],
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "scale": self.scale.tolist(),
            "constant_columns": list(self.constant_columns),
            "near_constant_columns": list(self.near_constant_columns),
            "near_constant_std_threshold": float(self.near_constant_std_threshold),
            "layout_signature": _jsonable(self.layout_signature, name="layout_signature"),
            "query_policy": (
                "apply frozen training-cell transform; do not refit, clip, or drop columns; "
                "an exactly constant training feature only accepts its fitted value; "
                "solver-noise near-constant columns use unit scale without rejecting small perturbations"
            ),
        }
        if self.allowed_source_phases is not None:
            payload["allowed_source_phases"] = list(self.allowed_source_phases)
        if self.excluded_field_names:
            payload["excluded_field_names"] = list(self.excluded_field_names)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EndpointConditionScaler":
        if not isinstance(payload, Mapping):
            raise TypeError("scaler payload must be a mapping")
        if payload.get("schema_version") != CONDITION_SCHEMA_VERSION:
            raise EndpointConditionUnsupported("unsupported condition scaler schema version")
        names = tuple(payload.get("field_names", ()))
        constant_names = set(payload.get("constant_columns", ()))
        if not constant_names.issubset(set(names)):
            raise EndpointConditionUnsupported("constant scaler fields are outside the feature schema")
        near_constant_names = set(payload.get("near_constant_columns", ()))
        if not near_constant_names.issubset(set(names)):
            raise EndpointConditionUnsupported("near-constant scaler fields are outside the feature schema")
        default_threshold = (
            DEFAULT_NEAR_CONSTANT_STD_THRESHOLD
            if "near_constant_columns" in payload or "near_constant_std_threshold" in payload
            else 0.0
        )
        raw_threshold = payload.get("near_constant_std_threshold", default_threshold)
        if isinstance(raw_threshold, (bool, np.bool_)):
            raise EndpointConditionUnsupported("near_constant_std_threshold must be numeric")
        raw_phases = payload.get("allowed_source_phases")
        raw_excluded = payload.get("excluded_field_names", ())
        return cls(
            field_names=names,
            field_units=tuple(payload.get("field_units", ())),
            blocks=tuple(_block_from_dict(item) for item in payload.get("blocks", ())),
            training_cell_ids=tuple(payload.get("training_cell_ids", ())),
            mean=np.asarray(payload.get("mean"), dtype=np.float64),
            std=np.asarray(payload.get("std"), dtype=np.float64),
            scale=np.asarray(payload.get("scale"), dtype=np.float64),
            constant_mask=np.asarray([name in constant_names for name in names], dtype=bool),
            near_constant_mask=np.asarray([name in near_constant_names for name in names], dtype=bool),
            near_constant_std_threshold=float(raw_threshold),
            layout_signature=payload.get("layout_signature", {}),
            allowed_source_phases=None if raw_phases is None else tuple(str(p) for p in raw_phases),
            excluded_field_names=tuple(str(name) for name in raw_excluded),
        )


def _block_from_dict(payload: Mapping[str, Any]) -> EndpointConditionBlock:
    if not isinstance(payload, Mapping):
        raise EndpointConditionUnsupported("scaler blocks must be mappings")
    return EndpointConditionBlock(
        name=str(payload["name"]),
        start=int(payload["start"]),
        stop=int(payload["stop"]),
        shape=tuple(int(value) for value in payload["shape"]),
        unit=str(payload["unit"]),
        source=str(payload["source"]),
        state_indices=tuple(int(value) for value in payload.get("state_indices", ())),
        scale_values=tuple(float(value) for value in payload.get("scale_values", ())),
        reference_values=tuple(float(value) for value in payload.get("reference_values", ())),
    )


def _layout_json(value: Mapping[str, Any]) -> str:
    return json.dumps(_jsonable(value, name="layout_signature"), sort_keys=True, separators=(",", ":"))


def _layout_signatures_compatible(
    first: Mapping[str, Any],
    second: Mapping[str, Any],
    *,
    allowed_source_phases: Sequence[str] | None = None,
) -> bool:
    if allowed_source_phases is None:
        return _layout_json(first) == _layout_json(second)
    allowed = tuple(str(phase) for phase in allowed_source_phases)
    first_phase = first.get("source_phase")
    second_phase = second.get("source_phase")
    if first_phase not in allowed or second_phase not in allowed:
        return False
    stripped_first = {k: v for k, v in first.items() if k != "source_phase"}
    stripped_second = {k: v for k, v in second.items() if k != "source_phase"}
    return _layout_json(stripped_first) == _layout_json(stripped_second)


def _condition_rpt_cycle(condition: EndpointNativeCondition) -> int:
    raw = condition.context_metadata.get("rpt_cycle")
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
        raise EndpointConditionUnsupported("native condition metadata must record integer rpt_cycle")
    return int(raw)


def _cell_equal_weights(
    ordered: Sequence[EndpointNativeCondition], cell_ids: tuple[int, ...]
) -> np.ndarray:
    counts: dict[int, int] = {cid: 0 for cid in cell_ids}
    for cond in ordered:
        counts[cond.cell_id] += 1
    n_cells = float(len(cell_ids))
    weights = np.array(
        [1.0 / (n_cells * float(counts[cond.cell_id])) for cond in ordered],
        dtype=np.float64,
    )
    weights /= float(np.sum(weights))
    return weights


def _ordered_training_conditions(
    training_conditions: Sequence[EndpointNativeCondition],
    *,
    training_cell_ids: Sequence[int],
    reference_condition: EndpointNativeCondition | EndpointConditionScaler | None = None,
    allowed_source_phases: Sequence[str] | None = None,
) -> tuple[tuple[int, ...], tuple[EndpointNativeCondition, ...]]:
    """Validate and sort training native contexts (single-phase 1/cell or multi-RPT)."""
    if isinstance(training_conditions, (str, bytes)):
        raise TypeError("training_conditions must contain native context records")
    conditions = tuple(training_conditions)
    raw_ids = tuple(training_cell_ids)
    if any(
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) < 1
        for value in raw_ids
    ):
        raise EndpointConditionUnsupported("training_cell_ids must be positive integer IDs")
    cell_ids = tuple(sorted(int(value) for value in raw_ids))
    if len(cell_ids) < 2 or len(set(cell_ids)) != len(cell_ids):
        raise EndpointConditionUnsupported("at least two unique training cell IDs are required")
    if any(not isinstance(condition, EndpointNativeCondition) for condition in conditions):
        raise EndpointConditionUnsupported("training conditions must be EndpointNativeCondition instances")
    if allowed_source_phases is None:
        if len(conditions) != len(cell_ids):
            raise EndpointConditionUnsupported(
                "v1 scaler requires exactly one native RPT200 context per training cell"
            )
        condition_ids = tuple(condition.cell_id for condition in conditions)
        if len(set(condition_ids)) != len(condition_ids):
            raise EndpointConditionUnsupported("duplicate cell condition supplied to train-cell scaler")
        if set(condition_ids) != set(cell_ids):
            raise EndpointConditionUnsupported(
                "training conditions must match exactly the declared training cell IDs"
            )
        ordered = tuple(sorted(conditions, key=lambda condition: condition.cell_id))
    else:
        allowed_tuple = tuple(str(phase) for phase in allowed_source_phases)
        if not allowed_tuple:
            raise EndpointConditionUnsupported("allowed_source_phases must not be empty")
        keys = tuple((condition.cell_id, _condition_rpt_cycle(condition)) for condition in conditions)
        if len(set(keys)) != len(keys):
            raise EndpointConditionUnsupported(
                "duplicate (cell_id, rpt_cycle) condition supplied to multi-RPT scaler"
            )
        if {cell for cell, _ in keys} != set(cell_ids):
            raise EndpointConditionUnsupported(
                "training conditions must cover exactly the declared training cell IDs"
            )
        ordered = tuple(
            sorted(
                conditions,
                key=lambda condition: (condition.cell_id, _condition_rpt_cycle(condition)),
            )
        )
    reference = ordered[0] if reference_condition is None else reference_condition
    for condition in ordered:
        if (
            condition.field_names != reference.field_names
            or condition.field_units != reference.field_units
            or not _layout_signatures_compatible(
                condition.layout_signature,
                reference.layout_signature,
                allowed_source_phases=allowed_source_phases,
            )
        ):
            raise EndpointConditionUnsupported(
                "training cells do not share the fixed phase/grid/candidate layout"
            )
    return cell_ids, ordered


def fit_endpoint_condition_scaler(
    training_conditions: Sequence[EndpointNativeCondition],
    *,
    training_cell_ids: Sequence[int],
    near_constant_std_threshold: float = DEFAULT_NEAR_CONSTANT_STD_THRESHOLD,
    allowed_source_phases: Sequence[str] | None = None,
    excluded_field_names: Sequence[str] | None = None,
) -> EndpointConditionScaler:
    """Fit mean/std from training cells with equal total weight per training cell."""
    if isinstance(near_constant_std_threshold, (bool, np.bool_)):
        raise EndpointConditionUnsupported("near_constant_std_threshold must be a non-negative float")
    threshold = float(near_constant_std_threshold)
    if not math.isfinite(threshold) or threshold < 0.0:
        raise EndpointConditionUnsupported("near_constant_std_threshold must be finite and non-negative")
    normalized_phases = (
        tuple(str(phase) for phase in allowed_source_phases)
        if allowed_source_phases is not None
        else None
    )
    cell_ids, ordered = _ordered_training_conditions(
        training_conditions,
        training_cell_ids=training_cell_ids,
        allowed_source_phases=normalized_phases,
    )
    reference = ordered[0]

    cell_values = np.stack([condition.values for condition in ordered], axis=0)
    if normalized_phases is None:
        mean = np.mean(cell_values, axis=0, dtype=np.float64)
        std = np.std(cell_values, axis=0, ddof=0, dtype=np.float64)
    else:
        weights = _cell_equal_weights(ordered, cell_ids)
        mean = np.sum(weights[:, None] * cell_values, axis=0, dtype=np.float64)
        std = np.sqrt(
            np.sum(weights[:, None] * (cell_values - mean) ** 2, axis=0, dtype=np.float64)
        )
    constant = np.all(cell_values == cell_values[0], axis=0)
    near_constant = (~constant) & (std <= threshold)
    mean[constant] = cell_values[0, constant]
    scale = np.where(constant | near_constant, 1.0, std)
    excluded = () if excluded_field_names is None else tuple(str(name) for name in excluded_field_names)
    if len(set(excluded)) != len(excluded):
        raise EndpointConditionUnsupported("excluded_field_names must not contain duplicates")
    if excluded:
        schema_names = set(reference.field_names)
        unknown = [name for name in excluded if name not in schema_names]
        if unknown:
            raise EndpointConditionUnsupported(
                "excluded_field_names are outside the feature schema: " + ", ".join(unknown)
            )
        excluded_mask = np.asarray([name in set(excluded) for name in reference.field_names], dtype=bool)
        mean[excluded_mask] = 0.0
        std[excluded_mask] = 0.0
        scale[excluded_mask] = 1.0
        constant[excluded_mask] = False
        near_constant[excluded_mask] = False
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or not np.isfinite(scale).all():
        raise EndpointConditionUnsupported("train-cell scaler statistics are nonfinite")
    if np.any(scale <= 0):
        raise EndpointConditionUnsupported("nonconstant train-cell columns require positive std")
    schema_blocks = tuple(
        EndpointConditionBlock(
            name=block.name,
            start=block.start,
            stop=block.stop,
            shape=block.shape,
            unit=block.unit,
            source=block.source,
            state_indices=block.state_indices,
        )
        for block in reference.blocks
    )
    return EndpointConditionScaler(
        field_names=reference.field_names,
        field_units=reference.field_units,
        blocks=schema_blocks,
        training_cell_ids=cell_ids,
        mean=mean,
        std=std,
        scale=scale,
        constant_mask=constant,
        layout_signature=reference.layout_signature,
        near_constant_mask=near_constant,
        near_constant_std_threshold=threshold,
        allowed_source_phases=normalized_phases,
        excluded_field_names=excluded,
    )


@dataclass(frozen=True)
class EndpointConditionProjector:
    """Frozen train-cell-only linear projection built strictly on ``EndpointConditionScaler``."""

    mode: str
    rank: int | None
    scaler: EndpointConditionScaler
    field_names: tuple[str, ...]
    field_units: tuple[str, ...]
    blocks: tuple[EndpointConditionBlock, ...]
    projection_matrix: np.ndarray = field(repr=False)
    singular_values: tuple[float, ...] = ()
    whiten: bool = False
    component_scales: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.mode not in SUPPORTED_PROJECTION_MODES:
            raise EndpointConditionUnsupported(f"unsupported condition projection mode: {self.mode!r}")
        if not isinstance(self.scaler, EndpointConditionScaler):
            raise TypeError("scaler must be an EndpointConditionScaler")
        if not isinstance(self.whiten, (bool, np.bool_)):
            raise TypeError("whiten must be a boolean")
        whiten = bool(self.whiten)
        matrix = np.asarray(self.projection_matrix, dtype=np.float64).copy()
        if (
            matrix.ndim != 2
            or matrix.shape[1] != EXPECTED_CONDITION_DIMENSION
            or matrix.shape[0] < 1
            or matrix.shape[0] > EXPECTED_CONDITION_DIMENSION
            or not np.isfinite(matrix).all()
        ):
            raise EndpointConditionUnsupported("projection_matrix must have finite (k, 188) shape")
        names = tuple(self.field_names)
        units = tuple(self.field_units)
        if len(names) != matrix.shape[0] or len(units) != matrix.shape[0] or len(set(names)) != len(names):
            raise EndpointConditionUnsupported("projected condition feature names/units must match output_dim")
        scales: tuple[float, ...] | None = None
        if self.component_scales is not None:
            raw_scales = np.asarray(self.component_scales, dtype=np.float64).reshape(-1)
            if raw_scales.shape != (matrix.shape[0],) or not np.isfinite(raw_scales).all() or np.any(raw_scales <= 0.0):
                raise EndpointConditionUnsupported("component_scales must be finite positive floats matching output_dim")
            scales = tuple(float(v) for v in raw_scales)
        if whiten and self.mode != "svd":
            raise EndpointConditionUnsupported("whitening is only supported for SVD condition projections")
        if whiten and scales is None:
            raise EndpointConditionUnsupported("whitened condition projector requires positive component_scales")
        matrix.setflags(write=False)
        object.__setattr__(self, "field_names", names)
        object.__setattr__(self, "field_units", units)
        object.__setattr__(self, "blocks", tuple(self.blocks))
        object.__setattr__(self, "projection_matrix", matrix)
        object.__setattr__(self, "singular_values", tuple(float(v) for v in self.singular_values))
        object.__setattr__(self, "whiten", whiten)
        object.__setattr__(self, "component_scales", scales)

    @property
    def output_dim(self) -> int:
        return int(self.projection_matrix.shape[0])

    @property
    def training_cell_ids(self) -> tuple[int, ...]:
        return self.scaler.training_cell_ids

    @property
    def layout_signature(self) -> Mapping[str, Any]:
        return self.scaler.layout_signature

    @property
    def allowed_source_phases(self) -> tuple[str, ...] | None:
        return self.scaler.allowed_source_phases

    def transform(self, condition: EndpointNativeCondition) -> np.ndarray:
        z = np.asarray(self.scaler.transform(condition), dtype=np.float64)
        if self.mode == "identity":
            return np.asarray(z, dtype=np.float32)
        projected = z @ self.projection_matrix.T
        if self.component_scales is not None:
            projected = projected / np.asarray(self.component_scales, dtype=np.float64)
        if not np.isfinite(projected).all():
            raise EndpointConditionUnsupported("projected native condition is nonfinite")
        return np.asarray(projected, dtype=np.float32)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": CONDITION_SCHEMA_VERSION,
            "mode": self.mode,
            "rank": self.rank,
            "output_dim": self.output_dim,
            "training_cell_ids": list(self.training_cell_ids),
            "field_names": list(self.field_names),
            "field_units": list(self.field_units),
            "blocks": [block.to_dict() for block in self.blocks],
            "projection_matrix": self.projection_matrix.tolist(),
            "singular_values": list(self.singular_values),
            "scaler": self.scaler.to_dict(),
        }
        if self.whiten:
            payload["whiten"] = True
        if self.component_scales is not None:
            payload["component_scales"] = list(self.component_scales)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EndpointConditionProjector":
        if not isinstance(payload, Mapping):
            raise TypeError("projector payload must be a mapping")
        if payload.get("schema_version") != CONDITION_SCHEMA_VERSION:
            raise EndpointConditionUnsupported("unsupported condition projector schema version")
        raw_scales = payload.get("component_scales")
        return cls(
            mode=str(payload["mode"]),
            rank=None if payload.get("rank") is None else int(payload["rank"]),
            scaler=EndpointConditionScaler.from_dict(payload["scaler"]),
            field_names=tuple(payload["field_names"]),
            field_units=tuple(payload["field_units"]),
            blocks=tuple(_block_from_dict(item) for item in payload["blocks"]),
            projection_matrix=np.asarray(payload["projection_matrix"], dtype=np.float64),
            singular_values=tuple(float(v) for v in payload.get("singular_values", ())),
            whiten=bool(payload.get("whiten", False)),
            component_scales=None if raw_scales is None else tuple(float(v) for v in raw_scales),
        )


def fit_endpoint_condition_projector(
    scaler: EndpointConditionScaler,
    training_conditions: Sequence[EndpointNativeCondition],
    *,
    mode: str = "svd",
    rank: int | None = None,
    whiten: bool = False,
) -> EndpointConditionProjector:
    """Fit a low-rank SVD or identity projection strictly from frozen training cells."""
    if not isinstance(scaler, EndpointConditionScaler):
        raise TypeError("scaler must be an EndpointConditionScaler")
    if mode not in SUPPORTED_PROJECTION_MODES:
        raise EndpointConditionUnsupported(f"unsupported condition projection mode: {mode!r}")
    if not isinstance(whiten, (bool, np.bool_)):
        raise TypeError("whiten must be a boolean")
    whiten_flag = bool(whiten)
    cell_ids, ordered = _ordered_training_conditions(
        training_conditions,
        training_cell_ids=scaler.training_cell_ids,
        reference_condition=scaler,
        allowed_source_phases=scaler.allowed_source_phases,
    )
    if mode == "identity":
        if whiten_flag:
            raise EndpointConditionUnsupported("whitening requires mode='svd'")
        if rank is not None and (isinstance(rank, (bool, np.bool_)) or int(rank) != EXPECTED_CONDITION_DIMENSION):
            raise EndpointConditionUnsupported("identity projection requires rank=None or 188")
        return EndpointConditionProjector(
            mode="identity",
            rank=None,
            scaler=scaler,
            field_names=scaler.field_names,
            field_units=scaler.field_units,
            blocks=scaler.blocks,
            projection_matrix=np.eye(EXPECTED_CONDITION_DIMENSION, dtype=np.float64),
            singular_values=(),
        )

    if rank is not None:
        if isinstance(rank, (bool, np.bool_)) or not isinstance(rank, (int, np.integer)) or int(rank) < 1:
            raise EndpointConditionUnsupported("SVD rank must be a positive integer or None")
        requested_rank: int | None = int(rank)
    else:
        requested_rank = None

    z_train = np.stack([np.asarray(scaler.transform(cond), dtype=np.float64) for cond in ordered], axis=0)
    if scaler.allowed_source_phases is None:
        svd_input = z_train
    else:
        weights = _cell_equal_weights(ordered, cell_ids)
        svd_input = np.sqrt(weights * float(len(ordered)))[:, None] * z_train
    _, singular_values, vt = np.linalg.svd(svd_input, full_matrices=False)
    tol = max(1e-12, 1e-10 * float(singular_values[0])) if len(singular_values) and singular_values[0] > 0 else 1e-12
    numerical_rank = int(np.sum(singular_values > tol))
    if numerical_rank < 1:
        raise EndpointConditionUnsupported("training cell conditions have zero numerical rank under SVD")
    keep = numerical_rank if requested_rank is None else min(requested_rank, numerical_rank)
    basis = np.array(vt[:keep, :], dtype=np.float64, copy=True)
    for idx in range(keep):
        anchor = int(np.argmax(np.abs(basis[idx])))
        if basis[idx, anchor] < 0.0:
            basis[idx] *= -1.0
    component_scales: tuple[float, ...] | None = None
    if whiten_flag:
        projected_train = z_train @ basis.T
        if scaler.allowed_source_phases is None:
            stds = np.std(projected_train, axis=0, ddof=0)
        else:
            weights = _cell_equal_weights(ordered, cell_ids)
            w_mean = np.sum(weights[:, None] * projected_train, axis=0)
            stds = np.sqrt(np.sum(weights[:, None] * (projected_train - w_mean) ** 2, axis=0))
        component_scales = tuple(float(v) for v in np.maximum(stds, 1e-12))
    names = tuple(f"condition_svd_{index}" for index in range(keep))
    units = ("1",) * keep
    block = EndpointConditionBlock(
        name="projected_native_svd",
        start=0,
        stop=keep,
        shape=(keep,),
        unit="1",
        source="fit_endpoint_condition_projector(svd_whitened)" if whiten_flag else "fit_endpoint_condition_projector(svd)",
    )
    return EndpointConditionProjector(
        mode="svd",
        rank=requested_rank,
        scaler=scaler,
        field_names=names,
        field_units=units,
        blocks=(block,),
        projection_matrix=basis,
        singular_values=tuple(float(v) for v in singular_values),
        whiten=whiten_flag,
        component_scales=component_scales,
    )
