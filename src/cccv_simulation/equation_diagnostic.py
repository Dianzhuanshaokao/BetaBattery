"""Development-only equation-level CCCV diagnostics.

This module contains opt-in experiment metadata and small state-transfer
helpers. Production execution does not import or consult it unless a caller
explicitly supplies :class:`EquationDiagnosticSpec`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
from numbers import Real
from types import MappingProxyType
from typing import Any, Callable

import numpy as np

from cccv_simulation.composite_anode_mechanics import (
    CompositeVolumeStrainSpec,
    FROZEN_GR_SIOX_MODE_NAME,
    FROZEN_GR_SIOX_VOLUME_SPEC,
    build_pchip_volume_change_callable,
)


B0_LOG10 = (-17.0, -4.522879, -5.60206, -8.60206, -8.0, -8.0, -20.0)
ACTION_BY_CODE = {
    "M": (0.5, 0.5, 0.5, 0.5),
    "D": (2.0, 2.0, 0.5, 0.5),
    "H": (2.0, 2.0, 1.5, 0.5),
}
LAM_CASES = (
    (-7.0, -8.0),
    (-6.56, -8.0),
    (-6.0, -8.0),
    (-5.5, -8.0),
    (-8.0, -6.56),
    (-6.56, -6.56),
)
ELECTROLYTE_AMOUNT_STATE_NAME = "Porosity times concentration [mol.m-3]"
SUPPORTED_VOLUME_STRESS_MODES = ("ai2020", FROZEN_GR_SIOX_MODE_NAME)


class _ManagedVolumeStressSubmodelHook:
    """Base marker for built-in volume-stress hooks managed by EquationDiagnosticSpec."""


class _Ai2020VolumeStressSubmodelHook(_ManagedVolumeStressSubmodelHook):
    """Built-in submodel hook for registered pure-graphite Ai2020 volume stress."""

    mode = "ai2020"

    def __call__(self, model: Any) -> Any:
        from cccv_simulation.graphite_mechanics_diagnostic import (
            install_graphite_volume_stress_submodel,
        )

        return install_graphite_volume_stress_submodel(
            model,
            volume_change_mode="ai2020",
        )


class _VolumeChangeSubmodelHook(_ManagedVolumeStressSubmodelHook):
    """Callable submodel hook bound to a single CompositeVolumeStrainSpec."""

    def __init__(self, spec: CompositeVolumeStrainSpec) -> None:
        self.spec = spec
        self.volume_change_callable = build_pchip_volume_change_callable(spec)

    def __call__(self, model: Any) -> Any:
        from cccv_simulation.graphite_mechanics_diagnostic import (
            install_graphite_volume_stress_submodel,
        )

        return install_graphite_volume_stress_submodel(
            model,
            volume_change_mode="custom",
            volume_change_callable=self.volume_change_callable,
            volume_change_reference_sto=self.spec.reference_sto,
        )


@dataclass(frozen=True)
class EquationDiagnosticSpec:
    """Immutable, explicitly development-only equation diagnostic request."""

    track: str
    candidate_id: str
    model_option_overrides: Mapping[str, Any] = ()
    parameter_overrides: Mapping[str, Any] = ()
    extra_external_reservoir_ul: float = 0.0
    metal_porosity_lambda: float = 1.0
    metal_porosity_reference_profile: tuple[float, ...] | None = None
    graphite_volume_stress_mode: str | None = None
    volume_change_spec: CompositeVolumeStrainSpec | None = None
    enable_stress_lam_telemetry: bool = False
    submodel_hook: Callable[[Any], None] | None = field(default=None, repr=False, compare=False)
    allow_outside_registered_7d_prior: bool = False
    development_only: bool = field(default=True, init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.track, str) or not self.track.strip():
            raise ValueError("equation diagnostic track must be a nonempty string")
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("equation diagnostic candidate_id must be a nonempty string")
        for name in ("model_option_overrides", "parameter_overrides"):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                try:
                    value = dict(value)
                except (TypeError, ValueError) as exc:
                    raise TypeError(f"{name} must be a mapping") from exc
            if any(not isinstance(key, str) or not key for key in value):
                raise ValueError(f"{name} keys must be nonempty strings")
            if name == "model_option_overrides":
                value = {
                    key: tuple(item) if isinstance(item, list) else item
                    for key, item in value.items()
                }
            object.__setattr__(self, name, MappingProxyType(dict(value)))
        if isinstance(self.extra_external_reservoir_ul, (bool, np.bool_)) or not isinstance(
            self.extra_external_reservoir_ul, Real
        ):
            raise TypeError("extra_external_reservoir_ul must be a numeric volume")
        reservoir = float(self.extra_external_reservoir_ul)
        if not math.isfinite(reservoir) or reservoir < 0:
            raise ValueError("extra_external_reservoir_ul must be finite and nonnegative")
        object.__setattr__(self, "extra_external_reservoir_ul", reservoir)
        if isinstance(self.metal_porosity_lambda, (bool, np.bool_)) or not isinstance(
            self.metal_porosity_lambda, Real
        ):
            raise TypeError("metal_porosity_lambda must be numeric")
        metal_scale = float(self.metal_porosity_lambda)
        if not math.isfinite(metal_scale) or not (0.0 <= metal_scale <= 1.0):
            raise ValueError("metal_porosity_lambda must be finite and in [0, 1]")
        object.__setattr__(self, "metal_porosity_lambda", metal_scale)
        if self.metal_porosity_reference_profile is not None:
            profile = self.metal_porosity_reference_profile
            if isinstance(profile, (str, bytes, bytearray, Mapping)):
                raise TypeError(
                    "metal_porosity_reference_profile must be a 1D numeric sequence or ndarray"
                )
            raw_profile = np.asarray(profile)
            if raw_profile.dtype.kind in ("b", "O", "U", "S", "V"):
                raise TypeError("metal_porosity_reference_profile must contain numeric values")
            arr_profile = np.asarray(raw_profile, dtype=np.float64)
            if arr_profile.ndim != 1 or arr_profile.size < 1:
                raise ValueError("metal_porosity_reference_profile must be a nonempty 1D sequence")
            if not np.isfinite(arr_profile).all() or np.any(arr_profile < 0.0):
                raise ValueError("metal_porosity_reference_profile must be finite and nonnegative")
            object.__setattr__(
                self,
                "metal_porosity_reference_profile",
                tuple(float(v) for v in arr_profile),
            )
        if self.graphite_volume_stress_mode is not None and (
            not isinstance(self.graphite_volume_stress_mode, str)
            or not self.graphite_volume_stress_mode.strip()
        ):
            raise ValueError("graphite_volume_stress_mode must be a nonempty string or None")
        if (
            self.graphite_volume_stress_mode is not None
            and self.graphite_volume_stress_mode not in SUPPORTED_VOLUME_STRESS_MODES
        ):
            raise ValueError(
                f"graphite_volume_stress_mode {self.graphite_volume_stress_mode!r} has no assembled "
                f"executable mechanics submodel; supported modes are None or {SUPPORTED_VOLUME_STRESS_MODES}"
            )
        if self.volume_change_spec is not None and not isinstance(
            self.volume_change_spec, CompositeVolumeStrainSpec
        ):
            raise TypeError("volume_change_spec must be a CompositeVolumeStrainSpec or None")
        if self.graphite_volume_stress_mode == FROZEN_GR_SIOX_MODE_NAME:
            if self.volume_change_spec is None:
                object.__setattr__(self, "volume_change_spec", FROZEN_GR_SIOX_VOLUME_SPEC)
            elif self.volume_change_spec != FROZEN_GR_SIOX_VOLUME_SPEC:
                raise ValueError(
                    "graphite_volume_stress_mode conflicts with volume_change_spec"
                )
        if (
            self.volume_change_spec is not None
            and self.graphite_volume_stress_mode not in (None, FROZEN_GR_SIOX_MODE_NAME)
        ):
            raise ValueError(
                "graphite_volume_stress_mode conflicts with volume_change_spec"
            )
        if self.volume_change_spec is not None and (
            "Negative electrode volume change" in self.parameter_overrides
        ):
            raise ValueError(
                "volume_change_spec owns the Negative electrode volume change override"
            )
        if self.submodel_hook is not None and not callable(self.submodel_hook):
            raise TypeError("submodel_hook must be callable or None")
        if self.volume_change_spec is not None:
            if self.submodel_hook is not None and not isinstance(
                self.submodel_hook, _ManagedVolumeStressSubmodelHook
            ):
                raise ValueError(
                    "volume_change_spec owns submodel_hook; pass submodel_hook=None"
                )
            object.__setattr__(
                self,
                "submodel_hook",
                _VolumeChangeSubmodelHook(self.volume_change_spec),
            )
        elif self.graphite_volume_stress_mode == "ai2020":
            if self.submodel_hook is None or isinstance(
                self.submodel_hook, _ManagedVolumeStressSubmodelHook
            ):
                object.__setattr__(
                    self,
                    "submodel_hook",
                    _Ai2020VolumeStressSubmodelHook(),
                )
        elif isinstance(self.submodel_hook, _ManagedVolumeStressSubmodelHook):
            object.__setattr__(self, "submodel_hook", None)
        if type(self.allow_outside_registered_7d_prior) is not bool:
            raise TypeError("allow_outside_registered_7d_prior must be boolean")
        if type(self.enable_stress_lam_telemetry) is not bool:
            raise TypeError("enable_stress_lam_telemetry must be boolean")

    @property
    def requires_cross_option_state_migration(self) -> bool:
        return bool(
            self.model_option_overrides
            or self.submodel_hook is not None
            or self.metal_porosity_lambda != 1.0
            or self.volume_change_spec is not None
        )

    def as_record(self) -> dict[str, Any]:
        return {
            "track": self.track,
            "candidate_id": self.candidate_id,
            "model_option_overrides": dict(self.model_option_overrides),
            "parameter_overrides": dict(self.parameter_overrides),
            "extra_external_reservoir_ul": self.extra_external_reservoir_ul,
            "metal_porosity_lambda": self.metal_porosity_lambda,
            "metal_porosity_reference_profile": (
                list(self.metal_porosity_reference_profile)
                if self.metal_porosity_reference_profile is not None
                else None
            ),
            "graphite_volume_stress_mode": self.graphite_volume_stress_mode,
            "volume_change_spec": (
                self.volume_change_spec.as_record()
                if self.volume_change_spec is not None
                else None
            ),
            "enable_stress_lam_telemetry": self.enable_stress_lam_telemetry,
            "allow_outside_registered_7d_prior": self.allow_outside_registered_7d_prior,
            "development_only": True,
        }


def apply_diagnostic_parameter_overrides(parameter_values: Any, spec: EquationDiagnosticSpec | None):
    """Return a copied ParameterValues set with only explicit diagnostic overrides."""
    if spec is None or (
        not spec.parameter_overrides and spec.volume_change_spec is None
    ):
        return parameter_values
    if not callable(getattr(parameter_values, "copy", None)) or not callable(
        getattr(parameter_values, "update", None)
    ):
        raise TypeError("diagnostic parameter overrides require copyable PyBaMM ParameterValues")
    updated = parameter_values.copy()
    if spec.parameter_overrides:
        updated.update(dict(spec.parameter_overrides), check_already_exists=False)
    if spec.volume_change_spec is not None:
        updated.update(
            {
                "Negative electrode volume change": build_pchip_volume_change_callable(
                    spec.volume_change_spec
                )
            },
            check_already_exists=False,
        )
    return updated


def add_external_reservoir_increment(boundary: Any, spec: EquationDiagnosticSpec | None):
    """Add the specified external Li/EC reservoir while preserving all other pools."""
    if spec is None:
        return boundary, {
            "added_volume_m3": 0.0,
            "added_lithium_mol": 0.0,
            "added_ec_mol": 0.0,
            "changed": False,
        }
    local = getattr(boundary, "local", None)
    if local is None:
        raise TypeError("equation diagnostic reservoir injection requires a boundary.local ledger")
    before = {
        "reservoir_volume_m3": float(local.reservoir_volume_m3),
        "reservoir_lithium_mol": float(local.reservoir_lithium_mol),
        "reservoir_ec_mol": float(local.reservoir_ec_mol),
    }
    if spec.extra_external_reservoir_ul == 0.0:
        return boundary, {
            "added_volume_m3": 0.0,
            "added_lithium_mol": 0.0,
            "added_ec_mol": 0.0,
            "before": before,
            "after": dict(before),
            "changed": False,
        }
    delta_volume = spec.extra_external_reservoir_ul * 1e-9
    delta_lithium = delta_volume * 1000.0
    delta_ec = delta_volume * 4541.0
    updated_local = replace(
        local,
        reservoir_volume_m3=float(local.reservoir_volume_m3) + delta_volume,
        reservoir_lithium_mol=float(local.reservoir_lithium_mol) + delta_lithium,
        reservoir_ec_mol=float(local.reservoir_ec_mol) + delta_ec,
    )
    return replace(boundary, local=updated_local), {
        "added_volume_m3": delta_volume,
        "added_lithium_mol": delta_lithium,
        "added_ec_mol": delta_ec,
        "before": before,
        "after": {
            "reservoir_volume_m3": float(updated_local.reservoir_volume_m3),
            "reservoir_lithium_mol": float(updated_local.reservoir_lithium_mol),
            "reservoir_ec_mol": float(updated_local.reservoir_ec_mol),
        },
        "changed": True,
    }


def _state_vector(solution: Any) -> tuple[Any, np.ndarray, Mapping[str, Any]]:
    models = getattr(solution, "all_models", None)
    states = getattr(solution, "all_ys", None)
    inputs = getattr(solution, "all_inputs", None)
    if not models or not states or not inputs:
        raise ValueError("equation state transfer requires a solved PyBaMM Solution")
    model = models[-1]
    state = np.asarray(states[-1], dtype=np.float64)
    if state.ndim == 2:
        state = state[:, -1]
    if state.ndim != 1 or not np.isfinite(state).all():
        raise ValueError("equation state transfer source state must be finite and one dimensional")
    return model, state, inputs[-1]


def _physical_state(variable: Any, state: np.ndarray, state_slice: slice, inputs: Mapping[str, Any]) -> np.ndarray:
    raw = state[state_slice]
    scale = np.asarray(variable.scale.evaluate(inputs=inputs), dtype=np.float64)
    reference = np.asarray(variable.reference.evaluate(inputs=inputs), dtype=np.float64)
    try:
        value = np.broadcast_to(reference, raw.shape) + np.broadcast_to(scale, raw.shape) * raw
    except ValueError as exc:
        raise ValueError(f"state scale/reference shape differs for {variable.name!r}") from exc
    value = np.asarray(value, dtype=np.float64)
    if value.shape != raw.shape or not np.isfinite(value).all():
        raise ValueError(f"physical differential state {variable.name!r} is invalid")
    return value


def _named_rhs_variables(model: Any) -> dict[str, Any]:
    rhs = getattr(model, "rhs", None)
    if not isinstance(rhs, Mapping) or not rhs:
        raise ValueError("equation state transfer requires a built model RHS")
    names: dict[str, Any] = {}
    for variable in rhs:
        name = getattr(variable, "name", None)
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("differential variable names must be unique and nonempty")
        names[name] = variable
    return names


def _state_groups(model: Any, state: np.ndarray) -> dict[str, tuple[Any, np.ndarray, slice]]:
    rhs_variables = _named_rhs_variables(model)
    slices_by_name: dict[str, list[slice]] = {}
    for variable, slices in (getattr(model, "y_slices", None) or {}).items():
        name = getattr(variable, "name", None)
        if name in rhs_variables:
            slices_by_name.setdefault(name, []).extend(slices)
    rhs_count = int(getattr(model, "len_rhs", 0) or 0)
    if rhs_count <= 0:
        rhs_count = max((item.stop or 0 for spans in slices_by_name.values() for item in spans), default=0)
    groups: dict[str, tuple[Any, np.ndarray, slice]] = {}
    covered: list[int] = []
    for name, variable in rhs_variables.items():
        spans = slices_by_name.get(name, [])
        if len(spans) != 1 or not isinstance(spans[0], slice):
            raise ValueError(f"differential variable {name!r} must have exactly one state slice")
        state_slice = spans[0]
        start, stop, step = state_slice.start, state_slice.stop, state_slice.step
        if (
            isinstance(start, bool)
            or isinstance(stop, bool)
            or not isinstance(start, (int, np.integer))
            or not isinstance(stop, (int, np.integer))
            or step not in (None, 1)
            or start < 0
            or stop < start
            or stop > rhs_count
            or stop > state.size
        ):
            raise ValueError(f"differential variable {name!r} has an invalid state slice")
        covered.extend(range(int(start), int(stop)))
        groups[name] = (variable, np.empty(int(stop - start), dtype=np.float64), state_slice)
    if len(groups) != 14 or rhs_count != 152 or sorted(covered) != list(range(152)):
        raise ValueError(
            "candidate migration requires exactly 14 differential variable groups spanning 152 states"
        )
    return groups


def _state_model_mesh(model: Any) -> Any:
    mesh = getattr(model, "mesh", None)
    if mesh is None:
        discretisation = getattr(
            getattr(model, "symbol_processor", None), "discretisation", None
        )
        mesh = getattr(discretisation, "mesh", None)
    return mesh


def _mesh_coordinates(mesh: Any, domain: str) -> np.ndarray | tuple[np.ndarray, ...] | None:
    try:
        submesh = mesh[domain]
    except (KeyError, IndexError, TypeError, AttributeError):
        return None
    if hasattr(submesh, "nodes"):
        return np.asarray(submesh.nodes, dtype=np.float64)
    if isinstance(submesh, (list, tuple)) and submesh and all(
        hasattr(item, "nodes") for item in submesh
    ):
        return tuple(np.asarray(item.nodes, dtype=np.float64) for item in submesh)
    return None


def _mesh_coordinates_equal(left: Any, right: Any) -> bool:
    if isinstance(left, tuple) or isinstance(right, tuple):
        return (
            isinstance(left, tuple)
            and isinstance(right, tuple)
            and len(left) == len(right)
            and all(_mesh_coordinates_equal(a, b) for a, b in zip(left, right, strict=True))
        )
    left_array = np.asarray(left, dtype=np.float64)
    right_array = np.asarray(right, dtype=np.float64)
    return left_array.shape == right_array.shape and np.array_equal(left_array, right_array)


def transfer_differential_physical_state(
    source_solution: Any,
    target_model: Any,
) -> dict[str, Any]:
    """Map all 152 physical differential fields by exact variable identity."""
    import pybamm

    source_model, source_y, source_inputs = _state_vector(source_solution)
    source_groups = _state_groups(source_model, source_y)
    target_rhs = _named_rhs_variables(target_model)
    target_initial_conditions = {
        getattr(variable, "name", None): variable
        for variable in (getattr(target_model, "initial_conditions", None) or {})
    }
    target_ics = {
        name: variable
        for name, variable in target_initial_conditions.items()
        if name in target_rhs
    }
    if set(source_groups) != set(target_rhs) or set(source_groups) != set(target_ics):
        source_names = set(source_groups)
        raise ValueError(
            "RPT/CCCV differential variable names differ: "
            f"source_only={sorted(source_names - set(target_rhs))}, "
            f"target_rhs_only={sorted(set(target_rhs) - source_names)}, "
            f"target_differential_initial_missing={sorted(set(target_rhs) - set(target_ics))}"
        )

    expected_physical: dict[str, np.ndarray] = {}
    summaries: list[dict[str, Any]] = []
    for name, (source_variable, _empty, source_slice) in source_groups.items():
        values = _physical_state(source_variable, source_y, source_slice, source_inputs)
        target_variable = target_ics[name]
        target_rhs_variable = target_rhs[name]
        if dict(source_variable.domains) != dict(target_rhs_variable.domains) or dict(
            source_variable.domains
        ) != dict(target_variable.domains):
            raise ValueError(f"RPT/CCCV differential domains differ for {name!r}")
        target_model.initial_conditions[target_variable] = pybamm.Vector(values.reshape(-1, 1))
        expected_physical[name] = values
        summaries.append(
            {
                "name": name,
                "length": int(values.size),
                "domains": dict(source_variable.domains),
                "source_scale": np.asarray(
                    source_variable.scale.evaluate(inputs=source_inputs), dtype=np.float64
                ).reshape(-1).tolist(),
                "source_reference": np.asarray(
                    source_variable.reference.evaluate(inputs=source_inputs), dtype=np.float64
                ).reshape(-1).tolist(),
            }
        )
    return {
        "status": "mapped",
        "differential_variable_group_count": len(summaries),
        "differential_state_count": sum(item["length"] for item in summaries),
        "algebraic_initial_condition_names": sorted(
            set(target_initial_conditions) - set(target_rhs)
        ),
        "variables": summaries,
        "expected_physical_values": expected_physical,
        "source_state_modified": False,
    }


def apply_accepted_handoff_electrolyte_mixing(
    target_model: Any,
    handoff: Any,
    expected_physical_values: dict[str, np.ndarray],
    source_solution: Any,
) -> dict[str, Any]:
    """Apply the registered wet-domain Li handoff to the electrolyte amount state.

    This is the same uniform ``Porosity times concentration`` normalization
    used by ``initialise_wetted_domain_from_state``. The rest of the physical
    fields remain the values transferred from the accepted RPT solution.
    """
    import pybamm

    source_fraction = float(handoff.source_fraction)
    target_fraction = float(handoff.target_fraction)
    source_li = float(handoff.source_liquid_lithium_mol)
    target_li = float(handoff.target_liquid_lithium_mol)
    values = (source_fraction, target_fraction, source_li, target_li)
    if any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("accepted handoff requires positive finite fractions and liquid lithium")
    from cccv_simulation.wetted_domain import ACCESSIBLE_DOMAIN_INPUT

    inputs = getattr(source_solution, "all_inputs", None)
    if not inputs:
        raise ValueError("accepted electrolyte handoff requires source solution inputs")
    source_inputs = inputs[-1]
    if not isinstance(source_inputs, Mapping):
        raise TypeError("accepted electrolyte handoff source inputs must be a mapping")
    if ACCESSIBLE_DOMAIN_INPUT in source_inputs:
        source_fraction_in_solution = float(source_inputs[ACCESSIBLE_DOMAIN_INPUT])
        if not math.isclose(
            source_fraction_in_solution,
            source_fraction,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("source solution accessible fraction differs from the accepted handoff")
    elif source_fraction != 1.0:
        raise ValueError("a reduced source domain requires its explicit accessible-fraction input")
    matches = [
        variable
        for variable in (getattr(target_model, "initial_conditions", None) or {})
        if getattr(variable, "name", None) == ELECTROLYTE_AMOUNT_STATE_NAME
    ]
    if len(matches) != 1:
        raise ValueError(
            f"candidate model requires exactly one {ELECTROLYTE_AMOUNT_STATE_NAME!r} initial state"
        )
    target_variable = matches[0]
    if ELECTROLYTE_AMOUNT_STATE_NAME not in {
        getattr(variable, "name", None)
        for variable in (getattr(target_model, "rhs", None) or {})
    }:
        raise ValueError("electrolyte amount mapping target must be a differential state")
    multiplier = (target_li / source_li) * (source_fraction / target_fraction)
    target_model.initial_conditions[target_variable] = (
        pybamm.Scalar(multiplier)
        * target_model.initial_conditions[target_variable]
    )
    expected = expected_physical_values.get(ELECTROLYTE_AMOUNT_STATE_NAME)
    if expected is None:
        raise ValueError("transferred differential fields lack the electrolyte amount state")
    expected_physical_values[ELECTROLYTE_AMOUNT_STATE_NAME] = (
        np.asarray(expected, dtype=np.float64) * multiplier
    )
    return {
        "state_name": ELECTROLYTE_AMOUNT_STATE_NAME,
        "fraction_before": source_fraction,
        "fraction_after": target_fraction,
        "liquid_lithium_before_mol": source_li,
        "liquid_lithium_after_mol": target_li,
        "source_fraction_input_checked": True,
        "electrolyte_amount_multiplier": multiplier,
        "mixing_hypothesis": "uniform_multiplier_preserves_electrolyte_profile_shape",
    }


def audit_differential_physical_state_transfer(
    source_solution: Any,
    target_solution: Any,
    expected_physical_values: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Verify exact group identity, physical fields, and source/target mesh."""
    source_model, source_y, source_inputs = _state_vector(source_solution)
    target_model, target_y, target_inputs = _state_vector(target_solution)
    source_groups = _state_groups(source_model, source_y)
    target_groups = _state_groups(target_model, target_y)
    if set(source_groups) != set(target_groups) or set(source_groups) != set(expected_physical_values):
        raise ValueError("RPT/CCCV differential variable names or group counts differ")
    maximum_absolute_error = 0.0
    per_variable = []
    for name in sorted(source_groups):
        source_variable, _, source_slice = source_groups[name]
        target_variable, _, target_slice = target_groups[name]
        if dict(source_variable.domains) != dict(target_variable.domains):
            raise ValueError(f"RPT/CCCV differential domains differ for {name!r}")
        source_values = _physical_state(source_variable, source_y, source_slice, source_inputs)
        target_values = _physical_state(target_variable, target_y, target_slice, target_inputs)
        expected = np.asarray(expected_physical_values[name], dtype=np.float64)
        if source_values.shape != target_values.shape or expected.shape != target_values.shape:
            raise ValueError(f"RPT/CCCV differential group length differs for {name!r}")
        error = float(np.max(np.abs(target_values - expected))) if expected.size else 0.0
        if not np.allclose(target_values, expected, rtol=1e-12, atol=1e-12):
            raise ValueError(f"RPT/CCCV physical differential field changed for {name!r}")
        maximum_absolute_error = max(maximum_absolute_error, error)
        per_variable.append({"name": name, "length": int(expected.size), "max_abs_error": error})

    source_mesh = _state_model_mesh(source_model)
    target_mesh = _state_model_mesh(target_model)
    if source_mesh is None or target_mesh is None:
        raise ValueError("RPT/CCCV state migration requires source and target meshes")
    mesh_domains_set: set[str] = set()
    for variable, _, _ in source_groups.values():
        for domain_value in (getattr(variable, "domains", {}) or {}).values():
            if isinstance(domain_value, str) and domain_value:
                mesh_domains_set.add(domain_value)
            elif isinstance(domain_value, Sequence) and not isinstance(domain_value, (str, bytes)):
                mesh_domains_set.update(
                    value for value in domain_value if isinstance(value, str) and value
                )
    mesh_domains = sorted(mesh_domains_set)
    mesh_checks = []
    for domain in mesh_domains:
        source_coordinates = _mesh_coordinates(source_mesh, domain)
        target_coordinates = _mesh_coordinates(target_mesh, domain)
        if source_coordinates is None or target_coordinates is None:
            if (source_coordinates is None) != (target_coordinates is None):
                raise ValueError(f"RPT/CCCV mesh domain availability differs for {domain!r}")
            mesh_checks.append({
                "domain": domain,
                "exact_match": None,
                "reason": "domain has no mesh in either source or candidate model",
            })
            continue
        if not _mesh_coordinates_equal(source_coordinates, target_coordinates):
            raise ValueError(f"RPT/CCCV mesh coordinates differ for {domain!r}")
        node_count = (
            int(sum(array.size for array in source_coordinates))
            if isinstance(source_coordinates, tuple)
            else int(source_coordinates.size)
        )
        mesh_checks.append({"domain": domain, "node_count": node_count, "exact_match": True})
    return {
        "status": "verified",
        "differential_variable_group_count": len(per_variable),
        "differential_state_count": sum(item["length"] for item in per_variable),
        "maximum_physical_field_error": maximum_absolute_error,
        "variables": per_variable,
        "mesh_checks": mesh_checks,
        "source_state_modified": False,
    }


def build_equation_diagnostic_roster(track: str) -> list[dict[str, Any]]:
    """Return the fixed E1/E2/E3 (24-row) or Direction A (33-row) development-only experiment matrix."""
    if track not in {
        "e1_intermediate_lam",
        "e2_plating_porosity_graphite_lam",
        "e3_mixed_sei_reservoir",
        "direction_a_asym_stress_reservoir",
    }:
        raise ValueError(
            "track must be e1_intermediate_lam, e2_plating_porosity_graphite_lam, "
            "e3_mixed_sei_reservoir, or direction_a_asym_stress_reservoir"
        )
    anchors = {
        "A": {"cell_id": 9, "start_rpt_cycle": 200, "source_protocol": "M"},
        "B": {"cell_id": 17, "start_rpt_cycle": 400, "source_protocol": "D"},
        "C": {"cell_id": 23, "start_rpt_cycle": 200, "source_protocol": "H"},
    }
    if track == "direction_a_asym_stress_reservoir":
        from cccv_simulation.graphite_mechanics_diagnostic import build_direction_a_task_specs

        dir_a_rows: list[dict[str, Any]] = []
        for item in build_direction_a_task_specs():
            anchor_code = str(item["anchor_code"])
            dir_a_rows.append({
                "candidate_id": str(item["task_id"]),
                "anchor": anchor_code,
                **anchors[anchor_code],
                "action_code": str(item["action_code"]),
                "action": list(item["action"]),
                "seven_d_log10": [float(v) for v in item["theta_log10"]],
                "beta_n_log10": float(item["beta_n_log10"]),
                "extra_external_reservoir_ul": float(item["extra_external_reservoir_ul"]),
                "model_option_overrides": dict(item.get("model_option_overrides") or {}),
                "parameter_overrides": dict(item.get("parameter_updates") or {}),
                "metal_porosity_lambda": 1.0,
                "graphite_volume_stress_mode": None,
                "subgroup": str(item["subgroup"]),
                "theta_label": str(item["theta_label"]),
                "lam_mode": "asymmetric_stress",
                "anode_chemistry": "pure_graphite",
                "track": track,
                "exact_waveform_match": False,
                "split": "development",
                "allow_outside_registered_7d_prior": bool(item["outside_registered_li2025_prior"]),
            })
        if len(dir_a_rows) != 33 or len({row["candidate_id"] for row in dir_a_rows}) != 33:
            raise RuntimeError(f"{track} experiment roster must contain 33 unique candidates")
        return dir_a_rows
    if track == "e2_plating_porosity_graphite_lam":
        from cccv_simulation.graphite_mechanics_diagnostic import build_e2_task_specs

        e2_rows: list[dict[str, Any]] = []
        for item in build_e2_task_specs():
            anchor_code = str(item["anchor_code"])
            volume_mode = item.get("volume_change_mode")
            e2_rows.append({
                "candidate_id": str(item["task_id"]),
                "anchor": anchor_code,
                **anchors[anchor_code],
                "action_code": str(item["action_code"]),
                "action": list(item["action"]),
                "seven_d_log10": [float(v) for v in item["theta_log10"]],
                "extra_external_reservoir_ul": 0.0,
                "model_option_overrides": dict(item.get("model_option_overrides") or {}),
                "parameter_overrides": dict(item.get("parameter_updates") or {}),
                "metal_porosity_lambda": float(item.get("metal_porosity_lambda", 1.0)),
                "graphite_volume_stress_mode": "ai2020" if volume_mode == "ai2020" else None,
                "subgroup": str(item["subgroup"]),
                "theta_label": str(item["theta_label"]),
                "lam_mode": str(item["lam_mode"]),
                "anode_chemistry": "pure_graphite",
                "track": track,
                "exact_waveform_match": False,
                "split": "development",
                "allow_outside_registered_7d_prior": bool(item["outside_registered_li2025_prior"]),
            })
        if len(e2_rows) != 24 or len({row["candidate_id"] for row in e2_rows}) != 24:
            raise RuntimeError(f"{track} experiment roster must contain 24 unique candidates")
        return e2_rows
    rows: list[dict[str, Any]] = []

    def append(anchor: str, action: str, candidate_id: str, *, seven_d=None,
               reservoir_ul=0.0, model_options=None, parameters=None):
        rows.append({
            "candidate_id": candidate_id,
            "anchor": anchor,
            **anchors[anchor],
            "action_code": action,
            "action": list(ACTION_BY_CODE[action]),
            "seven_d_log10": list(B0_LOG10 if seven_d is None else seven_d),
            "extra_external_reservoir_ul": float(reservoir_ul),
            "model_option_overrides": dict(model_options or {}),
            "parameter_overrides": dict(parameters or {}),
            "track": track,
            "exact_waveform_match": False,
            "split": "development",
            "allow_outside_registered_7d_prior": track == "e1_intermediate_lam",
        })

    def vector_with_lam(beta_n: float, beta_p: float) -> tuple[float, ...]:
        vector = list(B0_LOG10)
        vector[4] = beta_p
        vector[5] = beta_n
        return tuple(vector)

    if track == "e1_intermediate_lam":
        for anchor, action in (("A", "M"), ("B", "D")):
            for beta_n, beta_p in LAM_CASES:
                append(
                    anchor,
                    action,
                    f"{anchor}_{action}_bn{beta_n:g}_bp{beta_p:g}_r0",
                    seven_d=vector_with_lam(beta_n, beta_p),
                )
        for beta_n in (-8.0, -6.56):
            for action in ACTION_BY_CODE:
                append(
                    "B",
                    action,
                    f"B_{action}_bn{beta_n:g}_bp-8_r150",
                    seven_d=vector_with_lam(beta_n, -8.0),
                    reservoir_ul=150.0,
                )
        for action in ("M", "H"):
            append(
                "B",
                action,
                f"B_{action}_bn-6.56_bp-8_r0",
                seven_d=vector_with_lam(-6.56, -8.0),
            )
        for action in ("D", "H"):
            append(
                "A",
                action,
                f"A_{action}_bn-6.56_bp-8_r0",
                seven_d=vector_with_lam(-6.56, -8.0),
            )
        for label, vector in (("b0", B0_LOG10), ("lam", vector_with_lam(-6.56, -8.0))):
            append("C", "H", f"C_H_{label}_r0", seven_d=vector)
    else:
        ec_parameters = {
            "EC initial concentration in electrolyte [mol.m-3]": 4541.0,
            "EC diffusivity [m2.s-1]": 1.35e-21,
            "SEI kinetic rate constant [m.s-1]": 7.85e-16,
            "SEI open-circuit potential [V]": 0.4,
        }
        vk_parameters = {
            "SEI reaction exchange current density [A.m-2]": 8.61e-4,
            "Tunneling distance for electrons [m]": 2.4e-9,
            "SEI lithium ion conductivity [S.m-1]": 1.95e-6,
        }
        for option, option_name, parameters in (
            ("EC", "ec reaction limited", ec_parameters),
            ("VK", "VonKolzenberg2020", vk_parameters),
        ):
            for anchor in ("A", "B"):
                for action in ACTION_BY_CODE:
                    append(
                        anchor,
                        action,
                        f"{option}_{anchor}_{action}_r0",
                        model_options={"SEI": option_name},
                        parameters=parameters,
                    )
        for anchor, action, reservoir in (
            ("A", "M", 25.0),
            ("B", "D", 25.0),
            ("B", "M", 25.0),
            ("B", "H", 25.0),
            ("A", "M", 50.0),
            ("B", "D", 50.0),
        ):
            append(anchor, action, f"B0_{anchor}_{action}_r{int(reservoir)}", reservoir_ul=reservoir)
        for option, option_name, parameters in (
            ("EC", "ec reaction limited", ec_parameters),
            ("VK", "VonKolzenberg2020", vk_parameters),
        ):
            for action in ("D", "H"):
                append(
                    "B",
                    action,
                    f"{option}_B_{action}_r25",
                    reservoir_ul=25.0,
                    model_options={"SEI": option_name},
                    parameters=parameters,
                )
            append(
                "C",
                "H",
                f"{option}_C_H_r0",
                model_options={"SEI": option_name},
                parameters=parameters,
            )

    if len(rows) != 24 or len({row["candidate_id"] for row in rows}) != 24:
        raise RuntimeError(f"{track} experiment roster must contain 24 unique candidates")
    return rows


def equation_diagnostic_from_row(row: Mapping[str, Any]) -> EquationDiagnosticSpec:
    """Construct the immutable execution spec represented by a roster row."""
    graphite_mode = row.get("graphite_volume_stress_mode")
    volume_change_spec = row.get("volume_change_spec")
    submodel_hook = None
    if volume_change_spec is not None:
        if isinstance(volume_change_spec, Mapping):
            volume_change_spec = CompositeVolumeStrainSpec.from_record(volume_change_spec)
        elif not isinstance(volume_change_spec, CompositeVolumeStrainSpec):
            raise TypeError("volume_change_spec must be a CompositeVolumeStrainSpec")
    return EquationDiagnosticSpec(
        track=str(row["track"]),
        candidate_id=str(row["candidate_id"]),
        model_option_overrides=row.get("model_option_overrides", {}),
        parameter_overrides=row.get("parameter_overrides", {}),
        extra_external_reservoir_ul=row.get("extra_external_reservoir_ul", 0.0),
        metal_porosity_lambda=row.get("metal_porosity_lambda", 1.0),
        metal_porosity_reference_profile=row.get("metal_porosity_reference_profile"),
        graphite_volume_stress_mode=graphite_mode,
        volume_change_spec=volume_change_spec,
        submodel_hook=submodel_hook,
        allow_outside_registered_7d_prior=row.get("allow_outside_registered_7d_prior", False),
        enable_stress_lam_telemetry=row.get("enable_stress_lam_telemetry", False),
    )


def summarize_stress_lam_cycle(solution: Any, parameter_values: Any) -> dict[str, Any]:
    """Summarize negative-electrode stress exposure used by stress-driven LAM.

    Radial and tangential fields are broadcast over their shared axial/time grid,
    then integrated with the negative-electrode axial cell-width weights.
    """
    unavailable = {
        "status": "unavailable",
        "reason": None,
        "missing_variables": [],
        "compressive_stress_pa_s": None,
        "tensile_stress_pa_s": None,
        "compressive_stress_power_integral_s": None,
        "tensile_stress_power_integral_s": None,
        "peak_compressive_stress_pa": None,
        "peak_tensile_stress_pa": None,
    }
    try:
        batches = list(getattr(solution, "cycles", None) or [])
        batch = batches[-1] if batches else solution
        times = np.asarray(batch.t, dtype=np.float64).reshape(-1)
        if times.size < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0.0):
            return {**unavailable, "reason": "invalid_solution_time"}

        stress_names = (
            "Negative particle surface radial stress [Pa]",
            "Negative particle surface tangential stress [Pa]",
        )
        variables: dict[str, Any] = {}
        missing = []
        for name in stress_names:
            try:
                variables[name] = batch[name]
            except (KeyError, TypeError, AttributeError):
                missing.append(name)
        if missing:
            return {
                **unavailable,
                "reason": "missing_stress_variables",
                "missing_variables": missing,
            }

        def time_by_space(name: str) -> np.ndarray | None:
            entries = np.asarray(variables[name].entries, dtype=np.float64)
            if entries.ndim == 1 and entries.shape == (times.size,):
                return entries.reshape(1, times.size)
            if entries.ndim == 2 and entries.shape[1] == times.size:
                return entries
            return None

        radial = time_by_space(stress_names[0])
        tangential = time_by_space(stress_names[1])
        if radial is None or tangential is None:
            return {**unavailable, "reason": "stress_time_shape_mismatch"}
        try:
            radial, tangential = np.broadcast_arrays(radial, tangential)
        except ValueError:
            return {**unavailable, "reason": "stress_field_shape_mismatch"}
        if not np.isfinite(radial).all() or not np.isfinite(tangential).all():
            return {**unavailable, "reason": "nonfinite_stress_field"}

        models = list(getattr(batch, "all_models", None) or [])
        model = models[-1] if models else None
        model_mesh = getattr(model, "mesh", None)
        mesh_candidates = []
        if model_mesh is not None:
            try:
                mesh_candidates.append(model_mesh["negative electrode"])
            except (KeyError, TypeError, AttributeError):
                pass
        n_space = radial.shape[0]
        weight_candidates = [variables[stress_names[1]], variables[stress_names[0]], *mesh_candidates]
        mesh_weight_vectors = []
        for candidate in weight_candidates:
            mesh = getattr(candidate, "mesh", candidate)
            d_edges = getattr(mesh, "d_edges", None)
            if d_edges is not None:
                candidate_weights = np.asarray(d_edges, dtype=np.float64).reshape(-1)
                if candidate_weights.shape != (n_space,):
                    return {**unavailable, "reason": "stress_spatial_grid_mismatch"}
                if not np.isfinite(candidate_weights).all() or np.any(candidate_weights <= 0.0):
                    return {**unavailable, "reason": "invalid_stress_spatial_weights"}
                if mesh_weight_vectors and not np.allclose(
                    candidate_weights,
                    mesh_weight_vectors[0],
                    rtol=0.0,
                    atol=1e-15,
                ):
                    return {**unavailable, "reason": "stress_spatial_grid_mismatch"}
                mesh_weight_vectors.append(candidate_weights)
        from cccv_simulation.dryout_observables import _normalized_axial_weights

        weights = _normalized_axial_weights(
            n_space,
            *weight_candidates,
            submesh_name="negative electrode",
            model=model,
        )
        if weights.shape != (n_space,) or not np.isfinite(weights).all() or np.any(weights <= 0.0):
            return {**unavailable, "reason": "invalid_stress_spatial_weights"}

        hydrostatic = (radial + 2.0 * tangential) / 3.0
        compressive = np.maximum(-hydrostatic, 0.0)
        tensile = np.maximum(hydrostatic, 0.0)
        comp_average = np.average(compressive, axis=0, weights=weights)
        tens_average = np.average(tensile, axis=0, weights=weights)

        def parameter(name: str) -> float:
            value = parameter_values[name]
            if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
                result = float(value)
            else:
                result = float(np.asarray(value).reshape(-1)[0])
            if not math.isfinite(result):
                raise ValueError(f"nonfinite parameter {name}")
            return result

        try:
            critical_stress = parameter("Negative electrode critical stress [Pa]")
            exponent = parameter("Negative electrode LAM constant exponential term")
        except (KeyError, TypeError, ValueError, IndexError):
            return {**unavailable, "reason": "stress_lam_parameters_unavailable"}
        if critical_stress <= 0.0 or exponent <= 0.0:
            return {**unavailable, "reason": "invalid_stress_lam_parameters"}

        comp_power_average = np.average(
            (compressive / critical_stress) ** exponent, axis=0, weights=weights
        )
        tens_power_average = np.average(
            (tensile / critical_stress) ** exponent, axis=0, weights=weights
        )
        result = {
            "status": "available",
            "reason": None,
            "spatial_average": "negative_electrode_axial_cell_width_weighted",
            "time_interval_s": [float(times[0]), float(times[-1])],
            "stress_critical_pa": critical_stress,
            "stress_exponent": exponent,
            "compressive_stress_pa_s": float(np.trapezoid(comp_average, times)),
            "tensile_stress_pa_s": float(np.trapezoid(tens_average, times)),
            "compressive_stress_power_integral_s": float(
                np.trapezoid(comp_power_average, times)
            ),
            "tensile_stress_power_integral_s": float(
                np.trapezoid(tens_power_average, times)
            ),
            "peak_compressive_stress_pa": float(np.max(compressive)),
            "peak_tensile_stress_pa": float(np.max(tensile)),
        }
        if not np.isfinite(
            [
                result[name]
                for name in (
                    "stress_critical_pa",
                    "stress_exponent",
                    "compressive_stress_pa_s",
                    "tensile_stress_pa_s",
                    "compressive_stress_power_integral_s",
                    "tensile_stress_power_integral_s",
                    "peak_compressive_stress_pa",
                    "peak_tensile_stress_pa",
                )
            ]
        ).all():
            return {**unavailable, "reason": "nonfinite_stress_integral"}
        return result
    except (AttributeError, TypeError, ValueError, IndexError, KeyError, OverflowError) as exc:
        return {**unavailable, "reason": f"stress_summary_error:{type(exc).__name__}"}


def summarize_vonkolzenberg_cycle(solution: Any, parameter_values: Any) -> dict[str, Any]:
    """Audit the PyBaMM 26.4.3 VonKolzenberg migration denominator locally."""
    try:
        batch = list(getattr(solution, "cycles", None) or [])
        solution = batch[-1] if batch else solution
        names = (
            "Negative electrode surface potential difference [V]",
            "Negative electrode interfacial current density [A.m-2]",
            "Negative SEI thickness [m]",
            "Negative SEI on cracks thickness [m]",
            "Negative electrode SEI interfacial current density [A.m-2]",
            "Negative electrode SEI on cracks interfacial current density [A.m-2]",
        )
        values = {
            name: np.asarray(solution[name].entries, dtype=np.float64)
            for name in names
        }
        temperature = float(parameter_values["Ambient temperature [K]"])
        f_const = 96485.33212
        r_const = 8.314462618
        f_rt = f_const / (r_const * temperature)
        d_li = float(parameter_values["SEI lithium interstitial diffusivity [m2.s-1]"])
        c_li_0 = float(parameter_values["Lithium interstitial reference concentration [mol.m-3]"])
        j0 = float(parameter_values["SEI reaction exchange current density [A.m-2]"])
        kappa = float(parameter_values["SEI lithium ion conductivity [S.m-1]"])
        tunneling = float(parameter_values["Tunneling distance for electrons [m]"])
        if min(temperature, d_li, c_li_0, j0, kappa, tunneling) <= 0:
            raise ValueError("VonKolzenberg audit parameters must be positive")
        delta_phi = values[names[0]]
        j = values[names[1]]
        diagnostics = []
        for domain, l_name, jsei_name in (
            ("planar", names[2], names[4]),
            ("cracks", names[3], names[5]),
        ):
            l_sei, local_j = np.broadcast_arrays(values[l_name], j)
            j_sei = np.asarray(values[jsei_name], dtype=np.float64)
            eta, _ = np.broadcast_arrays(delta_phi, j)
            l_app = np.maximum(l_sei - tunneling, 0.0)
            sign_j = np.where(local_j > 0.0, 1.0, -1.0)
            l_mig = (2.0 / f_rt) * kappa / np.maximum(np.abs(local_j), 1e-38)
            migration_numerator = 1.0 - sign_j * l_app / l_mig
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                l_diff = d_li * c_li_0 * f_const / j0 * np.exp(-0.5 * f_rt * eta)
                denominator = migration_numerator + l_app / l_diff
            arrays = (migration_numerator, denominator, j_sei)
            finite = all(np.isfinite(array).all() for array in arrays)
            if migration_numerator.size == 0 or denominator.size == 0 or j_sei.size == 0:
                raise ValueError("VonKolzenberg audit arrays are empty")
            min_idx = np.unravel_index(int(np.nanargmin(migration_numerator)), migration_numerator.shape)
            den_idx = np.unravel_index(int(np.nanargmin(denominator)), denominator.shape)
            j_min_idx = np.unravel_index(int(np.nanargmin(j_sei)), j_sei.shape)
            diagnostics.append({
                "domain": domain,
                "migration_numerator_min": float(np.nanmin(migration_numerator)),
                "migration_numerator_min_index": [int(x) for x in min_idx],
                "migration_denominator_min": float(np.nanmin(denominator)),
                "migration_denominator_min_index": [int(x) for x in den_idx],
                "j_sei_local_min_a_m2": float(np.nanmin(j_sei)),
                "j_sei_local_min_index": [int(x) for x in j_min_idx],
                "j_sei_local_max_a_m2": float(np.nanmax(j_sei)),
                "nonfinite_values": not finite,
                "nonpositive_migration_denominator": bool(np.any(denominator <= 0.0)),
                "reverse_sei_growth": bool(np.any(j_sei > 0.0)),
            })
        failed = any(
            item["nonfinite_values"]
            or item["nonpositive_migration_denominator"]
            or item["reverse_sei_growth"]
            for item in diagnostics
        )
        return {
            "status": "candidate_failure" if failed else "completed",
            "failure_reasons": [
                f"{item['domain']}: {key}"
                for item in diagnostics
                for key in (
                    "nonfinite_values",
                    "nonpositive_migration_denominator",
                    "reverse_sei_growth",
                )
                if item[key]
            ],
            "model_option": "VonKolzenberg2020",
            "formula_source": "PyBaMM 26.4.3 SEIGrowth.get_coupled_variables",
            "domains": diagnostics,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
    except Exception as exc:
        return {
            "status": "audit_failed",
            "failure_reasons": [f"{type(exc).__name__}: {exc}"],
            "model_option": "VonKolzenberg2020",
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
