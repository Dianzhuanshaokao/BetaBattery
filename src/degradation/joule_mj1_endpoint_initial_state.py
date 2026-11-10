"""Extract and project native endpoint particle fields for endpoint correction.

This module is the real-Solution side of the endpoint state mapping. It does
not build a target model, write initial conditions, or create a solved state;
those belong to ``build_endpoint_corrected_state`` in the same module in a
later task. All extraction uses PyBaMM's own state vector and mesh ordering.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
import math
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np

from degradation.joule_mj1_endpoint_state import (
    EndpointParticleFieldProjection,
    EndpointStateMappingRequest,
    project_particle_fields,
)
from degradation.joule_mj1_mscc import JouleMj1MSCCEngine
from degradation.joule_mj1_rpt import run_nominal_rpt
from degradation.joule_mj1_spatial_average import corrected_spatial_averages
from degradation.joule_mj1_state_transfer import cache_physical_state
from degradation.joule_mj1_wetted_domain import (
    ACCESSIBLE_DOMAIN_INPUT,
    SolidLithiumInventory,
)
from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary
from degradation.joule_mj1_wetted_domain_forward import (
    WettedDomainHandoff,
    evaluate_wetted_initial_state,
    extract_wetted_solid_lithium,
)


EPS_N_NAME = "Negative electrode active material volume fraction"
EPS_P_NAME = "Positive electrode active material volume fraction"
CS_N_NAME = "Negative particle concentration [mol.m-3]"
CS_P_NAME = "Positive particle concentration [mol.m-3]"


def _finite_array(value: Any, *, name: str, ndim: int) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64).copy()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array") from exc
    if array.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}-dimensional array")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    array.setflags(write=False)
    return array


def _weights(value: Any, *, name: str) -> np.ndarray:
    array = _finite_array(value, name=name, ndim=1)
    if np.any(array < 0) or float(array.sum()) <= 0:
        raise ValueError(f"{name} must be nonnegative with positive total weight")
    return array


@dataclass(frozen=True)
class NativeParticleFields:
    """Native ``(x,)`` active fractions and ``(x,r)`` solid concentrations."""

    negative_eps_s: np.ndarray
    positive_eps_s: np.ndarray
    negative_c_s_mol_m3: np.ndarray
    positive_c_s_mol_m3: np.ndarray
    negative_axial_weights: np.ndarray
    positive_axial_weights: np.ndarray
    negative_radial_weights: np.ndarray
    positive_radial_weights: np.ndarray

    def __post_init__(self) -> None:
        eps_n = _finite_array(self.negative_eps_s, name="negative_eps_s", ndim=1)
        eps_p = _finite_array(self.positive_eps_s, name="positive_eps_s", ndim=1)
        c_n = _finite_array(self.negative_c_s_mol_m3, name="negative_c_s_mol_m3", ndim=2)
        c_p = _finite_array(self.positive_c_s_mol_m3, name="positive_c_s_mol_m3", ndim=2)
        if c_n.shape[0] != eps_n.size:
            raise ValueError("negative concentration x dimension does not match eps_s")
        if c_p.shape[0] != eps_p.size:
            raise ValueError("positive concentration x dimension does not match eps_s")
        ax_n = _weights(self.negative_axial_weights, name="negative_axial_weights")
        ax_p = _weights(self.positive_axial_weights, name="positive_axial_weights")
        rad_n = _weights(self.negative_radial_weights, name="negative_radial_weights")
        rad_p = _weights(self.positive_radial_weights, name="positive_radial_weights")
        if ax_n.size != eps_n.size or ax_p.size != eps_p.size:
            raise ValueError("axial weights must match the corresponding active fraction")
        if rad_n.size != c_n.shape[1] or rad_p.size != c_p.shape[1]:
            raise ValueError("radial weights must match the corresponding concentration")
        for name, array in (
            ("negative_eps_s", eps_n),
            ("positive_eps_s", eps_p),
            ("negative_c_s_mol_m3", c_n),
            ("positive_c_s_mol_m3", c_p),
            ("negative_axial_weights", ax_n),
            ("positive_axial_weights", ax_p),
            ("negative_radial_weights", rad_n),
            ("positive_radial_weights", rad_p),
        ):
            object.__setattr__(self, name, array)


def _one_variable(model: Any, name: str) -> tuple[Any, slice]:
    matches = [
        (variable, slices)
        for variable, slices in (model.y_slices or {}).items()
        if getattr(variable, "name", None) == name
    ]
    if len(matches) != 1 or len(matches[0][1]) != 1:
        raise ValueError(f"source state must contain exactly one {name!r} slice")
    variable, slices = matches[0]
    return variable, slices[0]


def _physical_state(source_solution: Any, variable: Any, state_slice: slice) -> np.ndarray:
    source_inputs = source_solution.all_inputs[-1]
    y = np.asarray(source_solution.all_ys[-1], dtype=np.float64)
    if y.ndim == 2:
        y = y[:, -1]
    if y.ndim != 1:
        raise ValueError("source solution state vector must be one dimensional")
    raw = y[state_slice]
    scale = np.asarray(variable.scale.evaluate(inputs=source_inputs), dtype=np.float64)
    reference = np.asarray(variable.reference.evaluate(inputs=source_inputs), dtype=np.float64)
    physical = np.broadcast_to(reference, raw.shape) + np.broadcast_to(scale, raw.shape) * raw
    physical = np.asarray(physical, dtype=np.float64)
    if not np.isfinite(physical).all():
        raise ValueError(f"source state {variable.name!r} has nonfinite physical values")
    return physical


def _model_mesh(model: Any) -> Any:
    mesh = getattr(model, "mesh", None)
    if mesh is None:
        discretisation = getattr(
            getattr(model, "symbol_processor", None), "discretisation", None
        )
        mesh = getattr(discretisation, "mesh", None)
    if mesh is None:
        raise ValueError("source model has no mesh")
    return mesh


def _mesh_sizes(model: Any, electrode: str, particle: str) -> tuple[int, int]:
    mesh = _model_mesh(model)
    try:
        return int(mesh[electrode].npts), int(mesh[particle].npts)
    except (KeyError, AttributeError, TypeError) as exc:
        raise ValueError("source mesh lacks the required electrode or particle domain") from exc


def extract_native_particle_fields(
    source_solution: Any,
    *,
    target_model: Any,
    expected_var_pts: Mapping[str, int] | None = None,
) -> NativeParticleFields:
    """Read the four native particle fields without changing the source state.

    The target model may be undiscretised; only its ``options`` are compared.
    If it is already discretised, its variable-slice names and lengths must
    match the source. The source mesh provides the volume weights.
    """
    if not getattr(source_solution, "all_models", None) or not getattr(
        source_solution, "all_ys", None
    ):
        raise ValueError("a solved PyBaMM Solution with model and state is required")
    source_model = source_solution.all_models[-1]
    if getattr(source_model, "y_slices", None) is None:
        raise ValueError("source model has no state slices")
    source_options = dict(getattr(source_model, "options", {}) or {})
    target_options = dict(getattr(target_model, "options", {}) or {})
    if source_options != target_options:
        raise ValueError("source and target model options differ")
    target_slices = getattr(target_model, "y_slices", None)
    if target_slices is not None:
        source_names = {getattr(v, "name", None) for v in source_model.y_slices}
        target_names = {getattr(v, "name", None) for v in target_slices}
        if source_names != target_names:
            raise ValueError("source and target state variable names differ")
        for source_var, source_slices in source_model.y_slices.items():
            target_var = next(
                (v for v in target_slices if getattr(v, "name", None) == source_var.name),
                None,
            )
            if target_var is None or len(target_slices[target_var]) != len(source_slices):
                raise ValueError("source and target state slice layouts differ")

    eps_n_var, eps_n_slice = _one_variable(source_model, EPS_N_NAME)
    eps_p_var, eps_p_slice = _one_variable(source_model, EPS_P_NAME)
    cs_n_var, cs_n_slice = _one_variable(source_model, CS_N_NAME)
    cs_p_var, cs_p_slice = _one_variable(source_model, CS_P_NAME)

    n_x_n, n_r_n = _mesh_sizes(source_model, "negative electrode", "negative particle")
    n_x_p, n_r_p = _mesh_sizes(source_model, "positive electrode", "positive particle")
    if expected_var_pts is not None:
        if not isinstance(expected_var_pts, Mapping):
            raise TypeError("expected_var_pts must be a mapping")
        for key, actual in (
            ("x_n", n_x_n),
            ("x_p", n_x_p),
            ("r_n", n_r_n),
            ("r_p", n_r_p),
        ):
            if key in expected_var_pts and int(expected_var_pts[key]) != actual:
                raise ValueError(
                    f"source mesh {key} does not match expected var_pts[{key}]"
                )

    eps_n = _physical_state(source_solution, eps_n_var, eps_n_slice)
    eps_p = _physical_state(source_solution, eps_p_var, eps_p_slice)
    cs_n = _physical_state(source_solution, cs_n_var, cs_n_slice)
    cs_p = _physical_state(source_solution, cs_p_var, cs_p_slice)
    if eps_n.size != n_x_n or eps_p.size != n_x_p:
        raise ValueError("source active-fraction state size does not match the electrode mesh")
    if cs_n.size != n_x_n * n_r_n or cs_p.size != n_x_p * n_r_p:
        raise ValueError("source concentration state size does not match the particle mesh")

    mesh = _model_mesh(source_model)
    return NativeParticleFields(
        negative_eps_s=eps_n,
        positive_eps_s=eps_p,
        negative_c_s_mol_m3=cs_n.reshape((n_x_n, n_r_n), order="C"),
        positive_c_s_mol_m3=cs_p.reshape((n_x_p, n_r_p), order="C"),
        negative_axial_weights=np.asarray(mesh["negative electrode"].d_edges, dtype=np.float64),
        positive_axial_weights=np.asarray(mesh["positive electrode"].d_edges, dtype=np.float64),
        negative_radial_weights=np.diff(
            np.asarray(mesh["negative particle"].edges, dtype=np.float64) ** 3
        ),
        positive_radial_weights=np.diff(
            np.asarray(mesh["positive particle"].edges, dtype=np.float64) ** 3
        ),
    )


def _project_one(
    *,
    eps_s_native: np.ndarray,
    c_s_native: np.ndarray,
    axial_weights: np.ndarray,
    radial_weights: np.ndarray,
    eps_s_target: Any,
    theta_target: Any,
    geometry: Mapping[str, Any],
) -> EndpointParticleFieldProjection:
    required = (
        "c_s_max_mol_m3",
        "eps_s_upper",
        "geometric_area_m2",
        "accessible_fraction",
        "electrode_thickness_m",
        "particle_radius_m",
    )
    missing = [name for name in required if name not in geometry]
    if missing:
        raise ValueError(f"endpoint geometry is missing keys: {missing}")
    return project_particle_fields(
        eps_s_native,
        c_s_native,
        axial_volume_weights=axial_weights,
        radial_volume_weights=radial_weights,
        eps_s_target=eps_s_target,
        theta_target=theta_target,
        c_s_max_mol_m3=geometry["c_s_max_mol_m3"],
        eps_s_upper=geometry["eps_s_upper"],
        geometric_area_m2=geometry["geometric_area_m2"],
        accessible_fraction=geometry["accessible_fraction"],
        electrode_thickness_m=geometry["electrode_thickness_m"],
        particle_radius_m=geometry["particle_radius_m"],
    )


def project_native_particle_fields(
    native: NativeParticleFields,
    request: EndpointStateMappingRequest,
    *,
    negative_geometry: Mapping[str, Any],
    positive_geometry: Mapping[str, Any],
) -> tuple[EndpointParticleFieldProjection, EndpointParticleFieldProjection]:
    """Apply the registered projection to both electrodes' native fields."""
    if not isinstance(native, NativeParticleFields):
        raise TypeError("native must be NativeParticleFields")
    values = getattr(request, "physical_parameters_by_name", None)
    if not isinstance(values, Mapping):
        raise TypeError("request must expose physical_parameters_by_name")
    for name in ("eps_s_n", "eps_s_p", "theta_n_init", "theta_p_init"):
        if name not in values:
            raise ValueError(f"request physical parameters lack {name!r}")
    negative = _project_one(
        eps_s_native=native.negative_eps_s,
        c_s_native=native.negative_c_s_mol_m3,
        axial_weights=native.negative_axial_weights,
        radial_weights=native.negative_radial_weights,
        eps_s_target=values["eps_s_n"],
        theta_target=values["theta_n_init"],
        geometry=negative_geometry,
    )
    positive = _project_one(
        eps_s_native=native.positive_eps_s,
        c_s_native=native.positive_c_s_mol_m3,
        axial_weights=native.positive_axial_weights,
        radial_weights=native.positive_radial_weights,
        eps_s_target=values["eps_s_p"],
        theta_target=values["theta_p_init"],
        geometry=positive_geometry,
    )
    return negative, positive


@dataclass(frozen=True)
class EndpointCorrectedState:
    """Correction payload with a real t=0 native Solution.

    The two projections are array-only records; the Solution is the actual
    corrected native state. Its provenance distinguishes it from a thermal
    continuation and from a solved RPT batch.
    """

    solution: Any = field(repr=False, compare=False)
    mapping: tuple[EndpointParticleFieldProjection, EndpointParticleFieldProjection] = field(
        repr=False, compare=False
    )
    inventories_before: Mapping[str, float]
    inventories_after: Mapping[str, float]
    delta_particle_lithium_mol: float
    provenance: Mapping[str, Any]
    state_kind: ClassVar[str] = "explicit_endpoint_state_correction"

    def __post_init__(self) -> None:
        if self.solution is None:
            raise ValueError("corrected endpoint state requires a native Solution")
        if not isinstance(self.mapping, tuple) or len(self.mapping) != 2:
            raise ValueError("corrected endpoint state requires both electrode projections")
        for name in ("inventories_before", "inventories_after"):
            values = getattr(self, name)
            if not isinstance(values, Mapping):
                raise TypeError(f"{name} must be a mapping")
            for key, value in values.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(
                    float(value)
                ):
                    raise ValueError(f"{name}[{key!r}] must be finite")
            object.__setattr__(self, name, MappingProxyType(dict(values)))
        if isinstance(self.delta_particle_lithium_mol, bool) or not math.isfinite(
            float(self.delta_particle_lithium_mol)
        ):
            raise ValueError("delta_particle_lithium_mol must be finite")
        object.__setattr__(
            self, "delta_particle_lithium_mol", float(self.delta_particle_lithium_mol)
        )
        if not isinstance(self.provenance, Mapping):
            raise TypeError("provenance must be a mapping")
        object.__setattr__(self, "provenance", MappingProxyType(deepcopy(dict(self.provenance))))


def _find_initial_condition(target_model: Any, name: str) -> Any:
    matches = [
        variable
        for variable in target_model.initial_conditions
        if getattr(variable, "name", None) == name
    ]
    if len(matches) != 1:
        raise ValueError(f"target model must expose exactly one {name!r} initial condition")
    return matches[0]


def write_particle_initial_conditions(
    target_model: Any,
    negative: Any,
    positive: Any,
) -> None:
    """Replace only the four corrected particle/active-material ICs."""
    import pybamm

    entries = (
        (EPS_N_NAME, negative.eps_s_after, False),
        (EPS_P_NAME, positive.eps_s_after, False),
        (CS_N_NAME, negative.c_s_after_mol_m3, True),
        (CS_P_NAME, positive.c_s_after_mol_m3, True),
    )
    resolved = []
    for name, values, is_concentration in entries:
        variable = _find_initial_condition(target_model, name)
        array = np.asarray(values, dtype=np.float64)
        if not np.isfinite(array).all():
            raise ValueError(f"{name} corrected initial condition is nonfinite")
        flat = array.reshape(-1, 1, order="C")
        resolved.append((variable, pybamm.Vector(flat)))
    for variable, expression in resolved:
        target_model.initial_conditions[variable] = expression


def build_consistent_endpoint_solution(
    target_model: Any,
    *,
    parameter_values: Any,
    solver: Any,
    var_pts: Mapping[str, int],
    inputs: Mapping[str, Any],
    simulation_factory: Any = None,
    solution_factory: Any = None,
) -> Any:
    """Build a t=0 Solution whose algebraic state is IDAKLU-consistent."""
    import pybamm

    simulation_factory = pybamm.Simulation if simulation_factory is None else simulation_factory
    solution_factory = pybamm.Solution if solution_factory is None else solution_factory
    simulation = simulation_factory(
        target_model, parameter_values=parameter_values, solver=solver, var_pts=var_pts
    )
    built_model = simulation.build()
    if built_model is None:
        built_model = getattr(simulation, "built_model", None)
    if built_model is None:
        raise ValueError("simulation build did not produce a discretised model")
    if hasattr(solver, "root_method") and getattr(solver, "root_method") is None:
        raise ValueError("consistent initial-state calculation requires a root method")
    solver.set_up(built_model, inputs=dict(inputs))
    states = solver.calculate_consistent_state(built_model, 0.0, [dict(inputs)])
    if not states:
        raise ValueError("consistent initial-state calculation returned no state")
    y0 = np.asarray(states[0], dtype=np.float64)
    if y0.ndim == 1:
        y0 = y0[:, None]
    if y0.ndim != 2 or not np.isfinite(y0).all():
        raise ValueError("consistent initial state must be finite and two dimensional")
    expected_size = getattr(built_model, "len_rhs_and_alg", None)
    if expected_size is not None and y0.size != int(expected_size):
        raise ValueError("consistent initial state size does not match the model state count")
    solution = solution_factory(
        [np.array([0.0])],
        [y0],
        [built_model],
        dict(inputs),
        check_solution=False,
    )
    cache_physical_state(solution)
    return solution


def _last_scalar(solution: Any, name: str) -> float:
    values = np.asarray(solution[name].entries, dtype=np.float64).reshape(-1)
    if not values.size or not np.isfinite(values).all():
        raise ValueError(f"native solution variable {name!r} is missing or nonfinite")
    return float(values[-1])


def _parameter_scalar(parameter_values: Any, name: str) -> float:
    try:
        value = parameter_values[name]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"endpoint model parameters lack {name!r}") from exc
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"endpoint model parameter {name!r} must be a scalar")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"endpoint model parameter {name!r} must be finite")
    return value


def build_endpoint_corrected_state(
    request: EndpointStateMappingRequest,
    *,
    forward: Any,
    accessible_fraction: float,
    inputs: Mapping[str, Any] | None = None,
    seven_d_role: str | None = None,
) -> EndpointCorrectedState:
    """Map one native full-charge endpoint into a consistent corrected state."""
    if not isinstance(request, EndpointStateMappingRequest):
        raise TypeError("request must be an EndpointStateMappingRequest")
    source = request.native_context.native_solution
    if not getattr(source, "all_models", None) or not getattr(source, "all_ys", None):
        raise ValueError("native endpoint context does not contain a solved Solution")
    source_provenance = request.native_context.source_state_provenance
    source_material = source_provenance.get("material_volume_porosity_candidate", False)
    if type(source_material) is not bool:
        raise ValueError("source material-volume porosity identity must be a bool")
    target_material = getattr(forward, "material_volume_porosity_candidate", False)
    if target_material is not source_material:
        raise ValueError(
            "source and target material_volume_porosity_candidate identities must match"
        )
    source_positive = source_provenance.get("positive_current_candidate")
    if source_positive is not None:
        if type(source_positive) is not bool:
            raise ValueError("source positive-current candidate identity must be a bool")
        if source_positive is not bool(getattr(forward, "positive_current_candidate", False)):
            raise ValueError(
                "source and target positive_current_candidate identities must match"
            )
    source_inputs = source.all_inputs[-1]
    if isinstance(source_inputs, Mapping) and ACCESSIBLE_DOMAIN_INPUT in source_inputs:
        raw_fraction = source_inputs[ACCESSIBLE_DOMAIN_INPUT]
        source_fraction = float(raw_fraction.item() if hasattr(raw_fraction, "item") else raw_fraction)
        if not math.isclose(source_fraction, float(accessible_fraction), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("source accessible-domain fraction differs from the requested fraction")
    elif not math.isclose(float(accessible_fraction), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("an original full-domain source must use accessible_fraction=1")

    native = extract_native_particle_fields(
        source,
        target_model=forward.model,
        expected_var_pts=forward.var_pts,
    )
    parameter_values = forward.parameter_values
    negative_geometry = {
        "c_s_max_mol_m3": _parameter_scalar(
            parameter_values, "Maximum concentration in negative electrode [mol.m-3]"
        ),
        "eps_s_upper": 1.0 - _parameter_scalar(parameter_values, "Negative electrode porosity"),
        "geometric_area_m2": _parameter_scalar(
            parameter_values, "Electrode height [m]"
        ) * _parameter_scalar(parameter_values, "Electrode width [m]"),
        "accessible_fraction": float(accessible_fraction),
        "electrode_thickness_m": _parameter_scalar(parameter_values, "Negative electrode thickness [m]"),
        "particle_radius_m": _parameter_scalar(parameter_values, "Negative particle radius [m]"),
    }
    positive_geometry = {
        "c_s_max_mol_m3": _parameter_scalar(
            parameter_values, "Maximum concentration in positive electrode [mol.m-3]"
        ),
        "eps_s_upper": 1.0 - _parameter_scalar(parameter_values, "Positive electrode porosity"),
        "geometric_area_m2": _parameter_scalar(
            parameter_values, "Electrode height [m]"
        ) * _parameter_scalar(parameter_values, "Electrode width [m]"),
        "accessible_fraction": float(accessible_fraction),
        "electrode_thickness_m": _parameter_scalar(parameter_values, "Positive electrode thickness [m]"),
        "particle_radius_m": _parameter_scalar(parameter_values, "Positive particle radius [m]"),
    }
    negative, positive = project_native_particle_fields(
        native,
        request,
        negative_geometry=negative_geometry,
        positive_geometry=positive_geometry,
    )

    target_model = forward.model
    cache_physical_state(source.last_state)
    target_model.set_initial_conditions_from(
        source.last_state,
        inputs={ACCESSIBLE_DOMAIN_INPUT: float(accessible_fraction)},
    )
    write_particle_initial_conditions(target_model, negative, positive)
    solution_inputs = {ACCESSIBLE_DOMAIN_INPUT: float(accessible_fraction)}
    if inputs:
        solution_inputs.update(dict(inputs))
    solution = build_consistent_endpoint_solution(
        target_model,
        parameter_values=parameter_values,
        solver=forward.solver,
        var_pts=forward.var_pts,
        inputs=solution_inputs,
    )

    before = asdict(
        extract_wetted_solid_lithium(source.last_state, lithium_per_sei_mole=2.0)
    )
    before["electrolyte_lithium_mol"] = _last_scalar(
        source.last_state, "Total lithium in electrolyte [mol]"
    )
    after = asdict(extract_wetted_solid_lithium(solution, lithium_per_sei_mole=2.0))
    after["electrolyte_lithium_mol"] = _last_scalar(
        solution, "Total lithium in electrolyte [mol]"
    )
    delta = (
        after["negative_particles_mol"]
        + after["positive_particles_mol"]
        - before["negative_particles_mol"]
        - before["positive_particles_mol"]
    )
    context = request.native_context
    from degradation.li2025_7d_parameters import decode_li2025_7d

    provenance = {
        "cell_id": context.cell_id,
        "rpt_cycle": context.rpt_cycle,
        "completed_event": context.source_phase,
        "state_kind": "explicit_endpoint_state_correction",
        "source": "joule_mj1_endpoint_initial_state.build_endpoint_corrected_state",
        "source_state_kind": context.source_status,
        "material_volume_porosity_candidate": source_material,
        "positive_current_candidate": source_positive,
        "mapping_name": "endpoint_constant_offset_particle_projection",
        "sampling_parameter_names": list(request.sampling_parameter_names),
        "sampling_coordinates_11d": list(request.sampling_coordinates_11d),
        "physical_parameters_by_name": dict(request.physical_parameters_by_name),
        "seven_d_log10_values": list(context.seven_d_log10_values),
        "seven_d_physical_values": dict(decode_li2025_7d(context.seven_d_log10_values)),
        "seven_d_role": seven_d_role,
        "sei_reference_thickness_m": context.sei_reference_thickness_m,
        "source_model_time_s": context.model_time_s,
        "source_model_identity": {
            "state_kind": context.source_status,
            "completed_event": context.source_phase,
            "material_volume_porosity_candidate": source_material,
            "positive_current_candidate": source_positive,
        },
        "mechanical_lam_increment_mol": context.mechanical_lam_increment_mol,
        "mechanical_lam_status": "source_checkpoint_scalar_not_reidentified",
        "delta_particle_lithium_mol": delta,
        "inventories_before": before,
        "inventories_after": after,
        "parameter_truth_available": False,
    }
    return EndpointCorrectedState(
        solution=solution,
        mapping=(negative, positive),
        inventories_before=before,
        inventories_after=after,
        delta_particle_lithium_mol=delta,
        provenance=provenance,
    )


_ENDPOINT_EXPLICIT_RPT_KEYS = frozenset(
    {
        "rpt_cycle",
        "reference",
        "starting_solution",
        "starting_state_provenance",
        "anchor_at_0p1c_discharge",
    }
)
_ENDPOINT_EXPLICIT_ENGINE_KEYS = frozenset(
    {
        "native_state",
        "boundary",
        "mechanical_lam_increment_mol",
        "pending_handoff",
        "zero_anchor_discharge_capacity_ah",
        "model_time_s",
        "state_provenance",
    }
)


def _endpoint_qv_diagnostic(steps: Any, observation_qv: Any) -> dict[str, Any]:
    try:
        from calibration.joule_mj1_7d_interval import resample_qv
        from calibration.joule_mj1_7d_interval_dataset import (
            concatenate_cc_cv_discharge_steps,
        )

        capacity, voltage, _ = concatenate_cc_cv_discharge_steps(steps)
        capacity = np.asarray(capacity, dtype=np.float64) - float(capacity[0])
        if capacity[-1] <= 0:
            raise ValueError("endpoint Q-V diagnostic has no positive capacity")
        voltage_grid = resample_qv(capacity, voltage, points=100)
        q_grid = np.linspace(0.0, float(capacity[-1]), 100) / 3.5
        model = np.column_stack((q_grid, (voltage_grid - 2.5) / 1.7))
        observed = np.asarray(observation_qv, dtype=np.float64)
        rmse = float(np.sqrt(np.mean((model - observed) ** 2)))
        return {
            "status": "completed",
            "model_capacity_ah": float(capacity[-1]),
            "encoded_qv_rmse": rmse,
            "model_encoded_qv": model.tolist(),
            "observed_encoded_qv": observed.tolist(),
            "passes_curve_criteria": False,
            "note": "diagnostic_not_acceptance",
        }
    except Exception as exc:
        return {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)}


def run_endpoint_rpt_and_prepare(
    request: EndpointStateMappingRequest,
    *,
    forward: Any,
    accessible_fraction: float,
    reference: Mapping[str, Any],
    rpt_run_kwargs: Mapping[str, Any],
    engine_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Correct one RPT200 full-charge state, run the tail, and build the engine.

    The caller supplies the target forward and all numerical inputs. This
    function does not retry, replace candidates, or treat the Q-V diagnostic
    as acceptance.
    """
    candidate = engine_kwargs.get("candidate")
    corrected = build_endpoint_corrected_state(
        request,
        forward=forward,
        accessible_fraction=accessible_fraction,
        seven_d_role=getattr(candidate, "seven_d_role", None),
    )
    duplicates = sorted(set(rpt_run_kwargs) & _ENDPOINT_EXPLICIT_RPT_KEYS)
    if duplicates:
        raise ValueError(f"rpt_run_kwargs may not override explicit keys: {duplicates}")
    rpt_kwargs = dict(rpt_run_kwargs)
    corrected_handoff_delta = None
    handoff = rpt_kwargs.get("handoff")
    if handoff is not None:
        if not isinstance(handoff, WettedDomainHandoff):
            raise TypeError("rpt_run_kwargs['handoff'] must be a WettedDomainHandoff")
        with corrected_spatial_averages():
            audit = evaluate_wetted_initial_state(
                forward.model,
                forward.parameter_values,
                forward.solver,
                forward.var_pts,
                fraction=float(accessible_fraction),
            )
        source_solid = handoff.target_solid_lithium
        audit_solid = audit["solid_lithium_mol"]
        corrected_solid = SolidLithiumInventory(
            negative_particles_mol=float(audit_solid["negative_particles_mol"]),
            positive_particles_mol=float(audit_solid["positive_particles_mol"]),
            planar_sei_mol=source_solid.planar_sei_mol,
            crack_sei_mol=source_solid.crack_sei_mol,
            plated_mol=source_solid.plated_mol,
            dead_mol=source_solid.dead_mol,
        )
        corrected_handoff_delta = {
            name: float(getattr(corrected_solid, name) - getattr(source_solid, name))
            for name in (
                "negative_particles_mol",
                "positive_particles_mol",
                "planar_sei_mol",
                "crack_sei_mol",
                "plated_mol",
                "dead_mol",
            )
        }
        corrected_liquid = float(audit["electrolyte_lithium_mol"])
        corrected_pore = float(audit["accessible_pore_volume_m3"])
        corrected_handoff_delta["electrolyte_lithium_mol"] = (
            corrected_liquid - handoff.target_liquid_lithium_mol
        )
        corrected_handoff_delta["pore_volume_m3"] = (
            corrected_pore - handoff.target_pore_volume_m3
        )
        boundary = rpt_kwargs.get("boundary")
        if not isinstance(boundary, AccessibleDomainBoundary):
            raise TypeError("rpt_run_kwargs['boundary'] must be an AccessibleDomainBoundary")
        corrected_local = replace(
            boundary.local,
            pore_volume_m3=corrected_pore,
            jelly_roll_liquid_volume_m3=corrected_pore,
            jelly_roll_lithium_mol=corrected_liquid,
        )
        rpt_kwargs["boundary"] = replace(boundary, local=corrected_local)
        rpt_kwargs["handoff"] = WettedDomainHandoff(
            source_fraction=handoff.source_fraction,
            target_fraction=handoff.target_fraction,
            source_liquid_lithium_mol=corrected_liquid,
            target_liquid_lithium_mol=corrected_liquid,
            target_pore_volume_m3=corrected_pore,
            target_solid_lithium=corrected_solid,
        )
    rpt_kwargs.update(
        rpt_cycle=200,
        reference=reference,
        starting_solution=corrected.solution,
        starting_state_provenance=corrected.provenance,
        anchor_at_0p1c_discharge=True,
    )
    rpt = run_nominal_rpt(**rpt_kwargs)
    if rpt.get("status") != "completed":
        return {
            "status": "rpt_failed",
            "failure_message": rpt.get("failure_message"),
            "rpt": rpt,
            "corrected": corrected,
            "corrected_handoff_delta": corrected_handoff_delta,
        }
    try:
        anchor = float(
            rpt["batches"][0]["forward"]["step_results"][-1]["discharge_capacity_ah"][-1]
        )
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError("RPT endpoint tail has no finite 0.1C discharge anchor") from exc
    if not math.isfinite(anchor):
        raise ValueError("RPT endpoint tail has no finite 0.1C discharge anchor")
    model_time_s = float(corrected.provenance["source_model_time_s"]) + float(
        rpt.get("completed_model_time_s", 0.0)
    )
    duplicates = sorted(set(engine_kwargs) & _ENDPOINT_EXPLICIT_ENGINE_KEYS)
    if duplicates:
        raise ValueError(f"engine_kwargs may not override explicit keys: {duplicates}")
    engine = JouleMj1MSCCEngine.from_rpt_endpoint(
        native_state=rpt["continuation_solution"],
        boundary=rpt["final_boundary"],
        mechanical_lam_increment_mol=rpt["mechanical_lam_increment_mol"],
        pending_handoff=rpt["final_handoff"],
        zero_anchor_discharge_capacity_ah=anchor,
        model_time_s=model_time_s,
        state_provenance=rpt["continuation_state_provenance"],
        **dict(engine_kwargs),
    )
    qv_diagnostic = _endpoint_qv_diagnostic(
        rpt["batches"][0]["forward"]["step_results"], request.observation_qv
    )
    return {
        "status": "completed",
        "corrected": corrected,
        "rpt": rpt,
        "engine": engine,
        "anchor": anchor,
        "model_time_s": model_time_s,
        "qv_diagnostic": qv_diagnostic,
        "corrected_handoff_delta": corrected_handoff_delta,
    }
