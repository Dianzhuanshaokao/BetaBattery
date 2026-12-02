"""Extract and project native endpoint particle fields for endpoint correction.

This module is the real-Solution side of the endpoint state mapping. It does
not build a target model, write initial conditions, or create a solved state;
those belong to ``build_endpoint_corrected_state`` in the same module in a
later task. All extraction uses PyBaMM's own state vector and mesh ordering.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, replace
import math
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np

from mscc_simulation.endpoint_state import (
    EndpointParticleFieldProjection,
    EndpointStateMappingRequest,
    project_particle_fields,
)
from mscc_simulation.mscc_engine import JouleMj1MSCCEngine
from mscc_simulation.rpt_protocol import run_nominal_rpt
from mscc_simulation.spatial_average import corrected_spatial_averages
from mscc_simulation.state_transfer import cache_physical_state
from mscc_simulation.wetted_domain import (
    ACCESSIBLE_DOMAIN_INPUT,
    SolidLithiumInventory,
    initialise_wetted_domain_from_state,
)
from mscc_simulation.wetted_domain_boundary import AccessibleDomainBoundary
from mscc_simulation.wetted_domain_forward import (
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
    corrected native state. ``inventories_before`` keeps the raw-source
    snapshot used by the fixed native-condition feature contract. The accepted
    handoff target and candidate projection baseline are recorded separately
    in provenance.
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
    with corrected_spatial_averages():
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


def rebuild_endpoint_candidate_target_state(
    boundary: AccessibleDomainBoundary,
    handoff: WettedDomainHandoff,
    *,
    accessible_fraction: float,
    audit: Mapping[str, Any],
) -> tuple[WettedDomainHandoff, AccessibleDomainBoundary, dict[str, float], dict[str, Any]]:
    """Rebind candidate inventories at the already-applied handoff target.

    The original source-to-target handoff is retained as separate evidence.
    The returned handoff is identity on the target domain because the endpoint
    initial-state builder has already applied the checkpoint handoff before
    projection.
    """
    if not isinstance(boundary, AccessibleDomainBoundary):
        raise TypeError("endpoint target boundary must be an AccessibleDomainBoundary")
    if not isinstance(handoff, WettedDomainHandoff):
        raise TypeError("endpoint source handoff must be a WettedDomainHandoff")
    target_fraction = float(accessible_fraction)
    if not math.isclose(
        boundary.accessible_fraction, handoff.target_fraction, rel_tol=0.0, abs_tol=1e-12
    ) or not math.isclose(
        target_fraction, boundary.accessible_fraction, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError("endpoint target fraction differs from the accepted boundary/handoff")

    audit_solid = audit["solid_lithium_mol"]
    target_solid = handoff.target_solid_lithium
    candidate_solid = SolidLithiumInventory(
        negative_particles_mol=float(audit_solid["negative_particles_mol"]),
        positive_particles_mol=float(audit_solid["positive_particles_mol"]),
        planar_sei_mol=target_solid.planar_sei_mol,
        crack_sei_mol=target_solid.crack_sei_mol,
        plated_mol=target_solid.plated_mol,
        dead_mol=target_solid.dead_mol,
    )
    candidate_liquid = float(audit["electrolyte_lithium_mol"])
    candidate_pore = float(audit["accessible_pore_volume_m3"])
    if not math.isfinite(candidate_liquid) or candidate_liquid <= 0.0:
        raise ValueError("candidate electrolyte lithium must be finite and positive")
    if not math.isfinite(candidate_pore) or candidate_pore <= 0.0:
        raise ValueError("candidate accessible pore volume must be finite and positive")

    candidate_projection_delta = {
        name: float(getattr(candidate_solid, name) - getattr(target_solid, name))
        for name in (
            "negative_particles_mol",
            "positive_particles_mol",
            "planar_sei_mol",
            "crack_sei_mol",
            "plated_mol",
            "dead_mol",
        )
    }
    candidate_projection_delta["electrolyte_lithium_mol"] = (
        candidate_liquid - float(handoff.target_liquid_lithium_mol)
    )
    candidate_projection_delta["pore_volume_m3"] = (
        candidate_pore - float(handoff.target_pore_volume_m3)
    )

    target_boundary_state = {
        "accessible_fraction": float(boundary.accessible_fraction),
        "dry_pore_volume_m3": float(boundary.dry_pore_volume_m3),
        "local": asdict(boundary.local),
        "dry_solid_increment": asdict(boundary.dry_solid_increment),
    }
    accepted_handoff = {
        "source_fraction": float(handoff.source_fraction),
        "target_fraction": float(handoff.target_fraction),
        "source_liquid_lithium_mol": float(handoff.source_liquid_lithium_mol),
        "target_liquid_lithium_mol": float(handoff.target_liquid_lithium_mol),
        "target_pore_volume_m3": float(handoff.target_pore_volume_m3),
        "target_solid_lithium": asdict(handoff.target_solid_lithium),
        "target_boundary": target_boundary_state,
    }
    candidate_boundary = replace(
        boundary,
        local=replace(
            boundary.local,
            pore_volume_m3=candidate_pore,
            jelly_roll_liquid_volume_m3=candidate_pore,
            jelly_roll_lithium_mol=candidate_liquid,
        ),
    )
    identity_handoff = WettedDomainHandoff(
        source_fraction=target_fraction,
        target_fraction=target_fraction,
        source_liquid_lithium_mol=candidate_liquid,
        target_liquid_lithium_mol=candidate_liquid,
        target_pore_volume_m3=candidate_pore,
        target_solid_lithium=candidate_solid,
    )
    return identity_handoff, candidate_boundary, candidate_projection_delta, accepted_handoff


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
    """Apply accepted endpoint handoff, then project and initialize one candidate."""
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
    context = request.native_context
    handoff = context.pending_handoff
    boundary = context.boundary
    if not isinstance(handoff, WettedDomainHandoff):
        raise TypeError("native endpoint context must carry an explicit pending handoff")
    if not isinstance(boundary, AccessibleDomainBoundary):
        raise TypeError("native endpoint context must carry an explicit accessible boundary")
    if not math.isclose(
        boundary.accessible_fraction, handoff.target_fraction, rel_tol=0.0, abs_tol=1e-12
    ) or not math.isclose(
        float(accessible_fraction), boundary.accessible_fraction, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError("requested endpoint fraction differs from accepted boundary/handoff target")
    if inputs is not None and ACCESSIBLE_DOMAIN_INPUT in inputs:
        override = inputs[ACCESSIBLE_DOMAIN_INPUT]
        if isinstance(override, (bool, np.bool_)):
            raise ValueError(
                "corrected-state accessible-domain input conflicts with accepted handoff target"
            )
        try:
            override_fraction = float(override.item() if hasattr(override, "item") else override)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "corrected-state accessible-domain input conflicts with accepted handoff target"
            ) from exc
        if not math.isfinite(override_fraction) or not math.isclose(
            override_fraction, float(accessible_fraction), rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(
                "corrected-state accessible-domain input conflicts with accepted handoff target"
            )

    source_inputs = source.all_inputs[-1]
    if isinstance(source_inputs, Mapping) and ACCESSIBLE_DOMAIN_INPUT in source_inputs:
        raw_fraction = source_inputs[ACCESSIBLE_DOMAIN_INPUT]
        source_fraction = float(raw_fraction.item() if hasattr(raw_fraction, "item") else raw_fraction)
        if not math.isclose(source_fraction, handoff.source_fraction, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("source accessible-domain fraction differs from pending handoff source")
    elif not math.isclose(handoff.source_fraction, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("an original full-domain source must use pending handoff source fraction 1")

    target_model = forward.model
    cache_physical_state(source.last_state)
    domain_initialisation = initialise_wetted_domain_from_state(
        target_model,
        source.last_state,
        fraction_before=handoff.source_fraction,
        fraction_after=handoff.target_fraction,
        liquid_lithium_before_mol=handoff.source_liquid_lithium_mol,
        liquid_lithium_after_mol=handoff.target_liquid_lithium_mol,
    )
    native = extract_native_particle_fields(
        source,
        target_model=target_model,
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

    write_particle_initial_conditions(target_model, negative, positive)
    solution_inputs = {} if inputs is None else dict(inputs)
    solution_inputs[ACCESSIBLE_DOMAIN_INPUT] = float(accessible_fraction)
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
    target_inventories = asdict(handoff.target_solid_lithium)
    target_inventories["electrolyte_lithium_mol"] = float(
        handoff.target_liquid_lithium_mol
    )
    target_inventories["accessible_pore_volume_m3"] = float(
        handoff.target_pore_volume_m3
    )
    source_to_handoff_delta = {
        name: float(target_inventories[name] - before[name])
        for name in target_inventories
        if name in before
    }
    source_to_handoff_delta["accessible_fraction"] = float(
        handoff.target_fraction - handoff.source_fraction
    )
    candidate_projection_delta = {
        name: float(after[name] - target_inventories[name])
        for name in after
        if name in target_inventories
    }
    delta = (
        after["negative_particles_mol"]
        + after["positive_particles_mol"]
        - float(handoff.target_solid_lithium.negative_particles_mol)
        - float(handoff.target_solid_lithium.positive_particles_mol)
    )
    from identification_7d.prior import decode_li2025_7d

    provenance = {
        "cell_id": context.cell_id,
        "rpt_cycle": context.rpt_cycle,
        "initialization_semantics": "accepted_handoff_then_particle_projection",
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
        "domain_initialisation": dict(domain_initialisation),
        "accepted_handoff": {
            "source_fraction": float(handoff.source_fraction),
            "target_fraction": float(handoff.target_fraction),
            "source_liquid_lithium_mol": float(handoff.source_liquid_lithium_mol),
            "target_liquid_lithium_mol": float(handoff.target_liquid_lithium_mol),
            "target_pore_volume_m3": float(handoff.target_pore_volume_m3),
            "target_solid_lithium": asdict(handoff.target_solid_lithium),
            "target_boundary": {
                "accessible_fraction": float(boundary.accessible_fraction),
                "dry_pore_volume_m3": float(boundary.dry_pore_volume_m3),
                "local": asdict(boundary.local),
                "dry_solid_increment": asdict(boundary.dry_solid_increment),
            },
        },
        "inventories_after_handoff_before_projection": dict(target_inventories),
        "source_to_handoff_delta": source_to_handoff_delta,
        "candidate_projection_delta": candidate_projection_delta,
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


def compute_0p1c_qv_summary(
    steps: Any,
    observation_qv: Any | None = None,
) -> dict[str, Any]:
    """Extract normalized 0.1C capacity and 100-point Q-V summary from discharge steps."""
    try:
        from data_processing.mj1_raw_qv import (
            concatenate_cc_cv_discharge_steps,
            resample_qv,
        )

        capacity, voltage, _ = concatenate_cc_cv_discharge_steps(steps)
        capacity = np.asarray(capacity, dtype=np.float64) - float(capacity[0])
        if capacity[-1] <= 0:
            raise ValueError("endpoint Q-V diagnostic has no positive capacity")
        voltage_grid = resample_qv(capacity, voltage, points=100)
        q_grid = np.linspace(0.0, float(capacity[-1]), 100) / 3.5
        model = np.column_stack((q_grid, (voltage_grid - 2.5) / 1.7))
        rmse: float | None = None
        observed_list: list[list[float]] | None = None
        if observation_qv is not None:
            observed = np.asarray(observation_qv, dtype=np.float64)
            rmse = float(np.sqrt(np.mean((model - observed) ** 2)))
            observed_list = observed.tolist()
        return {
            "status": "completed",
            "model_capacity_ah": float(capacity[-1]),
            "encoded_qv_rmse": rmse,
            "model_encoded_qv": model.tolist(),
            "observed_encoded_qv": observed_list,
            "passes_curve_criteria": False,
            "note": "diagnostic_not_acceptance",
        }
    except Exception as exc:
        return {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)}


def _endpoint_qv_diagnostic(steps: Any, observation_qv: Any) -> dict[str, Any]:
    return compute_0p1c_qv_summary(steps, observation_qv)


def _rebind_engine_handoff_to_candidate(
    boundary: AccessibleDomainBoundary,
    handoff: WettedDomainHandoff,
    *,
    candidate_forward: Any,
    source_solution: Any,
) -> tuple[AccessibleDomainBoundary, WettedDomainHandoff, dict[str, Any]]:
    """Map the completed native RPT state into the MSCC 7D candidate domain."""
    if not isinstance(boundary, AccessibleDomainBoundary):
        raise TypeError("candidate engine boundary must be an AccessibleDomainBoundary")
    if not isinstance(handoff, WettedDomainHandoff):
        raise TypeError("candidate engine handoff must be a WettedDomainHandoff")
    domain_initialisation = initialise_wetted_domain_from_state(
        candidate_forward.model,
        source_solution,
        fraction_before=float(handoff.source_fraction),
        fraction_after=float(handoff.target_fraction),
        liquid_lithium_before_mol=float(handoff.source_liquid_lithium_mol),
        liquid_lithium_after_mol=float(handoff.target_liquid_lithium_mol),
    )
    with corrected_spatial_averages():
        audit = evaluate_wetted_initial_state(
            candidate_forward.model,
            candidate_forward.parameter_values,
            candidate_forward.solver,
            candidate_forward.var_pts,
            fraction=float(handoff.target_fraction),
        )
    target_pore = float(audit["accessible_pore_volume_m3"])
    if not math.isfinite(target_pore) or target_pore <= 0.0:
        raise ValueError("MSCC candidate accessible pore volume must be finite and positive")
    source_pore = float(handoff.target_pore_volume_m3)
    target_boundary = replace(
        boundary,
        local=replace(
            boundary.local,
            pore_volume_m3=target_pore,
            jelly_roll_liquid_volume_m3=target_pore,
        ),
    )
    target_handoff = WettedDomainHandoff(
        source_fraction=float(handoff.source_fraction),
        target_fraction=float(handoff.target_fraction),
        source_liquid_lithium_mol=float(handoff.source_liquid_lithium_mol),
        target_liquid_lithium_mol=float(handoff.target_liquid_lithium_mol),
        target_pore_volume_m3=target_pore,
        target_solid_lithium=handoff.target_solid_lithium,
    )
    return target_boundary, target_handoff, {
        "status": "completed",
        "source": "native_RPT_solution_mapped_then_audited_in_interval_7d_candidate_domain",
        "source_fraction": float(handoff.source_fraction),
        "target_fraction": float(handoff.target_fraction),
        "domain_initialisation": dict(domain_initialisation),
        "source_pore_volume_m3": source_pore,
        "target_pore_volume_m3": target_pore,
        "pore_volume_delta_m3": target_pore - source_pore,
        "solid_lithium_preserved": True,
        "electrolyte_lithium_preserved_mol": float(handoff.target_liquid_lithium_mol),
        "dry_pore_volume_preserved_m3": float(boundary.dry_pore_volume_m3),
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _verify_metal_porosity_reference_profile(
    source_solution: Any,
    *,
    provided_profile: Sequence[float] | np.ndarray | None,
    parameter_values: Mapping[str, Any],
    require_provided: bool = False,
    atol: float = 1e-12,
) -> tuple[tuple[float, ...], float]:
    """Extract and pointwise-verify the frozen RPT->MSCC metal volume profile."""
    from mscc_simulation.porosity import extract_metal_porosity_reference_profile

    if not isinstance(parameter_values, Mapping) and not callable(
        getattr(parameter_values, "__getitem__", None)
    ):
        raise ValueError("metal_porosity_lambda < 1.0 requires candidate parameter_values")
    try:
        v_li_m3_mol = float(parameter_values["Lithium metal partial molar volume [m3.mol-1]"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "metal_porosity_lambda < 1.0 requires 'Lithium metal partial molar volume [m3.mol-1]'"
        ) from exc
    expected = extract_metal_porosity_reference_profile(
        source_solution,
        lithium_metal_partial_molar_volume_m3_mol=v_li_m3_mol,
    )
    if provided_profile is None:
        if require_provided:
            raise ValueError(
                "metal_porosity_lambda < 1.0 requires an explicit verified metal_porosity_reference_profile"
            )
        return tuple(float(v) for v in expected), 0.0
    provided = np.asarray(provided_profile, dtype=np.float64)
    if provided.ndim != 1 or provided.shape != expected.shape:
        raise ValueError(
            "provided metal_porosity_reference_profile shape does not match the RPT tail mesh: "
            f"provided={provided.shape}, expected={expected.shape}"
        )
    if not np.isfinite(provided).all() or np.any(provided < 0.0):
        raise ValueError("provided metal_porosity_reference_profile must be finite and nonnegative")
    max_abs_err = float(np.max(np.abs(provided - expected)))
    if not np.allclose(provided, expected, rtol=0.0, atol=atol):
        raise ValueError(
            "provided metal_porosity_reference_profile does not match the RPT tail metal volume "
            f"profile pointwise (max_abs_err={max_abs_err:.6e} > atol={atol:.1e})"
        )
    return tuple(float(v) for v in expected), max_abs_err


def _rebind_engine_handoff_to_equation_diagnostic_candidate(
    boundary: AccessibleDomainBoundary,
    handoff: WettedDomainHandoff,
    *,
    candidate_forward: Any,
    source_solution: Any,
    mechanical_lam_increment_mol: float,
) -> tuple[AccessibleDomainBoundary, WettedDomainHandoff, dict[str, Any], Any]:
    """Transfer native physical differential fields into an explicit option candidate."""
    from mscc_simulation.equation_diagnostic import (
        apply_accepted_handoff_electrolyte_mixing,
        audit_differential_physical_state_transfer,
        transfer_differential_physical_state,
    )
    from mscc_simulation.wetted_domain import build_joule_mj1_wetted_domain_dfn

    if not isinstance(boundary, AccessibleDomainBoundary):
        raise TypeError("candidate engine boundary must be an AccessibleDomainBoundary")
    if not isinstance(handoff, WettedDomainHandoff):
        raise TypeError("candidate engine handoff must be a WettedDomainHandoff")
    volume_tolerance = float(candidate_forward.volume_tolerance_m3)
    amount_tolerance = float(candidate_forward.amount_tolerance_mol)
    accepted_boundary_pore_delta = (
        float(boundary.local.pore_volume_m3) - float(handoff.target_pore_volume_m3)
    )
    accepted_boundary_li_delta = (
        float(boundary.local.jelly_roll_lithium_mol)
        - float(handoff.target_liquid_lithium_mol)
    )
    if (
        abs(float(boundary.accessible_fraction) - float(handoff.target_fraction)) > 1e-12
        or not math.isfinite(accepted_boundary_pore_delta)
        or abs(accepted_boundary_pore_delta) > volume_tolerance
        or not math.isfinite(accepted_boundary_li_delta)
        or abs(accepted_boundary_li_delta) > amount_tolerance
    ):
        raise ValueError("accepted RPT handoff does not match the explicit accessible boundary")
    source_model = source_solution.all_models[-1]
    source_options = dict(getattr(source_model, "options", {}) or {})
    candidate_options = dict(getattr(candidate_forward.model, "options", {}) or {})
    equation_diagnostic = getattr(candidate_forward, "equation_diagnostic", None)
    candidate_metal_lambda = float(
        getattr(
            equation_diagnostic,
            "metal_porosity_lambda",
            getattr(candidate_forward, "metal_porosity_lambda", 1.0),
        )
    )
    metal_profile_max_abs_error: float | None = None
    if candidate_metal_lambda < 1.0:
        provided_profile = getattr(candidate_forward, "metal_porosity_reference_profile", None)
        if provided_profile is None and equation_diagnostic is not None:
            provided_profile = getattr(equation_diagnostic, "metal_porosity_reference_profile", None)
        _, metal_profile_max_abs_error = _verify_metal_porosity_reference_profile(
            source_solution,
            provided_profile=provided_profile,
            parameter_values=candidate_forward.parameter_values,
            require_provided=True,
        )
    has_hook_or_lambda = (
        getattr(equation_diagnostic, "submodel_hook", None) is not None
        or candidate_metal_lambda != 1.0
    )
    if source_options == candidate_options and not has_hook_or_lambda:
        source_option_model = candidate_forward.model
    else:
        source_option_model = build_joule_mj1_wetted_domain_dfn(
            positive_current_candidate=bool(
                getattr(candidate_forward, "positive_current_candidate", False)
            ),
            material_volume_porosity_candidate=bool(
                getattr(candidate_forward, "material_volume_porosity_candidate", False)
            ),
            model_option_overrides=source_options,
            submodel_hook=None,
            metal_porosity_lambda=1.0,
            metal_porosity_reference_profile=None,
        )
        if dict(getattr(source_option_model, "options", {}) or {}) != source_options:
            raise ValueError("source-option pore baseline did not retain the RPT model options")
    source_transfer = transfer_differential_physical_state(
        source_solution, source_option_model
    )
    source_electrolyte_mixing = apply_accepted_handoff_electrolyte_mixing(
        source_option_model,
        handoff,
        source_transfer["expected_physical_values"],
        source_solution,
    )
    if source_option_model is candidate_forward.model:
        transfer = source_transfer
        candidate_electrolyte_mixing = source_electrolyte_mixing
    else:
        transfer = transfer_differential_physical_state(
            source_solution, candidate_forward.model
        )
        candidate_electrolyte_mixing = apply_accepted_handoff_electrolyte_mixing(
            candidate_forward.model,
            handoff,
            transfer["expected_physical_values"],
            source_solution,
        )
    with corrected_spatial_averages():
        same_7d_source_option_audit = evaluate_wetted_initial_state(
            source_option_model,
            candidate_forward.parameter_values,
            candidate_forward.solver,
            candidate_forward.var_pts,
            fraction=float(handoff.target_fraction),
        )
        candidate_solution = build_consistent_endpoint_solution(
            candidate_forward.model,
            parameter_values=candidate_forward.parameter_values,
            solver=candidate_forward.solver,
            var_pts=candidate_forward.var_pts,
            inputs={ACCESSIBLE_DOMAIN_INPUT: float(handoff.target_fraction)},
        )
        audit = evaluate_wetted_initial_state(
            candidate_forward.model,
            candidate_forward.parameter_values,
            candidate_forward.solver,
            candidate_forward.var_pts,
            fraction=float(handoff.target_fraction),
        )
    field_audit = audit_differential_physical_state_transfer(
        source_solution,
        candidate_solution,
        transfer["expected_physical_values"],
    )
    same_7d_source_option_pore = float(
        same_7d_source_option_audit["accessible_pore_volume_m3"]
    )
    candidate_pore = float(audit["accessible_pore_volume_m3"])
    handoff_pore = float(handoff.target_pore_volume_m3)
    boundary_pore = float(boundary.local.pore_volume_m3)
    boundary_pore_delta = boundary_pore - handoff_pore
    parameter_switch_pore_delta = same_7d_source_option_pore - handoff_pore
    option_migration_pore_delta = candidate_pore - same_7d_source_option_pore
    if not math.isfinite(boundary_pore_delta) or abs(boundary_pore_delta) > volume_tolerance:
        raise ValueError(
            "RPT boundary and pending handoff pore volumes differ beyond the registered tolerance: "
            f"boundary={boundary_pore:.12g} m3, handoff={handoff_pore:.12g} m3, "
            f"delta={boundary_pore_delta:.12g} m3, tolerance={volume_tolerance:.12g} m3"
        )
    if not math.isfinite(option_migration_pore_delta) or abs(option_migration_pore_delta) > volume_tolerance:
        raise ValueError(
            "option-migration pore-volume residual exceeds the registered tolerance: "
            f"same_7d_source_option={same_7d_source_option_pore:.12g} m3, "
            f"candidate={candidate_pore:.12g} m3, "
            f"option_migration_delta={option_migration_pore_delta:.12g} m3, "
            f"tolerance={volume_tolerance:.12g} m3, "
            f"parameter_switch_delta={parameter_switch_pore_delta:.12g} m3"
        )
    candidate_liquid_lithium = float(audit["electrolyte_lithium_mol"])
    source_option_liquid_lithium = float(
        same_7d_source_option_audit["electrolyte_lithium_mol"]
    )
    parameter_switch_lithium_delta = (
        source_option_liquid_lithium - float(handoff.target_liquid_lithium_mol)
    )
    option_migration_lithium_delta = (
        candidate_liquid_lithium - source_option_liquid_lithium
    )
    pore_delta = candidate_pore - handoff_pore
    lithium_delta = candidate_liquid_lithium - float(handoff.target_liquid_lithium_mol)
    if (
        not math.isfinite(parameter_switch_lithium_delta)
        or abs(parameter_switch_lithium_delta) > amount_tolerance
        or not math.isfinite(option_migration_lithium_delta)
        or abs(option_migration_lithium_delta) > amount_tolerance
        or not math.isfinite(lithium_delta)
        or abs(lithium_delta) > amount_tolerance
    ):
        raise ValueError(
            "candidate model electrolyte-lithium differences exceed the registered tolerance: "
            f"candidate={candidate_liquid_lithium:.12g} mol, "
            f"same_7d_source_option={source_option_liquid_lithium:.12g} mol, "
            f"handoff={float(handoff.target_liquid_lithium_mol):.12g} mol, "
            f"parameter_switch_delta={parameter_switch_lithium_delta:.12g} mol, "
            f"option_migration_delta={option_migration_lithium_delta:.12g} mol, "
            f"total_delta={lithium_delta:.12g} mol, tolerance={amount_tolerance:.12g} mol"
        )
    candidate_solid_values = dict(audit["solid_lithium_mol"])
    source_option_solid_values = dict(same_7d_source_option_audit["solid_lithium_mol"])
    source_solid_values = {
        field.name: float(getattr(handoff.target_solid_lithium, field.name))
        for field in fields(handoff.target_solid_lithium)
    }
    parameter_switch_solid_deltas = {
        name: float(source_option_solid_values[name]) - source_solid_values[name]
        for name in source_solid_values
    }
    option_migration_solid_deltas = {
        name: float(candidate_solid_values[name]) - float(source_option_solid_values[name])
        for name in source_solid_values
    }
    solid_deltas = {
        name: float(candidate_solid_values[name]) - source_solid_values[name]
        for name in source_solid_values
    }
    if any(
        not math.isfinite(value) or abs(value) > amount_tolerance
        for value in (
            *solid_deltas.values(),
            *parameter_switch_solid_deltas.values(),
            *option_migration_solid_deltas.values(),
        )
    ):
        raise ValueError(
            "candidate model solid-lithium inventory difference exceeds the registered tolerance: "
            f"parameter_switch_deltas={parameter_switch_solid_deltas}, "
            f"option_migration_deltas={option_migration_solid_deltas}, "
            f"total_deltas={solid_deltas}, tolerance={amount_tolerance:.12g} mol"
        )
    mechanical_lam = float(mechanical_lam_increment_mol)
    if not math.isfinite(mechanical_lam) or mechanical_lam < 0:
        raise ValueError("cumulative mechanical LAM must be finite and nonnegative")

    # Candidate-state differences are checked before normalising the explicit boundary.
    candidate_boundary = replace(
        boundary,
        local=replace(
            boundary.local,
            pore_volume_m3=candidate_pore,
            jelly_roll_liquid_volume_m3=candidate_pore,
        ),
    )
    target_handoff = WettedDomainHandoff(
        source_fraction=float(handoff.target_fraction),
        target_fraction=float(handoff.target_fraction),
        source_liquid_lithium_mol=candidate_liquid_lithium,
        target_liquid_lithium_mol=candidate_liquid_lithium,
        target_pore_volume_m3=candidate_pore,
        target_solid_lithium=SolidLithiumInventory(**candidate_solid_values),
    )
    report = {
        "status": "completed",
        "source": "explicit_RPT_to_MSCC_equation_diagnostic_physical_field_migration",
        "candidate_state_kind": "candidate_model_consistent_initial_solution",
        "accepted_handoff_application": {
            "source_fraction": float(handoff.source_fraction),
            "target_fraction": float(handoff.target_fraction),
            "source_liquid_lithium_mol": float(handoff.source_liquid_lithium_mol),
            "target_liquid_lithium_mol": float(handoff.target_liquid_lithium_mol),
            "electrolyte_mixing": candidate_electrolyte_mixing,
        },
        "candidate_identity_handoff": {
            "source_fraction": float(target_handoff.source_fraction),
            "target_fraction": float(target_handoff.target_fraction),
            "source_liquid_lithium_mol": float(target_handoff.source_liquid_lithium_mol),
            "target_liquid_lithium_mol": float(target_handoff.target_liquid_lithium_mol),
        },
        "differential_field_transfer": {
            "same_7d_source_option_state_transfer": {
                key: value
                for key, value in source_transfer.items()
                if key != "expected_physical_values"
            },
            "same_7d_source_option_electrolyte_mixing": source_electrolyte_mixing,
            **{key: value for key, value in transfer.items() if key != "expected_physical_values"},
            "candidate_option_electrolyte_mixing": candidate_electrolyte_mixing,
            "post_consistency_audit": field_audit,
        },
        "candidate_initial_state_audit": {
            "accessible_pore_volume_m3": candidate_pore,
            "pore_volume_delta_m3": pore_delta,
            "handoff_pore_volume_m3": handoff_pore,
            "same_7d_source_option_pore_volume_m3": same_7d_source_option_pore,
            "parameter_switch_pore_delta_m3": parameter_switch_pore_delta,
            "option_migration_pore_delta_m3": option_migration_pore_delta,
            "boundary_to_handoff_pore_delta_m3": boundary_pore_delta,
            "accepted_boundary_pore_delta_m3": accepted_boundary_pore_delta,
            "accepted_boundary_liquid_lithium_delta_mol": accepted_boundary_li_delta,
            "option_migration_pore_delta_within_tolerance": True,
            "metal_porosity_reference_profile_max_abs_error": metal_profile_max_abs_error,
            "jelly_roll_liquid_volume_m3_before": float(
                boundary.local.jelly_roll_liquid_volume_m3
            ),
            "jelly_roll_liquid_volume_m3_after": float(
                candidate_boundary.local.jelly_roll_liquid_volume_m3
            ),
            "parameter_switch_jelly_roll_liquid_volume_delta_m3": (
                same_7d_source_option_pore
                - float(boundary.local.jelly_roll_liquid_volume_m3)
            ),
            "option_migration_jelly_roll_liquid_volume_delta_m3": option_migration_pore_delta,
            "reservoir_volume_m3_before": float(boundary.local.reservoir_volume_m3),
            "reservoir_volume_m3_after": float(candidate_boundary.local.reservoir_volume_m3),
            "electrolyte_lithium_mol": candidate_liquid_lithium,
            "electrolyte_lithium_delta_mol": lithium_delta,
            "same_7d_source_option_electrolyte_lithium_mol": source_option_liquid_lithium,
            "parameter_switch_electrolyte_lithium_delta_mol": parameter_switch_lithium_delta,
            "option_migration_electrolyte_lithium_delta_mol": option_migration_lithium_delta,
            "solid_lithium_mol": candidate_solid_values,
            "solid_lithium_delta_mol": solid_deltas,
            "same_7d_source_option_solid_lithium_mol": source_option_solid_values,
            "parameter_switch_solid_lithium_delta_mol": parameter_switch_solid_deltas,
            "option_migration_solid_lithium_delta_mol": option_migration_solid_deltas,
            "dry_pore_volume_m3_before": float(boundary.dry_pore_volume_m3),
            "dry_pore_volume_m3_after": float(candidate_boundary.dry_pore_volume_m3),
            "dry_pore_volume_preserved": (
                float(boundary.dry_pore_volume_m3)
                == float(candidate_boundary.dry_pore_volume_m3)
            ),
            "dry_solid_inventory_before": {
                field.name: float(getattr(boundary.dry_solid_increment, field.name))
                for field in fields(boundary.dry_solid_increment)
            },
            "dry_solid_inventory_after": {
                field.name: float(getattr(candidate_boundary.dry_solid_increment, field.name))
                for field in fields(candidate_boundary.dry_solid_increment)
            },
            "dry_solid_inventory_preserved": (
                boundary.dry_solid_increment == candidate_boundary.dry_solid_increment
            ),
            "external_jelly_roll_lithium_mol_preserved": float(
                boundary.local.jelly_roll_lithium_mol
            ),
            "external_jelly_roll_ec_mol_preserved": float(boundary.local.jelly_roll_ec_mol),
            "external_reservoir_lithium_mol_preserved": float(boundary.local.reservoir_lithium_mol),
            "external_reservoir_ec_mol_preserved": float(boundary.local.reservoir_ec_mol),
            "mechanical_lam_increment_mol_before": mechanical_lam,
            "mechanical_lam_increment_mol_after": mechanical_lam,
            "amount_tolerance_mol": amount_tolerance,
            "volume_tolerance_m3": volume_tolerance,
        },
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    return candidate_boundary, target_handoff, report, candidate_solution


@dataclass(frozen=True)
class PostRPTPreparedState:
    """Native post-RPT state and accounting ready for a cycle engine."""

    status: str
    corrected: Any
    rpt: Mapping[str, Any]
    native_state: Any = None
    candidate_engine_state: Any = None
    boundary: Any = None
    pending_handoff: Any = None
    mechanical_lam_increment_mol: float | None = None
    zero_anchor_discharge_capacity_ah: float | None = None
    baseline_0p1c_discharge_capacity_ah: float | None = None
    model_time_s: float | None = None
    state_provenance: Mapping[str, Any] | None = None
    qv_diagnostic: Mapping[str, Any] | None = None
    observation_qv: Any = None
    accepted_handoff: Any = None
    candidate_projection_delta: Any = None
    equation_diagnostic: Any = None
    reservoir_injection: Any = None
    engine_candidate_handoff_rebind: Any = None
    candidate: Any = None
    engine_kwargs: Mapping[str, Any] = field(default_factory=dict)
    engine_diagnostic_kwargs: Mapping[str, Any] = field(default_factory=dict)
    initialization_semantics: Any = None
    failure_message: str | None = None


def prepare_post_rpt_state(
    request: EndpointStateMappingRequest,
    *,
    forward: Any,
    accessible_fraction: float,
    reference: Mapping[str, Any],
    rpt_run_kwargs: Mapping[str, Any],
    engine_kwargs: Mapping[str, Any],
) -> PostRPTPreparedState:
    """Correct one full-charge state and return the accepted RPT-tail state.

    This is the shared, engine-neutral endpoint preparation boundary used by
    MSCC and nominal CCCV. It performs no extra preparation cycle and treats
    Q-V diagnostics as observations rather than acceptance criteria.
    """
    engine_kwargs = dict(engine_kwargs)
    candidate = engine_kwargs.get("candidate")
    target_candidate_forward_factory = engine_kwargs.pop(
        "_target_candidate_forward_factory", None
    )
    post_m1_candidate_resolver = engine_kwargs.pop(
        "_post_m1_candidate_resolver", None
    )
    equation_diagnostic = engine_kwargs.pop("equation_diagnostic", None)
    rpt_kwargs = dict(rpt_run_kwargs)
    rpt_tail_seven_d_role = rpt_kwargs.pop("_endpoint_rpt_tail_seven_d_role", None)
    corrected = build_endpoint_corrected_state(
        request,
        forward=forward,
        accessible_fraction=accessible_fraction,
        seven_d_role=rpt_tail_seven_d_role or getattr(candidate, "seven_d_role", None),
    )
    native_context = getattr(request, "native_context", None)
    rpt_cycle = getattr(native_context, "rpt_cycle", None)
    if rpt_cycle is None:
        rpt_cycle = corrected.provenance.get("rpt_cycle", 200)
    rpt_cycle = int(rpt_cycle)
    duplicates = sorted(set(rpt_kwargs) & _ENDPOINT_EXPLICIT_RPT_KEYS)
    if duplicates:
        raise ValueError(f"rpt_run_kwargs may not override explicit keys: {duplicates}")
    candidate_projection_delta = None
    accepted_handoff = None
    handoff = rpt_kwargs.get("handoff")
    if handoff is not None:
        if not isinstance(handoff, WettedDomainHandoff):
            raise TypeError("rpt_run_kwargs['handoff'] must be a WettedDomainHandoff")
        boundary = rpt_kwargs.get("boundary")
        if not isinstance(boundary, AccessibleDomainBoundary):
            raise TypeError("rpt_run_kwargs['boundary'] must be an AccessibleDomainBoundary")
        with corrected_spatial_averages():
            audit = evaluate_wetted_initial_state(
                forward.model,
                forward.parameter_values,
                forward.solver,
                forward.var_pts,
                fraction=float(accessible_fraction),
            )
        corrected_handoff, corrected_boundary, candidate_projection_delta, accepted_handoff = (
            rebuild_endpoint_candidate_target_state(
                boundary,
                handoff,
                accessible_fraction=float(accessible_fraction),
                audit=audit,
            )
        )
        rpt_kwargs["boundary"] = corrected_boundary
        rpt_kwargs["handoff"] = corrected_handoff
    rpt_kwargs.update(
        rpt_cycle=rpt_cycle,
        reference=reference,
        starting_solution=corrected.solution,
        starting_state_provenance=corrected.provenance,
        anchor_at_0p1c_discharge=True,
    )
    rpt = run_nominal_rpt(**rpt_kwargs)
    if rpt.get("status") != "completed":
        return PostRPTPreparedState(
            status="rpt_failed",
            failure_message=rpt.get("failure_message"),
            rpt=rpt,
            corrected=corrected,
            initialization_semantics=corrected.provenance.get("initialization_semantics"),
            accepted_handoff=accepted_handoff,
            candidate_projection_delta=candidate_projection_delta,
            candidate=candidate,
            engine_kwargs=engine_kwargs,
            equation_diagnostic=equation_diagnostic,
            observation_qv=getattr(request, "observation_qv", None),
        )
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
    if post_m1_candidate_resolver is not None:
        if not callable(post_m1_candidate_resolver):
            raise TypeError("_post_m1_candidate_resolver must be callable")
        resolved = post_m1_candidate_resolver(rpt)
        if not isinstance(resolved, Mapping) or resolved.get("candidate") is None:
            raise ValueError("_post_m1_candidate_resolver must return a mapping with 'candidate'")
        candidate = resolved["candidate"]
        engine_kwargs["candidate"] = candidate
        if "target_candidate_forward_factory" in resolved:
            target_candidate_forward_factory = resolved["target_candidate_forward_factory"]
        if "equation_diagnostic" in resolved:
            equation_diagnostic = resolved["equation_diagnostic"]
    engine_boundary = rpt["final_boundary"]
    engine_handoff = rpt["final_handoff"]
    engine_candidate_handoff_rebind = None
    candidate_engine_state = None
    if equation_diagnostic is not None and equation_diagnostic.metal_porosity_lambda < 1.0:
        if candidate is None or not hasattr(candidate, "parameter_values"):
            raise ValueError("metal_porosity_lambda < 1.0 requires candidate parameter_values")
        verified_profile, _ = _verify_metal_porosity_reference_profile(
            rpt["continuation_solution"],
            provided_profile=equation_diagnostic.metal_porosity_reference_profile,
            parameter_values=candidate.parameter_values,
            require_provided=False,
        )
        if equation_diagnostic.metal_porosity_reference_profile is None:
            equation_diagnostic = replace(
                equation_diagnostic,
                metal_porosity_reference_profile=verified_profile,
            )
    if target_candidate_forward_factory is not None:
        if not callable(target_candidate_forward_factory):
            raise TypeError("target candidate forward factory must be callable")
        import inspect

        try:
            factory_params = inspect.signature(target_candidate_forward_factory).parameters
        except (TypeError, ValueError):
            factory_params = {}
        if equation_diagnostic is not None and "equation_diagnostic" in factory_params:
            target_candidate_forward = target_candidate_forward_factory(
                equation_diagnostic=equation_diagnostic
            )
        else:
            target_candidate_forward = target_candidate_forward_factory()
        if (
            equation_diagnostic is not None
            and equation_diagnostic.requires_cross_option_state_migration
        ):
            (
                engine_boundary,
                engine_handoff,
                engine_candidate_handoff_rebind,
                candidate_engine_state,
            ) = _rebind_engine_handoff_to_equation_diagnostic_candidate(
                engine_boundary,
                engine_handoff,
                candidate_forward=target_candidate_forward,
                source_solution=rpt["continuation_solution"],
                mechanical_lam_increment_mol=rpt["mechanical_lam_increment_mol"],
            )
        else:
            engine_boundary, engine_handoff, engine_candidate_handoff_rebind = (
                _rebind_engine_handoff_to_candidate(
                    engine_boundary,
                    engine_handoff,
                    candidate_forward=target_candidate_forward,
                    source_solution=rpt["continuation_solution"],
                )
            )
    elif equation_diagnostic is not None and equation_diagnostic.requires_cross_option_state_migration:
        raise ValueError("equation-diagnostic model options require a post-RPT candidate forward factory")

    reservoir_injection = None
    if equation_diagnostic is not None:
        from mscc_simulation.equation_diagnostic import add_external_reservoir_increment

        engine_boundary, reservoir_injection = add_external_reservoir_increment(
            engine_boundary, equation_diagnostic
        )
    if candidate_engine_state is not None:
        engine_state_provenance = dict(rpt["continuation_state_provenance"])
        engine_state_provenance.update({
            "equation_diagnostic_candidate_id": equation_diagnostic.candidate_id,
            "equation_diagnostic_model_option_overrides": dict(
                equation_diagnostic.model_option_overrides
            ),
            "equation_diagnostic_state_migration": "candidate_model_consistent_initial_solution",
        })
    else:
        engine_state_provenance = rpt["continuation_state_provenance"]
    engine_diagnostic_kwargs = (
        {"equation_diagnostic": equation_diagnostic}
        if equation_diagnostic is not None
        else {}
    )
    qv_diagnostic = _endpoint_qv_diagnostic(
        rpt["batches"][0]["forward"]["step_results"], request.observation_qv
    )
    baseline_cap = (
        float(qv_diagnostic["model_capacity_ah"])
        if qv_diagnostic.get("status") == "completed"
        and qv_diagnostic.get("model_capacity_ah") is not None
        else float(anchor)
    )
    return PostRPTPreparedState(
        status="completed",
        corrected=corrected,
        rpt=rpt,
        native_state=rpt["continuation_solution"],
        candidate_engine_state=candidate_engine_state,
        boundary=engine_boundary,
        pending_handoff=engine_handoff,
        mechanical_lam_increment_mol=float(rpt["mechanical_lam_increment_mol"]),
        zero_anchor_discharge_capacity_ah=anchor,
        baseline_0p1c_discharge_capacity_ah=baseline_cap,
        model_time_s=model_time_s,
        state_provenance=engine_state_provenance,
        qv_diagnostic=qv_diagnostic,
        observation_qv=getattr(request, "observation_qv", None),
        accepted_handoff=accepted_handoff,
        candidate_projection_delta=candidate_projection_delta,
        equation_diagnostic=equation_diagnostic,
        reservoir_injection=reservoir_injection,
        engine_candidate_handoff_rebind=engine_candidate_handoff_rebind,
        candidate=candidate,
        engine_kwargs=engine_kwargs,
        engine_diagnostic_kwargs=engine_diagnostic_kwargs,
        initialization_semantics=corrected.provenance.get("initialization_semantics"),
    )


def run_endpoint_rpt_and_prepare(
    request: EndpointStateMappingRequest,
    *,
    forward: Any,
    accessible_fraction: float,
    reference: Mapping[str, Any],
    rpt_run_kwargs: Mapping[str, Any],
    engine_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the shared post-RPT preparation and assemble the legacy MSCC engine."""
    from mscc_simulation.mscc_engine import JouleMj1MSCCEngine

    prepared = prepare_post_rpt_state(
        request,
        forward=forward,
        accessible_fraction=accessible_fraction,
        reference=reference,
        rpt_run_kwargs=rpt_run_kwargs,
        engine_kwargs=engine_kwargs,
    )
    if prepared.status != "completed":
        return {
            "status": "rpt_failed",
            "failure_message": prepared.failure_message,
            "rpt": prepared.rpt,
            "corrected": prepared.corrected,
            "initialization_semantics": prepared.initialization_semantics,
            "accepted_handoff": prepared.accepted_handoff,
            "candidate_projection_delta": prepared.candidate_projection_delta,
            "corrected_handoff_delta": prepared.candidate_projection_delta,
        }
    engine = JouleMj1MSCCEngine.from_rpt_endpoint(
        native_state=(
            prepared.candidate_engine_state
            if prepared.candidate_engine_state is not None
            else prepared.native_state
        ),
        boundary=prepared.boundary,
        mechanical_lam_increment_mol=prepared.mechanical_lam_increment_mol,
        pending_handoff=prepared.pending_handoff,
        zero_anchor_discharge_capacity_ah=prepared.zero_anchor_discharge_capacity_ah,
        model_time_s=prepared.model_time_s,
        state_provenance=prepared.state_provenance,
        **dict(prepared.engine_diagnostic_kwargs),
        **dict(prepared.engine_kwargs),
    )
    if hasattr(engine, "__dict__") or hasattr(type(engine), "_baseline_0p1c_discharge_capacity_ah"):
        engine._baseline_0p1c_discharge_capacity_ah = prepared.baseline_0p1c_discharge_capacity_ah
    workflow = {
        "status": "completed",
        "corrected": prepared.corrected,
        "rpt": prepared.rpt,
        "engine": engine,
        "anchor": prepared.zero_anchor_discharge_capacity_ah,
        "anchor_delta_capacity_ah": prepared.baseline_0p1c_discharge_capacity_ah,
        "model_time_s": prepared.model_time_s,
        "qv_diagnostic": prepared.qv_diagnostic,
        "initialization_semantics": prepared.initialization_semantics,
        "accepted_handoff": prepared.accepted_handoff,
        "candidate_projection_delta": prepared.candidate_projection_delta,
        "corrected_handoff_delta": prepared.candidate_projection_delta,
        "engine_candidate_handoff_rebind": prepared.engine_candidate_handoff_rebind,
    }
    if prepared.equation_diagnostic is not None:
        workflow.update({
            "equation_diagnostic_reservoir_injection": prepared.reservoir_injection,
            "equation_diagnostic": prepared.equation_diagnostic.as_record(),
        })
    return workflow


def run_bol_rpt_and_prepare(
    *,
    cell_id: int,
    rpt_cycle: int,
    reference: Mapping[str, Any],
    observation_qv: Any | None,
    candidate: Any,
    boundary: AccessibleDomainBoundary,
    handoff: WettedDomainHandoff,
    mechanical_lam_increment_mol: float,
    rpt_run_kwargs: Mapping[str, Any],
    engine_kwargs: Mapping[str, Any],
    nominal_rpt_runner: Any | None = None,
) -> dict[str, Any]:
    """Mode B cold-start from external 0.1C Q-V + inferred 11D BOL ParameterValues.

    Initializes the conserved wetted-domain PyBaMM state via the coupled 0.1C
    anchor + 0.5C RPT tail (``starting_solution=None, anchor_at_0p1c_discharge=True``)
    and returns a prepared-ready :class:`JouleMj1MSCCEngine` without a prior
    ``native_state.pkl``.
    """
    from mscc_simulation.ageing_forward import PARAMETER_VALUES_STATE_KIND
    from mscc_simulation.mscc_engine import JouleMj1MSCCEngine

    if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
        raise ValueError(f"cell_id must be a positive integer, got {cell_id!r}")
    if isinstance(rpt_cycle, bool) or not isinstance(rpt_cycle, int) or rpt_cycle < 0:
        raise ValueError(f"rpt_cycle must be a non-negative integer, got {rpt_cycle!r}")

    duplicates = sorted(set(rpt_run_kwargs) & _ENDPOINT_EXPLICIT_RPT_KEYS)
    if duplicates:
        raise ValueError(f"rpt_run_kwargs may not override explicit keys: {duplicates}")
    eng_dups = sorted(set(engine_kwargs) & _ENDPOINT_EXPLICIT_ENGINE_KEYS)
    if eng_dups:
        raise ValueError(f"engine_kwargs may not override explicit keys: {eng_dups}")

    starting_prov = {
        "cell_id": int(cell_id),
        "rpt_cycle": int(rpt_cycle),
        "completed_event": f"rpt{int(rpt_cycle)}_effective_full_charge_state",
        "state_kind": PARAMETER_VALUES_STATE_KIND,
        "state_semantics": f"rpt{int(rpt_cycle)}_effective_state_plus_explicit_7d_degradation_initial_conditions",
        "complete_7d_initial_conditions": True,
        "material_volume_porosity_candidate": bool(rpt_run_kwargs.get("material_volume_porosity_candidate", True)),
        "source": "mscc_simulation.endpoint_initial_state.run_bol_rpt_and_prepare",
    }
    rpt_kwargs = dict(rpt_run_kwargs)
    rpt_kwargs.setdefault("boundary", boundary)
    rpt_kwargs.setdefault("handoff", handoff)
    rpt_kwargs.setdefault("mechanical_lam_increment_mol", float(mechanical_lam_increment_mol))
    rpt_kwargs.update(
        rpt_cycle=int(rpt_cycle),
        reference=reference,
        starting_solution=None,
        starting_state_provenance=starting_prov,
        anchor_at_0p1c_discharge=True,
    )
    runner = nominal_rpt_runner or run_nominal_rpt
    rpt = runner(**rpt_kwargs)
    if rpt.get("status") != "completed":
        return {
            "status": "rpt_failed",
            "failure_message": rpt.get("failure_message"),
            "rpt": rpt,
            "corrected": None,
            "initialization_semantics": "bol_11d_snapshot_wetted_domain_anchor",
            "accepted_handoff": None,
            "candidate_projection_delta": None,
            "corrected_handoff_delta": None,
        }
    try:
        anchor = float(
            rpt["batches"][0]["forward"]["step_results"][-1]["discharge_capacity_ah"][-1]
        )
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError("BOL RPT anchor tail has no finite 0.1C discharge capacity") from exc
    if not math.isfinite(anchor):
        raise ValueError("BOL RPT anchor tail has no finite 0.1C discharge capacity")
    model_time_s = float(rpt.get("completed_model_time_s", 0.0))
    engine_init = dict(engine_kwargs)
    engine_init.setdefault("candidate", candidate)
    engine = JouleMj1MSCCEngine.from_rpt_endpoint(
        native_state=rpt["continuation_solution"],
        boundary=rpt["final_boundary"],
        mechanical_lam_increment_mol=rpt["mechanical_lam_increment_mol"],
        pending_handoff=rpt["final_handoff"],
        zero_anchor_discharge_capacity_ah=anchor,
        model_time_s=model_time_s,
        state_provenance=rpt["continuation_state_provenance"],
        **engine_init,
    )
    qv_diagnostic = _endpoint_qv_diagnostic(
        rpt["batches"][0]["forward"]["step_results"], observation_qv
    )
    baseline_cap = (
        float(qv_diagnostic["model_capacity_ah"])
        if qv_diagnostic.get("status") == "completed"
        and qv_diagnostic.get("model_capacity_ah") is not None
        else float(anchor)
    )
    if hasattr(engine, "__dict__") or hasattr(type(engine), "_baseline_0p1c_discharge_capacity_ah"):
        engine._baseline_0p1c_discharge_capacity_ah = baseline_cap
    return {
        "status": "completed",
        "corrected": None,
        "rpt": rpt,
        "engine": engine,
        "anchor": anchor,
        "anchor_delta_capacity_ah": baseline_cap,
        "model_time_s": model_time_s,
        "qv_diagnostic": qv_diagnostic,
        "initialization_semantics": "bol_11d_snapshot_wetted_domain_anchor",
        "accepted_handoff": None,
        "candidate_projection_delta": None,
        "corrected_handoff_delta": None,
    }
