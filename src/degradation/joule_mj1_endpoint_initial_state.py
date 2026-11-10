"""Extract and project native endpoint particle fields for endpoint correction.

This module is the real-Solution side of the endpoint state mapping. It does
not build a target model, write initial conditions, or create a solved state;
those belong to ``build_endpoint_corrected_state`` in the same module in a
later task. All extraction uses PyBaMM's own state vector and mesh ordering.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from degradation.joule_mj1_endpoint_state import (
    EndpointParticleFieldProjection,
    EndpointStateMappingRequest,
    project_particle_fields,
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


def _mesh_sizes(model: Any, electrode: str, particle: str) -> tuple[int, int]:
    mesh = getattr(model, "mesh", None)
    if mesh is None:
        raise ValueError("source model has no mesh")
    try:
        return int(mesh[electrode].npts), int(mesh[particle].npts)
    except (KeyError, AttributeError, TypeError) as exc:
        raise ValueError("source mesh lacks the required electrode or particle domain") from exc


def extract_native_particle_fields(
    source_solution: Any,
    *,
    target_model: Any,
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

    eps_n = _physical_state(source_solution, eps_n_var, eps_n_slice)
    eps_p = _physical_state(source_solution, eps_p_var, eps_p_slice)
    cs_n = _physical_state(source_solution, cs_n_var, cs_n_slice)
    cs_p = _physical_state(source_solution, cs_p_var, cs_p_slice)
    if eps_n.size != n_x_n or eps_p.size != n_x_p:
        raise ValueError("source active-fraction state size does not match the electrode mesh")
    if cs_n.size != n_x_n * n_r_n or cs_p.size != n_x_p * n_r_p:
        raise ValueError("source concentration state size does not match the particle mesh")

    mesh = source_model.mesh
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
