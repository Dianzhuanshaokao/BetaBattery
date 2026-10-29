"""Read-only, single-phase volume diagnostics for an existing Joule MJ1 DFN."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np


_DIAGNOSTIC_SUFFIXES = (
    "planar_sei_displacement_m3",
    "planar_sei_initial_reference_m3",
    "sei_initial_thickness_m",
    "crack_sei_displacement_m3",
    "crack_sei_initial_thickness_m",
    "plated_dead_displacement_m3",
    "plated_dead_typical_area_volume_m3",
    "plated_dead_inventory_mol",
    "plated_dead_inventory_volume_m3",
    "a_typ_m_inv",
    "a_k_over_a_typ_min",
    "a_k_over_a_typ_mean",
    "a_k_over_a_typ_max",
    "current_active_material_volume_fraction_min",
    "current_active_material_volume_fraction_mean",
    "current_active_material_volume_fraction_max",
)

_DIAGNOSTIC_VARIABLES = {
    f"{domain}_{suffix}": f"Joule MJ1 volume diagnostic {domain} {suffix}"
    for domain in ("negative", "positive")
    for suffix in _DIAGNOSTIC_SUFFIXES
}


def _enabled(value: Any) -> bool:
    return value is True or str(value).strip().lower() in {"true", "yes", "on", "1"}


def _required_variable(variables: Mapping[str, Any], name: str):
    try:
        return variables[name]
    except KeyError as exc:
        raise ValueError(
            f"single-phase DFN lacks required volume diagnostic variable {name!r}"
        ) from exc


def _whole_cell_average(pybamm, expression):
    # Average the product field in x first; then integrate its cross-sectional mean.
    return pybamm.yz_average(pybamm.x_average(expression))


def _domain_volume(model, domain: str, accessible_fraction: float):
    domain_parameters = getattr(model.param, "n" if domain == "negative" else "p")
    return model.param.physical_electrode_area * domain_parameters.L * accessible_fraction


def _domain_options(model, domain: str):
    try:
        return getattr(model.options, domain)
    except AttributeError as exc:
        raise ValueError("volume diagnostics require an MJ1 DFN with domain options") from exc


def _build_domain_outputs(model, domain: str, accessible_fraction: float) -> dict[str, Any]:
    import pybamm

    Domain = domain.capitalize()
    options = _domain_options(model, domain)
    domain_parameters = getattr(model.param, "n" if domain == "negative" else "p", None)
    phase_parameters = getattr(domain_parameters, "prim", None)
    if phase_parameters is None or not hasattr(phase_parameters, "a_typ"):
        raise ValueError(f"volume diagnostics require {domain} phase parameters with a_typ")

    variables = model.variables
    area_density = _required_variable(
        variables, f"{Domain} electrode surface area to volume ratio [m-1]"
    )
    eps_solid = _required_variable(
        variables, f"{Domain} electrode active material volume fraction"
    )
    a_typ = phase_parameters.a_typ
    ratio = area_density / a_typ
    volume = _domain_volume(model, domain, accessible_fraction)
    zero = pybamm.Scalar(0)

    sei_enabled = (
        options["SEI"] != "none"
        and _enabled(options["SEI porosity change"])
    )
    if domain == "positive" and sei_enabled:
        raise ValueError("positive-electrode SEI initial-layer diagnostics are unsupported")
    if sei_enabled:
        sei_thickness = _required_variable(variables, f"{Domain} SEI thickness [m]")
        initial_sei = phase_parameters.L_sei_0
        planar_sei = volume * _whole_cell_average(
            pybamm, area_density * (sei_thickness - initial_sei)
        )
        planar_sei_initial_reference = volume * _whole_cell_average(
            pybamm, area_density * initial_sei
        )
        initial_sei_value = initial_sei
    else:
        planar_sei = zero
        planar_sei_initial_reference = zero
        initial_sei_value = zero

    cracks_enabled = sei_enabled and _enabled(options["SEI on cracks"])
    if cracks_enabled:
        crack_thickness = _required_variable(
            variables, f"{Domain} SEI on cracks thickness [m]"
        )
        roughness = _required_variable(variables, f"{Domain} electrode roughness ratio")
        crack_sei = volume * _whole_cell_average(
            pybamm, area_density * crack_thickness * (roughness - 1)
        )
        initial_crack_sei = phase_parameters.L_sei_cr0
    else:
        crack_sei = zero
        initial_crack_sei = zero

    plating_enabled = (
        options["lithium plating"] != "none"
        and _enabled(options["lithium plating porosity change"])
    )
    if plating_enabled:
        plated_thickness = _required_variable(
            variables, f"{Domain} lithium plating thickness [m]"
        )
        dead_thickness = _required_variable(
            variables, f"{Domain} dead lithium thickness [m]"
        )
        plated_concentration = _required_variable(
            variables, f"{Domain} lithium plating concentration [mol.m-3]"
        )
        dead_concentration = _required_variable(
            variables, f"{Domain} dead lithium concentration [mol.m-3]"
        )
        plated_dead_thickness = plated_thickness + dead_thickness
        plated_dead_concentration = plated_concentration + dead_concentration
        plated_dead_displacement = volume * _whole_cell_average(
            pybamm, area_density * plated_dead_thickness
        )
        plated_dead_typical_area_volume = volume * _whole_cell_average(
            pybamm, a_typ * plated_dead_thickness
        )
        plated_dead_moles = volume * _whole_cell_average(
            pybamm, plated_dead_concentration
        )
        plated_dead_inventory_volume = plated_dead_moles * model.param.V_bar_Li
    else:
        plated_dead_displacement = zero
        plated_dead_typical_area_volume = zero
        plated_dead_moles = zero
        plated_dead_inventory_volume = zero

    values = {
        "planar_sei_displacement_m3": planar_sei,
        "planar_sei_initial_reference_m3": planar_sei_initial_reference,
        "sei_initial_thickness_m": initial_sei_value,
        "crack_sei_displacement_m3": crack_sei,
        "crack_sei_initial_thickness_m": initial_crack_sei,
        "plated_dead_displacement_m3": plated_dead_displacement,
        "plated_dead_typical_area_volume_m3": plated_dead_typical_area_volume,
        "plated_dead_inventory_mol": plated_dead_moles,
        "plated_dead_inventory_volume_m3": plated_dead_inventory_volume,
        "a_typ_m_inv": a_typ,
        "a_k_over_a_typ_min": pybamm.min(ratio),
        "a_k_over_a_typ_mean": _whole_cell_average(pybamm, ratio),
        "a_k_over_a_typ_max": pybamm.max(ratio),
        "current_active_material_volume_fraction_min": pybamm.min(eps_solid),
        "current_active_material_volume_fraction_mean": _whole_cell_average(
            pybamm, eps_solid
        ),
        "current_active_material_volume_fraction_max": pybamm.max(eps_solid),
    }
    return {
        _DIAGNOSTIC_VARIABLES[f"{domain}_{suffix}"]: value
        for suffix, value in values.items()
    }


def add_volume_diagnostic_variables(model, accessible_fraction: float):
    """Add scalar read-only volume diagnostics to an unprocessed single-phase DFN.

    The function changes ``model.variables`` only. It does not construct a model
    or alter equations, initial conditions, parameters, or solver settings.
    """
    import pybamm

    if not isinstance(model, pybamm.BaseModel):
        raise TypeError("an existing PyBaMM BaseModel is required")
    if model.is_processed:
        raise ValueError(
            "volume diagnostics must be added before parameter processing and discretisation"
        )
    if (
        isinstance(accessible_fraction, bool)
        or not isinstance(accessible_fraction, (int, float, np.integer, np.floating))
        or not math.isfinite(float(accessible_fraction))
        or not 0 < float(accessible_fraction) <= 1
    ):
        raise ValueError("accessible_fraction must be finite and in (0, 1]")
    if any(
        getattr(model.options, domain)["particle phases"] != "1"
        for domain in ("negative", "positive")
    ):
        raise ValueError("volume diagnostics currently require a single-phase DFN")
    if not hasattr(model.param, "physical_electrode_area"):
        raise ValueError("volume diagnostics require the accessible-domain physical electrode area")

    outputs = {}
    for domain in ("negative", "positive"):
        outputs.update(
            _build_domain_outputs(model, domain, float(accessible_fraction))
        )
    collisions = set(outputs).intersection(model.variables)
    if collisions:
        raise ValueError(f"volume diagnostic variables already exist: {sorted(collisions)}")
    model.variables.update(outputs)
    return model


def extract_volume_diagnostic(solution) -> dict[str, Any]:
    """Return finite native start/end scalars from one completed batch solution."""
    cycles = list(getattr(solution, "cycles", None) or [])
    if len(cycles) > 1:
        raise ValueError("pass one batch solution, not a concatenated multi-cycle history")
    batch = cycles[0] if cycles else solution
    try:
        times = np.asarray(batch.t, dtype=np.float64).reshape(-1)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("volume diagnostic solution has no usable time vector") from exc
    if times.size < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("volume diagnostic time vector must be finite and strictly increasing")

    endpoint_values = {}
    for field, variable_name in _DIAGNOSTIC_VARIABLES.items():
        try:
            values = np.asarray(batch[variable_name].entries, dtype=np.float64).reshape(-1)
        except (KeyError, AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"volume diagnostic is missing {variable_name!r}") from exc
        if values.size != times.size:
            raise ValueError(f"volume diagnostic {field!r} does not match the batch time vector")
        if not np.isfinite(values).all():
            raise ValueError(f"volume diagnostic {field!r} contains nonfinite values")
        endpoint_values[field] = [float(values[0]), float(values[-1])]

    return {
        "start_time_s": float(times[0]),
        "end_time_s": float(times[-1]),
        "endpoint_values": endpoint_values,
    }
