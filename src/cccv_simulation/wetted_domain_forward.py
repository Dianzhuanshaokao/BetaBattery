"""Named 7D DFN batches restarted from conserved accessible-domain states."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from contextlib import contextmanager
import math
import threading
from typing import Any, Mapping

import numpy as np

from configs.cell_specs.lg_mj1_spec import AREA, L_N, L_P, L_S
from cccv_simulation.ageing_forward import JouleMj1SevenDForward
from cccv_simulation.dryout_observables import (
    _ELECTRODE_SOLID_SPECS,
    _normalized_axial_weights,
    extract_joule_mj1_dryout_observables,
    extract_solution_electrode_solid_lithium_mol,
    integrate_electrode_solid_lithium_mol,
)
from cccv_simulation.spatial_average import corrected_spatial_averages
from cccv_simulation.wetted_domain import (
    ACCESSIBLE_DOMAIN_INPUT,
    SolidLithiumInventory,
    build_joule_mj1_wetted_domain_dfn,
    initialise_wetted_domain_from_state,
)
from cccv_simulation.wetted_domain_boundary import (
    AccessibleDomainBoundary, advance_accessible_domain_boundary,
)


_NEGATIVE_JTOT_VARIABLE = "Total negative electrode interfacial current density variable [A.m-2]"
_CV_CURRENT_VARIABLE = "Current variable [A]"
_LUMPED_TEMPERATURE_VARIABLE = "Volume-averaged cell temperature [K]"
_NEGATIVE_JTOT_BASE_ATOL = 1e-12
_NEGATIVE_JTOT_STATE_INDICES = tuple(range(152, 157))
_THERMAL_REFERENCE_TEMPERATURE_K = 298.15
_ISSUE38_FLUX_DIAGNOSTIC_POOLS = (
    "negative_particles_mol",
    "positive_particles_mol",
    "planar_sei_mol",
    "crack_sei_mol",
    "plated_mol",
    "dead_mol",
    "electrolyte_mol",
    "lam_negative_mol",
    "lam_positive_mol",
)
LIQUID_LITHIUM_CONCENTRATION_MOL_M3 = 1200.0
_THERMAL_ACTIVATION_ENERGIES_J_MOL = {
    "Negative electrode diffusivity [m2.s-1]": 42_770.0,
    "Positive electrode diffusivity [m2.s-1]": 18_550.0,
    "Negative electrode exchange-current density [A.m-2]": 35_000.0,
    "Positive electrode exchange-current density [A.m-2]": 17_800.0,
    "Electrolyte diffusivity [m2.s-1]": 34_000.0,
    "Electrolyte conductivity [S.m-1]": 34_000.0,
}
_LUMPED_THERMAL_OPTIONS = {
    "thermal": "lumped",
    "use lumped thermal capacity": "true",
}
REGISTERED_ALGEBRAIC_ROOT_TOL = 1e-10
REGISTERED_ALGEBRAIC_ROOT_STEP_TOL = 1e-12
_THERMAL_REMAP_LOCK = threading.RLock()


def _thermal_transition_options_match(source_options: Mapping[str, Any], target_options: Mapping[str, Any]) -> bool:
    source = dict(source_options)
    target = dict(target_options)
    source_thermal = source.pop("thermal", None)
    target_thermal = target.pop("thermal", None)
    source_capacity = source.pop("use lumped thermal capacity", "false")
    target_capacity = target.pop("use lumped thermal capacity", "false")
    valid_transition = (
        source_thermal == "isothermal"
        and source_capacity == "false"
        and target_thermal == "lumped"
        and target_capacity == "true"
    ) or (
        source_thermal == "lumped"
        and source_capacity == "true"
        and target_thermal == "lumped"
        and target_capacity == "true"
    )
    return source == target and valid_transition


def _issue38_flux_diagnostic_state_names() -> tuple[str, ...]:
    return tuple(
        name
        for pool in _ISSUE38_FLUX_DIAGNOSTIC_POOLS
        for name in (
            f"Issue38 diagnostic cumulative net Li transfer to {pool} [mol]",
            f"Issue38 diagnostic cumulative absolute Li exchange for {pool} [mol]",
        )
    )


def _install_issue38_flux_diagnostic_accumulators(model) -> dict[str, Any]:
    """Install opt-in ODE accumulators driven only by physical model fluxes."""
    if getattr(model, "_issue38_flux_diagnostic_accumulators", None) is not None:
        return dict(model._issue38_flux_diagnostic_accumulators)
    import pybamm

    variables = model.variables
    required = (
        "X-averaged negative electrode volumetric interfacial current density [A.m-3]",
        "X-averaged positive electrode volumetric interfacial current density [A.m-3]",
        "X-averaged negative electrode SEI volumetric interfacial current density [A.m-3]",
        "X-averaged negative electrode SEI on cracks volumetric interfacial current density [A.m-3]",
        "X-averaged negative electrode lithium plating volumetric interfacial current density [A.m-3]",
        "Negative SEI thickness [m]",
        "Negative lithium plating concentration [mol.m-3]",
        "Loss of lithium due to loss of active material in negative electrode [mol]",
        "Loss of lithium due to loss of active material in positive electrode [mol]",
    )
    missing = [name for name in required if name not in variables]
    if missing:
        raise ValueError(f"Issue38 flux diagnostic model is missing physical flux variables: {missing}")
    accessible_area = model.param.A_cc
    faraday = 96485.33212

    def reaction_rate(variable_name: str, thickness_m: float):
        return variables[variable_name] * accessible_area * float(thickness_m) / faraday

    jn = reaction_rate(required[0], L_N)
    jp = reaction_rate(required[1], L_P)
    jsei = reaction_rate(required[2], L_N)
    jcrack = reaction_rate(required[3], L_N)
    plating = reaction_rate(required[4], L_N)
    deposition = pybamm.maximum(-plating, 0)
    stripping = pybamm.maximum(plating, 0)
    sei = variables["Negative SEI thickness [m]"]
    plated = variables["Negative lithium plating concentration [mol.m-3]"]
    dead_conversion = (
        accessible_area * float(L_N)
        * pybamm.x_average(
            (
                pybamm.Parameter("Dead lithium decay constant [s-1]")
                * pybamm.Parameter("Initial SEI thickness [m]")
                / sei
            ) * plated
        )
    )
    def rhs_for_named_state(variable_name: str):
        matches = [
            rate
            for state, rate in model.rhs.items()
            if getattr(state, "name", None) == variable_name
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Issue38 flux diagnostic requires one native ODE rate for {variable_name!r}"
            )
        return matches[0]

    lam_n = rhs_for_named_state(required[7])
    lam_p = rhs_for_named_state(required[8])

    def magnitude(expression):
        return pybamm.maximum(expression, -expression)

    net_rates = {
        "negative_particles_mol": -jn - lam_n,
        "positive_particles_mol": -jp - lam_p,
        "planar_sei_mol": -jsei,
        "crack_sei_mol": -jcrack,
        "plated_mol": deposition - stripping - dead_conversion,
        "dead_mol": dead_conversion,
        "electrolyte_mol": jn + jp + jsei + jcrack + stripping - deposition,
        "lam_negative_mol": lam_n,
        "lam_positive_mol": lam_p,
    }
    absolute_rates = {
        "negative_particles_mol": magnitude(jn) + magnitude(lam_n),
        "positive_particles_mol": magnitude(jp) + magnitude(lam_p),
        "planar_sei_mol": magnitude(jsei),
        "crack_sei_mol": magnitude(jcrack),
        "plated_mol": deposition + stripping + magnitude(dead_conversion),
        "dead_mol": magnitude(dead_conversion),
        "electrolyte_mol": (
            magnitude(jn) + magnitude(jp) + magnitude(jsei)
            + magnitude(jcrack) + deposition + stripping
        ),
        "lam_negative_mol": magnitude(lam_n),
        "lam_positive_mol": magnitude(lam_p),
    }
    net_names: dict[str, str] = {}
    exchange_names: dict[str, str] = {}
    for pool in _ISSUE38_FLUX_DIAGNOSTIC_POOLS:
        net_name = f"Issue38 diagnostic cumulative net Li transfer to {pool} [mol]"
        exchange_name = f"Issue38 diagnostic cumulative absolute Li exchange for {pool} [mol]"
        net_state = pybamm.Variable(net_name)
        exchange_state = pybamm.Variable(exchange_name)
        model.rhs[net_state] = net_rates[pool]
        model.initial_conditions[net_state] = pybamm.Scalar(0)
        model.variables[net_name] = net_state
        model.rhs[exchange_state] = absolute_rates[pool]
        model.initial_conditions[exchange_state] = pybamm.Scalar(0)
        model.variables[exchange_name] = exchange_state
        net_names[pool] = net_name
        exchange_names[pool] = exchange_name
    audit = {
        "enabled": True,
        "pool_names": list(_ISSUE38_FLUX_DIAGNOSTIC_POOLS),
        "net_integral_variables": net_names,
        "absolute_exchange_variables": exchange_names,
        "state_variable_names": list(_issue38_flux_diagnostic_state_names()),
        "inventory_difference_used_as_flux_integral": False,
        "method": "model_rhs_integrates signed physical flux combinations and separate absolute exchange rates",
    }
    model._issue38_flux_diagnostic_accumulators = audit
    return dict(audit)


def build_registered_idaklu_solver(
    *,
    rtol: float,
    atol: float,
    root_tol: float | None = None,
    root_step_tol: float | None = None,
    max_error_test_failures: int | None = None,
):
    """Build the registered IDAKLUSolver without relaxed step-0 root tolerances.

    PyBaMM's default ``CasadiAlgebraicSolver(tol=1e-6, step_tol=1e-4)`` can stop
    step-0 consistent-IC calculation early after switching currents/phases
    when ``|dz| < 1e-4``, leaving algebraic residuals ~1e-7 that trigger
    ``IDACalcIC`` / ``IDA_ERR_FAIL`` on tightly coupled plating endpoints.
    Using ``tol=1e-10, step_tol=1e-12`` tightens consistent-IC convergence well
    below the default ``1e-6 / 1e-4`` thresholds without hitting float64 residual
    noise floors, while keeping IDAKLU tolerances, options, and DAE physics
    unchanged by default. An explicitly registered max_error_test_failures value
    is passed through as an IDAKLU option without changing rtol or atol.
    """
    import pybamm

    options = None
    if max_error_test_failures is not None:
        if (
            isinstance(max_error_test_failures, (bool, np.bool_))
            or not isinstance(max_error_test_failures, (int, np.integer))
            or max_error_test_failures <= 0
        ):
            raise ValueError("max_error_test_failures must be a positive integer")
        options = {"max_error_test_failures": int(max_error_test_failures)}
    solver = pybamm.IDAKLUSolver(rtol=float(rtol), atol=float(atol), options=options)
    solver.root_method = pybamm.CasadiAlgebraicSolver(
        tol=REGISTERED_ALGEBRAIC_ROOT_TOL if root_tol is None else float(root_tol),
        step_tol=(
            REGISTERED_ALGEBRAIC_ROOT_STEP_TOL if root_step_tol is None else float(root_step_tol)
        ),
    )
    return solver


def _positive_finite_atol_candidate(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError("negative_jtot_atol_a_m2 must be a positive finite scalar")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError("negative_jtot_atol_a_m2 must be a positive finite scalar")
    return result


def _validated_lumped_thermal_config(value: Any) -> dict[str, Any] | None:
    """Validate the strictly opt-in thermal hypothesis without changing defaults."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("thermal_config must be a mapping or None")
    required = {
        "cell_heat_capacity_j_k",
        "cell_volume_m3",
        "cooling_area_m2",
        "heat_transfer_coefficient_w_m2_k",
        "ambient_temperature_k",
        "activation_energies_j_mol",
        "current_collector_ohmic_heating_excluded_0d_lumped",
        "negative_current_collector_thickness_m",
        "positive_current_collector_thickness_m",
        "current_collector_ohmic_heating_upper_bound_w_at_1c",
    }
    if set(value) != required:
        raise ValueError(
            "thermal_config must contain exactly the registered lumped thermal fields"
        )
    result = dict(value)
    for name in (
        "cell_heat_capacity_j_k",
        "cell_volume_m3",
        "cooling_area_m2",
        "heat_transfer_coefficient_w_m2_k",
        "ambient_temperature_k",
    ):
        raw = result[name]
        if isinstance(raw, (bool, np.bool_)) or not isinstance(
            raw, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"thermal_config[{name!r}] must be a finite scalar")
        scalar = float(raw)
        if not math.isfinite(scalar) or scalar <= 0:
            raise ValueError(f"thermal_config[{name!r}] must be positive and finite")
        result[name] = scalar
    energies = result["activation_energies_j_mol"]
    if not isinstance(energies, Mapping) or set(energies) != set(
        _THERMAL_ACTIVATION_ENERGIES_J_MOL
    ):
        raise ValueError("thermal activation energies must use the six registered PyBaMM function keys")
    normalised_energies = {}
    for name, raw in energies.items():
        if isinstance(raw, (bool, np.bool_)) or not isinstance(
            raw, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"activation energy {name!r} must be a finite nonnegative scalar")
        energy = float(raw)
        if not math.isfinite(energy) or energy < 0:
            raise ValueError(f"activation energy {name!r} must be finite and nonnegative")
        normalised_energies[str(name)] = energy
    result["activation_energies_j_mol"] = normalised_energies
    if result["current_collector_ohmic_heating_excluded_0d_lumped"] is not True:
        raise ValueError(
            "the registered 0D lumped thermal contract excludes collector ohmic heating"
        )
    for name in (
        "negative_current_collector_thickness_m",
        "positive_current_collector_thickness_m",
    ):
        raw = result[name]
        if isinstance(raw, (bool, np.bool_)) or not isinstance(
            raw, (int, float, np.integer, np.floating)
        ) or float(raw) != 0.0:
            raise ValueError(f"thermal_config[{name!r}] must be exactly zero for the 0D closure")
        result[name] = 0.0
    upper_bound = result["current_collector_ohmic_heating_upper_bound_w_at_1c"]
    if isinstance(upper_bound, (bool, np.bool_)) or not isinstance(
        upper_bound, (int, float, np.integer, np.floating)
    ):
        raise TypeError("current collector heat bound must be a finite positive scalar")
    upper_bound = float(upper_bound)
    if not math.isfinite(upper_bound) or upper_bound <= 0:
        raise ValueError("current collector heat bound must be a finite positive scalar")
    result["current_collector_ohmic_heating_upper_bound_w_at_1c"] = upper_bound
    return result


def _arrhenius_scaled_function(function, activation_energy_j_mol: float):
    """Scale one already-assembled MJ1 function by its registered Arrhenius slope."""
    if not callable(function):
        raise TypeError("temperature-coupled MJ1 parameter must be a callable")
    energy = float(activation_energy_j_mol)

    def scaled(*args):
        if not args:
            raise ValueError("temperature-coupled MJ1 parameter requires a temperature argument")
        temperature = args[-1]
        if energy == 0.0:
            factor = 1.0
        else:
            import pybamm

            factor = pybamm.exp(
                -energy / pybamm.constants.R
                * (1 / temperature - 1 / _THERMAL_REFERENCE_TEMPERATURE_K)
            )
        return function(*args) * factor

    scaled.__name__ = f"issue38_arrhenius_{getattr(function, '__name__', 'parameter')}"
    return scaled


def _apply_wetted_lumped_heat_generation_scaling(model) -> None:
    """Use wet-domain area once for generation, with physical cell cooling/capacity.

    PyBaMM's lumped thermal submodel integrates the heat source over the full
    geometric electrode area. The accessible-domain model represents only the
    wetted fraction, so its source term must be weighted by that fraction while
    cell thermal volume, lumped capacity, and cooling remain whole-cell values.
    """
    options = dict(getattr(model, "options", {}))
    if any(options.get(name) != value for name, value in _LUMPED_THERMAL_OPTIONS.items()):
        raise ValueError("wetted lumped heating requires both registered lumped thermal options")
    variables = getattr(model, "variables", None)
    rhs = getattr(model, "rhs", None)
    if not isinstance(variables, Mapping) or not isinstance(rhs, Mapping):
        raise TypeError("lumped heat weighting requires a built PyBaMM model")
    temperature_matches = [
        variable for variable in rhs
        if getattr(variable, "name", None) == _LUMPED_TEMPERATURE_VARIABLE
    ]
    if len(temperature_matches) != 1:
        raise ValueError("lumped thermal RHS must contain exactly one volume-averaged temperature")
    required = (
        "Volume-averaged total heating [W.m-3]",
        "Lumped contact resistance heating [W.m-3]",
        "Surface total cooling [W.m-3]",
        "Volume-averaged effective heat capacity [J.K-1.m-3]",
        ACCESSIBLE_DOMAIN_INPUT,
    )
    missing = [name for name in required if name not in variables]
    if missing:
        raise ValueError(f"lumped thermal model is missing heat terms: {missing}")
    model.rhs[temperature_matches[0]] = (
        variables[ACCESSIBLE_DOMAIN_INPUT]
        * variables["Volume-averaged total heating [W.m-3]"]
        + variables["Lumped contact resistance heating [W.m-3]"]
        + variables["Surface total cooling [W.m-3]"]
    ) / variables["Volume-averaged effective heat capacity [J.K-1.m-3]"]


def _thermal_state_identity(model, *, expected_rhs: int | None = None) -> dict[str, Any]:
    """Resolve the lumped temperature state by exact name and state layout."""
    rhs_count = getattr(model, "len_rhs", None)
    alg_count = getattr(model, "len_alg", None)
    state_count = getattr(model, "len_rhs_and_alg", None)
    counts = (rhs_count, alg_count, state_count)
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in counts):
        raise ValueError("lumped thermal handoff requires discretised state dimensions")
    rhs_count, alg_count, state_count = map(int, counts)
    diagnostic_names = tuple(
        getattr(model, "_issue38_flux_diagnostic_accumulators", {}).get(
            "state_variable_names", ()
        )
    )
    registered_rhs = 153 + len(diagnostic_names)
    if rhs_count != registered_rhs or state_count != rhs_count + alg_count:
        raise ValueError(
            "lumped thermal model must expose the registered differential layout "
            "with only named opt-in Issue38 diagnostic states added"
        )
    if expected_rhs is not None and rhs_count != expected_rhs:
        raise ValueError("lumped thermal differential-state count changed")
    y_slices = getattr(model, "y_slices", None)
    if not isinstance(y_slices, Mapping):
        raise ValueError("lumped thermal model must expose y_slices")
    matches, indices = _named_state_slices(
        y_slices,
        variable_name=_LUMPED_TEMPERATURE_VARIABLE,
        state_count=state_count,
    )
    if len(matches) != 1 or len(indices) != 1 or indices[0] >= rhs_count:
        raise ValueError("lumped temperature identity must map exactly one differential state")
    variable = matches[0][0]
    scale = _constant_scalar_value(getattr(variable, "scale", None), label="temperature scale")
    reference = _constant_scalar_value(
        getattr(variable, "reference", None), label="temperature reference"
    )
    if scale != _THERMAL_REFERENCE_TEMPERATURE_K or reference != 0.0:
        raise ValueError("lumped temperature state must use the registered 298.15 K scale and zero reference")
    return {
        "state_count": state_count,
        "rhs_count": rhs_count,
        "alg_count": alg_count,
        "variable_name": _LUMPED_TEMPERATURE_VARIABLE,
        "state_indices": list(indices),
        "scale": scale,
        "reference": reference,
        "variable_aliases": [{
            "class": type(variable).__name__,
            "ranges": [[int(indices[0]), int(indices[0]) + 1]],
        }],
        "issue38_flux_diagnostic_state_count": len(diagnostic_names),
    }


def _solution_has_lumped_temperature_state(solution) -> bool:
    """Return whether a native source already carries the named thermal state."""
    if solution is None or not getattr(solution, "all_models", None):
        return False
    source_model = solution.all_models[-1]
    y_slices = getattr(source_model, "y_slices", None)
    return isinstance(y_slices, Mapping) and any(
        getattr(variable, "name", None) == _LUMPED_TEMPERATURE_VARIABLE
        for variable in y_slices
    )


def _check_initial_lumped_temperature_parameter(
    physical_initial_temperature_k: float | None,
    expected_temperature_k: float,
    *,
    source_temperature_state_present: bool,
) -> bool | None:
    """Check the parameter IC only when no native thermal state is handed off."""
    if source_temperature_state_present:
        return None
    if physical_initial_temperature_k is None or not math.isclose(
        physical_initial_temperature_k,
        expected_temperature_k,
        rel_tol=0.0,
        abs_tol=1e-10,
    ):
        raise ValueError("named lumped temperature state differs from Initial temperature [K]")
    return True


def _remap_solution_to_discretised_y0_with_thermal_state(
    source_solution: Any,
    target_model: Any,
    *,
    electrolyte_multiplier: float,
    inputs: Mapping[str, Any] | None = None,
    initial_temperature_k: float = _THERMAL_REFERENCE_TEMPERATURE_K,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Map a native state into the opt-in 153-state model by named fields.

    An isothermal-to-lumped conversion may introduce exactly one new
    differential field, ``Volume-averaged cell temperature [K]``. Its target
    initial condition is retained only after its named identity, scale,
    reference, and initialized physical temperature have all been checked.
    All other source/target fields follow the standard cache mapper contract.
    """
    import pybamm

    from cccv_simulation.step_runtime_cache import (
        _evaluate_scale,
        _state_variable_entries,
    )

    if not isinstance(source_solution, pybamm.Solution) or not source_solution.all_models:
        raise TypeError("source_solution must retain native PyBaMM models")
    if not math.isfinite(float(electrolyte_multiplier)) or float(electrolyte_multiplier) <= 0:
        raise ValueError("electrolyte_multiplier must be finite and positive")
    if not math.isfinite(float(initial_temperature_k)) or float(initial_temperature_k) <= 0:
        raise ValueError("initial_temperature_k must be positive and finite")
    target_inputs = dict(inputs or {})
    source = source_solution.last_state
    source_model = source_solution.all_models[-1]
    source_state = np.asarray(source.y, dtype=np.float64)
    source_state = source_state[:, -1] if source_state.ndim > 1 else source_state.reshape(-1)
    target_initial = getattr(target_model, "concatenated_initial_conditions", None)
    if target_initial is None:
        raise ValueError("target model has no concatenated initial conditions")
    target_y0 = np.asarray(
        target_initial.evaluate(inputs=target_inputs), dtype=np.float64
    ).reshape(-1)
    if not np.isfinite(source_state).all() or not np.isfinite(target_y0).all():
        raise ValueError("source or target state contains nonfinite values")

    source_rhs = getattr(source_model, "len_rhs", None)
    source_alg = getattr(source_model, "len_alg", None)
    source_size = getattr(source_model, "len_rhs_and_alg", None)
    if any(
        isinstance(value, bool) or not isinstance(value, (int, np.integer))
        for value in (source_rhs, source_alg, source_size)
    ) or int(source_size) != source_state.size:
        raise ValueError("source model state layout is malformed")
    source_rhs, source_alg, source_size = map(int, (source_rhs, source_alg, source_size))
    source_y_slices = getattr(source_model, "y_slices", None)
    if not isinstance(source_y_slices, Mapping):
        raise ValueError("source model must expose y_slices")
    source_temp_matches, _source_temp_indices = _named_state_slices(
        source_y_slices,
        variable_name=_LUMPED_TEMPERATURE_VARIABLE,
        state_count=source_size,
    )
    source_has_temperature = bool(source_temp_matches)
    if source_has_temperature:
        _negative_jtot_state_mapping(
            source_model,
            allow_cv=source_size == source_rhs + 29,
            thermal_enabled=True,
        )
    else:
        if source_rhs != 152 or source_size not in (180, 181) or source_alg != source_size - source_rhs:
            raise ValueError("thermal state handoff accepts only the registered 152-state isothermal source")
        _negative_jtot_state_mapping(source_model, allow_cv=source_size == 181)

    target_rhs = getattr(target_model, "len_rhs", None)
    target_alg = getattr(target_model, "len_alg", None)
    target_size = getattr(target_model, "len_rhs_and_alg", None)
    if (
        isinstance(target_rhs, bool)
        or not isinstance(target_rhs, (int, np.integer))
        or isinstance(target_alg, bool)
        or not isinstance(target_alg, (int, np.integer))
        or isinstance(target_size, bool)
        or not isinstance(target_size, (int, np.integer))
        or int(target_size) != target_y0.size
    ):
        raise ValueError("target model state layout is malformed")
    target_rhs, target_alg, target_size = map(int, (target_rhs, target_alg, target_size))
    _negative_jtot_state_mapping(
        target_model,
        allow_cv=target_size == target_rhs + 29,
        thermal_enabled=True,
    )

    source_entries = _state_variable_entries(source_model, state_size=source_state.size)
    target_entries = _state_variable_entries(target_model, state_size=target_y0.size)
    try:
        source_inputs = dict(source_solution.all_inputs[-1])
    except (AttributeError, IndexError, TypeError):
        source_inputs = {}
    thermal_handoff = None
    diagnostic_state_mappings = []
    target_diagnostic_names = set(_issue38_flux_diagnostic_state_names()) if (
        getattr(target_model, "_issue38_flux_diagnostic_accumulators", None) is not None
    ) else set()
    for name, target_records in target_entries.items():
        source_records = source_entries.get(name, [])
        for target_variable, target_slices, target_length in target_records:
            matching = [record for record in source_records if record[2] == target_length]
            if len(matching) > 1:
                target_domain = tuple(getattr(target_variable, "domain", ()) or ())
                matching = [
                    record for record in matching
                    if tuple(getattr(record[0], "domain", ()) or ()) == target_domain
                ]
            if len(matching) != 1:
                target_indices = [
                    index
                    for state_slice in target_slices
                    for index in range(state_slice.start, state_slice.stop)
                ]
                if name == _LUMPED_TEMPERATURE_VARIABLE and not source_records:
                    if source_has_temperature:
                        raise ValueError("source thermal field is not uniquely mappable")
                    if len(target_indices) != 1 or target_indices[0] >= target_rhs:
                        raise ValueError("new lumped temperature field is not one differential state")
                    temperature_index = target_indices[0]
                    target_scale = _evaluate_scale(
                        target_variable.scale,
                        inputs=target_inputs,
                        size=1,
                        label="lumped temperature target scale",
                    )
                    target_reference = _evaluate_scale(
                        target_variable.reference,
                        inputs=target_inputs,
                        size=1,
                        label="lumped temperature target reference",
                    )
                    physical_initial = float(
                        target_reference[0] + target_scale[0] * target_y0[temperature_index]
                    )
                    if not math.isclose(
                        physical_initial,
                        float(initial_temperature_k),
                        rel_tol=0.0,
                        abs_tol=1e-10,
                    ):
                        raise ValueError(
                            "named thermal handoff target does not contain the registered initial temperature"
                        )
                    thermal_handoff = {
                        "source_temperature_state_present": False,
                        "target_temperature_state_name": name,
                        "target_temperature_state_index": int(temperature_index),
                        "temperature_k": physical_initial,
                        "mapping": "registered_initial_temperature_from_parameter_values",
                    }
                    continue
                if name in target_diagnostic_names and not source_records:
                    if len(target_indices) != 1 or target_indices[0] >= target_rhs:
                        raise ValueError(
                            f"new Issue38 diagnostic state {name!r} is not one differential state"
                        )
                    initial_value = float(target_y0[target_indices[0]])
                    if initial_value != 0.0:
                        raise ValueError(
                            f"new Issue38 diagnostic state {name!r} must start at zero"
                        )
                    diagnostic_state_mappings.append({
                        "variable_name": name,
                        "target_state_index": int(target_indices[0]),
                        "initial_value": initial_value,
                        "mapping": "new_diagnostic_accumulator_initialized_to_zero",
                    })
                    continue
                if source_records:
                    raise ValueError(
                        f"native source field {name!r} does not map uniquely to target state length {target_length}"
                    )
                if any(index < target_rhs for index in target_indices):
                    raise ValueError(f"source solution is missing differential state field {name!r}")
                continue

            source_variable, source_slices, source_length = matching[0]
            source_native = np.concatenate([
                source_state[state_slice] for state_slice in source_slices
            ])
            if source_native.size != source_length or source_native.size != target_length:
                raise ValueError(f"native source field {name!r} has inconsistent slice length")
            source_scale = _evaluate_scale(
                source_variable.scale,
                inputs=source_inputs,
                size=source_length,
                label=f"{name} source scale",
            )
            source_reference = _evaluate_scale(
                source_variable.reference,
                inputs=source_inputs,
                size=source_length,
                label=f"{name} source reference",
            )
            target_scale = _evaluate_scale(
                target_variable.scale,
                inputs=target_inputs,
                size=target_length,
                label=f"{name} target scale",
            )
            target_reference = _evaluate_scale(
                target_variable.reference,
                inputs=target_inputs,
                size=target_length,
                label=f"{name} target reference",
            )
            physical = source_reference + source_scale * source_native
            if name == "Porosity times concentration [mol.m-3]":
                physical = physical * float(electrolyte_multiplier)
            target_native = (physical - target_reference) / target_scale
            offset = 0
            for state_slice in target_slices:
                width = state_slice.stop - state_slice.start
                target_y0[state_slice] = target_native[offset:offset + width]
                offset += width
            if offset != target_length:
                raise ValueError(f"target field {name!r} did not fill its complete state range")
            if name == _LUMPED_TEMPERATURE_VARIABLE:
                thermal_handoff = {
                    "source_temperature_state_present": True,
                    "target_temperature_state_name": name,
                    "temperature_k_min": float(np.min(physical)),
                    "temperature_k_max": float(np.max(physical)),
                    "mapping": "named_native_temperature_field",
                }
    if not np.isfinite(target_y0).all():
        raise ValueError("mapped fresh y0 contains nonfinite state values")
    if thermal_handoff is None:
        raise ValueError("lumped thermal state identity was not included in the handoff audit")
    return target_y0, {
        "source_state_count": source_size,
        "target_state_count": target_size,
        "thermal_state": thermal_handoff,
        "issue38_flux_diagnostic_state_mappings": diagnostic_state_mappings,
        "electrolyte_multiplier": float(electrolyte_multiplier),
    }


@contextmanager
def _issue38_thermal_remapper(forward):
    """Scope named thermal mapping around the inherited serial solver call."""
    import cccv_simulation.step_runtime_cache as runtime_cache_module

    original = runtime_cache_module.remap_solution_to_discretised_y0
    with _THERMAL_REMAP_LOCK:
        def remap(source_solution, target_model, *, electrolyte_multiplier, inputs=None):
            target_slices = getattr(target_model, "y_slices", None)
            has_named_temperature = (
                isinstance(target_slices, Mapping)
                and any(
                    getattr(variable, "name", None) == _LUMPED_TEMPERATURE_VARIABLE
                    for variable in target_slices
                )
            )
            if not has_named_temperature:
                return original(
                    source_solution,
                    target_model,
                    electrolyte_multiplier=electrolyte_multiplier,
                    inputs=inputs,
                )
            mapped, audit = _remap_solution_to_discretised_y0_with_thermal_state(
                source_solution,
                target_model,
                electrolyte_multiplier=electrolyte_multiplier,
                inputs=inputs,
                initial_temperature_k=float(
                    forward.parameter_values["Initial temperature [K]"]
                ),
            )
            forward.thermal_state_handoff_audit.append(audit)
            return mapped

        runtime_cache_module.remap_solution_to_discretised_y0 = remap
        try:
            yield
        finally:
            runtime_cache_module.remap_solution_to_discretised_y0 = original


def _initialise_wetted_domain_from_state_with_thermal(
    model,
    source_solution,
    *,
    fraction_before: float,
    fraction_after: float,
    liquid_lithium_before_mol: float,
    liquid_lithium_after_mol: float,
) -> dict[str, Any]:
    """Map only the named opt-in isothermal-to-lumped native state transition."""
    import pybamm
    from cccv_simulation.wetted_domain import initialise_wetted_domain_from_state

    if not isinstance(source_solution, pybamm.Solution) or not source_solution.all_models:
        raise TypeError("thermal handoff requires a native PyBaMM source Solution")
    source_model = source_solution.all_models[-1]
    source_options = dict(source_model.options)
    target_options = dict(model.options)
    source_thermal = source_options.get("thermal")
    target_thermal = target_options.get("thermal")
    if not _thermal_transition_options_match(source_options, target_options):
        raise ValueError("thermal state mapping accepts only identical mechanisms with isothermal-to-lumped thermal options")
    source_rhs = getattr(source_model, "len_rhs", None)
    source_state_count = getattr(source_model, "len_rhs_and_alg", None)
    if source_thermal == "isothermal" and (source_rhs != 152 or source_state_count not in (180, 181)):
        raise ValueError("isothermal source must have the registered 152 differential-state layout")
    if source_thermal == "lumped":
        _negative_jtot_state_mapping(
            source_model,
            allow_cv=source_state_count == getattr(source_model, "len_rhs", 0) + 29,
            thermal_enabled=True,
        )
    try:
        source_inputs = dict(source_solution.all_inputs[-1])
    except (AttributeError, IndexError, TypeError):
        source_inputs = {}
    if ACCESSIBLE_DOMAIN_INPUT in source_inputs:
        source_fraction = float(source_inputs[ACCESSIBLE_DOMAIN_INPUT])
        if not math.isclose(source_fraction, float(fraction_before), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("source accessible-domain fraction differs from thermal handoff")
    elif float(fraction_before) != 1.0:
        raise ValueError("an original full-domain source must use fraction_before=1")
    if ACCESSIBLE_DOMAIN_INPUT not in model.variables or not hasattr(model.param, "physical_electrode_area"):
        raise ValueError("target model does not implement the accessible-domain area contract")
    if not (0 < float(fraction_after) <= float(fraction_before) <= 1):
        raise ValueError("thermal handoff accessible fractions are invalid")
    old_li = float(liquid_lithium_before_mol)
    new_li = float(liquid_lithium_after_mol)
    if not all(math.isfinite(value) and value > 0 for value in (old_li, new_li)):
        raise ValueError("thermal handoff requires finite positive liquid lithium amounts")
    electrolyte = [
        variable for variable in model.initial_conditions
        if getattr(variable, "name", None) == "Porosity times concentration [mol.m-3]"
    ]
    if len(electrolyte) != 1:
        raise ValueError("thermal target requires exactly one whole-cell electrolyte amount state")
    inputs = {ACCESSIBLE_DOMAIN_INPUT: float(fraction_after)}
    if getattr(model, "_issue38_flux_diagnostic_accumulators", None) is None:
        model.set_initial_conditions_from(source_solution, inputs=inputs)
    multiplier = (new_li / old_li) * (float(fraction_before) / float(fraction_after))
    model.initial_conditions[electrolyte[0]] = (
        multiplier * model.initial_conditions[electrolyte[0]]
    )
    return {
        "fraction_before": float(fraction_before),
        "fraction_after": float(fraction_after),
        "required_inputs": inputs,
        "liquid_lithium_before_mol": old_li,
        "liquid_lithium_after_mol": new_li,
        "electrolyte_concentration_multiplier": multiplier,
        "local_solid_states_modified": False,
        "source_state_vectors_modified": False,
        "thermal_state_transition": [source_thermal, target_thermal],
        "mixing_hypothesis": "uniform_multiplier_preserves_electrolyte_profile_shape",
        "solver_executed": False,
    }


def _initialise_wetted_domain_from_state_native_vector(
    model,
    source_solution,
    *,
    fraction_before: float,
    fraction_after: float,
    liquid_lithium_before_mol: float,
    liquid_lithium_after_mol: float,
) -> dict[str, Any]:
    """Record the handoff while leaving native-state remapping to StepRuntimeCache."""
    import pybamm

    from cccv_simulation.wetting import WETTING_INPUT

    if not isinstance(source_solution, pybamm.Solution) or not source_solution.all_models:
        raise TypeError("native-vector handoff requires a native PyBaMM source Solution")
    source_model = source_solution.all_models[-1]
    if dict(source_model.options) != dict(model.options):
        raise ValueError("native-vector handoff requires identical source and target model mechanisms")
    if WETTING_INPUT in dict(source_solution.all_inputs[-1]):
        raise ValueError("the earlier porosity/utilisation wetting model is not an accessible-domain state")
    if ACCESSIBLE_DOMAIN_INPUT not in model.variables or not hasattr(
        model.param, "physical_electrode_area"
    ):
        raise ValueError("target model does not implement the accessible-domain area contract")
    before = float(fraction_before)
    after = float(fraction_after)
    if not (0.0 < after <= before <= 1.0):
        raise ValueError("native-vector handoff accessible fractions are invalid")
    source_inputs = dict(source_solution.all_inputs[-1])
    if ACCESSIBLE_DOMAIN_INPUT in source_inputs:
        source_fraction = float(source_inputs[ACCESSIBLE_DOMAIN_INPUT])
        if not math.isclose(source_fraction, before, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("source accessible-domain fraction differs from the declared handoff")
    elif before != 1.0:
        raise ValueError("an original full-domain source must have fraction_before=1")
    old_li = float(liquid_lithium_before_mol)
    new_li = float(liquid_lithium_after_mol)
    if not all(math.isfinite(value) and value > 0 for value in (old_li, new_li)):
        raise ValueError("native-vector handoff requires finite positive liquid lithium amounts")
    electrolyte = [
        variable for variable in model.initial_conditions
        if getattr(variable, "name", None) == "Porosity times concentration [mol.m-3]"
    ]
    if len(electrolyte) != 1:
        raise ValueError("native-vector target requires exactly one whole-cell electrolyte amount state")
    multiplier = (new_li / old_li) * (before / after)
    return {
        "fraction_before": before,
        "fraction_after": after,
        "required_inputs": {ACCESSIBLE_DOMAIN_INPUT: after},
        "liquid_lithium_before_mol": old_li,
        "liquid_lithium_after_mol": new_li,
        "electrolyte_concentration_multiplier": multiplier,
        "local_solid_states_modified": False,
        "source_state_vectors_modified": False,
        "model_initial_conditions_modified": False,
        "mixing_hypothesis": "uniform_multiplier_preserves_electrolyte_profile_shape",
        "native_state_mapping": "StepRuntimeCache.remap_solution_to_discretised_y0",
        "solver_executed": False,
    }


def _constant_scalar_value(value: Any, *, label: str) -> float:
    try:
        raw = value.evaluate() if callable(getattr(value, "evaluate", None)) else value
        array = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"negative-jtot {label} must evaluate to a scalar") from exc
    if array.size != 1:
        raise ValueError(f"negative-jtot {label} must evaluate to a scalar")
    result = float(array.reshape(-1)[0])
    if not math.isfinite(result):
        raise ValueError(f"negative-jtot {label} must be finite")
    return result


def _temperature_state_rhs_to_k_s(rhs_state_per_s: float, state_scale_k: float) -> float:
    """Convert PyBaMM's scaled temperature-state RHS to physical K/s."""
    return float(rhs_state_per_s) * float(state_scale_k)


def _named_state_slices(y_slices, *, variable_name: str, state_count: int):
    matches = []
    indices = set()
    for variable, slices in y_slices.items():
        if getattr(variable, "name", None) != variable_name:
            continue
        if not isinstance(slices, (list, tuple)) or not slices:
            raise ValueError(f"{variable_name!r} has no discretised y_slices")
        ranges = []
        for state_slice in slices:
            if not isinstance(state_slice, slice):
                raise ValueError(f"{variable_name!r} y_slices contain a non-slice mapping")
            start, stop, step = state_slice.start, state_slice.stop, state_slice.step
            if (
                isinstance(start, bool) or not isinstance(start, (int, np.integer))
                or isinstance(stop, bool) or not isinstance(stop, (int, np.integer))
                or step not in (None, 1)
                or start < 0 or stop < start or stop > state_count
            ):
                raise ValueError(f"{variable_name!r} y_slices contain an invalid state range")
            ranges.append([int(start), int(stop)])
            indices.update(range(int(start), int(stop)))
        matches.append((variable, ranges))
    return matches, tuple(sorted(indices))


def _negative_jtot_state_mapping(
    model, *, allow_cv: bool = False, allow_arbitrary_mesh: bool = False,
    thermal_enabled: bool = False,
) -> dict[str, Any]:
    rhs_count = getattr(model, "len_rhs", None)
    alg_count = getattr(model, "len_alg", None)
    state_count = getattr(model, "len_rhs_and_alg", None)
    counts = (rhs_count, alg_count, state_count)
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in counts):
        raise ValueError("negative-jtot atol requires discretised 180-state model dimensions")
    rhs_count, alg_count, state_count = map(int, counts)
    diagnostic_names = tuple(
        getattr(model, "_issue38_flux_diagnostic_accumulators", {}).get(
            "state_variable_names", ()
        )
    )
    if thermal_enabled:
        if allow_arbitrary_mesh:
            raise ValueError("lumped thermal jtot mapping requires the registered state layout")
        expected_rhs = 153 + len(diagnostic_names)
        no_cv_count = expected_rhs + 28
        cv_count = expected_rhs + 29
        if rhs_count != expected_rhs or state_count not in (no_cv_count, cv_count) or alg_count != state_count - rhs_count:
            raise ValueError(
                "lumped thermal negative-jtot mapping requires the registered thermal and "
                "named diagnostic state layout"
            )
        thermal_mapping = _thermal_state_identity(model)
        if not allow_cv and state_count != no_cv_count:
            raise ValueError("non-CV lumped thermal model has an unexpected algebraic state")
    elif allow_arbitrary_mesh:
        if rhs_count <= 0 or alg_count <= 0 or state_count != rhs_count + alg_count:
            raise ValueError("mesh-aware negative-jtot atol requires positive matching rhs/alg counts")
    else:
        if rhs_count != 152:
            raise ValueError("negative-jtot atol requires 152 differential states")
        if allow_cv:
            if state_count not in (180, 181) or alg_count != state_count - rhs_count:
                raise ValueError("CV-aware negative-jtot atol requires 180 or 181 states with matching algebraic count")
        elif (rhs_count, alg_count, state_count) != (152, 28, 180):
            raise ValueError("negative-jtot atol requires 180 states split as 152 differential + 28 algebraic")

    y_slices = getattr(model, "y_slices", None)
    if not isinstance(y_slices, Mapping):
        raise ValueError("negative-jtot atol requires discretised model y_slices")
    matches, indices = _named_state_slices(
        y_slices, variable_name=_NEGATIVE_JTOT_VARIABLE, state_count=state_count
    )
    if not matches:
        raise ValueError("negative-jtot state identity is absent from discretised y_slices")
    aliases = []
    for variable, ranges in matches:
        scale = _constant_scalar_value(getattr(variable, "scale", None), label="scale")
        reference = _constant_scalar_value(getattr(variable, "reference", None), label="reference")
        if scale != 1.0 or reference != 0.0:
            raise ValueError("negative-jtot state must have scale 1 and reference 0")
        aliases.append({
            "class": type(variable).__name__,
            "ranges": ranges,
            "scale": scale,
            "reference": reference,
        })
    if allow_arbitrary_mesh:
        if (
            len(indices) == 0
            or indices != tuple(range(indices[0], indices[0] + len(indices)))
            or indices[0] < rhs_count
            or indices[-1] >= state_count
        ):
            raise ValueError("mesh-aware negative-jtot state identity must map to contiguous algebraic indices")
    elif (
        len(indices) != 5
        or indices != tuple(range(indices[0], indices[0] + 5))
        or indices[0] < rhs_count
        or indices[-1] >= state_count
    ):
        raise ValueError("negative-jtot state identity must map to five contiguous algebraic indices")

    cv_aliases, cv_indices = _named_state_slices(
        y_slices, variable_name=_CV_CURRENT_VARIABLE, state_count=state_count
    )
    if allow_arbitrary_mesh:
        if cv_indices:
            if not allow_cv:
                raise ValueError("non-CV mesh-aware model unexpectedly contains a Current variable state")
            if len(cv_indices) != 1 or cv_indices[0] < rhs_count or cv_indices[0] >= state_count:
                raise ValueError("mesh-aware CV model must map one algebraic Current variable [A] state")
            if cv_indices[0] in indices:
                raise ValueError("CV Current variable [A] state overlaps negative-jtot state indices")
    elif thermal_enabled:
        if state_count == no_cv_count:
            if cv_indices:
                raise ValueError("181-state lumped thermal model unexpectedly contains a Current variable state")
        else:
            if (
                len(cv_indices) != 1
                or cv_indices[0] < rhs_count
                or cv_indices[0] >= state_count
            ):
                raise ValueError("182-state lumped thermal CV model must map one algebraic Current variable [A] state")
            if cv_indices[0] in indices:
                raise ValueError("CV Current variable [A] state overlaps negative-jtot state indices")
            if len(cv_aliases) == 0:
                raise ValueError("182-state lumped thermal CV model has no Current variable [A] identity")
    else:
        if not allow_cv and indices != _NEGATIVE_JTOT_STATE_INDICES:
            raise ValueError("negative-jtot state identity must map exactly to indices 152:157")
        if allow_cv and state_count == 180:
            if cv_indices:
                raise ValueError("180-state CV-aware model unexpectedly contains a Current variable state")
            if indices != _NEGATIVE_JTOT_STATE_INDICES:
                raise ValueError("180-state CV-aware model must map negative-jtot to indices 152:157")
        elif allow_cv:
            if len(cv_indices) != 1 or cv_indices[0] < rhs_count or cv_indices[0] >= state_count:
                raise ValueError("181-state CV model must map one algebraic Current variable [A] state")
            if cv_indices[0] in indices:
                raise ValueError("CV Current variable [A] state overlaps negative-jtot state indices")
            if len(cv_aliases) == 0:
                raise ValueError("181-state CV model has no Current variable [A] identity")

    return {
        "state_count": state_count,
        "rhs_count": rhs_count,
        "alg_count": alg_count,
        "state_indices": list(indices),
        "variable_name": _NEGATIVE_JTOT_VARIABLE,
        "variable_aliases": aliases,
        "scale": 1.0,
        "reference": 0.0,
        "cv_current_variable_name": _CV_CURRENT_VARIABLE,
        "cv_current_state_indices": list(cv_indices),
        "cv_current_variable_aliases": [
            {"class": type(variable).__name__, "ranges": ranges}
            for variable, ranges in cv_aliases
        ],
        "issue38_flux_diagnostic_state_count": len(diagnostic_names),
        **({"thermal_state": thermal_mapping} if thermal_enabled else {}),
    }


def _solver_base_atol(solver, *, allow_arbitrary_base_atol: bool = False) -> float:
    value = getattr(solver, "atol", None)
    result = _constant_scalar_value(value, label="base solver atol")
    if allow_arbitrary_base_atol:
        if result <= 0.0:
            raise ValueError("mesh-aware negative-jtot atol requires a positive scalar solver atol")
        return result
    if result != _NEGATIVE_JTOT_BASE_ATOL:
        raise ValueError("negative-jtot atol requires the registered scalar solver atol=1e-12")
    return result


def _install_negative_jtot_atol(
    model,
    *,
    solver,
    candidate: float,
    allow_cv: bool = False,
    allow_arbitrary_mesh: bool = False,
    thermal_enabled: bool = False,
    previous=None,
) -> dict[str, Any]:
    mapping = _negative_jtot_state_mapping(
        model, allow_cv=allow_cv, allow_arbitrary_mesh=allow_arbitrary_mesh,
        thermal_enabled=thermal_enabled,
    )
    base_atol = _solver_base_atol(solver, allow_arbitrary_base_atol=allow_arbitrary_mesh)
    current = getattr(model, "atol", None)
    state_count = mapping["state_count"]
    if previous is not None:
        if previous["model"] is not model or previous["candidate"] != candidate:
            raise RuntimeError("negative-jtot atol model cache identity changed")
        if not isinstance(current, np.ndarray) or not np.array_equal(current, previous["applied_atol"]):
            raise ValueError("model.atol changed after the negative-jtot candidate was applied")
        baseline = previous["baseline_atol"]
        initial_source = previous["initial_source"]
        applied = previous["applied_atol"]
    else:
        initial_source = "model.atol"
        if current is None:
            baseline = np.full(state_count, base_atol, dtype=np.float64)
            initial_source = "solver.atol"
        else:
            if not isinstance(current, np.ndarray):
                raise ValueError("discretised model.atol must be a numpy ndarray")
            if current.ndim != 1 or current.shape != (state_count,):
                raise ValueError(f"model.atol must have shape ({state_count},)")
            if not np.issubdtype(current.dtype, np.number):
                raise ValueError("model.atol must contain numeric values")
            baseline = np.asarray(current, dtype=np.float64).copy()
        if baseline.shape != (state_count,) or not np.isfinite(baseline).all():
            raise ValueError(f"base model atol must be a finite {state_count}-entry array")
        if not np.all(baseline == base_atol):
            if allow_arbitrary_mesh:
                raise ValueError(f"every base model atol entry must equal {base_atol}")
            raise ValueError("every base model atol entry must equal 1e-12")
        applied = baseline.copy()
        applied[np.asarray(mapping["state_indices"], dtype=np.int64)] = candidate
        model.atol = applied

    return {
        **mapping,
        "negative_jtot_atol_allow_cv": allow_cv,
        "negative_jtot_atol_mesh_aware": allow_arbitrary_mesh,
        "negative_jtot_atol_thermal_enabled": thermal_enabled,
        "initial_source": initial_source,
        "base_atol": float(base_atol),
        "negative_jtot_atol_a_m2": candidate,
        "unchanged_count": state_count - len(mapping["state_indices"]),
        "cv_current_atol_values": [
            float(baseline[index]) for index in mapping["cv_current_state_indices"]
        ],
        "applied_before_solver_setup": True,
        "model_atol_values_at_state_indices": applied[
            np.asarray(mapping["state_indices"], dtype=np.int64)
        ].tolist(),
        "_cache": {
            "model": model,
            "candidate": candidate,
            "baseline_atol": baseline,
            "applied_atol": applied.copy(),
            "initial_source": initial_source,
        },
    }


def _total_lithium(solid, boundary, mechanical_lam_increment_mol):
    return (
        sum(asdict(solid).values()) + sum(asdict(boundary.dry_solid_increment).values())
        + boundary.local.jelly_roll_lithium_mol + boundary.local.reservoir_lithium_mol
        + mechanical_lam_increment_mol
    )


def scope_wetted_domain_observables(
    observables: Mapping[str, Any], *, accessible_fraction: float, dry_pore_volume_m3: float,
) -> dict:
    """Convert the extractor's full-area pore formula to the current wet domain.

    DFN Li amounts and loss increments already use accessible area. Only the
    pore formula, computed with fixed AREA by the original extractor, changes.
    """
    fraction, dry = float(accessible_fraction), float(dry_pore_volume_m3)
    if not math.isfinite(fraction) or not 0 < fraction <= 1 or not math.isfinite(dry) or dry < 0:
        raise ValueError("invalid accessible fraction or dry pore volume")
    if observables.get("pore_volume_scope") is not None or observables.get("liquid_filled_pore_volume_m3") is not None:
        raise ValueError("pore scope was already changed or belongs to the earlier wetting model")
    reference = tuple(map(float, observables["pore_volume_m3"]))
    if len(reference) != 2 or not all(math.isfinite(v) and v > 0 for v in reference):
        raise ValueError("two positive pore-volume endpoints are required")
    wet = tuple(fraction * v for v in reference)
    result = dict(observables)
    result.update({
        "full_area_reference_pore_volume_m3": reference,
        "pore_volume_m3": wet,
        "liquid_filled_pore_volume_m3": wet,
        "physical_total_pore_volume_m3": tuple(dry + v for v in wet),
        "pore_volume_scope": "accessible_domain_only",
        "dry_pore_volume_m3": dry,
        "accessible_domain_fraction": fraction,
        "porosity_semantics": "fully_wetted_accessible_domain_with_separate_dry_pores",
        "lithium_amounts_scaled_again": False,
    })
    return result


def _fraction_from_solution(solution) -> float:
    values = np.asarray(solution[ACCESSIBLE_DOMAIN_INPUT].entries, dtype=float).reshape(-1)
    if not values.size or not np.isfinite(values).all() or not 0 < values[0] <= 1:
        raise ValueError("solution has no valid accessible-domain fraction")
    if not np.allclose(values, values[0], rtol=0, atol=1e-12):
        raise ValueError("accessible fraction changed inside a constant-domain batch")
    return float(values[0])


def extract_wetted_domain_observables(solution, *, dry_pore_volume_m3: float) -> dict:
    return scope_wetted_domain_observables(
        extract_joule_mj1_dryout_observables(solution),
        accessible_fraction=_fraction_from_solution(solution),
        dry_pore_volume_m3=dry_pore_volume_m3,
    )


def _solid_amounts(
    negative_particles_mol: float,
    positive_particles_mol: float,
    reader,
    *,
    fraction: float,
    lithium_per_sei_mole: float,
) -> SolidLithiumInventory:
    volume = AREA * L_N * fraction
    return SolidLithiumInventory(
        negative_particles_mol,
        positive_particles_mol,
        volume * lithium_per_sei_mole * reader("X-averaged negative SEI concentration [mol.m-3]"),
        volume * lithium_per_sei_mole * reader("X-averaged negative SEI on cracks concentration [mol.m-3]"),
        volume * reader("X-averaged negative lithium plating concentration [mol.m-3]"),
        volume * reader("X-averaged negative dead lithium concentration [mol.m-3]"),
    )


def extract_wetted_solid_lithium(solution, *, lithium_per_sei_mole: float) -> SolidLithiumInventory:
    z_sei = float(lithium_per_sei_mole)
    if not math.isfinite(z_sei) or z_sei <= 0:
        raise ValueError("explicit positive Li/SEI stoichiometry is required")
    fraction = _fraction_from_solution(solution)

    def last(name):
        values = np.asarray(solution[name].entries, dtype=float).reshape(-1)
        if not values.size or not np.isfinite(values).all():
            raise ValueError(f"nonfinite solid inventory variable {name}")
        return float(values[-1])

    neg_particles_mol = float(
        extract_solution_electrode_solid_lithium_mol(
            solution, "negative", accessible_fraction=fraction
        )[-1]
    )
    pos_particles_mol = float(
        extract_solution_electrode_solid_lithium_mol(
            solution, "positive", accessible_fraction=fraction
        )[-1]
    )
    return _solid_amounts(
        neg_particles_mol,
        pos_particles_mol,
        last,
        fraction=fraction,
        lithium_per_sei_mole=z_sei,
    )


def _run_coupled_boundary_cycle(
    runner, *, cycle_number, forward_call, boundary, mechanical_lam_increment_mol,
    ec_partial_molar_volume_m3_mol, rpt_cycle=None,
    reaction_lithium_identity_policy: str = "reject",
    anode_overhang_params=None,
    anode_overhang_state=None,
) -> dict:
    """Apply the shared physical and inventory acceptance gates to one batch."""
    if reaction_lithium_identity_policy not in ("reject", "record"):
        raise ValueError("reaction_lithium_identity_policy must be reject or record")
    if not isinstance(boundary, AccessibleDomainBoundary):
        raise TypeError("an explicit accessible boundary is required")
    lam_before = float(mechanical_lam_increment_mol)
    ec_volume = float(ec_partial_molar_volume_m3_mol)
    if not math.isfinite(lam_before) or lam_before < 0:
        raise ValueError("mechanical LAM increment must be finite and nonnegative")
    if not math.isfinite(ec_volume) or ec_volume <= 0:
        raise ValueError("EC molar volume must be finite and positive")
    if (anode_overhang_params is None) != (anode_overhang_state is None):
        raise ValueError("anode overhang parameters and state must be supplied together")
    if anode_overhang_params is not None:
        from cccv_simulation.anode_overhang import (
            AnodeOverhangParameters,
            AnodeOverhangState,
        )

        if not isinstance(anode_overhang_params, AnodeOverhangParameters):
            raise TypeError("anode_overhang_params must be AnodeOverhangParameters")
        if not isinstance(anode_overhang_state, AnodeOverhangState):
            raise TypeError("anode_overhang_state must be AnodeOverhangState")
        anode_overhang_state.validate(anode_overhang_params)
    handoff = runner.handoff
    if (
        abs(boundary.accessible_fraction - handoff.target_fraction) > 1e-12
        or abs(boundary.local.jelly_roll_lithium_mol - handoff.target_liquid_lithium_mol)
        > runner.amount_tolerance_mol
        or abs(boundary.local.pore_volume_m3 - handoff.target_pore_volume_m3)
        > runner.volume_tolerance_m3
    ):
        raise ValueError("cycle boundary differs from mapped handoff")

    result = {
        "cycle_number": cycle_number,
        "handoff": asdict(handoff),
        "status": "cycle_solver_failed",
        "accepted_for_continuation": False,
    }
    if rpt_cycle is not None:
        result["rpt_cycle"] = rpt_cycle
    forward = forward_call()
    result["forward"] = {
        name: value for name, value in forward.items()
        if name not in ("continuation_solution", "final_state")
    }
    if forward["status"] != "completed":
        return result

    solution = forward["continuation_solution"].cycles[-1]
    observed = extract_wetted_domain_observables(
        solution, dry_pore_volume_m3=boundary.dry_pore_volume_m3,
    )
    result["dryout_observables"] = observed
    if getattr(runner, "volume_diagnostic", False):
        from cccv_simulation.volume_observation import extract_volume_diagnostic

        observed["volume_diagnostic"] = extract_volume_diagnostic(solution)
    if not observed["physical_state_valid"]:
        result["status"] = "cycle_physical_state_rejected"
        return result
    solid_end = extract_wetted_solid_lithium(
        solution,
        lithium_per_sei_mole=float(
            runner.parameter_values["Ratio of lithium moles to SEI moles"]
        ),
    )
    transition = advance_accessible_domain_boundary(
        boundary, observed, solid_end,
        sei_partial_molar_volume_m3_mol=float(
            runner.parameter_values["SEI partial molar volume [m3.mol-1]"]
        ),
        lithium_metal_partial_molar_volume_m3_mol=(
            runner.parameter_values["Lithium metal partial molar volume [m3.mol-1]"]
        ),
        ec_partial_molar_volume_m3_mol=ec_volume,
        amount_tolerance_mol=runner.amount_tolerance_mol,
        volume_tolerance_m3=runner.volume_tolerance_m3,
        reaction_lithium_identity_policy=reaction_lithium_identity_policy,
        **(
            {"metal_porosity_lambda": getattr(runner, "metal_porosity_lambda", 1.0)}
            if getattr(runner, "metal_porosity_lambda", 1.0) != 1.0
            else {}
        ),
    )
    result["boundary_update"] = transition
    if not transition.accepted:
        result["status"] = "cycle_boundary_rejected"
        return result
    lam_after = lam_before + sum(
        observed["loss_increments_mol"][name]
        for name in ("negative_lam_lithium_loss_mol", "positive_lam_lithium_loss_mol")
    )
    if anode_overhang_params is None:
        residual = (
            _total_lithium(transition.solid_transfer.wetted, transition.state, lam_after)
            - _total_lithium(handoff.target_solid_lithium, boundary, lam_before)
        )
    else:
        from cccv_simulation.anode_overhang import (
            extract_native_negative_stoichiometry,
            integrate_overhang_trajectory,
            project_solution_for_overhang,
        )

        raw_solution = forward["continuation_solution"].cycles[-1]
        try:
            cmax = float(
                runner.parameter_values["Maximum concentration in negative electrode [mol.m-3]"]
            )
            trajectory = extract_native_negative_stoichiometry(
                raw_solution, c_n_max_mol_m3=cmax
            )
            next_overhang_state, telemetry = integrate_overhang_trajectory(
                trajectory["times_s"],
                trajectory["theta_n"],
                parameters=anode_overhang_params,
                initial_state=anode_overhang_state,
            )
            projected_solution, projection = project_solution_for_overhang(
                raw_solution,
                runner=runner,
                delta_overhang_lithium_mol=(
                    next_overhang_state.lithium_mol - anode_overhang_state.lithium_mol
                ),
                target_boundary=transition.state,
            )
        except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
            result.update(
                status="anode_overhang_projection_rejected",
                accepted_for_continuation=False,
                failure_message=f"{type(exc).__name__}: {exc}",
            )
            return result

        corrected_solid = extract_wetted_solid_lithium(
            projected_solution,
            lithium_per_sei_mole=float(
                runner.parameter_values["Ratio of lithium moles to SEI moles"]
            ),
        )
        corrected_transfer = replace(
            transition.solid_transfer,
            wetted=corrected_solid,
        )
        transition = replace(transition, solid_transfer=corrected_transfer)
        result["boundary_update"] = transition
        forward["continuation_solution"] = projected_solution
        if forward.get("final_state") is not None:
            forward["final_state"] = projected_solution.last_state

        identity_handoff = WettedDomainHandoff(
            source_fraction=transition.state.accessible_fraction,
            target_fraction=transition.state.accessible_fraction,
            source_liquid_lithium_mol=transition.state.local.jelly_roll_lithium_mol,
            target_liquid_lithium_mol=transition.state.local.jelly_roll_lithium_mol,
            target_pore_volume_m3=transition.state.local.pore_volume_m3,
            target_solid_lithium=corrected_solid,
        )
        residual = (
            _total_lithium(corrected_solid, transition.state, lam_after)
            + next_overhang_state.lithium_mol
            - _total_lithium(handoff.target_solid_lithium, boundary, lam_before)
            - anode_overhang_state.lithium_mol
        )
        instantaneous = float(projection["instantaneous_lithium_residual_mol"])
        cumulative = (
            (next_overhang_state.cumulative_exchange_to_overhang_mol
             - anode_overhang_state.cumulative_exchange_to_overhang_mol)
            - (next_overhang_state.lithium_mol - anode_overhang_state.lithium_mol)
            + instantaneous
        )
        result["anode_overhang"] = {
            "parameters": anode_overhang_params.to_dict(),
            "state_before": anode_overhang_state.to_dict(),
            "state_after": next_overhang_state.to_dict(),
            "trajectory": {
                key: value for key, value in trajectory.items()
                if not isinstance(value, np.ndarray)
            },
            "telemetry": telemetry,
            "projection": projection,
            "identity_handoff": asdict(identity_handoff),
            "instantaneous_lithium_residual_mol": instantaneous,
            "cumulative_lithium_residual_mol": float(cumulative),
            "clipping_performed": False,
        }
        result["_anode_overhang_state"] = next_overhang_state
    result["whole_cell_lithium_balance_residual_mol"] = residual
    if not math.isfinite(residual) or (
        reaction_lithium_identity_policy == "reject"
        and abs(residual) > runner.amount_tolerance_mol
    ):
        result["status"] = "whole_cell_lithium_balance_rejected"
        return result
    result.update({
        "status": "completed",
        "accepted_for_continuation": True,
        "mechanical_lam_increment_mol": lam_after,
        "forward": forward,
    })
    return result


def _axial_cell_widths(simulation, *, expected_count: int) -> np.ndarray:
    """Return physical finite-volume widths in negative/separator/positive order."""
    mesh = getattr(simulation, "mesh", None)
    if mesh is None:
        raise ValueError("direct volume integrals require the discretised DFN mesh")
    widths = []
    for domain in ("negative electrode", "separator", "positive electrode"):
        try:
            edges = np.asarray(mesh[domain].edges, dtype=np.float64).reshape(-1)
        except (KeyError, AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"direct volume integral is missing mesh for {domain}") from exc
        domain_widths = np.diff(edges)
        if (
            domain_widths.size == 0
            or not np.isfinite(domain_widths).all()
            or np.any(domain_widths <= 0)
        ):
            raise ValueError(f"direct volume integral has invalid mesh widths for {domain}")
        widths.extend(domain_widths.tolist())
    result = np.asarray(widths, dtype=np.float64)
    if result.size != int(expected_count):
        raise ValueError(
            f"direct volume integral profile has {expected_count} entries but mesh has {result.size} cells"
        )
    return result


def _spatial_profile(variable, *, t: float, y: np.ndarray, inputs: Mapping[str, Any], label: str):
    try:
        values = np.asarray(variable.evaluate(t=t, y=y, inputs=inputs), dtype=np.float64).reshape(-1)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"could not evaluate spatial DFN variable {label!r}") from exc
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"spatial DFN variable {label!r} is empty or nonfinite")
    return values


def _direct_liquid_lithium_integral(
    *, built, simulation, state: np.ndarray, inputs: Mapping[str, Any], fraction: float
) -> dict[str, Any]:
    """Independently integrate eps_e*c_e and pore volume over the wetted DFN."""
    porosity = _spatial_profile(
        built.get_processed_variable_or_event("Porosity"),
        t=0,
        y=state,
        inputs=inputs,
        label="Porosity",
    )
    porosity_times_concentration = _spatial_profile(
        built.get_processed_variable_or_event("Porosity times concentration [mol.m-3]"),
        t=0,
        y=state,
        inputs=inputs,
        label="Porosity times concentration [mol.m-3]",
    )
    if porosity.shape != porosity_times_concentration.shape:
        raise ValueError("electrolyte porosity and eps_e*c_e profiles have different meshes")
    widths = _axial_cell_widths(simulation, expected_count=porosity.size)
    from configs.cell_specs.lg_mj1_spec import AREA

    pore_m3 = float(fraction) * float(AREA) * float(np.dot(widths, porosity))
    lithium_mol = float(
        fraction * AREA * np.dot(widths, porosity_times_concentration)
    )
    expected_lithium_mol = LIQUID_LITHIUM_CONCENTRATION_MOL_M3 * pore_m3
    return {
        "method": "direct_finite_volume_integral_eps_e_times_c_e_over_negative_separator_positive",
        "domain_order": ["negative electrode", "separator", "positive electrode"],
        "wetted_fraction_applied_once": float(fraction),
        "concentration_mol_m3": LIQUID_LITHIUM_CONCENTRATION_MOL_M3,
        "pore_volume_m3": pore_m3,
        "liquid_lithium_mol": lithium_mol,
        "implied_mean_li_concentration_mol_m3": lithium_mol / pore_m3,
        "expected_liquid_lithium_mol": expected_lithium_mol,
        "raw_liquid_lithium_difference_mol": lithium_mol - expected_lithium_mol,
        "liquid_lithium_matches_1200_mol_m3_times_current_native_pore": bool(
            math.isclose(lithium_mol, expected_lithium_mol, rel_tol=0.0, abs_tol=1e-12)
        ),
    }


def _lumped_thermal_equation_audit(
    *, built, simulation, state: np.ndarray, inputs: Mapping[str, Any], fraction: float,
    parameter_values: Any,
) -> dict[str, Any]:
    """Evaluate the processed temperature RHS against physical heat terms."""
    options = dict(getattr(built, "options", {}))
    if any(options.get(name) != value for name, value in _LUMPED_THERMAL_OPTIONS.items()):
        raise ValueError("processed DFN did not retain both lumped thermal options")

    def read(name: str) -> float:
        try:
            value = float(np.asarray(
                built.get_processed_variable_or_event(name).evaluate(
                    t=0, y=state, inputs=inputs
                ), dtype=np.float64
            ).item())
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"processed lumped thermal variable is unavailable: {name}") from exc
        if not math.isfinite(value):
            raise ValueError(f"processed lumped thermal variable is nonfinite: {name}")
        return value

    temperature_matches = [
        variable for variable in built.rhs
        if getattr(variable, "name", None) == _LUMPED_TEMPERATURE_VARIABLE
    ]
    if len(temperature_matches) != 1:
        raise ValueError("processed model must have one lumped temperature differential state")
    rhs_expression = built.rhs[temperature_matches[0]]
    try:
        rhs_state_per_s = float(np.asarray(
            rhs_expression.evaluate(t=0, y=state, inputs=inputs), dtype=np.float64
        ).item())
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError("processed lumped temperature RHS could not be evaluated") from exc
    # PyBaMM discretisation divides each differential equation by its state
    # scale. Restore physical temperature units before comparing to heat terms.
    temperature_scale_k = _constant_scalar_value(
        getattr(temperature_matches[0], "scale", None),
        label="lumped temperature state scale",
    )
    rhs_k_s = _temperature_state_rhs_to_k_s(rhs_state_per_s, temperature_scale_k)

    q_generation = read("Volume-averaged total heating [W.m-3]")
    q_cooling = read("Surface total cooling [W.m-3]")
    q_contact = read("Lumped contact resistance heating [W.m-3]")
    heat_capacity = read("Volume-averaged effective heat capacity [J.K-1.m-3]")
    volume = read("Cell thermal volume [m3]")
    expected_heat_capacity = float(parameter_values["Cell heat capacity [J.K-1.m-3]"])
    expected_volume = float(parameter_values["Cell volume [m3]"])
    expected_rhs = (fraction * q_generation + q_contact + q_cooling) / heat_capacity

    source_profile = _spatial_profile(
        built.get_processed_variable_or_event("Total heating [W.m-3]"),
        t=0,
        y=state,
        inputs=inputs,
        label="Total heating [W.m-3]",
    )
    widths = _axial_cell_widths(simulation, expected_count=source_profile.size)
    from configs.cell_specs.lg_mj1_spec import AREA

    n_parallel = float(parameter_values["Number of electrodes connected in parallel to make a cell"])
    local_heat_power_w = n_parallel * float(AREA) * float(np.dot(widths, source_profile))
    represented_heat_power_w = q_generation * volume
    local_heat_error_w = local_heat_power_w - represented_heat_power_w
    rhs_tolerance = 1e-12 * max(1.0, abs(expected_rhs), abs(rhs_k_s))
    source_tolerance = 1e-10 * max(1.0, abs(local_heat_power_w), abs(represented_heat_power_w))
    if not math.isclose(heat_capacity, expected_heat_capacity, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError("processed lumped heat capacity differs from C_cell/V_cell")
    if not math.isclose(volume, expected_volume, rel_tol=0.0, abs_tol=1e-15):
        raise ValueError("processed lumped thermal volume differs from the physical cell volume")
    if abs(rhs_k_s - expected_rhs) > rhs_tolerance:
        raise ValueError("processed lumped temperature RHS does not match wet heat and physical cooling")
    if abs(local_heat_error_w) > source_tolerance:
        raise ValueError("local DFN heat-source integral differs from the processed volume average")
    return {
        "model_options": {name: options.get(name) for name in _LUMPED_THERMAL_OPTIONS},
        "processed_temperature_rhs_k_s": rhs_k_s,
        "processed_temperature_state_rhs_per_s": rhs_state_per_s,
        "temperature_state_scale_k": temperature_scale_k,
        "recomputed_temperature_rhs_k_s": expected_rhs,
        "temperature_rhs_abs_difference_k_s": abs(rhs_k_s - expected_rhs),
        "cell_heat_capacity_j_k": expected_heat_capacity * expected_volume,
        "cell_volume_m3": volume,
        "volumetric_heat_capacity_j_m3_k": heat_capacity,
        "expected_volumetric_heat_capacity_j_m3_k": expected_heat_capacity,
        "heat_generation_w_m3": q_generation,
        "wet_heat_generation_factor": float(fraction),
        "heat_generation_power_before_wet_factor_w": represented_heat_power_w,
        "heat_generation_power_after_wet_factor_w": fraction * represented_heat_power_w,
        "local_heat_source_integral_w": local_heat_power_w,
        "local_heat_source_integral_error_w": local_heat_error_w,
        "contact_heating_w_m3": q_contact,
        "signed_cooling_w_m3": q_cooling,
        "cooling_area_m2": float(parameter_values["Cell cooling surface area [m2]"]),
        "cell_thermal_volume_is_physical": True,
        "cooling_area_is_physical": True,
        "wet_fraction_applied_to_heat_generation_once": True,
        "wet_fraction_applied_to_cell_capacity_or_cooling": False,
        "processed_rhs_passed": True,
        "local_heat_source_recomputation_passed": True,
    }


def wetted_audit_runtime_kwargs(
    forward: Any, *, model: Any, solver: Any, var_pts: Any
) -> dict[str, Any]:
    """Return the Issue #36 runtime cache and strict key for a wetted-domain audit.

    Production forwards always carry a StepRuntimeCache. Lightweight test
    doubles that lack one get a fresh single-use cache keyed by their model
    identity so the uncached Simulation fallback can never run.
    """
    from cccv_simulation.step_runtime_cache import StepRuntimeCache

    cache = getattr(forward, "step_runtime_cache", None) if forward is not None else None
    if not isinstance(cache, StepRuntimeCache):
        cache = StepRuntimeCache()
    runtime_key_fn = getattr(forward, "runtime_context_key", None) if forward is not None else None
    base_ready = forward is not None and all(
        hasattr(forward, name)
        for name in (
            "_runtime_full_parameter_values",
            "_runtime_log10_7d_parameters",
            "parameter_values",
            "solver",
            "var_pts",
        )
    )
    if callable(runtime_key_fn) and base_ready:
        context_key = runtime_key_fn()
    else:
        context_key = StepRuntimeCache.context_key(
            parameter_values=getattr(forward, "parameter_values", None) if forward is not None else None,
            log10_7d_parameters=(
                getattr(forward, "_runtime_log10_7d_parameters", None) if forward is not None else None
            ),
            solver=solver,
            var_pts=var_pts,
            physics_options={
                "builder": "joule_mj1_wetted_domain_dfn",
                "audit_model_object_id": id(model),
            },
        )
    return {"runtime_cache": cache, "runtime_context_key": context_key}


def evaluate_wetted_initial_state(
    model, parameter_values, solver, var_pts, *, fraction: float,
    runtime_cache, runtime_context_key: str,
    source_solution=None, electrolyte_multiplier: float | None = None,
    allow_thermal_state_handoff: bool = False,
) -> dict:
    """Evaluate mapped initial expressions; no ODE or algebraic solve occurs.

    Issue #36 runtime reuse is mandatory: the Simulation used to evaluate the
    initial state always comes from the caller's StepRuntimeCache (no
    uncached Simulation fallback exists).
    """
    import pybamm

    if type(allow_thermal_state_handoff) is not bool:
        raise TypeError("allow_thermal_state_handoff must be a bool")
    thermal_handoff_audit = None
    source_temperature_state_present = _solution_has_lumped_temperature_state(
        source_solution
    )

    for key, expected in (
        ("Negative electrode thickness [m]", L_N),
        ("Separator thickness [m]", L_S),
        ("Positive electrode thickness [m]", L_P),
    ):
        if not math.isclose(float(parameter_values[key]), expected, rel_tol=0, abs_tol=1e-15):
            raise ValueError(f"fixed MJ1 geometry differs: {key}")
    area = float(parameter_values["Electrode height [m]"]) * float(parameter_values["Electrode width [m]"])
    if not math.isclose(area, AREA, rel_tol=0, abs_tol=1e-15):
        raise ValueError("fixed MJ1 physical area differs")
    inputs = {ACCESSIBLE_DOMAIN_INPUT: float(fraction)}
    thermal_layout_audit = None
    if runtime_cache is None:
        raise TypeError("evaluate_wetted_initial_state requires the Issue #36 StepRuntimeCache")
    if not isinstance(runtime_context_key, str) or not runtime_context_key:
        raise ValueError("audit runtime reuse requires its strict context key")
    entry = runtime_cache.lookup_audit(runtime_context_key)
    if entry is None:
        with corrected_spatial_averages():
            simulation = pybamm.Simulation(
                model, parameter_values=parameter_values, solver=solver, var_pts=var_pts
            )
            simulation.build(inputs=inputs)
        built = simulation.built_model
        entry = runtime_cache.store_audit(
            runtime_context_key, simulation=simulation, model=built
        )
    else:
        simulation = entry["simulation"]
        built = entry["model"]
    if allow_thermal_state_handoff:
        mapping = _negative_jtot_state_mapping(
            built,
            allow_cv=False,
            thermal_enabled=True,
        )
        expected_temperature = float(parameter_values["Initial temperature [K]"])
        physical_initial_temperature = None
        if not source_temperature_state_present:
            temperature_index = mapping["thermal_state"]["state_indices"][0]
            initial_vector = np.asarray(
                built.concatenated_initial_conditions.evaluate(inputs=inputs),
                dtype=np.float64,
            ).reshape(-1)
            temperature_scale = float(mapping["thermal_state"]["scale"])
            temperature_reference = float(mapping["thermal_state"]["reference"])
            physical_initial_temperature = (
                temperature_reference + temperature_scale * float(initial_vector[temperature_index])
            )
        parameter_initial_temperature_check_passed = (
            _check_initial_lumped_temperature_parameter(
                physical_initial_temperature,
                expected_temperature,
                source_temperature_state_present=source_temperature_state_present,
            )
        )
        thermal_layout_audit = {
            "thermal_state": mapping["thermal_state"],
            "initial_temperature_k": expected_temperature,
            "native_source_temperature_state_present": source_temperature_state_present,
            "parameter_initial_temperature_check_passed": parameter_initial_temperature_check_passed,
        }
    if source_solution is None:
        state_vector = np.asarray(
            built.concatenated_initial_conditions.evaluate(inputs=inputs)
        ).reshape(-1)
    else:
        if electrolyte_multiplier is None:
            raise ValueError("mapped audit state requires its electrolyte multiplier")
        if allow_thermal_state_handoff:
            state_vector, thermal_handoff_audit = (
                _remap_solution_to_discretised_y0_with_thermal_state(
                    source_solution,
                    built,
                    electrolyte_multiplier=electrolyte_multiplier,
                    inputs=inputs,
                    initial_temperature_k=float(
                        parameter_values["Initial temperature [K]"]
                    ),
                )
            )
        else:
            from cccv_simulation.step_runtime_cache import remap_solution_to_discretised_y0

            state_vector = remap_solution_to_discretised_y0(
                source_solution,
                built,
                electrolyte_multiplier=electrolyte_multiplier,
                inputs=inputs,
            )
    if not np.isfinite(state_vector).all():
        raise ValueError("mapped initial state contains nonfinite values")
    state = state_vector.reshape(-1, 1)

    def read(name):
        value = np.asarray(built.get_processed_variable_or_event(name).evaluate(t=0, y=state, inputs=inputs)).item()
        if not math.isfinite(value):
            raise ValueError(f"mapped initial variable {name} is nonfinite")
        return float(value)

    def read_spatial_solid_mol(domain: str) -> float:
        eps_name, c_rav_name, _, submesh_name = _ELECTRODE_SOLID_SPECS[domain]
        eps_var = built.get_processed_variable_or_event(eps_name)
        c_rav_var = built.get_processed_variable_or_event(c_rav_name)
        eps_vals = np.asarray(
            eps_var.evaluate(t=0, y=state, inputs=inputs), dtype=np.float64
        )
        c_vals = np.asarray(
            c_rav_var.evaluate(t=0, y=state, inputs=inputs), dtype=np.float64
        )
        if eps_vals.ndim == 1:
            eps_vals = eps_vals.reshape(-1, 1)
        if c_vals.ndim == 1:
            c_vals = c_vals.reshape(-1, 1)
        sim_mesh = getattr(simulation, "mesh", None)
        mesh_domain = (
            sim_mesh[submesh_name]
            if sim_mesh is not None and submesh_name in sim_mesh
            else None
        )
        weights = _normalized_axial_weights(
            eps_vals.shape[0],
            c_rav_var,
            eps_var,
            mesh_domain,
            submesh_name=submesh_name,
            model=built,
        )
        return float(
            integrate_electrode_solid_lithium_mol(
                eps_vals,
                c_vals,
                domain=domain,
                accessible_fraction=fraction,
                weights=weights,
            )[-1]
        )

    solid = _solid_amounts(
        read_spatial_solid_mol("negative"),
        read_spatial_solid_mol("positive"),
        read,
        fraction=fraction,
        lithium_per_sei_mole=float(parameter_values["Ratio of lithium moles to SEI moles"]),
    )
    pore = fraction * AREA * (
        L_N * read("X-averaged negative electrode porosity")
        + L_S * read("X-averaged separator porosity")
        + L_P * read("X-averaged positive electrode porosity")
    )
    liquid_integral_audit = _direct_liquid_lithium_integral(
        built=built,
        simulation=simulation,
        state=state,
        inputs=inputs,
        fraction=fraction,
    )
    native_liquid_lithium = read("Total lithium in electrolyte [mol]")
    liquid_integral_audit["native_total_lithium_variable_mol"] = native_liquid_lithium
    liquid_integral_audit["native_total_variable_minus_direct_integral_mol"] = (
        native_liquid_lithium - liquid_integral_audit["liquid_lithium_mol"]
    )
    liquid_integral_audit["native_liquid_lithium_matches_direct_integral"] = bool(
        math.isclose(
            native_liquid_lithium,
            liquid_integral_audit["liquid_lithium_mol"],
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    )
    if not liquid_integral_audit["native_liquid_lithium_matches_direct_integral"]:
        raise ValueError("native electrolyte lithium variable differs from direct eps_e*c_e integral")
    result = {
        "solid_lithium_mol": asdict(solid),
        "electrolyte_lithium_mol": native_liquid_lithium,
        "accessible_pore_volume_m3": pore,
        "fraction": fraction,
        "ode_or_algebraic_solver_executed": False,
        "liquid_lithium_integral_audit": liquid_integral_audit,
    }
    if thermal_layout_audit is not None:
        result["thermal_state_layout"] = thermal_layout_audit
        result["lumped_thermal_equation_audit"] = _lumped_thermal_equation_audit(
            built=built,
            simulation=simulation,
            state=state,
            inputs=inputs,
            fraction=fraction,
            parameter_values=parameter_values,
        )
    if thermal_handoff_audit is not None:
        result["thermal_state_handoff"] = thermal_handoff_audit
    return result


@dataclass(frozen=True)
class WettedDomainHandoff:
    source_fraction: float
    target_fraction: float
    source_liquid_lithium_mol: float
    target_liquid_lithium_mol: float
    target_pore_volume_m3: float
    target_solid_lithium: SolidLithiumInventory

    def __post_init__(self):
        for name in ("source_fraction", "target_fraction"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if self.target_fraction > self.source_fraction:
            raise ValueError("rewetting requires an explicit dry-state model")
        for name in ("source_liquid_lithium_mol", "target_liquid_lithium_mol", "target_pore_volume_m3"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not isinstance(self.target_solid_lithium, SolidLithiumInventory):
            raise TypeError("an explicit target solid inventory is required")


class JouleMj1WettedDomainForward(JouleMj1SevenDForward):
    """Reuse named events with fresh batches initialized from a mass handoff."""

    def __init__(
        self, *, full_parameter_values, log10_7d_parameters, solver,
        handoff: WettedDomainHandoff, amount_tolerance_mol: float,
        volume_tolerance_m3: float, max_step_duration, var_pts, progress_callback=None,
        capture_idaklu_failure_context=False, positive_current_candidate=False,
        equation_diagnostic=None,
        metal_porosity_lambda=1.0,
        metal_porosity_reference_profile=None,
        negative_jtot_atol_a_m2=None,
        negative_jtot_atol_allow_cv=False,
        negative_jtot_atol_mesh_aware=False,
        volume_diagnostic=False,
        material_volume_porosity_candidate=False,
        thermal_config=None,
        output_period_s=None,
        flux_diagnostic_accumulators=False,
        native_state_vector_initialization=False,
        step_runtime_cache=None,
        step_stderr_context=None,
        step_stderr_callback=None,
    ):
        if not isinstance(handoff, WettedDomainHandoff):
            raise TypeError("an explicit wetted-domain handoff is required")
        if type(volume_diagnostic) is not bool:
            raise TypeError("volume_diagnostic must be a bool")
        if type(material_volume_porosity_candidate) is not bool:
            raise TypeError("material_volume_porosity_candidate must be a bool")
        thermal_config = _validated_lumped_thermal_config(thermal_config)
        if type(native_state_vector_initialization) is not bool:
            raise TypeError("native_state_vector_initialization must be a bool")
        if native_state_vector_initialization and thermal_config is not None:
            raise ValueError("native state-vector initialization is restricted to the registered isothermal path")
        if type(flux_diagnostic_accumulators) is not bool:
            raise TypeError("flux_diagnostic_accumulators must be a bool")
        if flux_diagnostic_accumulators and thermal_config is None:
            raise ValueError("Issue38 flux diagnostic accumulators require the opt-in lumped thermal model")
        if output_period_s is not None:
            if isinstance(output_period_s, (bool, np.bool_)) or not isinstance(
                output_period_s, (int, float, np.integer, np.floating)
            ):
                raise TypeError("output_period_s must be a positive finite number or None")
            output_period_s = float(output_period_s)
            if not math.isfinite(output_period_s) or output_period_s <= 0:
                raise ValueError("output_period_s must be a positive finite number or None")
        from numbers import Real

        if isinstance(metal_porosity_lambda, (bool, np.bool_)) or not isinstance(
            metal_porosity_lambda, Real
        ):
            raise TypeError("metal_porosity_lambda must be numeric")
        if equation_diagnostic is None and (
            float(metal_porosity_lambda) != 1.0
            or metal_porosity_reference_profile is not None
        ):
            raise ValueError("metal porosity candidates require an equation diagnostic specification")
        if equation_diagnostic is not None:
            from cccv_simulation.equation_diagnostic import (
                EquationDiagnosticSpec,
                apply_diagnostic_parameter_overrides,
            )

            if not isinstance(equation_diagnostic, EquationDiagnosticSpec):
                raise TypeError("equation_diagnostic must be an EquationDiagnosticSpec or None")
            if metal_porosity_reference_profile is None:
                metal_porosity_reference_profile = equation_diagnostic.metal_porosity_reference_profile
            full_parameter_values = apply_diagnostic_parameter_overrides(
                full_parameter_values, equation_diagnostic
            )
        metal_porosity_lambda = float(
            equation_diagnostic.metal_porosity_lambda
            if equation_diagnostic is not None
            else metal_porosity_lambda
        )
        if not math.isfinite(metal_porosity_lambda) or not (0.0 <= metal_porosity_lambda <= 1.0):
            raise ValueError("metal_porosity_lambda must be finite and in [0, 1]")
        negative_jtot_atol_a_m2 = (
            None if negative_jtot_atol_a_m2 is None
            else _positive_finite_atol_candidate(negative_jtot_atol_a_m2)
        )
        if type(negative_jtot_atol_allow_cv) is not bool:
            raise TypeError("negative_jtot_atol_allow_cv must be a bool")
        if type(negative_jtot_atol_mesh_aware) is not bool:
            raise TypeError("negative_jtot_atol_mesh_aware must be a bool")
        for value in (amount_tolerance_mol, volume_tolerance_m3):
            if not math.isfinite(float(value)) or value <= 0:
                raise ValueError("explicit positive numerical balance tolerances are required")
        stderr_kwargs = {}
        if step_stderr_context is not None or step_stderr_callback is not None:
            stderr_kwargs = {
                "step_stderr_context": step_stderr_context,
                "step_stderr_callback": step_stderr_callback,
            }
        with corrected_spatial_averages():
            super().__init__(
                full_parameter_values=full_parameter_values,
                log10_7d_parameters=log10_7d_parameters,
                solver=solver, max_step_duration=max_step_duration, var_pts=var_pts,
                progress_callback=progress_callback,
                capture_idaklu_failure_context=capture_idaklu_failure_context,
                step_runtime_cache=step_runtime_cache,
                **stderr_kwargs,
            )
            # Keep the forward's runtime cache explicit even for light-weight
            # downstream test doubles that replace the base initializer.
            from cccv_simulation.step_runtime_cache import StepRuntimeCache

            self.step_runtime_cache = getattr(self, "step_runtime_cache", None)
            if not isinstance(self.step_runtime_cache, StepRuntimeCache):
                self.step_runtime_cache = (
                    step_runtime_cache if step_runtime_cache is not None else StepRuntimeCache()
                )
            base_ready = all(
                hasattr(self, name)
                for name in (
                    "_runtime_full_parameter_values",
                    "_runtime_log10_7d_parameters",
                    "parameter_values",
                    "solver",
                    "var_pts",
                )
            )
            self.handoff = handoff
            self.positive_current_candidate = bool(positive_current_candidate)
            self.material_volume_porosity_candidate = material_volume_porosity_candidate
            self.thermal_config = thermal_config
            self.native_state_vector_initialization = native_state_vector_initialization
            self.output_period_s = output_period_s
            self.flux_diagnostic_accumulators_enabled = flux_diagnostic_accumulators
            self.flux_diagnostic_accumulator_audit = None
            self.volume_diagnostic = volume_diagnostic
            self.equation_diagnostic = equation_diagnostic
            self.metal_porosity_lambda = metal_porosity_lambda
            self.metal_porosity_reference_profile = metal_porosity_reference_profile
            self.negative_jtot_atol_a_m2 = negative_jtot_atol_a_m2
            self.negative_jtot_atol_allow_cv = negative_jtot_atol_allow_cv
            self.negative_jtot_atol_mesh_aware = negative_jtot_atol_mesh_aware
            self.negative_jtot_atol_thermal_enabled = thermal_config is not None
            if equation_diagnostic is None:
                model_kwargs = {
                    "positive_current_candidate": positive_current_candidate,
                    "material_volume_porosity_candidate": material_volume_porosity_candidate,
                }
                if thermal_config is not None:
                    model_kwargs["model_option_overrides"] = dict(_LUMPED_THERMAL_OPTIONS)
                def build_model():
                    if thermal_config is not None:
                        return build_joule_mj1_wetted_domain_dfn(**model_kwargs)
                    if material_volume_porosity_candidate:
                        return build_joule_mj1_wetted_domain_dfn(
                            positive_current_candidate=positive_current_candidate,
                            material_volume_porosity_candidate=True,
                        )
                    if positive_current_candidate:
                        return build_joule_mj1_wetted_domain_dfn(
                            positive_current_candidate=True
                        )
                    return build_joule_mj1_wetted_domain_dfn()
            else:
                option_overrides = dict(equation_diagnostic.model_option_overrides)
                if thermal_config is not None:
                    if any(
                        option_overrides.get(name, expected) != expected
                        for name, expected in _LUMPED_THERMAL_OPTIONS.items()
                    ):
                        raise ValueError(
                            "lumped thermal opt-in conflicts with equation diagnostic model options"
                        )
                    option_overrides.update(_LUMPED_THERMAL_OPTIONS)
                model_kwargs = {
                    "positive_current_candidate": positive_current_candidate,
                    "material_volume_porosity_candidate": material_volume_porosity_candidate,
                    "model_option_overrides": option_overrides,
                    "submodel_hook": equation_diagnostic.submodel_hook,
                    "metal_porosity_lambda": metal_porosity_lambda,
                    "metal_porosity_reference_profile": metal_porosity_reference_profile,
                }
                def build_model():
                    return build_joule_mj1_wetted_domain_dfn(**model_kwargs)
            runtime_key = self.runtime_context_key() if base_ready else None
            template = (
                self.step_runtime_cache.lookup_template(runtime_key)
                if base_ready
                else None
            )
            if template is None:
                self.model = build_model()
                if volume_diagnostic:
                    from cccv_simulation.volume_observation import (
                        add_volume_diagnostic_variables,
                    )
                    self.model = add_volume_diagnostic_variables(
                        self.model, handoff.target_fraction,
                    )
                self._wire_explicit_dead_lithium_state()
            else:
                self.model = template
            if flux_diagnostic_accumulators:
                self.flux_diagnostic_accumulator_audit = (
                    _install_issue38_flux_diagnostic_accumulators(self.model)
                )
            if template is None and base_ready:
                self.step_runtime_cache.store_template(runtime_key, self.model)
            if thermal_config is not None:
                if any(
                    dict(self.model.options).get(name) != expected
                    for name, expected in _LUMPED_THERMAL_OPTIONS.items()
                ):
                    raise ValueError("cached lumped model options differ from the registered thermal contract")
                _apply_wetted_lumped_heat_generation_scaling(self.model)
                self._apply_lumped_thermal_parameters(thermal_config)
        self.amount_tolerance_mol = float(amount_tolerance_mol)
        self.volume_tolerance_m3 = float(volume_tolerance_m3)
        self._wetting_inputs = {ACCESSIBLE_DOMAIN_INPUT: handoff.target_fraction}
        self.negative_jtot_atol_audit = []
        self.thermal_state_handoff_audit = []

    def _apply_lumped_thermal_parameters(self, thermal_config: Mapping[str, Any]) -> None:
        """Apply registered whole-cell thermal parameters after 7D assembly."""
        config = _validated_lumped_thermal_config(thermal_config)
        if config is None:
            raise ValueError("lumped thermal parameter application requires explicit opt-in")
        self.parameter_values.update({
            "Cell volume [m3]": config["cell_volume_m3"],
            "Cell cooling surface area [m2]": config["cooling_area_m2"],
            "Total heat transfer coefficient [W.m-2.K-1]": config[
                "heat_transfer_coefficient_w_m2_k"
            ],
            "Cell heat capacity [J.K-1.m-3]": (
                config["cell_heat_capacity_j_k"] / config["cell_volume_m3"]
            ),
            "Initial temperature [K]": config["ambient_temperature_k"],
            "Ambient temperature [K]": config["ambient_temperature_k"],
            "Reference temperature [K]": _THERMAL_REFERENCE_TEMPERATURE_K,
            "Negative current collector thickness [m]": config[
                "negative_current_collector_thickness_m"
            ],
            "Positive current collector thickness [m]": config[
                "positive_current_collector_thickness_m"
            ],
        })
        for name, activation_energy in config["activation_energies_j_mol"].items():
            self.parameter_values.update({
                name: _arrhenius_scaled_function(
                    self.parameter_values[name], activation_energy
                )
            })
        self.thermal_parameter_audit = {
            "thermal_mode": "lumped",
            "cell_heat_capacity_j_k": config["cell_heat_capacity_j_k"],
            "cell_volume_m3": config["cell_volume_m3"],
            "volumetric_heat_capacity_j_m3_k": (
                config["cell_heat_capacity_j_k"] / config["cell_volume_m3"]
            ),
            "cooling_area_m2": config["cooling_area_m2"],
            "heat_transfer_coefficient_w_m2_k": config[
                "heat_transfer_coefficient_w_m2_k"
            ],
            "ambient_temperature_k": config["ambient_temperature_k"],
            "reference_temperature_k": _THERMAL_REFERENCE_TEMPERATURE_K,
            "activation_energies_j_mol": dict(config["activation_energies_j_mol"]),
            "arrhenius_functions_applied_after_7d_assembly": True,
            "ocp_entropic_heat_assumption": "zero_existing_MJ1_OCP_entropic_coefficients",
            "remaining_temperature_dependencies": [
                "RT/F in Butler-Volmer and reversible plating kinetics",
                "existing SEI and plating submodel temperature terms",
            ],
            "current_collector_ohmic_heating_excluded_0d_lumped": config[
                "current_collector_ohmic_heating_excluded_0d_lumped"
            ],
            "negative_current_collector_thickness_m": config[
                "negative_current_collector_thickness_m"
            ],
            "positive_current_collector_thickness_m": config[
                "positive_current_collector_thickness_m"
            ],
            "current_collector_ohmic_heating_upper_bound_w_at_1c": config[
                "current_collector_ohmic_heating_upper_bound_w_at_1c"
            ],
            "current_collector_heating_note": (
                "The 0D lumped heat source excludes the unresolved collector contribution; "
                "its estimated 1C upper bound is approximately 1e-10 W."
            ),
        }

    def runtime_physics_options(self) -> dict[str, Any]:
        options = super().runtime_physics_options()
        thermal_config = getattr(self, "thermal_config", None)
        if thermal_config is not None:
            options["issue38_lumped_thermal_config"] = thermal_config
        options["issue38_output_period_s"] = getattr(self, "output_period_s", None)
        options["issue38_flux_diagnostic_accumulators"] = bool(
            getattr(self, "flux_diagnostic_accumulators_enabled", False)
        )
        options["issue38_native_state_vector_initialization"] = bool(
            getattr(self, "native_state_vector_initialization", False)
        )
        return options

    def _make_steps(self, specs):
        steps = super()._make_steps(specs)
        output_period_s = getattr(self, "output_period_s", None)
        if output_period_s is None:
            return steps
        for step in steps:
            if not hasattr(step, "period"):
                raise RuntimeError("PyBaMM experiment step does not expose its output period")
            step.period = float(output_period_s)
        return steps

    def _require_solution(self, solution: Any, name: str) -> None:
        """Allow only the named isothermal-to-lumped source transition when opted in."""
        if getattr(self, "thermal_config", None) is None:
            return super()._require_solution(solution, name)
        if not isinstance(solution, self.pybamm.Solution) or isinstance(
            solution, self.pybamm.EmptySolution
        ):
            raise TypeError(f"{name} must be a non-empty explicit PyBaMM Solution")
        if np.asarray(solution.t).size == 0 or not getattr(solution, "all_models", None):
            raise ValueError(f"{name} must retain a solved state and originating model")
        if not _thermal_transition_options_match(
            solution.all_models[-1].options,
            self.model.options,
        ):
            raise ValueError(
                f"{name} was not produced with the registered model mechanisms and thermal transition"
            )

    def _simulation(self, key, specs):
        simulation = super()._simulation(key, specs)
        if self.negative_jtot_atol_a_m2 is None:
            return simulation
        if getattr(simulation, "_negative_jtot_atol_hook_owner", None) is self:
            return simulation
        original_get_model = getattr(simulation, "_get_built_experiment_model", None)
        if not callable(original_get_model):
            raise RuntimeError(
                "explicit negative-jtot atol requires the per-step built-model hook"
            )

        applied_models = {}
        step_index = 0

        def get_built_experiment_model(step):
            nonlocal step_index
            current_step_index = step_index
            step_index += 1
            if current_step_index >= len(specs):
                raise RuntimeError("PyBaMM requested more built models than registered steps")
            model = original_get_model(step)
            cached = applied_models.get(id(model))
            if cached is not None and cached["model"] is not model:
                raise RuntimeError("negative-jtot atol model identity collision")
            runtime_cache = getattr(self, "step_runtime_cache", None)
            if cached is None and runtime_cache is not None:
                cached = runtime_cache.lookup_component_atol(model)
            applied = _install_negative_jtot_atol(
                model,
                solver=self.solver,
                candidate=self.negative_jtot_atol_a_m2,
                allow_cv=self.negative_jtot_atol_allow_cv,
                allow_arbitrary_mesh=getattr(self, "negative_jtot_atol_mesh_aware", False),
                thermal_enabled=getattr(self, "negative_jtot_atol_thermal_enabled", False),
                previous=cached,
            )
            component_cache = applied.pop("_cache")
            applied_models[id(model)] = component_cache
            if runtime_cache is not None:
                runtime_cache.store_component_atol(model, component_cache)
            self.negative_jtot_atol_audit.append({
                "run_key": key,
                "step_index": current_step_index,
                "phase": getattr(step, "description", None) or specs[current_step_index]["phase"],
                "model_name": getattr(model, "name", None),
                "model_identity": id(model),
                **applied,
            })
            return model

        try:
            simulation._get_built_experiment_model = get_built_experiment_model
            simulation._negative_jtot_atol_hook_owner = self
        except (AttributeError, TypeError) as exc:
            raise RuntimeError(
                "explicit negative-jtot atol cannot wrap the PyBaMM per-step model accessor"
            ) from exc
        return simulation

    def run_coupled_m_cycle(
        self, *, cycle_number, starting_solution, starting_state_provenance,
        boundary: AccessibleDomainBoundary, mechanical_lam_increment_mol: float,
        ec_partial_molar_volume_m3_mol: float, protocol_code="M",
        cell_id=1, history_code="DMMMM",
        allow_counterfactual_transition: bool = False,
        continuous_action=None,
        anode_overhang_params=None,
        anode_overhang_state=None,
    ) -> dict:
        """Run one M cycle and accept its complete mass handoff atomically.

        Mechanical LAM and dry solids are increments since the caller's explicit
        anchor. No observations, likelihood, file I/O or candidate selection are
        involved. A rejected cycle retains diagnostics but is not continuable.
        """
        return _run_coupled_boundary_cycle(
            self,
            cycle_number=cycle_number,
            forward_call=lambda: self.run_m_cycle(
                cycle_number=cycle_number,
                starting_solution=starting_solution,
                starting_state_provenance=starting_state_provenance,
                cell_id=cell_id,
                protocol_code=protocol_code,
                history_code=history_code,
                allow_counterfactual_transition=allow_counterfactual_transition,
                continuous_action=continuous_action,
            ),
            boundary=boundary,
            mechanical_lam_increment_mol=mechanical_lam_increment_mol,
            ec_partial_molar_volume_m3_mol=ec_partial_molar_volume_m3_mol,
            anode_overhang_params=anode_overhang_params,
            anode_overhang_state=anode_overhang_state,
        )

    def run_coupled_rpt_discharge(
        self, *, rpt_cycle, starting_solution, starting_state_provenance,
        boundary: AccessibleDomainBoundary, mechanical_lam_increment_mol: float,
        ec_partial_molar_volume_m3_mol: float,
    ) -> dict:
        """Run and accept one later RPT's complete full-discharge handoff.

        The inherited RPT entry validates the native PyBaMM full-charge state
        and its after-SOC-pulses provenance before this accessible-domain batch
        is started. The physical and Li/EC acceptance gates are shared with an
        M cycle. RPT500 remains a terminal observation checkpoint.
        """
        if starting_solution is None:
            raise TypeError(
                "coupled RPT discharge requires an explicit native full-charge PyBaMM Solution"
            )
        return _run_coupled_boundary_cycle(
            self,
            cycle_number=rpt_cycle,
            rpt_cycle=rpt_cycle,
            forward_call=lambda: self.run_rpt_discharge_conditioning(
                rpt_cycle=rpt_cycle,
                starting_solution=starting_solution,
                starting_state_provenance=starting_state_provenance,
            ),
            boundary=boundary,
            mechanical_lam_increment_mol=mechanical_lam_increment_mol,
            ec_partial_molar_volume_m3_mol=ec_partial_molar_volume_m3_mol,
        )

    def run_coupled_rpt_batch(
        self, *, batch, starting_solution, starting_state_provenance,
        boundary, mechanical_lam_increment_mol, ec_partial_molar_volume_m3_mol,
        incoming_protocol_mode: str = "m_cycle", allow_beyond_rpt500: bool = False,
        anode_overhang_params=None,
        anode_overhang_state=None,
    ):
        """Accept one nominal RPT batch using exactly the M inventory gates."""
        result = _run_coupled_boundary_cycle(
            self, cycle_number=batch["rpt_cycle"], rpt_cycle=batch["rpt_cycle"],
            forward_call=lambda: self.run_rpt_batch(
                batch=batch, starting_solution=starting_solution,
                starting_state_provenance=starting_state_provenance,
                incoming_protocol_mode=incoming_protocol_mode,
                allow_beyond_rpt500=allow_beyond_rpt500,
            ),
            boundary=boundary, mechanical_lam_increment_mol=mechanical_lam_increment_mol,
            ec_partial_molar_volume_m3_mol=ec_partial_molar_volume_m3_mol,
            anode_overhang_params=anode_overhang_params,
            anode_overhang_state=anode_overhang_state,
        )
        result.update(batch=batch, scope="single_rpt_batch", full_rpt_protocol_complete=False)
        return result

    def run_coupled_rpt100_anchor(
        self, *, batch, starting_solution, starting_state_provenance,
        boundary, mechanical_lam_increment_mol, ec_partial_molar_volume_m3_mol,
        allow_non_discharge_parameter_anchor=False,
        anode_overhang_params=None,
        anode_overhang_state=None,
    ):
        """Start RPT100 from its registered effective ParameterValues state.

        This special initial batch has no native source to remap. It is still
        subject to the same initial inventory and post-batch acceptance gates.
        It does not establish a prepared source full-charge history.
        """
        from cccv_simulation.ageing_forward import _rpt100_parameter_state_provenance

        cycle = batch["rpt_cycle"]
        cell_id = batch.get("cell_id", 1)
        history_code = batch.get("history_code", "DMMMM")
        provenance = _rpt100_parameter_state_provenance(
            starting_state_provenance, cell_id=cell_id, rpt_cycle=cycle)
        if type(allow_non_discharge_parameter_anchor) is not bool:
            raise TypeError("allow_non_discharge_parameter_anchor must be a bool")
        valid_discharge_anchor = (
            batch["batch_index"] == 0
            and batch["mode_c_rate"] == .1
            and batch["kind"] == "full_discharge"
            and len(batch["steps"]) == 2
        )
        valid_named_initial_batch = (
            allow_non_discharge_parameter_anchor
            and cycle == 100
            and batch["batch_index"] == 0
            and batch["mode_c_rate"] == .1
            and batch["kind"] == "pulse_point"
            and len(batch["steps"]) == 4
        )
        if starting_solution is not None or not (
            valid_discharge_anchor or valid_named_initial_batch
        ):
            raise ValueError(
                "RPT100 parameter anchor must be the registered first 0.1C discharge, "
                "or an explicitly opted-in first 0.1C named parameter-anchor batch"
            )
        if self.handoff.source_fraction != 1 or self.handoff.target_fraction != 1:
            raise ValueError("RPT100 parameter anchor requires its registered fraction-one origin")
        completion = {
            "cell_id": cell_id, "completed_cycle": cycle, "rpt_cycle": cycle,
            "completed_event": f"rpt{cycle}_batch_complete", "state_kind": "pybamm_solution",
            "protocol_code": history_code, "batch_index": 0, "mode_c_rate": .1,
            "kind": "full_discharge", "reference_id": batch["reference_id"],
            "source_matched": False,
            "next_m_cycle": None, "full_rpt_protocol_complete": False,
            "source": "joule_mj1_wetted_domain_forward.run_coupled_rpt100_anchor",
        }

        def call():
            self._parameter_anchor_active = True
            try:
                forward = self._run(
                    key=f"rpt{cycle}_parameter_anchor", phase="rpt_protocol_batch",
                    cycle_number=cycle, protocol_code=history_code, specs=batch["steps"],
                    starting_solution=None, starting_state_provenance=provenance,
                    completion_provenance=completion,
                )
                forward.update(batch=batch, scope="single_rpt_batch", full_rpt_protocol_complete=False)
                return forward
            finally:
                self._parameter_anchor_active = False

        result = _run_coupled_boundary_cycle(
            self, cycle_number=cycle, rpt_cycle=cycle, forward_call=call, boundary=boundary,
            mechanical_lam_increment_mol=mechanical_lam_increment_mol,
            ec_partial_molar_volume_m3_mol=ec_partial_molar_volume_m3_mol,
            anode_overhang_params=anode_overhang_params,
            anode_overhang_state=anode_overhang_state,
        )
        result.update(batch=batch, scope="single_rpt_batch", full_rpt_protocol_complete=False)
        return result

    def _run(self, **kwargs):
        source = kwargs["starting_solution"]
        material_candidate = getattr(self, "material_volume_porosity_candidate", False)
        thermal_config = getattr(self, "thermal_config", None)
        if source is None:
            if not getattr(self, "_parameter_anchor_active", False):
                raise ValueError("accessible-domain execution requires an explicit source Solution")
            mapping = {"kind": "registered_rpt100_parameter_initial_conditions",
                       "native_state_remapped": False}
        h = self.handoff
        if source is not None:
            starting_provenance = kwargs.get("starting_state_provenance")
            if not isinstance(starting_provenance, Mapping):
                raise TypeError("source Solution requires explicit starting-state provenance")
            source_material_candidate = starting_provenance.get(
                "material_volume_porosity_candidate", False,
            )
            if type(source_material_candidate) is not bool:
                raise ValueError("source material-volume porosity identity must be a bool")
            if source_material_candidate is not material_candidate:
                raise ValueError(
                    "source and forward material_volume_porosity_candidate identities must match"
                )
            if thermal_config is not None:
                initializer = _initialise_wetted_domain_from_state_with_thermal
            elif getattr(self, "native_state_vector_initialization", False):
                if getattr(self, "step_runtime_cache", None) is None:
                    raise RuntimeError(
                        "native state-vector initialization requires the StepRuntimeCache mapper"
                    )
                initializer = _initialise_wetted_domain_from_state_native_vector
            else:
                initializer = initialise_wetted_domain_from_state
            mapping = initializer(
                self.model,
                source,
                fraction_before=h.source_fraction,
                fraction_after=h.target_fraction,
                liquid_lithium_before_mol=h.source_liquid_lithium_mol,
                liquid_lithium_after_mol=h.target_liquid_lithium_mol,
            )
        from cccv_simulation.step_runtime_cache import StepRuntimeCache

        runtime_cache = getattr(self, "step_runtime_cache", None)
        if isinstance(runtime_cache, StepRuntimeCache):
            runtime_context_key = self.runtime_context_key()
            audit_runtime = {"runtime_cache": runtime_cache, "runtime_context_key": runtime_context_key}
        else:
            audit_runtime = wetted_audit_runtime_kwargs(
                self, model=self.model, solver=self.solver, var_pts=self.var_pts
            )
        audit_kwargs = {
            "fraction": h.target_fraction,
            "allow_thermal_state_handoff": thermal_config is not None,
            **audit_runtime,
            "source_solution": source,
            "electrolyte_multiplier": (
                mapping.get("electrolyte_concentration_multiplier")
                if source is not None
                else None
            ),
        }
        audit = evaluate_wetted_initial_state(
            self.model, self.parameter_values, self.solver, self.var_pts,
            **audit_kwargs,
        )
        differences = {
            name: audit["solid_lithium_mol"][name] - value
            for name, value in asdict(h.target_solid_lithium).items()
        }
        liquid_error = audit["electrolyte_lithium_mol"] - h.target_liquid_lithium_mol
        volume_error = audit["accessible_pore_volume_m3"] - h.target_pore_volume_m3
        if any(abs(v) > self.amount_tolerance_mol for v in [*differences.values(), liquid_error]):
            raise ValueError("mapped solid or liquid Li differs from the accepted domain boundary")
        if abs(volume_error) > self.volume_tolerance_m3:
            raise ValueError(
                "mapped accessible pore volume differs from the accepted boundary: "
                f"model={audit['accessible_pore_volume_m3']:.12g} m3, "
                f"accepted={h.target_pore_volume_m3:.12g} m3, "
                f"delta={volume_error:.12g} m3, "
                f"tolerance={self.volume_tolerance_m3:.12g} m3"
            )
        self._simulations.clear()
        self._steps.clear()
        execution = dict(kwargs)
        execution["starting_solution"] = None
        self._runtime_source_solution = source
        self._runtime_electrolyte_multiplier = (
            mapping.get("electrolyte_concentration_multiplier")
            if source is not None
            else None
        )
        try:
            with corrected_spatial_averages():
                if thermal_config is None:
                    result = super()._run(**execution)
                else:
                    with _issue38_thermal_remapper(self):
                        result = super()._run(**execution)
        finally:
            self.__dict__.pop("_runtime_source_solution", None)
            self.__dict__.pop("_runtime_electrolyte_multiplier", None)
        result.update({
            "model_form": "fully_wetted_accessible_domain_with_external_dry_pools",
            "accessible_domain_fraction": h.target_fraction,
            "source_model_time_s": float(source.t[-1]) if source is not None else None,
            "model_time_reset_at_batch_start": True,
            "starting_solution_history_concatenated": False,
            "domain_initialisation": mapping,
            "initial_state_audit": audit,
            "initial_solid_alignment_residual_mol": differences,
            "initial_liquid_alignment_residual_mol": liquid_error,
            "initial_pore_alignment_residual_m3": volume_error,
        })
        if thermal_config is not None:
            result["thermal_parameter_audit"] = dict(self.thermal_parameter_audit)
            result["thermal_state_handoff_audit"] = list(
                self.thermal_state_handoff_audit
            )
        if getattr(self, "negative_jtot_atol_a_m2", None) is not None:
            result["negative_jtot_atol_audit"] = list(self.negative_jtot_atol_audit)
        if material_candidate:
            result["material_volume_porosity_candidate"] = True
            completion_provenance = result.get("continuation_state_provenance")
            if isinstance(completion_provenance, Mapping):
                completion_provenance = dict(completion_provenance)
                completion_provenance["material_volume_porosity_candidate"] = True
                result["continuation_state_provenance"] = completion_provenance
        return result
