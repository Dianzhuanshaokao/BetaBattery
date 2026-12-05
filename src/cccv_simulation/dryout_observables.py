"""Extract dry-out ledger observables from a completed MJ1 7D DFN solution.

The DFN exposes porosity, lithium inventory and SEI loss, but has no dynamic
EC solvent amount. This module never invents EC data or applies a reservoir
update; callers must supply the external EC ledger separately.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import numpy as np

from configs.cell_specs.lg_mj1_spec import AREA, L_N, L_P, L_S
from cccv_simulation.wetted_domain import ACCESSIBLE_DOMAIN_INPUT


_ELECTRODE_SOLID_SPECS: dict[str, tuple[str, str, float, str]] = {
    "negative": (
        "Negative electrode active material volume fraction",
        "R-averaged negative particle concentration [mol.m-3]",
        float(L_N),
        "negative electrode",
    ),
    "positive": (
        "Positive electrode active material volume fraction",
        "R-averaged positive particle concentration [mol.m-3]",
        float(L_P),
        "positive electrode",
    ),
}

_VARIABLES = {
    "negative_porosity": "X-averaged negative electrode porosity",
    "separator_porosity": "X-averaged separator porosity",
    "positive_porosity": "X-averaged positive electrode porosity",
    "electrolyte_lithium_mol": "Total lithium in electrolyte [mol]",
    "total_lithium_lost_mol": "Total lithium lost [mol]",
    "side_reaction_lithium_loss_mol": "Total lithium lost to side reactions [mol]",
    "planar_sei_lithium_loss_mol": "Loss of lithium to negative SEI [mol]",
    "crack_sei_lithium_loss_mol": "Loss of lithium to negative SEI on cracks [mol]",
    "plating_lithium_loss_mol": "Loss of lithium to negative lithium plating [mol]",
    "negative_lam_lithium_loss_mol": (
        "Loss of lithium due to loss of active material in negative electrode [mol]"
    ),
    "positive_lam_lithium_loss_mol": (
        "Loss of lithium due to loss of active material in positive electrode [mol]"
    ),
    "plated_lithium_concentration_mol_m3": (
        "X-averaged negative lithium plating concentration [mol.m-3]"
    ),
    "dead_lithium_concentration_mol_m3": (
        "X-averaged negative dead lithium concentration [mol.m-3]"
    ),
}
_PHYSICAL_POROSITY = {
    "negative_porosity": "X-averaged physical negative electrode porosity",
    "separator_porosity": "X-averaged physical separator porosity",
    "positive_porosity": "X-averaged physical positive electrode porosity",
}


def _normalized_axial_weights(
    n_x: int,
    *candidates: Any,
    submesh_name: str | None = None,
    model: Any = None,
) -> np.ndarray:
    """Return normalized positive axial weights from mesh d_edges or uniform fallback."""
    if n_x < 1:
        raise ValueError(f"axial spatial profile requires n_x >= 1, got {n_x}")
    for candidate in candidates:
        mesh = getattr(candidate, "mesh", candidate)
        d_edges = getattr(mesh, "d_edges", None)
        if d_edges is None:
            continue
        weights = np.asarray(d_edges, dtype=np.float64).reshape(-1)
        if weights.shape != (n_x,):
            continue
        if not np.isfinite(weights).all() or np.any(weights <= 0.0):
            raise ValueError(
                f"axial subcell weights d_edges for {submesh_name!r} must be finite and positive"
            )
        return weights / float(np.sum(weights))
    default_submesh_types = getattr(model, "default_submesh_types", None)
    if (
        submesh_name
        and isinstance(default_submesh_types, dict)
        and submesh_name in default_submesh_types
    ):
        import pybamm

        submesh_type = default_submesh_types[submesh_name]
        submesh_cls = getattr(submesh_type, "submesh_type", submesh_type)
        is_uniform = getattr(submesh_cls, "__name__", "") == "Uniform1DSubMesh" or (
            isinstance(submesh_cls, type)
            and issubclass(submesh_cls, pybamm.Uniform1DSubMesh)
        )
        if not is_uniform:
            raise ValueError(
                f"Non-uniform submesh for {submesh_name!r} requires explicit mesh.d_edges weights"
            )
    return np.full(n_x, 1.0 / float(n_x), dtype=np.float64)


def integrate_electrode_solid_lithium_mol(
    eps_s: Any,
    c_s_rav: Any,
    *,
    domain: str,
    accessible_fraction: float = 1.0,
    weights: Any = None,
) -> np.ndarray:
    """Integrate V_d * <eps_s(x,t) * c_s_rav(x,t)> across axial subcells."""
    if domain not in _ELECTRODE_SOLID_SPECS:
        raise ValueError(f"unknown electrode domain {domain!r}")
    fraction = float(accessible_fraction)
    if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError(
            f"accessible_fraction must be in (0, 1], got {accessible_fraction!r}"
        )
    _, _, thickness, _ = _ELECTRODE_SOLID_SPECS[domain]
    eps_arr = np.asarray(eps_s, dtype=np.float64)
    c_arr = np.asarray(c_s_rav, dtype=np.float64)
    if eps_arr.ndim == 1:
        eps_arr = eps_arr.reshape(-1, 1)
    if c_arr.ndim == 1:
        c_arr = c_arr.reshape(-1, 1)
    if eps_arr.ndim != 2 or c_arr.ndim != 2 or eps_arr.shape != c_arr.shape:
        raise ValueError(
            f"spatial profile shape mismatch for {domain!r}: {eps_arr.shape} vs {c_arr.shape}"
        )
    n_x, n_t = eps_arr.shape
    if n_x < 1 or n_t < 1:
        raise ValueError(f"empty spatial profile for {domain!r}: {eps_arr.shape}")
    if not np.isfinite(eps_arr).all() or not np.isfinite(c_arr).all():
        raise ValueError(f"nonfinite spatial solid profile for {domain!r}")
    if weights is None:
        norm_weights = np.full(n_x, 1.0 / float(n_x), dtype=np.float64)
    else:
        norm_weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        if (
            norm_weights.shape != (n_x,)
            or not np.isfinite(norm_weights).all()
            or np.any(norm_weights <= 0.0)
        ):
            raise ValueError(f"invalid axial weights for {domain!r}")
        norm_weights = norm_weights / float(np.sum(norm_weights))
    return float(AREA) * thickness * fraction * (norm_weights @ (eps_arr * c_arr))


def _solution_accessible_fraction(
    solution: Any, explicit_fraction: float | None = None
) -> float:
    if explicit_fraction is not None:
        fraction = float(explicit_fraction)
        if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
            raise ValueError(
                f"accessible_fraction must be in (0, 1], got {explicit_fraction!r}"
            )
        return fraction
    all_inputs = getattr(solution, "all_inputs", None) or ()
    input_fractions = [
        float(np.asarray(entry[ACCESSIBLE_DOMAIN_INPUT]).item())
        for entry in all_inputs
        if isinstance(entry, dict) and ACCESSIBLE_DOMAIN_INPUT in entry
    ]
    if input_fractions:
        first = input_fractions[0]
        if any(not math.isfinite(val) or not 0.0 < val <= 1.0 for val in input_fractions):
            raise ValueError("solution has nonfinite or out-of-range accessible-domain fraction")
        if any(not math.isclose(val, first, rel_tol=0.0, abs_tol=1e-12) for val in input_fractions):
            raise ValueError("accessible fraction changed inside a constant-domain batch")
        return first
    try:
        raw_frac = solution[ACCESSIBLE_DOMAIN_INPUT]
        entries = getattr(raw_frac, "entries", getattr(raw_frac, "data", raw_frac))
        values = np.asarray(entries, dtype=np.float64).reshape(-1)
    except (KeyError, TypeError, AttributeError, ValueError):
        return 1.0
    if not values.size:
        return 1.0
    if not np.isfinite(values).all() or not 0.0 < float(values[0]) <= 1.0:
        raise ValueError("solution has no valid accessible-domain fraction")
    if not np.allclose(values, values[0], rtol=0.0, abs_tol=1e-12):
        raise ValueError("accessible fraction changed inside a constant-domain batch")
    return float(values[0])


def _read_solution_spatial_variable(
    solution: Any, variable_name: str
) -> tuple[Any, np.ndarray]:
    var_obj = None
    raw = None
    try:
        var_obj = solution[variable_name]
        raw = getattr(var_obj, "entries", None)
        if raw is None:
            raw = getattr(var_obj, "data", var_obj)
    except (KeyError, TypeError, AttributeError):
        data_map = getattr(solution, "data", None)
        if isinstance(data_map, dict) and variable_name in data_map:
            var_obj = (getattr(solution, "_variables", None) or {}).get(variable_name)
            raw = data_map[variable_name]
    if raw is None:
        raise ValueError(f"7D DFN lacks spatial observable {variable_name!r}")
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim != 2:
        raise ValueError(
            f"spatial observable {variable_name!r} expected 1D/2D array, got shape {arr.shape}"
        )
    if arr.size < 1 or not np.isfinite(arr).all():
        raise ValueError(f"spatial observable {variable_name!r} is incomplete or nonfinite")
    return var_obj, arr


def extract_solution_electrode_solid_lithium_mol(
    solution: Any,
    domain: str,
    *,
    accessible_fraction: float | None = None,
) -> np.ndarray:
    """Extract V_d * <eps_s * c_s_rav> time series from a PyBaMM solution or state snapshot."""
    if domain not in _ELECTRODE_SOLID_SPECS:
        raise ValueError(f"unknown electrode domain {domain!r}")
    eps_name, c_rav_name, _, submesh_name = _ELECTRODE_SOLID_SPECS[domain]
    eps_var, eps_arr = _read_solution_spatial_variable(solution, eps_name)
    c_rav_var, c_arr = _read_solution_spatial_variable(solution, c_rav_name)
    fraction = _solution_accessible_fraction(solution, accessible_fraction)
    all_models = getattr(solution, "all_models", None) or ()
    model = all_models[-1] if all_models else None
    weights = _normalized_axial_weights(
        eps_arr.shape[0],
        c_rav_var,
        eps_var,
        submesh_name=submesh_name,
        model=model,
    )
    return integrate_electrode_solid_lithium_mol(
        eps_arr,
        c_arr,
        domain=domain,
        accessible_fraction=fraction,
        weights=weights,
    )


def extract_metal_porosity_reference_profile(
    solution: Any,
    *,
    lithium_metal_partial_molar_volume_m3_mol: float | None = None,
) -> np.ndarray:
    """Extract an immutable 1D float64 metal porosity profile v_m,*(x) from an RPT tail solution."""
    import pybamm

    if not isinstance(solution, pybamm.Solution) or isinstance(
        solution, pybamm.EmptySolution
    ):
        raise TypeError("a nonempty PyBaMM Solution is required")
    all_models = getattr(solution, "all_models", None) or ()
    if not all_models:
        raise ValueError("PyBaMM Solution has no associated model")
    model = all_models[-1]
    all_inputs = getattr(solution, "all_inputs", None) or ()
    inputs = dict(all_inputs[-1]) if all_inputs else {}

    if lithium_metal_partial_molar_volume_m3_mol is not None:
        if isinstance(
            lithium_metal_partial_molar_volume_m3_mol, (bool, np.bool_)
        ) or not isinstance(lithium_metal_partial_molar_volume_m3_mol, Real):
            raise TypeError(
                "lithium_metal_partial_molar_volume_m3_mol must be a positive finite scalar"
            )
        v_bar_li = float(lithium_metal_partial_molar_volume_m3_mol)
        if not math.isfinite(v_bar_li) or v_bar_li <= 0.0:
            raise ValueError(
                "lithium_metal_partial_molar_volume_m3_mol must be finite and positive"
            )
    else:
        param = getattr(model, "param", None)
        v_bar_symbol = getattr(param, "V_bar_Li", None)
        if not getattr(model, "can_process_symbols", False) or v_bar_symbol is None:
            raise ValueError(
                "cannot resolve Lithium metal partial molar volume [m3.mol-1] from solution model"
            )
        raw_v = np.asarray(
            model.process_symbol(v_bar_symbol).evaluate(inputs=inputs),
            dtype=np.float64,
        )
        if raw_v.size != 1:
            raise ValueError("Lithium metal partial molar volume must evaluate to a scalar")
        v_bar_li = float(raw_v.reshape(-1)[0])
        if not math.isfinite(v_bar_li) or v_bar_li <= 0.0:
            raise ValueError(
                "Lithium metal partial molar volume must be finite and positive"
            )

    c_pl_var, c_pl_arr = _read_solution_spatial_variable(
        solution, "Negative lithium plating concentration [mol.m-3]"
    )
    c_dead_var, c_dead_arr = _read_solution_spatial_variable(
        solution, "Negative dead lithium concentration [mol.m-3]"
    )
    if c_pl_arr.shape != c_dead_arr.shape:
        raise ValueError(
            f"negative plating/dead concentration shapes differ: {c_pl_arr.shape} vs {c_dead_arr.shape}"
        )
    c_pl_end = c_pl_arr[:, -1]
    c_dead_end = c_dead_arr[:, -1]
    if np.any(c_pl_end < 0.0) or np.any(c_dead_end < 0.0):
        raise ValueError(
            "metal porosity reference extraction requires nonnegative local plating and dead lithium"
        )

    n_x = int(c_pl_end.shape[0])
    for var_obj in (c_pl_var, c_dead_var):
        mesh = getattr(var_obj, "mesh", None)
        if mesh is not None:
            npts = getattr(mesh, "npts", None)
            if npts is None and hasattr(mesh, "nodes"):
                npts = len(mesh.nodes)
            if npts is not None and int(npts) != n_x:
                raise ValueError(
                    f"profile length {n_x} does not match negative axial mesh npts {int(npts)}"
                )
    y_slices = getattr(model, "y_slices", None)
    if isinstance(y_slices, dict):
        for symbol, slices in y_slices.items():
            if getattr(symbol, "name", None) == "Negative lithium plating concentration [mol.m-3]":
                slice_len = sum(s.stop - s.start for s in slices)
                if slice_len != n_x:
                    raise ValueError(
                        f"profile length {n_x} does not match negative axial slice width {slice_len}"
                    )
                break

    profile = np.array(v_bar_li * (c_pl_end + c_dead_end), dtype=np.float64, copy=True)
    if profile.ndim != 1 or profile.size != n_x or not np.isfinite(profile).all() or np.any(profile < 0.0):
        raise ValueError("extracted metal porosity reference profile must be finite and nonnegative")
    profile.setflags(write=False)
    return profile


def _ends(solution, variable_name: str) -> tuple[float, float]:
    try:
        values = np.asarray(solution[variable_name].entries, dtype=np.float64).reshape(-1)
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ValueError(f"7D DFN lacks dry-out observable {variable_name!r}") from exc
    if values.size < 2 or not np.isfinite(values).all():
        raise ValueError(f"dry-out observable {variable_name!r} is incomplete or nonfinite")
    return float(values[0]), float(values[-1])


def _minimum(solution, variable_name: str) -> float:
    values = np.asarray(solution[variable_name].entries, dtype=np.float64).reshape(-1)
    if values.size < 2 or not np.isfinite(values).all():
        raise ValueError(f"dry-out state {variable_name!r} is incomplete or nonfinite")
    return float(values.min())


def extract_joule_mj1_dryout_observables(solution) -> dict:
    """Return batch endpoint observables without assuming solvent chemistry.

    `solution` must be a completed RPT or cycling batch. Pore volume uses the
    registered physical MJ1 geometry. The returned SEI/plating differences
    and LAM differences are diagnostic increments, not a closed lithium balance
    by themselves.
    """
    import pybamm

    if not isinstance(solution, pybamm.Solution) or isinstance(solution, pybamm.EmptySolution):
        raise TypeError("a nonempty PyBaMM Solution is required")
    cycles = list(getattr(solution, "cycles", None) or [])
    if len(cycles) > 1:
        raise ValueError(
            "pass one completed cycle solution, not a concatenated RPT-plus-ageing history"
        )
    batch = cycles[0] if cycles else solution
    time = np.asarray(batch.t, dtype=np.float64).reshape(-1)
    if time.size < 2 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("dry-out extraction requires finite increasing solution time")
    batch_model = batch.all_models[-1]
    porosity_submodel = (getattr(batch_model, "submodels", None) or {}).get("porosity")
    metal_porosity_lambda = float(
        getattr(porosity_submodel, "metal_porosity_lambda", 1.0)
    )
    output_names = set(batch_model.variables)
    has_separate_physical_porosity = all(
        key in output_names for key in _PHYSICAL_POROSITY.values()
    )
    requested = dict(_VARIABLES)
    if has_separate_physical_porosity:
        requested.update(_PHYSICAL_POROSITY)
    values = {name: _ends(batch, key) for name, key in requested.items()}
    particle_series = (
        extract_solution_electrode_solid_lithium_mol(batch, "negative")
        + extract_solution_electrode_solid_lithium_mol(batch, "positive")
    )
    if particle_series.size < 2 or not np.isfinite(particle_series).all():
        raise ValueError("dry-out observable 'particle_lithium_mol' is incomplete or nonfinite")
    values["particle_lithium_mol"] = (
        float(particle_series[0]),
        float(particle_series[-1]),
    )
    liquid_porosity = {
        name: _ends(batch, _VARIABLES[name])
        for name in _PHYSICAL_POROSITY
    } if has_separate_physical_porosity else None
    pore_volume = tuple(
        AREA * (
            L_N * values["negative_porosity"][endpoint]
            + L_S * values["separator_porosity"][endpoint]
            + L_P * values["positive_porosity"][endpoint]
        )
        for endpoint in (0, 1)
    )
    if min(pore_volume) <= 0 or any(
        not 0 < value < 1
        for name in ("negative_porosity", "separator_porosity", "positive_porosity")
        for value in values[name]
    ):
        raise ValueError("DFN pore volume or porosity is outside physical bounds")
    liquid_pore_volume = None
    if liquid_porosity is not None:
        liquid_pore_volume = tuple(
            AREA * (
                L_N * liquid_porosity["negative_porosity"][endpoint]
                + L_S * liquid_porosity["separator_porosity"][endpoint]
                + L_P * liquid_porosity["positive_porosity"][endpoint]
            )
            for endpoint in (0, 1)
        )
        if min(liquid_pore_volume) <= 0 or any(
            liquid_porosity[name][endpoint] > values[name][endpoint] + 1e-12
            for name in liquid_porosity
            for endpoint in (0, 1)
        ):
            raise ValueError("liquid-filled porosity exceeds physical pore capacity")
    loss_increments = {
        name: values[name][1] - values[name][0]
        for name in (
            "planar_sei_lithium_loss_mol",
            "crack_sei_lithium_loss_mol",
            "plating_lithium_loss_mol",
            "negative_lam_lithium_loss_mol",
            "positive_lam_lithium_loss_mol",
        )
    }
    if any(
        loss_increments[name] < -1e-12
        for name in (
            "planar_sei_lithium_loss_mol",
            "crack_sei_lithium_loss_mol",
            "negative_lam_lithium_loss_mol",
            "positive_lam_lithium_loss_mol",
        )
    ):
        raise ValueError("cumulative SEI or LAM lithium-loss variable decreased beyond numerical tolerance")
    inventory_loss = -sum(
        values[name][1] - values[name][0]
        for name in ("electrolyte_lithium_mol", "particle_lithium_mol")
    )
    total_lost_increment = (
        values["total_lithium_lost_mol"][1] - values["total_lithium_lost_mol"][0]
    )
    side_reaction_increment = (
        values["side_reaction_lithium_loss_mol"][1]
        - values["side_reaction_lithium_loss_mol"][0]
    )
    lam_loss = (
        loss_increments["negative_lam_lithium_loss_mol"]
        + loss_increments["positive_lam_lithium_loss_mol"]
    )
    minimum_concentration = {
        name: _minimum(batch, _VARIABLES[name])
        for name in (
            "plated_lithium_concentration_mol_m3",
            "dead_lithium_concentration_mol_m3",
        )
    }
    minimum_local_concentration = {
        "plated_lithium_concentration_mol_m3": _minimum(
            batch, "Negative lithium plating concentration [mol.m-3]"
        ),
        "dead_lithium_concentration_mol_m3": _minimum(
            batch, "Negative dead lithium concentration [mol.m-3]"
        ),
    }
    physical_rejections = [
        f"negative_{name}"
        for name, value in minimum_local_concentration.items()
        if value < -1e-12
    ]
    return {
        "time_interval_s": (float(time[0]), float(time[-1])),
        "pore_volume_m3": pore_volume,
        "liquid_filled_pore_volume_m3": liquid_pore_volume,
        "porosity_semantics": (
            "structural_and_separate_liquid_filled"
            if has_separate_physical_porosity else "structural_fully_wetted_model"
        ),
        "metal_porosity_lambda": metal_porosity_lambda,
        "endpoint_values": values,
        "loss_increments_mol": loss_increments,
        "lithium_balance_diagnostics_mol": {
            "inventory_loss": inventory_loss,
            "total_lost_increment": total_lost_increment,
            "side_reaction_loss_increment": side_reaction_increment,
            "lam_loss_increment": lam_loss,
            "inventory_vs_total_lost_residual": inventory_loss - total_lost_increment,
            "inventory_vs_side_reactions_plus_lam_residual": (
                inventory_loss - side_reaction_increment - lam_loss
            ),
        },
        "mechanism_balance_claimed": False,
        "minimum_concentration_mol_m3": minimum_concentration,
        "minimum_local_concentration_mol_m3": minimum_local_concentration,
        "physical_state_valid": not physical_rejections,
        "physical_state_rejection_reasons": physical_rejections,
        "nonnegative_tolerance_mol_m3": 1e-12,
        "ec_solvent_amount_available_from_dfn": False,
        "external_reservoir_update_applied": False,
        "geometry_source": "configs/cell_specs/lg_mj1_spec.py fixed MJ1 area and thicknesses",
        "batch_scope": "one completed PyBaMM cycle",
    }
