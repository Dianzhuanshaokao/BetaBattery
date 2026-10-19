"""Extract dry-out ledger observables from a completed MJ1 7D DFN solution.

The DFN exposes porosity, lithium inventory and SEI loss, but has no dynamic
EC solvent amount. This module never invents EC data or applies a reservoir
update; callers must supply the external EC ledger separately.
"""

from __future__ import annotations

import numpy as np

from configs.cell_specs.lg_mj1_spec import AREA, L_N, L_P, L_S


_VARIABLES = {
    "negative_porosity": "X-averaged negative electrode porosity",
    "separator_porosity": "X-averaged separator porosity",
    "positive_porosity": "X-averaged positive electrode porosity",
    "electrolyte_lithium_mol": "Total lithium in electrolyte [mol]",
    "particle_lithium_mol": "Total lithium in particles [mol]",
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
    output_names = set(batch.all_models[-1].variables)
    has_separate_physical_porosity = all(
        key in output_names for key in _PHYSICAL_POROSITY.values()
    )
    requested = dict(_VARIABLES)
    if has_separate_physical_porosity:
        requested.update(_PHYSICAL_POROSITY)
    values = {name: _ends(batch, key) for name, key in requested.items()}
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
