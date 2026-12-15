"""Official-scale boundary-aware twin-branch runner for Issue #37 stage two.

This module reuses the project's accessible-domain dry-out / EC ledger update
per branch and applies the same fraction handoff remap as the nominal CCCV
engine, while keeping each branch's states and ledgers independent.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from configs.cell_specs.lg_mj1_spec import AREA, L_N, L_P, L_S
from cccv_simulation.dryout_bridge import DryoutBoundary
from cccv_simulation.dryout_observables import (
    _ELECTRODE_SOLID_SPECS,
    integrate_electrode_solid_lithium_mol,
)
from cccv_simulation.issue37_experiments import (
    ArmSpec,
    TwinExperiment,
    _jsonable,
    _summary_stats,
    _write_json,
)
from cccv_simulation.issue37_twin import (
    CURRENT_INPUT,
    FRACTION_INPUT,
    LAM_PARAMETER,
    pack_combined_state,
    unpack_branch_states,
)
from cccv_simulation.rpt_protocol import (
    ContinuousCCCVAction,
    cycle_step_list,
    rebuild_boundary_and_handoff,
)
from cccv_simulation.step_runtime_cache import (
    _evaluate_scale,
    _state_variable_entries,
)
from cccv_simulation.wetted_domain import SolidLithiumInventory
from cccv_simulation.wetted_domain_boundary import (
    AccessibleDomainBoundary,
    advance_accessible_domain_boundary,
)
from cccv_simulation.wetted_domain_forward import WettedDomainHandoff


_DRYOUT_VARIABLES = {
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
_SOLID_PARTICLE_NAMES = {
    "negative": (
        "Negative electrode active material volume fraction",
        "R-averaged negative particle concentration [mol.m-3]",
    ),
    "positive": (
        "Positive electrode active material volume fraction",
        "R-averaged positive particle concentration [mol.m-3]",
    ),
}


def _branch_value(branch: Any, state: np.ndarray, name: str, *, fraction: float, current: float = 0.0) -> np.ndarray:
    fn = branch.diagnostic_fns.get(name)
    if fn is None:
        raise KeyError(f"branch diagnostic variable unavailable: {name}")
    return np.asarray(fn(0.0, state, current, float(fraction)), dtype=float).reshape(-1)


def _particle_lithium_mol(
    branch: Any, state: np.ndarray, domain: str, *, fraction: float
) -> float:
    eps_name, c_name = _SOLID_PARTICLE_NAMES[domain]
    eps = _branch_value(branch, state, eps_name, fraction=fraction)
    c_rav = _branch_value(branch, state, c_name, fraction=fraction)
    if eps.size != c_rav.size:
        raise ValueError(f"particle profile shape mismatch for {domain}: {eps.size} vs {c_rav.size}")
    n_x = eps.size
    weights = np.full(n_x, 1.0 / n_x, dtype=float)
    amount = integrate_electrode_solid_lithium_mol(
        eps.reshape(n_x, 1),
        c_rav.reshape(n_x, 1),
        domain=domain,
        accessible_fraction=float(fraction),
        weights=weights,
    )
    return float(np.asarray(amount).reshape(-1)[-1])


def _solid_inventory_at_state(
    branch: Any, state: np.ndarray, *, fraction: float, lithium_per_sei_mole: float
) -> SolidLithiumInventory:
    negative = _particle_lithium_mol(branch, state, "negative", fraction=fraction)
    positive = _particle_lithium_mol(branch, state, "positive", fraction=fraction)
    volume = AREA * L_N * fraction
    planar_sei = volume * lithium_per_sei_mole * float(
        _branch_value(
            branch,
            state,
            "X-averaged negative SEI concentration [mol.m-3]",
            fraction=fraction,
        )[0]
    )
    crack_sei = volume * lithium_per_sei_mole * float(
        _branch_value(
            branch,
            state,
            "X-averaged negative SEI on cracks concentration [mol.m-3]",
            fraction=fraction,
        )[0]
    )
    plated = volume * float(
        _branch_value(
            branch,
            state,
            "X-averaged negative lithium plating concentration [mol.m-3]",
            fraction=fraction,
        )[0]
    )
    dead = volume * float(
        _branch_value(
            branch,
            state,
            "X-averaged negative dead lithium concentration [mol.m-3]",
            fraction=fraction,
        )[0]
    )
    return SolidLithiumInventory(
        negative_particles_mol=negative,
        positive_particles_mol=positive,
        planar_sei_mol=planar_sei,
        crack_sei_mol=crack_sei,
        plated_mol=plated,
        dead_mol=dead,
    )


def _total_lithium(
    solid: SolidLithiumInventory,
    boundary: AccessibleDomainBoundary,
    mechanical_lam_increment_mol: float,
) -> float:
    return (
        sum(asdict(solid).values())
        + sum(asdict(boundary.dry_solid_increment).values())
        + boundary.local.jelly_roll_lithium_mol
        + boundary.local.reservoir_lithium_mol
        + float(mechanical_lam_increment_mol)
    )


def extract_branch_cycle_observables(
    branch: Any,
    boundary: AccessibleDomainBoundary,
    *,
    y_start: np.ndarray,
    y_end: np.ndarray,
    state_samples: Sequence[np.ndarray],
    cycle_duration_s: float,
    current: float = 0.0,
) -> tuple[dict[str, Any], SolidLithiumInventory]:
    fraction = float(boundary.accessible_fraction)
    lithium_per_sei_mole = float(
        branch.parameter_values["Ratio of lithium moles to SEI moles"]
    )
    values: dict[str, tuple[float, float]] = {}
    for key, name in _DRYOUT_VARIABLES.items():
        start_value = float(_branch_value(branch, y_start, name, fraction=fraction, current=current)[0])
        end_value = float(_branch_value(branch, y_end, name, fraction=fraction, current=current)[0])
        values[key] = (start_value, end_value)
    # Separate physical porosity is absent in the registered accessible-domain model;
    # detect it from available diagnostic variables to mirror the extractor contract.
    available_names = set(branch.diagnostic_fns)
    has_separate_physical_porosity = all(
        name in available_names for name in _PHYSICAL_POROSITY.values()
    )
    if has_separate_physical_porosity:
        for key, name in _PHYSICAL_POROSITY.items():
            start_value = float(_branch_value(branch, y_start, name, fraction=fraction, current=current)[0])
            end_value = float(_branch_value(branch, y_end, name, fraction=fraction, current=current)[0])
            values[key] = (start_value, end_value)
    particle_start = (
        _particle_lithium_mol(branch, y_start, "negative", fraction=fraction)
        + _particle_lithium_mol(branch, y_start, "positive", fraction=fraction)
    )
    particle_end = (
        _particle_lithium_mol(branch, y_end, "negative", fraction=fraction)
        + _particle_lithium_mol(branch, y_end, "positive", fraction=fraction)
    )
    values["particle_lithium_mol"] = (particle_start, particle_end)
    full_pore = tuple(
        AREA
        * (
            L_N * values["negative_porosity"][i]
            + L_S * values["separator_porosity"][i]
            + L_P * values["positive_porosity"][i]
        )
        for i in (0, 1)
    )
    if min(full_pore) <= 0 or any(
        not 0 < value < 1
        for key in ("negative_porosity", "separator_porosity", "positive_porosity")
        for value in values[key]
    ):
        raise ValueError("branch DFN pore volume or porosity outside physical bounds")
    wet_pore = tuple(fraction * value for value in full_pore)
    loss_increments = {
        key: values[key][1] - values[key][0]
        for key in (
            "planar_sei_lithium_loss_mol",
            "crack_sei_lithium_loss_mol",
            "plating_lithium_loss_mol",
            "negative_lam_lithium_loss_mol",
            "positive_lam_lithium_loss_mol",
        )
    }
    if any(
        loss_increments[key] < -1e-12
        for key in (
            "planar_sei_lithium_loss_mol",
            "crack_sei_lithium_loss_mol",
            "negative_lam_lithium_loss_mol",
            "positive_lam_lithium_loss_mol",
        )
    ):
        raise ValueError("cumulative SEI or LAM lithium-loss variable decreased")

    def _minimum(name: str, *, spatial: bool = False) -> float:
        sample_values = []
        for state in state_samples:
            arr = _branch_value(branch, state, name, fraction=fraction, current=current)
            sample_values.append(float(np.min(arr)))
        return float(min(sample_values))

    minimum_concentration = {
        "plated_lithium_concentration_mol_m3": _minimum(
            "X-averaged negative lithium plating concentration [mol.m-3]"
        ),
        "dead_lithium_concentration_mol_m3": _minimum(
            "X-averaged negative dead lithium concentration [mol.m-3]"
        ),
    }
    minimum_local_concentration = {
        "plated_lithium_concentration_mol_m3": _minimum(
            "Negative lithium plating concentration [mol.m-3]"
        ),
        "dead_lithium_concentration_mol_m3": _minimum(
            "Negative dead lithium concentration [mol.m-3]"
        ),
    }
    physical_rejections = [
        f"negative_{name}"
        for name, value in minimum_local_concentration.items()
        if value < -1e-12
    ]
    inventory_loss = -(
        (values["electrolyte_lithium_mol"][1] - values["electrolyte_lithium_mol"][0])
        + (particle_end - particle_start)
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
    observables = {
        "time_interval_s": (0.0, float(cycle_duration_s)),
        "pore_volume_m3": wet_pore,
        "liquid_filled_pore_volume_m3": wet_pore,
        "porosity_semantics": (
            "structural_and_separate_liquid_filled"
            if has_separate_physical_porosity
            else "structural_fully_wetted_model"
        ),
        "metal_porosity_lambda": float(
            getattr(getattr(branch, "equation_diagnostic", None), "metal_porosity_lambda", 1.0)
        ),
        "endpoint_values": values,
        "loss_increments_mol": loss_increments,
        "lithium_balance_diagnostics_mol": {
            "inventory_loss": float(inventory_loss),
            "total_lost_increment": float(total_lost_increment),
            "side_reaction_loss_increment": float(side_reaction_increment),
            "lam_loss_increment": float(lam_loss),
            "inventory_vs_total_lost_residual": float(inventory_loss - total_lost_increment),
            "inventory_vs_side_reactions_plus_lam_residual": float(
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
        "batch_scope": "one completed nominal cycle",
        "full_area_reference_pore_volume_m3": full_pore,
        "physical_total_pore_volume_m3": tuple(
            boundary.dry_pore_volume_m3 + value for value in wet_pore
        ),
        "pore_volume_scope": "accessible_domain_only",
        "dry_pore_volume_m3": float(boundary.dry_pore_volume_m3),
        "accessible_domain_fraction": fraction,
        "porosity_semantics": "fully_wetted_accessible_domain_with_separate_dry_pores",
        "lithium_amounts_scaled_again": False,
    }
    solid_end = _solid_inventory_at_state(
        branch, y_end, fraction=fraction, lithium_per_sei_mole=lithium_per_sei_mole
    )
    return observables, solid_end


def scale_boundary(boundary: AccessibleDomainBoundary, weight: float) -> AccessibleDomainBoundary:
    weight = float(weight)
    if not math.isfinite(weight) or weight <= 0.0:
        raise ValueError("branch weight must be positive finite")
    local = asdict(boundary.local)
    local_scaled = {
        key: (value if key == "effective_wetted_fraction" else weight * value)
        for key, value in local.items()
    }
    dry_scaled = {key: weight * value for key, value in asdict(boundary.dry_solid_increment).items()}
    return AccessibleDomainBoundary(
        accessible_fraction=weight * boundary.accessible_fraction,
        dry_pore_volume_m3=weight * boundary.dry_pore_volume_m3,
        local=DryoutBoundary(**local_scaled),
        dry_solid_increment=SolidLithiumInventory(**dry_scaled),
    )


def scale_handoff(handoff: WettedDomainHandoff, weight: float) -> WettedDomainHandoff:
    weight = float(weight)
    scaled_solid = {
        key: weight * value for key, value in asdict(handoff.target_solid_lithium).items()
    }
    return WettedDomainHandoff(
        source_fraction=weight * handoff.source_fraction,
        target_fraction=weight * handoff.target_fraction,
        source_liquid_lithium_mol=weight * handoff.source_liquid_lithium_mol,
        target_liquid_lithium_mol=weight * handoff.target_liquid_lithium_mol,
        target_pore_volume_m3=weight * handoff.target_pore_volume_m3,
        target_solid_lithium=SolidLithiumInventory(**scaled_solid),
    )


def audit_branch_initial_state(
    branch: Any,
    boundary: AccessibleDomainBoundary,
    handoff: WettedDomainHandoff,
    state: np.ndarray,
    *,
    amount_tolerance_mol: float,
    volume_tolerance_m3: float,
) -> dict[str, Any]:
    fraction = float(boundary.accessible_fraction)
    lithium_per_sei_mole = float(
        branch.parameter_values["Ratio of lithium moles to SEI moles"]
    )
    solid = _solid_inventory_at_state(
        branch, state, fraction=fraction, lithium_per_sei_mole=lithium_per_sei_mole
    )
    solid_errors = {
        key: float(getattr(solid, key) - getattr(handoff.target_solid_lithium, key))
        for key in asdict(solid)
    }
    liquid_li = float(
        _branch_value(
            branch, state, "Total lithium in electrolyte [mol]", fraction=fraction
        )[0]
    )
    liquid_error = liquid_li - float(handoff.target_liquid_lithium_mol)
    pore = fraction * AREA * (
        L_N
        * float(_branch_value(branch, state, "X-averaged negative electrode porosity", fraction=fraction)[0])
        + L_S
        * float(_branch_value(branch, state, "X-averaged separator porosity", fraction=fraction)[0])
        + L_P
        * float(_branch_value(branch, state, "X-averaged positive electrode porosity", fraction=fraction)[0])
    )
    pore_error = pore - float(handoff.target_pore_volume_m3)
    passed = bool(
        all(abs(value) <= amount_tolerance_mol for value in solid_errors.values())
        and abs(liquid_error) <= amount_tolerance_mol
        and abs(pore_error) <= volume_tolerance_m3
    )
    return {
        "passed": passed,
        "solid_errors_mol": solid_errors,
        "liquid_error_mol": float(liquid_error),
        "pore_error_m3": float(pore_error),
        "lithium_per_sei_mole": lithium_per_sei_mole,
    }


def remap_branch_state_fraction(
    branch: Any,
    source_state: np.ndarray,
    *,
    old_fraction: float,
    new_fraction: float,
    electrolyte_multiplier: float,
    current: float = 0.0,
) -> np.ndarray:
    """Mirror remap_solution_to_discretised_y0 for a raw branch state vector."""
    built_model = branch.built_model
    source_state = np.asarray(source_state, dtype=float).reshape(-1)
    target_inputs = {
        CURRENT_INPUT: float(current),
        FRACTION_INPUT: float(new_fraction),
    }
    source_inputs = {
        CURRENT_INPUT: float(current),
        FRACTION_INPUT: float(old_fraction),
    }
    target_initial = built_model.concatenated_initial_conditions
    target_y0 = np.asarray(target_initial.evaluate(inputs=target_inputs), dtype=float).reshape(-1)
    if target_y0.size != source_state.size:
        raise ValueError("branch state vector length differs from target initial conditions")
    entries = _state_variable_entries(built_model, state_size=source_state.size)
    for name, records in entries.items():
        for target_variable, target_slices, target_length in records:
            source_records = entries.get(name, [])
            matching = [record for record in source_records if record[2] == target_length]
            if len(matching) > 1:
                target_domain = tuple(getattr(target_variable, "domain", ()) or ())
                matching = [
                    record
                    for record in matching
                    if tuple(getattr(record[0], "domain", ()) or ()) == target_domain
                ]
            if len(matching) != 1:
                raise ValueError(
                    f"branch field {name!r} does not map uniquely (matches={len(matching)})"
                )
            source_variable, source_slices, source_length = matching[0]
            source_native = np.concatenate(
                [source_state[state_slice] for state_slice in source_slices]
            )
            if source_native.size != source_length or source_length != target_length:
                raise ValueError(f"branch field {name!r} inconsistent length")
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
            for target_slice in target_slices:
                width = target_slice.stop - target_slice.start
                target_y0[target_slice] = target_native[offset:offset + width]
                offset += width
            if offset != target_length:
                raise ValueError(f"branch field {name!r} incomplete assignment")
    if not np.isfinite(target_y0).all():
        raise ValueError("remapped branch state has nonfinite values")
    return target_y0


def _compact_stats(array: np.ndarray) -> dict[str, Any]:
    values = np.asarray(array, dtype=float).reshape(-1)
    if values.size == 0:
        return {"size": 0}
    result = {
        "size": int(values.size),
        "mean": float(np.mean(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }
    return result


class OfficialTwinExperiment(TwinExperiment):
    """Twin experiment with per-branch official dry-out boundary/EC updates."""

    def __init__(
        self,
        *,
        checkpoint: Any,
        protocol_history: str,
        arm: ArmSpec,
        comps: Mapping[str, Any],
        data_root: Path,
        repo_root: Path,
    ):
        self.checkpoint = checkpoint
        super().__init__(
            checkpoint=checkpoint,
            protocol_history=protocol_history,
            arm=arm,
            comps=comps,
            data_root=data_root,
            repo_root=repo_root,
        )
        self.contact_resistances = arm.contact_resistances()
        self.area_weights = [float(w) for w in arm.weights]
        self.amount_tolerance_mol = float(comps["amount_tolerance_mol"])
        self.volume_tolerance_m3 = float(comps["volume_tolerance_m3"])
        self.ec_partial_molar_volume_m3_mol = float(
            comps["ec_partial_molar_volume_m3_mol"]
        )
        self.metal_porosity_lambda = float(
            getattr(comps.get("equation_diagnostic"), "metal_porosity_lambda", 1.0)
        )
        self.branch_boundaries: list[AccessibleDomainBoundary] = []
        self.branch_handoffs: list[WettedDomainHandoff] = []
        self.branch_lam_mol: list[float] = []
        for weight in arm.weights:
            self.branch_boundaries.append(scale_boundary(checkpoint.boundary, weight))
            self.branch_handoffs.append(scale_handoff(checkpoint.pending_handoff, weight))
            self.branch_lam_mol.append(
                float(weight * float(checkpoint.mechanical_lam_increment_mol))
            )
        self.current_fractions = [
            boundary.accessible_fraction for boundary in self.branch_boundaries
        ]
        self.boundary_history: list[dict[str, Any]] = []
        self._cycle_state_samples: list[list[np.ndarray]] = []
        self.initial_audits = []
        branch_states, _, _ = unpack_branch_states(
            np.concatenate([self.X, self.Z]), n_branches=self.n_branches
        )
        for index, branch in enumerate(self.branches):
            audit = audit_branch_initial_state(
                branch,
                self.branch_boundaries[index],
                self.branch_handoffs[index],
                branch_states[index],
                amount_tolerance_mol=self.amount_tolerance_mol,
                volume_tolerance_m3=self.volume_tolerance_m3,
            )
            self.initial_audits.append(audit)
            if not audit["passed"]:
                raise RuntimeError(
                    f"initial branch {index} state audit failed: {audit}"
                )

    def diagnostics(self) -> dict[str, Any]:
        if not hasattr(self, "current_fractions"):
            return super().diagnostics()
        y = np.concatenate([self.X, self.Z])
        branch_states, q_ah, currents = unpack_branch_states(
            y, n_branches=len(self.branches)
        )
        result: dict[str, Any] = {"q_ah_state": float(q_ah), "branches": []}
        total_li = 0.0
        total_li_lost = 0.0
        total_electrolyte_li = 0.0
        total_pore_m3 = 0.0
        for index, branch in enumerate(self.branches):
            fraction = float(self.current_fractions[index])
            current = float(currents[index])
            dfn_voltage = float(
                branch.voltage_fn(0.0, branch_states[index], current, fraction)
            )
            contact_drop = (
                current / (self.area_weights[index] * AREA)
            ) * self.contact_resistances[index]
            voltage = dfn_voltage - contact_drop
            branch_diag: dict[str, Any] = {
                "name": branch.name,
                "fraction": fraction,
                "weight": self.arm.weights[index],
                "lam_value": branch.lam_value,
                "current_a": current,
                "voltage_v": voltage,
                "dfn_voltage_v": dfn_voltage,
                "contact_drop_v": contact_drop,
                "contact_resistance_ohm_m2": self.contact_resistances[index],
                "variables": {},
            }
            for var_name, fn in branch.diagnostic_fns.items():
                raw = np.asarray(
                    fn(0.0, branch_states[index], current, fraction), dtype=float
                ).reshape(-1)
                branch_diag["variables"][var_name] = _compact_stats(raw)
            variables = branch_diag["variables"]
            if "Total lithium [mol]" in variables:
                total_li += float(variables["Total lithium [mol]"]["mean"])
            if "Total lithium lost [mol]" in variables:
                total_li_lost += float(variables["Total lithium lost [mol]"]["mean"])
            if "Total lithium in electrolyte [mol]" in variables:
                total_electrolyte_li += float(
                    variables["Total lithium in electrolyte [mol]"]["mean"]
                )
            if all(
                name in variables
                for name in (
                    "X-averaged negative electrode porosity",
                    "X-averaged separator porosity",
                    "X-averaged positive electrode porosity",
                )
            ):
                eps_n = float(variables["X-averaged negative electrode porosity"]["mean"])
                eps_s = float(variables["X-averaged separator porosity"]["mean"])
                eps_p = float(variables["X-averaged positive electrode porosity"]["mean"])
                total_pore_m3 += fraction * AREA * (
                    L_N * eps_n + L_S * eps_s + L_P * eps_p
                )
            result["branches"].append(branch_diag)
        result["total_lithium_mol"] = float(total_li)
        result["total_lithium_lost_mol"] = float(total_li_lost)
        result["total_electrolyte_lithium_mol"] = float(total_electrolyte_li)
        result["accessible_pore_volume_m3"] = float(total_pore_m3)
        total_current = float(sum(item["current_a"] for item in result["branches"]))
        result["total_current_a"] = total_current
        if abs(total_current) > 1e-9:
            for item in result["branches"]:
                item["current_share"] = float(item["current_a"] / total_current)
        else:
            for item in result["branches"]:
                item["current_share"] = None
        return result

    def _run_generic_phase(self, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("fractions", self.current_fractions)
        record = super()._run_generic_phase(**kwargs)
        branch_states, _, _ = unpack_branch_states(
            np.concatenate([self.X, self.Z]), n_branches=self.n_branches
        )
        self._cycle_state_samples.append([state.copy() for state in branch_states])
        return record

    def _advance_boundaries(
        self,
        *,
        cycle_number: int,
        start_branch_states: Sequence[np.ndarray],
        cycle_duration_s: float,
    ) -> dict[str, Any]:
        final_y = np.concatenate([self.X, self.Z])
        end_branch_states, q_ah, currents = unpack_branch_states(
            final_y, n_branches=self.n_branches
        )
        samples = list(self._cycle_state_samples)
        if not samples:
            samples = [list(start_branch_states)]
        branch_updates = []
        next_boundaries: list[AccessibleDomainBoundary] = []
        next_handoffs: list[WettedDomainHandoff] = []
        next_lam: list[float] = []
        remapped_states: list[np.ndarray] = []
        old_pore_sum = float(
            sum(boundary.local.pore_volume_m3 for boundary in self.branch_boundaries)
        )
        for index, branch in enumerate(self.branches):
            boundary_before = self.branch_boundaries[index]
            handoff_before = self.branch_handoffs[index]
            lam_before = float(self.branch_lam_mol[index])
            state_start = start_branch_states[index]
            state_end = end_branch_states[index]
            branch_samples = [sample[index] for sample in samples]
            observables, solid_end = extract_branch_cycle_observables(
                branch,
                boundary_before,
                y_start=state_start,
                y_end=state_end,
                state_samples=branch_samples,
                cycle_duration_s=cycle_duration_s,
            )
            if not observables["physical_state_valid"]:
                raise RuntimeError(
                    f"cycle {cycle_number} branch {index} physical state rejected: "
                    f"{observables['physical_state_rejection_reasons']}"
                )
            transition = advance_accessible_domain_boundary(
                boundary_before,
                observables,
                solid_end,
                sei_partial_molar_volume_m3_mol=float(
                    branch.parameter_values["SEI partial molar volume [m3.mol-1]"]
                ),
                lithium_metal_partial_molar_volume_m3_mol=float(
                    branch.parameter_values["Lithium metal partial molar volume [m3.mol-1]"]
                ),
                ec_partial_molar_volume_m3_mol=self.ec_partial_molar_volume_m3_mol,
                amount_tolerance_mol=self.amount_tolerance_mol,
                volume_tolerance_m3=self.volume_tolerance_m3,
                reaction_lithium_identity_policy="reject",
                **(
                    {"metal_porosity_lambda": self.metal_porosity_lambda}
                    if self.metal_porosity_lambda != 1.0
                    else {}
                ),
            )
            if not transition.accepted or transition.state is None:
                raise RuntimeError(
                    f"cycle {cycle_number} branch {index} boundary rejected: "
                    f"{transition.rejection_reasons}"
                )
            lam_after = lam_before + float(
                observables["loss_increments_mol"]["negative_lam_lithium_loss_mol"]
                + observables["loss_increments_mol"]["positive_lam_lithium_loss_mol"]
            )
            next_boundary = transition.state
            next_handoff = WettedDomainHandoff(
                source_fraction=float(transition.diagnostics["old_accessible_fraction"]),
                target_fraction=float(next_boundary.accessible_fraction),
                source_liquid_lithium_mol=float(
                    transition.source_dfn_end_liquid_lithium_mol
                ),
                target_liquid_lithium_mol=float(
                    transition.target_mixed_liquid_lithium_mol
                ),
                target_pore_volume_m3=float(next_boundary.local.pore_volume_m3),
                target_solid_lithium=SolidLithiumInventory(
                    **asdict(transition.solid_transfer.wetted)
                ),
            )
            residual = _total_lithium(
                transition.solid_transfer.wetted, next_boundary, lam_after
            ) - _total_lithium(handoff_before.target_solid_lithium, boundary_before, lam_before)
            if not math.isfinite(residual) or abs(residual) > self.amount_tolerance_mol:
                raise RuntimeError(
                    f"cycle {cycle_number} branch {index} whole-cell Li balance rejected: "
                    f"{residual}"
                )
            multiplier = (
                next_handoff.target_liquid_lithium_mol
                / next_handoff.source_liquid_lithium_mol
            ) * (
                next_handoff.source_fraction / next_handoff.target_fraction
            )
            remapped = remap_branch_state_fraction(
                branch,
                state_end,
                old_fraction=boundary_before.accessible_fraction,
                new_fraction=next_boundary.accessible_fraction,
                electrolyte_multiplier=multiplier,
            )
            audit = audit_branch_initial_state(
                branch,
                next_boundary,
                next_handoff,
                remapped,
                amount_tolerance_mol=self.amount_tolerance_mol,
                volume_tolerance_m3=self.volume_tolerance_m3,
            )
            if not audit["passed"]:
                raise RuntimeError(
                    f"cycle {cycle_number} branch {index} remapped audit failed: {audit}"
                )
            branch_updates.append(
                {
                    "branch": index,
                    "old_fraction": float(boundary_before.accessible_fraction),
                    "new_fraction": float(next_boundary.accessible_fraction),
                    "beta": float(
                        transition.diagnostics["cycle_end_liquid_to_old_domain_pore_ratio"]
                    ),
                    "dry_pore_before_m3": float(boundary_before.dry_pore_volume_m3),
                    "dry_pore_after_m3": float(next_boundary.dry_pore_volume_m3),
                    "lam_before_mol": lam_before,
                    "lam_after_mol": lam_after,
                    "whole_cell_lithium_residual_mol": float(residual),
                    "electrolyte_multiplier": float(multiplier),
                    "audit": audit,
                    "observables": {
                        "time_interval_s": observables["time_interval_s"],
                        "pore_volume_m3": observables["pore_volume_m3"],
                        "physical_total_pore_volume_m3": observables[
                            "physical_total_pore_volume_m3"
                        ],
                        "endpoint_values": observables["endpoint_values"],
                        "loss_increments_mol": observables["loss_increments_mol"],
                        "lithium_balance_diagnostics_mol": observables[
                            "lithium_balance_diagnostics_mol"
                        ],
                        "minimum_local_concentration_mol_m3": observables[
                            "minimum_local_concentration_mol_m3"
                        ],
                    },
                    "external_diagnostics": {
                        key: (
                            float(value)
                            if isinstance(value, (int, float, np.floating))
                            else value
                        )
                        for key, value in dict(transition.diagnostics).items()
                        if isinstance(value, (int, float, np.floating))
                    },
                    "next_local": asdict(next_boundary.local),
                    "next_dry_solid_increment": asdict(next_boundary.dry_solid_increment),
                }
            )
            next_boundaries.append(next_boundary)
            next_handoffs.append(next_handoff)
            next_lam.append(lam_after)
            remapped_states.append(remapped)
        # Repack combined state with remapped branch states; preserve global q and
        # branch-current algebraic guesses.
        n_rhs_branch = self.branches[0].len_rhs
        n_alg_branch = self.branches[0].len_alg
        q_ah = float(self.X[-1])
        old_currents = np.asarray(
            self.Z[n_alg_branch * self.n_branches:], dtype=float
        ).copy()
        self.X = np.concatenate(
            [*(state[:n_rhs_branch] for state in remapped_states), np.array([q_ah])]
        )
        self.Z = np.concatenate(
            [*(state[n_rhs_branch:n_rhs_branch + n_alg_branch] for state in remapped_states), old_currents]
        )
        self.branch_boundaries = next_boundaries
        self.branch_handoffs = next_handoffs
        self.branch_lam_mol = next_lam
        self.current_fractions = [
            boundary.accessible_fraction for boundary in self.branch_boundaries
        ]
        cycle_summary = {
            "cycle_number": int(cycle_number),
            "branches": branch_updates,
            "whole_cell_lithium_residual_sum_mol": float(
                sum(item["whole_cell_lithium_residual_mol"] for item in branch_updates)
            ),
            "sum_old_fraction": float(sum(item["old_fraction"] for item in branch_updates)),
            "sum_new_fraction": float(sum(item["new_fraction"] for item in branch_updates)),
            "total_accessible_pore_before_m3": old_pore_sum,
        }
        self.boundary_history.append(cycle_summary)
        return cycle_summary

    def run_cycle(self, cycle_number: int, protocol_code: str) -> dict[str, Any]:
        start_branch_states, _, _ = unpack_branch_states(
            np.concatenate([self.X, self.Z]), n_branches=self.n_branches
        )
        start_branch_states = [state.copy() for state in start_branch_states]
        self._cycle_state_samples = [[state.copy() for state in start_branch_states]]
        phases = []
        discharge_mah = 0.0
        charge_mah = 0.0
        cycle_start = time.perf_counter()
        for spec in cycle_step_list(protocol_code):
            if spec["control"] == "CC":
                current = (-1.0 if spec["direction"] == "charge" else 1.0) * float(
                    spec["c_rate"]
                ) * 3.5
                p_values = (current, float(spec["until_voltage_v"]))
                mode = "CC"
            else:
                p_values = (
                    float(spec["voltage_v"]),
                    float(spec["until_current_c_rate"]) * 3.5,
                )
                mode = "CV"
            record = self._run_generic_phase(
                phase_label=spec["phase"],
                mode=mode,
                direction=spec["direction"],
                p_values=p_values,
                max_duration_s=48 * 3600,
                event_expected=True,
                t_eval=np.array([0.0, 48 * 3600.0]),
                metadata={"cycle_number": cycle_number, "protocol_code": protocol_code},
            )
            if spec["direction"] == "discharge":
                discharge_mah += record["dq_mah"]
            else:
                charge_mah += -record["dq_mah"]
            phases.append(record)
        cycle_duration = float(sum(phase["duration_s"] for phase in phases))
        boundary_summary = self._advance_boundaries(
            cycle_number=cycle_number,
            start_branch_states=start_branch_states,
            cycle_duration_s=cycle_duration,
        )
        self.cumulative_discharge_ah += discharge_mah / 1000.0
        return {
            "cycle_number": int(cycle_number),
            "protocol_code": protocol_code,
            "status": "completed",
            "discharge_capacity_mah": float(discharge_mah),
            "charge_capacity_mah": float(charge_mah),
            "wall_time_s": float(time.perf_counter() - cycle_start),
            "phases": phases,
            "boundary_update": boundary_summary,
            "end_diagnostics": self.diagnostics(),
        }

    def save_state(self, path: Path) -> dict[str, Any]:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"refusing to overwrite state file: {path}")
        np.savez(
            path,
            X=self.X,
            Z=self.Z,
            q_ah=np.array([float(self.X[-1])]),
            model_time_s=np.array([float(self.model_time_s)]),
            cumulative_discharge_ah=np.array([float(self.cumulative_discharge_ah)]),
        )
        meta_path = path.with_suffix(".json")
        if meta_path.exists():
            raise FileExistsError(f"refusing to overwrite state metadata: {meta_path}")
        meta_path.write_text(
            json.dumps(
                _jsonable(
                    {
                        "arm": self.arm.record(float(self.base_lam)),
                        "current_fractions": list(self.current_fractions),
                        "branch_boundaries": [asdict(b) for b in self.branch_boundaries],
                        "branch_handoffs": [asdict(h) for h in self.branch_handoffs],
                        "branch_lam_mol": list(self.branch_lam_mol),
                        "model_time_s": self.model_time_s,
                        "cumulative_discharge_ah": self.cumulative_discharge_ah,
                    }
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
        return {"path": str(path), "metadata": str(meta_path)}

    def load_state(self, path: Path) -> dict[str, Any]:
        payload = np.load(path)
        if payload["X"].size != self.X.size or payload["Z"].size != self.Z.size:
            raise ValueError("saved state size does not match runner")
        self.X = np.asarray(payload["X"], dtype=float).reshape(-1)
        self.Z = np.asarray(payload["Z"], dtype=float).reshape(-1)
        self.model_time_s = float(payload["model_time_s"][0])
        self.cumulative_discharge_ah = float(payload["cumulative_discharge_ah"][0])
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        self.current_fractions = [float(v) for v in meta["current_fractions"]]
        self.branch_boundaries = [
            AccessibleDomainBoundary(
                item["accessible_fraction"],
                item["dry_pore_volume_m3"],
                DryoutBoundary(**item["local"]),
                SolidLithiumInventory(**item["dry_solid_increment"]),
            )
            for item in meta["branch_boundaries"]
        ]
        self.branch_handoffs = [
            WettedDomainHandoff(
                source_fraction=item["source_fraction"],
                target_fraction=item["target_fraction"],
                source_liquid_lithium_mol=item["source_liquid_lithium_mol"],
                target_liquid_lithium_mol=item["target_liquid_lithium_mol"],
                target_pore_volume_m3=item["target_pore_volume_m3"],
                target_solid_lithium=SolidLithiumInventory(**item["target_solid_lithium"]),
            )
            for item in meta["branch_handoffs"]
        ]
        self.branch_lam_mol = [float(v) for v in meta["branch_lam_mol"]]
        return {"path": str(path), "metadata": str(path.with_suffix(".json"))}
