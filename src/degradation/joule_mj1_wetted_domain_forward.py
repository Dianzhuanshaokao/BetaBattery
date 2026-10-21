"""Named 7D DFN batches restarted from conserved accessible-domain states."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping

import numpy as np

from configs.cell_specs.lg_mj1_spec import AREA, L_N, L_P, L_S
from degradation.joule_mj1_7d_forward import JouleMj1SevenDForward
from degradation.joule_mj1_dryout_observables import extract_joule_mj1_dryout_observables
from degradation.joule_mj1_wetted_domain import (
    ACCESSIBLE_DOMAIN_INPUT,
    SolidLithiumInventory,
    build_joule_mj1_wetted_domain_dfn,
    initialise_wetted_domain_from_state,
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


def _solid_amounts(reader, *, fraction: float, lithium_per_sei_mole: float) -> SolidLithiumInventory:
    volume = AREA * L_N * fraction
    return SolidLithiumInventory(
        reader("Total lithium in negative electrode [mol]"),
        reader("Total lithium in positive electrode [mol]"),
        volume * lithium_per_sei_mole * reader("X-averaged negative SEI concentration [mol.m-3]"),
        volume * lithium_per_sei_mole * reader("X-averaged negative SEI on cracks concentration [mol.m-3]"),
        volume * reader("X-averaged negative lithium plating concentration [mol.m-3]"),
        volume * reader("X-averaged negative dead lithium concentration [mol.m-3]"),
    )


def extract_wetted_solid_lithium(solution, *, lithium_per_sei_mole: float) -> SolidLithiumInventory:
    z_sei = float(lithium_per_sei_mole)
    if not math.isfinite(z_sei) or z_sei <= 0:
        raise ValueError("explicit positive Li/SEI stoichiometry is required")

    def last(name):
        values = np.asarray(solution[name].entries, dtype=float).reshape(-1)
        if not values.size or not np.isfinite(values).all():
            raise ValueError(f"nonfinite solid inventory variable {name}")
        return float(values[-1])

    return _solid_amounts(last, fraction=_fraction_from_solution(solution), lithium_per_sei_mole=z_sei)


def evaluate_wetted_initial_state(model, parameter_values, solver, var_pts, *, fraction: float) -> dict:
    """Evaluate mapped initial expressions; no ODE or algebraic solve occurs."""
    import pybamm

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
    simulation = pybamm.Simulation(model, parameter_values=parameter_values, solver=solver, var_pts=var_pts)
    simulation.build(inputs=inputs)
    built = simulation.built_model
    state = np.asarray(built.concatenated_initial_conditions.evaluate(inputs=inputs)).reshape(-1, 1)

    def read(name):
        value = np.asarray(built.get_processed_variable_or_event(name).evaluate(t=0, y=state, inputs=inputs)).item()
        if not math.isfinite(value):
            raise ValueError(f"mapped initial variable {name} is nonfinite")
        return float(value)

    solid = _solid_amounts(read, fraction=fraction, lithium_per_sei_mole=float(parameter_values["Ratio of lithium moles to SEI moles"]))
    pore = fraction * AREA * (
        L_N * read("X-averaged negative electrode porosity")
        + L_S * read("X-averaged separator porosity")
        + L_P * read("X-averaged positive electrode porosity")
    )
    return {
        "solid_lithium_mol": asdict(solid),
        "electrolyte_lithium_mol": read("Total lithium in electrolyte [mol]"),
        "accessible_pore_volume_m3": pore,
        "fraction": fraction,
        "ode_or_algebraic_solver_executed": False,
    }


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
        volume_tolerance_m3: float, max_step_duration, var_pts,
    ):
        if not isinstance(handoff, WettedDomainHandoff):
            raise TypeError("an explicit wetted-domain handoff is required")
        for value in (amount_tolerance_mol, volume_tolerance_m3):
            if not math.isfinite(float(value)) or value <= 0:
                raise ValueError("explicit positive numerical balance tolerances are required")
        super().__init__(
            full_parameter_values=full_parameter_values,
            log10_7d_parameters=log10_7d_parameters,
            solver=solver, max_step_duration=max_step_duration, var_pts=var_pts,
        )
        self.model = build_joule_mj1_wetted_domain_dfn()
        self._wire_explicit_dead_lithium_state()
        self.handoff = handoff
        self.amount_tolerance_mol = float(amount_tolerance_mol)
        self.volume_tolerance_m3 = float(volume_tolerance_m3)
        self._wetting_inputs = {ACCESSIBLE_DOMAIN_INPUT: handoff.target_fraction}

    def _run(self, **kwargs):
        source = kwargs["starting_solution"]
        if source is None:
            raise ValueError("accessible-domain execution requires an explicit source Solution")
        h = self.handoff
        mapping = initialise_wetted_domain_from_state(
            self.model, source,
            fraction_before=h.source_fraction, fraction_after=h.target_fraction,
            liquid_lithium_before_mol=h.source_liquid_lithium_mol,
            liquid_lithium_after_mol=h.target_liquid_lithium_mol,
        )
        audit = evaluate_wetted_initial_state(
            self.model, self.parameter_values, self.solver, self.var_pts,
            fraction=h.target_fraction,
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
            raise ValueError("mapped accessible pore volume differs from the accepted boundary")
        self._simulations.clear()
        self._steps.clear()
        execution = dict(kwargs)
        execution["starting_solution"] = None
        result = super()._run(**execution)
        result.update({
            "model_form": "fully_wetted_accessible_domain_with_external_dry_pools",
            "accessible_domain_fraction": h.target_fraction,
            "source_model_time_s": float(source.t[-1]),
            "model_time_reset_at_batch_start": True,
            "starting_solution_history_concatenated": False,
            "domain_initialisation": mapping,
            "initial_state_audit": audit,
            "initial_solid_alignment_residual_mol": differences,
            "initial_liquid_alignment_residual_mol": liquid_error,
            "initial_pore_alignment_residual_m3": volume_error,
        })
        return result
