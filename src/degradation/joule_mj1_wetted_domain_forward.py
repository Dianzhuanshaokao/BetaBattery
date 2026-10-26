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
from degradation.joule_mj1_wetted_domain_boundary import (
    AccessibleDomainBoundary, advance_accessible_domain_boundary,
)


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


def _run_coupled_boundary_cycle(
    runner, *, cycle_number, forward_call, boundary, mechanical_lam_increment_mol,
    ec_partial_molar_volume_m3_mol, rpt_cycle=None,
) -> dict:
    """Apply the shared physical and inventory acceptance gates to one batch."""
    if not isinstance(boundary, AccessibleDomainBoundary):
        raise TypeError("an explicit accessible boundary is required")
    lam_before = float(mechanical_lam_increment_mol)
    ec_volume = float(ec_partial_molar_volume_m3_mol)
    if not math.isfinite(lam_before) or lam_before < 0:
        raise ValueError("mechanical LAM increment must be finite and nonnegative")
    if not math.isfinite(ec_volume) or ec_volume <= 0:
        raise ValueError("EC molar volume must be finite and positive")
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
    )
    result["boundary_update"] = transition
    if not transition.accepted:
        result["status"] = "cycle_boundary_rejected"
        return result
    lam_after = lam_before + sum(
        observed["loss_increments_mol"][name]
        for name in ("negative_lam_lithium_loss_mol", "positive_lam_lithium_loss_mol")
    )
    residual = (
        _total_lithium(transition.solid_transfer.wetted, transition.state, lam_after)
        - _total_lithium(handoff.target_solid_lithium, boundary, lam_before)
    )
    result["whole_cell_lithium_balance_residual_mol"] = residual
    if not math.isfinite(residual) or abs(residual) > runner.amount_tolerance_mol:
        result["status"] = "whole_cell_lithium_balance_rejected"
        return result
    result.update({
        "status": "completed",
        "accepted_for_continuation": True,
        "mechanical_lam_increment_mol": lam_after,
        "forward": forward,
    })
    return result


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
        volume_tolerance_m3: float, max_step_duration, var_pts, progress_callback=None,
        capture_idaklu_failure_context=False, positive_current_candidate=False,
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
            progress_callback=progress_callback,
            capture_idaklu_failure_context=capture_idaklu_failure_context,
        )
        if positive_current_candidate:
            self.model = build_joule_mj1_wetted_domain_dfn(
                positive_current_candidate=True
            )
        else:
            self.model = build_joule_mj1_wetted_domain_dfn()
        self._wire_explicit_dead_lithium_state()
        self.handoff = handoff
        self.amount_tolerance_mol = float(amount_tolerance_mol)
        self.volume_tolerance_m3 = float(volume_tolerance_m3)
        self._wetting_inputs = {ACCESSIBLE_DOMAIN_INPUT: handoff.target_fraction}

    def run_coupled_m_cycle(
        self, *, cycle_number, starting_solution, starting_state_provenance,
        boundary: AccessibleDomainBoundary, mechanical_lam_increment_mol: float,
        ec_partial_molar_volume_m3_mol: float,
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
            ),
            boundary=boundary,
            mechanical_lam_increment_mol=mechanical_lam_increment_mol,
            ec_partial_molar_volume_m3_mol=ec_partial_molar_volume_m3_mol,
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
    ):
        """Accept one nominal RPT batch using exactly the M inventory gates."""
        result = _run_coupled_boundary_cycle(
            self, cycle_number=batch["rpt_cycle"], rpt_cycle=batch["rpt_cycle"],
            forward_call=lambda: self.run_rpt_batch(
                batch=batch, starting_solution=starting_solution,
                starting_state_provenance=starting_state_provenance,
            ),
            boundary=boundary, mechanical_lam_increment_mol=mechanical_lam_increment_mol,
            ec_partial_molar_volume_m3_mol=ec_partial_molar_volume_m3_mol,
        )
        result.update(batch=batch, scope="single_rpt_batch", full_rpt_protocol_complete=False)
        return result

    def run_coupled_rpt100_anchor(
        self, *, batch, starting_solution, starting_state_provenance,
        boundary, mechanical_lam_increment_mol, ec_partial_molar_volume_m3_mol,
    ):
        """Start RPT100 from its registered effective ParameterValues state.

        This special initial batch has no native source to remap. It is still
        subject to the same initial inventory and post-batch acceptance gates.
        It does not establish a prepared source full-charge history.
        """
        from degradation.joule_mj1_7d_forward import _rpt100_parameter_state_provenance

        provenance = _rpt100_parameter_state_provenance(starting_state_provenance)
        if (starting_solution is not None or batch["rpt_cycle"] != 100
                or batch["batch_index"] != 0 or batch["mode_c_rate"] != .1
                or batch["kind"] != "full_discharge" or len(batch["steps"]) != 2):
            raise ValueError("RPT100 parameter anchor must be the initial 0.1C discharge")
        if self.handoff.source_fraction != 1 or self.handoff.target_fraction != 1:
            raise ValueError("RPT100 parameter anchor requires its registered fraction-one origin")
        completion = {
            "cell_id": 1, "completed_cycle": 100, "rpt_cycle": 100,
            "completed_event": "rpt100_batch_complete", "state_kind": "pybamm_solution",
            "protocol_code": "DMMMM", "batch_index": 0, "mode_c_rate": .1,
            "kind": "full_discharge", "reference_id": batch["reference_id"],
            "source_matched": False,
            "next_m_cycle": None, "full_rpt_protocol_complete": False,
            "source": "joule_mj1_wetted_domain_forward.run_coupled_rpt100_anchor",
        }

        def call():
            self._parameter_anchor_active = True
            try:
                forward = self._run(
                    key="rpt100_parameter_anchor", phase="rpt_protocol_batch",
                    cycle_number=100, protocol_code="DMMMM", specs=batch["steps"],
                    starting_solution=None, starting_state_provenance=provenance,
                    completion_provenance=completion,
                )
                forward.update(batch=batch, scope="single_rpt_batch", full_rpt_protocol_complete=False)
                return forward
            finally:
                self._parameter_anchor_active = False

        result = _run_coupled_boundary_cycle(
            self, cycle_number=100, rpt_cycle=100, forward_call=call, boundary=boundary,
            mechanical_lam_increment_mol=mechanical_lam_increment_mol,
            ec_partial_molar_volume_m3_mol=ec_partial_molar_volume_m3_mol,
        )
        result.update(batch=batch, scope="single_rpt_batch", full_rpt_protocol_complete=False)
        return result

    def _run(self, **kwargs):
        source = kwargs["starting_solution"]
        if source is None:
            if not getattr(self, "_parameter_anchor_active", False):
                raise ValueError("accessible-domain execution requires an explicit source Solution")
            mapping = {"kind": "registered_rpt100_parameter_initial_conditions",
                       "native_state_remapped": False}
        h = self.handoff
        if source is not None:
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
            "source_model_time_s": float(source.t[-1]) if source is not None else None,
            "model_time_reset_at_batch_start": True,
            "starting_solution_history_concatenated": False,
            "domain_initialisation": mapping,
            "initial_state_audit": audit,
            "initial_solid_alignment_residual_mol": differences,
            "initial_liquid_alignment_residual_mol": liquid_error,
            "initial_pore_alignment_residual_m3": volume_error,
        })
        return result
