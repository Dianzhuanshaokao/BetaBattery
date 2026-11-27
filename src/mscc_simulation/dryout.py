"""Conservative per-batch reservoir bookkeeping for Joule MJ1 dry-out.

The function consumes explicitly staged model amounts and a candidate
post-reservoir state. It never creates an RPT100 state, solves a model, or
changes the physical electrode width or other MJ1 geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Any, Literal, Mapping


SOURCE_ARCHIVE_SHA256 = "b97ec00f7e063ecfa8eb3b3f727a764381fb89fc95415a586cf4a87b04db20cc"

DRYOUT_ACCOUNTING_METADATA: Mapping[str, Any] = {
    "source": {
        "record": "https://zenodo.org/records/14995785",
        "member": "Reproduce_Li2024/Fun_NC.py::Cal_new_con_Update",
        "archive_sha256": SOURCE_ARCHIVE_SHA256,
        "source_lines": "277-455",
        "equations": {
            "ec_volume_m3": "(LLI_SEI + LLI_SEIcr) * VmolEC",
            "pore_decrease_m3": "JR_liquid_volume_old - pore_volume_new",
            "test_v_m3": "0.5 * (LLI_SEI + LLI_SEIcr) * VmolSEI - pore_decrease",
            "test_v2_pct": "(pore_volume_old - JR_volume_old) / JR_volume_old * 100",
            "add_branch_ec_mol": "JR_volume_old * c_EC_old - LLI_SEI + added_EC_moles",
            "new_total_volume_m3": "old_total_volume - ec_volume",
        },
        "notes": (
            "The source updates Electrode width with branch-dependent Ratio_Dryout; "
            "it comments EC:Li:SEI as 1:1:1 and assumes dead-Li formation consumes "
            "no EC; the LiP solid-volume term in Test_V is commented out."
        ),
    },
    "conservation_variant": {
        "id": "joule_mj1_explicit_reservoir_conservation_v1",
        "source_equivalence_claimed": False,
        "ec_correction": (
            "Use explicit planar and crack-SEI EC mole consumption in both the "
            "volume and amount ledgers; the source add branch subtracts planar LLI only."
        ),
        "lithium_phase_rule": (
            "Check pre-reaction versus post-reaction-before-mixing JR Li amounts "
            "against SEI and other-pool changes; never subtract those changes again "
            "from the post-reaction amount during reservoir mixing."
        ),
        "reservoir_check": (
            "Compare the externally supplied post-reservoir volume and amounts "
            "with add/squeeze transfers calculated from donor amount/volume concentrations."
        ),
        "volume_transfer_assumption": (
            "EC volume consumption is removed from jelly-roll liquid before mixing; "
            "squeezed liquid uses post-reaction amount divided by the remaining "
            "jelly-roll liquid volume."
        ),
        "concentration_correction": (
            "The source add branch uses old bulk EC concentration and its squeeze "
            "branch uses source-average Li concentration; this version uses staged "
            "amount/volume concentrations for each donor."
        ),
        "geometry_rule": (
            "Return effective_wetted_fraction separately; physical width, height, "
            "area and pore capacity are not overwritten."
        ),
        "source_test_v_rule": (
            "Always report source Test_V; reject it only when the caller explicitly "
            "selects reject_outside_tolerance."
        ),
    },
}


@dataclass(frozen=True)
class DryoutConsumption:
    """Batch increments for one SEI pathway, using mol and cubic metres."""

    lithium_mol: float
    ec_mol: float
    solid_volume_change_m3: float


@dataclass(frozen=True)
class JouleMj1DryoutBatch:
    """Inputs for one batch; before/after reaction stages are explicit.

    ``jelly_roll_*_before_reaction_mol`` is the batch-start JR liquid amount.
    ``jelly_roll_*_after_reaction_before_mixing_mol`` is the PyBaMM batch-end
    amount before any external-reservoir mixing. It already reflects reactions.
    ``other_lithium_pool_change_mol`` is the net reaction-stage change in all
    lithium-bearing non-liquid pools other than planar/crack SEI, positive when
    those pools gain lithium; include host, plated and dead-Li changes.

    The ``reservoir_*_after_candidate`` values are independently computed by
    the calling forward layer and checked against this module's donor-volume
    mixing calculation. Candidate and input states are never defaulted from M50
    or inferred as an RPT100 initial state.
    """

    pore_volume_before_m3: float
    pore_volume_after_m3: float
    effective_wetted_fraction_before: float
    reservoir_volume_before_m3: float
    reservoir_lithium_before_mol: float
    reservoir_ec_before_mol: float
    jelly_roll_lithium_before_reaction_mol: float
    jelly_roll_lithium_after_reaction_before_mixing_mol: float
    jelly_roll_ec_before_reaction_mol: float
    jelly_roll_ec_after_reaction_before_mixing_mol: float
    planar_sei: DryoutConsumption
    crack_sei: DryoutConsumption
    other_lithium_pool_change_mol: float
    plated_lithium_solid_volume_change_m3: float
    other_solid_volume_change_m3: float
    sei_partial_molar_volume_m3_mol: float
    ec_partial_molar_volume_m3_mol: float
    reservoir_volume_after_candidate_m3: float
    reservoir_lithium_after_candidate_mol: float
    reservoir_ec_after_candidate_mol: float
    volume_tolerance_m3: float
    amount_tolerance_mol: float
    source_test_v_policy: Literal["record_only", "reject_outside_tolerance"]
    reaction_lithium_identity_policy: Literal["reject", "record"] = "reject"
    metal_porosity_lambda: float = 1.0
    full_metal_solid_volume_change_m3: float | None = None


@dataclass(frozen=True)
class JouleMj1DryoutState:
    """Accepted post-mixing jelly-roll and reservoir state."""

    pore_volume_m3: float
    jelly_roll_liquid_volume_m3: float
    reservoir_volume_m3: float
    total_electrolyte_volume_m3: float
    effective_wetted_fraction: float
    jelly_roll_lithium_mol: float
    jelly_roll_lithium_concentration_mol_m3: float
    reservoir_lithium_mol: float
    reservoir_lithium_concentration_mol_m3: float | None
    jelly_roll_ec_mol: float
    jelly_roll_ec_concentration_mol_m3: float
    reservoir_ec_mol: float
    reservoir_ec_concentration_mol_m3: float | None


@dataclass(frozen=True)
class JouleMj1DryoutUpdate:
    """Candidate state, independent residuals, and rejection reasons."""

    accepted: bool
    state: JouleMj1DryoutState | None
    diagnostics: Mapping[str, float | None]
    rejection_reasons: tuple[str, ...]
    metadata: Mapping[str, Any]

    def require_state(self) -> JouleMj1DryoutState:
        if not self.accepted or self.state is None:
            raise DryoutUpdateRejected(self)
        return self.state


class DryoutUpdateRejected(ValueError):
    """Raised when a rejected candidate is requested as a usable state."""

    def __init__(self, result: JouleMj1DryoutUpdate):
        self.result = result
        super().__init__(
            "Joule MJ1 dry-out update rejected: "
            + ", ".join(result.rejection_reasons)
        )


def _metadata(policy: str | None = None) -> dict[str, Any]:
    metadata = {
        "source": dict(DRYOUT_ACCOUNTING_METADATA["source"]),
        "conservation_variant": dict(
            DRYOUT_ACCOUNTING_METADATA["conservation_variant"]
        ),
    }
    if policy is not None:
        metadata["selected_source_test_v_policy"] = policy
    return metadata


def _finite_real(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and type(value).__name__ != "bool_"
        and isinstance(value, Real)
        and isfinite(float(value))
    )


def _input_errors(batch: JouleMj1DryoutBatch) -> list[str]:
    numeric = {
        name: getattr(batch, name)
        for name in (
            "pore_volume_before_m3",
            "pore_volume_after_m3",
            "effective_wetted_fraction_before",
            "reservoir_volume_before_m3",
            "reservoir_lithium_before_mol",
            "reservoir_ec_before_mol",
            "jelly_roll_lithium_before_reaction_mol",
            "jelly_roll_lithium_after_reaction_before_mixing_mol",
            "jelly_roll_ec_before_reaction_mol",
            "jelly_roll_ec_after_reaction_before_mixing_mol",
            "other_lithium_pool_change_mol",
            "plated_lithium_solid_volume_change_m3",
            "other_solid_volume_change_m3",
            "sei_partial_molar_volume_m3_mol",
            "ec_partial_molar_volume_m3_mol",
            "reservoir_volume_after_candidate_m3",
            "reservoir_lithium_after_candidate_mol",
            "reservoir_ec_after_candidate_mol",
            "volume_tolerance_m3",
            "amount_tolerance_mol",
            "metal_porosity_lambda",
        )
    }
    errors = [
        f"{name}_must_be_finite_real"
        for name, value in numeric.items()
        if not _finite_real(value)
    ]
    if (
        batch.full_metal_solid_volume_change_m3 is not None
        and not _finite_real(batch.full_metal_solid_volume_change_m3)
    ):
        errors.append("full_metal_solid_volume_change_m3_must_be_finite_real")
    for name in ("planar_sei", "crack_sei"):
        pathway = getattr(batch, name)
        if not isinstance(pathway, DryoutConsumption):
            errors.append(f"{name}_must_be_DryoutConsumption")
            continue
        for field in ("lithium_mol", "ec_mol", "solid_volume_change_m3"):
            if not _finite_real(getattr(pathway, field)):
                errors.append(f"{name}.{field}_must_be_finite_real")
    if errors:
        return errors

    if batch.source_test_v_policy not in (
        "record_only",
        "reject_outside_tolerance",
    ):
        errors.append("unsupported_source_test_v_policy")
    if batch.reaction_lithium_identity_policy not in ("reject", "record"):
        errors.append("unsupported_reaction_lithium_identity_policy")
    if not 0.0 <= float(batch.metal_porosity_lambda) <= 1.0:
        errors.append("metal_porosity_lambda_outside_[0,1]")
    for name in (
        "pore_volume_before_m3",
        "pore_volume_after_m3",
        "sei_partial_molar_volume_m3_mol",
        "ec_partial_molar_volume_m3_mol",
        "volume_tolerance_m3",
        "amount_tolerance_mol",
    ):
        if float(getattr(batch, name)) <= 0:
            errors.append(f"{name}_must_be_positive")
    if not 0 < float(batch.effective_wetted_fraction_before) <= 1:
        errors.append("effective_wetted_fraction_before_outside_(0,1]")

    lam = float(batch.metal_porosity_lambda)
    vol_tol = float(batch.volume_tolerance_m3)
    if vol_tol > 0:
        if batch.full_metal_solid_volume_change_m3 is not None:
            if (
                abs(
                    float(batch.plated_lithium_solid_volume_change_m3)
                    - lam * float(batch.full_metal_solid_volume_change_m3)
                )
                > vol_tol
            ):
                errors.append("inconsistent_metal_porosity_lambda_and_solid_volume")
        elif lam == 0.0 and abs(float(batch.plated_lithium_solid_volume_change_m3)) > vol_tol:
            errors.append("inconsistent_metal_porosity_lambda_and_solid_volume")

    for name in (
        "reservoir_volume_before_m3",
        "reservoir_lithium_before_mol",
        "reservoir_ec_before_mol",
        "jelly_roll_lithium_before_reaction_mol",
        "jelly_roll_lithium_after_reaction_before_mixing_mol",
        "jelly_roll_ec_before_reaction_mol",
        "jelly_roll_ec_after_reaction_before_mixing_mol",
        "reservoir_volume_after_candidate_m3",
        "reservoir_lithium_after_candidate_mol",
        "reservoir_ec_after_candidate_mol",
    ):
        if float(getattr(batch, name)) < 0:
            errors.append(f"{name}_must_be_nonnegative")
    for name in ("planar_sei", "crack_sei"):
        for field in ("lithium_mol", "ec_mol", "solid_volume_change_m3"):
            if float(getattr(getattr(batch, name), field)) < 0:
                errors.append(f"{name}.{field}_must_be_nonnegative")
    if float(batch.reservoir_volume_before_m3) == 0 and (
        float(batch.reservoir_lithium_before_mol) != 0
        or float(batch.reservoir_ec_before_mol) != 0
    ):
        errors.append("nonzero_initial_reservoir_amount_with_zero_volume")
    if float(batch.reservoir_volume_after_candidate_m3) == 0 and (
        float(batch.reservoir_lithium_after_candidate_mol) != 0
        or float(batch.reservoir_ec_after_candidate_mol) != 0
    ):
        errors.append("nonzero_candidate_reservoir_amount_with_zero_volume")
    return errors


def update_joule_mj1_dryout(
    batch: JouleMj1DryoutBatch,
) -> JouleMj1DryoutUpdate:
    """Update a single batch and fail closed on independent balance residuals.

    The reaction ledger compares pre-reaction and post-reaction/pre-mixing
    liquid amounts against pathway and other-pool changes. Mixing is a second
    stage: add/squeeze volumes determine donor flows, and the resulting
    post-reservoir candidate from the caller is checked independently.
    """
    if not isinstance(batch, JouleMj1DryoutBatch):
        raise TypeError("batch must be JouleMj1DryoutBatch")
    errors = _input_errors(batch)
    if errors:
        return JouleMj1DryoutUpdate(
            False, None, {}, tuple(errors), _metadata(batch.source_test_v_policy)
        )

    p_before = float(batch.pore_volume_before_m3)
    p_after = float(batch.pore_volume_after_m3)
    jr_v_before = p_before * float(batch.effective_wetted_fraction_before)
    res_v_before = float(batch.reservoir_volume_before_m3)
    planar, crack = batch.planar_sei, batch.crack_sei
    if not isfinite(jr_v_before) or jr_v_before <= 0:
        return JouleMj1DryoutUpdate(
            False,
            None,
            {},
            ("nonpositive_prebatch_jelly_roll_liquid_volume",),
            _metadata(batch.source_test_v_policy),
        )

    li_before = float(batch.jelly_roll_lithium_before_reaction_mol)
    li_postreaction = float(batch.jelly_roll_lithium_after_reaction_before_mixing_mol)
    ec_before = float(batch.jelly_roll_ec_before_reaction_mol)
    ec_postreaction = float(batch.jelly_roll_ec_after_reaction_before_mixing_mol)
    li_sei = float(planar.lithium_mol) + float(crack.lithium_mol)
    ec_sei = float(planar.ec_mol) + float(crack.ec_mol)
    ec_volume = ec_sei * float(batch.ec_partial_molar_volume_m3_mol)

    reaction_li_residual = (
        li_before - li_postreaction - li_sei
        - float(batch.other_lithium_pool_change_mol)
    )
    reaction_ec_residual = ec_before - ec_postreaction - ec_sei

    pore_decrease = p_before - p_after
    source_pore_decrease = jr_v_before - p_after
    source_ec_volume = li_sei * float(batch.ec_partial_molar_volume_m3_mol)
    source_test_v = (
        0.5 * li_sei * float(batch.sei_partial_molar_volume_m3_mol)
        - source_pore_decrease
    )
    source_test_v2_pct = (p_before - jr_v_before) / jr_v_before * 100.0

    # The corrected EC volume uses the explicit EC amounts for both SEI paths.
    need = ec_volume - source_pore_decrease
    unmixed_jr_volume = jr_v_before - ec_volume
    volume_add = min(max(need, 0.0), res_v_before)
    volume_squeeze = max(-need, 0.0)
    jr_v_after = (
        p_after if need <= 0 else unmixed_jr_volume + volume_add
    )
    res_v_after = res_v_before - volume_add + volume_squeeze
    expected_total_after = jr_v_before + res_v_before - ec_volume
    actual_total_after = jr_v_after + res_v_after

    res_li_before = float(batch.reservoir_lithium_before_mol)
    res_ec_before = float(batch.reservoir_ec_before_mol)
    c_res_li = res_li_before / res_v_before if res_v_before > 0 else None
    c_res_ec = res_ec_before / res_v_before if res_v_before > 0 else None
    c_jr_li = li_postreaction / unmixed_jr_volume if unmixed_jr_volume > 0 else None
    c_jr_ec = ec_postreaction / unmixed_jr_volume if unmixed_jr_volume > 0 else None

    reservoir_draw_fraction = (
        volume_add / res_v_before if res_v_before > 0 else 0.0
    )
    # Keep the amount transfer order aligned with the independent bridge:
    # a full-volume draw must transfer the original donor amount exactly.
    li_added = res_li_before * reservoir_draw_fraction
    ec_added = res_ec_before * reservoir_draw_fraction
    li_squeezed = volume_squeeze * c_jr_li if c_jr_li is not None else 0.0
    ec_squeezed = volume_squeeze * c_jr_ec if c_jr_ec is not None else 0.0
    li_res_expected = res_li_before - li_added + li_squeezed
    ec_res_expected = res_ec_before - ec_added + ec_squeezed
    li_jr_after = li_postreaction + li_added - li_squeezed
    ec_jr_after = ec_postreaction + ec_added - ec_squeezed

    # Independent candidate-reservoir checks prevent a conserved-by-construction
    # amount residual from masking a missing or inconsistent mixing update.
    volume_candidate_residual = (
        float(batch.reservoir_volume_after_candidate_m3) - res_v_after
    )
    li_candidate_residual = (
        float(batch.reservoir_lithium_after_candidate_mol) - li_res_expected
    )
    ec_candidate_residual = (
        float(batch.reservoir_ec_after_candidate_mol) - ec_res_expected
    )
    solid_volume_change = (
        float(planar.solid_volume_change_m3)
        + float(crack.solid_volume_change_m3)
        + float(batch.plated_lithium_solid_volume_change_m3)
        + float(batch.other_solid_volume_change_m3)
    )
    pore_solid_residual = solid_volume_change - pore_decrease
    lam = float(batch.metal_porosity_lambda)
    pore_occupying_metal_solid = float(batch.plated_lithium_solid_volume_change_m3)
    if batch.full_metal_solid_volume_change_m3 is not None:
        full_metal_solid: float | None = float(batch.full_metal_solid_volume_change_m3)
        non_transport_metal_solid: float | None = (1.0 - lam) * full_metal_solid
    elif lam == 1.0:
        full_metal_solid = pore_occupying_metal_solid
        non_transport_metal_solid = 0.0
    elif lam > 0.0:
        full_metal_solid = pore_occupying_metal_solid / lam
        non_transport_metal_solid = (1.0 - lam) * full_metal_solid
    else:
        full_metal_solid = None
        non_transport_metal_solid = None

    diagnostics: dict[str, float | None] = {
        "reaction_lithium_balance_residual_mol": reaction_li_residual,
        "reaction_ec_balance_residual_mol": reaction_ec_residual,
        "post_reservoir_volume_candidate_residual_m3": volume_candidate_residual,
        "post_reservoir_lithium_candidate_residual_mol": li_candidate_residual,
        "post_reservoir_ec_candidate_residual_mol": ec_candidate_residual,
        "solid_displacement_pore_residual_m3": pore_solid_residual,
        "metal_porosity_lambda": lam,
        "full_metal_solid_volume_change_m3": full_metal_solid,
        "pore_occupying_metal_solid_volume_change_m3": pore_occupying_metal_solid,
        "non_transport_accommodated_metal_volume_change_m3": non_transport_metal_solid,
        "source_test_v_m3": source_test_v,
        "source_test_v2_pct": source_test_v2_pct,
        "source_ec_volume_consumed_m3": source_ec_volume,
        "conserved_ec_volume_consumed_m3": ec_volume,
        "source_ec_add_branch_mole_subtraction_mol": float(planar.lithium_mol),
        "conserved_ec_moles_consumed_mol": ec_sei,
        "ec_mole_correction_vs_source_mol": ec_sei - float(planar.lithium_mol),
        "ec_volume_correction_vs_source_m3": ec_volume - source_ec_volume,
        "volume_needed_for_full_pore_m3": need,
        "volume_added_from_reservoir_m3": volume_add,
        "volume_squeezed_to_reservoir_m3": volume_squeeze,
        "jelly_roll_liquid_volume_after_mixing_m3": jr_v_after,
        "reservoir_volume_after_m3": res_v_after,
        "effective_wetted_fraction_after": jr_v_after / p_after,
        "lithium_added_from_reservoir_mol": li_added,
        "ec_added_from_reservoir_mol": ec_added,
        "lithium_squeezed_to_reservoir_mol": li_squeezed,
        "ec_squeezed_to_reservoir_mol": ec_squeezed,
        "reservoir_lithium_after_mol": li_res_expected,
        "reservoir_ec_after_mol": ec_res_expected,
        "jelly_roll_lithium_after_mixing_mol": li_jr_after,
        "jelly_roll_ec_after_mixing_mol": ec_jr_after,
        "expected_total_electrolyte_volume_after_m3": expected_total_after,
        "actual_total_electrolyte_volume_after_m3": actual_total_after,
        "reservoir_lithium_concentration_before_mol_m3": c_res_li,
        "reservoir_ec_concentration_before_mol_m3": c_res_ec,
        "jelly_roll_lithium_concentration_after_reaction_mol_m3": c_jr_li,
        "jelly_roll_ec_concentration_after_reaction_mol_m3": c_jr_ec,
    }
    if any(value is not None and not isfinite(value) for value in diagnostics.values()):
        return JouleMj1DryoutUpdate(
            False,
            None,
            diagnostics,
            ("nonfinite_derived_diagnostic",),
            _metadata(batch.source_test_v_policy),
        )

    reasons: list[str] = []
    amount_tol = float(batch.amount_tolerance_mol)
    volume_tol = float(batch.volume_tolerance_m3)
    if (
        batch.reaction_lithium_identity_policy == "reject"
        and abs(reaction_li_residual) > amount_tol
    ):
        reasons.append("reaction_lithium_amount_balance_failed")
    if abs(reaction_ec_residual) > amount_tol:
        reasons.append("reaction_ec_amount_balance_failed")
    if abs(li_candidate_residual) > amount_tol:
        reasons.append("reservoir_lithium_mixing_check_failed")
    if abs(ec_candidate_residual) > amount_tol:
        reasons.append("reservoir_ec_mixing_check_failed")
    if abs(volume_candidate_residual) > volume_tol:
        reasons.append("reservoir_volume_mixing_check_failed")
    if abs(pore_solid_residual) > volume_tol:
        reasons.append("solid_displacement_does_not_match_pore_volume_change")
    if batch.source_test_v_policy == "reject_outside_tolerance" and abs(source_test_v) > volume_tol:
        reasons.append("source_test_v_exceeds_volume_tolerance")
    if jr_v_after <= 0 or expected_total_after <= 0:
        reasons.append("nonpositive_post_mixing_electrolyte_volume")
    if ec_volume > jr_v_before:
        reasons.append("ec_volume_consumption_exceeds_prebatch_jelly_roll_liquid")
    if volume_squeeze > 0 and unmixed_jr_volume <= 0:
        reasons.append("cannot_compute_jelly_roll_donor_concentration")
    if res_v_after < 0 or li_res_expected < 0 or ec_res_expected < 0:
        reasons.append("negative_reservoir_state")
    if li_jr_after < 0 or ec_jr_after < 0:
        reasons.append("negative_jelly_roll_liquid_amount")
    if not 0 < jr_v_after / p_after <= 1:
        reasons.append("effective_wetted_fraction_after_outside_(0,1]")
    if res_v_after == 0 and (li_res_expected != 0 or ec_res_expected != 0):
        reasons.append("nonzero_reservoir_amount_with_zero_volume")

    reasons = list(dict.fromkeys(reasons))
    if reasons:
        return JouleMj1DryoutUpdate(
            False,
            None,
            diagnostics,
            tuple(reasons),
            _metadata(batch.source_test_v_policy),
        )

    li_jr_concentration = li_jr_after / jr_v_after
    ec_jr_concentration = ec_jr_after / jr_v_after
    li_res_concentration = li_res_expected / res_v_after if res_v_after > 0 else None
    ec_res_concentration = ec_res_expected / res_v_after if res_v_after > 0 else None
    state = JouleMj1DryoutState(
        pore_volume_m3=p_after,
        jelly_roll_liquid_volume_m3=jr_v_after,
        reservoir_volume_m3=res_v_after,
        total_electrolyte_volume_m3=actual_total_after,
        effective_wetted_fraction=jr_v_after / p_after,
        jelly_roll_lithium_mol=li_jr_after,
        jelly_roll_lithium_concentration_mol_m3=li_jr_concentration,
        reservoir_lithium_mol=li_res_expected,
        reservoir_lithium_concentration_mol_m3=li_res_concentration,
        jelly_roll_ec_mol=ec_jr_after,
        jelly_roll_ec_concentration_mol_m3=ec_jr_concentration,
        reservoir_ec_mol=ec_res_expected,
        reservoir_ec_concentration_mol_m3=ec_res_concentration,
    )
    return JouleMj1DryoutUpdate(
        True, state, diagnostics, (), _metadata(batch.source_test_v_policy)
    )
