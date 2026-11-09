from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from calibration import joule_mj1_7d_simulator as module
from degradation.joule_mj1_dryout_bridge import DryoutBoundary
from degradation.joule_mj1_7d_fixed_parameters import (
    Cell1RPT10011DDraw,
    PyBaMMFunctionHypothesis,
    RPT100MechanisticInitialState,
    RPT100ReservoirState,
)
from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary


def _fixed_conditions():
    draw = Cell1RPT10011DDraw(
        draw_index=942,
        draw_count=1000,
        parameter_names=(
            "D_s_n", "D_s_p", "k_n", "k_p", "D_e", "sigma_e", "R_f",
            "eps_s_n", "eps_s_p", "theta_n_init", "theta_p_init",
        ),
        physical_values=(1e-13, 1e-13, 1e-5, 1e-5, 1.0, 1.0, 1e-3, .6, .55, .6, .2),
        cell_id=1,
        rpt_cycle=100,
        parameter_semantics="current_RPT_effective_parameters_not_BOL",
        source_member="D/D_1.csv",
        posterior_sha256="a" * 64,
        observation_sha256="b" * 64,
        training_manifest_sha256="c" * 64,
    )
    state_values = {
        "initial_inner_sei_thickness_m": 2.4335302879275017e-9,
        "initial_outer_sei_thickness_m": 2.4335302879275017e-9,
        "initial_sei_on_cracks_thickness_m": 5e-13,
        "initial_plated_lithium_concentration_mol_m3": .1,
        "initial_dead_lithium_concentration_mol_m3": 1e-6,
        "initial_electrolyte_concentration_mol_m3": 1200.0,
        "negative_crack_length_m": 2e-8,
        "negative_crack_width_m": 1.5e-8,
        "negative_crack_density_per_m2": 3.18e15,
    }
    state = RPT100MechanisticInitialState(
        **state_values,
        source_status="transfer_hypothesis",
        field_provenance={key: "fixed test anchor" for key in state_values},
    )
    reservoir_values = {
        "jelly_roll_electrolyte_volume_m3": 4.16214e-6,
        "jelly_roll_lithium_mol": .004994568,
        "jelly_roll_ec_mol": .01890027774,
        "external_reservoir_volume_m3": 0.0,
        "external_reservoir_lithium_mol": 0.0,
        "external_reservoir_ec_mol": 0.0,
        "effective_wetted_fraction": 1.0,
    }
    reservoir = RPT100ReservoirState(
        **reservoir_values,
        source_status="transfer_hypothesis",
        field_provenance={key: "fixed test anchor" for key in reservoir_values},
    )
    boundary = AccessibleDomainBoundary(
        accessible_fraction=1.0,
        dry_pore_volume_m3=0.0,
        local=DryoutBoundary(
            pore_volume_m3=reservoir.jelly_roll_electrolyte_volume_m3,
            jelly_roll_liquid_volume_m3=reservoir.jelly_roll_electrolyte_volume_m3,
            reservoir_volume_m3=reservoir.external_reservoir_volume_m3,
            jelly_roll_lithium_mol=reservoir.jelly_roll_lithium_mol,
            jelly_roll_ec_mol=reservoir.jelly_roll_ec_mol,
            reservoir_lithium_mol=reservoir.external_reservoir_lithium_mol,
            reservoir_ec_mol=reservoir.external_reservoir_ec_mol,
            effective_wetted_fraction=reservoir.effective_wetted_fraction,
        ),
        dry_solid_increment=SolidLithiumInventory(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    )
    volume_function = PyBaMMFunctionHypothesis(
        function=lambda _sto: 0.0,
        source_reference="fixed test source",
        status="source_transfer_hypothesis",
        rationale="test fixture",
    )
    return draw, state, reservoir, boundary, {
        "Negative electrode volume change": volume_function,
    }


def _kwargs(phi, *, fixed=None):
    draw, state, reservoir, boundary, function_overrides = fixed or _fixed_conditions()
    return {
        "log10_7d_values": phi,
        "eleven_d_draw": draw,
        "mechanistic_state": state,
        "reservoir_state": reservoir,
        "seven_d_role": "feasibility_seed",
        "plating_state_scale_mol_m3": 1e-5,
        "function_overrides": function_overrides,
        "initial_boundary": boundary,
        "reference": {"reference_id": "cell_1_fresh_first_logged_voltage"},
        "method_contract": {"purpose": "registered_test_method"},
        "observed": {"cell_id": 1, "protocol_code": "DMMMM"},
        "solver_factory": lambda: pytest.fail("adapter must not call a solver factory itself"),
        "max_step_duration": "48 hours",
        "var_pts": {"x_n": 5, "x_s": 3, "x_p": 5, "r_n": 10, "r_p": 10},
        "amount_tolerance_mol": 2e-9,
        "volume_tolerance_m3": 1e-11,
        "ec_partial_molar_volume_m3_mol": 6.667e-5,
        "positive_current_candidate": True,
        "material_volume_porosity_candidate": True,
        "negative_jtot_atol_a_m2": 1e-10,
    }


def test_each_phi_reassembles_candidate_and_runs_from_the_fresh_rpt100_anchor(monkeypatch):
    candidates = []
    trajectory_calls = []
    prediction = {"cell_id": 1, "parameter_truth_available": False, "verdict_emitted": False}
    comparison = {"parameter_truth_available": False, "verdict_emitted": False}

    def fake_builder(**kwargs):
        parameters = object()
        candidate = SimpleNamespace(
            draw_index=kwargs["eleven_d_draw"].draw_index,
            parameter_values=parameters,
            parameter_keys_complete_for_audited_dfn=True,
            seven_d_log10_values=tuple(float(value) for value in kwargs["seven_d_log10_values"]),
            seven_d_role=kwargs["seven_d_role"],
        )
        candidates.append((kwargs.copy(), candidate))
        return candidate

    def fake_trajectory(**kwargs):
        trajectory_calls.append(kwargs.copy())
        return {
            "status": "completed",
            "cell_id": 1,
            "start_event": "rpt100_effective_full_charge_state",
            "source_matched": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "steps": [],
        }

    prediction_calls = []
    comparison_calls = []
    monkeypatch.setattr(module, "build_joule_mj1_7d_fixed_parameter_candidate", fake_builder)
    monkeypatch.setattr(module, "run_cell_1_nominal_trajectory", fake_trajectory)
    monkeypatch.setattr(
        module,
        "build_cell_1_7d_candidate_prediction_from_trajectory",
        lambda observed, trajectory, *, reference_voltages: prediction_calls.append(
            (observed, trajectory, reference_voltages)
        ) or prediction,
    )
    monkeypatch.setattr(
        module,
        "compare_cell_1_7d_candidate_prediction",
        lambda observed, predicted, **kwargs: comparison_calls.append(
            (observed, predicted, kwargs)
        ) or comparison,
    )

    phi_a = [-18.008423, -4.282255, -7.0, -10.0, -17.525828, -8.546775, -24.276558]
    phi_b = [*phi_a]
    phi_b[1] = -4.0
    fixed = _fixed_conditions()
    result_a = module.simulate_cell_1_7d_candidate(**_kwargs(phi_a, fixed=fixed))
    result_b = module.simulate_cell_1_7d_candidate(**_kwargs(phi_b, fixed=fixed))

    assert len(candidates) == len(trajectory_calls) == 2
    assert candidates[0][1].parameter_values is not candidates[1][1].parameter_values
    assert candidates[0][0]["eleven_d_draw"] is candidates[1][0]["eleven_d_draw"]
    assert candidates[0][0]["mechanistic_state"] is candidates[1][0]["mechanistic_state"]
    assert candidates[0][0]["reservoir_state"] is candidates[1][0]["reservoir_state"]
    for call, (_, candidate), phi in zip(trajectory_calls, candidates, (phi_a, phi_b), strict=True):
        assert call["full_parameter_values"] is candidate.parameter_values
        assert call["log10_7d_parameters"] == tuple(phi)
        assert call["end_cycle"] == 500
        assert call["completed_rpt200_checkpoint"] is None
        assert call["starting_state_provenance"]["rpt_cycle"] == 100
        assert call["starting_state_provenance"]["complete_7d_initial_conditions"] is True
        assert call["starting_state_provenance"]["material_volume_porosity_candidate"] is True
        assert call["boundary"].accessible_fraction == 1.0
        assert call["mechanical_lam_increment_mol"] == 0.0
        assert "starting_solution" not in call
    assert len(prediction_calls) == len(comparison_calls) == 2
    assert comparison_calls[0][2]["require_complete"] is False
    assert result_a["candidate_identity"]["draw_index"] == 942
    assert result_b["candidate_identity"]["seven_d_log10_values"] == phi_b
    for result in (result_a, result_b):
        assert result["conditioned_prefix_not_simulated"] is True
        assert result["eleven_d_uncertainty_propagated"] is False
        assert result["hidden_state_uncertainty_propagated"] is False
        assert result["likelihood_defined"] is False
        assert result["source_matched"] is False
        assert result["parameter_truth_available"] is False
        assert result["verdict_emitted"] is False
        assert result["prediction"] is prediction
        assert result["comparison"] is comparison
        assert result["candidate_identity"]["mechanistic_state"]["initial_electrolyte_concentration_mol_m3"] == 1200.0
        assert result["candidate_identity"]["reservoir_state"]["jelly_roll_lithium_mol"] == .004994568
        assert result["candidate_identity"]["plating_state_scale_mol_m3"] == 1e-5
        assert result["candidate_identity"]["function_hypotheses"][
            "Negative electrode volume change"]["source_reference"] == "fixed test source"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("positive_current_candidate", False),
        ("material_volume_porosity_candidate", False),
        ("negative_jtot_atol_a_m2", 1e-12),
    ],
)
def test_rejects_model_candidate_drift_before_parameter_assembly(monkeypatch, field, value):
    monkeypatch.setattr(
        module,
        "build_joule_mj1_7d_fixed_parameter_candidate",
        lambda **_: pytest.fail("invalid model candidate reached parameter assembly"),
    )
    kwargs = _kwargs([-18.008423, -4.282255, -7.0, -10.0, -17.525828, -8.546775, -24.276558])
    kwargs[field] = value
    with pytest.raises(ValueError):
        module.simulate_cell_1_7d_candidate(**kwargs)


def test_failed_trajectory_is_preserved_and_delegated_to_prefix_prediction_builder(monkeypatch):
    phi = [-18.008423, -4.282255, -7.0, -10.0, -17.525828, -8.546775, -24.276558]
    failure = {
        "status": "stopped_at_m_cycle_failure",
        "cell_id": 1,
        "start_event": "rpt100_effective_full_charge_state",
        "source_matched": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "steps": [
            {"kind": "m_cycle", "cycle_number": 101, "accepted_for_continuation": True,
             "record": {"cycle_number": 101}},
            {"kind": "m_cycle", "cycle_number": 102, "accepted_for_continuation": False,
             "record": {"cycle_number": 102, "status": "cycle_physical_state_rejected"}},
        ],
    }
    candidate = SimpleNamespace(
        draw_index=942,
        parameter_values=object(),
        parameter_keys_complete_for_audited_dfn=True,
        seven_d_log10_values=tuple(phi),
        seven_d_role="feasibility_seed",
    )
    prediction = {"prediction_available": {"cycling_discharge_capacity_ah": [True]}}
    comparison = {"status": "descriptive_partial"}
    seen_trajectory = []
    monkeypatch.setattr(module, "build_joule_mj1_7d_fixed_parameter_candidate", lambda **_: candidate)
    monkeypatch.setattr(module, "run_cell_1_nominal_trajectory", lambda **_: failure)

    def predict(observed, trajectory, *, reference_voltages):
        seen_trajectory.append(trajectory)
        return prediction

    monkeypatch.setattr(module, "build_cell_1_7d_candidate_prediction_from_trajectory", predict)
    monkeypatch.setattr(module, "compare_cell_1_7d_candidate_prediction", lambda *_, **__: comparison)

    result = module.simulate_cell_1_7d_candidate(**_kwargs(phi, fixed=_fixed_conditions()))

    assert result["status"] == "stopped_at_m_cycle_failure"
    assert result["trajectory"] is failure
    assert result["prediction"] is prediction
    assert result["comparison"] is comparison
    assert seen_trajectory == [failure]
    assert result["source_matched"] is False
    assert result["parameter_truth_available"] is False
    assert result["verdict_emitted"] is False


def test_generic_11d_draw_accepts_non_cell_one_checkpoint():
    from degradation.joule_mj1_7d_fixed_parameters import CellRPT11DDraw

    draw = CellRPT11DDraw(
        draw_index=0,
        draw_count=1,
        parameter_names=(
            "D_s_n", "D_s_p", "k_n", "k_p", "D_e", "sigma_e", "R_f",
            "eps_s_n", "eps_s_p", "theta_n_init", "theta_p_init",
        ),
        physical_values=(1e-13, 1e-13, 1e-5, 1e-5, 1.0, 1.0, 1e-3, .6, .55, .6, .2),
        cell_id=7,
        rpt_cycle=200,
        parameter_semantics="current_RPT_effective_parameters_not_BOL",
        source_member="DM/DM_7.csv",
        posterior_sha256=None,
        observation_sha256=None,
        training_manifest_sha256=None,
    )
    assert draw.cell_id == 7 and draw.rpt_cycle == 200


def test_interval_adapter_assembles_each_cell_rpt_state(monkeypatch):
    from types import SimpleNamespace
    from degradation import joule_mj1_trajectory
    from calibration import joule_mj1_7d_simulator as module

    calls = []
    builds = []
    def build(**kwargs):
        builds.append(kwargs)
        return SimpleNamespace(parameter_values=object())
    monkeypatch.setattr(module, "build_joule_mj1_7d_fixed_parameter_candidate", build)
    monkeypatch.setattr(joule_mj1_trajectory, "run_nominal_trajectory",
                        lambda **kwargs: calls.append(kwargs) or {"status": "completed"})
    for cell, code in ((2, "DMMMD"), (3, "DMMMH")):
        draw = SimpleNamespace(cell_id=cell, rpt_cycle=400, source_member=f"{code[:4]}/curve.csv")
        result = module.simulate_interval_candidate(
            eleven_d_draw=draw, end_rpt_cycle=500, log10_7d_values=[-1]*7,
            mechanistic_state=object(), reservoir_state=object(), function_overrides={},
            plating_state_scale_mol_m3=1e-5,
            reference={"cell_id": cell, "protocol_code": code})
        assert result["status"] == "completed"
        assert calls[-1]["start_rpt_cycle"] == 400
        assert calls[-1]["starting_state_provenance"]["cell_id"] == cell
        assert calls[-1]["starting_state_provenance"]["completed_event"] == "rpt400_effective_full_charge_state"
        assert builds[-1]["eleven_d_draw"] is draw
    assert calls[0]["full_parameter_values"] is not calls[1]["full_parameter_values"]
