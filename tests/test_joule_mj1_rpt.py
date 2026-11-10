"""Nominal RPT orchestration contracts, with no DFN integration."""

from dataclasses import asdict
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from degradation import joule_mj1_rpt as module
from degradation.joule_mj1_dryout_bridge import DryoutBoundary
from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary
from degradation.joule_mj1_wetted_domain_forward import WettedDomainHandoff


def reference():
    return {
        "cell_id": 1, "protocol_code": "DMMMM",
        "nominal_soc_targets_pct": np.arange(40, 80.1, 2.5),
        "charge_c_rates": np.array([.1, .5]),
        "reference_voltage_v": np.array([np.linspace(3.6, 4, 17), np.linspace(3.7, 4.1, 17)]),
        "reference_id": "cell_1_fresh_first_logged_voltage",
        "source": {"relative_path": "raw/relaxation data/F/RAW CSV/F_1.csv", "sha256": "1" * 64,
                   "row_zero_based": 0,
                   "columns_zero_based_by_mode": {"0.1C": list(range(1, 18)), "0.5C": list(range(18, 35))}},
        "source_matched": False, "controller_stop_event_verified": False,
    }


@pytest.fixture
def case(monkeypatch):
    # Fake orchestration does not construct a graph or depend on its installed version.
    monkeypatch.setattr(module, "corrected_spatial_averages", nullcontext)
    local = DryoutBoundary(4e-6, 4e-6, 0, .005, .02, 0, 0, 1)
    zero = SolidLithiumInventory(0, 0, 0, 0, 0, 0)
    solid = SolidLithiumInventory(.02, .03, .001, .001, .0001, .0001)
    boundary = AccessibleDomainBoundary(1, 0, local, zero)
    handoff = WettedDomainHandoff(1, 1, .005, .005, 4e-6, solid)
    calls = []
    opts = {"fail_at": None, "initial": False, "inconsistent_at": None,
            "bad_atol_audit_at": None,
            "emit_progress": False, "runner_constructor_kwargs": []}

    class Runner:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            opts["runner_constructor_kwargs"].append(kwargs)
            if "negative_jtot_atol_a_m2" in kwargs:
                self.negative_jtot_atol_audit = []

        def run_coupled_rpt_batch(self, **kwargs):
            batch = kwargs["batch"]
            calls.append(kwargs)
            accepted = batch["batch_index"] != opts["fail_at"]
            audited_steps = batch["steps"] if accepted else batch["steps"][:1]
            callback = self.kwargs.get("progress_callback")
            for number, spec in enumerate(audited_steps, 1):
                if "negative_jtot_atol_a_m2" in self.kwargs:
                    phase = spec["phase"]
                    has_cv_current = "cv" in phase.lower()
                    state_count = 181 if has_cv_current else 180
                    jtot_indices = [153, 154, 155, 156, 157] if has_cv_current else [152, 153, 154, 155, 156]
                    self.negative_jtot_atol_audit.append({
                        "run_key": f"rpt{batch['rpt_cycle']}_batch_{batch['batch_index']}",
                        "step_index": number - 1,
                        "phase": phase,
                        "model_name": f"fake_model_{batch['batch_index']}_{number}",
                        "model_identity": 1000 + number,
                        "state_count": state_count, "rhs_count": 152,
                        "alg_count": state_count - 152,
                        "state_indices": jtot_indices,
                        "variable_name": "Negative electrode interfacial current density",
                        "variable_aliases": [{"class": "Variable", "ranges": [jtot_indices]}],
                        "scale": 1.0, "reference": 0.0,
                        "cv_current_variable_name": "Current variable [A]",
                        "cv_current_state_indices": [152] if has_cv_current else [],
                        "cv_current_variable_aliases": ([{"class": "Variable", "ranges": [[152, 153]]}]
                            if has_cv_current else []),
                        "cv_current_atol_values": [1e-12] if has_cv_current else [],
                        "initial_source": "model.atol", "base_atol": 1e-12,
                        "negative_jtot_atol_a_m2": self.kwargs["negative_jtot_atol_a_m2"],
                        "negative_jtot_atol_allow_cv": self.kwargs.get(
                            "negative_jtot_atol_allow_cv", False),
                        "unchanged_count": state_count - 5,
                        "applied_before_solver_setup": True,
                        "model_atol_values_at_state_indices": [
                            self.kwargs["negative_jtot_atol_a_m2"]
                        ] * 5,
                    })
                    if opts["bad_atol_audit_at"] == batch["batch_index"]:
                        self.negative_jtot_atol_audit[-1][
                            "model_atol_values_at_state_indices"][0] = 1e-12
                if opts["emit_progress"] and callback is not None:
                    for event in ("solver_step_started", "solver_step_ended"):
                        callback({"event": event, "phase": spec["phase"],
                            "forward_cycle_number": batch["rpt_cycle"],
                            "experiment_cycle_number": [1, 1],
                            "step_index": number - 1,
                            "step_number": [number, len(batch["steps"])]})
            steps = []
            for spec in batch["steps"]:
                phase = spec["phase"]
                q = -.1 if spec["direction"] == "charge" else .02 if spec["direction"] == "discharge" else 0
                if batch["kind"] == "full_charge":
                    q = -.4
                if batch["kind"] == "full_discharge":
                    q = 1.6
                pulse = spec.get("duration_s") == 10
                steps.append({"phase": phase, "event_completed": accepted,
                              "discharge_capacity_change_ah": q,
                              "end_voltage_v": 3.5 if pulse else 3.7,
                              "start_time_s": 0, "end_time_s": spec.get("duration_s", 100)})
            provenance = {"cell_id": batch.get("cell_id", 1), "completed_cycle": batch["rpt_cycle"],
                          "rpt_cycle": batch["rpt_cycle"], "batch_index": batch["batch_index"],
                          "mode_c_rate": batch["mode_c_rate"], "kind": batch["kind"],
                          "reference_id": batch["reference_id"], "protocol_code": batch.get("history_code", "DMMMM"),
                          "completed_event": f"rpt{batch['rpt_cycle']}_batch_complete",
                          "state_kind": "pybamm_solution", "source": "fake runner",
                          "source_matched": False, "full_rpt_protocol_complete": False,
                          "next_m_cycle": None}
            state = SimpleNamespace(batch_index=batch["batch_index"])
            state.last_state = state
            f = {"status": "completed" if accepted else "failed", "cell_id": batch.get("cell_id", 1),
                 "cycle_number": batch["rpt_cycle"], "protocol_code": batch.get("history_code", "DMMMM"),
                 "batch": batch, "phase": "rpt_protocol_batch", "step_results": steps,
                 "scope": "single_rpt_batch", "full_rpt_protocol_complete": False,
                 "completed_event_count": len(steps) if accepted else 0,
                 "all_named_events_completed": accepted,
                 "continuation_solution": state, "final_state": state,
                 "continuation_state_provenance": provenance if accepted else None,
                 "solver_error_event": None if accepted else {"message": "raw solver error"}}
            if batch["batch_index"] == opts["inconsistent_at"]:
                f["step_results"][0]["event_completed"] = False
            return {"cycle_number": batch["rpt_cycle"], "batch": batch,
                    "status": "completed" if accepted else "cycle_solver_failed",
                    "accepted_for_continuation": accepted, "forward": f,
                    "dryout_observables": {"physical_state_valid": True},
                    "whole_cell_lithium_balance_residual_mol": 0.,
                    "mechanical_lam_increment_mol": .0002,
                    "boundary_update": {"accepted": True, "state": asdict(boundary),
                        "diagnostics": {"old_accessible_fraction": 1},
                        "source_dfn_end_liquid_lithium_mol": .005,
                        "target_mixed_liquid_lithium_mol": .005,
                        "solid_transfer": {"wetted": asdict(solid)}}}

        def run_coupled_rpt100_anchor(self, *, batch, **kwargs):
            opts["initial"] = True
            return self.run_coupled_rpt_batch(batch=batch, **kwargs)

    monkeypatch.setattr(module, "JouleMj1WettedDomainForward", Runner)
    monkeypatch.setattr(module, "cache_physical_state", lambda state: {"scientific_state_modified": False})
    monkeypatch.setattr(module, "_initial_handoff",
                        lambda **kwargs: opts.update(initial_handoff_kwargs=kwargs) or handoff)
    return boundary, handoff, calls, opts


def run(case, *, cycle=200, anchor=False, **kwargs):
    boundary, handoff, _, _ = case
    provenance = {"cell_id": 1, "completed_cycle": cycle, "completed_event": "m_cycle_complete",
                  "state_kind": "pybamm_solution", "protocol_code": "M", "source": "test source"}
    if anchor:
        from degradation.joule_mj1_7d_forward import (
            RPT100_EFFECTIVE_FULL_CHARGE_EVENT, RPT100_EFFECTIVE_STATE_SEMANTICS,
        )
        provenance = {"cell_id": 1, "rpt_cycle": 100,
            "completed_event": RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
            "state_kind": "parameter_values_initial_conditions",
            "state_semantics": RPT100_EFFECTIVE_STATE_SEMANTICS,
            "complete_7d_initial_conditions": True, "source": "test effective11D state"}
    options = dict(rpt_cycle=cycle, reference=reference(),
        starting_solution=None if anchor else object(), starting_state_provenance=provenance,
        boundary=boundary, handoff=handoff, mechanical_lam_increment_mol=0,
        full_parameter_values={}, log10_7d_parameters=[0]*7,
        solver_factory=lambda: object(), max_step_duration="48 hours", var_pts={"x_n": 5},
        amount_tolerance_mol=2e-9, volume_tolerance_m3=1e-11,
        ec_partial_molar_volume_m3_mol=6e-5, anchor_at_0p1c_discharge=anchor)
    options.update(kwargs)
    return module.run_cell_1_nominal_rpt(**options)


def test_full_rpt_releases_m_only_after_both_modes_and_retains_response_soc(case):
    result = run(case)
    assert result["status"] == "completed"
    assert len(case[2]) == result["accepted_batch_count"] == 38
    assert result["completed_step_count"] == 144
    p = result["continuation_state_provenance"]
    assert p["completed_event"] == "rpt200_two_mode_protocol_complete"
    assert p["completed_mode_rates"] == [.1, .5] and p["next_m_cycle"] == 201
    assert result["source_matched"] is False
    assert result["capacity_observation_record"]["batch"]["mode_c_rate"] == .1
    assert len(result["pulse_diagnostics"]) == 34
    assert all(d["alignment_basis"] == "nominal_reference_voltage" for d in result["pulse_diagnostics"])
    assert all(d["model_charge_normalized_soc_pct"] is not None for d in result["pulse_diagnostics"])
    assert all(d["source_sample_time_alignment_verified"] is False for d in result["pulse_diagnostics"])
    assert all("continuation_solution" not in r["forward"] for r in result["batches"])


def test_first_rejected_batch_stops_without_m_handoff_or_native_state(case):
    case[3]["fail_at"] = 7
    result = run(case)
    assert len(case[2]) == 8
    assert result["accepted_batch_count"] == 7
    assert result["status"] == "cycle_solver_failed"
    assert result["continuation_state_provenance"] is None
    assert "continuation_solution" not in result
    assert result["batches"][-1]["forward"]["solver_error_event"]["message"] == "raw solver error"


def test_anchor100_executes_discharge_and_whole_0p5_mode(case, monkeypatch):
    monkeypatch.setattr(module, "corrected_spatial_averages", nullcontext)
    result = run(case, cycle=100, anchor=True)
    assert case[3]["initial"] is True
    assert len(case[2]) == 20 and result["completed_step_count"] == 74
    assert result["material_volume_porosity_candidate"] is False
    assert result["continuation_state_provenance"]["next_m_cycle"] == 101
    assert len(result["pulse_diagnostics"]) == 17
    assert all(d["preparation_charge_c_rate"] == .5 for d in result["pulse_diagnostics"])
    assert all("positive_current_candidate" not in kwargs
               for kwargs in case[3]["runner_constructor_kwargs"])
    assert "positive_current_candidate" not in case[3]["initial_handoff_kwargs"]
    assert all("material_volume_porosity_candidate" not in kwargs
               for kwargs in case[3]["runner_constructor_kwargs"])
    assert "material_volume_porosity_candidate" not in case[3]["initial_handoff_kwargs"]


def test_positive_current_candidate_is_used_for_every_rpt100_tail_batch(case):
    result = run(case, cycle=100, anchor=True, positive_current_candidate=True)

    assert result["status"] == "completed"
    assert len(case[2]) == result["accepted_batch_count"] == 20
    assert result["completed_step_count"] == 74
    assert all(kwargs["positive_current_candidate"] is True
               for kwargs in case[3]["runner_constructor_kwargs"])
    assert all("negative_jtot_atol_a_m2" not in kwargs
               for kwargs in case[3]["runner_constructor_kwargs"])
    assert case[3]["initial_handoff_kwargs"]["positive_current_candidate"] is True
    provenance = result["continuation_state_provenance"]
    assert provenance["conditioned_prefix_not_simulated"] is True
    assert provenance["scope"] == "conditioned_rpt100_tail"
    assert provenance["expected_step_count"] == 74
    assert result["source_matched"] is False


def test_material_porosity_candidate_is_consistent_for_anchor_and_all_batches(case, monkeypatch):
    monkeypatch.setattr(module, "corrected_spatial_averages", nullcontext)
    result = run(case, cycle=100, anchor=True, positive_current_candidate=True,
        material_volume_porosity_candidate=True)

    assert result["status"] == "completed"
    assert result["material_volume_porosity_candidate"] is True
    assert len(case[2]) == result["accepted_batch_count"] == 20
    assert result["completed_step_count"] == 74
    assert all(kwargs["positive_current_candidate"] is True
        and kwargs["material_volume_porosity_candidate"] is True
        for kwargs in case[3]["runner_constructor_kwargs"])
    assert case[3]["initial_handoff_kwargs"]["positive_current_candidate"] is True
    assert case[3]["initial_handoff_kwargs"]["material_volume_porosity_candidate"] is True
    provenance = result["continuation_state_provenance"]
    assert provenance["material_volume_porosity_candidate"] is True
    assert provenance["conditioned_prefix_not_simulated"] is True
    assert provenance["source_matched"] is False
    assert provenance["next_m_cycle"] == 101


def test_material_porosity_candidate_flag_requires_an_explicit_boolean(case):
    with pytest.raises(ValueError, match="material_volume_porosity_candidate must be boolean"):
        run(case, cycle=100, anchor=True, material_volume_porosity_candidate=1)
    assert case[2] == []


def test_rpt100_tail_component_atol_is_applied_and_audited_for_each_step(case):
    result = run(case, cycle=100, anchor=True, positive_current_candidate=True,
        negative_jtot_atol_a_m2=1e-10)

    assert result["status"] == "completed"
    assert len(case[3]["runner_constructor_kwargs"]) == 20
    assert all(kwargs["negative_jtot_atol_a_m2"] == 1e-10
        and kwargs["negative_jtot_atol_allow_cv"] is True
        for kwargs in case[3]["runner_constructor_kwargs"])
    assert len(result["negative_jtot_atol_audit"]) == 74
    for record in result["batches"]:
        audit = record["negative_jtot_atol_audit"]
        assert len(audit) == len(record["batch"]["steps"])
        assert all(entry["negative_jtot_atol_a_m2"] == 1e-10
            and entry["base_atol"] == 1e-12
            and entry["applied_before_solver_setup"] is True
            for entry in audit)
    assert {entry["state_count"] for entry in result["negative_jtot_atol_audit"]} == {180, 181}
    assert all(entry["cv_current_atol_values"] == [1e-12]
        for entry in result["negative_jtot_atol_audit"] if entry["state_count"] == 181)


def test_rpt100_tail_rejects_accepted_batch_with_incomplete_atol_audit(case):
    case[3]["bad_atol_audit_at"] = 0
    result = run(case, cycle=100, anchor=True, positive_current_candidate=True,
        negative_jtot_atol_a_m2=1e-10)

    assert result["status"] == "rpt_execution_error"
    assert result["accepted_batch_count"] == 0
    assert result["batches"][0]["accepted_for_continuation"] is False
    assert result["batches"][0]["source_coupled_acceptance"] is True
    assert result["continuation_state_provenance"] is None
    assert "continuation_solution" not in result


def test_rpt100_tail_retains_partial_atol_audit_for_failed_batch_without_acceptance(case):
    case[3]["fail_at"] = 0
    result = run(case, cycle=100, anchor=True, positive_current_candidate=True,
        negative_jtot_atol_a_m2=1e-10)

    assert result["status"] == "cycle_solver_failed"
    assert result["accepted_batch_count"] == 0
    assert len(result["batches"][0]["negative_jtot_atol_audit"]) == 1
    assert len(result["negative_jtot_atol_audit"]) == 1
    assert result["full_rpt_protocol_complete"] is False
    assert result["continuation_state_provenance"] is None


def test_rpt_tail_accepts_only_the_registered_component_atol_candidate(case):
    with pytest.raises(ValueError, match="registered 1e-10 candidate"):
        run(case, cycle=100, anchor=True, positive_current_candidate=True,
            negative_jtot_atol_a_m2=2e-10)
    assert case[2] == []


def test_positive_candidate_flag_requires_an_explicit_boolean(case):
    with pytest.raises(ValueError, match="positive_current_candidate must be boolean"):
        run(case, cycle=100, anchor=True, positive_current_candidate="false")
    assert case[2] == []


def test_initial_handoff_uses_candidate_model_only_when_explicit(monkeypatch):
    local = DryoutBoundary(4e-6, 4e-6, 0, .005, .02, 0, 0, 1)
    zero = SolidLithiumInventory(0, 0, 0, 0, 0, 0)
    boundary = AccessibleDomainBoundary(1, 0, local, zero)
    builder_calls = []

    class Probe:
        def __init__(self, **kwargs):
            self.parameter_values = object()
            self.solver = kwargs["solver"]
            self.var_pts = kwargs["var_pts"]

        def _wire_explicit_dead_lithium_state(self):
            pass

    monkeypatch.setattr(module, "JouleMj1SevenDForward", Probe)
    monkeypatch.setattr(module, "build_joule_mj1_wetted_domain_dfn",
                        lambda **kwargs: builder_calls.append(kwargs) or object())
    monkeypatch.setattr(module, "evaluate_wetted_initial_state", lambda *args, **kwargs: {
        "electrolyte_lithium_mol": .005,
        "accessible_pore_volume_m3": 4e-6,
        "solid_lithium_mol": {"negative_particles_mol": 0, "positive_particles_mol": 0,
            "planar_sei_mol": 0, "crack_sei_mol": 0, "plated_mol": 0, "dead_mol": 0},
    })
    common = dict(full_parameter_values={}, log10_7d_parameters=[0] * 7,
        solver_factory=lambda: object(), max_step_duration="48 hours", var_pts={"x_n": 5},
        boundary=boundary, amount_tolerance_mol=2e-9, volume_tolerance_m3=1e-11)

    module._initial_handoff(**common, positive_current_candidate=True)
    assert builder_calls[-1] == {"positive_current_candidate": True}

    module._initial_handoff(**common, positive_current_candidate=True,
        material_volume_porosity_candidate=True)
    assert builder_calls[-1] == {
        "positive_current_candidate": True,
        "material_volume_porosity_candidate": True,
    }

    module._initial_handoff(**common, material_volume_porosity_candidate=True)
    assert builder_calls[-1] == {
        "positive_current_candidate": False,
        "material_volume_porosity_candidate": True,
    }

    module._initial_handoff(**common)
    assert builder_calls[-1] == {}


def test_rpt100_tail_stops_on_failed_batch_without_releasing_complete_protocol(case):
    case[3]["fail_at"] = 5
    result = run(case, cycle=100, anchor=True, positive_current_candidate=True)

    assert result["status"] == "cycle_solver_failed"
    assert len(case[2]) == 6
    assert result["accepted_batch_count"] == 5
    assert result["anchor_at_0p1c_discharge"] is True
    assert result["full_rpt_protocol_complete"] is False
    assert result["continuation_state_provenance"] is None
    assert all(kwargs["positive_current_candidate"] is True
               for kwargs in case[3]["runner_constructor_kwargs"])


def test_rpt100_tail_missing_named_event_does_not_release_completion(case):
    case[3]["inconsistent_at"] = 4
    result = run(case, cycle=100, anchor=True, positive_current_candidate=True)

    assert result["status"] == "rpt_execution_error"
    assert len(case[2]) == 5
    assert result["accepted_batch_count"] == 4
    assert result["anchor_at_0p1c_discharge"] is True
    assert result["full_rpt_protocol_complete"] is False
    assert result["continuation_state_provenance"] is None


def test_rpt500_has_no_next_m_or_eol_verdict(case):
    result = run(case, cycle=500)
    assert result["continuation_state_provenance"]["next_m_cycle"] is None
    assert result["verdict_emitted"] is False




def test_wrong_preceding_m_or_reference_is_rejected_before_execution(case):
    with pytest.raises(ValueError, match="preceding|incoming"):
        run(case, starting_state_provenance={"cell_id":1,"completed_cycle":199,
            "completed_event":"m_cycle_complete","state_kind":"pybamm_solution",
            "protocol_code":"M","source":"wrong cycle"})
    assert not case[2]


def test_progress_and_checkpoint_callback_stop_on_persistence_error(case):
    published = []
    def save(record, solved):
        if record["batch"]["batch_index"] == 2:
            raise OSError("synthetic checkpoint failure")
    result = run(case, on_accepted_batch=save,
                 publish_progress=lambda progress: published.append(
                     progress["accepted_batch_count"]
                 ))
    assert result["status"] == "rpt_execution_error"
    assert result["accepted_batch_count"] == 3
    assert "synthetic checkpoint failure" in result["failure_traceback"]
    assert len(case[2]) == 3 and max(published) == 3
    assert result["continuation_state_provenance"] is None


def test_inconsistent_accepted_event_evidence_does_not_release_m(case):
    case[3]["inconsistent_at"] = 2
    result = run(case)
    assert result["status"] == "rpt_execution_error"
    assert result["accepted_batch_count"] == 2
    assert len(case[2]) == 3
    assert result["continuation_state_provenance"] is None


@pytest.mark.parametrize("flag", ["source_matched", "controller_stop_event_verified",
    "source_sample_time_alignment_verified"])
def test_method_flags_require_literal_false(case, flag):
    contract = module.load_nominal_rpt_method_contract()
    contract[flag] = 0
    with pytest.raises(ValueError, match="approved contract"):
        run(case, method_contract=contract)
    assert not case[2]


def _observed():
    return {"cell_id": 1, "protocol_code": "DMMMM", "conditional_start_cycle": 100,
        "cycling_cycles": np.arange(101, 501), "rpt_cycles": np.arange(100, 501, 100),
        "pulse_rpt_cycles": np.arange(100, 401, 100),
        "pulse_preparation_charge_c_rate": np.array([.1, .5]),
        "pulse_nominal_soc_targets_pct": np.arange(40, 80.1, 2.5),
        "pulse_actual_soc_targets_pct": np.broadcast_to(np.arange(40, 80.1, 2.5), (4, 2, 17)).copy(),
        "cycling_discharge_capacity_ah": np.full(400, 3.),
        "rpt_discharge_capacity_ah": np.full(5, 3.2),
        "pulse_resistance_ohm": np.full((4, 2, 17), .05)}


def test_orchestrated_records_feed_partial_comparison_and_m_handoff(case):
    from degradation.joule_mj1_7d_comparison import (
        build_cell_1_7d_candidate_prediction, compare_cell_1_7d_candidate_prediction,
    )
    from degradation.joule_mj1_7d_forward import _m_cycle_start_provenance
    observed = _observed()
    result = run(case, observed=observed)
    assert result["status"] == "completed"
    predicted = build_cell_1_7d_candidate_prediction(
        observed, rpt_results=[result["capacity_observation_record"]],
        pulse_diagnostics=result["pulse_diagnostics"],
        alignment_basis="nominal_reference_voltage", reference_voltages=reference(),
    )
    report = compare_cell_1_7d_candidate_prediction(
        observed, predicted, require_complete=False, reference_voltages=reference(),
    )
    assert report["compared_point_counts"]["rpt_discharge_capacity_ah"] == 1
    assert report["compared_point_counts"]["pulse_resistance_ohm"] == 34
    model_soc = result["pulse_diagnostics"][0]["model_charge_normalized_soc_pct"]
    assert model_soc != observed["pulse_actual_soc_targets_pct"][1, 0, 0]
    assert _m_cycle_start_provenance(result["continuation_state_provenance"], 201)["next_m_cycle"] == 201


def test_rpt100_anchor_comparison_keeps_unrun_01c_pulse_prefix_unavailable(case):
    from degradation.joule_mj1_7d_comparison import (
        build_cell_1_7d_candidate_prediction, compare_cell_1_7d_candidate_prediction,
    )

    observed = _observed()
    result = run(case, cycle=100, anchor=True, observed=observed)
    assert result["status"] == "completed"
    assert result["capacity_observation_record"]["batch"]["kind"] == "full_discharge"
    assert len(result["pulse_diagnostics"]) == 17
    assert {record["preparation_charge_c_rate"] for record in result["pulse_diagnostics"]} == {.5}

    predicted = build_cell_1_7d_candidate_prediction(
        observed,
        rpt_results=[result["capacity_observation_record"]],
        pulse_diagnostics=result["pulse_diagnostics"],
        alignment_basis="nominal_reference_voltage",
        reference_voltages=reference(),
    )
    report = compare_cell_1_7d_candidate_prediction(
        observed, predicted, require_complete=False, reference_voltages=reference(),
    )
    pulse_mask = predicted["prediction_available"]["pulse_resistance_ohm"]
    assert pulse_mask[0, 0].sum() == 0
    assert pulse_mask[0, 1].sum() == 17
    assert report["compared_point_counts"]["rpt_discharge_capacity_ah"] == 1
    assert report["compared_point_counts"]["pulse_resistance_ohm"] == 17
    assert report["future_compared_point_counts"]["pulse_resistance_ohm"] == 0
    assert report["comparison_is_partial"] is True
    with pytest.raises(ValueError, match="complete predictions"):
        compare_cell_1_7d_candidate_prediction(
            observed, predicted, require_complete=True, reference_voltages=reference(),
        )


def test_rpt500_pulse_records_are_outside_source_axis_but_capacity_is_comparable(case):
    from degradation.joule_mj1_7d_comparison import (
        build_cell_1_7d_candidate_prediction, compare_cell_1_7d_candidate_prediction,
    )

    observed = _observed()
    result = run(case, cycle=500, observed=observed)
    assert result["status"] == "completed"
    assert len(result["pulse_diagnostics"]) == 34
    assert all(record["official_dcir_extractor_cycle"] is False for record in result["pulse_diagnostics"])

    with pytest.raises(ValueError, match="does not match the source cell/RPT/mode/SOC axis"):
        build_cell_1_7d_candidate_prediction(
            observed,
            rpt_results=[result["capacity_observation_record"]],
            pulse_diagnostics=result["pulse_diagnostics"],
            alignment_basis="nominal_reference_voltage",
            reference_voltages=reference(),
        )

    predicted = build_cell_1_7d_candidate_prediction(
        observed,
        rpt_results=[result["capacity_observation_record"]],
        alignment_basis="nominal_reference_voltage",
        reference_voltages=reference(),
    )
    report = compare_cell_1_7d_candidate_prediction(
        observed, predicted, require_complete=False, reference_voltages=reference(),
    )
    assert predicted["prediction_available"]["rpt_discharge_capacity_ah"][-1]
    assert report["compared_point_counts"]["rpt_discharge_capacity_ah"] == 1
    assert report["future_compared_point_counts"]["rpt_discharge_capacity_ah"] == 1
    assert report["compared_point_counts"]["pulse_resistance_ohm"] == 0


def test_observed_soc_axis_mismatch_fails_before_execution(case):
    observed = _observed()
    observed["pulse_preparation_charge_c_rate"] = [.5, .1]
    with pytest.raises(ValueError, match="SOC axes"):
        run(case, observed=observed)
    assert not case[2]


def test_progress_publisher_receives_json_without_native_state_even_on_completion(case):
    import json
    snapshots = []
    result = run(case, publish_progress=lambda payload: snapshots.append(json.dumps(payload)))
    assert result["status"] == "completed"
    final = json.loads(snapshots[-1])
    assert final["full_rpt_protocol_complete"] is True
    assert "continuation_solution" not in final
    assert "final_boundary" not in final


def test_progress_snapshot_size_ignores_accumulated_batch_history():
    import json

    current_batch = {
        "batch": {
            "rpt_cycle": 200, "batch_index": 4, "mode_c_rate": .5,
            "kind": "pulse_point", "reference_id": "ref",
        },
        "status": "running", "accepted_for_continuation": False,
    }
    base = {
        "cell_id": 1, "rpt_cycle": 200, "reference_id": "ref", "status": "running",
        "accepted_batch_count": 4, "completed_step_count": 16,
        "solver_progress": {
            "event": "solver_step_started", "rpt_cycle": 200, "batch_index": 4,
            "phase": "CC", "step_index": 0,
        },
    }
    accumulated = {
        **base,
        "batches": [{"forward": {"step_results": [{"details": "history" * 1000}]}}] * 20,
        "capacity_observation_record": {"record": "history" * 1000},
        "negative_jtot_atol_audit": [{"audit": "history" * 1000}] * 80,
    }

    small = module._progress_snapshot(base, current_batch)
    large = module._progress_snapshot(accumulated, current_batch)

    assert json.dumps(large, sort_keys=True) == json.dumps(small, sort_keys=True)


def test_solver_progress_is_published_with_batch_identity_before_acceptance(case):
    import json
    case[3]["emit_progress"] = True
    snapshots = []
    result = run(
        case, positive_current_candidate=True, negative_jtot_atol_a_m2=1e-10,
        publish_progress=lambda payload: snapshots.append(json.loads(json.dumps(payload))),
    )
    assert result["status"] == "completed"
    progress = [p for p in snapshots if p.get("solver_progress")
                and p["current_batch"]["status"] == "running"]
    assert len(progress) == 288  # Two callbacks per step, before coupled acceptance.
    first = progress[0]
    assert first["accepted_batch_count"] == 0
    event = first["solver_progress"]
    assert event["event"] == "solver_step_started"
    assert event["rpt_cycle"] == 200 and event["batch_index"] == 0
    assert event["experiment_cycle_number"] == [1, 1]
    assert first["current_batch"]["batch_index"] == 0
    assert first["current_batch"]["status"] == "running"
    first_batch = module.nominal_rpt_batch_plan(
        200, reference(), anchor_at_0p1c_discharge=False,
    )["batches"][0]
    assert event["phase"] == first_batch["steps"][0]["phase"]
    assert event["step_index"] == 0
    assert "batches" not in first
    assert "capacity_observation_record" not in first
    assert "negative_jtot_atol_audit" not in first
    assert "event_completed" not in event

    assert len(result["batches"]) == 38
    assert result["accepted_batch_count"] == 38
    assert result["completed_step_count"] == 144
    assert len(result["negative_jtot_atol_audit"]) == 144
    assert all(len(batch["negative_jtot_atol_audit"]) == len(batch["batch"]["steps"])
               for batch in result["batches"])
    capacity_record = next(
        batch for batch in result["batches"]
        if batch["batch"]["kind"] == "full_discharge"
        and batch["batch"]["mode_c_rate"] == .1
    )
    assert result["capacity_observation_record"] is capacity_record
    assert snapshots[-1]["full_rpt_protocol_complete"] is True


def test_solver_progress_publication_error_stops_before_any_batch_is_accepted(case):
    case[3]["emit_progress"] = True
    failed = []
    published = []
    def publish(payload):
        if payload.get("solver_progress") and not failed:
            failed.append(True)
            raise OSError("synthetic solver progress persistence failure")
        published.append(payload)
    result = run(case, publish_progress=publish)
    assert result["status"] == "rpt_execution_error"
    assert result["accepted_batch_count"] == 0 and len(case[2]) == 1
    assert result["continuation_state_provenance"] is None
    assert "persistence failure" in result["failure_traceback"]
    failure_progress = published[-1]
    assert failure_progress["status"] == "rpt_execution_error"
    assert failure_progress["failure_message"].startswith("OSError:")
    assert "synthetic solver progress persistence failure" in failure_progress[
        "failure_traceback"]
    assert failure_progress["current_batch"]["batch_index"] == 0
    assert failure_progress["current_batch_record"]["batch"]["batch_index"] == 0
    assert "batches" not in failure_progress


def test_progress_failure_snapshot_retains_current_rejected_batch_record(case):
    case[3]["emit_progress"] = True
    case[3]["fail_at"] = 0
    published = []
    result = run(case, publish_progress=published.append)

    assert result["status"] == "cycle_solver_failed"
    failure_progress = published[-1]
    assert failure_progress["status"] == "cycle_solver_failed"
    assert failure_progress["current_batch"]["batch_index"] == 0
    assert failure_progress["current_batch_record"]["forward"][
        "solver_error_event"]["message"] == "raw solver error"
    assert "batches" not in failure_progress


@pytest.mark.parametrize("cycle", [100, 200, 400])
def test_non_cell1_reference_and_arbitrary_rpt_anchor(cycle):
    ref = reference()
    ref.update(cell_id=2, protocol_code="DMMMD",
               reference_id="cell_2_fresh_first_logged_voltage")
    ref["source"]["relative_path"] = "raw/relaxation data/F/RAW CSV/F_2.csv"
    plan = module.nominal_rpt_batch_plan(cycle, ref, anchor_at_0p1c_discharge=True)
    assert plan["batch_count"] == 20 and plan["step_count"] == 74
    assert plan["reference_id"] == ref["reference_id"]
    assert all(b["reference_id"] == ref["reference_id"] for b in plan["batches"])
    provenance = {
        "cell_id": 2, "rpt_cycle": cycle,
        "completed_event": f"rpt{cycle}_effective_full_charge_state",
        "state_kind": "parameter_values_initial_conditions",
        "state_semantics": f"rpt{cycle}_effective_state_plus_explicit_7d_degradation_initial_conditions",
        "complete_7d_initial_conditions": True, "source": "SBI summary, no truth",
    }
    module._incoming_state(cycle, True, None, provenance, cell_id=2, history_code="DMMMD")


def test_cell2_rpt400_anchor_completes_with_actual_identity(case):
    ref = reference()
    ref.update(cell_id=2, protocol_code="DMMMD", reference_id="cell_2_fresh_first_logged_voltage")
    ref["source"]["relative_path"] = "raw/relaxation data/F/RAW CSV/F_2.csv"
    provenance = {"cell_id": 2, "rpt_cycle": 400,
        "completed_event": "rpt400_effective_full_charge_state",
        "state_kind": "parameter_values_initial_conditions",
        "state_semantics": "rpt400_effective_state_plus_explicit_7d_degradation_initial_conditions",
        "complete_7d_initial_conditions": True, "source": "cell2 SBI mean"}
    result = run(case, cycle=400, anchor=True, reference=ref, starting_state_provenance=provenance)
    assert result["status"] == "completed"
    assert result["cell_id"] == 2
    assert result["completed_step_count"] == 74
    p = result["continuation_state_provenance"]
    assert p["cell_id"] == 2 and p["protocol_code"] == "DMMMD"
    assert p["scope"] == "conditioned_rpt400_tail" and p["next_m_cycle"] == 401
    assert all(row["cell_id"] == 2 for row in result["pulse_diagnostics"])


def test_full_charge_hook_fires_once_after_the_0p1c_full_charge(case):
    seen = []
    result = run(
        case,
        on_full_charge_state=lambda payload: seen.append(payload),
        full_parameter_values={"Initial SEI thickness [m]": 4.867e-9},
    )

    assert result["status"] == "completed"
    assert len(seen) == 1
    payload = seen[0]
    assert payload["cell_id"] == 1
    assert payload["rpt_cycle"] == 200
    assert payload["batch"]["kind"] == "full_charge"
    assert payload["batch"]["mode_c_rate"] == 0.1
    assert payload["mechanical_lam_increment_mol"] == pytest.approx(0.0002)
    assert payload["model_time_s"] > 0
    assert payload["seven_d_log10_values"] == (0.0,) * 7
    assert payload["sei_reference_thickness_m"] == pytest.approx(4.867e-9)
    assert payload["provenance"]["completed_event"] == "rpt200_full_charge_after_soc_pulses"
    assert payload["provenance"]["batch_completed_event"] == "rpt200_batch_complete"
    assert payload["provenance"]["material_volume_porosity_candidate"] is False
    assert payload["provenance"]["positive_current_candidate"] is False
    assert payload["solution"] is payload["solution"].last_state
    assert result["completed_model_time_s"] == pytest.approx(
        sum(
            step["end_time_s"] - step["start_time_s"]
            for batch in result["batches"]
            for step in batch["forward"]["step_results"]
        )
    )


def test_anchor_gate_accepts_explicit_endpoint_correction_for_matching_event(case):
    boundary, handoff, calls, opts = case
    provenance = {
        "cell_id": 1,
        "rpt_cycle": 200,
        "completed_event": "rpt200_full_charge_after_soc_pulses",
        "state_kind": "explicit_endpoint_state_correction",
        "source": "endpoint correction",
    }
    result = run(
        case,
        cycle=200,
        anchor=True,
        starting_solution=object(),
        starting_state_provenance=provenance,
    )
    assert result["status"] == "completed"
    assert len(calls) == 20


def test_anchor_gate_rejects_wrong_event_or_state_kind(case):
    boundary, handoff, _, _ = case
    for provenance in (
        {
            "cell_id": 1,
            "rpt_cycle": 200,
            "completed_event": "rpt200_two_mode_protocol_complete",
            "state_kind": "explicit_endpoint_state_correction",
        },
        {
            "cell_id": 1,
            "rpt_cycle": 200,
            "completed_event": "rpt200_full_charge_after_soc_pulses",
            "state_kind": "parameter_values_initial_conditions",
        },
    ):
        with pytest.raises(ValueError, match="full-charge state"):
            module.run_nominal_rpt(
                rpt_cycle=200,
                reference=reference(),
                starting_solution=object(),
                starting_state_provenance=provenance,
                boundary=boundary,
                handoff=handoff,
                mechanical_lam_increment_mol=0,
                full_parameter_values={},
                log10_7d_parameters=[0] * 7,
                solver_factory=lambda: object(),
                max_step_duration="48 hours",
                var_pts={"x_n": 5},
                amount_tolerance_mol=2e-9,
                volume_tolerance_m3=1e-11,
                ec_partial_molar_volume_m3_mol=6e-5,
                anchor_at_0p1c_discharge=True,
            )


def test_full_charge_checkpoint_round_trip_reaches_anchor_gate(case, tmp_path):
    from degradation.joule_mj1_endpoint_state import (
        NativeEndpointContext,
        load_endpoint_checkpoint,
        save_endpoint_checkpoint,
    )
    from degradation.joule_mj1_rpt import _incoming_state

    seen = []
    run(
        case,
        on_full_charge_state=lambda payload: seen.append(payload),
        full_parameter_values={"Initial SEI thickness [m]": 4.867e-9},
    )
    assert len(seen) == 1

    path = save_endpoint_checkpoint(tmp_path / "endpoint", seen[0])
    checkpoint = load_endpoint_checkpoint(path)
    context = NativeEndpointContext.from_rpt_checkpoint(checkpoint)

    assert context.source_phase == "rpt200_full_charge_after_soc_pulses"
    _incoming_state(
        200,
        True,
        context.native_solution,
        context.source_state_provenance,
        cell_id=1,
        history_code="DMMMM",
    )


def test_rpt_batch_start_gate_accepts_explicit_correction_for_anchor_batch():
    from degradation.joule_mj1_7d_forward import _rpt_batch_start_provenance

    batch = {
        "rpt_cycle": 200,
        "batch_index": 0,
        "kind": "full_discharge",
        "mode_c_rate": 0.1,
        "cell_id": 1,
        "history_code": "DMMMM",
        "reference_id": "cell_1_fresh_first_logged_voltage",
    }
    provenance = {
        "cell_id": 1,
        "rpt_cycle": 200,
        "completed_event": "rpt200_full_charge_after_soc_pulses",
        "state_kind": "explicit_endpoint_state_correction",
        "source": "corrected endpoint",
    }

    assert _rpt_batch_start_provenance(provenance, batch)["state_kind"] == (
        "explicit_endpoint_state_correction"
    )

    non_anchor = dict(batch, batch_index=1, kind="pulse_point")
    with pytest.raises(ValueError):
        _rpt_batch_start_provenance(provenance, non_anchor)
