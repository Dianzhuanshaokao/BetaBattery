"""No-solver contract tests for the coupled cell-1 trajectory coordinator."""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from degradation import joule_mj1_trajectory as module
from degradation.joule_mj1_7d_forward import (
    M_CYCLE_COMPLETE_EVENT,
    PARAMETER_VALUES_STATE_KIND,
    PROTOCOL_CODE,
    PYBAMM_SOLUTION_STATE_KIND,
    RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
    RPT100_EFFECTIVE_STATE_SEMANTICS,
)
from degradation.joule_mj1_protocol import (
    FRESH_RPT_REFERENCE_COLUMNS_ZERO_BASED,
    FRESH_RPT_REFERENCE_ID,
    cycle_step_list,
)


@pytest.fixture(autouse=True)
def forbid_pybamm_solve(monkeypatch):
    import pybamm

    def forbidden(*args, **kwargs):
        raise AssertionError("trajectory orchestration tests must never solve a model")

    monkeypatch.setattr(pybamm.Simulation, "solve", forbidden)


@dataclass(frozen=True)
class Token:
    name: str


class FakeState:
    def __init__(self, name):
        self.name = name
        self.last_state = self


@dataclass(frozen=True)
class BoundaryUpdate:
    accepted: bool
    cycle_number: int


def rpt200_reference():
    return {
        "cell_id": 1,
        "protocol_code": "DMMMM",
        "reference_id": FRESH_RPT_REFERENCE_ID,
        "source_matched": False,
        "controller_stop_event_verified": False,
        "source": {
            "relative_path": "raw/relaxation data/F/RAW CSV/F_1.csv",
            "row_zero_based": 0,
            "columns_zero_based_by_mode": FRESH_RPT_REFERENCE_COLUMNS_ZERO_BASED,
            "sha256": "a" * 64,
        },
        "nominal_soc_targets_pct": [40.0 + 2.5 * i for i in range(17)],
        "charge_c_rates": [0.1, 0.5],
        "reference_voltage_v": [[3.0 + rate + .05 * i for i in range(17)] for rate in (0, .1)],
    }


def accepted_volume_update():
    return {
        "accepted": True,
        "state": {},
        "solid_transfer": {},
        "external_update": {"accepted": True},
        "diagnostics": {
            "post_reservoir_volume_candidate_residual_m3": 0.0,
            "solid_displacement_pore_residual_m3": 0.0,
            "physical_pore_volume_conservation_residual_m3": 0.0,
        },
    }


def jtot_atol_audit(steps, run_key):
    audit = []
    for index, step in enumerate(steps):
        is_cv = step["control"] == "CV"
        count = 181 if is_cv else 180
        audit.append({
            "run_key": run_key, "step_index": index, "phase": step["phase"],
            "model_identity": index + 1, "state_count": count, "rhs_count": 152,
            "alg_count": count - 152, "state_indices": [153, 154, 155, 156, 157],
            "variable_name": "Total negative electrode interfacial current density variable [A.m-2]",
            "variable_aliases": [{}], "scale": 1.0, "reference": 0.0,
            "cv_current_variable_name": "Current variable [A]",
            "cv_current_state_indices": [179] if is_cv else [],
            "cv_current_variable_aliases": [{}] if is_cv else [],
            "negative_jtot_atol_allow_cv": True, "initial_source": "solver.atol",
            "base_atol": 1e-12, "negative_jtot_atol_a_m2": 1e-10,
            "unchanged_count": count - 5,
            "cv_current_atol_values": [1e-12] if is_cv else [],
            "applied_before_solver_setup": True,
            "model_atol_values_at_state_indices": [1e-10] * 5,
        })
    return audit


@pytest.fixture
def trajectory_harness(monkeypatch):
    events = []
    m_calls = []
    rpt_calls = []
    options = {
        "fail_rpt_cycle": None,
        "bad_rpt_audit_cycle": None,
        "fail_m_cycle": None,
        "incomplete_rpt_cycle": None,
        "wrong_rpt_identity_field": None,
        "bad_m_report": None,
        "bad_m_audit_cycle": None,
        "fail_rpt_batch": None,
        "omit_m_material_identity": False,
        "omit_rpt_material_identity": False,
    }
    candidate = object()
    seven_d = [float(i) for i in range(7)]

    def full_rpt_cycle(kwargs, cycle):
        plan = module.nominal_rpt_batch_plan(
            cycle, kwargs["reference"],
            anchor_at_0p1c_discharge=kwargs.get("anchor_at_0p1c_discharge", False),
        )
        if options["fail_rpt_cycle"] == cycle:
            return {
                "status": "cycle_solver_failed",
                "cell_id": kwargs["reference"]["cell_id"],
                "rpt_cycle": cycle,
                "reference_id": kwargs["reference"]["reference_id"],
                "accepted_batch_count": 1,
                "completed_step_count": len(plan["batches"][0]["steps"]),
                "full_rpt_protocol_complete": False,
                "batches": [{"status": "cycle_solver_failed", "accepted_for_continuation": False}],
                "continuation_solution": FakeState(f"rejected-RPT{cycle}"),
            }
        material_candidate = kwargs.get("material_volume_porosity_candidate", False)
        attempts, all_audits = [], []
        accepted_steps = 0
        for batch in plan["batches"]:
            audit = jtot_atol_audit(batch["steps"], "rpt_protocol_batch")
            if options["bad_rpt_audit_cycle"] == cycle and batch["batch_index"] == 0:
                audit[0]["variable_name"] = "incorrect negative-jtot identity"
            forward = {
                "status": "completed", "cell_id": kwargs["reference"]["cell_id"], "cycle_number": cycle,
                "phase": "rpt_protocol_batch", "protocol_code": kwargs["reference"]["protocol_code"],
                "step_results": [{"phase": s["phase"], "event_completed": True} for s in batch["steps"]],
                "completed_event_count": len(batch["steps"]), "all_named_events_completed": True,
            }
            batch_provenance = {
                "cell_id": kwargs["reference"]["cell_id"], "completed_cycle": cycle,
                "completed_event": f"rpt{cycle}_batch_complete", "state_kind": PYBAMM_SOLUTION_STATE_KIND,
                "protocol_code": kwargs["reference"]["protocol_code"], "source": "fake RPT200 batch",
            }
            if material_candidate and not options["omit_rpt_material_identity"]:
                forward["material_volume_porosity_candidate"] = True
                forward["continuation_state_provenance"] = dict(
                    batch_provenance, material_volume_porosity_candidate=True,
                )
            elif material_candidate:
                forward["continuation_state_provenance"] = batch_provenance
            attempt = {
                "batch": batch, "status": "completed", "accepted_for_continuation": True,
                "boundary_update": accepted_volume_update(),
                "dryout_observables": {"physical_state_valid": True},
                "whole_cell_lithium_balance_residual_mol": 0.0,
                "negative_jtot_atol_audit": audit, "forward": forward,
            }
            attempts.append(attempt)
            kwargs["publish_progress"]({"batches": attempts})
            if options["fail_rpt_batch"] == batch["batch_index"]:
                attempt["status"] = "cycle_solver_failed"
                attempt["accepted_for_continuation"] = False
                return {"status": "cycle_solver_failed", "batches": attempts}
            solved = {**forward, "continuation_solution": FakeState(f"RPT{cycle}-B{batch['batch_index']}")}
            if material_candidate and not options["omit_rpt_material_identity"]:
                solved["continuation_state_provenance"] = dict(
                    batch_provenance, material_volume_porosity_candidate=True,
                )
            kwargs["on_accepted_batch"](attempt, solved)
            all_audits.extend(audit)
            accepted_steps += len(batch["steps"])

        completion = {
            "cell_id": kwargs["reference"]["cell_id"], "completed_cycle": cycle, "rpt_cycle": cycle,
            "completed_event": f"rpt{cycle}_two_mode_protocol_complete",
            "full_rpt_protocol_complete": True, "completed_mode_rates": [0.1, 0.5],
            "next_m_cycle": cycle + 1 if cycle < 500 else None,
            "state_kind": PYBAMM_SOLUTION_STATE_KIND,
            "protocol_code": kwargs["reference"]["protocol_code"], "reference_id": kwargs["reference"]["reference_id"],
            "source_matched": False, "expected_step_count": plan["step_count"],
            "completed_step_count": accepted_steps, "expected_batch_count": len(plan["batches"]),
            "completed_batch_count": len(plan["batches"]),
            "conditioned_prefix_not_simulated": kwargs["anchor_at_0p1c_discharge"],
            "scope": f"conditioned_rpt{cycle}_tail" if kwargs["anchor_at_0p1c_discharge"] else "full_nominal_rpt",
            "source": "fake complete nominal RPT",
        }
        if material_candidate and not options["omit_rpt_material_identity"]:
            completion["material_volume_porosity_candidate"] = True
        return {
            "status": "completed", "cell_id": kwargs["reference"]["cell_id"], "rpt_cycle": cycle,
            "reference_id": kwargs["reference"]["reference_id"],
            "full_rpt_protocol_complete": True,
            "accepted_batch_count": len(plan["batches"]),
            "completed_step_count": plan["step_count"], "source_matched": False,
            "parameter_truth_available": False, "verdict_emitted": False,
            "batches": attempts, "negative_jtot_atol_audit": all_audits,
            "continuation_state_provenance": completion,
            "continuation_solution": FakeState(f"RPT{cycle}"),
            "final_boundary": Token(f"after-RPT{cycle}"),
            "final_handoff": Token(f"handoff-RPT{cycle}"),
            "mechanical_lam_increment_mol": float(cycle),
            **({"material_volume_porosity_candidate": True}
               if material_candidate and not options["omit_rpt_material_identity"] else {}),
        }

    def rpt_runner(**kwargs):
        cycle = kwargs["rpt_cycle"]
        events.append(("rpt", cycle))
        rpt_calls.append(kwargs)
        if kwargs.get("anchor_at_0p1c_discharge"):
            assert kwargs["starting_solution"] is None
            assert kwargs["anchor_at_0p1c_discharge"] is True
            if cycle == 100:
                assert kwargs["starting_state_provenance"] == initial_provenance()
        else:
            assert kwargs["starting_solution"].name == f"M{cycle}"
            assert kwargs["starting_state_provenance"]["completed_cycle"] == cycle
            assert kwargs["starting_state_provenance"]["completed_event"] == M_CYCLE_COMPLETE_EVENT
            assert kwargs["anchor_at_0p1c_discharge"] is False
            if kwargs.get("material_volume_porosity_candidate") is True:
                assert kwargs["starting_state_provenance"]["material_volume_porosity_candidate"] is True
        if kwargs.get("negative_jtot_atol_a_m2") is not None:
            assert kwargs["positive_current_candidate"] is True
            if not kwargs.get("anchor_at_0p1c_discharge"):
                assert kwargs["starting_solution"].name == f"M{cycle}"
                assert kwargs["boundary"].name == f"after-M{cycle}"
                assert kwargs["handoff"].name == f"handoff-M{cycle}"
            return full_rpt_cycle(kwargs, cycle)

        if options["fail_rpt_cycle"] == cycle:
            return {
                "status": "cycle_solver_failed",
                "rpt_cycle": cycle,
                "accepted_batch_count": 1,
                "completed_step_count": 2,
                "full_rpt_protocol_complete": False,
                "batches": [{"status": "failed", "continuation_solution": FakeState("rejected-rpt")}],
                # A broken lower-level implementation must not leak this state
                # through the lifecycle failure result.
                "continuation_solution": FakeState("rejected-rpt-top-level"),
                "final_boundary": Token("rejected-rpt-boundary"),
                "final_handoff": Token("rejected-rpt-handoff"),
            }

        if kwargs.get("anchor_at_0p1c_discharge"):
            assert kwargs["boundary"] is initial_boundary
            assert kwargs["handoff"] is None
            assert kwargs["mechanical_lam_increment_mol"] == 0.0
            next_state = FakeState("RPT100")
            next_boundary, next_handoff, lam = Token("after-RPT100"), Token("handoff-RPT100"), 100.0
        else:
            assert kwargs["boundary"].name == f"after-M{cycle}"
            assert kwargs["handoff"].name == f"handoff-M{cycle}"
            next_state = FakeState(f"RPT{cycle}")
            next_boundary, next_handoff = Token(f"after-RPT{cycle}"), Token(f"handoff-RPT{cycle}")
            lam = kwargs["mechanical_lam_increment_mol"] + 100.0

        batch_count, step_count = (20, 74) if cycle == 100 else (38, 144)
        provenance = {
            "cell_id": 1,
            "completed_cycle": cycle,
            "rpt_cycle": cycle,
            "completed_event": f"rpt{cycle}_two_mode_protocol_complete",
            "full_rpt_protocol_complete": True,
            "completed_mode_rates": [0.1, 0.5],
            "next_m_cycle": cycle + 1 if cycle < 500 else None,
            "state_kind": PYBAMM_SOLUTION_STATE_KIND,
            "protocol_code": PROTOCOL_CODE,
            "reference_id": kwargs["reference"]["reference_id"],
            "expected_step_count": step_count,
            "completed_step_count": step_count,
            "expected_batch_count": batch_count,
            "completed_batch_count": batch_count,
            "conditioned_prefix_not_simulated": cycle == 100,
            "scope": "conditioned_rpt100_tail" if cycle == 100 else "full_nominal_rpt",
            "source_matched": False,
            "source": "strict RPT test double",
        }
        result = {
            "status": "completed",
            "cell_id": 1,
            "rpt_cycle": cycle,
            "reference_id": kwargs["reference"]["reference_id"],
            "full_rpt_protocol_complete": True,
            "accepted_batch_count": batch_count,
            "completed_step_count": step_count,
            "source_matched": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "batches": [{"batch_index": i, "accepted_for_continuation": True} for i in range(batch_count)],
            "continuation_state_provenance": provenance,
            "continuation_solution": next_state,
            "final_boundary": next_boundary,
            "final_handoff": next_handoff,
            "mechanical_lam_increment_mol": lam,
        }
        if options["incomplete_rpt_cycle"] == cycle:
            result["full_rpt_protocol_complete"] = False
            result["continuation_state_provenance"]["full_rpt_protocol_complete"] = False
        if options["wrong_rpt_identity_field"]:
            field = options["wrong_rpt_identity_field"]
            if field == "result_cell_id":
                result["cell_id"] = 2
            elif field == "result_rpt_cycle":
                result["rpt_cycle"] = cycle + 1
            elif field == "provenance_cell_id":
                result["continuation_state_provenance"]["cell_id"] = 2
            elif field == "provenance_rpt_cycle":
                result["continuation_state_provenance"]["rpt_cycle"] = cycle + 1
            elif field == "state_kind":
                result["continuation_state_provenance"]["state_kind"] = "not_a_pybamm_solution"
        if kwargs.get("publish_progress") is not None:
            kwargs["publish_progress"]({"rpt_cycle": cycle, "status": "running", "batches": []})
        if kwargs.get("on_accepted_batch") is not None:
            kwargs["on_accepted_batch"](
                {"batch": {"batch_index": 0}, "accepted_for_continuation": True},
                {"continuation_solution": next_state},
            )
        return result

    class FakeForward:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.negative_jtot_atol_audit = []

        def run_coupled_m_cycle(self, **kwargs):
            cycle = kwargs["cycle_number"]
            events.append(("m", cycle))
            m_calls.append((self.kwargs, kwargs))
            assert self.kwargs["full_parameter_values"] is candidate
            assert tuple(self.kwargs["log10_7d_parameters"]) == tuple(seven_d)
            if cycle == options["fail_m_cycle"]:
                return {
                    "cycle_number": cycle,
                    "status": "cycle_boundary_rejected",
                    "accepted_for_continuation": False,
                    "boundary_update": BoundaryUpdate(False, cycle),
                    "forward": {"status": "failed", "continuation_solution": FakeState("rejected-m")},
                }
            provenance = {
                "cell_id": kwargs.get("cell_id", 1),
                "completed_cycle": cycle,
                "completed_event": M_CYCLE_COMPLETE_EVENT,
                "protocol_code": kwargs.get("protocol_code", "M"),
                "state_kind": PYBAMM_SOLUTION_STATE_KIND,
                "source": f"test M{cycle}",
            }
            if self.kwargs.get("material_volume_porosity_candidate") is True and not options[
                "omit_m_material_identity"
            ]:
                provenance["material_volume_porosity_candidate"] = True
            if self.kwargs.get("negative_jtot_atol_a_m2") is not None:
                self.negative_jtot_atol_audit = jtot_atol_audit(cycle_step_list(kwargs.get("protocol_code", "M")), "m_cycle")
                if options["bad_m_audit_cycle"] == cycle:
                    self.negative_jtot_atol_audit[0]["variable_name"] = "incorrect state identity"
            coupled = {
                "cycle_number": cycle,
                "status": "completed",
                "accepted_for_continuation": True,
                "boundary_update": (
                    accepted_volume_update()
                    if self.kwargs.get("negative_jtot_atol_a_m2") is not None
                    else BoundaryUpdate(True, cycle)
                ),
                "mechanical_lam_increment_mol": kwargs["mechanical_lam_increment_mol"] + 1.0,
                "dryout_observables": {"physical_state_valid": True},
                "whole_cell_lithium_balance_residual_mol": 0.0,
                "forward": {
                    "status": "completed",
                    "cell_id": kwargs.get("cell_id", 1),
                    "cycle_number": cycle,
                    "phase": "ageing_cycle",
                    "protocol_code": kwargs.get("protocol_code", "M"),
                    "step_results": [
                        {"phase": spec["phase"], "event_completed": True}
                        for spec in cycle_step_list(kwargs.get("protocol_code", "M"))
                    ],
                    "completed_event_count": 6,
                    "all_named_events_completed": True,
                    "continuation_solution": FakeState(f"M{cycle}"),
                    "continuation_state_provenance": provenance,
                },
            }
            if self.kwargs.get("material_volume_porosity_candidate") is True and not options[
                "omit_m_material_identity"
            ]:
                coupled["forward"]["material_volume_porosity_candidate"] = True
            if options["bad_m_report"] == "named_event":
                coupled["forward"]["step_results"][0]["event_completed"] = False
                coupled["forward"]["completed_event_count"] = 5
                coupled["forward"]["all_named_events_completed"] = False
            elif options["bad_m_report"] == "physical_state":
                coupled["dryout_observables"]["physical_state_valid"] = False
            elif options["bad_m_report"] == "balance":
                coupled["whole_cell_lithium_balance_residual_mol"] = 1e-3
            elif options["bad_m_report"] == "nonfinite_balance":
                coupled["whole_cell_lithium_balance_residual_mol"] = float("nan")
            return coupled

    initial_boundary = Token("seed-boundary")
    initial_handoff = Token("handoff-M101")
    monkeypatch.setattr(module, "run_cell_1_nominal_rpt", rpt_runner)
    monkeypatch.setattr(module, "JouleMj1WettedDomainForward", FakeForward)
    monkeypatch.setattr(module, "corrected_spatial_averages", nullcontext)
    def rebuild(record):
        assert isinstance(record["boundary_update"], dict)
        assert record["boundary_update"]["accepted"] is True
        return Token(f"after-M{record['cycle_number']}"), Token(f"handoff-M{record['cycle_number']}")

    monkeypatch.setattr(module, "rebuild_boundary_and_handoff", rebuild)
    monkeypatch.setattr(module, "cache_physical_state", lambda state: {"cached": state.name})
    return {
        "events": events,
        "m_calls": m_calls,
        "rpt_calls": rpt_calls,
        "options": options,
        "candidate": candidate,
        "seven_d": seven_d,
        "initial_boundary": initial_boundary,
        "initial_handoff": initial_handoff,
    }


def initial_provenance():
    return {
        "cell_id": 1,
        "rpt_cycle": 100,
        "completed_event": RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
        "state_kind": PARAMETER_VALUES_STATE_KIND,
        "state_semantics": RPT100_EFFECTIVE_STATE_SEMANTICS,
        "complete_7d_initial_conditions": True,
        "source": "explicit fixed candidate and RPT100 hidden-state hypothesis",
    }


def run(trajectory_harness, *, end_cycle=200, **overrides):
    h = trajectory_harness
    options = {
        "reference": {"reference_id": "fixed-reference"},
        "starting_state_provenance": initial_provenance(),
        "boundary": h["initial_boundary"],
        "mechanical_lam_increment_mol": 0.0,
        "full_parameter_values": h["candidate"],
        "log10_7d_parameters": h["seven_d"],
        "solver_factory": lambda: object(),
        "max_step_duration": "24 hours",
        "var_pts": {"x_n": 5},
        "amount_tolerance_mol": 2e-9,
        "volume_tolerance_m3": 1e-11,
        "ec_partial_molar_volume_m3_mol": 6e-5,
        "method_contract": {"scientific_method_approved": True},
        "end_cycle": end_cycle,
    }
    options.update(overrides)
    return module.run_cell_1_nominal_trajectory(**options)


def accepted_rpt200_checkpoint(reference_id):
    provenance = {
        "cell_id": 1,
        "completed_cycle": 200,
        "rpt_cycle": 200,
        "completed_event": "rpt200_two_mode_protocol_complete",
        "full_rpt_protocol_complete": True,
        "completed_mode_rates": [0.1, 0.5],
        "next_m_cycle": 201,
        "state_kind": PYBAMM_SOLUTION_STATE_KIND,
        "protocol_code": PROTOCOL_CODE,
        "reference_id": reference_id,
        "source_matched": False,
        "expected_step_count": 144,
        "completed_step_count": 144,
        "expected_batch_count": 38,
        "completed_batch_count": 38,
        "conditioned_prefix_not_simulated": False,
        "scope": "full_nominal_rpt",
        "source": "JSON-validated accepted RPT200 completion",
        "material_volume_porosity_candidate": True,
    }
    return SimpleNamespace(
        native_state=FakeState("RPT200"),
        boundary=Token("after-RPT200"),
        handoff=Token("handoff-RPT200"),
        mechanical_lam_increment_mol=200.0,
        provenance=provenance,
        source_metadata={
            "full_rpt_protocol_complete": True,
            "material_volume_porosity_candidate": True,
        },
    )


def run_from_rpt200(trajectory_harness, **overrides):
    h = trajectory_harness
    options = {
        "reference": rpt200_reference(),
        "completed_rpt200_checkpoint": accepted_rpt200_checkpoint(
            rpt200_reference()["reference_id"],
        ),
        "full_parameter_values": h["candidate"],
        "log10_7d_parameters": h["seven_d"],
        "solver_factory": lambda: object(),
        "max_step_duration": "24 hours",
        "var_pts": {"x_n": 5},
        "amount_tolerance_mol": 2e-9,
        "volume_tolerance_m3": 1e-11,
        "ec_partial_molar_volume_m3_mol": 6e-5,
        "method_contract": {"scientific_method_approved": True},
        "end_cycle": 500,
        "positive_current_candidate": True,
        "material_volume_porosity_candidate": True,
        "negative_jtot_atol_a_m2": 1e-10,
    }
    options.update(overrides)
    return module.run_cell_1_nominal_trajectory(**options)


def test_rpt100_then_m200_then_full_rpt200_uses_one_explicit_candidate(trajectory_harness):
    h = trajectory_harness
    original_7d = list(h["seven_d"])
    result = run(h, end_cycle=200)

    m200_index = h["events"].index(("m", 200))
    rpt200_index = h["events"].index(("rpt", 200))
    assert h["events"][0] == ("rpt", 100)
    assert h["events"].index(("m", 101)) < m200_index < rpt200_index
    assert h["events"][-1] == ("rpt", 200)
    assert all(event != ("m", 201) for event in h["events"])

    first_m_init, first_m = h["m_calls"][0]
    assert first_m["starting_solution"].name == "RPT100"
    assert first_m["starting_state_provenance"]["completed_cycle"] == 100
    assert first_m["starting_state_provenance"]["full_rpt_protocol_complete"] is True
    assert first_m["boundary"].name == "after-RPT100"
    assert first_m_init["handoff"].name == "handoff-RPT100"
    assert first_m["mechanical_lam_increment_mol"] == 100.0
    second_m_init, second_m = h["m_calls"][1]
    assert second_m["starting_solution"].name == "M101"
    assert second_m["starting_state_provenance"]["completed_cycle"] == 101
    assert second_m["boundary"].name == "after-M101"
    assert second_m_init["handoff"].name == "handoff-M101"
    assert second_m["mechanical_lam_increment_mol"] == 101.0

    rpt200 = next(call for call in h["rpt_calls"] if call["rpt_cycle"] == 200)
    assert rpt200["starting_solution"].name == "M200"
    assert rpt200["starting_state_provenance"]["completed_cycle"] == 200
    assert rpt200["boundary"].name == "after-M200"
    assert rpt200["handoff"].name == "handoff-M200"
    assert rpt200["mechanical_lam_increment_mol"] == 200.0
    assert all(call["full_parameter_values"] is h["candidate"] for call in h["rpt_calls"])
    assert all(tuple(call["log10_7d_parameters"]) == tuple(original_7d) for call in h["rpt_calls"])
    assert all(args[0]["full_parameter_values"] is h["candidate"] for args in h["m_calls"])
    assert h["seven_d"] == original_7d
    assert all(tuple(args[0]["log10_7d_parameters"]) == tuple(original_7d) for args in h["m_calls"])
    assert result["status"] == "completed"
    assert result["completed_through_cycle"] == 200
    assert result["parameter_truth_available"] is False
    assert result["source_matched"] is False
    assert result["verdict_emitted"] is False


def test_rpt500_is_terminal_and_no_m501_is_scheduled(trajectory_harness):
    h = trajectory_harness
    result = run(h, end_cycle=500)

    assert [cycle for kind, cycle in h["events"] if kind == "rpt"] == [100, 200, 300, 400, 500]
    assert h["events"][-2:] == [("m", 500), ("rpt", 500)]
    assert not any(kind == "m" and cycle > 500 for kind, cycle in h["events"])
    rpt200_index = h["events"].index(("rpt", 200))
    m201_index = h["events"].index(("m", 201))
    assert rpt200_index < m201_index
    m201_init, m201 = h["m_calls"][100]
    assert m201["starting_solution"].name == "RPT200"
    assert m201["starting_state_provenance"]["completed_cycle"] == 200
    assert m201["boundary"].name == "after-RPT200"
    assert m201_init["handoff"].name == "handoff-RPT200"
    assert m201["mechanical_lam_increment_mol"] == 300.0
    assert result["status"] == "completed"
    assert result["full_cell_1_trajectory_complete"] is True
    assert result["continuation_state_provenance"]["next_m_cycle"] is None


def test_completed_rpt200_checkpoint_runs_only_the_201_to_500_segment(trajectory_harness):
    h = trajectory_harness
    callbacks = []
    checkpoint = accepted_rpt200_checkpoint(rpt200_reference()["reference_id"])
    result = run_from_rpt200(
        h,
        completed_rpt200_checkpoint=checkpoint,
        on_accepted_step=lambda event, state: callbacks.append((event, state.name)),
    )

    m_cycles = [cycle for kind, cycle in h["events"] if kind == "m"]
    rpt_cycles = [cycle for kind, cycle in h["events"] if kind == "rpt"]
    assert m_cycles == list(range(201, 501))
    assert rpt_cycles == [300, 400, 500]
    assert h["events"][0] == ("m", 201)
    assert h["events"][-2:] == [("m", 500), ("rpt", 500)]
    assert all(call[0]["positive_current_candidate"] is True for call in h["m_calls"])
    assert all(call[0]["material_volume_porosity_candidate"] is True for call in h["m_calls"])
    assert all(call[0]["negative_jtot_atol_a_m2"] == 1e-10 for call in h["m_calls"])
    assert all(call[0]["negative_jtot_atol_allow_cv"] is True for call in h["m_calls"])
    assert all(call["positive_current_candidate"] is True for call in h["rpt_calls"])
    assert all(call["material_volume_porosity_candidate"] is True for call in h["rpt_calls"])
    assert all(call["negative_jtot_atol_a_m2"] == 1e-10 for call in h["rpt_calls"])
    assert all(call["anchor_at_0p1c_discharge"] is False for call in h["rpt_calls"])

    first_m_init, first_m = h["m_calls"][0]
    assert first_m["starting_solution"].name == "RPT200"
    assert first_m["starting_state_provenance"] == checkpoint.provenance
    assert first_m["boundary"] is checkpoint.boundary
    assert first_m_init["handoff"] is checkpoint.handoff
    assert first_m["mechanical_lam_increment_mol"] == checkpoint.mechanical_lam_increment_mol
    assert result["trajectory_scope"] == "post_rpt200_segment"
    assert result["start_event"] == "rpt200_two_mode_protocol_complete"
    assert result["starting_completed_cycle"] == 200
    assert result["conditioned_prefix_not_simulated"] is True
    assert result["accepted_m_cycle_count"] == 300
    assert result["completed_rpt_cycle_count"] == 3
    assert result["completed_through_cycle"] == 500
    assert result["status"] == "completed"
    assert result["full_cell_1_trajectory_complete"] is False
    assert result["continuation_state_provenance"]["next_m_cycle"] is None
    assert result["source_matched"] is False
    assert result["parameter_truth_available"] is False
    assert result["verdict_emitted"] is False
    assert callbacks[0][0]["kind"] == "m_cycle"
    assert callbacks[0][0]["cycle"] == 201
    assert callbacks[-1][0]["kind"] == "rpt_complete"
    assert callbacks[-1][0]["cycle"] == 500
    assert callbacks[-1][1] == "RPT500"
    assert all("continuation_solution" not in repr(event) for event, _ in callbacks)


@pytest.mark.parametrize("override", [
    {"end_cycle": 400},
    {"positive_current_candidate": False},
    {"material_volume_porosity_candidate": False},
    {"negative_jtot_atol_a_m2": None},
    {"negative_jtot_atol_a_m2": 1e-9},
])
def test_rpt200_segment_rejects_nonmatching_contract_before_any_cycle(trajectory_harness, override):
    h = trajectory_harness
    with pytest.raises(ValueError):
        run_from_rpt200(h, **override)
    assert h["events"] == []


@pytest.mark.parametrize("field,value", [
    ("full_rpt_protocol_complete", False),
    ("completed_event", "rpt200_batch_complete"),
    ("next_m_cycle", None),
    ("reference_id", "different-reference"),
    ("scope", "single_rpt_batch"),
    ("material_volume_porosity_candidate", False),
])
def test_rpt200_segment_rejects_bad_completion_provenance_before_any_cycle(
    trajectory_harness, field, value,
):
    h = trajectory_harness
    checkpoint = accepted_rpt200_checkpoint(rpt200_reference()["reference_id"])
    checkpoint.provenance[field] = value
    with pytest.raises(ValueError):
        run_from_rpt200(h, completed_rpt200_checkpoint=checkpoint)
    assert h["events"] == []


def test_rpt300_failure_stops_before_m301_and_does_not_return_resume_state(trajectory_harness):
    h = trajectory_harness
    h["options"]["fail_rpt_cycle"] = 300
    result = run_from_rpt200(h)

    assert [cycle for kind, cycle in h["events"] if kind == "m"] == list(range(201, 301))
    assert [cycle for kind, cycle in h["events"] if kind == "rpt"] == [300]
    assert result["status"] == "stopped_at_rpt_failure"
    assert result["accepted_m_cycle_count"] == 100
    assert "continuation_solution" not in result
    assert "final_boundary" not in result and "final_handoff" not in result


def test_material_candidate_identity_is_required_for_the_first_m_cycle(trajectory_harness):
    h = trajectory_harness
    h["options"]["omit_m_material_identity"] = True
    result = run_from_rpt200(h)

    assert h["events"] == [("m", 201)]
    assert result["status"] == "stopped_at_m_cycle_failure"
    assert result["accepted_m_cycle_count"] == 0
    assert "continuation_solution" not in result


def test_component_atol_mapping_failure_stops_before_the_next_rpt(trajectory_harness):
    h = trajectory_harness
    h["options"]["bad_m_audit_cycle"] = 201
    result = run_from_rpt200(h)

    assert h["events"] == [("m", 201)]
    assert result["status"] == "stopped_at_m_cycle_failure"
    assert result["accepted_m_cycle_count"] == 0
    assert "continuation_solution" not in result


@pytest.mark.parametrize("bad_identity", ["material", "component_atol"])
def test_rpt300_batch_identity_and_atol_are_required_before_m301(trajectory_harness, bad_identity):
    h = trajectory_harness
    if bad_identity == "material":
        h["options"]["omit_rpt_material_identity"] = True
    else:
        h["options"]["bad_rpt_audit_cycle"] = 300
    result = run_from_rpt200(h)

    assert [cycle for kind, cycle in h["events"] if kind == "m"] == list(range(201, 301))
    assert [cycle for kind, cycle in h["events"] if kind == "rpt"] == [300]
    assert result["status"] == "stopped_at_rpt_failure"
    assert result["completed_rpt_cycle_count"] == 0
    assert "continuation_solution" not in result


def test_rpt100_failure_stops_before_m_and_hides_rejected_state(trajectory_harness):
    h = trajectory_harness
    h["options"]["fail_rpt_cycle"] = 100
    result = run(h, end_cycle=200)

    assert h["events"] == [("rpt", 100)]
    assert result["status"] == "stopped_at_rpt_failure"
    assert result["accepted_m_cycle_count"] == 0
    assert "continuation_solution" not in result
    assert "final_boundary" not in result and "final_handoff" not in result
    assert "mechanical_lam_increment_mol" not in result
    assert "continuation_state_provenance" not in result
    assert "continuation_solution" not in repr(result)


def test_status_completed_with_partial_rpt_evidence_cannot_release_m(trajectory_harness):
    h = trajectory_harness
    h["options"]["incomplete_rpt_cycle"] = 100
    result = run(h, end_cycle=200)

    assert h["events"] == [("rpt", 100)]
    assert result["status"] == "stopped_at_rpt_failure"
    assert result["accepted_m_cycle_count"] == 0
    assert "continuation_solution" not in result


@pytest.mark.parametrize("field", [
    "result_cell_id", "result_rpt_cycle", "provenance_cell_id", "provenance_rpt_cycle", "state_kind",
])
def test_rpt_identity_must_match_the_requested_cell_and_cycle(trajectory_harness, field):
    h = trajectory_harness
    h["options"]["wrong_rpt_identity_field"] = field
    result = run(h, end_cycle=200)

    assert h["events"] == [("rpt", 100)]
    assert result["status"] == "stopped_at_rpt_failure"
    assert result["accepted_m_cycle_count"] == 0
    assert "continuation_solution" not in result


def test_failed_m_does_not_advance_to_rpt200_or_expose_rejected_state(trajectory_harness):
    h = trajectory_harness
    h["options"]["fail_m_cycle"] = 200
    result = run(h, end_cycle=200)

    assert h["events"][-1] == ("m", 200)
    assert ("rpt", 200) not in h["events"]
    assert result["status"] == "stopped_at_m_cycle_failure"
    assert result["accepted_m_cycle_count"] == 99
    assert "continuation_solution" not in result
    assert "final_boundary" not in result and "final_handoff" not in result
    assert "rejected-m" not in repr(result)


@pytest.mark.parametrize("bad_report", ["named_event", "physical_state", "balance", "nonfinite_balance"])
def test_m_accept_flag_cannot_replace_named_event_and_inventory_evidence(trajectory_harness, bad_report):
    h = trajectory_harness
    h["options"]["bad_m_report"] = bad_report
    result = run(h, end_cycle=200)

    assert h["events"] == [("rpt", 100), ("m", 101)]
    assert result["status"] == "stopped_at_m_cycle_failure"
    assert result["accepted_m_cycle_count"] == 0
    assert "continuation_solution" not in result


def test_rpt200_failure_does_not_release_m201(trajectory_harness):
    h = trajectory_harness
    h["options"]["fail_rpt_cycle"] = 200
    result = run(h, end_cycle=200)

    assert h["events"][-1] == ("rpt", 200)
    assert ("m", 201) not in h["events"]
    assert result["status"] == "stopped_at_rpt_failure"
    assert result["accepted_m_cycle_count"] == 100
    assert "continuation_solution" not in result
    assert "rejected-rpt" not in repr(result)


def test_only_accepted_steps_are_callback_visible_and_progress_is_native_free(trajectory_harness):
    h = trajectory_harness
    callbacks = []
    progress = []
    result = run(
        h,
        end_cycle=101,
        on_accepted_step=lambda event, state: callbacks.append((event, state.name)),
        publish_progress=progress.append,
    )

    assert result["status"] == "completed"
    assert callbacks[0][0]["kind"] == "rpt_batch"
    assert callbacks[0][1] == "RPT100"
    assert callbacks[-1][0]["kind"] == "m_cycle"
    assert callbacks[-1][1] == "M101"
    assert progress
    assert all("continuation_solution" not in repr(event) for event in progress)


def test_accepted_step_callback_failure_stops_without_returning_native_state(trajectory_harness):
    h = trajectory_harness
    accepted_kinds = []

    def save_accepted(event, state):
        accepted_kinds.append(event["kind"])
        if event["kind"] == "m_cycle":
            raise OSError("synthetic accepted-state persistence failure")

    result = run(h, end_cycle=200, on_accepted_step=save_accepted)

    assert h["events"] == [("rpt", 100), ("m", 101)]
    assert accepted_kinds[-1] == "m_cycle"
    assert result["status"] == "execution_error"
    assert result["accepted_m_cycle_count"] == 1
    assert result["completed_through_cycle"] == 101
    assert "synthetic accepted-state persistence failure" in result["failure"]["traceback"]
    assert "continuation_solution" not in result
    assert "final_boundary" not in result and "final_handoff" not in result


def test_final_progress_publication_failure_clears_success_continuation(trajectory_harness):
    h = trajectory_harness

    def publish(event):
        if event.get("event") == "trajectory_completed":
            raise OSError("synthetic final progress persistence failure")

    result = run(h, end_cycle=101, publish_progress=publish)

    assert result["status"] == "execution_error"
    assert result["accepted_m_cycle_count"] == 1
    assert result["completed_through_cycle"] == 101
    assert result["full_cell_1_trajectory_complete"] is False
    assert "synthetic final progress persistence failure" in result["traceback"]
    assert "continuation_solution" not in result
    assert "final_boundary" not in result and "final_handoff" not in result
    assert "continuation_state_provenance" not in result


@pytest.mark.parametrize("end_cycle", [100, 501, True, 200.0])
def test_invalid_end_cycle_fails_before_any_rpt_or_m_call(trajectory_harness, end_cycle):
    h = trajectory_harness
    with pytest.raises(ValueError, match="end_cycle"):
        run(h, end_cycle=end_cycle)
    assert h["events"] == []


def accepted_m101_provenance():
    return {
        "cell_id": 1, "completed_cycle": 101, "completed_event": M_CYCLE_COMPLETE_EVENT,
        "protocol_code": "M", "state_kind": PYBAMM_SOLUTION_STATE_KIND,
        "source": "accepted M101 checkpoint from job 39681", "m102_eligible": False,
    }


def run_to_rpt200(harness, **overrides):
    options = {
        "reference": rpt200_reference(), "starting_solution": FakeState("M101"),
        "starting_state_provenance": accepted_m101_provenance(),
        "boundary": harness["initial_boundary"], "handoff": harness["initial_handoff"],
        "mechanical_lam_increment_mol": 101.0,
        "full_parameter_values": harness["candidate"],
        "log10_7d_parameters": harness["seven_d"], "solver_factory": lambda: object(),
        "max_step_duration": "24 hours", "var_pts": {"x_n": 5},
        "amount_tolerance_mol": 2e-9, "volume_tolerance_m3": 1e-11,
        "ec_partial_molar_volume_m3_mol": 6e-5,
        "method_contract": {"scientific_method_approved": True},
    }
    options.update(overrides)
    return module.run_cell_1_to_rpt200(**options)


def test_m102_to_m200_then_rpt200_preserves_accepted_callback_records(trajectory_harness):
    h = trajectory_harness
    progress, saved_m, saved_batches = [], [], []

    def save_m(record, solved):
        record["continuation_state"] = {"path": f"m{record['cycle_number']}.pkl"}
        record["forward_record"] = {"cycle_number": solved["cycle_number"]}
        saved_m.append(record["cycle_number"])

    def save_batch(record, solved):
        record["continuation_state"] = {"path": f"rpt200_batch_{record['batch']['batch_index']}.pkl"}
        record["forward_record"] = {"batch_index": record["batch"]["batch_index"]}
        saved_batches.append(record["batch"]["batch_index"])

    result = run_to_rpt200(
        h, on_accepted_m_cycle=save_m, on_accepted_rpt_batch=save_batch,
        publish_progress=progress.append,
    )
    cycles = [cycle for kind, cycle in h["events"] if kind == "m"]
    assert cycles == saved_m == list(range(102, 201))
    assert h["events"].index(("m", 200)) < h["events"].index(("rpt", 200))
    assert len(h["m_calls"]) == 99 and saved_batches == list(range(38))
    assert h["m_calls"][0][1]["starting_solution"].name == "M101"
    assert h["m_calls"][0][1]["boundary"] is h["initial_boundary"]
    assert h["m_calls"][0][0]["handoff"] is h["initial_handoff"]
    assert h["m_calls"][1][1]["starting_solution"].name == "M102"
    assert h["m_calls"][1][1]["boundary"].name == "after-M102"
    assert h["m_calls"][1][0]["handoff"].name == "handoff-M102"
    assert all(call[0]["positive_current_candidate"] is True for call in h["m_calls"])
    assert all(call[0]["negative_jtot_atol_a_m2"] == 1e-10 for call in h["m_calls"])
    assert all(call[0]["negative_jtot_atol_allow_cv"] is True for call in h["m_calls"])
    shifted_audit = result["steps"][0]["record"]["negative_jtot_atol_audit"]
    assert shifted_audit[0]["state_indices"] == [153, 154, 155, 156, 157]
    assert shifted_audit[1]["cv_current_state_indices"] == [179]
    rpt = h["rpt_calls"][0]
    assert rpt["starting_solution"].name == "M200"
    assert rpt["boundary"].name == "after-M200" and rpt["handoff"].name == "handoff-M200"
    assert rpt["anchor_at_0p1c_discharge"] is False
    assert rpt["material_volume_porosity_candidate"] is False
    assert result["status"] == "completed"
    assert result["accepted_m_cycle_count"] == result["planned_m_cycle_count"] == 99
    assert result["accepted_rpt_batch_count"] == result["planned_rpt_batch_count"] == 38
    assert result["completed_rpt_step_count"] == result["planned_rpt_step_count"] == 144
    assert result["completed_through_cycle"] == 200 and result["full_rpt_protocol_complete"] is True
    assert result["full_cell_1_trajectory_complete"] is False
    assert result["source_matched"] is False and result["parameter_truth_available"] is False
    assert result["verdict_emitted"] is False and result["production_solver_switched"] is False
    assert result["continuation_solution"].name == "RPT200"
    assert result["final_boundary"].name == "after-RPT200"
    assert result["final_handoff"].name == "handoff-RPT200"
    assert result["steps"][98]["record"]["continuation_state"]["path"] == "m200.pkl"
    assert len(result["steps"][-1]["accepted_batches"]) == 38
    assert result["steps"][-1]["record"]["batches"][0]["forward_record"]["batch_index"] == 0
    assert result["steps"][-1]["accepted_batches"][0]["continuation_state"]["path"] == "rpt200_batch_0.pkl"
    assert all("continuation_solution" not in repr(item) for item in progress)


def test_first_failed_m_cycle_stops_without_releasing_rpt200(trajectory_harness):
    h = trajectory_harness
    h["options"]["fail_m_cycle"] = 150
    result = run_to_rpt200(h)
    assert [cycle for kind, cycle in h["events"] if kind == "m"] == list(range(102, 151))
    assert result["accepted_m_cycle_count"] == 48
    assert not h["rpt_calls"]
    assert result["status"] == "stopped_at_m_cycle_failure"
    assert "continuation_solution" not in result and "final_boundary" not in result


def test_m200_gate_and_dynamic_mapping_audit_stop_before_rpt_or_save(trajectory_harness):
    h = trajectory_harness
    h["options"]["bad_m_audit_cycle"] = 200
    saved = []
    result = run_to_rpt200(h, on_accepted_m_cycle=lambda record, solved: saved.append(record))
    assert result["accepted_m_cycle_count"] == 98
    assert not h["rpt_calls"] and len(saved) == 98
    assert result["status"] == "stopped_at_m_cycle_failure"
    assert result["steps"][-1]["cycle_number"] == 200
    assert "continuation_solution" not in result


def test_m_mapping_audit_rejects_callback_and_native_return(trajectory_harness):
    h = trajectory_harness
    h["options"]["bad_m_audit_cycle"] = 102
    saved = []
    result = run_to_rpt200(h, on_accepted_m_cycle=lambda record, solved: saved.append(record))
    assert result["status"] == "stopped_at_m_cycle_failure"
    assert result["accepted_m_cycle_count"] == 0 and saved == []
    assert not h["rpt_calls"]
    assert "continuation_solution" not in result


def test_rpt_failure_keeps_only_accepted_batch_prefix(trajectory_harness):
    h = trajectory_harness
    h["options"]["fail_rpt_batch"] = 7
    saved = []
    result = run_to_rpt200(h, on_accepted_rpt_batch=lambda record, solved: saved.append(record["batch"]["batch_index"]))
    assert result["status"] == "stopped_at_rpt_failure"
    assert result["accepted_m_cycle_count"] == 99
    assert result["accepted_rpt_batch_count"] == len(saved) == 7
    assert result["steps"][-1]["accepted_batches"]
    assert "continuation_solution" not in result and "final_boundary" not in result


def test_accepted_callback_failure_retains_record_but_hides_native_state(trajectory_harness):
    h = trajectory_harness

    def fail_after_save(record, solved):
        record["continuation_state"] = {"path": f"m{record['cycle_number']}.pkl"}
        if record["cycle_number"] == 103:
            raise OSError("synthetic state persistence failure")

    result = run_to_rpt200(h, on_accepted_m_cycle=fail_after_save)
    assert result["status"] == "execution_error"
    assert result["accepted_m_cycle_count"] == 2
    assert result["steps"][-1]["record"]["continuation_state"]["path"] == "m103.pkl"
    assert "synthetic state persistence failure" in result["traceback"]
    assert "continuation_solution" not in result and "final_boundary" not in result


def test_invalid_m101_provenance_fails_before_any_m_or_rpt(trajectory_harness):
    h = trajectory_harness
    provenance = accepted_m101_provenance()
    provenance["completed_cycle"] = 100
    with pytest.raises(ValueError, match="accepted cell-1 M101"):
        run_to_rpt200(h, starting_state_provenance=provenance)
    assert h["events"] == []


@pytest.mark.parametrize("value", [None, 1, "true"])
def test_m101_to_rpt200_material_flag_requires_exact_bool_before_forward_calls(
    trajectory_harness, value,
):
    h = trajectory_harness
    with pytest.raises(TypeError, match="material_volume_porosity_candidate must be a bool"):
        run_to_rpt200(h, material_volume_porosity_candidate=value)
    assert h["events"] == []


def test_material_m101_provenance_cannot_be_silently_downgraded_to_default_model(
    trajectory_harness,
):
    h = trajectory_harness
    provenance = accepted_m101_provenance()
    provenance["material_volume_porosity_candidate"] = True
    with pytest.raises(ValueError, match="material_volume_porosity_candidate=True"):
        run_to_rpt200(h, starting_state_provenance=provenance)
    assert h["events"] == []


def test_material_candidate_requires_matching_m101_and_propagates_through_all_accepted_records(
    trajectory_harness,
):
    h = trajectory_harness
    provenance = accepted_m101_provenance()
    provenance["material_volume_porosity_candidate"] = True
    saved_m, saved_batches = [], []

    result = run_to_rpt200(
        h,
        starting_state_provenance=provenance,
        material_volume_porosity_candidate=True,
        on_accepted_m_cycle=lambda record, solved: saved_m.append(record),
        on_accepted_rpt_batch=lambda record, solved: saved_batches.append(record),
    )

    assert result["status"] == "completed"
    assert result["material_volume_porosity_candidate"] is True
    assert result["starting_state_provenance"]["material_volume_porosity_candidate"] is True
    assert result["continuation_state_provenance"]["material_volume_porosity_candidate"] is True
    assert len(saved_m) == 99 and len(saved_batches) == 38
    assert all(call[0]["material_volume_porosity_candidate"] is True for call in h["m_calls"])
    assert h["rpt_calls"][0]["material_volume_porosity_candidate"] is True
    assert all(record["material_volume_porosity_candidate"] is True for record in saved_m)
    assert all(
        record["forward"]["material_volume_porosity_candidate"] is True
        and record["forward"]["continuation_state_provenance"][
            "material_volume_porosity_candidate"
        ] is True
        for record in saved_m
    )
    assert all(record["material_volume_porosity_candidate"] is True for record in saved_batches)
    assert all(
        batch["material_volume_porosity_candidate"] is True
        and batch["forward"]["material_volume_porosity_candidate"] is True
        and batch["forward"]["continuation_state_provenance"][
            "material_volume_porosity_candidate"
        ] is True
        for batch in result["steps"][-1]["record"]["batches"]
    )


def test_material_candidate_requires_m101_material_identity_before_any_forward_call(
    trajectory_harness,
):
    h = trajectory_harness
    with pytest.raises(ValueError, match="accepted M101 material-volume candidate"):
        run_to_rpt200(h, material_volume_porosity_candidate=True)
    assert h["events"] == []


def test_missing_m_cycle_material_identity_rejects_before_callback_or_rpt(
    trajectory_harness,
):
    h = trajectory_harness
    provenance = accepted_m101_provenance()
    provenance["material_volume_porosity_candidate"] = True
    saved = []
    h["options"]["omit_m_material_identity"] = True

    result = run_to_rpt200(
        h,
        starting_state_provenance=provenance,
        material_volume_porosity_candidate=True,
        on_accepted_m_cycle=lambda record, solved: saved.append(record),
    )

    assert result["status"] == "stopped_at_m_cycle_failure"
    assert result["accepted_m_cycle_count"] == 0
    assert saved == [] and not h["rpt_calls"]


def test_missing_rpt_material_identity_rejects_without_releasing_continuation(
    trajectory_harness,
):
    h = trajectory_harness
    provenance = accepted_m101_provenance()
    provenance["material_volume_porosity_candidate"] = True
    h["options"]["omit_rpt_material_identity"] = True

    result = run_to_rpt200(
        h,
        starting_state_provenance=provenance,
        material_volume_porosity_candidate=True,
    )

    assert result["status"] == "execution_error"
    assert result["accepted_m_cycle_count"] == 99
    assert result["accepted_rpt_batch_count"] == 0
    assert result["steps"][-1]["accepted_batches"] == []
    assert "continuation_solution" not in result


@pytest.mark.parametrize("cell,history", [(2, "DMMMD"), (3, "DMMMH")])
def test_non_cell1_100_cycle_interval_from_rpt400(trajectory_harness, cell, history):
    h = trajectory_harness
    ref = rpt200_reference()
    ref.update(cell_id=cell, protocol_code=history,
               reference_id=f"cell_{cell}_fresh_first_logged_voltage")
    ref["source"]["relative_path"] = f"raw/relaxation data/F/RAW CSV/F_{cell}.csv"
    provenance = initial_provenance()
    provenance.update(cell_id=cell, rpt_cycle=400,
        completed_event="rpt400_effective_full_charge_state",
        state_semantics="rpt400_effective_state_plus_explicit_7d_degradation_initial_conditions")
    result = run(h, end_cycle=500, start_rpt_cycle=400, reference=ref,
        starting_state_provenance=provenance, positive_current_candidate=True,
        material_volume_porosity_candidate=True, negative_jtot_atol_a_m2=1e-10)
    assert result["status"] == "completed", result.get("failure")
    assert result["cell_id"] == cell and result["protocol_code"] == history
    assert result["accepted_m_cycle_count"] == 100
    assert result["completed_through_cycle"] == 500
    assert [row[1]["cycle_number"] for row in h["m_calls"]] == list(range(401, 501))
    assert all(row[1]["cell_id"] == cell and row[1]["protocol_code"] == history[-1]
               for row in h["m_calls"])
    assert [call["rpt_cycle"] for call in h["rpt_calls"]] == [400, 500]
    assert h["rpt_calls"][0]["starting_solution"] is None
    assert h["rpt_calls"][1]["starting_solution"].name == "M500"
    assert result["continuation_state_provenance"]["next_m_cycle"] is None


def test_rpt200_passes_full_charge_checkpoint_hook(trajectory_harness):
    h = trajectory_harness
    seen = []

    def save(payload):
        seen.append(payload)

    run_to_rpt200(h, on_full_charge_state=save)

    rpt = next(call for call in h["rpt_calls"] if call["rpt_cycle"] == 200)
    assert rpt["on_full_charge_state"] is save
