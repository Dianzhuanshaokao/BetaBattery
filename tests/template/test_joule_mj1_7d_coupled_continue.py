"""Replacement-free M153--M199 continuation control-flow tests."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from degradation import joule_mj1_checkpoint
from scripts.template import joule_mj1_7d_coupled_continue as module


SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
SHA_D = "d" * 64
SHA_E = "e" * 64
SHA_F = "f" * 64


def _contract(*, approved=False, consumed=False):
    return {
        "purpose": "cell_1_coupled_domain_continued_trajectory",
        "execution_approved": approved,
        "budget_consumed": consumed,
        "source_run": "results/7D/degradation_priors/cell_1_wetted_domain/cycle_diagnostic",
        "source_summary": "results/7D/degradation_priors/cell_1_wetted_domain/cycle_diagnostic/summary.json",
        "source_summary_sha256": SHA_A,
        "source_manifest": "results/7D/degradation_priors/cell_1_wetted_domain/cycle_diagnostic/source_manifest.json",
        "source_manifest_sha256": SHA_B,
        "source_state": "results/7D/degradation_priors/cell_1_wetted_domain/cycle_diagnostic/original_solver_m152_state.pkl",
        "source_state_sha256": SHA_C,
        "source_case_name": "original_solver",
        "source_completed_cycle": 152,
        "first_cycle": 153,
        "last_cycle": 199,
        "maximum_m_cycle_attempts": 47,
        "maximum_rpt_discharge_attempts": 0,
        "retry_or_replace_failed_cycles": False,
        "stop_on_first_failure": True,
        "base_pilot_config": "configs/internal/joule_mj1_7d_plating_scale_0p00001.json",
        "base_pilot_config_sha256": SHA_D,
        "accessible_domain_contract": "configs/internal/joule_mj1_7d_wetted_domain_pilot.json",
        "accessible_domain_contract_sha256": SHA_E,
        "prior_config": "configs/internal/joule_mj1_7d_prior_margins.json",
        "prior_config_sha256": SHA_F,
        "spatial_average_backend": "upstream_5813_backport_for_26.4.3",
        "solver_max_step_decrease_count": 5,
    }


def _source_metadata():
    source_identity = {
        "draw_index": 942,
        "posterior_sha256": "1" * 64,
        "observation_sha256": "2" * 64,
        "seven_d_log10": [-18.008423, -4.282255, -7.0, -10.0, -17.525828, -8.546775, -24.276558],
        "seven_d_role": "feasibility_seed",
        "pybamm_version": "26.4.3",
    }
    solver = {"kind": "CasadiSolver", "mode": "safe", "rtol": 1e-7, "atol": 1e-12}
    base = {
        "purpose": "single_candidate_rpt100_to_m101_solver_feasibility_only",
        "draw_index": 942,
        "seven_d_role": "feasibility_seed",
        "seven_d_log10": source_identity["seven_d_log10"],
        "solver": {**solver, "max_step_duration": "48 hours", "var_pts": {"x_n": 5, "x_s": 3, "x_p": 5, "r_n": 10, "r_p": 10}},
    }
    domain = {
        "purpose": "cell_1_accessible_domain_two_cycle_feasibility",
        "base_pilot_config": _contract()["base_pilot_config"],
        "base_pilot_config_sha256": SHA_D,
        "amount_tolerance_mol": 2e-9,
        "volume_tolerance_m3": 1e-11,
        "ec_partial_molar_volume_m3_mol": 6.667e-5,
    }
    attempt = {
        "case": "original_solver",
        "case_index": 0,
        "cycle_number": 152,
        "status": "completed",
        "accepted_for_continuation": True,
        "candidate_identity": source_identity,
        "solver_metadata": {**solver, "max_step_decrease_count": 5},
        "cycle": {
            "cycle_number": 152,
            "status": "completed",
            "accepted_for_continuation": True,
        },
    }
    summary = {
        "status": "all_fixed_cases_terminal",
        "purpose": "cell_1_coupled_cycle_solver_diagnostic",
        "source_completed_cycle": 151,
        "cycle_number": 152,
        "case_name": "base",
        "base_pilot_config_sha256": SHA_D,
        "accessible_domain_contract_sha256": SHA_E,
        "prior_sha256": SHA_F,
        "source_manifest_sha256": "9" * 64,
        "case_design": [
            {"name": "original_solver", "solver_parameter": "CasadiSolver.max_step_decrease_count", "max_step_decrease_count": 5},
            {"name": "extended_backtracking", "solver_parameter": "CasadiSolver.max_step_decrease_count", "max_step_decrease_count": 10},
        ],
        "only_solver_difference": "CasadiSolver.max_step_decrease_count: 5 versus 10",
        "other_solver_or_model_settings_changed": False,
        "maximum_rpt_discharge_attempts": 0,
        "maximum_m_cycle_attempts": 2,
        "replace_failed_candidates": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "posterior_or_identifiability_verdict_emitted": False,
        "attempts": [attempt, {"case": "extended_backtracking"}],
    }
    manifest = {
        "slurm_job_id": 38708,
        "git_head": "archived-source-head",
        "source_sha256": {
            _contract()["base_pilot_config"]: SHA_D,
            _contract()["accessible_domain_contract"]: SHA_E,
            _contract()["prior_config"]: SHA_F,
            "scripts/old_runtime_wrapper.py": "0" * 64,
        },
    }
    return summary, manifest, base, domain, source_identity


def test_unapproved_or_consumed_contract_rejects_before_input_or_candidate_work(tmp_path, monkeypatch):
    config_path = tmp_path / "contract.json"
    config_path.write_text(json.dumps(_contract(approved=False)))
    monkeypatch.setattr("sys.argv", [
        "joule_mj1_7d_coupled_continue", "--config", str(config_path),
        "--output-dir", str(tmp_path / "not-created"),
    ])
    monkeypatch.setattr(module, "_preflight_source", lambda *_: pytest.fail("source read before approval"))
    monkeypatch.setattr(module, "_candidate", lambda *_: pytest.fail("candidate built before approval"))
    monkeypatch.setattr(module, "load_coupled_checkpoint", lambda **_: pytest.fail("state loaded before approval"))

    with pytest.raises(ValueError, match="execution_approved"):
        module.main()

    config_path.write_text(json.dumps(_contract(approved=True, consumed=True)))
    with pytest.raises(ValueError, match="budget_consumed"):
        module._validate_contract(json.loads(config_path.read_text()))
    assert not (tmp_path / "not-created" / "summary.json").exists()


def test_contract_is_fixed_to_original_solver_m152_and_m153_through_m199():
    config = _contract(approved=True)
    module._validate_contract(config)
    for key, value in (
        ("source_case_name", "extended_backtracking"),
        ("source_completed_cycle", 151),
        ("first_cycle", 152),
        ("last_cycle", 200),
        ("maximum_m_cycle_attempts", 48),
        ("maximum_rpt_discharge_attempts", 1),
        ("retry_or_replace_failed_cycles", True),
        ("solver_max_step_decrease_count", 10),
    ):
        invalid = dict(config, **{key: value})
        with pytest.raises(ValueError):
            module._validate_contract(invalid)


def test_source_gate_binds_accepted_38708_original_solver_candidate_and_contracts():
    config = _contract(approved=True)
    summary, manifest, base, domain, identity = _source_metadata()

    selected = module._validate_source_metadata(
        config, summary, manifest, base, domain, SHA_F,
    )

    assert selected["attempt"]["case"] == "original_solver"
    assert selected["record"]["cycle_number"] == 152
    assert selected["candidate_identity"] == identity
    assert selected["source_metadata"]["slurm_job_id"] == 38708
    assert selected["source_metadata"]["manifest_role"] == "source_run_manifest"


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda s, m, a: a.update(accepted_for_continuation=False), "accepted"),
        (lambda s, m, a: a["cycle"].update(status="cycle_solver_failed"), "cycle"),
        (lambda s, m, a: a["solver_metadata"].update(max_step_decrease_count=10), "solver"),
        (lambda s, m, a: s.update(base_pilot_config_sha256="0" * 64), "base configuration SHA"),
        (lambda s, m, a: m.update(slurm_job_id=38705), "38708"),
    ],
)
def test_source_gate_rejects_wrong_case_state_candidate_or_solver(mutate, message):
    config = _contract(approved=True)
    summary, manifest, base, domain, _ = _source_metadata()
    attempt = summary["attempts"][0]
    mutate(summary, manifest, attempt)

    with pytest.raises(ValueError, match=message):
        module._validate_source_metadata(config, summary, manifest, base, domain, SHA_F)


def test_candidate_must_match_source_draw_posterior_observation_prior_and_version():
    config = _contract(approved=True)
    summary, manifest, base, domain, identity = _source_metadata()
    selected = module._validate_source_metadata(config, summary, manifest, base, domain, SHA_F)
    candidate = SimpleNamespace(
        draw_index=942,
        seven_d_log10_values=tuple(identity["seven_d_log10"]),
        seven_d_role="feasibility_seed",
        pybamm_version="26.4.3",
    )
    bundle = {"posterior_sha256": identity["posterior_sha256"], "observation_sha256": identity["observation_sha256"]}

    module._validate_candidate_identity(candidate, bundle, base, selected["candidate_identity"])

    candidate.draw_index += 1
    with pytest.raises(ValueError, match="candidate"):
        module._validate_candidate_identity(candidate, bundle, base, selected["candidate_identity"])


class _FakeForward:
    def __init__(self, calls, *, fail_cycle=None, raise_cycle=None):
        self.calls = calls
        self.fail_cycle = fail_cycle
        self.raise_cycle = raise_cycle

    def run_coupled_m_cycle(self, **kwargs):
        cycle = kwargs["cycle_number"]
        self.calls.append(kwargs)
        if cycle == self.raise_cycle:
            raise RuntimeError("synthetic callback setup error")
        accepted = cycle != self.fail_cycle
        forward = {
            "status": "completed" if accepted else "failed",
            "cell_id": 1,
            "cycle_number": cycle,
            "phase": "ageing_cycle",
            "protocol_code": "M",
            "step_results": [{"phase": "CC1", "event_completed": accepted}],
            "completed_event_count": 6 if accepted else 0,
            "all_named_events_completed": accepted,
            "solver_error_event": None if accepted else {"message": "IDA failure", "failed_active_phase": "CC1"},
            "failure_message": None if accepted else "SolverError: IDA failure",
            "failure_traceback": None if accepted else "RAW SOLVER CALLBACK TRACEBACK",
            "continuation_state_provenance": {
                "cell_id": 1,
                "completed_cycle": cycle,
                "completed_event": "m_cycle_complete",
                "protocol_code": "M",
                "state_kind": "pybamm_solution",
                "source": "joule_mj1_7d_forward.run_m_cycle",
            } if accepted else None,
        }
        result = {
            "cycle_number": cycle,
            "status": "completed" if accepted else "cycle_solver_failed",
            "accepted_for_continuation": accepted,
            "forward": forward,
        }
        if accepted:
            result.update({
                "dryout_observables": {"physical_state_valid": True},
                "whole_cell_lithium_balance_residual_mol": -1e-12,
                "mechanical_lam_increment_mol": 1.2e-4 + (cycle - 152) * 1e-7,
                "boundary_update": {
                    "accepted": True,
                    "state": {"accessible_fraction": 0.97},
                    "solid_transfer": {"wetted": {"dead_mol": 0.04}},
                },
            })
        return result


def _fake_checkpoint():
    return SimpleNamespace(
        native_state=SimpleNamespace(cycle=152),
        boundary={"accessible_fraction": 0.98},
        handoff={"source_fraction": 0.99, "target_fraction": 0.98},
        mechanical_lam_increment_mol=1.2e-4,
        provenance={"cell_id": 1, "completed_cycle": 152, "protocol_code": "M"},
        native_state_position="saved_native_before_boundary_remap",
        source_metadata={
            "source_case": "original_solver",
            "source_cycle": 152,
            "source_state_position": "completed_dfn_cycle_before_accepted_boundary_remap",
            "source_state_sha256": SHA_C,
        },
    )


def _run_cycle_fixture(tmp_path, monkeypatch, *, fail_cycle=None, raise_cycle=None, save_fail_cycle=None):
    calls = []
    saves = []
    builds = []
    published = []

    def make_forward(**kwargs):
        builds.append(kwargs)
        return _FakeForward(calls, fail_cycle=fail_cycle, raise_cycle=raise_cycle)

    def save(solved, record, output_dir, name):
        saves.append((record["cycle_number"], name))
        if record["cycle_number"] == save_fail_cycle:
            raise OSError("synthetic checkpoint write failure")
        record["continuation_state"] = {
            "path": f"{name}_state.pkl",
            "sha256": "3" * 64,
            "serialization": "cloudpickle_trusted_local_pybamm_last_state",
            "round_trip_verified": True,
            "state_position": "completed_dfn_cycle_before_accepted_boundary_remap",
        }
        record["state_handoff_cache"] = {"scientific_state_modified": False}
        return SimpleNamespace(cycle=record["cycle_number"])

    monkeypatch.setattr(module, "_make_forward", make_forward)
    monkeypatch.setattr(module, "_save_accepted_response_state", save)
    monkeypatch.setattr(module, "rebuild_boundary_and_handoff", lambda record: (
        {"accessible_fraction": 0.97},
        {"source_fraction": 0.98, "target_fraction": 0.97},
    ))
    candidate = SimpleNamespace(parameter_values=object())
    template = SimpleNamespace(max_step_duration="48 hours", var_pts={"x_n": 5})
    base = {
        "seven_d_log10": [1, 2, 3, 4, 5, 6, 7],
        "solver": {"kind": "CasadiSolver", "mode": "safe", "rtol": 1e-7, "atol": 1e-12},
    }
    domain = {"amount_tolerance_mol": 2e-9, "volume_tolerance_m3": 1e-11, "ec_partial_molar_volume_m3_mol": 6.667e-5}
    source_identity = {
        "draw_index": 942,
        "posterior_sha256": "1" * 64,
        "observation_sha256": "2" * 64,
        "seven_d_log10": [1, 2, 3, 4, 5, 6, 7],
        "seven_d_role": "feasibility_seed",
        "pybamm_version": "26.4.3",
    }
    summary = {"attempts": [], "source_candidate_identity": source_identity}
    rc, _ = module._run_continuation_cycles(
        checkpoint=_fake_checkpoint(), candidate=candidate, template=template,
        base_config=base, domain=domain, config=_contract(approved=True),
        output_dir=tmp_path, summary=summary,
        publish=lambda: published.append(copy.deepcopy(summary)),
    )
    return rc, summary, calls, saves, builds, published


def test_fixed_m153_to_m199_continuation_advances_once_and_saves_only_accepted_states(tmp_path, monkeypatch):
    rc, summary, calls, saves, builds, published = _run_cycle_fixture(tmp_path, monkeypatch)

    assert rc == 0
    assert [call["cycle_number"] for call in calls] == list(range(153, 200))
    assert [cycle for cycle, _ in saves] == list(range(153, 200))
    assert summary["status"] == "all_registered_cycles_completed"
    assert summary["attempted_m_cycle_count"] == 47
    assert summary["rpt_discharge_attempt_count"] == 0
    assert summary["attempts"][-1]["cycle_number"] == 199
    assert builds[0]["solver_max_step_decrease_count"] == 5
    assert calls[1]["starting_solution"].cycle == 153
    assert calls[1]["mechanical_lam_increment_mol"] == pytest.approx(1.2e-4 + 1e-7)
    assert len(published) >= 95
    attempt, record = joule_mj1_checkpoint._select_record(
        {"attempts": summary["attempts"]}, "base_m153", 153,
    )
    assert attempt["case"] == "base_m153"
    assert attempt["candidate_identity"] == summary["source_candidate_identity"]
    assert record["cycle_number"] == 153
    assert record["continuation_state"]["round_trip_verified"] is True
    assert summary["restart_saved_cycle_count"] == 47


def test_first_cycle_failure_is_published_with_raw_callback_and_stops_without_retry_or_save(tmp_path, monkeypatch):
    rc, summary, calls, saves, _, published = _run_cycle_fixture(
        tmp_path, monkeypatch, fail_cycle=155,
    )

    assert rc == 1
    assert [call["cycle_number"] for call in calls] == [153, 154, 155]
    assert [cycle for cycle, _ in saves] == [153, 154]
    failed = summary["attempts"][-1]
    assert failed["status"] == "cycle_solver_failed"
    assert failed["accepted_for_continuation"] is False
    assert failed["cycle"]["forward"]["failure_traceback"] == "RAW SOLVER CALLBACK TRACEBACK"
    assert failed["cycle"]["forward"]["solver_error_event"]["failed_active_phase"] == "CC1"
    assert summary["status"] == "stopped_on_first_failed_cycle"
    assert len(published) >= 7


def test_python_error_is_journaled_and_stops_at_that_cycle(tmp_path, monkeypatch):
    rc, summary, calls, saves, _, _ = _run_cycle_fixture(
        tmp_path, monkeypatch, raise_cycle=154,
    )

    assert rc == 1
    assert [call["cycle_number"] for call in calls] == [153, 154]
    assert [cycle for cycle, _ in saves] == [153]
    attempt = summary["attempts"][-1]
    assert attempt["status"] == "execution_error"
    assert attempt["exception"] == "RuntimeError: synthetic callback setup error"
    assert "synthetic callback setup error" in attempt["traceback"]
    assert summary["status"] == "stopped_on_execution_error"


def test_checkpoint_save_error_retains_the_accepted_cycle_ledger_and_stops(tmp_path, monkeypatch):
    rc, summary, calls, saves, _, _ = _run_cycle_fixture(
        tmp_path, monkeypatch, save_fail_cycle=154,
    )

    assert rc == 1
    assert [call["cycle_number"] for call in calls] == [153, 154]
    assert [cycle for cycle, _ in saves] == [153, 154]
    failed = summary["attempts"][-1]
    assert failed["status"] == "execution_error"
    assert failed["accepted_for_continuation"] is True
    assert failed["cycle"]["status"] == "completed"
    assert failed["cycle"]["accepted_for_continuation"] is True
    assert "continuation_state" not in failed["cycle"]
    assert failed["exception"] == "OSError: synthetic checkpoint write failure"
    assert summary["status"] == "stopped_on_execution_error"
    assert summary["accepted_cycle_count"] == 2
    assert summary["restart_saved_cycle_count"] == 1
    assert summary["attempted_m_cycle_count"] == 2
