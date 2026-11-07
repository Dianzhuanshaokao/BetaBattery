"""Pure contract checks for the single-cycle solver diagnostic CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.template import joule_mj1_7d_cycle_diagnostic as module


SOURCE_SHA = "1" * 64
MANIFEST_SHA = "2" * 64
STATE_SHA = "3" * 64
BASE_SHA = "4" * 64
DOMAIN_SHA = "5" * 64


def _contract(*, approved=True):
    return {
        "purpose": "cell_1_coupled_cycle_solver_diagnostic",
        "execution_approved": approved,
        "budget_consumed": False,
        "source_run": "results/source",
        "source_summary": "results/source/summary.json",
        "source_summary_sha256": SOURCE_SHA,
        "source_manifest": "results/source/source_manifest.json",
        "source_manifest_sha256": MANIFEST_SHA,
        "source_state": "results/source/base_m151_state.pkl",
        "source_state_sha256": STATE_SHA,
        "base_pilot_config": "configs/base.json",
        "base_pilot_config_sha256": BASE_SHA,
        "accessible_domain_contract": "configs/domain.json",
        "accessible_domain_contract_sha256": DOMAIN_SHA,
        "source_completed_cycle": 151,
        "cycle_number": 152,
        "case_name": "base",
        "case_design": ["original_solver", "extended_backtracking"],
        "case_max_step_decrease_count": [5, 10],
        "spatial_average_backend": "upstream_5813_backport_for_26.4.3",
        "maximum_m_cycle_attempts": 2,
        "maximum_rpt_discharge_attempts": 0,
        "replace_failed_candidates": False,
    }


def _source_records():
    prior_mode, prior_sha256 = module._load_prior_contract()
    forward = {
        "status": "completed",
        "cell_id": 1,
        "cycle_number": 151,
        "phase": "ageing_cycle",
        "protocol_code": "M",
        "completed_event_count": 6,
        "all_named_events_completed": True,
        "step_results": [{"phase": name, "event_completed": True} for name in (
            "CC1", "CV1", "CC2", "CV2", "discharge_CC", "discharge_CV",
        )],
        "continuation_state_provenance": {
            "cell_id": 1,
            "completed_cycle": 151,
            "completed_event": "m_cycle_complete",
            "protocol_code": "M",
            "state_kind": "pybamm_solution",
            "source": "joule_mj1_7d_forward.run_m_cycle",
        },
    }
    accepted = {
        "cycle_number": 151,
        "status": "completed",
        "accepted_for_continuation": True,
        "forward": forward,
        "dryout_observables": {"physical_state_valid": True},
        "mechanical_lam_increment_mol": 1.2e-4,
        "boundary_update": {
            "accepted": True,
            "state": {
                "accessible_fraction": 0.98,
                "dry_pore_volume_m3": 1e-8,
                "local": {
                    "pore_volume_m3": 4e-6,
                    "jelly_roll_liquid_volume_m3": 4e-6,
                    "reservoir_volume_m3": 0.0,
                    "jelly_roll_lithium_mol": 0.005,
                    "jelly_roll_ec_mol": 0.017,
                    "reservoir_lithium_mol": 0.0,
                    "reservoir_ec_mol": 0.0,
                    "effective_wetted_fraction": 1.0,
                },
                "dry_solid_increment": {
                    "negative_particles_mol": 0.0,
                    "positive_particles_mol": 0.0,
                    "planar_sei_mol": 0.0,
                    "crack_sei_mol": 0.0,
                    "plated_mol": 0.0,
                    "dead_mol": 0.0,
                },
            },
            "solid_transfer": {
                "wetted": {
                    "negative_particles_mol": 0.1,
                    "positive_particles_mol": 0.2,
                    "planar_sei_mol": 0.01,
                    "crack_sei_mol": 0.02,
                    "plated_mol": 0.0,
                    "dead_mol": 0.0,
                },
            },
            "diagnostics": {"old_accessible_fraction": 0.99},
            "source_dfn_end_liquid_lithium_mol": 0.005,
            "target_mixed_liquid_lithium_mol": 0.005,
        },
        "continuation_state": {
            "path": "base_m151_state.pkl",
            "sha256": STATE_SHA,
            "serialization": "cloudpickle_trusted_local_pybamm_last_state",
            "round_trip_verified": True,
            "state_position": "completed_dfn_cycle_before_accepted_boundary_remap",
        },
        "state_handoff_cache": {
            "kind": "physical_state_vector_name_cache",
            "scientific_state_modified": False,
        },
    }
    failed_152 = {
        "cycle_number": 152,
        "status": "cycle_solver_failed",
        "accepted_for_continuation": False,
        "forward": {
            "status": "failed",
            "cycle_number": 152,
            "completed_event_count": 2,
            "all_named_events_completed": False,
            "step_results": [
                {"phase": "CC1", "event_completed": True},
                {"phase": "CV1", "event_completed": True},
                {"phase": "CC2", "event_completed": False, "actual_termination": "IDA_LINESEARCH_FAIL"},
            ],
        },
    }
    attempt = {
        "case_index": 0,
        "case": "base",
        "seven_d_log10": list(prior_mode),
        "status": "cycle_solver_failed",
        "input": {
            "draw_index": 942,
            "posterior_sha256": "6" * 64,
            "observation_sha256": "7" * 64,
            "seven_d_role": "feasibility_seed",
        },
        "cycles": [accepted, failed_152],
    }
    summary = {
        "status": "all_fixed_attempts_terminal",
        "purpose": "cell_1_coupled_domain_bounded_trajectory",
        "response_config_sha256": SOURCE_SHA,
        "base_config_sha256": BASE_SHA,
        "accessible_domain_contract_sha256": DOMAIN_SHA,
        "prior_sha256": prior_sha256,
        "parameter_truth_available": False,
        "posterior_or_identifiability_verdict_emitted": False,
        "attempts": [attempt],
    }
    manifest = {
        "slurm_job_id": 38705,
        "source_sha256": {
            "configs/internal/joule_mj1_7d_plating_scale_0p00001.json": BASE_SHA,
            "configs/internal/joule_mj1_7d_wetted_domain_pilot.json": DOMAIN_SHA,
            "configs/template/joule_mj1_7d_bounded_trajectory.json": SOURCE_SHA,
            "configs/internal/joule_mj1_7d_prior_margins.json": prior_sha256,
        },
    }
    return summary, manifest


def test_unapproved_contract_is_rejected_before_source_or_candidate_work(tmp_path, monkeypatch):
    config_path = tmp_path / "not_approved.json"
    config_path.write_text(json.dumps(_contract(approved=False)))
    monkeypatch.setattr("sys.argv", [
        "joule_mj1_7d_cycle_diagnostic", "--config", str(config_path),
        "--output-dir", str(tmp_path),
    ])
    monkeypatch.setattr(module, "_load_source_files", lambda *args: pytest.fail("source read before approval"))
    monkeypatch.setattr(module, "_candidate", lambda *args, **kwargs: pytest.fail("candidate built before approval"))
    with pytest.raises(ValueError, match="execution_approved"):
        module.main()
    assert not (tmp_path / "summary.json").exists()


def test_contract_rejects_any_scope_that_could_add_rpt_or_retry():
    config = _contract()
    module._validate_contract(config)

    for key, value in (
        ("maximum_rpt_discharge_attempts", 1),
        ("maximum_m_cycle_attempts", 3),
        ("case_design", ["original_solver"]),
        ("case_max_step_decrease_count", [5, 11]),
        ("replace_failed_candidates", True),
        ("cycle_number", 153),
    ):
        invalid = dict(config)
        invalid[key] = value
        with pytest.raises(ValueError):
            module._validate_contract(invalid)


def test_source_anchor_selects_only_accepted_m151_native_state():
    config = _contract()
    summary, manifest = _source_records()
    prior_mode, prior_sha256 = module._load_prior_contract()
    anchor = module._validate_source_records(config, summary, manifest, prior_mode, prior_sha256)
    assert anchor["cycle"]["cycle_number"] == 151
    assert anchor["cycle"]["continuation_state"]["sha256"] == STATE_SHA
    assert anchor["cycle"]["accepted_for_continuation"] is True


def test_source_anchor_rejects_unaccepted_or_unverified_m151():
    config = _contract()
    summary, manifest = _source_records()
    prior_mode, prior_sha256 = module._load_prior_contract()
    selected = summary["attempts"][0]["cycles"][0]
    selected["accepted_for_continuation"] = False
    with pytest.raises(ValueError, match="accepted"):
        module._validate_source_records(config, summary, manifest, prior_mode, prior_sha256)

    summary, manifest = _source_records()
    selected = summary["attempts"][0]["cycles"][0]
    selected["forward"]["all_named_events_completed"] = False
    with pytest.raises(ValueError, match="event"):
        module._validate_source_records(config, summary, manifest, prior_mode, prior_sha256)


def test_source_contract_binds_the_current_prior_hash_and_base_vector():
    config = _contract()
    summary, manifest = _source_records()
    prior_mode, prior_sha256 = module._load_prior_contract()
    manifest["source_sha256"][module.PRIOR_CONFIG] = "8" * 64
    with pytest.raises(ValueError, match="prior SHA"):
        module._validate_source_records(config, summary, manifest, prior_mode, prior_sha256)

    summary, manifest = _source_records()
    base = {
        "purpose": "single_candidate_rpt100_to_m101_solver_feasibility_only",
        "draw_index": 942,
        "seven_d_role": "feasibility_seed",
        "seven_d_log10": list(prior_mode),
    }
    domain = {
        "purpose": "cell_1_accessible_domain_two_cycle_feasibility",
        "cycles": [101, 102],
        "base_pilot_config": config["base_pilot_config"],
        "base_pilot_config_sha256": config["base_pilot_config_sha256"],
    }
    module._validate_domain_contract(config, base, domain, prior_mode)
    base["seven_d_log10"][0] += 0.01
    with pytest.raises(ValueError, match="base candidate"):
        module._validate_domain_contract(config, base, domain, prior_mode)


def test_reconstructed_handoff_uses_accepted_boundary_and_wetted_solid_inventory():
    summary, _ = _source_records()
    accepted = summary["attempts"][0]["cycles"][0]
    boundary, handoff = module._rebuild_boundary_and_handoff(accepted)
    assert boundary.accessible_fraction == 0.98
    assert boundary.dry_pore_volume_m3 == 1e-8
    assert handoff.source_fraction == 0.99
    assert handoff.target_fraction == 0.98
    assert handoff.target_solid_lithium.negative_particles_mol == 0.1
    assert accepted["mechanical_lam_increment_mol"] == pytest.approx(1.2e-4)


def test_diagnostic_boundary_restore_delegates_to_shared_checkpoint_loader(monkeypatch):
    record = {"cycle_number": 151}
    expected = (object(), object())
    seen = []

    def rebuild(selected):
        seen.append(selected)
        return expected

    monkeypatch.setattr(module, "rebuild_boundary_and_handoff", rebuild)
    assert module._rebuild_boundary_and_handoff(record) == expected
    assert seen == [record]


def test_candidate_identity_must_match_the_source_draw_posterior_and_seven_d_vector():
    from types import SimpleNamespace

    summary, _ = _source_records()
    source_attempt = summary["attempts"][0]
    prior_mode, _ = module._load_prior_contract()
    candidate = SimpleNamespace(
        draw_index=942,
        seven_d_log10_values=prior_mode,
        seven_d_role="feasibility_seed",
    )
    base = {"seven_d_log10": list(prior_mode)}
    bundle = {"posterior_sha256": "6" * 64, "observation_sha256": "7" * 64}
    module._validate_candidate(candidate, bundle, base, source_attempt, prior_mode)

    bundle["posterior_sha256"] = "8" * 64
    with pytest.raises(ValueError, match="posterior"):
        module._validate_candidate(candidate, bundle, base, source_attempt, prior_mode)


def test_fixed_cases_are_attempted_once_and_numerical_failure_does_not_replace_or_stop():
    summary = {"attempts": []}
    started = []
    published = []

    def run_case(case, attempt):
        started.append(case["name"])
        if case["name"] == "original_solver":
            return {"status": "cycle_solver_failed", "accepted_for_continuation": False}
        return {"status": "completed_physical_state_valid", "accepted_for_continuation": True}

    exit_code = module._run_fixed_cases(
        summary,
        run_case,
        publish=lambda: published.append([entry["status"] for entry in summary["attempts"]]),
    )
    assert started == ["original_solver", "extended_backtracking"]
    assert [entry["case"] for entry in summary["attempts"]] == started
    assert [entry["status"] for entry in summary["attempts"]] == [
        "cycle_solver_failed", "completed_physical_state_valid",
    ]
    assert exit_code == 0
    assert len(published) >= 4


def test_fixed_cases_keep_program_exceptions_as_nonzero_failure_and_continue():
    summary = {"attempts": []}
    started = []

    def run_case(case, attempt):
        started.append(case["name"])
        if case["name"] == "original_solver":
            raise RuntimeError("diagnostic setup failed")
        return {"status": "cycle_solver_failed", "accepted_for_continuation": False}

    exit_code = module._run_fixed_cases(summary, run_case, publish=lambda: None)
    assert started == ["original_solver", "extended_backtracking"]
    assert exit_code == 1
    assert summary["attempts"][0]["status"] == "failed"
    assert "diagnostic setup failed" in summary["attempts"][0]["exception"]
    assert "traceback" in summary["attempts"][0]


def test_accepted_cycle_ledger_is_journaled_before_checkpoint_save_can_fail(tmp_path, monkeypatch):
    summary = {"attempts": []}
    cycle_record = {
        "cycle_number": 152,
        "status": "completed",
        "accepted_for_continuation": True,
        "boundary_update": {"accepted": True},
        "forward": {"status": "completed", "step_results": [{"phase": "CC1"}]},
    }

    def fail_checkpoint(*args, **kwargs):
        raise OSError("simulated checkpoint write failure")

    monkeypatch.setattr(module, "_save_accepted_response_state", fail_checkpoint)

    def run_case(case, attempt):
        if case["name"] == "original_solver":
            module._record_cycle_before_checkpoint(
                object(), cycle_record, attempt, tmp_path, "original_solver_m152",
            )
        return {"status": "cycle_solver_failed", "accepted_for_continuation": False}

    exit_code = module._run_fixed_cases(summary, run_case, publish=lambda: None)
    assert exit_code == 1
    assert summary["attempts"][0]["status"] == "failed"
    assert summary["attempts"][0]["cycle"] == cycle_record
    assert "simulated checkpoint write failure" in summary["attempts"][0]["exception"]
    assert summary["attempts"][1]["status"] == "cycle_solver_failed"
    assert not list(tmp_path.glob("*_state.pkl"))
