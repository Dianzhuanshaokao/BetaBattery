"""CPU-only checks for the explicit accepted coupled-checkpoint loader."""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from degradation import joule_mj1_checkpoint as module


SHA = lambda payload: hashlib.sha256(payload).hexdigest()
CLOUDPICKLE_STUB = SimpleNamespace(dumps=pickle.dumps, loads=pickle.loads)


def _install_cloudpickle_stub(monkeypatch):
    monkeypatch.setitem(sys.modules, "cloudpickle", CLOUDPICKLE_STUB)


def _forward(
    completed_cycle: int, protocol: str = "M", *, batch_step_count: int = 4,
) -> dict:
    if protocol == "M":
        phases = ["CC1", "CV1", "CC2", "CV2", "discharge_CC", "discharge_CV"]
        event = "m_cycle_complete"
        phase = "ageing_cycle"
    elif protocol == "RPT":
        phases = ["RPT_discharge_CC", "RPT_discharge_CV"]
        event = f"rpt{completed_cycle}_full_discharge_complete"
        phase = "rpt_discharge_conditioning"
    else:
        phases = [f"rpt{completed_cycle}_batch_step_{index}" for index in range(batch_step_count)]
        event = f"rpt{completed_cycle}_batch_complete"
        phase = "rpt_protocol_batch"
    source_protocol = "M" if protocol == "M" else "DMMMM"
    result = {
        "status": "completed",
        "cell_id": 1,
        "cycle_number": completed_cycle,
        "phase": phase,
        "protocol_code": source_protocol,
        "completed_event_count": len(phases),
        "all_named_events_completed": True,
        "step_results": [
            {"phase": phase, "event_completed": True} for phase in phases
        ],
        "continuation_state_provenance": {
            "cell_id": 1,
            "completed_cycle": completed_cycle,
            "completed_event": event,
            "protocol_code": source_protocol,
            "state_kind": "pybamm_solution",
            "source": (
                "joule_mj1_7d_forward.run_m_cycle"
                if protocol == "M"
                else "joule_mj1_7d_forward.run_rpt_batch"
                if protocol == "RPT_BATCH"
                else "joule_mj1_7d_forward.run_rpt_discharge_conditioning"
            ),
            **({"next_m_cycle": {100: 101, 200: 201, 300: 301, 400: 401}.get(completed_cycle)}
               if protocol == "RPT" else {}),
        },
    }
    if protocol == "RPT_BATCH":
        result["continuation_state_provenance"].pop("completed_cycle")
        result["scope"] = "single_rpt_batch"
        result["full_rpt_protocol_complete"] = False
        result["continuation_state_provenance"].update({
            "rpt_cycle": completed_cycle,
            "batch_index": 7,
            "mode_c_rate": 0.1,
            "kind": "pulse_point",
            "reference_id": "cell_1_fresh_first_logged_voltage",
            "source_matched": False,
            "next_m_cycle": None,
        })
    return result


def _accepted_record(
    completed_cycle: int, state_sha: str, protocol: str = "M", *, batch_step_count: int = 4,
) -> dict:
    record = {
        "cycle_number": completed_cycle,
        "status": "completed",
        "accepted_for_continuation": True,
        "forward": _forward(completed_cycle, protocol, batch_step_count=batch_step_count),
        "dryout_observables": {"physical_state_valid": True},
        "whole_cell_lithium_balance_residual_mol": -4e-13,
        "mechanical_lam_increment_mol": 1.2e-4,
        "boundary_update": {
            "accepted": True,
            "state": {
                "accessible_fraction": 0.98,
                "dry_pore_volume_m3": 1e-8,
                "local": {
                    "pore_volume_m3": 4e-6,
                    "jelly_roll_liquid_volume_m3": 4e-6,
                    "reservoir_volume_m3": 1e-7,
                    "jelly_roll_lithium_mol": 0.005,
                    "jelly_roll_ec_mol": 0.017,
                    "reservoir_lithium_mol": 2e-5,
                    "reservoir_ec_mol": 4e-5,
                    "effective_wetted_fraction": 1.0,
                },
                "dry_solid_increment": {
                    "negative_particles_mol": 0.01,
                    "positive_particles_mol": 0.02,
                    "planar_sei_mol": 0.003,
                    "crack_sei_mol": 0.004,
                    "plated_mol": 0.005,
                    "dead_mol": 0.006,
                },
            },
            "solid_transfer": {
                "wetted": {
                    "negative_particles_mol": 0.1,
                    "positive_particles_mol": 0.2,
                    "planar_sei_mol": 0.01,
                    "crack_sei_mol": 0.02,
                    "plated_mol": 0.03,
                    "dead_mol": 0.04,
                },
            },
            "diagnostics": {"old_accessible_fraction": 0.99},
            "source_dfn_end_liquid_lithium_mol": 0.0051,
            "target_mixed_liquid_lithium_mol": 0.005,
        },
        "continuation_state": {
            "path": "accepted_state.pkl",
            "sha256": state_sha,
            "serialization": "cloudpickle_trusted_local_pybamm_last_state",
            "round_trip_verified": True,
            "state_position": "completed_dfn_cycle_before_accepted_boundary_remap",
        },
        "state_handoff_cache": {"scientific_state_modified": False},
    }
    if protocol == "RPT_BATCH":
        forward = record["forward"]
        phases = [step["phase"] for step in forward["step_results"]]
        batch = {
            "batch_index": 7,
            "mode_c_rate": 0.1,
            "kind": "pulse_point",
            "reference_id": "cell_1_fresh_first_logged_voltage",
            "steps": [
                {
                    "phase": phase,
                    "termination_kind": "duration" if index else "event",
                    **({"duration_s": 10.0} if index else {}),
                }
                for index, phase in enumerate(phases)
            ],
        }
        record.update({
            "scope": "single_rpt_batch",
            "full_rpt_protocol_complete": False,
            "batch": batch,
        })
        forward.update({
            "scope": "single_rpt_batch",
            "full_rpt_protocol_complete": False,
            "batch": batch,
        })
    return record


def _checkpoint_files(
    tmp_path: Path,
    *,
    completed_cycle: int = 151,
    case_name: str = "base",
    protocol: str = "M",
    shape: str = "cycles",
    batch_step_count: int = 4,
):
    project = tmp_path / "project"
    source_run = project / "results" / "source_run"
    source_run.mkdir(parents=True)
    native = SimpleNamespace(all_ys=[np.array([[1.0, 2.0], [3.0, 4.0]])])
    state_bytes = pickle.dumps(native)
    state_sha = SHA(state_bytes)
    state_path = source_run / "accepted_state.pkl"
    state_path.write_bytes(state_bytes)
    record = _accepted_record(
        completed_cycle, state_sha, protocol, batch_step_count=batch_step_count,
    )
    # This terminal failure must not obscure the explicitly selected accepted
    # M151 anchor in the old 38705 summary.
    failed = {
        "cycle_number": 152,
        "status": "cycle_solver_failed",
        "accepted_for_continuation": False,
        "continuation_state": None,
    }
    attempt = {"case": case_name}
    if shape == "cycles":
        attempt["cycles"] = [record, failed]
    else:
        attempt["cycle"] = record
    summary = {
        "status": "all_fixed_attempts_terminal",
        "attempts": [attempt],
    }
    summary_path = source_run / "summary.json"
    summary_bytes = json.dumps(summary).encode()
    summary_path.write_bytes(summary_bytes)
    # The manifest can describe older wrapper source. Checkpoint identity is
    # bound to the explicit artifact hashes, not every historical code hash.
    manifest = {
        "git_head": "old-source-commit",
        "slurm_job_id": 38705 if completed_cycle == 151 else 38708,
        "source_sha256": {"scripts/old_wrapper.py": "f" * 64},
        "input_artifact_sha256": {},
    }
    manifest_path = source_run / "source_manifest.json"
    manifest_bytes = json.dumps(manifest).encode()
    manifest_path.write_bytes(manifest_bytes)
    return {
        "project_root": project,
        "source_run": "results/source_run",
        "source_summary": "results/source_run/summary.json",
        "source_manifest": "results/source_run/source_manifest.json",
        "source_state": "results/source_run/accepted_state.pkl",
        "source_summary_sha256": SHA(summary_bytes),
        "source_manifest_sha256": SHA(manifest_bytes),
        "source_state_sha256": state_sha,
        "case_name": case_name,
        "completed_cycle": completed_cycle,
        "amount_tolerance_mol": 2e-9,
    }


def _install_cache_stub(monkeypatch):
    calls = []

    def cache(state):
        calls.append(state)
        return {
            "kind": "physical_state_vector_name_cache",
            "scientific_state_modified": False,
        }

    monkeypatch.setattr(module, "cache_physical_state", cache)
    return calls


def test_rpt_batch_selection_requires_an_explicit_index_when_cycle_repeats():
    records = [{"cycle_number": 200, "batch": {"batch_index": i}} for i in (0, 1)]
    summary = {"attempts": [{"case": "base", "cycles": records}]}
    with pytest.raises(ValueError, match="exactly one"):
        module._select_record(summary, "base", 200)
    _, record = module._select_record(summary, "base", 200, batch_index=1)
    assert record is records[1]
    with pytest.raises(ValueError, match="exactly one"):
        module._select_record(summary, "base", 200, batch_index=2)


def test_loads_explicit_accepted_cycle_from_38705_cycles_list(tmp_path, monkeypatch):
    inputs = _checkpoint_files(tmp_path)
    _install_cloudpickle_stub(monkeypatch)
    calls = _install_cache_stub(monkeypatch)

    checkpoint = module.load_coupled_checkpoint(**inputs)

    assert checkpoint.record["cycle_number"] == 151
    assert checkpoint.attempt["case"] == "base"
    assert checkpoint.boundary.accessible_fraction == 0.98
    assert checkpoint.boundary.dry_solid_increment.dead_mol == 0.006
    assert checkpoint.handoff.source_fraction == 0.99
    assert checkpoint.handoff.target_fraction == 0.98
    assert checkpoint.handoff.target_solid_lithium.dead_mol == 0.04
    assert checkpoint.mechanical_lam_increment_mol == pytest.approx(1.2e-4)
    assert checkpoint.provenance["protocol_code"] == "M"
    assert checkpoint.native_state_position == "saved_native_before_boundary_remap"
    assert checkpoint.source_metadata["source_git_head"] == "old-source-commit"
    assert checkpoint.source_metadata["source_case"] == "base"
    assert checkpoint.source_metadata["source_cycle"] == 151
    assert checkpoint.source_metadata["source_manifest_role"] == "source_run_manifest"
    assert len(calls) == 1
    assert np.isfinite(calls[0].all_ys[-1]).all()


def test_loads_explicit_accepted_cycle_from_38708_single_cycle_field(tmp_path, monkeypatch):
    inputs = _checkpoint_files(
        tmp_path,
        completed_cycle=152,
        case_name="original_solver",
        shape="cycle",
    )
    _install_cloudpickle_stub(monkeypatch)
    _install_cache_stub(monkeypatch)

    checkpoint = module.load_coupled_checkpoint(**inputs)

    assert checkpoint.record["cycle_number"] == 152
    assert checkpoint.source_metadata["source_case"] == "original_solver"
    assert checkpoint.source_metadata["source_cycle"] == 152


def test_accepts_two_named_rpt_events_and_preserves_rpt_provenance(tmp_path, monkeypatch):
    inputs = _checkpoint_files(
        tmp_path,
        completed_cycle=500,
        case_name="base",
        protocol="RPT",
    )
    _install_cloudpickle_stub(monkeypatch)
    _install_cache_stub(monkeypatch)

    checkpoint = module.load_coupled_checkpoint(**inputs)

    assert checkpoint.provenance["protocol_code"] == "DMMMM"
    assert checkpoint.provenance["completed_event"] == "rpt500_full_discharge_complete"
    assert checkpoint.provenance["next_m_cycle"] is None
    assert checkpoint.source_metadata["full_rpt_protocol_complete"] is False
    assert checkpoint.source_metadata["rpt_checkpoint_scope"] == "single_mode_technical_state"


@pytest.mark.parametrize("batch_step_count", [2, 4])
def test_loads_accepted_rpt_batch_as_nonfinal_technical_checkpoint(
    tmp_path, monkeypatch, batch_step_count,
):
    inputs = _checkpoint_files(
        tmp_path,
        completed_cycle=200,
        case_name="base_rpt_batch",
        protocol="RPT_BATCH",
        batch_step_count=batch_step_count,
    )
    _install_cloudpickle_stub(monkeypatch)
    _install_cache_stub(monkeypatch)

    checkpoint = module.load_coupled_checkpoint(**inputs)

    assert len(checkpoint.record["batch"]["steps"]) == batch_step_count
    assert checkpoint.provenance["completed_event"] == "rpt200_batch_complete"
    assert checkpoint.provenance["batch_index"] == 7
    assert checkpoint.provenance["mode_c_rate"] == 0.1
    assert checkpoint.provenance["kind"] == "pulse_point"
    assert checkpoint.provenance["reference_id"] == "cell_1_fresh_first_logged_voltage"
    assert checkpoint.provenance["next_m_cycle"] is None
    assert checkpoint.source_metadata["full_rpt_protocol_complete"] is False
    assert checkpoint.source_metadata["rpt_checkpoint_scope"] == "protocol_batch"


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda record: record["batch"]["steps"][0].update(phase="wrong_phase"), "batch steps"),
        (lambda record: record["forward"]["step_results"][0].update(event_completed=False), "event"),
        (lambda record: record["forward"]["continuation_state_provenance"].update(next_m_cycle=201), "next_m_cycle"),
        (lambda record: record.update(full_rpt_protocol_complete=True), "full_rpt_protocol_complete"),
    ],
)
def test_rejects_rpt_batch_as_resumable_without_parent_event_and_batch_evidence(
    tmp_path, monkeypatch, mutation, message,
):
    inputs = _checkpoint_files(
        tmp_path,
        completed_cycle=200,
        case_name="base_rpt_batch",
        protocol="RPT_BATCH",
        batch_step_count=4,
    )
    summary_path = inputs["project_root"] / inputs["source_summary"]
    summary = json.loads(summary_path.read_text())
    mutation(summary["attempts"][0]["cycles"][0])
    summary_bytes = json.dumps(summary).encode()
    summary_path.write_bytes(summary_bytes)
    inputs["source_summary_sha256"] = SHA(summary_bytes)
    _install_cloudpickle_stub(monkeypatch)
    _install_cache_stub(monkeypatch)
    monkeypatch.setattr(CLOUDPICKLE_STUB, "loads", lambda *_: pytest.fail("unpickled invalid RPT batch"))

    with pytest.raises(ValueError, match=message):
        module.load_coupled_checkpoint(**inputs)


def test_old_rpt_two_event_record_with_next_m_cycle_claim_is_rejected(tmp_path, monkeypatch):
    inputs = _checkpoint_files(
        tmp_path,
        completed_cycle=100,
        case_name="legacy_rpt100",
        protocol="RPT",
    )
    summary_path = inputs["project_root"] / inputs["source_summary"]
    summary = json.loads(summary_path.read_text())
    summary["attempts"][0]["cycles"][0]["forward"][
        "continuation_state_provenance"
    ]["next_m_cycle"] = 101
    summary_bytes = json.dumps(summary).encode()
    summary_path.write_bytes(summary_bytes)
    inputs["source_summary_sha256"] = SHA(summary_bytes)
    _install_cloudpickle_stub(monkeypatch)
    _install_cache_stub(monkeypatch)
    monkeypatch.setattr(CLOUDPICKLE_STUB, "loads", lambda *_: pytest.fail("unpickled invalid legacy RPT state"))

    with pytest.raises(ValueError, match="next_m_cycle"):
        module.load_coupled_checkpoint(**inputs)


def test_failed_m152_record_is_not_selected_as_a_checkpoint(tmp_path, monkeypatch):
    inputs = _checkpoint_files(tmp_path)
    inputs["completed_cycle"] = 152
    _install_cloudpickle_stub(monkeypatch)
    _install_cache_stub(monkeypatch)
    monkeypatch.setattr(CLOUDPICKLE_STUB, "loads", lambda *_: pytest.fail("unpickled failed cycle"))

    with pytest.raises(ValueError, match="completed and accepted"):
        module.load_coupled_checkpoint(**inputs)


def test_missing_explicit_state_is_not_replaced_by_a_discovered_checkpoint(tmp_path, monkeypatch):
    inputs = _checkpoint_files(tmp_path)
    inputs["source_state"] = "results/source_run/other_state.pkl"
    _install_cloudpickle_stub(monkeypatch)
    _install_cache_stub(monkeypatch)
    monkeypatch.setattr(CLOUDPICKLE_STUB, "loads", lambda *_: pytest.fail("unpickled a discovered state"))

    with pytest.raises(ValueError, match="source_state does not resolve"):
        module.load_coupled_checkpoint(**inputs)


@pytest.mark.parametrize(
    ("protocol", "cycle", "mutation", "message"),
    [
        ("M", 100, lambda record: None, "outside the registered cycle range"),
        ("RPT", 150, lambda record: None, "outside the registered discharge cycles"),
        ("RPT", 500, lambda record: record["forward"].update(protocol_code="RPT"), "protocol"),
        ("RPT", 500, lambda record: record["forward"]["continuation_state_provenance"].update(next_m_cycle=501), "provenance"),
        ("RPT", 500, lambda record: record["forward"]["continuation_state_provenance"].update(cell_id=2), "provenance"),
        ("RPT", 500, lambda record: record["forward"]["continuation_state_provenance"].update(source="   "), "provenance"),
    ],
)
def test_rejects_checkpoint_outside_registered_protocol_identity(
    tmp_path, monkeypatch, protocol, cycle, mutation, message,
):
    inputs = _checkpoint_files(
        tmp_path,
        completed_cycle=cycle,
        protocol=protocol,
    )
    summary_path = inputs["project_root"] / inputs["source_summary"]
    summary = json.loads(summary_path.read_text())
    selected = summary["attempts"][0]["cycles"][0]
    mutation(selected)
    summary_bytes = json.dumps(summary).encode()
    summary_path.write_bytes(summary_bytes)
    inputs["source_summary_sha256"] = SHA(summary_bytes)
    _install_cloudpickle_stub(monkeypatch)
    _install_cache_stub(monkeypatch)
    monkeypatch.setattr(CLOUDPICKLE_STUB, "loads", lambda *_: pytest.fail("unpickled invalid protocol"))

    with pytest.raises(ValueError, match=message):
        module.load_coupled_checkpoint(**inputs)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda record: record.update(accepted_for_continuation=False), "accepted"),
        (lambda record: record["dryout_observables"].update(physical_state_valid=False), "physical"),
        (lambda record: record["boundary_update"].update(accepted=False), "boundary"),
        (lambda record: record.update(whole_cell_lithium_balance_residual_mol=2e-8), "lithium"),
        (lambda record: record.update(whole_cell_lithium_balance_residual_mol=float("nan")), "lithium"),
        (lambda record: record["forward"].update(all_named_events_completed=False), "event"),
        (lambda record: record["continuation_state"].update(round_trip_verified=False), "round-trip"),
        (lambda record: record["continuation_state"].update(state_position="after_boundary_remap"), "position"),
        (lambda record: record["state_handoff_cache"].update(scientific_state_modified=True), "preserve"),
    ],
)
def test_rejects_unaccepted_or_unverified_record_before_unpickle(
    tmp_path, monkeypatch, mutation, message,
):
    inputs = _checkpoint_files(tmp_path)
    summary_path = inputs["project_root"] / inputs["source_summary"]
    summary = json.loads(summary_path.read_text())
    mutation(summary["attempts"][0]["cycles"][0])
    summary_bytes = json.dumps(summary, allow_nan=True).encode()
    summary_path.write_bytes(summary_bytes)
    inputs["source_summary_sha256"] = SHA(summary_bytes)
    _install_cloudpickle_stub(monkeypatch)
    _install_cache_stub(monkeypatch)
    monkeypatch.setattr(CLOUDPICKLE_STUB, "loads", lambda *_: pytest.fail("unpickled before validation"))

    with pytest.raises(ValueError, match=message):
        module.load_coupled_checkpoint(**inputs)


def test_rejects_path_escape_and_artifact_hash_mismatch_before_unpickle(tmp_path, monkeypatch):
    inputs = _checkpoint_files(tmp_path)
    _install_cloudpickle_stub(monkeypatch)
    _install_cache_stub(monkeypatch)
    monkeypatch.setattr(CLOUDPICKLE_STUB, "loads", lambda *_: pytest.fail("unpickled before path/hash checks"))
    (inputs["project_root"] / "results" / "outside.pkl").write_bytes(b"outside source run")
    escaped = dict(inputs, source_state="results/outside.pkl")
    with pytest.raises(ValueError, match="inside source_run"):
        module.load_coupled_checkpoint(**escaped)

    altered = dict(inputs, source_manifest_sha256="0" * 64)
    with pytest.raises(ValueError, match="SHA"):
        module.load_coupled_checkpoint(**altered)


def test_cache_must_leave_native_y_finite_and_unchanged(tmp_path, monkeypatch):
    inputs = _checkpoint_files(tmp_path)
    _install_cloudpickle_stub(monkeypatch)

    def corrupt(state):
        state.all_ys[-1][0, 0] += 1
        return {"scientific_state_modified": False}

    monkeypatch.setattr(module, "cache_physical_state", corrupt)
    with pytest.raises(ValueError, match="changed"):
        module.load_coupled_checkpoint(**inputs)
