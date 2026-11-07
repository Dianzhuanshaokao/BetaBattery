"""CPU-only checks for the explicit accepted coupled-checkpoint loader."""

from __future__ import annotations

import hashlib
import json
import pickle
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from degradation import joule_mj1_checkpoint as module
from degradation.joule_mj1_protocol import (
    FRESH_RPT_REFERENCE_COLUMNS_ZERO_BASED,
    FRESH_RPT_REFERENCE_RELATIVE_PATH,
)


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


def _direct_rpt100_batch_wrapper_files(tmp_path: Path):
    project = tmp_path / "project"
    source_run = project / "results" / "source_run"
    wrapper_dir = source_run / "candidate_05"
    wrapper_dir.mkdir(parents=True)
    native = SimpleNamespace(all_ys=[np.array([[1.0, 2.0], [3.0, 4.0]])])
    state_bytes = pickle.dumps(native)
    state_sha = SHA(state_bytes)
    state_path = wrapper_dir / "rpt100_batch_08_state.pkl"
    state_path.write_bytes(state_bytes)

    case_name = "rpt100_batch_08"
    record = _accepted_record(
        100, state_sha, "RPT_BATCH", batch_step_count=2,
    )
    record["continuation_state"]["path"] = state_path.name
    record["batch"]["batch_index"] = 8
    record["forward"]["continuation_state_provenance"]["batch_index"] = 8
    wrapper = {
        "kind": "accepted_rpt100_batch",
        "name": case_name,
        "record": record,
    }
    summary_path = wrapper_dir / f"{case_name}.json"
    summary_bytes = json.dumps(wrapper).encode()
    summary_path.write_bytes(summary_bytes)

    # This producer manifest intentionally lacks job_id. The outer diagnostic
    # binds the actual job/candidate identity separately.
    manifest = {"purpose": "fake accepted RPT100 batch"}
    manifest_path = source_run / "source_manifest.json"
    manifest_bytes = json.dumps(manifest).encode()
    manifest_path.write_bytes(manifest_bytes)
    return {
        "project_root": project,
        "source_run": "results/source_run",
        "source_summary": "results/source_run/candidate_05/rpt100_batch_08.json",
        "source_manifest": "results/source_run/source_manifest.json",
        "source_state": "results/source_run/candidate_05/rpt100_batch_08_state.pkl",
        "source_summary_sha256": SHA(summary_bytes),
        "source_manifest_sha256": SHA(manifest_bytes),
        "source_state_sha256": state_sha,
        "case_name": case_name,
        "completed_cycle": 100,
        "amount_tolerance_mol": 2e-9,
        "batch_index": 8,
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


def test_selects_direct_accepted_rpt100_batch_wrapper_by_explicit_case_and_index():
    state_sha = "a" * 64
    record = _accepted_record(100, state_sha, "RPT_BATCH", batch_step_count=2)
    record["batch"]["batch_index"] = 8
    record["forward"]["continuation_state_provenance"]["batch_index"] = 8
    summary = {
        "kind": "accepted_rpt100_batch",
        "name": "rpt100_batch_08",
        "record": record,
    }

    attempt, selected = module._select_record(
        summary, "rpt100_batch_08", 100, batch_index=8,
    )

    assert attempt["case"] == "rpt100_batch_08"
    assert selected is record


@pytest.mark.parametrize(
    ("wrapper_kind", "record_cycle", "requested_cycle"),
    [
        ("accepted_rpt100_batch", 100, 200),
        ("accepted_rpt200_batch", 200, 100),
        ("accepted_rpt500_batch", 500, 200),
    ],
)
def test_direct_rpt_batch_wrapper_kind_must_match_requested_cycle(
    wrapper_kind, record_cycle, requested_cycle,
):
    record = _accepted_record(record_cycle, "a" * 64, "RPT_BATCH", batch_step_count=2)
    summary = {
        "kind": wrapper_kind,
        "name": f"rpt{record_cycle}_batch_08",
        "record": record,
    }

    with pytest.raises(ValueError, match="wrapper kind must match its completed cycle"):
        module._select_record(
            summary, summary["name"], requested_cycle, batch_index=8,
        )


def test_loads_direct_rpt100_batch_state_relative_to_wrapper_parent(
    tmp_path, monkeypatch,
):
    inputs = _direct_rpt100_batch_wrapper_files(tmp_path)
    _install_cloudpickle_stub(monkeypatch)
    _install_cache_stub(monkeypatch)

    checkpoint = module.load_coupled_checkpoint(**inputs)

    assert checkpoint.record["cycle_number"] == 100
    assert checkpoint.record["batch"]["batch_index"] == 8
    assert checkpoint.source_metadata["source_case"] == "rpt100_batch_08"
    assert checkpoint.source_metadata["source_cycle"] == 100
    assert checkpoint.source_metadata["source_batch_index"] == 8
    assert checkpoint.source_metadata["full_rpt_protocol_complete"] is False
    assert checkpoint.source_metadata["rpt_checkpoint_scope"] == "protocol_batch"
    assert checkpoint.provenance["next_m_cycle"] is None
    assert checkpoint.source_metadata["source_manifest_job_id_present"] is False
    assert checkpoint.source_metadata["source_manifest_job_id"] is None


def test_loads_direct_rpt500_batch_as_partial_checkpoint_without_m_qualification(tmp_path, monkeypatch):
    inputs = _direct_rpt100_batch_wrapper_files(tmp_path)
    project = inputs["project_root"]
    old_summary = project / inputs["source_summary"]
    old_state = project / inputs["source_state"]
    state_path = old_state.with_name("rpt500_batch_17_state.pkl")
    old_state.rename(state_path)
    record = _accepted_record(500, inputs["source_state_sha256"], "RPT_BATCH", batch_step_count=2)
    record["continuation_state"]["path"] = state_path.name
    record["batch"]["batch_index"] = 17
    record["forward"]["continuation_state_provenance"]["batch_index"] = 17
    summary_path = old_summary.with_name("rpt500_batch_17.json")
    summary_bytes = json.dumps({
        "kind": "accepted_rpt500_batch", "name": "rpt500_batch_17", "record": record,
    }).encode()
    summary_path.write_bytes(summary_bytes)
    inputs.update(
        source_summary=summary_path.relative_to(project).as_posix(),
        source_summary_sha256=SHA(summary_bytes),
        source_state=state_path.relative_to(project).as_posix(),
        case_name="rpt500_batch_17", completed_cycle=500, batch_index=17,
    )
    _install_cloudpickle_stub(monkeypatch)
    _install_cache_stub(monkeypatch)

    checkpoint = module.load_coupled_checkpoint(**inputs)

    assert checkpoint.record["cycle_number"] == 500
    assert checkpoint.source_metadata["source_batch_index"] == 17
    assert checkpoint.source_metadata["full_rpt_protocol_complete"] is False
    assert checkpoint.provenance["next_m_cycle"] is None


def test_m_cycle_start_rejects_direct_rpt100_batch_provenance():
    from degradation.joule_mj1_7d_forward import _m_cycle_start_provenance

    partial_rpt100_batch = {
        "cell_id": 1,
        "completed_cycle": 100,
        "completed_event": "rpt100_batch_complete",
        "protocol_code": "DMMMM",
        "state_kind": "pybamm_solution",
        "source": "accepted RPT100 batch 8",
        "full_rpt_protocol_complete": False,
        "completed_mode_rates": [0.1],
        "next_m_cycle": None,
        "scope": "protocol_batch",
    }

    with pytest.raises(ValueError, match="completed two-mode RPT"):
        _m_cycle_start_provenance(partial_rpt100_batch, 101)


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


TAIL_REFERENCE = "cell_1_fresh_first_logged_voltage"
TAIL_CONFIG_SHA = "a" * 64
TAIL_POSTERIOR_SHA = "b" * 64
TAIL_OBSERVATION_SHA = "c" * 64
TAIL_RECIPE_SHA = "d" * 64


def _tail_solver_provenance():
    options = {
        "print_stats": False,
        "compile": False,
        "jacobian": "sparse",
        "preconditioner": "BBDP",
        "precon_half_bandwidth": 5,
        "precon_half_bandwidth_keep": 5,
        "num_threads": 1,
        "num_solvers": 1,
        "linear_solver": "SUNLinSol_KLU",
        "linsol_max_iterations": 5,
        "epsilon_linear_tolerance": 0.05,
        "increment_factor": 1.0,
        "linear_solution_scaling": True,
        "silence_sundials_errors": False,
        "max_order_bdf": 5,
        "max_num_steps": 100000,
        "dt_init": 0.0,
        "dt_min": 0.0,
        "dt_max": 0.0,
        "max_error_test_failures": 10,
        "max_nonlinear_iterations": 40,
        "max_convergence_failures": 100,
        "nonlinear_convergence_coefficient": 0.33,
        "suppress_algebraic_error": False,
        "hermite_interpolation": True,
        "hermite_reduction_factor": 1.0,
        "nonlinear_convergence_coefficient_ic": 0.0033,
        "max_num_steps_ic": 50,
        "max_num_jacobians_ic": 40,
        "max_num_iterations_ic": 100,
        "max_linesearch_backtracks_ic": 100,
        "linesearch_off_ic": False,
        "init_all_y_ic": False,
        "calc_ic": True,
        "num_steps_no_progress": 0,
        "t_no_progress": 0.0,
    }
    assert len(options) == 36
    return {
        "kind": "IDAKLUSolver",
        "rtol": 1e-7,
        "atol": 1e-12,
        "versions": {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"},
        "effective_options": options,
    }


def _tail_batches_and_records(state_sha):
    shapes = [
        (0.1, "full_discharge", None, [
            "rpt100_0p1c_full_discharge_cc_00",
            "rpt100_0p1c_full_discharge_cv_01",
        ]),
    ]
    for soc_index in range(17):
        prefix = f"rpt100_0p5c_soc_{soc_index:02d}"
        shapes.append((0.5, "pulse_point", soc_index, [
            f"{prefix}_charge_to_reference_voltage",
            f"{prefix}_rest1",
            f"{prefix}_pulse_2c_discharge",
            f"{prefix}_rest2",
        ]))
    shapes.extend([
        (0.5, "full_charge", None, [
            "rpt100_0p5c_full_charge_cc_00",
            "rpt100_0p5c_full_charge_cv_01",
        ]),
        (0.5, "full_discharge", None, [
            "rpt100_0p5c_full_discharge_cc_00",
            "rpt100_0p5c_full_discharge_cv_01",
        ]),
    ])
    assert len(shapes) == 20
    assert sum(len(shape[3]) for shape in shapes) == 74

    records = []
    audits = []
    for batch_index, (mode, kind, soc_index, phases) in enumerate(shapes):
        batch = {
            "rpt_cycle": 100,
            "batch_index": batch_index,
            "mode_c_rate": mode,
            "kind": kind,
            "soc_index": soc_index,
            "nominal_soc_target_pct": None if soc_index is None else 40.0 + 2.5 * soc_index,
            "reference_id": TAIL_REFERENCE,
            "steps": [{"phase": phase} for phase in phases],
        }
        batch_provenance = {
            "cell_id": 1,
            "rpt_cycle": 100,
            "completed_event": "rpt100_batch_complete",
            "protocol_code": "DMMMM",
            "state_kind": "pybamm_solution",
            "source": "joule_mj1_7d_forward.run_rpt_batch",
            "scope": "single_rpt_batch",
            "full_rpt_protocol_complete": False,
            "batch_index": batch_index,
            "mode_c_rate": mode,
            "kind": kind,
            "reference_id": TAIL_REFERENCE,
            "source_matched": False,
            "next_m_cycle": None,
        }
        starting_provenance = (
            {
                "cell_id": 1,
                "rpt_cycle": 100,
                "completed_event": "rpt100_effective_full_charge_state",
                "state_kind": "parameter_values_initial_conditions",
                "state_semantics": "rpt100_effective_state_plus_explicit_7d_degradation_initial_conditions",
                "complete_7d_initial_conditions": True,
                "source": "SHA-bound fixed RPT100 candidate",
            }
            if batch_index == 0
            else records[-1]["forward"]["continuation_state_provenance"]
        )
        step_results = []
        batch_audits = []
        for step_index, phase in enumerate(phases):
            step_results.append({"phase": phase, "event_completed": True})
            is_cv = phase.endswith("_cv_01")
            state_count = 181 if is_cv else 180
            audit = {
                "run_key": "rpt100_parameter_anchor" if batch_index == 0 else f"rpt100_batch_{batch_index}",
                "step_index": step_index,
                "phase": phase,
                "state_count": state_count,
                "rhs_count": 152,
                "alg_count": state_count - 152,
                "state_indices": [152, 153, 154, 155, 156],
                "variable_name": "Total negative electrode interfacial current density variable [A.m-2]",
                "variable_aliases": [{"class": "Variable", "ranges": [[152, 157]], "scale": 1.0, "reference": 0.0}],
                "scale": 1.0,
                "reference": 0.0,
                "cv_current_variable_name": "Current variable [A]",
                "cv_current_state_indices": [180] if is_cv else [],
                "cv_current_variable_aliases": [{"class": "Variable", "ranges": [[180, 181]]}] if is_cv else [],
                "negative_jtot_atol_allow_cv": True,
                "base_atol": 1e-12,
                "negative_jtot_atol_a_m2": 1e-10,
                "unchanged_count": state_count - 5,
                "cv_current_atol_values": [1e-12] if is_cv else [],
                "applied_before_solver_setup": True,
                "model_atol_values_at_state_indices": [1e-10] * 5,
            }
            audits.append(audit)
            batch_audits.append(audit)

        record = {
            "cycle_number": 100,
            "rpt_cycle": 100,
            "status": "completed",
            "accepted_for_continuation": True,
            "scope": "single_rpt_batch",
            "full_rpt_protocol_complete": False,
            "batch": batch,
            "forward": {
                "status": "completed",
                "cell_id": 1,
                "cycle_number": 100,
                "phase": "rpt_protocol_batch",
                "protocol_code": "DMMMM",
                "scope": "single_rpt_batch",
                "full_rpt_protocol_complete": False,
                "batch": batch,
                "completed_event_count": len(phases),
                "all_named_events_completed": True,
                "step_results": step_results,
                "starting_state_provenance": starting_provenance,
                "continuation_state_provenance": batch_provenance,
            },
            "dryout_observables": {"physical_state_valid": True},
            "whole_cell_lithium_balance_residual_mol": 1e-12,
            "mechanical_lam_increment_mol": 1.2e-6,
            "negative_jtot_atol_audit": batch_audits,
            "handoff": {
                "source_fraction": 0.99,
                "target_fraction": 0.98,
                "source_liquid_lithium_mol": 0.0051,
                "target_liquid_lithium_mol": 0.005,
                "target_pore_volume_m3": 4e-6,
                "target_solid_lithium": {
                    "negative_particles_mol": 0.1,
                    "positive_particles_mol": 0.2,
                    "planar_sei_mol": 0.01,
                    "crack_sei_mol": 0.02,
                    "plated_mol": 0.03,
                    "dead_mol": 0.04,
                },
            },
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
                "diagnostics": {
                    "old_accessible_fraction": 0.99,
                    "solid_displacement_pore_residual_m3": 0.0,
                },
                "external_batch": {"volume_tolerance_m3": 1e-11},
                "source_dfn_end_liquid_lithium_mol": 0.0051,
                "target_mixed_liquid_lithium_mol": 0.005,
            },
            "continuation_state": {
                "path": f"rpt100_batch_{batch_index}_state.pkl",
                "sha256": state_sha,
                "serialization": "cloudpickle_trusted_local_pybamm_last_state",
                "round_trip_verified": True,
                "state_position": "completed_dfn_cycle_before_accepted_boundary_remap",
            },
            "state_handoff_cache": {"scientific_state_modified": False},
        }
        records.append(record)
    return records, audits


def _completed_rpt_tail_files(tmp_path: Path, *, native_state_rows: int = 181):
    project = tmp_path / "project"
    source_run_path = project / "results" / "rpt_tail"
    source_run_path.mkdir(parents=True)
    native = SimpleNamespace(all_ys=[
        np.arange(native_state_rows * 2, dtype=np.float64).reshape(native_state_rows, 2)
    ])
    state_bytes = pickle.dumps(native)
    state_sha = SHA(state_bytes)
    records, audits = _tail_batches_and_records(state_sha)
    state_path = source_run_path / "rpt100_batch_19_state.pkl"
    state_path.write_bytes(state_bytes)

    aggregate_provenance = {
        "cell_id": 1,
        "completed_cycle": 100,
        "rpt_cycle": 100,
        "completed_event": "rpt100_two_mode_protocol_complete",
        "full_rpt_protocol_complete": True,
        "completed_mode_rates": [0.1, 0.5],
        "next_m_cycle": 101,
        "state_kind": "pybamm_solution",
        "protocol_code": "DMMMM",
        "reference_id": TAIL_REFERENCE,
        "source_matched": False,
        "expected_step_count": 74,
        "completed_step_count": 74,
        "expected_batch_count": 20,
        "completed_batch_count": 20,
        "conditioned_prefix_not_simulated": True,
        "scope": "conditioned_rpt100_tail",
        "source": "joule_mj1_rpt.run_cell_1_nominal_rpt",
    }
    rpt_protocol = {
        "cell_id": 1,
        "rpt_cycle": 100,
        "reference_id": TAIL_REFERENCE,
        "status": "completed",
        "source_matched": False,
        "full_rpt_protocol_complete": True,
        "controller_stop_event_verified": False,
        "source_sample_time_alignment_verified": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "anchor_at_0p1c_discharge": True,
        "accepted_batch_count": 20,
        "completed_step_count": 74,
        "continuation_state_provenance": aggregate_provenance,
        "batches": records,
        "negative_jtot_atol_a_m2": 1e-10,
        "base_atol": 1e-12,
        "negative_jtot_atol_audit": audits,
    }
    attempt = {"case": "positive_current_candidate", "cycles": records, "rpt_protocol": rpt_protocol}
    summary = {
        "purpose": "cell_1_positive_current_rpt100_tail",
        "mode": "positive_current_tail",
        "status": "completed_rpt100_tail",
        "rpt_protocol_attempts": 1,
        "accepted_rpt_batches": 20,
        "completed_rpt_steps": 74,
        "m_cycle_attempts": 0,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "source_matched": False,
        "conditioned_prefix_not_simulated": True,
        "full_rpt_protocol_complete": True,
        "full_144_step_replay_complete": False,
        "completion_scope": "conditioned_rpt100_tail",
        "rpt100_tail_complete": True,
        "eligible_next_m": True,
        "m_execution_authorized": False,
        "negative_jtot_atol_a_m2": 1e-10,
        "base_atol": 1e-12,
        "negative_jtot_atol_audit": audits,
        "attempts": [attempt],
    }
    solver = _tail_solver_provenance()
    manifest = {
        "purpose": "cell_1_positive_current_rpt100_tail",
        "slurm_job_id": "39640",
        "config_sha256": TAIL_CONFIG_SHA,
        "tail_contract_sha256": TAIL_CONFIG_SHA,
        "posterior_sha256": TAIL_POSTERIOR_SHA,
        "observation_sha256": TAIL_OBSERVATION_SHA,
        "solver_recipe_sha256": TAIL_RECIPE_SHA,
        "solver_provenance": solver,
        "solver_runtime_versions": solver["versions"],
        "reference_state_file_read": False,
        "accepted_reference_39393_is_eligibility_only": True,
        "runtime_sources_sha256": {
            "src/degradation/joule_mj1_checkpoint.py": "e" * 64,
        },
        "rpt_tail_component_atol": {
            "negative_jtot_atol_a_m2": 1e-10,
            "base_atol": 1e-12,
            "target": "five negative-electrode jtot states resolved by each discrete model y_slices",
            "unchanged_count_rule": "actual_state_count_minus_five",
            "cv_current_atol": 1e-12,
            "error_control_changed": True,
            "atol_error_weight_effect": "per-model atol enters IDAS error weights and may affect NLS/IC and LTE decisions",
            "root_and_calc_ic_options_changed": False,
            "numerical_path_equivalence_claimed": False,
            "precision_equivalence_claimed": False,
        },
        "tail_scope": {
            "rpt_protocol_attempts": 1,
            "rpt_batch_attempts": 20,
            "rpt_step_attempts": 74,
            "m_cycle_attempts": 0,
            "positive_current_candidate": True,
            "conditioned_prefix_not_simulated": True,
            "source_matched": False,
            "m_execution_authorized": False,
        },
    }
    summary_path = source_run_path / "summary.json"
    summary_bytes = json.dumps(summary).encode()
    summary_path.write_bytes(summary_bytes)
    manifest_path = source_run_path / "source_manifest.json"
    manifest_bytes = json.dumps(manifest).encode()
    manifest_path.write_bytes(manifest_bytes)
    return {
        "project_root": project,
        "source_run": "results/rpt_tail",
        "source_summary": "results/rpt_tail/summary.json",
        "source_manifest": "results/rpt_tail/source_manifest.json",
        "source_state": "results/rpt_tail/rpt100_batch_19_state.pkl",
        "source_summary_sha256": SHA(summary_bytes),
        "source_manifest_sha256": SHA(manifest_bytes),
        "source_state_sha256": state_sha,
        "amount_tolerance_mol": 2e-9,
        "expected_source_job_id": "39640",
        "expected_execution_config_sha256": TAIL_CONFIG_SHA,
        "expected_posterior_sha256": TAIL_POSTERIOR_SHA,
        "expected_observation_sha256": TAIL_OBSERVATION_SHA,
        "expected_solver_recipe_sha256": TAIL_RECIPE_SHA,
        "expected_solver_provenance": solver,
    }, summary, manifest, aggregate_provenance


def _as_material_porosity_tail(inputs, summary, manifest):
    """Make a fake 39945-shaped JSON bundle; per-batch provenance stays native."""
    summary = deepcopy(summary)
    manifest = deepcopy(manifest)
    summary.update({
        "purpose": "cell_1_material_porosity_rpt100_tail",
        "mode": "material_porosity_tail",
        "material_volume_porosity_candidate": True,
        "material_porosity_method_authorization": {
            "source": "fake method approval", "scope": "material candidate test"},
        "material_porosity_execution_authorization": {
            "source": "fake numerical authorization", "scope": "39945-shaped fixture"},
        "material_porosity_execution_scope": {
            "maximum_rpt_protocol_attempts": 1,
            "maximum_rpt_batch_attempts": 20,
            "maximum_rpt_step_attempts": 74,
            "maximum_m_cycle_attempts": 0,
            "resource_scope": {
                "partition": "CPUcompute", "node": "c9", "cpus_per_task": 4,
                "time_limit": "24:00:00", "requeue": False,
            },
        },
        "material_porosity_initial_state_source": {
            "run": "results/material_porosity_initial_audit/39887",
            "summary_sha256": "1" * 64,
            "report": "results/material_porosity_initial_audit/39887/initial_state_audit.json",
            "report_sha256": "2" * 64,
            "draw_index": 942,
            "initial_state_equality_is_compatibility_or_acceptance": False,
        },
        "base_closed_tail_contract_sha256": "3" * 64,
        "base_closed_tail_method_authorization_role": "historical input/source only",
        "base_closed_tail_execution_authorization_reused": False,
        "base_closed_tail_budget_reused": False,
    })
    attempt = summary["attempts"][0]
    attempt["case"] = "material_volume_porosity_candidate"
    protocol = attempt["rpt_protocol"]
    protocol["material_volume_porosity_candidate"] = True
    protocol["continuation_state_provenance"][
        "material_volume_porosity_candidate"] = True
    protocol["batches"][0]["forward"]["starting_state_provenance"][
        "material_volume_porosity_candidate"] = True
    # 39945 batch provenance is intentionally kept byte-for-byte unchanged.

    manifest.update({
        "purpose": "cell_1_material_porosity_rpt100_tail",
        "mode": "material_porosity_tail",
        "slurm_job_id": "39945",
        "material_volume_porosity_candidate": True,
        "material_porosity_method_authorization":
            summary["material_porosity_method_authorization"],
        "material_porosity_execution_authorization":
            summary["material_porosity_execution_authorization"],
        "material_porosity_execution_scope":
            summary["material_porosity_execution_scope"],
        "material_porosity_initial_state_source":
            summary["material_porosity_initial_state_source"],
        "base_closed_tail_contract": {
            "canonical_sha256": summary["base_closed_tail_contract_sha256"],
            "method_authorization_role": "historical input/source only",
            "execution_authorization_reused": False,
            "budget_reused": False,
        },
    })
    manifest["runtime_sources_sha256"].update({
        "src/degradation/joule_mj1_porosity.py": "4" * 64,
        "src/degradation/joule_mj1_wetted_domain.py": "5" * 64,
        "src/degradation/joule_mj1_wetted_domain_forward.py": "6" * 64,
        "src/degradation/joule_mj1_rpt.py": "7" * 64,
        "scripts/joule_mj1_7d_rpt_pilot.py": "8" * 64,
    })
    inputs = dict(inputs)
    inputs["expected_source_job_id"] = "39945"
    inputs["material_volume_porosity_candidate"] = True
    return inputs, summary, manifest


M101_CONFIG_SHA, M101_CONTRACT_SHA = "a" * 64, "b" * 64
M101_TAIL_CONTRACT_SHA, M101_RECIPE_SHA = "c" * 64, "d" * 64
M101_SOURCE_CONFIG_SHA, M101_SOURCE_STATE_SHA = "e" * 64, "f" * 64


def _m101_solver_provenance():
    options = {f"option_{i}": i for i in range(35)}
    options["calc_ic"] = True
    return {"kind": "IDAKLUSolver", "rtol": 1e-7, "atol": 1e-12,
            "effective_options": options, "versions": {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"}}


def _m101_atol_audits():
    phases = ("CC1", "CV1", "CC2", "CV2", "discharge_CC", "discharge_CV")
    audits = []
    for i, phase in enumerate(phases):
        cv, count = phase in {"CV1", "CV2", "discharge_CV"}, 181 if phase in {"CV1", "CV2", "discharge_CV"} else 180
        audits.append({
            "run_key": "m_cycle", "step_index": i, "phase": phase,
            "state_count": count, "rhs_count": 152, "alg_count": count - 152,
            "state_indices": [152, 153, 154, 155, 156], "scale": 1.0, "reference": 0.0,
            "base_atol": 1e-12, "negative_jtot_atol_a_m2": 1e-10,
            "unchanged_count": count - 5, "negative_jtot_atol_allow_cv": True,
            "initial_source": "solver.atol", "applied_before_solver_setup": True,
            "model_atol_values_at_state_indices": [1e-10] * 5,
            "cv_current_variable_name": "Current variable [A]",
            "cv_current_state_indices": [180] if cv else [],
            "cv_current_variable_aliases": [{"class": "Variable", "ranges": [[180, 181]]}] if cv else [],
            "cv_current_atol_values": [1e-12] if cv else [],
            "variable_name": "Total negative electrode interfacial current density variable [A.m-2]",
            "variable_aliases": [{"class": "Variable", "ranges": [[152, 157]], "scale": 1.0, "reference": 0.0}],
        })
    return audits


def _accepted_m101_files(
    tmp_path: Path, *, native_state_rows: int = 181,
    material_volume_porosity_candidate: bool = False,
):
    project, run = tmp_path / "project", tmp_path / "project/results/m101_run"
    run.mkdir(parents=True)
    state = pickle.dumps(SimpleNamespace(all_ys=[
        np.arange(native_state_rows * 2, dtype=np.float64).reshape(native_state_rows, 2)
    ]))
    state_sha = SHA(state)
    (run / "m101_state.pkl").write_bytes(state)
    record = _accepted_record(101, state_sha)
    record["continuation_state"]["path"] = "m101_state.pkl"
    forward = record["forward"]
    forward.update(phase="ageing_cycle", model_form="fully_wetted_accessible_domain_with_external_dry_pools")
    events = {"CC1": "event: Voltage > 3.8 [V] [experiment]", "CV1": "event: C-rate cut-off [experiment]",
              "CC2": "event: Voltage > 4.2 [V] [experiment]", "CV2": "event: C-rate cut-off [experiment]",
              "discharge_CC": "event: Voltage < 2.5 [V] [experiment]", "discharge_CV": "event: C-rate cut-off [experiment]"}
    for step in forward["step_results"]:
        step.update(expected_termination=events[step["phase"]], actual_termination=events[step["phase"]])
    audits = record["negative_jtot_atol_audit"] = _m101_atol_audits()
    boundary = record["boundary_update"]
    boundary["external_batch"] = {"amount_tolerance_mol": 2e-9, "volume_tolerance_m3": 1e-11}
    boundary["external_update"] = {"accepted": True, "rejection_reasons": [], "diagnostics": {
        "reaction_lithium_balance_residual_mol": 1e-13,
        "post_reservoir_lithium_candidate_residual_mol": 0.0,
        "solid_displacement_pore_residual_m3": -3e-13,
        "post_reservoir_volume_candidate_residual_m3": 0.0}}

    tail = {"cell_id": 1, "completed_cycle": 100, "rpt_cycle": 100,
            "completed_event": "rpt100_two_mode_protocol_complete", "full_rpt_protocol_complete": True,
            "completed_mode_rates": [0.1, 0.5], "next_m_cycle": 101, "state_kind": "pybamm_solution",
            "protocol_code": "DMMMM", "reference_id": "cell_1_fresh_first_logged_voltage",
            "source_matched": False, "expected_step_count": 74, "completed_step_count": 74,
            "expected_batch_count": 20, "completed_batch_count": 20,
            "conditioned_prefix_not_simulated": True, "scope": "conditioned_rpt100_tail",
            "source": "joule_mj1_rpt.run_cell_1_nominal_rpt"}
    if material_volume_porosity_candidate:
        tail["material_volume_porosity_candidate"] = True
        forward["continuation_state_provenance"][
            "material_volume_porosity_candidate"] = True
        forward["material_volume_porosity_candidate"] = True
    source_job_id = "39945" if material_volume_porosity_candidate else "39640"
    source_case = (
        "material_volume_porosity_candidate" if material_volume_porosity_candidate
        else "positive_current_candidate")
    source_run = (
        "results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
        f"dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_tail/{source_job_id}"
    )
    source_state = f"{source_run}/rpt100_batch_19_state.pkl"
    solver = _m101_solver_provenance()
    atol = {"negative_jtot_atol_a_m2": 1e-10, "base_atol": 1e-12, "cv_current_atol": 1e-12,
            "allow_cv": True, "error_control_changed": True, "root_and_calc_ic_options_changed": False}
    summary = {
        "purpose": "cell_1_post_rpt100_m101_continuation", "mode": "post_rpt_m101",
        "status": "completed_m101_technical_cycle", "rpt_protocol_attempts": 0, "rpt_batch_attempts": 0,
        "m_cycle_attempts": 1, "m101_step_attempts": 6, "m101_completed_named_steps": 6,
        "negative_jtot_atol_a_m2": 1e-10, "base_atol": 1e-12, "negative_jtot_atol_audit": audits,
        "source_tail_contract_sha256": M101_TAIL_CONTRACT_SHA, "source_execution_config_sha256": M101_SOURCE_CONFIG_SHA,
        "source_job_id": source_job_id, "source_batch_index": 19,
        "source_full_tail_provenance": tail,
        "source_final_batch_provenance": {"batch_index": 19, "completed_cycle": 100},
        "conditioned_prefix_not_simulated": True, "full_144_step_replay_complete": False,
        "full_rpt_protocol_complete": True, "rpt_replayed": False, "source_matched": False,
        "parameter_truth_available": False, "verdict_emitted": False, "m102_attempts": 0,
        "m102_execution_authorized": False, "production_solver_switched": False,
        "error_control_changed": True, "root_and_calc_ic_options_changed": False,
        "m101_complete": True, "m102_eligible": False, "solver_provenance": solver,
        "continuation_state_provenance": forward["continuation_state_provenance"],
        "attempts": [{"case": "M101", "cycles": [record]}]}
    if material_volume_porosity_candidate:
        summary["material_volume_porosity_candidate"] = True
    forward["starting_state_provenance"] = tail
    manifest = {
        "purpose": "cell_1_post_rpt100_m101_continuation",
        "slurm_job_id": "40001" if material_volume_porosity_candidate else "39681",
        "config_sha256": M101_CONFIG_SHA, "m101_contract_sha256": M101_CONTRACT_SHA,
        "source_tail_contract_sha256": M101_TAIL_CONTRACT_SHA,
        "source_execution_config_sha256": M101_SOURCE_CONFIG_SHA, "source_run": source_run,
        "source_job_id": source_job_id, "source_full_tail_provenance": tail,
        "source_final_batch_provenance": summary["source_final_batch_provenance"],
        "source_artifacts": {"source_state": {"path": source_state, "sha256": M101_SOURCE_STATE_SHA}},
        "source_checkpoint_metadata": {"source_run": source_run, "source_state": source_state,
            "source_state_sha256": M101_SOURCE_STATE_SHA,
            "source_slurm_job_id": source_job_id,
            "source_case": source_case, "source_cycle": 100,
            "source_batch_index": 19, "eligible_next_m": True},
        "solver_runtime_versions": solver["versions"], "solver_recipe_sha256": M101_RECIPE_SHA,
        "solver_provenance": solver, "m101_component_atol": atol,
        "scope": {"rpt_protocol_attempts": 0, "rpt_batch_attempts": 0, "m_cycle_attempts": 1,
                  "m101_named_step_limit": 6, "m102_execution_authorized": False}}
    if material_volume_porosity_candidate:
        manifest["material_volume_porosity_candidate"] = True
        manifest["source_checkpoint_metadata"][
            "material_volume_porosity_candidate"] = True
        manifest["runtime_sources_sha256"] = {
            "src/degradation/joule_mj1_porosity.py": "4" * 64,
            "src/degradation/joule_mj1_wetted_domain.py": "5" * 64,
            "src/degradation/joule_mj1_wetted_domain_forward.py": "6" * 64,
            "src/degradation/joule_mj1_rpt.py": "7" * 64,
            "src/degradation/joule_mj1_checkpoint.py": "8" * 64,
            "scripts/joule_mj1_7d_rpt_pilot.py": "9" * 64,
        }
    summary_path, manifest_path = run / "summary.json", run / "source_manifest.json"
    summary_bytes, manifest_bytes = json.dumps(summary).encode(), json.dumps(manifest).encode()
    summary_path.write_bytes(summary_bytes)
    manifest_path.write_bytes(manifest_bytes)
    return {"project_root": project, "source_run": "results/m101_run",
            "source_summary": "results/m101_run/summary.json", "source_manifest": "results/m101_run/source_manifest.json",
            "source_state": "results/m101_run/m101_state.pkl", "source_summary_sha256": SHA(summary_bytes),
            "source_manifest_sha256": SHA(manifest_bytes), "source_state_sha256": state_sha,
            "amount_tolerance_mol": 2e-9, "expected_execution_config_sha256": M101_CONFIG_SHA,
            "expected_m101_contract_sha256": M101_CONTRACT_SHA,
            "expected_source_tail_contract_sha256": M101_TAIL_CONTRACT_SHA,
            "expected_solver_recipe_sha256": M101_RECIPE_SHA, "expected_solver_provenance": solver}, summary, manifest


def test_completed_rpt_tail_loader_returns_aggregate_provenance_without_promoting_batch_record(
    tmp_path, monkeypatch,
):
    inputs, summary, _, aggregate = _completed_rpt_tail_files(tmp_path)
    original_record = json.loads(json.dumps(summary["attempts"][0]["cycles"][-1]))
    _install_cloudpickle_stub(monkeypatch)
    calls = _install_cache_stub(monkeypatch)

    checkpoint = module.load_completed_rpt_checkpoint(**inputs)

    assert checkpoint.source_metadata["source_batch_index"] == 19
    assert checkpoint.source_metadata["full_rpt_protocol_complete"] is True
    assert checkpoint.provenance == aggregate
    assert checkpoint.record == original_record
    assert checkpoint.record["forward"]["continuation_state_provenance"]["full_rpt_protocol_complete"] is False
    assert checkpoint.record["forward"]["continuation_state_provenance"]["next_m_cycle"] is None
    assert checkpoint.native_state_position == "saved_native_before_boundary_remap"
    assert checkpoint.boundary.accessible_fraction == 0.98
    assert checkpoint.handoff.source_fraction == 0.99
    assert checkpoint.mechanical_lam_increment_mol == pytest.approx(1.2e-6)
    assert np.array_equal(
        checkpoint.native_state.all_ys[-1],
        np.arange(362, dtype=np.float64).reshape(181, 2),
    )
    assert len(calls) == 1


def test_material_porosity_rpt_tail_loader_preserves_aggregate_identity_and_original_batch_record(
    tmp_path, monkeypatch,
):
    inputs, summary, manifest, _ = _completed_rpt_tail_files(tmp_path)
    inputs, summary, manifest = _as_material_porosity_tail(inputs, summary, manifest)
    source_run = Path(inputs["project_root"]) / inputs["source_run"]
    summary_bytes = json.dumps(summary).encode()
    manifest_bytes = json.dumps(manifest).encode()
    (source_run / "summary.json").write_bytes(summary_bytes)
    (source_run / "source_manifest.json").write_bytes(manifest_bytes)
    inputs.update(
        source_summary_sha256=SHA(summary_bytes),
        source_manifest_sha256=SHA(manifest_bytes),
    )
    _install_cloudpickle_stub(monkeypatch)
    _install_cache_stub(monkeypatch)
    loader_calls = []
    original_loader = module.load_coupled_checkpoint

    def capture_loader(**kwargs):
        loader_calls.append(kwargs.copy())
        return original_loader(**kwargs)

    monkeypatch.setattr(module, "load_coupled_checkpoint", capture_loader)

    checkpoint = module.load_completed_rpt_checkpoint(**inputs)

    assert checkpoint.source_metadata["material_volume_porosity_candidate"] is True
    assert checkpoint.provenance["material_volume_porosity_candidate"] is True
    assert loader_calls[0]["case_name"] == "material_volume_porosity_candidate"
    assert "material_volume_porosity_candidate" not in (
        checkpoint.record["forward"]["continuation_state_provenance"])


def test_rpt_tail_candidate_mode_requires_literal_bool_before_validation_or_file_access(
    tmp_path,
):
    with pytest.raises(ValueError, match="material_volume_porosity_candidate must be boolean"):
        module.validate_completed_rpt_tail(
            {}, {}, amount_tolerance_mol=2e-9, source_state_path="state.pkl",
            source_state_sha256="0" * 64, expected_source_job_id="0",
            expected_execution_config_sha256="0" * 64,
            expected_posterior_sha256="0" * 64,
            expected_observation_sha256="0" * 64,
            expected_solver_recipe_sha256="0" * 64,
            expected_solver_provenance={}, material_volume_porosity_candidate=1,
        )
    with pytest.raises(ValueError, match="material_volume_porosity_candidate must be boolean"):
        module.load_completed_rpt_checkpoint(
            project_root=tmp_path / "missing", source_run="r", source_summary="s",
            source_manifest="m", source_state="p", source_summary_sha256="0" * 64,
            source_manifest_sha256="0" * 64, source_state_sha256="0" * 64,
            amount_tolerance_mol=2e-9, expected_source_job_id="0",
            expected_execution_config_sha256="0" * 64,
            expected_posterior_sha256="0" * 64,
            expected_observation_sha256="0" * 64,
            expected_solver_recipe_sha256="0" * 64,
            expected_solver_provenance={}, material_volume_porosity_candidate=1,
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda s, m: s["attempts"][0]["cycles"].pop(4), "20 ordered batches"),
        (lambda s, m: s["attempts"][0]["cycles"].__setitem__(slice(1, 3), reversed(s["attempts"][0]["cycles"][1:3])), "20 ordered batches"),
        (lambda s, m: s["attempts"][0]["cycles"][4].update(batch={**s["attempts"][0]["cycles"][4]["batch"], "batch_index": 5}), "20 ordered batches"),
        (lambda s, m: s["attempts"][0]["cycles"][4]["forward"]["step_results"].pop(), "forward event evidence"),
        (lambda s, m: s["attempts"][0]["cycles"][4]["boundary_update"].update(accepted=False), "boundary"),
        (lambda s, m: s["attempts"][0]["cycles"][4]["handoff"].update(target_fraction=0.97), "preceding accepted boundary"),
        (lambda s, m: s["attempts"][0]["cycles"][4].update(whole_cell_lithium_balance_residual_mol=2e-8), "lithium"),
        (lambda s, m: s["attempts"][0]["rpt_protocol"]["negative_jtot_atol_audit"].pop(), "74-step jtot-atol audit"),
        (lambda s, m: s.update(m_cycle_attempts=1), "zero-M RPT100 tail"),
        (lambda s, m: s["attempts"][0]["rpt_protocol"]["continuation_state_provenance"].update(next_m_cycle=102), "aggregate RPT100 provenance"),
        (lambda s, m: m["tail_scope"].update(positive_current_candidate=False), "positive-current zero-M tail scope"),
        (lambda s, m: m["solver_provenance"]["effective_options"].update(calc_ic=False), "solver provenance"),
        (lambda s, m: m["rpt_tail_component_atol"].update(negative_jtot_atol_a_m2=1e-9), "component-atol contract"),
    ],
)
def test_rejects_incomplete_or_mismatched_tail_before_cloudpickle(
    tmp_path, monkeypatch, mutation, message,
):
    inputs, summary, manifest, _ = _completed_rpt_tail_files(tmp_path)
    mutation(summary, manifest)
    summary_path = inputs["project_root"] / inputs["source_summary"]
    manifest_path = inputs["project_root"] / inputs["source_manifest"]
    summary_bytes = json.dumps(summary).encode()
    manifest_bytes = json.dumps(manifest).encode()
    summary_path.write_bytes(summary_bytes)
    manifest_path.write_bytes(manifest_bytes)
    inputs["source_summary_sha256"] = SHA(summary_bytes)
    inputs["source_manifest_sha256"] = SHA(manifest_bytes)
    _install_cloudpickle_stub(monkeypatch)
    monkeypatch.setattr(CLOUDPICKLE_STUB, "loads", lambda *_: pytest.fail("decoded invalid full RPT tail"))

    with pytest.raises(ValueError, match=message):
        module.load_completed_rpt_checkpoint(**inputs)


@pytest.mark.parametrize("field", ["path", "sha256"])
def test_tail_loader_rejects_a_nonmatching_batch19_state_before_cloudpickle(
    tmp_path, monkeypatch, field,
):
    inputs, summary, _, _ = _completed_rpt_tail_files(tmp_path)
    state_metadata = summary["attempts"][0]["cycles"][-1]["continuation_state"]
    state_metadata[field] = "different_state.pkl" if field == "path" else "e" * 64
    summary_path = inputs["project_root"] / inputs["source_summary"]
    summary_bytes = json.dumps(summary).encode()
    summary_path.write_bytes(summary_bytes)
    inputs["source_summary_sha256"] = SHA(summary_bytes)
    _install_cloudpickle_stub(monkeypatch)
    monkeypatch.setattr(CLOUDPICKLE_STUB, "loads", lambda *_: pytest.fail("decoded mismatched final state"))

    with pytest.raises(ValueError, match="source_state|state SHA"):
        module.load_completed_rpt_checkpoint(**inputs)


def test_tail_loader_rejects_accepted_boundary_with_volume_residual_over_original_gate_before_cloudpickle(
    tmp_path, monkeypatch,
):
    inputs, summary, _, _ = _completed_rpt_tail_files(tmp_path)
    record = summary["attempts"][0]["cycles"][8]
    transition = record["boundary_update"]
    assert transition["accepted"] is True
    assert transition["external_batch"]["volume_tolerance_m3"] == 1e-11
    transition["diagnostics"]["solid_displacement_pore_residual_m3"] = 1.01e-11
    summary_path = inputs["project_root"] / inputs["source_summary"]
    summary_bytes = json.dumps(summary).encode()
    summary_path.write_bytes(summary_bytes)
    inputs["source_summary_sha256"] = SHA(summary_bytes)
    _install_cloudpickle_stub(monkeypatch)
    monkeypatch.setattr(CLOUDPICKLE_STUB, "loads", lambda *_: pytest.fail("decoded volume-invalid RPT tail"))

    with pytest.raises(ValueError, match="solid-displacement volume residual"):
        module.load_completed_rpt_checkpoint(**inputs)


def test_tail_loader_checks_decoded_state_rows_against_final_cv_audit(tmp_path, monkeypatch):
    inputs, _, _, _ = _completed_rpt_tail_files(tmp_path, native_state_rows=180)
    _install_cloudpickle_stub(monkeypatch)
    _install_cache_stub(monkeypatch)

    with pytest.raises(ValueError, match="row count differs from its final CV audit"):
        module.load_completed_rpt_checkpoint(**inputs)


@pytest.mark.parametrize(
    ("argument", "value", "message"),
    [
        ("expected_source_job_id", "other-job", "source manifest identity"),
        ("expected_execution_config_sha256", "f" * 64, "source manifest identity"),
        ("expected_posterior_sha256", "f" * 64, "source manifest identity"),
        ("expected_observation_sha256", "f" * 64, "source manifest identity"),
        ("expected_solver_recipe_sha256", "f" * 64, "source manifest identity"),
    ],
)
def test_tail_loader_binds_source_manifest_expectations_before_cloudpickle(
    tmp_path, monkeypatch, argument, value, message,
):
    inputs, _, _, _ = _completed_rpt_tail_files(tmp_path)
    inputs[argument] = value
    _install_cloudpickle_stub(monkeypatch)
    monkeypatch.setattr(CLOUDPICKLE_STUB, "loads", lambda *_: pytest.fail("decoded source-mismatched state"))

    with pytest.raises(ValueError, match=message):
        module.load_completed_rpt_checkpoint(**inputs)


def test_pure_full_tail_validator_matches_registered_39640_json_without_state_read(tmp_path):
    _, summary, manifest, aggregate = _completed_rpt_tail_files(tmp_path)
    validated = module.validate_completed_rpt_tail(
        summary,
        manifest,
        amount_tolerance_mol=2e-9,
        source_state_path="rpt100_batch_19_state.pkl",
        source_state_sha256=summary["attempts"][0]["cycles"][-1]["continuation_state"]["sha256"],
        expected_source_job_id="39640",
        expected_execution_config_sha256=TAIL_CONFIG_SHA,
        expected_posterior_sha256=TAIL_POSTERIOR_SHA,
        expected_observation_sha256=TAIL_OBSERVATION_SHA,
        expected_solver_recipe_sha256=TAIL_RECIPE_SHA,
        expected_solver_provenance=_tail_solver_provenance(),
    )
    assert validated["provenance"] == aggregate
    assert validated["record"]["batch"]["batch_index"] == 19


def test_pure_material_porosity_tail_validator_accepts_39945_json_shape_without_state_read(
    tmp_path,
):
    inputs, summary, manifest, _ = _completed_rpt_tail_files(tmp_path)
    inputs, summary, manifest = _as_material_porosity_tail(inputs, summary, manifest)
    validated = module.validate_completed_rpt_tail(
        summary,
        manifest,
        amount_tolerance_mol=inputs["amount_tolerance_mol"],
        source_state_path="rpt100_batch_19_state.pkl",
        source_state_sha256=summary["attempts"][0]["cycles"][-1][
            "continuation_state"]["sha256"],
        expected_source_job_id="39945",
        expected_execution_config_sha256=inputs["expected_execution_config_sha256"],
        expected_posterior_sha256=inputs["expected_posterior_sha256"],
        expected_observation_sha256=inputs["expected_observation_sha256"],
        expected_solver_recipe_sha256=inputs["expected_solver_recipe_sha256"],
        expected_solver_provenance=inputs["expected_solver_provenance"],
        material_volume_porosity_candidate=True,
    )

    assert validated["provenance"]["material_volume_porosity_candidate"] is True
    assert "material_volume_porosity_candidate" not in (
        validated["record"]["forward"]["continuation_state_provenance"])


@pytest.mark.parametrize("field", [
    "summary", "manifest", "aggregate", "material_runtime_source", "audit_scope",
])
def test_material_porosity_tail_validator_rejects_missing_candidate_evidence(field, tmp_path):
    inputs, summary, manifest, _ = _completed_rpt_tail_files(tmp_path)
    inputs, summary, manifest = _as_material_porosity_tail(inputs, summary, manifest)
    if field == "summary":
        summary["material_volume_porosity_candidate"] = False
    elif field == "manifest":
        manifest["material_volume_porosity_candidate"] = False
    elif field == "aggregate":
        summary["attempts"][0]["rpt_protocol"][
            "continuation_state_provenance"]["material_volume_porosity_candidate"] = False
    elif field == "material_runtime_source":
        manifest["runtime_sources_sha256"].pop("src/degradation/joule_mj1_porosity.py")
    else:
        summary["material_porosity_execution_scope"][
            "maximum_rpt_step_attempts"] = 72

    with pytest.raises(ValueError):
        module.validate_completed_rpt_tail(
            summary,
            manifest,
            amount_tolerance_mol=2e-9,
            source_state_path="rpt100_batch_19_state.pkl",
            source_state_sha256=summary["attempts"][0]["cycles"][-1][
                "continuation_state"]["sha256"],
            expected_source_job_id="39945",
            expected_execution_config_sha256=TAIL_CONFIG_SHA,
            expected_posterior_sha256=TAIL_POSTERIOR_SHA,
            expected_observation_sha256=TAIL_OBSERVATION_SHA,
            expected_solver_recipe_sha256=TAIL_RECIPE_SHA,
            expected_solver_provenance=_tail_solver_provenance(),
            material_volume_porosity_candidate=True,
        )


def _m101_validation_kwargs(inputs):
    return {
        "amount_tolerance_mol": inputs["amount_tolerance_mol"],
        "source_state_path": "m101_state.pkl",
        "source_state_sha256": inputs["source_state_sha256"],
        "expected_execution_config_sha256": inputs["expected_execution_config_sha256"],
        "expected_m101_contract_sha256": inputs["expected_m101_contract_sha256"],
        "expected_source_tail_contract_sha256": inputs["expected_source_tail_contract_sha256"],
        "expected_solver_recipe_sha256": inputs["expected_solver_recipe_sha256"],
        "expected_solver_provenance": inputs["expected_solver_provenance"],
    }


def test_pure_m101_validator_accepts_39681_json_and_preserves_old_m102_marker(tmp_path):
    inputs, summary, manifest = _accepted_m101_files(tmp_path)

    validated = module.validate_accepted_m101_checkpoint(
        summary, manifest, **_m101_validation_kwargs(inputs),
    )

    assert validated["record"]["cycle_number"] == 101
    assert validated["attempt"]["case"] == "M101"
    assert validated["provenance"] == summary["continuation_state_provenance"]
    assert summary["m102_eligible"] is False


def test_pure_m101_validator_accepts_explicit_material_identity_from_39945(tmp_path):
    inputs, summary, manifest = _accepted_m101_files(
        tmp_path, material_volume_porosity_candidate=True)

    validated = module.validate_accepted_m101_checkpoint(
        summary, manifest, **_m101_validation_kwargs(inputs),
        material_volume_porosity_candidate=True,
    )

    assert validated["record"]["cycle_number"] == 101
    assert validated["provenance"]["material_volume_porosity_candidate"] is True
    assert summary["source_job_id"] == "39945"
    assert manifest["source_checkpoint_metadata"]["source_case"] == (
        "material_volume_porosity_candidate")


def test_material_m101_validator_requires_candidate_flag_on_forward_record(tmp_path):
    inputs, summary, manifest = _accepted_m101_files(
        tmp_path, material_volume_porosity_candidate=True)
    summary["attempts"][0]["cycles"][0]["forward"][
        "material_volume_porosity_candidate"] = False

    with pytest.raises(ValueError, match="forward model candidate identity"):
        module.validate_accepted_m101_checkpoint(
            summary, manifest, **_m101_validation_kwargs(inputs),
            material_volume_porosity_candidate=True,
        )


@pytest.mark.parametrize("field", [
    "summary", "manifest", "source_tail", "source_case", "m101_provenance",
])
def test_material_m101_validator_rejects_candidate_identity_mismatch(field, tmp_path):
    inputs, summary, manifest = _accepted_m101_files(
        tmp_path, material_volume_porosity_candidate=True)
    if field == "summary":
        summary["material_volume_porosity_candidate"] = False
    elif field == "manifest":
        manifest["material_volume_porosity_candidate"] = False
    elif field == "source_tail":
        summary["source_full_tail_provenance"][
            "material_volume_porosity_candidate"] = False
        manifest["source_full_tail_provenance"][
            "material_volume_porosity_candidate"] = False
        summary["attempts"][0]["cycles"][0]["forward"][
            "starting_state_provenance"]["material_volume_porosity_candidate"] = False
    elif field == "source_case":
        manifest["source_checkpoint_metadata"]["source_case"] = "positive_current_candidate"
    else:
        summary["continuation_state_provenance"][
            "material_volume_porosity_candidate"] = False
        summary["attempts"][0]["cycles"][0]["forward"][
            "continuation_state_provenance"]["material_volume_porosity_candidate"] = False

    with pytest.raises(ValueError):
        module.validate_accepted_m101_checkpoint(
            summary, manifest, **_m101_validation_kwargs(inputs),
            material_volume_porosity_candidate=True,
        )


def test_default_m101_validator_rejects_material_checkpoint_without_candidate_opt_in(tmp_path):
    inputs, summary, manifest = _accepted_m101_files(
        tmp_path, material_volume_porosity_candidate=True)

    with pytest.raises(ValueError):
        module.validate_accepted_m101_checkpoint(
            summary, manifest, **_m101_validation_kwargs(inputs),
        )


@pytest.mark.parametrize("value", [1, None, "true"])
def test_m101_candidate_mode_requires_literal_bool_before_validation_or_file_access(
    value, tmp_path,
):
    with pytest.raises(ValueError, match="material_volume_porosity_candidate must be boolean"):
        module.validate_accepted_m101_checkpoint(
            {}, {}, amount_tolerance_mol=2e-9, source_state_path="state.pkl",
            source_state_sha256="0" * 64, expected_execution_config_sha256="0" * 64,
            expected_m101_contract_sha256="0" * 64,
            expected_source_tail_contract_sha256="0" * 64,
            expected_solver_recipe_sha256="0" * 64,
            expected_solver_provenance={}, material_volume_porosity_candidate=value)
    with pytest.raises(ValueError, match="material_volume_porosity_candidate must be boolean"):
        module.load_accepted_m101_checkpoint(
            project_root=tmp_path / "missing", source_run="r", source_summary="s",
            source_manifest="m", source_state="p", source_summary_sha256="0" * 64,
            source_manifest_sha256="0" * 64, source_state_sha256="0" * 64,
            amount_tolerance_mol=2e-9, expected_execution_config_sha256="0" * 64,
            expected_m101_contract_sha256="0" * 64,
            expected_source_tail_contract_sha256="0" * 64,
            expected_solver_recipe_sha256="0" * 64,
            expected_solver_provenance={}, material_volume_porosity_candidate=value)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda s, m: s.update(m101_completed_named_steps=5), "summary scope"),
        (lambda s, m: s["attempts"][0]["cycles"][0]["forward"]["step_results"][2].update(event_completed=False), "named event"),
        (lambda s, m: s["attempts"][0]["cycles"][0]["negative_jtot_atol_audit"][4].update(unchanged_count=174), "component-atol mapping audit"),
        (lambda s, m: s["attempts"][0]["cycles"][0]["boundary_update"]["external_update"]["diagnostics"].update(solid_displacement_pore_residual_m3=1.01e-11), "volume gate"),
        (lambda s, m: s["attempts"][0]["cycles"][0].update(whole_cell_lithium_balance_residual_mol=2.01e-9), "lithium residual"),
        (lambda s, m: m.update(source_job_id="other-job"), "RPT39640 batch-19 run"),
        (lambda s, m: m["source_checkpoint_metadata"].update(source_state="other/state.pkl"), "state path or SHA differs"),
        (lambda s, m: m.update(solver_recipe_sha256="9" * 64), "solver recipe SHA"),
        (lambda s, m: m["solver_provenance"]["effective_options"].update(calc_ic=False), "solver provenance"),
    ],
)
def test_m101_validator_rejects_invalid_evidence_before_any_state_load(
    tmp_path, mutation, message,
):
    inputs, summary, manifest = _accepted_m101_files(tmp_path)
    mutation(summary, manifest)

    with pytest.raises(ValueError, match=message):
        module.validate_accepted_m101_checkpoint(
            summary, manifest, **_m101_validation_kwargs(inputs),
        )


def test_m101_loader_reuses_accepted_cycle_loader_and_keeps_native_181_rows(tmp_path, monkeypatch):
    inputs, summary, _, = _accepted_m101_files(tmp_path)
    _install_cloudpickle_stub(monkeypatch)
    cache_calls = _install_cache_stub(monkeypatch)
    loader_calls = []
    original_loader = module.load_coupled_checkpoint

    def capture_loader(**kwargs):
        loader_calls.append(kwargs.copy())
        return original_loader(**kwargs)

    monkeypatch.setattr(module, "load_coupled_checkpoint", capture_loader)

    checkpoint = module.load_accepted_m101_checkpoint(**inputs)

    assert len(loader_calls) == 1
    assert loader_calls[0]["case_name"] == "M101"
    assert loader_calls[0]["completed_cycle"] == 101
    assert checkpoint.attempt["case"] == "M101"
    assert checkpoint.provenance == summary["continuation_state_provenance"]
    assert checkpoint.native_state_position == "saved_native_before_boundary_remap"
    assert checkpoint.native_state.all_ys[-1].shape[0] == 181
    assert len(cache_calls) == 1


def test_material_m101_loader_keeps_candidate_identity_in_checkpoint_metadata(tmp_path, monkeypatch):
    inputs, summary, _ = _accepted_m101_files(
        tmp_path, material_volume_porosity_candidate=True)
    inputs["material_volume_porosity_candidate"] = True
    _install_cloudpickle_stub(monkeypatch)
    _install_cache_stub(monkeypatch)

    checkpoint = module.load_accepted_m101_checkpoint(**inputs)

    assert checkpoint.source_metadata["material_volume_porosity_candidate"] is True
    assert checkpoint.provenance["material_volume_porosity_candidate"] is True
    assert checkpoint.provenance == summary["continuation_state_provenance"]


def test_m101_loader_rejects_decoded_state_without_181_rows(tmp_path, monkeypatch):
    inputs, _, _ = _accepted_m101_files(tmp_path, native_state_rows=180)
    _install_cloudpickle_stub(monkeypatch)
    _install_cache_stub(monkeypatch)

    with pytest.raises(ValueError, match="181-row audit"):
        module.load_accepted_m101_checkpoint(**inputs)


def _accepted_batch_artifact_inputs(tmp_path):
    inputs = _checkpoint_files(tmp_path, completed_cycle=200,
        case_name='rpt200_batch_07', protocol='RPT_BATCH')
    path = inputs['project_root'] / inputs['source_summary']
    old = json.loads(path.read_text())
    wrapper = {'kind': 'accepted_rpt200_batch', 'name': inputs['case_name'],
        'record': old['attempts'][0]['cycles'][0]}
    wrapper['record']['forward']['continuation_state_provenance']['full_rpt_protocol_complete'] = False
    path.write_text(json.dumps(wrapper))
    inputs['source_summary_sha256'] = SHA(path.read_bytes())
    inputs['batch_index'] = 7
    return inputs


def test_loads_accepted_rpt_batch_artifact_without_promoting_full_rpt(tmp_path, monkeypatch):
    inputs = _accepted_batch_artifact_inputs(tmp_path)
    _install_cloudpickle_stub(monkeypatch)
    calls = _install_cache_stub(monkeypatch)
    checkpoint = module.load_coupled_checkpoint(**inputs)
    assert checkpoint.record['batch']['batch_index'] == 7
    assert checkpoint.provenance['full_rpt_protocol_complete'] is False
    assert checkpoint.provenance['next_m_cycle'] is None
    assert len(calls) == 1


@pytest.mark.parametrize('field,value', [('kind', 'unaccepted_rpt200_batch'),
    ('name', 'rpt200_batch_08'), ('accepted_for_continuation', False)])
def test_rpt_batch_artifact_keeps_identity_and_acceptance_gates(tmp_path, monkeypatch, field, value):
    inputs = _accepted_batch_artifact_inputs(tmp_path)
    path = inputs['project_root'] / inputs['source_summary']
    wrapper = json.loads(path.read_text())
    if field == 'accepted_for_continuation':
        wrapper['record'][field] = value
    else:
        wrapper[field] = value
    path.write_text(json.dumps(wrapper))
    inputs['source_summary_sha256'] = SHA(path.read_bytes())
    _install_cloudpickle_stub(monkeypatch)
    monkeypatch.setattr(CLOUDPICKLE_STUB, 'loads', lambda *_: pytest.fail('rejected artifact decoded'))
    with pytest.raises(ValueError):
        module.load_coupled_checkpoint(**inputs)


RPT200_CONFIG_SHA = "1" * 64
RPT200_CONTRACT_SHA = "2" * 64
RPT200_M101_CONTRACT_SHA = "3" * 64
RPT200_CLOSED_M101_CONTRACT_SHA = "4" * 64
RPT200_TAIL_CONTRACT_SHA = "5" * 64
RPT200_RECIPE_SHA = "6" * 64
RPT200_SOURCE_M101_STATE_SHA = "7" * 64
RPT200_REFERENCE = "cell_1_fresh_first_logged_voltage"


def _rpt200_reference():
    return {
        "cell_id": 1,
        "protocol_code": "DMMMM",
        "reference_id": RPT200_REFERENCE,
        "source": {
            "relative_path": FRESH_RPT_REFERENCE_RELATIVE_PATH,
            "sha256": module._RPT200_REFERENCE_SOURCE_SHA256,
            "row_zero_based": 0,
            "columns_zero_based_by_mode": FRESH_RPT_REFERENCE_COLUMNS_ZERO_BASED,
        },
        "nominal_soc_targets_pct": [40.0 + 2.5 * i for i in range(17)],
        "charge_c_rates": [0.1, 0.5],
        "reference_voltage_v": [
            [3.60 + 0.01 * i for i in range(17)],
            [3.70 + 0.01 * i for i in range(17)],
        ],
        "source_matched": False,
        "controller_stop_event_verified": False,
    }


def _rpt200_batch_shapes():
    return module.nominal_rpt_batch_plan(200, _rpt200_reference())["batches"]


def _rpt200_component_atol(run_key, phases):
    audits = []
    cv_phases = {"CV1", "CV2", "discharge_CV"}
    for index, phase in enumerate(phases):
        is_cv = phase in cv_phases or phase.endswith("_cv_01")
        state_count = 181 if is_cv else 180
        audits.append({
            "run_key": run_key,
            "step_index": index,
            "phase": phase,
            "state_count": state_count,
            "rhs_count": 152,
            "alg_count": state_count - 152,
            "state_indices": [152, 153, 154, 155, 156],
            "variable_name": "Total negative electrode interfacial current density variable [A.m-2]",
            "variable_aliases": [{
                "class": "Variable", "ranges": [[152, 157]], "scale": 1.0, "reference": 0.0,
            }],
            "scale": 1.0,
            "reference": 0.0,
            "cv_current_variable_name": "Current variable [A]",
            "cv_current_state_indices": [180] if is_cv else [],
            "cv_current_variable_aliases": ([{"class": "Variable", "ranges": [[180, 181]]}]
                                             if is_cv else []),
            "negative_jtot_atol_allow_cv": True,
            "initial_source": "solver.atol",
            "base_atol": 1e-12,
            "negative_jtot_atol_a_m2": 1e-10,
            "unchanged_count": state_count - 5,
            "cv_current_atol_values": [1e-12] if is_cv else [],
            "applied_before_solver_setup": True,
            "model_atol_values_at_state_indices": [1e-10] * 5,
        })
    return audits


def _rpt200_record_gates(record):
    """Add original recorded physical/volume gates to a fake JSON record."""
    record["dryout_observables"].update({
        "physical_state_valid": True,
        "physical_state_rejection_reasons": [],
        "nonnegative_tolerance_mol_m3": 1e-12,
        "minimum_concentration_mol_m3": {
            "plated_lithium_concentration_mol_m3": 0.0,
            "dead_lithium_concentration_mol_m3": 0.1,
        },
        "minimum_local_concentration_mol_m3": {
            "plated_lithium_concentration_mol_m3": 0.0,
            "dead_lithium_concentration_mol_m3": 0.1,
        },
    })
    transition = record["boundary_update"]
    transition.update({
        "external_batch": {
            "amount_tolerance_mol": 2e-9,
            "volume_tolerance_m3": 1e-11,
            "source_test_v_policy": "record_only",
        },
        "diagnostics": {
            "old_accessible_fraction": 0.99,
            "physical_pore_volume_conservation_residual_m3": 0.0,
            "solid_displacement_pore_residual_m3": 0.0,
            "post_reservoir_volume_candidate_residual_m3": 0.0,
            "post_reservoir_lithium_candidate_residual_mol": 0.0,
            "reaction_lithium_balance_residual_mol": 0.0,
        },
        "rejection_reasons": [],
        "external_update": {
            "accepted": True,
            "rejection_reasons": [],
            "diagnostics": {
                "reaction_lithium_balance_residual_mol": 0.0,
                "reaction_ec_balance_residual_mol": 0.0,
                "post_reservoir_volume_candidate_residual_m3": 0.0,
                "post_reservoir_lithium_candidate_residual_mol": 0.0,
                "post_reservoir_ec_candidate_residual_mol": 0.0,
                "solid_displacement_pore_residual_m3": 0.0,
            },
        },
    })


def _rpt200_handoff():
    return {
        "source_fraction": 0.99,
        "target_fraction": 0.98,
        "source_liquid_lithium_mol": 0.0051,
        "target_liquid_lithium_mol": 0.005,
        "target_pore_volume_m3": 4e-6,
        "target_solid_lithium": {
            "negative_particles_mol": 0.1,
            "positive_particles_mol": 0.2,
            "planar_sei_mol": 0.01,
            "crack_sei_mol": 0.02,
            "plated_mol": 0.03,
            "dead_mol": 0.04,
        },
    }


def _as_material_rpt200_record(record, *, starting_provenance, state_path, state_sha, batch_index=None):
    record["continuation_state"].update({"path": state_path, "sha256": state_sha, "bytes": 128})
    record["handoff"] = _rpt200_handoff()
    record["forward"]["starting_state_provenance"] = deepcopy(starting_provenance)
    record["forward"]["material_volume_porosity_candidate"] = True
    record["forward"]["continuation_state_provenance"]["material_volume_porosity_candidate"] = True
    record["material_volume_porosity_candidate"] = True
    _rpt200_record_gates(record)
    if batch_index is not None:
        record["rpt_cycle"] = 200
        record["batch"].update({"batch_index": batch_index, "rpt_cycle": 200})
        record["forward"]["batch"] = record["batch"]
        record["forward"]["continuation_state_provenance"]["completed_cycle"] = 200
        record["forward"]["continuation_state_provenance"]["full_rpt_protocol_complete"] = False
    return record


def _completed_rpt200_files(tmp_path: Path, *, native_state_rows=181):
    project = tmp_path / "project"
    source_run = project / "results" / "positive_current_tail" / "40113"
    source_run.mkdir(parents=True)
    m101_provenance = {
        "cell_id": 1, "completed_cycle": 101, "completed_event": "m_cycle_complete",
        "protocol_code": "M", "state_kind": "pybamm_solution",
        "source": "joule_mj1_7d_forward.run_m_cycle",
        "material_volume_porosity_candidate": True,
    }
    artifacts = []
    trajectory_steps = []
    previous_m_provenance = m101_provenance
    m_records = []
    for cycle in range(102, 201):
        name = f"m_cycle_{cycle}"
        state_sha = hashlib.sha256(name.encode()).hexdigest()
        record = _accepted_record(cycle, state_sha, "M")
        record = _as_material_rpt200_record(
            record,
            starting_provenance=previous_m_provenance,
            state_path=f"{name}_state.pkl",
            state_sha=state_sha,
        )
        record["forward"]["starting_state_provenance"][
            "material_volume_porosity_candidate"] = True
        record["negative_jtot_atol_audit"] = _rpt200_component_atol(
            "m_cycle", [step["phase"] for step in record["forward"]["step_results"]],
        )
        previous_m_provenance = deepcopy(record["forward"]["continuation_state_provenance"])
        m_records.append(record)
        artifacts.append({
            "kind": "accepted_m_cycle", "name": name, "record": f"{name}.json",
            "state": f"{name}_state.pkl", "trajectory": f"{name}_trajectory.npz",
        })
        trajectory_steps.append({
            "kind": "m_cycle", "cycle_number": cycle, "status": "completed",
            "accepted_for_continuation": True, "record": record,
        })

    rpt_shapes = _rpt200_batch_shapes()
    rpt_batches = []
    rpt_audits = []
    previous_rpt_provenance = deepcopy(previous_m_provenance)
    rpt_mechanical_lam = 0.0
    for batch_index, batch_plan in enumerate(rpt_shapes):
        mode = batch_plan["mode_c_rate"]
        kind = batch_plan["kind"]
        phases = [step["phase"] for step in batch_plan["steps"]]
        name = f"rpt200_batch_{batch_index:02d}"
        state_sha = hashlib.sha256(name.encode()).hexdigest()
        record = _accepted_record(
            200, state_sha, "RPT_BATCH", batch_step_count=len(phases),
        )
        record = _as_material_rpt200_record(
            record,
            starting_provenance=previous_rpt_provenance,
            state_path=f"{name}_state.pkl",
            state_sha=state_sha,
            batch_index=batch_index,
        )
        record["batch"] = deepcopy(batch_plan)
        record["forward"]["batch"] = record["batch"]
        record["forward"]["step_results"] = [
            {"phase": phase, "event_completed": True} for phase in phases
        ]
        record["forward"]["continuation_state_provenance"].update({
            "batch_index": batch_index,
            "mode_c_rate": mode,
            "kind": kind,
            "reference_id": RPT200_REFERENCE,
        })
        record["negative_jtot_atol_audit"] = _rpt200_component_atol(
            f"rpt200_batch_{batch_index}", phases,
        )
        previous_rpt_provenance = deepcopy(record["forward"]["continuation_state_provenance"])
        rpt_mechanical_lam += record["mechanical_lam_increment_mol"]
        rpt_batches.append(record)
        rpt_audits.extend(record["negative_jtot_atol_audit"])
        artifacts.append({
            "kind": "accepted_rpt200_batch", "name": name, "record": f"{name}.json",
            "state": f"{name}_state.pkl", "trajectory": f"{name}_trajectory.npz",
        })

    aggregate_provenance = {
        "cell_id": 1,
        "completed_cycle": 200,
        "rpt_cycle": 200,
        "completed_event": "rpt200_two_mode_protocol_complete",
        "full_rpt_protocol_complete": True,
        "completed_mode_rates": [0.1, 0.5],
        "next_m_cycle": 201,
        "state_kind": "pybamm_solution",
        "protocol_code": "DMMMM",
        "reference_id": RPT200_REFERENCE,
        "source_matched": False,
        "expected_step_count": 144,
        "completed_step_count": 144,
        "expected_batch_count": 38,
        "completed_batch_count": 38,
        "conditioned_prefix_not_simulated": False,
        "scope": "full_nominal_rpt",
        "source": "joule_mj1_rpt.run_cell_1_nominal_rpt",
        "material_volume_porosity_candidate": True,
    }
    rpt_record = {
        "cell_id": 1, "rpt_cycle": 200, "reference_id": RPT200_REFERENCE,
        "status": "completed", "source_matched": False,
        "full_rpt_protocol_complete": True,
        "controller_stop_event_verified": False,
        "source_sample_time_alignment_verified": False,
        "parameter_truth_available": False, "verdict_emitted": False,
        "anchor_at_0p1c_discharge": False,
        "material_volume_porosity_candidate": True,
        "batches": rpt_batches, "accepted_batch_count": 38, "completed_step_count": 144,
        "continuation_state_provenance": aggregate_provenance,
        "negative_jtot_atol_a_m2": 1e-10, "base_atol": 1e-12,
        "negative_jtot_atol_audit": rpt_audits,
        "mechanical_lam_increment_mol": rpt_mechanical_lam,
    }
    rpt_wrapper = {
        "kind": "rpt", "rpt_cycle": 200, "status": "completed",
        "accepted_for_continuation": True, "anchor_at_0p1c_discharge": False,
        "accepted_batches": rpt_batches, "record": rpt_record,
    }
    trajectory = {
        "status": "completed", "purpose": "cell_1_m102_to_m200_then_rpt200",
        "cell_id": 1, "protocol_code": "DMMMM",
        "starting_state_provenance": m101_provenance,
        "first_m_cycle": 102, "last_m_cycle": 200, "rpt_cycle": 200,
        "planned_m_cycle_count": 99, "planned_rpt_batch_count": 38,
        "planned_rpt_step_count": 144,
        "steps": trajectory_steps + [rpt_wrapper],
        "attempted_m_cycle_count": 99, "accepted_m_cycle_count": 99,
        "attempted_rpt_batch_count": 38, "accepted_rpt_batch_count": 38,
        "completed_rpt_step_count": 144, "completed_through_cycle": 200,
        "parameter_truth_available": False, "source_matched": False,
        "verdict_emitted": False, "full_rpt_protocol_complete": True,
        "full_cell_1_trajectory_complete": False,
        "model_time_semantics": "nominal_model_time_not_measured_source_time",
        "negative_jtot_atol_a_m2": 1e-10, "base_atol": 1e-12,
        "positive_current_candidate": True, "production_solver_switched": False,
        "material_volume_porosity_candidate": True,
        "mechanical_lam_increment_mol": sum(x["mechanical_lam_increment_mol"] for x in m_records) + rpt_mechanical_lam,
        "continuation_state_provenance": aggregate_provenance,
    }
    summary = {
        "purpose": "cell_1_m101_to_rpt200_bounded_stage", "mode": "to_rpt200",
        "status": "completed_to_rpt200",
        "source_run": "results/positive_current_tail/40090",
        "source_m101_contract_sha256": RPT200_M101_CONTRACT_SHA,
        "source_execution_config_sha256": "8" * 64,
        "source_tail_contract_sha256": RPT200_TAIL_CONTRACT_SHA,
        "source_state_sha256": RPT200_SOURCE_M101_STATE_SHA,
        "source_matched": False, "parameter_truth_available": False,
        "verdict_emitted": False, "conditioned_prefix_not_simulated": True,
        "full_rpt100_replay_complete": False, "rpt200_full_protocol_complete": True,
        "rpt_protocol_attempts": 1, "rpt_batch_attempts": 38,
        "completed_rpt_step_count": 144, "m_cycle_attempts": 99,
        "accepted_m_cycle_count": 99, "accepted_rpt_batch_count": 38,
        "m102_first_cycle": 102, "m200_last_cycle": 200,
        "m201_attempts": 0, "m201_execution_authorized": False,
        "m201_eligible_for_technical_continuation": True, "training": 0,
        "full_144_step_measured_replay_complete": False,
        "negative_jtot_atol_a_m2": 1e-10, "base_atol": 1e-12,
        "negative_jtot_atol_audit": rpt_audits,
        "accepted_artifacts": artifacts, "solver_progress": None,
        "solver_provenance": _tail_solver_provenance(),
        "material_volume_porosity_candidate": True,
        "source_case": "material_volume_porosity_candidate",
        "source_material_m101_contract_sha256": RPT200_M101_CONTRACT_SHA,
        "source_closed_m101_contract_sha256": RPT200_CLOSED_M101_CONTRACT_SHA,
        "trajectory_result": trajectory,
    }
    # Settle the sole terminal step and accepted artifact record metadata.
    final_record = rpt_batches[-1]
    final_state = SimpleNamespace(all_ys=[
        np.arange(native_state_rows * 2, dtype=np.float64).reshape(native_state_rows, 2)
    ])
    final_state_bytes = pickle.dumps(final_state)
    final_state_sha = SHA(final_state_bytes)
    final_record["continuation_state"].update({
        "sha256": final_state_sha, "bytes": len(final_state_bytes),
    })
    # Keep the summary copies synchronized after replacing the final test state hash.
    accepted_batch_artifact = artifacts[-1]
    artifact_path = source_run / accepted_batch_artifact["record"]
    final_wrapper = {
        "kind": "accepted_rpt200_batch",
        "name": "rpt200_batch_37",
        "record": final_record,
        "continuation_state": final_record["continuation_state"],
        "trajectory": {"path": "rpt200_batch_37_trajectory.npz", "sha256": "9" * 64,
                       "bytes": 128, "series_count": len(final_record["forward"]["step_results"]) * 5},
    }
    artifact_path.write_text(json.dumps(final_wrapper))
    (source_run / "rpt200_batch_37_state.pkl").write_bytes(final_state_bytes)
    summary_path = source_run / "summary.json"
    summary_bytes = json.dumps(summary).encode()
    summary_path.write_bytes(summary_bytes)
    m101_state_sha = RPT200_SOURCE_M101_STATE_SHA
    m101_source_run = "results/positive_current_tail/40090"
    source_checkpoint = {
        "source_run": m101_source_run,
        "source_summary": f"{m101_source_run}/summary.json",
        "source_manifest": f"{m101_source_run}/source_manifest.json",
        "source_state": f"{m101_source_run}/m101_state.pkl",
        "source_summary_sha256": "a" * 64,
        "source_manifest_sha256": "b" * 64,
        "source_state_sha256": m101_state_sha,
        "source_git_head": "c" * 40,
        "source_slurm_job_id": "40090",
        "source_summary_status": "completed_m101_technical_cycle",
        "source_case": "M101", "source_cycle": 101,
        "source_manifest_role": "source_run_manifest",
        "source_state_position": "completed_dfn_cycle_before_accepted_boundary_remap",
        "source_protocol_code": "M",
        "material_volume_porosity_candidate": True,
    }
    m101_artifacts = {
        "source_summary": {"path": source_checkpoint["source_summary"], "sha256": "a" * 64},
        "source_manifest": {"path": source_checkpoint["source_manifest"], "sha256": "b" * 64},
        "source_run_audit": {"path": f"{m101_source_run}/run_audit.json", "sha256": "c" * 64},
        "source_terminal_audit": {"path": f"{m101_source_run}/terminal_audit.json", "sha256": "d" * 64},
        "source_state": {"path": source_checkpoint["source_state"], "sha256": m101_state_sha},
    }
    solver = _tail_solver_provenance()
    manifest = {
        "stage": "before_first_m102_numerical_attempt",
        "purpose": "cell_1_m101_to_rpt200_bounded_stage",
        "slurm_job_id": "40113", "git_head": "e" * 40,
        "config_sha256": RPT200_CONFIG_SHA,
        "to_rpt200_contract_sha256": RPT200_CONTRACT_SHA,
        "source_run": m101_source_run,
        "source_m101_contract_sha256": RPT200_M101_CONTRACT_SHA,
        "source_material_m101_contract_sha256": RPT200_M101_CONTRACT_SHA,
        "source_closed_m101_contract_sha256": RPT200_CLOSED_M101_CONTRACT_SHA,
        "source_execution_config_sha256": "8" * 64,
        "source_tail_contract_sha256": RPT200_TAIL_CONTRACT_SHA,
        "source_artifacts": m101_artifacts,
        "source_checkpoint_metadata": source_checkpoint,
        "source_m101_provenance": m101_provenance,
        "source_validation_provenance": m101_provenance,
        "source_validation": "json_only_material_m101_gate_passed",
        "source_parameter_bundle_sha256": {"posterior_sha256": "f" * 64, "observation_sha256": "a" * 64},
        "parameter_bundle_sha256": {"posterior_sha256": "f" * 64, "observation_sha256": "a" * 64},
        "solver_runtime_versions": solver["versions"],
        "solver_recipe_source": "configs/joule_mj1_7d_rpt_derivative_context.json",
        "solver_recipe_sha256": RPT200_RECIPE_SHA,
        "source_solver_recipe_source": "configs/joule_mj1_7d_rpt_derivative_context.json",
        "source_solver_recipe_sha256": RPT200_RECIPE_SHA,
        "expected_solver_provenance": solver,
        "solver_provenance": solver,
        "component_atol": {
            "negative_jtot_atol_a_m2": 1e-10,
            "base_atol": 1e-12,
            "cv_current_atol": 1e-12,
            "error_control_changed": True,
            "root_and_calc_ic_options_changed": False,
            "numerical_path_equivalence_claimed": False,
            "precision_equivalence_claimed": False,
        },
        "scope": {
            "first_m_cycle": 102, "last_m_cycle": 200, "maximum_m_cycle_attempts": 99,
            "rpt_cycle": 200, "maximum_rpt_protocol_attempts": 1,
            "maximum_rpt_batch_attempts": 38, "maximum_rpt_step_attempts": 144,
            "maximum_m201_attempts": 0, "m201_execution_authorized": False,
            "m201_attempts": 0, "training": 0, "production_solver_switched": False,
        },
        "material_volume_porosity_candidate": True,
        "source_case": "material_volume_porosity_candidate",
        "reference_id": RPT200_REFERENCE,
        "source_material_m101_contract_sha256": RPT200_M101_CONTRACT_SHA,
        "source_closed_m101_contract_sha256": RPT200_CLOSED_M101_CONTRACT_SHA,
        "runtime_sources_sha256": {"src/degradation/joule_mj1_checkpoint.py": "b" * 64},
    }
    manifest_path = source_run / "source_manifest.json"
    manifest_bytes = json.dumps(manifest).encode()
    manifest_path.write_bytes(manifest_bytes)
    final_batch_project_path = (source_run / accepted_batch_artifact["record"]).relative_to(project).as_posix()
    return {
        "project_root": project,
        "source_run": "results/positive_current_tail/40113",
        "source_summary": "results/positive_current_tail/40113/summary.json",
        "source_manifest": "results/positive_current_tail/40113/source_manifest.json",
        "source_state": "results/positive_current_tail/40113/rpt200_batch_37_state.pkl",
        "source_final_batch_artifact": final_batch_project_path,
        "source_summary_sha256": SHA(summary_bytes),
        "source_manifest_sha256": SHA(manifest_bytes),
        "source_state_sha256": final_state_sha,
        "source_final_batch_artifact_sha256": SHA(artifact_path.read_bytes()),
        "rpt_reference": _rpt200_reference(),
        "amount_tolerance_mol": 2e-9,
        "expected_source_job_id": "40113",
        "expected_execution_config_sha256": RPT200_CONFIG_SHA,
        "expected_to_rpt200_contract_sha256": RPT200_CONTRACT_SHA,
        "expected_m101_contract_sha256": RPT200_M101_CONTRACT_SHA,
        "expected_closed_m101_contract_sha256": RPT200_CLOSED_M101_CONTRACT_SHA,
        "expected_source_tail_contract_sha256": RPT200_TAIL_CONTRACT_SHA,
        "expected_solver_recipe_sha256": RPT200_RECIPE_SHA,
        "expected_solver_provenance": solver,
        "material_volume_porosity_candidate": True,
    }, summary, manifest


def _rpt200_validation_kwargs(inputs):
    return {key: value for key, value in inputs.items() if key in {
        "rpt_reference", "amount_tolerance_mol", "source_state_sha256", "expected_source_job_id",
        "expected_execution_config_sha256", "expected_to_rpt200_contract_sha256",
        "expected_m101_contract_sha256", "expected_closed_m101_contract_sha256",
        "expected_source_tail_contract_sha256", "expected_solver_recipe_sha256",
        "expected_solver_provenance", "material_volume_porosity_candidate",
    }} | {"source_state_path": "rpt200_batch_37_state.pkl"}


def test_pure_completed_rpt200_validator_returns_aggregate_provenance_and_final_batch(tmp_path):
    inputs, summary, manifest = _completed_rpt200_files(tmp_path)
    validated = module.validate_completed_rpt200_checkpoint(
        summary, manifest, **_rpt200_validation_kwargs(inputs),
    )
    assert validated["provenance"]["full_rpt_protocol_complete"] is True
    assert validated["provenance"]["material_volume_porosity_candidate"] is True
    assert validated["provenance"]["conditioned_prefix_not_simulated"] is False
    assert validated["record"]["accepted_batch_count"] == 38
    assert validated["final_batch_record"]["batch"]["batch_index"] == 37
    assert validated["final_batch_record"]["forward"]["continuation_state_provenance"][
        "full_rpt_protocol_complete"] is False


def test_completed_rpt200_loader_reuses_final_batch_loader_without_remap(tmp_path, monkeypatch):
    inputs, summary, _ = _completed_rpt200_files(tmp_path)
    _install_cloudpickle_stub(monkeypatch)
    cache_calls = _install_cache_stub(monkeypatch)
    loader_calls = []
    original_loader = module.load_coupled_checkpoint

    def capture_loader(**kwargs):
        loader_calls.append(kwargs.copy())
        return original_loader(**kwargs)

    monkeypatch.setattr(module, "load_coupled_checkpoint", capture_loader)
    checkpoint = module.load_completed_rpt200_checkpoint(**inputs)
    assert len(loader_calls) == 1
    assert loader_calls[0]["case_name"] == "rpt200_batch_37"
    assert loader_calls[0]["completed_cycle"] == 200
    assert loader_calls[0]["batch_index"] == 37
    assert checkpoint.record["batch"]["batch_index"] == 37
    assert checkpoint.record["forward"]["continuation_state_provenance"][
        "full_rpt_protocol_complete"] is False
    assert checkpoint.provenance == summary["trajectory_result"]["continuation_state_provenance"]
    assert checkpoint.source_metadata["full_rpt_protocol_complete"] is True
    assert checkpoint.source_metadata["material_volume_porosity_candidate"] is True
    assert checkpoint.mechanical_lam_increment_mol == pytest.approx(
        summary["trajectory_result"]["steps"][-1]["record"]["mechanical_lam_increment_mol"]
    )
    assert checkpoint.native_state.all_ys[-1].shape[0] == 181
    assert checkpoint.native_state_position == "saved_native_before_boundary_remap"
    assert len(cache_calls) == 1


@pytest.mark.parametrize(
    "mutation",
    ["m_cycle_count", "rpt_batch_count", "material_flag", "aggregate_provenance", "physical_gate", "atol_map"],
)
def test_completed_rpt200_validator_rejects_incomplete_source_before_state_load(tmp_path, monkeypatch, mutation):
    inputs, summary, manifest = _completed_rpt200_files(tmp_path)
    if mutation == "m_cycle_count":
        summary["trajectory_result"]["steps"].pop(4)
    elif mutation == "rpt_batch_count":
        summary["trajectory_result"]["steps"][-1]["record"]["batches"].pop()
    elif mutation == "material_flag":
        manifest["material_volume_porosity_candidate"] = False
    elif mutation == "aggregate_provenance":
        summary["trajectory_result"]["continuation_state_provenance"][
            "full_rpt_protocol_complete"] = False
    elif mutation == "physical_gate":
        summary["trajectory_result"]["steps"][-1]["record"]["batches"][-1][
            "dryout_observables"]["minimum_local_concentration_mol_m3"][
                "plated_lithium_concentration_mol_m3"] = -2e-12
    else:
        summary["trajectory_result"]["steps"][-1]["record"]["batches"][-1][
            "negative_jtot_atol_audit"][-1]["state_count"] = 180
    _install_cloudpickle_stub(monkeypatch)
    monkeypatch.setattr(CLOUDPICKLE_STUB, "loads", lambda *_: pytest.fail("decoded unqualified RPT200 state"))
    with pytest.raises(ValueError):
        module.validate_completed_rpt200_checkpoint(
            summary, manifest, **_rpt200_validation_kwargs(inputs),
        )


def test_completed_rpt200_loader_rejects_mismatched_final_artifact_before_cloudpickle(tmp_path, monkeypatch):
    inputs, _, _ = _completed_rpt200_files(tmp_path)
    artifact = inputs["project_root"] / inputs["source_final_batch_artifact"]
    wrapper = json.loads(artifact.read_text())
    wrapper["record"]["handoff"]["target_fraction"] = 0.97
    artifact.write_text(json.dumps(wrapper))
    inputs["source_final_batch_artifact_sha256"] = SHA(artifact.read_bytes())
    _install_cloudpickle_stub(monkeypatch)
    monkeypatch.setattr(CLOUDPICKLE_STUB, "loads", lambda *_: pytest.fail("decoded mismatched final batch"))
    with pytest.raises(ValueError, match="final batch artifact"):
        module.load_completed_rpt200_checkpoint(**inputs)


def test_completed_rpt200_loader_rejects_native_rows_different_from_final_cv_audit(tmp_path, monkeypatch):
    inputs, _, _ = _completed_rpt200_files(tmp_path, native_state_rows=180)
    _install_cloudpickle_stub(monkeypatch)
    _install_cache_stub(monkeypatch)
    with pytest.raises(ValueError, match="final CV audit"):
        module.load_completed_rpt200_checkpoint(**inputs)
