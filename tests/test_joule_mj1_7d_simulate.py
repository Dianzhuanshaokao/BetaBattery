from __future__ import annotations

import json
from contextlib import nullcontext
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import joule_mj1_7d_simulate as module


def test_unapproved_contract_stops_before_fixed_input_or_output(tmp_path, monkeypatch, capsys):
    contract_path = tmp_path / "contract.json"
    contract_path.write_text(json.dumps({
        "purpose": "joule_mj1_7d_conditional_candidate_simulation",
        "execution_approved": False,
    }))
    output_path = tmp_path / "new-output"
    monkeypatch.setattr(
        module, "_execute_approved_contract",
        lambda *_args, **_kwargs: pytest.fail("disabled contract reached input/model/output path"),
    )

    status = module.main([
        "--config", str(contract_path), "--output-dir", str(output_path),
    ])

    assert status == 2
    assert not output_path.exists()
    assert "execution_approved" in capsys.readouterr().err


def test_candidate_design_preserves_mode_control_and_explicit_prior_draws():
    config_path = Path("configs/joule_mj1_7d_simulation.json")
    contract = json.loads(config_path.read_text())
    prior_path = Path(contract["source_contracts"]["prior_config"])
    prior = json.loads(prior_path.read_text())

    candidates = module._validate_candidate_design(contract, prior)

    assert len(candidates) == 8
    assert candidates[0]["candidate_id"] == 0
    assert candidates[0]["role"] == "feasibility_seed"
    assert candidates[0]["seven_d_log10"] == [entry["center"] for entry in prior]
    assert all(item["role"] == "explicit_prior_draw" for item in candidates[1:])
    assert all(len(item["seven_d_log10"]) == 7 for item in candidates)
    assert contract["candidate_design"]["control_is_iid_prior_draw"] is False


def test_approved_memory_copy_passes_complete_json_and_sha_preflight_without_model_access():
    contract = json.loads(Path("configs/joule_mj1_7d_simulation.json").read_text())
    contract["execution_approved"] = True
    contract["budget_consumed"] = False  # Synthetic in-memory preflight, no run.
    contract["authorization"] = {
        "source": "test-only synthetic approval",
        "scope": "JSON and source-byte validation only; no model or numerical execution",
    }
    contract["source_code_sha256"] = {
        relative: module._sha256(module.PROJECT_ROOT / relative)
        for relative in module._REQUIRED_SOURCE_CODE
    }

    loaded = module._validate_global_contract(contract)

    assert len(loaded["candidates"]) == 8
    assert loaded["solver_recipe"]["budget_consumed"]["slurm_job_id"] == "39262"
    assert loaded["base_pilot"]["draw_index"] == 942


def test_consumed_budget_rejects_a_stale_execution_approval_before_input_access():
    contract = {
        "purpose": module.PURPOSE, "method_approved": True,
        "execution_approved": True, "budget_consumed": True,
    }
    with pytest.raises(module.ContractError, match="already consumed"):
        module._validate_global_contract(contract)


def test_accepted_step_writer_uses_existing_artifact_kinds_and_names(monkeypatch, tmp_path):
    calls = []

    def fake_writer(output, kind, record, solved, name):
        calls.append((output, kind, name, solved["continuation_solution"]))
        return {"kind": kind, "name": name}

    monkeypatch.setitem(
        sys.modules,
        "scripts.joule_mj1_7d_acceptance",
        SimpleNamespace(save_to_rpt200_acceptance=fake_writer),
    )
    state = object()
    m_record = {"forward": {"status": "completed"}}
    rpt_record = {"forward": {"status": "completed"}, "batch": {"batch_index": 37}}

    m_artifact = module._persist_accepted_step(
        tmp_path, {"kind": "m_cycle", "cycle": 101, "record": m_record}, state,
    )
    rpt_artifact = module._persist_accepted_step(
        tmp_path, {"kind": "rpt_batch", "cycle": 200, "record": rpt_record}, state,
    )

    assert calls[0][1:3] == ("accepted_m_cycle", "m_cycle_101")
    assert calls[1][1:3] == ("accepted_rpt200_batch", "rpt200_batch_37")
    assert calls[0][3] is state and calls[1][3] is state
    assert m_artifact["kind"] == "accepted_m_cycle"
    assert rpt_artifact["kind"] == "accepted_rpt200_batch"
    with pytest.raises(module.ContractError, match="unsupported accepted-step"):
        module._persist_accepted_step(tmp_path, {"kind": "other"}, state)


def _completed_rpt_record(cycle):
    return {
        "status": "completed",
        "cell_id": 1,
        "rpt_cycle": cycle,
        "full_rpt_protocol_complete": True,
        "accepted_batch_count": 20 if cycle == 100 else 38,
        "completed_step_count": 74 if cycle == 100 else 144,
        "source_matched": False,
    }


def _completion_event(cycle):
    return {
        "kind": "rpt_complete",
        "cycle": cycle,
        "record": _completed_rpt_record(cycle),
        "source_matched": False,
    }


def _batch_event(cycle, batch_index):
    return {
        "kind": "rpt_batch",
        "cycle": cycle,
        "record": {
            "forward": {"status": "completed"},
            "batch": {"batch_index": batch_index},
        },
    }


def _m_cycle_event(cycle):
    return {
        "kind": "m_cycle",
        "cycle": cycle,
        "record": {"forward": {"status": "completed"}},
    }


@pytest.mark.parametrize("cycle", [100, 200, 300, 400, 500])
def test_rpt_complete_callback_is_acknowledged_without_a_second_step_artifact(cycle, tmp_path):
    state = object()

    artifact = module._persist_accepted_step(
        tmp_path,
        {
            "kind": "rpt_complete",
            "cycle": cycle,
            "record": _completed_rpt_record(cycle),
            "source_matched": False,
        },
        state,
    )

    assert artifact["kind"] == "rpt_complete_acknowledged"
    assert artifact["cycle"] == cycle
    assert artifact["persisted_step_artifact"] is False
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("event", [
    {"kind": "rpt_complete", "cycle": 100, "record": {"rpt_cycle": 100}},
    {"kind": "rpt_complete", "cycle": 100, "record": {
        "rpt_cycle": 100, "full_rpt_protocol_complete": False,
    }},
    {"kind": "rpt_complete", "cycle": 100, "record": {
        "rpt_cycle": 200, "full_rpt_protocol_complete": True,
    }},
    {"kind": "rpt_complete", "cycle": 101, "record": {
        "rpt_cycle": 101, "full_rpt_protocol_complete": True,
    }},
    {"kind": "rpt_complete", "cycle": True, "record": {
        "rpt_cycle": True, "full_rpt_protocol_complete": True,
    }},
    {"kind": "rpt_completed", "cycle": 500, "record": {
        "rpt_cycle": 500, "full_rpt_protocol_complete": True,
    }},
])
def test_incomplete_or_unknown_completion_callbacks_still_raise(event, tmp_path):
    with pytest.raises(module.ContractError):
        module._persist_accepted_step(tmp_path, event, object())
    assert list(tmp_path.iterdir()) == []


def test_source_manifest_snapshots_the_complete_contract(tmp_path):
    contract = json.loads(Path("configs/joule_mj1_7d_simulation.json").read_text())
    module._write_source_manifest(
        tmp_path,
        contract,
        config_path=Path("configs/joule_mj1_7d_simulation.json"),
        config_sha256="a" * 64,
    )

    manifest = json.loads((tmp_path / "source_manifest.json").read_text())
    assert manifest["contract_snapshot"] == contract
    assert manifest["config_sha256"] == "a" * 64




def test_solver_recipe_runtime_gate_preflights_versions_without_constructing_solver(monkeypatch):
    versions = {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"}
    validated = []
    constructed = []
    diagnostic = SimpleNamespace(
        make_solver=lambda *_args, **_kwargs: constructed.append(True),
        runtime_versions=lambda: versions,
        validate_runtime_versions=lambda actual: validated.append(actual),
    )
    monkeypatch.setitem(sys.modules, "pybamm", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "calibration.joule_mj1_7d_solver_recipe", diagnostic)
    loaded = {
        "solver_recipe": {
            "effective_solver": {
                "versions": versions,
                "effective_options": {f"option_{i}": i for i in range(36)},
            },
        },
        "base_pilot": {
            "solver": {
                "kind": "CasadiSolver", "mode": "safe",
                "rtol": 1e-7, "atol": 1e-12,
            },
        },
    }
    fixed_inputs = {}

    provenance = module._attach_solver_factory(fixed_inputs, loaded)

    assert provenance == []
    assert validated == [versions]
    assert callable(fixed_inputs["solver_factory"])
    assert constructed == []


def test_fixed_candidate_runner_attempts_each_registered_id_once_and_continues(tmp_path, monkeypatch):
    contract = json.loads(Path("configs/joule_mj1_7d_simulation.json").read_text())
    fixed_inputs = {
        "eleven_d_draw": object(),
        "mechanistic_state": object(),
        "reservoir_state": object(),
        "plating_state_scale_mol_m3": 1e-5,
        "function_overrides": {},
        "initial_boundary": object(),
        "reference": {},
        "method_contract": {},
        "observed": {},
        "solver_factory": lambda: pytest.fail("fake run attempted solver construction"),
        "max_step_duration": "48 hours",
        "var_pts": {"x_n": 5},
        "amount_tolerance_mol": 2e-9,
        "volume_tolerance_m3": 1e-11,
        "ec_partial_molar_volume_m3_mol": 6.667e-5,
        "positive_current_candidate": True,
        "material_volume_porosity_candidate": True,
        "negative_jtot_atol_a_m2": 1e-10,
    }
    calls = []
    saved = []

    def fake_simulator(**kwargs):
        phi = kwargs["log10_7d_values"]
        calls.append(tuple(phi))
        kwargs["on_accepted_step"](
            {"kind": "m_cycle", "cycle": 101, "record": {"accepted_for_continuation": True}},
            object(),
        )
        failed = kwargs["seven_d_role"] == "explicit_prior_draw" and len(calls) == 2
        return {
            "status": "stopped_at_m_cycle_failure" if failed else "completed",
            "candidate_identity": {"draw_index": 942},
            "trajectory": {
                "status": "stopped_at_m_cycle_failure" if failed else "completed",
                "full_cell_1_trajectory_complete": False,
                "full_rpt_protocol_complete": False,
                "positive_current_candidate": True,
                "material_volume_porosity_candidate": True,
                "steps": [
                    {"kind": "m_cycle", "cycle_number": 101, "accepted_for_continuation": True},
                    *([{"kind": "m_cycle", "cycle_number": 102,
                        "accepted_for_continuation": False,
                        "record": {
                            "forward": {
                                "status": "m_cycle_acceptance_rejected",
                                "failure_traceback": "nested original traceback",
                                "step_results": [{
                                    "status": "rejected",
                                    "whole_cell_lithium_balance_residual_mol": 2e-9,
                                    "raw_state_array": np.arange(500),
                                }],
                            },
                            "boundary_update": {
                                "accepted": False,
                                "rejection_reasons": ["registered volume gate"],
                                "volume_residual_m3": 2e-11,
                            },
                        }}] if failed else []),
                ],
            },
            "prediction": {
                "prediction_available": {"cycling_discharge_capacity_ah": [True, False]},
                "cycling_discharge_capacity_ah": np.asarray([3.0, np.nan]),
                "source_matched": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            },
            "comparison": {"comparison_is_partial": True},
            "source_matched": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    monkeypatch.setattr(module, "simulate_cell_1_7d_candidate", fake_simulator)
    monkeypatch.setattr(
        module,
        "_persist_accepted_step",
        lambda candidate_dir, event, state: saved.append((candidate_dir.name, event["cycle"])),
    )
    output = tmp_path / "job-40165"
    output.mkdir()
    contract_sha = "a" * 64

    summary = module._run_fixed_candidates(
        contract,
        fixed_inputs,
        output,
        contract_sha256=contract_sha,
        job_id="40165",
    )

    assert len(calls) == 8
    assert len(set(calls)) == 8
    assert len(saved) == 8
    assert all((output / f"candidate_{index:02d}" / "README.md").is_file() for index in range(8))
    assert summary["terminal_candidate_count"] == 8
    assert summary["failed_candidate_ids"] == [1]
    assert summary["dataset_ready_for_training"] is False
    failed = json.loads((output / "candidate_01" / "summary.json").read_text())
    assert failed["status"] == "stopped_at_m_cycle_failure"
    assert failed["trajectory"]["full_cell_1_trajectory_complete"] is False
    assert failed["trajectory"]["full_rpt_protocol_complete"] is False
    assert failed["trajectory"]["material_volume_porosity_candidate"] is True
    assert failed["trajectory"]["steps"][-1]["accepted_for_continuation"] is False
    failure_diagnostics = failed["trajectory"]["steps"][-1]["failure_diagnostics"]
    assert failure_diagnostics["forward"]["failure_traceback"] == "nested original traceback"
    assert failure_diagnostics["boundary_update"]["rejection_reasons"] == ["registered volume gate"]
    assert failure_diagnostics["boundary_update"]["volume_residual_m3"] == 2e-11
    assert "raw_state_array" not in json.dumps(failure_diagnostics)
    assert failed["prediction"]["cycling_discharge_capacity_ah"] == [3.0, None]
    assert failed["prediction"]["prediction_available"]["cycling_discharge_capacity_ah"] == [True, False]


def test_accepted_step_storage_error_stops_the_whole_job_even_if_runner_catches_it(tmp_path, monkeypatch):
    contract = json.loads(Path("configs/joule_mj1_7d_simulation.json").read_text())
    calls = []
    fixed_inputs = {
        "eleven_d_draw": object(),
        "mechanistic_state": object(),
        "reservoir_state": object(),
        "plating_state_scale_mol_m3": 1e-5,
        "function_overrides": {},
        "initial_boundary": object(),
        "reference": {},
        "method_contract": {},
        "observed": {},
        "solver_factory": lambda: pytest.fail("fake runner attempted solver construction"),
        "max_step_duration": "48 hours",
        "var_pts": {"x_n": 5},
        "amount_tolerance_mol": 2e-9,
        "volume_tolerance_m3": 1e-11,
        "ec_partial_molar_volume_m3_mol": 6.667e-5,
        "positive_current_candidate": True,
        "material_volume_porosity_candidate": True,
        "negative_jtot_atol_a_m2": 1e-10,
    }

    def fake_simulator(**kwargs):
        calls.append(kwargs["seven_d_role"])
        try:
            kwargs["on_accepted_step"](
                {"kind": "m_cycle", "cycle": 101, "record": {}}, object(),
            )
        except module.StorageFailure:
            pass
        return {"status": "stopped_at_m_cycle_failure", "trajectory": {"steps": []}}

    def fail_persist(*_args):
        raise module.StorageFailure("disk failed")

    monkeypatch.setattr(module, "simulate_cell_1_7d_candidate", fake_simulator)
    monkeypatch.setattr(module, "_persist_accepted_step", fail_persist)
    output = tmp_path / "job-40165"
    output.mkdir()

    with pytest.raises(module.StorageFailure, match="disk failed"):
        module._run_fixed_candidates(
            contract, fixed_inputs, output,
            contract_sha256="a" * 64, job_id="40165",
        )

    assert calls == ["feasibility_seed"]
    assert not (output / "candidate_01").exists()


def test_fixed_candidate_runner_forwards_rpt_complete_to_the_shared_persister(
    tmp_path, monkeypatch,
):
    contract = json.loads(Path("configs/joule_mj1_7d_simulation.json").read_text())
    written = []
    kinds = []
    original = module._persist_accepted_step

    def spy(candidate_dir, event, state):
        kinds.append(event.get("kind"))
        return original(candidate_dir, event, state)

    def fake_writer(output, kind, record, solved, name):
        written.append((kind, name))
        return {"kind": kind, "name": name}

    def fake_simulator(**kwargs):
        callback = kwargs["on_accepted_step"]
        state = object()
        callback(_batch_event(100, 19), state)
        callback(_completion_event(100), state)
        callback(_m_cycle_event(101), state)
        callback(_completion_event(200), state)
        callback(_batch_event(500, 37), state)
        callback(_completion_event(500), state)
        return {
            "status": "completed",
            "trajectory": {
                "status": "completed",
                "full_cell_1_trajectory_complete": True,
                "steps": [],
            },
            "prediction": {},
            "comparison": {},
        }

    monkeypatch.setattr(module, "_persist_accepted_step", spy)
    monkeypatch.setattr(module, "simulate_cell_1_7d_candidate", fake_simulator)
    monkeypatch.setitem(
        sys.modules,
        "scripts.joule_mj1_7d_acceptance",
        SimpleNamespace(save_to_rpt200_acceptance=fake_writer),
    )
    output = tmp_path / "job-stub"
    output.mkdir()

    summary = module._run_fixed_candidates(
        contract,
        {"solver_factory": lambda: pytest.fail("runner constructed a solver")},
        output,
        contract_sha256="b" * 64,
        job_id="stub",
        candidates=[{
            "candidate_id": 8,
            "role": "explicit_prior_draw",
            "seven_d_log10": [0.0] * 7,
            "source": "test",
        }],
    )

    terminal = json.loads((output / "candidate_08" / "terminal.json").read_text())
    assert kinds == [
        "rpt_batch", "rpt_complete", "m_cycle", "rpt_complete", "rpt_batch", "rpt_complete",
    ]
    assert written == [
        ("accepted_rpt100_batch", "rpt100_batch_19"),
        ("accepted_m_cycle", "m_cycle_101"),
        ("accepted_rpt500_batch", "rpt500_batch_37"),
    ]
    assert terminal["accepted_record_count"] == 3
    assert summary["failed_candidate_ids"] == []
    assert summary["parameter_truth_available"] is False
    assert summary["verdict_emitted"] is False
    assert summary["dataset_ready_for_training"] is False


def test_lab_storage_preflight_falls_back_before_any_candidate(tmp_path, monkeypatch):
    lab_root = tmp_path / "lab"
    monkeypatch.setattr(module, "LAB_SIMULATION_ROOT", lab_root)
    checked_paths = []

    def disk_usage(path):
        checked_paths.append(path)
        free = module.MINIMUM_FREE_BYTES - 1 if len(checked_paths) == 1 else module.MINIMUM_FREE_BYTES
        return SimpleNamespace(free=free)

    monkeypatch.setattr(
        module.shutil, "disk_usage", disk_usage,
    )
    requested = lab_root / "joule_mj1_7d_simulation" / "40165"
    results = tmp_path / "results"

    destination, warnings = module._prepare_output(requested, "40165", results_root=results)

    assert destination == results / "degradation_priors/joule_mj1_7d_simulation/40165"
    assert (destination / "README.md").is_file()
    assert not list(destination.glob(".write_probe_*.tmp"))
    assert warnings and "lab storage unavailable" in warnings[0]
    assert not requested.exists()
    assert len(checked_paths) == 2


























def test_rpt_record_counts_are_aggregated_before_compaction():
    steps = [{"kind": "rpt", "rpt_cycle": 100, "record": {
        "accepted_batch_count": 20, "completed_step_count": 74,
    }}]
    for cycle in range(101, 501):
        steps.append({"kind": "m_cycle", "cycle_number": cycle, "record": {}})
        if cycle in {200, 300, 400, 500}:
            steps.append({"kind": "rpt", "rpt_cycle": cycle, "record": {
                "accepted_batch_count": 38, "completed_step_count": 144,
            }})
    raw = {"status": "completed", "steps": steps}

    compact = module._compact_trajectory_with_rpt_record_counts(raw)

    assert compact["accepted_rpt_batch_count"] == 172
    assert compact["completed_rpt_step_count"] == 650
    assert "record" not in compact["steps"][0]
    assert raw["steps"][0]["record"]["accepted_batch_count"] == 20
