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
        "scripts.joule_mj1_7d_rpt_pilot",
        SimpleNamespace(_save_to_rpt200_acceptance=fake_writer),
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
        _make_solver=lambda *_args, **_kwargs: constructed.append(True),
        _runtime_versions=lambda: versions,
        _validate_runtime_versions=lambda actual: validated.append(actual),
    )
    monkeypatch.setitem(sys.modules, "pybamm", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "scripts.joule_mj1_7d_rpt_diagnostic", diagnostic)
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


def test_solver_recipe_runtime_gate_preflights_versions_without_constructing_solver(monkeypatch):
    versions = {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"}
    validated = []
    constructed = []
    diagnostic = SimpleNamespace(
        _make_solver=lambda *_args, **_kwargs: constructed.append(True),
        _runtime_versions=lambda: versions,
        _validate_runtime_versions=lambda actual: validated.append(actual),
    )
    monkeypatch.setitem(sys.modules, "pybamm", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "scripts.joule_mj1_7d_rpt_diagnostic", diagnostic)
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
        "scripts.joule_mj1_7d_rpt_pilot",
        SimpleNamespace(_save_to_rpt200_acceptance=fake_writer),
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


def test_sbatch_pins_the_approved_cpu_resource_scope_without_running_it():
    script = Path("slurm/joule_mj1_7d_simulate.sbatch").read_text()
    assert "#SBATCH --partition=CPUcompute" in script
    assert "#SBATCH --nodelist=c9" in script
    assert "#SBATCH --cpus-per-task=4" in script
    assert "#SBATCH --time=24:00:00" in script
    assert "#SBATCH --no-requeue" in script
    assert '[[ "$1" == "--rpt-batch-diagnostic" ]]' in script
    assert '[[ "$1" == "--candidate-trajectory-verification" ]]' in script
    assert 'usage: $0 [--rpt-batch-diagnostic|--candidate-trajectory-verification|--ic-step-context]' in script
    assert '"${diagnostic_args[@]}"' in script
    assert 'output_dir="/data/lab/simulation/BetaBattery/joule_mj1_7d_simulation/${SLURM_JOB_ID}"' in script
    assert 'output_dir="/data/lab/simulation/BetaBattery/joule_mj1_7d_rpt_batch_diagnostic/${SLURM_JOB_ID}"' in script
    assert 'output_dir="/data/lab/simulation/BetaBattery/joule_mj1_7d_candidate_trajectory_verification/${SLURM_JOB_ID}"' in script
    executable_lines = "\n".join(
        line for line in script.splitlines() if not line.startswith("#SBATCH")
    )
    assert "sbatch" not in executable_lines.lower()


def _rpt_batch_diagnostic_contract_with_current_source_hashes():
    contract = json.loads(Path("configs/joule_mj1_7d_simulation.json").read_text())
    source_files = set(contract["source_code_sha256"])
    source_files.add("src/degradation/joule_mj1_idaklu_diagnostic.py")
    contract["rpt_batch_diagnostic"]["source_code_sha256"] = {
        relative: module._sha256(module.PROJECT_ROOT / relative)
        for relative in sorted(source_files)
    }
    return contract


def test_rpt_batch_diagnostic_rejects_unapproved_method_before_source_or_output(
    tmp_path, monkeypatch, capsys,
):
    output = tmp_path / "rpt-diagnostic"
    monkeypatch.setattr(
        module,
        "preflight_rpt_batch_diagnostic_sources",
        lambda *_args, **_kwargs: pytest.fail("method gate accessed source artifacts"),
        raising=False,
    )
    monkeypatch.setattr(
        module,
        "_prepare_output",
        lambda *_args, **_kwargs: pytest.fail("method gate accessed output"),
        raising=False,
    )
    for name in ("_project_file", "_read_bound_source_json", "_validate_common_source_contract", "_sha256"):
        monkeypatch.setattr(
            module,
            name,
            lambda *_args, _name=name, **_kwargs: pytest.fail(
                f"method gate accessed source helper {_name}"
            ),
        )

    contract = json.loads(Path("configs/joule_mj1_7d_simulation.json").read_text())
    contract["rpt_batch_diagnostic"]["method_approved"] = False
    config_path = tmp_path / "unapproved-method.json"
    config_path.write_text(json.dumps(contract))
    status = module.main([
        "--config", str(config_path),
        "--output-dir", str(output), "--rpt-batch-diagnostic",
    ])

    assert status == 2
    assert not output.exists()
    assert "method approval" in capsys.readouterr().err


def test_rpt_batch_diagnostic_fixed_identity_gate_precedes_checkpoint_loader(
    monkeypatch, tmp_path,
):
    contract = json.loads(Path("configs/joule_mj1_7d_simulation.json").read_text())
    child = contract["rpt_batch_diagnostic"]
    child.update({
        "method_approved": True,
        "execution_approved": True,
        "authorization": {"source": "synthetic test", "scope": "fake only"},
        "budget_consumed": False,
    })
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(contract))
    draw_fields = {
        "cell_id": 1, "rpt_cycle": 100, "draw_index": 942,
        "parameter_semantics": "current_RPT_effective_parameters_not_BOL",
        "parameter_names": [f"p{i}" for i in range(11)], "source_member": "D/D_1.csv",
        "posterior_sha256": "a" * 64, "observation_sha256": "b" * 64,
        "training_manifest_sha256": "c" * 64,
    }
    expected_identity = {
        **draw_fields, "physical_values": [1.0] * 11,
        "mechanistic_state": {"state": 1}, "reservoir_state": {"reservoir": 2},
        "initial_boundary": {"boundary": 3}, "plating_state_scale_mol_m3": 1e-5,
        "seven_d_role": "explicit_prior_draw", "seven_d_log10_values": [-1.0] * 7,
        "positive_current_candidate": True, "material_volume_porosity_candidate": True,
        "negative_jtot_atol_a_m2": 1e-10, "function_hypotheses": {},
    }
    fake_source = {
        "loaded_contract_inputs": {}, "candidate_identity": expected_identity,
        "candidate_summary": {"candidate_identity": expected_identity},
        "candidate": {"role": "explicit_prior_draw", "seven_d_log10": [-1.0] * 7},
    }
    monkeypatch.setattr(module, "preflight_rpt_batch_diagnostic_sources", lambda *_: fake_source)
    monkeypatch.setattr(
        module, "_build_fixed_inputs",
        lambda *_args, **_kwargs: {
            "eleven_d_draw": SimpleNamespace(
                **{**draw_fields, "physical_values": tuple([2.0] * 11),
                   "parameter_names": tuple(draw_fields["parameter_names"])},
            ),
        },
    )
    prepared_output = tmp_path / "new-output" / "50001"

    def prepare(*_args, **_kwargs):
        prepared_output.mkdir(parents=True)
        (prepared_output / "README.md").write_text("fake output index\n")
        return prepared_output, []

    monkeypatch.setattr(module, "_prepare_output", prepare)
    monkeypatch.setitem(sys.modules, "degradation.joule_mj1_checkpoint", SimpleNamespace(
        load_coupled_checkpoint=lambda **_kwargs: pytest.fail("identity mismatch loaded checkpoint"),
    ))

    with pytest.raises(module.ContractError, match="physical values"):
        module._execute_rpt_batch_diagnostic(
            contract,
            config_path=config_path,
            output_dir=tmp_path / "new-output",
            data_root=None,
            results_root=None,
            environ={
                "SLURM_JOB_ID": "50001", "SLURM_JOB_PARTITION": "CPUcompute",
                "SLURM_JOB_NODELIST": "c9", "SLURM_CPUS_PER_TASK": "4",
                "SLURM_JOB_NUM_NODES": "1",
            },
        )
    assert (prepared_output / "source_manifest.json").is_file()


def test_rpt_batch_diagnostic_execution_gate_precedes_source_preflight(
    tmp_path, monkeypatch, capsys,
):
    contract = json.loads(Path("configs/joule_mj1_7d_simulation.json").read_text())
    contract["rpt_batch_diagnostic"]["method_approved"] = True
    contract_path = tmp_path / "closed-child.json"
    contract_path.write_text(json.dumps(contract))
    output = tmp_path / "new-output"
    monkeypatch.setattr(
        module,
        "preflight_rpt_batch_diagnostic_sources",
        lambda *_args, **_kwargs: pytest.fail("closed child gate accessed source artifacts"),
    )
    monkeypatch.setattr(
        module,
        "_prepare_output",
        lambda *_args, **_kwargs: pytest.fail("closed child gate accessed output"),
    )

    status = module.main([
        "--config", str(contract_path), "--output-dir", str(output),
        "--rpt-batch-diagnostic",
    ])

    assert status == 2
    assert not output.exists()
    assert "execution_approved" in capsys.readouterr().err


def test_rpt_batch_diagnostic_persists_manifest_and_loads_checkpoint_before_candidate_builder(
    monkeypatch, tmp_path, capsys,
):
    contract = json.loads(Path("configs/joule_mj1_7d_simulation.json").read_text())
    child = contract["rpt_batch_diagnostic"]
    child.update({
        "method_approved": True,
        "execution_approved": True,
        "authorization": {"source": "synthetic test", "scope": "fake checkpoint gate"},
        "budget_consumed": False,
    })
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(contract))
    output = tmp_path / "50002"
    events = []
    source = {
        "loaded_contract_inputs": {},
        "source": {
            "job_manifest": "results/degradation_priors/joule_mj1_7d_simulation/40196/source_manifest.json",
                "checkpoint_record": "results/degradation_priors/joule_mj1_7d_simulation/40196/candidate_05/rpt100_batch_08.json",
                "checkpoint_state": "results/degradation_priors/joule_mj1_7d_simulation/40196/candidate_05/rpt100_batch_08_state.pkl",
                "checkpoint_record_sha256": "a" * 64,
                "job_manifest_sha256": "b" * 64,
                "checkpoint_state_sha256": "c" * 64,
                "case_name": "rpt100_batch_08",
                "accepted_batch_index": 8,
        },
        "candidate": {"role": "explicit_prior_draw", "seven_d_log10": [-1.0] * 7},
    }
    monkeypatch.setattr(
        module, "preflight_rpt_batch_diagnostic_sources",
        lambda *_args: events.append("json_preflight") or source,
    )

    def prepare(*_args, **_kwargs):
        events.append("prepare_output")
        output.mkdir()
        return output, []

    monkeypatch.setattr(module, "_prepare_output", prepare)
    original_manifest_writer = module._write_source_manifest

    def write_manifest(*args, **kwargs):
        original_manifest_writer(*args, **kwargs)
        events.append("source_manifest")

    monkeypatch.setattr(module, "_write_source_manifest", write_manifest)
    monkeypatch.setattr(
        module, "_build_fixed_inputs",
        lambda *_args, **_kwargs: events.append("fixed_inputs") or {
            "amount_tolerance_mol": 2e-9,
            "eleven_d_draw": object(), "mechanistic_state": object(),
            "reservoir_state": object(), "plating_state_scale_mol_m3": 1e-5,
            "function_overrides": {},
        },
    )
    monkeypatch.setattr(
        module, "_require_rpt_batch_diagnostic_fixed_identity",
        lambda *_args: events.append("typed_identity"),
    )

    def reject_checkpoint(**_kwargs):
        events.append("checkpoint")
        assert (output / "source_manifest.json").is_file()
        raise module.ContractError("fake checkpoint rejected")

    monkeypatch.setitem(sys.modules, "degradation.joule_mj1_checkpoint", SimpleNamespace(
        load_coupled_checkpoint=reject_checkpoint,
    ))
    monkeypatch.setitem(sys.modules, "degradation.joule_mj1_7d_fixed_parameters", SimpleNamespace(
        build_joule_mj1_7d_fixed_parameter_candidate=lambda **_kwargs: events.append("candidate_builder") or SimpleNamespace(
            parameter_keys_complete_for_audited_dfn=True, draw_index=942,
            seven_d_role="explicit_prior_draw", seven_d_log10_values=[-1.0] * 7,
        ),
    ))
    monkeypatch.setattr(
        module, "_attach_solver_factory",
        lambda *_args, **_kwargs: events.append("solver_factory"),
    )

    with pytest.raises(module.ContractError, match="fake checkpoint rejected"):
        module._execute_rpt_batch_diagnostic(
            contract,
            config_path=config_path,
            output_dir=output,
            data_root=None,
            results_root=None,
            environ={
                "SLURM_JOB_ID": "50002", "SLURM_JOB_PARTITION": "CPUcompute",
                "SLURM_JOB_NODELIST": "c9", "SLURM_CPUS_PER_TASK": "4",
                "SLURM_JOB_NUM_NODES": "1",
            },
        )

    assert events == [
        "json_preflight", "prepare_output", "source_manifest",
        "fixed_inputs", "typed_identity", "checkpoint",
    ]
    assert (output / "source_manifest.json").is_file()
    assert "Traceback" in capsys.readouterr().err


def test_rpt_batch_diagnostic_source_preflight_is_json_only_and_does_not_require_approval(
    monkeypatch,
):
    contract = _rpt_batch_diagnostic_contract_with_current_source_hashes()
    assert contract["execution_approved"] is False
    assert contract["budget_consumed"] is True
    contract["rpt_batch_diagnostic"]["method_approved"] = False
    contract["rpt_batch_diagnostic"]["consumed_execution"] = {"receipt": "future-closeout"}
    read_bytes = Path.read_bytes

    def reject_pickle_bytes(path):
        if path.suffix == ".pkl":
            pytest.fail("source preflight must not read state/pickle bytes")
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", reject_pickle_bytes)

    source = module.preflight_rpt_batch_diagnostic_sources(contract)

    assert source["candidate"]["candidate_id"] == 5
    assert source["candidate"]["seven_d_log10"] == contract["candidate_design"]["candidates"][5]["seven_d_log10"]
    assert source["candidate_identity"]["draw_index"] == 942
    assert source["checkpoint_record"]["record"]["batch"]["batch_index"] == 8
    assert source["checkpoint_native_state_loaded"] is False
    assert "native_state" not in source


def _fake_rpt_batch_diagnostic_case(
    monkeypatch, tmp_path, *, accepted, audit_matches=True, failure_context=False,
    acceptance_mutation=None,
):
    importlib.import_module("degradation.joule_mj1_rpt")
    target = {
        "rpt_cycle": 100, "batch_index": 9, "mode_c_rate": 0.5,
        "soc_index": 8, "nominal_soc_target_pct": 60.0, "step_count": 4,
        "declared_cc_cutoff_voltage_v": 3.900004,
    }
    batch = {
        "rpt_cycle": 100, "batch_index": 9, "mode_c_rate": 0.5,
        "kind": "pulse_point", "soc_index": 8, "nominal_soc_target_pct": 60.0,
        "reference_id": "cell_1_fresh_first_logged_voltage",
        "steps": [
            {"phase": "charge", "until_voltage_v": 3.900004},
            {"phase": "rest1"}, {"phase": "pulse"}, {"phase": "rest2"},
        ],
    }
    batches = [dict(batch, batch_index=index) for index in range(10)]
    monkeypatch.setitem(sys.modules, "degradation.joule_mj1_protocol", SimpleNamespace(
        nominal_rpt_batch_plan=lambda *_args, **_kwargs: {"batches": batches},
    ))
    monkeypatch.setitem(sys.modules, "degradation.joule_mj1_spatial_average", SimpleNamespace(
        corrected_spatial_averages=nullcontext,
    ))

    state = object()
    continuation = SimpleNamespace(last_state=state)
    provenance = {
        "batch_index": 9, "mode_c_rate": 0.5, "kind": "pulse_point",
        "reference_id": batch["reference_id"],
        "material_volume_porosity_candidate": True,
        "full_rpt_protocol_complete": False, "next_m_cycle": None,
    }
    coupled_status = "completed" if accepted else "cycle_solver_failed"
    forward = {
        "status": "completed" if accepted else "failed",
        "cell_id": 1, "cycle_number": 100, "phase": "rpt_protocol_batch",
        "protocol_code": "DMMMM", "completed_event_count": 4 if accepted else 1,
        "all_named_events_completed": accepted,
        "step_results": [
            {"phase": step["phase"], "event_completed": True}
            for step in batch["steps"]
        ] if accepted else [],
        "material_volume_porosity_candidate": True,
        "continuation_state_provenance": provenance if accepted else None,
        "continuation_solution": continuation if accepted else None,
        "failure_traceback": None if accepted else "original full solver traceback",
        "solver_error_event": None,
    }
    if not accepted:
        forward["solver_error_event"] = {
            "event": "pybamm_experiment_solver_error",
            "exception_type": "SolverError",
            "exception_message": "fake REST1 failure",
            "traceback": "original full solver traceback",
        }
        if failure_context:
            count = (
                failure_context
                if isinstance(failure_context, int) and not isinstance(failure_context, bool)
                else 2
            )
            forward["solver_error_event"]["idaklu_failure_context"] = {
                "schema": "joule_mj1_idaklu_failure_context.v1",
                "status": "captured",
                "raw_solution": {
                    "y": {"last_state": {"raw_scaled_values": list(range(1, count + 1))}},
                    "yp": {"last_state": {"raw_scaled_values": list(range(3, count + 3))}},
                },
            }
    record = {
        "status": coupled_status, "accepted_for_continuation": accepted,
        "full_rpt_protocol_complete": False,
        "boundary_update": {"accepted": accepted},
        "dryout_observables": {"physical_state_valid": accepted},
        "whole_cell_lithium_balance_residual_mol": 0.0,
        "batch": batch, "forward": forward,
    }
    runner_calls = []

    class FakeRunner:
        def __init__(self, **kwargs):
            runner_calls.append(kwargs)
            self.negative_jtot_atol_audit = [
                {
                    "state_count": 180, "rhs_count": 152, "alg_count": 28,
                    "state_indices": [152, 153, 154, 155, 156],
                    "unchanged_count": 175,
                    "negative_jtot_atol_a_m2": 1e-10, "base_atol": 1e-12,
                    "scale": 1.0, "reference": 0.0,
                    "run_key": f"batch9_step_{index}", "model_identity": index + 1,
                    "variable_name": "Negative electrode interfacial current density [A.m-2]",
                    "variable_aliases": ["Negative electrode interfacial current density [A.m-2]"],
                    "initial_source": "model.atol",
                    "negative_jtot_atol_allow_cv": True,
                    "applied_before_solver_setup": True,
                    "phase": step["phase"], "step_index": index,
                    "model_atol_values_at_state_indices": [1e-10] * 5,
                    "cv_current_state_indices": [], "cv_current_atol_values": [],
                    "cv_current_variable_aliases": [],
                }
                for index, step in enumerate(batch["steps"])
            ]
            if not audit_matches:
                self.negative_jtot_atol_audit[0]["negative_jtot_atol_a_m2"] = 2e-10
            if acceptance_mutation == "audit_phase":
                self.negative_jtot_atol_audit[1]["phase"] = "wrong_phase"

        def run_coupled_rpt_batch(self, **kwargs):
            progress = runner_calls[-1]["progress_callback"]
            step_count = 4 if accepted else 2
            for index in range(step_count):
                progress({
                    "event": "solver_step_started", "forward_cycle_number": 100,
                    "step_index": index, "phase": f"step_{index}",
                })
            return {**record, "forward": forward, "batch": batch}

    if accepted:
        if acceptance_mutation == "wrong_phase":
            forward["step_results"][0]["phase"] = "wrong_phase"
        elif acceptance_mutation == "wrong_order":
            forward["step_results"].reverse()
        elif acceptance_mutation == "incomplete":
            forward["step_results"][2]["event_completed"] = False
        elif acceptance_mutation == "missing_steps":
            forward["step_results"].pop()

    monkeypatch.setitem(sys.modules, "degradation.joule_mj1_wetted_domain_forward", SimpleNamespace(
        JouleMj1WettedDomainForward=FakeRunner,
    ))
    saved = []
    monkeypatch.setattr(
        module, "_persist_accepted_step",
        lambda directory, event, saved_state: saved.append((directory, event, saved_state))
        or {"kind": "accepted_rpt100_batch", "record": "rpt100_batch_09.json"},
    )

    fixed_inputs = {
        "reference": {"reference_id": batch["reference_id"]},
        "solver_factory": lambda: "fake solver",
        "amount_tolerance_mol": 2e-9, "volume_tolerance_m3": 1e-11,
        "max_step_duration": "48 hours", "var_pts": {"x_n": 5},
        "ec_partial_molar_volume_m3_mol": 6.667e-5,
    }
    source = {
        "source": {"job_manifest": "results/degradation_priors/joule_mj1_7d_simulation/40196/source_manifest.json"},
        "source_execution_snapshot": {
            "job_id": "40196", "config_sha256": "a" * 64,
            "candidate_count": 8, "source_code_sha256": {},
        },
        "candidate": {"role": "explicit_prior_draw", "seven_d_log10": [-1.0] * 7},
        "checkpoint_accepted_record": {"batch": {"reference_id": batch["reference_id"]}},
    }
    checkpoint = SimpleNamespace(
        handoff=object(), native_state=object(), boundary=object(),
        mechanical_lam_increment_mol=0.0, provenance={"material_volume_porosity_candidate": True},
        source_metadata={"source_summary_sha256": "a" * 64},
        native_state_position="saved_native_before_boundary_remap",
        state_handoff_cache={"x": np.asarray([1.0])},
        record={"state_handoff_cache": {"state_variable_count": 1}},
    )
    contract = {"rpt_batch_diagnostic": {"target": target}}
    output = tmp_path / "output"
    output.mkdir()
    candidate = SimpleNamespace(parameter_values=object(), seven_d_log10_values=[-1.0] * 7)
    return (contract, source, fixed_inputs, candidate, checkpoint, output,
            runner_calls, saved, batch)


def test_rpt_batch_diagnostic_fake_acceptance_uses_one_checkpoint_batch_and_audit_gate(
    monkeypatch, tmp_path,
):
    values = _fake_rpt_batch_diagnostic_case(monkeypatch, tmp_path, accepted=True)
    contract, source, fixed_inputs, candidate, checkpoint, output, calls, saved, batch = values

    result = module._run_rpt_batch_diagnostic_batch(
        contract=contract, source=source, fixed_inputs=fixed_inputs,
        parameter_candidate=candidate, checkpoint=checkpoint, output_dir=output,
    )

    assert len(calls) == 1
    kwargs = calls[0]
    assert kwargs["capture_idaklu_failure_context"] is True
    assert kwargs["positive_current_candidate"] is True
    assert kwargs["material_volume_porosity_candidate"] is True
    assert kwargs["negative_jtot_atol_a_m2"] == 1e-10
    assert kwargs["negative_jtot_atol_allow_cv"] is True
    assert len(saved) == 1
    assert saved[0][1]["kind"] == "rpt_batch"
    assert saved[0][1]["record"]["batch"] == batch
    assert result["status"] == "completed_single_rpt_batch"
    assert result["rpt_batch_attempts"] == 1
    assert result["rpt_step_attempts"] == 4
    assert result["accepted_rpt_batch_count"] == 1
    assert result["full_rpt_protocol_complete"] is False
    assert result["next_m_cycle"] is None
    assert result["source_matched"] is False


def test_rpt_batch_diagnostic_jtot_audit_failure_never_writes_an_accepted_state(
    monkeypatch, tmp_path,
):
    values = _fake_rpt_batch_diagnostic_case(
        monkeypatch, tmp_path, accepted=True, audit_matches=False,
    )
    contract, source, fixed_inputs, candidate, checkpoint, output, _calls, saved, _batch = values

    result = module._run_rpt_batch_diagnostic_batch(
        contract=contract, source=source, fixed_inputs=fixed_inputs,
        parameter_candidate=candidate, checkpoint=checkpoint, output_dir=output,
    )

    assert saved == []
    assert result["status"] == "rpt_jtot_atol_or_acceptance_gate_rejected"
    assert result["accepted_rpt_batch_count"] == 0


@pytest.mark.parametrize(
    "mutation",
    ["wrong_phase", "wrong_order", "incomplete", "missing_steps", "audit_phase"],
)
def test_rpt_batch_diagnostic_rejects_step_or_audit_identity_mismatch(
    mutation, monkeypatch, tmp_path,
):
    values = _fake_rpt_batch_diagnostic_case(
        monkeypatch, tmp_path, accepted=True, acceptance_mutation=mutation,
    )
    contract, source, fixed_inputs, candidate, checkpoint, output, _calls, saved, _batch = values

    result = module._run_rpt_batch_diagnostic_batch(
        contract=contract, source=source, fixed_inputs=fixed_inputs,
        parameter_candidate=candidate, checkpoint=checkpoint, output_dir=output,
    )

    assert saved == []
    assert result["accepted_rpt_batch_count"] == 0
    assert result["status"] == "rpt_jtot_atol_or_acceptance_gate_rejected"


def test_rpt_batch_diagnostic_failure_sidecar_keeps_bounded_idaklu_context_and_traceback(
    monkeypatch, tmp_path,
):
    values = _fake_rpt_batch_diagnostic_case(
        monkeypatch, tmp_path, accepted=False, failure_context=True,
    )
    contract, source, fixed_inputs, candidate, checkpoint, output, _calls, saved, _batch = values

    result = module._run_rpt_batch_diagnostic_batch(
        contract=contract, source=source, fixed_inputs=fixed_inputs,
        parameter_candidate=candidate, checkpoint=checkpoint, output_dir=output,
    )

    sidecar = json.loads((output / "idaklu_failure_context.json").read_text())
    assert result["status"] == "cycle_solver_failed"
    assert result["failure_traceback"] == "original full solver traceback"
    assert result["rpt_step_attempts"] == 2
    assert result["accepted_rpt_batch_count"] == 0
    assert saved == []
    assert sidecar["raw_solution"]["y"]["last_state"]["raw_scaled_values"] == [1.0, 2.0]
    assert sidecar["raw_solution"]["yp"]["last_state"]["raw_scaled_values"] == [3.0, 4.0]
    assert result["failure_context_sidecar"]["sha256"] == module._sha256(
        output / "idaklu_failure_context.json"
    )


def test_rpt_batch_diagnostic_refuses_to_persist_oversized_observer_context(
    monkeypatch, tmp_path,
):
    values = _fake_rpt_batch_diagnostic_case(
        monkeypatch, tmp_path, accepted=False, failure_context=513,
    )
    contract, source, fixed_inputs, candidate, checkpoint, output, _calls, saved, _batch = values

    result = module._run_rpt_batch_diagnostic_batch(
        contract=contract, source=source, fixed_inputs=fixed_inputs,
        parameter_candidate=candidate, checkpoint=checkpoint, output_dir=output,
    )

    assert result["status"] == "cycle_solver_failed"
    assert result["failure_traceback"] == "original full solver traceback"
    assert result["failure_context_sidecar"] is None
    assert "512-entry bound" in result["failure_context_sidecar_error"]
    assert not (output / "idaklu_failure_context.json").exists()
    assert saved == []


def test_rpt_batch_diagnostic_sidecar_storage_error_reports_original_solver_trace(
    monkeypatch, tmp_path, capsys,
):
    values = _fake_rpt_batch_diagnostic_case(
        monkeypatch, tmp_path, accepted=False, failure_context=True,
    )
    contract, source, fixed_inputs, candidate, checkpoint, output, _calls, _saved, _batch = values
    original_writer = module._write_json_atomic

    def fail_context(path, payload):
        if path.name == "idaklu_failure_context.json":
            raise OSError("fake context disk error")
        return original_writer(path, payload)

    monkeypatch.setattr(module, "_write_json_atomic", fail_context)

    with pytest.raises(module.StorageFailure, match="bounded IDAKLU failure context"):
        module._run_rpt_batch_diagnostic_batch(
            contract=contract, source=source, fixed_inputs=fixed_inputs,
            parameter_candidate=candidate, checkpoint=checkpoint, output_dir=output,
        )

    stderr = capsys.readouterr().err
    assert "Original SolverError before IDAKLU context sidecar storage failure" in stderr
    assert "fake REST1 failure" in stderr
    assert "original full solver traceback" in stderr


def test_rpt_batch_diagnostic_fixed_identity_compares_typed_eleven_d_values():
    draw_fields = {
        "cell_id": 1, "rpt_cycle": 100, "draw_index": 942,
        "parameter_semantics": "current_RPT_effective_parameters_not_BOL",
        "parameter_names": [f"p{i}" for i in range(11)], "source_member": "D/D_1.csv",
        "posterior_sha256": "a" * 64, "observation_sha256": "b" * 64,
        "training_manifest_sha256": "c" * 64,
    }
    physical = [float(index) for index in range(11)]
    identity = {
        **draw_fields, "physical_values": physical,
        "mechanistic_state": {"state": 1}, "reservoir_state": {"reservoir": 2},
        "initial_boundary": {"boundary": 3}, "plating_state_scale_mol_m3": 1e-5,
        "seven_d_role": "explicit_prior_draw", "seven_d_log10_values": [-1.0] * 7,
        "positive_current_candidate": True, "material_volume_porosity_candidate": True,
        "negative_jtot_atol_a_m2": 1e-10, "function_hypotheses": {"Negative electrode volume change": {
            "source_reference": "source", "status": "hypothesis", "rationale": "fixed",
        }},
    }
    draw = SimpleNamespace(**{**draw_fields, "physical_values": tuple(physical),
                              "parameter_names": tuple(draw_fields["parameter_names"])})
    functions = {"Negative electrode volume change": SimpleNamespace(
        source_reference="source", status="hypothesis", rationale="fixed",
    )}
    source = {
        "candidate_identity": identity,
        "candidate_summary": {"candidate_identity": identity},
        "candidate": {"role": "explicit_prior_draw", "seven_d_log10": [-1.0] * 7},
    }
    fixed = {
        "eleven_d_draw": draw, "mechanistic_state": {"state": 1},
        "reservoir_state": {"reservoir": 2}, "initial_boundary": {"boundary": 3},
        "plating_state_scale_mol_m3": 1e-5, "function_overrides": functions,
    }

    module._require_rpt_batch_diagnostic_fixed_identity(fixed, source)
    fixed["eleven_d_draw"] = SimpleNamespace(**{
        **draw_fields, "physical_values": tuple([*physical[:-1], 10.5]),
        "parameter_names": tuple(draw_fields["parameter_names"]),
    })
    with pytest.raises(module.ContractError, match="physical values"):
        module._require_rpt_batch_diagnostic_fixed_identity(fixed, source)


def _candidate_trajectory_contract_with_current_source_hashes():
    contract = json.loads(Path("configs/joule_mj1_7d_simulation.json").read_text())
    contract["candidate_trajectory_verification"]["source_code_sha256"] = {
        relative: module._sha256(module.PROJECT_ROOT / relative)
        for relative in sorted(module._RPT_BATCH_DIAGNOSTIC_SOURCE_CODE)
    }
    return contract


def test_candidate_trajectory_authority_is_separate_and_lifecycle_is_valid():
    contract = json.loads(Path("configs/joule_mj1_7d_simulation.json").read_text())
    child = contract["candidate_trajectory_verification"]
    assert contract["execution_approved"] is False
    assert contract["budget_consumed"] is True
    assert contract["rpt_batch_diagnostic"]["execution_approved"] is False
    assert contract["rpt_batch_diagnostic"]["budget_consumed"] is True
    assert child["method_approved"] is True
    assert type(child["execution_approved"]) is bool
    assert type(child["budget_consumed"]) is bool
    if child["execution_approved"]:
        assert child["budget_consumed"] is False
        assert isinstance(child["authorization"], dict)
        assert child["authorization"]["source"].strip()
        assert child["authorization"]["scope"].strip()
    elif child["budget_consumed"]:
        assert isinstance(child["authorization"], dict)
        assert child["authorization"]["source"].strip()
        assert child["authorization"]["scope"].strip()
    else:
        assert child["authorization"] is None
    assert child["scope"] == module._CANDIDATE_TRAJECTORY_SCOPE
    assert child["scope"]["candidate_ids"] == [5]
    assert child["scope"]["reuse_40305_state"] is False
    assert child["scope"]["m_cycle_attempts"] == 400
    assert child["scope"]["maximum_rpt_batch_attempts"] == 172
    assert child["scope"]["maximum_rpt_step_attempts"] == 650


def test_candidate_trajectory_closed_cli_stops_before_source_or_output(
    tmp_path, monkeypatch, capsys,
):
    contract = json.loads(Path("configs/joule_mj1_7d_simulation.json").read_text())
    contract["candidate_trajectory_verification"].update({
        "execution_approved": False,
        "authorization": None,
        "budget_consumed": False,
    })
    config_path = tmp_path / "closed.json"
    config_path.write_text(json.dumps(contract))
    output = tmp_path / "must-not-exist"
    for name in (
        "preflight_candidate_trajectory_verification_sources", "_project_file",
        "_read_bound_source_json", "_validate_common_source_contract", "_sha256",
        "_prepare_output", "_build_fixed_inputs",
    ):
        monkeypatch.setattr(
            module, name,
            lambda *_args, _name=name, **_kwargs: pytest.fail(f"closed gate reached {_name}"),
        )

    status = module.main([
        "--config", str(config_path), "--output-dir", str(output),
        "--candidate-trajectory-verification",
    ])

    assert status == 2
    assert not output.exists()
    assert "execution_approved" in capsys.readouterr().err


def test_candidate_trajectory_modes_are_mutually_exclusive():
    with pytest.raises(SystemExit) as error:
        module.main([
            "--config", "not-read.json", "--output-dir", "not-created",
            "--candidate-trajectory-verification", "--rpt-batch-diagnostic",
        ])
    assert error.value.code == 2


def test_candidate_trajectory_json_preflight_accepts_40305_without_pickle_reads(monkeypatch):
    contract = _candidate_trajectory_contract_with_current_source_hashes()
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        if path.suffix == ".pkl":
            pytest.fail("trajectory qualification read a native state pickle")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    loaded = module.preflight_candidate_trajectory_verification_sources(contract)

    assert loaded["candidate"]["candidate_id"] == 5
    assert loaded["candidate"]["role"] == "explicit_prior_draw"
    assert loaded["source_summary"]["rpt_batch_attempts"] == 1
    assert loaded["source_summary"]["rpt_step_completed_count"] == 4
    assert loaded["source_summary"]["record"]["forward"]["all_named_events_completed"] is True
    assert "source_state" not in loaded["source"]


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


@pytest.mark.parametrize("complete, expected_status", [(True, 0), (False, 1)])
def test_candidate_trajectory_runs_one_fresh_candidate5_and_preserves_incomplete_result(
    tmp_path, monkeypatch, complete, expected_status,
):
    contract = json.loads(Path("configs/joule_mj1_7d_simulation.json").read_text())
    block = contract["candidate_trajectory_verification"]
    block.update({
        "execution_approved": True,
        "authorization": {"source": "synthetic test", "scope": "fake runner only"},
        "budget_consumed": False,
    })
    candidate = contract["candidate_design"]["candidates"][5]
    loaded = {"candidates": contract["candidate_design"]["candidates"]}
    source = {"candidate": candidate, "loaded_contract_inputs": loaded}
    monkeypatch.setattr(
        module, "preflight_candidate_trajectory_verification_sources",
        lambda *_args, **_kwargs: source,
    )
    monkeypatch.setattr(module, "_build_fixed_inputs", lambda *_a, **_k: {
        "eleven_d_draw": SimpleNamespace(cell_id=1, rpt_cycle=100, draw_index=942),
        "positive_current_candidate": True,
        "material_volume_porosity_candidate": True,
        "negative_jtot_atol_a_m2": 1e-10,
    })
    monkeypatch.setattr(module, "_attach_solver_factory", lambda *_a, **_k: [])
    calls = []

    def fake_run(contract_arg, fixed_inputs, output, *, contract_sha256, job_id, candidates,
                 aggregate_rpt_record_counts):
        calls.append((fixed_inputs, [value["candidate_id"] for value in candidates], aggregate_rpt_record_counts))
        case_dir = output / "candidate_05"
        case_dir.mkdir()
        trajectory = {
            "full_cell_1_trajectory_complete": complete,
            "completed_through_cycle": 500 if complete else 400,
            "attempted_m_cycle_count": 400 if complete else 300,
            "accepted_m_cycle_count": 400 if complete else 300,
            "completed_rpt_cycle_count": 5 if complete else 4,
            "accepted_rpt_batch_count": 172 if complete else 133,
            "completed_rpt_step_count": 650 if complete else 500,
        }
        candidate_summary = {
            "status": "completed" if complete else "stopped_at_rpt_failure",
            "trajectory": trajectory,
            "accepted_records": [None] * (572 if complete else 433),
            "prediction": {"raw506": "kept", "difference488": "kept"},
        }
        (case_dir / "summary.json").write_text(json.dumps(candidate_summary))
        (case_dir / "terminal.json").write_text(json.dumps({"status": candidate_summary["status"]}))
        return {
            "status": "completed" if complete else "completed_with_candidate_failures",
            "candidate_count": 1, "terminal_candidate_count": 1,
            "candidates": [{"candidate_id": 5}],
        }

    monkeypatch.setattr(module, "_run_fixed_candidates", fake_run)
    job_id = "70051"
    env = {
        "SLURM_JOB_ID": job_id, "SLURM_JOB_PARTITION": "CPUcompute",
        "SLURM_JOB_NODELIST": "c9", "SLURM_CPUS_PER_TASK": "4",
        "SLURM_JOB_NUM_NODES": "1",
    }
    output_root = tmp_path / "run"

    status = module._execute_candidate_trajectory_verification(
        contract, config_path=Path("configs/joule_mj1_7d_simulation.json"),
        output_dir=output_root, data_root=None, results_root=tmp_path / "results",
        environ=env,
    )

    output = output_root / job_id
    summary = json.loads((output / "summary.json").read_text())
    preserved = json.loads((output / "candidate_05" / "summary.json").read_text())
    assert status == expected_status
    assert len(calls) == 1 and calls[0][1] == [5] and calls[0][2] is True
    assert calls[0][0]["eleven_d_draw"].draw_index == 942
    assert summary["candidate_count"] == 1
    assert summary["candidate_trajectory_verification"]["reused_40305_native_state"] is False
    assert summary["candidate_trajectory_verification"]["full_candidate_trajectory_complete"] is complete
    assert preserved["prediction"] == {"raw506": "kept", "difference488": "kept"}
    if not complete:
        assert summary["status"] == "candidate_trajectory_incomplete"
        assert preserved["status"] == "stopped_at_rpt_failure"


def _ic_code_only_contract():
    """Model the development gate independently of the live budget lifecycle."""
    contract = json.loads(Path("configs/joule_mj1_7d_simulation.json").read_text())
    block = contract["ic_step_context"]
    block.update(execution_approved=False, authorization=None, budget_consumed=False)
    block.pop("consumed_execution", None)
    return contract


def test_ic_step_context_is_default_closed_before_source_or_output_access(
    tmp_path, monkeypatch, capsys,
):
    contract = _ic_code_only_contract()
    config_path = tmp_path / "code_only.json"
    config_path.write_text(json.dumps(contract))
    block = contract["ic_step_context"]
    assert block["method_approved"] is True
    assert block["execution_approved"] is False
    assert block["authorization"] is None
    assert block["budget_consumed"] is False
    output = tmp_path / "never-created"
    monkeypatch.setattr(
        module, "preflight_ic_step_context_sources",
        lambda *_args, **_kwargs: pytest.fail("closed gate read registered sources"),
    )
    monkeypatch.setattr(
        module, "_prepare_output",
        lambda *_args, **_kwargs: pytest.fail("closed gate created output"),
    )

    status = module.main([
        "--config", str(config_path),
        "--output-dir", str(output), "--ic-step-context",
    ])

    assert status == 2
    assert not output.exists()
    assert "execution_approved" in capsys.readouterr().err


def test_ic_step_context_proposes_idle_c5_without_authorizing_execution():
    contract = _ic_code_only_contract()
    contract["ic_step_context"]["resource_proposal"]["node"] = "c5"
    block = module._ic_step_context_block(contract)
    assert block["resource_proposal"]["node"] == "c5"
    assert block["execution_approved"] is False
    assert block["authorization"] is None


def test_ic_step_context_checks_runtime_before_deserializing_checkpoint(tmp_path, monkeypatch):
    contract_path = Path("configs/joule_mj1_7d_simulation.json")
    contract = json.loads(contract_path.read_text())
    block = contract["ic_step_context"]
    monkeypatch.setattr(module, "_ic_step_context_execution_gate", lambda config: block)
    monkeypatch.setattr(module, "_require_slurm_scope", lambda *args: "12345")
    monkeypatch.setattr(module, "_require_readable_stderr_fd", lambda **kwargs: {})
    monkeypatch.setattr(module, "preflight_ic_step_context_sources", lambda *args, **kwargs: {
        "loaded_contract_inputs": {}, "source": block["source"],
    })
    monkeypatch.setattr(module, "_prepare_output", lambda *args, **kwargs: (tmp_path, []))
    monkeypatch.setattr(module, "_write_source_manifest", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "_build_fixed_inputs", lambda *args, **kwargs: {"amount_tolerance_mol": 2e-9})
    monkeypatch.setattr(module, "_require_rpt_batch_diagnostic_fixed_identity", lambda *args: None)
    monkeypatch.setitem(sys.modules, "degradation.joule_mj1_checkpoint", SimpleNamespace(
        load_coupled_checkpoint=lambda **kwargs: pytest.fail(
            "unsupported runtime must not deserialize a checkpoint"
        ),
    ))

    class RuntimeRejected(RuntimeError):
        pass

    def reject_runtime(*args):
        raise RuntimeRejected("synthetic backend version mismatch")

    monkeypatch.setattr(module, "_attach_solver_factory", reject_runtime)
    with pytest.raises(RuntimeRejected, match="backend version mismatch"):
        module._execute_ic_step_context(
            contract, config_path=contract_path, output_dir=tmp_path,
            data_root=None, results_root=None,
        )


def test_ic_step_context_source_preflight_binds_json_and_stats_native_state_only(
    monkeypatch,
):
    contract = json.loads(Path("configs/joule_mj1_7d_simulation.json").read_text())
    block = module._ic_step_context_block(contract)
    source = block["source"]
    real_sha256 = module._sha256
    hashed_paths = []
    native_state = module._project_file(source["checkpoint_state"], "checkpoint_state")

    def track_json_hash(path):
        path = Path(path)
        assert path != native_state, "method preflight must not hash native pickle bytes"
        hashed_paths.append(path)
        return real_sha256(path)

    monkeypatch.setattr(module, "_sha256", track_json_hash)
    monkeypatch.setattr(
        module, "_validate_common_source_contract",
        lambda *_args, **_kwargs: {
            "candidates": contract["candidate_design"]["candidates"],
        },
    )

    prepared = module.preflight_ic_step_context_sources(contract, block=block)

    assert prepared["candidate"]["candidate_id"] == 5
    assert prepared["checkpoint_state_stat"]["size_bytes"] == source[
        "checkpoint_state_stat"
    ]["size_bytes"]
    assert prepared["checkpoint_state_stat"]["mtime_ns"] == source[
        "checkpoint_state_stat"
    ]["mtime_ns"]
    assert source["checkpoint_state_sha256"] == "7d20bc459163026ec6d8062ed2cf2d80718c0af19db8334f44696d6576107c93"
    assert native_state not in hashed_paths
    assert native_state.stat().st_size == 8396736


def test_ic_step_context_plan_selects_canonical_rpt500_batch18_discharge_pair():
    reference = {
        "cell_id": 1,
        "protocol_code": "DMMMM",
        "reference_id": "cell_1_fresh_first_logged_voltage",
        "source_matched": False,
        "controller_stop_event_verified": False,
        "source": {
            "relative_path": "raw/relaxation data/F/RAW CSV/F_1.csv",
            "row_zero_based": 0,
            "columns_zero_based_by_mode": {
                "0.1C": list(range(1, 18)), "0.5C": list(range(18, 35)),
            },
            "sha256": "a" * 64,
        },
        "nominal_soc_targets_pct": [40.0 + 2.5 * i for i in range(17)],
        "charge_c_rates": [0.1, 0.5],
        "reference_voltage_v": [
            [3.0 + 0.01 * i for i in range(17)],
            [3.1 + 0.01 * i for i in range(17)],
        ],
    }
    target = module._ic_step_context_block(
        json.loads(Path("configs/joule_mj1_7d_simulation.json").read_text())
    )["target"]

    batch = module._require_ic_step_context_plan(reference, target)

    assert batch["rpt_cycle"] == 500
    assert batch["batch_index"] == 18
    assert batch["mode_c_rate"] == 0.1
    assert batch["kind"] == "full_discharge"
    assert [step["control"] for step in batch["steps"]] == ["CC", "CV"]
    assert [step["direction"] for step in batch["steps"]] == ["discharge", "discharge"]
    assert [step["phase"] for step in batch["steps"]] == [
        "rpt500_0p1c_full_discharge_cc_00",
        "rpt500_0p1c_full_discharge_cv_01",
    ]
    assert batch["steps"][0]["until_voltage_v"] == 2.5
    assert batch["steps"][1]["until_current_c_rate"] == 0.05


def test_ic_step_context_stderr_preflight_requires_readable_regular_fd2(tmp_path):
    import os

    stderr_path = tmp_path / "scheduler.err"
    fd = os.open(stderr_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        os.write(fd, b"existing\n")
        position_before = os.lseek(fd, 0, os.SEEK_CUR)
        identity = module._require_readable_stderr_fd(stderr_fd=fd)
        assert identity["device"] == os.fstat(fd).st_dev
        assert identity["inode"] == os.fstat(fd).st_ino
        assert identity["initial_size_bytes"] == len(b"existing\n")
        assert os.lseek(fd, 0, os.SEEK_CUR) == position_before
    finally:
        os.close(fd)

    read_fd, write_fd = os.pipe()
    try:
        with pytest.raises(module.ContractError, match="regular file"):
            module._require_readable_stderr_fd(stderr_fd=write_fd)
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_ic_step_context_publisher_fsyncs_records_without_inventing_step_identity(
    tmp_path, monkeypatch, capsys,
):
    import os

    output = tmp_path / "run"
    output.mkdir()
    record = {
        "schema": "joule_mj1_idaklu_step_stderr.v1",
        "event": "started",
        "context_identity": {"rpt_cycle": 500, "batch_index": 18},
        "callback_step_identity": None,
        "call_ordinal": 1,
        "stderr": {"start_offset": 21},
    }
    fsync_calls = []
    original_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: fsync_calls.append(fd) or original_fsync(fd))

    module._publish_ic_step_context_record(output, record)

    persisted = json.loads((output / "step_stderr.jsonl").read_text().strip())
    assert persisted == record
    assert persisted["callback_step_identity"] is None
    assert fsync_calls
    assert "joule_mj1_idaklu_step_stderr.v1" in capsys.readouterr().out


def test_ic_step_context_pattern_is_descriptive_and_truncated_windows_stay_unknown():
    contract = json.loads(Path("configs/joule_mj1_7d_simulation.json").read_text())
    target = contract["ic_step_context"]["target"]
    records = []
    for index, step in enumerate(target["steps"]):
        identity = {"step_index": index, "phase": step["phase"]}
        records.append({"event": "started", "call_ordinal": index + 1,
                        "callback_step_identity": identity})
        records.append({
            "event": "terminal", "call_ordinal": index + 1,
            "callback_step_identity": identity,
            "stderr": {
                "native_ic_pattern_present": "present" if index == 0 else "not_observed",
                "capture_truncated": False,
                "association_scope": "python_BaseSolver.step_call_window",
                "start_offset": 1 + index, "end_offset": 5 + index,
            },
        })

    audit = module._ic_step_context_window_audit(records, [], target)
    assert audit["window_metadata_complete"] is True
    assert [window["native_ic_pattern_present"] for window in audit["call_windows"]] == [
        "present", "not_observed",
    ]
    records[1]["stderr"]["capture_truncated"] = True
    truncated = module._ic_step_context_window_audit(records, [], target)
    assert truncated["window_metadata_complete"] is False
    assert truncated["call_windows"][0]["native_ic_pattern_present"] == "present"


def test_sbatch_exposes_ic_step_context_as_a_separate_default_closed_mode():
    script = Path("slurm/joule_mj1_7d_simulate.sbatch").read_text()
    assert '[[ "$1" == "--ic-step-context" ]]' in script
    assert 'usage: $0 [--rpt-batch-diagnostic|--candidate-trajectory-verification|--ic-step-context]' in script
    assert 'diagnostic_args=(--ic-step-context)' in script
    assert 'output_dir="/data/lab/simulation/BetaBattery/joule_mj1_7d_ic_step_context/${SLURM_JOB_ID}"' in script


@pytest.mark.parametrize("case", ["complete", "terminal_writer_failure", "third_call"])
def test_ic_step_batch_keeps_physical_acceptance_separate_from_observation_and_call_cap(
    tmp_path, monkeypatch, case,
):
    from copy import deepcopy
    from degradation import joule_mj1_rpt as rpt
    from degradation import joule_mj1_spatial_average as spatial
    from degradation import joule_mj1_wetted_domain_forward as wetted

    contract = json.loads(Path("configs/joule_mj1_7d_simulation.json").read_text())
    target = contract["ic_step_context"]["target"]
    batch = deepcopy(target)
    phases = [step["phase"] for step in batch["steps"]]
    observations, original_step_calls = [], []
    original_publish = module._publish_ic_step_context_record

    def persist(output_dir, record):
        observations.append(record)
        if case == "terminal_writer_failure" and record["event"] == "terminal":
            raise OSError("synthetic terminal writer failure")
        return original_publish(output_dir, record)

    class StubRunner:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.negative_jtot_atol_audit = [
                {"step_index": i, "phase": phase} for i, phase in enumerate(phases)
            ]

        def run_coupled_rpt_batch(self, **kwargs):
            publish = self.kwargs["step_stderr_callback"]
            for index in range(3 if case == "third_call" else 2):
                identity = {"step_index": index, "phase": phases[min(index, 1)]}
                common = {
                    "schema": "joule_mj1_idaklu_step_stderr.v1", "call_ordinal": index + 1,
                    "callback_step_identity": identity,
                }
                publish({**common, "event": "started"})
                original_step_calls.append(index)
                publish({
                    **common, "event": "terminal", "step_status": "returned",
                    "stderr": {
                        "capture_truncated": False, "start_offset": index, "end_offset": index + 1,
                        "native_ic_pattern_present": "present" if index == 0 else "not_observed",
                        "association_scope": "python_BaseSolver.step_call_window",
                    },
                })
            return {
                "status": "completed", "accepted_for_continuation": True,
                "full_rpt_protocol_complete": False, "boundary_update": {"accepted": True},
                "dryout_observables": {"physical_state_valid": True},
                "whole_cell_lithium_balance_residual_mol": 0.0,
                "forward": {
                    "status": "completed", "cycle_number": 500, "phase": "rpt_protocol_batch",
                    "protocol_code": "DMMMM", "material_volume_porosity_candidate": True,
                    "completed_event_count": 2, "all_named_events_completed": True,
                    "step_results": [{"phase": phase, "event_completed": True} for phase in phases],
                    "continuation_state_provenance": {
                        "rpt_cycle": 500, "batch_index": 18, "mode_c_rate": 0.1,
                        "kind": "full_discharge", "reference_id": batch["reference_id"],
                        "full_rpt_protocol_complete": False, "next_m_cycle": None,
                    },
                },
            }

    monkeypatch.setattr(wetted, "JouleMj1WettedDomainForward", StubRunner)
    monkeypatch.setattr(spatial, "corrected_spatial_averages", nullcontext)
    monkeypatch.setattr(rpt, "_negative_jtot_atol_audit_matches_batch", lambda *args: True)
    monkeypatch.setattr(module, "_require_ic_step_context_plan", lambda *args: batch)
    monkeypatch.setattr(module, "_publish_ic_step_context_record", persist)
    source = {
        "source": contract["ic_step_context"]["source"],
        "checkpoint_accepted_record": {"batch": {"reference_id": batch["reference_id"]}},
        "candidate": contract["candidate_design"]["candidates"][5],
    }
    checkpoint = SimpleNamespace(
        handoff=object(), native_state=object(), provenance={}, boundary=object(),
        mechanical_lam_increment_mol=0.0, source_metadata={},
        native_state_position="saved_native_before_boundary_remap",
    )
    result = module._run_ic_step_context_batch(
        contract=contract, source=source,
        fixed_inputs={
            "reference": {}, "solver_factory": object, "amount_tolerance_mol": 2e-9,
            "volume_tolerance_m3": 1e-11, "max_step_duration": "48 hours", "var_pts": {},
            "ec_partial_molar_volume_m3_mol": 1e-5,
        },
        parameter_candidate=SimpleNamespace(parameter_values={}, seven_d_log10_values=[]),
        checkpoint=checkpoint, output_dir=tmp_path, job_id="12345",
        stderr_identity={"device": 1, "inode": 2, "initial_size_bytes": 0},
    )

    assert original_step_calls == [0, 1]
    assert result["dataset_ready_for_training"] is False
    if case == "complete":
        assert result["accepted_rpt_batch_count"] == 1
        assert result["ic_step_context"]["diagnostic_complete"] is True
    elif case == "terminal_writer_failure":
        assert result["accepted_rpt_batch_count"] == 1
        assert result["status"] == "accepted_batch_ic_context_incomplete"
        assert result["ic_step_context"]["diagnostic_complete"] is False
        assert result["ic_step_context"]["callback_errors"]
    else:
        assert result["accepted_rpt_batch_count"] == 0
        assert result["ic_step_context"]["diagnostic_complete"] is False
        assert len([record for record in observations if record["event"] == "started"]) == 3
