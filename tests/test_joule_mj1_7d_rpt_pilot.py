"""Execution gates for the independent nominal RPT pilot; no DFN solve."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from scripts import joule_mj1_7d_rpt_pilot as module


def contract():
    value = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_rpt_pilot.json").read_text())
    value["execution_approved"] = True
    value["budget_consumed"] = False
    return value


def test_unapproved_contract_stops_before_inputs_output_and_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "_candidate", lambda *a, **k: pytest.fail("backend built before approval"))
    output = tmp_path / "not_created"
    unapproved = contract()
    unapproved["execution_approved"] = False
    path = tmp_path / "unapproved.json"
    path.write_text(json.dumps(unapproved))
    with pytest.raises(ValueError, match="execution_approved"):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


@pytest.mark.parametrize("field,value", [
    ("budget_consumed", {}), ("maximum_rpt_batch_attempts", 21),
    ("maximum_rpt_step_attempts", 144), ("maximum_m_cycle_attempts", 2),
    ("solver_max_step_decrease_count", 10), ("retry_failed_batches", True),
    ("posterior_training_authorized", True), ("source_matched", True),
    ("first_m_cycle", 102),
])
def test_broadened_budget_is_rejected(field, value):
    value_contract = deepcopy(contract())
    value_contract[field] = value
    with pytest.raises(ValueError):
        module._validate_contract(value_contract)


def test_fixed_approved_contract_and_hash_inputs():
    value = contract()
    module._validate_contract(value)
    base, domain, method = module._load_inputs(value)
    assert base["draw_index"] == 942
    assert domain["amount_tolerance_mol"] == 2e-9
    assert method["source_matched"] is False


def test_controller_gate_requires_cpucompute_and_fixed_resources(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "GPUcompute")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    with pytest.raises(ValueError, match="CPUcompute"):
        module._require_compute_job()
    monkeypatch.setenv("SLURM_JOB_PARTITION", "CPUcompute")
    module._require_compute_job()


def test_hash_drift_is_rejected_before_candidate():
    value = contract()
    value["method_contract_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA"):
        module._load_inputs(value)


def tail_contract(*, approved=False):
    value = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_native_error_test.json").read_text())
    tail = deepcopy(value["positive_current_candidate"]["rpt_tail"])
    if approved:
        # This authorizes fake-controller coverage only; all numerical integrations are stubbed below.
        tail["execution_approved"] = True
        tail["authorization"] = {
            "source": "fake regression only; no numerical execution",
            "scope": "controller fakes; no DFN construction or integration",
        }
        tail["budget_consumed"] = False
    return tail


def current_source_hashes(tail):
    for relative in tail["source_sha256"]:
        tail["source_sha256"][relative] = module._sha256(module.PROJECT_ROOT / relative)
    return tail


def post_rpt_m101_contract(*, approved=False):
    value = json.loads((module.PROJECT_ROOT
        / module.POSITIVE_CURRENT_TAIL_CONTRACT).read_text(encoding="utf-8"))
    block = deepcopy(value["positive_current_candidate"]["m101_continuation"])
    block["source_code_sha256"] = {
        relative: module._sha256(module.PROJECT_ROOT / relative)
        for relative in module.M101_SOURCE_CODE_FILES
    }
    if approved:
        # Regression authorization releases only fake M101 orchestration.
        block.update(
            execution_approved=True,
            authorization={
                "source": "fake M101 regression authorization",
                "scope": "stubbed checkpoint/runner only; no real state or solver",
            },
            budget_consumed=False,
        )
    value["positive_current_candidate"]["m101_continuation"] = block
    return value, block


def material_porosity_graph_authority(*, approved=False):
    contract = json.loads((module.PROJECT_ROOT
        / module.POSITIVE_CURRENT_TAIL_CONTRACT).read_text(encoding="utf-8"))
    candidate = deepcopy(contract["positive_current_candidate"]["material_porosity_candidate"])
    block = candidate["graph_audit"]
    block["source_mapping_audit_sha256"] = module._sha256(
        module.PROJECT_ROOT / block["source_mapping_audit"])
    block["source_code_sha256"] = {
        relative: module._sha256(module.PROJECT_ROOT / relative)
        for relative in module.MATERIAL_POROSITY_GRAPH_AUDIT_SOURCE_FILES
    }
    if approved:
        block.update(
            execution_approved=True,
            authorization={
                "source": "fake CLI regression authorization",
                "scope": "stubbed porosity helper only; no PyBaMM factory",
            },
            budget_consumed=False,
        )
    return contract, candidate, block


def material_porosity_initial_state_authority(*, approved=False):
    contract = json.loads((module.PROJECT_ROOT
        / module.POSITIVE_CURRENT_TAIL_CONTRACT).read_text(encoding="utf-8"))
    candidate = deepcopy(contract["positive_current_candidate"]["material_porosity_candidate"])
    block = candidate["initial_state_audit"]
    block["source_code_sha256"] = {
        relative: module._sha256(module.PROJECT_ROOT / relative)
        for relative in module.MATERIAL_POROSITY_INITIAL_AUDIT_SOURCE_CODE_FILES
    }
    if approved:
        block.update(
            execution_approved=True,
            authorization={
                "source": "fake initial-state audit regression authorization",
                "scope": "stubbed parameter builder/solver/audit; no real DFN or solve",
            },
            budget_consumed=False,
        )
    return contract, candidate, block


def material_porosity_tail_authority(*, approved=False):
    contract = json.loads((module.PROJECT_ROOT
        / module.POSITIVE_CURRENT_TAIL_CONTRACT).read_text(encoding="utf-8"))
    positive = contract["positive_current_candidate"]
    candidate = deepcopy(positive["material_porosity_candidate"])
    block = candidate["rpt_tail"]
    block["source_code_sha256"] = {
        relative: module._sha256(module.PROJECT_ROOT / relative)
        for relative in block["source_code_sha256"]
    }
    block.update(execution_approved=False, authorization=None, budget_consumed=False)
    if approved:
        block.update(
            execution_approved=True,
            authorization={
                "source": "fake material-porosity tail regression authorization",
                "scope": "stubbed 20-batch controller only; no model or solver",
            },
            budget_consumed=False,
        )
    return contract, candidate, block, positive["rpt_tail"]


def material_porosity_continuation_contract(mode, *, approved=False):
    contract = json.loads((module.PROJECT_ROOT
        / module.POSITIVE_CURRENT_TAIL_CONTRACT).read_text(encoding="utf-8"))
    candidate = deepcopy(
        contract["positive_current_candidate"]["material_porosity_candidate"])
    key = "m101_continuation" if mode == "m101" else "to_rpt200"
    authority = candidate[key]
    if approved:
        authority.update(
            execution_approved=True,
            authorization={
                "source": f"fake material {mode} regression authorization",
                "scope": "stubbed checkpoint/runner only; no real state or solve",
            },
            budget_consumed=False,
        )
    return contract, candidate, authority


def material_m101_source_hashes(authority):
    for key in (
        "source_summary", "source_manifest", "source_run_audit", "source_terminal_audit",
    ):
        authority[f"{key}_sha256"] = module._sha256(
            module.PROJECT_ROOT / authority[key])
    run_audit = json.loads((module.PROJECT_ROOT
        / authority["source_run_audit"]).read_text(encoding="utf-8"))
    authority["source_state_sha256"] = run_audit["checkpoint_audit"]["per_batch"][-1][
        "state_sha256_actual"]
    authority["source_code_sha256"] = {
        relative: module._sha256(module.PROJECT_ROOT / relative)
        for relative in authority["source_code_sha256"]
    }
    authority["source_binding_status"] = "verified_39945_source"


def _install_material_porosity_initial_audit_fakes(monkeypatch, tmp_path, *, fail=False):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import sys

    from scripts import joule_mj1_7d_pilot as pilot
    from scripts import joule_mj1_7d_rpt_diagnostic as diagnostic
    import degradation.joule_mj1_porosity as porosity_module

    contract, candidate_contract, authority = material_porosity_initial_state_authority(
        approved=True)
    contract["positive_current_candidate"]["material_porosity_candidate"] = candidate_contract
    config_path = tmp_path / "approved_initial_audit.json"
    config_path.write_text(json.dumps(contract), encoding="utf-8")
    monkeypatch.setattr(module, "_load_material_porosity_initial_state_audit_authority",
                        lambda path: (contract, candidate_contract, authority))
    monkeypatch.setattr(module, "_require_material_porosity_graph_audit_job", lambda: None)
    monkeypatch.setattr(module, "_runtime_versions", lambda: {
        "pybamm": "26.4.3", "pybammsolvers": "0.6.0"})
    monkeypatch.setattr(module, "corrected_spatial_averages", nullcontext)
    monkeypatch.setitem(sys.modules, "pybamm", SimpleNamespace())

    fake_candidate = SimpleNamespace(
        parameter_values={"parameter": 1}, draw_index=942,
        seven_d_log10_values=(-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.2),
        seven_d_role="feasibility_seed", parameter_keys_complete_for_audited_dfn=True,
    )
    posterior_sha = authority["inputs_sha256"][
        "results/SBI_0.1C/parameter_trajectory_cell_1/posterior_draws.npz"]
    observation_sha = authority["inputs_sha256"][
        "data/LG_MJ1/observations/cell_1/rpt_100/observation_qv.npy"]
    monkeypatch.setattr(pilot, "_parameter_candidate", lambda *args, **kwargs: (
        fake_candidate, {"posterior_sha256": posterior_sha,
                        "observation_sha256": observation_sha}))
    monkeypatch.setattr(pilot, "_candidate", lambda *args, **kwargs:
                        pytest.fail("initial-state audit constructed a Forward"))
    solver_calls = []

    def make_solver(*args, **kwargs):
        solver_calls.append((args, kwargs))
        return object(), {"kind": "IDAKLUSolver", "versions": {
            "pybamm": "26.4.3", "pybammsolvers": "0.6.0"}}

    monkeypatch.setattr(diagnostic, "_make_solver", make_solver)
    audit_calls = []

    def fake_audit(**kwargs):
        audit_calls.append(kwargs)
        events = []
        for index, variant in enumerate(("native", "material"), start=1):
            events.extend([
                {"event": "model_build_started", "variant": variant, "factory_attempt": index},
                {"event": "model_build_completed", "variant": variant, "completed_models": index},
                {"event": "initial_evaluation_started", "variant": variant, "evaluation_attempt": index},
                {"event": "initial_evaluation_completed", "variant": variant,
                 "completed_evaluations": index},
            ])
        kwargs["publish_progress"](events[0])
        if fail:
            raise RuntimeError("fake initial-state evaluator failed")
        for event in events[1:]:
            kwargs["publish_progress"](event)

        def initial_state():
            return {
                "solid_lithium_mol": {
                    "negative_particles_mol": 1.0, "positive_particles_mol": 1.0,
                    "planar_sei_mol": 1.0, "crack_sei_mol": 1.0,
                    "plated_mol": 1.0, "dead_mol": 1.0,
                },
                "electrolyte_lithium_mol": 1.0,
                "accessible_pore_volume_m3": 1.0,
                "fraction": 1.0, "ode_or_algebraic_solver_executed": False,
            }

        boundary = {
            "electrolyte_lithium_delta_mol": 0.0, "pore_volume_delta_m3": 0.0,
            "amount_tolerance_mol": authority["amount_tolerance_mol"],
            "volume_tolerance_m3": authority["volume_tolerance_m3"],
            "original_boundary_gate_passed": True,
        }
        return {
            "factory_calls": 2, "initial_evaluations": 2, "simulation_builds": 2,
            "standard_parameter_audit_dfns_included": False,
            "models": {name: {"initial_state": initial_state(),
                              "boundary_comparison": boundary}
                       for name in ("native", "material")},
            "differences": {"material_minus_native": {
                "solid_lithium_mol": {name: 0.0 for name in initial_state()["solid_lithium_mol"]},
                "electrolyte_lithium_mol": 0.0, "accessible_pore_volume_m3": 0.0,
            }},
            "operations": {"ic_solves": 0, "integrations": 0,
                           "pickle_reads": 0, "training": 0},
        }

    monkeypatch.setattr(porosity_module, "audit_material_volume_porosity_initial_state",
                        fake_audit)
    for key, value in {"SLURM_JOB_ID": "123", "SLURM_JOB_PARTITION": "CPUcompute",
                       "SLURM_CPUS_PER_TASK": "4", "SLURMD_NODENAME": "c10"}.items():
        monkeypatch.setenv(key, value)
    return config_path, candidate_contract, authority, fake_candidate, solver_calls, audit_calls


def test_tail_contract_binds_sources_and_39393_is_closed_accepted_eligibility_only():
    tail = current_source_hashes(tail_contract(approved=True))
    loaded = module._load_positive_current_tail_inputs(tail)
    assert loaded["base"]["draw_index"] == 942
    assert loaded["method"]["source_matched"] is False
    summary = loaded["reference_summary"]
    terminal = loaded["reference_terminal_audit"]
    assert summary["status"] == "diagnostic_batch_accepted"
    assert terminal["budget_closed"] is True
    assert terminal["scope"]["accepted_batches"] == 1
    assert terminal["scope"]["full_RPT"] == terminal["scope"]["M"] == 0
    assert terminal["qualifications"]["full_RPT_or_next_M_released"] is False
    assert "source_state" not in loaded
    assert tail_contract(approved=True)["negative_jtot_atol_a_m2"] == 1e-10


def test_registered_tail_preserves_completed_39640_without_M_authorization():
    contract_path = module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT
    tail = json.loads(contract_path.read_text(encoding="utf-8"))["positive_current_candidate"][
        "rpt_tail"]
    assert tail["method_approved"] is True
    assert tail["method_authorization"]["source"] == (
        "Explicit user approval call_d190acd6cae34365a8f245dd85bdf491, 2026-10-28 Asia/Shanghai")
    assert tail["negative_jtot_atol_a_m2"] == 1e-10
    assert tail["execution_approved"] is False
    assert tail["authorization"]["source"].startswith("Explicit user approval call_4f5419")
    budget = tail["budget_consumed"]
    assert budget["slurm_job_id"] == "39640"
    assert budget["state"] == "COMPLETED"
    assert budget["accepted_batches"] == 20
    assert budget["completed_steps"] == budget["mapping_audits"] == 74
    assert budget["unused_budget_reusable"] is False
    assert budget["eligible_next_m"] is True
    assert budget["m_cycle_attempts"] == 0
    assert budget["M_execution_authorized"] is False


def test_tail_manifest_preserves_base_physics_sources_and_adds_solver_helper(tmp_path, monkeypatch):
    tail = tail_contract(approved=True)
    config_path = module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT

    def base_manifest(output, *args):
        (output / "source_manifest.json").write_text(json.dumps({
            "runtime_sources_sha256": {"model_dependency.py": "a" * 64},
        }))

    monkeypatch.setattr(module, "_write_runtime_manifest", base_manifest)
    module._write_tail_runtime_manifest(
        tmp_path, config_path, tail, {"contract_path": config_path}, {}, {},
        {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"},
    )
    sources = json.loads((tmp_path / "source_manifest.json").read_text())["runtime_sources_sha256"]
    assert sources["model_dependency.py"] == "a" * 64
    helper = "scripts/joule_mj1_7d_rpt_diagnostic.py"
    assert sources[helper] == module._sha256(module.PROJECT_ROOT / helper)
    method = json.loads((tmp_path / "source_manifest.json").read_text())[
        "rpt_tail_component_atol"]
    assert method["negative_jtot_atol_a_m2"] == 1e-10
    assert method["base_atol"] == 1e-12
    assert method["numerical_path_equivalence_claimed"] is False
    assert "NLS/IC and LTE" in method["atol_error_weight_effect"]


@pytest.mark.parametrize("field,value", [
    ("reference_accepted_summary_sha256", "0" * 64),
    ("base_derivative_context_contract_sha256", "0" * 64),
])
def test_tail_contract_rejects_hash_drift(field, value):
    tail = current_source_hashes(tail_contract(approved=True))
    tail[field] = value
    with pytest.raises(ValueError, match="SHA"):
        module._load_positive_current_tail_inputs(tail)


def test_tail_contract_rejects_runtime_source_drift():
    tail = current_source_hashes(tail_contract(approved=True))
    tail["source_sha256"]["scripts/joule_mj1_7d_rpt_pilot.py"] = "0" * 64
    with pytest.raises(ValueError, match="source SHA differs"):
        module._load_positive_current_tail_inputs(tail)


@pytest.mark.parametrize("field,value", [
    ("negative_jtot_atol_a_m2", 2e-10),
    ("negative_jtot_atol_a_m2", None),
])
def test_tail_contract_rejects_any_nonregistered_component_atol(field, value):
    tail = current_source_hashes(tail_contract(approved=True))
    tail[field] = value
    with pytest.raises(ValueError, match="registered 1e-10 candidate"):
        module._validate_positive_current_tail_contract(tail)


@pytest.mark.parametrize("mutation", [
    lambda x: x.update(status="completed"),
    lambda x: x.update(full_rpt_protocol_complete=True),
    lambda x: x.update(m_cycle_attempts=1),
])
def test_tail_reference_rejects_39393_as_full_replay_or_reusable_budget(mutation):
    tail = tail_contract(approved=True)
    loaded = module._load_positive_current_tail_inputs(current_source_hashes(tail))
    summary = deepcopy(loaded["reference_summary"])
    mutation(summary)
    with pytest.raises(ValueError, match="39393|qualification|reference"):
        module._validate_positive_current_tail_reference(
            summary, loaded["reference_manifest"], loaded["reference_terminal_audit"]
        )


def test_positive_current_tail_requires_explicit_mode_and_fails_closed_before_output(tmp_path, monkeypatch):
    output = tmp_path / "tail-output"
    monkeypatch.setattr(module, "_load_inputs", lambda *a, **k: pytest.fail("inputs loaded before approval"))
    monkeypatch.setattr(module, "_runtime_versions", lambda: pytest.fail("versions checked before approval"))
    with pytest.raises(ValueError, match="execution_approved"):
        module.main(["--positive-current-tail", "--output-dir", str(output)])
    assert not output.exists()


def test_positive_current_tail_requires_c10_before_loading_inputs_or_versions(tmp_path, monkeypatch):
    tail = current_source_hashes(tail_contract(approved=True))
    monkeypatch.setattr(module, "_load_positive_current_tail_authority", lambda *a: tail)
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "CPUcompute")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    monkeypatch.setenv("SLURMD_NODENAME", "c9")
    monkeypatch.setattr(
        module, "_load_positive_current_tail_inputs",
        lambda *a: pytest.fail("inputs loaded before the c10 gate"),
    )
    monkeypatch.setattr(module, "_runtime_versions", lambda: pytest.fail("versions checked before c10"))
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match="c10"):
        module.main(["--positive-current-tail", "--output-dir", str(output)])
    assert not output.exists()


def test_post_rpt_m101_closed_execution_gate_refuses_before_state_inputs_or_output(
    tmp_path, monkeypatch,
):
    output = tmp_path / "m101-not-created"
    for name in ("load_completed_rpt_checkpoint", "_candidate", "_runtime_versions",
                 "JouleMj1WettedDomainForward"):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, lambda *a, _name=name, **k: pytest.fail(
                f"{_name} accessed before the M101 execution gate"))
    with pytest.raises(ValueError, match="execution_approved"):
        module.main([
            "--post-rpt-m101", "--config", str(
                module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT),
            "--output-dir", str(output),
        ])
    assert not output.exists()


def test_post_rpt_m101_contract_preserves_closed_completed_39681():
    contract, block = post_rpt_m101_contract()
    tail = contract["positive_current_candidate"]["rpt_tail"]
    assert block["purpose"] == module.M101_CONTINUATION_PURPOSE
    assert block["method_approved"] is True
    assert block["method_authorization"]["source"].startswith(
        "Explicit user approval call_0d01e3ac9bbb4b5e92803c889e3f77f8")
    assert block["execution_approved"] is False
    assert block["authorization"]["source"].startswith("Explicit user approval call_536fac")
    budget = block["budget_consumed"]
    assert budget["slurm_job_id"] == "39681"
    assert budget["state"] == "COMPLETED"
    assert budget["m_cycle_attempts"] == budget["accepted_M101_cycles"] == 1
    assert budget["m101_completed_named_steps"] == budget["mapping_audits"] == 6
    assert budget["rpt_protocol_attempts"] == budget["m102_attempts"] == 0
    assert budget["M102_execution_authorized"] is False
    assert budget["unused_budget_reusable"] is False
    assert block["source_tail_contract_sha256"] == module._canonical_json_sha256(tail)
    assert block["negative_jtot_atol_a_m2"] == 1e-10
    assert block["base_atol"] == 1e-12
    assert block["source_run"].endswith("positive_current_tail/39640")


def test_post_rpt_m101_and_tail_modes_are_mutually_exclusive(tmp_path):
    with pytest.raises(SystemExit) as error:
        module.main([
            "--post-rpt-m101", "--positive-current-tail",
            "--config", str(module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT),
            "--output-dir", str(tmp_path / "not-created"),
        ])
    assert error.value.code == 2
    assert not (tmp_path / "not-created").exists()


def test_post_rpt_m101_has_a_slurm_mode():
    script = (module.PROJECT_ROOT / "slurm/joule_mj1_7d_rpt_pilot.sbatch").read_text()
    assert "post_rpt_m101" in script
    assert "--post-rpt-m101" in script


def test_material_porosity_tail_has_a_separate_slurm_mode():
    script = (module.PROJECT_ROOT / "slurm/joule_mj1_7d_rpt_pilot.sbatch").read_text()
    assert "material_porosity_tail" in script
    assert "--material-porosity-tail" in script
    assert "#SBATCH --partition=CPUcompute" in script
    assert "#SBATCH --nodelist" not in script
    assert "#SBATCH --cpus-per-task=4" in script
    assert "#SBATCH --time=24:00:00" in script
    assert "#SBATCH --mem=0" in script
    assert "#SBATCH --no-requeue" in script
    assert "to_rpt200" in script
    assert "--to-rpt200" in script
    assert "material_post_rpt_m101" in script
    assert "material_to_rpt200" in script
    assert "--material-porosity" in script


def test_to_rpt200_closed_execution_gate_refuses_before_checkpoint_or_output(
    tmp_path, monkeypatch,
):
    output = tmp_path / "to-rpt200-not-created"
    for name in (
        "load_accepted_m101_checkpoint", "validate_accepted_m101_checkpoint",
        "_load_post_rpt_m101_inputs", "_load_to_rpt200_source_metadata",
        "_candidate", "_tail_runtime_versions", "run_cell_1_to_rpt200",
        "JouleMj1WettedDomainForward",
    ):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, lambda *a, _name=name, **k: pytest.fail(
                f"{_name} accessed before the to-RPT200 execution gate"))
    with pytest.raises(ValueError, match="execution_approved"):
        module.main([
            "--to-rpt200", "--config", str(
                module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT),
            "--output-dir", str(output),
        ])
    assert not output.exists()


@pytest.mark.parametrize("other_mode", ["--positive-current-tail", "--post-rpt-m101"])
def test_to_rpt200_cli_mode_is_mutually_exclusive(other_mode, tmp_path):
    with pytest.raises(SystemExit) as error:
        module.main([
            "--to-rpt200", other_mode,
            "--config", str(module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT),
            "--output-dir", str(tmp_path / "not-created"),
        ])
    assert error.value.code == 2
    assert not (tmp_path / "not-created").exists()


def to_rpt200_contract(*, approved=False):
    value = json.loads((module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT).read_text())
    block = deepcopy(value["positive_current_candidate"]["to_rpt200"])
    block["source_code_sha256"] = {
        relative: module._sha256(module.PROJECT_ROOT / relative)
        for relative in module.TO_RPT200_SOURCE_CODE_FILES
    }
    if approved:
        # This only releases stubbed controller coverage; loader and loop are fakes.
        block.update(
            execution_approved=True,
            authorization={
                "source": "fake to-RPT200 regression authorization",
                "scope": "stubbed loader/loop only; no source pickle or DFN call",
            },
            budget_consumed=False,
        )
    value["positive_current_candidate"]["to_rpt200"] = block
    return value, block


def material_to_rpt200_contract(*, approved=False):
    contract, candidate, block = material_porosity_continuation_contract(
        "to_rpt200", approved=approved)
    m101 = candidate["m101_continuation"]
    m101["source_code_sha256"] = {
        relative: module._sha256(module.PROJECT_ROOT / relative)
        for relative in m101["source_code_sha256"]
    }
    execution_m101 = deepcopy(m101)
    execution_m101.update(
        execution_approved=True,
        authorization={
            "source": "fake material M101 execution authorization",
            "scope": "closed-object digest regression only; no source run or solver",
        },
        budget_consumed=False,
    )
    execution_contract_sha256 = module._canonical_json_sha256(execution_m101)
    closed_m101 = deepcopy(execution_m101)
    closed_m101.update(
        execution_approved=False,
        budget_consumed={
            "slurm_job_id": "987654", "state": "COMPLETED",
            "m_cycle_attempts": 1, "m101_completed_named_steps": 6,
            "accepted_M101_cycles": 1, "rpt_protocol_attempts": 0,
            "rpt_batch_attempts": 0, "unused_budget_reusable": False,
        },
    )
    candidate["m101_continuation"] = closed_m101
    block["source_binding_status"] = "verified_material_m101_source"
    block["source_job_id"] = "987654"
    block["source_run"] = (
        "results/degradation_priors/cell_1_wetted_domain/material_m101/987654")
    block["source_m101_contract_sha256"] = execution_contract_sha256
    block["source_closed_m101_contract_sha256"] = module._canonical_json_sha256(
        closed_m101)
    block["source_execution_config_sha256"] = "a" * 64
    block["source_tail_contract_sha256"] = m101["source_tail_contract_sha256"]
    for key, filename in module.TO_RPT200_SOURCE_ARTIFACT_FIELDS.items():
        block[key] = f"{block['source_run']}/{filename}"
        block[f"{key}_sha256"] = "b" * 64
    block["source_state"] = f"{block['source_run']}/m101_state.pkl"
    block["source_state_sha256"] = "c" * 64
    block["source_code_sha256"] = {
        relative: module._sha256(module.PROJECT_ROOT / relative)
        for relative in (set(m101["source_code_sha256"])
            | {"src/degradation/joule_mj1_trajectory.py"})
    }
    return contract, candidate, block


def test_to_rpt200_contract_binds_the_accepted_m101_source_and_fixed_scope():
    contract_value, block = to_rpt200_contract(approved=True)
    module._validate_to_rpt200_authority(contract_value, block)
    assert block["purpose"] == "cell_1_m101_to_rpt200_bounded_stage"
    assert block["source_m101_contract_sha256"] == (
        module.TO_RPT200_SOURCE_M101_CONTRACT_SHA256)
    assert block["source_execution_config_sha256"] == (
        module.TO_RPT200_SOURCE_EXECUTION_CONFIG_SHA256)
    assert block["source_tail_contract_sha256"] == (
        module.TO_RPT200_SOURCE_TAIL_CONTRACT_SHA256)
    assert block["first_m_cycle"] == 102 and block["last_m_cycle"] == 200
    assert block["maximum_m_cycle_attempts"] == 99
    assert block["rpt_cycle"] == 200
    assert block["maximum_rpt_protocol_attempts"] == 1
    assert block["maximum_rpt_batch_attempts"] == 38
    assert block["maximum_rpt_step_attempts"] == 144
    assert block["maximum_m201_attempts"] == 0
    assert block["negative_jtot_atol_a_m2"] == 1e-10
    assert block["base_atol"] == 1e-12
    assert set(block["source_code_sha256"]) == module.TO_RPT200_SOURCE_CODE_FILES


def test_material_to_rpt200_binds_execution_and_closed_m101_contracts_separately():
    contract, candidate, block = material_to_rpt200_contract(approved=True)
    m101 = candidate["m101_continuation"]
    assert block["source_m101_contract_sha256"] != module._canonical_json_sha256(m101)
    assert block["source_closed_m101_contract_sha256"] == module._canonical_json_sha256(m101)
    assert m101["budget_consumed"]["state"] == "COMPLETED"
    assert m101["budget_consumed"]["m_cycle_attempts"] == 1
    assert m101["budget_consumed"]["m101_completed_named_steps"] == 6
    module._validate_material_porosity_to_rpt200_authority(contract, candidate, block)


def test_material_to_rpt200_rejects_bad_closed_m101_budget():
    contract, candidate, block = material_to_rpt200_contract(approved=True)
    candidate["m101_continuation"]["budget_consumed"]["m101_completed_named_steps"] = 5
    block["source_closed_m101_contract_sha256"] = module._canonical_json_sha256(
        candidate["m101_continuation"])
    with pytest.raises(ValueError, match="closed M101 budget"):
        module._validate_material_porosity_to_rpt200_authority(contract, candidate, block)


@pytest.mark.parametrize("field,value", [
    ("first_m_cycle", 101), ("last_m_cycle", 201),
    ("maximum_m_cycle_attempts", 100), ("maximum_rpt_batch_attempts", 39),
    ("maximum_rpt_step_attempts", 145), ("maximum_m201_attempts", 1),
    ("negative_jtot_atol_a_m2", 1e-9), ("base_atol", 1e-11),
])
def test_to_rpt200_rejects_broadened_scope(field, value):
    contract_value, block = to_rpt200_contract(approved=True)
    block[field] = value
    with pytest.raises(ValueError):
        module._validate_to_rpt200_authority(contract_value, block)


def test_to_rpt200_contract_rejects_code_sha_drift():
    contract_value, block = to_rpt200_contract(approved=True)
    block["source_code_sha256"]["src/degradation/joule_mj1_trajectory.py"] = "0" * 64
    with pytest.raises(ValueError, match="source-code SHA differs"):
        module._validate_to_rpt200_authority(contract_value, block)


def test_to_rpt200_json_gate_checks_sidecars_without_reading_pickle_bytes(monkeypatch):
    contract_value, block = to_rpt200_contract()
    historical_sources = json.loads((module.PROJECT_ROOT
        / module.POSITIVE_CURRENT_TAIL_CONTRACT).read_text(encoding="utf-8")
    )["positive_current_candidate"]["to_rpt200"]["source_code_sha256"]
    block["source_code_sha256"][
        "src/degradation/joule_mj1_wetted_domain_forward.py"] = historical_sources[
            "src/degradation/joule_mj1_wetted_domain_forward.py"]
    block["source_code_sha256"][
        "src/degradation/joule_mj1_wetted_domain.py"] = historical_sources[
            "src/degradation/joule_mj1_wetted_domain.py"]
    block["source_code_sha256"][
        "scripts/joule_mj1_7d_pilot.py"] = historical_sources[
            "scripts/joule_mj1_7d_pilot.py"]
    block["source_code_sha256"][
        "src/degradation/joule_mj1_rpt.py"] = historical_sources[
            "src/degradation/joule_mj1_rpt.py"]
    tail = contract_value["positive_current_candidate"]["rpt_tail"]
    loaded = {"domain": {"amount_tolerance_mol": 2e-9}}
    original_sha256 = module._sha256
    seen_validation = {}

    def sha256(path):
        assert Path(path).name != "m101_state.pkl"
        return original_sha256(path)

    def validate(summary, manifest, **kwargs):
        seen_validation.update(kwargs)
        return {"provenance": {"completed_cycle": 101}}

    monkeypatch.setattr(module, "_sha256", sha256)
    monkeypatch.setattr(module, "validate_accepted_m101_checkpoint", validate)
    evidence = module._load_to_rpt200_source_metadata(block, tail, loaded)
    assert evidence["source_validation"] == "json_only_accepted_m101_gate_passed"
    assert evidence["expected_execution_config_sha256"] == (
        module.TO_RPT200_SOURCE_EXECUTION_CONFIG_SHA256)
    assert seen_validation["source_state_path"] == "m101_state.pkl"
    assert seen_validation["source_state_sha256"] == block["source_state_sha256"]
    assert seen_validation["expected_solver_recipe_sha256"] == tail[
        "base_derivative_context_contract_sha256"]


@pytest.mark.parametrize("material", [False, True])
def test_to_rpt200_main_passes_native_m101_state_to_loop_and_atomically_records_acceptances(
    tmp_path, monkeypatch, material,
):
    from contextlib import contextmanager
    from types import SimpleNamespace
    import sys
    import numpy as np

    if material:
        contract_value, material_candidate, authority = material_to_rpt200_contract(
            approved=True)
        monkeypatch.setattr(module, "_load_material_porosity_continuation_authority",
            lambda path, *, mode: (contract_value, material_candidate, authority))
    else:
        contract_value, authority = to_rpt200_contract(approved=True)
        monkeypatch.setattr(module, "_load_to_rpt200_authority",
            lambda path: (contract_value, authority))
    monkeypatch.setattr(module, "_require_positive_current_tail_job", lambda: None)
    for key, value in {"SLURM_JOB_ID": "789", "SLURM_JOB_PARTITION": "CPUcompute",
                       "SLURM_CPUS_PER_TASK": "4", "SLURMD_NODENAME": "c9" if material else "c10"}.items():
        monkeypatch.setenv(key, value)
    base = {"seven_d_log10": [0.0] * 7}
    domain = {
        "amount_tolerance_mol": 2e-9,
        "volume_tolerance_m3": 1e-11,
        "ec_partial_molar_volume_m3_mol": 6.667e-5,
    }
    loaded = {
        "base": base,
        "domain": domain,
        "method": {"method": "fake registered protocol"},
        "derivative_context": {},
        "derivative_path": module.PROJECT_ROOT / "configs/joule_mj1_7d_rpt_derivative_context.json",
    }
    source_metadata = {
        "source_validation": "fake_json_gate",
        "source_validation_provenance": {"completed_cycle": 101},
        "posterior_sha256": "a" * 64,
        "observation_sha256": "b" * 64,
        "solver_provenance": {"kind": "fake IDAKLU"},
        "solver_recipe_source": "configs/joule_mj1_7d_rpt_derivative_context.json",
        "solver_recipe_sha256": "c" * 64,
    }
    source_provenance = {
        "cell_id": 1, "completed_cycle": 101, "completed_event": "m_cycle_complete",
        "protocol_code": "M", "state_kind": "pybamm_solution", "source": "fake M101",
    }
    if material:
        source_provenance["material_volume_porosity_candidate"] = True
    native_state, boundary, handoff = object(), object(), object()
    checkpoint = SimpleNamespace(
        native_state=native_state, boundary=boundary, handoff=handoff,
        mechanical_lam_increment_mol=0.0001, provenance=source_provenance,
        source_metadata={"source_state_sha256": authority["source_state_sha256"],
            "material_volume_porosity_candidate": material,
            "source_case": "material_volume_porosity_candidate" if material
                else "positive_current_candidate"},
        record={"cycle_number": 101, "accepted_for_continuation": True},
    )
    order = []
    monkeypatch.setattr(module, "_load_post_rpt_m101_inputs", lambda tail: loaded)
    source_gate_calls = []

    def source_gate(*args, **kwargs):
        source_gate_calls.append((args, kwargs))
        order.append("source_gate")
        return source_metadata

    monkeypatch.setattr(module, "_load_to_rpt200_source_metadata", source_gate)
    loader_calls = []

    def load_checkpoint(**kwargs):
        loader_calls.append(kwargs)
        order.append("checkpoint_load")
        return checkpoint

    monkeypatch.setattr(module, "load_accepted_m101_checkpoint", load_checkpoint)
    monkeypatch.setattr(module, "_tail_runtime_versions",
        lambda loaded: {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"})
    scope = {"active": False}

    @contextmanager
    def corrected_scope():
        scope["active"] = True
        try:
            yield
        finally:
            scope["active"] = False

    monkeypatch.setattr(module, "corrected_spatial_averages", corrected_scope)
    candidate = SimpleNamespace(parameter_values={"candidate": "fixed"})
    template = SimpleNamespace(max_step_duration="48 hours", var_pts={"x_n": 20})
    bundle = {"posterior_sha256": "a" * 64, "observation_sha256": "b" * 64}

    def candidate_factory(*args, **kwargs):
        assert scope["active"]
        order.append("candidate")
        return candidate, template, bundle

    monkeypatch.setattr(module, "_candidate", candidate_factory)
    reference = {"reference_id": "cell_1_fresh_first_logged_voltage"}
    observed = {"observations": "fake"}
    monkeypatch.setattr(module, "load_cell_1_rpt_reference_voltages",
        lambda **kwargs: reference)
    monkeypatch.setattr(module, "load_cell_1_7d_candidate_observations",
        lambda **kwargs: observed)

    def save_accepted(solved, record, output_dir, name):
        order.append(f"save:{name}")
        state_path = Path(output_dir) / f"{name}_state.pkl"
        state_path.write_bytes(b"fake state bytes; no pickle")
        record["continuation_state"] = {
            "path": state_path.name, "sha256": module._sha256(state_path),
            "round_trip_verified": True,
            "state_position": "completed_dfn_cycle_before_accepted_boundary_remap",
        }
        record["state_handoff_cache"] = {"fake": True}

    monkeypatch.setattr(module, "_save_accepted_response_state", save_accepted)
    native = object()
    forward = {
        "status": "completed", "continuation_solution": native,
        "step_results": [{
            "phase": "CC1", "time_s": [0.0, 1.0],
            "terminal_voltage_v": [3.5, 3.6], "current_a": [1.0, 1.0],
            "discharge_capacity_ah": [0.0, 0.1], "throughput_capacity_ah": [0.0, 0.1],
        }],
    }
    loop_calls = []

    def loop(**kwargs):
        order.append("loop")
        loop_calls.append(kwargs)
        kwargs["on_accepted_m_cycle"](
            {"cycle_number": 102, "status": "completed", "accepted_for_continuation": True,
             "boundary_update": {"accepted": True}}, forward)
        kwargs["on_accepted_rpt_batch"](
            {"batch": {"batch_index": 0}, "status": "completed",
             "accepted_for_continuation": True}, forward)
        return {
            "status": "completed", "attempted_m_cycle_count": 99,
            "accepted_m_cycle_count": 99, "attempted_rpt_batch_count": 38,
            "accepted_rpt_batch_count": 38, "completed_rpt_step_count": 144,
            "full_rpt_protocol_complete": True, "full_cell_1_trajectory_complete": False,
        }

    monkeypatch.setattr(module, "run_cell_1_to_rpt200", loop)
    monkeypatch.setitem(sys.modules, "pybamm", SimpleNamespace())
    output = tmp_path / "to-rpt200-output"
    argv = [
        "--to-rpt200", "--config", str(module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT),
        "--output-dir", str(output),
    ]
    if material:
        argv.insert(1, "--material-porosity")
    result = module.main(argv)
    summary = json.loads((output / "summary.json").read_text())
    assert result == 0
    assert order[:4] == ["source_gate", "checkpoint_load", "candidate", "loop"]
    assert len(loop_calls) == 1
    call = loop_calls[0]
    assert call["starting_solution"] is native_state
    assert call["starting_state_provenance"] is checkpoint.provenance
    assert call["boundary"] is boundary
    assert call["handoff"] is handoff
    assert call["mechanical_lam_increment_mol"] == checkpoint.mechanical_lam_increment_mol
    assert call["full_parameter_values"] is candidate.parameter_values
    assert call["method_contract"] is loaded["method"]
    assert call["observed"] is observed
    assert call["material_volume_porosity_candidate"] is material
    if material:
        assert source_gate_calls[0][1]["material_volume_porosity_candidate"] is True
        assert source_gate_calls[0][1]["material_m101_authority"] is material_candidate[
            "m101_continuation"]
        assert loader_calls[0]["material_volume_porosity_candidate"] is True
        assert loader_calls[0]["expected_m101_contract_sha256"] == authority[
            "source_m101_contract_sha256"]
    assert call["on_accepted_m_cycle"] is not None
    assert call["on_accepted_rpt_batch"] is not None
    assert summary["status"] == "completed_to_rpt200"
    assert summary["m_cycle_attempts"] == 99
    assert summary["accepted_m_cycle_count"] == 99
    assert summary["rpt_batch_attempts"] == 38
    assert summary["accepted_rpt_batch_count"] == 38
    assert summary["completed_rpt_step_count"] == 144
    assert summary["rpt200_full_protocol_complete"] is True
    assert summary["full_144_step_measured_replay_complete"] is False
    assert summary["m201_attempts"] == 0
    assert summary["m201_execution_authorized"] is False
    assert summary.get("material_volume_porosity_candidate", False) is material
    assert summary["m201_eligible_for_technical_continuation"] is True
    assert len(summary["accepted_artifacts"]) == 2
    assert (output / "m_cycle_102_state.pkl").exists()
    assert (output / "m_cycle_102_trajectory.npz").exists()
    assert (output / "rpt200_batch_00_state.pkl").exists()
    assert (output / "rpt200_batch_00_trajectory.npz").exists()
    assert not list(output.glob(".*.pending*"))
    record = json.loads((output / "m_cycle_102.json").read_text())
    assert "forward" not in record
    assert record["record"]["continuation_state"]["round_trip_verified"] is True
    assert "time_s" not in record["record"]["forward"]["step_results"][0]
    with np.load(output / "m_cycle_102_trajectory.npz") as trajectory:
        assert "m_cycle_102_step_0_time_s" in trajectory
    if material:
        manifest = json.loads((output / "source_manifest.json").read_text())
        assert manifest["material_volume_porosity_candidate"] is True
        assert manifest["source_case"] == "material_volume_porosity_candidate"


def _m101_provenance(*, material=False):
    provenance = {
        "cell_id": 1, "completed_cycle": 100, "rpt_cycle": 100,
        "completed_event": "rpt100_two_mode_protocol_complete",
        "full_rpt_protocol_complete": True, "completed_mode_rates": [.1, .5],
        "next_m_cycle": 101, "state_kind": "pybamm_solution", "protocol_code": "DMMMM",
        "reference_id": "cell_1_fresh_first_logged_voltage", "source_matched": False,
        "expected_step_count": 74, "completed_step_count": 74,
        "expected_batch_count": 20, "completed_batch_count": 20,
        "conditioned_prefix_not_simulated": True, "scope": "conditioned_rpt100_tail",
        "source": "joule_mj1_rpt.run_cell_1_nominal_rpt",
    }
    if material:
        provenance["material_volume_porosity_candidate"] = True
    return provenance


def _fake_m101_atol_audit():
    from degradation.joule_mj1_protocol import cycle_step_list

    audit = []
    for index, step in enumerate(cycle_step_list("M")):
        phase = step["phase"]
        has_cv_current = "cv" in phase.lower()
        state_count = 181 if has_cv_current else 180
        jtot_indices = [153, 154, 155, 156, 157] if has_cv_current else [152, 153, 154, 155, 156]
        audit.append({
            "run_key": "m_cycle", "step_index": index, "phase": phase,
            "model_name": f"fake_m101_model_{index}", "model_identity": 2000 + index,
            "state_count": state_count, "rhs_count": 152,
            "alg_count": state_count - 152, "state_indices": jtot_indices,
            "variable_name": "Negative electrode interfacial current density",
            "variable_aliases": [{"class": "Variable", "ranges": [jtot_indices]}],
            "scale": 1.0, "reference": 0.0,
            "cv_current_variable_name": "Current variable [A]",
            "cv_current_state_indices": [152] if has_cv_current else [],
            "cv_current_variable_aliases": ([{"class": "Variable", "ranges": [[152, 153]]}]
                if has_cv_current else []),
            "cv_current_atol_values": [1e-12] if has_cv_current else [],
            "initial_source": "model.atol", "base_atol": 1e-12,
            "negative_jtot_atol_a_m2": 1e-10,
            "negative_jtot_atol_allow_cv": True,
            "unchanged_count": state_count - 5,
            "applied_before_solver_setup": True,
            "model_atol_values_at_state_indices": [1e-10] * 5,
        })
    return audit


def _run_post_rpt_m101_main(
    tmp_path, monkeypatch, *, accepted=True, missing_audit=False, source_rejected=False,
    material=False,
):
    from contextlib import contextmanager
    from degradation.joule_mj1_protocol import cycle_step_list
    from types import SimpleNamespace
    import sys

    if material:
        contract, candidate_contract, authority = material_porosity_continuation_contract(
            "m101", approved=True)
        authority["source_code_sha256"] = {
            relative: module._sha256(module.PROJECT_ROOT / relative)
            for relative in authority["source_code_sha256"]
        }
        candidate_contract["m101_continuation"] = authority
        monkeypatch.setattr(module, "_load_material_porosity_continuation_authority",
            lambda path, *, mode: (contract, candidate_contract, authority))
        monkeypatch.setattr(module, "_validate_material_porosity_m101_authority",
            lambda *args: None)
    else:
        contract, authority = post_rpt_m101_contract(approved=True)
        monkeypatch.setattr(module, "_load_post_rpt_m101_authority",
            lambda path: (contract, authority))
    for key, value in {
        "SLURM_JOB_ID": "456", "SLURM_JOB_PARTITION": "CPUcompute",
        "SLURM_CPUS_PER_TASK": "4", "SLURMD_NODENAME": "c10",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(module, "_require_positive_current_tail_job", lambda: None)
    monkeypatch.setattr(module, "_require_material_porosity_tail_job", lambda authority: None)
    base = {"seven_d_log10": [0.0] * 7, "solver": {"rtol": 1e-7, "atol": 1e-12}}
    domain = {"amount_tolerance_mol": 2e-9, "volume_tolerance_m3": 1e-11,
        "ec_partial_molar_volume_m3_mol": 6.667e-5}
    derivative = {"effective_solver": {"effective_options": {f"o{i}": i for i in range(36)}}}
    loaded = {"base": base, "domain": domain, "method": {}, "derivative_context": derivative}
    source_manifest = {
        "posterior_sha256": "a" * 64, "observation_sha256": "b" * 64,
    }
    source_metadata = {
        "expected_execution_config_sha256": "c" * 64,
        "posterior_sha256": source_manifest["posterior_sha256"],
        "observation_sha256": source_manifest["observation_sha256"],
        "solver_recipe_source": "configs/joule_mj1_7d_rpt_derivative_context.json",
        "solver_recipe_sha256": "d" * 64,
        "solver_provenance": {
            "kind": "IDAKLUSolver", "rtol": 1e-7, "atol": 1e-12,
            "effective_options": {f"o{i}": i for i in range(36)},
            "versions": {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"},
        },
        "source_run_audit": {"warnings": []},
    }
    if material:
        source_metadata.update(
            source_warnings=[{"text": "source interpolation warning"}],
            runtime_warning_audit={"warnings": [{"text": "source interpolation warning"}]},
            source_qualification={"accepted_batches": 20, "completed_steps": 74,
                "material_volume_porosity_candidate": True},
            material_volume_porosity_candidate=True,
        )
    monkeypatch.setattr(module, "_load_post_rpt_m101_inputs", lambda tail: loaded)
    monkeypatch.setattr(module, "_load_post_rpt_m101_source_metadata",
        lambda *args: source_metadata)
    if material:
        monkeypatch.setattr(module, "_load_material_porosity_m101_source_metadata",
            lambda *args: source_metadata)
    versions = {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"}
    monkeypatch.setattr(module, "_tail_runtime_versions", lambda loaded: versions)
    parameters = {"model_parameters": "fake"}
    template = SimpleNamespace(max_step_duration="48 hours", var_pts={"x_n": 20})
    bundle = {"posterior_sha256": source_manifest["posterior_sha256"],
        "observation_sha256": source_manifest["observation_sha256"]}
    spatial_scope = {"active": False}

    @contextmanager
    def corrected_scope():
        spatial_scope["active"] = True
        try:
            yield
        finally:
            spatial_scope["active"] = False

    def candidate_factory(*args, **kwargs):
        assert spatial_scope["active"], "candidate factory requires corrected spatial averages"
        return SimpleNamespace(parameter_values=parameters), template, bundle

    monkeypatch.setattr(module, "_candidate", candidate_factory)

    native_state, boundary, handoff = object(), object(), object()
    checkpoint = SimpleNamespace(
        native_state=native_state, boundary=boundary, handoff=handoff,
        mechanical_lam_increment_mol=.0002,
        provenance=_m101_provenance(material=material),
        source_metadata={"source_job_id": "39945" if material else "39640",
            "source_case": "material_volume_porosity_candidate" if material
                else "positive_current_candidate",
            "material_volume_porosity_candidate": material,
            "source_batch_index": 19,
            "rpt_checkpoint_scope": "conditioned_rpt100_tail", "eligible_next_m": True,
            "m_execution_authorized": False},
        record={"cycle_number": 100, "batch": {"batch_index": 19},
            "forward": {"continuation_state_provenance": {
                "completed_event": "rpt100_batch_complete", "batch_index": 19,
                "next_m_cycle": None, "full_rpt_protocol_complete": False}}},
    )
    loader_calls = []
    monkeypatch.setattr(module, "load_completed_rpt_checkpoint",
        lambda **kwargs: loader_calls.append(kwargs) or checkpoint)
    if source_rejected:
        def reject_source(**kwargs):
            raise ValueError("full-tail source gate rejected")
        monkeypatch.setattr(module, "load_completed_rpt_checkpoint", reject_source)
        monkeypatch.setattr(module, "_candidate",
            lambda *args, **kwargs: pytest.fail("candidate factory ran before full-tail gate"))
    from scripts import joule_mj1_7d_rpt_diagnostic as diagnostic
    solver_provenance = source_metadata["solver_provenance"]
    solver = object()
    monkeypatch.setattr(diagnostic, "_make_solver",
        lambda *a, **k: (solver, solver_provenance))
    fake_pybamm = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "pybamm", fake_pybamm)
    monkeypatch.setattr(module, "corrected_spatial_averages", corrected_scope)
    audits = _fake_m101_atol_audit()
    if missing_audit:
        audits = audits[:-1]
    runner_calls, saved = [], []

    class Runner:
        def __init__(self, **kwargs):
            runner_calls.append({"init": kwargs})
            self.negative_jtot_atol_audit = audits
            self.progress = kwargs["progress_callback"]

        def run_coupled_m_cycle(self, **kwargs):
            runner_calls[-1]["call"] = kwargs
            for step in cycle_step_list("M"):
                self.progress({"event": "solver_step_started", "phase": step["phase"]})
            return {
                "cycle_number": 101, "status": "completed" if accepted else "cycle_solver_failed",
                "accepted_for_continuation": accepted,
                "boundary_update": {"accepted": accepted},
                "dryout_observables": {"physical_state_valid": accepted},
                "whole_cell_lithium_balance_residual_mol": 1e-14,
                "mechanical_lam_increment_mol": .0001,
                "forward": {
                    "status": "completed" if accepted else "failed", "cell_id": 1,
                    "cycle_number": 101, "protocol_code": "M",
                    "completed_event_count": 6 if accepted else 0,
                    "all_named_events_completed": accepted,
                    "material_volume_porosity_candidate": material,
                    "step_results": [{"phase": step["phase"], "event_completed": accepted}
                        for step in cycle_step_list("M")],
                    "continuation_state_provenance": {
                        "cell_id": 1, "completed_cycle": 101,
                        "completed_event": "m_cycle_complete", "protocol_code": "M",
                        "state_kind": "pybamm_solution", "source": "fake M101 runner",
                        **({"material_volume_porosity_candidate": True} if material else {})},
                },
            }

    monkeypatch.setattr(module, "JouleMj1WettedDomainForward", Runner)
    monkeypatch.setattr(module, "_record", lambda solved, *a: solved)
    monkeypatch.setattr(module, "_save_accepted_response_state",
        lambda *args: saved.append(args[-1]))
    output = tmp_path / "post-rpt-m101"
    argv = [
        "--post-rpt-m101", "--config",
        str(module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT),
        "--output-dir", str(output),
    ]
    if material:
        argv.insert(1, "--material-porosity")
    code = module.main(argv)
    summary = json.loads((output / "summary.json").read_text())
    return code, summary, runner_calls, saved, loader_calls, checkpoint, output


def test_post_rpt_m101_source_metadata_uses_json_only_completed_tail_gate(monkeypatch):
    contract, block = post_rpt_m101_contract(approved=True)
    tail = contract["positive_current_candidate"]["rpt_tail"]
    monkeypatch.setattr(module, "load_completed_rpt_checkpoint",
        lambda **kwargs: pytest.fail("metadata-only source check read the native checkpoint"))

    module._validate_post_rpt_m101_authority(contract, block)
    historical_sources = json.loads((module.PROJECT_ROOT
        / module.POSITIVE_CURRENT_TAIL_CONTRACT).read_text(encoding="utf-8")
    )["positive_current_candidate"]["m101_continuation"]["source_code_sha256"]
    block["source_code_sha256"][
        "src/degradation/joule_mj1_wetted_domain_forward.py"] = historical_sources[
            "src/degradation/joule_mj1_wetted_domain_forward.py"]
    block["source_code_sha256"][
        "src/degradation/joule_mj1_wetted_domain.py"] = historical_sources[
            "src/degradation/joule_mj1_wetted_domain.py"]
    block["source_code_sha256"][
        "scripts/joule_mj1_7d_pilot.py"] = historical_sources[
            "scripts/joule_mj1_7d_pilot.py"]
    block["source_code_sha256"][
        "src/degradation/joule_mj1_rpt.py"] = historical_sources[
            "src/degradation/joule_mj1_rpt.py"]
    loaded = module._load_post_rpt_m101_inputs(tail)
    evidence = module._load_post_rpt_m101_source_metadata(block, tail, loaded)

    assert evidence["expected_execution_config_sha256"] == (
        "8c289d0f03f35a4c016da62c2e0234b5626140a2479ffbb3da9ad846975b59c7")
    assert evidence["source_run_audit"]["accepted_checkpoints"][-1]["batch_index"] == 19
    assert evidence["source_run_audit"]["all74_component_atol_audits_verified"] is True


def test_post_rpt_m101_rejects_source_before_candidate_model_factory(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="full-tail source gate rejected"):
        _run_post_rpt_m101_main(tmp_path, monkeypatch, source_rejected=True)
    assert not (tmp_path / "post-rpt-m101").exists()


def test_post_rpt_m101_runs_only_six_steps_from_the_loaded_tail_checkpoint(
    tmp_path, monkeypatch,
):
    code, summary, runner_calls, saved, loader_calls, checkpoint, output = (
        _run_post_rpt_m101_main(tmp_path, monkeypatch))

    assert code == 0
    assert len(loader_calls) == 1
    assert loader_calls[0]["source_run"] == module.M101_SOURCE_RUN
    assert loader_calls[0]["source_state"].endswith("rpt100_batch_19_state.pkl")
    assert loader_calls[0]["expected_source_job_id"] == "39640"
    assert loader_calls[0]["expected_execution_config_sha256"] == "c" * 64
    assert len(runner_calls) == 1
    init = runner_calls[0]["init"]
    call = runner_calls[0]["call"]
    assert init["positive_current_candidate"] is True
    assert init["negative_jtot_atol_a_m2"] == 1e-10
    assert init["negative_jtot_atol_allow_cv"] is True
    assert init["handoff"] is checkpoint.handoff
    assert call["cycle_number"] == 101
    assert call["starting_solution"] is checkpoint.native_state
    assert call["starting_state_provenance"] is checkpoint.provenance
    assert call["boundary"] is checkpoint.boundary
    assert len(summary["negative_jtot_atol_audit"]) == 6
    assert summary["m101_step_attempts"] == summary["m101_completed_named_steps"] == 6
    assert summary["rpt_protocol_attempts"] == summary["rpt_batch_attempts"] == 0
    assert summary["m_cycle_attempts"] == 1
    assert summary["status"] == "completed_m101_technical_cycle"
    current_contract = json.loads((module.PROJECT_ROOT
        / module.POSITIVE_CURRENT_TAIL_CONTRACT).read_text())
    assert summary["source_tail_contract_sha256"] == module._canonical_json_sha256(
        current_contract["positive_current_candidate"]["rpt_tail"])
    assert summary["conditioned_prefix_not_simulated"] is True
    assert summary["full_144_step_replay_complete"] is False
    assert summary["source_matched"] is False
    assert summary["m102_attempts"] == 0 and summary["m102_execution_authorized"] is False
    assert summary["numerical_path_equivalence_claimed"] is False
    assert saved == ["m101"]
    manifest = json.loads((output / "source_manifest.json").read_text())
    assert manifest["scope"]["rpt_protocol_attempts"] == 0
    assert manifest["scope"]["m_cycle_attempts"] == 1
    assert manifest["scope"]["m101_named_step_limit"] == 6
    assert manifest["source_checkpoint_metadata"]["source_batch_index"] == 19


def test_material_m101_keeps_candidate_identity_through_checkpoint_runner_and_outputs(
    tmp_path, monkeypatch,
):
    code, summary, runner_calls, _, loader_calls, _, output = _run_post_rpt_m101_main(
        tmp_path, monkeypatch, material=True)
    assert code == 0
    assert loader_calls[0]["expected_source_job_id"] == "39945"
    assert loader_calls[0]["material_volume_porosity_candidate"] is True
    assert runner_calls[0]["init"]["material_volume_porosity_candidate"] is True
    assert summary["status"] == "completed_m101_technical_cycle"
    assert summary["source_job_id"] == "39945"
    assert "39945 RPT100" in (output / "README.md").read_text()
    assert summary["material_volume_porosity_candidate"] is True
    assert summary["source_warnings"] == [{"text": "source interpolation warning"}]
    assert summary["source_qualification"]["accepted_batches"] == 20
    manifest = json.loads((output / "source_manifest.json").read_text())
    assert manifest["material_volume_porosity_candidate"] is True
    assert manifest["source_case"] == "material_volume_porosity_candidate"
    assert manifest["source_checkpoint_metadata"][
        "material_volume_porosity_candidate"] is True
    assert manifest["source_full_tail_provenance"][
        "material_volume_porosity_candidate"] is True


def test_post_rpt_m101_does_not_save_continuation_when_six_step_atol_audit_is_incomplete(
    tmp_path, monkeypatch,
):
    code, summary, runner_calls, saved, _, _, _ = _run_post_rpt_m101_main(
        tmp_path, monkeypatch, missing_audit=True)
    assert code == 1
    assert len(runner_calls) == 1
    assert summary["status"] == "m101_acceptance_rejected"
    assert summary["m101_step_attempts"] == 6
    assert len(summary["negative_jtot_atol_audit"]) == 5
    assert saved == []


def _fake_rpt_result(kwargs, *, complete=True, deficient=False, failed=False):
    assert kwargs["rpt_cycle"] == 100
    assert kwargs["starting_solution"] is None
    assert kwargs["anchor_at_0p1c_discharge"] is True
    assert kwargs["positive_current_candidate"] is True
    assert kwargs["negative_jtot_atol_a_m2"] == 1e-10
    # Exercise every solver_factory entry without constructing a DFN.
    solvers = [kwargs["solver_factory"]() for _ in range(21)]
    assert len({id(x) for x in solvers}) == 21
    step_counts = [2, *([4] * 17), 2, 2]
    records = []
    batches = 19 if deficient else 20
    completed_steps = 0
    for index in range(batches):
        accepted = not (failed and index == 1)
        event_count = step_counts[index] if accepted else 0
        if index in (0, 18, 19):
            phases = [f"full_{index}_cc", f"full_{index}_cv"]
        else:
            phases = [f"pulse_{index}_{step}" for step in range(step_counts[index])]
        audit = []
        if accepted:
            for step_index, phase in enumerate(phases):
                has_cv_current = "cv" in phase
                state_count = 181 if has_cv_current else 180
                state_indices = [153, 154, 155, 156, 157] if has_cv_current else [152, 153, 154, 155, 156]
                audit.append({
                    "run_key": f"rpt100_batch_{index}", "step_index": step_index,
                    "phase": phase, "model_identity": 10000 + index * 10 + step_index,
                    "state_count": state_count, "rhs_count": 152,
                    "alg_count": state_count - 152, "state_indices": state_indices,
                    "variable_name": "Negative electrode interfacial current density",
                    "variable_aliases": [{"class": "Variable", "ranges": [state_indices]}],
                    "scale": 1.0, "reference": 0.0,
                    "cv_current_variable_name": "Current variable [A]",
                    "cv_current_state_indices": [152] if has_cv_current else [],
                    "cv_current_variable_aliases": ([{"class": "Variable", "ranges": [[152, 153]]}]
                        if has_cv_current else []),
                    "cv_current_atol_values": [1e-12] if has_cv_current else [],
                    "initial_source": "model.atol", "base_atol": 1e-12,
                    "negative_jtot_atol_a_m2": 1e-10,
                    "negative_jtot_atol_allow_cv": True,
                    "unchanged_count": state_count - 5,
                    "applied_before_solver_setup": True,
                    "model_atol_values_at_state_indices": [1e-10] * 5,
                })
        item = {
            "batch_index": index,
            "batch": {"batch_index": index,
                "steps": [{"phase": phase} for phase in phases]},
            "accepted_for_continuation": accepted,
            "status": "cycle_solver_failed" if not accepted else "completed",
            "forward": {"completed_event_count": event_count},
            "negative_jtot_atol_audit": audit,
        }
        completed_steps += event_count
        records.append(item)
        if accepted:
            kwargs["on_accepted_batch"](item, {"status": "completed", "completed_event_count": event_count})
        payload = {
            "status": "failed" if failed and index == 1 else "running",
            "batches": records.copy(),
            "accepted_batch_count": sum(record["accepted_for_continuation"] for record in records),
            "completed_step_count": completed_steps,
            "negative_jtot_atol_a_m2": kwargs["negative_jtot_atol_a_m2"],
            "negative_jtot_atol_audit": [
                row for record in records for row in record["negative_jtot_atol_audit"]
            ],
            "full_rpt_protocol_complete": False,
            "solver_progress": {"event": "solver_step_ended", "batch_index": index,
                                "phase": "fake_rpt_step"},
        }
        kwargs["publish_progress"](payload)
        if failed and index == 1:
            return payload
    payload = {
        "status": "completed" if complete else "failed",
        "batches": records,
        "accepted_batch_count": 19 if deficient else 20,
        "completed_step_count": completed_steps,
        "negative_jtot_atol_a_m2": kwargs["negative_jtot_atol_a_m2"],
        "negative_jtot_atol_audit": [
            row for record in records for row in record["negative_jtot_atol_audit"]
        ],
        "anchor_at_0p1c_discharge": True,
        "full_rpt_protocol_complete": True,
        "conditioned_prefix_not_simulated": True,
        "source_matched": False,
        "continuation_state_provenance": {
            "full_rpt_protocol_complete": True,
            "conditioned_prefix_not_simulated": True,
            "source_matched": False,
            "scope": "conditioned_rpt100_tail",
            "expected_batch_count": 20,
            "completed_batch_count": 19 if deficient else 20,
            "expected_step_count": 74,
            "completed_step_count": completed_steps,
        },
        "solver_progress": {"event": "solver_step_ended", "batch_index": batches - 1,
                            "phase": "fake_rpt_step"},
    }
    kwargs["publish_progress"](payload)
    return payload


def _run_tail_main(
    tmp_path, monkeypatch, *, complete=True, deficient=False, failed=False,
    missing_audit=False,
):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import sys

    tail = current_source_hashes(tail_contract(approved=True))
    monkeypatch.setattr(module, "_load_positive_current_tail_authority", lambda *a: tail)
    for key, value in {"SLURM_JOB_ID": "123", "SLURM_JOB_PARTITION": "CPUcompute",
                       "SLURM_CPUS_PER_TASK": "4", "SLURMD_NODENAME": "c10"}.items():
        monkeypatch.setenv(key, value)
    template = SimpleNamespace(max_step_duration="48 hours", var_pts={})
    monkeypatch.setattr(module, "_candidate", lambda *a, **k: (
        SimpleNamespace(parameter_values={}), template, {"posterior_sha256": "p", "observation_sha256": "o"}))
    monkeypatch.setattr(module, "load_cell_1_rpt_reference_voltages", lambda **k: {})
    monkeypatch.setattr(module, "load_cell_1_7d_candidate_observations", lambda **k: {})
    monkeypatch.setattr(module, "_write_tail_runtime_manifest", lambda *a, **k: None)
    monkeypatch.setattr(module, "corrected_spatial_averages", lambda: nullcontext())
    from scripts import joule_mj1_7d_rpt_diagnostic as diagnostic
    solver_calls = []
    monkeypatch.setattr(diagnostic, "_runtime_versions", lambda: {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"})
    def make_solver(pybamm, solver_contract, base, versions=None, reference_manifest=None):
        assert solver_contract["purpose"] == "cell_1_nominal_rpt_batch_idaklu_derivative_context"
        assert solver_contract["effective_solver"]["effective_options"]["nonlinear_convergence_coefficient"] == 0.33
        assert versions == {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"}
        solver_calls.append(solver_contract)
        return object(), {"kind": "IDAKLUSolver"}
    monkeypatch.setattr(diagnostic, "_make_solver", make_solver)
    monkeypatch.setattr(module, "_runtime_versions", diagnostic._runtime_versions)
    fake_pybamm = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "pybamm", fake_pybamm)
    calls = []
    def rpt(**kwargs):
        calls.append(kwargs)
        payload = _fake_rpt_result(kwargs, complete=complete, deficient=deficient, failed=failed)
        if missing_audit:
            payload["negative_jtot_atol_audit"] = payload["negative_jtot_atol_audit"][:-1]
        return payload
    monkeypatch.setattr(module, "run_cell_1_nominal_rpt", rpt)
    monkeypatch.setattr(module, "_record", lambda solved, *a: solved)
    monkeypatch.setattr(module, "_save_accepted_response_state", lambda *a: None)
    monkeypatch.setattr(module, "JouleMj1WettedDomainForward", lambda **k: pytest.fail("M runner constructed"))
    output = tmp_path / "tail-output"
    code = module.main(["--positive-current-tail", "--output-dir", str(output)])
    summary = json.loads((output / "summary.json").read_text())
    return code, summary, calls, output, solver_calls


def test_positive_current_tail_records_all_20_batches_74_steps_and_never_runs_m(tmp_path, monkeypatch):
    code, summary, calls, output, solver_calls = _run_tail_main(tmp_path, monkeypatch)
    assert code == 0
    assert len(calls) == 1
    assert calls[0]["negative_jtot_atol_a_m2"] == 1e-10
    assert len(solver_calls) == 21
    assert len({id(value) for value in solver_calls}) == 1
    assert summary["status"] == "completed_rpt100_tail"
    assert summary["rpt_protocol_attempts"] == 1
    assert summary["accepted_rpt_batches"] == 20
    assert summary["completed_rpt_steps"] == 74
    assert summary["m_cycle_attempts"] == 0
    assert summary["conditioned_prefix_not_simulated"] is True
    assert summary["source_matched"] is False
    assert summary["full_rpt_protocol_complete"] is True
    assert summary["completion_scope"] == "conditioned_rpt100_tail"
    assert summary["full_144_step_replay_complete"] is False
    assert summary["eligible_next_m"] is True
    assert summary["m_execution_authorized"] is False
    assert summary["negative_jtot_atol_a_m2"] == 1e-10
    assert summary["base_atol"] == 1e-12
    assert len(summary["negative_jtot_atol_audit"]) == 74
    assert summary["numerical_path_equivalence_claimed"] is False
    assert "NLS/IC and LTE" in summary["atol_error_weight_effect"]
    assert len(summary["attempts"][0]["cycles"]) == 20
    assert summary["attempts"][0]["rpt_protocol"]["full_rpt_protocol_complete"] is True
    assert (output / "execution_claim.json").exists()


def test_positive_current_tail_first_failure_keeps_partial_ledger_and_does_not_retry_or_run_m(tmp_path, monkeypatch):
    code, summary, calls, _, solver_calls = _run_tail_main(tmp_path, monkeypatch, failed=True)
    assert code == 1
    assert len(calls) == 1
    assert len(solver_calls) == 21
    assert summary["status"] != "completed_rpt100_tail"
    assert summary["accepted_rpt_batches"] == 1
    assert summary["m_cycle_attempts"] == 0
    assert len(summary["attempts"][0]["cycles"]) == 2
    assert summary["eligible_next_m"] is False


def test_positive_current_tail_rejects_incomplete_whole_protocol_success_claim(tmp_path, monkeypatch):
    code, summary, calls, _, solver_calls = _run_tail_main(tmp_path, monkeypatch, deficient=True)
    assert code == 1
    assert len(calls) == 1
    assert len(solver_calls) == 21
    assert summary["status"] != "completed_rpt100_tail"
    assert summary["accepted_rpt_batches"] == 19
    assert summary["completed_rpt_steps"] == 72
    assert summary["eligible_next_m"] is False
    assert summary["m_cycle_attempts"] == 0


def test_positive_current_tail_requires_all_74_component_mapping_audits(tmp_path, monkeypatch):
    code, summary, _, _, _ = _run_tail_main(tmp_path, monkeypatch, missing_audit=True)
    assert code == 1
    assert summary["status"] == "rpt100_tail_completion_rejected"
    assert summary["eligible_next_m"] is False


def test_material_porosity_tail_default_gate_stops_before_source_reports_or_output(
    tmp_path, monkeypatch,
):
    _, candidate, authority, closed_tail = material_porosity_tail_authority()
    monkeypatch.setattr(module, "_sha256", lambda *a, **k:
                        pytest.fail("closed material tail read a source report before authorization"))
    monkeypatch.setattr(module, "_require_material_porosity_tail_job",
                        lambda *args: pytest.fail("closed material tail checked compute job before authorization"))
    monkeypatch.setattr(module, "_candidate", lambda *a, **k:
                        pytest.fail("closed material tail constructed a candidate"))
    monkeypatch.setattr(module, "_load_material_porosity_rpt_tail_authority",
                        lambda path: ({}, candidate, authority, closed_tail))
    output = tmp_path / "closed-material-tail"
    with pytest.raises(ValueError, match="execution_approved"):
        module.main(["--material-porosity-tail", "--output-dir", str(output)])
    assert not output.exists()


def test_material_porosity_tail_validator_binds_39887_and_fixed_scope():
    _, candidate, authority, closed_tail = material_porosity_tail_authority(approved=True)
    evidence = module._validate_material_porosity_rpt_tail_authority(
        candidate, authority, closed_tail)
    assert evidence["summary"]["input"]["draw_index"] == 942
    assert evidence["summary"]["actual_counters"]["total_dfn_factory_calls"] == 3
    assert evidence["report"]["models"]["native"]["initial_state"] == (
        evidence["report"]["models"]["material"]["initial_state"])
    assert evidence["report"]["operations"] == {
        "ic_solves": 0, "integrations": 0, "pickle_reads": 0, "training": 0}

    broadened = deepcopy(authority)
    broadened["maximum_rpt_step_attempts"] = 144
    with pytest.raises(ValueError, match="maximum_rpt_step_attempts"):
        module._validate_material_porosity_rpt_tail_authority(
            candidate, broadened, closed_tail)


def test_material_porosity_tail_reuses_only_closed_json_inputs_without_mutating_source():
    _, candidate, authority, closed_tail = material_porosity_tail_authority(approved=True)
    closed_before = deepcopy(closed_tail)
    evidence = module._validate_material_porosity_rpt_tail_authority(
        candidate, authority, closed_tail)
    loaded, run_authority = module._load_material_porosity_tail_inputs(
        candidate, authority, closed_tail, evidence)
    assert loaded["base"]["draw_index"] == 942
    assert loaded["method"]["source_matched"] is False
    assert loaded["reference_summary"]["status"] == "diagnostic_batch_accepted"
    assert "source_state" not in loaded
    assert run_authority["purpose"] == authority["purpose"]
    assert run_authority["authorization"] == authority["authorization"]
    assert closed_tail == closed_before


def _run_material_porosity_tail_main(tmp_path, monkeypatch, *, failed=False):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import sys

    contract, candidate_contract, authority, closed_tail = material_porosity_tail_authority(
        approved=True)
    initial_evidence = module._validate_material_porosity_rpt_tail_authority(
        candidate_contract, authority, closed_tail)
    monkeypatch.setattr(module, "_load_material_porosity_rpt_tail_authority",
                        lambda path: (contract, candidate_contract, authority, closed_tail))
    for key, value in {"SLURM_JOB_ID": "123", "SLURM_JOB_PARTITION": "CPUcompute",
                       "SLURM_CPUS_PER_TASK": "4", "SLURMD_NODENAME": "c9"}.items():
        monkeypatch.setenv(key, value)
    loaded, run_authority = module._load_material_porosity_tail_inputs(
        candidate_contract, authority, closed_tail, initial_evidence)
    monkeypatch.setattr(module, "_load_material_porosity_tail_inputs",
                        lambda *a: (loaded, run_authority))
    monkeypatch.setattr(module, "_tail_runtime_versions", lambda value: {
        "pybamm": "26.4.3", "pybammsolvers": "0.6.0"})
    template = SimpleNamespace(max_step_duration="48 hours", var_pts={})
    monkeypatch.setattr(module, "_candidate", lambda *a, **k: (
        SimpleNamespace(parameter_values={}), template,
        {"posterior_sha256": "p", "observation_sha256": "o"}))
    monkeypatch.setattr(module, "load_cell_1_rpt_reference_voltages", lambda **k: {
        "source": "fake reference"})
    monkeypatch.setattr(module, "load_cell_1_7d_candidate_observations", lambda **k: {})
    monkeypatch.setattr(module, "corrected_spatial_averages", lambda: nullcontext())
    monkeypatch.setitem(sys.modules, "pybamm", SimpleNamespace())
    from scripts import joule_mj1_7d_rpt_diagnostic as diagnostic
    monkeypatch.setattr(diagnostic, "_make_solver", lambda *a, **k: (
        object(), {"kind": "IDAKLUSolver", "versions": {
            "pybamm": "26.4.3", "pybammsolvers": "0.6.0"}}))
    monkeypatch.setattr(module, "_record", lambda solved, *a: solved)
    monkeypatch.setattr(module, "_save_accepted_response_state", lambda *a: None)
    calls = []

    def fake_rpt(**kwargs):
        calls.append(kwargs)
        payload = _fake_rpt_result(kwargs, failed=failed)
        payload["material_volume_porosity_candidate"] = kwargs.get(
            "material_volume_porosity_candidate") is True
        payload["continuation_state_provenance"]["material_volume_porosity_candidate"] = (
            payload["material_volume_porosity_candidate"])
        return payload

    monkeypatch.setattr(module, "run_cell_1_nominal_rpt", fake_rpt)
    output = tmp_path / "material-tail-output"
    code = module.main(["--material-porosity-tail", "--output-dir", str(output)])
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "source_manifest.json").read_text(encoding="utf-8"))
    claim = json.loads((output / "execution_claim.json").read_text(encoding="utf-8"))
    return code, summary, manifest, claim, calls


@pytest.mark.parametrize("failed", [False, True])
def test_material_porosity_tail_reuses_twenty_batch_runner_with_candidate_enabled(
    tmp_path, monkeypatch, failed,
):
    code, summary, manifest, claim, calls = _run_material_porosity_tail_main(
        tmp_path, monkeypatch, failed=failed)
    assert len(calls) == 1
    assert calls[0]["material_volume_porosity_candidate"] is True
    assert calls[0]["positive_current_candidate"] is True
    assert calls[0]["starting_solution"] is None
    assert calls[0]["starting_state_provenance"]["material_volume_porosity_candidate"] is True
    assert summary["mode"] == manifest["mode"] == "material_porosity_tail"
    assert summary["material_volume_porosity_candidate"] is True
    assert summary["material_porosity_method_authorization"]["source"].startswith("Explicit user approval")
    assert summary["material_porosity_execution_authorization"]["source"].startswith("fake material")
    assert summary["material_porosity_initial_state_source"]["report_sha256"] == (
        module.MATERIAL_POROSITY_TAIL_SOURCE_REPORT_SHA256)
    assert summary["base_closed_tail_method_authorization_role"] == "historical input/source only"
    assert summary["base_closed_tail_execution_authorization_reused"] is False
    assert summary["base_closed_tail_budget_reused"] is False
    assert manifest["base_closed_tail_contract"]["budget_reused"] is False
    assert manifest["material_porosity_execution_authorization"]["source"].startswith("fake material")
    assert claim["material_volume_porosity_candidate"] is True
    assert claim["mode"] == "material_porosity_tail"
    assert summary["m_cycle_attempts"] == 0
    assert summary["m_execution_authorized"] is False
    if failed:
        assert code == 1
        assert summary["status"] != "completed_rpt100_tail"
        assert summary["accepted_rpt_batches"] == 1
        assert summary["next_m_cycle"] is None
    else:
        assert code == 0
        assert summary["status"] == "completed_rpt100_tail"
        assert summary["accepted_rpt_batches"] == 20
        assert summary["completed_rpt_steps"] == 74
        assert summary["next_m_cycle"] == 101
        assert summary["eligible_next_m"] is True
        assert summary["full_144_step_replay_complete"] is False


@pytest.mark.parametrize("rpt_ok,m_ok", [(False, False), (True, False), (True, True)])
def test_pilot_attempts_one_m_only_after_whole_rpt_and_keeps_rpt_ledger_separate(
    tmp_path, monkeypatch, rpt_ok, m_ok,
):
    from types import SimpleNamespace
    config_path = tmp_path / "contract.json"
    config_path.write_text(json.dumps(contract()))
    for key, value in {"SLURM_JOB_ID": "123", "SLURM_JOB_PARTITION": "CPUcompute",
                       "SLURM_CPUS_PER_TASK": "4"}.items():
        monkeypatch.setenv(key, value)
    template = SimpleNamespace(max_step_duration="48 hours", var_pts={})
    monkeypatch.setattr(module, "_candidate", lambda *a, **k: (
        SimpleNamespace(parameter_values={}), template, {}))
    monkeypatch.setattr(module, "load_cell_1_rpt_reference_voltages", lambda **k: {})
    monkeypatch.setattr(module, "load_cell_1_7d_candidate_observations", lambda **k: {})
    monkeypatch.setattr(module, "_write_runtime_manifest", lambda *a: None)
    rpt_calls = []
    def rpt(**kwargs):
        rpt_calls.append(kwargs)
        payload = {"status": "completed" if rpt_ok else "failed", "batches": [{"batch_index": i} for i in range(20)],
                   "full_rpt_protocol_complete": rpt_ok, "accepted_batch_count": 20 if rpt_ok else 19,
                   "solver_progress": {"event": "solver_step_ended", "batch_index": 19,
                       "phase": "rpt100_0p5c_full_discharge_cv", "experiment_cycle_number": [1, 1]}}
        kwargs["publish_progress"](payload)
        return {**payload, "final_handoff": object(), "final_boundary": object(),
                "continuation_solution": object(), "mechanical_lam_increment_mol": 0,
                "continuation_state_provenance": {"completed_event": "rpt100_two_mode_protocol_complete"}}
    monkeypatch.setattr(module, "run_cell_1_nominal_rpt", rpt)
    calls = []
    class Runner:
        def __init__(self, **kwargs):
            self.progress_callback = kwargs.get("progress_callback")
        def run_coupled_m_cycle(self, **kwargs):
            calls.append(kwargs)
            if self.progress_callback is not None:
                self.progress_callback({"event": "solver_step_started", "phase": "CC1",
                    "forward_cycle_number": 101, "experiment_cycle_number": [1, 1]})
            return {"cycle_number": 101, "accepted_for_continuation": m_ok,
                    "status": "completed" if m_ok else "cycle_solver_failed",
                    "forward": {"status": "completed" if m_ok else "failed"}}
    monkeypatch.setattr(module, "JouleMj1WettedDomainForward", Runner)
    monkeypatch.setattr(module, "_record", lambda solved, *a: solved)
    saved = []
    monkeypatch.setattr(module, "_save_accepted_response_state", lambda *a: saved.append(a[-1]))
    output = tmp_path / "output"
    code = module.main(["--config", str(config_path), "--output-dir", str(output)])
    summary = json.loads((output / "summary.json").read_text())
    assert code == (0 if rpt_ok and m_ok else 1)
    assert len(rpt_calls) == 1
    assert "positive_current_candidate" not in rpt_calls[0]
    assert len(calls) == summary["m_cycle_attempts"] == int(rpt_ok)
    assert len(summary["attempts"][0]["rpt_protocol"]["batches"]) == 20
    assert len(summary["attempts"][0]["cycles"]) == 20 + int(rpt_ok)
    assert saved == (["m101"] if rpt_ok and m_ok else [])
    event = summary["solver_progress"]
    assert event["stage"] == ("m_cycle" if rpt_ok else "rpt_protocol")
    assert event["experiment_cycle_number"] == [1, 1]
    if rpt_ok:
        assert event["nominal_cycle_number"] == 101
        assert event["phase"] == "CC1"
    else:
        assert event["batch_index"] == 19
    assert "accepted_for_continuation" not in event
    with pytest.raises(FileExistsError):
        module.main(["--config", str(config_path), "--output-dir", str(output)])


def test_rpt_volume_context_mode_is_mutually_exclusive(tmp_path):
    with pytest.raises(SystemExit) as error:
        module.main([
            "--rpt-volume-context", "--to-rpt200",
            "--config", str(module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT),
            "--output-dir", str(tmp_path / "not-created"),
        ])
    assert error.value.code == 2
    assert not (tmp_path / "not-created").exists()


def test_rpt_volume_context_has_a_distinct_slurm_mode():
    script = (module.PROJECT_ROOT
        / "slurm/joule_mj1_7d_rpt_pilot.sbatch").read_text(encoding="utf-8")
    assert "rpt_volume_context" in script
    assert "--rpt-volume-context" in script


def test_rpt_volume_context_closed_gate_stops_before_source_state_or_factory(
    tmp_path, monkeypatch,
):
    output = tmp_path / "volume-context-not-created"
    for name in (
        "_load_rpt_volume_context_source_metadata", "load_coupled_checkpoint",
        "_load_post_rpt_m101_inputs", "_candidate", "_tail_runtime_versions",
        "load_cell_1_rpt_reference_voltages", "JouleMj1WettedDomainForward",
    ):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, lambda *a, _name=name, **k: pytest.fail(
                f"{_name} accessed before the RPT volume-context execution gate"))
    with pytest.raises(ValueError, match="method_approved|execution_approved"):
        module.main([
            "--rpt-volume-context", "--config", str(
                module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT),
            "--output-dir", str(output),
        ])
    assert not output.exists()


@pytest.mark.parametrize("field,value", [
    ("batch_index", 17), ("maximum_rpt_batch_attempts", 2),
    ("maximum_rpt_step_attempts", 4), ("maximum_m_cycle_attempts", 1),
    ("volume_tolerance_m3", 2e-11), ("amount_tolerance_mol", 2e-9 + 1e-12),
])
def test_rpt_volume_context_rejects_broadened_scope(field, value):
    authority = deepcopy(json.loads((module.PROJECT_ROOT
        / module.POSITIVE_CURRENT_TAIL_CONTRACT).read_text(encoding="utf-8")
    )["positive_current_candidate"]["rpt_volume_context"])
    authority[field] = value
    with pytest.raises(ValueError, match="contract differs"):
        module._validate_rpt_volume_context_authority(authority)


def test_rpt_volume_context_source_metadata_is_json_only_and_binds_closed_39864(
    monkeypatch,
):
    contract, authority = module._load_rpt_volume_context_authority(
        module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT)
    tail = contract["positive_current_candidate"]["rpt_tail"]
    loaded = module._load_post_rpt_m101_inputs(tail)
    original_sha256 = module._sha256

    def reject_pickle_read(path):
        assert Path(path).suffix != ".pkl", "JSON-only metadata gate read native checkpoint bytes"
        return original_sha256(path)

    monkeypatch.setattr(module, "_sha256", reject_pickle_read)
    metadata = module._load_rpt_volume_context_source_metadata(
        contract, authority, tail, loaded)
    assert metadata["source_validation"] == (
        "json_only_closed_39864_accepted_rpt200_batch17")
    assert metadata["source_run_summary"]["status"] == "stopped_at_rpt_failure"
    assert metadata["source_terminal_audit"]["budget_closed"] is True
    assert metadata["source_terminal_audit"]["unused_budget_reusable"] is False
    assert metadata["source_summary"]["name"] == "rpt200_batch_17"
    assert metadata["solver_provenance"]["kind"] == "IDAKLUSolver"
    assert len(metadata["solver_provenance"]["effective_options"]) == 36


def test_rpt_volume_context_authorized_fake_gate_binds_all_runtime_sources():
    authority = deepcopy(json.loads((module.PROJECT_ROOT
        / module.POSITIVE_CURRENT_TAIL_CONTRACT).read_text(encoding="utf-8")
    )["positive_current_candidate"]["rpt_volume_context"])
    authority.update(
        method_approved=True,
        method_authorization={"source": "fake regression", "scope": "hash validation only"},
        execution_approved=True,
        authorization={"source": "fake regression", "scope": "hash validation only"},
        budget_consumed=False,
        source_code_sha256={
            relative: module._sha256(module.PROJECT_ROOT / relative)
            for relative in module.RPT_VOLUME_CONTEXT_SOURCE_CODE_FILES
        },
    )
    module._validate_rpt_volume_context_authority(authority)
    authority["source_code_sha256"]["src/degradation/joule_mj1_protocol.py"] = "0" * 64
    with pytest.raises(ValueError, match="runtime source SHA differs"):
        module._validate_rpt_volume_context_authority(authority)


def test_rpt_volume_context_runs_only_planned_batch_18_with_read_only_diagnostic(
    tmp_path, monkeypatch,
):
    from contextlib import contextmanager
    from types import SimpleNamespace
    import sys

    contract, authority = module._load_rpt_volume_context_authority(
        module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT)
    authority = deepcopy(authority)
    authority.update(
        method_approved=True,
        method_authorization={"source": "fake regression", "scope": "controller fakes only"},
        execution_approved=True,
        authorization={"source": "fake regression", "scope": "no DFN or solver"},
        budget_consumed=False,
    )
    monkeypatch.setattr(module, "_load_rpt_volume_context_authority",
        lambda path: (contract, authority))
    monkeypatch.setattr(module, "_validate_rpt_volume_context_authority", lambda block: None)
    monkeypatch.setattr(module, "_require_positive_current_tail_job", lambda: None)
    for key, value in {
        "SLURM_JOB_ID": "999", "SLURM_JOB_PARTITION": "CPUcompute",
        "SLURM_CPUS_PER_TASK": "4", "SLURMD_NODENAME": "c10",
    }.items():
        monkeypatch.setenv(key, value)

    from degradation.joule_mj1_protocol import nominal_rpt_batch_plan
    reference = {"reference_id": "cell_1_fresh_first_logged_voltage"}
    batch_plan = nominal_rpt_batch_plan(200, module.load_cell_1_rpt_reference_voltages(
        data_root=module.PROJECT_ROOT / "data"))["batches"]
    batch = batch_plan[18]
    monkeypatch.setattr(module, "_load_post_rpt_m101_inputs", lambda tail: {
        "base": {"seven_d_log10": [0.0] * 7},
        "domain": {"amount_tolerance_mol": 2e-9, "volume_tolerance_m3": 1e-11,
                   "ec_partial_molar_volume_m3_mol": 6.667e-5},
        "method": {"method": "registered fake protocol"},
        "derivative_context": {"effective_solver": {"effective_options": {"x": 1}}},
        "derivative_path": module.PROJECT_ROOT / "configs/joule_mj1_7d_rpt_derivative_context.json",
    })
    source_metadata = {
        "source_validation": "fake_json_gate",
        "m101_source_validation": "fake_m101_json_gate",
        "expected_execution_config_sha256": "c" * 64,
        "source_state_sha256": authority["source_state_sha256"],
        "posterior_sha256": "a" * 64,
        "observation_sha256": "b" * 64,
        "solver_provenance": {"kind": "fake IDAKLU", "versions": {"pybamm": "26.4.3"}},
        "solver_recipe_source": "configs/joule_mj1_7d_rpt_derivative_context.json",
        "solver_recipe_sha256": "d" * 64,
    }
    order = []
    monkeypatch.setattr(module, "_load_rpt_volume_context_source_metadata",
        lambda *args: order.append("source_gate") or source_metadata)
    native_state, boundary, handoff = object(), object(), object()
    checkpoint = SimpleNamespace(
        native_state=native_state, boundary=boundary, handoff=handoff,
        mechanical_lam_increment_mol=.0001,
        provenance={"completed_cycle": 200, "completed_event": "rpt200_batch_complete",
                    "batch_index": 17, "scope": "single_rpt_batch",
                    "full_rpt_protocol_complete": False},
        source_metadata={"rpt_checkpoint_scope": "single_rpt_batch"},
        record={"cycle_number": 200, "batch": {"batch_index": 17}},
    )
    loader_calls = []
    monkeypatch.setattr(module, "load_coupled_checkpoint", lambda **kwargs:
        order.append("checkpoint_load") or loader_calls.append(kwargs) or checkpoint)
    monkeypatch.setattr(module, "_tail_runtime_versions", lambda loaded: {
        "pybamm": "26.4.3", "pybammsolvers": "0.6.0"})
    def candidate_factory(*args, **kwargs):
        assert scope["active"]
        order.append("candidate")
        return (
            SimpleNamespace(parameter_values={"fixed": True}),
            SimpleNamespace(max_step_duration="48 hours", var_pts={"x_n": 20}),
            {"posterior_sha256": "a" * 64, "observation_sha256": "b" * 64},
        )
    monkeypatch.setattr(module, "_candidate", candidate_factory)
    monkeypatch.setattr(module, "load_cell_1_rpt_reference_voltages", lambda **kwargs: reference)
    monkeypatch.setattr(module, "nominal_rpt_batch_plan", lambda cycle, ref: {"batches": batch_plan})

    scope = {"active": False}

    @contextmanager
    def corrected_scope():
        scope["active"] = True
        try:
            yield
        finally:
            scope["active"] = False

    monkeypatch.setattr(module, "corrected_spatial_averages", corrected_scope)
    output = tmp_path / "volume-context-output"
    monkeypatch.setattr(module, "_write_rpt_volume_context_manifest", lambda *args: None)
    solver = object()
    provenance = source_metadata["solver_provenance"]
    diagnostic = {"start_time_s": 0.0, "end_time_s": 42.0,
                  "solid_volume_m3": [1.0, 2.0], "read_only": True}
    calls = {"runner_init": None, "batch": None}

    class Runner:
        def __init__(self, **kwargs):
            assert scope["active"]
            order.append("runner")
            calls["runner_init"] = kwargs
            self.negative_jtot_atol_audit = [{"fake": True}]

        def run_coupled_rpt_batch(self, **kwargs):
            order.append("batch")
            calls["batch"] = kwargs
            for step in batch["steps"]:
                calls["runner_init"]["progress_callback"]({
                    "event": "solver_step_started", "phase": step["phase"],
                })
            return {
                "status": "cycle_boundary_rejected",
                "accepted_for_continuation": False,
                "dryout_observables": {"volume_diagnostic": diagnostic},
                "boundary_update": {"accepted": False},
                "forward": {
                    "status": "completed", "phase": "rpt_protocol_batch",
                    "step_results": [
                        {"phase": step["phase"], "event_completed": True,
                         "time_s": [0.0, 1.0], "terminal_voltage_v": [3.4, 3.3],
                         "current_a": [0.35, 0.35], "discharge_capacity_ah": [0.0, .1],
                         "throughput_capacity_ah": [0.0, .1]}
                        for step in batch["steps"]
                    ],
                    "continuation_solution": object(),
                },
            }

    monkeypatch.setattr(module, "JouleMj1WettedDomainForward", Runner)
    monkeypatch.setattr(module, "_negative_jtot_atol_audit_matches_batch",
        lambda audit, target, atol: audit == [{"fake": True}] and target is batch and atol == 1e-10)
    from scripts import joule_mj1_7d_rpt_diagnostic as diagnostic_module
    monkeypatch.setattr(diagnostic_module, "_make_solver",
        lambda *args, **kwargs: (solver, provenance))
    monkeypatch.setitem(sys.modules, "pybamm", SimpleNamespace())

    result = module.main([
        "--rpt-volume-context", "--config", str(
            module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT),
        "--output-dir", str(output),
    ])
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert result == 1
    assert loader_calls[0]["case_name"] == "rpt200_batch_17"
    assert loader_calls[0]["completed_cycle"] == 200
    assert loader_calls[0]["batch_index"] == 17
    assert calls["runner_init"]["volume_diagnostic"] is True
    assert calls["runner_init"]["positive_current_candidate"] is True
    assert calls["runner_init"]["negative_jtot_atol_a_m2"] == 1e-10
    assert calls["runner_init"]["negative_jtot_atol_allow_cv"] is True
    assert calls["runner_init"]["handoff"] is handoff
    assert calls["batch"]["batch"] is batch
    assert calls["batch"]["starting_solution"] is native_state
    assert calls["batch"]["boundary"] is boundary
    assert calls["batch"]["mechanical_lam_increment_mol"] == .0001
    assert len(calls["batch"]["batch"]["steps"]) == 2
    assert order == ["source_gate", "checkpoint_load", "candidate", "runner", "batch"]
    assert summary["rpt_protocol_attempts"] == summary["m_cycle_attempts"] == 0
    assert summary["rpt_batch_attempts"] == 1 and summary["rpt_step_attempts"] == 2
    assert summary["next_m_released"] is False
    assert summary["accepted_checkpoint_persisted"] is False
    assert summary["volume_diagnostic"] == diagnostic
    record = json.loads((output / "rpt200_batch_18.json").read_text(encoding="utf-8"))
    assert record["dryout_observables"]["volume_diagnostic"] == diagnostic
    assert (output / "rpt200_batch_18_trajectory.npz").exists()


def test_rpt_volume_context_preserves_solver_error_with_partial_audit_and_no_volume_data(
    tmp_path, monkeypatch,
):
    from contextlib import contextmanager
    from types import SimpleNamespace
    import sys

    monkeypatch.setenv("SLURM_JOB_ID", "1000")
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    args = SimpleNamespace(output_dir=tmp_path / "solver-error-output", config=config)
    authority = {"purpose": "cell_1_rpt200_volume_context", "authorization": {
        "source": "fake regression", "scope": "stubbed error record only",
    }, "method_authorization": {"source": "fake regression", "scope": "stubbed error record only"},
        "source_run": "fake source", "source_summary": "fake-summary.json",
        "source_summary_sha256": "a" * 64, "source_state_sha256": "b" * 64,
        "source_execution_config_sha256": "c" * 64}
    loaded = {"base": {"seven_d_log10": [0.0] * 7},
        "domain": {"amount_tolerance_mol": 2e-9, "volume_tolerance_m3": 1e-11,
                   "ec_partial_molar_volume_m3_mol": 6.667e-5},
        "derivative_context": {}}
    solver_provenance = {"kind": "fake IDAKLU", "versions": {"pybamm": "26.4.3"}}
    source_metadata = {"source_validation": "fake_json_gate",
        "m101_source_validation": "fake_m101_json_gate",
        "solver_provenance": solver_provenance,
        "solver_recipe_source": "fake-recipe.json", "solver_recipe_sha256": "d" * 64}
    checkpoint = SimpleNamespace(
        handoff=object(), native_state=object(), boundary=object(),
        mechanical_lam_increment_mol=0.0001,
        provenance={"completed_cycle": 200, "completed_event": "rpt200_batch_complete",
                    "batch_index": 17, "scope": "single_rpt_batch",
                    "full_rpt_protocol_complete": False},
        source_metadata={"rpt_checkpoint_scope": "single_rpt_batch"},
        record={"cycle_number": 200, "batch": {"batch_index": 17}},
    )
    candidate = SimpleNamespace(parameter_values={"fixed": True})
    template = SimpleNamespace(max_step_duration="48 hours", var_pts={"x_n": 20})
    bundle = {"posterior_sha256": "e" * 64, "observation_sha256": "f" * 64}
    batch = {"rpt_cycle": 200, "batch_index": 18, "kind": "full_discharge",
        "steps": [{"phase": "CC"}, {"phase": "CV"}]}
    versions = {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"}
    monkeypatch.setattr(module, "_write_rpt_volume_context_manifest", lambda *args: None)

    @contextmanager
    def corrected_scope():
        yield

    monkeypatch.setattr(module, "corrected_spatial_averages", corrected_scope)
    from scripts import joule_mj1_7d_rpt_diagnostic as diagnostic_module
    solver = object()
    monkeypatch.setattr(diagnostic_module, "_make_solver",
        lambda *args, **kwargs: (solver, solver_provenance))
    monkeypatch.setitem(sys.modules, "pybamm", SimpleNamespace())

    failure_message = "SolverError: IDAKLU failed during the first RPT200 batch step"
    failure_traceback = "Traceback (most recent call last):\n  SolverError: IDAKLU failed\n"
    partial_audit = [{"step_index": 0, "phase": "CC", "partial": True}]

    class Runner:
        def __init__(self, **kwargs):
            assert kwargs["volume_diagnostic"] is True
            self.negative_jtot_atol_audit = partial_audit

        def run_coupled_rpt_batch(self, **kwargs):
            return {
                "status": "cycle_solver_failed",
                "accepted_for_continuation": False,
                "forward": {
                    "status": "failed",
                    "failure_message": failure_message,
                    "failure_traceback": failure_traceback,
                    "step_results": [{"phase": "CC", "event_completed": False,
                        "time_s": [0.0], "terminal_voltage_v": [3.7],
                        "current_a": [0.35], "discharge_capacity_ah": [0.0],
                        "throughput_capacity_ah": [0.0]}],
                },
            }

    monkeypatch.setattr(module, "JouleMj1WettedDomainForward", Runner)
    result = module._run_rpt_volume_context(
        args, authority, loaded, source_metadata, checkpoint,
        candidate, template, bundle, batch, versions,
    )
    summary = json.loads((args.output_dir / "summary.json").read_text(encoding="utf-8"))
    record = json.loads((args.output_dir / "rpt200_batch_18.json").read_text(encoding="utf-8"))
    assert result == 1
    assert summary["status"] == "cycle_solver_failed"
    assert summary["failure_message"] == failure_message
    assert summary["failure_traceback"] == failure_traceback
    assert summary["accepted_for_continuation"] is False
    assert summary["volume_diagnostic"] is None
    assert summary["negative_jtot_atol_audit"] == partial_audit
    assert record["status"] == "cycle_solver_failed"
    assert record["forward"]["status"] == "failed"
    assert record["forward"]["failure_traceback"] == failure_traceback
    assert record["negative_jtot_atol_audit"] == partial_audit


def test_material_porosity_graph_audit_closed_gate_stops_before_versions_output_or_helper(
    tmp_path, monkeypatch,
):
    output = tmp_path / "porosity-graph-not-created"
    for name in ("_runtime_versions", "_require_material_porosity_graph_audit_job",
                 "_audit_material_volume_porosity_graphs", "_candidate"):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, lambda *a, _name=name, **k: pytest.fail(
                f"{_name} accessed before the material-porosity graph execution gate"))
    with pytest.raises(ValueError, match="execution_approved"):
        module.main([
            "--material-porosity-graph-audit", "--config", str(
                module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT),
            "--output-dir", str(output),
        ])
    assert not output.exists()


def test_material_porosity_graph_audit_rejects_scope_and_source_hash_drift():
    _, candidate, authority = material_porosity_graph_authority(approved=True)
    module._validate_material_porosity_graph_audit_authority(candidate, authority)

    broadened = deepcopy(authority)
    broadened["maximum_factory_calls"] = 3
    with pytest.raises(ValueError, match="scope differs"):
        module._validate_material_porosity_graph_audit_authority(candidate, broadened)

    changed_source = deepcopy(authority)
    changed_source["source_code_sha256"][
        "src/degradation/joule_mj1_porosity.py"] = "0" * 64
    with pytest.raises(ValueError, match="source SHA differs"):
        module._validate_material_porosity_graph_audit_authority(candidate, changed_source)

    changed_report = deepcopy(authority)
    changed_report["source_mapping_audit_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="mapping audit SHA differs"):
        module._validate_material_porosity_graph_audit_authority(candidate, changed_report)


def test_material_porosity_graph_audit_cli_uses_only_fake_graph_helper(
    tmp_path, monkeypatch,
):
    import sys

    contract, candidate, authority = material_porosity_graph_authority(approved=True)
    monkeypatch.setattr(module, "_load_material_porosity_graph_audit_authority",
        lambda path: (contract, candidate, authority))
    for key, value in {
        "SLURM_JOB_ID": "1001", "SLURM_JOB_PARTITION": "CPUcompute",
        "SLURM_CPUS_PER_TASK": "4", "SLURMD_NODENAME": "c10",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(module, "_runtime_versions", lambda: {
        "pybamm": "26.4.3", "pybammsolvers": "0.6.0"})
    monkeypatch.setattr(module, "_candidate", lambda *a, **k: pytest.fail(
        "porosity graph audit read parameter candidates"))
    monkeypatch.setattr(module, "_load_post_rpt_m101_inputs", lambda *a, **k: pytest.fail(
        "porosity graph audit read an old-run source chain"))
    monkeypatch.setattr(module, "load_coupled_checkpoint", lambda *a, **k: pytest.fail(
        "porosity graph audit read a checkpoint"))

    import degradation.joule_mj1_porosity as porosity_module
    helper_calls = []

    def fake_graph_audit(*, publish_progress):
        helper_calls.append(True)
        publish_progress({"event": "model_build_started", "variant": "native",
                          "factory_attempt": 1})
        publish_progress({"event": "model_build_completed", "variant": "native",
                          "completed_models": 1})
        publish_progress({"event": "model_build_started", "variant": "material",
                          "factory_attempt": 2})
        publish_progress({"event": "model_build_completed", "variant": "material",
                          "completed_models": 2})
        return {
            "models": {
                "native": {"porosity_submodel": "ReactionDriven", "state_symbols": ["x"]},
                "material": {"porosity_submodel": "MaterialVolumePorosity", "state_symbols": ["x"]},
            },
            "state_symbols_match": True,
            "parameter_keys_match": True,
            "other_submodel_classes_match": True,
            "porosity_expression_changed": True,
            "actual_factory_calls": 2,
            "operations": {
                "parameter_processing": 0, "discretisation": 0,
                "equation_evaluations": 0, "ic_solves": 0,
                "integrations": 0, "pickle_reads": 0, "training": 0,
            },
        }

    monkeypatch.setattr(porosity_module, "audit_material_volume_porosity_graphs",
        fake_graph_audit, raising=False)
    output = tmp_path / "porosity-graph-output"
    result = module.main([
        "--material-porosity-graph-audit", "--config", str(
            module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT),
        "--output-dir", str(output),
    ])
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "source_manifest.json").read_text(encoding="utf-8"))
    report = json.loads((output / "graph_audit.json").read_text(encoding="utf-8"))
    assert result == 0
    assert helper_calls == [True]
    assert summary["status"] == "completed"
    assert summary["factory_attempts"] == summary["completed_models"] == 2
    assert summary["actual_factory_calls"] == 2
    assert len(summary["progress_events"]) == 4
    assert report["actual_factory_calls"] == 2
    assert manifest["execution_authorization"] == authority["authorization"]
    assert manifest["runtime_sources_sha256"] == authority["source_code_sha256"]
    assert manifest["actual_factory_calls"] == manifest["completed_models"] == 2
    assert manifest["parameter_values_loaded"] is False
    assert manifest["states_loaded"] is False
    assert manifest["solver_constructed"] is False


def test_material_porosity_graph_audit_rejects_wrong_pybamm_version_before_output(
    tmp_path, monkeypatch,
):
    contract, candidate, authority = material_porosity_graph_authority(approved=True)
    monkeypatch.setattr(module, "_load_material_porosity_graph_audit_authority",
        lambda path: (contract, candidate, authority))
    for key, value in {
        "SLURM_JOB_ID": "1003", "SLURM_JOB_PARTITION": "CPUcompute",
        "SLURM_CPUS_PER_TASK": "4", "SLURMD_NODENAME": "c10",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(module, "_runtime_versions", lambda: {
        "pybamm": "26.5.0", "pybammsolvers": "0.6.0"})
    output = tmp_path / "porosity-wrong-version"
    with pytest.raises(ValueError, match="PyBaMM 26.4.3"):
        module.main([
            "--material-porosity-graph-audit", "--config", str(
                module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT),
            "--output-dir", str(output),
        ])
    assert not output.exists()


def test_material_porosity_graph_audit_preserves_first_failure_and_partial_progress(
    tmp_path, monkeypatch,
):
    import degradation.joule_mj1_porosity as porosity_module

    contract, candidate, authority = material_porosity_graph_authority(approved=True)
    monkeypatch.setattr(module, "_load_material_porosity_graph_audit_authority",
        lambda path: (contract, candidate, authority))
    for key, value in {
        "SLURM_JOB_ID": "1002", "SLURM_JOB_PARTITION": "CPUcompute",
        "SLURM_CPUS_PER_TASK": "4", "SLURMD_NODENAME": "c10",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(module, "_runtime_versions", lambda: {"pybamm": "26.4.3"})
    calls = []

    def fail_first_factory(*, publish_progress):
        calls.append(True)
        publish_progress({"event": "model_build_started", "variant": "native",
                          "factory_attempt": 1})
        raise RuntimeError("fake native graph factory failed")

    monkeypatch.setattr(porosity_module, "audit_material_volume_porosity_graphs",
        fail_first_factory, raising=False)
    output = tmp_path / "porosity-graph-failure"
    result = module.main([
        "--material-porosity-graph-audit", "--config", str(
            module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT),
        "--output-dir", str(output),
    ])
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "source_manifest.json").read_text(encoding="utf-8"))
    assert result == 1
    assert calls == [True]
    assert summary["status"] == "execution_error"
    assert summary["factory_attempts"] == 1
    assert summary["completed_models"] == 0
    assert summary["failure_message"] == "RuntimeError: fake native graph factory failed"
    assert "fake native graph factory failed" in summary["failure_traceback"]
    assert summary["progress_events"] == [{
        "event": "model_build_started", "variant": "native", "factory_attempt": 1,
    }]
    assert manifest["factory_attempts"] == 1
    assert manifest["completed_models"] == 0
    assert not (output / "graph_audit.json").exists()


def test_material_porosity_graph_audit_has_a_separate_slurm_entry():
    script = (module.PROJECT_ROOT
        / "slurm/joule_mj1_7d_porosity_audit.sbatch").read_text(encoding="utf-8")
    assert "--partition=CPUcompute" in script
    assert "--nodelist=c10" in script
    assert "--cpus-per-task=4" in script
    assert "--mem=0" in script
    assert "--time=01:00:00" in script
    assert "--no-requeue" in script
    assert "slurm_logs/%x-%j.out" in script
    assert "Miniforge/3" in script
    assert "--material-porosity-graph-audit" in script
    assert "--material-porosity-initial-audit" in script
    assert "[graph|initial]" in script


def test_material_porosity_graph_audit_retains_consumed_authorization_but_denies_execution():
    _, candidate, authority = material_porosity_graph_authority(approved=True)
    authority['execution_approved'] = False
    authority['budget_consumed'] = {'slurm_job_id': '39885', 'state': 'COMPLETED', 'factory_calls': 2}
    with pytest.raises(ValueError, match='execution_approved requires separate authorization'):
        module._validate_material_porosity_graph_audit_authority(candidate, authority)
    authority['execution_approved'] = True
    with pytest.raises(ValueError, match='budget is consumed'):
        module._validate_material_porosity_graph_audit_authority(candidate, authority)


def test_material_porosity_initial_audit_default_gate_stops_before_output_or_inputs(
    tmp_path, monkeypatch,
):
    contract, candidate, authority = material_porosity_initial_state_authority()
    config_path = tmp_path / "unapproved_initial_audit.json"
    contract["positive_current_candidate"]["material_porosity_candidate"] = candidate
    config_path.write_text(json.dumps(contract), encoding="utf-8")
    monkeypatch.setattr(module, "_load_material_porosity_initial_state_audit_authority",
                        lambda path: (contract, candidate, authority))
    monkeypatch.setattr(module, "_require_material_porosity_graph_audit_job",
                        lambda: pytest.fail("compute gate checked before approval"))
    monkeypatch.setattr(module, "_load_material_porosity_initial_state_audit_inputs",
                        lambda *a: pytest.fail("inputs read before approval"))
    monkeypatch.setattr(module, "_runtime_versions",
                        lambda: pytest.fail("runtime inspected before approval"))
    output = tmp_path / "initial-not-created"
    with pytest.raises(ValueError, match="execution_approved"):
        module.main([
            "--material-porosity-initial-audit", "--config", str(config_path),
            "--output-dir", str(output),
        ])
    assert not output.exists()


def test_7d_pilot_parameter_candidate_split_keeps_forward_only_in_full_entry(monkeypatch):
    from types import SimpleNamespace
    import sys

    from scripts import joule_mj1_7d_pilot as pilot

    config = json.loads((module.PROJECT_ROOT
        / "configs/joule_mj1_7d_plating_scale_0p00001.json").read_text(encoding="utf-8"))
    candidate = SimpleNamespace(parameter_keys_complete_for_audited_dfn=True,
                                parameter_values={"p": 1})
    bundle = {"posterior_sha256": "posterior", "observation_sha256": "observation"}
    monkeypatch.setattr(pilot, "_parameter_candidate", lambda *args: (candidate, bundle))
    solver = object()
    solver_kwargs = []
    monkeypatch.setitem(sys.modules, "pybamm", SimpleNamespace(
        CasadiSolver=lambda **kwargs: solver_kwargs.append(kwargs) or solver))
    forward_kwargs = []
    monkeypatch.setattr(pilot, "JouleMj1SevenDForward",
                        lambda **kwargs: forward_kwargs.append(kwargs) or "forward")

    result = pilot._candidate(config, None, None)
    assert result == (candidate, "forward", bundle)
    assert solver_kwargs == [{"mode": "safe", "rtol": config["solver"]["rtol"],
                              "atol": config["solver"]["atol"]}]
    assert forward_kwargs[0]["full_parameter_values"] == {"p": 1}
    assert forward_kwargs[0]["solver"] is solver


def test_material_porosity_initial_audit_uses_only_fake_parameter_and_state_helpers(
    tmp_path, monkeypatch,
):
    config_path, _, _, _, solver_calls, audit_calls = _install_material_porosity_initial_audit_fakes(
        monkeypatch, tmp_path)
    output = tmp_path / "initial-audit-output"
    result = module.main([
        "--material-porosity-initial-audit", "--config", str(config_path),
        "--output-dir", str(output),
    ])
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "source_manifest.json").read_text(encoding="utf-8"))
    report = json.loads((output / "initial_state_audit.json").read_text(encoding="utf-8"))
    assert result == 0
    assert len(solver_calls) == len(audit_calls) == 1
    assert summary["status"] == "completed"
    assert summary["actual_counters"] == {
        "standard_parameter_audit_dfns": 1,
        "wetted_factory_calls_started": 2,
        "solver_constructions": 1,
        "simulation_builds": 2,
        "initial_evaluation_passes_completed": 2,
        "total_dfn_factory_calls": 3,
    }
    assert summary["old_boundary_comparison_used_as_acceptance"] is False
    assert summary["continuation_state_emitted"] is False
    assert report["factory_calls"] == report["initial_evaluations"] == 2
    assert manifest["actual_counters"] == summary["actual_counters"]
    assert not list(output.glob("*_state.pkl"))
    assert not (output / "trajectories.npz").exists()


def test_material_porosity_initial_audit_preserves_first_failure_and_progress(
    tmp_path, monkeypatch,
):
    config_path, _, _, _, solver_calls, audit_calls = _install_material_porosity_initial_audit_fakes(
        monkeypatch, tmp_path, fail=True)
    output = tmp_path / "initial-audit-failure"
    result = module.main([
        "--material-porosity-initial-audit", "--config", str(config_path),
        "--output-dir", str(output),
    ])
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "source_manifest.json").read_text(encoding="utf-8"))
    assert result == 1
    assert len(solver_calls) == len(audit_calls) == 1
    assert summary["status"] == "execution_error"
    assert summary["failure_message"] == "RuntimeError: fake initial-state evaluator failed"
    assert "fake initial-state evaluator failed" in summary["failure_traceback"]
    assert summary["progress_events"] == [{
        "event": "model_build_started", "variant": "native", "factory_attempt": 1,
    }]
    assert summary["actual_counters"]["wetted_factory_calls_started"] == 1
    assert summary["actual_counters"]["total_dfn_factory_calls"] == 2
    assert manifest["progress_events"] == summary["progress_events"]
    assert not (output / "initial_state_audit.json").exists()


def test_material_porosity_tail_requires_closed_initial_audit_budget():
    _, candidate, authority, closed_tail = material_porosity_tail_authority(approved=True)
    candidate['initial_state_audit']['execution_approved'] = True
    with pytest.raises(ValueError, match='39887.*closed'):
        module._validate_material_porosity_rpt_tail_authority(candidate, authority, closed_tail)


def test_material_porosity_tail_controller_uses_amended_node_only(monkeypatch):
    authority = {'resource_scope': {'node': 'c9'}}
    for key, value in {'SLURM_JOB_ID': '39945', 'SLURM_JOB_PARTITION': 'CPUcompute',
                       'SLURM_CPUS_PER_TASK': '4', 'SLURMD_NODENAME': 'c9'}.items():
        monkeypatch.setenv(key, value)
    module._require_material_porosity_tail_job(authority)
    monkeypatch.setenv('SLURMD_NODENAME', 'c10')
    with pytest.raises(ValueError, match='registered.*c9'):
        module._require_material_porosity_tail_job(authority)


def test_material_m101_budget_is_closed_and_rpt200_source_is_bound_to_40090():
    contract, candidate, m101 = material_porosity_continuation_contract("m101")
    assert candidate["candidate_default_enabled"] is False
    assert m101["method_approved"] is True
    assert m101["method_authorization"]["source"].startswith(
        "Explicit user approval call_1e8e4f0adad0465c9b3d92daa83c8491")
    assert m101["execution_approved"] is False
    assert m101["authorization"]["source"].startswith("Explicit user approval call_d7b292")
    assert m101["budget_consumed"]["slurm_job_id"] == "40090"
    assert m101["budget_consumed"]["state"] == "COMPLETED"
    assert m101["budget_consumed"]["m101_completed_named_steps"] == 6
    assert m101["budget_consumed"]["unused_budget_reusable"] is False
    assert m101["source_job_id"] == "39945"
    assert m101["source_run"].endswith("positive_current_tail/39945")
    assert m101["material_volume_porosity_candidate"] is True
    assert m101["maximum_m_cycle_attempts"] == 1
    assert m101["maximum_m101_named_steps"] == 6
    assert m101["source_tail_contract_sha256"] == module._canonical_json_sha256(
        candidate["rpt_tail"])

    _, candidate, to_rpt200 = material_porosity_continuation_contract("to_rpt200")
    assert to_rpt200["method_approved"] is True
    assert to_rpt200["execution_approved"] is False
    assert to_rpt200["authorization"]["source"].startswith(
        "Explicit user approval call_ee21206f9a1440ca8514bd09aee40f4d")
    completed_budget = to_rpt200["budget_consumed"]
    assert completed_budget["slurm_job_id"] == "40113"
    assert completed_budget["state"] == "COMPLETED"
    assert completed_budget["M_attempts"] == completed_budget["M_accepted"] == 99
    assert completed_budget["M_named_events"] == 594
    assert completed_budget["RPT_batch_attempts"] == 38
    assert completed_budget["RPT_completed_named_steps"] == 144
    assert completed_budget["budget_closed"] is True
    assert completed_budget["unused_budget_reusable"] is False
    assert to_rpt200["source_binding_status"] == "verified_material_m101_source"
    assert to_rpt200["source_job_id"] == "40090"
    assert to_rpt200["source_run"].endswith("positive_current_tail/40090")
    assert len(to_rpt200["source_summary_sha256"]) == 64
    assert len(to_rpt200["source_state_sha256"]) == 64
    assert to_rpt200["material_volume_porosity_candidate"] is True
    assert to_rpt200["first_m_cycle"] == 102
    assert to_rpt200["last_m_cycle"] == 200
    assert to_rpt200["maximum_m_cycle_attempts"] == 99
    assert to_rpt200["maximum_rpt_batch_attempts"] == 38
    assert to_rpt200["maximum_rpt_step_attempts"] == 144
    assert contract["positive_current_candidate"]["m101_continuation"][
        "budget_consumed"]["slurm_job_id"] == "39681"


def test_material_option_requires_an_m101_or_to_rpt200_mode(tmp_path):
    with pytest.raises(SystemExit) as error:
        module.main([
            "--material-porosity", "--output-dir", str(tmp_path / "not-created"),
        ])
    assert error.value.code == 2
    assert not (tmp_path / "not-created").exists()


@pytest.mark.parametrize("mode", ["m101", "to_rpt200"])
def test_material_continuation_default_gate_stops_before_source_or_model(
    mode, tmp_path, monkeypatch,
):
    output = tmp_path / f"{mode}-not-created"
    for name in (
        "load_completed_rpt_checkpoint", "load_accepted_m101_checkpoint",
        "_load_material_porosity_m101_source_metadata",
        "_load_material_porosity_to_rpt200_source_metadata", "_candidate",
        "_tail_runtime_versions", "run_cell_1_to_rpt200",
    ):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, lambda *a, _name=name, **k: pytest.fail(
                f"{_name} accessed before the material continuation execution gate"))
    flag = "--post-rpt-m101" if mode == "m101" else "--to-rpt200"
    with pytest.raises(ValueError, match="execution_approved"):
        module.main([
            flag, "--material-porosity", "--config",
            str(module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT),
            "--output-dir", str(output),
        ])
    assert not output.exists()


def test_material_rpt200_source_binding_uses_only_closed40090_not_legacy():
    _, candidate, authority = material_porosity_continuation_contract("to_rpt200")
    assert authority["source_binding_status"] == "verified_material_m101_source"
    assert authority["source_job_id"] == "40090"
    assert authority["source_run"].endswith("/40090")
    assert authority["source_m101_contract_sha256"] == "ffd28be4e4f413084267b7163c39c400b856fec132dbc3530f861b9e05689b44"
    assert authority["source_closed_m101_contract_sha256"] == module._canonical_json_sha256(candidate["m101_continuation"])
    assert authority["source_m101_contract_sha256"] != authority["source_closed_m101_contract_sha256"]
    assert authority["source_execution_config_sha256"] == "e85ccaa946ecc9651d38cf3f3100281bc72267b82b4ec69ce8740d00e0122f00"
    assert authority["source_tail_contract_sha256"] == candidate["m101_continuation"]["source_tail_contract_sha256"]
    assert all("39681" not in str(authority.get(key)) for key in (
        "source_job_id", "source_run", "source_m101_contract_sha256",
        "source_execution_config_sha256", "source_tail_contract_sha256",
        "source_summary", "source_manifest", "source_run_audit",
        "source_terminal_audit", "source_state",
    ))
    assert not authority["execution_approved"]


def test_to_rpt500_cli_mode_is_mutually_exclusive(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        module.main([
            "--to-rpt500", "--to-rpt200", "--material-porosity",
            "--config", str(module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT),
            "--output-dir", str(tmp_path / "not-created"),
        ])
    assert error.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err
    assert not (tmp_path / "not-created").exists()


def test_material_to_rpt500_has_a_separate_slurm_mode():
    script = (module.PROJECT_ROOT / "slurm/joule_mj1_7d_rpt_pilot.sbatch").read_text()
    assert "material_to_rpt500" in script
    assert "--to-rpt500 --material-porosity" in script
    assert "--nodelist=c9" in script
    assert "#SBATCH --partition=CPUcompute" in script
    assert "#SBATCH --cpus-per-task=4" in script
    assert "#SBATCH --time=24:00:00" in script
    assert "#SBATCH --no-requeue" in script


def test_material_to_rpt500_default_gate_stops_before_source_or_model(
    tmp_path, monkeypatch,
):
    output = tmp_path / "to-rpt500-not-created"
    for name in (
        "_require_material_porosity_rpt500_job", "_load_post_rpt_m101_inputs",
        "_load_material_porosity_to_rpt500_source_metadata",
        "load_completed_rpt200_checkpoint", "_candidate",
        "run_cell_1_nominal_trajectory", "_run_material_porosity_to_rpt500",
    ):
        monkeypatch.setattr(module, name, lambda *a, _name=name, **k: pytest.fail(
            f"{_name} accessed before the to-RPT500 execution gate"))
    with pytest.raises(ValueError, match="execution_approved"):
        module.main([
            "--to-rpt500", "--material-porosity", "--config",
            str(module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT),
            "--output-dir", str(output),
        ])
    assert not output.exists()


def test_to_rpt500_contract_accepts_only_its_fixed_closed_scope_with_fake_authorization():
    contract, candidate, configured = module._load_material_porosity_to_rpt500_authority(
        module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT)
    authority = deepcopy(configured)
    authority["source_code_sha256"] = {
        path: module._sha256(module.PROJECT_ROOT / path)
        for path in module.TO_RPT500_REQUIRED_SOURCE_CODE
    }
    authority["execution_approved"] = True
    # This copy models a separate fake budget; the real 40165 receipt stays closed.
    authority["budget_consumed"] = False
    authority["authorization"] = {
        "source": "fake validator coverage only",
        "scope": "no input read, model build, state load, or numerical execution",
    }
    module._validate_material_porosity_to_rpt500_authority(
        contract, candidate, authority,
    )


def test_material_to_rpt500_consumed40165_budget_cannot_be_reenabled():
    contract, candidate, configured = module._load_material_porosity_to_rpt500_authority(
        module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT)
    assert configured["execution_approved"] is False
    assert configured["budget_consumed"]["slurm_job_id"] == "40165"
    assert configured["budget_consumed"]["state"] == "COMPLETED"
    assert configured["budget_consumed"]["M_accepted"] == 300
    assert configured["budget_consumed"]["RPT_batches_accepted"] == 114
    assert configured["budget_consumed"]["budget_closed"] is True
    assert configured["budget_consumed"]["unused_budget_reusable"] is False
    authority = deepcopy(configured)
    authority["execution_approved"] = True
    with pytest.raises(ValueError, match="budget is consumed"):
        module._validate_material_porosity_to_rpt500_authority(contract, candidate, authority)


def test_material_to_rpt500_source_gate_validates_complete_json_chain_without_pickle():
    _, _, authority = module._load_material_porosity_to_rpt500_authority(
        module.PROJECT_ROOT / module.POSITIVE_CURRENT_TAIL_CONTRACT)
    assert authority["source_to_rpt200_execution_contract_sha256"] != authority[
        "source_to_rpt200_closed_contract_sha256"]
    reference = module.load_cell_1_rpt_reference_voltages()
    source = module._load_material_porosity_to_rpt500_source_metadata(
        authority, {"domain": {"amount_tolerance_mol": 2e-9}}, reference,
    )
    assert source["source_validation"] == "json_only_complete_material_rpt200_chain_passed"
    assert source["source_validation_record"]["source_metadata"]["source_job_id"] == "40113"
    assert source["source_validation_record"]["source_metadata"]["source_state_path"] == (
        "rpt200_batch_37_state.pkl")


@pytest.mark.parametrize(
    "failed_rpt500, batch_counts, started_steps, completed_steps, expected_status, expected_complete",
    [
        (False, [38, 38, 38], [144, 144, 144], [144, 144, 144],
         "completed_post_rpt200_segment", True),
        (True, [38, 38, 5], [144, 144, 14], [144, 144, 12],
         "stopped_at_rpt_failure", False),
    ],
)
def test_material_to_rpt500_runner_saves_compact_dynamic_rpt_records_and_counts_attempts(
    tmp_path, monkeypatch, failed_rpt500, batch_counts, started_steps,
    completed_steps, expected_status, expected_complete,
):
    from types import SimpleNamespace
    import sys

    diagnostic = __import__("scripts.joule_mj1_7d_rpt_diagnostic", fromlist=["_make_solver"])
    monkeypatch.setitem(sys.modules, "pybamm", SimpleNamespace())
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    source_provenance = {"kind": "IDAKLUSolver", "versions": {"pybamm": "26.4.3"}}
    monkeypatch.setattr(
        diagnostic, "_make_solver", lambda *a, **k: (object(), source_provenance),
    )
    saved = []

    def save_compact(output, kind, record, solved, name):
        assert "continuation_solution" in solved
        forward = solved["step_results"]
        assert forward == [{"voltage_v": [3.8, 3.7]}]
        record["forward"] = {"trajectory_archive": f"{name}_trajectory.npz", "step_results": []}
        saved.append((kind, name))
        return {"kind": kind, "name": name, "record": f"{name}.json",
                "state": f"{name}_state.pkl", "trajectory": f"{name}_trajectory.npz"}

    monkeypatch.setattr(module, "_save_to_rpt200_acceptance", save_compact)
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    output = tmp_path / "run"
    args = SimpleNamespace(config=config, output_dir=output)
    authority = {
        "purpose": "cell_1_rpt200_to_rpt500_bounded_stage",
        "source_run": module.TO_RPT500_SOURCE_RUN,
        "source_job_id": "40113",
        "source_state_sha256": "a" * 64,
        "source_final_batch_artifact": f"{module.TO_RPT500_SOURCE_RUN}/rpt200_batch_37.json",
        "source_final_batch_artifact_sha256": "b" * 64,
        "source_state": f"{module.TO_RPT500_SOURCE_RUN}/rpt200_batch_37_state.pkl",
        "source_to_rpt200_execution_contract_sha256": "c" * 64,
        "source_to_rpt200_closed_contract_sha256": "d" * 64,
        "source_state_position": "completed_dfn_cycle_before_accepted_boundary_remap",
        "source_validation": "json_only_complete_material_rpt200_chain_passed",
        "source_summary": f"{module.TO_RPT500_SOURCE_RUN}/summary.json",
        "source_manifest": f"{module.TO_RPT500_SOURCE_RUN}/source_manifest.json",
        "source_run_audit": f"{module.TO_RPT500_SOURCE_RUN}/run_audit.json",
        "source_terminal_audit": f"{module.TO_RPT500_SOURCE_RUN}/terminal_audit.json",
        "source_summary_sha256": "e" * 64,
        "source_manifest_sha256": "f" * 64,
        "source_run_audit_sha256": "1" * 64,
        "source_terminal_audit_sha256": "2" * 64,
        "source_to_rpt200_execution_contract_sha256": "c" * 64,
        "source_to_rpt200_closed_contract_sha256": "d" * 64,
        "source_code_sha256": {
            path: module._sha256(module.PROJECT_ROOT / path)
            for path in module.TO_RPT500_REQUIRED_SOURCE_CODE
        },
        "method_authorization": {"source": "fake", "scope": "fake"},
        "authorization": {"source": "fake", "scope": "fake"},
        "first_m_cycle": 201,
        "last_m_cycle": 500,
        "maximum_m_cycle_attempts": 300,
        "maximum_m_step_attempts": 1800,
        "rpt_cycles": [300, 400, 500],
        "maximum_rpt_protocol_attempts": 3,
        "maximum_rpt_batch_attempts": 114,
        "maximum_rpt_step_attempts": 432,
        "negative_jtot_atol_a_m2": 1e-10,
        "base_atol": 1e-12,
    }
    for key, filename in module.TO_RPT500_SOURCE_ARTIFACTS.items():
        authority[key] = f"{module.TO_RPT500_SOURCE_RUN}/{filename}"
    authority.update({f"{key}_sha256": value for key, value in (
        ("source_summary", "e" * 64), ("source_manifest", "f" * 64),
        ("source_run_audit", "1" * 64), ("source_terminal_audit", "2" * 64),
        ("source_final_batch_artifact", "b" * 64),
    )})
    source_metadata = {
        "source_validation": authority["source_validation"],
        "source_validation_record": {"source_metadata": {"source_job_id": "40113"}},
        "solver_provenance": source_provenance,
        "solver_recipe_sha256": "3" * 64,
        "posterior_sha256": "4" * 64,
        "observation_sha256": "5" * 64,
    }
    loaded = {
        "base": {"seven_d_log10": [-18, -4.2, -7, -10, -17.5, -8.5, -24.2]},
        "domain": {"amount_tolerance_mol": 2e-9, "volume_tolerance_m3": 1e-11,
                   "ec_partial_molar_volume_m3_mol": 1e-6},
        "method": {},
        "derivative_context": {},
    }
    candidate = SimpleNamespace(parameter_values={"candidate": "fixed"})
    template = SimpleNamespace(max_step_duration="48 hours", var_pts={"x_n": 5})
    bundle = {"posterior_sha256": "4" * 64, "observation_sha256": "5" * 64}
    reference = {"reference_id": "cell_1_fresh_first_logged_voltage"}
    checkpoint = object()

    def accepted_record(kind, cycle, index=None):
        record = {
            "accepted_for_continuation": True,
            "boundary_update": {"accepted": True},
            "forward": {"status": "completed", "step_results": [
                {"voltage_v": [3.8, 3.7]},
            ]},
        }
        if kind == "m_cycle":
            record["cycle_number"] = cycle
            event = {"kind": kind, "cycle": cycle, "record": record}
        else:
            record.update(rpt_cycle=cycle, batch={"batch_index": index})
            event = {"kind": kind, "cycle": cycle, "record": record}
        return event

    def fake_trajectory(**kwargs):
        assert kwargs["completed_rpt200_checkpoint"] is checkpoint
        assert kwargs["end_cycle"] == 500
        assert kwargs["positive_current_candidate"] is True
        assert kwargs["material_volume_porosity_candidate"] is True
        assert kwargs["negative_jtot_atol_a_m2"] == 1e-10
        kwargs["solver_factory"]()
        kwargs["on_accepted_step"](accepted_record("m_cycle", 201), object())
        steps = [{"kind": "m_cycle", "cycle_number": 201,
                  "record": accepted_record("m_cycle", 201)["record"]}]
        for i, cycle in enumerate((300, 400, 500)):
            kwargs["publish_progress"]({"event": "rpt_started", "rpt_cycle": cycle})
            batches = [{} for _ in range(batch_counts[i])]
            for step_index in range(started_steps[i]):
                progress_event = {"event": "rpt_progress", "rpt_cycle": cycle,
                    "payload": {"batches": batches, "completed_step_count": completed_steps[i],
                                "solver_progress": {
                                    "event": "solver_step_started",
                                    "batch_index": step_index % 38,
                                    "phase": f"phase_{step_index}",
                                }}}
                kwargs["publish_progress"](progress_event)
                if failed_rpt500 and cycle == 500:
                    # Native failure publication can repeat the last start event.
                    kwargs["publish_progress"](progress_event)
            kwargs["publish_progress"]({"event": "rpt_progress", "rpt_cycle": cycle,
                "payload": {"batches": batches, "completed_step_count": completed_steps[i],
                            "solver_progress": {"event": "solver_step_ended"}}})
            accepted = not (failed_rpt500 and cycle == 500)
            if accepted:
                kwargs["on_accepted_step"](accepted_record("rpt_batch", cycle, 0), object())
            batch_record = {"batch": {"batch_index": 0},
                            "forward": {"status": "completed", "step_results": [{
                                "voltage_v": [3.8, 3.7]}]}}
            steps.append({"kind": "rpt", "rpt_cycle": cycle,
                          "accepted_for_continuation": accepted,
                          "record": {"batches": [batch_record]}})
        return {
            "status": "stopped_at_rpt_failure" if failed_rpt500 else "completed",
            "completed_through_cycle": 400 if failed_rpt500 else 500,
            "attempted_m_cycle_count": 200 if failed_rpt500 else 300,
            "accepted_m_cycle_count": 200 if failed_rpt500 else 300,
            "attempted_rpt_cycle_count": 3,
            "steps": steps,
        }

    monkeypatch.setattr(module, "run_cell_1_nominal_trajectory", fake_trajectory)
    result = module._run_material_porosity_to_rpt500(
        args, authority, loaded, source_metadata, checkpoint,
        candidate, template, bundle, reference, {}, {"pybamm": "26.4.3"},
    )
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert result == (1 if failed_rpt500 else 0)
    assert summary["status"] == expected_status
    assert summary["rpt_batch_attempts"] == sum(batch_counts)
    assert summary["rpt_step_attempts"] == sum(started_steps)
    assert summary["completed_rpt_step_count"] == sum(completed_steps)
    assert summary["post_rpt200_segment_complete"] is expected_complete
    assert summary["m501_attempts"] == 0
    assert summary["full_cell_1_trajectory_complete"] is False
    assert any(name == "rpt300_batch_00" for _, name in saved)
    assert any(kind == "accepted_rpt300_batch" for kind, _ in saved)
    compacted = summary["trajectory_result"]["steps"]
    assert compacted[0]["record"]["forward"]["trajectory_archive"] == (
        "m_cycle_201_trajectory.npz")
    assert compacted[1]["record"]["batches"][0]["forward"]["trajectory_archive"] == (
        "rpt300_batch_00_trajectory.npz")


def test_material_m101_source_metadata_binds_39945_json_and_state_hash_without_pickle_read(
    monkeypatch,
):
    _, candidate, authority = material_porosity_continuation_contract("m101")
    material_m101_source_hashes(authority)
    state_path = authority["source_state"]
    original_sha = module._sha256
    seen = []

    def json_only_sha(path):
        assert Path(path).name != "rpt100_batch_19_state.pkl"
        seen.append(Path(path).name)
        return original_sha(path)

    monkeypatch.setattr(module, "_sha256", json_only_sha)
    derivative = json.loads((module.PROJECT_ROOT
        / "configs/joule_mj1_7d_rpt_derivative_context.json").read_text(
            encoding="utf-8"))
    evidence = module._load_material_porosity_m101_source_metadata(
        authority, candidate["rpt_tail"],
        {"domain": {"amount_tolerance_mol": 2e-9},
         "derivative_context": derivative},
    )
    assert evidence["source_job_id"] == "39945"
    assert evidence["material_volume_porosity_candidate"] is True
    assert evidence["source_run_audit"]["checkpoint_audit"]["per_batch"][-1][
        "state_sha256_actual"] == authority["source_state_sha256"]
    assert evidence["source_run_audit"]["checkpoint_audit"]["all_20_accepted"] is True
    assert evidence["source_run_audit"]["component_atol_audit"]["record_count"] == 74
    assert all(evidence["source_run_audit"]["component_atol_audit"][
        "invariants"].values())
    assert set(seen) == {
        "summary.json", "source_manifest.json", "run_audit.json", "terminal_audit.json",
        "joule_mj1_7d_rpt_derivative_context.json",
    }
    assert state_path.endswith("rpt100_batch_19_state.pkl")

@pytest.mark.parametrize('mode', ['m101', 'to_rpt200'])
def test_material_continuation_checks_registered_node_before_inputs(tmp_path, monkeypatch, mode):
    contract, candidate, authority = material_porosity_continuation_contract(mode)
    authority['resource_scope'] = {'node': 'c9'}
    monkeypatch.setattr(module, '_load_material_porosity_continuation_authority',
                        lambda *a, **k: (contract, candidate, authority))
    name = ('_validate_material_porosity_m101_authority' if mode == 'm101'
            else '_validate_material_porosity_to_rpt200_authority')
    monkeypatch.setattr(module, name, lambda *a: None)
    monkeypatch.setattr(module, '_load_post_rpt_m101_inputs',
                        lambda *a: pytest.fail('source inputs read before registered node gate'))
    for key, value in {'SLURM_JOB_ID': '1234', 'SLURM_JOB_PARTITION': 'CPUcompute',
                       'SLURM_CPUS_PER_TASK': '4', 'SLURMD_NODENAME': 'c10'}.items():
        monkeypatch.setenv(key, value)
    flag = '--post-rpt-m101' if mode == 'm101' else '--to-rpt200'
    with pytest.raises(ValueError, match='registered node c9'):
        module.main([flag, '--material-porosity', '--output-dir', str(tmp_path/'unused')])
    assert not (tmp_path/'unused').exists()
