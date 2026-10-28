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
