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
    def rpt(**kwargs):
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
