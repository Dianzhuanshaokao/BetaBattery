"""One-batch diagnostic execution gates, with no DFN calls."""

import json
from pathlib import Path

import pytest

from scripts import joule_mj1_7d_rpt_diagnostic as module


def contract():
    c = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_rpt_diagnostic.json").read_text())
    c.update(execution_approved=True, budget_consumed=False)
    return c


def test_unapproved_diagnostic_refuses_before_checkpoint_backend_or_output(tmp_path, monkeypatch):
    c = contract()
    c["execution_approved"] = False
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(c))
    monkeypatch.setattr(module, "load_coupled_checkpoint", lambda **kwargs: pytest.fail("unpickled before approval"))
    monkeypatch.setattr(module, "_candidate", lambda *a, **k: pytest.fail("built before approval"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="execution_approved"):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


@pytest.mark.parametrize("key,value", [
    ("budget_consumed", {}), ("source_batch_index", 1),
    ("diagnostic_batch_index", 2), ("maximum_rpt_batch_attempts", 2),
    ("maximum_rpt_step_attempts", 5), ("maximum_m_cycle_attempts", 1),
    ("maximum_rpt_protocol_attempts", 1), ("solver_max_step_decrease_count", 10),
    ("retry_failed_batches", True), ("time_vector_repair_authorized", True),
    ("posterior_training_authorized", True),
])
def test_diagnostic_scope_cannot_expand(key, value):
    c = contract()
    c[key] = value
    with pytest.raises(ValueError):
        module._validate_contract(c)


def test_diagnostic_approved_scope_is_fixed():
    module._validate_contract(contract())


def context_contract():
    c = contract()
    c.update(
        purpose="cell_1_nominal_rpt_batch_failure_context",
        capture_failure_call_context=True,
        diagnostic_instrumentation="observe_original_time_error_and_registered_call_context_only",
        previous_diagnostic_summary="results/degradation_priors/cell_1_wetted_domain/nominal_rpt_diagnostic/summary.json",
        previous_diagnostic_time_failure="results/degradation_priors/cell_1_wetted_domain/nominal_rpt_diagnostic/time_ordering_failure.json",
    )
    return c


def test_separate_failure_context_contract_keeps_the_same_numerical_scope():
    module._validate_contract(context_contract())


@pytest.mark.parametrize("key,value", [
    ("capture_failure_call_context", False),
    ("capture_failure_call_context", 1),
    ("previous_diagnostic_summary", "different/summary.json"),
    ("diagnostic_instrumentation", "repair_duplicate_times"),
])
def test_failure_context_contract_cannot_drop_observation_or_change_history(key, value):
    c = context_contract()
    c[key] = value
    with pytest.raises(ValueError):
        module._validate_contract(c)


@pytest.mark.parametrize("changed_evidence,terminal_status", [
    (None, "stopped_at_rpt_batch_failure"),
    ("previous_diagnostic_time_failure", "stopped_at_rpt_batch_failure"),
    (None, "rpt_batch_running"),
])
def test_failure_context_loads_hash_bound_terminal_evidence(
    tmp_path, monkeypatch, changed_evidence, terminal_status,
):
    import hashlib
    c = context_contract()
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(module, "load_nominal_rpt_method_contract", lambda path: {})
    for key, relative in {**module.INPUTS, **module.CONTEXT_INPUTS}.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        value = {}
        if key == "source_summary":
            value = {"status": "stopped_at_rpt_failure"}
        elif key == "previous_diagnostic_summary":
            value = {"status": terminal_status}
        path.write_text(json.dumps(value))
        c[f"{key}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if changed_evidence:
        (tmp_path / module.CONTEXT_INPUTS[changed_evidence]).write_text("{}\n")
        with pytest.raises(ValueError, match="input SHA differs"):
            module._load_inputs(c)
    elif terminal_status != "stopped_at_rpt_batch_failure":
        with pytest.raises(ValueError, match="terminal diagnostic"):
            module._load_inputs(c)
    else:
        assert module._load_inputs(c) == ({}, {})


@pytest.mark.parametrize("accepted,time_error,execution_error", [(True, False, False),
    (False, True, False), (False, False, False), (False, False, True)])
def test_exactly_one_batch_no_m_and_no_repair_or_replay(
    tmp_path, monkeypatch, accepted, time_error, execution_error,
):
    from contextlib import contextmanager
    from types import SimpleNamespace
    import numpy as np
    c = contract()
    config_path = tmp_path / "contract.json"
    config_path.write_text(json.dumps(c))
    for key, value in {"SLURM_JOB_ID": "123", "SLURM_JOB_PARTITION": "CPUcompute",
                       "SLURM_CPUS_PER_TASK": "4"}.items():
        monkeypatch.setenv(key, value)
    base = {"seven_d_log10": [0] * 7, "solver": {"rtol": .001, "atol": .001}}
    domain = {"amount_tolerance_mol": 2e-9, "volume_tolerance_m3": 1e-11,
              "ec_partial_molar_volume_m3_mol": 6.667e-5}
    monkeypatch.setattr(module, "_load_inputs", lambda config: (base, domain))
    checkpoint = SimpleNamespace(native_state=object(), provenance={"batch_index": 0},
        handoff=object(), boundary=object(), mechanical_lam_increment_mol=0,
        source_metadata={"source_batch_index": 0})
    loads = []
    def load(**kwargs):
        loads.append(kwargs)
        return checkpoint
    monkeypatch.setattr(module, "load_coupled_checkpoint", load)
    monkeypatch.setattr(module, "_candidate", lambda *a, **k: (
        SimpleNamespace(parameter_values={}), SimpleNamespace(max_step_duration="48 hours", var_pts={}), {}))
    monkeypatch.setattr(module, "load_cell_1_rpt_reference_voltages", lambda **k: {})
    batch = {"rpt_cycle": 100, "batch_index": 1, "kind": "pulse_point", "mode_c_rate": .5,
             "steps": [{"phase": f"step_{i}"} for i in range(4)]}
    monkeypatch.setattr(module, "nominal_rpt_batch_plan", lambda *a, **k: {"batches": [{}, batch]})
    def manifest(output, *args):
        (output / "source_manifest.json").write_text(json.dumps({"runtime_sources_sha256": {}}))
    monkeypatch.setattr(module, "_write_runtime_manifest", manifest)
    observer = []
    @contextmanager
    def capture(callback):
        observer.append(callback)
        yield
    monkeypatch.setattr(module, "capture_solution_time_failure", capture)
    calls, saves = [], []
    class Runner:
        def __init__(self, **kwargs):
            self.callback = kwargs["progress_callback"]
        def run_coupled_rpt_batch(self, **kwargs):
            calls.append(kwargs)
            self.callback({"event": "solver_step_started", "phase": "step_2",
                "forward_cycle_number": 100, "experiment_cycle_number": [1, 1]})
            if execution_error:
                raise OSError("synthetic execution failure")
            if time_error:
                observer[0]({"event": "pybamm_solution_time_validation_failure",
                    "first_violation": {"kind": "cross_segment_equal"}})
            return {"cycle_number": 100, "batch": batch, "accepted_for_continuation": accepted,
                "status": "completed" if accepted else "cycle_solver_failed",
                "forward": {"status": "completed" if accepted else "failed"}}
    monkeypatch.setattr(module, "JouleMj1WettedDomainForward", Runner)
    monkeypatch.setattr(module, "_record", lambda solved, *args: solved)
    monkeypatch.setattr(module, "_save_accepted_response_state", lambda *args: saves.append(args[-1]))
    before = np.random.get_state()
    output = tmp_path / "output"
    code = module.main(["--config", str(config_path), "--output-dir", str(output)])
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    summary = json.loads((output / "summary.json").read_text())
    assert len(calls) == summary["rpt_batch_attempts"] == 1
    assert calls[0]["starting_solution"] is checkpoint.native_state
    assert calls[0]["batch"] == batch
    assert loads[0]["completed_cycle"] == 100 and loads[0]["batch_index"] == 0
    assert summary["m_cycle_attempts"] == summary["rpt_protocol_attempts"] == 0
    assert summary["full_rpt_protocol_complete"] is False
    assert summary["solver_progress"]["phase"] == "step_2"
    assert (output / "time_ordering_failure.json").exists() is time_error
    assert saves == (["rpt100_batch_1"] if accepted else [])
    assert code == (0 if accepted else 1)
    with pytest.raises(FileExistsError):
        module.main(["--config", str(config_path), "--output-dir", str(output)])
