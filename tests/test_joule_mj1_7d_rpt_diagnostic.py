"""One-batch diagnostic execution gates, with no DFN calls."""

import json
from pathlib import Path

import pytest

from scripts import joule_mj1_7d_rpt_diagnostic as module


def contract():
    c = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_rpt_diagnostic.json").read_text())
    c.update(execution_approved=True, budget_consumed=False)
    return c


def idaklu_contract():
    c = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_rpt_solver_comparison.json").read_text())
    c.update(execution_approved=False, execution_authorization=None, budget_consumed=False)
    return c


def idaklu_context_contract():
    c = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_rpt_idaklu_failure_context.json").read_text())
    c.update(execution_approved=False, execution_authorization=None, budget_consumed=False)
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


def test_idaklu_comparison_purpose_is_registered():
    c = idaklu_contract()
    module._validate_contract(c)
    assert c["scientific_method_approved"] is True
    assert c["execution_approved"] is False
    assert c["budget_consumed"] is False


def test_idaklu_failure_context_purpose_is_registered_without_execution():
    c = idaklu_context_contract()
    module._validate_contract(c)
    assert c["capture_idaklu_failure_context"] is True
    assert c["execution_approved"] is False
    assert module._load_inputs(c)[0]["solver"]["rtol"] == 1e-7


def test_idaklu_failure_context_cannot_disable_observation():
    c = idaklu_context_contract()
    c["capture_idaklu_failure_context"] = False
    with pytest.raises(ValueError):
        module._validate_contract(c)


@pytest.mark.parametrize("changed_key", ["previous_idaklu_terminal_audit", "previous_idaklu_summary"])
def test_idaklu_failure_context_requires_terminal_predecessor_even_with_matching_hash(
    tmp_path, monkeypatch, changed_key,
):
    import hashlib
    c = idaklu_context_contract()
    for key, relative in module._idaklu_input_paths(c).items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if key == "source_state":
            path.write_bytes(b"synthetic checkpoint, never unpickled")
        else:
            payload = json.loads((module.PROJECT_ROOT / relative).read_text())
            if key == changed_key:
                if key == "previous_idaklu_terminal_audit":
                    payload["budget_closed"] = False
                else:
                    payload["m_cycle_attempts"] = 1
            path.write_text(json.dumps(payload))
        c[key + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    stopped_audit_path = tmp_path / c["terminal_audit"]
    stopped_audit = json.loads(stopped_audit_path.read_text())
    stopped_audit["artifacts"]["runtime_diagnostic.json"]["sha256"] = c["runtime_diagnostic_sha256"]
    stopped_audit_path.write_text(json.dumps(stopped_audit))
    c["terminal_audit_sha256"] = hashlib.sha256(stopped_audit_path.read_bytes()).hexdigest()
    audit_path = tmp_path / c["previous_idaklu_terminal_audit"]
    audit = json.loads(audit_path.read_text())
    audit["artifacts"]["summary.json"]["sha256"] = c["previous_idaklu_summary_sha256"]
    audit_path.write_text(json.dumps(audit))
    c["previous_idaklu_terminal_audit_sha256"] = hashlib.sha256(audit_path.read_bytes()).hexdigest()
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(module, "load_nominal_rpt_method_contract", lambda path: {})
    with pytest.raises(ValueError, match="closed 39149 failure evidence"):
        module._load_inputs(c)


def test_unapproved_idaklu_refuses_before_versions_inputs_backend_or_output(tmp_path, monkeypatch):
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(idaklu_contract()))
    monkeypatch.setattr(module, "_runtime_versions", lambda: pytest.fail("probed runtime before approval"))
    monkeypatch.setattr(module, "_load_inputs", lambda config: pytest.fail("loaded inputs before approval"))
    monkeypatch.setattr(module, "load_coupled_checkpoint", lambda **kwargs: pytest.fail("unpickled before approval"))
    monkeypatch.setattr(module, "_candidate", lambda *a, **k: pytest.fail("built candidate before approval"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="separate human authorization"):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


@pytest.mark.parametrize("key,value", [
    ("scientific_method_approved", 1),
    ("execution_approved", 0),
    ("budget_consumed", {}),
    ("source_batch_index", True),
    ("diagnostic_batch_index", 2),
    ("maximum_rpt_batch_attempts", 2),
    ("maximum_rpt_step_attempts", 5),
    ("maximum_m_cycle_attempts", 1),
    ("reference_casadi_max_step_decrease_count", 6),
    ("maximum_rpt_protocol_retries", 1),
    ("solver_max_step_decrease_count", 5),
    ("time_vector_repair_authorized", True),
    ("posterior_training_authorized", True),
])
def test_idaklu_comparison_scope_and_types_are_frozen(key, value):
    c = idaklu_contract()
    c[key] = value
    with pytest.raises(ValueError):
        module._validate_contract(c)


@pytest.mark.parametrize("path,value", [
    (("effective_solver", "rtol"), 1e-3),
    (("effective_solver", "versions", "pybamm"), "26.6.2"),
    (("method_differences",), []),
])
def test_idaklu_solver_contract_rejects_parameter_or_option_drift(path, value):
    c = idaklu_contract()
    target = c
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        module._validate_contract(c)


@pytest.mark.parametrize("versions", [
    {"pybamm": "26.6.2", "pybammsolvers": "0.6.0"},
    {"pybamm": "26.4.3", "pybammsolvers": "0.5.0"},
    {"pybamm": "26.4.3", "pybammsolvers": "0.6.0", "extra": "drift"},
])
def test_idaklu_runtime_version_drift_is_rejected(versions):
    with pytest.raises(ValueError, match="runtime versions differ"):
        module._validate_runtime_versions(versions)


def test_idaklu_execution_requires_nonempty_human_authorization():
    c = idaklu_contract()
    c.update(execution_approved=True, execution_authorization={})
    with pytest.raises(ValueError, match="separate human execution_authorization"):
        module._validate_contract(c)


def test_legacy_consumed_diagnostic_budget_remains_closed():
    c = contract()
    c["budget_consumed"] = {"rpt_batch_attempts": 1, "reusable": False}
    with pytest.raises(ValueError, match="budget is consumed"):
        module._validate_contract(c)


@pytest.mark.parametrize("config_name,job_id", [
    ("joule_mj1_7d_rpt_solver_comparison.json", "39149"),
    ("joule_mj1_7d_rpt_idaklu_failure_context.json", "39150"),
])
def test_consumed_idaklu_budget_rejects_before_versions_inputs_or_output(
    tmp_path, monkeypatch, config_name, job_id,
):
    c = json.loads((module.PROJECT_ROOT / "configs" / config_name).read_text())
    assert c["budget_consumed"]["slurm_job_id"] == job_id
    c["execution_approved"] = True
    path = tmp_path / "closed_contract.json"
    path.write_text(json.dumps(c))
    monkeypatch.setattr(module, "_runtime_versions", lambda: pytest.fail("probed closed budget"))
    monkeypatch.setattr(module, "_load_inputs", lambda config: pytest.fail("loaded closed budget"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="budget is consumed"):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


def test_idaklu_empty_backend_constructor_uses_registered_defaults_only():
    c = idaklu_contract()
    base, _ = module._load_inputs(c)
    assert base["solver"] == json.loads(
        (module.PROJECT_ROOT / module.INPUTS["base_pilot_config"]).read_text())["solver"]
    calls = []

    class CasadiAlgebraicSolver:
        pass

    class IDAKLUSolver:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.options = c["effective_solver"]["effective_options"].copy()
            self.rtol = kwargs["rtol"]
            self.atol = kwargs["atol"]
            self.root_method = CasadiAlgebraicSolver()
            self.root_tol = 1e-6

    FakePybamm = type("FakePybamm", (), {"IDAKLUSolver": IDAKLUSolver})

    solver, provenance = module._make_solver(
        FakePybamm, c, base, module.IDAKLU_VERSIONS.copy())
    assert type(solver).__name__ == "IDAKLUSolver"
    assert calls == [{"rtol": base["solver"]["rtol"], "atol": base["solver"]["atol"]}]
    assert provenance["casadi_max_step_decrease_count_applied"] is False
    assert provenance["effective_options"] == c["effective_solver"]["effective_options"]
    assert provenance["reference_casadi_solver"]["rtol"] == base["solver"]["rtol"]
    assert provenance["reference_casadi_solver"]["var_pts"] == base["solver"]["var_pts"]
    assert provenance["reference_casadi_solver"]["max_step_decrease_count_reference_only"] == 5
    assert "max_step_decrease_count" not in calls[0]


def test_idaklu_empty_backend_options_drift_is_rejected():
    c = idaklu_contract()

    class CasadiAlgebraicSolver:
        pass

    class IDAKLUSolver:
        def __init__(self, **kwargs):
            self.options = c["effective_solver"]["effective_options"] | {"max_num_steps": 100001}
            self.rtol = kwargs["rtol"]
            self.atol = kwargs["atol"]
            self.root_method = CasadiAlgebraicSolver()
            self.root_tol = 1e-6

    FakePybamm = type("FakePybamm", (), {"IDAKLUSolver": IDAKLUSolver})

    with pytest.raises(ValueError, match="effective options differ"):
        module._make_solver(FakePybamm, c, module._load_inputs(c)[0],
            module.IDAKLU_VERSIONS.copy())


def test_idaklu_load_inputs_uses_terminal_audit_when_raw_summary_is_running(tmp_path, monkeypatch):
    import hashlib

    c = idaklu_contract()
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(module, "load_nominal_rpt_method_contract", lambda path: {})
    payloads = {
        "base_pilot_config": {}, "accessible_domain_contract": {}, "method_contract": {},
        "prior_config": {}, "source_summary": {"status": "stopped_at_rpt_failure"},
        "source_manifest": {},
        "terminal_audit": {
            "termination_kind": "operator_stop", "budget_closed": True,
            "unused_steps_reusable": False,
            "slurm": {"job_id": "39147", "state": "CANCELLED by 1102"},
            "raw_summary_status": "rpt_batch_running", "raw_summary_retained_unmodified": True,
            "counts": {"rpt_batch_attempts": 1, "full_rpt_protocol_attempts": 0,
                "m_cycle_attempts": 0, "accepted_batches": 0, "retry_or_replacement_attempts": 0},
            "artifacts": {"runtime_diagnostic.json": {"sha256": c["runtime_diagnostic_sha256"]}},
        },
        "runtime_diagnostic": {"job_id": "39147", "numeric_attempts_at_observation": {
            "rpt_batches": 1, "full_rpt_protocols": 0, "m_cycles": 0,
            "accepted_batch_or_native_state": False}},
    }
    for key, relative in {**module.INPUTS, **module.IDAKLU_INPUTS}.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if key == "source_state":
            path.write_bytes(b"trusted fixture bytes")
        else:
            path.write_text(json.dumps(payloads[key]), encoding="utf-8")
        c[f"{key}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    terminal_path = tmp_path / module.IDAKLU_INPUTS["terminal_audit"]
    terminal_payload = json.loads(terminal_path.read_text(encoding="utf-8"))
    terminal_payload["artifacts"]["runtime_diagnostic.json"]["sha256"] = c["runtime_diagnostic_sha256"]
    terminal_path.write_text(json.dumps(terminal_payload), encoding="utf-8")
    c["terminal_audit_sha256"] = hashlib.sha256(terminal_path.read_bytes()).hexdigest()
    assert module._load_inputs(c) == ({}, {})
    audit = json.loads((tmp_path / module.IDAKLU_INPUTS["terminal_audit"]).read_text())
    assert audit["raw_summary_status"] == "rpt_batch_running"


def test_idaklu_load_inputs_rejects_unclosed_terminal_evidence(tmp_path, monkeypatch):
    import hashlib

    c = idaklu_contract()
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(module, "load_nominal_rpt_method_contract", lambda path: {})
    for key, relative in {**module.INPUTS, **module.IDAKLU_INPUTS}.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if key == "source_state":
            path.write_bytes(b"state")
        else:
            value = {"status": "stopped_at_rpt_failure"} if key == "source_summary" else {}
            path.write_text(json.dumps(value), encoding="utf-8")
        c[f"{key}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="closed 39147 terminal audit"):
        module._load_inputs(c)


@pytest.mark.parametrize("accepted,execution_error,publication_error", [
    (True, False, False), (False, False, False), (False, True, False), (False, False, True)])
@pytest.mark.parametrize("capture_context", [False, True])
def test_idaklu_main_uses_one_registered_batch_and_keeps_failure_state_unpublished(
    tmp_path, monkeypatch, accepted, execution_error, publication_error, capture_context,
):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import numpy as np
    import sys

    c = (idaklu_context_contract()
        if capture_context else idaklu_contract())
    c.update(execution_approved=True,
        execution_authorization={"source": "test-only human authorization", "scope": "one synthetic call"})
    config_path = tmp_path / "contract.json"
    config_path.write_text(json.dumps(c), encoding="utf-8")
    for key, value in {"SLURM_JOB_ID": "123", "SLURM_JOB_PARTITION": "CPUcompute",
                       "SLURM_CPUS_PER_TASK": "4"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(module, "_runtime_versions", lambda: module.IDAKLU_VERSIONS.copy())
    base = json.loads((module.PROJECT_ROOT / module.INPUTS["base_pilot_config"]).read_text())
    domain = {"amount_tolerance_mol": 2e-9, "volume_tolerance_m3": 1e-11,
              "ec_partial_molar_volume_m3_mol": 6.667e-5}
    monkeypatch.setattr(module, "_load_inputs", lambda config: (base, domain))
    monkeypatch.setattr(module, "_require_compute_job", lambda: None)
    monkeypatch.setattr(module, "corrected_spatial_averages", lambda: nullcontext())
    checkpoint = SimpleNamespace(native_state=object(), provenance={"batch_index": 0},
        handoff=object(), boundary=object(), mechanical_lam_increment_mol=0,
        source_metadata={"source_batch_index": 0})
    loads = []
    def load(**kwargs):
        loads.append(kwargs)
        return checkpoint
    monkeypatch.setattr(module, "load_coupled_checkpoint", load)
    monkeypatch.setattr(module, "_candidate", lambda *a, **k: (
        SimpleNamespace(parameter_values={}), SimpleNamespace(max_step_duration="48 hours", var_pts={}),
        {"posterior_sha256": "p", "observation_sha256": "o"}))
    monkeypatch.setattr(module, "load_cell_1_rpt_reference_voltages", lambda **k: {})
    batch = {"rpt_cycle": 100, "batch_index": 1, "kind": "pulse_point", "mode_c_rate": .5,
             "steps": [{"phase": f"step_{i}"} for i in range(4)]}
    monkeypatch.setattr(module, "nominal_rpt_batch_plan", lambda *a, **k: {"batches": [{}, batch]})
    def manifest(output, *args):
        (output / "source_manifest.json").write_text(json.dumps({"runtime_sources_sha256": {}}))
    monkeypatch.setattr(module, "_write_runtime_manifest", manifest)
    original_publish = module._publish
    def publish(path, payload):
        if publication_error and path.name == "idaklu_failure_context.json":
            raise OSError("synthetic diagnostic disk error")
        original_publish(path, payload)
    monkeypatch.setattr(module, "_publish", publish)

    solver_calls = []
    class CasadiAlgebraicSolver:
        pass
    class IDAKLUSolver:
        def __init__(self, **kwargs):
            solver_calls.append(kwargs)
            self.options = c["effective_solver"]["effective_options"].copy()
            self.rtol = kwargs["rtol"]
            self.atol = kwargs["atol"]
            self.root_method = CasadiAlgebraicSolver()
            self.root_tol = 1e-6
    fake_package = tmp_path / "fake_pybamm"
    (fake_package / "solvers").mkdir(parents=True)
    (fake_package / "solvers" / "solution.py").write_text("# synthetic module\n")
    fake_pybamm = SimpleNamespace(__version__="26.4.3",
        __file__=str(fake_package / "__init__.py"),
        IDAKLUSolver=IDAKLUSolver)
    monkeypatch.setitem(sys.modules, "pybamm", fake_pybamm)

    from contextlib import contextmanager
    time_observer_calls = []
    @contextmanager
    def capture(callback):
        time_observer_calls.append(callback)
        yield
    monkeypatch.setattr(module, "capture_solution_time_failure", capture)
    calls, saves, runner_kwargs = [], [], []
    class Runner:
        def __init__(self, **kwargs):
            runner_kwargs.append(kwargs)
            self.callback = kwargs["progress_callback"]
        def run_coupled_rpt_batch(self, **kwargs):
            calls.append(kwargs)
            self.callback({"event": "solver_step_started", "phase": "step_2",
                "forward_cycle_number": 100, "experiment_cycle_number": [1, 1]})
            if execution_error:
                raise OSError("synthetic IDAKLU execution failure")
            return {"cycle_number": 100, "batch": batch, "accepted_for_continuation": accepted,
                "status": "completed" if accepted else "cycle_solver_failed",
                "forward": {"status": "completed" if accepted else "failed",
                    "solver_error_event": None if accepted else {
                        "idaklu_failure_context": {"status": "synthetic_snapshot", "accepted": False}}}}
    monkeypatch.setattr(module, "JouleMj1WettedDomainForward", Runner)
    monkeypatch.setattr(module, "_record", lambda solved, *args: solved)
    monkeypatch.setattr(module, "_save_accepted_response_state", lambda *args: saves.append(args[-1]))
    before = np.random.get_state()
    output = tmp_path / "output"
    code = module.main(["--config", str(config_path), "--output-dir", str(output)])
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    assert solver_calls == [{"rtol": base["solver"]["rtol"], "atol": base["solver"]["atol"]}]
    assert runner_kwargs[0]["solver"].__class__.__name__ == "IDAKLUSolver"
    assert runner_kwargs[0].get("capture_idaklu_failure_context", False) is capture_context
    assert len(calls) == 1
    assert calls[0]["starting_solution"] is checkpoint.native_state
    assert calls[0]["batch"] == batch
    assert loads[0]["completed_cycle"] == 100 and loads[0]["batch_index"] == 0
    assert len(time_observer_calls) == 1
    assert saves == (["rpt100_batch_1"] if accepted and not execution_error else [])
    assert code == (0 if accepted and not execution_error else 1)
    summary_text = (output / "summary.json").read_text(encoding="utf-8")
    manifest_text = (output / "source_manifest.json").read_text(encoding="utf-8")
    summary = json.loads(summary_text, parse_constant=lambda token: pytest.fail(f"nonstandard JSON token {token}"))
    manifest_data = json.loads(manifest_text, parse_constant=lambda token: pytest.fail(f"nonstandard JSON token {token}"))
    assert summary["rpt_batch_attempts"] == 1
    assert summary["rpt_step_attempts"] == 1
    assert summary["rpt_protocol_attempts"] == summary["m_cycle_attempts"] == 0
    assert summary["full_rpt_protocol_complete"] is False
    assert summary["time_failure_observer"]["status"] == "active_generic_solution_time_guard"
    assert summary["time_failure_observer"]["casadi_safe_frame"] == "not_applicable_for_idaklu"
    assert summary["solver_progress"]["phase"] == "step_2"
    assert manifest_data["effective_solver"]["kind"] == "IDAKLUSolver"
    assert manifest_data["effective_solver"]["casadi_max_step_decrease_count_applied"] is False
    assert manifest_data["reference_casadi_solver"]["rtol"] == base["solver"]["rtol"]
    assert manifest_data["actual_budget_counters"] == {
        "rpt_batch_attempts": 1, "rpt_step_attempts": 1,
        "rpt_protocol_attempts": 0, "m_cycle_attempts": 0}
    assert manifest_data["final_scientific_status"] == summary["status"]
    assert not (output / "time_ordering_failure.json").exists()
    assert (output / "idaklu_failure_context.json").exists() is (
        capture_context and not accepted and not execution_error and not publication_error)
    if capture_context and publication_error:
        assert summary["status"] == "stopped_at_rpt_batch_failure"
        assert summary["attempts"][0]["cycles"][0]["forward"]["status"] == "failed"
        assert summary["failure_context_publication_error"]["exception_type"] == "OSError"
    with pytest.raises(FileExistsError):
        module.main(["--config", str(config_path), "--output-dir", str(output)])


def test_idaklu_version_drift_refuses_before_loading_input_or_creating_output(tmp_path, monkeypatch):
    c = idaklu_contract()
    c.update(execution_approved=True,
        execution_authorization={"source": "test-only human authorization", "scope": "preflight"})
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    monkeypatch.setattr(module, "_runtime_versions",
        lambda: {"pybamm": "26.6.2", "pybammsolvers": "0.6.0"})
    monkeypatch.setattr(module, "_load_inputs", lambda config: pytest.fail("loaded inputs after version drift"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="runtime versions differ"):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


def test_idaklu_options_drift_refuses_before_checkpoint_candidate_or_output(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    c = idaklu_contract()
    c.update(execution_approved=True,
        execution_authorization={"source": "test-only human authorization", "scope": "preflight"})
    c["effective_solver"]["effective_options"]["max_num_steps"] = 100001
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    base = json.loads((module.PROJECT_ROOT / module.INPUTS["base_pilot_config"]).read_text())
    monkeypatch.setattr(module, "_runtime_versions", lambda: module.IDAKLU_VERSIONS.copy())
    monkeypatch.setattr(module, "_load_inputs", lambda config: (base, {}))

    class CasadiAlgebraicSolver:
        pass
    class IDAKLUSolver:
        def __init__(self, **kwargs):
            self.options = idaklu_contract()["effective_solver"]["effective_options"]
            self.rtol = kwargs["rtol"]
            self.atol = kwargs["atol"]
            self.root_method = CasadiAlgebraicSolver()
            self.root_tol = 1e-6
    monkeypatch.setitem(sys.modules, "pybamm", SimpleNamespace(__version__="26.4.3", IDAKLUSolver=IDAKLUSolver))
    monkeypatch.setattr(module, "load_coupled_checkpoint", lambda **kwargs: pytest.fail("unpickled before options check"))
    monkeypatch.setattr(module, "_candidate", lambda *a, **k: pytest.fail("built before options check"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="effective options differ"):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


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
    calls, saves, runner_kwargs = [], [], []
    class Runner:
        def __init__(self, **kwargs):
            runner_kwargs.append(kwargs)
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
    assert type(runner_kwargs[0]["solver"]).__name__ == "CasadiSolver"
    assert runner_kwargs[0]["solver"].rtol == base["solver"]["rtol"]
    assert runner_kwargs[0]["solver"].atol == base["solver"]["atol"]
    assert loads[0]["completed_cycle"] == 100 and loads[0]["batch_index"] == 0
    assert summary["m_cycle_attempts"] == summary["rpt_protocol_attempts"] == 0
    assert summary["full_rpt_protocol_complete"] is False
    assert summary["solver_progress"]["phase"] == "step_2"
    assert (output / "time_ordering_failure.json").exists() is time_error
    assert saves == (["rpt100_batch_1"] if accepted else [])
    assert code == (0 if accepted else 1)
    with pytest.raises(FileExistsError):
        module.main(["--config", str(config_path), "--output-dir", str(output)])
