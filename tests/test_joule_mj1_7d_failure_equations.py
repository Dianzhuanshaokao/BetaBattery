"""Execution gates for the saved-state equation audit; no model solves."""

import json
from pathlib import Path

import pytest

from scripts import joule_mj1_7d_failure_equations as module


def contract():
    c = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_failure_equations.json").read_text())
    c.update(execution_approved=False, execution_authorization=None, budget_consumed=False)
    return c


def test_registered_scope_is_static_only():
    module._validate_contract(contract())


def test_unapproved_main_rejects_before_inputs_model_or_output(tmp_path, monkeypatch):
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(contract()))
    monkeypatch.setattr(module, "_load_inputs", lambda c: pytest.fail("read before authorization"))
    monkeypatch.setattr(module, "_reconstruct", lambda *a, **k: pytest.fail("built before authorization"))
    output = tmp_path / "no_output"
    with pytest.raises(ValueError, match="execution_approved"):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


@pytest.mark.parametrize("field,value", [
    ("ode_solves", 1), ("algebraic_solves", 1), ("consistent_initialisation_solves", 1),
    ("state_repair_authorized", True), ("rpt_batch_attempts", 1),
    ("m_cycle_attempts", 1), ("reconstruction_attempts", 2),
    ("state_audit_attempts", True), ("retry_allowed", True),
    ("posterior_training_authorized", True),
])
def test_static_budget_cannot_expand(field, value):
    c = contract()
    c[field] = value
    with pytest.raises(ValueError):
        module._validate_contract(c)


def test_closed_budget_cannot_reopen():
    c = contract()
    c["budget_consumed"] = {"job_id": "closed"}
    with pytest.raises(ValueError, match="consumed"):
        module._validate_contract(c)


def test_actual_completed_budget_refuses_before_inputs_or_reconstruction(tmp_path, monkeypatch):
    c = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_failure_equations.json").read_text())
    assert c["budget_consumed"]["slurm_job_id"] == "39153"
    c["execution_approved"] = True
    path = tmp_path / "closed.json"
    path.write_text(json.dumps(c))
    monkeypatch.setattr(module, "_load_inputs", lambda c: pytest.fail("read consumed budget"))
    monkeypatch.setattr(module, "_reconstruct", lambda *a: pytest.fail("built consumed budget"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="consumed"):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


@pytest.mark.parametrize("drift", [None, "package", "installed", "binary", "physical_input"])
def test_saved_source_and_backend_provenance_are_checked_before_build(tmp_path, monkeypatch, drift):
    import hashlib
    from types import SimpleNamespace
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    c = contract()
    native_root = tmp_path / "installed"
    files = {"code": tmp_path / "src/physical.py", "physical_input": tmp_path / "data/source.json",
             "installed": native_root / "pybamm/solvers/fake.py",
             "binary": native_root / "pybammsolvers/fake.so"}
    for p in files.values():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"synthetic evidence;never loaded")
    context = {"synthetic": True}
    payloads = {"base_pilot_config": {}, "accessible_domain_contract": {},
        "failure_context": context,
        "source_summary": {"status": "stopped_at_rpt_batch_failure", "attempts": [{"cycles": [{
            "accepted_for_continuation": False, "batch": {"batch_index": 1, "steps": [0]*4},
            "forward": {"failure_step_diagnostic": {"failed_step_index": 1},
                        "solver_error_event": {"idaklu_failure_context": context}}}]}]},
        "source_manifest": {"slurm_job_id": "39150", "runtime_sources_sha256": {
            "src/physical.py": digest(files["code"])}},
        "terminal_audit": {"budget_closed": True, "slurm": {"job_id": "39150", "state": "FAILED"}},
        "run_submission": {"input_artifact_sha256": {"data/source.json": digest(files["physical_input"])},
            "package_versions": {"pybamm": "26.4.3"},
            "installed_pybamm_file_sha256": {"solvers/fake.py": digest(files["installed"])},
            "installed_pybammsolvers_binary": {"filename": "fake.so", "sha256": digest(files["binary"])}}}
    for key, relative in module.INPUTS.items():
        p = tmp_path / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payloads[key]))
        c[key + "_sha256"] = digest(p)
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(module.metadata, "distribution", lambda name: SimpleNamespace(
        locate_file=lambda relative: native_root / relative))
    monkeypatch.setattr(module.metadata, "version", lambda name: "drift" if drift == "package" else "26.4.3")
    if drift in files:
        files[drift].write_bytes(b"changed evidence")
    if drift:
        with pytest.raises(ValueError, match="drift"):
            module._load_inputs(c)
    else:
        assert module._load_inputs(c)["failure_context"] == context


@pytest.mark.parametrize("unified", [False, True])
def test_reconstruction_builds_original_four_steps_without_solver_calls(monkeypatch, unified):
    import sys
    from types import SimpleNamespace
    import degradation.joule_mj1_wetted_domain_forward as forward
    from degradation.joule_mj1_wetted_domain import ACCESSIBLE_DOMAIN_INPUT
    calls = []
    model = object()
    steps = [object() for _ in range(4)]
    class Simulation:
        _experiment_uses_unified_model = unified
        _experiment_step_indices = [1, 2, 3, 4]
        experiment = SimpleNamespace(steps=steps)
        def build_for_experiment(self, **kwargs):
            calls.append(("build", kwargs))
        def _get_built_experiment_model(self, step):
            assert step is steps[1]
            return model
        def _build_experiment_step_inputs(self, user_inputs, step, start, index, **kwargs):
            assert step is steps[1] and start == 17.0
            assert index == (2 if unified else None)
            assert kwargs["include_temperature"] is unified
            return {**user_inputs, "start time": start}
        def solve(self, **kwargs):
            pytest.fail("solve invoked")
    class Solver:
        options = {"same": True}
        def __init__(self, **kwargs):
            assert kwargs == {"rtol": 1e-7, "atol": 1e-12}
        def step(self, *a, **k):
            pytest.fail("step invoked")
    class Runner:
        def __init__(self, **kwargs):
            calls.append(("runner", kwargs))
        def _simulation(self, key, original_steps):
            assert original_steps == [{"step": i} for i in range(4)]
            return Simulation()
    monkeypatch.setitem(sys.modules, "pybamm", SimpleNamespace(IDAKLUSolver=Solver))
    monkeypatch.setattr(forward, "JouleMj1WettedDomainForward", Runner)
    monkeypatch.setattr(module, "_candidate", lambda *a: (
        SimpleNamespace(parameter_values={}), SimpleNamespace(max_step_duration="48 hours", var_pts={}),
        {"posterior_sha256": "posterior", "observation_sha256": "observation"}))
    solid = {name: .001 for name in (
        "negative_particles_mol", "positive_particles_mol", "planar_sei_mol",
        "crack_sei_mol", "plated_mol", "dead_mol")}
    record = {"handoff": {"source_fraction": 1., "target_fraction": .9,
        "source_liquid_lithium_mol": .005, "target_liquid_lithium_mol": .005,
        "target_pore_volume_m3": 4e-6, "target_solid_lithium": solid},
        "batch": {"steps": [{"step": i} for i in range(4)]},
        "forward": {"step_results": [{"end_time_s": 17.0}]}}
    data = {"source_summary": {"attempts": [{"cycles": [record]}]},
        "source_manifest": {"effective_solver": {"rtol": 1e-7, "atol": 1e-12,
            "effective_options": {"same": True}}, "posterior_sha256": "posterior",
            "observation_sha256": "observation"},
        "base_pilot_config": {"seven_d_log10": [0.] * 7},
        "accessible_domain_contract": {"amount_tolerance_mol": 2e-9, "volume_tolerance_m3": 1e-11}}
    result, inputs, provenance = module._reconstruct(data, None, None)
    assert result is model and inputs[ACCESSIBLE_DOMAIN_INPUT] == .9
    assert [x[0] for x in calls] == ["runner", "build"]
    assert provenance["source_initial_conditions_replayed"] is False
    assert provenance["integrator_called"] is False


@pytest.mark.parametrize("reject_state", [False, True])
def test_single_static_audit_publishes_no_simulation_or_restart(tmp_path, monkeypatch, reject_state):
    from contextlib import nullcontext
    c = contract()
    c.update(execution_approved=True,
        execution_authorization={"source": "synthetic test only", "scope": "static audit"})
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(c))
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic")
    monkeypatch.setattr(module, "_require_compute_job", lambda: None)
    monkeypatch.setattr(module, "corrected_spatial_averages", lambda: nullcontext())
    monkeypatch.setattr(module, "_load_inputs", lambda c: {
        "failure_context": {}, "source_manifest": {"runtime_sources_sha256": {}}})
    calls = []
    monkeypatch.setattr(module, "_reconstruct", lambda *a: (
        object(), {"alpha": .9}, {"integrator_called": False}))
    def audit(**kwargs):
        calls.append(kwargs)
        if reject_state:
            raise ValueError("discretised model y_slices metadata mismatch")
        return {"parameter_truth_available": False, "verdict_emitted": False,
                "status": "equations_evaluated"}
    monkeypatch.setattr(module, "audit_native_return_state", audit)
    output = tmp_path / "audit"
    assert module.main(["--config", str(path), "--output-dir", str(output)]) == int(reject_state)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["reconstruction_attempts"] == summary["state_audit_attempts"] == 1
    assert summary["ode_solves"] == summary["algebraic_solves"] == summary["consistent_initialisation_solves"] == 0
    assert summary["verdict_emitted"] is False and len(calls) == 1
    assert (output / "equations.json").exists() is (not reject_state)
    if not reject_state:
        report = json.loads((output / "equations.json").read_text())
        assert report["source_job_id"] == "39150" and report["source_matched"] is False
        assert report["failure_context_sha256"] == c["failure_context_sha256"]
    assert not list(output.glob("*.pkl"))
    with pytest.raises(FileExistsError):
        module.main(["--config", str(path), "--output-dir", str(output)])
