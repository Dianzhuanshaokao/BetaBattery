"""Execution gates for the saved-state equation audit; no model solves."""

import json
from pathlib import Path

import pytest

from scripts import joule_mj1_7d_failure_equations as module


def contract():
    c = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_failure_equations.json").read_text())
    c.update(execution_approved=False, execution_authorization=None, budget_consumed=False)
    return c


PRECISION_VARIABLES = [
    "Negative particle surface concentration [mol.m-3]",
    "Negative particle surface stoichiometry",
    "Negative electrode open-circuit potential [V]",
]


def precision_contract():
    c = contract()
    c.update(
        purpose="cell_1_saved_native_expression_precision_audit",
        variable_names=PRECISION_VARIABLES.copy(),
        reference_equations=(
            "results/degradation_priors/cell_1_wetted_domain/"
            "nominal_rpt_equation_audit/equations.json"
        ),
        reference_static_terminal_audit=(
            "results/degradation_priors/cell_1_wetted_domain/"
            "nominal_rpt_equation_audit/terminal_audit.json"
        ),
        scalar_precision_reference=(
            "results/degradation_priors/cell_1_wetted_domain/"
            "nominal_rpt_nonlinear_probe/ocp_precision_audit.json"
        ),
        permitted_source_drift={
            "scripts/joule_mj1_7d_rpt_diagnostic.py": {
                "reference_sha256": "a" * 64,
                "current_sha256": "b" * 64,
                "reason": "registered implementation-only lineage drift",
            },
            "src/degradation/joule_mj1_7d_comparison.py": {
                "reference_sha256": "c" * 64,
                "current_sha256": "d" * 64,
                "reason": "registered implementation-only lineage drift",
            },
        },
    )
    for key in ("reference_equations", "reference_static_terminal_audit", "scalar_precision_reference"):
        c[key + "_sha256"] = "e" * 64
    return c


def precision_references(tmp_path):
    from scripts.joule_mj1_7d_failure_equations import _sha256

    root = tmp_path
    spec = root / "configs/cell_specs/lg_mj1_spec.py"
    spec.parent.mkdir(parents=True)
    spec.write_text("# fixed OCP source\n")
    eq_rel = precision_contract()["reference_equations"]
    terminal_rel = precision_contract()["reference_static_terminal_audit"]
    scalar_rel = precision_contract()["scalar_precision_reference"]
    eq_path, terminal_path, scalar_path = (root / p for p in (eq_rel, terminal_rel, scalar_rel))
    for path in (eq_path, terminal_path, scalar_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    equations = {
        "schema": "joule_mj1_failure_equations_audit.v1",
        "status": "equations_evaluated",
        "source_job_id": "39150",
        "source_matched": False,
        "state_count": 185,
        "rhs": {"size": 152, "finite_count": 152, "nonfinite_count": 0},
        "algebraic": {"size": 33, "finite_count": 33, "nonfinite_count": 0},
        "g_max_abs": 1.1463047091403444e-11,
    }
    eq_path.write_text(json.dumps(equations))
    eq_sha = _sha256(eq_path)
    terminal = {
        "slurm": {"job_id": "39153", "state": "COMPLETED", "exit_code": "0:0"},
        "budget_closed": True,
        "unused_budget_reusable": False,
        "counts": {
            "reconstruction_attempts": 1, "state_audit_attempts": 1,
            "ode_solves": 0, "algebraic_solves": 0,
            "consistent_initialisation_solves": 0, "rpt_batch_attempts": 0,
            "m_cycle_attempts": 0, "retries": 0,
        },
        "source_verification_before_budget_close": {"all_match": True},
        "results": {
            "rhs_rows": 152, "rhs_all_finite": True, "algebraic_rows": 33,
            "algebraic_all_finite": True,
        },
        "artifacts": {"equations.json": {"sha256": eq_sha}},
        "source_matched": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    terminal_path.write_text(json.dumps(terminal))
    scalar = {
        "kind": "cell_1_rest_ocp_expression_precision_audit",
        "phase": "read_only_structural_check_after_failed39154",
        "source_only_analytic_range_review": {
            "reference_state_audit_job": "39153",
            "source_path": "configs/cell_specs/lg_mj1_spec.py",
            "source_sha256": _sha256(spec),
            "root_cause_proven": False,
        },
        "scalar_expression_check": {
            "kind": "registered_ocp_scalar_expression_precision_check",
            "versions": {"pybamm": "26.4.3", "casadi": "3.7.2", "numpy": "2.3.5", "mpmath": "1.3.0"},
            "source_path": "configs/cell_specs/lg_mj1_spec.py",
            "source_sha256": _sha256(spec),
            "reference_saved_row_equations_path": eq_rel,
            "reference_saved_row_equations_sha256": eq_sha,
            "reference_job": "39153",
            "mpmath_decimal_digits": 100,
            "summary": {"case_count": 55},
        },
        "full_dfn_or_native_residual_tested": False,
        "root_cause_proven": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "new_numerical_execution_authorized": False,
    }
    scalar_path.write_text(json.dumps(scalar))
    return {
        "reference_equations": equations,
        "reference_static_terminal_audit": terminal,
        "scalar_precision_reference": scalar,
        "reference_equations_sha256": _sha256(eq_path),
        "reference_static_terminal_audit_sha256": _sha256(terminal_path),
        "scalar_precision_reference_sha256": _sha256(scalar_path),
    }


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


def test_actual_expression_budget_refuses_before_inputs_or_reconstruction(tmp_path, monkeypatch):
    c = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_expression_precision.json").read_text())
    assert c["budget_consumed"]["slurm_job_id"] == "39155"
    c["execution_approved"] = True
    path = tmp_path / "closed_expression.json"
    path.write_text(json.dumps(c))
    monkeypatch.setattr(module, "_load_precision_inputs", lambda c: pytest.fail("read consumed inputs"))
    monkeypatch.setattr(module, "_reconstruct", lambda *a: pytest.fail("built consumed model"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="consumed"):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


def test_precision_mode_scope_is_a_distinct_static_contract():
    module._validate_precision_contract(precision_contract())


@pytest.mark.parametrize("field,value", [
    ("purpose", "cell_1_saved_native_rest_equation_audit"),
    ("ode_solves", 1), ("algebraic_solves", 1),
    ("consistent_initialisation_solves", 1), ("reconstruction_attempts", 2),
    ("state_audit_attempts", True), ("rpt_batch_attempts", 1),
    ("m_cycle_attempts", 1), ("retry_allowed", True),
    ("state_repair_authorized", True), ("posterior_training_authorized", True),
    ("variable_names", ["Current [A]"]),
    ("permitted_source_drift", {"src/other.py": {}}),
])
def test_precision_mode_cannot_expand_its_registered_scope(field, value):
    c = precision_contract()
    c[field] = value
    with pytest.raises(ValueError):
        module._validate_precision_contract(c)


def test_precision_unapproved_main_stops_before_inputs_runtime_or_output(tmp_path, monkeypatch):
    path = tmp_path / "precision.json"
    path.write_text(json.dumps(precision_contract()))
    monkeypatch.setattr(module, "_load_precision_inputs", lambda c: pytest.fail("read before approval"))
    monkeypatch.setattr(module, "_reconstruct", lambda *a, **k: pytest.fail("built before approval"))
    monkeypatch.setattr(module.metadata, "version", lambda *a: pytest.fail("backend checked before approval"))
    monkeypatch.setattr(module, "_require_compute_job", lambda: pytest.fail("scheduler checked before approval"))
    output = tmp_path / "must_not_exist"
    with pytest.raises(ValueError, match="execution_approved"):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


def test_precision_reference_chain_and_scope_are_verified_before_use(tmp_path, monkeypatch):
    refs = precision_references(tmp_path)
    c = precision_contract()
    for key in ("reference_equations", "reference_static_terminal_audit", "scalar_precision_reference"):
        c[key + "_sha256"] = refs[key + "_sha256"]
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(module, "_load_inputs", lambda c, *, permitted_source_drift: {
        "source_manifest": {"runtime_sources_sha256": {}}, "failure_context": {"fixture": True},
    })

    data = module._load_precision_inputs(c)
    assert data["reference_equations"]["state_count"] == 185
    assert data["reference_static_terminal_audit"]["slurm"]["job_id"] == "39153"
    assert data["scalar_precision_reference"]["scalar_expression_check"]["summary"]["case_count"] == 55


@pytest.mark.parametrize("change", ["equation_sha", "open_budget", "wrong_job", "dfn_tested", "ocp_source"])
def test_precision_reference_chain_rejects_unqualified_evidence(tmp_path, monkeypatch, change):
    refs = precision_references(tmp_path)
    root = tmp_path
    eq_path = root / precision_contract()["reference_equations"]
    terminal_path = root / precision_contract()["reference_static_terminal_audit"]
    scalar_path = root / precision_contract()["scalar_precision_reference"]
    if change == "equation_sha":
        terminal = json.loads(terminal_path.read_text())
        terminal["artifacts"]["equations.json"]["sha256"] = "f" * 64
        terminal_path.write_text(json.dumps(terminal))
    elif change == "open_budget":
        terminal = json.loads(terminal_path.read_text())
        terminal["budget_closed"] = False
        terminal_path.write_text(json.dumps(terminal))
    elif change == "wrong_job":
        terminal = json.loads(terminal_path.read_text())
        terminal["slurm"]["job_id"] = "39154"
        terminal_path.write_text(json.dumps(terminal))
    elif change in {"dfn_tested", "ocp_source"}:
        scalar = json.loads(scalar_path.read_text())
        if change == "dfn_tested":
            scalar["full_dfn_or_native_residual_tested"] = True
        else:
            scalar["scalar_expression_check"]["source_sha256"] = "f" * 64
        scalar_path.write_text(json.dumps(scalar))

    c = precision_contract()
    for key in ("reference_equations", "reference_static_terminal_audit", "scalar_precision_reference"):
        path = root / c[key]
        c[key + "_sha256"] = module._sha256(path)
    monkeypatch.setattr(module, "PROJECT_ROOT", root)
    monkeypatch.setattr(module, "_load_inputs", lambda c, *, permitted_source_drift: {
        "source_manifest": {"runtime_sources_sha256": {}}, "failure_context": {},
    })
    with pytest.raises(ValueError):
        module._load_precision_inputs(c)


@pytest.mark.parametrize("permitted", [False, True])
def test_precision_runtime_source_drift_is_exactly_allowlisted(tmp_path, permitted):
    target = tmp_path / "scripts/joule_mj1_7d_rpt_diagnostic.py"
    target.parent.mkdir(parents=True)
    target.write_text("changed registered diagnostic source\n")
    comparison = tmp_path / "src/degradation/joule_mj1_7d_comparison.py"
    comparison.parent.mkdir(parents=True)
    comparison.write_text("changed registered comparison source\n")
    reference = "a" * 64
    current = module._sha256(target)
    comparison_reference = "c" * 64
    comparison_current = module._sha256(comparison)
    allowed = {
        "scripts/joule_mj1_7d_rpt_diagnostic.py": {
            "reference_sha256": reference, "current_sha256": current,
            "reason": "registered implementation-only lineage drift",
        },
        "src/degradation/joule_mj1_7d_comparison.py": {
            "reference_sha256": comparison_reference, "current_sha256": comparison_current,
            "reason": "registered implementation-only lineage drift",
        },
    }
    sources = {
        "scripts/joule_mj1_7d_rpt_diagnostic.py": reference,
        "src/degradation/joule_mj1_7d_comparison.py": comparison_reference,
    }
    if permitted:
        module._verify_runtime_source_hashes(sources, allowed, project_root=tmp_path)
    else:
        with pytest.raises(ValueError, match="drift"):
            module._verify_runtime_source_hashes(sources, {}, project_root=tmp_path)


def test_installed_expression_source_manifest_uses_actual_pybamm_module_paths():
    assert module.INSTALLED_EXPRESSION_SOURCE_FILES == (
        "expression_tree/symbol.py",
        "models/base_model.py",
        "models/submodels/interface/open_circuit_potential/base_ocp.py",
        "models/submodels/particle/base_particle.py",
    )


@pytest.mark.parametrize("report_status,incomplete_reason,expected_exit,expected_summary", [
    ("casadi_expressions_evaluated", None, 0, "audit_completed"),
    ("casadi_comparison_incomplete", "symbol_casadi_shape_mismatch", 1, "audit_failed"),
    ("casadi_comparison_incomplete", "nonfinite_processed_value", 1, "audit_failed"),
    ("casadi_comparison_incomplete", "precision_comparison_unavailable", 1, "audit_failed"),
])
def test_precision_mode_preserves_report_and_rejects_incomplete_comparison(
    tmp_path, monkeypatch, report_status, incomplete_reason, expected_exit, expected_summary,
):
    from contextlib import nullcontext
    from types import SimpleNamespace

    c = precision_contract()
    c.update(execution_approved=True,
        execution_authorization={"source": "synthetic fixture", "scope": "CLI unit test"})
    path = tmp_path / "precision.json"
    path.write_text(json.dumps(c))
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic")
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(module.subprocess, "check_output", lambda *a, **k: "synthetic-head\n")
    monkeypatch.setattr(module, "_require_compute_job", lambda: None)
    monkeypatch.setattr(module, "corrected_spatial_averages", lambda: nullcontext())
    monkeypatch.setattr(module.metadata, "version", lambda package: {
        "pybamm": "26.4.3", "pybammsolvers": "0.6.0",
        "casadi": "3.7.2", "numpy": "2.3.5",
    }[package])
    installed_root = tmp_path / "installed"
    installed_hashes = {}
    for relative in module.INSTALLED_EXPRESSION_SOURCE_FILES:
        installed_path = installed_root / "pybamm" / relative
        installed_path.parent.mkdir(parents=True, exist_ok=True)
        installed_path.write_text(f"synthetic installed expression source: {relative}\n")
        installed_hashes[relative] = module._sha256(installed_path)
    monkeypatch.setattr(module.metadata, "distribution", lambda package: SimpleNamespace(
        locate_file=lambda relative: installed_root / relative))
    drift = c["permitted_source_drift"]
    reference_runtime_hashes = {
        path: drift[path]["reference_sha256"] for path in drift
    }
    current_runtime_hashes = {
        path: drift[path]["current_sha256"] for path in drift
    }
    reference_runtime_hashes["configs/unchanged_physical_source.py"] = "e" * 64
    current_runtime_hashes["configs/unchanged_physical_source.py"] = "e" * 64
    monkeypatch.setattr(module, "_load_precision_inputs", lambda c: {
        "failure_context": {}, "current_runtime_sources_sha256": current_runtime_hashes,
        "source_manifest": {"runtime_sources_sha256": reference_runtime_hashes},
        "reference_equations": {"source_job_id": "39150"},
        "reference_static_terminal_audit": {"slurm": {"job_id": "39153"}},
        "scalar_precision_reference": {"scalar_expression_check": {"reference_job": "39153"}},
    })
    monkeypatch.setattr(module, "_reconstruct", lambda *a: (
        object(), {"start time": 0.0}, {"integrator_called": False, "consistent_initialisation_solved": False}))
    audit_report = {
        "native_backend_evaluated": False,
        "status": report_status,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    if incomplete_reason is None:
        audit_report.update(
            comparisons={"rhs": {"available": True}},
            precision_comparison={"available": True},
        )
    else:
        audit_report.update(
            comparisons={"Negative electrode open-circuit potential [V]": {
                "available": False, "reason": incomplete_reason,
            }},
            precision_comparison={"available": False, "reason": incomplete_reason},
            incomplete_reason=incomplete_reason,
        )
    monkeypatch.setattr(module, "_audit_expression", lambda **kwargs: audit_report.copy())
    for source in (
        "scripts/joule_mj1_7d_failure_equations.py",
        "src/degradation/joule_mj1_failure_equations.py",
        "slurm/joule_mj1_7d_failure_equations.sbatch",
    ):
        source_path = tmp_path / source
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_text("synthetic source for source-manifest fixture\n")
    output = tmp_path / "out"
    assert module.main(["--config", str(path), "--output-dir", str(output)]) == expected_exit
    summary = json.loads((output / "summary.json").read_text())
    report = json.loads((output / "expression_comparison.json").read_text())
    source_manifest = json.loads((output / "source_manifest.json").read_text())
    assert summary["status"] == expected_summary
    assert summary["expression_audit_attempts"] == 1
    assert summary["reconstruction_attempts"] == summary["state_audit_attempts"] == 1
    assert summary["ode_solves"] == summary["algebraic_solves"] == 0
    assert summary["consistent_initialisation_solves"] == 0
    assert summary["native_backend_evaluated"] is False
    assert report["native_backend_evaluated"] is False
    assert report["verdict_emitted"] is False
    assert report["status"] == report_status
    assert source_manifest["reference_physical_runtime_source_sha256"] == reference_runtime_hashes
    assert source_manifest["physical_runtime_source_sha256"] == current_runtime_hashes
    assert source_manifest["reference_physical_runtime_source_sha256"] != \
        source_manifest["physical_runtime_source_sha256"]
    assert source_manifest["permitted_source_drift"] == drift
    assert source_manifest["installed_expression_source_sha256"] == installed_hashes
    if incomplete_reason is not None:
        assert summary["status"] != "audit_completed"
        assert summary["failure_message"] == f"expression audit status: {report_status!r}"
        assert report["incomplete_reason"] == incomplete_reason
        assert report["precision_comparison"]["reason"] == incomplete_reason
    else:
        assert summary["status"] == "audit_completed"
    with pytest.raises(FileExistsError):
        module.main(["--config", str(path), "--output-dir", str(output)])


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
@pytest.mark.parametrize("positive_candidate", [False, True])
def test_reconstruction_builds_original_four_steps_without_solver_calls(monkeypatch, unified, positive_candidate):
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
    result, inputs, provenance = module._reconstruct(
        data, None, None, positive_current_candidate=positive_candidate)
    runner_kwargs = calls[0][1]
    assert runner_kwargs.get("positive_current_candidate", False) is positive_candidate
    assert ("positive_current_candidate" in runner_kwargs) is positive_candidate
    assert provenance["positive_current_candidate"] is positive_candidate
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


def returned_residual_contract():
    c = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_returned_residual.json").read_text())
    c.update(execution_approved=False, execution_authorization=None, budget_consumed=False)
    return c


def ocp_candidate_contract():
    base = returned_residual_contract()
    paths = {
        "reference_returned_residuals": (
            "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_derivative_context/"
            "returned_residual_audit/returned_residuals.json"
        ),
        "reference_returned_terminal_audit": (
            "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_derivative_context/"
            "returned_residual_audit/terminal_audit.json"
        ),
        "candidate_ocp_source": "src/degradation/joule_mj1_ocp_expression.py",
        "reference_ocp_expression_audit": (
            "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
            "ocp_expression_audit.json"
        ),
    }
    c = {
        "base_returned_residual_contract": "configs/joule_mj1_7d_returned_residual.json",
        **paths,
        "purpose": "cell_1_saved_ocp_expression_candidate_audit",
        "source_job_id": "39263",
        "reconstruction_attempts": 2,
        "case_evaluation_attempts": 2,
        "case_order": ["baseline_original_lg_mj1_spec", "candidate_anode_ocp_mj1_stable"],
        "constant_ocp_evaluation": "original",
        "state_dependent_ocp_evaluation": "stable_equivalent_candidate",
        "ode_solves": 0,
        "algebraic_solves": 0,
        "consistent_initialisation_solves": 0,
        "native_idaklu_calls": 0,
        "rpt_batch_attempts": 0,
        "m_cycle_attempts": 0,
        "retry_or_replacement_attempts": 0,
        "retry_allowed": False,
        "posterior_training_authorized": False,
        "state_repair_authorized": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "source_matched": False,
        "static_comparison_definition": "same_saved_y_yp_custom_unweighted_static_F",
        "resource_scope": {
            "partition": "CPUcompute", "cpus_per_task": 4,
            "job_time_limit": "01:00:00", "requeue": False,
        },
        "execution_approved": False,
        "execution_authorization": None,
        "budget_consumed": False,
        "permitted_source_drift": json.loads(json.dumps(base["permitted_source_drift"])),
    }
    for key in ("base_returned_residual_contract", *paths):
        c[key + "_sha256"] = "a" * 64
    return c


def _returned_point_context(*, job_id, y_values, t_hex="0x1.8895164720c61p+11", t_value=3140.658969463359,
                            include_yp=False):
    row = {
        "layout": "(t, n_states)",
        "sample_scope": "one_returned_last_time_row",
        "physical_units_applied": False,
        "acceptance_check_performed": False,
        "finite_count": 185,
        "nonfinite_count": 0,
        "sha256": "a" * 64,
        "raw_scaled_values": list(y_values),
    }
    model = {
        "available": True,
        "state_count": 185,
        "y_slices_truncated": False,
        "y_slices": [{
            "name": "synthetic state",
            "reference": {"available": True, "value": 0.0},
            "scale": {"available": True, "value": 1.0},
            "slices": [{"start": 0, "stop": 185, "step": None}],
        }],
    }
    raw_solution = {
        "flag": {"available": True, "value": -4},
        "t": {
            "available": True, "numeric_dtype": True, "shape": [3021837],
            "size": 3021837, "nonfinite_count": 0, "last_hex": t_hex,
            "last_value": t_value,
        },
        "y": {"available": True, "last_state": row},
    }
    if include_yp:
        yp_row = {**row, "sha256": "b" * 64, "raw_scaled_values": [0.0] * 185}
        raw_solution["yp"] = {
            "available": True, "last_state_reason": "captured", "last_state": yp_row,
        }
    return {
        "schema": "joule_mj1_idaklu_failure_context.v1" if include_yp else "legacy",
        "job_id": job_id,
        "status": "captured",
        "raw_solution": raw_solution,
        "model": model,
    }


def test_returned_residual_contract_is_a_new_closed_budget_scope():
    c = returned_residual_contract()
    module._validate_returned_residual_contract(c)
    assert c["execution_approved"] is False
    assert c["execution_authorization"] is None
    assert c["budget_consumed"] is False
    assert c["static_residual_definition"] == "F=[M_d @ yp - rhs; g]"
    assert c["residual_weighting"] == "unweighted"
    assert c["native_idaklu_calls"] == 0
    assert c["resource_scope"]["requeue"] is False


@pytest.mark.parametrize("field,value", [
    ("purpose", "cell_1_saved_native_expression_precision_audit"),
    ("source_job_id", "39150"),
    ("reconstruction_attempts", 2),
    ("returned_residual_evaluation_attempts", 2),
    ("ode_solves", 1),
    ("algebraic_solves", 1),
    ("consistent_initialisation_solves", 1),
    ("native_idaklu_calls", 1),
    ("rpt_batch_attempts", 1),
    ("m_cycle_attempts", 1),
    ("retry_allowed", True),
    ("state_repair_authorized", True),
    ("posterior_training_authorized", True),
    ("parameter_truth_available", True),
    ("static_residual_definition", "IDA weighted residual"),
    ("residual_weighting", "atol_weighted"),
    ("state_reordering_allowed", True),
])
def test_returned_residual_contract_cannot_expand_scope(field, value):
    c = returned_residual_contract()
    c[field] = value
    with pytest.raises(ValueError):
        module._validate_returned_residual_contract(c)


@pytest.mark.parametrize("change", ["drop_idaklu", "add_path", "old_two_path_allowlist", "reason"])
def test_returned_residual_source_drift_is_a_fixed_three_path_allowlist(change):
    c = returned_residual_contract()
    drift = c["permitted_source_drift"]
    if change == "drop_idaklu":
        drift.pop("src/degradation/joule_mj1_idaklu_diagnostic.py")
    elif change == "add_path":
        drift["src/another_helper.py"] = next(iter(drift.values())).copy()
    elif change == "old_two_path_allowlist":
        drift.pop("scripts/joule_mj1_7d_rpt_diagnostic.py")
    else:
        drift["src/degradation/joule_mj1_idaklu_diagnostic.py"]["reason"] = "unregistered"
    with pytest.raises(ValueError, match="permitted_source_drift|source drift"):
        module._validate_returned_residual_contract(c)


def test_returned_residual_contract_rejects_invalid_input_sha():
    c = returned_residual_contract()
    c["returned_failure_context_sha256"] = "z" * 64
    with pytest.raises(ValueError, match="SHA"):
        module._validate_returned_residual_contract(c)


def test_actual_returned_residual_budget_refuses_before_inputs_or_reconstruction(tmp_path, monkeypatch):
    c = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_returned_residual.json").read_text())
    assert c["budget_consumed"]["slurm_job_id"] == "39263"
    c["execution_approved"] = True
    path = tmp_path / "closed_returned_residual.json"
    path.write_text(json.dumps(c))
    monkeypatch.setattr(module, "_load_returned_residual_inputs",
                        lambda c: pytest.fail("read consumed returned inputs"))
    monkeypatch.setattr(module, "_reconstruct", lambda *a: pytest.fail("built consumed model"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="consumed"):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


def test_returned_residual_budget_consumed_refuses_before_inputs_or_output(tmp_path, monkeypatch):
    c = returned_residual_contract()
    c["budget_consumed"] = {"slurm_job_id": "synthetic", "state": "FAILED"}
    c["execution_approved"] = True
    c["execution_authorization"] = {"source": "synthetic", "scope": "test only"}
    path = tmp_path / "closed.json"
    path.write_text(json.dumps(c))
    monkeypatch.setattr(module, "_load_returned_residual_inputs",
                        lambda c: pytest.fail("read consumed audit inputs"))
    monkeypatch.setattr(module, "_reconstruct", lambda *a, **k: pytest.fail("built consumed model"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="consumed"):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


def test_returned_residual_unapproved_main_stops_before_inputs_backend_or_output(tmp_path, monkeypatch):
    path = tmp_path / "unapproved.json"
    path.write_text(json.dumps(returned_residual_contract()))
    monkeypatch.setattr(module, "_load_returned_residual_inputs",
                        lambda c: pytest.fail("read before independent approval"))
    monkeypatch.setattr(module, "_reconstruct", lambda *a, **k: pytest.fail("built before approval"))
    monkeypatch.setattr(module.metadata, "version", lambda *a: pytest.fail("backend checked before approval"))
    monkeypatch.setattr(module, "_require_compute_job", lambda: pytest.fail("scheduler checked before approval"))
    output = tmp_path / "must_not_exist"
    with pytest.raises(ValueError, match="execution_approved"):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


def test_returned_residual_base_contract_sha_is_checked_before_old_input_loading(tmp_path, monkeypatch):
    c = returned_residual_contract()
    base_path = tmp_path / module.RETURNED_RESIDUAL_BASE_CONTRACT
    base_path.parent.mkdir(parents=True)
    base_path.write_text("{}\n")
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(module, "_load_precision_inputs",
                        lambda *a, **k: pytest.fail("loaded old inputs after base SHA mismatch"))
    with pytest.raises(ValueError, match="base expression contract SHA"):
        module._load_returned_residual_inputs(c)


def test_returned_point_pair_requires_exact_same_y_t_and_model_metadata():
    values = [float(index) for index in range(185)]
    original = _returned_point_context(job_id="39150", y_values=values)
    returned = _returned_point_context(job_id="39262", y_values=values, include_yp=True)
    expression = {
        "status": "casadi_expressions_evaluated",
        "source_job_id": "39150",
        "source_matched": False,
        "native_backend_evaluated": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "failure_context_sha256": "c" * 64,
        "casadi_function_bindings": {
            "time_s": 3140.658969463359,
            "state_shape": [185, 1],
            "state_readonly": True,
            "state_perturbation": 0.0,
        },
        "reference_comparison": {"matched": True},
    }
    module._validate_returned_point_pair(original, returned, expression)

    changed_y = _returned_point_context(job_id="39262", y_values=values, include_yp=True)
    changed_y["raw_solution"]["y"]["last_state"]["raw_scaled_values"][10] += 1.0
    with pytest.raises(ValueError, match="differs"):
        module._validate_returned_point_pair(original, changed_y, expression)

    changed_metadata = _returned_point_context(job_id="39262", y_values=values, include_yp=True)
    changed_metadata["model"]["y_slices"][0]["scale"]["value"] = 2.0
    with pytest.raises(ValueError, match="differs"):
        module._validate_returned_point_pair(original, changed_metadata, expression)

    changed_time = _returned_point_context(job_id="39262", y_values=values, include_yp=True)
    changed_time["raw_solution"]["t"]["last_hex"] = "0x1.0p+10"
    with pytest.raises(ValueError, match="differs"):
        module._validate_returned_point_pair(original, changed_time, expression)


@pytest.mark.parametrize("report_status,expected_exit,expected_summary", [
    ("returned_residuals_evaluated", 0, "returned_residuals_evaluated"),
    ("returned_residuals_incomplete", 1, "audit_failed"),
])
def test_returned_residual_cli_counts_one_reconstruction_and_never_promotes_incomplete(
    tmp_path, monkeypatch, report_status, expected_exit, expected_summary,
):
    from contextlib import nullcontext

    c = returned_residual_contract()
    c.update(
        execution_approved=True,
        execution_authorization={"source": "synthetic test fixture", "scope": "CLI unit test"},
    )
    path = tmp_path / "returned_residual.json"
    path.write_text(json.dumps(c))
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic")
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(module, "_require_compute_job", lambda: None)
    monkeypatch.setattr(module, "corrected_spatial_averages", lambda: nullcontext())
    monkeypatch.setattr(module.subprocess, "check_output", lambda *a, **k: "synthetic-head\n")
    monkeypatch.setattr(module.metadata, "version", lambda package: {
        "pybamm": "26.4.3", "pybammsolvers": "0.6.0", "casadi": "3.7.2", "numpy": "2.3.5",
    }[package])
    monkeypatch.setattr(module, "_installed_expression_source_hashes", lambda: {"synthetic.py": "a" * 64})
    data = {
        "failure_context": {"job": "39150"},
        "returned_failure_context": {"job": "39262"},
        "source_manifest": {"runtime_sources_sha256": {"src/physics.py": "a" * 64}},
        "current_runtime_sources_sha256": {"src/physics.py": "b" * 64},
        "returned_source_manifest": {"runtime_sources_sha256": {"src/physics.py": "b" * 64}},
    }
    monkeypatch.setattr(module, "_load_returned_residual_inputs", lambda config: data)
    reconstruction_calls, audit_calls = [], []
    monkeypatch.setattr(module, "_reconstruct", lambda *a, **k: (
        reconstruction_calls.append((a, k)) or object(), {"start time": 3.0},
        {"integrator_called": False, "consistent_initialisation_solved": False},
    ))
    def audit(**kwargs):
        audit_calls.append(kwargs)
        return {
            "schema": "joule_mj1_failure_returned_residuals_audit.v1",
            "status": report_status,
            "native_backend_evaluated": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "source_matched": False,
            "physical_acceptance_evaluated": False,
        }
    monkeypatch.setattr(module, "_audit_returned_residuals", audit)
    for source in (
        "scripts/joule_mj1_7d_failure_equations.py",
        "src/degradation/joule_mj1_failure_equations.py",
        "slurm/joule_mj1_7d_failure_equations.sbatch",
    ):
        source_path = tmp_path / source
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_text("synthetic source\n")

    output = tmp_path / "returned_residual_audit"
    assert module.main(["--config", str(path), "--output-dir", str(output)]) == expected_exit
    summary = json.loads((output / "summary.json").read_text())
    report = json.loads((output / "returned_residuals.json").read_text())
    assert summary["status"] == expected_summary
    assert summary["reconstruction_attempts"] == 1
    assert summary["returned_residual_evaluation_attempts"] == 1
    assert summary["ode_solves"] == summary["algebraic_solves"] == 0
    assert summary["consistent_initialisation_solves"] == summary["native_idaklu_calls"] == 0
    assert summary["rpt_batch_attempts"] == summary["rpt_protocol_attempts"] == 0
    assert summary["m_cycle_attempts"] == summary["retry_or_replacement_attempts"] == 0
    assert summary["native_backend_evaluated"] is False
    assert summary["state_modified"] is False
    assert summary["parameter_truth_available"] is False
    assert summary["verdict_emitted"] is False
    assert summary["source_matched"] is False
    assert summary["posterior_training_authorized"] is False
    assert summary["state_repair_authorized"] is False
    assert report["source_job_id"] == "39262"
    assert report["native_backend_evaluated"] is False
    assert report["parameter_truth_available"] is False
    assert report["verdict_emitted"] is False
    assert report["source_matched"] is False
    assert len(reconstruction_calls) == len(audit_calls) == 1
    assert audit_calls[0]["failure_context"] == data["returned_failure_context"]


def test_ocp_candidate_contract_is_independent_and_closed_by_default():
    c = ocp_candidate_contract()
    module._validate_ocp_candidate_contract(c)
    assert c["purpose"] == "cell_1_saved_ocp_expression_candidate_audit"
    assert c["execution_approved"] is False
    assert c["execution_authorization"] is None
    assert c["budget_consumed"] is False
    assert c["reconstruction_attempts"] == c["case_evaluation_attempts"] == 2
    assert c["resource_scope"]["requeue"] is False


def test_actual_completed_ocp_candidate_budget_refuses_before_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "_load_ocp_candidate_inputs",
                        lambda *a: pytest.fail("opened consumed OCP inputs"))
    output = tmp_path / "consumed_ocp"
    with pytest.raises(ValueError, match="budget is consumed"):
        module.main([
            "--config", str(module.PROJECT_ROOT / "configs/joule_mj1_7d_ocp_expression.json"),
            "--output-dir", str(output),
        ])
    assert not output.exists()


def test_historical_ocp_bindings_and_unapproved_copy_stop_before_execution(
    tmp_path, monkeypatch,
):
    c = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_ocp_expression.json").read_text())
    c.update(execution_approved=False, execution_authorization=None, budget_consumed=False)
    module._validate_ocp_candidate_contract(c)
    # 39264 is closed: later diagnostic development must not turn its frozen
    # source map into a current execution contract. Check its retained inputs
    # here; current runtime verification belongs to the new active contract.
    data = {}
    for key in ("base_returned_residual_contract", "reference_returned_residuals",
                "reference_returned_terminal_audit", "reference_ocp_expression_audit"):
        path = module.PROJECT_ROOT / c[key]
        assert module._sha256(path) == c[key + "_sha256"]
        data[key] = json.loads(path.read_text())
    assert c["execution_approved"] is False and c["execution_authorization"] is None
    assert c["budget_consumed"] is False
    assert data["reference_returned_residuals"]["source_job_id"] == "39262"
    assert data["reference_returned_terminal_audit"]["slurm"]["job_id"] == "39263"
    candidate = next(item for item in data["reference_ocp_expression_audit"]["implementation"]
                     if item["path"] == c["candidate_ocp_source"])
    assert candidate["sha256"] == c["candidate_ocp_source_sha256"]
    assert data["reference_ocp_expression_audit"]["limitations"][
        "new_numerical_run_authorized"
    ] is False
    monkeypatch.setattr(module, "_load_ocp_candidate_inputs",
                        lambda *a, **k: pytest.fail("opened inputs before approval"))
    monkeypatch.setattr(module.metadata, "version",
                        lambda *a: pytest.fail("checked runtime before approval"))
    monkeypatch.setattr(module, "_reconstruct", lambda *a, **k: pytest.fail("built before approval"))
    monkeypatch.setattr(module, "_require_compute_job", lambda: pytest.fail("checked job before approval"))
    output = tmp_path / "must_not_exist"
    unapproved_copy = tmp_path / "unapproved_ocp.json"
    unapproved_copy.write_text(json.dumps(c))
    with pytest.raises(ValueError, match="execution_approved"):
        module.main([
            "--config", str(unapproved_copy),
            "--output-dir", str(output),
        ])
    assert not output.exists()


def test_candidate_ocp_routes_constant_coordinate_through_original_and_dynamic_through_stable():
    import pybamm
    from configs.cell_specs.lg_mj1_spec import anode_ocp_mj1, get_base_params_mj1
    from degradation.joule_mj1_ocp_expression import anode_ocp_mj1_stable

    theta = 0.6891247630119324
    dynamic = pybamm.FunctionParameter(
        "Negative electrode OCP [V]", {"sto": pybamm.InputParameter("sto")},
    )
    constant = pybamm.FunctionParameter(
        "Negative electrode OCP [V]", {"sto": pybamm.Scalar(theta)},
    )
    candidate_values = pybamm.ParameterValues({
        "Negative electrode OCP [V]": module._candidate_ocp_function(),
    })
    stable_values = pybamm.ParameterValues({
        "Negative electrode OCP [V]": anode_ocp_mj1_stable,
    })
    constant_value = candidate_values.process_symbol(constant).evaluate()
    candidate_dynamic = candidate_values.process_symbol(dynamic).evaluate(inputs={"sto": theta})
    stable_dynamic = stable_values.process_symbol(dynamic).evaluate(inputs={"sto": theta})

    original_constant = anode_ocp_mj1(pybamm.Scalar(theta)).evaluate()
    assert float(constant_value) == float(original_constant) == 0.08227740242162235
    assert float(candidate_dynamic) == float(stable_dynamic)
    assert get_base_params_mj1()["Negative electrode OCP [V]"] is anode_ocp_mj1


@pytest.mark.parametrize("field,value", [
    ("purpose", "cell_1_saved_native_returned_residual_audit"),
    ("reconstruction_attempts", 1),
    ("case_evaluation_attempts", 1),
    ("ode_solves", 1),
    ("algebraic_solves", 1),
    ("consistent_initialisation_solves", 1),
    ("native_idaklu_calls", 1),
    ("rpt_batch_attempts", 1),
    ("m_cycle_attempts", 1),
    ("retry_allowed", True),
    ("posterior_training_authorized", True),
    ("parameter_truth_available", True),
    ("source_matched", True),
])
def test_ocp_candidate_contract_cannot_expand_scope(field, value):
    c = ocp_candidate_contract()
    c[field] = value
    with pytest.raises(ValueError):
        module._validate_ocp_candidate_contract(c)


def test_ocp_candidate_unapproved_main_stops_before_inputs_versions_or_output(tmp_path, monkeypatch):
    path = tmp_path / "ocp_candidate.json"
    path.write_text(json.dumps(ocp_candidate_contract()))
    monkeypatch.setattr(module, "_load_ocp_candidate_inputs",
                        lambda *a, **k: pytest.fail("opened evidence before approval"))
    monkeypatch.setattr(module.metadata, "version",
                        lambda *a: pytest.fail("checked runtime before approval"))
    monkeypatch.setattr(module, "_reconstruct", lambda *a, **k: pytest.fail("built before approval"))
    monkeypatch.setattr(module, "_require_compute_job", lambda: pytest.fail("checked job before approval"))
    output = tmp_path / "must_not_exist"
    with pytest.raises(ValueError, match="execution_approved"):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


@pytest.mark.parametrize("runtime_drift", [None, "current"])
def test_returned_residual_loader_uses_optional_runtime_drift_without_mutating_history(
    monkeypatch, runtime_drift,
):
    c = returned_residual_contract()
    supplied = json.loads(json.dumps(c["permitted_source_drift"]))
    if runtime_drift == "current":
        supplied["src/degradation/joule_mj1_7d_comparison.py"]["reason"] = "new purpose only"
    seen = []
    monkeypatch.setattr(module, "_load_precision_inputs", lambda base, **kwargs: (
        seen.append(kwargs) or (_ for _ in ()).throw(RuntimeError("stop after drift handoff"))
    ))
    with pytest.raises(RuntimeError, match="stop after drift handoff"):
        if runtime_drift == "current":
            module._load_returned_residual_inputs(c, runtime_source_drift=supplied)
        else:
            module._load_returned_residual_inputs(c)
    expected = supplied if runtime_drift == "current" else c["permitted_source_drift"]
    assert seen[0]["permitted_source_drift"] == expected
    assert seen[0]["allowed_drift_paths"] == module.RETURNED_RESIDUAL_SOURCE_DRIFT_PATHS
    assert c["permitted_source_drift"]["src/degradation/joule_mj1_7d_comparison.py"]["reason"] != "new purpose only"


def test_reconstruct_candidate_clones_parameters_and_marks_ocp_function(monkeypatch):
    import sys
    from types import SimpleNamespace
    import degradation.joule_mj1_wetted_domain_forward as forward
    from degradation.joule_mj1_wetted_domain import ACCESSIBLE_DOMAIN_INPUT

    class FakeParameterValues(dict):
        def __init__(self, values):
            super().__init__(dict(values))

        def update(self, updates, *, check_already_exists):
            assert check_already_exists is True
            assert all(key in self for key in updates)
            super().update(updates)

    class Simulation:
        _experiment_uses_unified_model = False
        experiment = SimpleNamespace(steps=[object() for _ in range(4)])
        _experiment_step_indices = [1, 2, 3, 4]
        def build_for_experiment(self, **kwargs): pass
        def _build_experiment_step_inputs(self, user_inputs, step, start, index, **kwargs):
            return {**user_inputs, "start time": start}
        def _get_built_experiment_model(self, step): return object()
        def solve(self, **kwargs): pytest.fail("solve invoked")

    class Solver:
        options = {"same": True}
        def __init__(self, **kwargs): pass
        def step(self, *a, **k): pytest.fail("step invoked")

    calls, original_ocp = [], object()
    original_values = FakeParameterValues({"Negative electrode OCP [V]": original_ocp})
    candidate = SimpleNamespace(parameter_values=original_values)
    class Runner:
        def __init__(self, **kwargs): calls.append(kwargs)
        def _simulation(self, *args): return Simulation()
    monkeypatch.setitem(sys.modules, "pybamm", SimpleNamespace(
        IDAKLUSolver=Solver, ParameterValues=FakeParameterValues,
    ))
    monkeypatch.setattr(forward, "JouleMj1WettedDomainForward", Runner)
    monkeypatch.setattr(module, "_candidate", lambda *a: (
        candidate, SimpleNamespace(max_step_duration="48 hours", var_pts={}),
        {"posterior_sha256": "p", "observation_sha256": "o"},
    ))
    solid = {name: .001 for name in (
        "negative_particles_mol", "positive_particles_mol", "planar_sei_mol",
        "crack_sei_mol", "plated_mol", "dead_mol",
    )}
    record = {"handoff": {
        "source_fraction": 1., "target_fraction": .9,
        "source_liquid_lithium_mol": .005, "target_liquid_lithium_mol": .005,
        "target_pore_volume_m3": 4e-6, "target_solid_lithium": solid,
    }, "batch": {"steps": [{"step": i} for i in range(4)]},
        "forward": {"step_results": [{"end_time_s": 17.0}]}}
    data = {
        "source_summary": {"attempts": [{"cycles": [record]}]},
        "source_manifest": {"effective_solver": {"rtol": 1e-7, "atol": 1e-12,
            "effective_options": {"same": True}}, "posterior_sha256": "p", "observation_sha256": "o"},
        "base_pilot_config": {"seven_d_log10": [0.] * 7},
        "accessible_domain_contract": {"amount_tolerance_mol": 2e-9, "volume_tolerance_m3": 1e-11},
    }
    stable_ocp = object()
    _, _, baseline_provenance = module._reconstruct(data, None, None)
    _, candidate_inputs, candidate_provenance = module._reconstruct(
        data, None, None, ocp_function=stable_ocp,
    )
    assert calls[0]["full_parameter_values"] is original_values
    assert calls[1]["full_parameter_values"] is not original_values
    assert calls[1]["full_parameter_values"]["Negative electrode OCP [V]"] is stable_ocp
    assert original_values["Negative electrode OCP [V]"] is original_ocp
    assert candidate_inputs[ACCESSIBLE_DOMAIN_INPUT] == .9
    assert baseline_provenance["negative_ocp_function"] == "original_lg_mj1_spec"
    assert candidate_provenance["negative_ocp_function"] == "constant_original_state_dependent_stable_candidate"
    assert candidate_provenance["constant_ocp_evaluation"] == "original"
    assert candidate_provenance["state_dependent_ocp_evaluation"] == "stable_equivalent_candidate"


def test_ocp_candidate_cli_reconstructs_two_cases_and_stops_after_first_exception(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    c = ocp_candidate_contract()
    c.update(execution_approved=True,
             execution_authorization={"source": "synthetic test", "scope": "CLI fixture"})
    path = tmp_path / "ocp_candidate.json"
    path.write_text(json.dumps(c))
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic")
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(module, "_require_compute_job", lambda: None)
    monkeypatch.setattr(module, "corrected_spatial_averages", lambda: nullcontext())
    monkeypatch.setattr(module.subprocess, "check_output", lambda *a, **k: "synthetic-head\n")
    monkeypatch.setattr(module.metadata, "version", lambda package: module.EXPRESSION_VERSIONS[package])
    data = {
        "returned_failure_context": {"job_id": "39262"},
        "reference_returned_residuals": {"source_job_id": "39262"},
        "source_manifest": {"runtime_sources_sha256": {"src/physical.py": "a" * 64}},
        "current_runtime_sources_sha256": {"src/physical.py": "b" * 64},
        "returned_source_manifest": {"runtime_sources_sha256": {"src/physical.py": "b" * 64}},
    }
    monkeypatch.setattr(module, "_load_ocp_candidate_inputs", lambda config: data)
    baseline, candidate = object(), object()
    reconstruction_calls, audit_calls = [], []
    def reconstruct(*args, ocp_function=None, **kwargs):
        reconstruction_calls.append(ocp_function)
        provenance = ({
            "negative_ocp_function": "original_lg_mj1_spec",
            "constant_ocp_evaluation": "original",
            "state_dependent_ocp_evaluation": "original",
        } if ocp_function is None else {
            "negative_ocp_function": "constant_original_state_dependent_stable_candidate",
            "constant_ocp_evaluation": "original",
            "state_dependent_ocp_evaluation": "stable_equivalent_candidate",
        })
        return (baseline if ocp_function is None else candidate, {"same": True}, provenance)
    monkeypatch.setattr(module, "_reconstruct", reconstruct)
    candidate_function = object()
    monkeypatch.setattr(module, "_candidate_ocp_function", lambda: candidate_function)
    report = {"schema": "joule_mj1_failure_ocp_candidate_audit.v1",
        "status": "ocp_expression_candidate_compared", "native_backend_evaluated": False,
        "physical_acceptance_evaluated": False, "source_matched": False,
        "parameter_truth_available": False, "verdict_emitted": False,
        "candidate_model_scope_verified": False,
        "casadi_function_evaluation_count": {"baseline": 1, "candidate": 1},
        "comparisons": {"casadi": {"algebraic_jacobian_block": {
            "coordinates": "d(algebraic)/d(raw_scaled_y_alg)",
            "matrix_semantics": "post-discretisation algebraic block; not IDA full Newton matrix",
        }}},
    }
    monkeypatch.setattr(module, "_audit_ocp_expression_candidate", lambda **kwargs: (
        audit_calls.append(kwargs) or report
    ))
    for relative in (
        "scripts/joule_mj1_7d_failure_equations.py",
        "src/degradation/joule_mj1_failure_equations.py",
        "src/degradation/joule_mj1_ocp_expression.py",
    ):
        source = tmp_path / relative
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("synthetic source\n")

    output = tmp_path / "ocp_candidate"
    assert module.main(["--config", str(path), "--output-dir", str(output)]) == 0
    summary = json.loads((output / "summary.json").read_text())
    result = json.loads((output / "ocp_expression_candidate_audit.json").read_text())
    assert (output / "README.md").exists()
    assert summary["status"] == "ocp_expression_candidate_compared"
    assert summary["reconstruction_attempts"] == summary["case_evaluation_attempts"] == 2
    assert summary["ode_solves"] == summary["algebraic_solves"] == 0
    assert summary["native_idaklu_calls"] == summary["rpt_batch_attempts"] == 0
    assert reconstruction_calls == [None, candidate_function]
    assert len(audit_calls) == 1
    assert audit_calls[0]["baseline_model"] is baseline
    assert audit_calls[0]["candidate_model"] is candidate
    assert audit_calls[0]["failure_context"] == data["returned_failure_context"]
    assert audit_calls[0]["reference_returned_residuals"] == data["reference_returned_residuals"]
    assert result["status"] == "ocp_expression_candidate_compared"
    assert result["parameter_truth_available"] is False and result["verdict_emitted"] is False
    assert result["candidate_model_scope_verified"] is False
    assert result["constant_ocp_evaluation"] == "original"
    assert result["state_dependent_ocp_evaluation"] == "stable_equivalent_candidate"
    assert result["comparisons"]["casadi"]["algebraic_jacobian_block"]["matrix_semantics"].endswith(
        "not IDA full Newton matrix"
    )

    fail_calls = []
    def fail_first(*args, ocp_function=None, **kwargs):
        fail_calls.append(ocp_function)
        raise RuntimeError("first reconstruction failed")
    monkeypatch.setattr(module, "_reconstruct", fail_first)
    failed_output = tmp_path / "first_failure"
    assert module.main(["--config", str(path), "--output-dir", str(failed_output)]) == 1
    failed_summary = json.loads((failed_output / "summary.json").read_text())
    assert fail_calls == [None]
    assert failed_summary["reconstruction_attempts"] == 1
    assert failed_summary["case_evaluation_attempts"] == 0
    assert len(audit_calls) == 1

    monkeypatch.setattr(module, "_reconstruct", reconstruct)
    monkeypatch.setattr(module, "_audit_ocp_expression_candidate", lambda **kwargs: (
        audit_calls.append(kwargs) or (_ for _ in ()).throw(RuntimeError("candidate pair failed"))
    ))
    pair_failure = tmp_path / "pair_failure"
    assert module.main(["--config", str(path), "--output-dir", str(pair_failure)]) == 1
    pair_summary = json.loads((pair_failure / "summary.json").read_text())
    assert pair_summary["reconstruction_attempts"] == 2
    assert pair_summary["case_comparison_attempts"] == 1
    assert pair_summary["case_evaluation_attempts"] is None
    assert pair_summary["case_evaluation_attempts_note"].startswith("library pair entered")

    prepared = tmp_path / "root_prepared"
    prepared.mkdir()
    (prepared / "README.md").write_text("Root-owned index\n")
    monkeypatch.setattr(module, "_audit_ocp_expression_candidate", lambda **kwargs: report)
    assert module.main(["--config", str(path), "--output-dir", str(prepared)]) == 0
    assert (prepared / "README.md").read_text() == "Root-owned index\n"


def test_positive_current_audit_unapproved_refuses_before_inputs_versions_or_output(tmp_path, monkeypatch):
    root = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_native_error_test.json").read_text())
    root["positive_current_candidate"]["actual_model_audit_approved"] = False
    config_path = tmp_path / "positive.json"
    config_path.write_text(json.dumps(root))
    output = tmp_path / "audit"
    monkeypatch.setattr(module.metadata, "version", lambda *a: pytest.fail("version before approval"))
    monkeypatch.setattr(module, "_load_positive_current_inputs", lambda *a: pytest.fail("inputs before approval"), raising=False)
    with pytest.raises(ValueError, match="actual_model_audit_approved"):
        module.main(["--config", str(config_path), "--output-dir", str(output), "--positive-current-audit"])
    assert not output.exists()


def _positive_current_audit_contract():
    root = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_native_error_test.json").read_text())
    pc = root["positive_current_candidate"]
    pc["actual_model_audit_approved"] = True
    pc["actual_model_audit"] = {
        "authorization": {"source": "mock only", "scope": "two fake reconstructions"},
        "budget_consumed": False,
        "resources": module.POSITIVE_CURRENT_AUDIT_RESOURCES.copy(),
        "scope": module.POSITIVE_CURRENT_AUDIT_SCOPE.copy(),
        "inputs": {key: {"path": value, "sha256": "a" * 64}
                   for key, value in module.POSITIVE_CURRENT_AUDIT_INPUTS.items()},
        "source_sha256": {key: "b" * 64 for key in module.POSITIVE_CURRENT_AUDIT_SOURCE_PATHS},
        "permitted_source_drift": {key: {"reference_sha256": "c" * 64,
            "current_sha256": "d" * 64, "reason": "mock registered drift"}
            for key in module.POSITIVE_CURRENT_SOURCE_DRIFT_PATHS},
    }
    return root


@pytest.mark.parametrize("fail_first", [False, True])
def test_positive_current_audit_reconstructs_only_two_cases_without_solves(tmp_path, monkeypatch, fail_first):
    from contextlib import nullcontext
    from types import SimpleNamespace
    root = _positive_current_audit_contract()
    config_path = tmp_path / "positive.json"
    config_path.write_text(json.dumps(root))
    output = tmp_path / "audit"
    monkeypatch.setattr(module.metadata, "version", lambda name: module.EXPRESSION_VERSIONS[name])
    monkeypatch.setattr(module, "_load_positive_current_inputs", lambda *a: {"failure_context": {"fake": True}})
    monkeypatch.setattr(module, "_require_compute_job", lambda: None)
    monkeypatch.setenv("SLURM_JOB_ID", "40500")
    monkeypatch.setenv("SLURMD_NODENAME", "c10")
    monkeypatch.setattr(module, "corrected_spatial_averages", nullcontext)
    cases = []

    def reconstruct(data, data_root, results_root, **kwargs):
        candidate = kwargs.get("positive_current_candidate", False)
        cases.append(candidate)
        if fail_first:
            raise ValueError("first fake reconstruction failed")
        return SimpleNamespace(candidate=candidate), {"wet": 1.0}, {"fake": True}

    def audit(**kwargs):
        assert kwargs["baseline_model"].candidate is False
        assert kwargs["candidate_model"].candidate is True
        assert kwargs["failure_context"] == {"fake": True}
        return {"status": "synthetic_audit_completed", "parameter_truth_available": False,
                "verdict_emitted": False}

    monkeypatch.setattr(module, "_reconstruct", reconstruct)
    monkeypatch.setattr(module, "_audit_positive_current", audit)
    result = module.main(["--config", str(config_path), "--output-dir", str(output), "--positive-current-audit"])
    summary = json.loads((output / "summary.json").read_text())
    assert result == (1 if fail_first else 0)
    assert cases == ([False] if fail_first else [False, True])
    assert summary["reconstruction_attempts"] == len(cases)
    assert summary["case_comparison_attempts"] == (0 if fail_first else 1)
    assert summary["ode_solves"] == summary["algebraic_solves"] == summary["consistent_initialisation_solves"] == 0
    assert summary["rpt_batch_attempts"] == summary["m_cycle_attempts"] == 0
    assert summary["state_resumed"] is False


def _negative_current_trial_contract():
    root = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_native_error_test.json").read_text())
    observer = root["positive_current_candidate"]["corrected_trial_observer"]
    observer["current_closure_audit"] = {
        "purpose": module.NEGATIVE_CURRENT_TRIAL_PURPOSE,
        "method_approved": False,
        "method_authorization": None,
        "execution_approved": False,
        "authorization": None,
        "budget_consumed": False,
        "inputs": {
            key: {"path": path, "sha256": "a" * 64}
            for key, path in module.NEGATIVE_CURRENT_TRIAL_INPUTS.items()
        },
        "source_sha256": {path: "b" * 64 for path in module.NEGATIVE_CURRENT_TRIAL_SOURCE_PATHS},
        "resources": module.NEGATIVE_CURRENT_TRIAL_RESOURCES.copy(),
        "scope": module.NEGATIVE_CURRENT_TRIAL_SCOPE.copy(),
    }
    return root


def _negative_current_trial_y_slices():
    def entry(name, start, stop, *, scale=1.0, reference=0.0):
        return {
            "name": name,
            "slices": [{"start": start, "stop": stop, "step": None}],
            "scale": {"available": True, "value": scale},
            "reference": {"available": True, "value": reference},
        }

    return [
        entry("prefix", 0, 119),
        entry("porosity times concentration", 119, 132, scale=0.5, reference=2.0),
        entry("negative electrode concentration child", 119, 124),
        entry("separator concentration child", 124, 127),
        entry("positive electrode concentration child", 127, 132),
        entry("middle", 132, 167),
        entry("electrolyte potential", 167, 180, scale=0.2, reference=3.0),
        entry("negative electrode potential child", 167, 172),
        entry("separator potential child", 172, 175),
        entry("positive electrode potential child", 175, 180),
    ]


def _negative_current_trial_gate_model(y_slices):
    from types import SimpleNamespace

    return SimpleNamespace(
        is_discretised=True,
        len_rhs=152,
        len_alg=28,
        len_rhs_and_alg=180,
        audit_metadata={
            "available": True,
            "state_count": 180,
            "y_slices": y_slices,
            "y_slices_truncated": False,
        },
    )


def _install_negative_current_trial_model_metadata(monkeypatch):
    import importlib

    diagnostic = importlib.import_module("degradation.joule_mj1_idaklu_diagnostic")
    monkeypatch.setattr(diagnostic, "_model", lambda model, pybamm: model.audit_metadata)


def test_negative_current_trial_metadata_gate_accepts_exact_concat_aliases(monkeypatch):
    import copy

    _install_negative_current_trial_model_metadata(monkeypatch)
    y_slices = _negative_current_trial_y_slices()
    model = _negative_current_trial_gate_model(copy.deepcopy(y_slices))
    failure_context = {"model": {
        "state_count": 180,
        "y_slices_truncated": False,
        "y_slices": copy.deepcopy(y_slices),
    }}

    gate = module._assert_negative_current_trial_model_metadata(model, failure_context)

    assert gate["passed"] is True
    assert gate["state_count"] == 180
    assert gate["differential_state_count"] == 152
    assert gate["algebraic_state_count"] == 28
    assert gate["evaluated_before_any_g"] is True
    assert gate["captured_y_slices"] == y_slices
    assert gate["discretised_y_slices"] == y_slices


@pytest.mark.parametrize("drift", ["source_name", "reference", "alias_range"])
def test_negative_current_trial_metadata_gate_rejects_exact_metadata_drift(monkeypatch, drift):
    import copy

    _install_negative_current_trial_model_metadata(monkeypatch)
    captured_y_slices = _negative_current_trial_y_slices()
    actual_y_slices = copy.deepcopy(captured_y_slices)
    if drift == "source_name":
        actual_y_slices[0]["name"] = "different source variable"
    elif drift == "reference":
        actual_y_slices[1]["reference"]["value"] = 2.5
    else:
        actual_y_slices[1]["slices"][0]["stop"] = 131
    model = _negative_current_trial_gate_model(actual_y_slices)
    failure_context = {"model": {
        "state_count": 180,
        "y_slices_truncated": False,
        "y_slices": captured_y_slices,
    }}

    with pytest.raises(ValueError, match="order, ranges, scale or reference differs"):
        module._assert_negative_current_trial_model_metadata(model, failure_context)


def test_negative_current_trial_metadata_gate_rejects_matching_metadata_with_hole(monkeypatch):
    import copy

    _install_negative_current_trial_model_metadata(monkeypatch)
    y_slices = _negative_current_trial_y_slices()
    y_slices[0]["slices"][0]["stop"] = 118
    model = _negative_current_trial_gate_model(copy.deepcopy(y_slices))
    failure_context = {"model": {
        "state_count": 180,
        "y_slices_truncated": False,
        "y_slices": copy.deepcopy(y_slices),
    }}

    with pytest.raises(ValueError, match="do not cover all 180 states"):
        module._assert_negative_current_trial_model_metadata(model, failure_context)


def test_negative_current_trial_scope_is_separately_closed_and_static():
    root = _negative_current_trial_contract()
    module._validate_negative_current_trial_contract(root)
    audit = root["positive_current_candidate"]["corrected_trial_observer"]["current_closure_audit"]
    assert audit["method_approved"] is False
    assert audit["execution_approved"] is False
    assert audit["authorization"] is None
    assert audit["budget_consumed"] is False
    assert audit["scope"]["native_solver_calls"] == 0
    assert audit["scope"]["pickle_reads"] == 0
    assert audit["scope"]["removed_states"] == 0


@pytest.mark.parametrize("field,value", [
    ("purpose", "cell_1_saved_native_rest_equation_audit"),
    ("native_solver_calls", 1),
    ("private_runtime_imports", 1),
    ("pickle_reads", 1),
    ("integrations", 1),
    ("rhs_evaluations", 1),
    ("state_perturbations", 1),
    ("removed_states", 5),
])
def test_negative_current_trial_contract_rejects_scope_expansion(field, value):
    root = _negative_current_trial_contract()
    root["positive_current_candidate"]["corrected_trial_observer"]["current_closure_audit"]["scope"][field] = value
    with pytest.raises(ValueError):
        module._validate_negative_current_trial_contract(root)


def test_negative_current_trial_default_gate_refuses_before_inputs_model_or_output(tmp_path, monkeypatch):
    path = tmp_path / "native_error_test.json"
    path.write_text(json.dumps(_negative_current_trial_contract()))
    for name in (
        "_preflight_negative_current_trial_sources",
        "_reconstruct_negative_current_trial",
        "_audit_negative_current_trial",
    ):
        monkeypatch.setattr(
            module, name, lambda *a, _name=name, **k: pytest.fail(f"{_name} before approval"),
            raising=False,
        )
    monkeypatch.setattr(module.metadata, "version", lambda *a: pytest.fail("backend checked before approval"))
    monkeypatch.setattr(module, "_require_compute_job", lambda: pytest.fail("scheduler checked before approval"))
    output = tmp_path / "must_not_exist"
    with pytest.raises(ValueError, match="method_approved"):
        module.main([
            "--config", str(path), "--output-dir", str(output), "--negative-current-trial-audit",
        ])
    assert not output.exists()


def test_negative_current_trial_execution_gate_refuses_before_source_preflight(tmp_path, monkeypatch):
    root = _negative_current_trial_contract()
    audit = root["positive_current_candidate"]["corrected_trial_observer"]["current_closure_audit"]
    audit["method_approved"] = True
    audit["method_authorization"] = {"source": "mock approval", "scope": "test only"}
    path = tmp_path / "execution_unapproved.json"
    path.write_text(json.dumps(root))
    monkeypatch.setattr(module, "_preflight_negative_current_trial_sources",
                        lambda *a, **k: pytest.fail("source read before execution approval"), raising=False)
    output = tmp_path / "must_not_exist"
    with pytest.raises(ValueError, match="execution_approved"):
        module.main([
            "--config", str(path), "--output-dir", str(output), "--negative-current-trial-audit",
        ])
    assert not output.exists()


def test_negative_current_trial_preflight_requires_batch10_boundary_not_handoff(monkeypatch):
    data = {
        "diagnostic_summary": {"status": "stopped_at_rpt_batch_failure", "attempts": [{"case": "positive_current_candidate", "cycles": [{
            "handoff": {"source_fraction": 0.9, "target_fraction": 0.8},
            "batch": {"batch_index": 11, "steps": [1, 2, 3, 4]},
            "accepted_for_continuation": False,
            "forward": {"domain_initialisation": {"required_inputs": {
                "Joule MJ1 accessible electrode domain fraction": 0.7,
            }}, "step_results": [{}, {}, {"end_time_s": 2015.323380668337}]},
        }]}]},
        "diagnostic_manifest": {"slurm_job_id": "39486", "posterior_sha256": "p", "observation_sha256": "o"},
        "diagnostic_terminal_audit": {"slurm_job_id": "39486", "budget_closed": True,
            "slurm": {"state": "FAILED"}, "unused_budget_reusable": False},
        "source_summary": {"status": "stopped_at_rpt_failure", "attempts": [{"case": "positive_current_candidate", "cycles": [{
            "handoff": {"source_fraction": 1.0, "target_fraction": 0.9},
            "batch": {"batch_index": 10}, "accepted_for_continuation": True,
            "boundary_update": {"accepted": True},
        }]}]},
        "source_manifest": {"slurm_job_id": "39394", "posterior_sha256": "p", "observation_sha256": "o"},
        "source_terminal_audit": {"slurm_job_id": "39394", "budget_closed": True,
            "slurm": {"state": "FAILED"}, "unused_budget_reusable": False,
            "last_accepted_checkpoint": {"batch_index": 10, "sha256": "s"}},
        "source_run_audit": {"source_summary_sha256": "a" * 64,
            "status": "stopped_at_rpt_failure", "accepted_batches": 11,
            "accepted_records": [{"batch_index": 10, "accepted": True}]},
        "source_checkpoint_read_audit": {"kind": "last_accepted39394_batch10_checkpoint_read_audit",
            "source_summary_sha256": "a" * 64, "source_manifest_sha256": "m",
            "source_state_sha256": "s", "source_metadata": {"source_batch_index": 10},
            "new_model_constructions_or_equation_evaluations": 0,
            "new_integration_or_IC_solves": 0, "failing_batch11_state_accepted": False},
        "input_sha256": {"failure_context": "a" * 64, "corrected_trial": "b" * 64,
                         "source_summary": "a" * 64, "source_manifest": "m"},
        "failure_context": {"native_corrected_trial": {"trial_time": 2929.809829525303}},
        "corrected_trial": {},
        "trial_capture_audit": {},
    }
    calls = []
    monkeypatch.setattr(module, "rebuild_boundary_and_handoff", lambda record: (
        calls.append(record) or (object(), {"target_fraction": 0.7})
    ), raising=False)
    with pytest.raises(ValueError, match="handoff|boundary"):
        module._validate_negative_current_trial_records(data)
    assert calls == [data["source_summary"]["attempts"][0]["cycles"][0]]


def _qualified_negative_current_trial_source_data():
    from types import SimpleNamespace

    next_handoff = {
        "source_fraction": module.NEGATIVE_CURRENT_TRIAL_METADATA["expected_source_fraction"],
        "target_fraction": module.NEGATIVE_CURRENT_TRIAL_METADATA["expected_target_fraction"],
        "source_liquid_lithium_mol": module.NEGATIVE_CURRENT_TRIAL_METADATA["expected_liquid_lithium_mol"],
        "target_liquid_lithium_mol": module.NEGATIVE_CURRENT_TRIAL_METADATA["expected_liquid_lithium_mol"],
        "target_pore_volume_m3": module.NEGATIVE_CURRENT_TRIAL_METADATA["expected_target_pore_volume_m3"],
        "target_solid_lithium": {"negative_particles_mol": 0.1},
    }
    y = [float(index) for index in range(180)]
    yp = [float(index) / 2 for index in range(180)]
    trial = {
        "status": "captured", "qualified": True, "capture_status": "captured",
        "kind": "idas_lte_corrected_trial", "schema_version": 1,
        "solve_call_id": 1189, "captured_solve_call_id": 1189,
        "native_terminal_flag": 0, "terminal_flag": 0, "solution_flag": -3,
        "terminal_error_test_failure": False, "state_count": 180,
        "trial_time": module.NEGATIVE_CURRENT_TRIAL_METADATA["expected_trial_time_s"],
        "trial_y": y, "trial_yp": yp,
        "source_semantics": "nls_converged_lte_rejected_corrected_trial",
        "physical_acceptance_checked": False,
    }
    source_record = {
        "handoff": {"source_fraction": 1.0, "target_fraction": 0.9},
        "batch": {"batch_index": 10}, "accepted_for_continuation": True,
        "boundary_update": {"accepted": True},
    }
    diagnostic_record = {
        "handoff": next_handoff,
        "accepted_for_continuation": False,
        "batch": {"batch_index": 11, "steps": [
            {"phase": "charge"}, {"phase": "rest1"}, {"phase": "pulse"},
            {"phase": "rpt100_0p5c_soc_10_rest2"},
        ]},
        "forward": {
            "domain_initialisation": {
                "solver_executed": False,
                "fraction_before": next_handoff["source_fraction"],
                "fraction_after": next_handoff["target_fraction"],
                "liquid_lithium_after_mol": next_handoff["target_liquid_lithium_mol"],
                "required_inputs": {
                    "Joule MJ1 accessible electrode domain fraction": next_handoff["target_fraction"],
                },
            },
            "step_results": [{}, {}, {"end_time_s": 2015.323380668337}, {
                "phase": "rpt100_0p5c_soc_10_rest2",
                "actual_termination": "solver_error", "end_time_s": None,
            }],
        },
    }
    failure_context = {"native_corrected_trial": trial}
    corrected_trial = {key: trial[key] for key in (
        "kind", "capture_status", "schema_version", "solve_call_id", "captured_solve_call_id",
        "terminal_flag", "state_count", "trial_time", "trial_y", "trial_yp",
    )}
    return {
        "diagnostic_summary": {"status": "stopped_at_rpt_batch_failure", "attempts": [{
            "case": "positive_current_candidate", "cycles": [diagnostic_record],
        }]},
        "diagnostic_manifest": {"slurm_job_id": "39486", "posterior_sha256": "p",
                                "observation_sha256": "o"},
        "diagnostic_terminal_audit": {"slurm_job_id": "39486", "budget_closed": True,
            "slurm": {"state": "FAILED"}, "unused_budget_reusable": False},
        "source_summary": {"status": "stopped_at_rpt_failure", "attempts": [{
            "case": "positive_current_candidate", "cycles": [source_record],
        }]},
        "source_manifest": {"slurm_job_id": "39394", "posterior_sha256": "p",
                             "observation_sha256": "o"},
        "source_terminal_audit": {"slurm_job_id": "39394", "budget_closed": True,
            "slurm": {"state": "FAILED"}, "unused_budget_reusable": False,
            "last_accepted_checkpoint": {"batch_index": 10, "sha256": "s"}},
        "source_run_audit": {"source_summary_sha256": "a" * 64,
            "status": "stopped_at_rpt_failure", "accepted_batches": 11,
            "accepted_records": [{"batch_index": 10, "accepted": True}]},
        "source_checkpoint_read_audit": {"kind": "last_accepted39394_batch10_checkpoint_read_audit",
            "source_summary_sha256": "a" * 64, "source_manifest_sha256": "m",
            "source_state_sha256": "s", "source_metadata": {"source_batch_index": 10},
            "new_model_constructions_or_equation_evaluations": 0,
            "new_integration_or_IC_solves": 0, "failing_batch11_state_accepted": False},
        "failure_context": failure_context,
        "corrected_trial": corrected_trial,
        "trial_capture_audit": {
            "kind": "same_call_corrected_trial_metadata_and_array_audit",
            "same_call_id": 1189, "state_count": 180, "all_call_ids_match": True,
            "same_trial_metadata_match": True, "raw_and_normalized_trial_vectors_equal": True,
            "raw_trial_sha256": "b" * 64, "source_context_sha256": "a" * 64,
            "trial_semantics": trial["source_semantics"], "trial_time": trial["trial_time"],
            "rows": {"y": {"trial_count": 180}, "yp": {"trial_count": 180}},
        },
        "input_sha256": {"failure_context": "a" * 64, "corrected_trial": "b" * 64,
                         "source_summary": "a" * 64, "source_manifest": "m"},
        "source_record": source_record,
        "diagnostic_record": diagnostic_record,
        "expected_next_handoff": next_handoff,
        "expected_boundary": SimpleNamespace(accessible_fraction=next_handoff["target_fraction"]),
    }


def test_negative_current_trial_preflight_uses_batch10_boundary_update_for_next_handoff(monkeypatch):
    data = _qualified_negative_current_trial_source_data()
    calls = []
    monkeypatch.setattr(module, "rebuild_boundary_and_handoff", lambda record: (
        calls.append(record) or (data["expected_boundary"], data["expected_next_handoff"])
    ))
    validated = module._validate_negative_current_trial_records(data)
    assert calls == [data["source_record"]]
    assert validated["handoff"] is data["expected_next_handoff"]
    assert validated["step_start_time_s"] == 2015.323380668337
    assert validated["trial_time_s"] == 2929.809829525303
    assert validated["step_start_time_s"] != validated["trial_time_s"]


def test_negative_current_trial_preflight_rejects_wrong_source_batch_and_trial_mismatch(monkeypatch):
    data = _qualified_negative_current_trial_source_data()
    data["source_summary"]["attempts"][0]["cycles"][0]["batch"]["batch_index"] = 9
    with pytest.raises(ValueError, match="batch10"):
        module._validate_negative_current_trial_records(data)

    data = _qualified_negative_current_trial_source_data()
    data["corrected_trial"]["trial_time"] += 1.0
    monkeypatch.setattr(module, "rebuild_boundary_and_handoff", lambda record: (
        None, data["expected_next_handoff"]
    ))
    with pytest.raises(ValueError, match="raw corrected trial"):
        module._validate_negative_current_trial_records(data)


def test_negative_current_trial_reconstruction_uses_rest2_start_not_trial_time(monkeypatch):
    from types import SimpleNamespace

    data = {
        "diagnostic_record": {
            "batch": {"steps": [{"phase": "cc"}, {"phase": "rest1"},
                                  {"phase": "pulse"}, {"phase": "rest2"}]},
            "forward": {"step_results": [{}, {}, {"end_time_s": 2015.323380668337}]},
        },
        "handoff": SimpleNamespace(target_fraction=0.9),
        "step_start_time_s": 2015.323380668337,
        "trial_time_s": 2929.809829525303,
        "base_pilot_config": {"seven_d_log10": [-18.0] * 7},
        "accessible_domain_contract": {"amount_tolerance_mol": 2e-9, "volume_tolerance_m3": 1e-11},
    }
    seen = {}

    class FakeSimulation:
        _experiment_uses_unified_model = False
        _experiment_step_indices = []
        steps_to_built_models = {}

        def __init__(self):
            self.experiment = SimpleNamespace(steps=["cc", "rest1", "pulse", "rest2"])

        def build_for_experiment(self, *, inputs):
            seen["domain_inputs"] = inputs

        def _build_experiment_step_inputs(self, inputs, step, start_time, index, **kwargs):
            seen.update(step=step, start_time=start_time)
            return {**inputs, "start time": start_time}

        def _get_built_experiment_model(self, step):
            seen["selected_step"] = step
            return object()

    class FakeRunner:
        def __init__(self, **kwargs):
            seen["runner_kwargs"] = kwargs

        def _simulation(self, key, steps):
            seen["steps"] = steps
            return FakeSimulation()

    monkeypatch.setattr(module, "_negative_current_trial_parameter_values",
                        lambda data: (SimpleNamespace(parameter_values="pv", draw_index=942), {
                            "max_step_duration": "48 hours", "var_pts": {"x_n": 5},
                            "rtol": 1e-7, "atol": 1e-12,
                        }, {"posterior_sha256": "p", "observation_sha256": "o"}), raising=False)
    monkeypatch.setattr(module, "_negative_current_trial_runtime_factory", lambda: (
        SimpleNamespace(CasadiSolver=lambda **kwargs: SimpleNamespace(step=lambda: None)),
        FakeRunner,
        "domain fraction",
    ), raising=False)
    result = module._reconstruct_negative_current_trial(data, None, None)
    assert seen["start_time"] == 2015.323380668337
    assert seen["start_time"] != 2929.809829525303
    assert seen["selected_step"] == "rest2"
    assert result[1]["start time"] == 2015.323380668337
    assert result[2]["corrected_trial_time_s"] == 2929.809829525303


def test_negative_current_trial_parser_is_additive_and_legacy_positive_mode_unchanged():
    parser_args = module.main
    assert callable(parser_args)
    assert "--positive-current-audit" in module.main.__code__.co_consts
    assert "--negative-current-trial-audit" in module.main.__code__.co_consts


@pytest.mark.parametrize("failure_kind", ["wrong_partition", "metadata_drift", "metadata_hole"])
def test_negative_current_trial_model_gate_stops_before_g_audit(tmp_path, monkeypatch, failure_kind):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import copy

    root = _negative_current_trial_contract()
    audit = root["positive_current_candidate"]["corrected_trial_observer"]["current_closure_audit"]
    audit.update(
        method_approved=True,
        method_authorization={"source": "mock approval", "scope": "test only"},
        execution_approved=True,
        authorization={"source": "mock budget", "scope": "one synthetic model only"},
    )
    path = tmp_path / "approved.json"
    path.write_text(json.dumps(root))
    output = tmp_path / "audit"
    captured_y_slices = _negative_current_trial_y_slices()
    actual_y_slices = copy.deepcopy(captured_y_slices)
    if failure_kind == "metadata_drift":
        actual_y_slices[0]["name"] = "different source variable"
    elif failure_kind == "metadata_hole":
        captured_y_slices[0]["slices"][0]["stop"] = 118
        actual_y_slices = copy.deepcopy(captured_y_slices)
    context = {"model": {
        "state_count": 180,
        "y_slices_truncated": False,
        "y_slices": copy.deepcopy(captured_y_slices),
    }}
    if failure_kind == "wrong_partition":
        model = SimpleNamespace(
            is_discretised=True, len_rhs=151, len_alg=29, len_rhs_and_alg=180,
        )
    else:
        model = _negative_current_trial_gate_model(actual_y_slices)
        _install_negative_current_trial_model_metadata(monkeypatch)
    monkeypatch.setattr(module, "_require_compute_job", lambda: None)
    monkeypatch.setenv("SLURM_JOB_ID", "40501")
    monkeypatch.setenv("SLURMD_NODENAME", "c10")
    monkeypatch.setattr(module.metadata, "version", lambda name: module.NEGATIVE_CURRENT_TRIAL_VERSIONS[name])
    monkeypatch.setattr(module, "_public_solver_package_provenance", lambda: {
        "package_file": "/mock/pp/site-packages/pybammsolvers/__init__.py",
        "idaklu_extension_file": "/mock/pp/site-packages/pybammsolvers/idaklu.so",
        "under_python_prefix": True, "isolated_private_native_build_activated": False,
        "private_runtime_imports": 0, "native_solver_calls": 0,
    })
    monkeypatch.setattr(module, "_preflight_negative_current_trial_sources", lambda *a, **k: {
        "failure_context": context, "input_sha256": {"failure_context": "a" * 64,
        "corrected_trial": "b" * 64}, "audit_source_sha256": {},
        "step_start_time_s": 2015.323380668337, "trial_time_s": 2929.809829525303,
    })
    monkeypatch.setattr(module, "corrected_spatial_averages", nullcontext)
    monkeypatch.setattr(module, "_reconstruct_negative_current_trial",
                        lambda *a: (model, {"start time": 2015.323380668337}, {}))
    monkeypatch.setattr(module, "_audit_negative_current_trial",
                        lambda **k: pytest.fail("g audit called before 152/28 model gate"))
    assert module.main([
        "--config", str(path), "--output-dir", str(output), "--negative-current-trial-audit",
    ]) == 1
    summary = json.loads((output / "summary.json").read_text())
    manifest = json.loads((output / "source_manifest.json").read_text())
    assert summary["reconstruction_attempts"] == 1
    assert summary["selected_step_evaluations"] == 0
    if failure_kind == "wrong_partition":
        assert "152 differential + 28 algebraic" in summary["failure_message"]
    elif failure_kind == "metadata_drift":
        assert "order, ranges, scale or reference differs" in summary["failure_message"]
    else:
        assert "do not cover all 180 states" in summary["failure_message"]
    assert manifest["scope_limits"]["selected_step_evaluations"] == 1
    assert manifest["actual_budget_counters"] == {
        "reconstruction_attempts": 1,
        "selected_step_evaluations": 0,
    }
    assert manifest["execution_status"] == "audit_failed"


@pytest.mark.parametrize(("status", "selected_step_evaluations"), [
    ("audit_completed", 1),
    ("audit_failed", 0),
])
def test_negative_current_trial_manifest_sync_distinguishes_limit_from_actual(
    tmp_path, status, selected_step_evaluations,
):
    output = tmp_path / "audit"
    output.mkdir()
    manifest_path = output / "source_manifest.json"
    manifest_path.write_text(json.dumps({
        "scope_limits": {"selected_step_evaluations": 1},
        "actual_budget_counters": {"reconstruction_attempts": 0,
                                    "selected_step_evaluations": 0},
        "execution_status": "initializing",
    }))
    summary = {
        "status": status,
        "reconstruction_attempts": 1,
        "selected_step_evaluations": selected_step_evaluations,
    }

    module._sync_negative_current_trial_manifest(output, summary)

    manifest = json.loads(manifest_path.read_text())
    assert manifest["scope_limits"]["selected_step_evaluations"] == 1
    assert manifest["actual_budget_counters"] == {
        "reconstruction_attempts": 1,
        "selected_step_evaluations": selected_step_evaluations,
    }
    assert manifest["execution_status"] == status
