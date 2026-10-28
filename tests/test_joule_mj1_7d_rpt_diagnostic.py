"""One-batch diagnostic execution gates, with no DFN calls."""

import json
from contextlib import nullcontext
import os
from pathlib import Path
import sys
from types import SimpleNamespace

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


def idaklu_derivative_context_contract():
    c = json.loads((module.PROJECT_ROOT
        / "configs/joule_mj1_7d_rpt_derivative_context.json").read_text())
    c.update(execution_approved=False, execution_authorization=None, budget_consumed=False)
    return c


def idaklu_ocp_probe_contract():
    base_path = "configs/joule_mj1_7d_rpt_derivative_context.json"
    output = "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/dfn_expression_audit/ocp_candidate"
    c = {
        "purpose": "cell_1_nominal_rpt_batch_ocp_probe",
        "base_derivative_context_contract": base_path,
        "reference_ocp_static_contract": "configs/joule_mj1_7d_ocp_expression.json",
        "reference_ocp_static_report": f"{output}/ocp_expression_candidate_audit.json",
        "reference_ocp_static_terminal_audit": f"{output}/terminal_audit.json",
        "current_probe_source_sha256": module._sha256(Path(module.__file__).resolve()),
        "baseline_rpt_batch_attempts": 0,
        "candidate_rpt_batch_attempts": 1,
        "constant_ocp_evaluation": "original",
        "state_dependent_ocp_evaluation": "stable_equivalent_candidate",
        "source_matched": False,
        "resource_scope": {
            "partition": "CPUcompute", "cpus_per_task": 4,
            "job_time_limit": "24:00:00", "requeue": False,
        },
        "execution_approved": False,
        "execution_authorization": None,
        "budget_consumed": False,
    }
    for key, relative in (
        ("base_derivative_context_contract", base_path),
        ("reference_ocp_static_contract", c["reference_ocp_static_contract"]),
        ("reference_ocp_static_report", c["reference_ocp_static_report"]),
        ("reference_ocp_static_terminal_audit", c["reference_ocp_static_terminal_audit"]),
    ):
        c[key + "_sha256"] = module._sha256(module.PROJECT_ROOT / relative)
    return c


def nonlinear_probe_contract():
    c = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_rpt_nonlinear_probe.json").read_text())
    c.update(
        execution_approved=True,
        execution_authorization={"source": "test-only human authorization", "scope": "one synthetic call"},
        budget_consumed=False,
    )
    return c


def native_error_test_contract(*, approved=True):
    c = json.loads((module.PROJECT_ROOT
        / "configs/joule_mj1_7d_native_error_test.json").read_text())
    capture = c["rpt_capture"]
    capture["execution_approved"] = approved
    capture["budget_consumed"] = False
    capture["authorization"] = ({
        "source": "test-only authorization", "scope": "mock environment preparation only",
    } if approved else None)
    capture["diagnostic_source_sha256"] = module._sha256(Path(module.__file__).resolve())
    capture["slurm_source_sha256"] = module._sha256(
        module.PROJECT_ROOT / "slurm/joule_mj1_7d_rpt_diagnostic.sbatch")
    return c


def positive_current_probe_contract(*, approved=True):
    c = native_error_test_contract(approved=False)
    probe = c["positive_current_candidate"]["rpt_probe"]
    probe["execution_approved"] = approved
    probe["authorization"] = ({
        "source": "test-only separate execution authorization",
        "scope": "one synthetic positive-current batch; no numerical solver",
    } if approved else None)
    probe["budget_consumed"] = False
    probe["base_derivative_context_contract_sha256"] = module._sha256(
        module.PROJECT_ROOT / probe["base_derivative_context_contract"])
    for key in module.POSITIVE_CURRENT_PROBE_STATIC_INPUTS:
        probe[f"{key}_sha256"] = module._sha256(module.PROJECT_ROOT / probe[key])
    probe["source_sha256"] = {
        relative: module._sha256(module.PROJECT_ROOT / relative)
        for relative in module.POSITIVE_CURRENT_PROBE_SOURCE_FILES
    }
    return c


def _write_native_error_contract(tmp_path, c):
    path = tmp_path / "native_error_test.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    return path


def _nonlinear_input_paths(c):
    return {
        **module.INPUTS,
        "reference_idaklu_manifest": c["reference_idaklu_manifest"],
        "reference_terminal_audit": c["reference_terminal_audit"],
        "static_equation_audit": c["static_equation_audit"],
    }


def _write_nonlinear_input_fixture(tmp_path, c, payload_changes=None):
    import hashlib

    payload_changes = payload_changes or {}
    for key, relative in _nonlinear_input_paths(c).items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if key == "source_state":
            path.symlink_to((module.PROJECT_ROOT / relative).resolve())
            continue
        if key not in payload_changes:
            payload = (module.PROJECT_ROOT / relative).read_bytes()
        else:
            payload = json.dumps(payload_changes[key]).encode()
        path.write_bytes(payload)
        c[f"{key}_sha256"] = hashlib.sha256(payload).hexdigest()
    return c


def _synthetic_pybamm(reference_options, *, root_method="CasadiAlgebraicSolver", root_tol=1e-6,
                      default_options=None):
    from types import SimpleNamespace

    calls = []

    class RootMethod:
        pass

    RootMethod.__name__ = root_method

    class IDAKLUSolver:
        def __init__(self, **kwargs):
            calls.append(kwargs.copy())
            options = kwargs.get("options")
            self.options = (default_options if default_options is not None else reference_options).copy()
            if options:
                self.options.update(options)
            self.rtol = kwargs["rtol"]
            self.atol = kwargs["atol"]
            self.root_method = RootMethod()
            self.root_tol = root_tol

    return SimpleNamespace(IDAKLUSolver=IDAKLUSolver), calls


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


def test_idaklu_derivative_context_purpose_is_registered_without_execution():
    c = idaklu_derivative_context_contract()
    module._validate_contract(c)
    assert c["execution_approved"] is False
    assert c["execution_authorization"] is None
    assert c["budget_consumed"] is False
    assert c["capture_idaklu_failure_context"] is True
    assert c["derivative_context_scope"]["maximum_state_count"] == 512
    assert c["resource_scope"] == {
        "partition": "CPUcompute", "cpus_per_task": 4,
        "job_time_limit": "24:00:00", "requeue": False,
    }
    assert c["reference_idaklu_terminal_audit_sha256"]
    assert c["reference_expression_terminal_audit_sha256"]


def test_idaklu_derivative_context_consumed_budget_is_refused():
    c = idaklu_derivative_context_contract()
    c["budget_consumed"] = {"slurm_job_id": "synthetic", "unused_steps_reusable": False}
    with pytest.raises(ValueError, match="budget is consumed"):
        module._validate_contract(c)


@pytest.mark.parametrize("key,value", [
    ("capture_idaklu_failure_context", False),
    ("diagnostic_instrumentation", "observe_newton_iterate"),
    ("derivative_context_scope", {"maximum_state_count": 4096}),
    ("maximum_rpt_batch_attempts", 2),
    ("maximum_rpt_step_attempts", 5),
    ("maximum_rpt_protocol_attempts", 1),
    ("maximum_m_cycle_attempts", 1),
    ("retry_failed_batches", True),
    ("time_vector_repair_authorized", True),
    ("posterior_training_authorized", True),
])
def test_idaklu_derivative_context_scope_cannot_expand(key, value):
    c = idaklu_derivative_context_contract()
    c[key] = value
    with pytest.raises(ValueError):
        module._validate_contract(c)


def test_unapproved_idaklu_derivative_context_refuses_before_runtime_inputs_or_output(
    tmp_path, monkeypatch,
):
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(idaklu_derivative_context_contract()), encoding="utf-8")
    monkeypatch.setattr(module, "_runtime_versions", lambda: pytest.fail("probed runtime before approval"))
    monkeypatch.setattr(module, "_load_inputs", lambda config: pytest.fail("loaded inputs before approval"))
    monkeypatch.setattr(module, "load_coupled_checkpoint", lambda **kwargs: pytest.fail("unpickled before approval"))
    monkeypatch.setattr(module, "_candidate", lambda *a, **k: pytest.fail("built candidate before approval"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="execution_approved"):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


def test_idaklu_derivative_context_loads_hash_bound_native_and_static_audits():
    c = idaklu_derivative_context_contract()
    module._validate_contract(c)
    assert module._load_inputs(c)


def test_idaklu_derivative_context_rejects_reference_terminal_audit_sha_drift():
    c = idaklu_derivative_context_contract()
    c["reference_expression_terminal_audit_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="input SHA differs: reference_expression_terminal_audit"):
        module._load_inputs(c)


def test_idaklu_derivative_context_rejects_nonqualifying_reference_audits():
    c = idaklu_derivative_context_contract()
    native_audit = json.loads((module.PROJECT_ROOT / c["reference_idaklu_terminal_audit"]).read_text())
    expression_audit = json.loads(
        (module.PROJECT_ROOT / c["reference_expression_terminal_audit"]).read_text()
    )
    loaded = {
        "reference_idaklu_terminal_audit": native_audit,
        "reference_expression_terminal_audit": expression_audit,
    }
    module._validate_idaklu_derivative_context_evidence(loaded)

    native_audit["native_failure_snapshot"]["returned_yp_elements"] = 0
    with pytest.raises(ValueError, match="closed 39150 native failure"):
        module._validate_idaklu_derivative_context_evidence(loaded)

    native_audit["native_failure_snapshot"]["returned_yp_elements"] = 559039845
    expression_audit["qualifications"]["root_cause_proven"] = True
    with pytest.raises(ValueError, match="closed 39155 static audit"):
        module._validate_idaklu_derivative_context_evidence(loaded)


def test_native_error_test_unapproved_refuses_before_artifact_or_runtime_checks(
    tmp_path, monkeypatch,
):
    path = _write_native_error_contract(tmp_path, native_error_test_contract(approved=False))
    monkeypatch.setattr(module, "_sha256", lambda *a, **k: pytest.fail("checked artifacts before approval"))
    monkeypatch.setattr(module, "_runtime_versions", lambda: pytest.fail("probed runtime before approval"))
    monkeypatch.setattr(module, "_load_inputs", lambda config: pytest.fail("loaded base inputs before approval"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="execution_approved"):
        module.main(["--config", str(path), "--output-dir", str(output), "--native-error-test"])
    assert not output.exists()


def test_native_error_test_consumed_budget_refuses_before_artifact_checks(tmp_path, monkeypatch):
    c = native_error_test_contract()
    c["rpt_capture"]["budget_consumed"] = {"slurm_job_id": "test", "unused_steps_reusable": False}
    path = _write_native_error_contract(tmp_path, c)
    monkeypatch.setattr(module, "_sha256", lambda *a, **k: pytest.fail("checked artifacts after closure"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="budget is consumed"):
        module.main(["--config", str(path), "--output-dir", str(output), "--native-error-test"])
    assert not output.exists()


def test_native_error_test_extension_sha_drift_refuses_before_reexec(tmp_path, monkeypatch):
    c = native_error_test_contract()
    c["rpt_capture"]["extension_sha256"] = "0" * 64
    path = _write_native_error_contract(tmp_path, c)
    monkeypatch.setattr(module, "_require_compute_job", lambda: None)
    monkeypatch.setattr(module.os, "execve", lambda *a, **k: pytest.fail("re-executed after SHA drift"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="extension SHA differs"):
        module.main(["--config", str(path), "--output-dir", str(output), "--native-error-test"])
    assert not output.exists()


def test_native_error_test_reexec_sets_candidate_environment_once(tmp_path, monkeypatch):
    c = native_error_test_contract()
    capture = c["rpt_capture"]
    path = _write_native_error_contract(tmp_path, c)
    captured = {}
    effective = idaklu_derivative_context_contract()
    effective.update(
        execution_approved=True,
        execution_authorization=capture["authorization"],
        budget_consumed=False,
    )
    module._validate_contract(effective)
    import_check = json.loads((module.PROJECT_ROOT / capture["import_check"]).read_text())
    evidence = {"build_manifest_sha256": capture["build_manifest_sha256"]}

    class ExecveCalled(Exception):
        pass

    def fake_execve(executable, argv, env):
        captured.update(executable=executable, argv=argv, env=env)
        raise ExecveCalled

    monkeypatch.setattr(module, "_require_compute_job", lambda: None)
    monkeypatch.setenv("SLURMD_NODENAME", "c10")
    monkeypatch.setattr(module, "_runtime_versions", lambda: pytest.fail("continued before re-exec"))
    monkeypatch.setattr(module, "_native_error_test_config",
        lambda _: (effective, capture, evidence, import_check))
    monkeypatch.setattr(module.os, "execve", fake_execve)
    monkeypatch.setenv("LD_DEBUG", "bindings")
    output = tmp_path / "not_created"
    with pytest.raises(ExecveCalled):
        module.main(["--config", str(path), "--output-dir", str(output), "--native-error-test"])

    import_check = json.loads((module.PROJECT_ROOT / c["rpt_capture"]["import_check"]).read_text())
    assert captured["executable"] == import_check["python_executable"]
    assert captured["env"]["PYBAMMSOLVERS_CAPTURE_IDAS_ERROR_TEST"] == "1"
    assert captured["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
    assert "LD_DEBUG" not in captured["env"]
    expected_pythonpath = [
        str(module.PROJECT_ROOT / c["rpt_capture"]["native_build_root"] / "python"),
        str(module.PROJECT_ROOT / "src"), str(module.PROJECT_ROOT),
    ]
    assert captured["env"]["PYTHONPATH"].split(":") == expected_pythonpath
    assert captured["env"]["LD_LIBRARY_PATH"] == import_check["environment"]["LD_LIBRARY_PATH"]
    assert captured["argv"][1:5] == ["-B", "-u", "-X", "faulthandler"]
    assert "--native-error-test" in captured["argv"]
    assert not output.exists()


def test_native_error_test_node_dependency_keeps_build_identity(tmp_path):
    import hashlib

    private = tmp_path / "private.so"
    private.write_bytes(b"private library")
    cpp = tmp_path / "node_cpp.so"
    cpp.write_bytes(b"node cpp library")
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    reference = {"path": "/usr/lib64/libstdc++.so.6.0.28", "sha256": "a" * 64}
    manifest = {"dependency_libraries": [
        {"path": str(private), "sha256": digest(private)}, reference,
    ]}
    capture = {"system_cpp_dependency": {
        "build_path": reference["path"], "build_sha256": reference["sha256"],
        "path": str(cpp), "sha256": digest(cpp),
    }}
    rows = module._native_error_test_dependencies(manifest, capture)
    assert rows[0] == manifest["dependency_libraries"][0]
    assert rows[1]["path"] == str(cpp)
    assert rows[1]["build_reference"] == reference
    private.write_bytes(b"changed private library")
    with pytest.raises(ValueError, match="dependency SHA differs"):
        module._native_error_test_dependencies(manifest, capture)


def test_native_error_test_node_dependency_rejects_changed_build_reference(tmp_path):
    capture = {"system_cpp_dependency": {
        "build_path": "/usr/lib64/libstdc++.so.6.0.28", "build_sha256": "a" * 64,
        "path": str(tmp_path / "unused.so"), "sha256": "b" * 64,
    }}
    manifest = {"dependency_libraries": [
        {"path": capture["system_cpp_dependency"]["build_path"], "sha256": "c" * 64},
    ]}
    with pytest.raises(ValueError, match=r"build C\+\+ dependency"):
        module._native_error_test_dependencies(manifest, capture)


def test_native_error_test_wrong_node_refuses_before_activation(tmp_path, monkeypatch):
    capture = native_error_test_contract()["rpt_capture"]
    monkeypatch.setattr(module, "_native_error_test_config",
        lambda _: ({}, capture, {}, {}))
    monkeypatch.setattr(module, "_require_compute_job", lambda: None)
    monkeypatch.setattr(module, "_activate_native_error_test_runtime",
        lambda *args: pytest.fail("activated outside the approved node"))
    monkeypatch.setenv("SLURMD_NODENAME", "c4")
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="approved c10 node"):
        module.main(["--config", "unused.json", "--output-dir", str(output),
            "--native-error-test"])
    assert not output.exists()


def test_native_nls_unapproved_refuses_before_build_manifest_or_runtime(tmp_path, monkeypatch):
    proposal = json.loads((module.PROJECT_ROOT
        / "configs/joule_mj1_7d_native_error_test.json").read_text())
    proposal["nonlinear_diagnostic"].update(
        execution_approved=False, authorization=None, budget_consumed=False)
    config = tmp_path / "unapproved.json"
    config.write_text(json.dumps(proposal))
    monkeypatch.setattr(module, "_runtime_versions", lambda: pytest.fail("runtime before approval"))
    monkeypatch.setattr(module.os, "execve", lambda *args: pytest.fail("exec before approval"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="execution_approved"):
        module.main(["--config", str(config), "--output-dir", str(output),
            "--native-nls-diagnostic", "--idas-build-manifest", str(tmp_path / "missing.json"),
            "--native-log", str(tmp_path / "missing.err")])
    assert not output.exists()


def test_native_nls_record_uses_original_failure_call_identity(tmp_path):
    payload = {"schema_version": 1, "kind": "idas_nls_failure", "solve_call_id": 7,
        "terminal_flag": -4, "raw_nflag": 901, "tn": 3.0, "h": 1e-70,
        "order": 1, "cj": 1e70, "state_count": 1, "capture_status": "captured",
        "predictor_y": [2.0], "predictor_yp": [0.0], "correction": [1e-14],
        "nonfinite_counts": {k: 0 for k in (
            "tn", "h", "cj", "predictor_y", "predictor_yp", "correction")}}
    log = tmp_path / "capture.err"
    log.write_text("BETABATTERY_IDAS_NLS_FAILURE " + json.dumps(payload) + "\n")
    context = {"native_error_test": {"solve_call_id": 7, "native_terminal_flag": -4},
        "model": {"state_count": 1}}
    result = module._native_nls_failure_record(log, context)
    assert result["status"] == "captured"
    assert result["raw_nflag"] == 901
    assert result["failed_Newton_state_claimed"] is False
    context["native_error_test"]["solve_call_id"] = 8
    assert module._native_nls_failure_record(log, context)["status"] == "identity_mismatch"


def test_native_nls_missing_failure_identity_is_not_guessed(tmp_path):
    result = module._native_nls_failure_record(tmp_path / "missing.err", {})
    assert result["status"] == "unavailable"
    assert result["reason"] == "native_call_identity_unavailable"


def test_native_nls_runtime_mapping_requires_new_and_reused_libraries(tmp_path, monkeypatch):
    import hashlib

    new = tmp_path / "new_idas.so"
    new.write_bytes(b"new IDAS")
    old = tmp_path / "original_core.so"
    old.write_bytes(b"original core")
    provenance = {"new_idas_library": {"path": str(new),
        "sha256": hashlib.sha256(new.read_bytes()).hexdigest()},
        "reused_private_libraries": [str(old)]}
    original_read = Path.read_text

    def read(path, *args, **kwargs):
        if path == Path("/proc/self/maps"):
            return f"0 0 0 0 0 {new}\n0 0 0 0 0 {old}\n"
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    assert module._native_nls_runtime_mapping(provenance)["new_idas_observed"] is True
    provenance["reused_private_libraries"] = [str(tmp_path / "not_mapped.so")]
    with pytest.raises(ValueError, match="reused private"):
        module._native_nls_runtime_mapping(provenance)


@pytest.mark.parametrize("changed", [None, "status", "slurm_job_id", "contract_sha256", "additional_sundials_sources"])
def test_native_nls_build_handoff_preserves_closed_parent(tmp_path, monkeypatch, changed):
    from scripts import joule_mj1_native_error_test_build as builder

    config = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_native_error_test.json").read_text())
    method = config["nonlinear_diagnostic"]
    method.update(execution_approved=True, authorization={"source": "mock", "scope": "mock"},
        budget_consumed=False)
    for key in builder.NONLINEAR_SOURCE_SHA_PATHS:
        method[key] = "a" * 64
    method["base_build_manifest"] = "base.json"
    method["additional_sundials_sources"] = {
        path: {"base_sha256": "b" * 64, "patched_sha256": "c" * 64}
        for path in ("src/idas/idas_impl.h", "src/idas/idas_nls.c")
    }
    config["rpt_capture"]["native_build_root"] = "old_build"
    method["base_rpt_capture_sha256"] = builder._canonical_sha256(config["rpt_capture"])
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    library = tmp_path / "build/prefix/lib/libsundials_idas.so.6.3.0"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"qualified new IDAS")
    built = {"schema_version": 1, "purpose": method["purpose"],
        "status": "static_abi_and_import_verified", "contract_sha256": module._sha256(config_path),
        "subcontract_sha256": builder._canonical_sha256(method), "slurm_job_id": "55",
        **{key: method[key] for key in ("base_build_manifest_sha256", "base_rpt_capture_sha256",
            "base_terminal_audit_sha256")},
        "import_check": {"verified": True, "returncode": 0},
        "static_abi_audit": {"accepted": True},
        "patches": {"nonlinear_diagnostic_patch_sha256": method["patch_sha256"]},
        "sundials_c": {"patched_sha256": method["patched_sundials_c_sha256"]},
        "qualification": {"solver_api_called": False},
        "additional_sundials_sources": method["additional_sundials_sources"],
        "new_idas_library": {"path": str(library), "sha256": module._sha256(library),
            "soname": "libsundials_idas.so.6"}}
    if changed:
        built[changed] = "wrong"
    manifest = tmp_path / "build/build_manifest.json"
    manifest.write_text(json.dumps(built))
    (tmp_path / "base.json").write_text(json.dumps({"dependency_libraries": [
        {"path": str(tmp_path / "old_build/prefix/lib/libsundials_core.so.7")},
        {"path": str(tmp_path / "old_build/prefix/lib/libsundials_idas.so.6.3.0")}]}))
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("SLURM_JOB_ID", "55")
    monkeypatch.setattr(builder, "_nonlinear_diagnostic_inputs", lambda *args, **kwargs: {})
    overlays = []

    def base_inputs(value):
        overlays.append(value["rpt_capture"])
        return {}, value["rpt_capture"], {}, {"environment": {"LD_LIBRARY_PATH": "/old"}}

    monkeypatch.setattr(module, "_native_error_test_inputs", base_inputs)
    if changed:
        with pytest.raises(ValueError, match="native NLS build"):
            module._native_nls_diagnostic_config(config_path, manifest)
        assert overlays == []
    else:
        _, _, _, importer, provenance = module._native_nls_diagnostic_config(config_path, manifest)
        assert overlays[0]["budget_consumed"] is False
        assert overlays[0]["execution_approved"] is True
        assert overlays[0]["authorization"] == method["authorization"]
        assert importer["environment"]["LD_LIBRARY_PATH"] == str(library.parent) + ":/old"
        assert provenance["reused_private_libraries"] == [str(
            tmp_path / "old_build/prefix/lib/libsundials_core.so.7")]
    parent = json.loads(config_path.read_text())["rpt_capture"]
    assert parent["execution_approved"] is False
    assert parent["budget_consumed"]["slurm_job_id"] == "39303"


def test_native_error_test_runtime_accepts_only_the_bound_loaded_module(monkeypatch):
    from types import SimpleNamespace

    c = native_error_test_contract()
    capture = c["rpt_capture"]
    import_check = json.loads((module.PROJECT_ROOT / capture["import_check"]).read_text())
    env = module._native_error_test_environment(capture, import_check)
    monkeypatch.setenv(module.NATIVE_ERROR_TEST_REEXEC_ENV, capture["build_manifest_sha256"])
    for key in (
        "LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE",
        "PYBAMMSOLVERS_CAPTURE_IDAS_ERROR_TEST",
    ):
        monkeypatch.setenv(key, env[key])
    monkeypatch.delenv("LD_DEBUG", raising=False)
    package = (module.PROJECT_ROOT / capture["native_build_root"]
        / "python/pybammsolvers/__init__.py").resolve()
    extension = (module.PROJECT_ROOT / capture["native_build_root"] / capture["extension"]).resolve()
    fake = SimpleNamespace(
        __file__=str(package),
        __version__="0.6.0",
        idaklu=SimpleNamespace(
            __file__=str(extension),
            solution=SimpleNamespace(error_test_snapshot=None),
        ),
    )
    monkeypatch.setitem(sys.modules, "pybammsolvers", fake)
    loaded = module._activate_native_error_test_runtime(capture, import_check, [])
    assert loaded["package_file"] == str(package)
    assert loaded["extension_file"] == str(extension)
    assert loaded["extension_sha256"] == capture["extension_sha256"]
    assert loaded["error_test_snapshot_property"] is True
    assert loaded["ldd_dependency_sha_scope"].startswith("build-time")


def test_native_error_test_runtime_rejects_another_loaded_extension(monkeypatch):
    from types import SimpleNamespace

    c = native_error_test_contract()
    capture = c["rpt_capture"]
    import_check = json.loads((module.PROJECT_ROOT / capture["import_check"]).read_text())
    env = module._native_error_test_environment(capture, import_check)
    for key in (
        "LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE",
        "PYBAMMSOLVERS_CAPTURE_IDAS_ERROR_TEST",
    ):
        monkeypatch.setenv(key, env[key])
    monkeypatch.setenv(module.NATIVE_ERROR_TEST_REEXEC_ENV, capture["build_manifest_sha256"])
    monkeypatch.delenv("LD_DEBUG", raising=False)
    fake = SimpleNamespace(
        __file__="/installed/wheel/pybammsolvers/__init__.py",
        __version__="0.6.0",
        idaklu=SimpleNamespace(
            __file__="/installed/wheel/pybammsolvers/idaklu.so",
            solution=SimpleNamespace(error_test_snapshot=None),
        ),
    )
    monkeypatch.setitem(sys.modules, "pybammsolvers", fake)
    with pytest.raises(ValueError, match="loaded native error-test extension differs"):
        module._activate_native_error_test_runtime(capture, import_check, [])


def test_native_error_test_static_loader_does_not_require_legacy_cli_slurm_sha(monkeypatch):
    c = native_error_test_contract()
    c["rpt_capture"]["diagnostic_source_sha256"] = "0" * 64
    c["rpt_capture"]["slurm_source_sha256"] = "1" * 64
    monkeypatch.setattr(module, "_native_error_test_dependencies", lambda manifest, capture: [])

    base, capture, evidence, import_check = module._load_native_error_test_static_inputs(c)

    assert base["purpose"] == module.IDAKLU_DERIVATIVE_CONTEXT_PURPOSE
    assert capture is c["rpt_capture"]
    assert evidence["purpose"] == module.IDAKLU_NATIVE_ERROR_TEST_PURPOSE
    assert import_check["returncode"] == 0


@pytest.mark.parametrize("key", ["diagnostic_source_sha256", "slurm_source_sha256"])
def test_legacy_native_error_test_entry_still_rejects_changed_cli_slurm_sha(
    monkeypatch, key,
):
    c = native_error_test_contract()
    c["rpt_capture"][key] = "0" * 64
    monkeypatch.setattr(module, "_load_native_error_test_static_inputs",
        lambda contract: pytest.fail("loaded static artifacts before the legacy source SHA gate"))

    with pytest.raises(ValueError, match="native error-test source SHA differs"):
        module._native_error_test_inputs(c)


def test_slurm_native_error_test_mode_loads_mkl_and_isolates_by_job_id():
    script = (module.PROJECT_ROOT / "slurm/joule_mj1_7d_rpt_diagnostic.sbatch").read_text()
    assert "module load mkl/2020.4" in script
    assert 'OUTPUT_DIR="${OUTPUT_DIR}/${SLURM_JOB_ID}"' in script
    assert 'MODE_ARGS+=(--native-error-test)' in script
    assert ('if [[ "$MODE" == "native_error_test" || '
        '"$MODE" == "rpt_tail_native_error_test" || '
        '"$MODE" == "rpt_tail_corrected_trial" ]]') in script


def test_slurm_positive_current_probe_mode_uses_job_isolation_without_native_mkl():
    script = (module.PROJECT_ROOT / "slurm/joule_mj1_7d_rpt_diagnostic.sbatch").read_text()
    assert 'positive_current_probe)' in script
    assert 'MODE_ARGS+=(--positive-current-probe)' in script
    assert ('if [[ "$MODE" == "native_error_test" || '
        '"$MODE" == "rpt_tail_native_error_test" || '
        '"$MODE" == "rpt_tail_corrected_trial" ]]') in script
    assert 'OUTPUT_DIR="${OUTPUT_DIR}/${SLURM_JOB_ID}"' in script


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
    ("joule_mj1_7d_rpt_derivative_context.json", "39262"),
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
@pytest.mark.parametrize("capture_context", [False, True, "derivative"])
def test_idaklu_main_uses_one_registered_batch_and_keeps_failure_state_unpublished(
    tmp_path, monkeypatch, accepted, execution_error, publication_error, capture_context,
):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import numpy as np
    import sys

    c = (idaklu_derivative_context_contract() if capture_context == "derivative"
        else idaklu_context_contract() if capture_context else idaklu_contract())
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
                        "idaklu_failure_context": ({
                            "status": "captured",
                            "raw_solution": {
                                "y": {"last_state": {"raw_scaled_values": [1.0, 2.0]}},
                                "yp": {"last_state": {
                                    "sample_scope": "one_returned_last_time_row",
                                    "raw_scaled_values": [3.0, 4.0],
                                }},
                            },
                        } if capture_context == "derivative" else {
                            "status": "synthetic_snapshot", "accepted": False,
                        })}}}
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
    assert runner_kwargs[0].get("capture_idaklu_failure_context", False) is bool(capture_context)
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
        bool(capture_context) and not accepted and not execution_error and not publication_error)
    if capture_context == "derivative" and not accepted and not execution_error and not publication_error:
        saved_context = json.loads((output / "idaklu_failure_context.json").read_text())
        assert saved_context["raw_solution"]["y"]["last_state"]["raw_scaled_values"] == [1.0, 2.0]
        assert saved_context["raw_solution"]["yp"]["last_state"] == {
            "sample_scope": "one_returned_last_time_row", "raw_scaled_values": [3.0, 4.0]}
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


def test_nonlinear_probe_purpose_is_registered_with_one_fixed_override():
    c = nonlinear_probe_contract()
    module._validate_contract(c)
    assert c["scientific_method_approved"] is True
    assert c["execution_approved"] is True
    assert c["budget_consumed"] is False
    assert c["proposed_option_override"] == {"nonlinear_convergence_coefficient": 0.9}


@pytest.mark.parametrize("path,value", [
    (("proposed_option_override",), {"nonlinear_convergence_coefficient": 0.8}),
    (("proposed_option_override",), {"nonlinear_convergence_coefficient": 0.9,
        "nonlinear_convergence_coefficient_ic": 0.0033}),
    (("proposed_option_override",), {"max_num_steps": 100000}),
    (("scientific_method_approval", "scope"), "broader solver tuning and execution"),
    (("preserve_all_other_reference_options",), False),
    (("preserve_base_tolerances_and_mesh",), False),
    (("preserve_original_physical_and_inventory_gates",), False),
    (("accuracy_equivalence_claimed",), True),
    (("maximum_rpt_step_attempts",), 5),
    (("maximum_rpt_protocol_attempts",), 1),
    (("maximum_m_cycle_attempts",), 1),
    (("retry_failed_batches",), True),
    (("baseline_reexecution_authorized",), True),
    (("state_repair_authorized",), True),
    (("time_vector_repair_authorized",), True),
    (("budget_consumed",), {"rpt_batch_attempts": 1}),
])
def test_nonlinear_probe_contract_rejects_method_or_scope_drift(path, value):
    c = nonlinear_probe_contract()
    module._validate_contract(c)
    target = c
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        module._validate_contract(c)


@pytest.mark.parametrize("changes", [
    {"scientific_method_approved": False},
    {"scientific_method_approval": None},
    {"execution_approved": 1},
    {"execution_authorization": None},
])
def test_nonlinear_probe_approval_fields_are_strict(changes):
    c = nonlinear_probe_contract()
    module._validate_contract(c)
    c.update(changes)
    with pytest.raises(ValueError):
        module._validate_contract(c)


def test_nonlinear_probe_unapproved_execution_refuses_before_preflight_or_output(tmp_path, monkeypatch):
    c = nonlinear_probe_contract()
    c.update(execution_approved=False, execution_authorization=None)
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    monkeypatch.setattr(module, "_runtime_versions", lambda: pytest.fail("checked versions before approval"))
    monkeypatch.setattr(module, "_load_inputs", lambda config: pytest.fail("loaded inputs before approval"))
    monkeypatch.setattr(module, "load_coupled_checkpoint", lambda **kwargs: pytest.fail("unpickled before approval"))
    monkeypatch.setattr(module, "_candidate", lambda *a, **k: pytest.fail("built candidate before approval"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="execution_approved"):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


def test_real_consumed_nonlinear_probe_budget_refuses_before_preflight_or_output(tmp_path, monkeypatch):
    c = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_rpt_nonlinear_probe.json").read_text())
    assert c["execution_approved"] is False
    assert isinstance(c["budget_consumed"], dict)
    assert c["budget_consumed"]["slurm_job_id"] == "39154"
    path = tmp_path / "closed_contract.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    monkeypatch.setattr(module, "_runtime_versions", lambda: pytest.fail("checked versions after consumed budget"))
    monkeypatch.setattr(module, "_load_inputs", lambda config: pytest.fail("loaded inputs after consumed budget"))
    monkeypatch.setattr(module, "load_coupled_checkpoint", lambda **kwargs: pytest.fail("unpickled after consumed budget"))
    monkeypatch.setattr(module, "_candidate", lambda *a, **k: pytest.fail("built candidate after consumed budget"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="budget is consumed"):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


@pytest.mark.parametrize("changes,match", [
    ({"scientific_method_approved": False}, "scientific_method_approved"),
    ({"budget_consumed": {"rpt_batch_attempts": 1}}, "budget is consumed"),
])
def test_nonlinear_probe_method_or_closed_budget_refuses_before_version_or_output(
    tmp_path, monkeypatch, changes, match,
):
    c = nonlinear_probe_contract()
    c.update(changes)
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    monkeypatch.setattr(module, "_runtime_versions", lambda: pytest.fail("probed runtime before contract gate"))
    monkeypatch.setattr(module, "_load_inputs", lambda config: pytest.fail("loaded inputs before contract gate"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match=match):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


def test_nonlinear_probe_input_load_validates_all_ten_sha_bound_inputs(tmp_path, monkeypatch):
    c = _write_nonlinear_input_fixture(tmp_path, nonlinear_probe_contract())
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(module, "load_nominal_rpt_method_contract", lambda path: {})
    base, domain, reference = module._load_inputs(c)
    assert base["solver"]["rtol"] == 1e-7
    assert domain["amount_tolerance_mol"] == 2e-9
    assert reference["slurm_job_id"] == "39150"


def test_nonlinear_probe_input_hash_drift_refuses_before_method_or_state_load(tmp_path, monkeypatch):
    c = _write_nonlinear_input_fixture(tmp_path, nonlinear_probe_contract())
    manifest_path = tmp_path / c["reference_idaklu_manifest"]
    manifest_path.write_text(manifest_path.read_text() + "\n", encoding="utf-8")
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(module, "load_nominal_rpt_method_contract",
        lambda path: pytest.fail("loaded RPT method after input SHA drift"))
    with pytest.raises(ValueError, match="input SHA differs: reference_idaklu_manifest"):
        module._load_inputs(c)


@pytest.mark.parametrize("audit_key,mutate", [
    ("reference_terminal_audit", lambda value: value.update(budget_closed=False)),
    ("static_equation_audit", lambda value: value["counts"].update(ode_solves=1)),
])
def test_nonlinear_probe_requires_closed_reference_audits(tmp_path, monkeypatch, audit_key, mutate):
    payload = json.loads((module.PROJECT_ROOT / _nonlinear_input_paths(
        nonlinear_probe_contract())[audit_key]).read_text())
    mutate(payload)
    c = _write_nonlinear_input_fixture(tmp_path, nonlinear_probe_contract(), {audit_key: payload})
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(module, "load_nominal_rpt_method_contract", lambda path: {})
    with pytest.raises(ValueError, match="reference audit"):
        module._load_inputs(c)


def test_nonlinear_probe_rejects_source_batch_that_was_not_accepted(tmp_path, monkeypatch):
    path = _nonlinear_input_paths(nonlinear_probe_contract())["source_summary"]
    payload = json.loads((module.PROJECT_ROOT / path).read_text())
    payload["attempts"][0]["cycles"][0]["accepted_for_continuation"] = False
    c = _write_nonlinear_input_fixture(tmp_path, nonlinear_probe_contract(), {"source_summary": payload})
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(module, "load_nominal_rpt_method_contract", lambda path: {})
    with pytest.raises(ValueError, match="accepted source RPT batch 0"):
        module._load_inputs(c)


def test_nonlinear_probe_solver_only_overrides_one_option_and_records_accuracy_limit():
    c = nonlinear_probe_contract()
    base = json.loads((module.PROJECT_ROOT / module.INPUTS["base_pilot_config"]).read_text())
    reference = json.loads((module.PROJECT_ROOT / c["reference_idaklu_manifest"]).read_text())
    options = reference["effective_solver"]["effective_options"]
    fake_pybamm, calls = _synthetic_pybamm(options)
    solver, provenance = module._make_solver(fake_pybamm, c, base,
        module.IDAKLU_VERSIONS.copy(), reference_manifest=reference)
    assert len(options) == 36
    assert len(calls) == 2 and calls[0].get("options") is None
    assert calls[1]["options"] == {"nonlinear_convergence_coefficient": 0.9}
    assert solver.options["nonlinear_convergence_coefficient"] == 0.9
    assert solver.options["nonlinear_convergence_coefficient_ic"] == 0.0033
    changed = [key for key in options if options[key] != solver.options[key]]
    assert changed == ["nonlinear_convergence_coefficient"]
    assert provenance["changed_options"] == {
        "nonlinear_convergence_coefficient": {"reference": 0.33, "effective": 0.9}}
    assert provenance["accuracy_equivalence_claimed"] is False
    assert provenance["root_method_class"] == reference["effective_solver"]["root_method_class"]
    assert provenance["root_tol"] == reference["effective_solver"]["root_tol"]


@pytest.mark.parametrize("kwargs", [
    {"default_options": {"max_num_steps": 999}},
    {"root_method": "OtherRootSolver"},
    {"root_tol": 1e-5},
])
def test_nonlinear_probe_solver_rejects_reference_constructor_drift(kwargs):
    c = nonlinear_probe_contract()
    base = json.loads((module.PROJECT_ROOT / module.INPUTS["base_pilot_config"]).read_text())
    reference = json.loads((module.PROJECT_ROOT / c["reference_idaklu_manifest"]).read_text())
    fake_pybamm, _ = _synthetic_pybamm(reference["effective_solver"]["effective_options"], **kwargs)
    with pytest.raises(ValueError):
        module._make_solver(fake_pybamm, c, base, module.IDAKLU_VERSIONS.copy(),
            reference_manifest=reference)


def test_nonlinear_probe_solver_rejects_unregistered_override_even_without_contract_gate():
    c = nonlinear_probe_contract()
    module._validate_contract(c)
    c["proposed_option_override"] = {"nonlinear_convergence_coefficient": 0.7}
    base = json.loads((module.PROJECT_ROOT / module.INPUTS["base_pilot_config"]).read_text())
    reference = json.loads((module.PROJECT_ROOT / c["reference_idaklu_manifest"]).read_text())
    fake_pybamm, calls = _synthetic_pybamm(reference["effective_solver"]["effective_options"])
    with pytest.raises(ValueError, match="registered 0.9 override"):
        module._make_solver(fake_pybamm, c, base, module.IDAKLU_VERSIONS.copy(),
            reference_manifest=reference)
    assert calls == []


def test_nonlinear_probe_runtime_version_drift_refuses_before_inputs_or_output(tmp_path, monkeypatch):
    c = nonlinear_probe_contract()
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    monkeypatch.setattr(module, "_runtime_versions",
        lambda: {"pybamm": "26.6.2", "pybammsolvers": "0.6.0"})
    monkeypatch.setattr(module, "_load_inputs", lambda config: pytest.fail("loaded inputs after version drift"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="runtime versions differ"):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


@pytest.mark.parametrize("step_count,accepted", [(3, True), (4, True), (2, False)])
def test_nonlinear_probe_main_records_single_override_and_requires_four_steps(
    tmp_path, monkeypatch, step_count, accepted,
):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import sys

    c = nonlinear_probe_contract()
    config_path = tmp_path / "contract.json"
    config_path.write_text(json.dumps(c), encoding="utf-8")
    for key, value in {"SLURM_JOB_ID": "123", "SLURM_JOB_PARTITION": "CPUcompute",
                       "SLURM_CPUS_PER_TASK": "4"}.items():
        monkeypatch.setenv(key, value)
    base = json.loads((module.PROJECT_ROOT / module.INPUTS["base_pilot_config"]).read_text())
    domain = {"amount_tolerance_mol": 2e-9, "volume_tolerance_m3": 1e-11,
        "ec_partial_molar_volume_m3_mol": 6.667e-5}
    reference_manifest = json.loads((module.PROJECT_ROOT / c["reference_idaklu_manifest"]).read_text())
    monkeypatch.setattr(module, "_runtime_versions", lambda: module.IDAKLU_VERSIONS.copy())
    monkeypatch.setattr(module, "_load_inputs", lambda config: (base, domain, reference_manifest))
    monkeypatch.setattr(module, "_require_compute_job", lambda: None)
    monkeypatch.setattr(module, "corrected_spatial_averages", lambda: nullcontext())
    checkpoint = SimpleNamespace(native_state=object(), provenance={"batch_index": 0},
        handoff=object(), boundary=object(), mechanical_lam_increment_mol=0,
        source_metadata={"source_batch_index": 0})
    loads = []
    monkeypatch.setattr(module, "load_coupled_checkpoint", lambda **kwargs: (loads.append(kwargs), checkpoint)[1])
    monkeypatch.setattr(module, "_candidate", lambda *a, **k: (
        SimpleNamespace(parameter_values={}), SimpleNamespace(max_step_duration="48 hours", var_pts={}),
        {"posterior_sha256": "p", "observation_sha256": "o"}))
    monkeypatch.setattr(module, "load_cell_1_rpt_reference_voltages", lambda **k: {})
    batch = {"rpt_cycle": 100, "batch_index": 1, "kind": "pulse_point", "mode_c_rate": .5,
        "steps": [{"phase": f"step_{i}"} for i in range(4)]}
    monkeypatch.setattr(module, "nominal_rpt_batch_plan", lambda *a, **k: {"batches": [{}, batch]})
    monkeypatch.setattr(module, "_write_runtime_manifest", lambda output, *args: (
        output / "source_manifest.json").write_text(json.dumps({"runtime_sources_sha256": {}})))

    options = reference_manifest["effective_solver"]["effective_options"]
    fake_pybamm, solver_calls = _synthetic_pybamm(options)
    fake_package = tmp_path / "fake_pybamm"
    (fake_package / "solvers").mkdir(parents=True)
    (fake_package / "solvers" / "solution.py").write_text("# synthetic module\n")
    fake_pybamm.__version__ = "26.4.3"
    fake_pybamm.__file__ = str(fake_package / "__init__.py")
    monkeypatch.setitem(sys.modules, "pybamm", fake_pybamm)
    monkeypatch.setattr(module, "capture_solution_time_failure", lambda callback: nullcontext())

    calls, saves, runner_kwargs = [], [], []
    class Runner:
        def __init__(self, **kwargs):
            runner_kwargs.append(kwargs)
            self.callback = kwargs["progress_callback"]
        def run_coupled_rpt_batch(self, **kwargs):
            calls.append(kwargs)
            for index in range(step_count):
                self.callback({"event": "solver_step_started", "phase": f"step_{index}"})
            return {"cycle_number": 100, "batch": batch, "accepted_for_continuation": accepted,
                "status": "completed" if accepted else "cycle_solver_failed",
                "forward": {"status": "completed" if accepted else "failed", "steps": step_count,
                    "solver_error_event": None if accepted else {"type": "SolverError",
                        "message": "IDA_CONV_FAIL: synthetic original failure"}}}
    monkeypatch.setattr(module, "JouleMj1WettedDomainForward", Runner)
    monkeypatch.setattr(module, "_record", lambda solved, *args: solved)
    monkeypatch.setattr(module, "_save_accepted_response_state", lambda *args: saves.append(args[-1]))

    output = tmp_path / "output"
    code = module.main(["--config", str(config_path), "--output-dir", str(output)])
    summary = json.loads((output / "summary.json").read_text())
    manifest = json.loads((output / "source_manifest.json").read_text())
    assert len(solver_calls) == 2
    assert solver_calls[0].get("options") is None
    assert solver_calls[1]["options"] == {"nonlinear_convergence_coefficient": 0.9}
    assert runner_kwargs[0]["solver"].options["nonlinear_convergence_coefficient"] == 0.9
    assert runner_kwargs[0].get("capture_idaklu_failure_context", False) is False
    assert len(calls) == 1 and calls[0]["starting_solution"] is checkpoint.native_state
    assert loads[0]["batch_index"] == 0 and loads[0]["completed_cycle"] == 100
    assert summary["rpt_batch_attempts"] == 1
    assert summary["rpt_step_attempts"] == step_count
    assert summary["rpt_protocol_attempts"] == summary["m_cycle_attempts"] == 0
    assert manifest["effective_solver"]["accuracy_equivalence_claimed"] is False
    assert manifest["effective_solver"]["changed_options"] == {
        "nonlinear_convergence_coefficient": {"reference": 0.33, "effective": 0.9}}
    assert len(manifest["input_sha256"]) == 10
    if step_count == 4 and accepted:
        assert code == 0 and summary["status"] == "diagnostic_batch_accepted"
        assert saves == ["rpt100_batch_1"]
    elif accepted:
        assert code == 1 and summary["status"] == "execution_error"
        assert "all four batch steps" in summary["failure_message"]
        assert saves == []
    else:
        assert code == 1 and summary["status"] == "stopped_at_rpt_batch_failure"
        failure = summary["attempts"][0]["cycles"][0]["forward"]["solver_error_event"]
        assert failure == {"type": "SolverError", "message": "IDA_CONV_FAIL: synthetic original failure"}
        assert saves == []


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
    assert "positive_current_candidate" not in runner_kwargs[0]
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


def test_ocp_probe_purpose_inherits_derivative_context_and_is_unapproved():
    c = idaklu_ocp_probe_contract()
    module._validate_contract(c)
    assert c["execution_approved"] is False
    assert c["execution_authorization"] is None
    assert c["budget_consumed"] is False
    assert c["baseline_rpt_batch_attempts"] == 0
    assert c["candidate_rpt_batch_attempts"] == 1
    assert c["constant_ocp_evaluation"] == "original"
    assert c["state_dependent_ocp_evaluation"] == "stable_equivalent_candidate"


@pytest.mark.parametrize("key,value", [
    ("baseline_rpt_batch_attempts", 1),
    ("candidate_rpt_batch_attempts", 2),
    ("constant_ocp_evaluation", "stable_equivalent_candidate"),
    ("state_dependent_ocp_evaluation", "original"),
])
def test_ocp_probe_scope_cannot_expand_or_change_policy(key, value):
    c = idaklu_ocp_probe_contract()
    c[key] = value
    with pytest.raises(ValueError):
        module._validate_contract(c)


def test_unapproved_ocp_probe_refuses_before_base_contract_or_runtime_inputs(tmp_path, monkeypatch):
    path = tmp_path / "probe.json"
    path.write_text(json.dumps(idaklu_ocp_probe_contract()), encoding="utf-8")
    for name in ("_resolve_ocp_probe_config", "_runtime_versions", "_load_inputs",
                 "load_coupled_checkpoint", "_candidate", "_make_solver"):
        monkeypatch.setattr(module, name, lambda *a, **k: pytest.fail(f"{name} reached before approval"))
    output = tmp_path / "must_not_exist"
    with pytest.raises(ValueError, match="execution_approved"):
        module.main(["--config", str(path), "--output-dir", str(output)])
    assert not output.exists()


def test_ocp_probe_preserves_closed_39264_chain_and_rejects_current_source_drift(monkeypatch):
    c = idaklu_ocp_probe_contract()
    loaded = {
        key: json.loads((module.PROJECT_ROOT / relative).read_text())
        for key, relative in module.OCP_PROBE_INPUTS.items()
        if key != "base_derivative_context_contract"
    }
    report_dir = (module.PROJECT_ROOT / module.OCP_PROBE_INPUTS["reference_ocp_static_report"]).parent
    manifest = json.loads((report_dir / "source_manifest.json").read_text(encoding="utf-8"))
    factory_source = "scripts/joule_mj1_7d_failure_equations.py"
    recorded_sha = manifest["audit_source_sha256"][factory_source]
    current_sha = module._sha256(module.PROJECT_ROOT / factory_source)
    assert recorded_sha == "fc5062b3c51c5e83e3fb255e5772af4ac2c029062fdc92e4919174df9b74eea5"
    assert current_sha != recorded_sha
    with pytest.raises(ValueError, match="candidate factory differs from the completed static comparison"):
        module._validate_ocp_probe_reference_evidence(c, loaded)

    original_sha256 = module._sha256
    factory_path = (module.PROJECT_ROOT / factory_source).resolve()
    monkeypatch.setattr(module, "_sha256", lambda path: recorded_sha
        if Path(path).resolve() == factory_path else original_sha256(path))

    module._validate_ocp_probe_reference_evidence(c, loaded)
    assert loaded["reference_ocp_static_source_manifest"]["job_id"] == "39264"

    loaded["reference_ocp_static_report"]["status"] = "failed"
    with pytest.raises(ValueError, match="static report scope"):
        module._validate_ocp_probe_reference_evidence(c, loaded)


def test_ocp_probe_unapproved_copy_retains_registered_source_binding():
    c = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_rpt_ocp_probe.json").read_text())
    consumed = c["budget_consumed"]
    c.update(execution_approved=False, execution_authorization=None, budget_consumed=False)
    module._validate_contract(c)
    assert c["execution_approved"] is False
    assert c["execution_authorization"] is None
    assert c["budget_consumed"] is False
    if consumed:
        report_dir = (module.PROJECT_ROOT / consumed["terminal_audit"]).parent
        manifest = json.loads((report_dir / "source_manifest.json").read_text())
        recorded = manifest["runtime_sources_sha256"]["scripts/joule_mj1_7d_rpt_diagnostic.py"]
        assert c["current_probe_source_sha256"] == recorded
    else:
        assert c["current_probe_source_sha256"] == module._sha256(Path(module.__file__).resolve())


def test_actual_consumed_ocp_probe_refuses_before_checkpoint_or_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "_resolve_ocp_probe_config",
                        lambda *a: pytest.fail("opened consumed probe inputs"))
    output = tmp_path / "consumed_probe"
    with pytest.raises(ValueError, match="budget is consumed"):
        module.main([
            "--config", str(module.PROJECT_ROOT / "configs/joule_mj1_7d_rpt_ocp_probe.json"),
            "--output-dir", str(output),
        ])
    assert not output.exists()


def test_ocp_probe_main_passes_one_candidate_batch_from_accepted_checkpoint(tmp_path, monkeypatch):
    from scripts import joule_mj1_7d_failure_equations as static_entry

    candidate_ocp = lambda sto: sto
    monkeypatch.setattr(static_entry, "_candidate_ocp_function", lambda: candidate_ocp)
    c = idaklu_ocp_probe_contract()
    c.update(execution_approved=True,
        execution_authorization={"source": "test", "scope": "mock-only"})
    config_path = tmp_path / "ocp-probe.json"
    config_path.write_text(json.dumps(c), encoding="utf-8")
    effective = {**idaklu_derivative_context_contract(), **c,
        "purpose": module.OCP_PROBE_PURPOSE}
    monkeypatch.setattr(module, "_resolve_ocp_probe_config", lambda config: effective)
    monkeypatch.setattr(module, "_validate_idaklu_contract", lambda config: None)
    monkeypatch.setattr(module, "_runtime_versions", lambda: module.IDAKLU_VERSIONS)
    monkeypatch.setattr(module, "_validate_runtime_versions", lambda versions: None)
    monkeypatch.setattr(module, "_load_inputs", lambda config: ({
        "seven_d_log10": [0.0] * 7,
        "solver": {"rtol": 1e-7, "atol": 1e-12},
    }, {"amount_tolerance_mol": 2e-9, "volume_tolerance_m3": 1e-11,
        "ec_partial_molar_volume_m3_mol": 6.667e-5}, {
            "reference_ocp_static_terminal_audit": {"slurm": {"job_id": "39264"}}}))
    monkeypatch.setattr(module, "_make_solver", lambda *a, **k: ("mock-IDAKLU", {
        "kind": "IDAKLUSolver", "method_differences": [], "reference_casadi_solver": {}}))
    monkeypatch.setattr(module, "_require_compute_job", lambda: None)
    monkeypatch.setattr(module, "_sha256", lambda path: "a" * 64)
    monkeypatch.setattr(module, "corrected_spatial_averages", lambda: nullcontext())
    monkeypatch.setattr(module, "capture_solution_time_failure", lambda callback: nullcontext())
    monkeypatch.setattr(module, "load_cell_1_rpt_reference_voltages", lambda **k: object())
    monkeypatch.setattr(module, "nominal_rpt_batch_plan", lambda *a, **k: {"batches": [
        {}, {"kind": "pulse_point", "mode_c_rate": .5, "steps": [{}, {}, {}, {}]},
    ]})

    source_state = object()
    checkpoint_calls = []
    monkeypatch.setattr(module, "load_coupled_checkpoint", lambda **kwargs: (
        checkpoint_calls.append(kwargs) or SimpleNamespace(native_state=source_state,
            provenance={"source_batch_index": 0}, boundary="boundary",
            mechanical_lam_increment_mol=0.0, handoff="handoff", source_metadata={
                "source_slurm_job_id": "39065", "source_batch_index": 0,
                "full_rpt_protocol_complete": False,
            })))
    class ParameterValues(dict):
        def update(self, values, check_already_exists=False):
            assert check_already_exists is True
            assert set(values) == {"Negative electrode OCP [V]"}
            super().update(values)

    fake_pybamm = SimpleNamespace(__version__=module.IDAKLU_VERSIONS["pybamm"],
        __file__="/mock/pybamm/__init__.py", ParameterValues=ParameterValues)
    monkeypatch.setitem(sys.modules, "pybamm", fake_pybamm)
    original_parameters = {
        "Negative electrode OCP [V]": "original OCP",
        "Unrelated parameter": 12.0,
    }
    candidate = SimpleNamespace(parameter_values=original_parameters)
    monkeypatch.setattr(module, "_candidate", lambda *a, **k: (
        candidate, SimpleNamespace(max_step_duration=1.0, var_pts={}), "bundle"))
    manifest_written = []

    def write_runtime_manifest(output, *args):
        manifest_written.append(output)
        (output / "source_manifest.json").write_text(
            json.dumps({"runtime_sources_sha256": {}}), encoding="utf-8")

    monkeypatch.setattr(module, "_write_runtime_manifest", write_runtime_manifest)
    runner_calls = []

    class FakeRunner:
        def __init__(self, **kwargs):
            runner_calls.append({"parameters": kwargs["full_parameter_values"],
                "capture_idaklu_failure_context": kwargs.get("capture_idaklu_failure_context"),
                "options": {key: kwargs[key] for key in (
                    "log10_7d_parameters", "solver", "handoff", "max_step_duration",
                    "var_pts", "amount_tolerance_mol", "volume_tolerance_m3",
                )}})

        def run_coupled_rpt_batch(self, **kwargs):
            runner_calls[-1]["batch_call"] = kwargs
            raise RuntimeError("mock integration boundary; no solver invoked")

    monkeypatch.setattr(module, "JouleMj1WettedDomainForward", FakeRunner)
    monkeypatch.setenv("SLURM_JOB_ID", "mock-job")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    output = tmp_path / "rpt_probe"
    code = module.main(["--config", str(config_path), "--output-dir", str(output)])

    assert code == 1
    assert len(checkpoint_calls) == 1
    assert checkpoint_calls[0]["source_run"] == module.SOURCE_RUN
    assert checkpoint_calls[0]["batch_index"] == 0
    assert checkpoint_calls[0]["completed_cycle"] == 100
    assert runner_calls[0]["batch_call"]["starting_solution"] is source_state
    assert runner_calls[0]["batch_call"]["batch"]["steps"] == [{}, {}, {}, {}]
    assert len([call for call in runner_calls if "batch_call" in call]) == 1
    assert runner_calls[0]["capture_idaklu_failure_context"] is True
    assert runner_calls[0]["parameters"] is not original_parameters
    assert runner_calls[0]["parameters"]["Negative electrode OCP [V]"] is candidate_ocp
    assert original_parameters["Negative electrode OCP [V]"] == "original OCP"
    assert runner_calls[0]["parameters"]["Unrelated parameter"] == 12.0
    assert callable(runner_calls[0]["parameters"]["Negative electrode OCP [V]"])
    assert manifest_written == [output]
    summary = json.loads((output / "summary.json").read_text())
    assert summary["rpt_batch_attempts"] == 1
    assert summary["baseline_rpt_batch_attempts"] == 0
    assert summary["candidate_rpt_batch_attempts"] == 1
    assert summary["m_cycle_attempts"] == summary["rpt_protocol_attempts"] == 0
    assert summary["full_rpt_protocol_complete"] is False
    assert summary["next_m_cycle"] is None
    assert summary["attempts"][0]["case"] == "ocp_candidate"


def test_positive_current_probe_is_rejected_before_artifact_runtime_or_checkpoint_checks(
    tmp_path, monkeypatch,
):
    c = positive_current_probe_contract(approved=False)
    path = tmp_path / "native_error_test.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    monkeypatch.setattr(module, "_sha256", lambda *a, **k: pytest.fail("hashed artifacts before approval"))
    monkeypatch.setattr(module, "_runtime_versions", lambda: pytest.fail("probed versions before approval"))
    monkeypatch.setattr(module, "_load_inputs", lambda config: pytest.fail("loaded base before approval"))
    monkeypatch.setattr(module, "load_coupled_checkpoint",
        lambda **kwargs: pytest.fail("unpickled checkpoint before approval"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="execution_approved"):
        module.main(["--config", str(path), "--output-dir", str(output), "--positive-current-probe"])
    assert not output.exists()


def test_positive_current_probe_contract_preflights_all_static_and_source_bindings(tmp_path):
    c = positive_current_probe_contract(approved=True)
    path = tmp_path / "positive-current.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    effective, evidence = module._positive_current_probe_config(path)
    assert effective["purpose"] == module.IDAKLU_DERIVATIVE_CONTEXT_PURPOSE
    assert effective["execution_approved"] is True
    assert effective["effective_solver"]["effective_options"] == json.loads(
        (module.PROJECT_ROOT / module.NATIVE_ERROR_TEST_BASE_CONFIG).read_text()
    )["effective_solver"]["effective_options"]
    assert evidence["reference_static_terminal_audit"]["slurm_job_id"] == "39391"

    c["positive_current_candidate"]["rpt_probe"]["reference_static_report_sha256"] = "0" * 64
    path.write_text(json.dumps(c), encoding="utf-8")
    with pytest.raises(ValueError, match="input SHA differs: reference_static_report_sha256"):
        module._positive_current_probe_config(path)


def test_positive_current_probe_rejects_static_identity_or_result_mismatch():
    c = positive_current_probe_contract(approved=True)
    probe = c["positive_current_candidate"]["rpt_probe"]
    evidence = {
        key: json.loads((module.PROJECT_ROOT / probe[key]).read_text(encoding="utf-8"))
        for key in module.POSITIVE_CURRENT_PROBE_STATIC_INPUTS
    }
    evidence["reference_static_report"]["state_count"]["candidate"] = 181
    with pytest.raises(ValueError, match="static report identity or result differs"):
        module._validate_positive_current_probe_evidence(probe, evidence)

    evidence["reference_static_report"]["state_count"]["candidate"] = 180
    evidence["reference_static_terminal_audit"]["slurm_job_id"] = "39390"
    with pytest.raises(ValueError, match="terminal audit identity differs"):
        module._validate_positive_current_probe_evidence(probe, evidence)


def test_positive_probe_registers_ledger_source_change_without_changing_static_model_sources():
    probe = positive_current_probe_contract()["positive_current_candidate"]["rpt_probe"]
    evidence = {
        key: json.loads((module.PROJECT_ROOT / probe[key]).read_text())
        for key in module.POSITIVE_CURRENT_PROBE_STATIC_INPUTS
    }
    probe.update(
        metal_volume_method="signed_net_plated_dead_times_model_v_li",
        metal_volume_method_authorization={
            "source": "Explicit user approval call_25474523d8e14a1da2286c423458a97b",
            "scope": "code development only; no numerical execution",
        },
    )
    probe["source_sha256"]["src/degradation/joule_mj1_wetted_domain_forward.py"] = "f" * 64
    module._validate_positive_current_probe_evidence(probe, evidence)

    probe["metal_volume_method_authorization"] = None
    with pytest.raises(ValueError, match="metal-volume method"):
        module._validate_positive_current_probe_evidence(probe, evidence)
    probe["metal_volume_method_authorization"] = {
        "source": "Explicit user approval call_25474523d8e14a1da2286c423458a97b",
        "scope": "code development only",
    }
    probe["source_sha256"]["src/degradation/joule_mj1_positive_current.py"] = "e" * 64
    with pytest.raises(ValueError, match="static audit source identity differs"):
        module._validate_positive_current_probe_evidence(probe, evidence)


@pytest.mark.parametrize("step_count,accepted", [(4, True), (3, True), (2, False), (0, False)])
def test_positive_current_probe_passes_original_checkpoint_to_one_candidate_batch_and_never_runs_m(
    tmp_path, monkeypatch, step_count, accepted,
):
    fake_package = tmp_path / "fake_pybamm"
    (fake_package / "solvers").mkdir(parents=True)
    (fake_package / "solvers" / "solution.py").write_text("# fake solution module\n", encoding="utf-8")
    fake_pybamm = SimpleNamespace(
        __version__=module.IDAKLU_VERSIONS["pybamm"],
        __file__=str(fake_package / "__init__.py"),
    )
    monkeypatch.setitem(sys.modules, "pybamm", fake_pybamm)
    c = positive_current_probe_contract(approved=True)
    config_path = tmp_path / "native_error_test.json"
    config_path.write_text(json.dumps(c), encoding="utf-8")
    for key, value in {
        "SLURM_JOB_ID": "123", "SLURM_JOB_PARTITION": "CPUcompute",
        "SLURM_CPUS_PER_TASK": "4", "SLURMD_NODENAME": "c10",
    }.items():
        monkeypatch.setenv(key, value)

    base = {"seven_d_log10": [0.0] * 7, "solver": {"rtol": 1e-7, "atol": 1e-12}}
    domain = {"amount_tolerance_mol": 2e-9, "volume_tolerance_m3": 1e-11,
        "ec_partial_molar_volume_m3_mol": 6.667e-5}
    monkeypatch.setattr(module, "_runtime_versions", lambda: module.IDAKLU_VERSIONS.copy())
    monkeypatch.setattr(module, "_validate_runtime_versions", lambda versions: None)
    monkeypatch.setattr(module, "_load_inputs", lambda config: (base, domain))
    solver_provenance = {"kind": "IDAKLUSolver", "method_differences": [],
        "reference_casadi_solver": {}}
    monkeypatch.setattr(module, "_make_solver", lambda *a, **k: ("original-default-IDAKLU", solver_provenance))
    monkeypatch.setattr(module, "_require_compute_job", lambda: None)
    monkeypatch.setattr(module, "corrected_spatial_averages", lambda: nullcontext())
    monkeypatch.setattr(module, "capture_solution_time_failure", lambda callback: nullcontext())
    monkeypatch.setattr(module, "load_cell_1_rpt_reference_voltages", lambda **k: {})
    batch = {"rpt_cycle": 100, "batch_index": 1, "kind": "pulse_point", "mode_c_rate": .5,
        "steps": [{"phase": f"step_{i}"} for i in range(4)]}
    monkeypatch.setattr(module, "nominal_rpt_batch_plan", lambda *a, **k: {"batches": [{}, batch]})

    source_state = object()
    checkpoint_calls = []
    checkpoint = SimpleNamespace(native_state=source_state, provenance={"batch_index": 0},
        handoff="handoff", boundary="boundary", mechanical_lam_increment_mol=0.0,
        source_metadata={"source_slurm_job_id": "39065", "source_batch_index": 0,
            "full_rpt_protocol_complete": False})
    monkeypatch.setattr(module, "load_coupled_checkpoint", lambda **kwargs: (
        checkpoint_calls.append(kwargs) or checkpoint))
    candidate_parameters = {"Negative electrode OCP [V]": "original OCP"}
    monkeypatch.setattr(module, "_candidate", lambda *a, **k: (
        SimpleNamespace(parameter_values=candidate_parameters),
        SimpleNamespace(max_step_duration="48 hours", var_pts={}),
        {"posterior_sha256": "p", "observation_sha256": "o"}))

    def write_runtime_manifest(output, *args):
        (output / "source_manifest.json").write_text(
            json.dumps({"runtime_sources_sha256": {}}), encoding="utf-8")
    monkeypatch.setattr(module, "_write_runtime_manifest", write_runtime_manifest)

    runner_calls, saves = [], []
    class FakeRunner:
        def __init__(self, **kwargs):
            runner_calls.append({"init": kwargs})
            self.callback = kwargs["progress_callback"]

        def run_coupled_rpt_batch(self, **kwargs):
            runner_calls[-1]["call"] = kwargs
            if step_count == 0:
                raise ValueError("synthetic initial-condition mapping failure")
            for i in range(step_count):
                self.callback({"event": "solver_step_started", "phase": f"step_{i}"})
            return {"cycle_number": 100, "batch": batch,
                "accepted_for_continuation": accepted,
                "status": "completed" if accepted else "cycle_solver_failed",
                "forward": {"status": "completed" if accepted else "failed",
                    "solver_error_event": None if accepted else {
                        "type": "SolverError", "message": "synthetic first failure"}}}

    monkeypatch.setattr(module, "JouleMj1WettedDomainForward", FakeRunner)
    monkeypatch.setattr(module, "_record", lambda solved, *args: solved)
    monkeypatch.setattr(module, "_save_accepted_response_state", lambda *args: saves.append(args[-1]))

    output = tmp_path / "positive_probe"
    code = module.main([
        "--config", str(config_path), "--output-dir", str(output), "--positive-current-probe",
    ])
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "source_manifest.json").read_text(encoding="utf-8"))
    assert len(checkpoint_calls) == len(runner_calls) == 1
    assert runner_calls[0]["init"]["positive_current_candidate"] is True
    assert runner_calls[0]["init"]["solver"] == "original-default-IDAKLU"
    assert runner_calls[0]["init"]["capture_idaklu_failure_context"] is True
    assert runner_calls[0]["init"]["full_parameter_values"] is candidate_parameters
    assert runner_calls[0]["call"]["starting_solution"] is source_state
    assert runner_calls[0]["call"]["batch"] == batch
    assert summary["purpose"] == module.POSITIVE_CURRENT_PROBE_PURPOSE
    assert summary["attempts"][0]["case"] == "positive_current_candidate"
    assert summary["rpt_batch_attempts"] == 1
    assert summary["rpt_step_attempts"] == step_count
    assert summary["rpt_protocol_attempts"] == summary["m_cycle_attempts"] == 0
    assert summary["full_rpt_protocol_complete"] is False and summary["next_m_cycle"] is None
    assert summary["positive_current_probe"]["expected_model_state_count"] == {
        "baseline": 185, "candidate": 180}
    assert summary["positive_current_probe"]["actual_candidate_state_mapping_verified"] is False
    assert manifest["purpose"] == module.POSITIVE_CURRENT_PROBE_PURPOSE
    assert manifest["positive_current_candidate_probe"]["maximum_m_cycle_attempts"] == 0
    if accepted and step_count == 4:
        assert code == 0 and summary["status"] == "diagnostic_batch_accepted"
        assert saves == ["rpt100_batch_1"]
    elif accepted:
        assert code == 1 and summary["status"] == "execution_error"
        assert "all four batch steps" in summary["failure_message"]
        assert saves == []
        assert not list(output.glob("*state.pkl"))
    elif step_count == 0:
        assert code == 1 and summary["status"] == "execution_error"
        assert "initial-condition mapping failure" in summary["failure_message"]
        assert "ValueError" in summary["failure_traceback"]
        assert saves == []
        assert not list(output.glob("*state.pkl"))
    else:
        assert code == 1 and summary["status"] == "stopped_at_rpt_batch_failure"
        assert runner_calls[0]["call"]["starting_solution"] is source_state
        assert saves == []
        assert not list(output.glob("*state.pkl"))


TAIL_SOURCE_RUN = (
    "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
    "dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_tail/39394"
)
TAIL_SOURCE_ARTIFACTS = {
    "source_summary": f"{TAIL_SOURCE_RUN}/summary.json",
    "source_manifest": f"{TAIL_SOURCE_RUN}/source_manifest.json",
    "source_terminal_audit": f"{TAIL_SOURCE_RUN}/terminal_audit.json",
    "source_run_audit": f"{TAIL_SOURCE_RUN}/run_audit.json",
    "source_checkpoint_read_audit": f"{TAIL_SOURCE_RUN}/checkpoint_read_audit.json",
    "source_state": f"{TAIL_SOURCE_RUN}/rpt100_batch_10_state.pkl",
}
TAIL_SOURCE_CODE = (
    "scripts/joule_mj1_7d_rpt_diagnostic.py",
    "slurm/joule_mj1_7d_rpt_diagnostic.sbatch",
    "src/degradation/joule_mj1_checkpoint.py",
    "src/degradation/joule_mj1_positive_current.py",
    "src/degradation/joule_mj1_wetted_domain.py",
    "src/degradation/joule_mj1_wetted_domain_forward.py",
    "src/degradation/joule_mj1_dryout_bridge.py",
    "src/degradation/joule_mj1_wetted_domain_boundary.py",
)


def rpt_tail_failure_context_contract(*, approved=True):
    base_contract = "configs/joule_mj1_7d_rpt_derivative_context.json"
    block = {
        "purpose": "cell_1_positive_current_candidate_rpt_failure_context",
        "execution_approved": approved,
        "authorization": ({"source": "test-only authorization", "scope": "mock-only"}
            if approved else None),
        "budget_consumed": False,
        "base_derivative_context_contract": base_contract,
        "base_derivative_context_contract_sha256": module._sha256(
            module.PROJECT_ROOT / base_contract),
        "source_run": TAIL_SOURCE_RUN,
        **TAIL_SOURCE_ARTIFACTS,
        "source_case_name": "positive_current_candidate",
        "source_completed_cycle": 100,
        "source_batch_index": 10,
        "rpt_cycle": 100,
        "diagnostic_batch_index": 11,
        "maximum_rpt_protocol_attempts": 0,
        "maximum_rpt_batch_attempts": 1,
        "maximum_rpt_step_attempts": 4,
        "maximum_m_cycle_attempts": 0,
        "retry_failed_batches": False,
        "stop_on_first_failure": True,
        "posterior_training_authorized": False,
        "source_matched": False,
        "capture_idaklu_failure_context": True,
        "diagnostic_instrumentation": (
            "observe_original_idaklu_solver_error_same_native_return_y_and_yp_only"),
        "derivative_context_scope": module.IDAKLU_DERIVATIVE_CONTEXT_SCOPE,
        "resource_scope": {
            "partition": "CPUcompute", "cpus_per_task": 4,
            "job_time_limit": "24:00:00", "requeue": False,
        },
        "source_artifact_sha256": {
            relative: module._sha256(module.PROJECT_ROOT / relative)
            for relative in TAIL_SOURCE_ARTIFACTS.values()
        },
        "source_code_sha256": {
            relative: module._sha256(module.PROJECT_ROOT / relative)
            for relative in TAIL_SOURCE_CODE
        },
    }
    c = native_error_test_contract(approved=False)
    c["positive_current_candidate"]["rpt_failure_context"] = block
    return c


def test_rpt_tail_failure_context_refuses_before_hashing_or_checkpoint_access(tmp_path, monkeypatch):
    c = rpt_tail_failure_context_contract(approved=False)
    path = _write_native_error_contract(tmp_path, c)
    monkeypatch.setattr(module, "_sha256", lambda *a, **k: pytest.fail("hashed before approval"))
    monkeypatch.setattr(module, "_runtime_versions", lambda: pytest.fail("probed before approval"))
    monkeypatch.setattr(module, "_load_inputs", lambda config: pytest.fail("loaded inputs before approval"))
    monkeypatch.setattr(module, "load_coupled_checkpoint",
        lambda **kwargs: pytest.fail("unpickled checkpoint before approval"))
    monkeypatch.setattr(module, "_candidate", lambda *a, **k: pytest.fail("built before approval"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="execution_approved"):
        module.main([
            "--config", str(path), "--output-dir", str(output), "--rpt-tail-failure-context",
        ])
    assert not output.exists()


def test_rpt_tail_failure_context_source_hash_mismatch_is_rejected(tmp_path):
    c = rpt_tail_failure_context_contract()
    block = c["positive_current_candidate"]["rpt_failure_context"]
    block["source_artifact_sha256"][TAIL_SOURCE_ARTIFACTS["source_terminal_audit"]] = "0" * 64
    path = _write_native_error_contract(tmp_path, c)
    with pytest.raises(ValueError, match="source artifact SHA differs"):
        module._rpt_tail_failure_context_config(path)


def test_rpt_tail_failure_context_preflights_39394_json_without_unpickling(tmp_path, monkeypatch):
    c = rpt_tail_failure_context_contract()
    path = _write_native_error_contract(tmp_path, c)
    monkeypatch.setattr(module, "load_coupled_checkpoint",
        lambda **kwargs: pytest.fail("preflight deserialized the source state"))
    effective, block, evidence = module._rpt_tail_failure_context_config(path)
    assert effective["purpose"] == module.IDAKLU_DERIVATIVE_CONTEXT_PURPOSE
    assert effective["effective_solver"]["effective_options"] == json.loads(
        (module.PROJECT_ROOT / module.NATIVE_ERROR_TEST_BASE_CONFIG).read_text()
    )["effective_solver"]["effective_options"]
    assert block["source_state"] == TAIL_SOURCE_ARTIFACTS["source_state"]
    assert evidence["source_terminal_audit"]["slurm_job_id"] == "39394"
    assert evidence["source_checkpoint_read_audit"]["state_shape"] == [180, 1]
    assert evidence["source_manifest"]["posterior_sha256"]
    assert evidence["source_manifest"]["observation_sha256"]


def test_rpt_tail_failure_context_rejects_terminal_scope_mismatch():
    c = rpt_tail_failure_context_contract()
    block = c["positive_current_candidate"]["rpt_failure_context"]
    evidence = {
        key: json.loads((module.PROJECT_ROOT / relative).read_text(encoding="utf-8"))
        for key, relative in TAIL_SOURCE_ARTIFACTS.items() if key != "source_state"
    }
    evidence["source_terminal_audit"]["failure"]["batch_index"] = 10
    with pytest.raises(ValueError, match="39394 terminal audit"):
        module._validate_rpt_tail_failure_context_evidence(block, evidence)


@pytest.mark.parametrize(
    "mode,step_count,accepted",
    [(mode, step_count, accepted)
        for mode in ("public", "native", "corrected_trial", "stable_ocp", "jtot_atol")
        for step_count, accepted in ((4, True), (3, True), (3, False))]
    + [("jtot_atol_missing_audit", 4, True)],
)
def test_rpt_tail_failure_context_uses_only_batch10_checkpoint_for_batch11_and_never_releases_m(
    tmp_path, monkeypatch, mode, step_count, accepted,
):
    fake_package = tmp_path / "fake_pybamm"
    (fake_package / "solvers").mkdir(parents=True)
    (fake_package / "solvers" / "solution.py").write_text("# synthetic solution module\n")
    fake_pybamm = SimpleNamespace(
        __version__=module.IDAKLU_VERSIONS["pybamm"], __file__=str(fake_package / "__init__.py"),
    )
    monkeypatch.setitem(sys.modules, "pybamm", fake_pybamm)
    native_prepared = None
    if mode == "public":
        c = rpt_tail_failure_context_contract()
        config_path = _write_native_error_contract(tmp_path, c)
    elif mode == "native":
        c = rpt_tail_native_error_test_contract(approved=True)
        config_path = _write_native_error_contract(tmp_path, c)
        block = c["positive_current_candidate"]["rpt_native_error_test"]
        source_context = dict(c["positive_current_candidate"]["rpt_failure_context"])
        source_context.update(execution_approved=True, authorization=block["authorization"],
            budget_consumed=False, source_code_sha256=block["source_code_sha256"])
        source_manifest = json.loads((module.PROJECT_ROOT
            / source_context["source_manifest"]).read_text(encoding="utf-8"))
        effective = json.loads((module.PROJECT_ROOT
            / source_context["base_derivative_context_contract"]).read_text(encoding="utf-8"))
        effective.update(execution_approved=True,
            execution_authorization=block["authorization"], budget_consumed=False)
        capture = dict(c["rpt_capture"])
        backend_evidence = {
            "base_derivative_context_contract": capture["base_derivative_context_contract"],
            "base_derivative_context_contract_sha256": capture[
                "base_derivative_context_contract_sha256"],
            "build_manifest_sha256": capture["build_manifest_sha256"],
            "export_audit_sha256": capture["export_audit_sha256"],
            "import_check_sha256": capture["import_check_sha256"],
            "terminal_audit_sha256": capture["terminal_audit_sha256"],
            "symbol_localization_policy": capture["symbol_localization_policy"],
            "method": "original OCP, original nonlinear coefficient and frozen IDAKLU options",
            "rpt_tail_native_error_test": {
                "purpose": module.RPT_TAIL_NATIVE_ERROR_TEST_PURPOSE,
                "native_idas_build_manifest_sha256": block["nls_build_manifest_sha256"],
                "native_idas_import_check_sha256": block["nls_import_check_sha256"],
                "native_idas_terminal_audit_sha256": block["nls_terminal_audit_sha256"],
                "native_idas_library": {"path": block["idas_library"],
                    "sha256": block["idas_library_sha256"]},
                "public_reference_report": block["public_reference_report"],
                "public_reference_report_sha256": block["public_reference_report_sha256"],
                "public_39400_execution_source_sha256": block[
                    "public_39400_execution_source_sha256"],
                "wheel_binary_equivalence_verified": False,
            },
        }
        native_prepared = {
            "block": block, "config": effective, "source_context": source_context,
            "source_evidence": {"source_manifest": source_manifest},
            "capture": capture, "backend_evidence": backend_evidence,
            "import_check": {}, "idas_provenance": {"new_idas_library": {
                "path": block["idas_library"], "sha256": block["idas_library_sha256"]},
                "reused_private_libraries": []}, "native_evidence": {},
        }
        monkeypatch.setattr(module, "_rpt_tail_native_error_test_config",
            lambda path: native_prepared)
        monkeypatch.setattr(module, "_activate_native_error_test_runtime",
            lambda capture, imported, argv: {"mock_extension_loaded": True})
        monkeypatch.setattr(module, "_native_nls_runtime_mapping",
            lambda provenance: {"new_idas_observed": True,
                "original_private_dependencies_observed": True})
    elif mode == "corrected_trial":
        c = rpt_tail_corrected_trial_capture_contract(approved=True)
        config_path = _write_native_error_contract(tmp_path, c)
        block = c["positive_current_candidate"]["corrected_trial_observer"]["rpt_capture"]
        source_context = dict(c["positive_current_candidate"]["rpt_failure_context"])
        source_context.update(execution_approved=True, authorization=block["authorization"],
            budget_consumed=False, source_code_sha256={
                relative: block["source_code_sha256"][relative]
                for relative in module.RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE
            })
        effective = json.loads((module.PROJECT_ROOT
            / module.RPT_TAIL_FAILURE_CONTEXT_BASE_CONTRACT).read_text(encoding="utf-8"))
        effective.update(execution_approved=True,
            execution_authorization=block["authorization"], budget_consumed=False)
        source_manifest = json.loads((module.PROJECT_ROOT
            / source_context["source_manifest"]).read_text(encoding="utf-8"))
        capture = dict(c["rpt_capture"])
        backend_evidence = {
            "base_derivative_context_contract": capture["base_derivative_context_contract"],
            "base_derivative_context_contract_sha256": capture[
                "base_derivative_context_contract_sha256"],
            "build_manifest_sha256": capture["build_manifest_sha256"],
            "export_audit_sha256": capture["export_audit_sha256"],
            "import_check_sha256": capture["import_check_sha256"],
            "terminal_audit_sha256": capture["terminal_audit_sha256"],
            "symbol_localization_policy": capture["symbol_localization_policy"],
            "method": "read-only C-only corrected-trial observer; no equivalence claim",
            "rpt_tail_corrected_trial": {
                "purpose": module.RPT_TAIL_CORRECTED_TRIAL_PURPOSE,
                "build_manifest": block["build_manifest"],
                "build_manifest_sha256": block["build_manifest_sha256"],
                "static_public_export_audit": block["static_public_export_audit"],
                "static_public_export_audit_sha256": block[
                    "static_public_export_audit_sha256"],
                "terminal_audit": block["terminal_audit"],
                "terminal_audit_sha256": block["terminal_audit_sha256"],
                "new_idas_library": {"path": block["idas_library"],
                    "sha256": block["idas_library_sha256"]},
                "wheel_binary_equivalence_verified": False,
                "runtime_verified": False,
            },
        }
        native_prepared = {
            "block": block, "config": effective, "source_context": source_context,
            "source_evidence": {"source_manifest": source_manifest},
            "capture": capture, "backend_evidence": backend_evidence,
            "import_check": {}, "idas_provenance": {
                "new_idas_library": {"path": block["idas_library"],
                    "sha256": block["idas_library_sha256"]},
                "reused_private_libraries": [], "wheel_binary_equivalence_verified": False,
            },
        }
        monkeypatch.setattr(module, "_rpt_tail_corrected_trial_capture_config",
            lambda path: native_prepared)
        activated = []

        def activate(capture, imported, argv, *, corrected_trial_path=None):
            activated.append(corrected_trial_path)
            return {"mock_extension_loaded": True,
                "corrected_trial_idas": {"new_idas_observed": True}}

        monkeypatch.setattr(module, "_activate_native_error_test_runtime", activate)
        monkeypatch.setattr(module, "_native_nls_runtime_mapping",
            lambda provenance: {"new_idas_observed": True,
                "original_private_dependencies_observed": True})
    elif mode in ("jtot_atol", "jtot_atol_missing_audit"):
        c = rpt_tail_jtot_atol_probe_contract(approved=True)
        config_path = _write_native_error_contract(tmp_path, c)
        block = c["positive_current_candidate"]["rpt_jtot_atol_probe"]
        source_context = dict(c["positive_current_candidate"]["rpt_failure_context"])
        source_context.update(
            execution_approved=True,
            authorization=block["authorization"],
            budget_consumed=False,
            source_code_sha256={
                relative: block["source_code_sha256"][relative]
                for relative in module.RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE
            },
        )
        effective = json.loads((module.PROJECT_ROOT
            / module.RPT_TAIL_FAILURE_CONTEXT_BASE_CONTRACT).read_text(encoding="utf-8"))
        effective.update(execution_approved=True,
            execution_authorization=block["authorization"], budget_consumed=False)
        source_manifest = json.loads((module.PROJECT_ROOT
            / source_context["source_manifest"]).read_text(encoding="utf-8"))
        jtot_prepared = {
            "block": block, "config": effective,
            "source_context": source_context,
            "source_evidence": {"source_manifest": source_manifest},
        }
        monkeypatch.setattr(module, "_rpt_tail_jtot_atol_probe_config",
            lambda path: jtot_prepared)
        monkeypatch.setattr(module, "_activate_native_error_test_runtime",
            lambda *args, **kwargs: pytest.fail("jtot-atol mode must retain the public solver"))
    else:
        c = rpt_tail_stable_ocp_probe_contract(approved=True)
        config_path = _write_native_error_contract(tmp_path, c)
        block = c["positive_current_candidate"]["rpt_stable_ocp_probe"]
        source_context = dict(c["positive_current_candidate"]["rpt_failure_context"])
        source_context.update(
            execution_approved=True,
            authorization=block["authorization"],
            budget_consumed=False,
            source_code_sha256={
                relative: block["source_code_sha256"][relative]
                for relative in module.RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE
            },
        )
        stable_effective = json.loads((module.PROJECT_ROOT
            / source_context["base_derivative_context_contract"]).read_text(encoding="utf-8"))
        stable_effective.update(execution_approved=True,
            execution_authorization=block["authorization"], budget_consumed=False)
        source_manifest = json.loads((module.PROJECT_ROOT
            / source_context["source_manifest"]).read_text(encoding="utf-8"))
        stable_prepared = {
            "block": block, "config": stable_effective,
            "source_context": source_context,
            "source_evidence": {"source_manifest": source_manifest},
        }
        monkeypatch.setattr(module, "_rpt_tail_stable_ocp_probe_config",
            lambda path: stable_prepared, raising=False)
    for key, value in {
        "SLURM_JOB_ID": "mock-job", "SLURM_JOB_PARTITION": "CPUcompute",
        "SLURM_CPUS_PER_TASK": "4", "SLURMD_NODENAME": "c10",
    }.items():
        monkeypatch.setenv(key, value)

    base = {"seven_d_log10": [0.0] * 7, "solver": {"rtol": 1e-7, "atol": 1e-12}}
    domain = {"amount_tolerance_mol": 2e-9, "volume_tolerance_m3": 1e-11,
        "ec_partial_molar_volume_m3_mol": 6.667e-5}
    monkeypatch.setattr(module, "_runtime_versions", lambda: module.IDAKLU_VERSIONS.copy())
    monkeypatch.setattr(module, "_validate_runtime_versions", lambda versions: None)
    monkeypatch.setattr(module, "_load_inputs", lambda config: (base, domain))
    solver_provenance = {"kind": "IDAKLUSolver", "method_differences": [],
        "reference_casadi_solver": {}, "rtol": 1e-7, "atol": 1e-12,
        "effective_options": {f"option_{index}": index for index in range(36)}}
    solver = object()
    monkeypatch.setattr(module, "_make_solver", lambda *a, **k: (solver, solver_provenance))
    monkeypatch.setattr(module, "_require_compute_job", lambda: None)
    monkeypatch.setattr(module, "corrected_spatial_averages", lambda: nullcontext())
    monkeypatch.setattr(module, "capture_solution_time_failure", lambda callback: nullcontext())
    monkeypatch.setattr(module, "load_cell_1_rpt_reference_voltages", lambda **k: object())
    batches = [{"batch_index": i, "kind": "pulse_point", "mode_c_rate": .5,
        "steps": [{"phase": f"step_{i}_{j}"} for j in range(4)]} for i in range(20)]
    monkeypatch.setattr(module, "nominal_rpt_batch_plan", lambda *a, **k: {"batches": batches})

    source_state = object()
    checkpoint_calls = []
    checkpoint = SimpleNamespace(native_state=source_state, provenance={"batch_index": 10},
        handoff="handoff", boundary="boundary", mechanical_lam_increment_mol=0.0,
        source_metadata={"source_slurm_job_id": "39394", "source_case": "positive_current_candidate",
            "source_batch_index": 10, "full_rpt_protocol_complete": False})
    monkeypatch.setattr(module, "load_coupled_checkpoint", lambda **kwargs: (
        checkpoint_calls.append(kwargs) or checkpoint))
    candidate_parameters = {"Negative electrode OCP [V]": "original OCP", "unrelated": 4.0,
        "Lithium metal partial molar volume [m3.mol-1]": 1.7e-5}
    source_manifest = json.loads(
        (module.PROJECT_ROOT / TAIL_SOURCE_ARTIFACTS["source_manifest"]).read_text(encoding="utf-8"))
    bundle = {key: source_manifest[key] for key in ("posterior_sha256", "observation_sha256")}
    monkeypatch.setattr(module, "_candidate", lambda *a, **k: (
        SimpleNamespace(parameter_values=candidate_parameters),
        SimpleNamespace(max_step_duration="48 hours", var_pts={}), bundle))

    def write_runtime_manifest(output, *args):
        (output / "source_manifest.json").write_text(
            json.dumps({"runtime_sources_sha256": {}}), encoding="utf-8")
    monkeypatch.setattr(module, "_write_runtime_manifest", write_runtime_manifest)

    runner_calls, saves = [], []
    expected_jtot_audit = [{
        "run_key": "rpt100_batch_11", "step_index": index,
        "phase": f"step_{index}", "model_name": f"synthetic_model_{index}",
        "model_identity": 1000 + index, "state_count": 180,
        "rhs_count": 152, "alg_count": 28,
        "state_indices": [152, 153, 154, 155, 156],
        "variable_name": "Negative electrode interfacial current density",
        "variable_aliases": [f"jtot_{entry}" for entry in range(5)],
        "scale": 1.0, "reference": 0.0, "initial_source": "model.atol",
        "base_atol": 1e-12, "negative_jtot_atol_a_m2": 1e-10,
        "unchanged_count": 175, "applied_before_solver_setup": True,
        "model_atol_values_at_state_indices": [1e-10] * 5,
    } for index in range(step_count)]

    class FakeRunner:
        def __init__(self, **kwargs):
            runner_calls.append({"init": kwargs})
            self.callback = kwargs["progress_callback"]
            if mode in ("jtot_atol", "jtot_atol_missing_audit"):
                self.negative_jtot_atol_audit = (
                    expected_jtot_audit if mode == "jtot_atol" else [])

        def run_coupled_rpt_batch(self, **kwargs):
            runner_calls[-1]["call"] = kwargs
            for i in range(step_count):
                self.callback({"event": "solver_step_started", "phase": f"step_{i}"})
            failure_context = {"returned_y_count": 180, "returned_yp_count": 180,
                "failed_Newton_state_claimed": False, "physical_acceptance_checked": False}
            return {"cycle_number": 100, "batch": kwargs["batch"],
                "accepted_for_continuation": accepted,
                "status": "completed" if accepted else "cycle_solver_failed",
                "forward": {"status": "completed" if accepted else "failed",
                    "solver_error_event": None if accepted else {
                        "type": "SolverError", "message": "synthetic failure",
                        "idaklu_failure_context": failure_context}}}

    monkeypatch.setattr(module, "JouleMj1WettedDomainForward", FakeRunner)
    monkeypatch.setattr(module, "_record", lambda solved, *args: solved)
    monkeypatch.setattr(module, "_save_accepted_response_state", lambda *args: saves.append(args[-1]))
    if mode == "stable_ocp":
        stable_parameters = {"Negative electrode OCP [V]": "stable OCP", "unrelated": 4.0,
            "Lithium metal partial molar volume [m3.mol-1]": 1.7e-5}
        wrapper_calls = []
        monkeypatch.setattr(module, "_candidate_ocp_parameter_values",
            lambda pybamm, values: (wrapper_calls.append((pybamm, values)) or stable_parameters))
        expected_parameters = stable_parameters
    else:
        monkeypatch.setattr(module, "_candidate_ocp_parameter_values",
            lambda *args, **kwargs: pytest.fail("legacy public/private mode changed OCP binding"))
        expected_parameters = candidate_parameters

    output = tmp_path / "rpt_failure_context"
    mode_flag = ("--rpt-tail-failure-context" if mode == "public" else (
        "--rpt-tail-native-error-test" if mode == "native" else (
        "--rpt-tail-corrected-trial" if mode == "corrected_trial" else "--rpt-tail-stable-ocp")))
    if mode in ("jtot_atol", "jtot_atol_missing_audit"):
        mode_flag = "--rpt-tail-jtot-atol-probe"
    code = module.main(["--config", str(config_path), "--output-dir", str(output), mode_flag])
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert len(checkpoint_calls) == len(runner_calls) == 1
    assert checkpoint_calls[0]["source_run"] == TAIL_SOURCE_RUN
    assert checkpoint_calls[0]["batch_index"] == 10
    assert checkpoint_calls[0]["completed_cycle"] == 100
    assert checkpoint_calls[0]["source_state"] == TAIL_SOURCE_ARTIFACTS["source_state"]
    assert runner_calls[0]["init"]["positive_current_candidate"] is True
    assert runner_calls[0]["init"]["capture_idaklu_failure_context"] is True
    assert runner_calls[0]["init"]["solver"] is solver
    assert runner_calls[0]["init"]["full_parameter_values"] is expected_parameters
    assert runner_calls[0]["call"]["starting_solution"] is source_state
    assert runner_calls[0]["call"]["batch"]["batch_index"] == 11
    assert len(runner_calls[0]["call"]["batch"]["steps"]) == 4
    assert summary["rpt_batch_attempts"] == 1
    assert summary["rpt_step_attempts"] == step_count
    assert summary["rpt_protocol_attempts"] == summary["m_cycle_attempts"] == 0
    assert summary["full_rpt_protocol_complete"] is False
    assert summary["next_m_cycle"] is None
    assert summary["attempts"][0]["case"] == "positive_current_candidate"
    if mode == "native":
        assert summary["purpose"] == module.RPT_TAIL_NATIVE_ERROR_TEST_PURPOSE
        assert summary["rpt_tail_native_error_test"]["source_batch_index"] == 10
        assert summary["rpt_tail_native_error_test"]["diagnostic_batch_index"] == 11
        assert summary["rpt_tail_native_error_test"]["public_39400_failure_reproduced"] is False
        assert summary["rpt_tail_native_error_test"]["wheel_binary_equivalence_verified"] is False
        assert summary["native_error_test_capture"]["native_idas"][
            "runtime_loaded_files"]["new_idas_observed"] is True
        manifest = json.loads((output / "source_manifest.json").read_text())
        capture = manifest["native_error_test_capture"]
        assert capture["runtime_dependency_mapping_verified"] is False
        assert capture["private_dependency_mapping_verified"] is True
    if mode == "corrected_trial":
        assert summary["purpose"] == module.RPT_TAIL_CORRECTED_TRIAL_PURPOSE
        assert summary["rpt_tail_corrected_trial"]["source_batch_index"] == 10
        assert summary["rpt_tail_corrected_trial"]["diagnostic_batch_index"] == 11
        assert summary["rpt_tail_corrected_trial"]["private_runtime_import_verified"] is True
        assert summary["rpt_tail_corrected_trial"]["failed_Newton_state_claimed"] is False
        assert summary["rpt_tail_corrected_trial"]["physical_acceptance_checked"] is False
        assert len(activated) == 1
        assert activated[0] == output.resolve() / "idas_corrected_trial.json"
        assert not (output / "idas_corrected_trial.json").exists()
        manifest = json.loads((output / "source_manifest.json").read_text())
        capture = manifest["native_error_test_capture"]
        assert capture["private_dependency_mapping_verified"] is True
        assert manifest["rpt_tail_corrected_trial"]["maximum_rpt_step_attempts"] == 4
        assert manifest["rpt_tail_corrected_trial"]["full_rpt_protocol_complete"] is False
    if mode == "stable_ocp":
        assert summary["purpose"] == module.RPT_TAIL_STABLE_OCP_PROBE_PURPOSE
        assert summary["rpt_tail_stable_ocp_probe"]["source_batch_index"] == 10
        assert summary["rpt_tail_stable_ocp_probe"]["diagnostic_batch_index"] == 11
        assert summary["rpt_tail_stable_ocp_probe"]["constant_ocp_evaluation"] == "original"
        assert summary["rpt_tail_stable_ocp_probe"]["state_dependent_ocp_evaluation"] == (
            "stable_equivalent_candidate")
        assert wrapper_calls == [(fake_pybamm, candidate_parameters)]
        assert candidate_parameters == {
            "Negative electrode OCP [V]": "original OCP", "unrelated": 4.0,
            "Lithium metal partial molar volume [m3.mol-1]": 1.7e-5}
        assert runner_calls[0]["init"]["full_parameter_values"][
            "Lithium metal partial molar volume [m3.mol-1]"] == 1.7e-5
        manifest = json.loads((output / "source_manifest.json").read_text())
        assert manifest["rpt_tail_stable_ocp_probe"]["source_batch_index"] == 10
        assert manifest["rpt_tail_stable_ocp_probe"]["diagnostic_batch_index"] == 11
    if mode == "jtot_atol":
        assert summary["purpose"] == module.RPT_TAIL_JTOT_ATOL_PROBE_PURPOSE
        assert runner_calls[0]["init"]["negative_jtot_atol_a_m2"] == 1e-10
        assert runner_calls[0]["init"]["solver"] is solver
        assert runner_calls[0]["init"]["positive_current_candidate"] is True
        assert runner_calls[0]["init"]["full_parameter_values"] is candidate_parameters
        method_summary = summary["rpt_tail_jtot_atol_probe"]
        assert method_summary["base_atol"] == 1e-12
        assert method_summary["negative_jtot_atol_a_m2"] == 1e-10
        assert method_summary["target_state_indices"] == [152, 153, 154, 155, 156]
        assert method_summary["expected_unchanged_atol_entries"] == 175
        assert summary["effective_solver"]["rtol"] == 1e-7
        assert summary["effective_solver"]["atol"] == 1e-12
        assert len(summary["effective_solver"]["effective_options"]) == 36
        audit = method_summary["negative_jtot_atol_audit"]
        assert audit == expected_jtot_audit
        assert all(row["state_indices"] == [152, 153, 154, 155, 156]
            and row["unchanged_count"] == 175
            and row["applied_before_solver_setup"] is True
            for row in audit)
        assert method_summary["precision_equivalence_claimed"] is False
        assert method_summary["error_control_changed"] is True
        assert "native_error_test_capture" not in summary
        manifest = json.loads((output / "source_manifest.json").read_text())
        method_manifest = manifest["rpt_tail_jtot_atol_probe"]
        assert method_manifest["negative_jtot_atol_audit"] == expected_jtot_audit
        assert method_manifest["maximum_m_cycle_attempts"] == 0
        assert method_manifest["full_rpt_protocol_complete"] is False
        assert method_manifest["rtol_and_36_idaklu_options_changed"] is False
        assert method_manifest["precision_equivalence_claimed"] is False
    if mode == "jtot_atol_missing_audit":
        assert accepted and step_count == 4
        assert code == 1 and summary["status"] == "execution_error"
        assert "requires four matching per-step mapping audits" in summary["failure_message"]
        assert saves == [] and not list(output.glob("*state.pkl"))
        return
    if accepted and step_count == 4:
        assert code == 0 and summary["status"] == "diagnostic_batch_accepted"
        assert saves == ["rpt100_batch_11"]
        if mode == "stable_ocp":
            assert summary["rpt_tail_stable_ocp_probe"]["rpt_tail_complete"] is False
            assert summary["rpt_tail_stable_ocp_probe"]["next_m_cycle"] is None
    elif accepted:
        assert code == 1 and summary["status"] == "execution_error"
        assert "all four batch steps" in summary["failure_message"]
        assert saves == [] and not list(output.glob("*state.pkl"))
    else:
        assert code == 1 and summary["status"] == "stopped_at_rpt_batch_failure"
        assert saves == [] and not list(output.glob("*state.pkl"))
        context = json.loads((output / "idaklu_failure_context.json").read_text())
        assert context["returned_y_count"] == context["returned_yp_count"] == 180
        assert context["failed_Newton_state_claimed"] is False
        assert context["physical_acceptance_checked"] is False


def test_rpt_tail_failure_context_has_a_slurm_mode():
    script = (module.PROJECT_ROOT / "slurm/joule_mj1_7d_rpt_diagnostic.sbatch").read_text()
    assert "--rpt-tail-failure-context" in script
    assert "rpt_tail_failure_context)" in script


def _canonical_sha256(value):
    import hashlib

    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


NATIVE_IDAS_RUN = (
    "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
    "dfn_expression_audit/ocp_candidate/rpt_probe/native_build/39359"
)
PUBLIC_TAIL_FAILURE_RUN = (
    "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
    "dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_tail/failure_context/39400"
)


def rpt_tail_native_error_test_contract(*, approved=False):
    c = json.loads((module.PROJECT_ROOT
        / "configs/joule_mj1_7d_native_error_test.json").read_text(encoding="utf-8"))
    public_block = c["positive_current_candidate"]["rpt_failure_context"]
    nls_build = f"{NATIVE_IDAS_RUN}/build_manifest.json"
    nls_import = f"{NATIVE_IDAS_RUN}/logs/import_check.json"
    nls_terminal = f"{NATIVE_IDAS_RUN}/terminal_audit.json"
    idas_library = f"{NATIVE_IDAS_RUN}/prefix/lib/libsundials_idas.so.6.3.0"
    public_report = f"{PUBLIC_TAIL_FAILURE_RUN}/terminal_audit.json"
    block = {
        "purpose": "cell_1_positive_current_rpt_native_error_test",
        "execution_approved": approved,
        "authorization": ({"source": "test-only native error-test authorization",
            "scope": "mock batch11 observer wiring only"} if approved else None),
        "budget_consumed": False,
        "source_failure_context": "positive_current_candidate.rpt_failure_context",
        "source_failure_context_sha256": _canonical_sha256(public_block),
        "source_code_sha256": {
            relative: module._sha256(module.PROJECT_ROOT / relative)
            for relative in TAIL_SOURCE_CODE
        },
        "public_39400_execution_source_sha256": public_block["source_code_sha256"],
        "nls_build_manifest": nls_build,
        "nls_build_manifest_sha256": module._sha256(module.PROJECT_ROOT / nls_build),
        "nls_import_check": nls_import,
        "nls_import_check_sha256": module._sha256(module.PROJECT_ROOT / nls_import),
        "nls_terminal_audit": nls_terminal,
        "nls_terminal_audit_sha256": module._sha256(module.PROJECT_ROOT / nls_terminal),
        "idas_library": idas_library,
        "idas_library_sha256": module._sha256(module.PROJECT_ROOT / idas_library),
        "public_reference_report": public_report,
        "public_reference_report_sha256": module._sha256(module.PROJECT_ROOT / public_report),
    }
    c["positive_current_candidate"]["rpt_native_error_test"] = block
    return c


STABLE_OCP_SOURCE_CODE = (
    *module.RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE,
    "src/degradation/joule_mj1_ocp_expression.py",
    "scripts/joule_mj1_7d_failure_equations.py",
    "configs/cell_specs/lg_mj1_spec.py",
)


def rpt_tail_stable_ocp_probe_contract(*, approved=False):
    c = json.loads((module.PROJECT_ROOT
        / "configs/joule_mj1_7d_native_error_test.json").read_text(encoding="utf-8"))
    source_context = c["positive_current_candidate"]["rpt_failure_context"]
    block = {
        "purpose": "cell_1_positive_current_rpt_stable_ocp_probe",
        "execution_approved": approved,
        "authorization": ({"source": "test-only authorization",
            "scope": "mock stable OCP batch wiring only"} if approved else None),
        "budget_consumed": False,
        "source_failure_context": "positive_current_candidate.rpt_failure_context",
        "source_failure_context_sha256": _canonical_sha256(source_context),
        "source_code_sha256": {
            relative: module._sha256(module.PROJECT_ROOT / relative)
            for relative in STABLE_OCP_SOURCE_CODE
        },
        "public_39400_execution_source_sha256": source_context["source_code_sha256"],
        "constant_ocp_evaluation": "original",
        "state_dependent_ocp_evaluation": "stable_equivalent_candidate",
    }
    c["positive_current_candidate"]["rpt_stable_ocp_probe"] = block
    return c


def rpt_tail_jtot_atol_probe_contract(*, approved=False):
    c = native_error_test_contract(approved=False)
    source_context = c["positive_current_candidate"]["rpt_failure_context"]
    block = {
        "purpose": module.RPT_TAIL_JTOT_ATOL_PROBE_PURPOSE,
        "method_approved": True,
        "method_authorization": {
            "source": "test-only method authorization",
            "scope": "CLI and substitute-runner wiring tests only",
        },
        "execution_approved": approved,
        "authorization": ({
            "source": "test-only execution authorization",
            "scope": "substitute-runner batch-11 wiring only; no numerical solver",
        } if approved else None),
        "budget_consumed": False,
        "source_failure_context": module.RPT_TAIL_JTOT_ATOL_PROBE_SOURCE_CONTEXT,
        "source_failure_context_sha256": _canonical_sha256(source_context),
        "public_39400_execution_source_sha256": source_context["source_code_sha256"],
        "source_code_sha256": {
            relative: module._sha256(module.PROJECT_ROOT / relative)
            for relative in module.RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE
        },
        "candidate_parameter_key": module.RPT_TAIL_JTOT_ATOL_PROBE_CANDIDATE_KEY,
        "negative_jtot_atol_a_m2": 1e-10,
        "base_atol": 1e-12,
    }
    c["positive_current_candidate"]["rpt_jtot_atol_probe"] = block
    return c


def test_registered_rpt_tail_jtot_atol_block_preserves_closed_39627():
    c = json.loads((module.PROJECT_ROOT
        / "configs/joule_mj1_7d_native_error_test.json").read_text(encoding="utf-8"))
    block = c["positive_current_candidate"]["rpt_jtot_atol_probe"]
    source = c["positive_current_candidate"]["rpt_failure_context"]
    assert block["purpose"] == module.RPT_TAIL_JTOT_ATOL_PROBE_PURPOSE
    assert block["method_approved"] is True
    assert block["execution_approved"] is False
    assert block["authorization"]["source"].startswith("Explicit user approval call_dded42")
    assert block["budget_consumed"]["slurm_job_id"] == "39627"
    assert block["budget_consumed"]["state"] == "COMPLETED"
    assert block["budget_consumed"]["accepted_batches"] == 1
    assert block["budget_consumed"]["rpt_step_attempts"] == 4
    assert block["budget_consumed"]["unused_budget_reusable"] is False
    assert block["candidate_parameter_key"] == "negative_jtot_atol_a_m2"
    assert block["negative_jtot_atol_a_m2"] == 1e-10
    assert block["base_atol"] == 1e-12
    assert block["source_failure_context"] == "positive_current_candidate.rpt_failure_context"
    assert source["execution_approved"] is False
    assert source["budget_consumed"]["slurm_job_id"] == "39400"
    assert source["budget_consumed"]["state"] == "FAILED"
    assert source["budget_consumed"]["unused_budget_reusable"] is False


def test_registered_stable_ocp_block_is_closed_and_freezes_the_eleven_sources(monkeypatch):
    path = module.PROJECT_ROOT / "configs/joule_mj1_7d_native_error_test.json"
    c = json.loads(path.read_text(encoding="utf-8"))
    block = c["positive_current_candidate"]["rpt_stable_ocp_probe"]
    assert block["purpose"] == module.RPT_TAIL_STABLE_OCP_PROBE_PURPOSE
    assert block["execution_approved"] is False
    assert block["authorization"]["source"].startswith("Explicit user approval")
    assert block["budget_consumed"]["slurm_job_id"] == "39426"
    assert block["budget_consumed"]["state"] == "FAILED"
    assert block["budget_consumed"]["unused_budget_reusable"] is False
    assert set(block["source_code_sha256"]) == set(STABLE_OCP_SOURCE_CODE)
    assert block["public_39400_execution_source_sha256"] == c[
        "positive_current_candidate"]["rpt_failure_context"]["source_code_sha256"]
    assert block["constant_ocp_evaluation"] == "original"
    assert block["state_dependent_ocp_evaluation"] == "stable_equivalent_candidate"
    monkeypatch.setattr(module, "_sha256",
        lambda *a, **k: pytest.fail("checked source SHA before execution authorization"))
    with pytest.raises(ValueError, match="execution_approved"):
        module._rpt_tail_stable_ocp_probe_config(path)


def test_rpt_tail_native_error_test_closed_gate_refuses_before_hashing_or_activation(
    tmp_path, monkeypatch,
):
    path = _write_native_error_contract(
        tmp_path, rpt_tail_native_error_test_contract(approved=False))
    monkeypatch.setattr(module, "_sha256",
        lambda *a, **k: pytest.fail("hashed before native execution approval"))
    monkeypatch.setattr(module, "_native_error_test_inputs",
        lambda *a, **k: pytest.fail("private build inputs read before native execution approval"))
    monkeypatch.setattr(module, "_activate_native_error_test_runtime",
        lambda *a, **k: pytest.fail("private package activation before native execution approval"))
    monkeypatch.setattr(module, "_rpt_tail_failure_context_config",
        lambda *a, **k: pytest.fail("batch10 inputs read before native execution approval"))

    with pytest.raises(ValueError, match="execution_approved"):
        module._rpt_tail_native_error_test_config(path)


def test_rpt_tail_source_block_override_requires_the_native_gate_capability():
    with pytest.raises(ValueError, match="verified native error-test gate"):
        module._rpt_tail_failure_context_config("unused.json", block_override={})


def _rpt_tail_native_error_evidence(block):
    return {key: json.loads((module.PROJECT_ROOT / block[key]).read_text(encoding="utf-8"))
        for key in module.RPT_TAIL_NATIVE_ERROR_TEST_ARTIFACTS
        if key != "public_reference_report"} | {
            "public_reference_report": json.loads((module.PROJECT_ROOT
                / block["public_reference_report"]).read_text(encoding="utf-8"))
        }


def test_rpt_tail_native_error_test_static_evidence_binds_both_closed_jobs():
    c = rpt_tail_native_error_test_contract(approved=True)
    block = c["positive_current_candidate"]["rpt_native_error_test"]
    evidence = _rpt_tail_native_error_evidence(block)
    capture = c["rpt_capture"]
    source = c["positive_current_candidate"]["rpt_failure_context"]

    module._validate_rpt_tail_native_error_test_evidence(block, source, capture, evidence)

    evidence["nls_build_manifest"]["slurm_job_id"] = "39358"
    with pytest.raises(ValueError, match="39359 IDAS build manifest"):
        module._validate_rpt_tail_native_error_test_evidence(block, source, capture, evidence)
    evidence["nls_build_manifest"]["slurm_job_id"] = "39359"
    evidence["nls_terminal_audit"]["new_IDAS_library"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="39359 terminal audit"):
        module._validate_rpt_tail_native_error_test_evidence(block, source, capture, evidence)


def test_rpt_tail_native_error_test_rejects_changed_current_source_or_reopened_history(
    tmp_path, monkeypatch,
):
    c = rpt_tail_native_error_test_contract(approved=True)
    block = c["positive_current_candidate"]["rpt_native_error_test"]
    block["source_code_sha256"][TAIL_SOURCE_CODE[0]] = "0" * 64
    path = _write_native_error_contract(tmp_path, c)
    with pytest.raises(ValueError, match="source-code SHA differs"):
        module._rpt_tail_native_error_test_config(path)

    c = rpt_tail_native_error_test_contract(approved=True)
    c["rpt_capture"]["budget_consumed"]["unused_steps_reusable"] = True
    path = _write_native_error_contract(tmp_path, c)
    monkeypatch.setattr(module, "_sha256",
        lambda *a, **k: pytest.fail("hashed after detecting reopened historical capture budget"))
    with pytest.raises(ValueError, match="39303 native capture budget must remain closed"):
        module._rpt_tail_native_error_test_config(path)


def test_rpt_tail_native_error_test_adapter_overlays_only_the_new_gate_and_idas_path(
    tmp_path, monkeypatch,
):
    c = rpt_tail_native_error_test_contract(approved=True)
    path = _write_native_error_contract(tmp_path, c)
    block = c["positive_current_candidate"]["rpt_native_error_test"]
    original_source = c["positive_current_candidate"]["rpt_failure_context"]
    old_capture = c["rpt_capture"]
    base_path = module.PROJECT_ROOT / module.NATIVE_ERROR_TEST_BASE_CONFIG
    base = json.loads(base_path.read_text(encoding="utf-8"))
    effective = dict(base)
    effective.update(execution_approved=True,
        execution_authorization=block["authorization"], budget_consumed=False)
    import_check = json.loads((module.PROJECT_ROOT / old_capture["import_check"]).read_text(
        encoding="utf-8"))
    seen = {}

    def base_inputs(effective_root):
        seen["capture"] = effective_root["rpt_capture"]
        assert effective_root["rpt_capture"]["execution_approved"] is True
        assert effective_root["rpt_capture"]["budget_consumed"] is False
        assert effective_root["rpt_capture"]["diagnostic_source_sha256"] == block[
            "source_code_sha256"]["scripts/joule_mj1_7d_rpt_diagnostic.py"]
        assert effective_root["rpt_capture"]["slurm_source_sha256"] == block[
            "source_code_sha256"]["slurm/joule_mj1_7d_rpt_diagnostic.sbatch"]
        capture = effective_root["rpt_capture"]
        evidence = {
            "base_derivative_context_contract": old_capture["base_derivative_context_contract"],
            "base_derivative_context_contract_sha256": old_capture[
                "base_derivative_context_contract_sha256"],
            "build_manifest_sha256": old_capture["build_manifest_sha256"],
            "export_audit_sha256": old_capture["export_audit_sha256"],
            "import_check_sha256": old_capture["import_check_sha256"],
            "terminal_audit_sha256": old_capture["terminal_audit_sha256"],
            "symbol_localization_policy": old_capture["symbol_localization_policy"],
            "method": "original OCP and frozen IDAKLU options",
        }
        return effective, capture, evidence, import_check

    monkeypatch.setattr(module, "_native_error_test_inputs", base_inputs)
    prepared = module._rpt_tail_native_error_test_config(path)
    assert prepared["config"]["effective_solver"] == base["effective_solver"]
    assert prepared["source_context"]["source_batch_index"] == 10
    assert prepared["source_context"]["diagnostic_batch_index"] == 11
    assert prepared["source_context"]["source_artifact_sha256"] == original_source[
        "source_artifact_sha256"]
    expected_ld = os.pathsep.join((
        str((module.PROJECT_ROOT / block["idas_library"]).resolve().parent),
        import_check["environment"]["LD_LIBRARY_PATH"],
    ))
    assert prepared["import_check"]["environment"]["LD_LIBRARY_PATH"] == expected_ld
    env = module._native_error_test_environment(prepared["capture"], prepared["import_check"])
    assert env["LD_LIBRARY_PATH"] == expected_ld
    assert prepared["idas_provenance"]["wheel_binary_equivalence_verified"] is False
    assert all("libsundials_idas" not in row
        for row in prepared["idas_provenance"]["reused_private_libraries"])


def test_rpt_tail_native_error_test_has_a_slurm_mode():
    script = (module.PROJECT_ROOT / "slurm/joule_mj1_7d_rpt_diagnostic.sbatch").read_text()
    assert "rpt_tail_native_error_test)" in script
    assert "--rpt-tail-native-error-test" in script
    assert '"$MODE" == "rpt_tail_native_error_test"' in script


def rpt_tail_corrected_trial_capture_contract(*, approved=False):
    c = json.loads((module.PROJECT_ROOT
        / "configs/joule_mj1_7d_native_error_test.json").read_text(encoding="utf-8"))
    source_context = c["positive_current_candidate"]["rpt_failure_context"]
    observer = c["positive_current_candidate"]["corrected_trial_observer"]
    # Mock the original prepared experiment; keep the live 39486 record closed.
    observer.update(
        implementation_status="C_only_built_static_exports_verified_runtime_unverified",
        runtime_verified=False,
    )
    build_run = (
        "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
        "dfn_expression_audit/ocp_candidate/rpt_probe/native_build/39449"
    )
    artifacts = {
        "build_manifest": f"{build_run}/build_manifest.json",
        "static_public_export_audit": f"{build_run}/logs/static_public_export_audit.json",
        "terminal_audit": f"{build_run}/terminal_audit.json",
        "idas_library": f"{build_run}/prefix/lib/libsundials_idas.so.6.3.0",
    }
    block = {
        "purpose": module.RPT_TAIL_CORRECTED_TRIAL_PURPOSE,
        "execution_approved": approved,
        "authorization": ({"source": "test-only corrected-trial authorization",
            "scope": "mock batch11 corrected-trial capture only"} if approved else None),
        "budget_consumed": False,
        "resources": {
            "partition": "CPUcompute", "node": "c10", "cpus_per_task": 4,
            "job_time_limit": "24:00:00", "requeue": False,
        },
        "source_failure_context": "positive_current_candidate.rpt_failure_context",
        "source_failure_context_sha256": _canonical_sha256(source_context),
        "public_39400_execution_source_sha256": source_context["source_code_sha256"],
        "source_code_sha256": {
            relative: module._sha256(module.PROJECT_ROOT / relative)
            for relative in module.RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE
        } | {
            "src/degradation/joule_mj1_idas_error_test.py": module._sha256(
                module.PROJECT_ROOT / "src/degradation/joule_mj1_idas_error_test.py"),
            "src/degradation/joule_mj1_idaklu_diagnostic.py": module._sha256(
                module.PROJECT_ROOT / "src/degradation/joule_mj1_idaklu_diagnostic.py"),
        },
        **artifacts,
        **{f"{key}_sha256": module._sha256(module.PROJECT_ROOT / relative)
            for key, relative in artifacts.items()},
    }
    observer["rpt_capture"] = block
    return c


def test_rpt_tail_corrected_trial_closed_gate_refuses_before_sources_runtime_or_output(
    tmp_path, monkeypatch,
):
    path = _write_native_error_contract(
        tmp_path, rpt_tail_corrected_trial_capture_contract(approved=False))
    monkeypatch.setattr(module, "_sha256",
        lambda *a, **k: pytest.fail("hashed source or artifacts before corrected-trial approval"))
    monkeypatch.setattr(module, "_rpt_tail_failure_context_config",
        lambda *a, **k: pytest.fail("loaded 39394 source before corrected-trial approval"))
    monkeypatch.setattr(module, "_activate_native_error_test_runtime",
        lambda *a, **k: pytest.fail("imported private runtime before corrected-trial approval"))
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="execution_approved"):
        module.main(["--config", str(path), "--output-dir", str(output),
            "--rpt-tail-corrected-trial"])
    assert not output.exists()


def test_registered_corrected_trial_capture_is_closed_and_binds_39449_static_artifacts(
    monkeypatch,
):
    c = json.loads((module.PROJECT_ROOT
        / "configs/joule_mj1_7d_native_error_test.json").read_text(encoding="utf-8"))
    observer = c["positive_current_candidate"]["corrected_trial_observer"]
    block = observer["rpt_capture"]
    assert observer["method_approved"] is True
    assert observer["execution_approved"] is False
    assert observer["runtime_verified"] is True
    assert "failed39486 only" in observer["runtime_verification_scope"]
    assert observer["budget_consumed"]["slurm_job_id"] == "39449"
    assert observer["budget_consumed"]["state"] == "COMPLETED"
    assert observer["budget_consumed"]["unused_budget_reusable"] is False
    assert block["execution_approved"] is False
    assert block["authorization"]["source"].startswith("Explicit user approval")
    assert block["budget_consumed"]["slurm_job_id"] == "39486"
    assert block["budget_consumed"]["state"] == "FAILED"
    assert block["budget_consumed"]["corrected_trial_same_call_qualified"] is True
    assert block["budget_consumed"]["unused_budget_reusable"] is False
    assert block["budget_consumed"]["full_RPT_or_next_M_released"] is False
    assert block["purpose"] == module.RPT_TAIL_CORRECTED_TRIAL_PURPOSE
    assert {key: block[key] for key in module.RPT_TAIL_CORRECTED_TRIAL_ARTIFACTS} == (
        module.RPT_TAIL_CORRECTED_TRIAL_ARTIFACTS)
    assert set(block["source_code_sha256"]) == set(
        module.RPT_TAIL_CORRECTED_TRIAL_SOURCE_CODE)
    monkeypatch.setattr(module, "_sha256",
        lambda *a, **k: pytest.fail("hashed artifacts before the registered capture gate opened"))
    with pytest.raises(ValueError, match="execution_approved"):
        module._rpt_tail_corrected_trial_capture_config(
            module.PROJECT_ROOT / "configs/joule_mj1_7d_native_error_test.json")


def test_rpt_tail_corrected_trial_existing_output_refuses_before_runtime_exec(
    tmp_path, monkeypatch,
):
    output = tmp_path / "existing_output"
    output.mkdir()
    (output / "summary.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(module, "_rpt_tail_corrected_trial_capture_config", lambda path: {
        "config": {}, "source_context": {}, "source_evidence": {},
        "capture": {"execution_node": "c10"}, "backend_evidence": {},
        "import_check": {}, "idas_provenance": {}, "block": {},
    })
    monkeypatch.setattr(module, "_require_compute_job", lambda: None)
    monkeypatch.setenv("SLURMD_NODENAME", "c10")
    monkeypatch.setattr(module, "_activate_native_error_test_runtime",
        lambda *a, **k: pytest.fail("re-executed before checking the output directory"))
    with pytest.raises(FileExistsError, match="already contains run artifacts"):
        module.main(["--config", "unused.json", "--output-dir", str(output),
            "--rpt-tail-corrected-trial"])


def test_native_error_test_environment_sets_trial_path_only_for_corrected_mode(
    tmp_path, monkeypatch,
):
    capture = {"native_build_root": "results/mock_native_build",
        "build_manifest_sha256": "a" * 64}
    import_check = {"python_executable": sys.executable,
        "environment": {"LD_LIBRARY_PATH": "/private/idas"}}
    monkeypatch.setenv(module.CORRECTED_TRIAL_PATH_ENV, "/stale/trial.json")
    monkeypatch.setenv("LD_DEBUG", "libs")

    corrected = module._native_error_test_environment(
        capture, import_check, corrected_trial_path=tmp_path / "idas_corrected_trial.json")
    ordinary = module._native_error_test_environment(capture, import_check)

    assert corrected[module.CORRECTED_TRIAL_PATH_ENV] == str(
        (tmp_path / "idas_corrected_trial.json").resolve())
    assert module.CORRECTED_TRIAL_PATH_ENV not in ordinary
    assert "LD_DEBUG" not in corrected and "LD_DEBUG" not in ordinary


@pytest.mark.parametrize("history", [
    "public_capture", "public_failure_context", "native_error_test", "native_build",
])
def test_rpt_tail_corrected_trial_rejects_reopened_history_before_hashing(
    tmp_path, monkeypatch, history,
):
    c = rpt_tail_corrected_trial_capture_contract(approved=True)
    if history == "public_capture":
        c["rpt_capture"]["execution_approved"] = True
    elif history == "public_failure_context":
        c["positive_current_candidate"]["rpt_failure_context"]["execution_approved"] = True
    elif history == "native_error_test":
        c["positive_current_candidate"]["rpt_native_error_test"]["execution_approved"] = True
    else:
        c["build_approved"] = True
    path = _write_native_error_contract(tmp_path, c)
    monkeypatch.setattr(module, "_sha256",
        lambda *a, **k: pytest.fail("hashed after reopening a closed historical execution"))
    monkeypatch.setattr(module, "_rpt_tail_failure_context_config",
        lambda *a, **k: pytest.fail("loaded batch10 source after reopening history"))
    with pytest.raises(ValueError):
        module._rpt_tail_corrected_trial_capture_config(path)


def test_rpt_tail_corrected_trial_rejects_reopened_39400_source_even_with_updated_sha(
    tmp_path, monkeypatch,
):
    c = rpt_tail_corrected_trial_capture_contract(approved=True)
    source = c["positive_current_candidate"]["rpt_failure_context"]
    source.update(execution_approved=True, budget_consumed=False)
    block = c["positive_current_candidate"]["corrected_trial_observer"]["rpt_capture"]
    block["source_failure_context_sha256"] = _canonical_sha256(source)
    path = _write_native_error_contract(tmp_path, c)
    monkeypatch.setattr(module, "_sha256",
        lambda *a, **k: pytest.fail("hashed inputs after detecting an open 39400 source gate"))

    with pytest.raises(ValueError, match="39400 source budget must remain closed"):
        module._rpt_tail_corrected_trial_capture_config(path)


def test_rpt_tail_corrected_trial_has_a_slurm_mode():
    script = (module.PROJECT_ROOT / "slurm/joule_mj1_7d_rpt_diagnostic.sbatch").read_text()
    assert "rpt_tail_corrected_trial)" in script
    assert "--rpt-tail-corrected-trial" in script
    assert '"$MODE" == "rpt_tail_corrected_trial"' in script


def test_rpt_tail_corrected_trial_static_build_evidence_rejects_runtime_claims():
    c = rpt_tail_corrected_trial_capture_contract(approved=True)
    observer = c["positive_current_candidate"]["corrected_trial_observer"]
    block = observer["rpt_capture"]
    evidence = module._load_rpt_tail_corrected_trial_artifacts(block)

    module._validate_rpt_tail_corrected_trial_evidence(block, observer, evidence)

    evidence["terminal_audit"]["runtime_RPT_or_equation_audit_released"] = True
    with pytest.raises(ValueError, match="runtime release"):
        module._validate_rpt_tail_corrected_trial_evidence(block, observer, evidence)


def test_rpt_tail_corrected_trial_adapts_only_the_new_gate_and_uses_39449_idas(
    tmp_path, monkeypatch,
):
    c = rpt_tail_corrected_trial_capture_contract(approved=True)
    path = _write_native_error_contract(tmp_path, c)
    block = c["positive_current_candidate"]["corrected_trial_observer"]["rpt_capture"]
    source_context = c["positive_current_candidate"]["rpt_failure_context"]
    effective = json.loads((module.PROJECT_ROOT
        / module.RPT_TAIL_FAILURE_CONTEXT_BASE_CONTRACT).read_text(encoding="utf-8"))
    effective.update(execution_approved=True,
        execution_authorization=block["authorization"], budget_consumed=False)
    source_manifest = json.loads((module.PROJECT_ROOT
        / source_context["source_manifest"]).read_text(encoding="utf-8"))
    source_evidence = {"source_manifest": source_manifest}
    source_overlay = dict(source_context)
    source_overlay.update(execution_approved=True, authorization=block["authorization"],
        budget_consumed=False, source_code_sha256={
            key: block["source_code_sha256"][key]
            for key in module.RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE})
    observed = {}

    def accept_source(config_path, *, block_override, _corrected_trial_gate_token):
        observed["source_overlay"] = block_override
        observed["gate_token"] = _corrected_trial_gate_token
        return effective, source_overlay, source_evidence

    monkeypatch.setattr(module, "_rpt_tail_failure_context_config", accept_source)
    monkeypatch.setattr(module, "_load_native_error_test_static_inputs", lambda contract: (
        json.loads((module.PROJECT_ROOT / module.NATIVE_ERROR_TEST_BASE_CONFIG).read_text()),
        c["rpt_capture"], {}, json.loads((module.PROJECT_ROOT
            / c["rpt_capture"]["import_check"]).read_text(encoding="utf-8")),
    ))

    prepared = module._rpt_tail_corrected_trial_capture_config(path)

    assert observed["gate_token"] is module._RPT_TAIL_CORRECTED_TRIAL_OVERLAY_TOKEN
    assert observed["source_overlay"]["source_batch_index"] == 10
    assert observed["source_overlay"]["diagnostic_batch_index"] == 11
    assert prepared["source_context"] is source_overlay
    assert prepared["config"]["effective_solver"]["effective_options"] == json.loads(
        (module.PROJECT_ROOT / module.NATIVE_ERROR_TEST_BASE_CONFIG).read_text()
    )["effective_solver"]["effective_options"]
    assert prepared["idas_provenance"]["new_idas_library"]["sha256"] == (
        "ead7ea33e5b7e4674f0daf35eb18c4492296555f4f88d4c85e8bcd938c3cfe15")
    assert prepared["import_check"]["environment"]["LD_LIBRARY_PATH"].split(os.pathsep)[0] == str(
        (module.PROJECT_ROOT / block["idas_library"]).resolve().parent)
    assert prepared["idas_provenance"]["wheel_binary_equivalence_verified"] is False


def test_rpt_tail_stable_ocp_unapproved_refuses_before_source_or_runtime_reads(
    tmp_path, monkeypatch,
):
    path = _write_native_error_contract(
        tmp_path, rpt_tail_stable_ocp_probe_contract(approved=False))
    monkeypatch.setattr(module, "_sha256",
        lambda *a, **k: pytest.fail("hashed source before separate execution approval"))
    monkeypatch.setattr(module, "_rpt_tail_failure_context_config",
        lambda *a, **k: pytest.fail("opened accepted source before separate execution approval"))
    monkeypatch.setattr(module, "_runtime_versions",
        lambda: pytest.fail("probed runtime before separate execution approval"))
    monkeypatch.setattr(module, "_load_inputs",
        lambda *a, **k: pytest.fail("loaded runtime inputs before separate execution approval"))
    output = tmp_path / "unapproved_output"
    with pytest.raises(ValueError, match="execution_approved"):
        module.main(["--config", str(path), "--output-dir", str(output),
            "--rpt-tail-stable-ocp"])
    assert not output.exists()


@pytest.mark.parametrize("drift", [
    "reopened_source", "reopened_private_source", "base_source_sha",
    "public_source_sha", "controller_sha",
])
def test_rpt_tail_stable_ocp_rejects_closed_source_or_provenance_drift(
    tmp_path, monkeypatch, drift,
):
    c = rpt_tail_stable_ocp_probe_contract(approved=True)
    block = c["positive_current_candidate"]["rpt_stable_ocp_probe"]
    source = c["positive_current_candidate"]["rpt_failure_context"]
    if drift == "reopened_source":
        source["execution_approved"] = True
        source["budget_consumed"] = False
        block["source_failure_context_sha256"] = _canonical_sha256(source)
    elif drift == "reopened_private_source":
        private = c["positive_current_candidate"]["rpt_native_error_test"]
        private["execution_approved"] = True
    elif drift == "base_source_sha":
        source["base_derivative_context_contract_sha256"] = "0" * 64
        block["source_failure_context_sha256"] = _canonical_sha256(source)
    elif drift == "public_source_sha":
        block["public_39400_execution_source_sha256"][
            module.RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE[0]] = "0" * 64
    else:
        block["source_code_sha256"][
            "scripts/joule_mj1_7d_rpt_diagnostic.py"] = "0" * 64
    path = _write_native_error_contract(tmp_path, c)
    if drift != "base_source_sha":
        monkeypatch.setattr(module, "_rpt_tail_failure_context_config",
            lambda *a, **k: pytest.fail("accepted source adapter ran after provenance drift"))
    with pytest.raises(ValueError):
        module._rpt_tail_stable_ocp_probe_config(path)


def test_rpt_tail_stable_ocp_uses_only_the_eight_source_adapter_hashes(
    tmp_path, monkeypatch,
):
    c = rpt_tail_stable_ocp_probe_contract(approved=True)
    path = _write_native_error_contract(tmp_path, c)
    original_adapter = module._rpt_tail_failure_context_config
    adapter_calls = []

    def observe_adapter(*args, **kwargs):
        adapter_calls.append((args, kwargs))
        return original_adapter(*args, **kwargs)

    monkeypatch.setattr(module, "_rpt_tail_failure_context_config", observe_adapter)
    prepared = module._rpt_tail_stable_ocp_probe_config(path)
    source = prepared["source_context"]
    assert source["source_batch_index"] == 10
    assert source["diagnostic_batch_index"] == 11
    assert set(source["source_code_sha256"]) == set(
        module.RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE)
    assert set(prepared["source_evidence"]["stable_ocp_source_code_sha256"]) == set(
        STABLE_OCP_SOURCE_CODE)
    assert len(adapter_calls) == 1
    assert adapter_calls[0][1]["_stable_ocp_gate_token"] is (
        module._RPT_TAIL_STABLE_OCP_PROBE_OVERLAY_TOKEN)
    assert adapter_calls[0][1].get("_native_gate_token") is None


def test_stable_ocp_parameter_wrapper_copies_values_and_uses_existing_candidate_factory(
    monkeypatch,
):
    from scripts import joule_mj1_7d_failure_equations as equations

    candidate_factory = object()
    monkeypatch.setattr(equations, "_candidate_ocp_function", lambda: candidate_factory)
    calls = []

    class FakeParameterValues:
        def __init__(self, values):
            self.values = values

        def update(self, values, *, check_already_exists):
            calls.append((values, check_already_exists))
            self.values.update(values)

    v_li = object()
    original = {"Negative electrode OCP [V]": "original", "other": 7,
        "Lithium metal partial molar volume [m3.mol-1]": v_li}
    result = module._candidate_ocp_parameter_values(
        SimpleNamespace(ParameterValues=FakeParameterValues), original)
    assert result is not original
    assert original == {"Negative electrode OCP [V]": "original", "other": 7,
        "Lithium metal partial molar volume [m3.mol-1]": v_li}
    assert result.values["Negative electrode OCP [V]"] is candidate_factory
    assert result.values["Lithium metal partial molar volume [m3.mol-1]"] is v_li
    assert calls == [({"Negative electrode OCP [V]": candidate_factory}, True)]
    assert module.OCP_PROBE_POLICY == {
        "constant_ocp_evaluation": "original",
        "state_dependent_ocp_evaluation": "stable_equivalent_candidate",
    }


def test_rpt_tail_stable_ocp_has_a_slurm_mode():
    script = (module.PROJECT_ROOT / "slurm/joule_mj1_7d_rpt_diagnostic.sbatch").read_text()
    assert "rpt_tail_stable_ocp)" in script
    assert "--rpt-tail-stable-ocp" in script


def test_unapproved_rpt_tail_jtot_atol_mode_refuses_before_sources_runtime_or_output(
    tmp_path, monkeypatch,
):
    config_path = _write_native_error_contract(
        tmp_path, rpt_tail_jtot_atol_probe_contract(approved=False))
    output = tmp_path / "unapproved_jtot_atol"
    for name in (
        "_rpt_tail_failure_context_config", "_require_compute_job", "_runtime_versions",
        "_load_inputs", "load_coupled_checkpoint", "_candidate",
        "JouleMj1WettedDomainForward",
    ):
        monkeypatch.setattr(module, name, lambda *args, _name=name, **kwargs: pytest.fail(
            f"{_name} accessed before the jtot-atol execution gate"))

    with pytest.raises(ValueError, match="execution_approved requires separate authorization"):
        module.main([
            "--config", str(config_path), "--output-dir", str(output),
            "--rpt-tail-jtot-atol-probe",
        ])
    assert not output.exists()


@pytest.mark.parametrize("key,value", [
    ("negative_jtot_atol_a_m2", 2e-10),
    ("base_atol", 2e-12),
    ("candidate_parameter_key", "wrong_key"),
])
def test_rpt_tail_jtot_atol_contract_freezes_the_single_candidate(key, value, tmp_path):
    c = rpt_tail_jtot_atol_probe_contract(approved=True)
    c["positive_current_candidate"]["rpt_jtot_atol_probe"][key] = value
    path = _write_native_error_contract(tmp_path, c)
    with pytest.raises(ValueError, match="RPT tail jtot-atol probe contract differs"):
        module._rpt_tail_jtot_atol_probe_config(path)


def test_rpt_tail_jtot_atol_contract_rejects_reopened_public_source_and_sha_drift(tmp_path):
    c = rpt_tail_jtot_atol_probe_contract(approved=True)
    source = c["positive_current_candidate"]["rpt_failure_context"]
    source["execution_approved"] = True
    c["positive_current_candidate"]["rpt_jtot_atol_probe"][
        "source_failure_context_sha256"] = _canonical_sha256(source)
    path = _write_native_error_contract(tmp_path, c)
    with pytest.raises(ValueError, match="public 39400 source budget must remain closed"):
        module._rpt_tail_jtot_atol_probe_config(path)

    c = rpt_tail_jtot_atol_probe_contract(approved=True)
    c["positive_current_candidate"]["rpt_jtot_atol_probe"][
        "source_code_sha256"][module.RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE[0]] = "0" * 64
    path = _write_native_error_contract(tmp_path, c)
    with pytest.raises(ValueError, match="source-code SHA differs"):
        module._rpt_tail_jtot_atol_probe_config(path)


def test_rpt_tail_jtot_atol_contract_rejects_wrong_batch_source_identity(tmp_path):
    c = rpt_tail_jtot_atol_probe_contract(approved=True)
    source = c["positive_current_candidate"]["rpt_failure_context"]
    source["source_batch_index"] = 9
    c["positive_current_candidate"]["rpt_jtot_atol_probe"][
        "source_failure_context_sha256"] = _canonical_sha256(source)
    path = _write_native_error_contract(tmp_path, c)
    with pytest.raises(ValueError, match="RPT tail failure-context contract differs: source_batch_index"):
        module._rpt_tail_jtot_atol_probe_config(path)


def test_rpt_tail_jtot_atol_adapter_overlays_only_the_new_gate_and_preserves_scalar_solver(
    tmp_path,
):
    config_path = _write_native_error_contract(
        tmp_path, rpt_tail_jtot_atol_probe_contract(approved=True))
    prepared = module._rpt_tail_jtot_atol_probe_config(config_path)
    block = prepared["block"]
    source_context = prepared["source_context"]
    assert block["execution_approved"] is True
    assert source_context["execution_approved"] is True
    assert source_context["authorization"] == block["authorization"]
    assert source_context["budget_consumed"] is False
    assert source_context["source_batch_index"] == 10
    assert source_context["diagnostic_batch_index"] == 11
    base_pilot = json.loads((module.PROJECT_ROOT
        / prepared["config"]["base_pilot_config"]).read_text(encoding="utf-8"))
    assert base_pilot["solver"]["atol"] == 1e-12
    assert base_pilot["solver"]["rtol"] == 1e-7
    assert len(prepared["config"]["effective_solver"]["effective_options"]) == 36
    assert prepared["source_evidence"]["public_39400_execution_source_sha256"] == (
        block["public_39400_execution_source_sha256"])


def test_rpt_tail_jtot_atol_probe_has_a_slurm_mode():
    script = (module.PROJECT_ROOT / "slurm/joule_mj1_7d_rpt_diagnostic.sbatch").read_text()
    assert "rpt_tail_jtot_atol_probe)" in script
    assert "--rpt-tail-jtot-atol-probe" in script
