"""Audit a saved native REST state without integration or an IC solve."""

from __future__ import annotations

import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import traceback

from degradation.joule_mj1_failure_equations import audit_native_return_state
from degradation.joule_mj1_spatial_average import corrected_spatial_averages
from scripts.joule_mj1_7d_pilot import _candidate, _sha256
from scripts.joule_mj1_7d_response import _publish
from scripts.joule_mj1_7d_rpt_diagnostic import _strict_json_equal
from scripts.joule_mj1_7d_rpt_pilot import _require_compute_job


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_idaklu_failure_context"
INPUTS = {
    "base_pilot_config": "configs/joule_mj1_7d_plating_scale_0p00001.json",
    "accessible_domain_contract": "configs/joule_mj1_7d_wetted_domain_pilot.json",
    "source_summary": f"{SOURCE}/summary.json",
    "source_manifest": f"{SOURCE}/source_manifest.json",
    "failure_context": f"{SOURCE}/idaklu_failure_context.json",
    "terminal_audit": f"{SOURCE}/terminal_audit.json",
    "run_submission": f"{SOURCE}_submission.json",
}
PRECISION_PURPOSE = "cell_1_saved_native_expression_precision_audit"
PRECISION_INPUTS = {
    "reference_equations": (
        "results/degradation_priors/cell_1_wetted_domain/"
        "nominal_rpt_equation_audit/equations.json"
    ),
    "reference_static_terminal_audit": (
        "results/degradation_priors/cell_1_wetted_domain/"
        "nominal_rpt_equation_audit/terminal_audit.json"
    ),
    "scalar_precision_reference": (
        "results/degradation_priors/cell_1_wetted_domain/"
        "nominal_rpt_nonlinear_probe/ocp_precision_audit.json"
    ),
}
PRECISION_VARIABLE_NAMES = [
    "Negative particle surface concentration [mol.m-3]",
    "Negative particle surface stoichiometry",
    "Negative electrode open-circuit potential [V]",
]
PERMITTED_SOURCE_DRIFT_PATHS = {
    "scripts/joule_mj1_7d_rpt_diagnostic.py",
    "src/degradation/joule_mj1_7d_comparison.py",
}
OCP_SPEC_PATH = "configs/cell_specs/lg_mj1_spec.py"
INSTALLED_EXPRESSION_SOURCE_FILES = (
    "expression_tree/symbol.py",
    "models/base_model.py",
    "models/submodels/interface/open_circuit_potential/base_ocp.py",
    "models/submodels/particle/base_particle.py",
)
VERSIONS = {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"}
EXPRESSION_VERSIONS = {
    **VERSIONS,
    "casadi": "3.7.2",
    "numpy": "2.3.5",
}


def _validate_contract(c):
    if c.get("budget_consumed") is not False:
        raise ValueError("saved-state audit budget is consumed")
    if type(c.get("execution_approved")) is not bool:
        raise ValueError("execution_approved must be boolean")
    auth = c.get("execution_authorization")
    if c["execution_approved"]:
        if not isinstance(auth, dict) or any(
            type(auth.get(k)) is not str or not auth[k].strip() for k in ("source", "scope")
        ):
            raise ValueError("independent human execution_authorization is required")
    elif auth is not None:
        raise ValueError("unapproved audit cannot carry execution_authorization")
    expected = {
        **INPUTS, "purpose": "cell_1_saved_native_rest_equation_audit", "source_job_id": "39150",
        "reconstruction_attempts": 1, "state_audit_attempts": 1, "ode_solves": 0,
        "algebraic_solves": 0, "consistent_initialisation_solves": 0,
        "rpt_batch_attempts": 0, "m_cycle_attempts": 0,
        "retry_allowed": False, "posterior_training_authorized": False,
        "state_repair_authorized": False,
        "resource_scope": {"partition": "CPUcompute", "cpus_per_task": 4,
                           "job_time_limit": "01:00:00"},
    }
    for k, v in expected.items():
        if not _strict_json_equal(c.get(k), v):
            raise ValueError(f"saved-state audit scope differs: {k}")
    allowed = set(expected) | {k + "_sha256" for k in INPUTS} | {
        "execution_approved", "execution_authorization", "budget_consumed", "variable_names"}
    if set(c) != allowed:
        raise ValueError("unregistered saved-state audit fields")
    names = c.get("variable_names")
    if (not isinstance(names, list) or not 0 < len(names) <= 32
            or any(type(x) is not str or not x.strip() for x in names)
            or len(set(names)) != len(names)):
        raise ValueError("variable_names must be at most32 unique nonempty strings")
    for k in INPUTS:
        h = c.get(k + "_sha256")
        if type(h) is not str or len(h) != 64 or any(x not in "0123456789abcdef" for x in h):
            raise ValueError(f"invalid input SHA: {k}")


def _valid_sha256(value):
    return (type(value) is str and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def _validate_precision_contract(c):
    """Validate the distinct, static-only expression precision contract."""
    if c.get("budget_consumed") is not False:
        raise ValueError("expression precision audit budget is consumed")
    if type(c.get("execution_approved")) is not bool:
        raise ValueError("execution_approved must be boolean")
    auth = c.get("execution_authorization")
    if c["execution_approved"]:
        if not isinstance(auth, dict) or any(
            type(auth.get(key)) is not str or not auth[key].strip()
            for key in ("source", "scope")
        ):
            raise ValueError("independent human execution_authorization is required")
    elif auth is not None:
        raise ValueError("unapproved audit cannot carry execution_authorization")

    expected = {
        **INPUTS,
        **PRECISION_INPUTS,
        "purpose": PRECISION_PURPOSE,
        "source_job_id": "39150",
        "reconstruction_attempts": 1,
        "state_audit_attempts": 1,
        "ode_solves": 0,
        "algebraic_solves": 0,
        "consistent_initialisation_solves": 0,
        "rpt_batch_attempts": 0,
        "m_cycle_attempts": 0,
        "retry_allowed": False,
        "posterior_training_authorized": False,
        "state_repair_authorized": False,
        "resource_scope": {
            "partition": "CPUcompute",
            "cpus_per_task": 4,
            "job_time_limit": "01:00:00",
        },
    }
    for key, value in expected.items():
        if not _strict_json_equal(c.get(key), value):
            raise ValueError(f"expression precision audit scope differs: {key}")

    allowed = set(expected) | {
        key + "_sha256" for key in (*INPUTS, *PRECISION_INPUTS)
    } | {
        "execution_approved", "execution_authorization", "budget_consumed",
        "variable_names", "permitted_source_drift",
    }
    if set(c) != allowed:
        raise ValueError("unregistered expression precision audit fields")
    if c.get("variable_names") != PRECISION_VARIABLE_NAMES:
        raise ValueError("expression precision audit variables differ")

    drift = c.get("permitted_source_drift")
    if not isinstance(drift, dict) or set(drift) != PERMITTED_SOURCE_DRIFT_PATHS:
        raise ValueError("permitted_source_drift must exactly bind the registered source paths")
    for relative, item in drift.items():
        if not isinstance(item, dict) or set(item) != {"reference_sha256", "current_sha256", "reason"}:
            raise ValueError(f"invalid permitted source drift record: {relative}")
        if (not _valid_sha256(item.get("reference_sha256"))
                or not _valid_sha256(item.get("current_sha256"))
                or item["reference_sha256"] == item["current_sha256"]
                or type(item.get("reason")) is not str or not item["reason"].strip()):
            raise ValueError(f"invalid permitted source drift values: {relative}")

    for key in (*INPUTS, *PRECISION_INPUTS):
        if not _valid_sha256(c.get(key + "_sha256")):
            raise ValueError(f"invalid input SHA: {key}")


def _verify_runtime_source_hashes(runtime_sources_sha256, permitted_source_drift=None,
                                  *, project_root=None):
    """Keep every 39150 physical runtime source pinned except explicit new-mode drift."""
    if project_root is None:
        project_root = PROJECT_ROOT
    if not isinstance(runtime_sources_sha256, dict):
        raise ValueError("runtime source hashes are unavailable")
    permitted = {} if permitted_source_drift is None else permitted_source_drift
    if not isinstance(permitted, dict) or not set(permitted) <= set(runtime_sources_sha256):
        raise ValueError("permitted source drift is not present in the 39150 runtime manifest")
    if permitted_source_drift is not None and set(permitted) != PERMITTED_SOURCE_DRIFT_PATHS:
        raise ValueError("permitted source drift paths differ from the expression audit allowlist")

    current_sources_sha256 = {}
    for relative, reference_sha256 in runtime_sources_sha256.items():
        if not _valid_sha256(reference_sha256):
            raise ValueError(f"invalid reference runtime source SHA: {relative}")
        current_sha256 = _sha256(project_root / relative)
        current_sources_sha256[relative] = current_sha256
        record = permitted.get(relative)
        if record is None:
            if current_sha256 != reference_sha256:
                raise ValueError(f"physical runtime source drift: {relative}")
            continue
        if (record.get("reference_sha256") != reference_sha256
                or record.get("current_sha256") != current_sha256
                or current_sha256 == reference_sha256):
            raise ValueError(f"registered physical runtime source drift does not match: {relative}")
    return current_sources_sha256


def _load_inputs(c, *, permitted_source_drift=None):
    data = {}
    for k, relative in INPUTS.items():
        path = PROJECT_ROOT / relative
        if _sha256(path) != c[k + "_sha256"]:
            raise ValueError(f"saved-state input SHA differs: {k}")
        data[k] = json.loads(path.read_text())
    terminal, s, m = data["terminal_audit"], data["source_summary"], data["source_manifest"]
    if (terminal.get("budget_closed") is not True
            or terminal.get("slurm", {}).get("job_id") != "39150"
            or terminal.get("slurm", {}).get("state") != "FAILED"
            or s.get("status") != "stopped_at_rpt_batch_failure"
            or m.get("slurm_job_id") != "39150"):
        raise ValueError("requires closed39150 failure evidence")
    record = s["attempts"][0]["cycles"][0]
    if (record.get("accepted_for_continuation") is not False
            or record["batch"]["batch_index"] != 1
            or len(record["batch"]["steps"]) != 4
            or record["forward"]["failure_step_diagnostic"]["failed_step_index"] != 1
            or record["forward"]["solver_error_event"]["idaklu_failure_context"] != data["failure_context"]):
        raise ValueError("saved context does not match the registered failed REST step")
    data["current_runtime_sources_sha256"] = _verify_runtime_source_hashes(
        m["runtime_sources_sha256"], permitted_source_drift,
    )
    for relative, digest in data["run_submission"]["input_artifact_sha256"].items():
        if _sha256(PROJECT_ROOT / relative) != digest:
            raise ValueError(f"original physical input drift: {relative}")
    submission = data["run_submission"]
    for package, version in submission["package_versions"].items():
        if metadata.version(package) != version:
            raise ValueError(f"original package version drift: {package}")
    installed = metadata.distribution("pybamm")
    for relative, digest in submission["installed_pybamm_file_sha256"].items():
        if _sha256(installed.locate_file(Path("pybamm") / relative)) != digest:
            raise ValueError(f"original installed source drift: {relative}")
    binary = submission["installed_pybammsolvers_binary"]
    native = metadata.distribution("pybammsolvers").locate_file(
        Path("pybammsolvers") / binary["filename"])
    if _sha256(native) != binary["sha256"]:
        raise ValueError("original native solver binary drift")
    return data


def _load_precision_inputs(c):
    """Load SHA-bound references and verify the old static audit chain."""
    data = _load_inputs(c, permitted_source_drift=c["permitted_source_drift"])
    for key, relative in PRECISION_INPUTS.items():
        path = PROJECT_ROOT / relative
        if _sha256(path) != c[key + "_sha256"]:
            raise ValueError(f"expression precision reference SHA differs: {key}")
        data[key] = json.loads(path.read_text())

    equations = data["reference_equations"]
    terminal = data["reference_static_terminal_audit"]
    scalar = data["scalar_precision_reference"]
    counts = {
        "reconstruction_attempts": 1,
        "state_audit_attempts": 1,
        "ode_solves": 0,
        "algebraic_solves": 0,
        "consistent_initialisation_solves": 0,
        "rpt_batch_attempts": 0,
        "m_cycle_attempts": 0,
        "retries": 0,
    }
    results = terminal.get("results", {})
    if (terminal.get("budget_closed") is not True
            or terminal.get("unused_budget_reusable") is not False
            or terminal.get("slurm", {}).get("job_id") != "39153"
            or terminal.get("slurm", {}).get("state") != "COMPLETED"
            or terminal.get("slurm", {}).get("exit_code") != "0:0"
            or terminal.get("counts") != counts
            or terminal.get("source_verification_before_budget_close", {}).get("all_match") is not True
            or terminal.get("source_matched") is not False
            or terminal.get("parameter_truth_available") is not False
            or terminal.get("verdict_emitted") is not False
            or results.get("rhs_rows") != 152
            or results.get("rhs_all_finite") is not True
            or results.get("algebraic_rows") != 33
            or results.get("algebraic_all_finite") is not True):
        raise ValueError("reference static equation audit is not the closed39153 evidence")
    expected_equations_sha = _sha256(PROJECT_ROOT / PRECISION_INPUTS["reference_equations"])
    if terminal.get("artifacts", {}).get("equations.json", {}).get("sha256") != expected_equations_sha:
        raise ValueError("39153 terminal audit does not bind the registered equations artifact")
    if (equations.get("schema") != "joule_mj1_failure_equations_audit.v1"
            or equations.get("status") != "equations_evaluated"
            or equations.get("source_job_id") != "39150"
            or equations.get("source_matched") is not False
            or equations.get("state_count") != 185
            or equations.get("rhs", {}).get("size") != 152
            or equations.get("rhs", {}).get("finite_count") != 152
            or equations.get("rhs", {}).get("nonfinite_count") != 0
            or equations.get("algebraic", {}).get("size") != 33
            or equations.get("algebraic", {}).get("finite_count") != 33
            or equations.get("algebraic", {}).get("nonfinite_count") != 0):
        raise ValueError("reference equations do not describe the complete185/152/33 static point")

    scalar_check = scalar.get("scalar_expression_check", {})
    range_review = scalar.get("source_only_analytic_range_review", {})
    spec_sha = _sha256(PROJECT_ROOT / OCP_SPEC_PATH)
    if (scalar.get("kind") != "cell_1_rest_ocp_expression_precision_audit"
            or scalar.get("full_dfn_or_native_residual_tested") is not False
            or scalar.get("root_cause_proven") is not False
            or scalar.get("parameter_truth_available") is not False
            or scalar.get("verdict_emitted") is not False
            or scalar.get("new_numerical_execution_authorized") is not False
            or scalar_check.get("kind") != "registered_ocp_scalar_expression_precision_check"
            or scalar_check.get("reference_job") != "39153"
            or scalar_check.get("mpmath_decimal_digits") != 100
            or scalar_check.get("summary", {}).get("case_count") != 55
            or scalar_check.get("reference_saved_row_equations_path")
                != PRECISION_INPUTS["reference_equations"]
            or scalar_check.get("reference_saved_row_equations_sha256") != expected_equations_sha
            or scalar_check.get("source_path") != OCP_SPEC_PATH
            or scalar_check.get("source_sha256") != spec_sha
            or range_review.get("source_path") != OCP_SPEC_PATH
            or range_review.get("source_sha256") != spec_sha):
        raise ValueError("scalar precision reference is not bound to the current fixed OCP source")
    if (scalar.get("scalar_expression_check", {}).get("versions") != {
            "pybamm": "26.4.3", "casadi": "3.7.2", "numpy": "2.3.5", "mpmath": "1.3.0"}):
        raise ValueError("scalar precision reference versions differ")
    return data


def _reconstruct(data, data_root, results_root):
    import pybamm
    from degradation.joule_mj1_wetted_domain import ACCESSIBLE_DOMAIN_INPUT, SolidLithiumInventory
    from degradation.joule_mj1_wetted_domain_forward import (
        JouleMj1WettedDomainForward, WettedDomainHandoff,
    )
    effective = data["source_manifest"]["effective_solver"]
    solver = pybamm.IDAKLUSolver(rtol=effective["rtol"], atol=effective["atol"])
    if not _strict_json_equal(solver.options, effective["effective_options"]):
        raise ValueError("original IDAKLU defaults changed")
    candidate, template, bundle = _candidate(data["base_pilot_config"], data_root, results_root)
    for key in ("posterior_sha256", "observation_sha256"):
        if bundle[key] != data["source_manifest"][key]:
            raise ValueError(f"candidate lineage differs: {key}")
    record = data["source_summary"]["attempts"][0]["cycles"][0]
    handoff = dict(record["handoff"])
    handoff["target_solid_lithium"] = SolidLithiumInventory(**handoff["target_solid_lithium"])
    handoff = WettedDomainHandoff(**handoff)
    domain = data["accessible_domain_contract"]
    runner = JouleMj1WettedDomainForward(
        full_parameter_values=candidate.parameter_values,
        log10_7d_parameters=data["base_pilot_config"]["seven_d_log10"], solver=solver,
        handoff=handoff, amount_tolerance_mol=domain["amount_tolerance_mol"],
        volume_tolerance_m3=domain["volume_tolerance_m3"],
        max_step_duration=template.max_step_duration, var_pts=template.var_pts,
    )
    # Rebuild the original four-step experiment, including its controller inputs.
    # No source IC replay or native checkpoint is needed to evaluate an explicit y.
    simulation = runner._simulation("saved_native_equations", record["batch"]["steps"])
    domain_inputs = {ACCESSIBLE_DOMAIN_INPUT: handoff.target_fraction}
    simulation.build_for_experiment(inputs=domain_inputs)
    step = simulation.experiment.steps[1]
    unified = simulation._experiment_uses_unified_model
    index = simulation._experiment_step_indices[1] if unified else None
    start_time = record["forward"]["step_results"][0]["end_time_s"]
    inputs = simulation._build_experiment_step_inputs(
        domain_inputs, step, start_time, index, include_temperature=unified)
    model = simulation._get_built_experiment_model(step)
    return model, inputs, {
        "original_batch_steps_reconstructed": 4, "selected_step_number": 2,
        "experiment_uses_unified_model": unified, "step_start_time_s": start_time,
        "source_initial_conditions_replayed": False, "native_checkpoint_loaded": False,
        "integrator_called": False, "consistent_initialisation_solved": False,
        "inputs": inputs, "var_pts": template.var_pts,
    }


def _publish_strict(path, payload):
    json.dumps(payload, allow_nan=False)
    _publish(path, payload)


def _installed_expression_source_hashes():
    installed = metadata.distribution("pybamm")
    return {
        relative: _sha256(installed.locate_file(Path("pybamm") / relative))
        for relative in INSTALLED_EXPRESSION_SOURCE_FILES
    }


def _audit_expression(*, model, failure_context, inputs, data):
    """Lazily import the expression audit so a rejected contract touches no backend."""
    from degradation.joule_mj1_failure_equations import (
        PRECISION_VARIABLE_NAMES as library_variable_names,
        audit_native_expression_backends,
    )

    if list(library_variable_names) != PRECISION_VARIABLE_NAMES:
        raise ValueError("library expression precision variables differ from the registered contract")
    return audit_native_expression_backends(
        model=model,
        failure_context=failure_context,
        inputs=inputs,
        reference_equations=data["reference_equations"],
        scalar_precision_reference=data["scalar_precision_reference"],
    )


def _run_precision_mode(args, c):
    _validate_precision_contract(c)
    if c["execution_approved"] is not True:
        raise ValueError("expression precision audit execution_approved requires an independent budget")
    versions = {package: metadata.version(package) for package in EXPRESSION_VERSIONS}
    if versions != EXPRESSION_VERSIONS:
        raise ValueError(f"expression precision runtime version drift: {versions}")
    data = _load_precision_inputs(c)
    installed_expression_source_sha256 = _installed_expression_source_hashes()
    _require_compute_job()
    output = args.output_dir.resolve()
    if output.exists() and any(path.name != "README.md" for path in output.iterdir()):
        raise FileExistsError("expression precision output already contains artifacts")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution_claim.json").open("x") as handle:
        json.dump({"job_id": os.environ["SLURM_JOB_ID"], "config_sha256": _sha256(args.config)}, handle)
    if not (output / "README.md").exists():
        (output / "README.md").write_text(
            "# Saved native expression precision audit\n\n"
            "One rebuilt experiment and one saved state; no integration, IC solve, restart or verdict.\n"
            "CasADi expression evaluation does not call the native IDAKLU backend.\n"
            "Retain summary, source manifest and expression comparison; do not overwrite completed output.\n")
    _publish_strict(output / "source_manifest.json", {
        "job_id": os.environ["SLURM_JOB_ID"],
        "config_sha256": _sha256(args.config),
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "input_sha256": {key: c[key + "_sha256"] for key in (*INPUTS, *PRECISION_INPUTS)},
        "versions": versions,
        "reference_physical_runtime_source_sha256": (
            data["source_manifest"]["runtime_sources_sha256"]
        ),
        "physical_runtime_source_sha256": data["current_runtime_sources_sha256"],
        "permitted_source_drift": c["permitted_source_drift"],
        "installed_expression_source_sha256": installed_expression_source_sha256,
        "audit_source_sha256": {path: _sha256(PROJECT_ROOT / path) for path in (
            "scripts/joule_mj1_7d_failure_equations.py",
            "src/degradation/joule_mj1_failure_equations.py",
            "slurm/joule_mj1_7d_failure_equations.sbatch",
        )},
    })
    summary = {
        "status": "initializing",
        "reconstruction_attempts": 0,
        "state_audit_attempts": 0,
        "expression_audit_attempts": 0,
        "ode_solves": 0,
        "algebraic_solves": 0,
        "consistent_initialisation_solves": 0,
        "native_backend_evaluated": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "source_matched": False,
    }
    _publish_strict(output / "summary.json", summary)
    try:
        with corrected_spatial_averages():
            summary["reconstruction_attempts"] = 1
            _publish_strict(output / "summary.json", summary)
            model, inputs, provenance = _reconstruct(data, args.data_root, args.results_root)
            summary["state_audit_attempts"] = 1
            summary["reconstruction"] = provenance
            _publish_strict(output / "summary.json", summary)
            report = _audit_expression(
                model=model, failure_context=data["failure_context"], inputs=inputs, data=data,
            )
            if report.get("native_backend_evaluated") is not False:
                raise ValueError("native backend evaluation is outside the registered audit scope")
            if (report.get("parameter_truth_available") is not False
                    or report.get("verdict_emitted") is not False):
                raise ValueError("expression comparison must not emit a parameter verdict")
            summary["expression_audit_attempts"] = 1
            report.update(
                source_job_id="39150", source_matched=False,
                failure_context_sha256=c["failure_context_sha256"],
            )
        _publish_strict(output / "expression_comparison.json", report)
        if report.get("status") == "casadi_expressions_evaluated":
            summary["status"] = "audit_completed"
        else:
            summary.update(
                status="audit_failed",
                failure_message=f"expression audit status: {report.get('status')!r}",
            )
    except Exception as exc:
        summary.update(status="audit_failed", failure_message=f"{type(exc).__name__}: {exc}",
                       failure_traceback=traceback.format_exc())
    _publish_strict(output / "summary.json", summary)
    return 0 if summary["status"] == "audit_completed" else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/joule_mj1_7d_failure_equations.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--results-root", type=Path)
    args = parser.parse_args(argv)
    c = json.loads(args.config.read_text())
    if c.get("purpose") == PRECISION_PURPOSE:
        return _run_precision_mode(args, c)
    _validate_contract(c)
    if c["execution_approved"] is not True:
        raise ValueError("saved-state audit execution_approved requires an independent budget")
    versions = {p: metadata.version(p) for p in VERSIONS}
    if versions != VERSIONS:
        raise ValueError(f"saved-state audit runtime version drift: {versions}")
    data = _load_inputs(c)
    _require_compute_job()
    output = args.output_dir.resolve()
    if output.exists() and any(p.name != "README.md" for p in output.iterdir()):
        raise FileExistsError("saved-state audit output already contains artifacts")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution_claim.json").open("x") as handle:
        json.dump({"job_id": os.environ["SLURM_JOB_ID"], "config_sha256": _sha256(args.config)}, handle)
    if not (output / "README.md").exists():
        (output / "README.md").write_text(
            "# Saved native state equation audit\n\n"
            "One rebuilt experiment and one saved state; no integration, IC solve, restart or verdict.\n"
            "Retain summary, source manifest and equations; do not overwrite completed output.\n")
    _publish_strict(output / "source_manifest.json", {
        "job_id": os.environ["SLURM_JOB_ID"], "config_sha256": _sha256(args.config),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "input_sha256": {k: c[k + "_sha256"] for k in INPUTS}, "versions": versions,
        "physical_runtime_source_sha256": data["source_manifest"]["runtime_sources_sha256"],
        "audit_source_sha256": {p: _sha256(PROJECT_ROOT / p) for p in (
            "scripts/joule_mj1_7d_failure_equations.py", "src/degradation/joule_mj1_failure_equations.py",
            "slurm/joule_mj1_7d_failure_equations.sbatch")},
    })
    summary = {"status": "initializing", "reconstruction_attempts": 0,
        "state_audit_attempts": 0, "ode_solves": 0, "algebraic_solves": 0,
        "consistent_initialisation_solves": 0, "parameter_truth_available": False,
        "verdict_emitted": False, "source_matched": False}
    _publish_strict(output / "summary.json", summary)
    try:
        with corrected_spatial_averages():
            summary["reconstruction_attempts"] = 1
            _publish_strict(output / "summary.json", summary)
            model, inputs, provenance = _reconstruct(data, args.data_root, args.results_root)
            summary["state_audit_attempts"] = 1
            summary["reconstruction"] = provenance
            _publish_strict(output / "summary.json", summary)
            report = audit_native_return_state(model=model, failure_context=data["failure_context"],
                inputs=inputs, variable_names=c["variable_names"])
            report.update(source_job_id="39150", source_matched=False,
                          failure_context_sha256=c["failure_context_sha256"])
        _publish_strict(output / "equations.json", report)
        summary["status"] = "audit_completed"
    except Exception as exc:
        summary.update(status="audit_failed", failure_message=f"{type(exc).__name__}: {exc}",
                       failure_traceback=traceback.format_exc())
    _publish_strict(output / "summary.json", summary)
    return 0 if summary["status"] == "audit_completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
