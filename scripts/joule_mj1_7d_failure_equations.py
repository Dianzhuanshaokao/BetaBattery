"""Audit a saved native REST state without integration or an IC solve."""

from __future__ import annotations

import argparse
from importlib import metadata
import json
import math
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
RETURNED_RESIDUAL_PURPOSE = "cell_1_saved_native_returned_residual_audit"
RETURNED_RESIDUAL_BASE_CONTRACT = "configs/joule_mj1_7d_expression_precision.json"
RETURNED_RESIDUAL_INPUTS = {
    "returned_failure_context": (
        "results/degradation_priors/cell_1_wetted_domain/"
        "nominal_rpt_derivative_context/idaklu_failure_context.json"
    ),
    "returned_source_manifest": (
        "results/degradation_priors/cell_1_wetted_domain/"
        "nominal_rpt_derivative_context/source_manifest.json"
    ),
    "returned_terminal_audit": (
        "results/degradation_priors/cell_1_wetted_domain/"
        "nominal_rpt_derivative_context/terminal_audit.json"
    ),
    "reference_expression_comparison": (
        "results/degradation_priors/cell_1_wetted_domain/"
        "nominal_rpt_nonlinear_probe/dfn_expression_audit/expression_comparison.json"
    ),
    "reference_expression_terminal_audit": (
        "results/degradation_priors/cell_1_wetted_domain/"
        "nominal_rpt_nonlinear_probe/dfn_expression_audit/terminal_audit.json"
    ),
}
OCP_CANDIDATE_PURPOSE = "cell_1_saved_ocp_expression_candidate_audit"
OCP_CANDIDATE_BASE_CONTRACT = "configs/joule_mj1_7d_returned_residual.json"
OCP_CANDIDATE_INPUTS = {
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
RETURNED_RESIDUAL_SOURCE_DRIFT_REASONS = {
    "scripts/joule_mj1_7d_rpt_diagnostic.py": (
        "Diagnostic authorization and entry-point changes; the rebuilt physical model is unchanged."
    ),
    "src/degradation/joule_mj1_idaklu_diagnostic.py": (
        "Adds bounded native-return metadata capture; physical model equations and parameters are unchanged."
    ),
    "src/degradation/joule_mj1_7d_comparison.py": (
        "Adds observation-record identity validation; physical model equations and parameters are unchanged."
    ),
}
RETURNED_RESIDUAL_SOURCE_DRIFT_PATHS = frozenset(RETURNED_RESIDUAL_SOURCE_DRIFT_REASONS)
RETURNED_RESIDUAL_TERMINAL_PATH = (
    "results/degradation_priors/cell_1_wetted_domain/"
    "nominal_rpt_nonlinear_probe/dfn_expression_audit/terminal_audit.json"
)
RETURNED_RESIDUAL_EXPRESSION_TERMINAL_COUNTS = {
    "reconstruction_attempts": 1,
    "state_audit_attempts": 1,
    "casadi_function_evaluations": 1,
    "ode_solves": 0,
    "algebraic_solves": 0,
    "consistent_initialisation_solves": 0,
    "rpt_batch_attempts": 0,
    "m_cycle_attempts": 0,
    "state_perturbations": 0,
    "retries": 0,
}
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



POSITIVE_CURRENT_AUDIT_INPUTS = {
    "reference_equation_contract": "configs/joule_mj1_7d_failure_equations.json",
    **{key: (
        "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
        "dfn_expression_audit/ocp_candidate/rpt_probe/native_build/39359/" + suffix
    ) for key, suffix in {
        "source_summary": "capture/summary.json",
        "source_manifest": "capture/source_manifest.json",
        "failure_context": "capture/idaklu_failure_context.json",
        "terminal_audit": "terminal_audit.json",
        "source_audit": "positive_current_source_audit.json",
    }.items()},
}
POSITIVE_CURRENT_AUDIT_SOURCE_PATHS = (
    "scripts/joule_mj1_7d_failure_equations.py",
    "src/degradation/joule_mj1_failure_equations.py",
    "src/degradation/joule_mj1_positive_current.py",
    "src/degradation/joule_mj1_wetted_domain.py",
    "src/degradation/joule_mj1_wetted_domain_forward.py",
    "slurm/joule_mj1_7d_failure_equations.sbatch",
)
POSITIVE_CURRENT_SOURCE_DRIFT_PATHS = RETURNED_RESIDUAL_SOURCE_DRIFT_PATHS | frozenset({
    "src/degradation/joule_mj1_wetted_domain.py",
    "src/degradation/joule_mj1_wetted_domain_forward.py",
})
POSITIVE_CURRENT_AUDIT_RESOURCES = dict(
    partition="CPUcompute", node="c10", cpus=4, time_limit="01:00:00", requeue=False,
)
POSITIVE_CURRENT_AUDIT_SCOPE = dict(
    reconstruction_attempts=2, original_batch_steps_per_case=4,
    case_comparison_attempts=1, saved_rows=1, expected_removed_states=5,
    ode_solves=0, algebraic_solves=0, consistent_initialisation_solves=0,
    rpt_batch_attempts=0, m_cycle_attempts=0, native_compilations=0,
    retry_or_replacement_attempts=0, training=0,
)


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


def _validate_returned_residual_contract(c):
    """Validate the independent returned-y/yp residual scope without opening inputs."""
    if c.get("budget_consumed") is not False:
        raise ValueError("returned-residual audit budget is consumed")
    if type(c.get("execution_approved")) is not bool:
        raise ValueError("execution_approved must be boolean")
    authorization = c.get("execution_authorization")
    if c["execution_approved"]:
        if (not isinstance(authorization, dict) or set(authorization) != {"source", "scope"}
                or any(type(authorization.get(key)) is not str
                       or not authorization[key].strip() for key in ("source", "scope"))):
            raise ValueError("independent human execution_authorization is required")
    elif authorization is not None:
        raise ValueError("unapproved returned-residual audit cannot carry execution_authorization")

    expected = {
        "base_expression_contract": RETURNED_RESIDUAL_BASE_CONTRACT,
        **RETURNED_RESIDUAL_INPUTS,
        "purpose": RETURNED_RESIDUAL_PURPOSE,
        "source_job_id": "39262",
        "reconstruction_attempts": 1,
        "returned_residual_evaluation_attempts": 1,
        "ode_solves": 0,
        "algebraic_solves": 0,
        "consistent_initialisation_solves": 0,
        "native_idaklu_calls": 0,
        "rpt_batch_attempts": 0,
        "m_cycle_attempts": 0,
        "retry_allowed": False,
        "posterior_training_authorized": False,
        "state_repair_authorized": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "source_matched": False,
        "static_residual_definition": "F=[M_d @ yp - rhs; g]",
        "residual_weighting": "unweighted",
        "state_reordering_allowed": False,
        "resource_scope": {
            "partition": "CPUcompute",
            "cpus_per_task": 4,
            "job_time_limit": "01:00:00",
            "requeue": False,
        },
    }
    for key, value in expected.items():
        if not _strict_json_equal(c.get(key), value):
            raise ValueError(f"returned-residual audit scope differs: {key}")

    input_names = ("base_expression_contract", *RETURNED_RESIDUAL_INPUTS)
    allowed = set(expected) | {key + "_sha256" for key in input_names} | {
        "execution_approved", "execution_authorization", "budget_consumed",
        "permitted_source_drift",
    }
    if set(c) != allowed:
        raise ValueError("unregistered returned-residual audit fields")
    for key in input_names:
        if not _valid_sha256(c.get(key + "_sha256")):
            raise ValueError(f"invalid input SHA: {key}")

    drift = c.get("permitted_source_drift")
    if not isinstance(drift, dict) or set(drift) != RETURNED_RESIDUAL_SOURCE_DRIFT_PATHS:
        raise ValueError("permitted_source_drift must exactly bind the three registered physical source paths")
    for relative, reason in RETURNED_RESIDUAL_SOURCE_DRIFT_REASONS.items():
        item = drift.get(relative)
        if (not isinstance(item, dict)
                or set(item) != {"reference_sha256", "current_sha256", "reason"}
                or not _valid_sha256(item.get("reference_sha256"))
                or not _valid_sha256(item.get("current_sha256"))
                or item["reference_sha256"] == item["current_sha256"]
                or item.get("reason") != reason):
            raise ValueError(f"invalid registered physical source drift: {relative}")


def _validate_ocp_candidate_contract(c):
    if c.get("budget_consumed") is not False:
        raise ValueError("OCP candidate audit budget is consumed")
    if type(c.get("execution_approved")) is not bool:
        raise ValueError("execution_approved must be boolean")
    auth = c.get("execution_authorization")
    if c["execution_approved"]:
        if (not isinstance(auth, dict) or set(auth) != {"source", "scope"}
                or any(type(auth.get(key)) is not str or not auth[key].strip()
                       for key in ("source", "scope"))):
            raise ValueError("independent human execution_authorization is required")
    elif auth is not None:
        raise ValueError("unapproved OCP candidate audit cannot carry execution_authorization")
    expected = {
        "base_returned_residual_contract": OCP_CANDIDATE_BASE_CONTRACT,
        **OCP_CANDIDATE_INPUTS,
        "purpose": OCP_CANDIDATE_PURPOSE, "source_job_id": "39263",
        "reconstruction_attempts": 2, "case_evaluation_attempts": 2,
        "case_order": ["baseline_original_lg_mj1_spec", "candidate_anode_ocp_mj1_stable"],
        "constant_ocp_evaluation": "original",
        "state_dependent_ocp_evaluation": "stable_equivalent_candidate",
        "ode_solves": 0, "algebraic_solves": 0, "consistent_initialisation_solves": 0,
        "native_idaklu_calls": 0, "rpt_batch_attempts": 0, "m_cycle_attempts": 0,
        "retry_or_replacement_attempts": 0, "retry_allowed": False,
        "posterior_training_authorized": False, "state_repair_authorized": False,
        "parameter_truth_available": False, "verdict_emitted": False, "source_matched": False,
        "static_comparison_definition": "same_saved_y_yp_custom_unweighted_static_F",
        "resource_scope": {
            "partition": "CPUcompute", "cpus_per_task": 4,
            "job_time_limit": "01:00:00", "requeue": False,
        },
    }
    if any(not _strict_json_equal(c.get(key), value) for key, value in expected.items()):
        raise ValueError("OCP candidate audit scope differs")
    names = ("base_returned_residual_contract", *OCP_CANDIDATE_INPUTS)
    allowed = set(expected) | {key + "_sha256" for key in names} | {
        "execution_approved", "execution_authorization", "budget_consumed", "permitted_source_drift",
    }
    if set(c) != allowed or any(not _valid_sha256(c.get(key + "_sha256")) for key in names):
        raise ValueError("OCP candidate audit bindings differ")
    drift = c.get("permitted_source_drift")
    if not isinstance(drift, dict) or set(drift) != RETURNED_RESIDUAL_SOURCE_DRIFT_PATHS:
        raise ValueError("OCP candidate source drift must bind the existing three-path scope")
    for relative, reason in RETURNED_RESIDUAL_SOURCE_DRIFT_REASONS.items():
        item = drift.get(relative)
        if (not isinstance(item, dict) or set(item) != {"reference_sha256", "current_sha256", "reason"}
                or not _valid_sha256(item.get("reference_sha256"))
                or not _valid_sha256(item.get("current_sha256"))
                or item["reference_sha256"] == item["current_sha256"]
                or item.get("reason") != reason):
            raise ValueError(f"invalid OCP candidate source drift: {relative}")


def _verify_runtime_source_hashes(runtime_sources_sha256, permitted_source_drift=None,
                                  *, project_root=None, allowed_drift_paths=None):
    """Keep every 39150 physical runtime source pinned except explicit new-mode drift."""
    if project_root is None:
        project_root = PROJECT_ROOT
    if not isinstance(runtime_sources_sha256, dict):
        raise ValueError("runtime source hashes are unavailable")
    permitted = {} if permitted_source_drift is None else permitted_source_drift
    allowed = frozenset(PERMITTED_SOURCE_DRIFT_PATHS if allowed_drift_paths is None
                        else allowed_drift_paths)
    if allowed not in (frozenset(PERMITTED_SOURCE_DRIFT_PATHS),
                       RETURNED_RESIDUAL_SOURCE_DRIFT_PATHS,
                       POSITIVE_CURRENT_SOURCE_DRIFT_PATHS):
        raise ValueError("runtime source allowlist is not a fixed registered path set")
    if not isinstance(permitted, dict) or not set(permitted) <= set(runtime_sources_sha256):
        raise ValueError("permitted source drift is not present in the 39150 runtime manifest")
    if permitted_source_drift is not None and set(permitted) != allowed:
        raise ValueError("permitted source drift paths differ from the registered allowlist")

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


def _load_inputs(c, *, permitted_source_drift=None, allowed_drift_paths=None):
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
        allowed_drift_paths=allowed_drift_paths,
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


def _load_precision_inputs(c, *, permitted_source_drift=None, allowed_drift_paths=None):
    """Load SHA-bound references and verify the old static audit chain."""
    if permitted_source_drift is None:
        permitted_source_drift = c["permitted_source_drift"]
    load_kwargs = {"permitted_source_drift": permitted_source_drift}
    if allowed_drift_paths is not None:
        load_kwargs["allowed_drift_paths"] = allowed_drift_paths
    data = _load_inputs(c, **load_kwargs)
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


def _finite_saved_row(context, label, field):
    try:
        record = context["raw_solution"][field]["last_state"]
        values = record["raw_scaled_values"]
        state_count = context["model"]["state_count"]
    except (KeyError, TypeError) as error:
        raise ValueError(f"{label} saved {field} row is unavailable") from error
    if (type(state_count) is not int or state_count != 185
            or not isinstance(values, list) or len(values) != state_count
            or record.get("layout") != "(t, n_states)"
            or record.get("sample_scope") != "one_returned_last_time_row"
            or record.get("physical_units_applied") is not False
            or record.get("acceptance_check_performed") is not False
            or record.get("finite_count") != state_count
            or record.get("nonfinite_count") != 0
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in values)):
        raise ValueError(f"{label} saved {field} row has an unexpected layout or finite-state count")
    return record, values


def _validate_returned_point_pair(original_context, returned_context, expression_comparison):
    """Require the returned y/t/metadata and the 39155 expression point to match exactly."""
    if (original_context.get("status") != "captured"
            or returned_context.get("schema") != "joule_mj1_idaklu_failure_context.v1"
            or returned_context.get("status") != "captured"):
        raise ValueError("requires the captured39150 and39262 native-return contexts")
    original_raw = original_context.get("raw_solution", {})
    returned_raw = returned_context.get("raw_solution", {})
    for label, raw in (("39150", original_raw), ("39262", returned_raw)):
        flag = raw.get("flag", {})
        time_info = raw.get("t", {})
        if (flag.get("available") is not True or flag.get("value") != -4
                or time_info.get("available") is not True
                or time_info.get("numeric_dtype") is not True
                or time_info.get("shape") != [3021837]
                or time_info.get("size") != 3021837
                or time_info.get("nonfinite_count") != 0
                or not isinstance(time_info.get("last_hex"), str)
                or type(time_info.get("last_value")) not in (int, float)
                or not math.isfinite(time_info["last_value"])):
            raise ValueError(f"{label} returned time or native flag is incomplete")
    original_y, original_values = _finite_saved_row(original_context, "39150", "y")
    returned_y, returned_values = _finite_saved_row(returned_context, "39262", "y")
    returned_yp, returned_yp_values = _finite_saved_row(returned_context, "39262", "yp")
    if (original_values != returned_values
            or original_y.get("sha256") != returned_y.get("sha256")
            or original_context["raw_solution"]["t"].get("last_hex")
                != returned_context["raw_solution"]["t"].get("last_hex")
            or original_context["raw_solution"]["t"].get("last_value")
                != returned_context["raw_solution"]["t"].get("last_value")
            or original_context["raw_solution"]["t"].get("shape")
                != returned_context["raw_solution"]["t"].get("shape")
            or not _strict_json_equal(original_context.get("model"), returned_context.get("model"))):
        raise ValueError("39262 returned point differs from the exact39150 y/t/layout/scale/reference")
    if (returned_yp.get("sha256") is None or len(returned_yp_values) != 185
            or returned_context["raw_solution"]["yp"].get("available") is not True
            or returned_context["raw_solution"]["yp"].get("last_state_reason") != "captured"):
        raise ValueError("39262 native yp is incomplete")

    bindings = expression_comparison.get("casadi_function_bindings", {})
    if (expression_comparison.get("status") != "casadi_expressions_evaluated"
            or expression_comparison.get("source_job_id") != "39150"
            or expression_comparison.get("source_matched") is not False
            or expression_comparison.get("native_backend_evaluated") is not False
            or expression_comparison.get("parameter_truth_available") is not False
            or expression_comparison.get("verdict_emitted") is not False
            or expression_comparison.get("failure_context_sha256") is None
            or bindings.get("time_s") != returned_context["raw_solution"]["t"]["last_value"]
            or bindings.get("state_shape") != [185, 1]
            or bindings.get("state_readonly") is not True
            or bindings.get("state_perturbation") != 0.0
            or expression_comparison.get("reference_comparison", {}).get("matched") is not True):
        raise ValueError("39155 expression comparison does not qualify the same saved state point")


def _load_returned_residual_inputs(c, *, runtime_source_drift=None):
    """Load the closed 39155 base chain and SHA-bound 39262 y/yp evidence only."""
    base_path = PROJECT_ROOT / c["base_expression_contract"]
    if _sha256(base_path) != c["base_expression_contract_sha256"]:
        raise ValueError("base expression contract SHA differs")
    base_contract = json.loads(base_path.read_text())
    old_budget = base_contract.get("budget_consumed")
    if (base_contract.get("purpose") != PRECISION_PURPOSE
            or base_contract.get("source_job_id") != "39150"
            or base_contract.get("execution_approved") is not False
            or not isinstance(old_budget, dict)
            or old_budget.get("slurm_job_id") != "39155"
            or old_budget.get("state") != "COMPLETED"
            or old_budget.get("unused_budget_reusable") is not False
            or old_budget.get("terminal_audit") != RETURNED_RESIDUAL_TERMINAL_PATH
            or not isinstance(base_contract.get("permitted_source_drift"), dict)
            or set(base_contract["permitted_source_drift"]) != PERMITTED_SOURCE_DRIFT_PATHS):
        raise ValueError("base expression contract is not the consumed closed39155 snapshot")

    runtime_source_drift = c["permitted_source_drift"] if runtime_source_drift is None else runtime_source_drift
    data = _load_precision_inputs(
        base_contract,
        permitted_source_drift=runtime_source_drift,
        allowed_drift_paths=RETURNED_RESIDUAL_SOURCE_DRIFT_PATHS,
    )
    if set(base_contract["permitted_source_drift"]) != PERMITTED_SOURCE_DRIFT_PATHS:
        raise ValueError("old expression precision source allowlist changed")

    for key, relative in RETURNED_RESIDUAL_INPUTS.items():
        path = PROJECT_ROOT / relative
        if _sha256(path) != c[key + "_sha256"]:
            raise ValueError(f"returned-residual input SHA differs: {key}")
        data[key] = json.loads(path.read_text())
    data["base_expression_contract"] = base_contract

    expression_terminal = data["reference_expression_terminal_audit"]
    if (expression_terminal.get("budget_closed") is not True
            or expression_terminal.get("unused_budget_reusable") is not False
            or expression_terminal.get("slurm", {}).get("job_id") != "39155"
            or expression_terminal.get("slurm", {}).get("state") != "COMPLETED"
            or expression_terminal.get("slurm", {}).get("exit_code") != "0:0"
            or expression_terminal.get("counts") != RETURNED_RESIDUAL_EXPRESSION_TERMINAL_COUNTS
            or expression_terminal.get("source_verification_before_budget_close", {}).get(
                "all_match"
            ) is not True
            or expression_terminal.get("results", {}).get("summary_status") != "audit_completed"
            or expression_terminal.get("results", {}).get("expression_status")
                != "casadi_expressions_evaluated"
            or expression_terminal.get("qualifications", {}).get("native_backend_evaluated")
                is not False
            or expression_terminal.get("qualifications", {}).get("ode_residual_available")
                is not False
            or expression_terminal.get("qualifications", {}).get("full_dae_residual_available")
                is not False):
        raise ValueError("reference expression budget is not the closed39155 evidence")
    comparison_path = PROJECT_ROOT / RETURNED_RESIDUAL_INPUTS["reference_expression_comparison"]
    if expression_terminal.get("artifacts", {}).get("expression_comparison.json", {}).get(
        "sha256"
    ) != _sha256(comparison_path):
        raise ValueError("39155 terminal audit does not bind the registered expression artifact")
    if (base_contract.get("reference_static_terminal_audit")
            != PRECISION_INPUTS["reference_static_terminal_audit"]
            or data["reference_expression_comparison"].get("failure_context_sha256")
                != base_contract.get("failure_context_sha256")):
        raise ValueError("39155 expression comparison is not bound to the base39150 context")

    returned_terminal = data["returned_terminal_audit"]
    returned_manifest = data["returned_source_manifest"]
    returned_context = data["returned_failure_context"]
    if (returned_terminal.get("budget_closed") is not True
            or returned_terminal.get("unused_steps_reusable") is not False
            or returned_terminal.get("termination_kind") != "solver_error"
            or returned_terminal.get("slurm", {}).get("job_id") != "39262"
            or returned_terminal.get("slurm", {}).get("state") != "FAILED"
            or returned_terminal.get("slurm", {}).get("exit_code") != "1:0"
            or returned_terminal.get("counts", {}).get("rpt_batch_attempts") != 1
            or returned_terminal.get("counts", {}).get("rpt_protocol_attempts") != 0
            or returned_terminal.get("counts", {}).get("rpt_step_attempts") != 2
            or returned_terminal.get("counts", {}).get("m_cycle_attempts") != 0
            or returned_terminal.get("counts", {}).get("retry_or_replacement_attempts") != 0
            or returned_terminal.get("source_verification_before_budget_close", {}).get(
                "all_match"
            ) is not True
            or returned_terminal.get("source_matched") is not False
            or returned_terminal.get("parameter_truth_available") is not False
            or returned_terminal.get("verdict_emitted") is not False
            or returned_manifest.get("slurm_job_id") != "39262"
            or returned_manifest.get("final_scientific_status") != "stopped_at_rpt_batch_failure"
            or returned_manifest.get("execution_status") != "stopped_at_rpt_batch_failure"):
        raise ValueError("requires the closed39262 failed derivative-context evidence")
    if (returned_manifest.get("input_sha256", {}).get("base_pilot_config")
            != base_contract.get("base_pilot_config_sha256")
            or returned_manifest.get("input_sha256", {}).get("accessible_domain_contract")
            != base_contract.get("accessible_domain_contract_sha256")
            or returned_manifest.get("input_sha256", {}).get("reference_idaklu_terminal_audit")
            != base_contract.get("terminal_audit_sha256")
            or returned_manifest.get("input_sha256", {}).get("reference_expression_terminal_audit")
            != c["reference_expression_terminal_audit_sha256"]):
        raise ValueError("39262 manifest does not bind the registered base contracts and39155 terminal")
    manifest_path_bindings = {
        "base_pilot_config": INPUTS["base_pilot_config"],
        "accessible_domain_contract": INPUTS["accessible_domain_contract"],
        "method_contract": "configs/joule_mj1_rpt_protocol.json",
        "prior_config": "configs/mj1_li2025_7d_informative_prior.json",
        "reference_idaklu_terminal_audit": INPUTS["terminal_audit"],
        "reference_expression_terminal_audit": RETURNED_RESIDUAL_TERMINAL_PATH,
    }
    for key, relative in manifest_path_bindings.items():
        if _sha256(PROJECT_ROOT / relative) != returned_manifest.get("input_sha256", {}).get(key):
            raise ValueError(f"39262 input artifact differs from its source manifest: {key}")
    if not _strict_json_equal(
        returned_manifest.get("effective_solver"), data["source_manifest"].get("effective_solver")
    ):
        raise ValueError("39262 solver settings differ from the frozen39150 physical contract")

    original_sources = data["source_manifest"]["runtime_sources_sha256"]
    returned_sources = returned_manifest.get("runtime_sources_sha256")
    if not isinstance(returned_sources, dict):
        raise ValueError("39262 runtime source manifest is unavailable")
    for relative, original_sha in original_sources.items():
        drift = c["permitted_source_drift"].get(relative)
        expected_sha = drift["current_sha256"] if drift is not None else original_sha
        if returned_sources.get(relative) != expected_sha:
            raise ValueError(f"39262 runtime source chain differs: {relative}")
    if set(returned_sources) - set(original_sources) != {
        "src/degradation/joule_mj1_failure_equations.py"
    }:
        raise ValueError("39262 runtime source manifest has an unregistered additional audit helper")
    if not _valid_sha256(returned_sources["src/degradation/joule_mj1_failure_equations.py"]):
        raise ValueError("39262 audit helper source hash is invalid")

    comparison = returned_terminal.get("comparison_to39150", {})
    if (comparison.get("job_id") != "39150"
            or comparison.get("returned_time_exact_equal") is not True
            or comparison.get("returned_time_hex_equal") is not True
            or comparison.get("returned_sample_count_equal") is not True
            or comparison.get("saved_y_sha256_equal") is not True
            or comparison.get("saved_y_values_exact_equal") is not True
            or comparison.get("old_yp_values_saved") is not False):
        raise ValueError("39262 does not establish the registered exact39150 returned-y comparison")
    native_snapshot = returned_terminal.get("native_snapshot", {})
    context_y, _ = _finite_saved_row(returned_context, "39262", "y")
    context_yp, _ = _finite_saved_row(returned_context, "39262", "yp")
    returned_time = returned_context["raw_solution"]["t"]
    if (native_snapshot.get("flag") != -4
            or native_snapshot.get("paired_y_yp_same_last_time_index") is not True
            or native_snapshot.get("state_count") != 185
            or native_snapshot.get("last_returned_time_s") != returned_time.get("last_value")
            or native_snapshot.get("last_returned_time_hex") != returned_time.get("last_hex")
            or native_snapshot.get("y", {}).get("sha256") != context_y.get("sha256")
            or native_snapshot.get("yp", {}).get("sha256") != context_yp.get("sha256")
            or native_snapshot.get("y", {}).get("finite_count") != 185
            or native_snapshot.get("yp", {}).get("finite_count") != 185):
        raise ValueError("39262 terminal audit differs from its paired finite returned y/yp row")
    _validate_returned_point_pair(
        data["failure_context"], returned_context, data["reference_expression_comparison"],
    )
    return data


def _load_ocp_candidate_inputs(c):
    bound = {"base_returned_residual_contract": OCP_CANDIDATE_BASE_CONTRACT, **OCP_CANDIDATE_INPUTS}
    loaded = {}
    for key, relative in bound.items():
        if _sha256(PROJECT_ROOT / relative) != c[key + "_sha256"]:
            raise ValueError(f"OCP candidate reference SHA differs: {key}")
        if key != "candidate_ocp_source":
            loaded[key] = json.loads((PROJECT_ROOT / relative).read_text())
    base = loaded["base_returned_residual_contract"]
    old_budget = base.get("budget_consumed")
    if (base.get("purpose") != RETURNED_RESIDUAL_PURPOSE
            or base.get("execution_approved") is not False
            or not isinstance(old_budget, dict) or old_budget.get("slurm_job_id") != "39263"
            or old_budget.get("state") != "COMPLETED"
            or old_budget.get("unused_budget_reusable") is not False):
        raise ValueError("OCP candidate audit requires the closed39263 returned-residual contract")
    data = _load_returned_residual_inputs(base, runtime_source_drift=c["permitted_source_drift"])
    report, terminal = loaded["reference_returned_residuals"], loaded["reference_returned_terminal_audit"]
    if (terminal.get("budget_closed") is not True
            or terminal.get("slurm", {}).get("job_id") != "39263"
            or terminal.get("slurm", {}).get("state") != "COMPLETED"
            or terminal.get("results", {}).get("status") != "returned_residuals_evaluated"
            or terminal.get("artifacts", {}).get("returned_residuals.json", {}).get("sha256")
                != c["reference_returned_residuals_sha256"]
            or report.get("schema") != "joule_mj1_failure_returned_residuals_audit.v1"
            or report.get("status") != "returned_residuals_evaluated"
            or report.get("source_job_id") != "39262"
            or report.get("native_backend_evaluated") is not False
            or report.get("source_matched") is not False
            or report.get("parameter_truth_available") is not False
            or report.get("verdict_emitted") is not False):
        raise ValueError("OCP candidate baseline is not the closed39263/39262 returned-row report")
    arithmetic = loaded["reference_ocp_expression_audit"]
    candidate_binding = next((item for item in arithmetic.get("implementation", [])
                              if item.get("path") == OCP_CANDIDATE_INPUTS["candidate_ocp_source"]), None)
    if (arithmetic.get("kind") != "cell_1_same_real_ocp_expression_arithmetic_audit"
            or not isinstance(candidate_binding, dict)
            or candidate_binding.get("sha256") != c["candidate_ocp_source_sha256"]
            or arithmetic.get("limitations", {}).get("full_dfn_constructed_or_evaluated") is not False
            or arithmetic.get("limitations", {}).get("new_numerical_run_authorized") is not False):
        raise ValueError("registered OCP arithmetic audit does not bind the candidate source")
    data.update(loaded)
    return data


def _reconstruct(data, data_root, results_root, *, ocp_function=None, positive_current_candidate=False):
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
    parameter_values = candidate.parameter_values
    if ocp_function is not None:
        parameter_values = pybamm.ParameterValues(dict(candidate.parameter_values))
        parameter_values.update({"Negative electrode OCP [V]": ocp_function}, check_already_exists=True)
    record = data["source_summary"]["attempts"][0]["cycles"][0]
    handoff = dict(record["handoff"])
    handoff["target_solid_lithium"] = SolidLithiumInventory(**handoff["target_solid_lithium"])
    handoff = WettedDomainHandoff(**handoff)
    domain = data["accessible_domain_contract"]
    candidate_kwargs = {"positive_current_candidate": True} if positive_current_candidate else {}
    runner = JouleMj1WettedDomainForward(
        **candidate_kwargs, full_parameter_values=parameter_values,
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
        "positive_current_candidate": positive_current_candidate,
        "discretised_step_models": (
            len(simulation.steps_to_built_models)
            if isinstance(getattr(simulation, "steps_to_built_models", None), dict) else None
        ),
        "experiment_uses_unified_model": unified, "step_start_time_s": start_time,
        "source_initial_conditions_replayed": False, "native_checkpoint_loaded": False,
        "integrator_called": False, "consistent_initialisation_solved": False,
        "negative_ocp_function": (
            "original_lg_mj1_spec" if ocp_function is None
            else "constant_original_state_dependent_stable_candidate"
        ),
        "constant_ocp_evaluation": "original",
        "state_dependent_ocp_evaluation": (
            "original" if ocp_function is None else "stable_equivalent_candidate"
        ),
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


def _audit_returned_residuals(*, model, failure_context, inputs, data):
    """Lazily evaluate the registered static F=[M_d@yp-rhs;g] at one returned point."""
    from degradation.joule_mj1_failure_equations import audit_native_returned_residuals

    return audit_native_returned_residuals(
        model=model,
        failure_context=failure_context,
        inputs=inputs,
        reference_equations=data["reference_equations"],
        scalar_precision_reference=data["scalar_precision_reference"],
    )


def _candidate_ocp_function():
    from configs.cell_specs.lg_mj1_spec import anode_ocp_mj1
    from degradation.joule_mj1_ocp_expression import anode_ocp_mj1_stable

    def candidate(sto):
        return anode_ocp_mj1(sto) if sto.is_constant() else anode_ocp_mj1_stable(sto)

    return candidate


def _audit_ocp_expression_candidate(*, baseline_model, candidate_model, failure_context,
                                    inputs, reference_returned_residuals):
    from degradation.joule_mj1_failure_equations import audit_ocp_expression_candidate

    return audit_ocp_expression_candidate(
        baseline_model=baseline_model, candidate_model=candidate_model,
        failure_context=failure_context, inputs=inputs,
        reference_returned_residuals=reference_returned_residuals,
    )


def _run_ocp_candidate_mode(args, c):
    _validate_ocp_candidate_contract(c)
    if c["execution_approved"] is not True:
        raise ValueError("OCP candidate audit execution_approved requires an independent budget")
    versions = {package: metadata.version(package) for package in EXPRESSION_VERSIONS}
    if versions != EXPRESSION_VERSIONS:
        raise ValueError(f"OCP candidate audit runtime version drift: {versions}")
    data = _load_ocp_candidate_inputs(c)
    candidate_ocp = _candidate_ocp_function()
    _require_compute_job()
    output = args.output_dir.resolve()
    if output.exists() and any(path.name != "README.md" for path in output.iterdir()):
        raise FileExistsError("OCP candidate output already contains artifacts")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution_claim.json").open("x") as handle:
        json.dump({"job_id": os.environ["SLURM_JOB_ID"], "config_sha256": _sha256(args.config)}, handle)
    readme = output / "README.md"
    if not readme.exists():
        readme.write_text(
            "# Saved OCP expression candidate audit\n\n"
            "One original and one same-real-function OCP candidate model at the closed returned y/yp point.\n"
            "No integration, IC/algebraic solve, native IDAKLU call, RPT, M, retry or training.\n"
            "Retain the audit and source manifest; do not overwrite completed output.\n"
        )
    input_names = ("base_returned_residual_contract", *OCP_CANDIDATE_INPUTS)
    source_paths = (
        "scripts/joule_mj1_7d_failure_equations.py",
        "src/degradation/joule_mj1_failure_equations.py",
        OCP_CANDIDATE_INPUTS["candidate_ocp_source"],
    )
    _publish_strict(output / "source_manifest.json", {
        "job_id": os.environ["SLURM_JOB_ID"], "config_sha256": _sha256(args.config),
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "input_sha256": {key: c[key + "_sha256"] for key in input_names},
        "versions": versions, "permitted_source_drift": c["permitted_source_drift"],
        "ocp_expression_policy": {
            "constant_ocp_evaluation": "original",
            "state_dependent_ocp_evaluation": "stable_equivalent_candidate",
        },
        "reference_physical_runtime_source_sha256": data["source_manifest"]["runtime_sources_sha256"],
        "current_physical_runtime_source_sha256": data["current_runtime_sources_sha256"],
        "returned_context_runtime_source_sha256": data["returned_source_manifest"]["runtime_sources_sha256"],
        "audit_source_sha256": {path: _sha256(PROJECT_ROOT / path) for path in source_paths},
    })
    summary = {
        "status": "initializing", "reconstruction_attempts": 0,
        "case_comparison_attempts": 0, "case_evaluation_attempts": 0,
        "ode_solves": 0, "algebraic_solves": 0, "consistent_initialisation_solves": 0,
        "native_idaklu_calls": 0, "rpt_batch_attempts": 0, "m_cycle_attempts": 0,
        "retry_or_replacement_attempts": 0, "native_backend_evaluated": False,
        "physical_acceptance_evaluated": False, "state_modified": False,
        "source_matched": False, "parameter_truth_available": False, "verdict_emitted": False,
    }
    _publish_strict(output / "summary.json", summary)
    try:
        with corrected_spatial_averages():
            summary["reconstruction_attempts"] = 1
            _publish_strict(output / "summary.json", summary)
            baseline, baseline_inputs, baseline_provenance = _reconstruct(
                data, args.data_root, args.results_root,
            )
            summary["reconstruction_attempts"] = 2
            _publish_strict(output / "summary.json", summary)
            candidate, candidate_inputs, candidate_provenance = _reconstruct(
                data, args.data_root, args.results_root, ocp_function=candidate_ocp,
            )
            if (not _strict_json_equal(baseline_inputs, candidate_inputs)
                    or baseline_provenance.get("negative_ocp_function") != "original_lg_mj1_spec"
                    or baseline_provenance.get("constant_ocp_evaluation") != "original"
                    or baseline_provenance.get("state_dependent_ocp_evaluation") != "original"
                    or candidate_provenance.get("negative_ocp_function")
                        != "constant_original_state_dependent_stable_candidate"
                    or candidate_provenance.get("constant_ocp_evaluation") != "original"
                    or candidate_provenance.get("state_dependent_ocp_evaluation")
                        != "stable_equivalent_candidate"):
                raise ValueError("baseline and candidate reconstruction differ beyond the OCP function")
            summary["reconstruction"] = {"baseline": baseline_provenance, "candidate": candidate_provenance}
            summary.update(
                case_comparison_attempts=1,
                case_evaluation_attempts=None,
                case_evaluation_attempts_note=(
                    "library pair entered; partial case count unavailable on exception"
                ),
            )
            _publish_strict(output / "summary.json", summary)
            report = _audit_ocp_expression_candidate(
                baseline_model=baseline, candidate_model=candidate,
                failure_context=data["returned_failure_context"], inputs=baseline_inputs,
                reference_returned_residuals=data["reference_returned_residuals"],
            )
        counts = report.get("casadi_function_evaluation_count", {})
        if isinstance(counts, dict) and all(
            type(counts.get(case)) is int for case in ("baseline", "candidate")
        ):
            summary["case_evaluation_attempts"] = counts["baseline"] + counts["candidate"]
            summary.pop("case_evaluation_attempts_note", None)
        if (report.get("status") != "ocp_expression_candidate_compared"
                or counts != {"baseline": 1, "candidate": 1}
                or report.get("native_backend_evaluated") is not False
                or report.get("physical_acceptance_evaluated") is not False
                or report.get("candidate_model_scope_verified") is not False
                or report.get("source_matched") is not False
                or report.get("parameter_truth_available") is not False
                or report.get("verdict_emitted") is not False):
            raise ValueError("OCP candidate report exceeds or misses the static comparison scope")
        report.update(
            source_job_id="39263", source_matched=False,
            reference_returned_residuals_sha256=c["reference_returned_residuals_sha256"],
            candidate_ocp_source_sha256=c["candidate_ocp_source_sha256"],
            constant_ocp_evaluation="original",
            state_dependent_ocp_evaluation="stable_equivalent_candidate",
        )
        _publish_strict(output / "ocp_expression_candidate_audit.json", report)
        summary["status"] = "ocp_expression_candidate_compared"
    except Exception as exc:
        summary.update(status="audit_failed", failure_message=f"{type(exc).__name__}: {exc}",
                       failure_traceback=traceback.format_exc())
    _publish_strict(output / "summary.json", summary)
    return 0 if summary["status"] == "ocp_expression_candidate_compared" else 1


def _run_returned_residual_mode(args, c):
    _validate_returned_residual_contract(c)
    if c["execution_approved"] is not True:
        raise ValueError("returned-residual audit execution_approved requires an independent budget")
    versions = {package: metadata.version(package) for package in EXPRESSION_VERSIONS}
    if versions != EXPRESSION_VERSIONS:
        raise ValueError(f"returned-residual audit runtime version drift: {versions}")
    data = _load_returned_residual_inputs(c)
    installed_expression_source_sha256 = _installed_expression_source_hashes()
    _require_compute_job()
    output = args.output_dir.resolve()
    if output.exists() and any(path.name != "README.md" for path in output.iterdir()):
        raise FileExistsError("returned-residual output already contains artifacts")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution_claim.json").open("x") as handle:
        json.dump({"job_id": os.environ["SLURM_JOB_ID"], "config_sha256": _sha256(args.config)}, handle)
    if not (output / "README.md").exists():
        (output / "README.md").write_text(
            "# Saved native returned-residual audit\n\n"
            "One rebuilt experiment and one paired returned y/yp point; no integration, IC solve, "
            "restart, native IDAKLU call or verdict. The unweighted static F is not an IDA-weighted "
            "residual or physical acceptance test.\n"
            "Retain summary, source manifest and returned residuals; do not overwrite completed output.\n"
        )
    audit_sources = (
        "scripts/joule_mj1_7d_failure_equations.py",
        "src/degradation/joule_mj1_failure_equations.py",
        "slurm/joule_mj1_7d_failure_equations.sbatch",
    )
    _publish_strict(output / "source_manifest.json", {
        "job_id": os.environ["SLURM_JOB_ID"],
        "config_sha256": _sha256(args.config),
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "base_expression_contract_sha256": c["base_expression_contract_sha256"],
        "input_sha256": {
            key: c[key + "_sha256"]
            for key in ("base_expression_contract", *RETURNED_RESIDUAL_INPUTS)
        },
        "versions": versions,
        "reference_physical_runtime_source_sha256": (
            data["source_manifest"]["runtime_sources_sha256"]
        ),
        "physical_runtime_source_sha256": data["current_runtime_sources_sha256"],
        "permitted_source_drift": c["permitted_source_drift"],
        "returned_context_runtime_source_sha256": (
            data["returned_source_manifest"]["runtime_sources_sha256"]
        ),
        "installed_expression_source_sha256": installed_expression_source_sha256,
        "audit_source_sha256": {path: _sha256(PROJECT_ROOT / path) for path in audit_sources},
    })
    summary = {
        "status": "initializing",
        "reconstruction_attempts": 0,
        "returned_residual_evaluation_attempts": 0,
        "ode_solves": 0,
        "algebraic_solves": 0,
        "consistent_initialisation_solves": 0,
        "native_idaklu_calls": 0,
        "rpt_batch_attempts": 0,
        "rpt_protocol_attempts": 0,
        "m_cycle_attempts": 0,
        "retry_or_replacement_attempts": 0,
        "native_backend_evaluated": False,
        "state_modified": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "source_matched": False,
        "posterior_training_authorized": False,
        "state_repair_authorized": False,
        "physical_acceptance_evaluated": False,
    }
    _publish_strict(output / "summary.json", summary)
    try:
        with corrected_spatial_averages():
            summary["reconstruction_attempts"] = 1
            _publish_strict(output / "summary.json", summary)
            model, inputs, provenance = _reconstruct(data, args.data_root, args.results_root)
            summary["reconstruction"] = provenance
            _publish_strict(output / "summary.json", summary)
            summary["returned_residual_evaluation_attempts"] = 1
            _publish_strict(output / "summary.json", summary)
            report = _audit_returned_residuals(
                model=model,
                failure_context=data["returned_failure_context"],
                inputs=inputs,
                data=data,
            )
            if (report.get("native_backend_evaluated") is not False
                    or report.get("parameter_truth_available") is not False
                    or report.get("verdict_emitted") is not False
                    or report.get("source_matched") is not False
                    or report.get("physical_acceptance_evaluated") is not False):
                raise ValueError("returned-residual report exceeds the static descriptive audit scope")
            report.update(
                source_job_id="39262",
                source_matched=False,
                returned_failure_context_sha256=c["returned_failure_context_sha256"],
                reference_expression_comparison_sha256=c["reference_expression_comparison_sha256"],
            )
        _publish_strict(output / "returned_residuals.json", report)
        if report.get("status") == "returned_residuals_evaluated":
            summary["status"] = "returned_residuals_evaluated"
        else:
            summary.update(
                status="audit_failed",
                failure_message=f"returned-residual audit status: {report.get('status')!r}",
            )
    except Exception as exc:
        summary.update(status="audit_failed", failure_message=f"{type(exc).__name__}: {exc}",
                       failure_traceback=traceback.format_exc())
    _publish_strict(output / "summary.json", summary)
    return 0 if summary["status"] == "returned_residuals_evaluated" else 1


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



def _positive_current_audit_contract(c):
    candidate = c.get("positive_current_candidate", {})
    if candidate.get("method_approved") is not True:
        raise ValueError("positive-current candidate method is not approved")
    if candidate.get("actual_model_audit_approved") is not True:
        raise ValueError("positive-current actual_model_audit_approved requires an independent budget")
    audit = candidate.get("actual_model_audit", {})
    authorization = audit.get("authorization")
    if (not isinstance(authorization, dict) or any(
            type(authorization.get(k)) is not str or not authorization[k].strip()
            for k in ("source", "scope"))):
        raise ValueError("positive-current audit requires named execution authorization")
    if audit.get("budget_consumed") is not False:
        raise ValueError("positive-current audit budget is consumed")
    for key, expected in (("resources", POSITIVE_CURRENT_AUDIT_RESOURCES),
                          ("scope", POSITIVE_CURRENT_AUDIT_SCOPE)):
        if not _strict_json_equal(audit.get(key), expected):
            raise ValueError(f"positive-current audit {key} differs")
    inputs = audit.get("inputs")
    if not isinstance(inputs, dict) or set(inputs) != set(POSITIVE_CURRENT_AUDIT_INPUTS):
        raise ValueError("positive-current audit input list differs")
    for key, path in POSITIVE_CURRENT_AUDIT_INPUTS.items():
        row = inputs[key]
        if row.get("path") != path or not _valid_sha256(row.get("sha256")):
            raise ValueError(f"positive-current input binding differs: {key}")
    sources = audit.get("source_sha256")
    if (not isinstance(sources, dict) or set(sources) != set(POSITIVE_CURRENT_AUDIT_SOURCE_PATHS)
            or not all(_valid_sha256(value) for value in sources.values())):
        raise ValueError("positive-current audit source bindings differ")
    return audit


def _load_positive_current_inputs(c):
    """Read only frozen inputs; never construct a model or revive old budgets."""
    candidate = c["positive_current_candidate"]
    audit = candidate["actual_model_audit"]
    data = {}
    for key, row in audit["inputs"].items():
        path = PROJECT_ROOT / row["path"]
        if _sha256(path) != row["sha256"]:
            raise ValueError(f"positive-current input SHA differs: {key}")
        data[key] = json.loads(path.read_text())
    for relative, digest in audit["source_sha256"].items():
        if _sha256(PROJECT_ROOT / relative) != digest:
            raise ValueError(f"positive-current audit source SHA differs: {relative}")
    if (audit["source_sha256"][candidate["component_source"]]
            != candidate["component_source_sha256"]):
        raise ValueError("positive-current component differs from its development registration")
    historical = data["reference_equation_contract"]
    if (historical.get("execution_approved") is not False
            or not isinstance(historical.get("budget_consumed"), dict)):
        raise ValueError("historical equation contract must remain closed")
    inherited = _load_inputs(
        historical, permitted_source_drift=audit["permitted_source_drift"],
        allowed_drift_paths=POSITIVE_CURRENT_SOURCE_DRIFT_PATHS,
    )
    terminal = data["terminal_audit"]
    if (terminal.get("slurm_job_id") != "39359" or terminal.get("budget_closed") is not True
            or terminal.get("slurm", {}).get("state") != "FAILED"
            or data["source_manifest"].get("slurm_job_id") != "39359"
            or data["source_summary"].get("status") != "stopped_at_rpt_batch_failure"):
        raise ValueError("positive-current audit requires the closed39359 failure")
    old_record = inherited["source_summary"]["attempts"][0]["cycles"][0]
    new_record = data["source_summary"]["attempts"][0]["cycles"][0]
    for key in ("handoff", "batch"):
        if not _strict_json_equal(old_record[key], new_record[key]):
            raise ValueError(f"39359 physical reconstruction differs from reference: {key}")
    for key in ("posterior_sha256", "observation_sha256"):
        if not _strict_json_equal(inherited["source_manifest"][key], data["source_manifest"][key]):
            raise ValueError(f"39359 model lineage differs: {key}")
    for key in ("rtol", "atol", "effective_options"):
        if not _strict_json_equal(inherited["source_manifest"]["effective_solver"][key],
                                  data["source_manifest"]["effective_solver"][key]):
            raise ValueError(f"39359 solver settings differ: {key}")
    if not _strict_json_equal(
            new_record["forward"]["solver_error_event"]["idaklu_failure_context"],
            data["failure_context"]):
        raise ValueError("39359 failure context does not match its original callback")
    if (audit["inputs"]["failure_context"]["sha256"]
            != terminal.get("returned_context_dedup_reference", {}).get("sha256")):
        raise ValueError("39359 failure context does not match its terminal SHA receipt")
    for key in ("state_count", "y_slices", "y_slices_truncated"):
        if not _strict_json_equal(inherited["failure_context"]["model"][key],
                                  data["failure_context"]["model"][key]):
            raise ValueError(f"39359 saved model metadata differs: {key}")
    if data["failure_context"]["model"]["state_count"] != 185:
        raise ValueError("reference model must have185 saved states")
    if (new_record.get("accepted_for_continuation") is not False
            or new_record["batch"]["batch_index"] != 1
            or len(new_record["batch"]["steps"]) != 4):
        raise ValueError("39359 is not the registered failed batch1")
    # These are fixed installed primary sources, not an instruction to import a native backend.
    installed = metadata.distribution("pybamm")
    for row in data["source_audit"]["source_files"]:
        if row["source"].startswith("pybamm/"):
            relative = Path(row["source"])
            if _sha256(installed.locate_file(relative)) != row["sha256"]:
                raise ValueError(f"installed positive-current source drift: {relative}")
    return {**inherited, **data}


def _audit_positive_current(**kwargs):
    from degradation.joule_mj1_failure_equations import audit_positive_current_candidate
    return audit_positive_current_candidate(**kwargs)


def _run_positive_current_mode(args, c):
    audit = _positive_current_audit_contract(c)
    versions = {name: metadata.version(name) for name in EXPRESSION_VERSIONS}
    if versions != EXPRESSION_VERSIONS:
        raise ValueError(f"positive-current audit runtime drift: {versions}")
    data = _load_positive_current_inputs(c)
    _require_compute_job()
    if os.environ.get("SLURMD_NODENAME") != "c10":
        raise ValueError("positive-current audit requires the registered c10 node")
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError("positive-current audit refuses an existing output directory")
    parent_created = not output.parent.exists()
    output.mkdir(parents=True)
    if parent_created:
        (output.parent / "README.md").write_text(
            "# Positive auxiliary-current static audits\n\n"
            "Each Slurm job has one directory. Retain reports and failures for reproduction; "
            "never overwrite previous runs. These audits do not integrate or resume a state.\n")
    (output / "README.md").write_text(
        "# Positive auxiliary-current static audit\n\n"
        "Two registered four-step reconstructions and one saved returned row. "
        "No integration, IC solve, restart or physical verdict. Keep the reports and source manifest.\n")
    _publish_strict(output / "source_manifest.json", {
        "job_id": os.environ["SLURM_JOB_ID"], "config_sha256": _sha256(args.config),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "input_sha256": audit["inputs"], "audit_source_sha256": audit["source_sha256"],
        "permitted_source_drift": audit["permitted_source_drift"], "versions": versions,
        "source_job_id": "39359", "state_scope": "one_returned_row_static_only_not_resumable",
    })
    summary = dict(status="initializing", reconstruction_attempts=0, case_comparison_attempts=0,
        ode_solves=0, algebraic_solves=0, consistent_initialisation_solves=0,
        rpt_batch_attempts=0, m_cycle_attempts=0, retry_or_replacement_attempts=0,
        native_compilations=0, training=0, state_resumed=False,
        source_matched=False, parameter_truth_available=False, verdict_emitted=False)
    _publish_strict(output / "summary.json", summary)
    try:
        with corrected_spatial_averages():
            summary["reconstruction_attempts"] = 1
            _publish_strict(output / "summary.json", summary)
            baseline, inputs, provenance = _reconstruct(data, args.data_root, args.results_root)
            summary["baseline_reconstruction"] = provenance
            summary["reconstruction_attempts"] = 2
            _publish_strict(output / "summary.json", summary)
            candidate, candidate_inputs, provenance = _reconstruct(
                data, args.data_root, args.results_root, positive_current_candidate=True)
            summary["candidate_reconstruction"] = provenance
            if not _strict_json_equal(inputs, candidate_inputs):
                raise ValueError("positive-current baseline/candidate inputs differ")
            summary["case_comparison_attempts"] = 1
            _publish_strict(output / "summary.json", summary)
            report = _audit_positive_current(
                baseline_model=baseline, candidate_model=candidate,
                failure_context=data["failure_context"], inputs=inputs,
                expected_removed_states=5,
            )
        _publish_strict(output / "positive_current_audit.json", report)
        summary["status"] = "audit_completed"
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
    parser.add_argument("--positive-current-audit", action="store_true")
    args = parser.parse_args(argv)
    c = json.loads(args.config.read_text())
    if args.positive_current_audit:
        return _run_positive_current_mode(args, c)
    if c.get("purpose") == OCP_CANDIDATE_PURPOSE:
        return _run_ocp_candidate_mode(args, c)
    if c.get("purpose") == RETURNED_RESIDUAL_PURPOSE:
        return _run_returned_residual_mode(args, c)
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
