"""Audit a saved native REST state without integration or an IC solve."""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
from importlib import metadata
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np

from degradation.joule_mj1_failure_equations import audit_native_return_state
from degradation.joule_mj1_spatial_average import corrected_spatial_averages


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

NEGATIVE_CURRENT_TRIAL_PURPOSE = "cell_1_saved_negative_current_corrected_trial_closure_audit"
NEGATIVE_CURRENT_TRIAL_BASE_CONTRACT = "configs/joule_mj1_7d_native_error_test.json"
NEGATIVE_CURRENT_TRIAL_RUN = (
    "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
    "dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_tail"
)
NEGATIVE_CURRENT_TRIAL_SOURCE_RUN = f"{NEGATIVE_CURRENT_TRIAL_RUN}/39394"
NEGATIVE_CURRENT_TRIAL_DIAGNOSTIC_RUN = (
    f"{NEGATIVE_CURRENT_TRIAL_RUN}/failure_context/native_error_test/39486"
)
NEGATIVE_CURRENT_TRIAL_INPUTS = {
    "failure_context": f"{NEGATIVE_CURRENT_TRIAL_DIAGNOSTIC_RUN}/idaklu_failure_context.json",
    "corrected_trial": f"{NEGATIVE_CURRENT_TRIAL_DIAGNOSTIC_RUN}/idas_corrected_trial.json",
    "trial_capture_audit": f"{NEGATIVE_CURRENT_TRIAL_DIAGNOSTIC_RUN}/trial_capture_audit.json",
    "diagnostic_summary": f"{NEGATIVE_CURRENT_TRIAL_DIAGNOSTIC_RUN}/summary.json",
    "diagnostic_manifest": f"{NEGATIVE_CURRENT_TRIAL_DIAGNOSTIC_RUN}/source_manifest.json",
    "diagnostic_terminal_audit": f"{NEGATIVE_CURRENT_TRIAL_DIAGNOSTIC_RUN}/terminal_audit.json",
    "source_summary": f"{NEGATIVE_CURRENT_TRIAL_SOURCE_RUN}/summary.json",
    "source_manifest": f"{NEGATIVE_CURRENT_TRIAL_SOURCE_RUN}/source_manifest.json",
    "source_run_audit": f"{NEGATIVE_CURRENT_TRIAL_SOURCE_RUN}/run_audit.json",
    "source_terminal_audit": f"{NEGATIVE_CURRENT_TRIAL_SOURCE_RUN}/terminal_audit.json",
    "source_checkpoint_read_audit": f"{NEGATIVE_CURRENT_TRIAL_SOURCE_RUN}/checkpoint_read_audit.json",
    "base_pilot_config": "configs/joule_mj1_7d_plating_scale_0p00001.json",
    "accessible_domain_contract": "configs/joule_mj1_7d_wetted_domain_pilot.json",
    "posterior_manifest": "results/SBI_0.1C/parameter_trajectory_cell_1/manifest.json",
    "posterior_metadata": "results/SBI_0.1C/parameter_trajectory_cell_1/metadata.json",
    "posterior_draws": "results/SBI_0.1C/parameter_trajectory_cell_1/posterior_draws.npz",
    "training_manifest": "results/SBI_0.1C/training/manifest.json",
    "observation_qv": "data/LG_MJ1/observations/cell_1/rpt_100/observation_qv.npy",
    "observation_report": "data/LG_MJ1/observations/cell_1/rpt_100/report.json",
    "physical_prior_config": "configs/sbi_0p1c_physical_prior.json",
    "seven_d_prior_config": "configs/mj1_li2025_7d_informative_prior.json",
    "seven_d_transfer_audit": "results/degradation_priors/joule_mj1_7d_transfer_audit.json",
    "seven_d_source_audit": "results/degradation_priors/li2025_7d_source_audit.json",
}
NEGATIVE_CURRENT_TRIAL_SOURCE_PATHS = (
    "scripts/joule_mj1_7d_failure_equations.py",
    "slurm/joule_mj1_7d_failure_equations.sbatch",
    "src/degradation/joule_mj1_failure_equations.py",
    "src/degradation/joule_mj1_idaklu_diagnostic.py",
    "src/degradation/joule_mj1_checkpoint.py",
    "src/degradation/joule_mj1_state_transfer.py",
    "src/degradation/joule_mj1_11d_input.py",
    "src/degradation/joule_mj1_7d_fixed_parameters.py",
    "src/degradation/joule_mj1_7d_forward.py",
    "src/degradation/joule_mj1_dryout.py",
    "src/degradation/joule_mj1_dryout_observables.py",
    "src/degradation/joule_mj1_positive_current.py",
    "src/degradation/joule_mj1_dryout_bridge.py",
    "src/degradation/joule_mj1_wetted_domain.py",
    "src/degradation/joule_mj1_wetted_domain_boundary.py",
    "src/degradation/joule_mj1_wetted_domain_forward.py",
    "src/degradation/joule_mj1_spatial_average.py",
    "src/degradation/li2025_7d_parameters.py",
    "src/calibration/sbi_0p1c_observation.py",
    "src/calibration/sbi_0p1c_prior.py",
    "configs/cell_specs/__init__.py",
    "configs/cell_specs/lg_mj1_spec.py",
)
NEGATIVE_CURRENT_TRIAL_RESOURCES = {
    "partition": "CPUcompute", "node": "c10", "cpus": 4,
    "time_limit": "01:00:00", "requeue": False,
}
NEGATIVE_CURRENT_TRIAL_SCOPE = {
    "reconstruction_attempts": 1,
    "selected_step_evaluations": 1,
    "saved_rows": 1,
    "state_count": 180,
    "removed_states": 0,
    "ode_integrations": 0,
    "algebraic_solves": 0,
    "ic_solves": 0,
    "native_solver_calls": 0,
    "private_runtime_imports": 0,
    "pickle_reads": 0,
    "integrations": 0,
    "training": 0,
    "rpt_batch_attempts": 0,
    "m_cycle_attempts": 0,
    "rhs_evaluations": 0,
    "mass_matrix_evaluations": 0,
    "full_dae_F_evaluations": 0,
    "native_weighted_residual_evaluations": 0,
    "state_perturbations": 0,
    "state_projections": 0,
    "state_truncations": 0,
    "state_reorderings": 0,
}
NEGATIVE_CURRENT_TRIAL_METADATA = {
    "source_job_id": "39486",
    "source_batch_index": 10,
    "diagnostic_batch_index": 11,
    "trial_call_id": 1189,
    "trial_state_count": 180,
    "selected_step_number": 4,
    "selected_step_phase": "rpt100_0p5c_soc_10_rest2",
    "expected_step_start_time_s": 2015.323380668337,
    "expected_trial_time_s": 2929.809829525303,
    "expected_source_fraction": 0.9992844428685749,
    "expected_target_fraction": 0.9992695448395765,
    "expected_liquid_lithium_mol": 0.004994567999999995,
    "expected_target_pore_volume_m3": 4.154993556093904e-06,
}
NEGATIVE_CURRENT_TRIAL_VERSIONS = {
    "pybamm": "26.4.3", "pybammsolvers": "0.6.0", "casadi": "3.7.2", "numpy": "2.3.5",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _publish(path: Path, payload: dict) -> None:
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(pending, path)


def _strict_json_equal(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return (actual.keys() == expected.keys()
                and all(_strict_json_equal(actual[key], value) for key, value in expected.items()))
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _strict_json_equal(a, e) for a, e in zip(actual, expected, strict=True))
    return actual == expected


def _require_compute_job():
    if (not os.getenv("SLURM_JOB_ID", "").isdigit()
            or os.getenv("SLURM_JOB_PARTITION") != "CPUcompute"
            or os.getenv("SLURM_CPUS_PER_TASK") != "4"):
        raise ValueError("nominal RPT pilot requires a CPUcompute Slurm job with4 CPUs")


def _public_solver_package_provenance():
    """Confirm the ordinary pp package location; never activate isolated native_build paths."""
    import importlib

    package = importlib.import_module("pybammsolvers")
    idaklu = importlib.import_module("pybammsolvers.idaklu")
    package_path = Path(package.__file__).resolve()
    idaklu_path = Path(idaklu.__file__).resolve()
    private_build_root = (PROJECT_ROOT / "results/degradation_priors/cell_1_wetted_domain/"
                          "nominal_rpt_nonlinear_probe/dfn_expression_audit/ocp_candidate/"
                          "rpt_probe/native_build").resolve()
    if (package_path.is_relative_to(private_build_root)
            or idaklu_path.is_relative_to(private_build_root)
            or not package_path.is_relative_to(Path(sys.prefix).resolve())
            or not idaklu_path.is_relative_to(Path(sys.prefix).resolve())):
        raise ValueError("current closure audit must use only the standard pp pybammsolvers package")
    return {
        "package_file": str(package_path),
        "idaklu_extension_file": str(idaklu_path),
        "under_python_prefix": True,
        "isolated_private_native_build_activated": False,
        "private_runtime_imports": 0,
        "native_solver_calls": 0,
    }


def rebuild_boundary_and_handoff(record):
    """Lazily import the JSON-only accepted-boundary reconstruction helper."""
    from degradation.joule_mj1_checkpoint import rebuild_boundary_and_handoff as rebuild
    return rebuild(record)


def _candidate(*args, **kwargs):
    """Import the checkpoint-capable pilot lazily for legacy audit modes only."""
    from scripts.joule_mj1_7d_pilot import _candidate as build_candidate
    return build_candidate(*args, **kwargs)


def _negative_current_trial_audit_config(root):
    try:
        return root["positive_current_candidate"]["corrected_trial_observer"][
            "current_closure_audit"
        ]
    except (KeyError, TypeError) as error:
        raise ValueError("current_closure_audit is missing from the corrected-trial observer") from error


def _validate_negative_current_trial_contract(root):
    """Validate the new, independently gated static closure budget only."""
    observer = root.get("positive_current_candidate", {}).get("corrected_trial_observer", {})
    capture = observer.get("rpt_capture", {})
    if (observer.get("method_approved") is not True
            or observer.get("execution_approved") is not False
            or not isinstance(observer.get("authorization"), dict)
            or observer.get("budget_consumed", {}).get("slurm_job_id") != "39449"
            or observer.get("budget_consumed", {}).get("state") != "COMPLETED"
            or observer.get("budget_consumed", {}).get("unused_budget_reusable") is not False
            or capture.get("execution_approved") is not False
            or capture.get("budget_consumed", {}).get("slurm_job_id") != "39486"
            or capture.get("budget_consumed", {}).get("state") != "FAILED"
            or capture.get("budget_consumed", {}).get("unused_budget_reusable") is not False):
        raise ValueError("the closed 39486 corrected-trial source gate differs")

    audit = _negative_current_trial_audit_config(root)
    if audit.get("purpose") != NEGATIVE_CURRENT_TRIAL_PURPOSE:
        raise ValueError("current closure audit purpose differs")
    if type(audit.get("method_approved")) is not bool:
        raise ValueError("current closure audit method_approved must be boolean")
    method_authorization = audit.get("method_authorization")
    if audit["method_approved"]:
        if (not isinstance(method_authorization, dict)
                or set(method_authorization) != {"source", "scope"}
                or any(type(method_authorization.get(key)) is not str
                       or not method_authorization[key].strip()
                       for key in ("source", "scope"))):
            raise ValueError("current closure method approval needs a named authorization")
    elif method_authorization is not None:
        raise ValueError("unapproved current closure method cannot carry authorization")

    if type(audit.get("execution_approved")) is not bool:
        raise ValueError("current closure execution_approved must be boolean")
    authorization = audit.get("authorization")
    if audit["execution_approved"]:
        if (not isinstance(authorization, dict) or set(authorization) != {"source", "scope"}
                or any(type(authorization.get(key)) is not str or not authorization[key].strip()
                       for key in ("source", "scope"))):
            raise ValueError("current closure execution needs a named independent authorization")
    elif authorization is not None:
        raise ValueError("unapproved current closure execution cannot carry authorization")
    if audit.get("budget_consumed") is not False:
        raise ValueError("current closure audit budget is consumed")

    expected_inputs = {
        key: {"path": path}
        for key, path in NEGATIVE_CURRENT_TRIAL_INPUTS.items()
    }
    expected_paths = set(NEGATIVE_CURRENT_TRIAL_SOURCE_PATHS)
    if set(audit) != {
        "purpose", "method_approved", "method_authorization", "execution_approved",
        "authorization", "budget_consumed", "inputs", "source_sha256", "resources", "scope",
    }:
        raise ValueError("unregistered current closure audit fields")
    inputs = audit.get("inputs")
    if not isinstance(inputs, dict) or set(inputs) != set(expected_inputs):
        raise ValueError("current closure input list differs")
    for key, expected in expected_inputs.items():
        row = inputs[key]
        if (not isinstance(row, dict) or set(row) != {"path", "sha256"}
                or row.get("path") != expected["path"]
                or not _valid_sha256(row.get("sha256"))):
            raise ValueError(f"current closure input binding differs: {key}")
        if Path(row["path"]).suffix in {".pkl", ".pickle", ".cloudpickle"}:
            raise ValueError("current closure may not read a serialized checkpoint")

    sources = audit.get("source_sha256")
    if (not isinstance(sources, dict) or set(sources) != expected_paths
            or not all(_valid_sha256(value) for value in sources.values())):
        raise ValueError("current closure source SHA bindings differ")
    if not _strict_json_equal(audit.get("resources"), NEGATIVE_CURRENT_TRIAL_RESOURCES):
        raise ValueError("current closure resource scope differs")
    if not _strict_json_equal(audit.get("scope"), NEGATIVE_CURRENT_TRIAL_SCOPE):
        raise ValueError("current closure static evaluation scope differs")
    return audit


def _load_negative_current_trial_json_inputs(audit, *, project_root=PROJECT_ROOT):
    data = {}
    input_sha256 = {}
    for key, row in audit["inputs"].items():
        path = (project_root / row["path"]).resolve(strict=True)
        if not path.is_relative_to(project_root.resolve()):
            raise ValueError(f"current closure input escapes the project: {key}")
        digest = _sha256(path)
        if digest != row["sha256"]:
            raise ValueError(f"current closure input SHA differs: {key}")
        input_sha256[key] = digest
        if path.suffix == ".json":
            value = json.loads(path.read_text(encoding="utf-8"))
            if (key == "seven_d_prior_config" and not isinstance(value, list)) or (
                    key != "seven_d_prior_config" and not isinstance(value, dict)):
                raise ValueError(f"current closure JSON input must be an object: {key}")
            data[key] = value
        else:
            data[key] = path

    for relative, digest in audit["source_sha256"].items():
        path = (project_root / relative).resolve(strict=True)
        if not path.is_relative_to(project_root.resolve()) or _sha256(path) != digest:
            raise ValueError(f"current closure source SHA differs: {relative}")
    data["input_sha256"] = input_sha256
    data["audit_source_sha256"] = dict(audit["source_sha256"])
    return data


def _preflight_negative_current_trial_sources(audit, *, project_root=PROJECT_ROOT):
    """Check SHA-bound JSON and array metadata; no model or OCP evaluation."""
    data = _load_negative_current_trial_json_inputs(audit, project_root=project_root)
    _validate_negative_current_trial_records(data)

    base = data["base_pilot_config"]
    domain = data["accessible_domain_contract"]
    if (base.get("purpose") != "single_candidate_rpt100_to_m101_solver_feasibility_only"
            or base.get("cell_id") != 1 or base.get("rpt_cycle") != 100
            or base.get("draw_index") != 942 or base.get("truth_available") is not False
            or base.get("scientific_verdict_enabled") is not False):
        raise ValueError("base 11D/7D candidate identity differs")
    if (domain.get("purpose") != "cell_1_accessible_domain_two_cycle_feasibility"
            or domain.get("cycles") != [101, 102]
            or domain.get("base_pilot_config") != NEGATIVE_CURRENT_TRIAL_INPUTS["base_pilot_config"]
            or domain.get("base_pilot_config_sha256") != data["input_sha256"]["base_pilot_config"]):
        raise ValueError("accessible-domain contract does not bind the registered base candidate")
    diagnostic_inputs = data["diagnostic_manifest"].get("input_sha256", {})
    if any(diagnostic_inputs.get(key) != data["input_sha256"][input_key]
           for key, input_key in (("base_pilot_config", "base_pilot_config"),
                                  ("accessible_domain_contract", "accessible_domain_contract"),
                                  ("prior_config", "seven_d_prior_config"))):
        raise ValueError("39486 base/domain/prior input lineage differs")
    checkpoint = data["diagnostic_manifest"].get("source_checkpoint", {})
    if (checkpoint.get("source_run") != NEGATIVE_CURRENT_TRIAL_SOURCE_RUN
            or checkpoint.get("source_summary") != NEGATIVE_CURRENT_TRIAL_INPUTS["source_summary"]
            or checkpoint.get("source_manifest") != NEGATIVE_CURRENT_TRIAL_INPUTS["source_manifest"]
            or checkpoint.get("source_summary_sha256") != data["input_sha256"]["source_summary"]
            or checkpoint.get("source_manifest_sha256") != data["input_sha256"]["source_manifest"]
            or checkpoint.get("source_slurm_job_id") != "39394"
            or checkpoint.get("source_batch_index") != 10
            or not str(checkpoint.get("source_state", "")).endswith("rpt100_batch_10_state.pkl")):
        raise ValueError("39486 manifest does not identify 39394 accepted batch10 as source")
    tail = data["diagnostic_manifest"].get("rpt_tail_corrected_trial", {})
    if (tail.get("source_run") != NEGATIVE_CURRENT_TRIAL_SOURCE_RUN
            or tail.get("source_batch_index") != 10
            or tail.get("diagnostic_batch_index") != 11
            or tail.get("source_artifact_sha256", {}).get(
                NEGATIVE_CURRENT_TRIAL_INPUTS["source_summary"]
            ) != data["input_sha256"]["source_summary"]
            or tail.get("source_artifact_sha256", {}).get(
                NEGATIVE_CURRENT_TRIAL_INPUTS["source_manifest"]
            ) != data["input_sha256"]["source_manifest"]):
        raise ValueError("39486 corrected-trial recipe does not bind the accepted batch10 source")

    posterior_manifest = data["posterior_manifest"]
    posterior_metadata = data["posterior_metadata"]
    if (posterior_metadata.get("cell_id") != 1
            or posterior_metadata.get("dataset_role") != "Joule-adapted"
            or posterior_metadata.get("parameter_semantics") != "current_RPT_effective_parameters_not_BOL"
            or posterior_metadata.get("rpt_cycles") != [100, 200, 300, 400, 500]):
        raise ValueError("11D posterior metadata identity or meaning differs")
    posterior_dir = project_root / Path(NEGATIVE_CURRENT_TRIAL_INPUTS["posterior_draws"]).parent
    for key, filename in (("posterior_metadata", "metadata.json"),
                          ("posterior_draws", "posterior_draws.npz")):
        if posterior_manifest.get("files_sha256", {}).get(filename) != data["input_sha256"][key]:
            raise ValueError(f"11D posterior manifest SHA differs: {filename}")
    if (data["input_sha256"]["physical_prior_config"]
            != posterior_metadata.get("source_sha256", {}).get("configs/sbi_0p1c_physical_prior.json")
            or _sha256(project_root / NEGATIVE_CURRENT_TRIAL_INPUTS["training_manifest"])
            != posterior_metadata.get("training_manifest_sha256")):
        raise ValueError("11D posterior prior or training lineage differs")
    observation_report = data["observation_report"]
    if (observation_report.get("cell_id") != 1
            or observation_report.get("nominal_checkpoint_cycles") != 100
            or observation_report.get("source_member") != "D/D_1.csv"
            or observation_report.get("observation_sha256") != data["input_sha256"]["observation_qv"]):
        raise ValueError("11D Q–V metadata identity differs")
    source = posterior_metadata.get("rpt_source_records", [{}])[0]
    if (source.get("rpt_cycle") != 100 or source.get("source_member") != "D/D_1.csv"
            or source.get("observation_sha256") != data["input_sha256"]["observation_qv"]
            or posterior_metadata.get("sampling", {}).get("draws_per_rpt") != 1000):
        raise ValueError("11D posterior does not bind the registered RPT100 observation")

    draw_index = data["base_pilot_config"].get("draw_index")
    with np.load(data["posterior_draws"], allow_pickle=False) as arrays:
        expected_names = [row["key"] for row in posterior_metadata.get("parameters", [])]
        if (arrays["cell_id"].tolist() != [1]
                or arrays["rpt_cycles"].tolist() != [100, 200, 300, 400, 500]
                or arrays["source_members"].tolist()[0] != "D/D_1.csv"
                or arrays["parameter_names"].tolist() != expected_names
                or arrays["model_coordinate_draws"].shape != (5, 1000, 11)
                or arrays["physical_parameter_draws"].shape != (5, 1000, 11)
                or isinstance(draw_index, bool) or not isinstance(draw_index, int)
                or not 0 <= draw_index < arrays["physical_parameter_draws"].shape[1]):
            raise ValueError("11D posterior draw array identity or dimensions differ")
    observation = np.load(data["observation_qv"], allow_pickle=False)
    if observation.shape != (100, 2) or observation.dtype != np.float32:
        raise ValueError("RPT100 observation array must be float32 (100, 2)")
    data["posterior_root"] = posterior_dir
    data["posterior_draw_index"] = draw_index
    return data


def _record_from_summary(summary, *, batch_index):
    attempts = summary.get("attempts")
    if (not isinstance(attempts, list) or len(attempts) != 1
            or attempts[0].get("case") != "positive_current_candidate"):
        raise ValueError("current closure source must contain exactly the registered candidate case")
    cycles = attempts[0].get("cycles")
    if not isinstance(cycles, list):
        raise ValueError("current closure source cycles are missing")
    matches = [row for row in cycles if row.get("batch", {}).get("batch_index") == batch_index]
    if len(matches) != 1:
        raise ValueError(f"current closure requires exactly one batch{batch_index} record")
    return matches[0]


def _validate_negative_current_trial_records(data):
    """Bind the failed batch11 point to accepted batch10's *next* boundary."""
    source_summary = data["source_summary"]
    source_manifest = data["source_manifest"]
    source_terminal = data["source_terminal_audit"]
    source_run_audit = data["source_run_audit"]
    source_checkpoint_audit = data["source_checkpoint_read_audit"]
    diagnostic_summary = data["diagnostic_summary"]
    diagnostic_manifest = data["diagnostic_manifest"]
    diagnostic_terminal = data["diagnostic_terminal_audit"]
    failure_context = data["failure_context"]
    corrected_trial = data["corrected_trial"]
    capture_audit = data["trial_capture_audit"]

    source_record = _record_from_summary(source_summary, batch_index=10)
    diagnostic_record = _record_from_summary(diagnostic_summary, batch_index=11)
    if (source_summary.get("status") != "stopped_at_rpt_failure"
            or source_manifest.get("slurm_job_id") != "39394"
            or source_terminal.get("slurm_job_id") != "39394"
            or source_terminal.get("budget_closed") is not True
            or source_terminal.get("slurm", {}).get("state") != "FAILED"
            or source_terminal.get("unused_budget_reusable") is not False
            or source_terminal.get("last_accepted_checkpoint", {}).get("batch_index") != 10
            or source_run_audit.get("source_summary_sha256") != data["input_sha256"]["source_summary"]
            or source_run_audit.get("status") != "stopped_at_rpt_failure"
            or source_run_audit.get("accepted_batches") != 11
            or source_run_audit.get("accepted_records", [{}])[-1].get("batch_index") != 10
            or source_run_audit.get("accepted_records", [{}])[-1].get("accepted") is not True
            or source_checkpoint_audit.get("kind") != "last_accepted39394_batch10_checkpoint_read_audit"
            or source_checkpoint_audit.get("source_summary_sha256") != data["input_sha256"]["source_summary"]
            or source_checkpoint_audit.get("source_manifest_sha256") != data["input_sha256"]["source_manifest"]
            or source_checkpoint_audit.get("source_state_sha256")
                != source_terminal.get("last_accepted_checkpoint", {}).get("sha256")
            or source_checkpoint_audit.get("source_metadata", {}).get("source_batch_index") != 10
            or source_checkpoint_audit.get("new_model_constructions_or_equation_evaluations") != 0
            or source_checkpoint_audit.get("new_integration_or_IC_solves") != 0
            or source_checkpoint_audit.get("failing_batch11_state_accepted") is not False
            or source_record.get("accepted_for_continuation") is not True
            or source_record.get("boundary_update", {}).get("accepted") is not True):
        raise ValueError("39394 accepted batch10 boundary provenance is not qualified")
    if (diagnostic_manifest.get("slurm_job_id") != "39486"
            or diagnostic_summary.get("status") != "stopped_at_rpt_batch_failure"
            or diagnostic_terminal.get("slurm_job_id") != "39486"
            or diagnostic_terminal.get("budget_closed") is not True
            or diagnostic_terminal.get("slurm", {}).get("state") != "FAILED"
            or diagnostic_terminal.get("unused_budget_reusable") is not False
            or diagnostic_record.get("accepted_for_continuation") is not False):
        raise ValueError("39486 failed trial source budget is not closed")
    if (source_manifest.get("posterior_sha256") != diagnostic_manifest.get("posterior_sha256")
            or source_manifest.get("observation_sha256") != diagnostic_manifest.get("observation_sha256")):
        raise ValueError("39394/39486 posterior and observation lineage differs")

    boundary, handoff = rebuild_boundary_and_handoff(source_record)
    next_handoff = asdict(handoff) if is_dataclass(handoff) else dict(handoff)
    if _strict_json_equal(source_record.get("handoff"), next_handoff):
        raise ValueError("batch10 handoff is its starting boundary, not the next boundary")
    if not _strict_json_equal(diagnostic_record.get("handoff"), next_handoff):
        raise ValueError("39486 handoff differs from the rebuilt accepted batch10 boundary update")
    if (next_handoff.get("source_fraction") != NEGATIVE_CURRENT_TRIAL_METADATA["expected_source_fraction"]
            or next_handoff.get("target_fraction") != NEGATIVE_CURRENT_TRIAL_METADATA["expected_target_fraction"]
            or next_handoff.get("source_liquid_lithium_mol")
                != NEGATIVE_CURRENT_TRIAL_METADATA["expected_liquid_lithium_mol"]
            or next_handoff.get("target_liquid_lithium_mol")
                != NEGATIVE_CURRENT_TRIAL_METADATA["expected_liquid_lithium_mol"]
            or next_handoff.get("target_pore_volume_m3")
                != NEGATIVE_CURRENT_TRIAL_METADATA["expected_target_pore_volume_m3"]):
        raise ValueError("rebuilt accepted batch10 next-boundary quantities differ")
    domain_init = diagnostic_record["forward"].get("domain_initialisation", {})
    required_inputs = domain_init.get("required_inputs", {})
    if (domain_init.get("solver_executed") is not False
            or domain_init.get("fraction_before") != next_handoff["source_fraction"]
            or domain_init.get("fraction_after") != next_handoff["target_fraction"]
            or domain_init.get("liquid_lithium_after_mol") != next_handoff["target_liquid_lithium_mol"]
            or required_inputs.get("Joule MJ1 accessible electrode domain fraction")
                != next_handoff["target_fraction"]):
        raise ValueError("39486 domain initialisation metadata differs from the accepted next boundary")

    steps = diagnostic_record.get("batch", {}).get("steps")
    step_results = diagnostic_record.get("forward", {}).get("step_results")
    if (not isinstance(steps, list) or len(steps) != 4
            or steps[3].get("phase") != NEGATIVE_CURRENT_TRIAL_METADATA["selected_step_phase"]
            or not isinstance(step_results, list) or len(step_results) != 4
            or step_results[2].get("end_time_s")
                != NEGATIVE_CURRENT_TRIAL_METADATA["expected_step_start_time_s"]
            or step_results[3].get("phase") != NEGATIVE_CURRENT_TRIAL_METADATA["selected_step_phase"]
            or step_results[3].get("actual_termination") != "solver_error"
            or step_results[3].get("end_time_s") is not None):
        raise ValueError("39486 selected REST2 start metadata differs")

    trial = failure_context.get("native_corrected_trial", {})
    if (trial.get("qualified") is not True
            or trial.get("source_semantics") != "nls_converged_lte_rejected_corrected_trial"
            or trial.get("state_count") != 180
            or trial.get("solve_call_id") != NEGATIVE_CURRENT_TRIAL_METADATA["trial_call_id"]
            or trial.get("captured_solve_call_id") != NEGATIVE_CURRENT_TRIAL_METADATA["trial_call_id"]
            or trial.get("native_terminal_flag") != 0
            or trial.get("solution_flag") != -3
            or trial.get("trial_time") != NEGATIVE_CURRENT_TRIAL_METADATA["expected_trial_time_s"]
            or trial.get("physical_acceptance_checked") is not False):
        raise ValueError("39486 corrected trial identity or semantics differs")
    if (corrected_trial.get("kind") != "idas_lte_corrected_trial"
            or corrected_trial.get("capture_status") != "captured"
            or corrected_trial.get("state_count") != 180
            or corrected_trial.get("solve_call_id") != trial.get("solve_call_id")
            or corrected_trial.get("captured_solve_call_id") != trial.get("captured_solve_call_id")
            or corrected_trial.get("trial_time") != trial.get("trial_time")
            or corrected_trial.get("trial_y") != trial.get("trial_y")
            or corrected_trial.get("trial_yp") != trial.get("trial_yp")):
        raise ValueError("39486 raw corrected trial differs from the captured context")
    for name in ("trial_y", "trial_yp"):
        values = np.asarray(trial.get(name), dtype=np.float64)
        if values.shape != (180,) or not np.isfinite(values).all():
            raise ValueError(f"39486 corrected trial {name} must be finite and length180")
    if (capture_audit.get("kind") != "same_call_corrected_trial_metadata_and_array_audit"
            or capture_audit.get("same_call_id") != trial.get("solve_call_id")
            or capture_audit.get("state_count") != 180
            or capture_audit.get("all_call_ids_match") is not True
            or capture_audit.get("same_trial_metadata_match") is not True
            or capture_audit.get("raw_and_normalized_trial_vectors_equal") is not True
            or capture_audit.get("raw_trial_sha256") != data["input_sha256"]["corrected_trial"]
            or capture_audit.get("source_context_sha256") != data["input_sha256"]["failure_context"]
            or capture_audit.get("trial_semantics") != trial.get("source_semantics")
            or capture_audit.get("trial_time") != trial.get("trial_time")
            or capture_audit.get("rows", {}).get("y", {}).get("trial_count") != 180
            or capture_audit.get("rows", {}).get("yp", {}).get("trial_count") != 180):
        raise ValueError("39486 corrected trial capture audit differs")

    data["source_record"] = source_record
    data["diagnostic_record"] = diagnostic_record
    data["handoff"] = handoff
    data["boundary"] = boundary
    data["step_start_time_s"] = NEGATIVE_CURRENT_TRIAL_METADATA["expected_step_start_time_s"]
    data["trial_time_s"] = float(trial["trial_time"])
    return data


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


def _negative_current_trial_parameter_values(data):
    """Build the registered 11D/7D ParameterValues after the execution gate."""
    import pybamm
    from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020

    from degradation.joule_mj1_11d_input import (
        load_cell_1_100_cycle_11d_input,
    )
    from degradation.joule_mj1_7d_fixed_parameters import (
        PyBaMMFunctionHypothesis,
        RPT100MechanisticInitialState,
        RPT100ReservoirState,
        build_joule_mj1_7d_fixed_parameter_candidate,
        select_cell_1_100_cycle_11d_draw,
    )

    base = data["base_pilot_config"]
    bundle = load_cell_1_100_cycle_11d_input(
        data_root=PROJECT_ROOT / "data",
        results_root=PROJECT_ROOT / "results",
        config_path=PROJECT_ROOT / NEGATIVE_CURRENT_TRIAL_INPUTS["physical_prior_config"],
    )
    if (bundle["posterior_sha256"] != data["diagnostic_manifest"].get("posterior_sha256")
            or bundle["observation_sha256"] != data["diagnostic_manifest"].get("observation_sha256")):
        raise ValueError("decoded 11D bundle differs from the preflight lineage")
    draw = select_cell_1_100_cycle_11d_draw(bundle, base["draw_index"])
    state_source = base["mechanistic_state"]
    reservoir_source = base["reservoir_state"]
    state = RPT100MechanisticInitialState(
        **state_source["values"], source_status=state_source["source_status"],
        field_provenance=state_source["field_provenance"],
    )
    reservoir = RPT100ReservoirState(
        **reservoir_source["values"], source_status=reservoir_source["source_status"],
        field_provenance=reservoir_source["field_provenance"],
    )
    function = PyBaMMFunctionHypothesis(
        function=graphite_volume_change_Ai2020,
        source_reference="PyBaMM 26.4.3 OKane2022 graphite_volume_change_Ai2020",
        status="source_transfer_hypothesis",
        rationale="Registered feasibility transfer hypothesis; unchanged for this static audit.",
    )
    candidate = build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=draw,
        mechanistic_state=state,
        reservoir_state=reservoir,
        seven_d_log10_values=base["seven_d_log10"],
        seven_d_role=base["seven_d_role"],
        plating_state_scale_mol_m3=base.get("plating_state_scale_mol_m3", 1000.0),
        function_overrides={"Negative electrode volume change": function},
        transfer_audit_path=PROJECT_ROOT / NEGATIVE_CURRENT_TRIAL_INPUTS["seven_d_transfer_audit"],
    )
    if not candidate.parameter_keys_complete_for_audited_dfn:
        raise ValueError("registered 11D/7D ParameterValues are incomplete for the audited DFN")
    solver_config = base["solver"]
    template = {
        "max_step_duration": solver_config["max_step_duration"],
        "var_pts": dict(solver_config["var_pts"]),
        "rtol": float(solver_config["rtol"]),
        "atol": float(solver_config["atol"]),
    }
    return candidate, template, bundle


def _negative_current_trial_runtime_factory():
    import pybamm
    from degradation.joule_mj1_wetted_domain import ACCESSIBLE_DOMAIN_INPUT
    from degradation.joule_mj1_wetted_domain_forward import JouleMj1WettedDomainForward
    return pybamm, JouleMj1WettedDomainForward, ACCESSIBLE_DOMAIN_INPUT


def _reconstruct_negative_current_trial(data, data_root, results_root):
    candidate, template, bundle = _negative_current_trial_parameter_values(data)
    pybamm, forward_class, accessible_domain_input = _negative_current_trial_runtime_factory()
    effective_solver = pybamm.CasadiSolver(
        mode="safe", rtol=template["rtol"], atol=template["atol"],
    )
    runner = forward_class(
        positive_current_candidate=True,
        full_parameter_values=candidate.parameter_values,
        log10_7d_parameters=data["base_pilot_config"]["seven_d_log10"],
        solver=effective_solver,
        handoff=data["handoff"],
        amount_tolerance_mol=data["accessible_domain_contract"]["amount_tolerance_mol"],
        volume_tolerance_m3=data["accessible_domain_contract"]["volume_tolerance_m3"],
        max_step_duration=template["max_step_duration"],
        var_pts=template["var_pts"],
    )
    record = data["diagnostic_record"]
    simulation = runner._simulation("negative_current_corrected_trial_static", record["batch"]["steps"])
    domain_inputs = {accessible_domain_input: data["handoff"].target_fraction}
    simulation.build_for_experiment(inputs=domain_inputs)
    step = simulation.experiment.steps[3]
    unified = simulation._experiment_uses_unified_model
    index = simulation._experiment_step_indices[3] if unified else None
    step_start_time = data["step_start_time_s"]
    inputs = simulation._build_experiment_step_inputs(
        domain_inputs, step, step_start_time, index, include_temperature=unified,
    )
    if inputs.get("start time") != step_start_time or step_start_time == data["trial_time_s"]:
        raise ValueError("REST2 start time must remain distinct from the captured corrected-trial time")
    model = simulation._get_built_experiment_model(step)
    return model, inputs, {
        "source_batch_index": 10,
        "diagnostic_batch_index": 11,
        "original_batch_steps_reconstructed": 4,
        "selected_step_number": 4,
        "selected_step_phase": record["batch"]["steps"][3]["phase"],
        "step_start_time_s": step_start_time,
        "corrected_trial_time_s": data["trial_time_s"],
        "positive_current_candidate": True,
        "parameter_draw_index": candidate.draw_index,
        "posterior_sha256": bundle["posterior_sha256"],
        "observation_sha256": bundle["observation_sha256"],
        "var_pts": template["var_pts"],
        "source_initial_conditions_replayed": False,
        "native_checkpoint_loaded": False,
        "solver_step_called": False,
        "consistent_initialisation_solved": False,
        "OCP_function": "original_lg_mj1_spec",
        "model_scope": "positive_current_candidate_180_state_batch11_REST2",
    }


def _audit_negative_current_trial(*, model, failure_context, inputs):
    from degradation.joule_mj1_failure_equations import audit_negative_current_corrected_trial
    return audit_negative_current_corrected_trial(model, failure_context, inputs=inputs)


def _assert_negative_current_trial_model_metadata(model, failure_context):
    """Reject dimensions or y_slices drift before the audit can evaluate any g row."""
    if getattr(model, "is_discretised", None) is not True:
        raise ValueError("negative-current model must be parameter-processed and discretised")
    if (getattr(model, "len_rhs", None) != 152
            or getattr(model, "len_alg", None) != 28
            or getattr(model, "len_rhs_and_alg", None) != 180):
        raise ValueError("negative-current model partition must be 152 differential + 28 algebraic = 180")

    from degradation.joule_mj1_idaklu_diagnostic import _model
    import pybamm

    captured = failure_context.get("model")
    if (not isinstance(captured, dict) or captured.get("state_count") != 180
            or captured.get("y_slices_truncated") is not False):
        raise ValueError("captured corrected-trial model metadata must be complete at 180 states")
    actual = _model(model, pybamm)
    if (actual.get("available") is not True or actual.get("state_count") != 180
            or actual.get("y_slices_truncated") is not False
            or not _strict_json_equal(actual.get("y_slices"), captured.get("y_slices"))):
        raise ValueError("discretised y_slices order, ranges, scale or reference differs from capture")

    covered_states = bytearray(180)
    for entry in actual["y_slices"]:
        if (not isinstance(entry, dict)
                or entry.get("scale", {}).get("available") is not True
                or entry.get("reference", {}).get("available") is not True):
            raise ValueError("discretised y_slices scale/reference metadata is incomplete")
        for part in entry.get("slices", []):
            start, stop, step = part.get("start"), part.get("stop"), part.get("step")
            if (isinstance(start, bool) or not isinstance(start, int)
                    or isinstance(stop, bool) or not isinstance(stop, int)
                    or start < 0 or stop < start or stop > 180 or step not in (None, 1)):
                raise ValueError("discretised y_slices range is outside the 180-state vector")
            covered_states[start:stop] = b"\x01" * (stop - start)
    if not all(covered_states):
        raise ValueError("discretised y_slices ranges do not cover all 180 states")
    return {
        "passed": True,
        "state_count": 180,
        "differential_state_count": 152,
        "algebraic_state_count": 28,
        "captured_y_slices": captured["y_slices"],
        "discretised_y_slices": actual["y_slices"],
        "slice_scale_reference_matched": True,
        "evaluated_before_any_g": True,
    }


def _sync_negative_current_trial_manifest(output, summary):
    manifest_path = output / "source_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["actual_budget_counters"] = {
        "reconstruction_attempts": summary["reconstruction_attempts"],
        "selected_step_evaluations": summary["selected_step_evaluations"],
    }
    manifest["execution_status"] = summary["status"]
    _publish_strict(manifest_path, manifest)


def _validate_negative_current_trial_report(report, *, trial_time_s):
    if (report.get("schema") != "joule_mj1_negative_current_corrected_trial_audit.v1"
            or report.get("status") != "negative_current_corrected_trial_audited"
            or report.get("point", {}).get("source") != "failure_context.native_corrected_trial"
            or report.get("point", {}).get("trial_time_s") != trial_time_s
            or report.get("point", {}).get("state_count") != 180
            or report.get("point", {}).get("point_unmodified") is not True
            or report.get("model_metadata_gate", {}).get("passed") is not True
            or report.get("model_metadata_gate", {}).get("differential_state_count") != 152
            or report.get("model_metadata_gate", {}).get("algebraic_state_count") != 28
            or report.get("physical_acceptance_evaluated") is not False
            or report.get("parameter_truth_available") is not False
            or report.get("verdict_emitted") is not False
            or report.get("state_modified") is not False):
        raise ValueError("negative-current corrected-trial report failed its static scope gate")
    operations = report.get("operations", {})
    if (operations.get("integration_count") != 0
            or operations.get("initial_condition_solve_count") != 0
            or operations.get("native_solver_calls") != 0
            or operations.get("rhs_evaluated") is not False
            or operations.get("mass_matrix_evaluated") is not False
            or operations.get("full_dae_F_evaluated") is not False):
        raise ValueError("negative-current corrected-trial report exceeded its static scope")
    jacobian = report.get("negative_current", {}).get("jtot_local_jacobian", {})
    if (jacobian.get("shape") != [5, 180]
            or jacobian.get("finite") is not True
            or jacobian.get("coordinates") != "d(g_jtot)/d(raw_scaled_y_all_states)"):
        raise ValueError("negative-current local Jacobian is not the registered full-state 5x180 block")
    return report


def _run_negative_current_trial_mode(args, root):
    audit = _validate_negative_current_trial_contract(root)
    if audit["method_approved"] is not True:
        raise ValueError("current closure audit method_approved requires independent confirmation")
    if audit["execution_approved"] is not True:
        raise ValueError("current closure audit execution_approved requires a separate static budget")

    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError("current closure audit refuses an existing output directory")
    _require_compute_job()
    if os.environ.get("SLURMD_NODENAME") != "c10":
        raise ValueError("current closure audit requires the registered CPUcompute node c10")
    for root_arg, registered in (
        (args.data_root, PROJECT_ROOT / "data"),
        (args.results_root, PROJECT_ROOT / "results"),
    ):
        if root_arg is not None and root_arg.resolve() != registered.resolve():
            raise ValueError("current closure audit uses only its SHA-bound project data/results roots")
    versions = {name: metadata.version(name) for name in NEGATIVE_CURRENT_TRIAL_VERSIONS}
    if versions != NEGATIVE_CURRENT_TRIAL_VERSIONS:
        raise ValueError(f"current closure audit runtime versions differ: {versions}")
    data = _preflight_negative_current_trial_sources(audit)
    public_solver_package = _public_solver_package_provenance()

    parent_created = not output.parent.exists()
    output.parent.mkdir(parents=True, exist_ok=True)
    if parent_created:
        (output.parent / "README.md").write_text(
            "# Negative-current corrected-trial audits\n\n"
            "Each Slurm job owns one immutable subdirectory; retain compact reports and source hashes.\n",
            encoding="utf-8",
        )
    output.mkdir()
    (output / "README.md").write_text(
        "# Negative-current corrected-trial closure audit\n\n"
        "One rebuilt four-step batch11 model and one same-call corrected-trial row. "
        "No integration, IC solve, native solver, returned-state substitution, RHS, M, or full DAE F. "
        "Retain the manifest and compact report; the result does not authorize a later batch.\n",
        encoding="utf-8",
    )
    _publish_strict(output / "source_manifest.json", {
        "job_id": os.environ["SLURM_JOB_ID"],
        "config_sha256": _sha256(args.config),
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True,
        ).strip(),
        "input_sha256": data["input_sha256"],
        "audit_source_sha256": data["audit_source_sha256"],
        "versions": versions,
        "source_job_id": "39486",
        "accepted_boundary_source_job_id": "39394",
        "accepted_boundary_batch_index": 10,
        "diagnostic_batch_index": 11,
        "selected_step_number": 4,
        "step_start_time_s": data["step_start_time_s"],
        "corrected_trial_time_s": data["trial_time_s"],
        "public_solver_package_provenance": public_solver_package,
        "scope_limits": audit["scope"],
        "actual_budget_counters": {
            "reconstruction_attempts": 0,
            "selected_step_evaluations": 0,
        },
        "execution_status": "initializing",
        "source_matched": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    })
    summary = {
        "status": "initializing",
        "reconstruction_attempts": 0,
        "selected_step_evaluations": 0,
        "saved_rows": 1,
        "state_count": 180,
        "removed_states": 0,
        "ode_integrations": 0,
        "algebraic_solves": 0,
        "ic_solves": 0,
        "native_solver_calls": 0,
        "private_runtime_imports": 0,
        "pickle_reads": 0,
        "integrations": 0,
        "training": 0,
        "rhs_evaluations": 0,
        "mass_matrix_evaluations": 0,
        "full_dae_F_evaluations": 0,
        "state_perturbations": 0,
        "state_projections": 0,
        "state_truncations": 0,
        "state_reorderings": 0,
        "private_runtime_activation": False,
        "source_matched": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    _publish_strict(output / "summary.json", summary)
    try:
        with corrected_spatial_averages():
            summary["reconstruction_attempts"] = 1
            _publish_strict(output / "summary.json", summary)
            model, inputs, provenance = _reconstruct_negative_current_trial(
                data, args.data_root, args.results_root,
            )
            summary["reconstruction"] = provenance
            metadata_gate = _assert_negative_current_trial_model_metadata(
                model, data["failure_context"],
            )
            summary["model_metadata_gate"] = metadata_gate
            summary["selected_step_evaluations"] = 1
            _publish_strict(output / "summary.json", summary)
            report = _validate_negative_current_trial_report(
                _audit_negative_current_trial(
                    model=model, failure_context=data["failure_context"], inputs=inputs,
                ),
                trial_time_s=data["trial_time_s"],
            )
            report.update(
                source_job_id="39486",
                accepted_boundary_source_job_id="39394",
                accepted_boundary_batch_index=10,
                selected_step_number=4,
                step_start_time_s=data["step_start_time_s"],
                failure_context_sha256=data["input_sha256"]["failure_context"],
                corrected_trial_sha256=data["input_sha256"]["corrected_trial"],
                source_matched=False,
            )
        _publish_strict(output / "negative_current_trial_audit.json", report)
        summary["status"] = "audit_completed"
    except Exception as exc:
        summary.update(status="audit_failed", failure_message=f"{type(exc).__name__}: {exc}",
                       failure_traceback=traceback.format_exc())
    _publish_strict(output / "summary.json", summary)
    _sync_negative_current_trial_manifest(output, summary)
    return 0 if summary["status"] == "audit_completed" else 1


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
    parser.add_argument("--negative-current-trial-audit", action="store_true")
    args = parser.parse_args(argv)
    if args.positive_current_audit and args.negative_current_trial_audit:
        parser.error("positive-current and negative-current trial audit modes are mutually exclusive")
    c = json.loads(args.config.read_text())
    if args.negative_current_trial_audit:
        return _run_negative_current_trial_mode(args, c)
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
