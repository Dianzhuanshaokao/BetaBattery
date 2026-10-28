"""Observe one RPT batch from a verified accepted checkpoint, without repairs."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from importlib import metadata
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

from degradation.joule_mj1_checkpoint import load_coupled_checkpoint
from degradation.joule_mj1_ageing_observation import load_cell_1_rpt_reference_voltages
from degradation.joule_mj1_protocol import nominal_rpt_batch_plan
from degradation.joule_mj1_rpt import load_nominal_rpt_method_contract
from degradation.joule_mj1_spatial_average import corrected_spatial_averages
from degradation.joule_mj1_time_diagnostic import capture_solution_time_failure
from degradation.joule_mj1_wetted_domain_forward import JouleMj1WettedDomainForward
from scripts.joule_mj1_7d_pilot import _candidate, _record, _sha256
from scripts.joule_mj1_7d_response import _publish, _save_accepted_response_state
from scripts.joule_mj1_7d_rpt_pilot import _require_compute_job, _write_runtime_manifest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_RUN = "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_pilot"
INPUTS = {
    "base_pilot_config": "configs/joule_mj1_7d_plating_scale_0p00001.json",
    "accessible_domain_contract": "configs/joule_mj1_7d_wetted_domain_pilot.json",
    "method_contract": "configs/joule_mj1_rpt_protocol.json",
    "prior_config": "configs/mj1_li2025_7d_informative_prior.json",
    "source_summary": f"{SOURCE_RUN}/summary.json",
    "source_manifest": f"{SOURCE_RUN}/source_manifest.json",
    "source_state": f"{SOURCE_RUN}/rpt100_batch_0_state.pkl",
}
CONTEXT_PURPOSE = "cell_1_nominal_rpt_batch_failure_context"
CONTEXT_INPUTS = {
    "previous_diagnostic_summary": "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_diagnostic/summary.json",
    "previous_diagnostic_time_failure": "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_diagnostic/time_ordering_failure.json",
}
IDAKLU_PURPOSE = "cell_1_nominal_rpt_batch_idaklu_comparison"
IDAKLU_CONTEXT_PURPOSE = "cell_1_nominal_rpt_batch_idaklu_failure_context"
IDAKLU_DERIVATIVE_CONTEXT_PURPOSE = "cell_1_nominal_rpt_batch_idaklu_derivative_context"
IDAKLU_NATIVE_ERROR_TEST_PURPOSE = "cell_1_nominal_rpt_batch_idaklu_native_error_test"
OCP_PROBE_PURPOSE = "cell_1_nominal_rpt_batch_ocp_probe"
IDAKLU_PURPOSES = (
    IDAKLU_PURPOSE, IDAKLU_CONTEXT_PURPOSE, IDAKLU_DERIVATIVE_CONTEXT_PURPOSE,
    OCP_PROBE_PURPOSE,
)
IDAKLU_INPUTS = {
    "terminal_audit": "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_failure_context/terminal_audit.json",
    "runtime_diagnostic": "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_failure_context/runtime_diagnostic.json",
}
IDAKLU_CONTEXT_INPUTS = {
    "previous_idaklu_terminal_audit": "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_solver_comparison/terminal_audit.json",
    "previous_idaklu_summary": "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_solver_comparison/summary.json",
}
IDAKLU_DERIVATIVE_CONTEXT_INPUTS = {
    "reference_idaklu_terminal_audit": (
        "results/degradation_priors/cell_1_wetted_domain/"
        "nominal_rpt_idaklu_failure_context/terminal_audit.json"
    ),
    "reference_expression_terminal_audit": (
        "results/degradation_priors/cell_1_wetted_domain/"
        "nominal_rpt_nonlinear_probe/dfn_expression_audit/terminal_audit.json"
    ),
}
IDAKLU_DERIVATIVE_CONTEXT_SCOPE = {
    "snapshot": "last_native_returned_y_and_yp_row_at_same_returned_time",
    "maximum_state_count": 512,
    "failed_newton_iterate_observation": False,
    "failure_time_identity_claimed": False,
    "physical_acceptance_claimed": False,
    "full_dae_residual_claimed": False,
    "root_cause_claimed": False,
}
OCP_PROBE_BASE_CONTRACT = "configs/joule_mj1_7d_rpt_derivative_context.json"
OCP_PROBE_INPUTS = {
    "base_derivative_context_contract": OCP_PROBE_BASE_CONTRACT,
    "reference_ocp_static_contract": "configs/joule_mj1_7d_ocp_expression.json",
    "reference_ocp_static_report": (
        "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
        "dfn_expression_audit/ocp_candidate/ocp_expression_candidate_audit.json"
    ),
    "reference_ocp_static_terminal_audit": (
        "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
        "dfn_expression_audit/ocp_candidate/terminal_audit.json"
    ),
}
OCP_PROBE_POLICY = {
    "constant_ocp_evaluation": "original",
    "state_dependent_ocp_evaluation": "stable_equivalent_candidate",
}
POSITIVE_CURRENT_PROBE_PURPOSE = "cell_1_positive_current_candidate_rpt_probe"
POSITIVE_CURRENT_PROBE_BASE_CONTRACT = "configs/joule_mj1_7d_rpt_derivative_context.json"
POSITIVE_CURRENT_PROBE_STATIC_INPUTS = {
    "reference_static_report": (
        "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
        "dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_audit/39391/"
        "positive_current_audit.json"
    ),
    "reference_static_manifest": (
        "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
        "dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_audit/39391/"
        "source_manifest.json"
    ),
    "reference_static_terminal_audit": (
        "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
        "dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_audit/39391/"
        "terminal_audit.json"
    ),
}
POSITIVE_CURRENT_PROBE_SOURCE_FILES = (
    "src/degradation/joule_mj1_positive_current.py",
    "src/degradation/joule_mj1_wetted_domain.py",
    "src/degradation/joule_mj1_wetted_domain_forward.py",
    "scripts/joule_mj1_7d_rpt_diagnostic.py",
    "slurm/joule_mj1_7d_rpt_diagnostic.sbatch",
    "src/degradation/joule_mj1_dryout_bridge.py",
    "src/degradation/joule_mj1_wetted_domain_boundary.py",
)
RPT_TAIL_FAILURE_CONTEXT_PURPOSE = "cell_1_positive_current_candidate_rpt_failure_context"
RPT_TAIL_FAILURE_CONTEXT_BASE_CONTRACT = "configs/joule_mj1_7d_rpt_derivative_context.json"
RPT_TAIL_FAILURE_CONTEXT_SOURCE_RUN = (
    "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
    "dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_tail/39394"
)
RPT_TAIL_FAILURE_CONTEXT_ARTIFACTS = {
    "source_summary": f"{RPT_TAIL_FAILURE_CONTEXT_SOURCE_RUN}/summary.json",
    "source_manifest": f"{RPT_TAIL_FAILURE_CONTEXT_SOURCE_RUN}/source_manifest.json",
    "source_terminal_audit": f"{RPT_TAIL_FAILURE_CONTEXT_SOURCE_RUN}/terminal_audit.json",
    "source_run_audit": f"{RPT_TAIL_FAILURE_CONTEXT_SOURCE_RUN}/run_audit.json",
    "source_checkpoint_read_audit": (
        f"{RPT_TAIL_FAILURE_CONTEXT_SOURCE_RUN}/checkpoint_read_audit.json"
    ),
    "source_state": f"{RPT_TAIL_FAILURE_CONTEXT_SOURCE_RUN}/rpt100_batch_10_state.pkl",
}
RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE = (
    "scripts/joule_mj1_7d_rpt_diagnostic.py",
    "slurm/joule_mj1_7d_rpt_diagnostic.sbatch",
    "src/degradation/joule_mj1_checkpoint.py",
    "src/degradation/joule_mj1_positive_current.py",
    "src/degradation/joule_mj1_wetted_domain.py",
    "src/degradation/joule_mj1_wetted_domain_forward.py",
    "src/degradation/joule_mj1_dryout_bridge.py",
    "src/degradation/joule_mj1_wetted_domain_boundary.py",
)
RPT_TAIL_STABLE_OCP_PROBE_PURPOSE = "cell_1_positive_current_rpt_stable_ocp_probe"
RPT_TAIL_STABLE_OCP_PROBE_SOURCE_CODE = (
    *RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE,
    "src/degradation/joule_mj1_ocp_expression.py",
    "scripts/joule_mj1_7d_failure_equations.py",
    "configs/cell_specs/lg_mj1_spec.py",
)
RPT_TAIL_STABLE_OCP_PROBE_POLICY = {
    "constant_ocp_evaluation": OCP_PROBE_POLICY["constant_ocp_evaluation"],
    "state_dependent_ocp_evaluation": OCP_PROBE_POLICY["state_dependent_ocp_evaluation"],
}
RPT_TAIL_JTOT_ATOL_PROBE_PURPOSE = "cell_1_positive_current_rpt_jtot_atol_probe"
RPT_TAIL_JTOT_ATOL_PROBE_SOURCE_CONTEXT = "positive_current_candidate.rpt_failure_context"
RPT_TAIL_JTOT_ATOL_PROBE_CANDIDATE_KEY = "negative_jtot_atol_a_m2"
RPT_TAIL_JTOT_ATOL_PROBE_BASE_ATOL = 1e-12
RPT_TAIL_NATIVE_ERROR_TEST_PURPOSE = "cell_1_positive_current_rpt_native_error_test"
RPT_TAIL_NATIVE_ERROR_TEST_SOURCE_CONTEXT = "positive_current_candidate.rpt_failure_context"
RPT_TAIL_NATIVE_ERROR_TEST_RUN = (
    "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
    "dfn_expression_audit/ocp_candidate/rpt_probe/native_build/39359"
)
RPT_TAIL_NATIVE_ERROR_TEST_ARTIFACTS = {
    "nls_build_manifest": f"{RPT_TAIL_NATIVE_ERROR_TEST_RUN}/build_manifest.json",
    "nls_import_check": f"{RPT_TAIL_NATIVE_ERROR_TEST_RUN}/logs/import_check.json",
    "nls_terminal_audit": f"{RPT_TAIL_NATIVE_ERROR_TEST_RUN}/terminal_audit.json",
    "public_reference_report": (
        "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
        "dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_tail/"
        "failure_context/39400/terminal_audit.json"
    ),
}
RPT_TAIL_NATIVE_ERROR_TEST_IDAS_LIBRARY = (
    f"{RPT_TAIL_NATIVE_ERROR_TEST_RUN}/prefix/lib/libsundials_idas.so.6.3.0"
)
RPT_TAIL_CORRECTED_TRIAL_PURPOSE = "cell_1_positive_current_rpt_corrected_trial"
RPT_TAIL_CORRECTED_TRIAL_RUN = (
    "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
    "dfn_expression_audit/ocp_candidate/rpt_probe/native_build/39449"
)
RPT_TAIL_CORRECTED_TRIAL_ARTIFACTS = {
    "build_manifest": f"{RPT_TAIL_CORRECTED_TRIAL_RUN}/build_manifest.json",
    "static_public_export_audit": (
        f"{RPT_TAIL_CORRECTED_TRIAL_RUN}/logs/static_public_export_audit.json"
    ),
    "terminal_audit": f"{RPT_TAIL_CORRECTED_TRIAL_RUN}/terminal_audit.json",
    "idas_library": (
        f"{RPT_TAIL_CORRECTED_TRIAL_RUN}/prefix/lib/libsundials_idas.so.6.3.0"
    ),
}
RPT_TAIL_CORRECTED_TRIAL_SOURCE_CODE = (
    *RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE,
    "src/degradation/joule_mj1_idas_error_test.py",
    "src/degradation/joule_mj1_idaklu_diagnostic.py",
)
CORRECTED_TRIAL_PATH_ENV = "BETABATTERY_IDAS_ERROR_TRIAL_PATH"
_RPT_TAIL_NATIVE_ERROR_TEST_OVERLAY_TOKEN = object()
_RPT_TAIL_STABLE_OCP_PROBE_OVERLAY_TOKEN = object()
_RPT_TAIL_JTOT_ATOL_PROBE_OVERLAY_TOKEN = object()
_RPT_TAIL_CORRECTED_TRIAL_OVERLAY_TOKEN = object()
METAL_VOLUME_METHOD = "signed_net_plated_dead_times_model_v_li"
METAL_VOLUME_METHOD_APPROVAL_SOURCE = (
    "Explicit user approval call_25474523d8e14a1da2286c423458a97b"
)
POSITIVE_CURRENT_PROBE_METHOD_APPROVAL = {
    "source": "Explicit user approval call_11f81885d43f436d806f99cc04a51d76",
    "scope": "positive-current candidate batch-probe method and code development only; no numerical execution or training",
}
NONLINEAR_PROBE_PURPOSE = "cell_1_nominal_rpt_batch_nonlinear_probe"
NONLINEAR_PROBE_INPUTS = {
    "reference_idaklu_manifest": "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_idaklu_failure_context/source_manifest.json",
    "reference_terminal_audit": "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_idaklu_failure_context/terminal_audit.json",
    "static_equation_audit": "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_equation_audit/terminal_audit.json",
}
IDAKLU_VERSIONS = {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"}
NATIVE_ERROR_TEST_REEXEC_ENV = "BETABATTERY_NATIVE_ERROR_TEST_REEXEC_SHA256"
NATIVE_ERROR_TEST_BASE_CONFIG = "configs/joule_mj1_7d_rpt_derivative_context.json"
NONLINEAR_PROBE_OVERRIDE = {"nonlinear_convergence_coefficient": 0.9}
NONLINEAR_REFERENCE_COEFFICIENT = 0.33
NONLINEAR_REFERENCE_IC_COEFFICIENT = 0.0033
NONLINEAR_METHOD_APPROVAL = {
    "source": "explicit human approval in the current session",
    "scope": "nonlinear convergence coefficient probe method and code development only; no new numerical execution or training",
}
NONLINEAR_PROBE_METHOD_DIFFERENCES = [
    "The IDAKLU nonlinear_convergence_coefficient changes from the SHA-bound reference value 0.33 to the predeclared probe value 0.9 for every step in the batch, including the first CC.",
    "The initial-condition nonlinear_convergence_coefficient_ic remains 0.0033; the other 35 effective IDAKLU options, tolerances, mesh, initial state, and acceptance gates remain bound to the reference inputs.",
    "The probe changes the nonlinear correction convergence test only; adaptive trajectory and numerical error allocation may change, so accuracy equivalence is not claimed.",
]
IDAKLU_METHOD_DIFFERENCES = [
    "IDA adaptive stepping differs from Casadi safe global-window halving and postprocessed event localization.",
    "calc_ic=true computes consistent initial state/derivative; the physical state mapping is retained but numerical initialization differs.",
    "Native IDA event root return differs from Casadi event localization.",
    "With period=None, adaptive output sampling follows different t_eval/t_interp branches and returned samples may differ.",
    "The Casadi max_step_decrease_count=5 is a reference-only setting with no IDAKLU equivalent.",
]


def _validate_contract(config):
    purpose = config.get("purpose")
    if purpose == OCP_PROBE_PURPOSE:
        _validate_ocp_probe_contract(config)
        return
    if purpose == NONLINEAR_PROBE_PURPOSE:
        _validate_nonlinear_probe_contract(config)
        return
    if purpose in IDAKLU_PURPOSES:
        _validate_idaklu_contract(config)
        return
    if config.get("execution_approved") is not True:
        raise ValueError("RPT diagnostic execution_approved must be true")
    if config.get("budget_consumed") is not False:
        raise ValueError("RPT diagnostic budget is consumed")
    if purpose not in ("cell_1_nominal_rpt_batch_time_diagnostic", CONTEXT_PURPOSE):
        raise ValueError("RPT diagnostic purpose is not registered")
    expected = {**INPUTS, "purpose": purpose,
        "source_run": SOURCE_RUN, "source_case_name": "base", "source_completed_cycle": 100,
        "source_batch_index": 0, "rpt_cycle": 100, "diagnostic_batch_index": 1,
        "maximum_rpt_protocol_attempts": 0, "maximum_rpt_batch_attempts": 1,
        "maximum_rpt_step_attempts": 4, "maximum_m_cycle_attempts": 0,
        "solver_max_step_decrease_count": 5, "retry_failed_batches": False,
        "stop_on_first_failure": True, "posterior_training_authorized": False,
        "source_matched": False, "time_vector_repair_authorized": False,
        "spatial_average_backend": "upstream_5813_backport_for_26.4.3",
        "diagnostic_instrumentation": "observe_step_callbacks_and_original_solution_time_validation_only",
        "numpy_rng_policy": "record_global_state_without_resetting",
        "resource_scope": {"partition": "CPUcompute", "cpus_per_task": 4, "job_time_limit": "24:00:00"}}
    if purpose == CONTEXT_PURPOSE:
        expected.update(CONTEXT_INPUTS, capture_failure_call_context=True,
            diagnostic_instrumentation="observe_original_time_error_and_registered_call_context_only")
    _validate_fixed_fields(config, expected, "RPT diagnostic")


def _validate_ocp_probe_contract(config):
    approved = config.get("execution_approved")
    if type(approved) is not bool:
        raise ValueError("OCP probe execution_approved must be boolean")
    if config.get("budget_consumed") is not False:
        raise ValueError("OCP probe budget is consumed")
    authorization = config.get("execution_authorization")
    if approved:
        if (not isinstance(authorization, dict)
                or any(type(authorization.get(key)) is not str or not authorization[key].strip()
                       for key in ("source", "scope"))):
            raise ValueError("OCP probe requires a separate human execution_authorization")
    elif authorization is not None:
        raise ValueError("unapproved OCP probe cannot carry execution_authorization")
    expected = {
        **OCP_PROBE_INPUTS, "purpose": OCP_PROBE_PURPOSE,
        "baseline_rpt_batch_attempts": 0, "candidate_rpt_batch_attempts": 1,
        "constant_ocp_evaluation": OCP_PROBE_POLICY["constant_ocp_evaluation"],
        "state_dependent_ocp_evaluation": OCP_PROBE_POLICY["state_dependent_ocp_evaluation"],
        "source_matched": False,
        "resource_scope": {
            "partition": "CPUcompute", "cpus_per_task": 4,
            "job_time_limit": "24:00:00", "requeue": False,
        },
    }
    if any(not _strict_json_equal(config.get(key), value) for key, value in expected.items()):
        raise ValueError("OCP probe scope differs from the fixed one-batch candidate contract")
    names = tuple(OCP_PROBE_INPUTS)
    allowed = set(expected) | {f"{key}_sha256" for key in names} | {
        "current_probe_source_sha256", "execution_approved", "execution_authorization",
        "budget_consumed",
    }
    if (set(config) != allowed
            or any(type(config.get(f"{key}_sha256")) is not str
                   or len(config[f"{key}_sha256"]) != 64
                   or any(ch not in "0123456789abcdef" for ch in config[f"{key}_sha256"])
                   for key in names)
            or type(config.get("current_probe_source_sha256")) is not str
            or len(config["current_probe_source_sha256"]) != 64
            or any(ch not in "0123456789abcdef" for ch in config["current_probe_source_sha256"])):
        raise ValueError("OCP probe contract bindings differ")


def _resolve_ocp_probe_config(config):
    base_path = PROJECT_ROOT / OCP_PROBE_BASE_CONTRACT
    if _sha256(base_path) != config["base_derivative_context_contract_sha256"]:
        raise ValueError("OCP probe base derivative-context contract SHA differs")
    if _sha256(Path(__file__).resolve()) != config["current_probe_source_sha256"]:
        raise ValueError("OCP probe current diagnostic source SHA differs")
    base = json.loads(base_path.read_text(encoding="utf-8"))
    budget = base.get("budget_consumed")
    if (base.get("purpose") != IDAKLU_DERIVATIVE_CONTEXT_PURPOSE
            or base.get("execution_approved") is not False
            or not isinstance(budget, dict) or budget.get("slurm_job_id") != "39262"
            or budget.get("unused_steps_reusable") is not False):
        raise ValueError("OCP probe must inherit the closed 39262 derivative-context inputs")
    effective = {**base, **config}
    effective["purpose"] = OCP_PROBE_PURPOSE
    return effective


def _validate_metal_volume_method(probe):
    authorization = probe.get("metal_volume_method_authorization")
    if (probe.get("metal_volume_method") != METAL_VOLUME_METHOD
            or not isinstance(authorization, dict)
            or not str(authorization.get("source", "")).startswith(METAL_VOLUME_METHOD_APPROVAL_SOURCE)
            or not isinstance(authorization.get("scope"), str) or not authorization["scope"].strip()):
        raise ValueError("positive-current metal-volume method approval differs")


def _positive_current_probe_config(path):
    """Preflight the independently gated positive-current batch probe."""
    contract = json.loads(Path(path).read_text(encoding="utf-8"))
    candidate = contract.get("positive_current_candidate")
    probe = candidate.get("rpt_probe") if isinstance(candidate, dict) else None
    if not isinstance(probe, dict):
        raise ValueError("positive-current RPT probe contract is missing")
    approved = probe.get("execution_approved")
    if type(approved) is not bool:
        raise ValueError("positive-current RPT probe execution_approved must be boolean")
    if approved is not True:
        raise ValueError("positive-current RPT probe execution_approved requires separate authorization")
    if contract.get("purpose") != "cell_1_native_error_test_observer_build":
        raise ValueError("positive-current RPT probe requires the registered native-error-test config")
    if probe.get("budget_consumed") is not False:
        raise ValueError("positive-current RPT probe budget is consumed")
    authorization = probe.get("authorization")
    if (not isinstance(authorization, dict)
            or type(authorization.get("source")) is not str
            or not authorization["source"].strip()
            or type(authorization.get("scope")) is not str
            or not authorization["scope"].strip()):
        raise ValueError("positive-current RPT probe requires a separate human authorization")
    if (candidate.get("method_approved") is not True
            or candidate.get("default_enabled") is not False
            or not isinstance(candidate.get("rpt_probe"), dict)):
        raise ValueError("positive-current candidate method or default gate differs")
    method_authorization = probe.get("method_authorization")
    if (probe.get("method_approved") is not True
            or not isinstance(method_authorization, dict)
            or not str(method_authorization.get("source", "")).startswith(
                POSITIVE_CURRENT_PROBE_METHOD_APPROVAL["source"])
            or type(method_authorization.get("scope")) is not str
            or not method_authorization["scope"].strip()):
        raise ValueError("positive-current RPT probe method approval differs")
    _validate_metal_volume_method(probe)

    expected_fields = {
        "purpose", "method_approved", "method_authorization", "execution_approved",
        "authorization", "budget_consumed", "base_derivative_context_contract",
        "base_derivative_context_contract_sha256",
        *POSITIVE_CURRENT_PROBE_STATIC_INPUTS,
        *(f"{key}_sha256" for key in POSITIVE_CURRENT_PROBE_STATIC_INPUTS),
        "source_sha256", "metal_volume_method", "metal_volume_method_authorization",
    }
    if set(probe) != expected_fields:
        raise ValueError("positive-current RPT probe contract contains unregistered fields")
    if probe.get("purpose") != POSITIVE_CURRENT_PROBE_PURPOSE:
        raise ValueError("positive-current RPT probe purpose differs")
    if probe.get("base_derivative_context_contract") != POSITIVE_CURRENT_PROBE_BASE_CONTRACT:
        raise ValueError("positive-current RPT probe base contract differs")

    digest_fields = {
        "base_derivative_context_contract_sha256":
            PROJECT_ROOT / POSITIVE_CURRENT_PROBE_BASE_CONTRACT,
        **{f"{key}_sha256": PROJECT_ROOT / value
           for key, value in POSITIVE_CURRENT_PROBE_STATIC_INPUTS.items()},
    }
    for key, relative in POSITIVE_CURRENT_PROBE_STATIC_INPUTS.items():
        if probe.get(key) != relative:
            raise ValueError(f"positive-current RPT probe static input path differs: {key}")
    for key, target in digest_fields.items():
        digest = probe.get(key)
        if (type(digest) is not str or len(digest) != 64
                or any(ch not in "0123456789abcdef" for ch in digest)
                or _sha256(target) != digest):
            raise ValueError(f"positive-current RPT probe input SHA differs: {key}")

    source_sha = probe.get("source_sha256")
    if not isinstance(source_sha, dict) or set(source_sha) != set(POSITIVE_CURRENT_PROBE_SOURCE_FILES):
        raise ValueError("positive-current RPT probe source SHA bindings differ")
    for relative in POSITIVE_CURRENT_PROBE_SOURCE_FILES:
        digest = source_sha.get(relative)
        target = PROJECT_ROOT / relative
        if (type(digest) is not str or len(digest) != 64
                or any(ch not in "0123456789abcdef" for ch in digest)
                or _sha256(target) != digest):
            raise ValueError(f"positive-current RPT probe source SHA differs: {relative}")

    base_path = PROJECT_ROOT / probe["base_derivative_context_contract"]
    base = json.loads(base_path.read_text(encoding="utf-8"))
    budget = base.get("budget_consumed")
    if (base.get("purpose") != IDAKLU_DERIVATIVE_CONTEXT_PURPOSE
            or base.get("execution_approved") is not False
            or not isinstance(budget, dict) or budget.get("slurm_job_id") != "39262"
            or budget.get("unused_steps_reusable") is not False):
        raise ValueError("positive-current RPT probe must inherit the closed 39262 inputs")
    effective = dict(base)
    effective.update(execution_approved=True, execution_authorization=authorization,
        budget_consumed=False)
    _validate_contract(effective)

    evidence = {key: json.loads((PROJECT_ROOT / probe[key]).read_text(encoding="utf-8"))
        for key in POSITIVE_CURRENT_PROBE_STATIC_INPUTS}
    _validate_positive_current_probe_evidence(probe, evidence)
    evidence["probe_contract"] = probe
    return effective, evidence


def _validate_positive_current_probe_evidence(probe, evidence):
    _validate_metal_volume_method(probe)
    report = evidence["reference_static_report"]
    manifest = evidence["reference_static_manifest"]
    terminal = evidence["reference_static_terminal_audit"]
    if (report.get("schema") != "joule_mj1_positive_current_candidate_audit.v1"
            or report.get("status") != "positive_current_candidate_static_comparison"
            or report.get("pybamm_version") != "26.4.3"
            or report.get("state_count") != {"baseline": 185, "candidate": 180}
            or report.get("differential_state_count") != {"baseline": 152, "candidate": 152}
            or report.get("model_metadata_gate", {}).get("passed") is not True
            or report.get("model_metadata_gate", {}).get("candidate_matches_positive_jtot_projection") is not True
            or report.get("projection", {}).get("dropped_source_indices") != [157, 158, 159, 160, 161]
            or report.get("projection", {}).get("state_provenance_verified") is not False
            or report.get("candidate_equivalence_established") is not False
            or report.get("full_domain_equivalence_claimed") is not False
            or report.get("complete_rpt_claimed") is not False
            or report.get("state_modified") is not False):
        raise ValueError("positive-current 39391 static report identity or result differs")
    if (manifest.get("job_id") != "39391"
            or manifest.get("source_job_id") != "39359"
            or manifest.get("state_scope") != "one_returned_row_static_only_not_resumable"):
        raise ValueError("positive-current 39391 static manifest identity differs")
    static_sources = manifest.get("audit_source_sha256", {})
    # The approved ledger change alters the forward wrapper, not these two
    # model factories. Preserve the static graph's source identities.
    for relative in POSITIVE_CURRENT_PROBE_SOURCE_FILES[:2]:
        if static_sources.get(relative) != probe["source_sha256"].get(relative):
            raise ValueError(f"positive-current static audit source identity differs: {relative}")
    if (terminal.get("kind") != "cell_1_positive_current_static_audit_terminal_audit"
            or terminal.get("slurm_job_id") != "39391"
            or terminal.get("slurm", {}).get("state") != "COMPLETED"
            or terminal.get("slurm", {}).get("exit_code") != "0:0"
            or terminal.get("budget_closed") is not True
            or terminal.get("unused_budget_reusable") is not False):
        raise ValueError("positive-current 39391 static terminal audit identity differs")
    scope = terminal.get("scope", {})
    if (scope.get("ode_solves") != 0 or scope.get("algebraic_solves") != 0
            or scope.get("consistent_initialisation_solves") != 0
            or scope.get("rpt_batch_attempts") != 0 or scope.get("m_cycle_attempts") != 0
            or scope.get("state_resumed") is not False):
        raise ValueError("positive-current 39391 static audit scope differs")
    result = terminal.get("verified_pointwise_result", {})
    if (result.get("source_job_id") != "39359"
            or result.get("state_count") != {"baseline": 185, "candidate": 180}
            or result.get("differential_state_count") != {"baseline": 152, "candidate": 152}
            or result.get("removed_source_indices") != [157, 158, 159, 160, 161]
            or result.get("rhs_exact") is not True
            or result.get("retained_g_exact") is not True
            or result.get("positive_jtot_vs_original_main_exact") is not True
            or result.get("positive_total_average_exact") is not True):
        raise ValueError("positive-current 39391 pointwise result identity differs")
    qualifications = terminal.get("qualifications", {})
    if (qualifications.get("candidate_equivalence_established") is not False
            or qualifications.get("full_domain_equivalence_claimed") is not False
            or qualifications.get("complete_rpt_claimed") is not False
            or qualifications.get("state_modified") is not False):
        raise ValueError("positive-current 39391 qualifications differ")
    artifact_sha = terminal.get("artifacts_sha256", {})
    for key, filename in (("reference_static_report", "positive_current_audit.json"),
                          ("reference_static_manifest", "source_manifest.json")):
        if artifact_sha.get(filename) != probe[f"{key}_sha256"]:
            raise ValueError(f"positive-current terminal artifact binding differs: {filename}")


def _rpt_tail_failure_context_config(path, block_override=None, *, _native_gate_token=None,
                                    _stable_ocp_gate_token=None,
                                    _jtot_atol_gate_token=None,
                                    _corrected_trial_gate_token=None):
    """Preflight the single source-bound observer mode for accepted batch 10."""
    if (block_override is not None
            and _native_gate_token is not _RPT_TAIL_NATIVE_ERROR_TEST_OVERLAY_TOKEN
            and _stable_ocp_gate_token is not _RPT_TAIL_STABLE_OCP_PROBE_OVERLAY_TOKEN
            and _jtot_atol_gate_token is not _RPT_TAIL_JTOT_ATOL_PROBE_OVERLAY_TOKEN
            and _corrected_trial_gate_token is not _RPT_TAIL_CORRECTED_TRIAL_OVERLAY_TOKEN):
        raise ValueError(
            "RPT tail source overlay requires the verified native error-test gate, "
            "stable-OCP probe gate, jtot-atol probe gate, or corrected-trial observer gate"
        )
    contract = json.loads(Path(path).read_text(encoding="utf-8"))
    candidate = contract.get("positive_current_candidate")
    block = block_override
    if block is None:
        block = candidate.get("rpt_failure_context") if isinstance(candidate, dict) else None
    if not isinstance(block, dict):
        raise ValueError("positive-current RPT failure-context block is missing")
    if type(block.get("execution_approved")) is not bool:
        raise ValueError("RPT tail failure-context execution_approved must be boolean")
    if block["execution_approved"] is not True:
        raise ValueError("RPT tail failure-context execution_approved requires separate authorization")
    authorization = block.get("authorization")
    if (not isinstance(authorization, dict)
            or type(authorization.get("source")) is not str
            or not authorization["source"].strip()
            or type(authorization.get("scope")) is not str
            or not authorization["scope"].strip()):
        raise ValueError("RPT tail failure-context requires separate authorization")
    if block.get("budget_consumed") is not False:
        raise ValueError("RPT tail failure-context budget is consumed")

    expected = {
        "purpose": RPT_TAIL_FAILURE_CONTEXT_PURPOSE,
        "base_derivative_context_contract": RPT_TAIL_FAILURE_CONTEXT_BASE_CONTRACT,
        "source_run": RPT_TAIL_FAILURE_CONTEXT_SOURCE_RUN,
        **RPT_TAIL_FAILURE_CONTEXT_ARTIFACTS,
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
            "observe_original_idaklu_solver_error_same_native_return_y_and_yp_only"
        ),
        "derivative_context_scope": IDAKLU_DERIVATIVE_CONTEXT_SCOPE,
        "resource_scope": {
            "partition": "CPUcompute", "cpus_per_task": 4,
            "job_time_limit": "24:00:00", "requeue": False,
        },
    }
    _validate_fixed_fields(block, expected, "RPT tail failure-context")
    expected_fields = set(expected) | {
        "execution_approved", "authorization", "budget_consumed",
        "base_derivative_context_contract_sha256", "source_artifact_sha256",
        "source_code_sha256",
    }
    if set(block) != expected_fields:
        raise ValueError("RPT tail failure-context contract contains missing or unregistered fields")

    base_path = PROJECT_ROOT / RPT_TAIL_FAILURE_CONTEXT_BASE_CONTRACT
    if _sha256(base_path) != block["base_derivative_context_contract_sha256"]:
        raise ValueError("RPT tail failure-context derivative-context contract SHA differs")
    base_derivative = json.loads(base_path.read_text(encoding="utf-8"))
    consumed = base_derivative.get("budget_consumed")
    if (base_derivative.get("purpose") != IDAKLU_DERIVATIVE_CONTEXT_PURPOSE
            or base_derivative.get("execution_approved") is not False
            or not isinstance(consumed, dict)
            or consumed.get("slurm_job_id") != "39262"
            or consumed.get("unused_steps_reusable") is not False
            or base_derivative.get("capture_idaklu_failure_context") is not True
            or base_derivative.get("derivative_context_scope") != IDAKLU_DERIVATIVE_CONTEXT_SCOPE):
        raise ValueError("RPT tail failure-context must inherit the closed 39262 observer recipe")

    artifact_sha = block.get("source_artifact_sha256")
    expected_artifacts = set(RPT_TAIL_FAILURE_CONTEXT_ARTIFACTS.values())
    if not isinstance(artifact_sha, dict) or set(artifact_sha) != expected_artifacts:
        raise ValueError("RPT tail failure-context artifact SHA bindings differ")
    evidence = {}
    for key, relative in RPT_TAIL_FAILURE_CONTEXT_ARTIFACTS.items():
        digest = artifact_sha.get(relative)
        target = PROJECT_ROOT / relative
        if (not _is_sha256(digest) or _sha256(target) != digest):
            raise ValueError(f"RPT tail failure-context source artifact SHA differs: {relative}")
        # The checkpoint is only hashed here. Deserialization happens after this
        # complete JSON and provenance preflight, through the named loader call.
        if key != "source_state":
            evidence[key] = json.loads(target.read_text(encoding="utf-8"))

    code_sha = block.get("source_code_sha256")
    if not isinstance(code_sha, dict) or set(code_sha) != set(RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE):
        raise ValueError("RPT tail failure-context source-code SHA bindings differ")
    for relative in RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE:
        digest = code_sha.get(relative)
        target = PROJECT_ROOT / relative
        if not _is_sha256(digest) or _sha256(target) != digest:
            raise ValueError(f"RPT tail failure-context source-code SHA differs: {relative}")

    _validate_rpt_tail_failure_context_evidence(block, evidence)
    effective = dict(base_derivative)
    effective.update(execution_approved=True, execution_authorization=authorization,
        budget_consumed=False)
    _validate_idaklu_contract(effective)
    evidence["source_artifact_sha256"] = artifact_sha
    evidence["source_code_sha256"] = code_sha
    return effective, block, evidence


def _canonical_json_sha256(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")
    import hashlib

    return hashlib.sha256(payload).hexdigest()


def _rpt_tail_stable_ocp_probe_config(path):
    """Verify the separate stable-OCP gate, then adapt its closed source recipe."""
    contract = json.loads(Path(path).read_text(encoding="utf-8"))
    candidate = contract.get("positive_current_candidate")
    block = candidate.get("rpt_stable_ocp_probe") if isinstance(candidate, dict) else None
    if not isinstance(block, dict):
        raise ValueError("RPT tail stable-OCP probe block is missing")
    if type(block.get("execution_approved")) is not bool:
        raise ValueError("RPT tail stable-OCP probe execution_approved must be boolean")
    if block["execution_approved"] is not True:
        raise ValueError("RPT tail stable-OCP probe execution_approved requires separate authorization")
    authorization = block.get("authorization")
    if (not isinstance(authorization, dict)
            or type(authorization.get("source")) is not str
            or not authorization["source"].strip()
            or type(authorization.get("scope")) is not str
            or not authorization["scope"].strip()):
        raise ValueError("RPT tail stable-OCP probe requires separate authorization")
    if block.get("budget_consumed") is not False:
        raise ValueError("RPT tail stable-OCP probe budget is consumed")
    if contract.get("purpose") != "cell_1_native_error_test_observer_build":
        raise ValueError("RPT tail stable-OCP probe requires the registered observer contract")

    source_context = candidate.get("rpt_failure_context")
    if not isinstance(source_context, dict):
        raise ValueError("RPT tail stable-OCP probe source failure-context is missing")
    private_context = candidate.get("rpt_native_error_test")
    private_budget = private_context.get("budget_consumed", {}) if isinstance(
        private_context, dict) else {}
    if (not isinstance(private_context, dict)
            or private_context.get("execution_approved") is not False
            or private_budget.get("slurm_job_id") != "39408"
            or private_budget.get("state") != "FAILED"
            or private_budget.get("unused_budget_reusable") is not False):
        raise ValueError("private 39408 source budget must remain closed")
    expected = {
        "purpose": RPT_TAIL_STABLE_OCP_PROBE_PURPOSE,
        "source_failure_context": RPT_TAIL_NATIVE_ERROR_TEST_SOURCE_CONTEXT,
        "constant_ocp_evaluation": RPT_TAIL_STABLE_OCP_PROBE_POLICY[
            "constant_ocp_evaluation"],
        "state_dependent_ocp_evaluation": RPT_TAIL_STABLE_OCP_PROBE_POLICY[
            "state_dependent_ocp_evaluation"],
    }
    _validate_fixed_fields(block, expected, "RPT tail stable-OCP probe")
    expected_fields = {
        "purpose", "execution_approved", "authorization", "budget_consumed",
        "source_failure_context", "source_failure_context_sha256", "source_code_sha256",
        "public_39400_execution_source_sha256", "constant_ocp_evaluation",
        "state_dependent_ocp_evaluation",
    }
    if set(block) != expected_fields:
        raise ValueError("RPT tail stable-OCP probe contract contains missing or unregistered fields")
    if block.get("source_failure_context_sha256") != _canonical_json_sha256(source_context):
        raise ValueError("RPT tail stable-OCP probe source failure-context SHA differs")

    # This mode is layered on the original public context only. Preserve its
    # closed 39400 identity and the closed 39262 source recipe; the private
    # native error-test overlay and its execution token are not reused here.
    source_budget = source_context.get("budget_consumed", {})
    if (source_context.get("execution_approved") is not False
            or source_budget.get("slurm_job_id") != "39400"
            or source_budget.get("state") != "FAILED"
            or source_budget.get("unused_budget_reusable") is not False):
        raise ValueError("public 39400 source budget must remain closed")
    old_source_sha = source_context.get("source_code_sha256")
    if (not isinstance(old_source_sha, dict)
            or set(old_source_sha) != set(RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE)
            or block.get("public_39400_execution_source_sha256") != old_source_sha):
        raise ValueError("RPT tail stable-OCP probe 39400 source SHA record differs")

    source_code_sha = block.get("source_code_sha256")
    if (not isinstance(source_code_sha, dict)
            or set(source_code_sha) != set(RPT_TAIL_STABLE_OCP_PROBE_SOURCE_CODE)):
        raise ValueError("RPT tail stable-OCP probe source-code SHA bindings differ")
    for relative in RPT_TAIL_STABLE_OCP_PROBE_SOURCE_CODE:
        digest = source_code_sha.get(relative)
        target = PROJECT_ROOT / relative
        if not _is_sha256(digest) or _sha256(target) != digest:
            raise ValueError(f"RPT tail stable-OCP probe source-code SHA differs: {relative}")

    source_overlay = dict(source_context)
    source_overlay.update(
        execution_approved=True,
        authorization=authorization,
        budget_consumed=False,
        source_code_sha256={
            relative: source_code_sha[relative]
            for relative in RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE
        },
    )
    effective, source_overlay, source_evidence = _rpt_tail_failure_context_config(
        path, block_override=source_overlay,
        _stable_ocp_gate_token=_RPT_TAIL_STABLE_OCP_PROBE_OVERLAY_TOKEN)
    source_evidence["stable_ocp_source_code_sha256"] = source_code_sha
    source_evidence["public_39400_execution_source_sha256"] = old_source_sha
    return {
        "block": block,
        "config": effective,
        "source_context": source_overlay,
        "source_evidence": source_evidence,
    }


def _rpt_tail_jtot_atol_probe_config(path):
    """Verify the new jtot-atol gate, then adapt only the closed public source."""
    contract = json.loads(Path(path).read_text(encoding="utf-8"))
    if contract.get("purpose") != "cell_1_native_error_test_observer_build":
        raise ValueError("RPT tail jtot-atol probe requires the registered observer contract")
    candidate = contract.get("positive_current_candidate")
    block = candidate.get("rpt_jtot_atol_probe") if isinstance(candidate, dict) else None
    if not isinstance(block, dict):
        raise ValueError("RPT tail jtot-atol probe block is missing")
    if block.get("purpose") != RPT_TAIL_JTOT_ATOL_PROBE_PURPOSE:
        raise ValueError("RPT tail jtot-atol probe purpose differs")
    if block.get("method_approved") is not True:
        raise ValueError("RPT tail jtot-atol probe method is not approved")
    method_authorization = block.get("method_authorization")
    if (not isinstance(method_authorization, dict)
            or type(method_authorization.get("source")) is not str
            or not method_authorization["source"].strip()
            or type(method_authorization.get("scope")) is not str
            or not method_authorization["scope"].strip()):
        raise ValueError("RPT tail jtot-atol probe method authorization is missing")
    if type(block.get("execution_approved")) is not bool:
        raise ValueError("RPT tail jtot-atol probe execution_approved must be boolean")
    if block["execution_approved"] is not True:
        raise ValueError("RPT tail jtot-atol probe execution_approved requires separate authorization")
    authorization = block.get("authorization")
    if (not isinstance(authorization, dict)
            or type(authorization.get("source")) is not str
            or not authorization["source"].strip()
            or type(authorization.get("scope")) is not str
            or not authorization["scope"].strip()):
        raise ValueError("RPT tail jtot-atol probe requires separate execution authorization")
    if block.get("budget_consumed") is not False:
        raise ValueError("RPT tail jtot-atol probe budget is consumed")

    expected = {
        "source_failure_context": RPT_TAIL_JTOT_ATOL_PROBE_SOURCE_CONTEXT,
        "candidate_parameter_key": RPT_TAIL_JTOT_ATOL_PROBE_CANDIDATE_KEY,
        "negative_jtot_atol_a_m2": 1e-10,
        "base_atol": RPT_TAIL_JTOT_ATOL_PROBE_BASE_ATOL,
    }
    _validate_fixed_fields(block, expected, "RPT tail jtot-atol probe")
    source_context = candidate.get("rpt_failure_context")
    if not isinstance(source_context, dict):
        raise ValueError("RPT tail jtot-atol probe source failure-context is missing")
    if block.get("source_failure_context_sha256") != _canonical_json_sha256(source_context):
        raise ValueError("RPT tail jtot-atol probe source failure-context SHA differs")
    source_budget = source_context.get("budget_consumed", {})
    if (source_context.get("execution_approved") is not False
            or source_budget.get("slurm_job_id") != "39400"
            or source_budget.get("state") != "FAILED"
            or source_budget.get("unused_budget_reusable") is not False):
        raise ValueError("public 39400 source budget must remain closed")
    old_source_sha = source_context.get("source_code_sha256")
    if (not isinstance(old_source_sha, dict)
            or set(old_source_sha) != set(RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE)
            or block.get("public_39400_execution_source_sha256") != old_source_sha):
        raise ValueError("RPT tail jtot-atol probe 39400 source SHA record differs")

    source_code_sha = block.get("source_code_sha256")
    if (not isinstance(source_code_sha, dict)
            or set(source_code_sha) != set(RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE)):
        raise ValueError("RPT tail jtot-atol probe source-code SHA bindings differ")
    for relative in RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE:
        digest = source_code_sha.get(relative)
        target = PROJECT_ROOT / relative
        if not _is_sha256(digest) or _sha256(target) != digest:
            raise ValueError(f"RPT tail jtot-atol probe source-code SHA differs: {relative}")

    # The new block owns this execution gate. The public 39400 source remains
    # closed in the contract and is only overlaid in memory for its existing
    # batch-10 source validation and checkpoint loader.
    source_overlay = dict(source_context)
    source_overlay.update(
        execution_approved=True,
        authorization=authorization,
        budget_consumed=False,
        source_code_sha256={
            relative: source_code_sha[relative]
            for relative in RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE
        },
    )
    effective, source_overlay, source_evidence = _rpt_tail_failure_context_config(
        path, block_override=source_overlay,
        _jtot_atol_gate_token=_RPT_TAIL_JTOT_ATOL_PROBE_OVERLAY_TOKEN)
    source_evidence["jtot_atol_source_code_sha256"] = source_code_sha
    source_evidence["public_39400_execution_source_sha256"] = old_source_sha
    return {
        "block": block,
        "config": effective,
        "source_context": source_overlay,
        "source_evidence": source_evidence,
    }


def _rpt_tail_native_error_test_config(path):
    """Prepare a private observer overlay without reopening historical budgets."""
    contract = json.loads(Path(path).read_text(encoding="utf-8"))
    candidate = contract.get("positive_current_candidate")
    block = candidate.get("rpt_native_error_test") if isinstance(candidate, dict) else None
    if not isinstance(block, dict):
        raise ValueError("RPT tail native error-test block is missing")
    if type(block.get("execution_approved")) is not bool:
        raise ValueError("RPT tail native error-test execution_approved must be boolean")
    if block["execution_approved"] is not True:
        raise ValueError("RPT tail native error-test execution_approved requires separate authorization")
    authorization = block.get("authorization")
    if (not isinstance(authorization, dict)
            or type(authorization.get("source")) is not str
            or not authorization["source"].strip()
            or type(authorization.get("scope")) is not str
            or not authorization["scope"].strip()):
        raise ValueError("RPT tail native error-test requires separate authorization")
    if block.get("budget_consumed") is not False:
        raise ValueError("RPT tail native error-test budget is consumed")

    if contract.get("purpose") != "cell_1_native_error_test_observer_build":
        raise ValueError("RPT tail native error-test requires the registered observer contract")
    source_context = candidate.get("rpt_failure_context")
    if not isinstance(source_context, dict):
        raise ValueError("RPT tail native error-test source failure-context is missing")
    expected = {
        "purpose": RPT_TAIL_NATIVE_ERROR_TEST_PURPOSE,
        "source_failure_context": RPT_TAIL_NATIVE_ERROR_TEST_SOURCE_CONTEXT,
        **RPT_TAIL_NATIVE_ERROR_TEST_ARTIFACTS,
        "idas_library": RPT_TAIL_NATIVE_ERROR_TEST_IDAS_LIBRARY,
    }
    _validate_fixed_fields(block, expected, "RPT tail native error-test")
    expected_fields = {
        "purpose", "execution_approved", "authorization", "budget_consumed",
        "source_failure_context", "source_failure_context_sha256", "source_code_sha256",
        "public_39400_execution_source_sha256", "idas_library", "idas_library_sha256",
        *(key for key in RPT_TAIL_NATIVE_ERROR_TEST_ARTIFACTS),
        *(f"{key}_sha256" for key in RPT_TAIL_NATIVE_ERROR_TEST_ARTIFACTS),
    }
    if set(block) != expected_fields:
        raise ValueError("RPT tail native error-test contract contains missing or unregistered fields")
    if block.get("source_failure_context_sha256") != _canonical_json_sha256(source_context):
        raise ValueError("RPT tail native error-test source failure-context SHA differs")

    # Historical public and native runs remain closed. Only this new block can
    # authorize a future run; these values are never written back to the JSON.
    capture_contract = contract.get("rpt_capture", {})
    capture_budget = capture_contract.get("budget_consumed", {})
    if (capture_contract.get("execution_approved") is not False
            or capture_budget.get("slurm_job_id") != "39303"
            or capture_budget.get("state") != "FAILED"
            or capture_budget.get("unused_steps_reusable") is not False):
        raise ValueError("historical 39303 native capture budget must remain closed")
    nls_contract = contract.get("nonlinear_diagnostic", {})
    nls_budget = nls_contract.get("budget_consumed", {})
    if (nls_contract.get("execution_approved") is not False
            or nls_budget.get("slurm_job_id") != "39359"
            or nls_budget.get("state") != "FAILED"
            or nls_budget.get("unused_budget_reusable") is not False):
        raise ValueError("historical 39359 NLS budget must remain closed")
    build_budget = contract.get("budget_consumed", {})
    if (contract.get("build_approved") is not False
            or build_budget.get("slurm_job_id") != "39302"
            or build_budget.get("state") != "COMPLETED"
            or build_budget.get("unused_budget_reusable") is not False):
        raise ValueError("historical 39302 native build budget must remain closed")
    source_budget = source_context.get("budget_consumed", {})
    if (source_context.get("execution_approved") is not False
            or source_budget.get("slurm_job_id") != "39400"
            or source_budget.get("state") != "FAILED"
            or source_budget.get("unused_budget_reusable") is not False):
        raise ValueError("public 39400 source budget must remain closed")
    old_source_sha = source_context.get("source_code_sha256")
    if (not isinstance(old_source_sha, dict)
            or set(old_source_sha) != set(RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE)
            or block.get("public_39400_execution_source_sha256") != old_source_sha):
        raise ValueError("RPT tail native error-test 39400 source SHA record differs")

    source_code_sha = block.get("source_code_sha256")
    if (not isinstance(source_code_sha, dict)
            or set(source_code_sha) != set(RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE)):
        raise ValueError("RPT tail native error-test source-code SHA bindings differ")
    for relative in RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE:
        digest = source_code_sha.get(relative)
        target = PROJECT_ROOT / relative
        if not _is_sha256(digest) or _sha256(target) != digest:
            raise ValueError(f"RPT tail native error-test source-code SHA differs: {relative}")

    artifact_paths = {
        **RPT_TAIL_NATIVE_ERROR_TEST_ARTIFACTS,
        "idas_library": RPT_TAIL_NATIVE_ERROR_TEST_IDAS_LIBRARY,
    }
    loaded = {}
    for key, relative in artifact_paths.items():
        digest = block.get(f"{key}_sha256")
        target = PROJECT_ROOT / relative
        if not _is_sha256(digest) or _sha256(target) != digest:
            raise ValueError(f"RPT tail native error-test artifact SHA differs: {relative}")
        if key != "idas_library":
            loaded[key] = json.loads(target.read_text(encoding="utf-8"))

    # Let the existing batch10 source gate consume a narrowly scoped in-memory
    # approval overlay; the closed 39400 block itself is preserved unchanged.
    source_overlay = dict(source_context)
    source_overlay.update(
        execution_approved=True, authorization=authorization, budget_consumed=False,
        source_code_sha256=source_code_sha,
    )
    effective, source_overlay, source_evidence = _rpt_tail_failure_context_config(
        path, block_override=source_overlay,
        _native_gate_token=_RPT_TAIL_NATIVE_ERROR_TEST_OVERLAY_TOKEN)

    # Reuse the verified 39302 extension inputs, while binding this process to
    # the already-built 39359 IDAS library. No build or import check is run here.
    effective_root = dict(contract)
    capture_overlay = dict(capture_contract)
    capture_overlay.update(
        execution_approved=True, authorization=authorization, budget_consumed=False,
        diagnostic_source_sha256=source_code_sha["scripts/joule_mj1_7d_rpt_diagnostic.py"],
        slurm_source_sha256=source_code_sha["slurm/joule_mj1_7d_rpt_diagnostic.sbatch"],
    )
    effective_root["rpt_capture"] = capture_overlay
    effective, capture, backend_evidence, import_check = _native_error_test_inputs(effective_root)
    _validate_rpt_tail_native_error_test_evidence(
        block, source_context, capture, loaded)

    imported_environment = dict(import_check.get("environment", {}))
    old_ld_library_path = imported_environment.get("LD_LIBRARY_PATH")
    if not isinstance(old_ld_library_path, str) or not old_ld_library_path:
        raise ValueError("39302 import report has no frozen LD_LIBRARY_PATH")
    idas_path = (PROJECT_ROOT / block["idas_library"]).resolve()
    import_check = {**import_check, "environment": imported_environment}
    import_check["environment"]["LD_LIBRARY_PATH"] = os.pathsep.join(
        (str(idas_path.parent), old_ld_library_path))
    base_manifest = json.loads((PROJECT_ROOT / capture["build_manifest"]).read_text(
        encoding="utf-8"))
    old_prefix = (PROJECT_ROOT / capture["native_build_root"] / "prefix/lib").resolve()
    reused = [str(Path(row["path"]).resolve())
        for row in base_manifest["dependency_libraries"]
        if Path(row["path"]).resolve().is_relative_to(old_prefix)
        and not Path(row["path"]).name.startswith("libsundials_idas.")]
    provenance = {
        "purpose": RPT_TAIL_NATIVE_ERROR_TEST_PURPOSE,
        "new_idas_library": {
            "path": str(idas_path), "sha256": block["idas_library_sha256"],
        },
        "reused_private_libraries": reused,
        "build_manifest": block["nls_build_manifest"],
        "build_manifest_sha256": block["nls_build_manifest_sha256"],
        "wheel_binary_equivalence_verified": False,
    }
    backend_evidence.update(
        rpt_tail_native_error_test={
            "purpose": RPT_TAIL_NATIVE_ERROR_TEST_PURPOSE,
            "native_idas_build_manifest": block["nls_build_manifest"],
            "native_idas_build_manifest_sha256": block["nls_build_manifest_sha256"],
            "native_idas_import_check_sha256": block["nls_import_check_sha256"],
            "native_idas_terminal_audit_sha256": block["nls_terminal_audit_sha256"],
            "native_idas_library": provenance["new_idas_library"],
            "public_reference_report": block["public_reference_report"],
            "public_reference_report_sha256": block["public_reference_report_sha256"],
            "public_39400_execution_source_sha256": block[
                "public_39400_execution_source_sha256"],
            "wheel_binary_equivalence_verified": False,
        })
    return {
        "block": block,
        "config": effective,
        "source_context": source_overlay,
        "source_evidence": source_evidence,
        "capture": capture,
        "backend_evidence": backend_evidence,
        "import_check": import_check,
        "idas_provenance": provenance,
    }


def _rpt_tail_corrected_trial_capture_config(path):
    """Verify the independent corrected-trial gate and prepare its private runtime."""
    contract = json.loads(Path(path).read_text(encoding="utf-8"))
    if contract.get("purpose") != "cell_1_native_error_test_observer_build":
        raise ValueError("corrected-trial capture requires the registered observer contract")
    candidate = contract.get("positive_current_candidate")
    observer = candidate.get("corrected_trial_observer") if isinstance(candidate, dict) else None
    if not isinstance(observer, dict):
        raise ValueError("corrected-trial observer contract is missing")
    block = observer.get("rpt_capture")
    if not isinstance(block, dict):
        raise ValueError("corrected-trial RPT capture block is missing")
    if type(block.get("execution_approved")) is not bool:
        raise ValueError("corrected-trial RPT capture execution_approved must be boolean")
    if block["execution_approved"] is not True:
        raise ValueError("corrected-trial RPT capture execution_approved requires separate authorization")
    authorization = block.get("authorization")
    if (not isinstance(authorization, dict)
            or type(authorization.get("source")) is not str
            or not authorization["source"].strip()
            or type(authorization.get("scope")) is not str
            or not authorization["scope"].strip()):
        raise ValueError("corrected-trial RPT capture requires separate authorization")
    if block.get("budget_consumed") is not False:
        raise ValueError("corrected-trial RPT capture budget is consumed")

    if observer.get("purpose") != "cell_1_negative_current_corrected_trial_observer":
        raise ValueError("corrected-trial observer purpose differs")
    if observer.get("method_approved") is not True:
        raise ValueError("corrected-trial observation method is not approved")
    if observer.get("execution_approved") is not False:
        raise ValueError("corrected-trial parent observer execution gate must remain closed")
    completed_build = observer.get("budget_consumed")
    if (not isinstance(completed_build, dict)
            or completed_build.get("slurm_job_id") != "39449"
            or completed_build.get("state") != "COMPLETED"
            or completed_build.get("exit_code") != "0:0"
            or completed_build.get("unused_budget_reusable") is not False
            or completed_build.get("runtime_RPT_or_equation_audit_released") is not False
            or completed_build.get("terminal_audit") != RPT_TAIL_CORRECTED_TRIAL_ARTIFACTS[
                "terminal_audit"]):
        raise ValueError("corrected-trial C-only build budget must remain closed after 39449")
    if (observer.get("implementation_status")
            != "C_only_built_static_exports_verified_runtime_unverified"):
        raise ValueError("corrected-trial C-only build does not have the registered static-only status")

    # These are historical authorizations. The new nested block is the only
    # gate that may authorize this capture; never overlay their execution state.
    old_capture = contract.get("rpt_capture", {})
    old_capture_budget = old_capture.get("budget_consumed", {})
    if (old_capture.get("execution_approved") is not False
            or old_capture_budget.get("slurm_job_id") != "39303"
            or old_capture_budget.get("state") != "FAILED"
            or old_capture_budget.get("unused_steps_reusable") is not False):
        raise ValueError("historical 39303 capture budget must remain closed")
    old_nls = contract.get("nonlinear_diagnostic", {})
    old_nls_budget = old_nls.get("budget_consumed", {})
    if (old_nls.get("execution_approved") is not False
            or old_nls_budget.get("slurm_job_id") != "39359"
            or old_nls_budget.get("state") != "FAILED"
            or old_nls_budget.get("unused_budget_reusable") is not False):
        raise ValueError("historical 39359 NLS budget must remain closed")
    old_tail_native = candidate.get("rpt_native_error_test", {})
    old_tail_native_budget = old_tail_native.get("budget_consumed", {})
    if (old_tail_native.get("execution_approved") is not False
            or old_tail_native_budget.get("slurm_job_id") != "39408"
            or old_tail_native_budget.get("state") != "FAILED"
            or old_tail_native_budget.get("unused_budget_reusable") is not False):
        raise ValueError("historical 39408 tail native-error budget must remain closed")
    if (contract.get("build_approved") is not False
            or contract.get("budget_consumed", {}).get("slurm_job_id") != "39302"
            or contract.get("budget_consumed", {}).get("state") != "COMPLETED"
            or contract.get("budget_consumed", {}).get("unused_budget_reusable") is not False):
        raise ValueError("historical 39302 native build budget must remain closed")

    expected = {
        "purpose": RPT_TAIL_CORRECTED_TRIAL_PURPOSE,
        "resources": {
            "partition": "CPUcompute", "node": "c10", "cpus_per_task": 4,
            "job_time_limit": "24:00:00", "requeue": False,
        },
        "source_failure_context": RPT_TAIL_NATIVE_ERROR_TEST_SOURCE_CONTEXT,
        **RPT_TAIL_CORRECTED_TRIAL_ARTIFACTS,
    }
    _validate_fixed_fields(block, expected, "corrected-trial RPT capture")
    expected_fields = {
        "purpose", "execution_approved", "authorization", "budget_consumed",
        "resources", "source_failure_context", "source_failure_context_sha256",
        "public_39400_execution_source_sha256", "source_code_sha256",
        *(RPT_TAIL_CORRECTED_TRIAL_ARTIFACTS),
        *(f"{key}_sha256" for key in RPT_TAIL_CORRECTED_TRIAL_ARTIFACTS),
    }
    if set(block) != expected_fields:
        raise ValueError("corrected-trial RPT capture contains missing or unregistered fields")
    source_context = candidate.get("rpt_failure_context")
    if not isinstance(source_context, dict):
        raise ValueError("corrected-trial source failure-context is missing")
    source_budget = source_context.get("budget_consumed", {})
    if (source_context.get("execution_approved") is not False
            or source_budget.get("slurm_job_id") != "39400"
            or source_budget.get("state") != "FAILED"
            or source_budget.get("unused_budget_reusable") is not False):
        raise ValueError("historical 39400 source budget must remain closed")
    if block.get("source_failure_context_sha256") != _canonical_json_sha256(source_context):
        raise ValueError("corrected-trial source failure-context SHA differs")
    public_source_sha = source_context.get("source_code_sha256")
    if (not isinstance(public_source_sha, dict)
            or set(public_source_sha) != set(RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE)
            or block.get("public_39400_execution_source_sha256") != public_source_sha):
        raise ValueError("corrected-trial public 39400 source SHA record differs")

    source_code_sha = block.get("source_code_sha256")
    if (not isinstance(source_code_sha, dict)
            or set(source_code_sha) != set(RPT_TAIL_CORRECTED_TRIAL_SOURCE_CODE)):
        raise ValueError("corrected-trial source-code SHA bindings differ")
    for relative in RPT_TAIL_CORRECTED_TRIAL_SOURCE_CODE:
        digest = source_code_sha.get(relative)
        target = PROJECT_ROOT / relative
        if not _is_sha256(digest) or _sha256(target) != digest:
            raise ValueError(f"corrected-trial source-code SHA differs: {relative}")

    evidence = _load_rpt_tail_corrected_trial_artifacts(block)
    _validate_rpt_tail_corrected_trial_evidence(block, observer, evidence)

    source_overlay = dict(source_context)
    source_overlay.update(
        execution_approved=True, authorization=authorization, budget_consumed=False,
        source_code_sha256={relative: source_code_sha[relative]
            for relative in RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE},
    )
    effective, source_overlay, source_evidence = _rpt_tail_failure_context_config(
        path, block_override=source_overlay,
        _corrected_trial_gate_token=_RPT_TAIL_CORRECTED_TRIAL_OVERLAY_TOKEN)

    # Load only the read-only 39302 extension/package artifacts. No old run
    # authorization is copied into an effective config or marked executable.
    base, capture, backend_evidence, import_check = _load_native_error_test_static_inputs(contract)
    expected_effective = dict(base)
    expected_effective.update(
        execution_approved=True, execution_authorization=authorization, budget_consumed=False,
    )
    if effective != expected_effective:
        raise ValueError("corrected-trial source recipe differs from the verified 39302 base inputs")

    imported_environment = dict(import_check.get("environment", {}))
    old_ld_library_path = imported_environment.get("LD_LIBRARY_PATH")
    if not isinstance(old_ld_library_path, str) or not old_ld_library_path:
        raise ValueError("39302 import report has no frozen LD_LIBRARY_PATH")
    idas_path = (PROJECT_ROOT / block["idas_library"]).resolve()
    import_check = {**import_check, "environment": imported_environment}
    import_check["environment"]["LD_LIBRARY_PATH"] = os.pathsep.join(
        (str(idas_path.parent), old_ld_library_path))
    base_manifest = json.loads((PROJECT_ROOT / capture["build_manifest"]).read_text(
        encoding="utf-8"))
    old_prefix = (PROJECT_ROOT / capture["native_build_root"] / "prefix/lib").resolve()
    reused = [str(Path(row["path"]).resolve())
        for row in base_manifest["dependency_libraries"]
        if Path(row["path"]).resolve().is_relative_to(old_prefix)
        and not Path(row["path"]).name.startswith("libsundials_idas.")]
    provenance = {
        "purpose": RPT_TAIL_CORRECTED_TRIAL_PURPOSE,
        "new_idas_library": {
            "path": str(idas_path), "sha256": block["idas_library_sha256"],
        },
        "reused_private_libraries": reused,
        "build_manifest": block["build_manifest"],
        "build_manifest_sha256": block["build_manifest_sha256"],
        "wheel_binary_equivalence_verified": False,
    }
    backend_evidence["rpt_tail_corrected_trial"] = {
        "purpose": RPT_TAIL_CORRECTED_TRIAL_PURPOSE,
        "build_manifest": block["build_manifest"],
        "build_manifest_sha256": block["build_manifest_sha256"],
        "static_public_export_audit": block["static_public_export_audit"],
        "static_public_export_audit_sha256": block["static_public_export_audit_sha256"],
        "terminal_audit": block["terminal_audit"],
        "terminal_audit_sha256": block["terminal_audit_sha256"],
        "new_idas_library": provenance["new_idas_library"],
        "wheel_binary_equivalence_verified": False,
        "runtime_verified": False,
    }
    return {
        "block": block,
        "config": effective,
        "source_context": source_overlay,
        "source_evidence": source_evidence,
        "capture": capture,
        "backend_evidence": backend_evidence,
        "import_check": import_check,
        "idas_provenance": provenance,
        "static_evidence": evidence,
    }


def _load_rpt_tail_corrected_trial_artifacts(block):
    loaded = {}
    for key, relative in RPT_TAIL_CORRECTED_TRIAL_ARTIFACTS.items():
        digest = block.get(f"{key}_sha256")
        target = PROJECT_ROOT / relative
        if not _is_sha256(digest) or _sha256(target) != digest:
            raise ValueError(f"corrected-trial C-only artifact SHA differs: {relative}")
        if key != "idas_library":
            loaded[key] = json.loads(target.read_text(encoding="utf-8"))
    return loaded


def _validate_rpt_tail_corrected_trial_evidence(block, observer, evidence):
    build = evidence["build_manifest"]
    static = evidence["static_public_export_audit"]
    terminal = evidence["terminal_audit"]
    library_path = str((PROJECT_ROOT / block["idas_library"]).resolve())
    library_sha = block["idas_library_sha256"]
    expected_static = {
        "purpose": "cell_1_negative_current_corrected_trial_c_only_build",
        "status": "built_static_exports_matched",
        "candidate_library": {
            "path": str((PROJECT_ROOT / RPT_TAIL_CORRECTED_TRIAL_RUN
                / "build/sundials/src/idas/libsundials_idas.so.6.3.0").resolve()),
            "sha256": library_sha,
        },
    }
    for key, value in expected_static.items():
        if build.get(key) != value:
            raise ValueError(f"39449 corrected-trial build manifest {key} differs")
    if (build.get("slurm", {}).get("job_id") != "39449"
            or build.get("slurm", {}).get("node") != "c10"
            or build.get("slurm", {}).get("partition") != "CPUcompute"
            or build.get("slurm", {}).get("cpus_per_task") != 4):
        raise ValueError("39449 corrected-trial build resource identity differs")
    patches = build.get("patches", {})
    if (patches.get("base_error_test_patch_sha256")
            != observer.get("base_error_test_patch_sha256")
            or patches.get("corrected_trial_patch_sha256") != observer.get("patch_sha256")
            or build.get("base_build_manifest", {}).get("sha256")
                != observer.get("base_build_manifest_sha256")
            or build.get("entry_source_sha256", {}).get(
                "src/degradation/joule_mj1_idas_error_test.py")
                != block["source_code_sha256"][
                    "src/degradation/joule_mj1_idas_error_test.py"]
            or build.get("entry_source_sha256", {}).get(
                "src/degradation/joule_mj1_idaklu_diagnostic.py")
                != block["source_code_sha256"][
                    "src/degradation/joule_mj1_idaklu_diagnostic.py"]):
        raise ValueError("39449 corrected-trial patch or observer source binding differs")
    if (build.get("published_library", {}).get("path") != library_path
            or build.get("published_library", {}).get("sha256") != library_sha
            or build.get("published_library", {}).get("soname") != "libsundials_idas.so.6"):
        raise ValueError("39449 corrected-trial published library identity differs")
    scope = build.get("scope", {})
    qualification = build.get("qualification", {})
    if (scope.get("source_exports") != 1
            or scope.get("base_patch_applications") != 1
            or scope.get("observer_patch_applications") != 1
            or scope.get("configures") != 1
            or scope.get("build_targets") != 1
            or scope.get("target") != "sundials_idas_shared"
            or scope.get("cpp_builds") != 0
            or scope.get("suitesparse_builds") != 0
            or scope.get("imports") != 0
            or scope.get("DFN") != 0
            or scope.get("IC_integrations") != 0
            or scope.get("training") != 0
            or scope.get("retry_or_replacement") != 0
            or qualification.get("cpp_builds") != 0
            or qualification.get("suitesparse_builds") != 0
            or qualification.get("imports") != 0
            or qualification.get("dfn_builds_or_solves") != 0
            or qualification.get("ic_solves") != 0
            or qualification.get("idasolve_calls") != 0
            or qualification.get("integrations") != 0
            or qualification.get("training") != 0
            or qualification.get("installed_into_pp") is not False
            or qualification.get("runtime_abi_equivalence_verified") is not False
            or qualification.get("numerical_equivalence_verified") is not False
            or qualification.get("physical_acceptance") is not False):
        raise ValueError("39449 corrected-trial build exceeded or misreported the C-only scope")

    if (static.get("accepted") is not True
            or static.get("status") != "accepted"
            or static.get("candidate_library", {}).get("path")
                != build.get("candidate_library", {}).get("path")
            or static.get("candidate_library", {}).get("sha256") != library_sha
            or static.get("marker") != CORRECTED_TRIAL_PATH_ENV
            or static.get("marker_present") is not True
            or static.get("solver_api_called") is not False
            or static.get("runtime_abi_claimed") is not False
            or static.get("numerical_equivalence_claimed") is not False
            or static.get("physical_acceptance") is not False
            or static.get("reference_public_defined_exports")
                != static.get("candidate_public_defined_exports")
            or len(static.get("reference_public_defined_exports", [])) != 525
            or len(static.get("candidate_public_defined_exports", [])) != 525):
        raise ValueError("39449 corrected-trial static public-export audit differs")

    terminal_build = terminal.get("build_manifest", {})
    terminal_static = terminal.get("static_public_export_audit", {})
    terminal_library = terminal.get("published_library", {})
    terminal_scope = terminal.get("scope", {})
    terminal_qualification = terminal.get("qualification", {})
    if (terminal.get("kind") != "corrected_trial_C_only_build_terminal_audit"
            or terminal.get("slurm_job_id") != "39449"
            or terminal.get("slurm", {}).get("state") != "COMPLETED"
            or terminal.get("slurm", {}).get("exit_code") != "0:0"
            or terminal.get("slurm", {}).get("node") != "c10"
            or terminal.get("slurm", {}).get("partition") != "CPUcompute"
            or terminal.get("slurm", {}).get("allocated_cpus") != 4
            or terminal.get("budget_closed") is not True
            or terminal.get("unused_budget_reusable") is not False
            or terminal_build.get("path") != RPT_TAIL_CORRECTED_TRIAL_ARTIFACTS[
                "build_manifest"]
            or terminal_build.get("sha256") != block["build_manifest_sha256"]
            or terminal_build.get("status") != "built_static_exports_matched"
            or terminal_static.get("path") != RPT_TAIL_CORRECTED_TRIAL_ARTIFACTS[
                "static_public_export_audit"]
            or terminal_static.get("sha256") != block["static_public_export_audit_sha256"]
            or terminal_static.get("accepted") is not True
            or terminal_static.get("reference_count") != 525
            or terminal_static.get("candidate_count") != 525
            or terminal_static.get("public_defined_exports_equal") is not True
            or terminal_library.get("path") != RPT_TAIL_CORRECTED_TRIAL_ARTIFACTS[
                "idas_library"]
            or terminal_library.get("sha256") != library_sha
            or terminal_scope.get("imports") != 0
            or terminal_scope.get("cpp_builds") != 0
            or terminal_scope.get("suitesparse_builds") != 0
            or terminal_scope.get("DFN") != 0
            or terminal_scope.get("IC_integrations") != 0
            or terminal_scope.get("training") != 0
            or terminal_scope.get("retry_or_replacement") != 0
            or terminal_qualification.get("cpp_builds") != 0
            or terminal_qualification.get("suitesparse_builds") != 0
            or terminal_qualification.get("imports") != 0
            or terminal_qualification.get("dfn_builds_or_solves") != 0
            or terminal_qualification.get("ic_solves") != 0
            or terminal_qualification.get("idasolve_calls") != 0
            or terminal_qualification.get("integrations") != 0
            or terminal_qualification.get("training") != 0
            or terminal_qualification.get("installed_into_pp") is not False
            or terminal_qualification.get("runtime_abi_equivalence_verified") is not False
            or terminal.get("runtime_RPT_or_equation_audit_released") is not False):
        raise ValueError("39449 corrected-trial terminal audit identity or runtime release differs")
    if (terminal.get("verification", {}).get("all4compiled_source_SHA_matches") is not True
            or terminal.get("verification", {}).get("all4entry_SHA_matches") is not True
            or terminal.get("verification", {}).get(
                "published_and_built_library_SHA_matches") is not True):
        raise ValueError("39449 corrected-trial terminal SHA verification differs")
    terminal_counts = terminal.get("counts", {})
    if any(terminal_counts.get(key) != 0 for key in (
        "cpp_extension_rebuilds", "suitesparse_rebuilds", "imports", "DFN", "IDASolve",
        "IC_integrations", "training", "retry_or_replacement",
    )):
        raise ValueError("39449 corrected-trial terminal counts include unauthorized runtime work")
    if terminal.get("verification", {}).get(
            "new_native_import_or_solver_calls_during_audit") != 0:
        raise ValueError("39449 corrected-trial audit reports an import or solver call")
    if observer.get("budget_consumed", {}).get("runtime_RPT_or_equation_audit_released") is not False:
        raise ValueError("39449 corrected-trial runtime release must remain false")
    return None


def _validate_rpt_tail_native_error_test_evidence(block, source_context, capture, evidence):
    build = evidence["nls_build_manifest"]
    imported = evidence["nls_import_check"]
    terminal = evidence["nls_terminal_audit"]
    public = evidence["public_reference_report"]
    library_path = str((PROJECT_ROOT / block["idas_library"]).resolve())
    library_sha = block["idas_library_sha256"]
    old_source_sha = source_context.get("source_code_sha256", {})
    if (not isinstance(old_source_sha, dict)
            or set(old_source_sha) != set(RPT_TAIL_FAILURE_CONTEXT_SOURCE_CODE)
            or block.get("public_39400_execution_source_sha256") != old_source_sha):
        raise ValueError("RPT tail native error-test 39400 source SHA record differs")

    library = build.get("new_idas_library", {})
    base_cpp = build.get("base_cpp_extension", {})
    qualification = build.get("qualification", {})
    if (build.get("purpose") != "cell_1_native_idas_nonlinear_diagnostic"
            or build.get("status") != "static_abi_and_import_verified"
            or build.get("slurm_job_id") != "39359"
            or build.get("static_abi_audit", {}).get("accepted") is not True
            or build.get("import_check", {}).get("verified") is not True
            or build.get("import_check", {}).get("returncode") != 0
            or library.get("path") != str((PROJECT_ROOT / block["idas_library"]).resolve())
            or library.get("sha256") != library_sha
            or base_cpp.get("path") != str((PROJECT_ROOT / capture["native_build_root"]
                / capture["extension"]).resolve())
            or base_cpp.get("sha256") != capture["extension_sha256"]
            or build.get("base_build_manifest_sha256") != capture["build_manifest_sha256"]
            or qualification.get("solver_api_called") is not False
            or qualification.get("dfn_builds") != 0
            or qualification.get("integration_solves") != 0
            or qualification.get("consistent_initialisation_solves") != 0
            or qualification.get("training") != 0
            or qualification.get("wheel_binary_equivalence_verified") is not False
            or build.get("import_check", {}).get("path") != str(
                (PROJECT_ROOT / block["nls_import_check"]).resolve())):
        raise ValueError("39359 IDAS build manifest identity or qualification differs")

    runtime_mapping = imported.get("runtime_mapping", {})
    expected_maps = {entry.get("name"): entry.get("path")
        for entry in imported.get("expected_runtime_maps", [])}
    if (imported.get("status") != "import_property_and_maps_verified"
            or imported.get("verified") is not True
            or imported.get("returncode") != 0
            or imported.get("solver_api_called") is not False
            or imported.get("physical_acceptance") is not False
            or runtime_mapping.get("new_idas") is not True
            or runtime_mapping.get("original_extension") is not True
            or runtime_mapping.get("original_private_dependencies") is not True
            or runtime_mapping.get("pp_libstdcxx") is not True
            or expected_maps.get("new_idas") != library_path
            or expected_maps.get("original_extension") != str(
                (PROJECT_ROOT / capture["native_build_root"] / capture["extension"]).resolve())
            or expected_maps.get("pp_libstdcxx") != str(Path(capture["runtime_cpp"]["path"]).resolve())):
        raise ValueError("39359 import/runtime-map qualification differs")

    original_cpp = terminal.get("original_CPP", {})
    terminal_library = terminal.get("new_IDAS_library", {})
    terminal_scope = terminal.get("stages", {})
    terminal_runtime = terminal.get("actual_runtime_mapping", {}).get("nonlinear_idas", {})
    terminal_build_artifact = terminal.get("artifacts", {}).get(
        block["nls_build_manifest"], {})
    if (terminal.get("kind") != "IDAS_CTest_rate_rejection_joint_terminal_audit"
            or terminal.get("slurm_job_id") != "39359"
            or terminal.get("budget_closed") is not True
            or terminal.get("unused_budget_reusable") is not False
            or terminal.get("slurm", {}).get("state") != "FAILED"
            or terminal.get("slurm", {}).get("exit_code") != "1:0"
            or terminal.get("slurm", {}).get("node") != "c10"
            or terminal_scope.get("rpt_batch_attempts") != 1
            or terminal_scope.get("training") != 0
            or terminal.get("qualifications", {}).get("wheel_numerical_equivalence_claimed") is not False
            or terminal.get("qualifications", {}).get("physical_acceptance_checked") is not False
            or terminal_runtime.get("new_idas_observed") is not True
            or terminal_runtime.get("original_private_dependencies_observed") is not True
            or terminal_runtime.get("new_idas_library", {}).get("path") != library_path
            or terminal_library.get("path") != library_path
            or terminal_library.get("sha256") != library_sha
            or terminal_build_artifact.get("sha256") != block["nls_build_manifest_sha256"]
            or original_cpp.get("path") != str((PROJECT_ROOT / capture["native_build_root"]
                / capture["extension"]).resolve())
            or original_cpp.get("sha256") != capture["extension_sha256"]):
        raise ValueError("39359 terminal audit identity or closed budget differs")

    if (public.get("kind") != "fixed_rpt_batch11_returned_context_terminal_audit"
            or public.get("slurm_job_id") != "39400"
            or public.get("budget_closed") is not True
            or public.get("unused_budget_reusable") is not False
            or public.get("slurm", {}).get("state") != "FAILED"
            or public.get("scope", {}).get("rpt_step_attempts") != 4
            or public.get("scope", {}).get("accepted_batches") != 0
            or public.get("source_checkpoint", {}).get("job_id") != "39394"
            or public.get("source_checkpoint", {}).get("batch_index") != 10
            or public.get("source_checkpoint", {}).get("target_batch_index") != 11
            or public.get("source_checkpoint", {}).get("failedREST2_state_resumed") is not False
            or public.get("failure", {}).get("phase") != "rpt100_0p5c_soc_10_rest2"):
        raise ValueError("public 39400 terminal reference identity or scope differs")


def _validate_rpt_tail_failure_context_evidence(block, evidence):
    """Require the 39394 accepted batch 10 / failed batch 11 lineage."""
    summary = evidence["source_summary"]
    manifest = evidence["source_manifest"]
    terminal = evidence["source_terminal_audit"]
    run_audit = evidence["source_run_audit"]
    checkpoint = evidence["source_checkpoint_read_audit"]
    artifact_sha = block["source_artifact_sha256"]
    summary_sha = artifact_sha[RPT_TAIL_FAILURE_CONTEXT_ARTIFACTS["source_summary"]]
    manifest_sha = artifact_sha[RPT_TAIL_FAILURE_CONTEXT_ARTIFACTS["source_manifest"]]
    state_sha = artifact_sha[RPT_TAIL_FAILURE_CONTEXT_ARTIFACTS["source_state"]]

    if (summary.get("purpose") != "cell_1_positive_current_rpt100_tail"
            or summary.get("status") != "stopped_at_rpt_failure"
            or summary.get("rpt_protocol_attempts") != 1
            or summary.get("accepted_rpt_batches") != 11
            or summary.get("completed_rpt_steps") != 42
            or summary.get("m_cycle_attempts") != 0
            or summary.get("conditioned_prefix_not_simulated") is not True
            or summary.get("full_rpt_protocol_complete") is not False
            or summary.get("rpt100_tail_complete") is not False
            or summary.get("eligible_next_m") is not False
            or summary.get("m_execution_authorized") is not False):
        raise ValueError("39394 summary identity or scope differs")
    attempts = summary.get("attempts")
    if not isinstance(attempts, list) or len(attempts) != 1:
        raise ValueError("39394 summary case list differs")
    attempt = attempts[0]
    cycles = attempt.get("cycles") if isinstance(attempt, dict) else None
    if (attempt.get("case") != "positive_current_candidate"
            or not isinstance(cycles, list) or len(cycles) != 12):
        raise ValueError("39394 summary does not contain the single candidate tail attempt")
    accepted = [record for record in cycles if record.get("batch", {}).get("batch_index") == 10]
    failed = [record for record in cycles if record.get("batch", {}).get("batch_index") == 11]
    if (len(accepted) != 1 or accepted[0].get("status") != "completed"
            or accepted[0].get("accepted_for_continuation") is not True
            or accepted[0].get("continuation_state", {}).get("sha256") != state_sha
            or accepted[0].get("continuation_state", {}).get("path") != "rpt100_batch_10_state.pkl"
            or len(accepted[0].get("batch", {}).get("steps", [])) != 4
            or len(failed) != 1 or failed[0].get("status") != "cycle_solver_failed"
            or failed[0].get("accepted_for_continuation") is not False
            or failed[0].get("continuation_state") is not None
            or failed[0].get("boundary_update") is not None):
        raise ValueError("39394 accepted/failed batch records differ")

    scope = terminal.get("scope", {})
    failure = terminal.get("failure", {})
    last_accepted = terminal.get("last_accepted_checkpoint", {})
    if (terminal.get("kind") != "uniform_rpt100_tail_terminal_audit"
            or terminal.get("slurm_job_id") != "39394"
            or terminal.get("slurm", {}).get("state") != "FAILED"
            or terminal.get("slurm", {}).get("exit_code") != "1:0"
            or terminal.get("budget_closed") is not True
            or terminal.get("unused_budget_reusable") is not False
            or scope.get("protocol_attempts") != 1
            or scope.get("attempted_batches") != 12
            or scope.get("accepted_batches") != 11
            or scope.get("completed_accepted_steps") != 42
            or scope.get("completed_events_in_failed_batch") != 3
            or scope.get("M") != 0
            or scope.get("native_compilations") != 0
            or scope.get("retry_or_replacement") != 0
            or scope.get("training") != 0
            or failure.get("batch_index") != 11
            or failure.get("phase") != "rpt100_0p5c_soc_10_rest2"
            or failure.get("native_returned_y_yp_saved") is not False
            or failure.get("failed_batch_boundary_accepted") is not False
            or failure.get("failed_state_saved") is not False
            or failure.get("physical_root_cause_established") is not False
            or last_accepted.get("batch_index") != 10
            or last_accepted.get("path") != "rpt100_batch_10_state.pkl"
            or last_accepted.get("sha256") != state_sha
            or last_accepted.get("state_shape") != [180, 1]
            or last_accepted.get("source_state_all_finite") is not True
            or last_accepted.get("checkpoint_loader_read_passed") is not True):
        raise ValueError("39394 terminal audit identity or failure scope differs")
    qualifications = terminal.get("qualifications", {})
    if (qualifications.get("source_matched") is not False
            or qualifications.get("parameter_truth_available") is not False
            or qualifications.get("verdict_emitted") is not False
            or qualifications.get("conditioned_prefix_not_simulated") is not True
            or qualifications.get("rpt100_tail_complete") is not False
            or qualifications.get("full_RPT_or_next_M_released") is not False
            or qualifications.get("eligible_next_m") is not False
            or qualifications.get("production_solver_switched") is not False):
        raise ValueError("39394 terminal audit qualifications differ")

    if (run_audit.get("kind") != "compact_uniform_rpt100_tail39394_run_audit"
            or run_audit.get("status") != "stopped_at_rpt_failure"
            or run_audit.get("source_summary_sha256") != summary_sha
            or run_audit.get("protocol_attempts") != 1
            or run_audit.get("attempted_batches") != 12
            or run_audit.get("accepted_batches") != 11
            or run_audit.get("completed_accepted_steps") != 42
            or run_audit.get("completed_steps_in_failed_batch") != 3
            or run_audit.get("M_attempts") != 0
            or run_audit.get("failed_batch", {}).get("batch_index") != 11
            or run_audit.get("failed_batch_accepted") is not False
            or run_audit.get("native_failure_return_state_available") is not False
            or run_audit.get("full_rpt_protocol_complete") is not False
            or run_audit.get("rpt100_tail_complete") is not False
            or run_audit.get("eligible_next_m") is not False
            or run_audit.get("m_execution_authorized") is not False):
        raise ValueError("39394 run audit identity or failure scope differs")

    metadata = checkpoint.get("source_metadata", {})
    if (checkpoint.get("kind") != "last_accepted39394_batch10_checkpoint_read_audit"
            or checkpoint.get("source_summary_sha256") != summary_sha
            or checkpoint.get("source_manifest_sha256") != manifest_sha
            or checkpoint.get("source_state_sha256") != state_sha
            or metadata.get("source_run") != RPT_TAIL_FAILURE_CONTEXT_SOURCE_RUN
            or metadata.get("source_summary") != RPT_TAIL_FAILURE_CONTEXT_ARTIFACTS["source_summary"]
            or metadata.get("source_manifest") != RPT_TAIL_FAILURE_CONTEXT_ARTIFACTS["source_manifest"]
            or metadata.get("source_state") != RPT_TAIL_FAILURE_CONTEXT_ARTIFACTS["source_state"]
            or metadata.get("source_slurm_job_id") != "39394"
            or metadata.get("source_summary_status") != "stopped_at_rpt_failure"
            or metadata.get("source_case") != "positive_current_candidate"
            or metadata.get("source_cycle") != 100
            or metadata.get("source_batch_index") != 10
            or checkpoint.get("state_shape") != [180, 1]
            or checkpoint.get("state_all_finite") is not True
            or checkpoint.get("model_state_count") != 180
            or checkpoint.get("model_differential_count") != 152
            or checkpoint.get("model_algebraic_count") != 28
            or checkpoint.get("new_model_constructions_or_equation_evaluations") != 0
            or checkpoint.get("new_integration_or_IC_solves") != 0
            or checkpoint.get("new_state_written") is not False
            or checkpoint.get("failing_batch11_state_accepted") is not False
            or checkpoint.get("future_execution_authorized") is not False):
        raise ValueError("39394 accepted-checkpoint audit identity or scope differs")

    if (manifest.get("slurm_job_id") != "39394"
            or manifest.get("purpose") != "cell_1_positive_current_rpt100_tail"
            or manifest.get("tail_scope", {}).get("positive_current_candidate") is not True
            or manifest.get("tail_scope", {}).get("conditioned_prefix_not_simulated") is not True
            or manifest.get("tail_scope", {}).get("source_matched") is not False
            or manifest.get("tail_scope", {}).get("m_cycle_attempts") != 0
            or not _is_sha256(manifest.get("posterior_sha256"))
            or not _is_sha256(manifest.get("observation_sha256"))):
        raise ValueError("39394 source manifest identity or model-input digests differ")
    terminal_artifacts = terminal.get("artifacts_sha256", {})
    expected_terminal_artifacts = {
        "summary.json": summary_sha,
        "source_manifest.json": manifest_sha,
        "run_audit.json": artifact_sha[RPT_TAIL_FAILURE_CONTEXT_ARTIFACTS["source_run_audit"]],
        "checkpoint_read_audit.json": artifact_sha[
            RPT_TAIL_FAILURE_CONTEXT_ARTIFACTS["source_checkpoint_read_audit"]
        ],
        "rpt100_batch_10_state.pkl": state_sha,
    }
    if any(terminal_artifacts.get(name) != digest
            for name, digest in expected_terminal_artifacts.items()):
        raise ValueError("39394 terminal audit artifact bindings differ")


def _is_sha256(value):
    return (type(value) is str and len(value) == 64
            and all(ch in "0123456789abcdef" for ch in value))


def _candidate_ocp_parameter_values(pybamm, parameter_values):
    from scripts.joule_mj1_7d_failure_equations import _candidate_ocp_function

    candidate = pybamm.ParameterValues(dict(parameter_values))
    candidate.update({"Negative electrode OCP [V]": _candidate_ocp_function()},
        check_already_exists=True)
    return candidate


def _validate_nonlinear_probe_contract(config):
    if config.get("scientific_method_approved") is not True:
        raise ValueError("nonlinear probe scientific_method_approved must be true")
    if not _strict_json_equal(config.get("scientific_method_approval"), NONLINEAR_METHOD_APPROVAL):
        raise ValueError("nonlinear probe scientific method approval differs")
    approved = config.get("execution_approved")
    if type(approved) is not bool:
        raise ValueError("nonlinear probe execution_approved must be a boolean")
    if config.get("budget_consumed") is not False:
        raise ValueError("nonlinear probe budget is consumed")
    authorization = config.get("execution_authorization")
    if (approved and (not isinstance(authorization, dict)
            or type(authorization.get("source")) is not str or not authorization["source"].strip()
            or type(authorization.get("scope")) is not str or not authorization["scope"].strip())):
        raise ValueError("nonlinear probe execution requires a separate human execution_authorization")
    if not approved and authorization is not None:
        raise ValueError("unapproved nonlinear probe cannot contain execution_authorization")
    expected = {
        **INPUTS,
        **NONLINEAR_PROBE_INPUTS,
        "purpose": NONLINEAR_PROBE_PURPOSE,
        "source_run": SOURCE_RUN,
        "source_case_name": "base",
        "source_completed_cycle": 100,
        "source_batch_index": 0,
        "rpt_cycle": 100,
        "diagnostic_batch_index": 1,
        "maximum_rpt_protocol_attempts": 0,
        "maximum_rpt_batch_attempts": 1,
        "maximum_rpt_step_attempts": 4,
        "maximum_m_cycle_attempts": 0,
        "retry_failed_batches": False,
        "stop_on_first_failure": True,
        "posterior_training_authorized": False,
        "source_matched": False,
        "state_repair_authorized": False,
        "time_vector_repair_authorized": False,
        "baseline_reexecution_authorized": False,
        "spatial_average_backend": "upstream_5813_backport_for_26.4.3",
        "numpy_rng_policy": "record_global_state_without_resetting",
        "resource_scope": {
            "partition": "CPUcompute", "cpus_per_task": 4,
            "job_time_limit": "24:00:00", "requeue": False,
        },
        "proposed_option_override": NONLINEAR_PROBE_OVERRIDE,
        "preserve_all_other_reference_options": True,
        "preserve_base_tolerances_and_mesh": True,
        "preserve_original_physical_and_inventory_gates": True,
        "diagnostic_instrumentation": "single_batch_idaklu_nonlinear_convergence_coefficient_sensitivity_with_original_acceptance_gates",
        "accuracy_equivalence_claimed": False,
    }
    _validate_fixed_fields(config, expected, "nonlinear probe")
    input_paths = _nonlinear_probe_input_paths()
    allowed = (set(expected) | {f"{key}_sha256" for key in input_paths}
        | {"execution_approved", "execution_authorization", "budget_consumed",
           "scientific_method_approved", "scientific_method_approval"})
    if set(config) != allowed:
        raise ValueError("nonlinear probe contract contains missing or unregistered fields")
    for key in input_paths:
        digest = config.get(f"{key}_sha256")
        if (type(digest) is not str or len(digest) != 64
                or any(ch not in "0123456789abcdef" for ch in digest)):
            raise ValueError(f"nonlinear probe input SHA is invalid: {key}")


def _nonlinear_probe_input_paths():
    return {**INPUTS, **NONLINEAR_PROBE_INPUTS}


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


def _validate_fixed_fields(config, expected, label):
    for key, value in expected.items():
        if not _strict_json_equal(config.get(key), value):
            raise ValueError(f"{label} contract differs: {key}")


def _validate_idaklu_contract(config):
    if "solver_max_step_decrease_count" in config:
        raise ValueError("Casadi max_step_decrease_count cannot be passed to IDAKLU")
    if config.get("scientific_method_approved") is not True:
        raise ValueError("IDAKLU scientific_method_approved must be true")
    approved = config.get("execution_approved")
    if type(approved) is not bool:
        raise ValueError("IDAKLU execution_approved must be a boolean")
    if config.get("budget_consumed") is not False:
        raise ValueError("IDAKLU comparison budget is consumed")
    authorization = config.get("execution_authorization")
    if (approved and (not isinstance(authorization, dict)
            or type(authorization.get("source")) is not str or not authorization["source"].strip()
            or type(authorization.get("scope")) is not str or not authorization["scope"].strip())):
        raise ValueError("IDAKLU execution requires a separate human execution_authorization")
    if not approved and authorization is not None:
        raise ValueError("unapproved IDAKLU config cannot contain execution_authorization")
    expected = {
        **INPUTS,
        **IDAKLU_INPUTS,
        "purpose": config["purpose"],
        "source_run": SOURCE_RUN,
        "source_case_name": "base",
        "source_completed_cycle": 100,
        "source_batch_index": 0,
        "rpt_cycle": 100,
        "diagnostic_batch_index": 1,
        "maximum_rpt_protocol_attempts": 0,
        "maximum_rpt_batch_attempts": 1,
        "maximum_rpt_step_attempts": 4,
        "maximum_m_cycle_attempts": 0,
        "reference_casadi_max_step_decrease_count": 5,
        "retry_failed_batches": False,
        "stop_on_first_failure": True,
        "posterior_training_authorized": False,
        "source_matched": False,
        "spatial_average_backend": "upstream_5813_backport_for_26.4.3",
        "diagnostic_instrumentation": "one_registered_batch_with_idaklu_and_original_acceptance_gates",
        "time_failure_observer": "generic_solution_time_guard_active;casadi_safe_frame_not_applicable_for_idaklu",
        "time_vector_repair_authorized": False,
        "numpy_rng_policy": "record_global_state_without_resetting",
        "resource_scope": {"partition": "CPUcompute", "cpus_per_task": 4, "job_time_limit": "24:00:00"},
        "scientific_method_approval": {
            "source": "explicit human approval in the current session",
            "scope": "IDAKLU method and code development only;no new numerical execution or training",
        },
        "method_differences": IDAKLU_METHOD_DIFFERENCES,
        "authorization_required": (
            "Method approval covers the IDAKLU comparison implementation only. "
            "A separate explicit human execution authorization is required before any numeric call."
        ),
    }
    if config["purpose"] == IDAKLU_CONTEXT_PURPOSE:
        expected.update(IDAKLU_CONTEXT_INPUTS, capture_idaklu_failure_context=True,
            diagnostic_instrumentation="observe_original_idaklu_solver_error_raw_state_only")
    elif config["purpose"] in (IDAKLU_DERIVATIVE_CONTEXT_PURPOSE, OCP_PROBE_PURPOSE):
        expected.update({
            **IDAKLU_CONTEXT_INPUTS,
            **IDAKLU_DERIVATIVE_CONTEXT_INPUTS,
            "capture_idaklu_failure_context": True,
            "diagnostic_instrumentation": (
                "observe_original_idaklu_solver_error_same_native_return_y_and_yp_only"
            ),
            "derivative_context_scope": IDAKLU_DERIVATIVE_CONTEXT_SCOPE,
            "resource_scope": {
                "partition": "CPUcompute", "cpus_per_task": 4,
                "job_time_limit": "24:00:00", "requeue": False,
            },
        })
        if config["purpose"] == OCP_PROBE_PURPOSE:
            expected.update({
                **OCP_PROBE_INPUTS,
                "current_probe_source_sha256": config["current_probe_source_sha256"],
                "baseline_rpt_batch_attempts": 0,
                "candidate_rpt_batch_attempts": 1,
                "constant_ocp_evaluation": OCP_PROBE_POLICY["constant_ocp_evaluation"],
                "state_dependent_ocp_evaluation": OCP_PROBE_POLICY["state_dependent_ocp_evaluation"],
            })
    _validate_fixed_fields(config, expected, "IDAKLU comparison")
    input_paths = _idaklu_input_paths(config)
    allowed = (set(expected) | {f"{key}_sha256" for key in input_paths}
        | {"execution_approved", "execution_authorization", "budget_consumed",
           "scientific_method_approved", "effective_solver"})
    if set(config) != allowed:
        raise ValueError("IDAKLU comparison contract contains missing or unregistered fields")
    solver_contract = config.get("effective_solver")
    if (not isinstance(solver_contract, dict)
            or solver_contract.keys() != {"kind", "effective_options", "versions"}
            or solver_contract.get("kind") != "IDAKLUSolver"
            or not _strict_json_equal(solver_contract.get("versions"), IDAKLU_VERSIONS)
            or not isinstance(solver_contract.get("effective_options"), dict)):
        raise ValueError("IDAKLU effective_solver must freeze kind, versions, and JSON options")
    try:
        json.dumps(solver_contract["effective_options"], allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("IDAKLU effective options must be strict JSON") from exc
    for key in input_paths:
        digest = config.get(f"{key}_sha256")
        if (type(digest) is not str or len(digest) != 64
                or any(ch not in "0123456789abcdef" for ch in digest)):
            raise ValueError(f"IDAKLU comparison input SHA is invalid: {key}")


def _idaklu_input_paths(config):
    paths = {**INPUTS, **IDAKLU_INPUTS}
    if config["purpose"] == IDAKLU_CONTEXT_PURPOSE:
        paths.update(IDAKLU_CONTEXT_INPUTS)
    elif config["purpose"] == IDAKLU_DERIVATIVE_CONTEXT_PURPOSE:
        paths.update({**IDAKLU_CONTEXT_INPUTS, **IDAKLU_DERIVATIVE_CONTEXT_INPUTS})
    elif config["purpose"] == OCP_PROBE_PURPOSE:
        paths.update({**IDAKLU_CONTEXT_INPUTS, **IDAKLU_DERIVATIVE_CONTEXT_INPUTS, **OCP_PROBE_INPUTS})
    return paths


def _input_paths_for_config(config):
    if config["purpose"] == NONLINEAR_PROBE_PURPOSE:
        return _nonlinear_probe_input_paths()
    if config["purpose"] in IDAKLU_PURPOSES:
        return _idaklu_input_paths(config)
    return ({**INPUTS, **CONTEXT_INPUTS}
        if config["purpose"] == CONTEXT_PURPOSE else INPUTS)


def _runtime_versions():
    return {
        "pybamm": metadata.version("pybamm"),
        "pybammsolvers": metadata.version("pybammsolvers"),
    }


def _validate_runtime_versions(versions):
    if not _strict_json_equal(versions, IDAKLU_VERSIONS):
        raise ValueError(f"IDAKLU runtime versions differ from the registered contract: {versions}")


def _validate_nonlinear_probe_inputs(config, loaded):
    summary = loaded["source_summary"]
    if summary.get("m_cycle_attempts") != 0:
        raise ValueError("nonlinear probe source has an M-cycle attempt")
    attempts = summary.get("attempts")
    if not isinstance(attempts, list):
        raise ValueError("nonlinear probe source attempts are missing")
    base_attempts = [item for item in attempts if isinstance(item, dict) and item.get("case") == "base"]
    if len(base_attempts) != 1:
        raise ValueError("nonlinear probe requires the unique base source case")
    cycles = base_attempts[0].get("cycles")
    if not isinstance(cycles, list):
        raise ValueError("nonlinear probe source cycles are missing")
    source_records = [item for item in cycles if isinstance(item, dict)
        and item.get("cycle_number") == 100
        and isinstance(item.get("batch"), dict)
        and item["batch"].get("batch_index") == 0]
    if (len(source_records) != 1
            or source_records[0].get("status") != "completed"
            or source_records[0].get("accepted_for_continuation") is not True
            or source_records[0].get("full_rpt_protocol_complete") is not False):
        raise ValueError("nonlinear probe requires the accepted source RPT batch 0")
    continuation = source_records[0].get("continuation_state", {})
    continuation_provenance = source_records[0].get("forward", {}).get("continuation_state_provenance", {})
    if (continuation.get("path") != "rpt100_batch_0_state.pkl"
            or continuation.get("sha256") != config["source_state_sha256"]
            or continuation_provenance.get("batch_index") != 0):
        raise ValueError("nonlinear probe source RPT batch 0 checkpoint metadata differs")

    source_manifest = loaded["source_manifest"]
    if source_manifest.get("slurm_job_id") != "39065":
        raise ValueError("nonlinear probe source manifest is not bound to job 39065")
    reference_manifest = loaded["reference_idaklu_manifest"]
    if (reference_manifest.get("slurm_job_id") != "39150"
            or reference_manifest.get("execution_status") != "stopped_at_rpt_batch_failure"
            or reference_manifest.get("final_scientific_status") != "stopped_at_rpt_batch_failure"):
        raise ValueError("nonlinear probe reference IDAKLU manifest is not the closed 39150 run")
    reference_checkpoint = reference_manifest.get("source_checkpoint", {})
    checkpoint_fields = {
        "source_run": SOURCE_RUN,
        "source_summary": config["source_summary"],
        "source_manifest": config["source_manifest"],
        "source_state": config["source_state"],
        "source_summary_sha256": config["source_summary_sha256"],
        "source_manifest_sha256": config["source_manifest_sha256"],
        "source_state_sha256": config["source_state_sha256"],
        "source_slurm_job_id": "39065",
        "source_summary_status": "stopped_at_rpt_failure",
        "source_case": "base",
        "source_cycle": 100,
        "full_rpt_protocol_complete": False,
        "source_batch_index": 0,
    }
    if any(reference_checkpoint.get(key) != value for key, value in checkpoint_fields.items()):
        raise ValueError("nonlinear probe 39150 manifest does not bind the accepted source batch 0")
    reference_input_sha = reference_manifest.get("input_sha256", {})
    if any(reference_input_sha.get(key) != config[f"{key}_sha256"] for key in INPUTS):
        raise ValueError("nonlinear probe 39150 manifest differs from the seven source inputs")
    effective = reference_manifest.get("effective_solver", {})
    reference_solver = effective.get("effective_options")
    if (effective.get("kind") != "IDAKLUSolver"
            or not isinstance(reference_solver, dict)
            or len(reference_solver) != 36
            or effective.get("versions") != IDAKLU_VERSIONS
            or effective.get("rtol") != loaded["base_pilot_config"]["solver"].get("rtol")
            or effective.get("atol") != loaded["base_pilot_config"]["solver"].get("atol")
            or effective.get("root_method_class") != "CasadiAlgebraicSolver"
            or effective.get("root_tol") != 1e-6
            or reference_solver.get("nonlinear_convergence_coefficient")
                != NONLINEAR_REFERENCE_COEFFICIENT
            or reference_solver.get("nonlinear_convergence_coefficient_ic")
                != NONLINEAR_REFERENCE_IC_COEFFICIENT):
        raise ValueError("nonlinear probe reference IDAKLU options, tolerances, or root method differ")
    casadi_reference = effective.get("reference_casadi_solver", {})
    base_solver = loaded["base_pilot_config"].get("solver", {})
    mesh = base_solver.get("var_pts")
    if (casadi_reference.get("rtol") != base_solver.get("rtol")
            or casadi_reference.get("atol") != base_solver.get("atol")
            or casadi_reference.get("max_step_duration") != base_solver.get("max_step_duration")
            or casadi_reference.get("var_pts") != mesh):
        raise ValueError("nonlinear probe reference tolerances or mesh differ from the source config")

    terminal = loaded["reference_terminal_audit"]
    counts = terminal.get("counts", {})
    failure = terminal.get("failure", {})
    if (terminal.get("slurm", {}).get("job_id") != "39150"
            or terminal.get("slurm", {}).get("state") != "FAILED"
            or terminal.get("budget_closed") is not True
            or terminal.get("unused_steps_reusable") is not False
            or terminal.get("termination_kind") != "solver_error"
            or counts.get("rpt_batch_attempts") != 1
            or counts.get("rpt_step_attempts") != 2
            or counts.get("rpt_protocol_attempts") != 0
            or counts.get("m_cycle_attempts") != 0
            or counts.get("accepted_batches") != 0
            or counts.get("retry_or_replacement_attempts") != 0
            or failure.get("type") != "SolverError"
            or "IDA_CONV_FAIL" not in failure.get("message", "")
            or terminal.get("accepted_native_state_available") is not False
            or terminal.get("full_rpt_protocol_complete") is not False
            or terminal.get("artifacts", {}).get("source_manifest.json", {}).get("sha256")
                != config["reference_idaklu_manifest_sha256"]):
        raise ValueError("nonlinear probe reference audit is not the closed 39150 failure")

    static = loaded["static_equation_audit"]
    static_counts = static.get("counts", {})
    reconstruction = static.get("state_reconstruction", {})
    native = terminal.get("native_failure_snapshot", {})
    if (static.get("kind") != "cell_1_saved_native_static_equation_audit_terminal"
            or static.get("slurm", {}).get("job_id") != "39153"
            or static.get("slurm", {}).get("state") != "COMPLETED"
            or static.get("budget_closed") is not True
            or static.get("unused_budget_reusable") is not False
            or static_counts.get("state_audit_attempts") != 1
            or static_counts.get("ode_solves") != 0
            or static_counts.get("algebraic_solves") != 0
            or static_counts.get("consistent_initialisation_solves") != 0
            or static_counts.get("rpt_batch_attempts") != 0
            or static_counts.get("m_cycle_attempts") != 0
            or static_counts.get("retries") != 0
            or reconstruction.get("selected_step_number") != 2
            or reconstruction.get("original_batch_steps_reconstructed") != 4
            or reconstruction.get("metadata_equality_gate_passed") is not True
            or reconstruction.get("native_checkpoint_loaded") is not False
            or reconstruction.get("integrator_called") is not False
            or reconstruction.get("consistent_initialisation_solved") is not False
            or abs(reconstruction.get("step_start_time_s", float("inf"))
                - native.get("returned_first_time_s", float("-inf"))) > 1e-9
            or static.get("full_rpt_protocol_complete") is not False
            or static.get("source_matched") is not False
            or static.get("parameter_truth_available") is not False
            or static.get("verdict_emitted") is not False):
        raise ValueError("nonlinear probe static reference audit is not a closed no-solver audit")


def _validate_idaklu_derivative_context_evidence(loaded):
    native_audit = loaded["reference_idaklu_terminal_audit"]
    native_counts = native_audit.get("counts", {})
    native = native_audit.get("native_failure_snapshot", {})
    failure = native_audit.get("failure", {})
    if (
        native_audit.get("kind") != "cell_1_native_idaklu_failure_observation_terminal_audit"
        or native_audit.get("slurm", {}).get("job_id") != "39150"
        or native_audit.get("slurm", {}).get("state") != "FAILED"
        or native_audit.get("termination_kind") != "solver_error"
        or native_audit.get("budget_closed") is not True
        or native_audit.get("unused_steps_reusable") is not False
        or native_counts.get("rpt_batch_attempts") != 1
        or native_counts.get("rpt_step_attempts") != 2
        or native_counts.get("rpt_protocol_attempts") != 0
        or native_counts.get("m_cycle_attempts") != 0
        or native_counts.get("accepted_batches") != 0
        or native_counts.get("retry_or_replacement_attempts") != 0
        or failure.get("type") != "SolverError"
        or "IDA_CONV_FAIL" not in failure.get("message", "")
        or native.get("status") != "captured"
        or native.get("state_count") != 185
        or native.get("returned_y_elements") != 559039845
        or native.get("returned_yp_elements") != 559039845
        or native.get("full_native_arrays_saved") is not False
        or native.get("native_samples_equal_exact_failure_state_proven") is not False
    ):
        raise ValueError("derivative context reference is not the closed 39150 native failure")

    expression_audit = loaded["reference_expression_terminal_audit"]
    expression_counts = expression_audit.get("counts", {})
    qualifications = expression_audit.get("qualifications", {})
    results = expression_audit.get("results", {})
    if (
        expression_audit.get("kind") != "cell_1_saved_native_expression_precision_terminal_audit"
        or expression_audit.get("slurm", {}).get("job_id") != "39155"
        or expression_audit.get("slurm", {}).get("state") != "COMPLETED"
        or expression_audit.get("budget_closed") is not True
        or expression_audit.get("unused_budget_reusable") is not False
        or expression_counts.get("reconstruction_attempts") != 1
        or expression_counts.get("state_audit_attempts") != 1
        or expression_counts.get("casadi_function_evaluations") != 1
        or any(expression_counts.get(key) != 0 for key in (
            "ode_solves", "algebraic_solves", "consistent_initialisation_solves",
            "rpt_batch_attempts", "m_cycle_attempts", "state_perturbations", "retries",
        ))
        or results.get("summary_status") != "audit_completed"
        or results.get("expression_status") != "casadi_expressions_evaluated"
        or results.get("original_static_reference_matched") is not True
        or qualifications.get("native_backend_evaluated") is not False
        or qualifications.get("native_yp_available") is not False
        or qualifications.get("ode_residual_available") is not False
        or qualifications.get("full_dae_residual_available") is not False
        or qualifications.get("root_cause_proven") is not False
        or qualifications.get("physical_acceptance_emitted") is not False
        or qualifications.get("state_modified") is not False
    ):
        raise ValueError("derivative context reference is not the closed 39155 static audit")


def _validate_ocp_probe_reference_evidence(config, loaded):
    static = loaded["reference_ocp_static_contract"]
    terminal = loaded["reference_ocp_static_terminal_audit"]
    report = loaded["reference_ocp_static_report"]
    results = terminal.get("results", {})
    mass = results.get("mass_matrix", {})
    manifest_path = (
        PROJECT_ROOT / OCP_PROBE_INPUTS["reference_ocp_static_report"]
    ).with_name("source_manifest.json")
    artifacts = terminal.get("artifacts", {})
    manifest_sha = artifacts.get("source_manifest.json", {}).get("sha256")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (static.get("purpose") != "cell_1_saved_ocp_expression_candidate_audit"
            or static.get("source_job_id") != "39263"
            or static.get("execution_approved") is not False
            or not isinstance(static.get("budget_consumed"), dict)
            or static["budget_consumed"].get("slurm_job_id") != "39264"
            or static["budget_consumed"].get("unused_budget_reusable") is not False
            or terminal.get("kind") != "cell_1_static_ocp_expression_candidate_terminal_audit"
            or terminal.get("slurm", {}).get("job_id") != "39264"
            or terminal.get("slurm", {}).get("state") != "COMPLETED"
            or terminal.get("slurm", {}).get("exit_code") != "0:0"
            or terminal.get("budget_closed") is not True
            or terminal.get("unused_budget_reusable") is not False
            or terminal.get("closed_config_sha256") != config["reference_ocp_static_contract_sha256"]
            or terminal.get("source_verification_before_budget_close", {}).get("all_match") is not True
            or not isinstance(manifest_sha, str) or _sha256(manifest_path) != manifest_sha
            or manifest.get("job_id") != "39264"
            or manifest.get("config_sha256") != terminal.get("approved_config_sha256")
            or artifacts.get("ocp_expression_candidate_audit.json", {}).get("sha256")
                != config["reference_ocp_static_report_sha256"]
            or results.get("status") != "ocp_expression_candidate_compared"
            or results.get("baseline_reference_gate", {}).get("passed") is not True
            or results.get("model_metadata_gate", {}).get("passed") is not True
            or mass.get("baseline_matches_candidate") is not True
            or mass.get("baseline_matches_reference") is not True):
        raise ValueError("OCP probe static39264 contract, terminal, or report is not qualified")
    if (report.get("schema") != "joule_mj1_failure_ocp_candidate_audit.v1"
            or report.get("status") != "ocp_expression_candidate_compared"
            or report.get("source_job_id") != "39263"
            or report.get("candidate_model_scope_verified") is not False
            or report.get("candidate_failure_state_equivalence_established") is not False
            or report.get("candidate_ocp_source_sha256") != static.get("candidate_ocp_source_sha256")
            or report.get("reference_returned_residuals_sha256")
                != static.get("reference_returned_residuals_sha256")
            or report.get("constant_ocp_evaluation") != OCP_PROBE_POLICY["constant_ocp_evaluation"]
            or report.get("state_dependent_ocp_evaluation")
                != OCP_PROBE_POLICY["state_dependent_ocp_evaluation"]
            or report.get("source_matched") is not False
            or report.get("parameter_truth_available") is not False
            or report.get("verdict_emitted") is not False):
        raise ValueError("OCP probe static report scope differs")
    sources = manifest.get("audit_source_sha256", {})
    if (sources.get("src/degradation/joule_mj1_ocp_expression.py")
            != static.get("candidate_ocp_source_sha256")
            or _sha256(PROJECT_ROOT / "src/degradation/joule_mj1_ocp_expression.py")
                != static.get("candidate_ocp_source_sha256")
            or sources.get("scripts/joule_mj1_7d_failure_equations.py")
                != _sha256(PROJECT_ROOT / "scripts/joule_mj1_7d_failure_equations.py")):
        raise ValueError("OCP probe candidate factory differs from the completed static comparison")
    loaded["reference_ocp_static_source_manifest"] = manifest


def _make_solver(pybamm, config, base, versions=None, reference_manifest=None):
    if config["purpose"] == NONLINEAR_PROBE_PURPOSE:
        return _make_nonlinear_probe_solver(pybamm, config, base, versions, reference_manifest)
    if config["purpose"] not in IDAKLU_PURPOSES:
        return pybamm.CasadiSolver(mode="safe", rtol=base["solver"]["rtol"],
            atol=base["solver"]["atol"], max_step_decrease_count=5), None
    if versions is None:
        raise ValueError("IDAKLU comparison requires a prevalidated runtime version record")
    _validate_runtime_versions(versions)
    reference_solver = base.get("solver")
    if (not isinstance(reference_solver, dict)
            or reference_solver.get("kind") != "CasadiSolver"
            or reference_solver.get("mode") != "safe"):
        raise ValueError("IDAKLU comparison requires the SHA-bound Casadi safe base solver")
    solver_contract = config["effective_solver"]
    solver = pybamm.IDAKLUSolver(rtol=reference_solver["rtol"], atol=reference_solver["atol"])
    if type(solver).__name__ != "IDAKLUSolver":
        raise TypeError("IDAKLU constructor returned an unexpected solver class")
    effective_options = json.loads(json.dumps(solver.options, allow_nan=False))
    if not _strict_json_equal(effective_options, solver_contract["effective_options"]):
        raise ValueError("installed IDAKLU effective options differ from the frozen JSON contract")
    if (type(solver.rtol) not in (float, int) or solver.rtol != reference_solver["rtol"]
            or type(solver.atol) not in (float, int) or solver.atol != reference_solver["atol"]):
        raise ValueError("IDAKLU constructor changed the SHA-bound base tolerances")
    root_method_class = type(solver.root_method).__name__
    casadi_reference = dict(reference_solver)
    casadi_reference["max_step_decrease_count_reference_only"] = config[
        "reference_casadi_max_step_decrease_count"]
    provenance = {
        "kind": "IDAKLUSolver",
        "rtol": float(solver.rtol),
        "atol": float(solver.atol),
        "effective_options": effective_options,
        "root_method_class": root_method_class,
        "root_tol": float(solver.root_tol),
        "versions": versions,
        "reference_casadi_solver": casadi_reference,
        "method_differences": IDAKLU_METHOD_DIFFERENCES,
        "casadi_max_step_decrease_count_applied": False,
    }
    return solver, provenance


def _make_nonlinear_probe_solver(pybamm, config, base, versions, reference_manifest):
    if not _strict_json_equal(config.get("proposed_option_override"), NONLINEAR_PROBE_OVERRIDE):
        raise ValueError("nonlinear probe solver only accepts the registered 0.9 override")
    if versions is None or reference_manifest is None:
        raise ValueError("nonlinear probe requires prevalidated versions and a bound reference manifest")
    _validate_runtime_versions(versions)
    effective = reference_manifest.get("effective_solver", {})
    reference_options = effective.get("effective_options")
    base_solver = base.get("solver")
    if (not isinstance(base_solver, dict)
            or base_solver.get("kind") != "CasadiSolver"
            or base_solver.get("mode") != "safe"
            or not isinstance(reference_options, dict)
            or len(reference_options) != 36):
        raise ValueError("nonlinear probe requires the fixed SHA-bound source solver")
    if (effective.get("rtol") != base_solver.get("rtol")
            or effective.get("atol") != base_solver.get("atol")
            or effective.get("versions") != IDAKLU_VERSIONS
            or effective.get("root_method_class") != "CasadiAlgebraicSolver"
            or effective.get("root_tol") != 1e-6
            or reference_options.get("nonlinear_convergence_coefficient")
                != NONLINEAR_REFERENCE_COEFFICIENT
            or reference_options.get("nonlinear_convergence_coefficient_ic")
                != NONLINEAR_REFERENCE_IC_COEFFICIENT):
        raise ValueError("nonlinear probe reference IDAKLU options or root contract differs")
    casadi_reference = effective.get("reference_casadi_solver", {})
    if (casadi_reference.get("var_pts") != base_solver.get("var_pts")
            or casadi_reference.get("max_step_duration") != base_solver.get("max_step_duration")):
        raise ValueError("nonlinear probe must preserve the SHA-bound mesh and step duration")

    kwargs = {"rtol": base_solver["rtol"], "atol": base_solver["atol"]}
    reference_solver = pybamm.IDAKLUSolver(**kwargs)
    if type(reference_solver).__name__ != "IDAKLUSolver":
        raise TypeError("empty IDAKLU constructor returned an unexpected solver class")
    default_options = json.loads(json.dumps(reference_solver.options, allow_nan=False))
    if not _strict_json_equal(default_options, reference_options):
        raise ValueError("installed empty IDAKLU defaults differ from the SHA-bound 36 reference options")
    if (reference_solver.rtol != effective["rtol"] or reference_solver.atol != effective["atol"]
            or type(reference_solver.root_method).__name__ != effective["root_method_class"]
            or reference_solver.root_tol != effective["root_tol"]):
        raise ValueError("installed empty IDAKLU tolerances or root method differ from the reference")

    effective_options = dict(reference_options)
    effective_options.update(config["proposed_option_override"])
    changed = [key for key in reference_options
        if not _strict_json_equal(reference_options[key], effective_options.get(key))]
    if changed != ["nonlinear_convergence_coefficient"]:
        raise ValueError("nonlinear probe effective options must differ by the one registered coefficient")
    solver = pybamm.IDAKLUSolver(**kwargs, options=dict(config["proposed_option_override"]))
    if type(solver).__name__ != "IDAKLUSolver":
        raise TypeError("nonlinear probe constructor returned an unexpected solver class")
    actual_options = json.loads(json.dumps(solver.options, allow_nan=False))
    if not _strict_json_equal(actual_options, effective_options):
        raise ValueError("installed nonlinear probe options differ from the single registered override")
    if (solver.rtol != effective["rtol"] or solver.atol != effective["atol"]
            or type(solver.root_method).__name__ != effective["root_method_class"]
            or solver.root_tol != effective["root_tol"]):
        raise ValueError("nonlinear probe changed reference tolerances or root method")
    return solver, {
        "kind": "IDAKLUSolver",
        "rtol": float(solver.rtol),
        "atol": float(solver.atol),
        "effective_options": actual_options,
        "root_method_class": type(solver.root_method).__name__,
        "root_tol": float(solver.root_tol),
        "versions": versions,
        "reference_casadi_solver": casadi_reference,
        "reference_idaklu_manifest_sha256": config["reference_idaklu_manifest_sha256"],
        "reference_effective_options_sha256": _json_sha256(reference_options),
        "reference_options_match_empty_constructor_defaults": True,
        "changed_options": {
            "nonlinear_convergence_coefficient": {
                "reference": reference_options["nonlinear_convergence_coefficient"],
                "effective": actual_options["nonlinear_convergence_coefficient"],
            },
        },
        "preserved_option_count": len(reference_options) - 1,
        "nonlinear_convergence_coefficient_scope": "all_steps_including_first_CC",
        "initial_condition_nonlinear_convergence_coefficient": actual_options[
            "nonlinear_convergence_coefficient_ic"],
        "method_differences": NONLINEAR_PROBE_METHOD_DIFFERENCES,
        "accuracy_equivalence_claimed": False,
        "accuracy_qualification": "The nonlinear correction threshold changes; adaptive trajectory and numerical error allocation may change, so passing is not accuracy equivalence or a root-cause verdict.",
    }


def _json_sha256(value):
    import hashlib

    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _load_inputs(config):
    loaded = {}
    if config.get("purpose") == NONLINEAR_PROBE_PURPOSE:
        inputs = _nonlinear_probe_input_paths()
    elif config.get("purpose") in IDAKLU_PURPOSES:
        inputs = _idaklu_input_paths(config)
    else:
        inputs = {**INPUTS, **CONTEXT_INPUTS} if config.get("purpose") == CONTEXT_PURPOSE else INPUTS
    for key, relative in inputs.items():
        path = PROJECT_ROOT / relative
        if _sha256(path) != config.get(f"{key}_sha256"):
            raise ValueError(f"RPT diagnostic input SHA differs: {key}")
        if key != "source_state":
            loaded[key] = json.loads(path.read_text(encoding="utf-8"))
    if loaded["source_summary"].get("status") != "stopped_at_rpt_failure":
        raise ValueError("RPT diagnostic requires the specified terminal source")
    if config.get("purpose") == NONLINEAR_PROBE_PURPOSE:
        _validate_nonlinear_probe_inputs(config, loaded)
    elif config.get("purpose") in IDAKLU_PURPOSES:
        audit = loaded["terminal_audit"]
        runtime = loaded["runtime_diagnostic"]
        counts = audit.get("counts", {})
        if (audit.get("termination_kind") != "operator_stop"
                or audit.get("budget_closed") is not True
                or audit.get("unused_steps_reusable") is not False
                or audit.get("slurm", {}).get("job_id") != "39147"
                or not audit.get("slurm", {}).get("state", "").startswith("CANCELLED")
                or audit.get("raw_summary_status") != "rpt_batch_running"
                or audit.get("raw_summary_retained_unmodified") is not True
                or counts.get("rpt_batch_attempts") != 1
                or counts.get("full_rpt_protocol_attempts") != 0
                or counts.get("m_cycle_attempts") != 0
                or counts.get("accepted_batches") != 0
                or counts.get("retry_or_replacement_attempts") != 0):
            raise ValueError("IDAKLU comparison requires the closed 39147 terminal audit")
        audit_runtime_sha = audit.get("artifacts", {}).get("runtime_diagnostic.json", {}).get("sha256")
        if audit_runtime_sha != config.get("runtime_diagnostic_sha256"):
            raise ValueError("39147 terminal audit does not bind the configured runtime diagnostic")
        runtime_counts = runtime.get("numeric_attempts_at_observation", {})
        if (runtime.get("job_id") != "39147"
                or runtime_counts.get("rpt_batches") != 1
                or runtime_counts.get("full_rpt_protocols") != 0
                or runtime_counts.get("m_cycles") != 0
                or runtime_counts.get("accepted_batch_or_native_state") is not False):
            raise ValueError("IDAKLU comparison runtime diagnostic differs from the bound job snapshot")
        if config["purpose"] in (
            IDAKLU_CONTEXT_PURPOSE, IDAKLU_DERIVATIVE_CONTEXT_PURPOSE, OCP_PROBE_PURPOSE,
        ):
            previous = loaded["previous_idaklu_terminal_audit"]
            summary = loaded["previous_idaklu_summary"]
            if (previous.get("slurm", {}).get("job_id") != "39149"
                    or previous.get("slurm", {}).get("state") != "FAILED"
                    or previous.get("budget_closed") is not True
                    or previous.get("termination_kind") != "solver_error"
                    or previous.get("counts", {}).get("accepted_batches") != 0
                    or "IDA_CONV_FAIL" not in previous.get("failure", {}).get("message", "")
                    or summary.get("status") != "stopped_at_rpt_batch_failure"
                    or summary.get("rpt_batch_attempts") != 1
                    or summary.get("rpt_step_attempts") != 2
                    or summary.get("rpt_protocol_attempts") != 0
                    or summary.get("m_cycle_attempts") != 0
                    or previous.get("artifacts", {}).get("summary.json", {}).get("sha256")
                        != config["previous_idaklu_summary_sha256"]):
                raise ValueError("IDAKLU failure context requires the closed 39149 failure evidence")
        if config["purpose"] in (IDAKLU_DERIVATIVE_CONTEXT_PURPOSE, OCP_PROBE_PURPOSE):
            _validate_idaklu_derivative_context_evidence(loaded)
        if config["purpose"] == OCP_PROBE_PURPOSE:
            _validate_ocp_probe_reference_evidence(config, loaded)
    elif config.get("purpose") == CONTEXT_PURPOSE:
        if loaded["previous_diagnostic_summary"].get("status") != "stopped_at_rpt_batch_failure":
            raise ValueError("failure-context diagnostic requires the specified terminal diagnostic")
    load_nominal_rpt_method_contract(PROJECT_ROOT / INPUTS["method_contract"])
    result = (loaded["base_pilot_config"], loaded["accessible_domain_contract"])
    if config.get("purpose") == NONLINEAR_PROBE_PURPOSE:
        return (*result, loaded["reference_idaklu_manifest"])
    if config.get("purpose") == OCP_PROBE_PURPOSE:
        return (*result, {key: loaded[key] for key in (
            "reference_ocp_static_contract", "reference_ocp_static_report",
            "reference_ocp_static_terminal_audit", "reference_ocp_static_source_manifest",
        )})
    return result


def _native_error_test_config(path):
    contract = json.loads(path.read_text(encoding="utf-8"))
    capture = contract.get("rpt_capture")
    if contract.get("purpose") != "cell_1_native_error_test_observer_build" or not isinstance(capture, dict):
        raise ValueError("native error-test capture requires the observer contract")
    if type(capture.get("execution_approved")) is not bool:
        raise ValueError("native error-test execution_approved must be a boolean")
    if capture["execution_approved"] is not True:
        raise ValueError("native error-test execution_approved requires separate authorization")
    if capture.get("budget_consumed") is not False:
        raise ValueError("native error-test budget is consumed")
    authorization = capture.get("authorization")
    if (not isinstance(authorization, dict)
            or type(authorization.get("source")) is not str or not authorization["source"].strip()
            or type(authorization.get("scope")) is not str or not authorization["scope"].strip()):
        raise ValueError("native error-test requires a separate human authorization")
    return _native_error_test_inputs(contract)


def _native_error_test_inputs(contract):
    capture = contract.get("rpt_capture")
    if isinstance(capture, dict):
        for key, relative in (
            ("diagnostic_source_sha256", Path(__file__).resolve()),
            ("slurm_source_sha256", PROJECT_ROOT / "slurm/joule_mj1_7d_rpt_diagnostic.sbatch"),
        ):
            digest = capture.get(key)
            if type(digest) is not str or len(digest) != 64 or _sha256(relative) != digest:
                raise ValueError(f"native error-test source SHA differs: {key}")
    base, capture, evidence, import_check = _load_native_error_test_static_inputs(contract)
    effective = dict(base)
    effective.update(
        execution_approved=capture.get("execution_approved"),
        execution_authorization=capture.get("authorization"),
        budget_consumed=capture.get("budget_consumed"),
    )
    _validate_contract(effective)
    return effective, capture, evidence, import_check


def _load_native_error_test_static_inputs(contract):
    """Read-only verification of the closed 39302 base observer artifacts."""
    capture = contract.get("rpt_capture")
    if contract.get("purpose") != "cell_1_native_error_test_observer_build" or not isinstance(capture, dict):
        raise ValueError("native error-test observer contract is missing")
    fixed = {
        "purpose": IDAKLU_NATIVE_ERROR_TEST_PURPOSE,
        "base_derivative_context_contract": NATIVE_ERROR_TEST_BASE_CONFIG,
        "resource_scope": {
            "partition": "CPUcompute", "cpus_per_task": 4,
            "job_time_limit": "24:00:00", "requeue": False,
        },
        "native_build_root": (
            "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
            "dfn_expression_audit/ocp_candidate/rpt_probe/native_build/39302"
        ),
        "patch": "src/degradation/joule_mj1_idas_error_test.patch",
        "wheel_binary_equivalence_verified": False,
        "execution_node": "c10",
    }
    for key, value in fixed.items():
        if capture.get(key) != value:
            raise ValueError(f"native error-test rpt_capture {key} differs from the registered scope")
    if contract.get("patch") != capture["patch"] or contract.get("patch_sha256") != capture["patch_sha256"]:
        raise ValueError("native error-test patch binding differs")
    if capture.get("source_commits") != contract.get("source_commits"):
        raise ValueError("native error-test source commits differ from the observer contract")
    if capture.get("symbol_localization_policy") != contract.get("symbol_localization", {}).get("policy"):
        raise ValueError("native error-test symbol policy differs from the observer contract")
    if contract.get("observer", {}).get("opt_in_environment") != {
        "PYBAMMSOLVERS_CAPTURE_IDAS_ERROR_TEST": "1",
    }:
        raise ValueError("native error-test observer environment differs")
    if (contract.get("budget_consumed", {}).get("slurm_job_id") != "39302"
            or contract["budget_consumed"].get("state") != "COMPLETED"
            or contract["budget_consumed"].get("unused_budget_reusable") is not False):
        raise ValueError("native error-test requires the closed successful 39302 build")

    base_path = PROJECT_ROOT / capture["base_derivative_context_contract"]
    if _sha256(base_path) != capture["base_derivative_context_contract_sha256"]:
        raise ValueError("native error-test derivative-context contract SHA differs")
    base = json.loads(base_path.read_text(encoding="utf-8"))
    if (base.get("purpose") != IDAKLU_DERIVATIVE_CONTEXT_PURPOSE
            or base.get("execution_approved") is not False
            or base.get("budget_consumed", {}).get("slurm_job_id") != "39262"
            or base.get("budget_consumed", {}).get("unused_steps_reusable") is not False):
        raise ValueError("native error-test base must remain the closed 39262 derivative-context contract")

    for key in ("build_manifest", "export_audit", "import_check", "terminal_audit"):
        expected_path = f"{capture['native_build_root']}/{key}.json"
        if capture.get(key) != expected_path:
            raise ValueError(f"native error-test {key} path differs")
        if _sha256(PROJECT_ROOT / capture[key]) != capture[f"{key}_sha256"]:
            raise ValueError(f"native error-test {key} SHA differs")
    if _sha256(PROJECT_ROOT / capture["patch"]) != capture["patch_sha256"]:
        raise ValueError("native error-test patch SHA differs")
    build_root = PROJECT_ROOT / capture["native_build_root"]
    manifest = json.loads((PROJECT_ROOT / capture["build_manifest"]).read_text(encoding="utf-8"))
    export = json.loads((PROJECT_ROOT / capture["export_audit"]).read_text(encoding="utf-8"))
    import_check = json.loads((PROJECT_ROOT / capture["import_check"]).read_text(encoding="utf-8"))
    terminal = json.loads((PROJECT_ROOT / capture["terminal_audit"]).read_text(encoding="utf-8"))
    symbol = manifest.get("symbol_localization", {})
    if manifest.get("extension", {}).get("sha256") != capture["extension_sha256"]:
        raise ValueError("native error-test extension SHA differs from the build manifest")
    if (manifest.get("status") != "built_and_property_checked"
            or manifest.get("slurm", {}).get("job_id") != "39302"
            or manifest.get("source_commits") != contract["source_commits"]
            or manifest.get("patch_sha256") != capture["patch_sha256"]
            or manifest.get("extension") != {"path": capture["extension"],
                "sha256": capture["extension_sha256"]}
            or symbol.get("policy") != capture["symbol_localization_policy"]
            or symbol.get("export_audit_sha256") != capture["export_audit_sha256"]
            or symbol.get("import_check_sha256") != capture["import_check_sha256"]):
        raise ValueError("native error-test build manifest differs from the closed 39302 candidate")
    if (export.get("policy") != capture["symbol_localization_policy"]
            or export.get("static_export_check", {}).get("accepted") is not True):
        raise ValueError("native error-test static export audit differs")
    if (import_check.get("status") != "import_property_verified"
            or import_check.get("extension_import_verified") is not True
            or import_check.get("returncode") != 0):
        raise ValueError("native error-test import check differs from 39302")
    if (terminal.get("slurm_job_id") != "39302"
            or terminal.get("budget_closed") is not True
            or terminal.get("unused_budget_reusable") is not False
            or terminal.get("extension") != manifest.get("extension")):
        raise ValueError("native error-test terminal audit differs from closed 39302")

    package_files = capture["package_files_sha256"]
    if set(package_files) != {
        "python/pybammsolvers/__init__.py", "python/pybammsolvers/version.py",
    }:
        raise ValueError("native error-test private Python package file list differs")
    runtime_files = []
    for relative, expected_sha in {
        **package_files, capture["extension"]: capture["extension_sha256"],
    }.items():
        target = (build_root / relative).resolve()
        if not target.is_relative_to(build_root.resolve()) or _sha256(target) != expected_sha:
            raise ValueError(f"native error-test private artifact SHA differs: {relative}")
        runtime_files.append({"path": relative, "sha256": expected_sha})
    dependencies = _native_error_test_dependencies(manifest, capture)
    runtime_cpp = capture["runtime_cpp"]
    if _sha256(Path(runtime_cpp["path"])) != runtime_cpp["sha256"]:
        raise ValueError("native error-test pp C++ runtime SHA differs")
    evidence = {
        "purpose": capture["purpose"],
        "base_derivative_context_contract": capture["base_derivative_context_contract"],
        "base_derivative_context_contract_sha256": capture["base_derivative_context_contract_sha256"],
        "build_manifest": capture["build_manifest"],
        "build_manifest_sha256": capture["build_manifest_sha256"],
        "export_audit": capture["export_audit"],
        "export_audit_sha256": capture["export_audit_sha256"],
        "import_check": capture["import_check"],
        "import_check_sha256": capture["import_check_sha256"],
        "terminal_audit": capture["terminal_audit"],
        "terminal_audit_sha256": capture["terminal_audit_sha256"],
        "symbol_localization_policy": capture["symbol_localization_policy"],
        "files": runtime_files,
        "dependency_libraries_from_ldd_not_runtime_mapping": dependencies,
        "execution_node": capture["execution_node"],
        "runtime_cpp": runtime_cpp,
        "wheel_binary_equivalence_verified": False,
        "method": "original OCP, original nonlinear_convergence_coefficient=0.33, frozen 36 IDAKLU options",
    }
    return base, capture, evidence, import_check


def _native_error_test_dependencies(manifest, capture):
    """Retain build identities while checking the approved node's C++ library."""
    cpp = capture["system_cpp_dependency"]
    dependencies = []
    for reference in manifest["dependency_libraries"]:
        entry = reference
        if reference["path"] == cpp["build_path"]:
            if reference["sha256"] != cpp["build_sha256"]:
                raise ValueError("native error-test build C++ dependency differs")
            entry = {"path": cpp["path"], "sha256": cpp["sha256"]}
        dep = Path(entry["path"]).resolve()
        if not dep.is_file() or _sha256(dep) != entry["sha256"]:
            raise ValueError(f"native error-test dependency SHA differs: {entry['path']}")
        row = {"path": str(dep), "sha256": entry["sha256"]}
        if entry is not reference:
            row["build_reference"] = reference
        dependencies.append(row)
    return dependencies


def _native_error_test_environment(capture, import_check, *, corrected_trial_path=None):
    expected_python = import_check.get("python_executable")
    if Path(sys.executable).resolve() != Path(expected_python).resolve():
        raise ValueError("native error-test requires the Python executable bound by 39302")
    recorded = import_check.get("environment", {})
    ld_library_path = recorded.get("LD_LIBRARY_PATH")
    if not isinstance(ld_library_path, str) or not ld_library_path:
        raise ValueError("native error-test import report has no frozen LD_LIBRARY_PATH")
    env = os.environ.copy()
    env.pop("LD_DEBUG", None)
    env.pop(CORRECTED_TRIAL_PATH_ENV, None)
    env.update(
        LD_LIBRARY_PATH=ld_library_path,
        PYTHONPATH=os.pathsep.join((
            str((PROJECT_ROOT / capture["native_build_root"] / "python").resolve()),
            str((PROJECT_ROOT / "src").resolve()), str(PROJECT_ROOT.resolve()),
        )),
        PYTHONDONTWRITEBYTECODE="1",
        PYBAMMSOLVERS_CAPTURE_IDAS_ERROR_TEST="1",
        **{NATIVE_ERROR_TEST_REEXEC_ENV: capture["build_manifest_sha256"]},
    )
    if corrected_trial_path is not None:
        trial_path = Path(corrected_trial_path).resolve()
        env[CORRECTED_TRIAL_PATH_ENV] = str(trial_path)
    return env


def _activate_native_error_test_runtime(capture, import_check, argv, *, corrected_trial_path=None):
    env = _native_error_test_environment(
        capture, import_check, corrected_trial_path=corrected_trial_path)
    marker = os.environ.get(NATIVE_ERROR_TEST_REEXEC_ENV)
    if marker is None:
        command = [sys.executable, "-B", "-u", "-X", "faulthandler",
            str(Path(__file__).resolve()), *argv]
        os.execve(sys.executable, command, env)
        raise RuntimeError("native error-test execve returned without replacing the process")
    if (marker != capture["build_manifest_sha256"]
            or os.environ.get("PYBAMMSOLVERS_CAPTURE_IDAS_ERROR_TEST") != "1"
            or os.environ.get("PYTHONDONTWRITEBYTECODE") != "1"
            or os.environ.get("LD_LIBRARY_PATH") != env["LD_LIBRARY_PATH"]
            or os.environ.get("PYTHONPATH") != env["PYTHONPATH"]
            or os.environ.get(CORRECTED_TRIAL_PATH_ENV)
                != env.get(CORRECTED_TRIAL_PATH_ENV)
            or "LD_DEBUG" in os.environ):
        raise ValueError("native error-test re-exec environment differs from the frozen candidate")
    import pybammsolvers
    expected_package = (PROJECT_ROOT / capture["native_build_root"] / "python/pybammsolvers/__init__.py").resolve()
    expected_extension = (PROJECT_ROOT / capture["native_build_root"] / capture["extension"]).resolve()
    actual_package = Path(pybammsolvers.__file__).resolve()
    actual_extension = Path(pybammsolvers.idaklu.__file__).resolve()
    if (sys.version_info[:2] != (3, 11)
            or str(pybammsolvers.__version__) != IDAKLU_VERSIONS["pybammsolvers"]
            or actual_package != expected_package or actual_extension != expected_extension
            or _sha256(actual_extension) != capture["extension_sha256"]
            or not hasattr(pybammsolvers.idaklu.solution, "error_test_snapshot")):
        raise ValueError("loaded native error-test extension differs from the verified 39302 candidate")
    cpp = capture["runtime_cpp"]
    cpp_path = Path(cpp["path"]).resolve()
    mapped_paths = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
        if "libstdc++" in line}
    if str(cpp_path) not in mapped_paths or _sha256(cpp_path) != cpp["sha256"]:
        raise ValueError("loaded native error-test C++ runtime differs from the pp library")
    return {
        "python_executable": str(Path(sys.executable).resolve()),
        "python_version": ".".join(map(str, sys.version_info[:3])),
        "package_file": str(actual_package),
        "extension_file": str(actual_extension),
        "extension_sha256": capture["extension_sha256"],
        "pybammsolvers_version": str(pybammsolvers.__version__),
        "error_test_snapshot_property": True,
        "runtime_cpp": {"path": str(cpp_path), "sha256": cpp["sha256"],
            "observed_in_proc_maps": True},
        "capture_environment": {
            key: os.environ.get(key) for key in (
                "LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE",
                "PYBAMMSOLVERS_CAPTURE_IDAS_ERROR_TEST", CORRECTED_TRIAL_PATH_ENV,
            )
        },
        "ldd_dependency_sha_scope": "build-time dependency inventory, not runtime loaded-library mapping",
    }


def _native_nls_diagnostic_config(path, build_manifest_path):
    from scripts.joule_mj1_native_error_test_build import (
        _canonical_sha256, _nonlinear_diagnostic_contract, _nonlinear_diagnostic_inputs,
    )

    contract = json.loads(path.read_text(encoding="utf-8"))
    _nonlinear_diagnostic_contract(contract)
    _nonlinear_diagnostic_inputs(contract, config_path=path)
    method = contract["nonlinear_diagnostic"]
    if build_manifest_path is None:
        raise ValueError("native NLS diagnostic requires --idas-build-manifest")
    build_manifest_path = build_manifest_path.resolve()
    built = json.loads(build_manifest_path.read_text(encoding="utf-8"))
    expected = {
        "schema_version": 1, "purpose": method["purpose"],
        "status": "static_abi_and_import_verified", "contract_sha256": _sha256(path),
        "subcontract_sha256": _canonical_sha256(method), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "base_build_manifest_sha256": method["base_build_manifest_sha256"],
        "base_rpt_capture_sha256": method["base_rpt_capture_sha256"],
        "base_terminal_audit_sha256": method["base_terminal_audit_sha256"],
    }
    _validate_fixed_fields(built, expected, "native NLS build")
    if (built.get("import_check", {}).get("verified") is not True
            or built["import_check"].get("returncode") != 0
            or built.get("static_abi_audit", {}).get("accepted") is not True
            or built.get("patches", {}).get("nonlinear_diagnostic_patch_sha256")
                != method["patch_sha256"]
            or built.get("sundials_c", {}).get("patched_sha256")
                != method["patched_sundials_c_sha256"]
            or built.get("additional_sundials_sources") != method["additional_sundials_sources"]
            or built.get("qualification", {}).get("solver_api_called") is not False):
        raise ValueError("native NLS build has not passed the approved static/import phase")
    library = built["new_idas_library"]
    library_path = Path(library["path"]).resolve()
    expected_library = build_manifest_path.parent / "prefix/lib" / method["scope"]["published_library"]
    if (library_path != expected_library.resolve()
            or _sha256(library_path) != library["sha256"]
            or library.get("soname") != "libsundials_idas.so.6"):
        raise ValueError("native NLS library path or SHA differs from the qualified build")

    # The historical budget stays closed on disk. This in-memory adapter uses
    # the fresh joint budget and retains the original physical input contract.
    effective_root = dict(contract)
    effective_root["rpt_capture"] = {
        **contract["rpt_capture"], "execution_approved": True,
        "authorization": method["authorization"], "budget_consumed": False,
        "diagnostic_source_sha256": method["diagnostic_source_sha256"],
    }
    effective, capture, evidence, old_import = _native_error_test_inputs(effective_root)
    import_check = {**old_import, "environment": {**old_import["environment"]}}
    import_check["environment"]["LD_LIBRARY_PATH"] = (
        str(library_path.parent) + os.pathsep + old_import["environment"]["LD_LIBRARY_PATH"])
    base = json.loads((PROJECT_ROOT / method["base_build_manifest"]).read_text())
    old_prefix = (PROJECT_ROOT / capture["native_build_root"] / "prefix/lib").resolve()
    reused = [str(Path(row["path"]).resolve()) for row in base["dependency_libraries"]
        if Path(row["path"]).resolve().is_relative_to(old_prefix)
        and not Path(row["path"]).name.startswith("libsundials_idas.")]
    provenance = {"purpose": method["purpose"], "build_manifest": str(build_manifest_path),
        "build_manifest_sha256": _sha256(build_manifest_path),
        "new_idas_library": {"path": str(library_path), "sha256": library["sha256"]},
        "reused_private_libraries": reused,
        "native_log": str(build_manifest_path.parent / "logs/rpt-capture.err"),
        "patch_sha256": method["patch_sha256"],
        "failed_Newton_state_claimed": False, "physical_acceptance_checked": False}
    return effective, capture, evidence, import_check, provenance


def _native_nls_runtime_mapping(provenance):
    mapped = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()}
    library = provenance["new_idas_library"]
    if library["path"] not in mapped or _sha256(Path(library["path"])) != library["sha256"]:
        raise ValueError("native NLS process did not load the qualified IDAS library")
    if any(path not in mapped for path in provenance["reused_private_libraries"]):
        raise ValueError("native NLS process did not load the reused private libraries")
    return {"new_idas_observed": True, "original_private_dependencies_observed": True,
        "new_idas_library": library,
        "reused_private_libraries": provenance["reused_private_libraries"]}


def _native_nls_failure_record(log_path, context):
    from degradation.joule_mj1_idas_nonlinear_diagnostic import read_idas_nls_failure_log

    identity = context.get("native_error_test", {})
    call, flag = identity.get("solve_call_id"), identity.get("native_terminal_flag")
    if type(call) is not int or call <= 0 or type(flag) is not int or flag >= 0:
        return {"status": "unavailable", "reason": "native_call_identity_unavailable",
            "failed_Newton_state_claimed": False, "physical_acceptance_checked": False}
    return read_idas_nls_failure_log(log_path, solve_call_id=call,
        terminal_flag=flag, model_metadata=context.get("model", {}))


def _preflight_output_dir(path):
    output = Path(path).resolve()
    if output.exists() and any(item.name != "README.md" for item in output.iterdir()):
        raise FileExistsError("RPT diagnostic output already contains run artifacts")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/joule_mj1_7d_rpt_diagnostic.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--results-root", type=Path)
    native_mode = parser.add_mutually_exclusive_group()
    native_mode.add_argument("--native-error-test", action="store_true")
    native_mode.add_argument("--native-nls-diagnostic", action="store_true")
    native_mode.add_argument("--positive-current-probe", action="store_true")
    native_mode.add_argument("--rpt-tail-failure-context", action="store_true")
    native_mode.add_argument("--rpt-tail-native-error-test", action="store_true")
    native_mode.add_argument("--rpt-tail-corrected-trial", action="store_true")
    native_mode.add_argument("--rpt-tail-stable-ocp", action="store_true")
    native_mode.add_argument("--rpt-tail-jtot-atol-probe", action="store_true")
    parser.add_argument("--idas-build-manifest", type=Path)
    parser.add_argument("--native-log", type=Path)
    args = parser.parse_args(argv)
    native_capture = None
    native_backend_evidence = None
    native_runtime = None
    nls_provenance = None
    positive_current_evidence = None
    rpt_tail_failure_context = None
    rpt_tail_failure_evidence = None
    rpt_tail_native_error_test = None
    rpt_tail_corrected_trial_capture = None
    rpt_tail_stable_ocp_probe = None
    rpt_tail_jtot_atol_probe = None
    native_idas_provenance = None
    if not args.rpt_tail_corrected_trial:
        os.environ.pop(CORRECTED_TRIAL_PATH_ENV, None)
    if args.rpt_tail_jtot_atol_probe:
        prepared = _rpt_tail_jtot_atol_probe_config(args.config)
        config = prepared["config"]
        rpt_tail_failure_context = prepared["source_context"]
        rpt_tail_failure_evidence = prepared["source_evidence"]
        rpt_tail_jtot_atol_probe = prepared["block"]
        _require_compute_job()
        if os.environ.get("SLURMD_NODENAME") != "c10":
            raise ValueError("RPT tail jtot-atol probe requires the registered c10 node")
    elif args.rpt_tail_stable_ocp:
        prepared = _rpt_tail_stable_ocp_probe_config(args.config)
        config = prepared["config"]
        rpt_tail_failure_context = prepared["source_context"]
        rpt_tail_failure_evidence = prepared["source_evidence"]
        rpt_tail_stable_ocp_probe = prepared["block"]
        _require_compute_job()
        if os.environ.get("SLURMD_NODENAME") != "c10":
            raise ValueError("RPT tail stable-OCP probe requires the registered c10 node")
    elif args.rpt_tail_native_error_test:
        prepared = _rpt_tail_native_error_test_config(args.config)
        config = prepared["config"]
        rpt_tail_failure_context = prepared["source_context"]
        rpt_tail_failure_evidence = prepared["source_evidence"]
        native_capture = prepared["capture"]
        native_backend_evidence = prepared["backend_evidence"]
        import_check = prepared["import_check"]
        native_idas_provenance = prepared["idas_provenance"]
        rpt_tail_native_error_test = prepared["block"]
        _require_compute_job()
        if os.environ.get("SLURMD_NODENAME") != native_capture["execution_node"]:
            raise ValueError("RPT tail native error-test requires the approved c10 node")
        reexec_argv = list(argv) if argv is not None else sys.argv[1:]
        native_runtime = _activate_native_error_test_runtime(
            native_capture, import_check, reexec_argv)
        native_runtime["nonlinear_idas"] = _native_nls_runtime_mapping(
            native_idas_provenance)
    elif args.rpt_tail_corrected_trial:
        prepared = _rpt_tail_corrected_trial_capture_config(args.config)
        config = prepared["config"]
        rpt_tail_failure_context = prepared["source_context"]
        rpt_tail_failure_evidence = prepared["source_evidence"]
        native_capture = prepared["capture"]
        native_backend_evidence = prepared["backend_evidence"]
        import_check = prepared["import_check"]
        native_idas_provenance = prepared["idas_provenance"]
        rpt_tail_corrected_trial_capture = prepared["block"]
        _require_compute_job()
        if os.environ.get("SLURMD_NODENAME") != native_capture["execution_node"]:
            raise ValueError("corrected-trial RPT capture requires the registered c10 node")
        output = _preflight_output_dir(args.output_dir)
        trial_path = output / "idas_corrected_trial.json"
        reexec_argv = list(argv) if argv is not None else sys.argv[1:]
        native_runtime = _activate_native_error_test_runtime(
            native_capture, import_check, reexec_argv, corrected_trial_path=trial_path)
        native_runtime["corrected_trial_idas"] = _native_nls_runtime_mapping(
            native_idas_provenance)
    elif args.rpt_tail_failure_context:
        config, rpt_tail_failure_context, rpt_tail_failure_evidence = (
            _rpt_tail_failure_context_config(args.config))
        _require_compute_job()
        if os.environ.get("SLURMD_NODENAME") != "c10":
            raise ValueError("RPT tail failure-context requires the registered c10 node")
    elif args.positive_current_probe:
        config, positive_current_evidence = _positive_current_probe_config(args.config)
        _require_compute_job()
        if os.environ.get("SLURMD_NODENAME") != "c10":
            raise ValueError("positive-current RPT probe requires the approved c10 node")
    elif args.native_error_test or args.native_nls_diagnostic:
        if args.native_nls_diagnostic:
            config, native_capture, native_backend_evidence, import_check, nls_provenance = (
                _native_nls_diagnostic_config(args.config, args.idas_build_manifest))
            if args.native_log is None or args.native_log.resolve() != Path(nls_provenance["native_log"]):
                raise ValueError("native NLS diagnostic requires its build-owned --native-log")
        else:
            config, native_capture, native_backend_evidence, import_check = _native_error_test_config(args.config)
        _require_compute_job()
        if os.environ.get("SLURMD_NODENAME") != native_capture["execution_node"]:
            raise ValueError("native error-test requires the approved c10 node")
        reexec_argv = list(argv) if argv is not None else sys.argv[1:]
        native_runtime = _activate_native_error_test_runtime(
            native_capture, import_check, reexec_argv)
        if nls_provenance:
            native_runtime["nonlinear_idas"] = _native_nls_runtime_mapping(nls_provenance)
            native_runtime["thread_environment"] = {name: os.environ.get(name) for name in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    else:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        _validate_contract(config)
    rpt_tail_source_mode = (args.rpt_tail_failure_context or args.rpt_tail_native_error_test
        or args.rpt_tail_corrected_trial or args.rpt_tail_stable_ocp
        or args.rpt_tail_jtot_atol_probe)
    if config["purpose"] == OCP_PROBE_PURPOSE:
        if config["execution_approved"] is not True:
            raise ValueError("OCP probe execution_approved requires a separate human authorization")
        config = _resolve_ocp_probe_config(config)
        _validate_idaklu_contract(config)
    is_idaklu = config["purpose"] in IDAKLU_PURPOSES or config["purpose"] == NONLINEAR_PROBE_PURPOSE
    if is_idaklu and config["execution_approved"] is not True:
        raise ValueError("IDAKLU diagnostic execution_approved requires separate human authorization")
    runtime_versions = None
    if is_idaklu:
        runtime_versions = _runtime_versions()
        _validate_runtime_versions(runtime_versions)
    loaded_inputs = _load_inputs(config)
    base, domain = loaded_inputs[:2]
    if args.rpt_tail_jtot_atol_probe:
        base_solver = base.get("solver")
        if (not isinstance(base_solver, dict)
                or type(base_solver.get("atol")) not in (float, int)
                or base_solver["atol"] != rpt_tail_jtot_atol_probe["base_atol"]
                or type(base_solver.get("rtol")) not in (float, int)
                or base_solver["rtol"] != 1e-7
                or len(config["effective_solver"]["effective_options"]) != 36):
            raise ValueError(
                "RPT tail jtot-atol probe base scalar tolerances or 36-option IDAKLU recipe differ"
            )
    reference_manifest = loaded_inputs[2] if config["purpose"] == NONLINEAR_PROBE_PURPOSE else None
    ocp_reference = loaded_inputs[2] if config["purpose"] == OCP_PROBE_PURPOSE else None
    solver = None
    solver_provenance = None
    if is_idaklu:
        import pybamm
        if pybamm.__version__ != runtime_versions["pybamm"]:
            raise ValueError("imported PyBaMM version differs from the verified package version")
        solver, solver_provenance = _make_solver(pybamm, config, base, runtime_versions,
            reference_manifest=reference_manifest)
    if not args.native_error_test:
        _require_compute_job()
    output = args.output_dir.resolve()
    if output.exists() and any(p.name != "README.md" for p in output.iterdir()):
        raise FileExistsError("RPT diagnostic output already contains run artifacts")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution_claim.json").open("x", encoding="utf-8") as handle:
        json.dump({"slurm_job_id": os.environ["SLURM_JOB_ID"], "config_sha256": _sha256(args.config)},
            handle, allow_nan=False)
    if not (output / "README.md").exists():
        (output / "README.md").write_text("# RPT单批诊断\n\n保留步骤观察、时间顺序异常、原生状态及来源；不修复或覆盖时间。\n", encoding="utf-8")
    summary = {"purpose": RPT_TAIL_JTOT_ATOL_PROBE_PURPOSE if args.rpt_tail_jtot_atol_probe else (
            RPT_TAIL_STABLE_OCP_PROBE_PURPOSE if args.rpt_tail_stable_ocp else (
            POSITIVE_CURRENT_PROBE_PURPOSE if args.positive_current_probe else (
            RPT_TAIL_CORRECTED_TRIAL_PURPOSE if args.rpt_tail_corrected_trial else (
            RPT_TAIL_NATIVE_ERROR_TEST_PURPOSE if args.rpt_tail_native_error_test else (
            RPT_TAIL_FAILURE_CONTEXT_PURPOSE if args.rpt_tail_failure_context else (
                nls_provenance["purpose"] if nls_provenance else (
                    native_capture["purpose"] if native_capture else config["purpose"]))))))),
        "status": "initializing", "rpt_batch_attempts": 0,
        "rpt_protocol_attempts": 0, "m_cycle_attempts": 0, "solver_progress": None,
        "time_validation_failure": None, "source_matched": False,
        "parameter_truth_available": False, "verdict_emitted": False,
        "full_rpt_protocol_complete": False, "next_m_cycle": None,
        "attempts": [{"case": "positive_current_candidate" if (
                args.positive_current_probe or rpt_tail_source_mode) else (
            "ocp_candidate" if config["purpose"] == OCP_PROBE_PURPOSE else "base"), "cycles": []}]}
    if is_idaklu:
        summary.update(effective_solver=solver_provenance,
            time_failure_observer={"status": "active_generic_solution_time_guard",
                "casadi_safe_frame": "not_applicable_for_idaklu"},
            budget_limits={"maximum_rpt_batch_attempts": 1, "maximum_rpt_step_attempts": 4,
                "maximum_rpt_protocol_attempts": 0, "maximum_m_cycle_attempts": 0},
            rpt_step_attempts=0)
    if native_capture:
        summary["native_error_test_capture"] = {
            "enabled": True,
            "base_derivative_context_contract": native_backend_evidence[
                "base_derivative_context_contract"],
            "base_derivative_context_contract_sha256": native_backend_evidence[
                "base_derivative_context_contract_sha256"],
            "build_manifest_sha256": native_backend_evidence["build_manifest_sha256"],
            "export_audit_sha256": native_backend_evidence["export_audit_sha256"],
            "import_check_sha256": native_backend_evidence["import_check_sha256"],
            "terminal_audit_sha256": native_backend_evidence["terminal_audit_sha256"],
            "symbol_localization_policy": native_backend_evidence["symbol_localization_policy"],
            "method": native_backend_evidence["method"],
            "runtime_loaded_files": native_runtime,
            "wheel_binary_equivalence_verified": False,
            "source_matched": False,
        }
        if args.rpt_tail_native_error_test:
            summary["native_error_test_capture"]["native_idas"] = {
                **native_backend_evidence["rpt_tail_native_error_test"],
                "runtime_loaded_files": native_runtime["nonlinear_idas"],
                "wheel_binary_equivalence_verified": False,
            }
        if args.rpt_tail_corrected_trial:
            summary["native_error_test_capture"]["corrected_trial_idas"] = {
                **native_backend_evidence["rpt_tail_corrected_trial"],
                "runtime_loaded_files": native_runtime["corrected_trial_idas"],
                "wheel_binary_equivalence_verified": False,
            }
    if nls_provenance:
        summary["native_nls_diagnostic"] = {**nls_provenance,
            "runtime_loaded_files": native_runtime, "record": {"status": "not_observed_yet"}}
    if config["purpose"] == OCP_PROBE_PURPOSE:
        summary.update(baseline_rpt_batch_attempts=0, candidate_rpt_batch_attempts=0,
            ocp_candidate_policy=OCP_PROBE_POLICY,
            candidate_model_scope_verified=False,
            consistent_initialisation="included in the one candidate batch via the frozen calc_ic=true solver option",
            source_checkpoint_scope={"job_id": "39065", "completed_cycle": 100,
                "batch_index": 0, "full_rpt_protocol_complete": False},
            reference_static_input_sha256={key: config[f"{key}_sha256"] for key in (
                "reference_ocp_static_contract", "reference_ocp_static_report",
                "reference_ocp_static_terminal_audit")})
        summary["budget_limits"].update(baseline_rpt_batch_attempts=0,
            candidate_rpt_batch_attempts=1)
    if args.positive_current_probe:
        probe = positive_current_evidence["probe_contract"]
        terminal = positive_current_evidence["reference_static_terminal_audit"]
        summary.update(
            baseline_rpt_batch_attempts=0,
            positive_current_candidate_batch_attempts=0,
            positive_current_probe={
                "candidate_model_enabled": True,
                "static_reference_job_id": terminal["slurm_job_id"],
                "static_reference_input_sha256": {
                    key: probe[f"{key}_sha256"] for key in POSITIVE_CURRENT_PROBE_STATIC_INPUTS
                },
                "source_sha256": probe["source_sha256"],
                "metal_volume_method": probe["metal_volume_method"],
                "metal_volume_method_authorization": probe["metal_volume_method_authorization"],
                "static_forward_source_sha256": positive_current_evidence[
                    "reference_static_manifest"]["audit_source_sha256"][
                        "src/degradation/joule_mj1_wetted_domain_forward.py"],
                "expected_model_state_count": {"baseline": 185, "candidate": 180},
                "expected_removed_auxiliary_states": 5,
                "expected_wrms_vector_dimension_change": True,
                "candidate_model_scope_verified": False,
                "actual_candidate_state_mapping_verified": False,
                "full_domain_equivalence_claimed": False,
                "full_rpt_protocol_complete": False,
                "next_m_cycle": None,
            },
        )
        summary["budget_limits"].update(
            baseline_rpt_batch_attempts=0,
            positive_current_candidate_batch_attempts=1,
        )
    if args.rpt_tail_failure_context:
        block = rpt_tail_failure_context
        summary["rpt_tail_failure_context"] = {
            "candidate_model_enabled": True,
            "source_run": block["source_run"],
            "source_case_name": block["source_case_name"],
            "source_completed_cycle": block["source_completed_cycle"],
            "source_batch_index": block["source_batch_index"],
            "diagnostic_batch_index": block["diagnostic_batch_index"],
            "capture_idaklu_failure_context": True,
            "snapshot_scope": block["derivative_context_scope"],
            "source_artifact_sha256": block["source_artifact_sha256"],
            "source_code_sha256": block["source_code_sha256"],
            "target_source_posterior_sha256": rpt_tail_failure_evidence[
                "source_manifest"]["posterior_sha256"],
            "target_source_observation_sha256": rpt_tail_failure_evidence[
                "source_manifest"]["observation_sha256"],
            "source_matched": False,
            "full_rpt_protocol_complete": False,
            "next_m_cycle": None,
        }
        summary["budget_limits"].update(
            baseline_rpt_batch_attempts=0,
            positive_current_candidate_batch_attempts=1,
        )
    if args.rpt_tail_jtot_atol_probe:
        summary.update(
            baseline_rpt_batch_attempts=0,
            positive_current_candidate_batch_attempts=0,
            rpt_tail_jtot_atol_probe={
                "candidate_parameter_key": rpt_tail_jtot_atol_probe[
                    "candidate_parameter_key"],
                "negative_jtot_atol_a_m2": rpt_tail_jtot_atol_probe[
                    "negative_jtot_atol_a_m2"],
                "base_atol": rpt_tail_jtot_atol_probe["base_atol"],
                "target_component": "negative electrode jtot algebraic states",
                "target_state_indices": [152, 153, 154, 155, 156],
                "expected_model_state_count": 180,
                "expected_rhs_count": 152,
                "expected_alg_count": 28,
                "expected_unchanged_atol_entries": 175,
                "source_failure_context": rpt_tail_jtot_atol_probe[
                    "source_failure_context"],
                "source_failure_context_sha256": rpt_tail_jtot_atol_probe[
                    "source_failure_context_sha256"],
                "public_39400_execution_source_sha256": rpt_tail_jtot_atol_probe[
                    "public_39400_execution_source_sha256"],
                "source_code_sha256": rpt_tail_jtot_atol_probe[
                    "source_code_sha256"],
                "source_batch_index": rpt_tail_failure_context["source_batch_index"],
                "diagnostic_batch_index": rpt_tail_failure_context[
                    "diagnostic_batch_index"],
                "negative_jtot_atol_audit": [],
                "precision_equivalence_claimed": False,
                "numerical_path_equivalence_claimed": False,
                "atol_error_weight_effect": (
                    "per-model atol enters IDAS error weights and may affect NLS/IC and LTE decisions"
                ),
                "root_and_calc_ic_options_changed": False,
                "error_control_changed": True,
                "full_rpt_protocol_complete": False,
                "next_m_cycle": None,
            },
        )
        summary["budget_limits"].update(
            baseline_rpt_batch_attempts=0,
            positive_current_candidate_batch_attempts=1,
        )
    if args.rpt_tail_native_error_test:
        block = rpt_tail_native_error_test
        source = rpt_tail_failure_context
        summary["rpt_tail_native_error_test"] = {
            "candidate_model_enabled": True,
            "source_run": source["source_run"],
            "source_case_name": source["source_case_name"],
            "source_completed_cycle": source["source_completed_cycle"],
            "source_batch_index": source["source_batch_index"],
            "diagnostic_batch_index": source["diagnostic_batch_index"],
            "capture_idaklu_failure_context": True,
            "native_idas_build_manifest_sha256": block["nls_build_manifest_sha256"],
            "native_idas_import_check_sha256": block["nls_import_check_sha256"],
            "native_idas_terminal_audit_sha256": block["nls_terminal_audit_sha256"],
            "native_idas_library": block["idas_library"],
            "public_reference_report": block["public_reference_report"],
            "public_reference_report_sha256": block["public_reference_report_sha256"],
            "public_39400_execution_source_sha256": block[
                "public_39400_execution_source_sha256"],
            "source_artifact_sha256": source["source_artifact_sha256"],
            "source_code_sha256": block["source_code_sha256"],
            "source_matched": False,
            "public_39400_failure_reproduced": False,
            "wheel_binary_equivalence_verified": False,
            "root_cause_claimed": False,
            "physical_acceptance_checked": False,
            "full_rpt_protocol_complete": False,
            "next_m_cycle": None,
        }
        summary["budget_limits"].update(
            baseline_rpt_batch_attempts=0,
            positive_current_candidate_batch_attempts=1,
        )
    if args.rpt_tail_corrected_trial:
        block = rpt_tail_corrected_trial_capture
        source = rpt_tail_failure_context
        summary["rpt_tail_corrected_trial"] = {
            "candidate_model_enabled": True,
            "source_run": source["source_run"],
            "source_case_name": source["source_case_name"],
            "source_completed_cycle": source["source_completed_cycle"],
            "source_batch_index": source["source_batch_index"],
            "diagnostic_batch_index": source["diagnostic_batch_index"],
            "capture_idaklu_failure_context": True,
            "corrected_trial_path": str((output / "idas_corrected_trial.json").resolve()),
            "corrected_trial_opt_in_environment": CORRECTED_TRIAL_PATH_ENV,
            "source_failure_context_sha256": block["source_failure_context_sha256"],
            "source_artifact_sha256": source["source_artifact_sha256"],
            "source_code_sha256": block["source_code_sha256"],
            "build_manifest_sha256": block["build_manifest_sha256"],
            "static_public_export_audit_sha256": block[
                "static_public_export_audit_sha256"],
            "terminal_audit_sha256": block["terminal_audit_sha256"],
            "idas_library": {"path": block["idas_library"],
                "sha256": block["idas_library_sha256"]},
            "private_runtime_import_verified": True,
            "wheel_binary_equivalence_verified": False,
            "failed_Newton_state_claimed": False,
            "physical_acceptance_checked": False,
            "source_matched": False,
            "full_rpt_protocol_complete": False,
            "next_m_cycle": None,
        }
        summary["budget_limits"].update(
            baseline_rpt_batch_attempts=0,
            positive_current_candidate_batch_attempts=1,
        )
    if args.rpt_tail_stable_ocp:
        block = rpt_tail_stable_ocp_probe
        source = rpt_tail_failure_context
        summary["rpt_tail_stable_ocp_probe"] = {
            "candidate_model_enabled": True,
            "source_run": source["source_run"],
            "source_case_name": source["source_case_name"],
            "source_completed_cycle": source["source_completed_cycle"],
            "source_batch_index": source["source_batch_index"],
            "diagnostic_batch_index": source["diagnostic_batch_index"],
            "constant_ocp_evaluation": block["constant_ocp_evaluation"],
            "state_dependent_ocp_evaluation": block["state_dependent_ocp_evaluation"],
            "source_failure_context_sha256": block["source_failure_context_sha256"],
            "source_code_sha256": block["source_code_sha256"],
            "public_39400_execution_source_sha256": block[
                "public_39400_execution_source_sha256"],
            "candidate_parameter_values_copied": True,
            "source_matched": False,
            "physical_acceptance_checked": False,
            "root_cause_claimed": False,
            "rpt_tail_complete": False,
            "full_rpt_protocol_complete": False,
            "next_m_cycle": None,
        }
        summary["budget_limits"].update(
            baseline_rpt_batch_attempts=0,
            positive_current_candidate_batch_attempts=1,
        )
    path = output / "summary.json"
    runner = None

    def capture_jtot_atol_audit():
        if not args.rpt_tail_jtot_atol_probe or runner is None:
            return None
        audit = getattr(runner, "negative_jtot_atol_audit", None)
        if not isinstance(audit, list):
            raise ValueError("jtot-atol candidate runner did not expose its audit list")
        json.dumps(audit, ensure_ascii=False, allow_nan=False)
        summary["rpt_tail_jtot_atol_probe"]["negative_jtot_atol_audit"] = audit
        return audit

    def publish(target, payload):
        if is_idaklu:
            json.dumps(payload, ensure_ascii=False, allow_nan=False)
        _publish(target, payload)
    def update_idaklu_manifest_counters():
        manifest_path = output / "source_manifest.json"
        if not is_idaklu or not manifest_path.exists():
            return
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["actual_budget_counters"] = {
            "rpt_batch_attempts": summary["rpt_batch_attempts"],
            "rpt_step_attempts": summary["rpt_step_attempts"],
            "rpt_protocol_attempts": summary["rpt_protocol_attempts"],
            "m_cycle_attempts": summary["m_cycle_attempts"],
        }
        if config["purpose"] == OCP_PROBE_PURPOSE:
            manifest["actual_budget_counters"].update(
                baseline_rpt_batch_attempts=0,
                candidate_rpt_batch_attempts=summary["candidate_rpt_batch_attempts"],
            )
        if args.positive_current_probe or rpt_tail_source_mode:
            manifest["actual_budget_counters"].update(
                baseline_rpt_batch_attempts=0,
                positive_current_candidate_batch_attempts=(
                    summary.get("positive_current_candidate_batch_attempts", 0)
                ),
            )
        if args.rpt_tail_jtot_atol_probe and "rpt_tail_jtot_atol_probe" in manifest:
            audit = capture_jtot_atol_audit()
            if audit is not None:
                manifest["rpt_tail_jtot_atol_probe"][
                    "negative_jtot_atol_audit"] = audit
        manifest["execution_status"] = summary["status"]
        publish(manifest_path, manifest)
    publish(path, summary)
    arrays = {}
    try:
        if not is_idaklu:
            import pybamm
        with corrected_spatial_averages():
            if rpt_tail_source_mode:
                block = rpt_tail_failure_context
                source_artifact_sha = block["source_artifact_sha256"]
                checkpoint = load_coupled_checkpoint(
                    project_root=PROJECT_ROOT,
                    source_run=block["source_run"],
                    source_summary=block["source_summary"],
                    source_manifest=block["source_manifest"],
                    source_state=block["source_state"],
                    source_summary_sha256=source_artifact_sha[block["source_summary"]],
                    source_manifest_sha256=source_artifact_sha[block["source_manifest"]],
                    source_state_sha256=source_artifact_sha[block["source_state"]],
                    case_name=block["source_case_name"],
                    completed_cycle=block["source_completed_cycle"],
                    batch_index=block["source_batch_index"],
                    amount_tolerance_mol=domain["amount_tolerance_mol"],
                )
            else:
                checkpoint_keys = ("source_run", "source_summary", "source_manifest", "source_state",
                    "source_summary_sha256", "source_manifest_sha256", "source_state_sha256")
                checkpoint = load_coupled_checkpoint(project_root=PROJECT_ROOT,
                    **{k: config[k] for k in checkpoint_keys}, case_name=config["source_case_name"],
                    completed_cycle=100, batch_index=0, amount_tolerance_mol=domain["amount_tolerance_mol"])
            if config["purpose"] == OCP_PROBE_PURPOSE:
                source = checkpoint.source_metadata
                if (source.get("source_slurm_job_id") != "39065"
                        or source.get("source_batch_index") != 0
                        or source.get("full_rpt_protocol_complete") is not False):
                    raise ValueError("OCP probe loader did not return accepted 39065 batch 0")
            if args.positive_current_probe:
                source = checkpoint.source_metadata
                if (source.get("source_slurm_job_id") != "39065"
                        or source.get("source_batch_index") != 0
                        or source.get("full_rpt_protocol_complete") is not False):
                    raise ValueError("positive-current probe loader did not return accepted 39065 batch 0")
            if rpt_tail_source_mode:
                source = checkpoint.source_metadata
                if (source.get("source_slurm_job_id") != "39394"
                        or source.get("source_case") != "positive_current_candidate"
                        or source.get("source_batch_index") != 10
                        or source.get("full_rpt_protocol_complete") is not False):
                    raise ValueError("RPT tail failure-context loader did not return accepted 39394 batch 10")
            candidate, template, bundle = _candidate(base, args.data_root, args.results_root)
            parameter_values = candidate.parameter_values
            if config["purpose"] == OCP_PROBE_PURPOSE or args.rpt_tail_stable_ocp:
                parameter_values = _candidate_ocp_parameter_values(pybamm, parameter_values)
            reference = load_cell_1_rpt_reference_voltages(data_root=args.data_root)
            diagnostic_batch_index = (rpt_tail_failure_context["diagnostic_batch_index"]
                if rpt_tail_source_mode else 1)
            if rpt_tail_source_mode:
                source_manifest = rpt_tail_failure_evidence["source_manifest"]
                if (bundle.get("posterior_sha256") != source_manifest.get("posterior_sha256")
                        or bundle.get("observation_sha256") != source_manifest.get("observation_sha256")):
                    raise ValueError("RPT tail failure-context candidate inputs differ from 39394")
            plan = nominal_rpt_batch_plan(100, reference, anchor_at_0p1c_discharge=True)
            batches = plan["batches"]
            if len(batches) <= diagnostic_batch_index:
                raise ValueError("registered RPT failure-context batch index is outside the protocol plan")
            batch = batches[diagnostic_batch_index]
            if (rpt_tail_source_mode
                    and batch.get("batch_index") != diagnostic_batch_index):
                raise ValueError("RPT failure-context plan index differs from its batch identity")
            if batch["kind"] != "pulse_point" or batch["mode_c_rate"] != .5 or len(batch["steps"]) != 4:
                raise ValueError("diagnostic batch differs from the fixed four-step scope")
            def progress(event):
                summary["solver_progress"] = {
                    **event, "rpt_cycle": 100, "batch_index": diagnostic_batch_index,
                }
                if is_idaklu and event.get("event") == "solver_step_started":
                    summary["rpt_step_attempts"] += 1
                    if summary["rpt_step_attempts"] > 4:
                        raise RuntimeError("IDAKLU diagnostic exceeded the four-step batch limit")
                    update_idaklu_manifest_counters()
                publish(path, summary)
            def time_failure(event):
                summary["time_validation_failure"] = event
                event_path = output / "time_ordering_failure.json"
                if event_path.exists():
                    raise FileExistsError("time diagnostic evidence already exists")
                publish(event_path, event)
                publish(path, summary)
            diagnostic_options = ({"capture_idaklu_failure_context": True}
                if config["purpose"] in (
                    IDAKLU_CONTEXT_PURPOSE, IDAKLU_DERIVATIVE_CONTEXT_PURPOSE, OCP_PROBE_PURPOSE,
                ) else {})
            if args.positive_current_probe or rpt_tail_source_mode:
                diagnostic_options["positive_current_candidate"] = True
            runner_options = dict(full_parameter_values=parameter_values,
                log10_7d_parameters=base["seven_d_log10"],
                solver=solver if is_idaklu else pybamm.CasadiSolver(mode="safe",
                    rtol=base["solver"]["rtol"], atol=base["solver"]["atol"],
                    max_step_decrease_count=5),
                handoff=checkpoint.handoff, max_step_duration=template.max_step_duration,
                var_pts=template.var_pts, amount_tolerance_mol=domain["amount_tolerance_mol"],
                volume_tolerance_m3=domain["volume_tolerance_m3"], progress_callback=progress,
                **diagnostic_options)
            if args.rpt_tail_jtot_atol_probe:
                runner_options["negative_jtot_atol_a_m2"] = rpt_tail_jtot_atol_probe[
                    "negative_jtot_atol_a_m2"]
            runner = JouleMj1WettedDomainForward(**runner_options)
            _write_runtime_manifest(output, args.config, reference, bundle)
            manifest_path = output / "source_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            if args.positive_current_probe:
                manifest["purpose"] = POSITIVE_CURRENT_PROBE_PURPOSE
            if rpt_tail_jtot_atol_probe:
                manifest["purpose"] = RPT_TAIL_JTOT_ATOL_PROBE_PURPOSE
            elif rpt_tail_source_mode:
                manifest["purpose"] = (RPT_TAIL_CORRECTED_TRIAL_PURPOSE
                    if args.rpt_tail_corrected_trial else (
                    RPT_TAIL_NATIVE_ERROR_TEST_PURPOSE if args.rpt_tail_native_error_test else
                    RPT_TAIL_FAILURE_CONTEXT_PURPOSE))
            if args.rpt_tail_stable_ocp:
                manifest["purpose"] = RPT_TAIL_STABLE_OCP_PROBE_PURPOSE
            rng = np.random.get_state()
            manifest.update(source_checkpoint=checkpoint.source_metadata,
                numpy_rng_state_before_batch={"algorithm": rng[0], "keys": rng[1].tolist(),
                    "position": int(rng[2]), "has_gauss": int(rng[3]), "cached_gaussian": float(rng[4])},
                numpy_rng_reset=False,
                installed_solution_sha256=_sha256(Path(pybamm.__file__).parent / "solvers/solution.py"))
            if native_capture:
                source_batch_index = rpt_tail_failure_context["source_batch_index"] \
                    if rpt_tail_source_mode else 0
                diagnostic_batch_index = rpt_tail_failure_context["diagnostic_batch_index"] \
                    if rpt_tail_source_mode else 1
                manifest["native_error_test_capture"] = {
                    **native_backend_evidence,
                    "execution_contract_sha256": _sha256(args.config),
                    "runtime_loaded_files": native_runtime,
                    "observer_environment": "PYBAMMSOLVERS_CAPTURE_IDAS_ERROR_TEST=1",
                    "runtime_dependency_mapping_verified": False,
                    "private_dependency_mapping_verified": (
                        args.rpt_tail_native_error_test or args.rpt_tail_corrected_trial),
                    "scope": {
                        "source_completed_cycle": 100,
                        "source_batch_index": source_batch_index,
                        "rpt_cycle": 100,
                        "diagnostic_batch_index": diagnostic_batch_index,
                        "maximum_rpt_batch_attempts": 1,
                        "maximum_rpt_step_attempts": 4,
                        "maximum_rpt_protocol_attempts": 0,
                        "maximum_m_cycle_attempts": 0,
                        "retry_failed_batches": False,
                        "stop_on_first_failure": True,
                    },
                }
            if nls_provenance:
                manifest["native_nls_diagnostic"] = {**nls_provenance,
                    "runtime_loaded_files": native_runtime}
            if is_idaklu:
                manifest.update(effective_solver=solver_provenance,
                    input_sha256={key: config[f"{key}_sha256"] for key in _input_paths_for_config(config)},
                    method_differences=solver_provenance["method_differences"],
                    reference_casadi_solver=solver_provenance["reference_casadi_solver"],
                    budget_counters_before_first_call={"rpt_batch_attempts": 0, "rpt_step_attempts": 0,
                        "rpt_protocol_attempts": 0, "m_cycle_attempts": 0},
                    budget_limits={"maximum_rpt_batch_attempts": 1, "maximum_rpt_step_attempts": 4,
                        "maximum_rpt_protocol_attempts": 0, "maximum_m_cycle_attempts": 0})
            if config["purpose"] == OCP_PROBE_PURPOSE:
                manifest["ocp_candidate_probe"] = {
                    "static_reference_job_id": ocp_reference[
                        "reference_ocp_static_terminal_audit"]["slurm"]["job_id"],
                    "policy": OCP_PROBE_POLICY,
                    "candidate_ocp_source_sha256": _sha256(
                        PROJECT_ROOT / "src/degradation/joule_mj1_ocp_expression.py"),
                    "candidate_factory_sha256": _sha256(
                        PROJECT_ROOT / "scripts/joule_mj1_7d_failure_equations.py"),
                    "static_reference_input_sha256": summary["reference_static_input_sha256"],
                    "baseline_rpt_batch_attempts": 0,
                    "candidate_rpt_batch_attempt_limit": 1,
                    "consistent_initialisation": summary["consistent_initialisation"],
                    "candidate_model_scope_verified": False,
                    "source_checkpoint": summary["source_checkpoint_scope"],
                }
            if args.positive_current_probe:
                manifest["positive_current_candidate_probe"] = {
                    "purpose": POSITIVE_CURRENT_PROBE_PURPOSE,
                    **summary["positive_current_probe"],
                    "execution_contract_sha256": _sha256(args.config),
                    "source_checkpoint": {
                        "job_id": "39065", "completed_cycle": 100,
                        "batch_index": 0, "full_rpt_protocol_complete": False,
                    },
                    "candidate_rpt_batch_attempt_limit": 1,
                    "maximum_rpt_step_attempts": 4,
                    "maximum_rpt_protocol_attempts": 0,
                    "maximum_m_cycle_attempts": 0,
                    "retry_failed_batches": False,
                    "stop_on_first_failure": True,
                    "consistent_initialisation": (
                        "existing variable-name/identity mapping into the candidate model; "
                        "no raw-state truncation"
                    ),
                }
            if args.rpt_tail_failure_context:
                manifest["rpt_tail_failure_context"] = {
                    **summary["rpt_tail_failure_context"],
                    "observer_recipe_contract": rpt_tail_failure_context[
                        "base_derivative_context_contract"],
                    "observer_recipe_contract_sha256": rpt_tail_failure_context[
                        "base_derivative_context_contract_sha256"],
                    "historical_solver_inputs": {
                        "purpose": config["purpose"],
                        "historical_recipe_job_id": "39262",
                        "input_sha256": {key: config[f"{key}_sha256"]
                            for key in _input_paths_for_config(config)},
                        "effective_solver": solver_provenance,
                    },
                    "target_checkpoint_source": {
                        **checkpoint.source_metadata,
                        "source_run": rpt_tail_failure_context["source_run"],
                        "source_batch_index": rpt_tail_failure_context["source_batch_index"],
                    },
                    "maximum_rpt_batch_attempts": 1,
                    "maximum_rpt_step_attempts": 4,
                    "maximum_rpt_protocol_attempts": 0,
                    "maximum_m_cycle_attempts": 0,
                    "retry_failed_batches": False,
                    "stop_on_first_failure": True,
                    "full_rpt_protocol_complete": False,
                    "next_m_cycle": None,
                }
            if args.rpt_tail_native_error_test:
                manifest["rpt_tail_native_error_test"] = {
                    **summary["rpt_tail_native_error_test"],
                    "source_failure_context_contract": rpt_tail_native_error_test[
                        "source_failure_context"],
                    "source_failure_context_sha256": rpt_tail_native_error_test[
                        "source_failure_context_sha256"],
                    "observer_recipe_contract": rpt_tail_failure_context[
                        "base_derivative_context_contract"],
                    "observer_recipe_contract_sha256": rpt_tail_failure_context[
                        "base_derivative_context_contract_sha256"],
                    "historical_solver_inputs": {
                        "purpose": config["purpose"],
                        "historical_recipe_job_id": "39262",
                        "input_sha256": {key: config[f"{key}_sha256"]
                            for key in _input_paths_for_config(config)},
                        "effective_solver": solver_provenance,
                    },
                    "target_checkpoint_source": {
                        **checkpoint.source_metadata,
                        "source_run": rpt_tail_failure_context["source_run"],
                        "source_batch_index": rpt_tail_failure_context["source_batch_index"],
                    },
                    "maximum_rpt_batch_attempts": 1,
                    "maximum_rpt_step_attempts": 4,
                    "maximum_rpt_protocol_attempts": 0,
                    "maximum_m_cycle_attempts": 0,
                    "retry_failed_batches": False,
                    "stop_on_first_failure": True,
                    "full_rpt_protocol_complete": False,
                    "next_m_cycle": None,
                }
            if args.rpt_tail_corrected_trial:
                manifest["rpt_tail_corrected_trial"] = {
                    **summary["rpt_tail_corrected_trial"],
                    "execution_contract_sha256": _sha256(args.config),
                    "source_failure_context_contract": rpt_tail_corrected_trial_capture[
                        "source_failure_context"],
                    "source_failure_context_sha256": rpt_tail_corrected_trial_capture[
                        "source_failure_context_sha256"],
                    "observer_recipe_contract": rpt_tail_failure_context[
                        "base_derivative_context_contract"],
                    "observer_recipe_contract_sha256": rpt_tail_failure_context[
                        "base_derivative_context_contract_sha256"],
                    "historical_solver_inputs": {
                        "purpose": config["purpose"],
                        "historical_recipe_job_id": "39262",
                        "input_sha256": {key: config[f"{key}_sha256"]
                            for key in _input_paths_for_config(config)},
                        "effective_solver": solver_provenance,
                    },
                    "target_checkpoint_source": {
                        **checkpoint.source_metadata,
                        "source_run": rpt_tail_failure_context["source_run"],
                        "source_batch_index": rpt_tail_failure_context["source_batch_index"],
                    },
                    "observer_build": {
                        "job_id": "39449",
                        "build_manifest": rpt_tail_corrected_trial_capture["build_manifest"],
                        "build_manifest_sha256": rpt_tail_corrected_trial_capture[
                            "build_manifest_sha256"],
                        "static_public_export_audit": rpt_tail_corrected_trial_capture[
                            "static_public_export_audit"],
                        "static_public_export_audit_sha256": rpt_tail_corrected_trial_capture[
                            "static_public_export_audit_sha256"],
                        "terminal_audit": rpt_tail_corrected_trial_capture["terminal_audit"],
                        "terminal_audit_sha256": rpt_tail_corrected_trial_capture[
                            "terminal_audit_sha256"],
                        "runtime_loaded_files": native_runtime["corrected_trial_idas"],
                        "wheel_binary_equivalence_verified": False,
                    },
                    "maximum_rpt_batch_attempts": 1,
                    "maximum_rpt_step_attempts": 4,
                    "maximum_rpt_protocol_attempts": 0,
                    "maximum_m_cycle_attempts": 0,
                    "retry_failed_batches": False,
                    "stop_on_first_failure": True,
                    "full_rpt_protocol_complete": False,
                    "next_m_cycle": None,
                }
            if args.rpt_tail_stable_ocp:
                manifest["rpt_tail_stable_ocp_probe"] = {
                    **summary["rpt_tail_stable_ocp_probe"],
                    "execution_contract_sha256": _sha256(args.config),
                    "source_failure_context_contract": rpt_tail_stable_ocp_probe[
                        "source_failure_context"],
                    "observer_recipe_contract": rpt_tail_failure_context[
                        "base_derivative_context_contract"],
                    "observer_recipe_contract_sha256": rpt_tail_failure_context[
                        "base_derivative_context_contract_sha256"],
                    "effective_solver": solver_provenance,
                    "consistent_initialisation": (
                        "existing variable-name/identity mapping into the candidate model; "
                        "no raw-state truncation"
                    ),
                    "maximum_rpt_batch_attempts": 1,
                    "maximum_rpt_step_attempts": 4,
                    "maximum_rpt_protocol_attempts": 0,
                    "maximum_m_cycle_attempts": 0,
                    "retry_failed_batches": False,
                    "stop_on_first_failure": True,
                    "full_rpt_protocol_complete": False,
                    "rpt_tail_complete": False,
                    "next_m_cycle": None,
                }
            if args.rpt_tail_jtot_atol_probe:
                manifest["rpt_tail_jtot_atol_probe"] = {
                    **summary["rpt_tail_jtot_atol_probe"],
                    "execution_contract_sha256": _sha256(args.config),
                    "method_authorization": rpt_tail_jtot_atol_probe[
                        "method_authorization"],
                    "execution_authorization": rpt_tail_jtot_atol_probe[
                        "authorization"],
                    "source_failure_context_contract": rpt_tail_jtot_atol_probe[
                        "source_failure_context"],
                    "observer_recipe_contract": rpt_tail_failure_context[
                        "base_derivative_context_contract"],
                    "observer_recipe_contract_sha256": rpt_tail_failure_context[
                        "base_derivative_context_contract_sha256"],
                    "historical_solver_inputs": {
                        "purpose": config["purpose"],
                        "historical_recipe_job_id": "39262",
                        "input_sha256": {key: config[f"{key}_sha256"]
                            for key in _input_paths_for_config(config)},
                        "effective_solver": solver_provenance,
                    },
                    "effective_solver": solver_provenance,
                    "source_checkpoint": {
                        **checkpoint.source_metadata,
                        "source_run": rpt_tail_failure_context["source_run"],
                        "source_batch_index": rpt_tail_failure_context[
                            "source_batch_index"],
                    },
                    "positive_current_candidate": True,
                    "negative_ocp_expression": "original",
                    "rtol_and_36_idaklu_options_changed": False,
                    "baseline_rpt_batch_attempts": 0,
                    "candidate_rpt_batch_attempt_limit": 1,
                    "maximum_rpt_batch_attempts": 1,
                    "maximum_rpt_step_attempts": 4,
                    "maximum_rpt_protocol_attempts": 0,
                    "maximum_m_cycle_attempts": 0,
                    "retry_failed_batches": False,
                    "stop_on_first_failure": True,
                    "full_rpt_protocol_complete": False,
                    "precision_equivalence_claimed": False,
                    "numerical_path_equivalence_claimed": False,
                    "atol_error_weight_effect": (
                        "per-model atol enters IDAS error weights and may affect NLS/IC and LTE decisions"
                    ),
                    "next_m_cycle": None,
                }
            if config["purpose"] == CONTEXT_PURPOSE:
                manifest["previous_diagnostic_evidence_sha256"] = {
                    relative: _sha256(PROJECT_ROOT / relative) for relative in CONTEXT_INPUTS.values()
                }
            manifest["runtime_sources_sha256"]["scripts/joule_mj1_7d_rpt_diagnostic.py"] = _sha256(Path(__file__))
            if is_idaklu:
                json.dumps(manifest, ensure_ascii=False, allow_nan=False)
            publish(manifest_path, manifest)
            summary.update(status="rpt_batch_running", rpt_batch_attempts=1)
            if config["purpose"] == OCP_PROBE_PURPOSE:
                summary["candidate_rpt_batch_attempts"] = 1
            if args.positive_current_probe or rpt_tail_source_mode:
                summary["positive_current_candidate_batch_attempts"] = 1
            summary["attempts"][0]["cycles"].append({"batch": batch, "status": "running"})
            update_idaklu_manifest_counters()
            publish(path, summary)
            with capture_solution_time_failure(time_failure):
                coupled = runner.run_coupled_rpt_batch(batch=batch, starting_solution=checkpoint.native_state,
                    starting_state_provenance=checkpoint.provenance, boundary=checkpoint.boundary,
                    mechanical_lam_increment_mol=checkpoint.mechanical_lam_increment_mol,
                    ec_partial_molar_volume_m3_mol=domain["ec_partial_molar_volume_m3_mol"])
            if args.rpt_tail_jtot_atol_probe:
                capture_jtot_atol_audit()
                update_idaklu_manifest_counters()
                publish(path, summary)
            solved = coupled.pop("forward")
            record = {k: asdict(v) if hasattr(v, "__dataclass_fields__") else v for k, v in coupled.items()}
            record["forward"] = _record(
                solved, f"rpt100_batch_{diagnostic_batch_index}", arrays)
            if config["purpose"] == OCP_PROBE_PURPOSE:
                record["full_rpt_protocol_complete"] = False
                record["next_m_cycle"] = None
            summary["attempts"][0]["cycles"][0] = record
            if config["purpose"] in (
                IDAKLU_CONTEXT_PURPOSE, IDAKLU_DERIVATIVE_CONTEXT_PURPOSE, OCP_PROBE_PURPOSE,
            ):
                error_event = record["forward"].get("solver_error_event") or {}
                failure_context = error_event.get("idaklu_failure_context")
                if failure_context is not None:
                    try:
                        publish(output / "idaklu_failure_context.json", failure_context)
                    except Exception as exc:
                        summary["failure_context_publication_error"] = {
                            "exception_type": type(exc).__name__, "message": str(exc),
                            "traceback": traceback.format_exc()}
                if nls_provenance:
                    try:
                        nls_record = _native_nls_failure_record(args.native_log, failure_context or {})
                        summary["native_nls_diagnostic"]["record"] = nls_record
                        publish(output / "idas_nonlinear_failure.json", nls_record)
                    except Exception as exc:
                        summary["native_nls_diagnostic"]["record"] = {
                            "status": "publication_error", "exception_type": type(exc).__name__,
                            "message": str(exc)}
            if (config["purpose"] == NONLINEAR_PROBE_PURPOSE
                    and record["accepted_for_continuation"] is True
                    and summary["rpt_step_attempts"] != 4):
                raise RuntimeError("nonlinear probe acceptance requires all four batch steps")
            if ((args.positive_current_probe or rpt_tail_source_mode)
                    and record["accepted_for_continuation"] is True
                    and summary["rpt_step_attempts"] != 4):
                raise RuntimeError("positive-current candidate acceptance requires all four batch steps")
            if args.rpt_tail_jtot_atol_probe and record["accepted_for_continuation"] is True:
                audit = capture_jtot_atol_audit()
                if (len(audit) != 4
                        or [row.get("step_index") for row in audit] != [0, 1, 2, 3]
                        or any(row.get("state_indices") != [152, 153, 154, 155, 156]
                            or row.get("negative_jtot_atol_a_m2") != 1e-10
                            or row.get("base_atol") != 1e-12
                            or row.get("unchanged_count") != 175
                            or row.get("applied_before_solver_setup") is not True
                            or row.get("model_atol_values_at_state_indices") != [1e-10] * 5
                            for row in audit)):
                    raise RuntimeError(
                        "jtot-atol candidate acceptance requires four matching per-step mapping audits"
                    )
            if record["accepted_for_continuation"]:
                _save_accepted_response_state(
                    solved, record, output, f"rpt100_batch_{diagnostic_batch_index}")
            np.savez_compressed(output / "trajectories.npz", **arrays)
            summary["status"] = "diagnostic_batch_accepted" if record["accepted_for_continuation"] else "stopped_at_rpt_batch_failure"
    except Exception as exc:
        summary.update(status="execution_error", failure_message=f"{type(exc).__name__}: {exc}",
                       failure_traceback=traceback.format_exc())
    if is_idaklu and (output / "source_manifest.json").exists():
        try:
            manifest_path = output / "source_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if args.rpt_tail_jtot_atol_probe and runner is not None:
                audit = capture_jtot_atol_audit()
                if "rpt_tail_jtot_atol_probe" in manifest:
                    manifest["rpt_tail_jtot_atol_probe"][
                        "negative_jtot_atol_audit"] = audit
            manifest["actual_budget_counters"] = {
                "rpt_batch_attempts": summary["rpt_batch_attempts"],
                "rpt_step_attempts": summary.get("rpt_step_attempts", 0),
                "rpt_protocol_attempts": summary["rpt_protocol_attempts"],
                "m_cycle_attempts": summary["m_cycle_attempts"],
            }
            if config["purpose"] == OCP_PROBE_PURPOSE:
                manifest["actual_budget_counters"].update(
                    baseline_rpt_batch_attempts=0,
                    candidate_rpt_batch_attempts=summary["candidate_rpt_batch_attempts"],
                )
            if args.positive_current_probe or rpt_tail_source_mode:
                manifest["actual_budget_counters"].update(
                    baseline_rpt_batch_attempts=0,
                    positive_current_candidate_batch_attempts=(
                        summary.get("positive_current_candidate_batch_attempts", 0)
                    ),
                )
            manifest["final_scientific_status"] = summary["status"]
            manifest["execution_status"] = summary["status"]
            publish(manifest_path, manifest)
        except Exception as exc:
            summary.update(status="execution_error",
                failure_message=f"{type(exc).__name__}: {exc}",
                failure_traceback=traceback.format_exc())
    publish(path, summary)
    return 0 if summary["status"] == "diagnostic_batch_accepted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
