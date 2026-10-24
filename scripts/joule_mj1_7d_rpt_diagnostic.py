"""Observe one RPT batch from a verified accepted checkpoint, without repairs."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from importlib import metadata
import json
import os
from pathlib import Path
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
NONLINEAR_PROBE_PURPOSE = "cell_1_nominal_rpt_batch_nonlinear_probe"
NONLINEAR_PROBE_INPUTS = {
    "reference_idaklu_manifest": "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_idaklu_failure_context/source_manifest.json",
    "reference_terminal_audit": "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_idaklu_failure_context/terminal_audit.json",
    "static_equation_audit": "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_equation_audit/terminal_audit.json",
}
IDAKLU_VERSIONS = {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"}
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/joule_mj1_7d_rpt_diagnostic.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--results-root", type=Path)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    _validate_contract(config)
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
    summary = {"purpose": config["purpose"], "status": "initializing", "rpt_batch_attempts": 0,
        "rpt_protocol_attempts": 0, "m_cycle_attempts": 0, "solver_progress": None,
        "time_validation_failure": None, "source_matched": False,
        "parameter_truth_available": False, "verdict_emitted": False,
        "full_rpt_protocol_complete": False, "next_m_cycle": None,
        "attempts": [{"case": "ocp_candidate" if config["purpose"] == OCP_PROBE_PURPOSE
            else "base", "cycles": []}]}
    if is_idaklu:
        summary.update(effective_solver=solver_provenance,
            time_failure_observer={"status": "active_generic_solution_time_guard",
                "casadi_safe_frame": "not_applicable_for_idaklu"},
            budget_limits={"maximum_rpt_batch_attempts": 1, "maximum_rpt_step_attempts": 4,
                "maximum_rpt_protocol_attempts": 0, "maximum_m_cycle_attempts": 0},
            rpt_step_attempts=0)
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
    path = output / "summary.json"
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
        manifest["execution_status"] = summary["status"]
        publish(manifest_path, manifest)
    publish(path, summary)
    arrays = {}
    try:
        if not is_idaklu:
            import pybamm
        with corrected_spatial_averages():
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
            candidate, template, bundle = _candidate(base, args.data_root, args.results_root)
            parameter_values = candidate.parameter_values
            if config["purpose"] == OCP_PROBE_PURPOSE:
                parameter_values = _candidate_ocp_parameter_values(pybamm, parameter_values)
            reference = load_cell_1_rpt_reference_voltages(data_root=args.data_root)
            batch = nominal_rpt_batch_plan(100, reference, anchor_at_0p1c_discharge=True)["batches"][1]
            if batch["kind"] != "pulse_point" or batch["mode_c_rate"] != .5 or len(batch["steps"]) != 4:
                raise ValueError("diagnostic batch differs from the fixed four-step scope")
            def progress(event):
                summary["solver_progress"] = {**event, "rpt_cycle": 100, "batch_index": 1}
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
            runner = JouleMj1WettedDomainForward(full_parameter_values=parameter_values,
                log10_7d_parameters=base["seven_d_log10"],
                solver=solver if is_idaklu else pybamm.CasadiSolver(mode="safe",
                    rtol=base["solver"]["rtol"], atol=base["solver"]["atol"],
                    max_step_decrease_count=5),
                handoff=checkpoint.handoff, max_step_duration=template.max_step_duration,
                var_pts=template.var_pts, amount_tolerance_mol=domain["amount_tolerance_mol"],
                volume_tolerance_m3=domain["volume_tolerance_m3"], progress_callback=progress,
                **diagnostic_options)
            _write_runtime_manifest(output, args.config, reference, bundle)
            manifest_path = output / "source_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            rng = np.random.get_state()
            manifest.update(source_checkpoint=checkpoint.source_metadata,
                numpy_rng_state_before_batch={"algorithm": rng[0], "keys": rng[1].tolist(),
                    "position": int(rng[2]), "has_gauss": int(rng[3]), "cached_gaussian": float(rng[4])},
                numpy_rng_reset=False,
                installed_solution_sha256=_sha256(Path(pybamm.__file__).parent / "solvers/solution.py"))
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
            summary["attempts"][0]["cycles"].append({"batch": batch, "status": "running"})
            update_idaklu_manifest_counters()
            publish(path, summary)
            with capture_solution_time_failure(time_failure):
                coupled = runner.run_coupled_rpt_batch(batch=batch, starting_solution=checkpoint.native_state,
                    starting_state_provenance=checkpoint.provenance, boundary=checkpoint.boundary,
                    mechanical_lam_increment_mol=checkpoint.mechanical_lam_increment_mol,
                    ec_partial_molar_volume_m3_mol=domain["ec_partial_molar_volume_m3_mol"])
            solved = coupled.pop("forward")
            record = {k: asdict(v) if hasattr(v, "__dataclass_fields__") else v for k, v in coupled.items()}
            record["forward"] = _record(solved, "rpt100_batch_1", arrays)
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
            if (config["purpose"] == NONLINEAR_PROBE_PURPOSE
                    and record["accepted_for_continuation"] is True
                    and summary["rpt_step_attempts"] != 4):
                raise RuntimeError("nonlinear probe acceptance requires all four batch steps")
            if record["accepted_for_continuation"]:
                _save_accepted_response_state(solved, record, output, "rpt100_batch_1")
            np.savez_compressed(output / "trajectories.npz", **arrays)
            summary["status"] = "diagnostic_batch_accepted" if record["accepted_for_continuation"] else "stopped_at_rpt_batch_failure"
    except Exception as exc:
        summary.update(status="execution_error", failure_message=f"{type(exc).__name__}: {exc}",
                       failure_traceback=traceback.format_exc())
    if is_idaklu and (output / "source_manifest.json").exists():
        try:
            manifest_path = output / "source_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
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
