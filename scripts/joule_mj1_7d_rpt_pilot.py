"""Run an explicitly gated Joule MJ1 RPT pilot or batch diagnostic."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import traceback

import numpy as np

from degradation.joule_mj1_7d_forward import (
    PARAMETER_VALUES_STATE_KIND, RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
    RPT100_EFFECTIVE_STATE_SEMANTICS,
)
from degradation.joule_mj1_ageing_observation import (
    load_cell_1_7d_candidate_observations, load_cell_1_rpt_reference_voltages,
)
from degradation.joule_mj1_dryout_bridge import DryoutBoundary
from degradation.joule_mj1_checkpoint import (
    load_accepted_m101_checkpoint, load_completed_rpt_checkpoint, load_coupled_checkpoint,
    load_completed_rpt200_checkpoint, validate_completed_rpt200_checkpoint,
    validate_accepted_m101_checkpoint,
)
from degradation.joule_mj1_rpt import (
    _negative_jtot_atol_audit_matches_batch, load_nominal_rpt_method_contract,
    run_cell_1_nominal_rpt,
)
from degradation.joule_mj1_spatial_average import corrected_spatial_averages
from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary
from degradation.joule_mj1_wetted_domain_forward import JouleMj1WettedDomainForward
from degradation.joule_mj1_protocol import (
    cycle_step_list, nominal_rpt_batch_plan,
)
from degradation.joule_mj1_trajectory import (
    run_cell_1_nominal_trajectory, run_cell_1_to_rpt200,
)
from scripts.joule_mj1_7d_pilot import _candidate, _record, _sha256
from scripts.joule_mj1_7d_response import (
    _publish, _save_accepted_response_state,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    "base_pilot_config": "configs/joule_mj1_7d_plating_scale_0p00001.json",
    "accessible_domain_contract": "configs/joule_mj1_7d_wetted_domain_pilot.json",
    "method_contract": "configs/joule_mj1_rpt_protocol.json",
    "prior_config": "configs/mj1_li2025_7d_informative_prior.json",
}
POSITIVE_CURRENT_TAIL_CONTRACT = "configs/joule_mj1_7d_native_error_test.json"
TAIL_SOURCE_FILES = {
    "scripts/joule_mj1_7d_rpt_pilot.py",
    "slurm/joule_mj1_7d_rpt_pilot.sbatch",
    "src/degradation/joule_mj1_rpt.py",
    "scripts/joule_mj1_7d_rpt_diagnostic.py",
    "src/degradation/joule_mj1_positive_current.py",
    "src/degradation/joule_mj1_wetted_domain.py",
    "src/degradation/joule_mj1_wetted_domain_forward.py",
    "src/degradation/joule_mj1_dryout.py",
    "src/degradation/joule_mj1_dryout_bridge.py",
    "src/degradation/joule_mj1_wetted_domain_boundary.py",
}
M101_CONTINUATION_PURPOSE = "cell_1_post_rpt100_m101_continuation"
M101_SOURCE_RUN = (
    "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
    "dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_tail/39640"
)
M101_SOURCE_CODE_FILES = TAIL_SOURCE_FILES | {
    "src/degradation/joule_mj1_checkpoint.py",
    "src/degradation/joule_mj1_protocol.py",
    "src/degradation/joule_mj1_7d_forward.py",
    "scripts/joule_mj1_7d_pilot.py",
    "scripts/joule_mj1_7d_response.py",
}
M101_ADAPTATION_SOURCE_FILES = {
    "scripts/joule_mj1_7d_rpt_pilot.py",
    "slurm/joule_mj1_7d_rpt_pilot.sbatch",
    "src/degradation/joule_mj1_checkpoint.py",
}
TO_RPT200_SOURCE_RUN = (
    "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
    "dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_tail/39681"
)
TO_RPT200_SOURCE_ARTIFACT_FIELDS = {
    "source_summary": "summary.json",
    "source_manifest": "source_manifest.json",
    "source_run_audit": "run_audit.json",
    "source_terminal_audit": "terminal_audit.json",
}
TO_RPT200_SOURCE_CODE_FILES = M101_SOURCE_CODE_FILES | {
    "src/degradation/joule_mj1_trajectory.py",
}
TO_RPT200_ADAPTATION_SOURCE_FILES = M101_ADAPTATION_SOURCE_FILES | {
    "src/degradation/joule_mj1_trajectory.py",
}
TO_RPT500_SOURCE_RUN = (
    "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
    "dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_tail/40113"
)
TO_RPT500_SOURCE_ARTIFACTS = {
    "source_summary": "summary.json",
    "source_manifest": "source_manifest.json",
    "source_run_audit": "run_audit.json",
    "source_terminal_audit": "terminal_audit.json",
    "source_final_batch_artifact": "rpt200_batch_37.json",
}
TO_RPT500_REQUIRED_SOURCE_CODE = {
    "scripts/joule_mj1_7d_rpt_pilot.py",
    "slurm/joule_mj1_7d_rpt_pilot.sbatch",
    "src/degradation/joule_mj1_checkpoint.py",
    "src/degradation/joule_mj1_trajectory.py",
}
RPT_VOLUME_CONTEXT_SOURCE_RUN = (
    "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
    "dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_tail/39864"
)
RPT_VOLUME_CONTEXT_SOURCE_ARTIFACTS = {
    "source_summary": "rpt200_batch_17.json",
    "source_manifest": "source_manifest.json",
    "source_terminal_audit": "terminal_audit.json",
    "source_state": "rpt200_batch_17_state.pkl",
}
RPT_VOLUME_CONTEXT_SOURCE_CODE_FILES = TO_RPT200_SOURCE_CODE_FILES | {
    "src/degradation/joule_mj1_volume_observation.py",
}
RPT_VOLUME_CONTEXT_ADAPTATION_SOURCE_FILES = {
    "scripts/joule_mj1_7d_rpt_pilot.py",
    "slurm/joule_mj1_7d_rpt_pilot.sbatch",
    "src/degradation/joule_mj1_checkpoint.py",
    "src/degradation/joule_mj1_wetted_domain_forward.py",
    "src/degradation/joule_mj1_volume_observation.py",
}
RPT_VOLUME_CONTEXT_AMOUNT_TOLERANCE_MOL = 2e-9
RPT_VOLUME_CONTEXT_VOLUME_TOLERANCE_M3 = 1e-11
RPT_VOLUME_CONTEXT_NEGATIVE_JTOT_ATOL_A_M2 = 1e-10
RPT_VOLUME_CONTEXT_BASE_ATOL = 1e-12
MATERIAL_POROSITY_GRAPH_AUDIT_SOURCE = (
    "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
    "dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_tail/39872/"
    "volume_mapping_audit.json"
)
MATERIAL_POROSITY_GRAPH_AUDIT_SOURCE_FILES = {
    "src/degradation/joule_mj1_porosity.py",
    "src/degradation/joule_mj1_wetted_domain.py",
    "src/degradation/joule_mj1_spatial_average.py",
    "src/degradation/joule_mj1_positive_current.py",
    "src/degradation/li2025_7d_parameters.py",
    "scripts/joule_mj1_7d_rpt_pilot.py",
    "slurm/joule_mj1_7d_porosity_audit.sbatch",
}
MATERIAL_POROSITY_GRAPH_AUDIT_OPERATIONS = {
    "parameter_processing", "discretisation", "equation_evaluations",
    "ic_solves", "integrations", "pickle_reads", "training",
}
MATERIAL_POROSITY_INITIAL_AUDIT_SOURCE_CODE_FILES = {
    "src/degradation/joule_mj1_porosity.py",
    "src/degradation/joule_mj1_wetted_domain.py",
    "src/degradation/joule_mj1_wetted_domain_forward.py",
    "src/degradation/joule_mj1_7d_forward.py",
    "src/degradation/joule_mj1_7d_fixed_parameters.py",
    "src/degradation/joule_mj1_11d_input.py",
    "src/degradation/joule_mj1_spatial_average.py",
    "src/degradation/joule_mj1_positive_current.py",
    "src/degradation/li2025_7d_parameters.py",
    "src/degradation/joule_mj1_dryout_bridge.py",
    "configs/cell_specs/lg_mj1_spec.py",
    "scripts/joule_mj1_7d_rpt_diagnostic.py",
    "scripts/joule_mj1_7d_rpt_pilot.py",
    "scripts/joule_mj1_7d_pilot.py",
    "slurm/joule_mj1_7d_porosity_audit.sbatch",
}
MATERIAL_POROSITY_INITIAL_AUDIT_INPUT_PATHS = {
    "configs/joule_mj1_7d_plating_scale_0p00001.json",
    "configs/joule_mj1_7d_wetted_domain_pilot.json",
    "configs/mj1_li2025_7d_informative_prior.json",
    "configs/joule_mj1_7d_rpt_derivative_context.json",
    "results/SBI_0.1C/parameter_trajectory_cell_1/posterior_draws.npz",
    "data/LG_MJ1/observations/cell_1/rpt_100/observation_qv.npy",
    "results/degradation_priors/joule_mj1_7d_transfer_audit.json",
}
MATERIAL_POROSITY_INITIAL_AUDIT_SOURCE_GRAPH_RUN = (
    "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
    "dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_tail/39885"
)
MATERIAL_POROSITY_INITIAL_AUDIT_SOURCE_GRAPH_SHA256 = (
    "65f4d5e1773a5227155c8440a9054fb05b4ef054e24f815c9fc18b5cc1869c84"
)
MATERIAL_POROSITY_INITIAL_AUDIT_SCOPE = {
    "draw_index": 942,
    "amount_tolerance_mol": 2e-9,
    "volume_tolerance_m3": 1e-11,
    "resource_scope": {
        "partition": "CPUcompute", "node": "c10", "cpus_per_task": 4,
        "time_limit": "01:00:00", "requeue": False,
    },
    "source_graph_run": MATERIAL_POROSITY_INITIAL_AUDIT_SOURCE_GRAPH_RUN,
    "source_graph_report": MATERIAL_POROSITY_INITIAL_AUDIT_SOURCE_GRAPH_RUN + "/graph_audit.json",
    "source_graph_report_sha256": MATERIAL_POROSITY_INITIAL_AUDIT_SOURCE_GRAPH_SHA256,
    "total_dfn_factory_calls": 3,
    "maximum_standard_parameter_audit_factories": 1,
    "maximum_wetted_factory_calls": 2,
    "solver_constructions": 1,
    "simulation_builds": 2,
    "initial_evaluations": 2,
    "ic_solves": 0,
    "integrations": 0,
    "pickle_reads": 0,
    "training": 0,
}
MATERIAL_POROSITY_TAIL_SOURCE_RUN = (
    "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
    "dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_tail/39887"
)
MATERIAL_POROSITY_TAIL_SOURCE_REPORT = (
    MATERIAL_POROSITY_TAIL_SOURCE_RUN + "/initial_state_audit.json"
)
MATERIAL_POROSITY_TAIL_SOURCE_REPORT_SHA256 = (
    "2ee9cc9b5331e95b49e11862212c4a301915c84adc02ef95f5b78a05959fe01a"
)
MATERIAL_POROSITY_TAIL_SOURCE_SUMMARY_SHA256 = (
    "131b549146af7dccdc9a0b47e899d11adff434e970475ee433732318a79ae557"
)
MATERIAL_POROSITY_TAIL_SOURCE_EXTRA_FILES = {
    "scripts/joule_mj1_7d_response.py",
    "src/degradation/joule_mj1_protocol.py",
}
MATERIAL_POROSITY_CLOSED_TAIL_SHA256 = (
    "75d680b3309a4a3f079254358cb86b4cd29cd0f9f61873a2ab932ade6362c59d"
)
TO_RPT200_METHOD_AUTHORIZATION_SOURCE = (
    "Explicit user approval call_f058d95f7b724dff844ce0d434f0eefb, 2026-10-29 Asia/Shanghai"
)
TO_RPT200_SOURCE_M101_CONTRACT_SHA256 = (
    "ac8ad83a0b69c877186f3e6dc0d07f878e21736cc3b01f998c7bb815bc7f72cc"
)
TO_RPT200_SOURCE_EXECUTION_CONFIG_SHA256 = (
    "ba160ed40aecab06bbc2be02e2c42e558f28a38d8af07918de83796e6fd71a59"
)
TO_RPT200_SOURCE_TAIL_CONTRACT_SHA256 = (
    "75d680b3309a4a3f079254358cb86b4cd29cd0f9f61873a2ab932ade6362c59d"
)
TO_RPT200_AUTHORITY_FIELDS = {
    "purpose", "method_approved", "method_authorization", "execution_approved",
    "authorization", "budget_consumed", "source_run", "source_m101_contract_sha256",
    "source_execution_config_sha256", "source_tail_contract_sha256",
    "source_summary", "source_summary_sha256", "source_manifest", "source_manifest_sha256",
    "source_run_audit", "source_run_audit_sha256", "source_terminal_audit",
    "source_terminal_audit_sha256", "source_state", "source_state_sha256",
    "source_code_sha256", "first_m_cycle", "last_m_cycle", "maximum_m_cycle_attempts",
    "rpt_cycle", "maximum_rpt_protocol_attempts", "maximum_rpt_batch_attempts",
    "maximum_rpt_step_attempts", "maximum_m201_attempts", "negative_jtot_atol_a_m2",
    "base_atol",
}
M101_SOURCE_ARTIFACT_FIELDS = {
    "source_summary": "summary.json",
    "source_manifest": "source_manifest.json",
    "source_run_audit": "run_audit.json",
    "source_terminal_audit": "terminal_audit.json",
}
M101_SOURCE_STATE = f"{M101_SOURCE_RUN}/rpt100_batch_19_state.pkl"
M101_METHOD_AUTHORIZATION_SOURCE = (
    "Explicit user approval call_0d01e3ac9bbb4b5e92803c889e3f77f8, 2026-10-28 Asia/Shanghai"
)
MATERIAL_CONTINUATION_METHOD_AUTHORIZATION_SOURCE = (
    "Explicit user approval call_1e8e4f0adad0465c9b3d92daa83c8491, "
    "2026-10-30 Asia/Shanghai"
)
MATERIAL_M101_SOURCE_RUN = (
    "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/"
    "dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_tail/39945"
)


def _canonical_json_sha256(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_contract(config):
    if config.get("execution_approved") is not True:
        raise ValueError("nominal RPT pilot execution_approved must be true")
    if config.get("budget_consumed") is not False:
        raise ValueError("nominal RPT pilot budget is consumed")
    expected = {
        "purpose": "cell_1_nominal_rpt100_tail_and_m101_pilot",
        "maximum_rpt_protocol_attempts": 1, "maximum_rpt_batch_attempts": 20,
        "maximum_rpt_step_attempts": 74, "maximum_m_cycle_attempts": 1,
        "first_m_cycle": 101, "solver_max_step_decrease_count": 5,
        "retry_failed_batches": False, "stop_on_first_failure": True,
        "posterior_training_authorized": False, "source_matched": False,
        "dryout_boundary_update": "after_each_accepted_rpt_batch_with_unchanged_gates",
        "spatial_average_backend": "upstream_5813_backport_for_26.4.3",
        "resource_scope": {"partition": "CPUcompute", "cpus_per_task": 4, "job_time_limit": "24:00:00"},
        **INPUTS,
    }
    for key, value in expected.items():
        actual = config.get(key)
        if (actual is not value if isinstance(value, bool)
                else (isinstance(actual, bool) or actual != value)):
            raise ValueError(f"nominal RPT pilot contract differs: {key}")


def _load_inputs(config):
    payloads = {}
    for key, relative in INPUTS.items():
        path = PROJECT_ROOT / relative
        if _sha256(path) != config.get(f"{key}_sha256"):
            raise ValueError(f"nominal RPT pilot input SHA differs: {key}")
        payloads[key] = json.loads(path.read_text(encoding="utf-8"))
    method = load_nominal_rpt_method_contract(PROJECT_ROOT / INPUTS["method_contract"])
    return payloads["base_pilot_config"], payloads["accessible_domain_contract"], method


def _load_positive_current_tail_authority(path):
    path = path.resolve()
    if path != (PROJECT_ROOT / POSITIVE_CURRENT_TAIL_CONTRACT).resolve():
        raise ValueError("positive-current RPT tail --config must be the authoritative native-error-test contract")
    config = json.loads(path.read_text(encoding="utf-8"))
    try:
        return config["positive_current_candidate"]["rpt_tail"]
    except (KeyError, TypeError) as exc:
        raise ValueError("registered positive-current RPT tail contract is missing") from exc


def _load_post_rpt_m101_authority(path):
    path = path.resolve()
    if path != (PROJECT_ROOT / POSITIVE_CURRENT_TAIL_CONTRACT).resolve():
        raise ValueError("post-RPT M101 --config must be the authoritative native-error-test contract")
    contract = json.loads(path.read_text(encoding="utf-8"))
    candidate = contract.get("positive_current_candidate")
    block = candidate.get("m101_continuation") if isinstance(candidate, dict) else None
    if not isinstance(block, dict):
        raise ValueError("registered post-RPT M101 continuation contract is missing")
    return contract, block


def _load_to_rpt200_authority(path):
    path = path.resolve()
    if path != (PROJECT_ROOT / POSITIVE_CURRENT_TAIL_CONTRACT).resolve():
        raise ValueError("to-RPT200 --config must be the authoritative native-error-test contract")
    contract = json.loads(path.read_text(encoding="utf-8"))
    candidate = contract.get("positive_current_candidate")
    block = candidate.get("to_rpt200") if isinstance(candidate, dict) else None
    if not isinstance(block, dict):
        raise ValueError("registered to-RPT200 contract is missing")
    return contract, block


def _load_material_porosity_continuation_authority(path, *, mode):
    path = path.resolve()
    if path != (PROJECT_ROOT / POSITIVE_CURRENT_TAIL_CONTRACT).resolve():
        raise ValueError(
            "material continuation --config must be the authoritative native-error-test contract"
        )
    contract = json.loads(path.read_text(encoding="utf-8"))
    positive = contract.get("positive_current_candidate")
    candidate = positive.get("material_porosity_candidate") if isinstance(positive, dict) else None
    key = "m101_continuation" if mode == "m101" else "to_rpt200" if mode == "to_rpt200" else None
    if key is None or not isinstance(candidate, dict):
        raise ValueError("registered material-porosity candidate contract is missing")
    block = candidate.get(key)
    if not isinstance(block, dict):
        raise ValueError(f"registered material-porosity {key} contract is missing")
    return contract, candidate, block


def _load_rpt_volume_context_authority(path):
    path = path.resolve()
    if path != (PROJECT_ROOT / POSITIVE_CURRENT_TAIL_CONTRACT).resolve():
        raise ValueError(
            "RPT volume-context --config must be the authoritative native-error-test contract"
        )
    contract = json.loads(path.read_text(encoding="utf-8"))
    candidate = contract.get("positive_current_candidate")
    block = candidate.get("rpt_volume_context") if isinstance(candidate, dict) else None
    if not isinstance(block, dict):
        raise ValueError("registered RPT volume-context contract is missing")
    return contract, block


def _load_material_porosity_graph_audit_authority(path):
    path = path.resolve()
    if path != (PROJECT_ROOT / POSITIVE_CURRENT_TAIL_CONTRACT).resolve():
        raise ValueError(
            "material-porosity graph audit --config must be the authoritative native-error-test contract"
        )
    contract = json.loads(path.read_text(encoding="utf-8"))
    candidate = contract.get("positive_current_candidate", {}).get(
        "material_porosity_candidate")
    if not isinstance(candidate, dict) or not isinstance(candidate.get("graph_audit"), dict):
        raise ValueError("registered material-porosity graph audit contract is missing")
    return contract, candidate, candidate["graph_audit"]


def _load_material_porosity_initial_state_audit_authority(path):
    path = path.resolve()
    if path != (PROJECT_ROOT / POSITIVE_CURRENT_TAIL_CONTRACT).resolve():
        raise ValueError(
            "material-porosity initial-state audit --config must be the authoritative native-error-test contract"
        )
    contract = json.loads(path.read_text(encoding="utf-8"))
    candidate = contract.get("positive_current_candidate", {}).get(
        "material_porosity_candidate")
    if not isinstance(candidate, dict) or not isinstance(candidate.get("initial_state_audit"), dict):
        raise ValueError("registered material-porosity initial-state audit contract is missing")
    return contract, candidate, candidate["initial_state_audit"]


def _load_material_porosity_rpt_tail_authority(path):
    path = path.resolve()
    if path != (PROJECT_ROOT / POSITIVE_CURRENT_TAIL_CONTRACT).resolve():
        raise ValueError(
            "material-porosity RPT tail --config must be the authoritative native-error-test contract"
        )
    contract = json.loads(path.read_text(encoding="utf-8"))
    positive = contract.get("positive_current_candidate")
    candidate = positive.get("material_porosity_candidate") if isinstance(positive, dict) else None
    block = candidate.get("rpt_tail") if isinstance(candidate, dict) else None
    closed_tail = positive.get("rpt_tail") if isinstance(positive, dict) else None
    if not isinstance(candidate, dict) or not isinstance(block, dict):
        raise ValueError("registered material-porosity RPT tail contract is missing")
    return contract, candidate, block, closed_tail


def _validate_material_porosity_initial_state_audit_authority(candidate, block):
    """Require the separate gate and the exact registered inputs/scope."""
    if (not isinstance(candidate, dict) or candidate.get("method_approved") is not True
            or candidate.get("candidate_default_enabled") is not False
            or candidate.get("candidate_formula") != (
                "epsilon_init-(a_k*L_SEI-a_typ*L_SEI0)-a_k*L_cr*(roughness-1)-"
                "V_Li*(c_plated+c_dead)")
            or candidate.get("native_reference_retained") is not True
            or candidate.get("external_ledger_or_physical_gates_changed") is not False
            or candidate.get("old_checkpoint_compatibility_assumed") is not False):
        raise ValueError("material-porosity candidate is not the approved default-off candidate")
    method = candidate.get("method_authorization")
    if (not isinstance(method, dict) or not method.get("source") or not method.get("scope")):
        raise ValueError("material-porosity candidate method authorization is missing")
    fields = {
        "purpose", "execution_approved", "authorization", "budget_consumed",
        "source_graph_run", "source_graph_report", "source_graph_report_sha256",
        "source_code_sha256", "inputs_sha256", "draw_index", "amount_tolerance_mol",
        "volume_tolerance_m3", "resource_scope", "total_dfn_factory_calls",
        "maximum_standard_parameter_audit_factories", "maximum_wetted_factory_calls",
        "solver_constructions", "simulation_builds", "initial_evaluations",
        "ic_solves", "integrations", "pickle_reads", "training",
    }
    if not isinstance(block, dict) or set(block) != fields:
        raise ValueError("material-porosity initial-state audit contract fields differ")
    if block.get("purpose") != "cell_1_material_porosity_initial_state_audit":
        raise ValueError("material-porosity initial-state audit purpose differs")
    if block.get("execution_approved") is not True:
        raise ValueError("material-porosity initial-state audit execution_approved requires separate authorization")
    if block.get("budget_consumed") is not False:
        raise ValueError("material-porosity initial-state audit budget is consumed")
    authorization = block.get("authorization")
    if (not isinstance(authorization, dict) or not authorization.get("source")
            or not authorization.get("scope")):
        raise ValueError("material-porosity initial-state audit authorization is missing")
    if any(block.get(key) != value for key, value in MATERIAL_POROSITY_INITIAL_AUDIT_SCOPE.items()):
        raise ValueError("material-porosity initial-state audit fixed scope differs")

    source_code = block["source_code_sha256"]
    inputs = block["inputs_sha256"]
    if (not isinstance(source_code, dict)
            or set(source_code) != MATERIAL_POROSITY_INITIAL_AUDIT_SOURCE_CODE_FILES
            or not isinstance(inputs, dict)
            or set(inputs) != MATERIAL_POROSITY_INITIAL_AUDIT_INPUT_PATHS):
        raise ValueError("material-porosity initial-state SHA manifest paths differ")
    for relative, digest in {**source_code, **inputs}.items():
        path = (PROJECT_ROOT / relative).resolve()
        if (not path.is_relative_to(PROJECT_ROOT) or not path.is_file()
                or not isinstance(digest, str) or len(digest) != 64
                or _sha256(path) != digest):
            raise ValueError(f"material-porosity initial-state SHA differs: {relative}")
    report_path = (PROJECT_ROOT / block["source_graph_report"]).resolve()
    if (not report_path.is_relative_to(PROJECT_ROOT) or not report_path.is_file()
            or _sha256(report_path) != block["source_graph_report_sha256"]):
        raise ValueError("material-porosity 39885 source graph report SHA differs")
    return None


def _validate_material_porosity_rpt_tail_authority(candidate, block, closed_tail):
    """Validate the independent tail gate and its read-only 39887 qualification."""
    if (not isinstance(candidate, dict) or candidate.get("method_approved") is not True
            or candidate.get("candidate_default_enabled") is not False
            or candidate.get("candidate_formula") != (
                "epsilon_init-(a_k*L_SEI-a_typ*L_SEI0)-a_k*L_cr*(roughness-1)-"
                "V_Li*(c_plated+c_dead)")
            or candidate.get("native_reference_retained") is not True
            or candidate.get("external_ledger_or_physical_gates_changed") is not False
            or candidate.get("old_checkpoint_compatibility_assumed") is not False):
        raise ValueError("material-porosity tail candidate is not the approved default-off candidate")
    method = candidate.get("method_authorization")
    if (not isinstance(method, dict) or not method.get("source") or not method.get("scope")):
        raise ValueError("material-porosity candidate method authorization is missing")
    fields = {
        "purpose", "execution_approved", "authorization", "budget_consumed",
        "base_closed_tail_contract_sha256", "source_initial_run", "source_initial_report",
        "source_initial_report_sha256", "source_initial_summary_sha256", "source_code_sha256",
        "material_volume_porosity_candidate", "maximum_rpt_protocol_attempts",
        "maximum_rpt_batch_attempts", "maximum_rpt_step_attempts",
        "maximum_m_cycle_attempts", "resource_scope",
    }
    if not isinstance(block, dict) or set(block) != fields:
        raise ValueError("material-porosity RPT tail contract fields differ")
    if block.get("purpose") != "cell_1_material_porosity_rpt100_tail":
        raise ValueError("material-porosity RPT tail purpose differs")
    # The default contract stops here, before reading source reports or run inputs.
    if block.get("execution_approved") is not True:
        raise ValueError("material-porosity RPT tail execution_approved requires a separate authorization")
    authorization = block.get("authorization")
    if (not isinstance(authorization, dict)
            or not isinstance(authorization.get("source"), str)
            or not authorization["source"].strip()
            or not isinstance(authorization.get("scope"), str)
            or not authorization["scope"].strip()):
        raise ValueError("material-porosity RPT tail execution authorization is missing")
    if block.get("budget_consumed") is not False:
        raise ValueError("material-porosity RPT tail budget is consumed")
    expected = {
        "base_closed_tail_contract_sha256": MATERIAL_POROSITY_CLOSED_TAIL_SHA256,
        "source_initial_run": MATERIAL_POROSITY_TAIL_SOURCE_RUN,
        "source_initial_report": MATERIAL_POROSITY_TAIL_SOURCE_REPORT,
        "source_initial_report_sha256": MATERIAL_POROSITY_TAIL_SOURCE_REPORT_SHA256,
        "source_initial_summary_sha256": MATERIAL_POROSITY_TAIL_SOURCE_SUMMARY_SHA256,
        "material_volume_porosity_candidate": True,
        "maximum_rpt_protocol_attempts": 1,
        "maximum_rpt_batch_attempts": 20,
        "maximum_rpt_step_attempts": 74,
        "maximum_m_cycle_attempts": 0,
        "resource_scope": {
            "partition": "CPUcompute", "node": "c9", "cpus_per_task": 4,
            "time_limit": "24:00:00", "requeue": False,
        },
    }
    for key, value in expected.items():
        actual = block.get(key)
        if (actual is not value if isinstance(value, bool)
                else (isinstance(actual, bool) or actual != value)):
            raise ValueError(f"material-porosity RPT tail fixed scope differs: {key}")
    if (not isinstance(closed_tail, dict)
            or _canonical_json_sha256(closed_tail) != block["base_closed_tail_contract_sha256"]
            or closed_tail.get("execution_approved") is not False
            or closed_tail.get("source_matched") is not False
            or closed_tail.get("anchor_at_0p1c_discharge") is not True
            or closed_tail.get("negative_jtot_atol_a_m2") != 1e-10
            or closed_tail.get("maximum_rpt_protocol_attempts") != 1
            or closed_tail.get("maximum_rpt_batch_attempts") != 20
            or closed_tail.get("maximum_rpt_step_attempts") != 74
            or closed_tail.get("maximum_m_cycle_attempts") != 0):
        raise ValueError("material-porosity tail does not bind the closed 39640 source contract")
    budget = closed_tail.get("budget_consumed", {})
    if (not isinstance(budget, dict) or budget.get("slurm_job_id") != "39640"
            or budget.get("state") != "COMPLETED"
            or budget.get("accepted_batches") != 20
            or budget.get("completed_steps") != 74
            or budget.get("m_cycle_attempts") != 0
            or budget.get("unused_budget_reusable") is not False):
        raise ValueError("39640 closed-tail source budget differs")

    initial = candidate.get("initial_state_audit", {})
    initial_budget = initial.get("budget_consumed", {})
    if (initial.get("execution_approved") is not False
            or not isinstance(initial_budget, dict)
            or initial_budget.get("slurm_job_id") != "39887"
            or initial_budget.get("terminal_state") != "COMPLETED"
            or initial_budget.get("remaining_budget_reusable") is not False):
        raise ValueError("39887 initial audit must be completed with its budget closed")

    report_path = (PROJECT_ROOT / block["source_initial_report"]).resolve()
    summary_path = (PROJECT_ROOT / block["source_initial_run"] / "summary.json").resolve()
    if (not report_path.is_relative_to(PROJECT_ROOT) or not report_path.is_file()
            or _sha256(report_path) != block["source_initial_report_sha256"]
            or not summary_path.is_relative_to(PROJECT_ROOT) or not summary_path.is_file()
            or _sha256(summary_path) != block["source_initial_summary_sha256"]):
        raise ValueError("material-porosity 39887 source report or summary SHA differs")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (summary.get("purpose") != "cell_1_material_porosity_initial_state_audit"
            or summary.get("mode") != "material_porosity_initial_state_audit"
            or summary.get("status") != "completed"
            or summary.get("input", {}).get("draw_index") != 942
            or summary.get("report") != {
                "path": "initial_state_audit.json",
                "sha256": MATERIAL_POROSITY_TAIL_SOURCE_REPORT_SHA256,
            }
            or summary.get("old_checkpoint_compatibility_assumed") is not False
            or summary.get("continuation_state_emitted") is not False
            or summary.get("next_numerical_execution_released") is not False):
        raise ValueError("39887 source summary is outside completed draw-942 audit scope")
    counters = summary.get("actual_counters", {})
    if (counters.get("standard_parameter_audit_dfns") != 1
            or counters.get("wetted_factory_calls_started") != 2
            or counters.get("total_dfn_factory_calls") != 3
            or counters.get("solver_constructions") != 1
            or counters.get("simulation_builds") != 2
            or counters.get("initial_evaluation_passes_completed") != 2):
        raise ValueError("39887 source counters differ from the completed static audit")
    initial_audit_sources = candidate.get("initial_state_audit", {}).get(
        "source_code_sha256", {})
    expected_code = (set(initial_audit_sources)
                     | set(closed_tail.get("source_sha256", {}))
                     | MATERIAL_POROSITY_TAIL_SOURCE_EXTRA_FILES)
    source_code = block.get("source_code_sha256")
    if not isinstance(source_code, dict) or set(source_code) != expected_code:
        raise ValueError("material-porosity RPT tail source-code SHA paths differ")
    for relative, digest in source_code.items():
        path = (PROJECT_ROOT / relative).resolve()
        if (not path.is_relative_to(PROJECT_ROOT) or not path.is_file()
                or not isinstance(digest, str) or len(digest) != 64
                or _sha256(path) != digest):
            raise ValueError(f"material-porosity RPT tail source-code SHA differs: {relative}")

    if (report.get("factory_calls") != 2 or report.get("initial_evaluations") != 2
            or report.get("simulation_builds") != 2
            or report.get("standard_parameter_audit_dfns_included") is not False
            or report.get("operations") != {
                "ic_solves": 0, "integrations": 0, "pickle_reads": 0, "training": 0}
            or set(report.get("models", {})) != {"native", "material"}):
        raise ValueError("39887 source report counters differ from the static audit scope")
    native = report["models"]["native"]
    material = report["models"]["material"]
    if native.get("initial_state") != material.get("initial_state"):
        raise ValueError("39887 native/material initial-state inventories are not equal")
    if (native["initial_state"].get("ode_or_algebraic_solver_executed") is not False
            or material["initial_state"].get("ode_or_algebraic_solver_executed") is not False
            or native.get("boundary_comparison", {}).get("original_boundary_gate_passed") is not True
            or material.get("boundary_comparison", {}).get("original_boundary_gate_passed") is not True):
        raise ValueError("39887 source initial-state report does not retain its static boundary evidence")
    for model in (native, material):
        boundary = model["boundary_comparison"]
        if (boundary.get("amount_tolerance_mol") != 2e-9
                or boundary.get("volume_tolerance_m3") != 1e-11
                or abs(boundary.get("electrolyte_lithium_delta_mol", float("inf"))
                       ) > 2e-9
                or abs(boundary.get("pore_volume_delta_m3", float("inf"))) > 1e-11):
            raise ValueError("39887 source boundary comparison exceeds the original gates")
    differences = report.get("differences", {}).get("material_minus_native", {})
    solid_differences = differences.get("solid_lithium_mol", {})
    if (set(solid_differences) != set(native["initial_state"].get("solid_lithium_mol", {}))
            or any(value != 0 for value in solid_differences.values())
            or differences.get("electrolyte_lithium_mol") != 0
            or differences.get("accessible_pore_volume_m3") != 0):
        raise ValueError("39887 source initial-state differences are not exactly zero")
    return {"summary": summary, "report": report}


def _validate_material_porosity_graph_audit_authority(candidate, block):
    """Require both development scope and the independent graph-audit budget."""
    if not isinstance(candidate, dict):
        raise ValueError("material-porosity candidate contract is missing")
    candidate_expected = {
        "purpose": "cell_1_material_volume_porosity_candidate",
        "candidate_default_enabled": False,
        "candidate_formula": (
            "epsilon_init-(a_k*L_SEI-a_typ*L_SEI0)-a_k*L_cr*(roughness-1)-"
            "V_Li*(c_plated+c_dead)"
        ),
        "native_reference_retained": True,
        "external_ledger_or_physical_gates_changed": False,
        "old_checkpoint_compatibility_assumed": False,
    }
    for key, expected in candidate_expected.items():
        if candidate.get(key) is not expected if isinstance(expected, bool) else (
                isinstance(candidate.get(key), bool) or candidate.get(key) != expected):
            raise ValueError(f"material-porosity candidate contract differs: {key}")
    if candidate.get("method_approved") is not True:
        raise ValueError("material-porosity candidate method must be approved for code development")
    method_authorization = candidate.get("method_authorization")
    if (not isinstance(method_authorization, dict)
            or not isinstance(method_authorization.get("source"), str)
            or not method_authorization["source"].strip()
            or not isinstance(method_authorization.get("scope"), str)
            or not method_authorization["scope"].strip()):
        raise ValueError("material-porosity candidate method authorization is missing")

    expected_fields = {
        "purpose", "execution_approved", "authorization", "budget_consumed",
        "source_mapping_audit", "source_mapping_audit_sha256", "source_code_sha256",
        "maximum_factory_calls", "parameter_processing", "discretisation",
        "equation_evaluations", "ic_solves", "integrations", "pickle_reads",
        "training", "resource_scope",
    }
    if not isinstance(block, dict) or set(block) != expected_fields:
        raise ValueError("material-porosity graph-audit contract contains missing or unregistered fields")
    expected_block = {
        "purpose": "cell_1_material_porosity_graph_audit",
        "source_mapping_audit": MATERIAL_POROSITY_GRAPH_AUDIT_SOURCE,
        "maximum_factory_calls": 2,
        "parameter_processing": 0,
        "discretisation": 0,
        "equation_evaluations": 0,
        "ic_solves": 0,
        "integrations": 0,
        "pickle_reads": 0,
        "training": 0,
        "resource_scope": {
            "partition": "CPUcompute", "node": "c10", "cpus_per_task": 4,
            "time_limit": "01:00:00", "requeue": False,
        },
    }
    for key, expected in expected_block.items():
        actual = block.get(key)
        if (actual is not expected if isinstance(expected, bool)
                else (isinstance(actual, bool) or actual != expected)):
            raise ValueError(f"material-porosity graph-audit scope differs: {key}")
    digest = block.get("source_mapping_audit_sha256")
    if (not isinstance(digest, str) or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)):
        raise ValueError("material-porosity mapping-audit SHA is invalid")
    source_code = block.get("source_code_sha256")
    if not isinstance(source_code, dict) or set(source_code) != MATERIAL_POROSITY_GRAPH_AUDIT_SOURCE_FILES:
        raise ValueError("material-porosity graph-audit source-code SHA manifest differs")
    for relative, source_digest in source_code.items():
        if (not isinstance(source_digest, str) or len(source_digest) != 64
                or any(character not in "0123456789abcdef" for character in source_digest)):
            raise ValueError(f"material-porosity source-code SHA is invalid: {relative}")

    if type(block.get("execution_approved")) is not bool:
        raise ValueError("material-porosity graph-audit execution_approved must be boolean")
    if block["execution_approved"] is not True:
        raise ValueError("material-porosity graph-audit execution_approved requires separate authorization")
    if block.get("budget_consumed") is not False:
        raise ValueError("material-porosity graph-audit budget is consumed")
    authorization = block.get("authorization")
    if (not isinstance(authorization, dict)
            or not isinstance(authorization.get("source"), str)
            or not authorization["source"].strip()
            or not isinstance(authorization.get("scope"), str)
            or not authorization["scope"].strip()):
        raise ValueError("material-porosity graph-audit authorization is missing")

    for relative, source_digest in source_code.items():
        source_path = (PROJECT_ROOT / relative).resolve()
        if (not source_path.is_relative_to(PROJECT_ROOT)
                or _sha256(source_path) != source_digest):
            raise ValueError(f"material-porosity graph-audit source SHA differs: {relative}")
    source_path = (PROJECT_ROOT / block["source_mapping_audit"]).resolve()
    if (not source_path.is_relative_to(PROJECT_ROOT)
            or _sha256(source_path) != digest):
        raise ValueError("material-porosity source mapping audit SHA differs")
    source_audit = json.loads(source_path.read_text(encoding="utf-8"))
    if (not isinstance(source_audit, dict)
            or source_audit.get("kind") != "same_point_volume_mapping_audit"
            or source_audit.get("source_job_id") != "39872"
            or source_audit.get("extra_model_or_state_evaluation_or_solver_calls") != 0
            or source_audit.get("independent_review", {}).get(
                "new_state_or_model_or_solver_calls") != 0):
        raise ValueError("material-porosity source mapping audit identity or scope differs")
    return source_audit


def _validate_rpt_volume_context_authority(block):
    """Fail closed before reading source sidecars, state, or constructing a model."""
    expected_fields = {
        "purpose", "method_approved", "method_authorization", "execution_approved",
        "authorization", "budget_consumed", "source_run", "source_summary",
        "source_summary_sha256", "source_manifest", "source_manifest_sha256",
        "source_terminal_audit", "source_terminal_audit_sha256", "source_state",
        "source_state_sha256", "source_execution_config_sha256", "source_code_sha256",
        "rpt_cycle", "batch_index", "maximum_rpt_batch_attempts",
        "maximum_rpt_step_attempts", "maximum_rpt_protocol_attempts",
        "maximum_m_cycle_attempts", "maximum_m201_attempts", "training",
        "native_compilations", "volume_tolerance_m3", "amount_tolerance_mol",
    }
    if not isinstance(block, dict) or set(block) != expected_fields:
        raise ValueError("RPT volume-context contract contains missing or unregistered fields")
    expected = {
        "purpose": "cell_1_rpt200_volume_context",
        "source_run": RPT_VOLUME_CONTEXT_SOURCE_RUN,
        "rpt_cycle": 200,
        "batch_index": 18,
        "maximum_rpt_batch_attempts": 1,
        "maximum_rpt_step_attempts": 2,
        "maximum_rpt_protocol_attempts": 0,
        "maximum_m_cycle_attempts": 0,
        "maximum_m201_attempts": 0,
        "training": 0,
        "native_compilations": 0,
        "volume_tolerance_m3": RPT_VOLUME_CONTEXT_VOLUME_TOLERANCE_M3,
        "amount_tolerance_mol": RPT_VOLUME_CONTEXT_AMOUNT_TOLERANCE_MOL,
    }
    for key, value in expected.items():
        actual = block.get(key)
        if (actual is not value if isinstance(value, bool)
                else (isinstance(actual, bool) or actual != value)):
            raise ValueError(f"RPT volume-context contract differs: {key}")

    expected_paths = {
        key: f"{RPT_VOLUME_CONTEXT_SOURCE_RUN}/{filename}"
        for key, filename in RPT_VOLUME_CONTEXT_SOURCE_ARTIFACTS.items()
    }
    for key, expected_path in expected_paths.items():
        if block.get(key) != expected_path:
            raise ValueError(f"RPT volume-context source path differs: {key}")
        digest = block.get(f"{key}_sha256")
        if (not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            raise ValueError(f"RPT volume-context source SHA is invalid: {key}")
    for key in ("source_execution_config_sha256",):
        digest = block.get(key)
        if (not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            raise ValueError(f"RPT volume-context source SHA is invalid: {key}")
    source_code = block.get("source_code_sha256")
    if (not isinstance(source_code, dict)
            or set(source_code) != RPT_VOLUME_CONTEXT_SOURCE_CODE_FILES):
        raise ValueError("RPT volume-context source-code SHA manifest differs")
    for relative, digest in source_code.items():
        if (not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            raise ValueError(f"RPT volume-context source-code SHA is invalid: {relative}")

    if type(block.get("method_approved")) is not bool:
        raise ValueError("RPT volume-context method_approved must be boolean")
    if block["method_approved"] is not True:
        raise ValueError("RPT volume-context method_approved requires separate confirmation")
    method_authorization = block.get("method_authorization")
    if (not isinstance(method_authorization, dict)
            or not isinstance(method_authorization.get("source"), str)
            or not method_authorization["source"].strip()
            or not isinstance(method_authorization.get("scope"), str)
            or not method_authorization["scope"].strip()):
        raise ValueError("RPT volume-context method authorization is missing")
    if type(block.get("execution_approved")) is not bool:
        raise ValueError("RPT volume-context execution_approved must be boolean")
    if block["execution_approved"] is not True:
        raise ValueError("RPT volume-context execution_approved requires numerical authorization")
    if block.get("budget_consumed") is not False:
        raise ValueError("RPT volume-context budget is consumed")
    authorization = block.get("authorization")
    if (not isinstance(authorization, dict)
            or not isinstance(authorization.get("source"), str)
            or not authorization["source"].strip()
            or not isinstance(authorization.get("scope"), str)
            or not authorization["scope"].strip()):
        raise ValueError("RPT volume-context numerical authorization is missing")

    for relative, digest in source_code.items():
        path = (PROJECT_ROOT / relative).resolve()
        if (not path.is_relative_to(PROJECT_ROOT)
                or _sha256(path) != digest):
            raise ValueError(f"RPT volume-context runtime source SHA differs: {relative}")


def _validate_to_rpt200_authority(contract, block):
    """Keep the bounded continuation closed until its own numerical authorization."""
    if not isinstance(block, dict) or block.get("method_approved") is not True:
        raise ValueError("to-RPT200 method must be approved")
    method_authorization = block.get("method_authorization")
    if (not isinstance(method_authorization, dict)
            or method_authorization.get("source") != TO_RPT200_METHOD_AUTHORIZATION_SOURCE
            or not isinstance(method_authorization.get("scope"), str)
            or not method_authorization["scope"].strip()):
        raise ValueError("to-RPT200 method authorization source or scope differs")
    if type(block.get("execution_approved")) is not bool:
        raise ValueError("to-RPT200 execution_approved must be boolean")
    if block["execution_approved"] is not True:
        raise ValueError("to-RPT200 execution_approved requires a separate numerical authorization")
    if block.get("budget_consumed") is not False:
        raise ValueError("to-RPT200 budget is consumed")
    authorization = block.get("authorization")
    if (not isinstance(authorization, dict)
            or not isinstance(authorization.get("source"), str)
            or not authorization["source"].strip()
            or not isinstance(authorization.get("scope"), str)
            or not authorization["scope"].strip()):
        raise ValueError("to-RPT200 requires a separate numerical execution authorization")

    if set(block) != TO_RPT200_AUTHORITY_FIELDS:
        raise ValueError("to-RPT200 contract contains missing or unregistered fields")
    expected = {
        "purpose": "cell_1_m101_to_rpt200_bounded_stage",
        "source_run": TO_RPT200_SOURCE_RUN,
        "source_m101_contract_sha256": TO_RPT200_SOURCE_M101_CONTRACT_SHA256,
        "source_execution_config_sha256": TO_RPT200_SOURCE_EXECUTION_CONFIG_SHA256,
        "source_tail_contract_sha256": TO_RPT200_SOURCE_TAIL_CONTRACT_SHA256,
        "first_m_cycle": 102,
        "last_m_cycle": 200,
        "maximum_m_cycle_attempts": 99,
        "rpt_cycle": 200,
        "maximum_rpt_protocol_attempts": 1,
        "maximum_rpt_batch_attempts": 38,
        "maximum_rpt_step_attempts": 144,
        "maximum_m201_attempts": 0,
        "negative_jtot_atol_a_m2": 1e-10,
        "base_atol": 1e-12,
    }
    for key, value in expected.items():
        actual = block.get(key)
        if (actual is not value if isinstance(value, bool)
                else (isinstance(actual, bool) or actual != value)):
            raise ValueError(f"to-RPT200 contract differs: {key}")
    if not isinstance(contract.get("positive_current_candidate"), dict):
        raise ValueError("to-RPT200 parent candidate contract is missing")
    expected_paths = {
        **{key: f"{TO_RPT200_SOURCE_RUN}/{filename}"
            for key, filename in TO_RPT200_SOURCE_ARTIFACT_FIELDS.items()},
        "source_state": f"{TO_RPT200_SOURCE_RUN}/m101_state.pkl",
    }
    for key, path in expected_paths.items():
        if block.get(key) != path:
            raise ValueError(f"to-RPT200 source path differs: {key}")
        digest = block.get(f"{key}_sha256")
        if (not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            raise ValueError(f"to-RPT200 source SHA is invalid: {key}")
    source_code = block.get("source_code_sha256")
    if not isinstance(source_code, dict) or set(source_code) != TO_RPT200_SOURCE_CODE_FILES:
        raise ValueError("to-RPT200 source-code SHA manifest differs")
    for relative, digest in source_code.items():
        path = (PROJECT_ROOT / relative).resolve()
        if (not path.is_relative_to(PROJECT_ROOT)
                or not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
                or _sha256(path) != digest):
            raise ValueError(f"to-RPT200 source-code SHA differs: {relative}")


def _validate_post_rpt_m101_authority(contract, block):
    """Fail closed on M101 execution before reading source JSON or native state."""
    if block.get("method_approved") is not True:
        raise ValueError("post-RPT M101 method must be approved")
    method_authorization = block.get("method_authorization")
    if (not isinstance(method_authorization, dict)
            or method_authorization.get("source") != M101_METHOD_AUTHORIZATION_SOURCE
            or not isinstance(method_authorization.get("scope"), str)
            or not method_authorization["scope"].strip()):
        raise ValueError("post-RPT M101 method authorization source or scope differs")
    if type(block.get("execution_approved")) is not bool:
        raise ValueError("post-RPT M101 execution_approved must be boolean")
    if block["execution_approved"] is not True:
        raise ValueError("post-RPT M101 execution_approved requires a separate numerical authorization")
    if block.get("budget_consumed") is not False:
        raise ValueError("post-RPT M101 budget is consumed")
    authorization = block.get("authorization")
    if (not isinstance(authorization, dict)
            or not isinstance(authorization.get("source"), str)
            or not authorization["source"].strip()
            or not isinstance(authorization.get("scope"), str)
            or not authorization["scope"].strip()):
        raise ValueError("post-RPT M101 requires separate numerical execution authorization")

    expected_fields = {
        "purpose", "method_approved", "method_authorization", "execution_approved",
        "authorization", "budget_consumed", "source_run", "source_tail_contract_sha256",
        "source_state", "source_state_sha256", "source_code_sha256",
        "negative_jtot_atol_a_m2", "base_atol",
        *(M101_SOURCE_ARTIFACT_FIELDS.keys()),
        *(f"{key}_sha256" for key in M101_SOURCE_ARTIFACT_FIELDS),
    }
    if set(block) != expected_fields:
        raise ValueError("post-RPT M101 continuation contract contains missing or unregistered fields")
    expected = {
        "purpose": M101_CONTINUATION_PURPOSE,
        "source_run": M101_SOURCE_RUN,
        "source_state": M101_SOURCE_STATE,
        "negative_jtot_atol_a_m2": 1e-10,
        "base_atol": 1e-12,
    }
    for key, value in expected.items():
        if block.get(key) != value:
            raise ValueError(f"post-RPT M101 continuation contract differs: {key}")
    if type(block.get("negative_jtot_atol_a_m2")) not in (int, float):
        raise ValueError("post-RPT M101 jtot component atol must be numeric")

    positive_current = contract.get("positive_current_candidate")
    tail = positive_current.get("rpt_tail") if isinstance(positive_current, dict) else None
    if not isinstance(tail, dict):
        raise ValueError("post-RPT M101 registered source tail contract is missing")
    budget = tail.get("budget_consumed", {})
    if (tail.get("execution_approved") is not False
            or not isinstance(budget, dict)
            or budget.get("slurm_job_id") != "39640"
            or budget.get("state") != "COMPLETED"
            or budget.get("unused_budget_reusable") is not False
            or tail.get("negative_jtot_atol_a_m2") != block["negative_jtot_atol_a_m2"]
            or tail.get("source_matched") is not False):
        raise ValueError("post-RPT M101 must bind the closed, non-reusable 39640 tail snapshot")
    if block.get("source_tail_contract_sha256") != _canonical_json_sha256(tail):
        raise ValueError("post-RPT M101 closed-tail canonical SHA differs")

    for key, filename in M101_SOURCE_ARTIFACT_FIELDS.items():
        expected_path = f"{M101_SOURCE_RUN}/{filename}"
        if block.get(key) != expected_path:
            raise ValueError(f"post-RPT M101 source artifact path differs: {key}")
        digest = block.get(f"{key}_sha256")
        if (not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            raise ValueError(f"post-RPT M101 source artifact SHA is invalid: {key}")
    state_sha = block.get("source_state_sha256")
    if (not isinstance(state_sha, str) or len(state_sha) != 64
            or any(character not in "0123456789abcdef" for character in state_sha)):
        raise ValueError("post-RPT M101 batch-19 state SHA is invalid")

    source_code = block.get("source_code_sha256")
    if not isinstance(source_code, dict) or set(source_code) != M101_SOURCE_CODE_FILES:
        raise ValueError("post-RPT M101 source-code SHA manifest differs")
    for relative, digest in source_code.items():
        path = (PROJECT_ROOT / relative).resolve()
        if (not path.is_relative_to(PROJECT_ROOT)
                or not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
                or _sha256(path) != digest):
            raise ValueError(f"post-RPT M101 source-code SHA differs: {relative}")


def _validate_material_porosity_m101_authority(contract, candidate, block):
    """Gate M101 on its own authorization and finalized 39945 material-tail bindings."""
    if (candidate.get("method_approved") is not True
            or candidate.get("candidate_default_enabled") is not False
            or candidate.get("native_reference_retained") is not True
            or candidate.get("external_ledger_or_physical_gates_changed") is not False
            or candidate.get("old_checkpoint_compatibility_assumed") is not False):
        raise ValueError("material-porosity candidate identity or default differs")
    if block.get("method_approved") is not True:
        raise ValueError("material post-RPT M101 method must be approved")
    method = block.get("method_authorization", {})
    if (method.get("source") != MATERIAL_CONTINUATION_METHOD_AUTHORIZATION_SOURCE
            or not isinstance(method.get("scope"), str) or not method["scope"].strip()):
        raise ValueError("material post-RPT M101 method authorization differs")
    if block.get("execution_approved") is not True:
        raise ValueError("material post-RPT M101 execution_approved requires separate numerical authorization")
    authorization = block.get("authorization")
    if (not isinstance(authorization, dict) or not authorization.get("source")
            or not authorization.get("scope")):
        raise ValueError("material post-RPT M101 requires separate numerical authorization")
    if block.get("budget_consumed") is not False:
        raise ValueError("material post-RPT M101 budget is consumed")

    tail = candidate.get("rpt_tail", {})
    budget = tail.get("budget_consumed", {})
    if (tail.get("material_volume_porosity_candidate") is not True
            or tail.get("execution_approved") is not False
            or budget.get("slurm_job_id") != "39945"
            or budget.get("terminal_state") != "COMPLETED"
            or budget.get("accepted_batches") != 20
            or budget.get("completed_steps") != 74
            or budget.get("m_cycle_attempts") != 0
            or budget.get("budget_closed") is not True
            or budget.get("unused_budget_reusable") is not False):
        raise ValueError("M101 source is not the closed 39945 material tail")
    expected = {
        "purpose": M101_CONTINUATION_PURPOSE, "source_job_id": "39945",
        "source_run": MATERIAL_M101_SOURCE_RUN,
        "source_tail_contract_sha256": _canonical_json_sha256(tail),
        "source_execution_config_sha256": budget.get("execution_config_sha256"),
        "material_volume_porosity_candidate": True,
        "source_rpt_protocol_attempts": 1, "source_accepted_batches": 20,
        "source_completed_steps": 74, "source_m_cycle_attempts": 0,
        "first_m_cycle": 101, "maximum_m_cycle_attempts": 1,
        "maximum_m101_named_steps": 6, "maximum_rpt_protocol_attempts": 0,
        "maximum_rpt_batch_attempts": 0, "maximum_rpt_step_attempts": 0,
        "maximum_m102_attempts": 0, "negative_jtot_atol_a_m2": 1e-10,
        "base_atol": 1e-12,
    }
    for key, value in expected.items():
        if block.get(key) != value:
            raise ValueError(f"material post-RPT M101 fixed scope differs: {key}")
    if block.get("source_binding_status") != "verified_39945_source":
        raise ValueError("material post-RPT M101 source SHA finalization is pending")

    expected_paths = {
        **{key: f"{MATERIAL_M101_SOURCE_RUN}/{name}"
            for key, name in TO_RPT200_SOURCE_ARTIFACT_FIELDS.items()},
        "source_state": f"{MATERIAL_M101_SOURCE_RUN}/rpt100_batch_19_state.pkl",
    }
    for key, source_path in expected_paths.items():
        digest = block.get(f"{key}_sha256")
        if (block.get(key) != source_path or not isinstance(digest, str)
                or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError(f"material post-RPT M101 source binding is incomplete: {key}")

    source_code = block.get("source_code_sha256", {})
    expected_code = set(tail.get("source_code_sha256", {})) | {
        "src/degradation/joule_mj1_checkpoint.py",
    }
    if set(source_code) != expected_code:
        raise ValueError("material post-RPT M101 source-code SHA manifest differs")
    for relative, digest in source_code.items():
        source = (PROJECT_ROOT / relative).resolve()
        if (not source.is_relative_to(PROJECT_ROOT) or not isinstance(digest, str)
                or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                or _sha256(source) != digest):
            raise ValueError(f"material post-RPT M101 source-code SHA differs: {relative}")


def _validate_material_porosity_to_rpt200_authority(contract, candidate, block):
    """Keep the material continuation closed until a completed same-model M101 exists."""
    if (candidate.get("method_approved") is not True
            or candidate.get("candidate_default_enabled") is not False):
        raise ValueError("material to-RPT200 candidate identity or default differs")
    if block.get("method_approved") is not True:
        raise ValueError("material to-RPT200 method must be approved")
    method = block.get("method_authorization", {})
    if (method.get("source") != MATERIAL_CONTINUATION_METHOD_AUTHORIZATION_SOURCE
            or not isinstance(method.get("scope"), str) or not method["scope"].strip()):
        raise ValueError("material to-RPT200 method authorization differs")
    if block.get("execution_approved") is not True:
        raise ValueError("material to-RPT200 execution_approved requires separate numerical authorization")
    authorization = block.get("authorization")
    if (not isinstance(authorization, dict) or not authorization.get("source")
            or not authorization.get("scope")):
        raise ValueError("material to-RPT200 requires separate numerical authorization")
    if block.get("budget_consumed") is not False:
        raise ValueError("material to-RPT200 budget is consumed")

    expected = {
        "purpose": "cell_1_m101_to_rpt200_bounded_stage",
        "material_volume_porosity_candidate": True,
        "first_m_cycle": 102, "last_m_cycle": 200,
        "maximum_m_cycle_attempts": 99, "rpt_cycle": 200,
        "maximum_rpt_protocol_attempts": 1, "maximum_rpt_batch_attempts": 38,
        "maximum_rpt_step_attempts": 144, "maximum_m201_attempts": 0,
        "negative_jtot_atol_a_m2": 1e-10, "base_atol": 1e-12,
    }
    for key, value in expected.items():
        if block.get(key) != value:
            raise ValueError(f"material to-RPT200 fixed scope differs: {key}")
    m101 = candidate.get("m101_continuation", {})
    if block.get("source_binding_status") != "verified_material_m101_source":
        source_fields = (
            "source_job_id", "source_run", "source_m101_contract_sha256",
            "source_closed_m101_contract_sha256",
            "source_execution_config_sha256", "source_tail_contract_sha256",
            "source_summary", "source_summary_sha256", "source_manifest",
            "source_manifest_sha256", "source_run_audit", "source_run_audit_sha256",
            "source_terminal_audit", "source_terminal_audit_sha256", "source_state",
            "source_state_sha256",
        )
        if any(block.get(key) is not None for key in source_fields):
            raise ValueError("material to-RPT200 source must remain unbound until M101 completes")
        raise ValueError("material to-RPT200 source binding is pending M101 execution")

    source_job_id, source_run = block.get("source_job_id"), block.get("source_run")
    execution_contract_sha = block.get("source_m101_contract_sha256")
    closed_contract_sha = block.get("source_closed_m101_contract_sha256")
    m101_budget = m101.get("budget_consumed", {})
    if (not isinstance(source_job_id, str) or not source_job_id.isdigit()
            or not isinstance(source_run, str) or source_run.rsplit("/", 1)[-1] != source_job_id
            or not isinstance(execution_contract_sha, str) or len(execution_contract_sha) != 64
            or any(c not in "0123456789abcdef" for c in execution_contract_sha)
            or closed_contract_sha != _canonical_json_sha256(m101)
            or block.get("source_tail_contract_sha256") != m101.get("source_tail_contract_sha256")):
        raise ValueError("material to-RPT200 source M101 identity differs")
    if (m101.get("execution_approved") is not False
            or not isinstance(m101.get("authorization"), dict)
            or not isinstance(m101_budget, dict)
            or m101_budget.get("slurm_job_id") != source_job_id
            or m101_budget.get("state") != "COMPLETED"
            or m101_budget.get("m_cycle_attempts") != 1
            or m101_budget.get("m101_completed_named_steps") != 6
            or m101_budget.get("accepted_M101_cycles") != 1
            or m101_budget.get("rpt_protocol_attempts") != 0
            or m101_budget.get("rpt_batch_attempts") != 0
            or m101_budget.get("unused_budget_reusable") is not False):
        raise ValueError("material to-RPT200 source requires a closed M101 budget with one six-step cycle")
    for key, filename in {**TO_RPT200_SOURCE_ARTIFACT_FIELDS,
                          "source_state": "m101_state.pkl"}.items():
        digest = block.get(f"{key}_sha256")
        if (block.get(key) != f"{source_run}/{filename}"
                or not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError(f"material to-RPT200 source binding is incomplete: {key}")
    source_code = block.get("source_code_sha256", {})
    expected_code = set(m101.get("source_code_sha256", {})) | {
        "src/degradation/joule_mj1_trajectory.py",
    }
    if set(source_code) != expected_code:
        raise ValueError("material to-RPT200 source-code SHA manifest is incomplete")
    for relative, digest in source_code.items():
        source = (PROJECT_ROOT / relative).resolve()
        if (not source.is_relative_to(PROJECT_ROOT) or not isinstance(digest, str)
                or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                or _sha256(source) != digest):
            raise ValueError(f"material to-RPT200 source-code SHA differs: {relative}")


def _load_material_porosity_to_rpt500_authority(path):
    path = path.resolve()
    if path != (PROJECT_ROOT / POSITIVE_CURRENT_TAIL_CONTRACT).resolve():
        raise ValueError(
            "material to-RPT500 --config must be the authoritative native-error-test contract"
        )
    contract = json.loads(path.read_text(encoding="utf-8"))
    positive = contract.get("positive_current_candidate")
    candidate = positive.get("material_porosity_candidate") if isinstance(positive, dict) else None
    block = candidate.get("to_rpt500") if isinstance(candidate, dict) else None
    if not isinstance(candidate, dict) or not isinstance(block, dict):
        raise ValueError("registered material-porosity to-RPT500 contract is missing")
    return contract, candidate, block


def _validate_material_porosity_to_rpt500_authority(contract, candidate, block):
    """Reject the closed budget before touching source artifacts or run inputs."""
    if type(block.get("execution_approved")) is not bool:
        raise ValueError("material to-RPT500 execution_approved must be boolean")
    if block["execution_approved"] is not True:
        raise ValueError(
            "material to-RPT500 execution_approved requires a separate numerical authorization"
        )
    authorization = block.get("authorization")
    if (not isinstance(authorization, dict)
            or not isinstance(authorization.get("source"), str)
            or not authorization["source"].strip()
            or not isinstance(authorization.get("scope"), str)
            or not authorization["scope"].strip()):
        raise ValueError("material to-RPT500 requires a separate numerical authorization")
    if block.get("budget_consumed") is not False:
        raise ValueError("material to-RPT500 budget is consumed")
    if (candidate.get("method_approved") is not True
            or candidate.get("candidate_default_enabled") is not False
            or block.get("method_approved") is not True):
        raise ValueError("material to-RPT500 candidate/method identity differs")

    expected_fields = {
        "authorization", "base_atol", "budget_consumed", "conditioned_prefix_not_simulated",
        "execution_approved", "first_m_cycle", "full_144_step_measured_replay",
        "full_cell_1_trajectory_complete", "last_m_cycle", "material_volume_porosity_candidate",
        "maximum_m501_attempts", "maximum_m_cycle_attempts", "maximum_m_cycle_number",
        "maximum_m_step_attempts", "maximum_rpt_batch_attempts", "maximum_rpt_protocol_attempts",
        "maximum_rpt_step_attempts", "method_approved", "method_authorization",
        "negative_jtot_atol_a_m2", "parameter_bundle_sha256", "purpose", "resource_scope",
        "rpt_cycles", "source_binding_status", "source_case", "source_closed_m101_contract_sha256",
        "source_code_sha256", "source_execution_config_sha256", "source_final_batch_artifact",
        "source_final_batch_artifact_sha256", "source_full_rpt_protocol_complete", "source_job_id",
        "source_m101_contract_sha256", "source_manifest", "source_manifest_sha256", "source_matched",
        "source_reference_id", "source_rpt200_batches", "source_rpt200_steps", "source_run",
        "source_run_audit", "source_run_audit_sha256", "source_solver_recipe_sha256", "source_state",
        "source_state_position", "source_state_sha256", "source_summary", "source_summary_sha256",
        "source_tail_contract_sha256", "source_terminal_audit", "source_terminal_audit_sha256",
        "source_to_rpt200_closed_contract_sha256", "source_to_rpt200_execution_contract_sha256",
        "stop_on_first_failure",
    }
    if set(block) != expected_fields:
        raise ValueError("material to-RPT500 contract has missing or unregistered fields")
    method = block.get("method_authorization")
    if (not isinstance(method, dict)
            or not isinstance(method.get("source"), str)
            or not method["source"].strip()
            or not isinstance(method.get("scope"), str)
            or not method["scope"].strip()):
        raise ValueError("material to-RPT500 method authorization source or scope differs")

    expected = {
        "purpose": "cell_1_rpt200_to_rpt500_bounded_stage",
        "source_binding_status": "verified_material_RPT200_source",
        "source_job_id": "40113",
        "source_run": TO_RPT500_SOURCE_RUN,
        "source_case": "material_volume_porosity_candidate",
        "material_volume_porosity_candidate": True,
        "source_state_position": "completed_dfn_cycle_before_accepted_boundary_remap",
        "source_reference_id": "cell_1_fresh_first_logged_voltage",
        "source_full_rpt_protocol_complete": True,
        "source_rpt200_batches": 38,
        "source_rpt200_steps": 144,
        "source_solver_recipe_sha256": "f291dcd0130d5d440a597765cd4ea09d38659edfac7ba138f897c258aa81d56c",
        "first_m_cycle": 201,
        "last_m_cycle": 500,
        "maximum_m_cycle_attempts": 300,
        "maximum_m_step_attempts": 1800,
        "rpt_cycles": [300, 400, 500],
        "maximum_rpt_protocol_attempts": 3,
        "maximum_rpt_batch_attempts": 114,
        "maximum_rpt_step_attempts": 432,
        "maximum_m_cycle_number": 500,
        "maximum_m501_attempts": 0,
        "negative_jtot_atol_a_m2": 1e-10,
        "base_atol": 1e-12,
        "stop_on_first_failure": True,
        "conditioned_prefix_not_simulated": True,
        "full_144_step_measured_replay": False,
        "source_matched": False,
        "full_cell_1_trajectory_complete": False,
        "resource_scope": {
            "partition": "CPUcompute", "node": "c9", "cpus_per_task": 4,
            "time_limit": "24:00:00", "requeue": False,
        },
    }
    for key, value in expected.items():
        actual = block.get(key)
        if type(value) is bool:
            differs = actual is not value
        else:
            differs = actual != value
        if differs:
            raise ValueError(f"material to-RPT500 fixed scope differs: {key}")

    hashes = {
        key: block.get(key)
        for key in (
            "source_to_rpt200_execution_contract_sha256", "source_to_rpt200_closed_contract_sha256",
            "source_execution_config_sha256", "source_m101_contract_sha256",
            "source_closed_m101_contract_sha256", "source_tail_contract_sha256",
            "source_solver_recipe_sha256", "source_summary_sha256", "source_manifest_sha256",
            "source_run_audit_sha256", "source_terminal_audit_sha256",
            "source_final_batch_artifact_sha256", "source_state_sha256",
        )
    }
    for key, digest in hashes.items():
        if (not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            raise ValueError(f"material to-RPT500 source SHA is invalid: {key}")
    if (block["source_to_rpt200_execution_contract_sha256"]
            == block["source_to_rpt200_closed_contract_sha256"]
            or block["source_m101_contract_sha256"]
            == block["source_closed_m101_contract_sha256"]):
        raise ValueError("to-RPT500 execution and closed canonical source hashes must stay distinct")

    if (block.get("source_summary") != f"{TO_RPT500_SOURCE_RUN}/summary.json"
            or block.get("source_manifest") != f"{TO_RPT500_SOURCE_RUN}/source_manifest.json"
            or block.get("source_run_audit") != f"{TO_RPT500_SOURCE_RUN}/run_audit.json"
            or block.get("source_terminal_audit") != f"{TO_RPT500_SOURCE_RUN}/terminal_audit.json"
            or block.get("source_final_batch_artifact")
                != f"{TO_RPT500_SOURCE_RUN}/rpt200_batch_37.json"
            or block.get("source_state") != f"{TO_RPT500_SOURCE_RUN}/rpt200_batch_37_state.pkl"):
        raise ValueError("material to-RPT500 source paths differ from the completed RPT200 endpoint")
    bundle = block.get("parameter_bundle_sha256")
    if (not isinstance(bundle, dict) or set(bundle) != {"posterior_sha256", "observation_sha256"}
            or any(not isinstance(value, str) or len(value) != 64
                   or any(character not in "0123456789abcdef" for character in value)
                   for value in bundle.values())):
        raise ValueError("material to-RPT500 parameter bundle hashes are invalid")

    source_code = block.get("source_code_sha256")
    if (not isinstance(source_code, dict)
            or not TO_RPT500_REQUIRED_SOURCE_CODE.issubset(source_code)):
        raise ValueError("material to-RPT500 source-code SHA manifest is incomplete")
    for relative, digest in source_code.items():
        source = (PROJECT_ROOT / relative).resolve()
        if (not source.is_relative_to(PROJECT_ROOT) or not source.is_file()
                or not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
                or _sha256(source) != digest):
            raise ValueError(f"material to-RPT500 source-code SHA differs: {relative}")

    material = contract.get("positive_current_candidate", {}).get("material_porosity_candidate", {})
    completed_to_rpt200 = material.get("to_rpt200", {})
    completed_budget = completed_to_rpt200.get("budget_consumed", {})
    if (_canonical_json_sha256(material.get("m101_continuation", {}))
            != block["source_closed_m101_contract_sha256"]
            or _canonical_json_sha256(completed_to_rpt200)
            != block["source_to_rpt200_closed_contract_sha256"]
            or completed_to_rpt200.get("execution_approved") is not False
            or not isinstance(completed_to_rpt200.get("authorization"), dict)
            or completed_budget.get("slurm_job_id") != "40113"
            or completed_budget.get("state") != "COMPLETED"
            or completed_budget.get("exit_code") != "0:0"
            or completed_budget.get("M_attempts") != 99
            or completed_budget.get("M_accepted") != 99
            or completed_budget.get("M_named_events") != 594
            or completed_budget.get("rpt_protocol_attempts") != 1
            or completed_budget.get("RPT_batch_attempts") != 38
            or completed_budget.get("RPT_batches_accepted") != 38
            or completed_budget.get("RPT_completed_named_steps") != 144
            or completed_budget.get("RPT200_complete") is not True
            or completed_budget.get("M201_attempts") != 0
            or completed_budget.get("training") != 0
            or completed_budget.get("budget_closed") is not True
            or completed_budget.get("unused_budget_reusable") is not False):
        raise ValueError("material to-RPT500 closed-source canonicals differ")


def _read_material_to_rpt500_source_json(authority, key, run_path):
    relative = authority.get(key)
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"material to-RPT500 source is missing {key}")
    path = (PROJECT_ROOT / relative).resolve()
    if not path.is_relative_to(run_path):
        raise ValueError(f"material to-RPT500 source path escapes the accepted run: {key}")
    if _sha256(path) != authority.get(f"{key}_sha256"):
        raise ValueError(f"material to-RPT500 source SHA differs: {key}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"material to-RPT500 source JSON must be an object: {key}")
    return path, payload


def _load_material_porosity_to_rpt500_source_metadata(authority, loaded, reference):
    """Validate the complete accepted RPT200 JSON chain before native state loading."""
    run_path = (PROJECT_ROOT / authority["source_run"]).resolve()
    if not run_path.is_relative_to(PROJECT_ROOT) or not run_path.is_dir():
        raise ValueError("material to-RPT500 source run is missing or outside the project")
    artifacts = {
        key: _read_material_to_rpt500_source_json(authority, key, run_path)[1]
        for key in TO_RPT500_SOURCE_ARTIFACTS
    }
    summary = artifacts["source_summary"]
    manifest = artifacts["source_manifest"]
    run_audit = artifacts["source_run_audit"]
    terminal = artifacts["source_terminal_audit"]
    final_batch = artifacts["source_final_batch_artifact"]
    solver_provenance = manifest.get("expected_solver_provenance")
    identity = run_audit.get("execution_identity", {})
    execution_result = run_audit.get("execution_result", {})
    if (manifest.get("slurm_job_id") != authority["source_job_id"]
            or manifest.get("config_sha256") != authority["source_execution_config_sha256"]
            or manifest.get("to_rpt200_contract_sha256")
                != authority["source_to_rpt200_execution_contract_sha256"]
            or manifest.get("source_m101_contract_sha256")
                != authority["source_m101_contract_sha256"]
            or manifest.get("source_closed_m101_contract_sha256")
                != authority["source_closed_m101_contract_sha256"]
            or manifest.get("source_tail_contract_sha256") != authority["source_tail_contract_sha256"]
            or manifest.get("solver_recipe_sha256") != authority["source_solver_recipe_sha256"]
            or manifest.get("source_case") != "material_volume_porosity_candidate"
            or manifest.get("material_volume_porosity_candidate") is not True
            or summary.get("status") != "completed_to_rpt200"
            or summary.get("material_volume_porosity_candidate") is not True
            or summary.get("rpt200_full_protocol_complete") is not True
            or summary.get("source_state_sha256")
                != manifest.get("source_checkpoint_metadata", {}).get("source_state_sha256")
            or summary.get("solver_provenance") != solver_provenance
            or identity.get("job_id") != authority["source_job_id"]
            or identity.get("config_sha256_execution_expected")
                != authority["source_execution_config_sha256"]
            or identity.get("to_rpt200_contract_sha256")
                != authority["source_to_rpt200_execution_contract_sha256"]
            or run_audit.get("job_id") != authority["source_job_id"]
            or run_audit.get("status") != "completed_to_rpt200_technical_stage"
            or run_audit.get("kind") != "post_completed_M101_to_RPT200_run_audit"
            or execution_result.get("summary_status") != "completed_to_rpt200"
            or execution_result.get("material_volume_porosity_candidate") is not True):
        raise ValueError("40113 summary, manifest, and run audit do not identify the accepted material RPT200 source")
    if (terminal.get("kind") != "material_M102_to_RPT200_terminal_audit"
            or terminal.get("job_id") != authority["source_job_id"]
            or terminal.get("execution_config_sha256")
                != authority["source_execution_config_sha256"]
            or terminal.get("execution_to_rpt200_contract_sha256")
                != authority["source_to_rpt200_execution_contract_sha256"]
            or terminal.get("closed_to_rpt200_contract_sha256")
                != authority["source_to_rpt200_closed_contract_sha256"]
            or terminal.get("budget_closed") is not True
            or terminal.get("unused_budget_reusable") is not False
            or terminal.get("slurm", {}).get("state") != "COMPLETED"
            or terminal.get("slurm", {}).get("exit_code") != "0:0"
            or terminal.get("slurm", {}).get("node") != "c9"
            or terminal.get("slurm", {}).get("partition") != "CPUcompute"
            or terminal.get("slurm", {}).get("allocated_cpus") != 4):
        raise ValueError("40113 terminal audit does not establish a closed accepted CPUcompute run")
    for filename, key in (
        ("summary.json", "source_summary"),
        ("source_manifest.json", "source_manifest"),
        ("run_audit.json", "source_run_audit"),
    ):
        if terminal.get("sha256", {}).get(filename) != authority[f"{key}_sha256"]:
            raise ValueError(f"40113 terminal audit SHA differs: {filename}")
    artifact_record = final_batch.get("record")
    final_state = final_batch.get("continuation_state")
    relative_state = Path(authority["source_state"]).relative_to(Path(authority["source_run"])).as_posix()
    if (final_batch.get("kind") != "accepted_rpt200_batch"
            or final_batch.get("name") != "rpt200_batch_37"
            or not isinstance(artifact_record, dict)
            or artifact_record.get("rpt_cycle") != 200
            or artifact_record.get("batch", {}).get("batch_index") != 37
            or artifact_record.get("accepted_for_continuation") is not True
            or not isinstance(final_state, dict)
            or final_state.get("path") != relative_state
            or final_state.get("sha256") != authority["source_state_sha256"]):
        raise ValueError("40113 final RPT200 batch artifact does not bind the accepted batch-37 state")
    if not isinstance(solver_provenance, dict) or solver_provenance != summary.get("solver_provenance"):
        raise ValueError("40113 source IDAKLU provenance is missing or inconsistent")

    validation = validate_completed_rpt200_checkpoint(
        summary,
        manifest,
        amount_tolerance_mol=loaded["domain"]["amount_tolerance_mol"],
        source_state_path=relative_state,
        source_state_sha256=authority["source_state_sha256"],
        expected_source_job_id=authority["source_job_id"],
        expected_execution_config_sha256=authority["source_execution_config_sha256"],
        expected_to_rpt200_contract_sha256=authority[
            "source_to_rpt200_execution_contract_sha256"],
        expected_m101_contract_sha256=authority["source_m101_contract_sha256"],
        expected_closed_m101_contract_sha256=authority[
            "source_closed_m101_contract_sha256"],
        expected_source_tail_contract_sha256=authority["source_tail_contract_sha256"],
        expected_solver_recipe_sha256=authority["source_solver_recipe_sha256"],
        expected_solver_provenance=solver_provenance,
        material_volume_porosity_candidate=True,
        rpt_reference=reference,
    )
    return {
        **artifacts,
        "source_path": str(run_path),
        "source_validation": "json_only_complete_material_rpt200_chain_passed",
        "source_validation_record": validation,
        "solver_provenance": solver_provenance,
        "solver_recipe_sha256": authority["source_solver_recipe_sha256"],
        "expected_execution_config_sha256": authority["source_execution_config_sha256"],
        "posterior_sha256": manifest["parameter_bundle_sha256"]["posterior_sha256"],
        "observation_sha256": manifest["parameter_bundle_sha256"]["observation_sha256"],
        "final_batch_state_sha256": authority["source_state_sha256"],
    }


def _require_material_porosity_rpt500_job(authority):
    _require_compute_job()
    if os.getenv("SLURMD_NODENAME") != authority["resource_scope"]["node"]:
        raise ValueError(
            f"material to-RPT500 requires the registered CPUcompute node "
            f"{authority['resource_scope']['node']}"
        )


def _write_post_rpt_m101_manifest(
    output, args, authority, source_metadata, checkpoint, bundle, versions, solver_provenance,
):
    checkpoint_record = checkpoint.record
    material_candidate = authority.get("material_volume_porosity_candidate") is True
    manifest = {
        "stage": "before_first_m101_numerical_attempt",
        "purpose": authority["purpose"],
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True,
        ).strip(),
        "config_sha256": _sha256(args.config),
        "m101_contract_sha256": _canonical_json_sha256(authority),
        "method_authorization": authority["method_authorization"],
        "execution_authorization": authority["authorization"],
        "source_tail_contract_sha256": authority["source_tail_contract_sha256"],
        "source_run": authority["source_run"],
        "source_job_id": authority.get("source_job_id", "39640"),
        "source_case": (
            "material_volume_porosity_candidate" if material_candidate
            else "positive_current_candidate"
        ),
        "source_execution_config_sha256": source_metadata[
            "expected_execution_config_sha256"],
        "source_artifacts": {
            **{
                key: {"path": authority[key], "sha256": authority[f"{key}_sha256"]}
                for key in M101_SOURCE_ARTIFACT_FIELDS
            },
            "source_state": {"path": authority["source_state"],
                "sha256": authority["source_state_sha256"]},
        },
        "source_state_unpickled": True,
        "source_full_tail_provenance": checkpoint.provenance,
        "source_final_batch_provenance": checkpoint.record["forward"][
            "continuation_state_provenance"],
        "source_checkpoint_metadata": checkpoint.source_metadata,
        "source_checkpoint_record_sha256": _canonical_json_sha256(checkpoint_record),
        "source_tail_qualifications": {
            "conditioned_prefix_not_simulated": True,
            "full_144_step_replay_complete": False,
            "source_matched": False,
            "source_eligible_next_m": True,
            "old_m_execution_authorized": False,
        },
        "parameter_bundle_sha256": {
            key: bundle[key] for key in ("posterior_sha256", "observation_sha256")
        },
        "solver_runtime_versions": versions,
        "solver_recipe_source": source_metadata["solver_recipe_source"],
        "solver_recipe_sha256": source_metadata["solver_recipe_sha256"],
        "solver_provenance": solver_provenance,
        "m101_component_atol": {
            "negative_jtot_atol_a_m2": authority["negative_jtot_atol_a_m2"],
            "base_atol": authority["base_atol"],
            "cv_current_atol": authority["base_atol"],
            "target_mapping": "five negative-electrode jtot y_slices identities per discrete model",
            "unchanged_count_rule": "actual_state_count_minus_five",
            "allow_cv": True,
            "error_control_changed": True,
            "atol_error_weight_effect": (
                "per-model atol enters IDAS error weights and may affect NLS/IC and LTE decisions"
            ),
            "root_and_calc_ic_options_changed": False,
            "numerical_path_equivalence_claimed": False,
            "precision_equivalence_claimed": False,
        },
        "scope": {
            "rpt_protocol_attempts": 0,
            "rpt_batch_attempts": 0,
            "m_cycle_attempts": 1,
            "m101_named_step_limit": 6,
            "retry_or_replacement_attempts": 0,
            "training": 0,
            "production_solver_switched": False,
            "m102_execution_authorized": False,
        },
        "runtime_sources_sha256": {
            relative: _sha256(PROJECT_ROOT / relative)
            for relative in sorted(M101_SOURCE_CODE_FILES | set(
                authority.get("source_code_sha256", {})))
        },
    }
    if material_candidate:
        manifest.update({
            "material_volume_porosity_candidate": True,
            "material_porosity_method_authorization": authority["method_authorization"],
            "source_qualification": source_metadata["source_qualification"],
            "source_runtime_warning_audit": source_metadata["runtime_warning_audit"],
        })
    _publish(output / "source_manifest.json", manifest)


def _run_post_rpt_m101(args, authority, loaded, source_metadata, checkpoint,
                       candidate, template, bundle, versions):
    import pybamm

    output = args.output_dir.resolve()
    if output.exists() and any(path.name != "README.md" for path in output.iterdir()):
        raise FileExistsError("post-RPT M101 output already contains run artifacts")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution_claim.json").open("x", encoding="utf-8") as handle:
        json.dump({
            "slurm_job_id": os.environ["SLURM_JOB_ID"],
            "config_sha256": _sha256(args.config),
            "m101_contract_sha256": _canonical_json_sha256(authority),
            "source_tail_contract_sha256": authority["source_tail_contract_sha256"],
            "source_execution_config_sha256": source_metadata[
                "expected_execution_config_sha256"],
        }, handle, allow_nan=False)
    if not (output / "README.md").exists():
        (output / "README.md").write_text(
            "# Post-RPT M101 技术续接\n\n"
            f"从已完成的 {authority.get('source_job_id', '39640')} RPT100 条件尾段 batch 19 接续一次 M101；本运行不重跑 RPT，"
            "成功也不授权 M102 或生产 solver 切换。\n",
            encoding="utf-8",
        )

    material_candidate = authority.get("material_volume_porosity_candidate") is True
    summary = {
        "purpose": authority["purpose"], "mode": "post_rpt_m101",
        "status": "initializing", "rpt_protocol_attempts": 0,
        "rpt_batch_attempts": 0, "m_cycle_attempts": 0,
        "m101_step_attempts": 0, "m101_completed_named_steps": 0,
        "negative_jtot_atol_a_m2": authority["negative_jtot_atol_a_m2"],
        "base_atol": authority["base_atol"], "negative_jtot_atol_audit": [],
        "source_tail_contract_sha256": authority["source_tail_contract_sha256"],
        "source_execution_config_sha256": source_metadata[
            "expected_execution_config_sha256"],
        "source_job_id": authority.get("source_job_id", "39640"), "source_batch_index": 19,
        "source_full_tail_provenance": checkpoint.provenance,
        "source_final_batch_provenance": checkpoint.record["forward"][
            "continuation_state_provenance"],
        "conditioned_prefix_not_simulated": True,
        "full_144_step_replay_complete": False,
        "full_rpt_protocol_complete": True,
        "rpt_replayed": False, "source_matched": False,
        "parameter_truth_available": False, "verdict_emitted": False,
        "m102_attempts": 0, "m102_execution_authorized": False,
        "production_solver_switched": False,
        "error_control_changed": True,
        "atol_error_weight_effect": (
            "per-model atol enters IDAS error weights and may affect NLS/IC and LTE decisions"
        ),
        "root_and_calc_ic_options_changed": False,
        "numerical_path_equivalence_claimed": False,
        "precision_equivalence_claimed": False,
        "solver_provenance": None,
        "source_warnings": source_metadata.get(
            "source_warnings", source_metadata["source_run_audit"].get("warnings", [])),
        "attempts": [{"case": "M101", "cycles": []}],
        "solver_progress": None,
    }
    if material_candidate:
        summary.update({
            "material_volume_porosity_candidate": True,
            "material_porosity_method_authorization": authority["method_authorization"],
            "source_qualification": source_metadata["source_qualification"],
            "source_runtime_warning_audit": source_metadata["runtime_warning_audit"],
        })
    attempt = summary["attempts"][0]
    arrays = {}
    path = output / "summary.json"
    _publish(path, summary)
    solver_state = {"provenance": None}
    runner = None

    try:
        with corrected_spatial_averages():
            def solver_factory():
                from scripts.joule_mj1_7d_rpt_diagnostic import _make_solver

                solver_contract = dict(loaded["derivative_context"])
                solver_contract.update(
                    execution_approved=True,
                    execution_authorization=authority["authorization"],
                    budget_consumed=False,
                )
                solver, provenance = _make_solver(
                    pybamm, solver_contract, loaded["base"], versions=versions,
                )
                expected = source_metadata["solver_provenance"]
                if json.dumps(provenance, sort_keys=True, allow_nan=False) != json.dumps(
                        expected, sort_keys=True, allow_nan=False):
                    raise ValueError("M101 public IDAKLU solver provenance differs from completed RPT100")
                if solver_state["provenance"] is None:
                    solver_state["provenance"] = provenance
                    summary["solver_provenance"] = provenance
                elif json.dumps(provenance, sort_keys=True, allow_nan=False) != json.dumps(
                        solver_state["provenance"], sort_keys=True, allow_nan=False):
                    raise ValueError("M101 IDAKLU provenance changed during the cycle")
                return solver

            def progress(event):
                if event.get("event") == "solver_step_started":
                    summary["m101_step_attempts"] += 1
                    if summary["m101_step_attempts"] > 6:
                        raise RuntimeError("M101 exceeded the six named-step limit")
                if runner is not None:
                    summary["negative_jtot_atol_audit"] = list(
                        getattr(runner, "negative_jtot_atol_audit", []))
                summary["solver_progress"] = {
                    **event, "stage": "m101", "nominal_cycle_number": 101,
                }
                _publish(path, summary)

            runner = JouleMj1WettedDomainForward(
                full_parameter_values=candidate.parameter_values,
                log10_7d_parameters=loaded["base"]["seven_d_log10"],
                solver=solver_factory(), handoff=checkpoint.handoff,
                max_step_duration=template.max_step_duration, var_pts=template.var_pts,
                amount_tolerance_mol=loaded["domain"]["amount_tolerance_mol"],
                volume_tolerance_m3=loaded["domain"]["volume_tolerance_m3"],
                progress_callback=progress, positive_current_candidate=True,
                negative_jtot_atol_a_m2=authority["negative_jtot_atol_a_m2"],
                negative_jtot_atol_allow_cv=True,
                material_volume_porosity_candidate=material_candidate,
            )
            _write_post_rpt_m101_manifest(
                output, args, authority, source_metadata, checkpoint, bundle, versions,
                solver_state["provenance"],
            )
            summary.update(status="m101_running", m_cycle_attempts=1,
                solver_progress=None)
            _publish(path, summary)
            coupled = runner.run_coupled_m_cycle(
                cycle_number=101,
                starting_solution=checkpoint.native_state,
                starting_state_provenance=checkpoint.provenance,
                boundary=checkpoint.boundary,
                mechanical_lam_increment_mol=checkpoint.mechanical_lam_increment_mol,
                ec_partial_molar_volume_m3_mol=(
                    loaded["domain"]["ec_partial_molar_volume_m3_mol"]),
            )
            audit = list(runner.negative_jtot_atol_audit)
            summary["negative_jtot_atol_audit"] = audit
            solved = coupled.pop("forward")
            record = {
                key: asdict(value) if hasattr(value, "__dataclass_fields__") else value
                for key, value in coupled.items()
            }
            record["negative_jtot_atol_audit"] = audit
            record["forward"] = _record(solved, "m101", arrays)
            attempt["cycles"].append(record)
            summary["m101_completed_named_steps"] = solved.get("completed_event_count", 0)
            m_steps = cycle_step_list("M")
            audit_ok = _negative_jtot_atol_audit_matches_batch(
                audit, {"steps": m_steps}, authority["negative_jtot_atol_a_m2"])
            named_steps_ok = (
                summary["m101_step_attempts"] == 6
                and solved.get("status") == "completed"
                and solved.get("cell_id") == 1
                and solved.get("cycle_number") == 101
                and solved.get("protocol_code") == "M"
                and solved.get("completed_event_count") == 6
                and solved.get("all_named_events_completed") is True
                and isinstance(solved.get("step_results"), list)
                and len(solved["step_results"]) == 6
                and [step.get("phase") for step in solved["step_results"]]
                    == [step["phase"] for step in m_steps]
                and all(step.get("event_completed") is True
                    for step in solved["step_results"])
                and (not material_candidate
                    or solved.get("continuation_state_provenance", {}).get(
                        "material_volume_porosity_candidate") is True)
                and (not material_candidate
                    or solved.get("material_volume_porosity_candidate") is True)
            )
            physical_gates_ok = (
                record.get("status") == "completed"
                and record.get("boundary_update", {}).get("accepted") is True
                and record.get("dryout_observables", {}).get("physical_state_valid") is True
                and isinstance(record.get("whole_cell_lithium_balance_residual_mol"), (int, float))
                and abs(record["whole_cell_lithium_balance_residual_mol"])
                    <= loaded["domain"]["amount_tolerance_mol"]
            )
            if not record.get("accepted_for_continuation"):
                summary.update(status="stopped_at_m101_failure", solver_progress=None)
            elif not audit_ok or not named_steps_ok or not physical_gates_ok:
                record["source_coupled_acceptance"] = True
                record["accepted_for_continuation"] = False
                record["status"] = "m101_acceptance_rejected"
                summary.update(
                    status="m101_acceptance_rejected",
                    failure_message=(
                        "M101 requires six named events, six matching jtot-atol audits, "
                        "and the original coupled physical gates"
                    ),
                    solver_progress=None,
                )
            else:
                _save_accepted_response_state(solved, record, output, "m101")
                np.savez_compressed(output / "trajectories.npz", **arrays)
                summary.update(
                    status="completed_m101_technical_cycle",
                    m101_complete=True,
                    m101_completed_named_steps=6,
                    m102_eligible=False,
                    solver_progress=None,
                    continuation_state_provenance=solved.get(
                        "continuation_state_provenance"),
                )
            _publish(path, summary)
    except Exception as exc:
        summary.update(status="execution_error", failure_message=f"{type(exc).__name__}: {exc}",
            failure_traceback=traceback.format_exc(), solver_progress=None)
    _publish(path, summary)
    return 0 if summary["status"] == "completed_m101_technical_cycle" else 1


def _load_post_rpt_m101_source_metadata(authority, tail, loaded):
    """Validate only the source-run sidecars; the checkpoint loader owns the tail gate."""
    artifacts = {
        key: _read_tail_contract_json(authority, key)[1]
        for key in M101_SOURCE_ARTIFACT_FIELDS if key != "source_summary"
    }
    manifest = artifacts["source_manifest"]
    run_audit = artifacts["source_run_audit"]
    terminal = artifacts["source_terminal_audit"]
    expected_execution_config_sha256 = manifest.get("config_sha256")
    expected_hash = lambda value: isinstance(value, str) and len(value) == 64
    if (not expected_hash(expected_execution_config_sha256)
            or manifest.get("tail_contract_sha256") != expected_execution_config_sha256
            or terminal.get("execution_config_sha256") != expected_execution_config_sha256
            or manifest.get("slurm_job_id") != "39640"
            or manifest.get("purpose") != "cell_1_positive_current_rpt100_tail"
            or manifest.get("reference_state_file_read") is not False
            or manifest.get("solver_recipe_sha256")
                != tail["base_derivative_context_contract_sha256"]):
        raise ValueError("39640 source manifest or execution SHA identity differs")
    actual_counts = terminal.get("actual_counts", {})
    slurm = terminal.get("slurm", {})
    qualification = terminal.get("qualification", {})
    if (terminal.get("kind") != "completed_uniform_RPT100_tail_terminal_audit"
            or terminal.get("job_id") != "39640"
            or terminal.get("budget_closed") is not True
            or terminal.get("unused_budget_reusable") is not False
            or slurm.get("state") != "COMPLETED"
            or slurm.get("exit_code") != "0:0"
            or slurm.get("node") != "c10"
            or slurm.get("partition") != "CPUcompute"
            or actual_counts.get("m_cycle_attempts") != 0
            or actual_counts.get("unused_budget_reusable") is not False
            or qualification.get("eligible_next_M") is not True
            or qualification.get("M_executed") is not False
            or qualification.get("source_matched") is not False
            or qualification.get("conditioned_prefix_not_simulated") is not True
            or qualification.get("full_144_step_measured_replay") is not False):
        raise ValueError("39640 terminal audit is not a closed zero-M source")
    expected_artifact_hashes = {
        "summary.json": authority["source_summary_sha256"],
        "source_manifest.json": authority["source_manifest_sha256"],
        "run_audit.json": authority["source_run_audit_sha256"],
    }
    if any(terminal.get("sha256", {}).get(name) != digest
            for name, digest in expected_artifact_hashes.items()):
        raise ValueError("39640 terminal audit artifact SHA bindings differ")
    checkpoints = run_audit.get("accepted_checkpoints")
    if (run_audit.get("kind") != "completed_uniform_RPT100_conditioned_tail_run_audit"
            or run_audit.get("job_id") != "39640"
            or run_audit.get("accepted_batches") != 20
            or run_audit.get("completed_named_steps") != 74
            or run_audit.get("all_physical_and_boundary_gates_passed") is not True
            or run_audit.get("all74_component_atol_audits_verified") is not True
            or run_audit.get("jtot_atol_a_m2") != authority["negative_jtot_atol_a_m2"]
            or run_audit.get("other_raw_coordinate_atol") != authority["base_atol"]
            or run_audit.get("all36_options_match") is not True
            or run_audit.get("eligible_next_m") is not True
            or run_audit.get("M_execution_authorized") is not False
            or run_audit.get("M_attempts") != 0
            or run_audit.get("conditioned_prefix_not_simulated") is not True
            or run_audit.get("source_matched") is not False
            or not isinstance(checkpoints, list) or len(checkpoints) != 20
            or checkpoints[-1].get("batch_index") != 19
            or checkpoints[-1].get("path") != "rpt100_batch_19_state.pkl"
            or checkpoints[-1].get("sha256") != authority["source_state_sha256"]
            or checkpoints[-1].get("round_trip_verified") is not True):
        raise ValueError("39640 run audit does not bind the accepted batch-19 state")

    solver_provenance = manifest.get("solver_provenance")
    expected_solver = loaded["derivative_context"]["effective_solver"]
    if (not isinstance(solver_provenance, dict)
            or solver_provenance.get("kind") != "IDAKLUSolver"
            or solver_provenance.get("rtol") != 1e-7
            or solver_provenance.get("atol") != 1e-12
            or solver_provenance.get("versions") != expected_solver["versions"]
            or solver_provenance.get("effective_options") != expected_solver[
                "effective_options"]
            or len(solver_provenance.get("effective_options", {})) != 36
            or solver_provenance["effective_options"].get("calc_ic") is not True):
        raise ValueError("39640 source solver provenance differs from the registered IDAKLU recipe")

    runtime_sources = manifest.get("runtime_sources_sha256", {})
    source_code_sha256 = authority["source_code_sha256"]
    for relative in M101_SOURCE_CODE_FILES - M101_ADAPTATION_SOURCE_FILES:
        if runtime_sources.get(relative) != source_code_sha256[relative]:
            raise ValueError(f"39640 physical runtime source drift is not approved: {relative}")

    return {
        **artifacts,
        "expected_execution_config_sha256": expected_execution_config_sha256,
        "posterior_sha256": manifest["posterior_sha256"],
        "observation_sha256": manifest["observation_sha256"],
        "solver_provenance": solver_provenance,
        "solver_recipe_source": tail["base_derivative_context_contract"],
        "solver_recipe_sha256": tail["base_derivative_context_contract_sha256"],
        "source_tail_contract_sha256": authority["source_tail_contract_sha256"],
    }


def _load_material_porosity_m101_source_metadata(authority, material_tail, loaded):
    """Check 39945 sidecars and its batch-19 SHA; the state remains unopened here."""
    root = (PROJECT_ROOT / MATERIAL_M101_SOURCE_RUN).resolve()
    artifacts = {}
    for key, filename in TO_RPT200_SOURCE_ARTIFACT_FIELDS.items():
        relative = authority.get(key)
        source = (PROJECT_ROOT / relative).resolve() if isinstance(relative, str) else None
        if (source is None or not source.is_relative_to(root)
                or _sha256(source) != authority.get(f"{key}_sha256")):
            raise ValueError(f"39945 material source SHA differs: {key}")
        value = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError(f"39945 material source JSON is not an object: {key}")
        artifacts[key] = value

    summary, manifest = artifacts["source_summary"], artifacts["source_manifest"]
    audit, terminal = artifacts["source_run_audit"], artifacts["source_terminal_audit"]
    expected_config = authority["source_execution_config_sha256"]
    counts = terminal.get("actual_counts", {})
    qualification = terminal.get("qualification", {})
    checkpoint = audit.get("checkpoint_audit", {})
    batches = checkpoint.get("per_batch", [])
    last = batches[-1] if len(batches) == 20 else {}
    terminal_hashes = terminal.get("sha256", {})
    if (
        summary.get("purpose") != "cell_1_material_porosity_rpt100_tail"
        or summary.get("mode") != "material_porosity_tail"
        or summary.get("status") != "completed_rpt100_tail"
        or summary.get("material_volume_porosity_candidate") is not True
        or summary.get("accepted_rpt_batches") != 20
        or summary.get("completed_rpt_steps") != 74
        or summary.get("m_cycle_attempts") != 0
        or manifest.get("slurm_job_id") != "39945"
        or manifest.get("config_sha256") != expected_config
        or manifest.get("purpose") != summary.get("purpose")
        or manifest.get("material_volume_porosity_candidate") is not True
        or manifest.get("solver_recipe_sha256") != _sha256(
            loaded.get("derivative_path", PROJECT_ROOT
                / "configs/joule_mj1_7d_rpt_derivative_context.json"))
        or any(manifest.get("runtime_sources_sha256", {}).get(k) != v
            for k, v in material_tail.get("source_code_sha256", {}).items())
        or audit.get("slurm_job_id") != "39945"
        or audit.get("run_summary", {}).get("accepted_rpt_batches") != 20
        or audit.get("run_summary", {}).get("completed_rpt_steps") != 74
        or audit.get("run_summary", {}).get("conditioned_prefix_not_simulated") is not True
        or terminal.get("job_id") != "39945"
        or terminal.get("kind") != "completed_material_porosity_RPT100_conditional_tail_terminal_audit"
        or terminal.get("execution_config_sha256") != expected_config
        or terminal.get("budget_closed") is not True
        or terminal.get("unused_budget_reusable") is not False
        or terminal.get("slurm", {}).get("state") != "COMPLETED"
        or terminal.get("slurm", {}).get("exit_code") != "0:0"
        or terminal.get("slurm", {}).get("partition") != "CPUcompute"
        or terminal.get("slurm", {}).get("node") != "c9"
        or any(counts.get(k) != v for k, v in {
            "rpt_protocol_attempts": 1, "rpt_batch_attempts": 20,
            "accepted_batches": 20, "completed_named_steps": 74,
            "mapping_audits": 74, "m_cycle_attempts": 0,
        }.items())
        or qualification.get("eligible_next_m") is not True
        or qualification.get("m_executed") is not False
        or qualification.get("source_matched") is not False
        or qualification.get("full_144_step_measured_replay") is not False
        or terminal.get("post_job_json_validation", {}).get(
            "aggregate_material_candidate_identity") is not True
        or any(terminal_hashes.get(name) != authority[f"{key}_sha256"]
            for key, name in (("source_summary", "summary.json"),
                              ("source_manifest", "source_manifest.json"),
                              ("source_run_audit", "run_audit.json")))
        or checkpoint.get("all_20_accepted") is not True
        or checkpoint.get("all_checkpoint_sha_and_bytes_match_summary") is not True
        or last.get("batch_index") != 19
        or last.get("state_file") != "rpt100_batch_19_state.pkl"
        or last.get("accepted_for_continuation") is not True
        or last.get("state_sha256_match") is not True
        or last.get("state_sha256_actual") != authority["source_state_sha256"]
        or last.get("state_sha256_recorded") != authority["source_state_sha256"]
    ):
        raise ValueError("39945 JSON does not qualify the bound material 20-batch/74-step source")

    component = audit.get("component_atol_audit", {})
    if (component.get("record_count") != 74
            or component.get("target_jtot_atol_a_m2") != authority[
                "negative_jtot_atol_a_m2"]
            or component.get("base_atol") != authority["base_atol"]
            or not component.get("invariants")
            or not all(component["invariants"].values())):
        raise ValueError("39945 source lacks its complete component-atol audit")
    solver = manifest.get("solver_provenance")
    recipe = loaded["derivative_context"].get("effective_solver", {})
    if (not isinstance(solver, dict) or solver.get("kind") != "IDAKLUSolver"
            or solver.get("rtol") != 1e-7 or solver.get("atol") != 1e-12
            or solver.get("versions") != recipe.get("versions")
            or solver.get("effective_options") != recipe.get("effective_options")
            or len(solver.get("effective_options", {})) != 36):
        raise ValueError("39945 source solver provenance differs from the registered IDAKLU36 recipe")
    return {
        **artifacts, "source_job_id": "39945", "source_run": MATERIAL_M101_SOURCE_RUN,
        "expected_execution_config_sha256": expected_config,
        "source_tail_contract_sha256": authority["source_tail_contract_sha256"],
        "posterior_sha256": manifest["posterior_sha256"],
        "observation_sha256": manifest["observation_sha256"],
        "solver_provenance": solver, "solver_recipe_source": manifest["solver_recipe_source"],
        "solver_recipe_sha256": manifest["solver_recipe_sha256"],
        "source_warnings": audit.get("runtime_warning_audit", {}).get("warnings", []),
        "runtime_warning_audit": audit.get("runtime_warning_audit", {}),
        "source_qualification": {
            "accepted_batches": 20, "completed_steps": 74,
            "material_volume_porosity_candidate": True,
            "conditioned_prefix_not_simulated": True,
            "full_144_step_measured_replay": False, "source_matched": False,
        },
        "material_volume_porosity_candidate": True,
    }


def _load_post_rpt_m101_inputs(tail):
    """Read only the registered parameter anchor and closed IDAKLU recipe JSON."""
    base_path, base_config = _read_tail_contract_json(tail, "base_rpt_pilot_contract")
    derivative_path, derivative = _read_tail_contract_json(
        tail, "base_derivative_context_contract")
    if base_path != (PROJECT_ROOT / "configs/joule_mj1_7d_rpt_pilot.json").resolve():
        raise ValueError("post-RPT M101 must use the registered 39065 parameter anchor")
    base_budget = base_config.get("budget_consumed", {})
    if (base_config.get("execution_approved") is not False
            or not isinstance(base_budget, dict)
            or base_budget.get("slurm_job_id") != 39065
            or base_budget.get("scheduler_status") != "FAILED"
            or base_budget.get("unused_budget_reusable") is not False):
        raise ValueError("39065 source contract is not a closed historical input snapshot")
    if derivative_path != (PROJECT_ROOT
            / "configs/joule_mj1_7d_rpt_derivative_context.json").resolve():
        raise ValueError("post-RPT M101 must use the registered 39262 solver recipe")
    derivative_budget = derivative.get("budget_consumed", {})
    effective_solver = derivative.get("effective_solver", {})
    if (derivative.get("purpose") != "cell_1_nominal_rpt_batch_idaklu_derivative_context"
            or derivative.get("execution_approved") is not False
            or not isinstance(derivative_budget, dict)
            or derivative_budget.get("slurm_job_id") != "39262"
            or derivative_budget.get("state") != "FAILED"
            or derivative_budget.get("unused_steps_reusable") is not False
            or effective_solver.get("kind") != "IDAKLUSolver"
            or effective_solver.get("versions") != {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"}
            or not isinstance(effective_solver.get("effective_options"), dict)
            or len(effective_solver["effective_options"]) != 36
            or effective_solver["effective_options"].get("nonlinear_convergence_coefficient") != .33):
        raise ValueError("39262 solver recipe source is not the closed registered IDAKLU36 recipe")
    base, domain, method = _load_inputs(base_config)
    if (base.get("draw_index") != 942
            or base.get("solver", {}).get("rtol") != 1e-7
            or base.get("solver", {}).get("atol") != 1e-12):
        raise ValueError("post-RPT M101 parameter anchor or scalar base tolerances differ")
    return {
        "base": base,
        "domain": domain,
        "method": method,
        "base_config": base_config,
        "derivative_context": derivative,
        "base_path": base_path,
        "derivative_path": derivative_path,
    }


def _read_to_rpt200_source_json(authority, key):
    relative = authority.get(key)
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"to-RPT200 source is missing {key}")
    path = (PROJECT_ROOT / relative).resolve()
    if not path.is_relative_to(PROJECT_ROOT):
        raise ValueError(f"to-RPT200 source path escapes the project: {key}")
    if _sha256(path) != authority.get(f"{key}_sha256"):
        raise ValueError(f"to-RPT200 source SHA differs: {key}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"to-RPT200 source JSON must be an object: {key}")
    return path, payload


def _load_material_porosity_to_rpt200_source_metadata(authority, material_m101_authority, tail, loaded):
    """Gate the future RPT200 handoff against the completed same-model M101 artifacts."""
    source_run, source_job_id = authority["source_run"], authority["source_job_id"]
    root = (PROJECT_ROOT / source_run).resolve()
    if (not root.is_relative_to(PROJECT_ROOT) or not source_job_id.isdigit()
            or source_run.rsplit("/", 1)[-1] != source_job_id):
        raise ValueError("material to-RPT200 M101 source path/job identity differs")
    artifacts = {}
    for key in TO_RPT200_SOURCE_ARTIFACT_FIELDS:
        source = (PROJECT_ROOT / authority[key]).resolve()
        if (not source.is_relative_to(root)
                or _sha256(source) != authority[f"{key}_sha256"]):
            raise ValueError(f"material to-RPT200 source SHA differs: {key}")
        artifacts[key] = json.loads(source.read_text(encoding="utf-8"))
    summary, manifest = artifacts["source_summary"], artifacts["source_manifest"]
    run_audit, terminal = artifacts["source_run_audit"], artifacts["source_terminal_audit"]
    config_sha = authority["source_execution_config_sha256"]
    if (manifest.get("slurm_job_id") != source_job_id
            or manifest.get("purpose") != M101_CONTINUATION_PURPOSE
            or manifest.get("config_sha256") != config_sha
            or manifest.get("m101_contract_sha256")
                != authority["source_m101_contract_sha256"]
            or manifest.get("source_tail_contract_sha256")
                != authority["source_tail_contract_sha256"]
            or manifest.get("source_case") != "material_volume_porosity_candidate"
            or manifest.get("material_volume_porosity_candidate") is not True
            or manifest.get("source_job_id") != "39945"
            or manifest.get("source_checkpoint_metadata", {}).get(
                "material_volume_porosity_candidate") is not True
            or manifest.get("source_full_tail_provenance", {}).get(
                "material_volume_porosity_candidate") is not True
            or summary.get("purpose") != M101_CONTINUATION_PURPOSE
            or summary.get("status") != "completed_m101_technical_cycle"
            or summary.get("material_volume_porosity_candidate") is not True
            or summary.get("m101_completed_named_steps") != 6
            or summary.get("continuation_state_provenance", {}).get(
                "material_volume_porosity_candidate") is not True):
        raise ValueError("material to-RPT200 source is not the completed same-model M101")
    expected_hashes = {
        "summary.json": authority["source_summary_sha256"],
        "source_manifest.json": authority["source_manifest_sha256"],
        "run_audit.json": authority["source_run_audit_sha256"],
    }
    if (terminal.get("kind") != "post_RPT_M101_terminal_audit"
            or terminal.get("job_id") != source_job_id
            or terminal.get("execution_config_sha256") != config_sha
            or terminal.get("budget_closed") is not True
            or terminal.get("unused_budget_reusable") is not False
            or terminal.get("slurm", {}).get("state") != "COMPLETED"
            or terminal.get("slurm", {}).get("exit_code") != "0:0"
            or any(terminal.get("sha256", {}).get(k) != v
                for k, v in expected_hashes.items())
            or run_audit.get("status") != "completed_m101_technical_cycle"
            or run_audit.get("source_batch_index") != 19
            or run_audit.get("six_named_events_verified") is not True):
        raise ValueError("material M101 source run/terminal audits are not accepted and closed")
    if any(manifest.get("runtime_sources_sha256", {}).get(k) != v
            for k, v in material_m101_authority["source_code_sha256"].items()):
        raise ValueError("material M101 runtime source SHA bindings differ")

    state_path = authority["source_state"].removeprefix(f"{source_run}/")
    solver = manifest.get("solver_provenance")
    if state_path != "m101_state.pkl" or not isinstance(solver, dict):
        raise ValueError("material M101 accepted state or solver provenance is missing")
    validation = validate_accepted_m101_checkpoint(
        summary, manifest, amount_tolerance_mol=loaded["domain"]["amount_tolerance_mol"],
        source_state_path=state_path, source_state_sha256=authority["source_state_sha256"],
        expected_execution_config_sha256=config_sha,
        expected_m101_contract_sha256=authority["source_m101_contract_sha256"],
        expected_source_tail_contract_sha256=authority["source_tail_contract_sha256"],
        expected_solver_recipe_sha256=tail["base_derivative_context_contract_sha256"],
        expected_solver_provenance=solver, material_volume_porosity_candidate=True,
    )
    return {
        **artifacts, "expected_execution_config_sha256": config_sha,
        "posterior_sha256": manifest["parameter_bundle_sha256"]["posterior_sha256"],
        "observation_sha256": manifest["parameter_bundle_sha256"]["observation_sha256"],
        "solver_provenance": solver, "solver_recipe_source": manifest["solver_recipe_source"],
        "solver_recipe_sha256": manifest["solver_recipe_sha256"],
        "source_validation_provenance": validation["provenance"],
        "source_validation": "json_only_material_m101_gate_passed",
        "material_volume_porosity_candidate": True,
    }


def _load_to_rpt200_source_metadata(
    authority, tail, loaded, *, material_volume_porosity_candidate=False,
    material_m101_authority=None,
):
    if material_volume_porosity_candidate:
        return _load_material_porosity_to_rpt200_source_metadata(
            authority, material_m101_authority, tail, loaded,
        )
    """Check the completed M101 sidecars and source gate before any pickle read."""
    artifacts = {
        key: _read_to_rpt200_source_json(authority, key)[1]
        for key in TO_RPT200_SOURCE_ARTIFACT_FIELDS
    }
    summary = artifacts["source_summary"]
    manifest = artifacts["source_manifest"]
    run_audit = artifacts["source_run_audit"]
    terminal = artifacts["source_terminal_audit"]
    expected_runtime_config_sha256 = authority["source_execution_config_sha256"]
    if (
        manifest.get("slurm_job_id") != "39681"
        or manifest.get("purpose") != "cell_1_post_rpt100_m101_continuation"
        or manifest.get("config_sha256") != expected_runtime_config_sha256
        or manifest.get("m101_contract_sha256") != authority["source_m101_contract_sha256"]
        or manifest.get("source_tail_contract_sha256") != authority["source_tail_contract_sha256"]
        or manifest.get("source_run") != M101_SOURCE_RUN
        or manifest.get("source_state_unpickled") is not True
        or manifest.get("source_execution_config_sha256")
            != "8c289d0f03f35a4c016da62c2e0234b5626140a2479ffbb3da9ad846975b59c7"
        or manifest.get("solver_recipe_sha256")
            != tail.get("base_derivative_context_contract_sha256")
    ):
        raise ValueError("39681 source summary or manifest identity differs")

    slurm = terminal.get("slurm", {})
    if (
        terminal.get("kind") != "post_RPT_M101_terminal_audit"
        or terminal.get("job_id") != "39681"
        or terminal.get("execution_config_sha256") != expected_runtime_config_sha256
        or terminal.get("budget_closed") is not True
        or terminal.get("unused_budget_reusable") is not False
        or slurm.get("state") != "COMPLETED"
        or slurm.get("exit_code") != "0:0"
        or slurm.get("node") != "c10"
        or slurm.get("partition") != "CPUcompute"
    ):
        raise ValueError("39681 terminal audit is not a closed source execution")

    expected_artifact_hashes = {
        "summary.json": authority["source_summary_sha256"],
        "source_manifest.json": authority["source_manifest_sha256"],
        "run_audit.json": authority["source_run_audit_sha256"],
    }
    if any(terminal.get("sha256", {}).get(name) != digest
            for name, digest in expected_artifact_hashes.items()):
        raise ValueError("39681 terminal audit artifact SHA bindings differ")
    if (
        run_audit.get("kind") != "post_completed_RPT100_M101_run_audit"
        or run_audit.get("job_id") != "39681"
        or run_audit.get("status") != "completed_m101_technical_cycle"
        or run_audit.get("source_batch_index") != 19
        or run_audit.get("source_tail_closed_object_canonical_sha256")
            != authority["source_tail_contract_sha256"]
    ):
        raise ValueError("39681 run audit source identity differs")

    runtime_sources = manifest.get("runtime_sources_sha256", {})
    source_code = authority["source_code_sha256"]
    for relative in TO_RPT200_SOURCE_CODE_FILES - TO_RPT200_ADAPTATION_SOURCE_FILES:
        if runtime_sources.get(relative) != source_code[relative]:
            raise ValueError(f"39681 non-adapter runtime source drift is not approved: {relative}")

    source_state_path = authority["source_state"].removeprefix(
        f"{authority['source_run']}/")
    if source_state_path != "m101_state.pkl":
        raise ValueError("to-RPT200 accepted M101 state path differs")
    expected_solver_provenance = manifest.get("solver_provenance")
    if not isinstance(expected_solver_provenance, dict):
        raise ValueError("39681 source solver provenance is missing")
    source_validation_record = validate_accepted_m101_checkpoint(
        summary,
        manifest,
        amount_tolerance_mol=loaded["domain"]["amount_tolerance_mol"],
        source_state_path=source_state_path,
        source_state_sha256=authority["source_state_sha256"],
        expected_execution_config_sha256=expected_runtime_config_sha256,
        expected_m101_contract_sha256=authority["source_m101_contract_sha256"],
        expected_source_tail_contract_sha256=authority["source_tail_contract_sha256"],
        expected_solver_recipe_sha256=tail["base_derivative_context_contract_sha256"],
        expected_solver_provenance=expected_solver_provenance,
    )
    return {
        **artifacts,
        "expected_execution_config_sha256": expected_runtime_config_sha256,
        "posterior_sha256": manifest["parameter_bundle_sha256"]["posterior_sha256"],
        "observation_sha256": manifest["parameter_bundle_sha256"]["observation_sha256"],
        "solver_provenance": expected_solver_provenance,
        "solver_recipe_source": manifest["solver_recipe_source"],
        "solver_recipe_sha256": manifest["solver_recipe_sha256"],
        "source_validation_provenance": source_validation_record["provenance"],
        "source_validation": "json_only_accepted_m101_gate_passed",
    }


def _load_rpt_volume_context_source_metadata(contract, authority, tail, loaded):
    """Verify the closed 39864 source and accepted batch-17 JSON before unpickling."""
    root = PROJECT_ROOT / RPT_VOLUME_CONTEXT_SOURCE_RUN
    artifacts = {}
    for key in ("source_summary", "source_manifest", "source_terminal_audit"):
        path = (PROJECT_ROOT / authority[key]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError(f"RPT volume-context source path escapes its run: {key}")
        if _sha256(path) != authority[f"{key}_sha256"]:
            raise ValueError(f"RPT volume-context source SHA differs: {key}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"RPT volume-context source JSON must be an object: {key}")
        artifacts[key] = payload

    wrapper = artifacts["source_summary"]
    manifest = artifacts["source_manifest"]
    terminal = artifacts["source_terminal_audit"]
    record = wrapper.get("record")
    if (wrapper.get("kind") != "accepted_rpt200_batch"
            or wrapper.get("name") != "rpt200_batch_17"
            or not isinstance(record, dict)):
        raise ValueError("39864 source artifact is not the accepted RPT200 batch 17 wrapper")

    # The run-level terminal audit binds its compact JSON sidecars. Verify those
    # files directly; the state artifact itself is left for the selected loader.
    terminal_hashes = terminal.get("sha256")
    if not isinstance(terminal_hashes, dict) or not terminal_hashes:
        raise ValueError("39864 terminal audit artifact hashes are missing")
    for filename, digest in terminal_hashes.items():
        if (not isinstance(filename, str) or Path(filename).name != filename
                or not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            raise ValueError("39864 terminal audit contains an invalid artifact hash")
        path = root / filename
        if not path.is_file() or _sha256(path) != digest:
            raise ValueError(f"39864 terminal audit artifact SHA differs: {filename}")
    execution_sha = authority["source_execution_config_sha256"]
    slurm = terminal.get("slurm", {})
    if (
        manifest.get("purpose") != "cell_1_m101_to_rpt200_bounded_stage"
        or manifest.get("slurm_job_id") != "39864"
        or manifest.get("config_sha256") != execution_sha
        or terminal.get("kind") != "bounded_M102_to_RPT200_terminal_audit"
        or terminal.get("job_id") != "39864"
        or terminal.get("execution_config_sha256") != execution_sha
        or terminal.get("budget_closed") is not True
        or terminal.get("unused_budget_reusable") is not False
        or slurm.get("state") != "FAILED"
        or slurm.get("exit_code") != "1:0"
        or slurm.get("node") != "c10"
        or slurm.get("partition") != "CPUcompute"
    ):
        raise ValueError("39864 source is not the closed failed c10 execution")
    if (terminal_hashes.get("source_manifest.json") != authority["source_manifest_sha256"]
            or terminal_hashes.get("summary.json") is None
            or terminal_hashes.get("run_audit.json") is None):
        raise ValueError("39864 terminal audit does not bind its run metadata")

    run_summary_path = root / "summary.json"
    run_audit_path = root / "run_audit.json"
    run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
    run_audit = json.loads(run_audit_path.read_text(encoding="utf-8"))
    if not isinstance(run_summary, dict) or not isinstance(run_audit, dict):
        raise ValueError("39864 run summary/audit must be JSON objects")
    counts = terminal.get("actual_counts", {})
    failure = run_audit.get("failure", {})
    failure_batch = failure.get("batch", {})
    failed_steps = failure.get("named_step_results", [])
    failure_boundary = failure.get("boundary_update", {})
    failure_volume_residual = failure_boundary.get("external_update", {}).get(
        "diagnostics", {}).get("solid_displacement_pore_residual_m3")
    failure_volume_tolerance = failure_boundary.get("external_batch", {}).get(
        "volume_tolerance_m3")
    terminal_qualification = terminal.get("qualification", {})
    expected_counts = {
        "M_attempts": 99, "M_accepted": 99, "M_named_events": 594,
        "RPT_protocol_attempts": 1, "RPT_batch_attempts": 19,
        "RPT_batches_accepted": 18, "RPT_accepted_steps": 70,
        "RPT_solver_completed_steps_including_rejected_batch": 72,
        "M201": 0, "training": 0, "native_compilation": 0,
    }
    if (any(counts.get(key) != value for key, value in expected_counts.items())
            or run_summary.get("status") != "stopped_at_rpt_failure"
            or run_summary.get("accepted_m_cycle_count") != 99
            or run_summary.get("rpt_batch_attempts") != 19
            or run_summary.get("accepted_rpt_batch_count") != 18
            or run_summary.get("completed_rpt_step_count") != 70
            or run_summary.get("m201_attempts") != 0
            or run_summary.get("training") != 0
            or run_summary.get("rpt200_full_protocol_complete") is not False
            or run_audit.get("kind") != "bounded_M102_to_RPT200_run_audit"
            or run_audit.get("job_id") != "39864"
            or run_audit.get("status") != "stopped_at_rpt_failure"
            or run_audit.get("accepted_physical_boundary_Li_volume_gates_verified") is not True
            or terminal_qualification.get("all99_M_accepted") is not True
            or terminal_qualification.get("RPT200_complete") is not False
            or terminal_qualification.get("failed_batch_physical_boundary_accepted") is not False
            or terminal_qualification.get("failed_state_reused") is not False
            or terminal_qualification.get("M201_executed_or_authorized") is not False
            or terminal_qualification.get("7D_posterior_complete") is not False):
        raise ValueError("39864 terminal/run qualification differs from the closed source record")
    if (failure.get("kind") != "cycle_boundary_rejected"
            or failure.get("solver_status") != "completed"
            or failure_batch.get("rpt_cycle") != 200
            or failure_batch.get("batch_index") != 18
            or len(failed_steps) != 2
            or any(step.get("event_completed") is not True for step in failed_steps)
            or failure_volume_residual != -1.7543464261663085e-11
            or failure_volume_tolerance != RPT_VOLUME_CONTEXT_VOLUME_TOLERANCE_M3
            or failure.get("rejection_reasons") != [
                "solid_displacement_does_not_match_pore_volume_change"]):
        raise ValueError("39864 failed RPT200 batch 18 evidence differs")

    artifacts_list = run_summary.get("accepted_artifacts")
    artifact = next((item for item in artifacts_list or []
                     if isinstance(item, dict) and item.get("name") == "rpt200_batch_17"), None)
    continuation = wrapper.get("continuation_state")
    if (artifact is None
            or artifact.get("kind") != "accepted_rpt200_batch"
            or artifact.get("record") != "rpt200_batch_17.json"
            or artifact.get("state") != "rpt200_batch_17_state.pkl"
            or not isinstance(continuation, dict)
            or continuation.get("path") != "rpt200_batch_17_state.pkl"
            or continuation.get("sha256") != authority["source_state_sha256"]):
        raise ValueError("39864 accepted batch-17 record/state is not registered in the summary")
    batch = record.get("batch", {})
    forward = record.get("forward", {})
    if (record.get("cycle_number") != 200
            or record.get("status") != "completed"
            or record.get("accepted_for_continuation") is not True
            or batch.get("rpt_cycle") != 200
            or batch.get("batch_index") != 17
            or batch.get("kind") != "full_charge"
            or len(batch.get("steps", [])) != 2
            or forward.get("completed_event_count") != 2
            or forward.get("all_named_events_completed") is not True):
        raise ValueError("39864 RPT200 batch-17 record is not a completed accepted two-step batch")

    source_stage = contract.get("positive_current_candidate", {}).get("to_rpt200")
    if not isinstance(source_stage, dict):
        raise ValueError("registered M101-to-RPT200 source bundle is missing")
    m101_metadata = _load_to_rpt200_source_metadata(source_stage, tail, loaded)
    source_checkpoint_metadata = manifest.get("source_checkpoint_metadata", {})
    if (
        manifest.get("source_run") != source_stage.get("source_run")
        or manifest.get("source_m101_contract_sha256")
            != source_stage.get("source_m101_contract_sha256")
        or manifest.get("source_execution_config_sha256")
            != source_stage.get("source_execution_config_sha256")
        or manifest.get("source_tail_contract_sha256")
            != source_stage.get("source_tail_contract_sha256")
        or source_checkpoint_metadata.get("source_state_sha256")
            != source_stage.get("source_state_sha256")
        or manifest.get("source_validation") != "json_only_accepted_m101_gate_passed"
    ):
        raise ValueError("39864 source manifest does not preserve the accepted M101 bundle")

    expected_recipe_sha = _sha256(loaded["derivative_path"])
    effective_solver = loaded["derivative_context"].get("effective_solver", {})
    solver = run_summary.get("solver_provenance")
    if (
        manifest.get("solver_recipe_source") != "configs/joule_mj1_7d_rpt_derivative_context.json"
        or manifest.get("solver_recipe_sha256") != expected_recipe_sha
        or expected_recipe_sha != tail.get("base_derivative_context_contract_sha256")
        or not isinstance(effective_solver.get("effective_options"), dict)
        or len(effective_solver["effective_options"]) != 36
        or effective_solver["effective_options"].get("nonlinear_convergence_coefficient") != .33
        or not isinstance(solver, dict)
        or solver.get("kind") != "IDAKLUSolver"
        or solver.get("rtol") != 1e-7
        or solver.get("atol") != 1e-12
        or solver.get("effective_options") != effective_solver["effective_options"]
        or solver.get("versions") != effective_solver.get("versions")
    ):
        raise ValueError("39864 source solver provenance differs from the registered IDAKLU36 recipe")

    runtime_sources = manifest.get("runtime_sources_sha256", {})
    if set(runtime_sources) != TO_RPT200_SOURCE_CODE_FILES:
        raise ValueError("39864 runtime source manifest does not contain its registered 16 files")
    source_code = authority["source_code_sha256"]
    for relative in RPT_VOLUME_CONTEXT_SOURCE_CODE_FILES - RPT_VOLUME_CONTEXT_ADAPTATION_SOURCE_FILES:
        if runtime_sources.get(relative) != source_code[relative]:
            raise ValueError(f"39864 non-adapter source drift is not approved: {relative}")

    return {
        **artifacts,
        "source_run_summary": run_summary,
        "source_run_audit": run_audit,
        "expected_execution_config_sha256": execution_sha,
        "source_state_sha256": authority["source_state_sha256"],
        "solver_provenance": solver,
        "solver_recipe_source": manifest["solver_recipe_source"],
        "solver_recipe_sha256": manifest["solver_recipe_sha256"],
        "posterior_sha256": m101_metadata["posterior_sha256"],
        "observation_sha256": m101_metadata["observation_sha256"],
        "m101_source_validation": m101_metadata["source_validation"],
        "source_validation": "json_only_closed_39864_accepted_rpt200_batch17",
    }


_TO_RPT200_NATIVE_KEYS = frozenset((
    "continuation_solution", "final_state", "final_boundary", "final_handoff",
    "native_state", "starting_solution",
))


def _to_rpt200_json_value(value):
    """Convert public records to JSON without exposing native continuation objects."""
    if hasattr(value, "__dataclass_fields__"):
        return _to_rpt200_json_value(asdict(value))
    if isinstance(value, dict):
        return {
            str(key): _to_rpt200_json_value(item)
            for key, item in value.items()
            if key not in _TO_RPT200_NATIVE_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_to_rpt200_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _to_rpt200_json_value(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _atomic_save_to_rpt200_trajectory(path, arrays):
    pending = path.with_name(f".{path.name}.pending.npz")
    if path.exists() or pending.exists():
        raise FileExistsError(f"to-RPT200 trajectory artifact already exists: {path.name}")
    try:
        with pending.open("xb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def _save_to_rpt200_acceptance(output, kind, record, solved, name):
    """Persist an accepted cycle/batch state and trajectory through atomic files."""
    if not isinstance(record, dict):
        raise TypeError("accepted to-RPT200 record must be mutable")
    _save_accepted_response_state(solved, record, output, name)
    state_info = record["continuation_state"]
    arrays = {}
    compact_forward = _record(solved, name, arrays) if isinstance(solved, dict) else {}
    record["forward"] = compact_forward
    trajectory_path = output / f"{name}_trajectory.npz"
    _atomic_save_to_rpt200_trajectory(trajectory_path, arrays)
    report_path = output / f"{name}.json"
    if report_path.exists():
        raise FileExistsError(f"to-RPT200 acceptance record already exists: {report_path.name}")
    report = {
        "kind": kind,
        "name": name,
        "record": _to_rpt200_json_value(record),
        "continuation_state": state_info,
        "trajectory": {
            "path": trajectory_path.name,
            "sha256": _sha256(trajectory_path),
            "bytes": trajectory_path.stat().st_size,
            "series_count": len(arrays),
        },
    }
    _publish(report_path, report)
    return {
        "kind": kind,
        "name": name,
        "record": report_path.name,
        "state": state_info["path"],
        "trajectory": trajectory_path.name,
    }


def _write_to_rpt200_manifest(output, args, authority, loaded, source_metadata,
                              checkpoint, reference, bundle, versions):
    material_candidate = authority.get("material_volume_porosity_candidate") is True
    source_code_files = (
        set(authority.get("source_code_sha256", {})) if material_candidate
        else TO_RPT200_SOURCE_CODE_FILES
    )
    manifest = {
        "stage": "before_first_m102_numerical_attempt",
        "purpose": authority["purpose"],
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True,
        ).strip(),
        "config_sha256": _sha256(args.config),
        "to_rpt200_contract_sha256": _canonical_json_sha256(authority),
        "method_authorization": authority["method_authorization"],
        "execution_authorization": authority["authorization"],
        "source_run": authority["source_run"],
        "source_m101_contract_sha256": authority["source_m101_contract_sha256"],
        "source_execution_config_sha256": authority["source_execution_config_sha256"],
        "source_tail_contract_sha256": authority["source_tail_contract_sha256"],
        "source_artifacts": {
            **{
                key: {"path": authority[key], "sha256": authority[f"{key}_sha256"]}
                for key in TO_RPT200_SOURCE_ARTIFACT_FIELDS
            },
            "source_state": {
                "path": authority["source_state"],
                "sha256": authority["source_state_sha256"],
            },
        },
        "source_validation": source_metadata["source_validation"],
        "source_checkpoint_metadata": _to_rpt200_json_value(checkpoint.source_metadata),
        "source_checkpoint_record_sha256": _canonical_json_sha256(checkpoint.record),
        "source_m101_provenance": _to_rpt200_json_value(checkpoint.provenance),
        "source_validation_provenance": source_metadata["source_validation_provenance"],
        "source_solver_recipe_source": source_metadata["solver_recipe_source"],
        "source_solver_recipe_sha256": source_metadata["solver_recipe_sha256"],
        "expected_solver_provenance": source_metadata["solver_provenance"],
        "source_parameter_bundle_sha256": {
            "posterior_sha256": source_metadata["posterior_sha256"],
            "observation_sha256": source_metadata["observation_sha256"],
        },
        "parameter_bundle_sha256": {
            key: bundle[key] for key in ("posterior_sha256", "observation_sha256")
        },
        "reference_id": reference.get("reference_id"),
        "solver_runtime_versions": versions,
        "solver_recipe_source": "configs/joule_mj1_7d_rpt_derivative_context.json",
        "solver_recipe_sha256": _sha256(loaded["derivative_path"]),
        "component_atol": {
            "negative_jtot_atol_a_m2": authority["negative_jtot_atol_a_m2"],
            "base_atol": authority["base_atol"],
            "cv_current_atol": authority["base_atol"],
            "target_mapping": "five negative-electrode jtot y_slices identities per discrete model",
            "error_control_changed": True,
            "atol_error_weight_effect": (
                "per-model atol enters IDAS error weights and may affect NLS/IC and LTE decisions"
            ),
            "root_and_calc_ic_options_changed": False,
            "numerical_path_equivalence_claimed": False,
            "precision_equivalence_claimed": False,
        },
        "scope": {
            "first_m_cycle": authority["first_m_cycle"],
            "last_m_cycle": authority["last_m_cycle"],
            "maximum_m_cycle_attempts": authority["maximum_m_cycle_attempts"],
            "rpt_cycle": authority["rpt_cycle"],
            "maximum_rpt_protocol_attempts": authority["maximum_rpt_protocol_attempts"],
            "maximum_rpt_batch_attempts": authority["maximum_rpt_batch_attempts"],
            "maximum_rpt_step_attempts": authority["maximum_rpt_step_attempts"],
            "maximum_m201_attempts": authority["maximum_m201_attempts"],
            "m201_execution_authorized": False,
            "m201_attempts": 0,
            "training": 0,
            "production_solver_switched": False,
        },
        "runtime_sources_sha256": {
            relative: _sha256(PROJECT_ROOT / relative)
            for relative in sorted(source_code_files)
        },
    }
    if material_candidate:
        manifest.update({
            "material_volume_porosity_candidate": True,
            "source_case": "material_volume_porosity_candidate",
            "source_material_m101_contract_sha256": authority[
                "source_m101_contract_sha256"],
            "source_closed_m101_contract_sha256": authority[
                "source_closed_m101_contract_sha256"],
        })
    _publish(output / "source_manifest.json", manifest)


def _run_to_rpt200(args, authority, loaded, source_metadata, checkpoint,
                   candidate, template, bundle, reference, observed, versions,
                   *, material_volume_porosity_candidate=False):
    import pybamm

    output = args.output_dir.resolve()
    if output.exists() and any(path.name != "README.md" for path in output.iterdir()):
        raise FileExistsError("to-RPT200 output already contains run artifacts")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution_claim.json").open("x", encoding="utf-8") as handle:
        json.dump({
            "slurm_job_id": os.environ["SLURM_JOB_ID"],
            "config_sha256": _sha256(args.config),
            "to_rpt200_contract_sha256": _canonical_json_sha256(authority),
            "source_m101_contract_sha256": authority["source_m101_contract_sha256"],
            "source_execution_config_sha256": authority["source_execution_config_sha256"],
            "source_tail_contract_sha256": authority["source_tail_contract_sha256"],
            **({"source_closed_m101_contract_sha256": authority[
                "source_closed_m101_contract_sha256"]}
                if material_volume_porosity_candidate else {}),
        }, handle, allow_nan=False)
    if not (output / "README.md").exists():
        (output / "README.md").write_text(
            "# M101 至 RPT200 有界续接\n\n"
            "从 SHA 绑定的 M101 接受态执行 M102–M200，随后完成 RPT200。"
            "首个失败即停止；此入口不执行 M201 或训练。\n",
            encoding="utf-8",
        )

    path = output / "summary.json"
    summary = {
        "purpose": authority["purpose"],
        "mode": "to_rpt200",
        "status": "initializing",
        "source_run": authority["source_run"],
        "source_m101_contract_sha256": authority["source_m101_contract_sha256"],
        "source_execution_config_sha256": authority["source_execution_config_sha256"],
        "source_tail_contract_sha256": authority["source_tail_contract_sha256"],
        "source_state_sha256": authority["source_state_sha256"],
        "source_matched": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "conditioned_prefix_not_simulated": True,
        "full_rpt100_replay_complete": False,
        "rpt200_full_protocol_complete": False,
        "rpt_protocol_attempts": 0,
        "rpt_batch_attempts": 0,
        "completed_rpt_step_count": 0,
        "m_cycle_attempts": 0,
        "accepted_m_cycle_count": 0,
        "accepted_rpt_batch_count": 0,
        "m102_first_cycle": authority["first_m_cycle"],
        "m200_last_cycle": authority["last_m_cycle"],
        "m201_attempts": 0,
        "m201_execution_authorized": False,
        "m201_eligible_for_technical_continuation": False,
        "training": 0,
        "full_144_step_measured_replay_complete": False,
        "negative_jtot_atol_a_m2": authority["negative_jtot_atol_a_m2"],
        "base_atol": authority["base_atol"],
        "negative_jtot_atol_audit": [],
        "accepted_artifacts": [],
        "solver_progress": None,
        "solver_provenance": None,
    }
    if material_volume_porosity_candidate:
        summary.update({
            "material_volume_porosity_candidate": True,
            "source_case": "material_volume_porosity_candidate",
            "source_material_m101_contract_sha256": authority[
                "source_m101_contract_sha256"],
            "source_closed_m101_contract_sha256": authority[
                "source_closed_m101_contract_sha256"],
        })
    _publish(path, summary)
    _write_to_rpt200_manifest(
        output, args, authority, loaded, source_metadata, checkpoint,
        reference, bundle, versions,
    )
    solver_state = {"provenance": None}
    rpt_batch_index = {"next": 0}

    try:
        def solver_factory():
            from scripts.joule_mj1_7d_rpt_diagnostic import _make_solver

            solver, provenance = _make_solver(
                pybamm, loaded["derivative_context"], loaded["base"], versions=versions,
            )
            expected = source_metadata["solver_provenance"]
            if json.dumps(provenance, sort_keys=True, allow_nan=False) != json.dumps(
                    expected, sort_keys=True, allow_nan=False):
                raise ValueError("to-RPT200 public IDAKLU solver provenance differs from accepted M101")
            if solver_state["provenance"] is None:
                solver_state["provenance"] = provenance
                summary["solver_provenance"] = provenance
                _publish(path, summary)
            elif json.dumps(provenance, sort_keys=True, allow_nan=False) != json.dumps(
                    solver_state["provenance"], sort_keys=True, allow_nan=False):
                raise ValueError("to-RPT200 IDAKLU provenance changed during the bounded stage")
            return solver

        def accepted_m_cycle(record, solved):
            cycle = record.get("cycle_number") if isinstance(record, dict) else None
            if type(cycle) is not int:
                raise ValueError("accepted M-cycle callback is missing cycle_number")
            name = f"m_cycle_{cycle}"
            artifact = _save_to_rpt200_acceptance(
                output, "accepted_m_cycle", record, solved, name,
            )
            summary["accepted_artifacts"].append(artifact)
            summary["accepted_m_cycle_count"] += 1
            _publish(path, summary)

        def accepted_rpt_batch(attempt, solved):
            batch = attempt.get("batch") if isinstance(attempt, dict) else None
            index = batch.get("batch_index") if isinstance(batch, dict) else None
            if type(index) is not int:
                index = rpt_batch_index["next"]
            rpt_batch_index["next"] = max(rpt_batch_index["next"], index + 1)
            name = f"rpt200_batch_{index:02d}"
            artifact = _save_to_rpt200_acceptance(
                output, "accepted_rpt200_batch", attempt, solved, name,
            )
            summary["accepted_artifacts"].append(artifact)
            summary["accepted_rpt_batch_count"] += 1
            _publish(path, summary)

        def progress(payload):
            if not isinstance(payload, dict):
                summary["solver_progress"] = _to_rpt200_json_value(payload)
            else:
                event = payload.get("event")
                progress_record = {key: value for key, value in payload.items()
                                   if key != "payload"}
                nested = payload.get("payload")
                if event == "rpt200_progress" and isinstance(nested, dict):
                    batches = nested.get("batches", [])
                    progress_record["payload"] = {
                        "status": nested.get("status"),
                        "attempted_batch_count": len(batches) if isinstance(batches, list) else 0,
                        "accepted_batch_count": nested.get("accepted_batch_count"),
                        "completed_step_count": nested.get("completed_step_count"),
                        "solver_progress": nested.get("solver_progress"),
                    }
                elif "payload" in payload:
                    progress_record["payload"] = _to_rpt200_json_value(nested)
                summary["solver_progress"] = _to_rpt200_json_value(progress_record)
                if event == "m_cycle_started":
                    summary["m_cycle_attempts"] = max(
                        summary["m_cycle_attempts"],
                        int(payload.get("cycle_number", 0)) - authority["first_m_cycle"] + 1,
                    )
                if event == "rpt200_started":
                    summary["rpt_protocol_attempts"] = 1
                if event == "rpt200_progress":
                    if isinstance(nested, dict):
                        summary["rpt_batch_attempts"] = max(
                            summary["rpt_batch_attempts"],
                            len(nested.get("batches", []))
                                if isinstance(nested.get("batches"), list) else 0,
                        )
                        summary["negative_jtot_atol_audit"] = list(
                            nested.get("negative_jtot_atol_audit", [])
                        )
            _publish(path, summary)

        summary["status"] = "to_rpt200_running"
        _publish(path, summary)
        result = run_cell_1_to_rpt200(
            reference=reference,
            starting_solution=checkpoint.native_state,
            starting_state_provenance=checkpoint.provenance,
            boundary=checkpoint.boundary,
            handoff=checkpoint.handoff,
            mechanical_lam_increment_mol=checkpoint.mechanical_lam_increment_mol,
            full_parameter_values=candidate.parameter_values,
            log10_7d_parameters=loaded["base"]["seven_d_log10"],
            solver_factory=solver_factory,
            max_step_duration=template.max_step_duration,
            var_pts=template.var_pts,
            amount_tolerance_mol=loaded["domain"]["amount_tolerance_mol"],
            volume_tolerance_m3=loaded["domain"]["volume_tolerance_m3"],
            ec_partial_molar_volume_m3_mol=loaded["domain"][
                "ec_partial_molar_volume_m3_mol"],
            method_contract=loaded["method"],
            observed=observed,
            on_accepted_m_cycle=accepted_m_cycle,
            on_accepted_rpt_batch=accepted_rpt_batch,
            publish_progress=progress,
            material_volume_porosity_candidate=material_volume_porosity_candidate,
        )
        public_result = _to_rpt200_json_value(result)
        summary["trajectory_result"] = public_result
        summary["solver_progress"] = None
        summary["status"] = "completed_to_rpt200" if result.get("status") == "completed" else (
            result.get("status") or "stopped_before_rpt200"
        )
        summary["rpt200_full_protocol_complete"] = summary["status"] == "completed_to_rpt200"
        summary["m201_eligible_for_technical_continuation"] = summary[
            "rpt200_full_protocol_complete"]
        summary["rpt_protocol_attempts"] = int(
            summary["rpt_protocol_attempts"] or result.get("attempted_rpt_cycle_count", 0))
        summary["rpt_batch_attempts"] = result.get(
            "attempted_rpt_batch_count", summary["rpt_batch_attempts"])
        summary["m_cycle_attempts"] = result.get(
            "attempted_m_cycle_count", summary["m_cycle_attempts"])
        summary["accepted_m_cycle_count"] = result.get(
            "accepted_m_cycle_count", summary["accepted_m_cycle_count"])
        summary["accepted_rpt_batch_count"] = result.get(
            "accepted_rpt_batch_count", summary["accepted_rpt_batch_count"])
        summary["completed_rpt_step_count"] = result.get(
            "completed_rpt_step_count", summary["completed_rpt_step_count"])
        rpt_audit = result.get("negative_jtot_atol_audit")
        if isinstance(rpt_audit, list):
            summary["negative_jtot_atol_audit"] = rpt_audit
    except Exception as exc:
        summary.update(
            status="execution_error",
            failure_message=f"{type(exc).__name__}: {exc}",
            failure_traceback=traceback.format_exc(),
            solver_progress=None,
        )
    _publish(path, summary)
    return 0 if summary["status"] == "completed_to_rpt200" else 1


def _run_material_porosity_to_rpt500(
    args, authority, loaded, source_metadata, checkpoint,
    candidate, template, bundle, reference, observed, versions,
):
    import pybamm

    output = args.output_dir.resolve()
    if output.exists() and any(path.name != "README.md" for path in output.iterdir()):
        raise FileExistsError("to-RPT500 output already contains run artifacts")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution_claim.json").open("x", encoding="utf-8") as handle:
        json.dump({
            "slurm_job_id": os.environ["SLURM_JOB_ID"],
            "config_sha256": _sha256(args.config),
            "to_rpt500_contract_sha256": _canonical_json_sha256(authority),
            "source_to_rpt200_execution_contract_sha256": authority[
                "source_to_rpt200_execution_contract_sha256"],
            "source_to_rpt200_closed_contract_sha256": authority[
                "source_to_rpt200_closed_contract_sha256"],
            "source_final_batch_artifact_sha256": authority[
                "source_final_batch_artifact_sha256"],
        }, handle, allow_nan=False)
    if not (output / "README.md").exists():
        (output / "README.md").write_text(
            "# RPT200 至 RPT500 条件续接\n\n"
            "从完整通过 JSON 聚合门的 40113 RPT200 batch 37 接受态执行 M201–M500，"
            "并完成 RPT300、RPT400、RPT500。该段不执行 M501；全 cell 轨迹保持未完成。\n",
            encoding="utf-8",
        )

    summary_path = output / "summary.json"
    summary = {
        "purpose": authority["purpose"],
        "mode": "to_rpt500",
        "status": "initializing",
        "source_run": authority["source_run"],
        "source_job_id": authority["source_job_id"],
        "source_state_sha256": authority["source_state_sha256"],
        "source_final_batch_artifact": authority["source_final_batch_artifact"],
        "source_final_batch_artifact_sha256": authority["source_final_batch_artifact_sha256"],
        "source_to_rpt200_execution_contract_sha256": authority[
            "source_to_rpt200_execution_contract_sha256"],
        "source_to_rpt200_closed_contract_sha256": authority[
            "source_to_rpt200_closed_contract_sha256"],
        "source_validation": source_metadata["source_validation"],
        "source_state_position": authority["source_state_position"],
        "source_matched": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "conditioned_prefix_not_simulated": True,
        "full_rpt100_replay_complete": False,
        "full_rpt200_replay_complete": False,
        "rpt_cycles": list(authority["rpt_cycles"]),
        "rpt_protocol_attempts": 0,
        "rpt_batch_attempts": 0,
        "rpt_step_attempts": 0,
        "completed_rpt_step_count": 0,
        "m_cycle_attempts": 0,
        "accepted_m_cycle_count": 0,
        "accepted_rpt_batch_count": 0,
        "m201_first_cycle": authority["first_m_cycle"],
        "m500_last_cycle": authority["last_m_cycle"],
        "m501_attempts": 0,
        "m501_execution_authorized": False,
        "training": 0,
        "full_144_step_measured_replay_complete": False,
        "full_cell_1_trajectory_complete": False,
        "negative_jtot_atol_a_m2": authority["negative_jtot_atol_a_m2"],
        "base_atol": authority["base_atol"],
        "negative_jtot_atol_audit": [],
        "accepted_artifacts": [],
        "solver_progress": None,
        "solver_provenance": None,
        "material_volume_porosity_candidate": True,
        "source_case": "material_volume_porosity_candidate",
    }
    _publish(summary_path, summary)
    _publish(output / "source_manifest.json", {
        "stage": "before_first_m201_numerical_attempt",
        "purpose": authority["purpose"],
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "config_sha256": _sha256(args.config),
        "to_rpt500_contract_sha256": _canonical_json_sha256(authority),
        "method_authorization": authority["method_authorization"],
        "execution_authorization": authority["authorization"],
        "source_run": authority["source_run"],
        "source_artifacts": {
            key: {"path": authority[key], "sha256": authority[f"{key}_sha256"]}
            for key in TO_RPT500_SOURCE_ARTIFACTS
        },
        "source_state": {
            "path": authority["source_state"], "sha256": authority["source_state_sha256"],
            "position": authority["source_state_position"],
        },
        "source_to_rpt200_execution_contract_sha256": authority[
            "source_to_rpt200_execution_contract_sha256"],
        "source_to_rpt200_closed_contract_sha256": authority[
            "source_to_rpt200_closed_contract_sha256"],
        "source_validation": source_metadata["source_validation"],
        "source_rpt200_validation": source_metadata["source_validation_record"][
            "source_metadata"],
        "source_solver_recipe_sha256": source_metadata["solver_recipe_sha256"],
        "source_solver_provenance": source_metadata["solver_provenance"],
        "source_parameter_bundle_sha256": {
            "posterior_sha256": source_metadata["posterior_sha256"],
            "observation_sha256": source_metadata["observation_sha256"],
        },
        "parameter_bundle_sha256": {
            key: bundle[key] for key in ("posterior_sha256", "observation_sha256")
        },
        "reference_id": reference.get("reference_id"),
        "solver_runtime_versions": versions,
        "runtime_sources_sha256": {
            relative: _sha256(PROJECT_ROOT / relative)
            for relative in sorted(authority["source_code_sha256"])
        },
        "scope": {
            "first_m_cycle": authority["first_m_cycle"],
            "last_m_cycle": authority["last_m_cycle"],
            "maximum_m_cycle_attempts": authority["maximum_m_cycle_attempts"],
            "maximum_m_step_attempts": authority["maximum_m_step_attempts"],
            "rpt_cycles": authority["rpt_cycles"],
            "maximum_rpt_protocol_attempts": authority["maximum_rpt_protocol_attempts"],
            "maximum_rpt_batch_attempts": authority["maximum_rpt_batch_attempts"],
            "maximum_rpt_step_attempts": authority["maximum_rpt_step_attempts"],
            "m501_attempts": 0,
            "training": 0,
            "full_cell_1_trajectory_complete": False,
        },
    })
    solver_state = {"provenance": None}
    compacted_steps = {}
    rpt_batch_attempts_by_cycle = {}
    rpt_started_steps_by_cycle = {}
    completed_rpt_steps_by_cycle = {}

    def save_accepted(event, native_state):
        kind = event.get("kind") if isinstance(event, dict) else None
        record = event.get("record") if isinstance(event, dict) else None
        if kind == "m_cycle":
            cycle = event.get("cycle")
            if type(cycle) is not int or not isinstance(record, dict):
                raise ValueError("accepted to-RPT500 M-cycle callback identity is invalid")
            artifact_kind, name = "accepted_m_cycle", f"m_cycle_{cycle}"
        elif kind == "rpt_batch":
            batch = record.get("batch") if isinstance(record, dict) else None
            cycle = event.get("cycle")
            index = batch.get("batch_index") if isinstance(batch, dict) else None
            if (type(cycle) is not int or type(index) is not int or not isinstance(record, dict)
                    or cycle not in authority["rpt_cycles"]):
                raise ValueError("accepted to-RPT500 RPT-batch callback identity is invalid")
            artifact_kind, name = f"accepted_rpt{cycle}_batch", f"rpt{cycle}_batch_{index:02d}"
        else:
            return
        forward = record.pop("forward", None)
        if not isinstance(forward, dict):
            raise ValueError("accepted to-RPT500 record has no compactable forward trajectory")
        solved = {**forward, "continuation_solution": native_state}
        artifact = _save_to_rpt200_acceptance(
            output, artifact_kind, record, solved, name,
        )
        summary["accepted_artifacts"].append(artifact)
        if kind == "m_cycle":
            compacted_steps[("m_cycle", cycle)] = record
            summary["accepted_m_cycle_count"] += 1
        else:
            compacted_steps[("rpt_batch", cycle, index)] = record
            summary["accepted_rpt_batch_count"] += 1
        _publish(summary_path, summary)

    def progress(event):
        if isinstance(event, dict):
            name = event.get("event")
            if name == "m_cycle_started":
                cycle = event.get("cycle_number")
                if type(cycle) is not int or not authority["first_m_cycle"] <= cycle <= authority[
                        "last_m_cycle"]:
                    raise ValueError("to-RPT500 M-cycle exceeded its registered cycle range")
                summary["m_cycle_attempts"] = max(
                    summary["m_cycle_attempts"], cycle - authority["first_m_cycle"] + 1,
                )
                if summary["m_cycle_attempts"] > authority["maximum_m_cycle_attempts"]:
                    raise RuntimeError("to-RPT500 exceeded its M-cycle attempt limit")
            elif name == "rpt_started":
                cycle = event.get("rpt_cycle")
                if cycle not in authority["rpt_cycles"]:
                    raise ValueError("to-RPT500 attempted an unregistered RPT cycle")
                summary["rpt_protocol_attempts"] += 1
                if summary["rpt_protocol_attempts"] > authority["maximum_rpt_protocol_attempts"]:
                    raise RuntimeError("to-RPT500 exceeded its RPT protocol attempt limit")
            elif name == "rpt_progress":
                payload = event.get("payload")
                if isinstance(payload, dict):
                    cycle = event.get("rpt_cycle")
                    batches = payload.get("batches")
                    if cycle in authority["rpt_cycles"] and isinstance(batches, list):
                        rpt_batch_attempts_by_cycle[cycle] = max(
                            rpt_batch_attempts_by_cycle.get(cycle, 0), len(batches),
                        )
                    solver_progress = payload.get("solver_progress")
                    if (cycle in authority["rpt_cycles"]
                            and isinstance(solver_progress, dict)
                            and solver_progress.get("event") == "solver_step_started"):
                        batch_index = solver_progress.get("batch_index")
                        phase = solver_progress.get("phase")
                        if (type(batch_index) is not int or not 0 <= batch_index < 38
                                or not isinstance(phase, str) or not phase):
                            raise ValueError("to-RPT500 step-start progress has no registered batch/phase identity")
                        started = rpt_started_steps_by_cycle.setdefault(cycle, set())
                        started.add((batch_index, phase))
                    if cycle in authority["rpt_cycles"]:
                        completed_rpt_steps_by_cycle[cycle] = max(
                            completed_rpt_steps_by_cycle.get(cycle, 0),
                            int(payload.get("completed_step_count", 0) or 0),
                        )
                    summary["rpt_batch_attempts"] = sum(rpt_batch_attempts_by_cycle.values())
                    summary["rpt_step_attempts"] = sum(
                        len(started) for started in rpt_started_steps_by_cycle.values())
                    summary["completed_rpt_step_count"] = sum(
                        completed_rpt_steps_by_cycle.values())
                    summary["negative_jtot_atol_audit"] = list(
                        payload.get("negative_jtot_atol_audit", [])
                    )
                    if summary["rpt_batch_attempts"] > authority["maximum_rpt_batch_attempts"]:
                        raise RuntimeError("to-RPT500 exceeded its RPT batch attempt limit")
                    if summary["completed_rpt_step_count"] > authority["maximum_rpt_step_attempts"]:
                        raise RuntimeError("to-RPT500 exceeded its RPT step limit")
                    if summary["rpt_step_attempts"] > authority["maximum_rpt_step_attempts"]:
                        raise RuntimeError("to-RPT500 exceeded its RPT step-start limit")
            progress_record = {
                key: value for key, value in event.items() if key != "payload"
            }
            if "payload" in event:
                progress_record["payload"] = _to_rpt200_json_value(event["payload"])
            summary["solver_progress"] = _to_rpt200_json_value(progress_record)
        _publish(summary_path, summary)

    try:
        def solver_factory():
            from scripts.joule_mj1_7d_rpt_diagnostic import _make_solver

            solver, provenance = _make_solver(
                pybamm, loaded["derivative_context"], loaded["base"], versions=versions,
            )
            expected = source_metadata["solver_provenance"]
            if json.dumps(provenance, sort_keys=True, allow_nan=False) != json.dumps(
                    expected, sort_keys=True, allow_nan=False):
                raise ValueError("to-RPT500 public IDAKLU provenance differs from accepted RPT200")
            if solver_state["provenance"] is None:
                solver_state["provenance"] = provenance
                summary["solver_provenance"] = provenance
                _publish(summary_path, summary)
            elif json.dumps(provenance, sort_keys=True, allow_nan=False) != json.dumps(
                    solver_state["provenance"], sort_keys=True, allow_nan=False):
                raise ValueError("to-RPT500 IDAKLU provenance changed during the bounded segment")
            return solver

        summary["status"] = "post_rpt200_segment_running"
        _publish(summary_path, summary)
        result = run_cell_1_nominal_trajectory(
            reference=reference,
            full_parameter_values=candidate.parameter_values,
            log10_7d_parameters=loaded["base"]["seven_d_log10"],
            solver_factory=solver_factory,
            max_step_duration=template.max_step_duration,
            var_pts=template.var_pts,
            amount_tolerance_mol=loaded["domain"]["amount_tolerance_mol"],
            volume_tolerance_m3=loaded["domain"]["volume_tolerance_m3"],
            ec_partial_molar_volume_m3_mol=loaded["domain"][
                "ec_partial_molar_volume_m3_mol"],
            method_contract=loaded["method"],
            observed=observed,
            end_cycle=authority["last_m_cycle"],
            completed_rpt200_checkpoint=checkpoint,
            positive_current_candidate=True,
            material_volume_porosity_candidate=True,
            negative_jtot_atol_a_m2=authority["negative_jtot_atol_a_m2"],
            on_accepted_step=save_accepted,
            publish_progress=progress,
        )
        for step in result.get("steps", []):
            if step.get("kind") == "m_cycle":
                key = ("m_cycle", step.get("cycle_number"))
                if key in compacted_steps:
                    step["record"] = compacted_steps[key]
            elif step.get("kind") == "rpt" and isinstance(step.get("record"), dict):
                rpt_record = step["record"]
                cycle = step.get("rpt_cycle")
                batches = rpt_record.get("batches")
                if isinstance(batches, list):
                    rpt_record["batches"] = [
                        compacted_steps.get(("rpt_batch", cycle,
                            batch.get("batch", {}).get("batch_index")), batch)
                        if isinstance(batch, dict) else batch
                        for batch in batches
                    ]
                capacity = rpt_record.get("capacity_observation_record")
                if isinstance(capacity, dict):
                    capacity_index = capacity.get("batch", {}).get("batch_index")
                    rpt_record["capacity_observation_record"] = compacted_steps.get(
                        ("rpt_batch", cycle, capacity_index), capacity,
                    )
        public_result = _to_rpt200_json_value(result)
        summary["trajectory_result"] = public_result
        summary["solver_progress"] = None
        summary["status"] = (
            "completed_post_rpt200_segment" if result.get("status") == "completed"
            else result.get("status") or "stopped_before_rpt500"
        )
        summary["rpt_protocol_attempts"] = result.get(
            "attempted_rpt_cycle_count", summary["rpt_protocol_attempts"])
        summary["rpt_batch_attempts"] = sum(rpt_batch_attempts_by_cycle.values())
        summary["rpt_step_attempts"] = sum(
            len(started) for started in rpt_started_steps_by_cycle.values())
        summary["completed_rpt_step_count"] = sum(completed_rpt_steps_by_cycle.values())
        summary["m_cycle_attempts"] = result.get(
            "attempted_m_cycle_count", summary["m_cycle_attempts"])
        summary["accepted_m_cycle_count"] = result.get(
            "accepted_m_cycle_count", summary["accepted_m_cycle_count"])
        completed_rpts = {
            step.get("rpt_cycle") for step in result.get("steps", [])
            if step.get("kind") == "rpt" and step.get("accepted_for_continuation") is True
        }
        summary["completed_rpt_cycles"] = sorted(completed_rpts)
        summary["m501_attempts"] = 0
        summary["full_cell_1_trajectory_complete"] = False
        summary["post_rpt200_segment_complete"] = (
            summary["status"] == "completed_post_rpt200_segment"
            and result.get("completed_through_cycle") == authority["last_m_cycle"]
            and completed_rpts == set(authority["rpt_cycles"])
            and summary["m_cycle_attempts"] == authority["maximum_m_cycle_attempts"]
            and summary["accepted_m_cycle_count"] == authority["maximum_m_cycle_attempts"]
            and summary["rpt_batch_attempts"] == authority["maximum_rpt_batch_attempts"]
            and summary["completed_rpt_step_count"] == authority["maximum_rpt_step_attempts"]
        )
    except Exception as exc:
        summary.update(
            status="execution_error",
            failure_message=f"{type(exc).__name__}: {exc}",
            failure_traceback=traceback.format_exc(),
            solver_progress=None,
        )
    _publish(summary_path, summary)
    return 0 if summary.get("post_rpt200_segment_complete") is True else 1


def _require_material_porosity_graph_audit_job():
    if (not os.getenv("SLURM_JOB_ID", "").isdigit()
            or os.getenv("SLURM_JOB_PARTITION") != "CPUcompute"
            or os.getenv("SLURM_CPUS_PER_TASK") != "4"
            or os.getenv("SLURMD_NODENAME") != "c10"):
        raise ValueError(
            "material-porosity graph audit requires CPUcompute/c10 with 4 CPUs"
        )


def _write_material_porosity_graph_audit_manifest(
    output, args, candidate, authority, versions, progress_state, report=None,
):
    operations = report.get("operations") if isinstance(report, dict) else None
    _publish(output / "source_manifest.json", {
        "purpose": authority["purpose"],
        "mode": "material_porosity_graph_audit",
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "config_sha256": _sha256(args.config),
        "method_authorization": candidate["method_authorization"],
        "execution_authorization": authority["authorization"],
        "source_mapping_audit": authority["source_mapping_audit"],
        "source_mapping_audit_sha256": authority["source_mapping_audit_sha256"],
        "runtime_sources_sha256": authority["source_code_sha256"],
        "pybamm_version": versions["pybamm"],
        "resource_scope": authority["resource_scope"],
        "maximum_factory_calls": authority["maximum_factory_calls"],
        "factory_attempts": progress_state["factory_attempts"],
        "completed_models": progress_state["completed_models"],
        "actual_factory_calls": (
            report.get("actual_factory_calls") if isinstance(report, dict) else None
        ),
        "operations": operations,
        "report": (
            {"path": "graph_audit.json", "sha256": _sha256(output / "graph_audit.json")}
            if (output / "graph_audit.json").is_file() else None
        ),
        "parameter_values_loaded": False,
        "states_loaded": False,
        "solver_constructed": False,
    })


def _run_material_porosity_graph_audit(args, candidate, authority, versions):
    output = args.output_dir.resolve()
    if output.exists() and any(path.name != "README.md" for path in output.iterdir()):
        raise FileExistsError("material-porosity graph-audit output already contains artifacts")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution_claim.json").open("x", encoding="utf-8") as handle:
        json.dump({
            "slurm_job_id": os.environ["SLURM_JOB_ID"],
            "config_sha256": _sha256(args.config),
            "graph_audit_contract_sha256": _canonical_json_sha256(authority),
            "source_mapping_audit_sha256": authority["source_mapping_audit_sha256"],
        }, handle, allow_nan=False)
    if not (output / "README.md").exists():
        (output / "README.md").write_text(
            "# Material-volume porosity graph audit\n\n"
            "Compare two unparameterized, undiscretized DFN submodel graphs; this output "
            "does not perform parameter processing or equation evaluation.\n",
            encoding="utf-8",
        )

    path = output / "summary.json"
    progress_state = {"factory_attempts": 0, "completed_models": 0, "events": []}
    summary = {
        "purpose": authority["purpose"],
        "mode": "material_porosity_graph_audit",
        "status": "initializing",
        "source_mapping_audit": authority["source_mapping_audit"],
        "source_mapping_audit_sha256": authority["source_mapping_audit_sha256"],
        "pybamm_version": versions["pybamm"],
        "factory_attempts": 0,
        "completed_models": 0,
        "actual_factory_calls": None,
        "parameter_processing": 0,
        "discretisation": 0,
        "equation_evaluations": 0,
        "ic_solves": 0,
        "integrations": 0,
        "pickle_reads": 0,
        "training": 0,
        "next_numerical_execution_released": False,
        "progress_events": [],
        "report": None,
    }
    _publish(path, summary)
    _write_material_porosity_graph_audit_manifest(
        output, args, candidate, authority, versions, progress_state,
    )

    report = None
    try:
        from degradation.joule_mj1_porosity import audit_material_volume_porosity_graphs

        def progress(event):
            if not isinstance(event, dict):
                raise ValueError("porosity graph-audit progress event must be an object")
            event_name = event.get("event")
            if event_name == "model_build_started":
                attempt = event.get("factory_attempt")
                if (type(attempt) is not int or attempt != progress_state["factory_attempts"] + 1
                        or attempt > authority["maximum_factory_calls"]
                        or not isinstance(event.get("variant"), str)
                        or not event["variant"]):
                    raise ValueError("porosity graph-audit factory-attempt progress differs")
                progress_state["factory_attempts"] = attempt
            elif event_name == "model_build_completed":
                completed = event.get("completed_models")
                if (type(completed) is not int
                        or completed != progress_state["completed_models"] + 1
                        or completed > progress_state["factory_attempts"]
                        or not isinstance(event.get("variant"), str)
                        or not event["variant"]):
                    raise ValueError("porosity graph-audit completed-model progress differs")
                progress_state["completed_models"] = completed
            else:
                raise ValueError("porosity graph-audit progress event is not registered")
            progress_state["events"].append(dict(event))
            summary.update(
                factory_attempts=progress_state["factory_attempts"],
                completed_models=progress_state["completed_models"],
                progress_events=list(progress_state["events"]),
                status="graph_audit_running",
            )
            _publish(path, summary)
            _write_material_porosity_graph_audit_manifest(
                output, args, candidate, authority, versions, progress_state,
            )

        report = audit_material_volume_porosity_graphs(publish_progress=progress)
        if not isinstance(report, dict):
            raise ValueError("material-porosity graph audit must return a JSON object")
        json.dumps(report, ensure_ascii=False, allow_nan=False)
        report_path = output / "graph_audit.json"
        if report_path.exists():
            raise FileExistsError("material-porosity graph-audit report already exists")
        _publish(report_path, report)
        summary["report"] = {"path": report_path.name, "sha256": _sha256(report_path)}
        summary["actual_factory_calls"] = report.get("actual_factory_calls")

        operations = report.get("operations")
        models = report.get("models")
        if (report.get("actual_factory_calls") != authority["maximum_factory_calls"]
                or not isinstance(models, dict)
                or set(models) != {"native", "material"}
                or not isinstance(operations, dict)
                or set(operations) != MATERIAL_POROSITY_GRAPH_AUDIT_OPERATIONS
                or any(type(operations[key]) is not int or operations[key] != 0
                       for key in MATERIAL_POROSITY_GRAPH_AUDIT_OPERATIONS)
                or progress_state["factory_attempts"] != authority["maximum_factory_calls"]
                or progress_state["completed_models"] != authority["maximum_factory_calls"]
                or report.get("state_symbols_match") is not True
                or report.get("parameter_keys_match") is not True
                or report.get("other_submodel_classes_match") is not True
                or report.get("porosity_expression_changed") is not True):
            raise ValueError("material-porosity graph-audit result differs from its registered scope")

        summary.update(
            status="completed",
            factory_attempts=progress_state["factory_attempts"],
            completed_models=progress_state["completed_models"],
            actual_factory_calls=report["actual_factory_calls"],
            parameter_processing=operations["parameter_processing"],
            discretisation=operations["discretisation"],
            equation_evaluations=operations["equation_evaluations"],
            ic_solves=operations["ic_solves"],
            integrations=operations["integrations"],
            pickle_reads=operations["pickle_reads"],
            training=operations["training"],
        )
        _write_material_porosity_graph_audit_manifest(
            output, args, candidate, authority, versions, progress_state, report,
        )
    except Exception as exc:
        summary.update(
            status="execution_error",
            factory_attempts=progress_state["factory_attempts"],
            completed_models=progress_state["completed_models"],
            progress_events=list(progress_state["events"]),
            failure_message=f"{type(exc).__name__}: {exc}",
            failure_traceback=traceback.format_exc(),
        )
        _write_material_porosity_graph_audit_manifest(
            output, args, candidate, authority, versions, progress_state,
            report if isinstance(report, dict) else None,
        )
    _publish(path, summary)
    return 0 if summary["status"] == "completed" else 1


def _load_material_porosity_initial_state_audit_inputs(authority):
    paths = {
        "base": "configs/joule_mj1_7d_plating_scale_0p00001.json",
        "domain": "configs/joule_mj1_7d_wetted_domain_pilot.json",
        "derivative_context": "configs/joule_mj1_7d_rpt_derivative_context.json",
    }
    loaded = {key: json.loads((PROJECT_ROOT / path).read_text(encoding="utf-8"))
              for key, path in paths.items()}
    base, domain, derivative = (loaded[key] for key in ("base", "domain", "derivative_context"))
    recipe = derivative.get("effective_solver", {})
    if (domain.get("accessible_domain_seed", {}).get("accessible_fraction") != 1.0
            or recipe.get("kind") != "IDAKLUSolver"
            or recipe.get("versions") != {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"}
            or len(recipe.get("effective_options", {})) != 36
            or base.get("solver", {}).get("rtol") != 1e-7
            or base.get("solver", {}).get("atol") != 1e-12):
        raise ValueError("material-porosity initial-state frozen inputs or IDAKLU36 recipe differ")
    return loaded


def _write_material_porosity_initial_audit_manifest(output, args, candidate, authority,
                                                      versions, summary):
    _publish(output / "source_manifest.json", {
        "purpose": authority["purpose"], "mode": "material_porosity_initial_state_audit",
        "slurm_job_id": os.environ["SLURM_JOB_ID"], "config_sha256": _sha256(args.config),
        "contract_sha256": _canonical_json_sha256(authority),
        "source_graph_run": authority["source_graph_run"],
        "source_graph_report_sha256": authority["source_graph_report_sha256"],
        "runtime_sources_sha256": authority["source_code_sha256"],
        "input_sha256": authority["inputs_sha256"],
        "method_authorization": candidate["method_authorization"],
        "resource_scope": authority["resource_scope"],
        "input": summary["input"], "solver_provenance": summary["solver_provenance"],
        "pybamm_versions": versions, "actual_counters": summary["actual_counters"],
        "progress_events": summary["progress_events"],
        "report": summary.get("initial_state_audit", summary.get("report")),
    })


def _run_material_porosity_initial_state_audit(args, candidate_contract, authority, loaded,
                                                 versions):
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("material-porosity initial-state audit output already contains artifacts")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution_claim.json").open("x", encoding="utf-8") as handle:
        json.dump({
            "slurm_job_id": os.environ["SLURM_JOB_ID"], "config_sha256": _sha256(args.config),
            "contract_sha256": _canonical_json_sha256(authority),
            "method_authorization": candidate_contract["method_authorization"],
            "source_graph_report_sha256": authority["source_graph_report_sha256"],
        }, handle, allow_nan=False)
    (output / "README.md").write_text(
        "# Material-volume porosity initial-state audit\n\n"
        "Compares the native and candidate initial inventories against the RPT100 boundary. "
        "Differences and historical gates are descriptive and do not release continuation.\n",
        encoding="utf-8",
    )
    summary_path = output / "summary.json"
    event_plan = []
    for index, variant in enumerate(("native", "material"), start=1):
        event_plan.extend([
            ("model_build_started", variant, "factory_attempt", index),
            ("model_build_completed", variant, "completed_models", index),
            ("initial_evaluation_started", variant, "evaluation_attempt", index),
            ("initial_evaluation_completed", variant, "completed_evaluations", index),
        ])
    progress = []
    actual = {
        "standard_parameter_audit_dfns": None, "wetted_factory_calls_started": 0,
        "solver_constructions": 0, "simulation_builds": None,
        "initial_evaluation_passes_completed": 0,
        "total_dfn_factory_calls": None,
    }
    summary = {
        "purpose": authority["purpose"], "mode": "material_porosity_initial_state_audit",
        "status": "initializing", "parameter_truth_available": False,
        "verdict_emitted": False, "source_matched": False,
        "old_checkpoint_compatibility_assumed": False,
        "old_boundary_comparison_used_as_acceptance": False,
        "continuation_state_emitted": False, "next_numerical_execution_released": False,
        "actual_counters": actual,
        "initial_evaluation_count_semantics": (
            "two per-model audit passes, each including one Simulation.build and its parameter processing/discretisation"),
        "solver_construction_semantics": (
            "one IDAKLUSolver through the registered _make_solver, including root-method construction; the solver is not called"),
        "progress_events": progress, "input": None, "solver_provenance": None,
    }
    _publish(summary_path, summary)
    candidate = bundle = report = solver_provenance = None
    try:
        import pybamm
        from degradation.joule_mj1_dryout_bridge import DryoutBoundary
        from degradation.joule_mj1_porosity import audit_material_volume_porosity_initial_state
        from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
        from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary
        from scripts.joule_mj1_7d_pilot import _parameter_candidate
        from scripts.joule_mj1_7d_rpt_diagnostic import _make_solver

        def publish_progress(event):
            position = len(progress)
            if position >= len(event_plan):
                raise ValueError("material-porosity initial-state emitted excess progress")
            name, variant, counter, count = event_plan[position]
            if (event != {"event": name, "variant": variant, counter: count}
                    or type(event[counter]) is not int):
                raise ValueError("material-porosity initial-state progress differs from its scope")
            progress.append(dict(event))
            if counter == "factory_attempt":
                actual["wetted_factory_calls_started"] = count
            elif counter == "completed_evaluations":
                actual["initial_evaluation_passes_completed"] = count
            if actual["standard_parameter_audit_dfns"] == 1:
                actual["total_dfn_factory_calls"] = 1 + actual["wetted_factory_calls_started"]
            summary["status"] = "initial_state_audit_running"
            _publish(summary_path, summary)
            print(json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)

        summary["stage"] = "parameter_mapping_and_standard_dfn_key_audit_started"
        _publish(summary_path, summary)
        with corrected_spatial_averages():
            candidate, bundle = _parameter_candidate(
                loaded["base"], args.data_root, args.results_root)
            actual["standard_parameter_audit_dfns"] = 1
            actual["total_dfn_factory_calls"] = 1
            if (candidate.draw_index != authority["draw_index"]
                    or not candidate.parameter_keys_complete_for_audited_dfn
                    or bundle["posterior_sha256"] != authority["inputs_sha256"][
                        "results/SBI_0.1C/parameter_trajectory_cell_1/posterior_draws.npz"]
                    or bundle["observation_sha256"] != authority["inputs_sha256"][
                        "data/LG_MJ1/observations/cell_1/rpt_100/observation_qv.npy"]):
                raise ValueError("material-porosity initial-state parameter/input identity differs")
            summary["input"] = {
                "draw_index": candidate.draw_index,
                "posterior_sha256": bundle["posterior_sha256"],
                "observation_sha256": bundle["observation_sha256"],
                "seven_d_log10": list(candidate.seven_d_log10_values),
                "seven_d_role": candidate.seven_d_role,
                "parameter_keys_complete_for_audited_dfn": True,
            }
            summary["stage"] = "parameter_mapping_and_standard_dfn_key_audit_completed"
            _publish(summary_path, summary)

            derivative = loaded["derivative_context"]
            actual["solver_constructions"] = None
            summary["stage"] = "IDAKLU_solver_construction_started_not_called"
            _publish(summary_path, summary)
            solver, solver_provenance = _make_solver(
                pybamm, derivative, loaded["base"], versions=versions)
            actual["solver_constructions"] = 1
            summary["solver_provenance"] = solver_provenance
            seed = loaded["domain"]["accessible_domain_seed"]
            boundary = AccessibleDomainBoundary(
                accessible_fraction=float(seed["accessible_fraction"]),
                dry_pore_volume_m3=float(seed["dry_pore_volume_m3"]),
                local=DryoutBoundary.from_seed(loaded["base"]["reservoir_state"]["values"]),
                dry_solid_increment=SolidLithiumInventory(**seed["dry_solid_increment_mol"]))
            report = audit_material_volume_porosity_initial_state(
                parameter_values=candidate.parameter_values, solver=solver,
                var_pts=loaded["base"]["solver"]["var_pts"], boundary=boundary,
                amount_tolerance_mol=authority["amount_tolerance_mol"],
                volume_tolerance_m3=authority["volume_tolerance_m3"],
                publish_progress=publish_progress)
        json.dumps(report, ensure_ascii=False, allow_nan=False)
        if len(progress) != len(event_plan):
            raise ValueError("material-porosity initial-state progress is incomplete")
        report_path = output / "initial_state_audit.json"
        _publish(report_path, report)
        summary["report"] = {"path": report_path.name, "sha256": _sha256(report_path)}
        if (report.get("factory_calls") != 2 or report.get("initial_evaluations") != 2
                or report.get("simulation_builds") != 2
                or report.get("standard_parameter_audit_dfns_included") is not False
                or set(report.get("models", {})) != {"native", "material"}
                or report.get("operations") != {
                    "ic_solves": 0, "integrations": 0, "pickle_reads": 0, "training": 0}):
            raise ValueError("material-porosity initial-state report differs from its registered scope")
        actual.update(
            simulation_builds=report["simulation_builds"],
            initial_evaluation_passes_completed=report["initial_evaluations"],
            total_dfn_factory_calls=1 + report["factory_calls"],
        )
        summary.update(status="completed", stage="initial_state_comparison_completed")
    except Exception as exc:
        summary.update(status="execution_error", failure_message=f"{type(exc).__name__}: {exc}",
                       failure_traceback=traceback.format_exc())
        actual["total_dfn_factory_calls"] = (
            1 + actual["wetted_factory_calls_started"]
            if actual["standard_parameter_audit_dfns"] == 1 else None)
    _publish(summary_path, summary)
    _write_material_porosity_initial_audit_manifest(
        output, args, candidate_contract, authority, versions, summary)
    return 0 if summary["status"] == "completed" else 1


def _write_rpt_volume_context_manifest(
    output, args, authority, source_metadata, checkpoint, bundle, versions,
):
    _publish(output / "source_manifest.json", {
        "purpose": authority["purpose"],
        "mode": "rpt_volume_context",
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "config_sha256": _sha256(args.config),
        "rpt_volume_context_contract_sha256": _canonical_json_sha256(authority),
        "method_authorization": authority["method_authorization"],
        "execution_authorization": authority["authorization"],
        "source_run": authority["source_run"],
        "source_execution_config_sha256": authority[
            "source_execution_config_sha256"],
        "source_artifacts": {
            key: {"path": authority[key], "sha256": authority[f"{key}_sha256"]}
            for key in RPT_VOLUME_CONTEXT_SOURCE_ARTIFACTS
        },
        "source_state_unpickled": True,
        "source_checkpoint_scope": checkpoint.source_metadata.get("rpt_checkpoint_scope"),
        "source_record_sha256": _canonical_json_sha256(checkpoint.record),
        "source_provenance": checkpoint.provenance,
        "m101_source_validation": source_metadata["m101_source_validation"],
        "source_validation": source_metadata["source_validation"],
        "parameter_bundle_sha256": {
            key: bundle[key] for key in ("posterior_sha256", "observation_sha256")
        },
        "solver_runtime_versions": versions,
        "solver_recipe_source": source_metadata["solver_recipe_source"],
        "solver_recipe_sha256": source_metadata["solver_recipe_sha256"],
        "solver_provenance": source_metadata["solver_provenance"],
        "scope": {
            "rpt_cycle": 200,
            "batch_index": 18,
            "rpt_batch_attempts": 1,
            "rpt_step_attempts": 2,
            "rpt_protocol_attempts": 0,
            "m_cycle_attempts": 0,
            "m201_attempts": 0,
            "training": 0,
            "native_compilations": 0,
        },
        "volume_diagnostic_read_only": True,
        "model_equations_changed": False,
        "prior_or_state_changed": False,
        "solver_or_tolerance_changed": False,
        "physical_gate_changed": False,
        "next_m_released": False,
        "runtime_sources_sha256": {
            relative: _sha256(PROJECT_ROOT / relative)
            for relative in sorted(RPT_VOLUME_CONTEXT_SOURCE_CODE_FILES)
        },
    })


def _run_rpt_volume_context(
    args, authority, loaded, source_metadata, checkpoint,
    candidate, template, bundle, batch, versions,
):
    import pybamm

    output = args.output_dir.resolve()
    if output.exists() and any(path.name != "README.md" for path in output.iterdir()):
        raise FileExistsError("RPT volume-context output already contains run artifacts")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution_claim.json").open("x", encoding="utf-8") as handle:
        json.dump({
            "slurm_job_id": os.environ["SLURM_JOB_ID"],
            "config_sha256": _sha256(args.config),
            "rpt_volume_context_contract_sha256": _canonical_json_sha256(authority),
            "source_execution_config_sha256": authority[
                "source_execution_config_sha256"],
        }, handle, allow_nan=False)
    if not (output / "README.md").exists():
        (output / "README.md").write_text(
            "# RPT200 单批体积分解观察\n\n"
            "从 39864 已接受 batch 17 开始，只执行 RPT200 batch 18 的两个命名步骤；"
            "保存核心 forward 发布的同批起止体积分解。本输出不授权下一 M。\n",
            encoding="utf-8",
        )

    source_provenance = checkpoint.provenance
    if (not isinstance(source_provenance, dict)
            or source_provenance.get("completed_cycle") != 200
            or source_provenance.get("completed_event") != "rpt200_batch_complete"
            or source_provenance.get("batch_index") != 17
            or source_provenance.get("scope") != "single_rpt_batch"
            or source_provenance.get("full_rpt_protocol_complete") is not False):
        raise ValueError("loaded RPT volume-context checkpoint provenance differs")
    path = output / "summary.json"
    summary = {
        "purpose": authority["purpose"],
        "mode": "rpt_volume_context",
        "status": "initializing",
        "source_run": authority["source_run"],
        "source_summary": authority["source_summary"],
        "source_summary_sha256": authority["source_summary_sha256"],
        "source_state_sha256": authority["source_state_sha256"],
        "source_execution_config_sha256": authority[
            "source_execution_config_sha256"],
        "source_validation": source_metadata["source_validation"],
        "source_batch_index": 17,
        "source_matched": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "rpt_protocol_attempts": 0,
        "rpt_batch_attempts": 0,
        "rpt_step_attempts": 0,
        "m_cycle_attempts": 0,
        "m201_attempts": 0,
        "training": 0,
        "native_compilations": 0,
        "full_rpt_protocol_complete": False,
        "accepted_checkpoint_persisted": False,
        "next_m_released": False,
        "volume_diagnostic": None,
        "negative_jtot_atol_audit": [],
        "solver_provenance": None,
        "solver_progress": None,
        "attempt": None,
    }
    _publish(path, summary)
    _write_rpt_volume_context_manifest(
        output, args, authority, source_metadata, checkpoint, bundle, versions,
    )
    solver_state = {"provenance": None}

    try:
        def progress(event):
            if isinstance(event, dict) and event.get("event") == "solver_step_started":
                summary["rpt_step_attempts"] += 1
                if summary["rpt_step_attempts"] > authority[
                        "maximum_rpt_step_attempts"]:
                    raise RuntimeError("RPT volume-context exceeded its two-step limit")
            summary["solver_progress"] = _to_rpt200_json_value(event)
            _publish(path, summary)

        def solver_factory():
            from scripts.joule_mj1_7d_rpt_diagnostic import _make_solver

            solver, provenance = _make_solver(
                pybamm, loaded["derivative_context"], loaded["base"], versions=versions,
            )
            expected = source_metadata["solver_provenance"]
            if json.dumps(provenance, sort_keys=True, allow_nan=False) != json.dumps(
                    expected, sort_keys=True, allow_nan=False):
                raise ValueError("RPT volume-context IDAKLU provenance differs from 39864")
            if solver_state["provenance"] is None:
                solver_state["provenance"] = provenance
                summary["solver_provenance"] = provenance
            elif json.dumps(provenance, sort_keys=True, allow_nan=False) != json.dumps(
                    solver_state["provenance"], sort_keys=True, allow_nan=False):
                raise ValueError("RPT volume-context IDAKLU provenance changed")
            return solver

        with corrected_spatial_averages():
            runner = JouleMj1WettedDomainForward(
                full_parameter_values=candidate.parameter_values,
                log10_7d_parameters=loaded["base"]["seven_d_log10"],
                solver=solver_factory(), handoff=checkpoint.handoff,
                max_step_duration=template.max_step_duration, var_pts=template.var_pts,
                amount_tolerance_mol=loaded["domain"]["amount_tolerance_mol"],
                volume_tolerance_m3=loaded["domain"]["volume_tolerance_m3"],
                progress_callback=progress, positive_current_candidate=True,
                negative_jtot_atol_a_m2=RPT_VOLUME_CONTEXT_NEGATIVE_JTOT_ATOL_A_M2,
                negative_jtot_atol_allow_cv=True, volume_diagnostic=True,
            )
            summary["status"] = "rpt200_batch_18_running"
            summary["rpt_batch_attempts"] = 1
            _publish(path, summary)
            coupled = runner.run_coupled_rpt_batch(
                batch=batch,
                starting_solution=checkpoint.native_state,
                starting_state_provenance=checkpoint.provenance,
                boundary=checkpoint.boundary,
                mechanical_lam_increment_mol=checkpoint.mechanical_lam_increment_mol,
                ec_partial_molar_volume_m3_mol=loaded["domain"][
                    "ec_partial_molar_volume_m3_mol"],
            )
        record = dict(coupled)
        solved = record.pop("forward", None)
        if not isinstance(solved, dict):
            raise ValueError("RPT volume-context coupled batch has no forward record")
        audit = getattr(runner, "negative_jtot_atol_audit", None)
        audit_records = list(audit) if isinstance(audit, list) else []
        trajectory_arrays = {}
        record["forward"] = _record(solved, "rpt200_batch_18", trajectory_arrays)
        record["negative_jtot_atol_audit"] = audit_records
        trajectory = None
        if trajectory_arrays:
            trajectory_path = output / "rpt200_batch_18_trajectory.npz"
            _atomic_save_to_rpt200_trajectory(trajectory_path, trajectory_arrays)
            trajectory = {
                "path": trajectory_path.name,
                "sha256": _sha256(trajectory_path),
                "series_count": len(trajectory_arrays),
            }
        report = _to_rpt200_json_value(record)
        if trajectory is not None:
            report["trajectory"] = trajectory
        _publish(output / "rpt200_batch_18.json", report)
        summary["attempt"] = {
            "record": "rpt200_batch_18.json",
            "record_sha256": _sha256(output / "rpt200_batch_18.json"),
        }
        summary["negative_jtot_atol_audit"] = audit_records

        if solved.get("status") != "completed":
            summary.update(
                status=record.get("status") or "cycle_solver_failed",
                failure_message=solved.get("failure_message"),
                failure_traceback=solved.get("failure_traceback"),
                accepted_for_continuation=False,
                volume_diagnostic=None,
            )
            _publish(path, summary)
            return 1

        if not _negative_jtot_atol_audit_matches_batch(
                audit, batch, RPT_VOLUME_CONTEXT_NEGATIVE_JTOT_ATOL_A_M2):
            raise ValueError("RPT volume-context jtot-atol audit differs from batch 18")
        observables = record.get("dryout_observables")
        diagnostic = (observables.get("volume_diagnostic")
                      if isinstance(observables, dict) else None)
        if (not isinstance(diagnostic, dict)
                or "start_time_s" not in diagnostic
                or "end_time_s" not in diagnostic):
            raise ValueError("RPT volume-context forward record is missing start/end diagnostics")
        summary["volume_diagnostic"] = diagnostic
        summary["accepted_for_continuation"] = (
            record.get("accepted_for_continuation") is True
            and record.get("status") == "completed"
        )
        summary["status"] = (
            "diagnostic_batch_accepted" if summary["accepted_for_continuation"]
            else record.get("status") or "rpt200_batch_18_rejected"
        )
    except Exception as exc:
        summary.update(
            status="execution_error",
            failure_message=f"{type(exc).__name__}: {exc}",
            failure_traceback=traceback.format_exc(),
        )
    _publish(path, summary)
    return 0 if summary["status"] == "diagnostic_batch_accepted" else 1


def _validate_positive_current_tail_contract(config):
    # Reject the default closed contract before reading run inputs or creating output.
    if config.get("execution_approved") is not True:
        raise ValueError("positive-current RPT tail execution_approved must be true")
    if config.get("authorization") is None:
        raise ValueError("positive-current RPT tail requires a separate execution authorization")
    if config.get("budget_consumed") is not False:
        raise ValueError("positive-current RPT tail budget is consumed")
    expected = {
        "purpose": "cell_1_positive_current_rpt100_tail",
        "method_approved": True,
        "maximum_rpt_protocol_attempts": 1,
        "maximum_rpt_batch_attempts": 20,
        "maximum_rpt_step_attempts": 74,
        "maximum_m_cycle_attempts": 0,
        "retry_failed_batches": False,
        "stop_on_first_failure": True,
        "source_matched": False,
        "anchor_at_0p1c_discharge": True,
        "posterior_training_authorized": False,
    }
    for key, value in expected.items():
        actual = config.get(key)
        if (actual is not value if isinstance(value, bool)
                else (isinstance(actual, bool) or actual != value)):
            raise ValueError(f"positive-current RPT tail contract differs: {key}")
    if set(config.get("source_sha256", {})) != TAIL_SOURCE_FILES:
        raise ValueError("positive-current RPT tail source SHA manifest differs")
    if (type(config.get("negative_jtot_atol_a_m2")) not in (int, float)
            or config["negative_jtot_atol_a_m2"] != 1e-10):
        raise ValueError("positive-current RPT tail component atol must be the registered 1e-10 candidate")
    method_authorization = config.get("method_authorization", {})
    if (not isinstance(method_authorization, dict)
            or method_authorization.get("source")
                != "Explicit user approval call_d190acd6cae34365a8f245dd85bdf491, 2026-10-28 Asia/Shanghai"
            or not isinstance(method_authorization.get("scope"), str)
            or not method_authorization["scope"].strip()):
        raise ValueError("positive-current RPT tail method approval source or scope differs")
    authorization = config["authorization"]
    if (not isinstance(authorization, dict)
            or not isinstance(authorization.get("source"), str)
            or not authorization["source"].strip()
            or not isinstance(authorization.get("scope"), str)
            or not authorization["scope"].strip()):
        raise ValueError("positive-current RPT tail execution authorization source or scope is missing")


def _tail_contract_path(config, key):
    relative = config.get(key)
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"positive-current RPT tail is missing {key}")
    path = (PROJECT_ROOT / relative).resolve()
    if not path.is_relative_to(PROJECT_ROOT):
        raise ValueError(f"positive-current RPT tail path escapes the project: {key}")
    expected_sha = config.get(f"{key}_sha256")
    if not isinstance(expected_sha, str) or _sha256(path) != expected_sha:
        raise ValueError(f"positive-current RPT tail SHA differs: {key}")
    return path


def _read_tail_contract_json(config, key):
    path = _tail_contract_path(config, key)
    return path, json.loads(path.read_text(encoding="utf-8"))


def _validate_positive_current_tail_reference(summary, manifest, terminal):
    """Qualify the closed 39393 acceptance as eligibility evidence only."""
    scope = terminal.get("scope", {})
    state = terminal.get("continuation_state", {})
    state_audit = terminal.get("checkpoint_loader_read_audit", {})
    gates = terminal.get("gates", {})
    qualifications = terminal.get("qualifications", {})
    slurm = terminal.get("slurm", {})
    if (summary.get("purpose") != "cell_1_positive_current_candidate_rpt_probe"
            or summary.get("status") != "diagnostic_batch_accepted"
            or summary.get("rpt_batch_attempts") != 1
            or summary.get("rpt_protocol_attempts") != 0
            or summary.get("m_cycle_attempts") != 0
            or summary.get("full_rpt_protocol_complete") is not False
            or summary.get("source_matched") is not False
            or summary.get("parameter_truth_available") is not False
            or summary.get("verdict_emitted") is not False
            or summary.get("next_m_cycle") is not None):
        raise ValueError("39393 reference summary is outside accepted-batch eligibility scope")
    if (manifest.get("slurm_job_id") != "39393"
            or manifest.get("git_head") != terminal.get("execution_commit")
            or manifest.get("config_sha256") != terminal.get("approved_config_sha256")):
        raise ValueError("39393 source manifest does not match the terminal audit")
    if (terminal.get("kind") != "metal_volume_candidate_revalidation_terminal_audit"
            or terminal.get("slurm_job_id") != "39393"
            or slurm.get("state") != "COMPLETED"
            or slurm.get("exit_code") != "0:0"
            or slurm.get("requeue") != 0
            or slurm.get("restarts") != 0
            or terminal.get("budget_closed") is not True
            or terminal.get("unused_budget_reusable") is not False):
        raise ValueError("39393 numerical budget is not a closed completed reference")
    if (scope.get("candidate_batch_attempts") != 1
            or scope.get("rpt_step_attempts") != 4
            or scope.get("completed_named_events") != 4
            or scope.get("accepted_batches") != 1
            or scope.get("baseline_control_integration") != 0
            or scope.get("full_RPT") != 0
            or scope.get("M") != 0
            or scope.get("retry_or_replacement") != 0
            or scope.get("training") != 0):
        raise ValueError("39393 reference execution scope differs")
    state_sha = state.get("sha256")
    if (state_audit.get("passed") is not True
            or state_audit.get("state_shape") != [180, 1]
            or state_audit.get("all_finite") is not True
            or state.get("round_trip_verified") is not True
            or not isinstance(state_sha, str) or len(state_sha) != 64
            or terminal.get("artifacts_sha256", {}).get("rpt100_batch_1_state.pkl") != state_sha):
        raise ValueError("39393 accepted checkpoint qualification differs")
    if (gates.get("all_named_events_completed") is not True
            or gates.get("physical_state_valid") is not True
            or gates.get("external_update_accepted") is not True
            or gates.get("boundary_update_accepted") is not True
            or not isinstance(gates.get("whole_cell_lithium_residual_mol"), (int, float))
            or abs(gates["whole_cell_lithium_residual_mol"]) > gates.get("amount_tolerance_mol", -1)
            or not isinstance(gates.get("solid_displacement_pore_residual_m3"), (int, float))
            or abs(gates["solid_displacement_pore_residual_m3"]) > gates.get("volume_tolerance_m3", -1)):
        raise ValueError("39393 accepted state physical gates differ")
    if (qualifications.get("source_matched") is not False
            or qualifications.get("parameter_truth_available") is not False
            or qualifications.get("verdict_emitted") is not False
            or qualifications.get("full_RPT_or_next_M_released") is not False
            or qualifications.get("production_solver_switched") is not False):
        raise ValueError("39393 qualification was broadened beyond next-M eligibility")


def _load_positive_current_tail_inputs(config):
    _validate_positive_current_tail_contract(config)
    base_path, base_config = _read_tail_contract_json(config, "base_rpt_pilot_contract")
    derivative_path, derivative = _read_tail_contract_json(config, "base_derivative_context_contract")
    if base_path != (PROJECT_ROOT / "configs/joule_mj1_7d_rpt_pilot.json").resolve():
        raise ValueError("positive-current RPT tail must inherit the registered 39065 base contract")
    base_budget = base_config.get("budget_consumed", {})
    if (base_config.get("execution_approved") is not False
            or not isinstance(base_budget, dict)
            or base_budget.get("slurm_job_id") != 39065
            or base_budget.get("scheduler_status") != "FAILED"
            or base_budget.get("unused_budget_reusable") is not False):
        raise ValueError("39065 source contract is not a closed historical input snapshot")
    if derivative.get("purpose") != "cell_1_nominal_rpt_batch_idaklu_derivative_context":
        raise ValueError("positive-current RPT tail solver source is not the closed derivative-context snapshot")
    derivative_budget = derivative.get("budget_consumed", {})
    if (derivative.get("execution_approved") is not False
            or not isinstance(derivative_budget, dict)
            or derivative_budget.get("slurm_job_id") != "39262"
            or derivative_budget.get("state") != "FAILED"
            or derivative_budget.get("unused_steps_reusable") is not False):
        raise ValueError("39262 solver recipe source is not a closed historical snapshot")
    effective_solver = derivative.get("effective_solver", {})
    if (effective_solver.get("kind") != "IDAKLUSolver"
            or effective_solver.get("versions") != {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"}
            or effective_solver.get("effective_options", {}).get("nonlinear_convergence_coefficient") != 0.33):
        raise ValueError("positive-current RPT tail solver recipe differs from the frozen derivative context")

    reference_paths = {}
    references = {}
    for key in ("reference_accepted_summary", "reference_accepted_manifest", "reference_accepted_terminal_audit"):
        path, payload = _read_tail_contract_json(config, key)
        reference_paths[key] = path
        references[key] = payload
    _validate_positive_current_tail_reference(
        references["reference_accepted_summary"], references["reference_accepted_manifest"],
        references["reference_accepted_terminal_audit"],
    )
    terminal = references["reference_accepted_terminal_audit"]
    artifact_hashes = terminal.get("artifacts_sha256", {})
    if (artifact_hashes.get("summary.json") != _sha256(reference_paths["reference_accepted_summary"])
            or artifact_hashes.get("source_manifest.json") != _sha256(reference_paths["reference_accepted_manifest"])):
        raise ValueError("39393 JSON artifacts do not match its terminal audit")

    source_hashes = config["source_sha256"]
    for relative, expected_sha in source_hashes.items():
        source_path = (PROJECT_ROOT / relative).resolve()
        if not source_path.is_relative_to(PROJECT_ROOT) or _sha256(source_path) != expected_sha:
            raise ValueError(f"positive-current RPT tail source SHA differs: {relative}")
    base, domain, method = _load_inputs(base_config)
    return {
        "base": base, "domain": domain, "method": method,
        "base_config": base_config, "derivative_context": derivative,
        "reference_summary": references["reference_accepted_summary"],
        "reference_manifest": references["reference_accepted_manifest"],
        "reference_terminal_audit": terminal,
        "contract_path": PROJECT_ROOT / POSITIVE_CURRENT_TAIL_CONTRACT,
        "base_path": base_path, "derivative_path": derivative_path,
    }


def _load_material_porosity_tail_inputs(candidate, authority, closed_tail,
                                        initial_state_evidence):
    """Reuse the strict historical input loader through an unpersisted runtime view."""
    runtime_tail = dict(closed_tail)
    runtime_tail.update(
        execution_approved=True,
        authorization=authority["authorization"],
        budget_consumed=False,
        source_sha256={relative: _sha256(PROJECT_ROOT / relative)
                       for relative in TAIL_SOURCE_FILES},
    )
    # The closed 39640 JSON is immutable. This ephemeral view only allows the new,
    # separately authorized candidate to reuse the source/input integrity checks.
    loaded = _load_positive_current_tail_inputs(runtime_tail)
    loaded["material_porosity_context"] = {
        "candidate": candidate,
        "authority": authority,
        "initial_state_evidence": initial_state_evidence,
        "closed_tail_contract_sha256": authority["base_closed_tail_contract_sha256"],
        "closed_tail_method_authorization": closed_tail["method_authorization"],
    }
    run_authority = dict(runtime_tail)
    run_authority.update(authority)
    return loaded, run_authority


def _require_compute_job():
    if (not os.getenv("SLURM_JOB_ID", "").isdigit()
            or os.getenv("SLURM_JOB_PARTITION") != "CPUcompute"
            or os.getenv("SLURM_CPUS_PER_TASK") != "4"):
        raise ValueError("nominal RPT pilot requires a CPUcompute Slurm job with4 CPUs")


def _require_material_porosity_tail_job(authority):
    _require_compute_job()
    node = authority["resource_scope"]["node"]
    if os.getenv("SLURMD_NODENAME") != node:
        raise ValueError(f"material-porosity candidate requires the registered node {node}")


def _require_positive_current_tail_job():
    _require_compute_job()
    if os.getenv("SLURMD_NODENAME") != "c10":
        raise ValueError("positive-current RPT tail requires the registered CPUcompute node c10")


def _write_runtime_manifest(output, config_path, reference, bundle):
    paths = set(PROJECT_ROOT.glob("src/degradation/joule_mj1*.py"))
    paths.update(PROJECT_ROOT.glob("src/degradation/li2025*.py"))
    paths.update(PROJECT_ROOT.glob("src/calibration/sbi_0p1c_*.py"))
    paths.update(PROJECT_ROOT.glob("configs/cell_specs/*.py"))
    paths.update(PROJECT_ROOT / p for p in (
        "scripts/joule_mj1_7d_rpt_pilot.py", "scripts/joule_mj1_7d_pilot.py",
        "scripts/joule_mj1_7d_response.py", *INPUTS.values()))
    _publish(output / "source_manifest.json", {
        "stage": "before_first_numerical_attempt", "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "config_sha256": _sha256(config_path), "reference_source": reference["source"],
        "posterior_sha256": bundle["posterior_sha256"], "observation_sha256": bundle["observation_sha256"],
        "runtime_sources_sha256": {p.relative_to(PROJECT_ROOT).as_posix(): _sha256(p) for p in sorted(paths)},
    })


def _runtime_versions():
    from scripts.joule_mj1_7d_rpt_diagnostic import _runtime_versions as read_versions
    return read_versions()


def _tail_runtime_versions(loaded):
    from scripts.joule_mj1_7d_rpt_diagnostic import _validate_runtime_versions
    versions = _runtime_versions()
    _validate_runtime_versions(versions)
    expected = loaded["derivative_context"]["effective_solver"]["versions"]
    if versions != expected:
        raise ValueError("positive-current RPT tail runtime versions differ from the derivative-context solver")
    return versions


def _write_tail_runtime_manifest(output, config_path, authority, loaded, reference, bundle,
                                 versions, solver_provenance=None):
    _write_runtime_manifest(output, config_path, reference, bundle)
    manifest_path = output / "source_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    paths = {PROJECT_ROOT / relative for relative in TAIL_SOURCE_FILES}
    paths.update(PROJECT_ROOT / relative for relative in (
        POSITIVE_CURRENT_TAIL_CONTRACT, authority["base_rpt_pilot_contract"],
        authority["base_derivative_context_contract"], authority["reference_accepted_summary"],
        authority["reference_accepted_manifest"], authority["reference_accepted_terminal_audit"],
    ))
    manifest.update({
        "purpose": authority["purpose"],
        "tail_contract_sha256": _sha256(loaded["contract_path"]),
        "base_rpt_pilot_contract_sha256": authority["base_rpt_pilot_contract_sha256"],
        "base_derivative_context_contract_sha256": authority["base_derivative_context_contract_sha256"],
        "reference_accepted_summary_sha256": authority["reference_accepted_summary_sha256"],
        "reference_accepted_manifest_sha256": authority["reference_accepted_manifest_sha256"],
        "reference_accepted_terminal_audit_sha256": authority["reference_accepted_terminal_audit_sha256"],
        "accepted_reference_39393_is_eligibility_only": True,
        "reference_state_file_read": False,
        "solver_runtime_versions": versions,
        "solver_recipe_source": authority["base_derivative_context_contract"],
        "solver_recipe_sha256": authority["base_derivative_context_contract_sha256"],
        "solver_provenance": solver_provenance,
        "tail_scope": {
            "rpt_protocol_attempts": 1, "rpt_batch_attempts": 20, "rpt_step_attempts": 74,
            "m_cycle_attempts": 0, "positive_current_candidate": True,
            "conditioned_prefix_not_simulated": True,
            "source_matched": False, "m_execution_authorized": False,
        },
    })
    if "negative_jtot_atol_a_m2" in authority:
        manifest["rpt_tail_component_atol"] = {
            "negative_jtot_atol_a_m2": authority["negative_jtot_atol_a_m2"],
            "base_atol": 1e-12,
            "target": "five negative-electrode jtot states resolved by each discrete model y_slices",
            "unchanged_count_rule": "actual_state_count_minus_five",
            "cv_current_atol": 1e-12,
            "error_control_changed": True,
            "atol_error_weight_effect": (
                "per-model atol enters IDAS error weights and may affect NLS/IC and LTE decisions"
            ),
            "root_and_calc_ic_options_changed": False,
            "numerical_path_equivalence_claimed": False,
            "precision_equivalence_claimed": False,
        }
    material_context = loaded.get("material_porosity_context")
    if material_context is not None:
        candidate = material_context["candidate"]
        material_authority = material_context["authority"]
        initial_evidence = material_context["initial_state_evidence"]
        manifest.update({
            "mode": "material_porosity_tail",
            "material_volume_porosity_candidate": True,
            "material_porosity_method_authorization": candidate["method_authorization"],
            "material_porosity_execution_authorization": material_authority["authorization"],
            "material_porosity_execution_scope": {
                key: material_authority[key] for key in (
                    "maximum_rpt_protocol_attempts", "maximum_rpt_batch_attempts",
                    "maximum_rpt_step_attempts", "maximum_m_cycle_attempts",
                    "resource_scope",
                )
            },
            "material_porosity_initial_state_source": {
                "run": material_authority["source_initial_run"],
                "summary_sha256": material_authority["source_initial_summary_sha256"],
                "report": material_authority["source_initial_report"],
                "report_sha256": material_authority["source_initial_report_sha256"],
                "draw_index": initial_evidence["summary"]["input"]["draw_index"],
                "initial_state_equality_is_compatibility_or_acceptance": False,
            },
            "base_closed_tail_contract": {
                "canonical_sha256": material_authority["base_closed_tail_contract_sha256"],
                "method_authorization_source": material_context[
                    "closed_tail_method_authorization"]["source"],
                "method_authorization_role": "historical input/source only",
                "execution_authorization_reused": False,
                "budget_reused": False,
            },
        })
        manifest["runtime_sources_sha256"].update({
            relative: _sha256(PROJECT_ROOT / relative)
            for relative in material_authority["source_code_sha256"]
        })
    manifest["runtime_sources_sha256"].update({
        path.relative_to(PROJECT_ROOT).as_posix(): _sha256(path) for path in sorted(paths)
    })
    _publish(manifest_path, manifest)


def _positive_current_tail_complete(
    rpt, expected_negative_jtot_atol_a_m2=None, *, material_volume_porosity_candidate=False,
):
    provenance = rpt.get("continuation_state_provenance") or {}
    batches = rpt.get("batches", [])
    observed_steps = 0
    mapped_audit = []
    for record in batches:
        forward = record.get("forward", {})
        count = forward.get("completed_event_count")
        if (record.get("accepted_for_continuation") is not True or record.get("status") != "completed"
                or type(count) is not int or count < 0):
            return False
        observed_steps += count
        if expected_negative_jtot_atol_a_m2 is not None:
            audit = record.get("negative_jtot_atol_audit")
            batch = record.get("batch")
            if (not isinstance(batch, dict)
                    or not _negative_jtot_atol_audit_matches_batch(
                        audit, batch, expected_negative_jtot_atol_a_m2)):
                return False
            mapped_audit.extend(audit)
    if expected_negative_jtot_atol_a_m2 is not None:
        if (rpt.get("negative_jtot_atol_a_m2") != expected_negative_jtot_atol_a_m2
                or len(mapped_audit) != 74
                or rpt.get("negative_jtot_atol_audit") != mapped_audit):
            return False
    return (
        rpt.get("status") == "completed"
        and rpt.get("anchor_at_0p1c_discharge") is True
        and rpt.get("full_rpt_protocol_complete") is True
        and rpt.get("source_matched") is False
        and len(batches) == 20
        and rpt.get("accepted_batch_count") == 20
        and rpt.get("completed_step_count") == 74
        and observed_steps == 74
        and provenance.get("full_rpt_protocol_complete") is True
        and provenance.get("conditioned_prefix_not_simulated") is True
        and provenance.get("source_matched") is False
        and provenance.get("scope") == "conditioned_rpt100_tail"
        and provenance.get("expected_batch_count") == 20
        and provenance.get("completed_batch_count") == 20
        and provenance.get("expected_step_count") == 74
        and provenance.get("completed_step_count") == 74
        and (not material_volume_porosity_candidate
             or (rpt.get("material_volume_porosity_candidate") is True
                 and provenance.get("material_volume_porosity_candidate") is True))
    )


def _run_positive_current_tail(args, authority, loaded, versions, *, mode="positive_current_tail"):
    import pybamm

    base, domain, method = loaded["base"], loaded["domain"], loaded["method"]
    material_context = loaded.get("material_porosity_context")
    material_porosity_enabled = material_context is not None
    output = args.output_dir.resolve()
    if output.exists() and any(path.name != "README.md" for path in output.iterdir()):
        raise FileExistsError("positive-current RPT tail output already contains run artifacts")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution_claim.json").open("x", encoding="utf-8") as handle:
        json.dump({
            "slurm_job_id": os.environ["SLURM_JOB_ID"],
            "tail_contract_sha256": _sha256(loaded["contract_path"]),
            "config_sha256": _sha256(args.config),
            **({
                "mode": mode,
                "material_volume_porosity_candidate": True,
                "base_closed_tail_contract_sha256": material_context["authority"][
                    "base_closed_tail_contract_sha256"],
                "material_porosity_execution_authorization": material_context["authority"][
                    "authorization"],
            } if material_porosity_enabled else {}),
        }, handle)
    if not (output / "README.md").exists():
        (output / "README.md").write_text(
            ("# 物质体积孔隙率 RPT100 条件尾段\n\n" if material_porosity_enabled
             else "# 正极局部消元 RPT100 条件尾段\n\n")
            + "只记录以 RPT100 放电锚点为条件的 20 批、74 步计算；未模拟的源协议前缀不补造。"
              "39393 仅为接受态资格证据，运行不读取或续接其状态文件。此运行不自动执行后续 M。\n",
            encoding="utf-8",
        )
    summary = {
        "purpose": authority["purpose"], "mode": mode,
        "status": "initializing", "rpt_protocol_attempts": 0,
        "accepted_rpt_batches": 0, "completed_rpt_steps": 0,
        "m_cycle_attempts": 0, "parameter_truth_available": False,
        "verdict_emitted": False, "source_matched": False,
        "conditioned_prefix_not_simulated": True,
        "full_rpt_protocol_complete": False, "full_144_step_replay_complete": False,
        "completion_scope": "conditioned_rpt100_tail",
        "rpt100_tail_complete": False, "eligible_next_m": False,
        "m_execution_authorized": False,
        "attempts": [{"case": (
            "material_volume_porosity_candidate" if material_porosity_enabled
            else "positive_current_candidate"), "cycles": []}],
        "solver_progress": None, "solver_provenance": None,
    }
    if material_porosity_enabled:
        material_authority = material_context["authority"]
        initial_summary = material_context["initial_state_evidence"]["summary"]
        summary.update({
            "material_volume_porosity_candidate": True,
            "material_porosity_method_authorization": material_context["candidate"][
                "method_authorization"],
            "material_porosity_execution_authorization": material_authority["authorization"],
            "material_porosity_execution_scope": {
                key: material_authority[key] for key in (
                    "maximum_rpt_protocol_attempts", "maximum_rpt_batch_attempts",
                    "maximum_rpt_step_attempts", "maximum_m_cycle_attempts",
                    "resource_scope",
                )
            },
            "material_porosity_initial_state_source": {
                "run": material_authority["source_initial_run"],
                "summary_sha256": material_authority["source_initial_summary_sha256"],
                "report": material_authority["source_initial_report"],
                "report_sha256": material_authority["source_initial_report_sha256"],
                "draw_index": initial_summary["input"]["draw_index"],
                "initial_state_equality_is_compatibility_or_acceptance": False,
            },
            "base_closed_tail_contract_sha256": material_authority[
                "base_closed_tail_contract_sha256"],
            "base_closed_tail_method_authorization_source": material_context[
                "closed_tail_method_authorization"]["source"],
            "base_closed_tail_method_authorization_role": "historical input/source only",
            "base_closed_tail_execution_authorization_reused": False,
            "base_closed_tail_budget_reused": False,
            "next_m_cycle": None,
        })
    negative_jtot_atol_a_m2 = authority.get("negative_jtot_atol_a_m2")
    if negative_jtot_atol_a_m2 is not None:
        summary.update(
            negative_jtot_atol_a_m2=negative_jtot_atol_a_m2,
            base_atol=1e-12,
            negative_jtot_atol_audit=[],
            error_control_changed=True,
            atol_error_weight_effect=(
                "per-model atol enters IDAS error weights and may affect NLS/IC and LTE decisions"
            ),
            root_and_calc_ic_options_changed=False,
            numerical_path_equivalence_claimed=False,
            precision_equivalence_claimed=False,
        )
    attempt = summary["attempts"][0]
    arrays = {}
    path = output / "summary.json"
    _publish(path, summary)
    solver_state = {"provenance": None}
    try:
        with corrected_spatial_averages():
            candidate, template, bundle = _candidate(base, args.data_root, args.results_root)
            reference = load_cell_1_rpt_reference_voltages(data_root=args.data_root)
            observed = load_cell_1_7d_candidate_observations(data_root=args.data_root)
            _write_tail_runtime_manifest(
                output, args.config, authority, loaded, reference, bundle, versions,
            )
            seed = loaded["domain"]["accessible_domain_seed"]
            boundary = AccessibleDomainBoundary(
                seed["accessible_fraction"], seed["dry_pore_volume_m3"],
                DryoutBoundary.from_seed(base["reservoir_state"]["values"]),
                SolidLithiumInventory(**seed["dry_solid_increment_mol"]),
            )
            tolerances = {
                key: loaded["domain"][key]
                for key in ("amount_tolerance_mol", "volume_tolerance_m3",
                            "ec_partial_molar_volume_m3_mol")
            }

            def solver_factory():
                from scripts.joule_mj1_7d_rpt_diagnostic import _make_solver
                solver, provenance = _make_solver(
                    pybamm, loaded["derivative_context"], base, versions=versions,
                )
                if solver_state["provenance"] is None:
                    solver_state["provenance"] = provenance
                    summary["solver_provenance"] = provenance
                    _publish(path, summary)
                    _write_tail_runtime_manifest(
                        output, args.config, authority, loaded, reference, bundle,
                        versions, solver_provenance=provenance,
                    )
                elif json.dumps(provenance, sort_keys=True, allow_nan=False) != json.dumps(
                        solver_state["provenance"], sort_keys=True, allow_nan=False):
                    raise ValueError("positive-current RPT tail IDAKLU provenance changed between batches")
                return solver

            def save(record, solved):
                name = f"rpt100_batch_{record['batch']['batch_index']}"
                _save_accepted_response_state(solved, record, output, name)
                record["forward"] = _record(solved, name, arrays)
                np.savez_compressed(output / "trajectories.npz", **arrays)

            def progress(payload):
                attempt["rpt_protocol"] = payload
                attempt["cycles"] = list(payload.get("batches", []))
                summary["accepted_rpt_batches"] = payload.get("accepted_batch_count", 0)
                summary["completed_rpt_steps"] = payload.get("completed_step_count", 0)
                if negative_jtot_atol_a_m2 is not None:
                    summary["negative_jtot_atol_audit"] = list(
                        payload.get("negative_jtot_atol_audit", []))
                event = payload.get("solver_progress")
                summary["solver_progress"] = {**event, "stage": "rpt100_tail"} if event else None
                _publish(path, summary)

            summary["status"] = "rpt100_tail_running"
            summary["rpt_protocol_attempts"] = 1
            _publish(path, summary)
            rpt = run_cell_1_nominal_rpt(
                rpt_cycle=100, reference=reference, starting_solution=None,
                starting_state_provenance={
                    "cell_id": 1, "rpt_cycle": 100,
                    "completed_event": RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
                    "state_kind": PARAMETER_VALUES_STATE_KIND,
                    "state_semantics": RPT100_EFFECTIVE_STATE_SEMANTICS,
                    "complete_7d_initial_conditions": True,
                    "source": "SHA-bound fixed RPT100 candidate",
                    **({"material_volume_porosity_candidate": True}
                       if material_porosity_enabled else {}),
                },
                boundary=boundary, handoff=None, mechanical_lam_increment_mol=0,
                full_parameter_values=candidate.parameter_values,
                log10_7d_parameters=base["seven_d_log10"],
                solver_factory=solver_factory, max_step_duration=template.max_step_duration,
                var_pts=template.var_pts, anchor_at_0p1c_discharge=True,
                positive_current_candidate=True, method_contract=method,
                negative_jtot_atol_a_m2=negative_jtot_atol_a_m2,
                observed=observed, on_accepted_batch=save, publish_progress=progress,
                **tolerances,
                **({"material_volume_porosity_candidate": True}
                   if material_porosity_enabled else {}),
            )
            attempt["rpt_protocol"] = {k: v for k, v in rpt.items()
                                       if k not in ("continuation_solution", "final_boundary", "final_handoff")}
            attempt["cycles"] = list(rpt.get("batches", []))
            summary["accepted_rpt_batches"] = rpt.get("accepted_batch_count", 0)
            summary["completed_rpt_steps"] = rpt.get("completed_step_count", 0)
            if negative_jtot_atol_a_m2 is not None:
                summary["negative_jtot_atol_audit"] = list(
                    rpt.get("negative_jtot_atol_audit", []))
            summary["solver_progress"] = None
            if _positive_current_tail_complete(
                    rpt, negative_jtot_atol_a_m2,
                    material_volume_porosity_candidate=material_porosity_enabled):
                summary.update(
                    status="completed_rpt100_tail",
                    rpt100_tail_complete=True,
                    eligible_next_m=True,
                    full_rpt_protocol_complete=True,
                    full_144_step_replay_complete=False,
                )
                if material_porosity_enabled:
                    summary["next_m_cycle"] = 101
            elif rpt.get("status") == "completed":
                summary.update(
                    status="rpt100_tail_completion_rejected",
                    failure_message="RPT result did not satisfy the registered whole-tail 20-batch/74-step gates",
                )
            else:
                summary["status"] = "stopped_at_rpt_failure"
    except Exception as exc:
        summary.update(status="execution_error", failure_message=f"{type(exc).__name__}: {exc}",
                       failure_traceback=traceback.format_exc())
    _publish(path, summary)
    return 0 if summary["status"] == "completed_rpt100_tail" else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--results-root", type=Path)
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--positive-current-tail", action="store_true",
                        help="run the separately contracted 20-batch positive-current RPT100 tail; never run M")
    mode_group.add_argument("--post-rpt-m101", action="store_true",
                        help="continue one M101 cycle from the separately contracted completed RPT100 tail")
    mode_group.add_argument("--to-rpt200", action="store_true",
                        help="continue accepted M101 through M200 and one complete RPT200")
    mode_group.add_argument("--to-rpt500", action="store_true",
                        help="continue the accepted material-porosity RPT200 state through M500/RPT500")
    mode_group.add_argument("--rpt-volume-context", action="store_true",
                        help="observe read-only volume diagnostics for RPT200 batch 18")
    mode_group.add_argument("--material-porosity-graph-audit", action="store_true",
                        help="compare native and material-volume porosity model graphs only")
    mode_group.add_argument("--material-porosity-initial-audit", action="store_true",
                        help="compare native and material-volume initial inventories against the RPT100 boundary")
    mode_group.add_argument("--material-porosity-tail", action="store_true",
                        help="run the independently contracted material-porosity 20-batch RPT100 tail")
    parser.add_argument("--material-porosity", action="store_true",
                        help="select the separately contracted material-porosity continuation candidate")
    args = parser.parse_args(argv)
    if args.material_porosity and not (
            args.post_rpt_m101 or args.to_rpt200 or args.to_rpt500):
        parser.error("--material-porosity requires --post-rpt-m101, --to-rpt200, or --to-rpt500")
    if args.to_rpt500 and not args.material_porosity:
        parser.error("--to-rpt500 requires --material-porosity")
    if args.material_porosity_tail:
        args.config = args.config or PROJECT_ROOT / POSITIVE_CURRENT_TAIL_CONTRACT
        _, candidate, authority, closed_tail = _load_material_porosity_rpt_tail_authority(
            args.config)
        initial_state_evidence = _validate_material_porosity_rpt_tail_authority(
            candidate, authority, closed_tail)
        _require_material_porosity_tail_job(authority)
        loaded, run_authority = _load_material_porosity_tail_inputs(
            candidate, authority, closed_tail, initial_state_evidence)
        versions = _tail_runtime_versions(loaded)
        return _run_positive_current_tail(
            args, run_authority, loaded, versions, mode="material_porosity_tail")
    if args.material_porosity_initial_audit:
        args.config = args.config or PROJECT_ROOT / POSITIVE_CURRENT_TAIL_CONTRACT
        _, candidate_contract, authority = _load_material_porosity_initial_state_audit_authority(
            args.config)
        _validate_material_porosity_initial_state_audit_authority(
            candidate_contract, authority,
        )
        _require_material_porosity_graph_audit_job()
        loaded = _load_material_porosity_initial_state_audit_inputs(authority)
        versions = _runtime_versions()
        if versions != loaded["derivative_context"]["effective_solver"]["versions"]:
            raise ValueError("material-porosity initial-state audit runtime versions differ")
        return _run_material_porosity_initial_state_audit(
            args, candidate_contract, authority, loaded, versions,
        )
    if args.material_porosity_graph_audit:
        args.config = args.config or PROJECT_ROOT / POSITIVE_CURRENT_TAIL_CONTRACT
        _, candidate, authority = _load_material_porosity_graph_audit_authority(args.config)
        _validate_material_porosity_graph_audit_authority(candidate, authority)
        _require_material_porosity_graph_audit_job()
        versions = _runtime_versions()
        if versions.get("pybamm") != "26.4.3":
            raise ValueError("material-porosity graph audit requires PyBaMM 26.4.3")
        return _run_material_porosity_graph_audit(
            args, candidate, authority, versions,
        )
    if args.rpt_volume_context:
        args.config = args.config or PROJECT_ROOT / POSITIVE_CURRENT_TAIL_CONTRACT
        contract, authority = _load_rpt_volume_context_authority(args.config)
        _validate_rpt_volume_context_authority(authority)
        _require_positive_current_tail_job()
        candidate_contract = contract["positive_current_candidate"]
        tail = candidate_contract.get("rpt_tail")
        if not isinstance(tail, dict):
            raise ValueError("RPT volume-context requires the registered closed RPT100 tail contract")
        loaded = _load_post_rpt_m101_inputs(tail)
        if (loaded["domain"].get("amount_tolerance_mol")
                != authority["amount_tolerance_mol"]
                or loaded["domain"].get("volume_tolerance_m3")
                    != authority["volume_tolerance_m3"]):
            raise ValueError("RPT volume-context tolerances differ from the source domain contract")
        source_metadata = _load_rpt_volume_context_source_metadata(
            contract, authority, tail, loaded)
        checkpoint = load_coupled_checkpoint(
            project_root=PROJECT_ROOT,
            source_run=authority["source_run"],
            source_summary=authority["source_summary"],
            source_manifest=authority["source_manifest"],
            source_state=authority["source_state"],
            source_summary_sha256=authority["source_summary_sha256"],
            source_manifest_sha256=authority["source_manifest_sha256"],
            source_state_sha256=authority["source_state_sha256"],
            case_name="rpt200_batch_17", completed_cycle=200, batch_index=17,
            amount_tolerance_mol=loaded["domain"]["amount_tolerance_mol"],
        )
        versions = _tail_runtime_versions(loaded)
        with corrected_spatial_averages():
            candidate, template, bundle = _candidate(
                loaded["base"], args.data_root, args.results_root)
        if (bundle.get("posterior_sha256") != source_metadata["posterior_sha256"]
                or bundle.get("observation_sha256")
                    != source_metadata["observation_sha256"]):
            raise ValueError("RPT volume-context parameter bundle differs from the 39864 source")
        reference = load_cell_1_rpt_reference_voltages(data_root=args.data_root)
        batches = nominal_rpt_batch_plan(200, reference)["batches"]
        if len(batches) <= 18:
            raise ValueError("RPT200 protocol plan is missing batch 18")
        batch = batches[18]
        if (batch.get("rpt_cycle") != 200
                or batch.get("batch_index") != 18
                or batch.get("mode_c_rate") != .1
                or batch.get("kind") != "full_discharge"
                or [step.get("phase") for step in batch.get("steps", [])] != [
                    "rpt200_0p1c_full_discharge_cc_00",
                    "rpt200_0p1c_full_discharge_cv_01",
                ]):
            raise ValueError("planned RPT200 batch 18 is not the registered two-step 0.1C discharge")
        return _run_rpt_volume_context(
            args, authority, loaded, source_metadata, checkpoint,
            candidate, template, bundle, batch, versions,
        )
    if args.post_rpt_m101:
        args.config = args.config or PROJECT_ROOT / POSITIVE_CURRENT_TAIL_CONTRACT
        material_candidate = None
        if args.material_porosity:
            contract, material_candidate, authority = _load_material_porosity_continuation_authority(
                args.config, mode="m101")
            _validate_material_porosity_m101_authority(
                contract, material_candidate, authority,
            )
        else:
            contract, authority = _load_post_rpt_m101_authority(args.config)
            _validate_post_rpt_m101_authority(contract, authority)
        if material_candidate:
            _require_material_porosity_tail_job(authority)
        else:
            _require_positive_current_tail_job()
        candidate_contract = contract["positive_current_candidate"]
        tail = candidate_contract["rpt_tail"]
        loaded = _load_post_rpt_m101_inputs(tail)
        material_tail = material_candidate["rpt_tail"] if material_candidate else None
        source_metadata = (
            _load_material_porosity_m101_source_metadata(authority, material_tail, loaded)
            if material_candidate else
            _load_post_rpt_m101_source_metadata(authority, tail, loaded)
        )
        versions = _tail_runtime_versions(loaded)
        checkpoint_kwargs = {
            "project_root": PROJECT_ROOT,
            "source_run": authority["source_run"],
            "source_summary": authority["source_summary"],
            "source_manifest": authority["source_manifest"],
            "source_state": authority["source_state"],
            "source_summary_sha256": authority["source_summary_sha256"],
            "source_manifest_sha256": authority["source_manifest_sha256"],
            "source_state_sha256": authority["source_state_sha256"],
            "amount_tolerance_mol": loaded["domain"]["amount_tolerance_mol"],
            "expected_source_job_id": authority.get("source_job_id", "39640"),
            "expected_execution_config_sha256": source_metadata[
                "expected_execution_config_sha256"],
            "expected_posterior_sha256": source_metadata["posterior_sha256"],
            "expected_observation_sha256": source_metadata["observation_sha256"],
            "expected_solver_recipe_sha256": tail[
                "base_derivative_context_contract_sha256"],
            "expected_solver_provenance": source_metadata["solver_provenance"],
        }
        if material_candidate:
            checkpoint_kwargs["material_volume_porosity_candidate"] = True
        checkpoint = load_completed_rpt_checkpoint(**checkpoint_kwargs)
        with corrected_spatial_averages():
            candidate, template, bundle = _candidate(
                loaded["base"], args.data_root, args.results_root)
        if (bundle.get("posterior_sha256") != source_metadata["posterior_sha256"]
                or bundle.get("observation_sha256")
                    != source_metadata["observation_sha256"]):
            raise ValueError("M101 parameter/observation candidate differs from the completed RPT100 source")
        return _run_post_rpt_m101(
            args, authority, loaded, source_metadata, checkpoint,
            candidate, template, bundle, versions,
        )
    if args.to_rpt200:
        args.config = args.config or PROJECT_ROOT / POSITIVE_CURRENT_TAIL_CONTRACT
        material_candidate = None
        if args.material_porosity:
            contract, material_candidate, authority = _load_material_porosity_continuation_authority(
                args.config, mode="to_rpt200")
            _validate_material_porosity_to_rpt200_authority(
                contract, material_candidate, authority,
            )
        else:
            contract, authority = _load_to_rpt200_authority(args.config)
            _validate_to_rpt200_authority(contract, authority)
        if material_candidate:
            _require_material_porosity_tail_job(authority)
        else:
            _require_positive_current_tail_job()
        candidate_contract = contract["positive_current_candidate"]
        tail = candidate_contract.get("rpt_tail")
        if not isinstance(tail, dict):
            raise ValueError("to-RPT200 requires the registered closed RPT100 tail contract")
        loaded = _load_post_rpt_m101_inputs(tail)
        material_m101_authority = (
            material_candidate.get("m101_continuation") if material_candidate else None
        )
        source_metadata = _load_to_rpt200_source_metadata(
            authority, tail, loaded,
            material_volume_porosity_candidate=bool(material_candidate),
            material_m101_authority=material_m101_authority,
        )
        checkpoint_kwargs = {
            "project_root": PROJECT_ROOT,
            "source_run": authority["source_run"],
            "source_summary": authority["source_summary"],
            "source_manifest": authority["source_manifest"],
            "source_state": authority["source_state"],
            "source_summary_sha256": authority["source_summary_sha256"],
            "source_manifest_sha256": authority["source_manifest_sha256"],
            "source_state_sha256": authority["source_state_sha256"],
            "amount_tolerance_mol": loaded["domain"]["amount_tolerance_mol"],
            "expected_execution_config_sha256": authority[
                "source_execution_config_sha256"],
            "expected_m101_contract_sha256": authority["source_m101_contract_sha256"],
            "expected_source_tail_contract_sha256": authority[
                "source_tail_contract_sha256"],
            "expected_solver_recipe_sha256": source_metadata["solver_recipe_sha256"],
            "expected_solver_provenance": source_metadata["solver_provenance"],
        }
        if material_candidate:
            checkpoint_kwargs["material_volume_porosity_candidate"] = True
        checkpoint = load_accepted_m101_checkpoint(**checkpoint_kwargs)
        versions = _tail_runtime_versions(loaded)
        with corrected_spatial_averages():
            candidate, template, bundle = _candidate(
                loaded["base"], args.data_root, args.results_root)
        if (bundle.get("posterior_sha256") != source_metadata["posterior_sha256"]
                or bundle.get("observation_sha256")
                    != source_metadata["observation_sha256"]):
            raise ValueError("to-RPT200 parameter/observation candidate differs from accepted M101")
        reference = load_cell_1_rpt_reference_voltages(data_root=args.data_root)
        observed = load_cell_1_7d_candidate_observations(data_root=args.data_root)
        return _run_to_rpt200(
            args, authority, loaded, source_metadata, checkpoint,
            candidate, template, bundle, reference, observed, versions,
            material_volume_porosity_candidate=bool(material_candidate),
        )
    if args.to_rpt500:
        args.config = args.config or PROJECT_ROOT / POSITIVE_CURRENT_TAIL_CONTRACT
        contract, material_candidate, authority = _load_material_porosity_to_rpt500_authority(
            args.config)
        _validate_material_porosity_to_rpt500_authority(
            contract, material_candidate, authority,
        )
        _require_material_porosity_rpt500_job(authority)
        positive = contract["positive_current_candidate"]
        tail = positive.get("rpt_tail")
        if not isinstance(tail, dict):
            raise ValueError("to-RPT500 requires the registered material-porosity RPT parameter anchor")
        loaded = _load_post_rpt_m101_inputs(tail)
        reference = load_cell_1_rpt_reference_voltages(data_root=args.data_root)
        source_metadata = _load_material_porosity_to_rpt500_source_metadata(
            authority, loaded, reference,
        )
        versions = _tail_runtime_versions(loaded)
        if versions != loaded["derivative_context"]["effective_solver"]["versions"]:
            raise ValueError("to-RPT500 runtime versions differ from the source IDAKLU recipe")
        checkpoint_kwargs = {
            "project_root": PROJECT_ROOT,
            "source_run": authority["source_run"],
            "source_summary": authority["source_summary"],
            "source_manifest": authority["source_manifest"],
            "source_state": authority["source_state"],
            "source_final_batch_artifact": authority["source_final_batch_artifact"],
            "source_summary_sha256": authority["source_summary_sha256"],
            "source_manifest_sha256": authority["source_manifest_sha256"],
            "source_state_sha256": authority["source_state_sha256"],
            "source_final_batch_artifact_sha256": authority[
                "source_final_batch_artifact_sha256"],
            "amount_tolerance_mol": loaded["domain"]["amount_tolerance_mol"],
            "expected_source_job_id": authority["source_job_id"],
            "expected_execution_config_sha256": authority[
                "source_execution_config_sha256"],
            "expected_to_rpt200_contract_sha256": authority[
                "source_to_rpt200_execution_contract_sha256"],
            "expected_m101_contract_sha256": authority["source_m101_contract_sha256"],
            "expected_closed_m101_contract_sha256": authority[
                "source_closed_m101_contract_sha256"],
            "expected_source_tail_contract_sha256": authority[
                "source_tail_contract_sha256"],
            "expected_solver_recipe_sha256": authority["source_solver_recipe_sha256"],
            "expected_solver_provenance": source_metadata["solver_provenance"],
            "material_volume_porosity_candidate": True,
            "rpt_reference": reference,
        }
        checkpoint = load_completed_rpt200_checkpoint(**checkpoint_kwargs)
        with corrected_spatial_averages():
            candidate, template, bundle = _candidate(
                loaded["base"], args.data_root, args.results_root)
        if (bundle.get("posterior_sha256") != source_metadata["posterior_sha256"]
                or bundle.get("observation_sha256") != source_metadata["observation_sha256"]):
            raise ValueError("to-RPT500 parameter/observation bundle differs from accepted RPT200")
        observed = load_cell_1_7d_candidate_observations(data_root=args.data_root)
        return _run_material_porosity_to_rpt500(
            args, authority, loaded, source_metadata, checkpoint,
            candidate, template, bundle, reference, observed, versions,
        )
    if args.positive_current_tail:
        args.config = args.config or PROJECT_ROOT / POSITIVE_CURRENT_TAIL_CONTRACT
        authority = _load_positive_current_tail_authority(args.config)
        _validate_positive_current_tail_contract(authority)
        _require_positive_current_tail_job()
        loaded = _load_positive_current_tail_inputs(authority)
        versions = _tail_runtime_versions(loaded)
        return _run_positive_current_tail(args, authority, loaded, versions)

    args.config = args.config or PROJECT_ROOT / "configs/joule_mj1_7d_rpt_pilot.json"
    config = json.loads(args.config.read_text(encoding="utf-8"))
    _validate_contract(config)
    base, domain, method = _load_inputs(config)
    _require_compute_job()
    output = args.output_dir.resolve()
    if output.exists() and any(path.name != "README.md" for path in output.iterdir()):
        raise FileExistsError("nominal RPT pilot output already contains run artifacts")
    output.mkdir(parents=True, exist_ok=True)
    # Reserve the destination atomically; a failed/partial job cannot be retried here.
    with (output / "execution_claim.json").open("x", encoding="utf-8") as handle:
        json.dump({"slurm_job_id": os.environ["SLURM_JOB_ID"], "config_sha256": _sha256(args.config)}, handle)
    if not (output / "README.md").exists():
        (output / "README.md").write_text("# 名义RPT独立验证\n\n保留逐批事件、原生状态、轨迹、来源与失败证据；本目录不自动重用。\n", encoding="utf-8")
    summary = {"purpose": config["purpose"], "status": "initializing", "rpt_protocol_attempts": 0,
               "m_cycle_attempts": 0, "parameter_truth_available": False, "verdict_emitted": False,
               "source_matched": False, "attempts": [{"case": "base", "cycles": []}],
               "solver_progress": None}
    attempt = summary["attempts"][0]
    arrays = {}
    path = output / "summary.json"
    _publish(path, summary)
    try:
        import pybamm
        with corrected_spatial_averages():
            candidate, template, bundle = _candidate(base, args.data_root, args.results_root)
            reference = load_cell_1_rpt_reference_voltages(data_root=args.data_root)
            observed = load_cell_1_7d_candidate_observations(data_root=args.data_root)
            _write_runtime_manifest(output, args.config, reference, bundle)
            seed = domain["accessible_domain_seed"]
            boundary = AccessibleDomainBoundary(seed["accessible_fraction"], seed["dry_pore_volume_m3"],
                DryoutBoundary.from_seed(base["reservoir_state"]["values"]),
                SolidLithiumInventory(**seed["dry_solid_increment_mol"]))
            tolerances = {k: domain[k] for k in ("amount_tolerance_mol", "volume_tolerance_m3", "ec_partial_molar_volume_m3_mol")}
            def solver_factory():
                return pybamm.CasadiSolver(mode="safe", rtol=base["solver"]["rtol"],
                    atol=base["solver"]["atol"], max_step_decrease_count=5)
            def save(record, solved):
                name = f"rpt100_batch_{record['batch']['batch_index']}"
                _save_accepted_response_state(solved, record, output, name)
                record["forward"] = _record(solved, name, arrays)
                np.savez_compressed(output / "trajectories.npz", **arrays)
            def progress(payload):
                attempt["rpt_protocol"] = payload
                attempt["cycles"] = list(payload["batches"])
                event = payload.get("solver_progress")
                summary["solver_progress"] = {**event, "stage": "rpt_protocol"} if event else None
                _publish(path, summary)
            summary["status"] = "rpt_running"
            summary["rpt_protocol_attempts"] = 1
            _publish(path, summary)
            rpt = run_cell_1_nominal_rpt(
                rpt_cycle=100, reference=reference, starting_solution=None,
                starting_state_provenance={"cell_id": 1, "rpt_cycle": 100,
                    "completed_event": RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
                    "state_kind": PARAMETER_VALUES_STATE_KIND, "state_semantics": RPT100_EFFECTIVE_STATE_SEMANTICS,
                    "complete_7d_initial_conditions": True, "source": "SHA-bound fixed RPT100 candidate"},
                boundary=boundary, handoff=None, mechanical_lam_increment_mol=0,
                full_parameter_values=candidate.parameter_values, log10_7d_parameters=base["seven_d_log10"],
                solver_factory=solver_factory, max_step_duration=template.max_step_duration,
                var_pts=template.var_pts, anchor_at_0p1c_discharge=True, method_contract=method,
                observed=observed, on_accepted_batch=save, publish_progress=progress, **tolerances)
            if rpt["status"] != "completed":
                summary["status"] = "stopped_at_rpt_failure"
                _publish(path, summary)
                return 1
            def m_progress(event):
                summary["solver_progress"] = {**event, "stage": "m_cycle", "nominal_cycle_number": 101}
                _publish(path, summary)
            runner = JouleMj1WettedDomainForward(full_parameter_values=candidate.parameter_values,
                log10_7d_parameters=base["seven_d_log10"], solver=solver_factory(),
                handoff=rpt["final_handoff"], max_step_duration=template.max_step_duration, var_pts=template.var_pts,
                amount_tolerance_mol=domain["amount_tolerance_mol"], volume_tolerance_m3=domain["volume_tolerance_m3"],
                progress_callback=m_progress)
            summary.update(status="m101_running", m_cycle_attempts=1, solver_progress=None)
            _publish(path, summary)
            coupled = runner.run_coupled_m_cycle(cycle_number=101,
                starting_solution=rpt["continuation_solution"],
                starting_state_provenance=rpt["continuation_state_provenance"],
                boundary=rpt["final_boundary"], mechanical_lam_increment_mol=rpt["mechanical_lam_increment_mol"],
                ec_partial_molar_volume_m3_mol=domain["ec_partial_molar_volume_m3_mol"])
            solved = coupled.pop("forward")
            record = {k: asdict(v) if hasattr(v, "__dataclass_fields__") else v for k, v in coupled.items()}
            record["forward"] = _record(solved, "m101", arrays)
            attempt["cycles"].append(record)
            if record["accepted_for_continuation"]:
                _save_accepted_response_state(solved, record, output, "m101")
            np.savez_compressed(output / "trajectories.npz", **arrays)
            summary["status"] = "completed" if record["accepted_for_continuation"] else "stopped_at_m101_failure"
    except Exception as exc:
        summary.update(status="execution_error", failure_message=f"{type(exc).__name__}: {exc}",
                       failure_traceback=traceback.format_exc())
    _publish(path, summary)
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
