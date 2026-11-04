"""Run the explicitly approved, fixed-condition cell-1 7D candidate pilot.

Importing this module is inert.  The execution authority and all source hashes
are checked before opening simulation inputs, preparing output, or importing a
model-facing implementation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import sys
import traceback
from typing import Any, Mapping

from degradation.joule_mj1_log_governor import ProgressLogGovernor
from degradation.joule_mj1_record_fields import nested_flag


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAB_SIMULATION_ROOT = Path("/data/lab/simulation/BetaBattery")
MINIMUM_FREE_BYTES = 5 * 1024**3
PURPOSE = "joule_mj1_7d_conditional_candidate_simulation"
_NATIVE_KEYS = frozenset({
    "continuation_solution", "final_state", "final_boundary", "final_handoff",
    "native_state", "starting_solution", "parameter_values",
})
_REQUIRED_SOURCE_CODE = frozenset({
    "scripts/joule_mj1_7d_simulate.py",
    "scripts/joule_mj1_7d_rpt_diagnostic.py",
    "scripts/joule_mj1_7d_rpt_pilot.py",
    "slurm/joule_mj1_7d_simulate.sbatch",
    "src/calibration/joule_mj1_7d_simulator.py",
    "src/degradation/joule_mj1_7d_comparison.py",
    "src/degradation/joule_mj1_7d_fixed_parameters.py",
    "src/degradation/joule_mj1_7d_forward.py",
    "src/degradation/joule_mj1_11d_input.py",
    "src/degradation/joule_mj1_ageing_observation.py",
    "src/degradation/joule_mj1_rpt.py",
    "src/degradation/joule_mj1_trajectory.py",
    "src/degradation/joule_mj1_protocol.py",
    "src/degradation/joule_mj1_positive_current.py",
    "src/degradation/joule_mj1_porosity.py",
    "src/degradation/joule_mj1_spatial_average.py",
    "src/degradation/joule_mj1_wetted_domain.py",
    "src/degradation/joule_mj1_wetted_domain_boundary.py",
    "src/degradation/joule_mj1_wetted_domain_forward.py",
    "src/degradation/joule_mj1_dryout.py",
    "src/degradation/joule_mj1_dryout_bridge.py",
    "src/degradation/joule_mj1_state_transfer.py",
    "src/degradation/li2025_7d_parameters.py",
    "configs/cell_specs/lg_mj1_spec.py",
})
_RPT_BATCH_DIAGNOSTIC_SOURCE_CODE = frozenset(_REQUIRED_SOURCE_CODE | {
    "src/degradation/joule_mj1_checkpoint.py",
    "src/degradation/joule_mj1_dryout_observables.py",
    "src/degradation/joule_mj1_pulse_diagnostic.py",
    "src/degradation/joule_mj1_wetting.py",
    "src/degradation/joule_mj1_idaklu_diagnostic.py",
})
_IC_STEP_CONTEXT_SOURCE_CODE = frozenset(
    _RPT_BATCH_DIAGNOSTIC_SOURCE_CODE | {"scripts/joule_mj1_7d_rpt_pilot.py"}
)
_progress_governor: ProgressLogGovernor | None = None


def _emit_progress(payload: Mapping[str, Any]) -> None:
    """Print one progress event through the byte cap and identical-line collapse."""
    global _progress_governor
    if _progress_governor is None:
        _progress_governor = ProgressLogGovernor()
    _progress_governor.emit(payload)
_CANDIDATE_TRAJECTORY_SCOPE = {
    "candidate_count": 1, "candidate_ids": [5], "candidate_role": "explicit_prior_draw",
    "restart_from_original_rpt100_anchor": True, "reuse_40305_state": False,
    "reassemble_phi_dependent_initial_inventory": True,
    "first_m_cycle": 101, "last_m_cycle": 500, "m_cycle_attempts": 400,
    "rpt_cycles": [100, 200, 300, 400, 500], "rpt100_batches": 20, "rpt100_steps": 74,
    "rpt200_500_batches_per_rpt": 38, "rpt200_500_steps_per_rpt": 144,
    "maximum_rpt_batch_attempts": 172, "maximum_rpt_step_attempts": 650,
    "maximum_m_cycle_attempts": 400, "maximum_m501_attempts": 0,
    "conditioned_prefix_not_simulated": True, "retry_failed_candidates": False,
    "replace_failed_candidates": False, "stop_on_first_failure": True,
    "posterior_training_authorized": False,
}
_CANDIDATE_TRAJECTORY_RESOURCES = {
    "partition": "CPUcompute", "node": "c9", "cpus_per_task": 4,
    "time_limit": "24:00:00", "requeue": False,
}
_DROP_DIAGNOSTIC = object()
_DIAGNOSTIC_KEY_PARTS = (
    "status", "reason", "traceback", "exception", "reject", "accept",
    "residual", "balance", "physical", "valid", "failure", "error",
    "cycle", "batch", "phase", "event", "mol", "m3", "volume",
    "inventory", "porosity", "current", "voltage", "tolerance", "count",
    "completed", "attempt", "boundary", "lithium", "li_",
)
_BULK_DIAGNOSTIC_KEYS = frozenset({
    "time_s", "terminal_voltage_v", "current_a", "discharge_capacity_ah",
    "throughput_capacity_ah", "y", "yp", "state", "solution",
})


class ContractError(ValueError):
    """A frozen source or execution contract does not match this run."""


class StorageFailure(RuntimeError):
    """Persistence failed and must stop the whole job."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path, label: str) -> Any:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read {label}: {exc}") from exc
    return value


def _project_file(relative_path: str, label: str) -> Path:
    if not isinstance(relative_path, str) or not relative_path:
        raise ContractError(f"{label} path is missing")
    path = Path(relative_path)
    if path.is_absolute():
        raise ContractError(f"{label} path must be project-relative")
    resolved = (PROJECT_ROOT / path).resolve()
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ContractError(f"{label} path escapes the project root") from exc
    return resolved


def _strict_json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values while preserving bool/int distinctions."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return (left.keys() == right.keys()
                and all(_strict_json_equal(left[key], right[key]) for key in left))
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _strict_json_equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def _validate_candidate_design(contract: Mapping[str, Any], prior: Any) -> list[dict[str, Any]]:
    """Validate the frozen mode control and seven explicit prior draws."""
    design = contract.get("candidate_design")
    if not isinstance(design, dict):
        raise ContractError("candidate_design must be an object")
    if not isinstance(prior, list) or len(prior) != 7:
        raise ContractError("the registered 7D prior must contain seven coordinates")
    names = [item.get("name") for item in prior if isinstance(item, dict)]
    if len(names) != 7 or design.get("parameter_order") != names:
        raise ContractError("candidate parameter order differs from the registered prior")
    if (design.get("seed") != 7 or design.get("rng_kind") != "PCG64"
            or design.get("control_is_iid_prior_draw") is not False
            or design.get("prior_draw_count") != 7):
        raise ContractError("candidate design must retain the registered seed-7 proposal")
    prior_hash = contract.get("source_contracts", {}).get("prior_config_sha256")
    if design.get("source_prior_sha256") != prior_hash:
        raise ContractError("candidate source prior identity differs from its contract")
    candidates = design.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 8:
        raise ContractError("candidate design must list exactly eight fixed cases")

    checked: list[dict[str, Any]] = []
    seen: set[tuple[float, ...]] = set()
    centers: list[float] = []
    for coordinate in prior:
        if (coordinate.get("prior_type") != "triangular"
                or coordinate.get("transform") != "log10"
                or not isinstance(coordinate.get("bounds"), list)
                or len(coordinate["bounds"]) != 2):
            raise ContractError("the candidate source must be the registered log10 triangular prior")
        lower, upper = (float(value) for value in coordinate["bounds"])
        center = float(coordinate["center"])
        if not all(math.isfinite(value) for value in (lower, center, upper)) or not lower <= center <= upper:
            raise ContractError("registered prior bounds or mode are invalid")
        centers.append(center)

    for expected_id, raw in enumerate(candidates):
        if not isinstance(raw, dict) or raw.get("candidate_id") != expected_id:
            raise ContractError("candidate IDs must be the fixed ordered range 0 through 7")
        vector = raw.get("seven_d_log10")
        if not isinstance(vector, list) or len(vector) != 7:
            raise ContractError(f"candidate {expected_id} must have seven explicit log10 values")
        try:
            values = tuple(float(value) for value in vector)
        except (TypeError, ValueError) as exc:
            raise ContractError(f"candidate {expected_id} contains nonnumeric coordinates") from exc
        if not all(math.isfinite(value) for value in values):
            raise ContractError(f"candidate {expected_id} contains a nonfinite coordinate")
        for index, (value, coordinate) in enumerate(zip(values, prior)):
            lower, upper = (float(bound) for bound in coordinate["bounds"])
            if not lower <= value <= upper:
                raise ContractError(f"candidate {expected_id} coordinate {index} is outside the prior")
        if expected_id == 0:
            if (raw.get("role") != "feasibility_seed"
                    or raw.get("source") != "registered_prior_mode_control_not_iid"
                    or values != tuple(centers)):
                raise ContractError("candidate 0 must be the registered non-IID prior-mode control")
        else:
            if (raw.get("role") != "explicit_prior_draw"
                    or raw.get("source") != "registered_independent_log10_triangular_prior_seed7"):
                raise ContractError(f"candidate {expected_id} is not a registered explicit prior draw")
            if values in seen:
                raise ContractError("registered explicit prior draws must be distinct")
            seen.add(values)
        checked.append({
            "candidate_id": expected_id,
            "role": raw["role"],
            "seven_d_log10": list(values),
            "source": raw["source"],
        })
    if len(seen) != 7 or tuple(centers) in seen:
        raise ContractError("explicit prior draws must be distinct from one another and the mode control")
    return checked


def _validate_scope(contract: Mapping[str, Any]) -> None:
    expected_scope = {
        "candidate_count": 8,
        "first_m_cycle": 101,
        "last_m_cycle": 500,
        "m_cycles_per_candidate": 400,
        "rpt_cycles": [100, 200, 300, 400, 500],
        "rpt100_batches": 20,
        "rpt100_steps": 74,
        "full_rpt_batches": 38,
        "full_rpt_steps": 144,
        "maximum_rpt_batches_per_candidate": 172,
        "maximum_rpt_steps_per_candidate": 650,
        "maximum_m501_attempts": 0,
        "positive_current_candidate": True,
        "material_volume_porosity_candidate": True,
        "negative_jtot_atol_a_m2": 1e-10,
        "base_atol": 1e-12,
        "conditioned_prefix_not_simulated": True,
        "source_matched": False,
        "training": False,
        "dataset_ready_for_training": False,
        "retry_failed_candidates": False,
        "replace_failed_candidates": False,
    }
    scope = contract.get("scope")
    if not isinstance(scope, dict) or not _strict_json_equal(scope, expected_scope):
        raise ContractError("simulation scope differs from the fixed candidate pilot contract")
    resources = contract.get("resource_scope")
    expected_resources = {
        "partition": "CPUcompute", "node": "c9", "cpus_per_task": 4,
        "time_limit": "24:00:00", "requeue": False,
    }
    if not isinstance(resources, dict) or not _strict_json_equal(resources, expected_resources):
        raise ContractError("resource scope must be CPUcompute/c9/4CPU/24h/no-requeue")


def _validate_global_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Check the original eight-candidate execution gate before input access."""
    if contract.get("purpose") != PURPOSE:
        raise ContractError(f"config purpose must be {PURPOSE}")
    if contract.get("method_approved") is not True:
        raise ContractError("the fixed candidate method is not approved")
    if contract.get("execution_approved") is not True:
        raise ContractError("execution_approved must be true before any input, model, or output access")
    if contract.get("budget_consumed") is not False:
        raise ContractError("this fixed pilot budget is already consumed or its state is ambiguous")
    if not isinstance(contract.get("authorization"), dict):
        raise ContractError("execution authorization record is required")
    return _validate_common_source_contract(
        contract,
        source_code_sha256=contract.get("source_code_sha256"),
        required_source_code=_REQUIRED_SOURCE_CODE,
    )


def _validate_common_source_contract(
    contract: Mapping[str, Any],
    *,
    source_code_sha256: Any,
    required_source_code: frozenset[str],
    exact_source_code: bool = False,
) -> dict[str, Any]:
    """Validate the fixed scientific inputs independently of a job budget."""
    _validate_scope(contract)

    fixed = contract.get("fixed_condition_source")
    if (not isinstance(fixed, dict) or fixed.get("draw_index") != 942
            or fixed.get("base_pilot_config") != "configs/joule_mj1_7d_plating_scale_0p00001.json"):
        raise ContractError("fixed RPT100 condition identity must remain draw 942")
    contracts = contract.get("source_contracts")
    required = (
        "prior_config", "accessible_domain_contract", "method_contract",
        "solver_recipe", "transfer_audit", "source_audit",
    )
    if not isinstance(contracts, dict):
        raise ContractError("source_contracts must be an object")
    loaded: dict[str, Any] = {}
    for key in required:
        relative = contracts.get(key)
        expected_hash = contracts.get(f"{key}_sha256")
        path = _project_file(relative, key)
        if (not isinstance(expected_hash, str) or len(expected_hash) != 64
                or _sha256(path) != expected_hash):
            raise ContractError(f"{key} source SHA-256 mismatch")
        loaded[key] = _read_json(path, key)
        if key == "method_contract":
            loaded["method_contract_path"] = path

    base_path = _project_file(fixed.get("base_pilot_config"), "base pilot config")
    base_hash = fixed.get("base_pilot_config_sha256")
    if not isinstance(base_hash, str) or _sha256(base_path) != base_hash:
        raise ContractError("fixed RPT100 base config SHA-256 mismatch")
    base = _read_json(base_path, "fixed RPT100 base config")
    domain = loaded["accessible_domain_contract"]
    method = loaded["method_contract"]
    recipe = loaded["solver_recipe"]
    if (recipe.get("base_pilot_config") != fixed["base_pilot_config"]
            or recipe.get("base_pilot_config_sha256") != base_hash
            or recipe.get("accessible_domain_contract") != contracts["accessible_domain_contract"]
            or recipe.get("accessible_domain_contract_sha256")
                != contracts["accessible_domain_contract_sha256"]
            or recipe.get("method_contract") != contracts["method_contract"]
            or recipe.get("method_contract_sha256") != contracts["method_contract_sha256"]
            or recipe.get("prior_config") != contracts["prior_config"]
            or recipe.get("prior_config_sha256") != contracts["prior_config_sha256"]):
        raise ContractError("closed solver recipe source identities are not cross-bound")
    if (base.get("cell_id") != 1 or base.get("rpt_cycle") != 100
            or base.get("draw_index") != 942
            or base.get("purpose") != "single_candidate_rpt100_to_m101_solver_feasibility_only"):
        raise ContractError("base pilot config is not the registered RPT100 draw-942 anchor")
    if (domain.get("base_pilot_config") != fixed["base_pilot_config"]
            or domain.get("base_pilot_config_sha256") != base_hash
            or float(domain.get("amount_tolerance_mol", math.nan)) != 2e-9
            or float(domain.get("volume_tolerance_m3", math.nan)) != 1e-11
            or float(domain.get("ec_partial_molar_volume_m3_mol", math.nan)) != 6.667e-5):
        raise ContractError("accessible-domain transfer/tolerance contract differs")
    if (method.get("purpose") != "cell_1_nominal_two_mode_rpt"
            or method.get("scientific_method_approved") is not True
            or method.get("numerical_execution_authorized_by_this_contract") is not False
            or method.get("mode_order_c_rate") != [0.1, 0.5]
            or method.get("source_matched") is not False):
        raise ContractError("nominal RPT method contract differs")
    recipe_budget = recipe.get("budget_consumed")
    effective_solver = recipe.get("effective_solver")
    if (recipe.get("purpose") != "cell_1_nominal_rpt_batch_idaklu_derivative_context"
            or recipe.get("execution_approved") is not False
            or not isinstance(recipe_budget, dict)
            or recipe_budget.get("slurm_job_id") != "39262"
            or recipe_budget.get("state") != "FAILED"
            or recipe_budget.get("unused_steps_reusable") is not False
            or recipe.get("maximum_m_cycle_attempts") != 0
            or recipe.get("posterior_training_authorized") is not False
            or not isinstance(effective_solver, dict)
            or effective_solver.get("kind") != "IDAKLUSolver"):
        raise ContractError("solver recipe is not the closed 39262 IDAKLU reference")
    domain_seed = domain.get("accessible_domain_seed")
    if (not isinstance(domain_seed, dict)
            or domain_seed.get("accessible_fraction") != 1.0
            or domain_seed.get("dry_pore_volume_m3") != 0.0):
        raise ContractError("the registered RPT100 accessible-domain seed differs")
    dry_solid = domain_seed.get("dry_solid_increment_mol")
    if (not isinstance(dry_solid, dict)
            or set(dry_solid) != {
                "negative_particles_mol", "positive_particles_mol", "planar_sei_mol",
                "crack_sei_mol", "plated_mol", "dead_mol",
            }
            or any(value != 0.0 for value in dry_solid.values())):
        raise ContractError("RPT100 anchor must begin with zero post-anchor dry solid increments")
    reservoir_values = base.get("reservoir_state", {}).get("values")
    state_values = base.get("mechanistic_state", {}).get("values")
    if not isinstance(reservoir_values, dict) or not isinstance(state_values, dict):
        raise ContractError("fixed hidden and reservoir state fields are missing")
    if (base.get("seven_d_log10") != [item["center"] for item in loaded["prior_config"]]
            or base.get("plating_state_scale_mol_m3") != 1e-5
            or base.get("negative_volume_change_function") != (
                "PyBaMM26.4.3_OKane2022_graphite_volume_change_Ai2020_transfer_hypothesis"
            )
            or base.get("truth_available") is not False
            or base.get("scientific_verdict_enabled") is not False):
        raise ContractError("base candidate state or transfer scale differs from the registered source")
    candidates = _validate_candidate_design(contract, loaded["prior_config"])

    code_hashes = source_code_sha256
    if not isinstance(code_hashes, dict) or not code_hashes:
        raise ContractError("source_code_sha256 must be populated before numerical execution")
    missing_code = required_source_code - set(code_hashes)
    if missing_code:
        raise ContractError(
            "source_code_sha256 omits required executable/model sources: "
            + ", ".join(sorted(missing_code))
        )
    if exact_source_code and set(code_hashes) != required_source_code:
        raise ContractError("source_code_sha256 differs from the diagnostic runtime source set")
    for relative, expected_hash in code_hashes.items():
        path = _project_file(relative, "source code")
        if not isinstance(expected_hash, str) or len(expected_hash) != 64 or _sha256(path) != expected_hash:
            raise ContractError(f"source code SHA-256 mismatch: {relative}")
    loaded.update(
        base_pilot=base,
        accessible_domain=domain,
        method=method,
        solver_recipe=recipe,
        candidates=candidates,
    )
    return loaded


def _rpt_batch_diagnostic_block(contract: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate the child authority schema without consuming its authorization."""
    if contract.get("purpose") != PURPOSE or contract.get("method_approved") is not True:
        raise ContractError("candidate simulation source contract identity differs")
    if (contract.get("execution_approved") is not False
            or contract.get("budget_consumed") is not True):
        raise ContractError("the original eight-candidate budget must remain closed")
    block = contract.get("rpt_batch_diagnostic")
    expected_fields = {
        "purpose", "development_authorized", "development_authorization",
        "method_approved", "execution_approved", "authorization", "budget_consumed",
        "source", "target", "scope", "resource_scope", "method", "qualification",
        "source_code_sha256", "failure_context",
    }
    if (not isinstance(block, Mapping)
            or set(block) not in (expected_fields, expected_fields | {"consumed_execution"})):
        raise ContractError("rpt_batch_diagnostic contract fields differ from the registered schema")
    if (block.get("purpose") != "cell_1_candidate_rpt_batch_diagnostic"
            or block.get("development_authorized") is not True
            or not isinstance(block.get("development_authorization"), str)
            or not block["development_authorization"].strip()):
        raise ContractError("RPT batch diagnostic development scope is missing")
    for key in ("method_approved", "execution_approved", "budget_consumed"):
        if type(block.get(key)) is not bool:
            raise ContractError(f"RPT batch diagnostic {key} must be boolean")
    authorization = block.get("authorization")
    if authorization is not None and (
        not isinstance(authorization, Mapping)
        or not isinstance(authorization.get("source"), str)
        or not authorization["source"].strip()
        or not isinstance(authorization.get("scope"), str)
        or not authorization["scope"].strip()
    ):
        raise ContractError("RPT batch diagnostic authorization record is invalid")

    source = block.get("source")
    expected_source_identity = {
        "job_id": "40196",
        "candidate_id": 5,
        "case_name": "rpt100_batch_08",
        "rpt_cycle": 100,
        "accepted_batch_index": 8,
        "execution_config_sha256": "fe125a19680f0eaa58081e5a1179c00fab27d79fa8fd252329f566155a2eac69",
    }
    source_artifacts = (
        "job_summary", "job_manifest", "candidate_summary", "candidate_claim",
        "checkpoint_record", "checkpoint_state",
    )
    expected_source_fields = set(expected_source_identity) | {
        field for key in source_artifacts for field in (key, f"{key}_sha256")
    }
    if (not isinstance(source, Mapping) or set(source) != expected_source_fields
            or any(not _strict_json_equal(source.get(key), value)
                   for key, value in expected_source_identity.items())):
        raise ContractError("RPT batch diagnostic source identity differs from candidate5 batch8")
    for key in source_artifacts:
        path = source[key]
        if (not isinstance(path, str) or not path or "\x00" in path
                or "\\" in path or Path(path).is_absolute()
                or Path(path).as_posix() != path or ".." in Path(path).parts):
            raise ContractError(f"RPT batch diagnostic {key} must be a lexical project-relative path")
        digest = source[f"{key}_sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise ContractError(f"RPT batch diagnostic {key} SHA-256 is invalid")
    if Path(source["checkpoint_state"]).suffix != ".pkl":
        raise ContractError("RPT batch diagnostic checkpoint state must be the registered pickle artifact")

    target = block.get("target")
    expected_target = {
        "rpt_cycle": 100, "batch_index": 9, "mode_c_rate": 0.5,
        "soc_index": 8, "nominal_soc_target_pct": 60.0, "step_count": 4,
        "declared_cc_cutoff_voltage_v": 3.900004,
    }
    if not isinstance(target, Mapping) or not _strict_json_equal(target, expected_target):
        raise ContractError("RPT batch diagnostic target differs from registered batch9")

    scope = block.get("scope")
    expected_scope = {
        "maximum_rpt_protocol_attempts": 0, "maximum_rpt_batch_attempts": 1,
        "maximum_rpt_step_attempts": 4, "maximum_m_cycle_attempts": 0,
        "retry_failed_batches": False, "replace_failed_candidates": False,
        "stop_on_first_failure": True, "posterior_training_authorized": False,
        "resume_original_candidate": False,
    }
    if not isinstance(scope, Mapping) or not _strict_json_equal(scope, expected_scope):
        raise ContractError("RPT batch diagnostic scope is not the single four-step batch")

    resource_scope = block.get("resource_scope")
    expected_resources = {
        "partition": "CPUcompute", "node": "c9", "cpus_per_task": 4,
        "time_limit": "24:00:00", "requeue": False,
    }
    if not isinstance(resource_scope, Mapping) or not _strict_json_equal(
        resource_scope, expected_resources,
    ):
        raise ContractError("RPT batch diagnostic resource scope differs")

    qualification = block.get("qualification")
    expected_qualification = {
        "source_matched": False, "full_rpt_protocol_complete": False,
        "next_m_cycle": None, "failure_cause_proved": False,
        "precision_equivalence_claimed": False,
    }
    if not isinstance(qualification, Mapping) or not _strict_json_equal(
        qualification, expected_qualification,
    ):
        raise ContractError("RPT batch diagnostic qualification flags differ")

    failure_context = block.get("failure_context")
    expected_failure_context = {
        "capture_idaklu_failure_context": True,
        "maximum_y_entries": 512,
        "maximum_yp_entries": 512,
        "observe_only_after_original_solver_error": True,
        "extra_equation_or_residual_evaluation": False,
        "private_native_activation": False,
        "interpretation": (
            "Existing public-IDAKLU bounded returned-state observer only; not the rejected trial or failure Newton state."
        ),
    }
    if not isinstance(failure_context, Mapping) or not _strict_json_equal(
        failure_context, expected_failure_context,
    ):
        raise ContractError("RPT batch diagnostic failure observer contract differs")
    code_hashes = block.get("source_code_sha256")
    if not isinstance(code_hashes, dict):
        raise ContractError("RPT batch diagnostic source_code_sha256 must be an object")
    return block


def _rpt_batch_diagnostic_execution_gate(contract: Mapping[str, Any]) -> Mapping[str, Any]:
    """Check the independent child authorization before source, state, or output access."""
    block = _rpt_batch_diagnostic_block(contract)
    if block.get("development_authorized") is not True:
        raise ContractError("RPT batch diagnostic code development is not authorized")
    if block.get("method_approved") is not True:
        raise ContractError("RPT batch diagnostic method approval is required")
    if block.get("execution_approved") is not True:
        raise ContractError("RPT batch diagnostic execution_approved requires numerical authorization")
    if block.get("budget_consumed") is not False:
        raise ContractError("RPT batch diagnostic budget is already consumed or ambiguous")
    authorization = block.get("authorization")
    if (not isinstance(authorization, Mapping)
            or not isinstance(authorization.get("source"), str)
            or not authorization["source"].strip()
            or not isinstance(authorization.get("scope"), str)
            or not authorization["scope"].strip()):
        raise ContractError("RPT batch diagnostic execution authorization record is required")
    return block


def _read_bound_source_json(source: Mapping[str, Any], key: str) -> dict[str, Any]:
    path = _project_file(source[key], key)
    digest = source[f"{key}_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or _sha256(path) != digest:
        raise ContractError(f"RPT batch diagnostic {key} SHA-256 mismatch")
    value = _read_json(path, key)
    if not isinstance(value, dict):
        raise ContractError(f"RPT batch diagnostic {key} must be a JSON object")
    return value


def preflight_rpt_batch_diagnostic_sources(
    contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Read and validate source JSON/code hashes only; never read native state bytes.

    This helper intentionally ignores the diagnostic method/execution authorization
    bits so the root can validate its JSON/SHA bindings before deciding whether
    to authorize a numerical attempt. The CLI execution branch gates first.
    """
    if contract is None:
        value = _read_json(PROJECT_ROOT / "configs/joule_mj1_7d_simulation.json", "simulation config")
        if not isinstance(value, Mapping):
            raise ContractError("simulation config must be an object")
        contract = value
    block = _rpt_batch_diagnostic_block(contract)
    if contract.get("execution_approved") is not False or contract.get("budget_consumed") is not True:
        raise ContractError("the original eight-candidate execution authority must remain closed")
    if not isinstance(block.get("method"), str) or not block["method"].strip():
        raise ContractError("RPT batch diagnostic method description is missing")
    loaded = _validate_common_source_contract(
        contract,
        source_code_sha256=block["source_code_sha256"],
        required_source_code=_RPT_BATCH_DIAGNOSTIC_SOURCE_CODE,
        exact_source_code=True,
    )
    source = block["source"]
    job_summary = _read_bound_source_json(source, "job_summary")
    job_manifest = _read_bound_source_json(source, "job_manifest")
    candidate_summary = _read_bound_source_json(source, "candidate_summary")
    candidate_claim = _read_bound_source_json(source, "candidate_claim")
    checkpoint_wrapper = _read_bound_source_json(source, "checkpoint_record")

    if (job_summary.get("job_id") != source["job_id"]
            or job_summary.get("purpose") != PURPOSE
            or job_summary.get("status") != "completed_with_candidate_failures"
            or job_summary.get("config_sha256") != source["execution_config_sha256"]
            or job_summary.get("terminal_candidate_count") != 8
            or 5 not in job_summary.get("failed_candidate_ids", [])):
        raise ContractError("candidate5 job summary identity or terminal status differs")
    source_snapshot = job_manifest.get("contract_snapshot")
    source_snapshot_code = (
        source_snapshot.get("source_code_sha256")
        if isinstance(source_snapshot, Mapping) else None
    )
    source_snapshot_candidates = (
        source_snapshot.get("candidate_design", {}).get("candidates")
        if isinstance(source_snapshot, Mapping)
        and isinstance(source_snapshot.get("candidate_design"), Mapping) else None
    )
    source_snapshot_candidate5 = (
        source_snapshot_candidates[5]
        if isinstance(source_snapshot_candidates, list) and len(source_snapshot_candidates) > 5
        else None
    )
    original_source_code = _RPT_BATCH_DIAGNOSTIC_SOURCE_CODE - {
        "src/degradation/joule_mj1_idaklu_diagnostic.py",
    }
    if (job_manifest.get("purpose") != PURPOSE
            or job_manifest.get("config_sha256") != source["execution_config_sha256"]
            or not isinstance(source_snapshot, Mapping)
            or source_snapshot.get("method_approved") is not True
            or source_snapshot.get("execution_approved") is not True
            or source_snapshot.get("budget_consumed") is not False
            or not isinstance(source_snapshot.get("fixed_condition_source"), Mapping)
            or source_snapshot["fixed_condition_source"].get("draw_index") != 942
            or not isinstance(source_snapshot.get("scope"), Mapping)
            or source_snapshot["scope"].get("candidate_count") != 8
            or not isinstance(source_snapshot_candidates, list)
            or len(source_snapshot_candidates) != 8
            or not isinstance(source_snapshot_candidate5, Mapping)
            or source_snapshot_candidate5.get("candidate_id") != 5
            or source_snapshot_candidate5.get("role") != "explicit_prior_draw"
            or not _strict_json_equal(
                source_snapshot_candidate5.get("seven_d_log10"),
                loaded["candidates"][5]["seven_d_log10"],
            )
            or not isinstance(source_snapshot_code, Mapping)
            or set(source_snapshot_code) != original_source_code
            or any(
                not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
                for digest in source_snapshot_code.values()
            )):
        raise ContractError("candidate5 job source manifest does not match its frozen execution snapshot")
    if (candidate_claim.get("candidate_id") != 5
            or candidate_claim.get("job_id") != source["job_id"]
            or candidate_claim.get("contract_sha256") != source["execution_config_sha256"]
            or candidate_claim.get("claim_policy") != "one_attempt_no_resume_no_retry"):
        raise ContractError("candidate5 claim identity or no-resume policy differs")

    registered_candidate = loaded["candidates"][5]
    candidate_identity = candidate_summary.get("candidate_identity")
    fixed_condition = candidate_summary.get("fixed_condition")
    fixed_source_identity = (
        fixed_condition.get("source_identity")
        if isinstance(fixed_condition, Mapping) else None
    )
    fixed_draw_identity = (
        fixed_source_identity.get("eleven_d_draw")
        if isinstance(fixed_source_identity, Mapping) else None
    )
    identity_fields = (
        "cell_id", "rpt_cycle", "draw_index", "parameter_semantics",
        "parameter_names", "source_member", "posterior_sha256",
        "observation_sha256", "training_manifest_sha256",
    )
    if (candidate_summary.get("candidate_id") != 5
            or candidate_summary.get("job_id") != source["job_id"]
            or candidate_summary.get("contract_sha256") != source["execution_config_sha256"]
            or candidate_summary.get("status") != "stopped_at_rpt_failure"
            or candidate_summary.get("candidate_role") != "explicit_prior_draw"
            or candidate_summary.get("seven_d_source") != registered_candidate["source"]
            or not _strict_json_equal(candidate_summary.get("seven_d_log10"), registered_candidate["seven_d_log10"])
            or not isinstance(candidate_identity, Mapping)
            or candidate_identity.get("cell_id") != 1
            or candidate_identity.get("rpt_cycle") != 100
            or candidate_identity.get("draw_index") != 942
            or not _strict_json_equal(candidate_identity.get("seven_d_log10_values"), registered_candidate["seven_d_log10"])
            or candidate_identity.get("positive_current_candidate") is not True
            or candidate_identity.get("material_volume_porosity_candidate") is not True
            or candidate_identity.get("negative_jtot_atol_a_m2") != 1e-10
            or not isinstance(fixed_source_identity, Mapping)
            or not isinstance(fixed_draw_identity, Mapping)
            or any(
                not _strict_json_equal(candidate_identity.get(key), fixed_draw_identity.get(key))
                for key in identity_fields
            )
            or not isinstance(candidate_identity.get("physical_values"), list)
            or len(candidate_identity["physical_values"]) != 11
            or any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                for value in candidate_identity["physical_values"]
            )
            or not _strict_json_equal(
                candidate_identity.get("mechanistic_state"),
                fixed_source_identity.get("mechanistic_state"),
            )
            or not _strict_json_equal(
                candidate_identity.get("reservoir_state"),
                fixed_source_identity.get("reservoir_state"),
            )
            or not _strict_json_equal(
                candidate_identity.get("initial_boundary"),
                fixed_source_identity.get("initial_boundary"),
            )
            or candidate_identity.get("plating_state_scale_mol_m3")
                != fixed_source_identity.get("plating_state_scale_mol_m3")):
        raise ContractError("candidate5 summary, registered phi, or model-candidate identity differs")

    accepted = candidate_summary.get("accepted_records")
    if (not isinstance(accepted, list) or len(accepted) != 9
            or accepted[-1].get("kind") != "accepted_rpt100_batch"
            or accepted[-1].get("artifact", {}).get("record") != "rpt100_batch_08.json"):
        raise ContractError("candidate5 accepted prefix no longer ends at RPT100 batch8")
    trajectory = candidate_summary.get("trajectory")
    steps = trajectory.get("steps") if isinstance(trajectory, Mapping) else None
    failed = next((step for step in steps or [] if isinstance(step, Mapping)
                   and step.get("kind") == "rpt" and step.get("rpt_cycle") == 100), None)
    diagnostics = failed.get("failure_diagnostics") if isinstance(failed, Mapping) else None
    failed_batch = diagnostics.get("failed_batch") if isinstance(diagnostics, Mapping) else None
    failed_forward = failed_batch.get("forward") if isinstance(failed_batch, Mapping) else None
    failed_steps = failed_forward.get("step_results") if isinstance(failed_forward, Mapping) else None
    if (not isinstance(failed_batch, Mapping)
            or failed_batch.get("batch", {}).get("batch_index") != 9
            or not isinstance(failed_steps, list) or len(failed_steps) != 4
            or failed_steps[0].get("target", {}).get("voltage_v") != 3.900004
            or failed_steps[0].get("event_completed") is not True
            or failed_steps[1].get("execution_status") != "failed_active_phase"
            or any(step.get("execution_status") != "not_attempted" for step in failed_steps[2:])):
        raise ContractError("candidate5 original batch9 failed-event record differs")

    wrapper = checkpoint_wrapper
    record = wrapper.get("record")
    batch = record.get("batch") if isinstance(record, Mapping) else None
    forward = record.get("forward") if isinstance(record, Mapping) else None
    continuation = record.get("continuation_state") if isinstance(record, Mapping) else None
    provenance = forward.get("continuation_state_provenance") if isinstance(forward, Mapping) else None
    state_path = _project_file(source["checkpoint_state"], "checkpoint_state")
    if (wrapper.get("kind") != "accepted_rpt100_batch"
            or wrapper.get("name") != source["case_name"]
            or not isinstance(record, Mapping)
            or record.get("status") != "completed"
            or record.get("accepted_for_continuation") is not True
            or record.get("cycle_number") != 100
            or record.get("rpt_cycle") != 100
            or not isinstance(batch, Mapping)
            or batch.get("rpt_cycle") != 100
            or batch.get("batch_index") != 8
            or batch.get("mode_c_rate") != 0.5
            or batch.get("kind") != "pulse_point"
            or batch.get("soc_index") != 7
            or batch.get("nominal_soc_target_pct") != 57.5
            or not isinstance(forward, Mapping)
            or forward.get("material_volume_porosity_candidate") is not True
            or forward.get("full_rpt_protocol_complete") is not False
            or not isinstance(provenance, Mapping)
            or provenance.get("batch_index") != 8
            or provenance.get("material_volume_porosity_candidate") is not True
            or provenance.get("next_m_cycle") is not None
            or not isinstance(continuation, Mapping)
            or continuation.get("sha256") != source["checkpoint_state_sha256"]
            or continuation.get("path") != state_path.name
            or continuation.get("serialization") != "cloudpickle_trusted_local_pybamm_last_state"
            or continuation.get("round_trip_verified") is not True
            or continuation.get("state_position") != "completed_dfn_cycle_before_accepted_boundary_remap"
            or not nested_flag(record, "boundary_update", "accepted")
            or not nested_flag(record, "dryout_observables", "physical_state_valid")):
        raise ContractError("candidate5 batch8 checkpoint wrapper or accepted boundary differs")
    if not state_path.is_file():
        raise ContractError("candidate5 accepted batch8 state path is missing")
    if not math.isfinite(float(record.get("whole_cell_lithium_balance_residual_mol", math.nan))) or abs(
        float(record["whole_cell_lithium_balance_residual_mol"])
    ) > loaded["accessible_domain_contract"]["amount_tolerance_mol"]:
        raise ContractError("candidate5 batch8 whole-cell Li residual exceeds the original gate")

    return {
        "loaded_contract_inputs": loaded,
        "candidate": registered_candidate,
        "candidate_summary": candidate_summary,
        "candidate_identity": dict(candidate_identity),
        "job_summary": job_summary,
        "job_manifest": job_manifest,
        "candidate_claim": candidate_claim,
        "checkpoint_record": checkpoint_wrapper,
        "checkpoint_accepted_record": dict(record),
        "source_execution_snapshot": {
            "job_id": source["job_id"],
            "config_sha256": source["execution_config_sha256"],
            "candidate_count": len(source_snapshot_candidates),
            "source_code_sha256": dict(source_snapshot_code),
        },
        "source": dict(source),
        "checkpoint_native_state_loaded": False,
    }


def _candidate_trajectory_verification_block(contract: Mapping[str, Any]) -> Mapping[str, Any]:
    if (contract.get("purpose") != PURPOSE or contract.get("method_approved") is not True
            or contract.get("execution_approved") is not False
            or contract.get("budget_consumed") is not True):
        raise ContractError("the original eight-candidate contract must remain closed")
    old_batch = contract.get("rpt_batch_diagnostic")
    if (not isinstance(old_batch, Mapping) or old_batch.get("execution_approved") is not False
            or old_batch.get("budget_consumed") is not True):
        raise ContractError("the consumed RPT-batch diagnostic authority must remain closed")
    block = contract.get("candidate_trajectory_verification")
    fields = {
        "purpose", "method_approved", "execution_approved", "authorization", "budget_consumed",
        "source", "method", "scope", "resource_scope", "qualification", "source_code_sha256",
    }
    if (not isinstance(block, Mapping)
            or set(block) not in (fields, fields | {"consumed_execution"})):
        raise ContractError("candidate trajectory verification fields differ from the registered schema")
    if (block.get("purpose") != "cell_1_candidate_trajectory_verification"
            or type(block.get("method_approved")) is not bool
            or type(block.get("execution_approved")) is not bool
            or type(block.get("budget_consumed")) is not bool
            or not isinstance(block.get("method"), str) or not block["method"].strip()):
        raise ContractError("candidate trajectory verification authority identity differs")
    source = block.get("source")
    source_identity = {"job_id": "40305", "candidate_id": 5}
    artifacts = ("source_manifest", "source_summary", "source_terminal")
    if (not isinstance(source, Mapping)
            or set(source) != set(source_identity) | {"execution_config_sha256"}
            | {v for k in artifacts for v in (k, f"{k}_sha256")}
            or any(source.get(k) != v for k, v in source_identity.items())):
        raise ContractError("trajectory verification source must be the accepted 40305 candidate5 run")
    config_sha = source.get("execution_config_sha256")
    if (not isinstance(config_sha, str) or len(config_sha) != 64
            or any(c not in "0123456789abcdef" for c in config_sha)):
        raise ContractError("trajectory verification source config SHA-256 is invalid")
    for key in artifacts:
        path, digest = source[key], source[f"{key}_sha256"]
        if (not isinstance(path, str) or not path or "\\" in path or "\x00" in path
                or Path(path).is_absolute() or Path(path).as_posix() != path or ".." in Path(path).parts
                or not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise ContractError(f"candidate trajectory {key} path or SHA is invalid")
    if (not _strict_json_equal(block.get("scope"), _CANDIDATE_TRAJECTORY_SCOPE)
            or not _strict_json_equal(block.get("resource_scope"), _CANDIDATE_TRAJECTORY_RESOURCES)
            or not _strict_json_equal(block.get("qualification"), {
                "source_matched": False, "parameter_truth_available": False,
                "verdict_emitted": False, "dataset_ready_for_training": False,
                "full_cell_1_trajectory_complete_on_success": True,
            })
            or not isinstance(block.get("source_code_sha256"), dict)):
        raise ContractError("candidate trajectory scope, resources, or qualifications differ")
    return block


def _candidate_trajectory_verification_execution_gate(
    contract: Mapping[str, Any],
) -> Mapping[str, Any]:
    block = _candidate_trajectory_verification_block(contract)
    if block.get("method_approved") is not True:
        raise ContractError("candidate trajectory verification method is not approved")
    if block.get("execution_approved") is not True:
        raise ContractError("candidate trajectory verification execution_approved requires independent authorization")
    if block.get("budget_consumed") is not False:
        raise ContractError("candidate trajectory verification budget is consumed or ambiguous")
    authorization = block.get("authorization")
    if (not isinstance(authorization, Mapping)
            or not isinstance(authorization.get("source"), str) or not authorization["source"].strip()
            or not isinstance(authorization.get("scope"), str) or not authorization["scope"].strip()):
        raise ContractError("candidate trajectory verification authorization is required")
    return block


def preflight_candidate_trajectory_verification_sources(
    contract: Mapping[str, Any] | None = None,
    *, block: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if contract is None:
        contract = _read_json(PROJECT_ROOT / "configs/joule_mj1_7d_simulation.json", "simulation config")
    if not isinstance(contract, Mapping):
        raise ContractError("simulation config must be an object")
    if block is None:
        block = _candidate_trajectory_verification_block(contract)
    loaded = _validate_common_source_contract(
        contract, source_code_sha256=block["source_code_sha256"],
        required_source_code=_RPT_BATCH_DIAGNOSTIC_SOURCE_CODE, exact_source_code=True,
    )
    source = block["source"]
    manifest = _read_bound_source_json(source, "source_manifest")
    summary = _read_bound_source_json(source, "source_summary")
    terminal = _read_bound_source_json(source, "source_terminal")
    phi = loaded["candidates"][5]["seven_d_log10"]
    snapshot = manifest.get("contract_snapshot")
    old_diag = snapshot.get("rpt_batch_diagnostic") if isinstance(snapshot, Mapping) else None
    batch, record = summary.get("batch"), summary.get("record")
    forward = record.get("forward") if isinstance(record, Mapping) else None
    steps = forward.get("step_results") if isinstance(forward, Mapping) else None
    expected = {
        "rpt_cycle": 100, "batch_index": 9, "mode_c_rate": 0.5, "soc_index": 8,
        "nominal_soc_target_pct": 60.0, "kind": "pulse_point",
        "reference_id": "cell_1_fresh_first_logged_voltage",
    }
    canonical_steps = batch.get("steps") if isinstance(batch, Mapping) else None
    if (manifest.get("purpose") != PURPOSE
            or manifest.get("config_sha256") != source["execution_config_sha256"]
            or not isinstance(snapshot, Mapping) or snapshot.get("execution_approved") is not False
            or snapshot.get("budget_consumed") is not True
            or not isinstance(old_diag, Mapping) or old_diag.get("execution_approved") is not True
            or old_diag.get("budget_consumed") is not False
            or old_diag.get("source", {}).get("job_id") != "40196"
            or old_diag.get("source", {}).get("candidate_id") != 5
            or summary.get("job_id") != "40305" or summary.get("config_sha256") != source["execution_config_sha256"]
            or summary.get("status") != "completed_single_rpt_batch"
            or summary.get("candidate_id") != 5 or summary.get("candidate_role") != "explicit_prior_draw"
            or not _strict_json_equal(summary.get("seven_d_log10"), phi)
            or summary.get("positive_current_candidate") is not True
            or summary.get("material_volume_porosity_candidate") is not True
            or summary.get("negative_jtot_atol_a_m2") != 1e-10
            or summary.get("rpt_batch_attempts") != 1 or summary.get("rpt_step_attempts") != 4
            or summary.get("rpt_step_completed_count") != 4 or summary.get("accepted_rpt_batch_count") != 1
            or summary.get("m_cycle_attempts") != 0 or summary.get("full_rpt_protocol_complete") is not False
            or summary.get("next_m_cycle") is not None
            or not isinstance(batch, Mapping) or any(batch.get(k) != v for k, v in expected.items())
            or not isinstance(canonical_steps, list) or len(canonical_steps) != 4
            or any(not isinstance(x, Mapping) for x in canonical_steps)
            or not isinstance(record, Mapping) or record.get("status") != "completed"
            or record.get("accepted_for_continuation") is not True
            or record.get("full_rpt_protocol_complete") is not False
            or not isinstance(forward, Mapping) or forward.get("status") != "completed"
            or forward.get("completed_event_count") != 4 or forward.get("all_named_events_completed") is not True
            or not isinstance(steps, list) or len(steps) != 4
            or any(not isinstance(x, Mapping) for x in steps)
            or [x.get("phase") for x in steps] != [x.get("phase") for x in canonical_steps]
            or any(not isinstance(x, Mapping) or x.get("event_completed") is not True for x in steps)
            or terminal.get("candidate_id") != 5 or terminal.get("status") != summary.get("status")
            or terminal.get("terminal") is not True or terminal.get("rpt_batch_attempts") != 1
            or terminal.get("rpt_step_attempts") != 4 or terminal.get("accepted_rpt_batch_count") != 1
            or terminal.get("m_cycle_attempts") != 0):
        raise ContractError("40305 summary/terminal do not qualify the registered candidate5 batch9")
    source_checkpoint = summary.get("source_checkpoint")
    if (not isinstance(source_checkpoint, Mapping)
            or source_checkpoint.get("source_run") != "results/degradation_priors/joule_mj1_7d_simulation/40196"
            or source_checkpoint.get("source_batch_index") != 8
            or source_checkpoint.get("full_rpt_protocol_complete") is not False):
        raise ContractError("40305 batch9 evidence is not linked to candidate5 accepted batch8")
    return {"loaded_contract_inputs": loaded, "candidate": loaded["candidates"][5],
            "source_manifest": manifest, "source_summary": summary, "source_terminal": terminal,
            "source": dict(source)}


def _ic_step_context_block(contract: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate the independent child authority without opening its inputs."""
    if (contract.get("purpose") != PURPOSE
            or contract.get("execution_approved") is not False
            or contract.get("budget_consumed") is not True):
        raise ContractError("the original eight-candidate contract must remain closed")
    for name in ("rpt_batch_diagnostic", "candidate_trajectory_verification"):
        prior = contract.get(name)
        if (not isinstance(prior, Mapping) or prior.get("execution_approved") is not False
                or prior.get("budget_consumed") is not True):
            raise ContractError(f"the consumed {name} authority must remain closed")
    consumed = contract["candidate_trajectory_verification"].get("consumed_execution")
    if (not isinstance(consumed, Mapping) or consumed.get("job_id") != "40318"
            or consumed.get("execution_config_sha256") !=
                "6af13d88734915d7aae4ce46524e836c816196801940fa64d2f8a01adb986c01"
            or consumed.get("remaining_budget_reusable") is not False):
        raise ContractError("the completed 40318 budget must remain closed")

    block = contract.get("ic_step_context")
    fields = {
        "purpose", "method_approved", "method_authorization", "execution_approved",
        "authorization", "budget_consumed", "source", "target", "scope",
        "resource_proposal", "stderr_observer", "method", "qualification",
        "source_code_sha256",
    }
    if (not isinstance(block, Mapping)
            or set(block) not in (fields, fields | {"consumed_execution"})
            or block.get("purpose") != "cell_1_candidate_ic_step_context"
            or block.get("method_approved") is not True
            or type(block.get("execution_approved")) is not bool
            or type(block.get("budget_consumed")) is not bool
            or not isinstance(block.get("method"), str) or not block["method"].strip()):
        raise ContractError("IC step-context contract identity or fields differ")
    method_auth, authorization = block.get("method_authorization"), block.get("authorization")
    if (not isinstance(method_auth, Mapping) or not method_auth.get("source")
            or not isinstance(method_auth.get("source"), str)
            or not method_auth.get("scope") or not isinstance(method_auth.get("scope"), str)):
        raise ContractError("IC step-context method approval record is required")
    if block["execution_approved"] is False and authorization is not None:
        raise ContractError("execution authorization must remain null while execution is closed")
    if block["execution_approved"] is True and (
        not isinstance(authorization, Mapping) or not isinstance(authorization.get("source"), str)
        or not authorization.get("source") or not isinstance(authorization.get("scope"), str)
        or not authorization.get("scope")
    ):
        raise ContractError("IC step-context execution authorization record is required")
    if block["budget_consumed"] is not False and "consumed_execution" not in block:
        raise ContractError("consumed IC step-context budget must retain terminal evidence")

    source = block.get("source")
    identity = {
        "job_id": "40318", "candidate_id": 5, "candidate_role": "explicit_prior_draw",
        "execution_config_sha256": "6af13d88734915d7aae4ce46524e836c816196801940fa64d2f8a01adb986c01",
        "case_name": "rpt500_batch_17", "completed_cycle": 500, "accepted_batch_index": 17,
    }
    artifact_keys = ("source_manifest", "job_summary", "job_terminal", "candidate_summary", "checkpoint_record")
    required = set(identity) | {f for key in artifact_keys for f in (key, f"{key}_sha256")} | {
        "checkpoint_state", "checkpoint_state_sha256", "checkpoint_state_sha256_semantics",
        "checkpoint_state_stat", "state_writer_code", "state_writer_code_sha256",
    }
    if (not isinstance(source, Mapping) or set(source) != required
            or any(source.get(key) != value for key, value in identity.items())):
        raise ContractError("IC step-context source must be the registered 40318 RPT500 batch17")
    for key in artifact_keys:
        path, digest = source[key], source[f"{key}_sha256"]
        if (not isinstance(path, str) or not path or Path(path).is_absolute()
                or ".." in Path(path).parts or Path(path).as_posix() != path
                or not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise ContractError(f"IC step-context {key} path or SHA-256 is invalid")
    native_sha = source.get("checkpoint_state_sha256")
    state_stat = source.get("checkpoint_state_stat")
    if (not isinstance(source.get("checkpoint_state"), str)
            or Path(source["checkpoint_state"]).is_absolute()
            or ".." in Path(source["checkpoint_state"]).parts
            or Path(source["checkpoint_state"]).as_posix() != source["checkpoint_state"]
            or Path(source["checkpoint_state"]).suffix != ".pkl"
            or not isinstance(native_sha, str) or len(native_sha) != 64
            or any(c not in "0123456789abcdef" for c in native_sha)
            or source.get("checkpoint_state_sha256_semantics") !=
                "writer-declared only; native state bytes were not opened, deserialized, or independently hashed during method development"
            or not isinstance(state_stat, Mapping) or set(state_stat) != {"size_bytes", "mtime_ns"}
            or any(type(state_stat.get(k)) is not int or state_stat[k] <= 0 for k in state_stat)
            or source.get("state_writer_code") != "scripts/joule_mj1_7d_rpt_pilot.py"
            or not isinstance(source.get("state_writer_code_sha256"), str)
            or len(source["state_writer_code_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in source["state_writer_code_sha256"])):
        raise ContractError("IC step-context native-state declaration or stat is invalid")

    target = block.get("target")
    expected_phases = ["rpt500_0p1c_full_discharge_cc_00", "rpt500_0p1c_full_discharge_cv_01"]
    steps = target.get("steps") if isinstance(target, Mapping) else None
    if (not isinstance(target, Mapping) or target.get("rpt_cycle") != 500
            or target.get("batch_index") != 18 or target.get("mode_c_rate") != 0.1
            or target.get("kind") != "full_discharge" or target.get("step_count") != 2
            or target.get("reference_id") != "cell_1_fresh_first_logged_voltage"
            or not isinstance(steps, list) or [s.get("phase") for s in steps] != expected_phases
            or [s.get("control") for s in steps] != ["CC", "CV"]
            or any(s.get("direction") != "discharge" for s in steps)
            or steps[0].get("c_rate") != 0.1
            or steps[0].get("nominal_current_a") != 0.35000000000000003
            or steps[0].get("until_voltage_v") != 2.5
            or steps[0].get("termination_kind") != "event"
            or steps[1].get("voltage_v") != 2.5
            or steps[1].get("until_current_c_rate") != 0.05):
        raise ContractError("IC step-context target differs from canonical RPT500 batch18")
    if (block.get("scope", {}).get("maximum_rpt_protocol_attempts") != 0
            or block["scope"].get("maximum_rpt_batch_attempts") != 1
            or block["scope"].get("maximum_rpt_step_attempts") != 2
            or block["scope"].get("maximum_m_cycle_attempts") != 0
            or block["scope"].get("posterior_training_authorized") is not False
            or block["scope"].get("retry_failed_batch") is not False
            or block["scope"].get("replace_failed_batch") is not False):
        raise ContractError("IC step-context scope differs from the two-step, zero-M limit")
    if (block.get("resource_proposal", {}).get("partition") != "CPUcompute"
            or block["resource_proposal"].get("node") != "c5"
            or block["resource_proposal"].get("cpus_per_task") != 4
            or block["resource_proposal"].get("time_limit") != "24:00:00"
            or block["resource_proposal"].get("requeue") is not False
            or block["resource_proposal"].get("authorization_created") is not False):
        raise ContractError("IC step-context resource proposal must not grant execution")
    observer = block.get("stderr_observer")
    if (not isinstance(observer, Mapping)
            or observer.get("schema") != "joule_mj1_idaklu_step_stderr.v1"
            or observer.get("source_fd") != 2
            or observer.get("require_readable_regular_file") is not True
            or observer.get("capture_limit_bytes_per_step") != 65536
            or observer.get("read_original_fd") is not False
            or observer.get("reopen_same_regular_file_read_only") is not True
            or observer.get("redirect_stderr") is not False
            or observer.get("seek_or_truncate_original_fd") is not False
            or observer.get("replay_stderr") is not False
            or observer.get("record_progress_separately") is not True
            or observer.get("persist_jsonl_with_fsync") is not True
            or observer.get("native_ic_pattern_scope") !=
                "bytes appended between the original BaseSolver.step call's start/end offsets"):
        raise ContractError("IC step-context stderr observer scope differs")
    qualification = block.get("qualification")
    if (not isinstance(qualification, Mapping)
            or any(qualification.get(key) is not False for key in (
                "historical_ic_call_identified", "native_idacalcic_return_observed",
                "recovery_or_scientific_effect_established", "causal_attribution",
                "source_matched", "full_rpt_protocol_complete", "parameter_truth_available",
                "verdict_emitted", "dataset_ready_for_training", "training_authorized"))
            or qualification.get("next_m_cycle") is not None):
        raise ContractError("IC step-context qualification must remain false")
    hashes = block.get("source_code_sha256")
    if not isinstance(hashes, dict) or set(hashes) not in (set(), _IC_STEP_CONTEXT_SOURCE_CODE):
        raise ContractError("IC step-context source-code SHA paths differ")
    for path, digest in hashes.items():
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ContractError(f"IC step-context source-code SHA is invalid: {path}")
    return block


def _ic_step_context_execution_gate(contract: Mapping[str, Any]) -> Mapping[str, Any]:
    block = _ic_step_context_block(contract)
    if block.get("execution_approved") is not True:
        raise ContractError("IC step-context execution_approved requires a separate numeric authorization")
    if block.get("budget_consumed") is not False:
        raise ContractError("IC step-context execution budget is consumed or ambiguous")
    if not block.get("source_code_sha256"):
        raise ContractError("IC step-context source-code hashes must be refreshed before execution")
    return block


def preflight_ic_step_context_sources(
    contract: Mapping[str, Any] | None = None, *, block: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Bind the 40318 JSON identity and stat its pickle without reading bytes."""
    if contract is None:
        contract = _read_json(PROJECT_ROOT / "configs/joule_mj1_7d_simulation.json", "simulation config")
    if not isinstance(contract, Mapping):
        raise ContractError("simulation config must be an object")
    block = block or _ic_step_context_block(contract)
    loaded = _validate_common_source_contract(
        contract, source_code_sha256=block["source_code_sha256"],
        required_source_code=_IC_STEP_CONTEXT_SOURCE_CODE, exact_source_code=True,
    )
    src = block["source"]
    manifest = _read_bound_source_json(src, "source_manifest")
    job_summary = _read_bound_source_json(src, "job_summary")
    job_terminal = _read_bound_source_json(src, "job_terminal")
    candidate_summary = _read_bound_source_json(src, "candidate_summary")
    wrapper = _read_bound_source_json(src, "checkpoint_record")
    snapshot = manifest.get("contract_snapshot", {})
    old_run = snapshot.get("candidate_trajectory_verification", {})
    consumed = contract["candidate_trajectory_verification"]["consumed_execution"]
    candidate = loaded["candidates"][5]
    identity = candidate_summary.get("candidate_identity", {})
    records = candidate_summary.get("accepted_records", [])
    previous = next((i for i, r in enumerate(records) if r.get("artifact", {}).get("name") == "rpt500_batch_17"), None)
    record = wrapper.get("record", {})
    batch = record.get("batch", {})
    forward = record.get("forward", {})
    continuation = record.get("continuation_state", {})
    if (manifest.get("config_sha256") != src["execution_config_sha256"]
            or snapshot.get("execution_approved") is not False or snapshot.get("budget_consumed") is not True
            or old_run.get("execution_approved") is not True or old_run.get("budget_consumed") is not False
            or job_summary.get("job_id") != "40318" or job_summary.get("status") != "completed"
            or job_summary.get("config_sha256") != src["execution_config_sha256"]
            or job_terminal.get("candidate_ids") != [5] or job_terminal.get("status") != "completed"
            or job_terminal.get("full_candidate_trajectory_complete") is not True
            or consumed.get("summary_sha256") != src["job_summary_sha256"]
            or consumed.get("terminal_sha256") != src["job_terminal_sha256"]
            or consumed.get("source_manifest_sha256") != src["source_manifest_sha256"]):
        raise ContractError("40318 manifest or terminal identity differs")
    if (candidate_summary.get("job_id") != "40318" or candidate_summary.get("candidate_id") != 5
            or candidate_summary.get("status") != "completed"
            or candidate_summary.get("contract_sha256") != src["execution_config_sha256"]
            or not _strict_json_equal(candidate_summary.get("seven_d_log10"), candidate["seven_d_log10"])
            or identity.get("draw_index") != 942 or identity.get("material_volume_porosity_candidate") is not True
            or not isinstance(records, list) or previous is None or previous + 1 >= len(records)
            or records[previous + 1].get("artifact", {}).get("name") != "rpt500_batch_18"):
        raise ContractError("40318 candidate5 identity or batch17-to-18 chronology differs")
    provenance = forward.get("continuation_state_provenance", {})
    if (wrapper.get("kind") != "accepted_rpt500_batch" or wrapper.get("name") != "rpt500_batch_17"
            or record.get("status") != "completed" or record.get("accepted_for_continuation") is not True
            or record.get("cycle_number") != 500 or record.get("full_rpt_protocol_complete") is not False
            or batch.get("rpt_cycle") != 500 or batch.get("batch_index") != 17
            or batch.get("mode_c_rate") != 0.1 or batch.get("kind") != "full_charge"
            or provenance.get("batch_index") != 17 or provenance.get("next_m_cycle") is not None
            or continuation.get("path") != Path(src["checkpoint_state"]).name
            or continuation.get("sha256") != src["checkpoint_state_sha256"]
            or continuation.get("bytes") != src["checkpoint_state_stat"]["size_bytes"]):
        raise ContractError("40318 accepted batch17 checkpoint JSON differs")

    state_path = _project_file(src["checkpoint_state"], "checkpoint_state")
    try:
        state_stat = state_path.stat()
    except OSError as exc:
        raise ContractError(f"cannot stat registered native state: {exc}") from exc
    expected = src["checkpoint_state_stat"]
    writer_hash = snapshot.get("source_code_sha256", {}).get(src["state_writer_code"])
    if (not stat.S_ISREG(state_stat.st_mode) or state_stat.st_size != expected["size_bytes"]
            or state_stat.st_mtime_ns != expected["mtime_ns"]
            or writer_hash != src["state_writer_code_sha256"]):
        raise ContractError("40318 native-state stat or writer identity differs; no state bytes were read")
    return {
        "loaded_contract_inputs": loaded, "candidate": candidate,
        "candidate_identity": identity, "candidate_summary": candidate_summary,
        "source_manifest": manifest, "job_summary": job_summary,
        "job_terminal": job_terminal, "checkpoint_wrapper": wrapper,
        "checkpoint_accepted_record": record,
        "checkpoint_state_stat": {"size_bytes": state_stat.st_size, "mtime_ns": state_stat.st_mtime_ns},
        "source": dict(src),
    }


def _require_ic_step_context_plan(
    reference: Mapping[str, Any], target: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve the registered protocol target and compare every named step."""
    from degradation.joule_mj1_protocol import nominal_rpt_batch_plan

    plan = nominal_rpt_batch_plan(500, reference)
    batches = plan.get("batches")
    if not isinstance(batches, list) or len(batches) <= target["batch_index"]:
        raise ContractError("registered RPT500 plan does not contain batch18")
    batch = batches[target["batch_index"]]
    expected_identity = {
        key: target[key] for key in (
            "rpt_cycle", "batch_index", "mode_c_rate", "kind", "reference_id",
        )
    }
    if (not isinstance(batch, Mapping)
            or any(not _strict_json_equal(batch.get(key), value)
                   for key, value in expected_identity.items())
            or batch.get("soc_index") is not None
            or batch.get("nominal_soc_target_pct") is not None
            or not _strict_json_equal(batch.get("steps"), target["steps"])
            or len(batch.get("steps", [])) != target["step_count"]):
        raise ContractError("canonical RPT500 batch18 differs from the frozen IC step-context target")
    return dict(batch)


def _require_readable_stderr_fd(stderr_fd: int = 2) -> dict[str, int]:
    """Verify FD2 is a readable regular file without moving its file offset."""
    if isinstance(stderr_fd, bool) or not isinstance(stderr_fd, int) or stderr_fd < 0:
        raise ContractError("stderr observer requires a valid file descriptor")
    try:
        original_stat = os.fstat(stderr_fd)
    except OSError as exc:
        raise ContractError("stderr FD2 is unavailable for read-only preflight") from exc
    if not stat.S_ISREG(original_stat.st_mode):
        raise ContractError("stderr FD2 must refer to a regular file, not a pipe or terminal")
    read_fd = None
    try:
        read_fd = os.open(
            f"/proc/self/fd/{stderr_fd}", os.O_RDONLY | getattr(os, "O_CLOEXEC", 0),
        )
        reopened_stat = os.fstat(read_fd)
        if (reopened_stat.st_dev, reopened_stat.st_ino) != (
            original_stat.st_dev, original_stat.st_ino,
        ):
            raise ContractError("read-only stderr FD2 handle does not identify the original file")
    except OSError as exc:
        raise ContractError("stderr FD2 cannot be reopened read-only for step-window capture") from exc
    finally:
        if read_fd is not None:
            os.close(read_fd)
    return {
        "device": int(original_stat.st_dev),
        "inode": int(original_stat.st_ino),
        "initial_size_bytes": int(original_stat.st_size),
    }


def _publish_ic_step_context_record(output_dir: Path, record: Mapping[str, Any]) -> None:
    """Append one observer record durably and mirror it to stdout."""
    if (not isinstance(record, Mapping)
            or record.get("schema") != "joule_mj1_idaklu_step_stderr.v1"
            or record.get("event") not in ("started", "terminal")):
        raise ContractError("IC step-context publisher received an unknown observer record")
    line = json.dumps(_to_json_value(record), separators=(",", ":"), allow_nan=False) + "\n"
    path = output_dir / "step_stderr.jsonl"
    fd = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_CLOEXEC", 0),
        0o600,
    )
    try:
        payload = line.encode("utf-8")
        written = 0
        while written < len(payload):
            count = os.write(fd, payload[written:])
            if count <= 0:
                raise OSError("short write while persisting IC step-context record")
            written += count
        os.fsync(fd)
    finally:
        os.close(fd)
    sys.stdout.write(line)
    sys.stdout.flush()
    try:
        stdout_stat = os.fstat(sys.stdout.fileno())
        if stat.S_ISREG(stdout_stat.st_mode):
            os.fsync(sys.stdout.fileno())
    except (AttributeError, OSError, ValueError):
        # JSONL is the durable record when stdout is captured by a pipe or test harness.
        pass


def _ic_step_context_window_audit(
    records: list[Mapping[str, Any]], callback_errors: list[str], target: Mapping[str, Any],
) -> dict[str, Any]:
    started: dict[int, Mapping[str, Any]] = {}
    terminals: dict[int, Mapping[str, Any]] = {}
    malformed: list[str] = list(callback_errors)
    for record in records:
        ordinal = record.get("call_ordinal")
        if type(ordinal) is not int or ordinal <= 0:
            malformed.append("observer record has no valid call ordinal")
            continue
        if record.get("event") == "started":
            if ordinal in started:
                malformed.append("duplicate started record for one call ordinal")
            started[ordinal] = record
        elif record.get("event") == "terminal":
            if ordinal in terminals:
                malformed.append("duplicate terminal record for one call ordinal")
            terminals[ordinal] = record
    identities = []
    for ordinal, start in sorted(started.items()):
        terminal = terminals.get(ordinal)
        identity = start.get("callback_step_identity")
        identities.append(identity)
        if terminal is None:
            malformed.append(f"call ordinal {ordinal} has no terminal record")
            continue
        if not _strict_json_equal(identity, terminal.get("callback_step_identity")):
            malformed.append(f"call ordinal {ordinal} callback identities differ")
        if not isinstance(identity, Mapping):
            malformed.append(f"call ordinal {ordinal} has no callback step identity")
            continue
        step_index = identity.get("step_index")
        if (type(step_index) is not int or not 0 <= step_index < target["step_count"]
                or identity.get("phase") != target["steps"][step_index]["phase"]
                or step_index != ordinal - 1):
            malformed.append(f"call ordinal {ordinal} callback identity is outside the canonical step")
        stderr = terminal.get("stderr")
        if not isinstance(stderr, Mapping):
            malformed.append(f"call ordinal {ordinal} has no stderr window metadata")
        elif (stderr.get("capture_status") == "unavailable"
                or stderr.get("capture_truncated") is not False
                or stderr.get("association_scope") != "python_BaseSolver.step_call_window"
                or type(stderr.get("start_offset")) is not int
                or type(stderr.get("end_offset")) is not int
                or stderr.get("native_ic_pattern_present") not in {
                    "present", "not_observed", "unknown", "unknown_truncated",
                }):
            malformed.append(f"call ordinal {ordinal} stderr window is incomplete")
    if set(terminals) != set(started):
        malformed.append("started and terminal call ordinal sets differ")
    expected_indices = set(range(target["step_count"]))
    actual_indices = {
        identity.get("step_index") for identity in identities if isinstance(identity, Mapping)
        and type(identity.get("step_index")) is int
    }
    if actual_indices != expected_indices or len(identities) != target["step_count"]:
        malformed.append("observed solver-step identities do not cover the two canonical steps exactly once")

    windows = []
    for ordinal, terminal in sorted(terminals.items()):
        stderr = terminal.get("stderr")
        windows.append({
            "call_ordinal": ordinal,
            "callback_step_identity": terminal.get("callback_step_identity"),
            "step_status": terminal.get("step_status"),
            "native_ic_pattern_present": (
                stderr.get("native_ic_pattern_present")
                if isinstance(stderr, Mapping) else "unknown"
            ),
            "capture_status": (
                stderr.get("capture_status", "captured")
                if isinstance(stderr, Mapping) else "unknown"
            ),
            "capture_truncated": (
                stderr.get("capture_truncated")
                if isinstance(stderr, Mapping) else None
            ),
            "association_scope": "python_BaseSolver.step_call_window",
            "native_ic_call_count_observed": False,
        })
    complete = not malformed and len(started) == target["step_count"]
    return {
        "status": "complete_python_step_windows" if complete else "incomplete_python_step_windows",
        "expected_solver_step_count": target["step_count"],
        "started_record_count": len(started),
        "terminal_record_count": len(terminals),
        "paired_call_count": len(set(started) & set(terminals)),
        "call_windows": windows,
        "window_metadata_complete": complete,
        "audit_errors": sorted(set(malformed)),
        "association_scope": "python_BaseSolver.step_call_window",
        "native_idacalcic_return_observed": False,
        "native_ic_call_count_observed": False,
        "historical_ic_call_or_cause_inferred": False,
        "ic_pattern_absence_claimed": False,
    }


def _require_ic_step_context_checkpoint(checkpoint: Any, source: Mapping[str, Any]) -> None:
    wrapper = source["checkpoint_wrapper"]
    record = source["checkpoint_accepted_record"]
    metadata = checkpoint.source_metadata
    expected_source = source["source"]
    provenance = record["forward"]["continuation_state_provenance"]
    if (checkpoint.native_state_position != "saved_native_before_boundary_remap"
            or not isinstance(checkpoint.state_handoff_cache, Mapping)
            or not isinstance(checkpoint.provenance, Mapping)
            or not _strict_json_equal(_to_json_value(checkpoint.provenance), provenance)
            or not isinstance(metadata, Mapping)
            or metadata.get("source_run") != "results/degradation_priors/joule_mj1_7d_simulation/40318"
            or metadata.get("source_summary") != expected_source["checkpoint_record"]
            or metadata.get("source_manifest") != expected_source["source_manifest"]
            or metadata.get("source_state") != expected_source["checkpoint_state"]
            or metadata.get("source_summary_sha256") != expected_source["checkpoint_record_sha256"]
            or metadata.get("source_manifest_sha256") != expected_source["source_manifest_sha256"]
            or metadata.get("source_state_sha256") != expected_source["checkpoint_state_sha256"]
            or metadata.get("source_case") != expected_source["case_name"]
            or metadata.get("source_cycle") != 500
            or metadata.get("source_batch_index") != 17
            or metadata.get("full_rpt_protocol_complete") is not False
            or metadata.get("rpt_checkpoint_scope") != "protocol_batch"
            or not math.isfinite(float(checkpoint.mechanical_lam_increment_mol))
            or checkpoint.mechanical_lam_increment_mol < 0
            or not _strict_json_equal(_to_json_value(wrapper.get("record")), _to_json_value(record))):
        raise ContractError("loaded 40318 candidate5 batch17 checkpoint identity differs")


def _ic_step_context_callback_identity_is_valid(
    record: Mapping[str, Any], target: Mapping[str, Any],
) -> tuple[bool, str | None]:
    identity = record.get("callback_step_identity")
    if not isinstance(identity, Mapping):
        return False, "started observer record has no callback step identity"
    step_index = identity.get("step_index")
    if type(step_index) is not int or not 0 <= step_index < target["step_count"]:
        return False, "started observer callback step index is outside the two-step target"
    if identity.get("phase") != target["steps"][step_index]["phase"]:
        return False, "started observer callback phase differs from the canonical step"
    if record.get("call_ordinal") != step_index + 1:
        return False, "started observer callback identity is not in canonical step order"
    return True, None


def _run_ic_step_context_batch(
    *, contract: Mapping[str, Any], source: Mapping[str, Any],
    fixed_inputs: Mapping[str, Any], parameter_candidate: Any, checkpoint: Any,
    output_dir: Path, job_id: str, stderr_identity: Mapping[str, Any],
) -> dict[str, Any]:
    from degradation.joule_mj1_rpt import _negative_jtot_atol_audit_matches_batch
    from degradation.joule_mj1_spatial_average import corrected_spatial_averages
    from degradation.joule_mj1_wetted_domain_forward import JouleMj1WettedDomainForward

    block, target = contract["ic_step_context"], contract["ic_step_context"]["target"]
    batch = _require_ic_step_context_plan(fixed_inputs["reference"], target)
    if batch["reference_id"] != source["checkpoint_accepted_record"]["batch"].get("reference_id"):
        raise ContractError("source batch17 and target batch18 reference identities differ")
    context_identity = {
        "source_job_id": "40318", "candidate_id": 5,
        "source_manifest_sha256": source["source"]["source_manifest_sha256"],
        "source_record_sha256": source["source"]["checkpoint_record_sha256"],
        "source_state_sha256_writer_declared": source["source"]["checkpoint_state_sha256"],
        "target_rpt_cycle": 500, "target_batch_index": 18,
        "run_job_id": job_id, "stderr_fd": 2,
        "stderr_device": stderr_identity["device"],
        "stderr_inode": stderr_identity["inode"],
        "stderr_initial_size_bytes": stderr_identity["initial_size_bytes"],
    }
    records: list[Mapping[str, Any]] = []
    callback_errors: list[str] = []
    started_identities: dict[int, Any] = {}
    step_log_path = output_dir / "step_stderr.jsonl"
    if step_log_path.exists():
        raise StorageFailure("IC step-context JSONL output already exists")
    with step_log_path.open("x", encoding="utf-8") as handle:
        handle.flush()
        os.fsync(handle.fileno())

    def publish(record: Mapping[str, Any]) -> None:
        event, ordinal = record.get("event"), record.get("call_ordinal")
        try:
            _publish_ic_step_context_record(output_dir, record)
        except Exception as exc:
            records.append(dict(record))
            callback_errors.append(f"{event} record persistence failed: {type(exc).__name__}: {exc}")
            if event == "started":
                raise StorageFailure("cannot persist the pre-step IC context record") from exc
            return
        records.append(dict(record))
        if event == "started":
            valid, reason = _ic_step_context_callback_identity_is_valid(record, target)
            if type(ordinal) is not int or not 1 <= ordinal <= target["step_count"]:
                valid, reason = False, "observer call ordinal exceeds the two-step target"
            if valid and ordinal in started_identities:
                valid, reason = False, "duplicate observer call ordinal"
            if not valid:
                callback_errors.append(reason or "invalid started observer identity")
                raise ContractError(reason or "invalid started observer identity")
            started_identities[ordinal] = record.get("callback_step_identity")
        elif (type(ordinal) is not int or ordinal not in started_identities
              or not _strict_json_equal(
                  started_identities.get(ordinal), record.get("callback_step_identity"))):
            callback_errors.append("terminal observer identity has no exact started-call match")

    progress_counts = {"solver_step_started": 0, "solver_step_ended": 0}

    def progress(event: Mapping[str, Any]) -> None:
        kind = event.get("event")
        if kind in progress_counts:
            progress_counts[kind] += 1
        if kind in {*progress_counts, "pybamm_experiment_solver_error"}:
            _emit_progress({
                **_to_json_value(event),
                "event": "ic_step_context_progress",
                "source_event": kind,
                "rpt_cycle": 500,
                "batch_index": 18,
            })

    coupled, forward, failure = None, {}, None
    try:
        with corrected_spatial_averages():
            runner = JouleMj1WettedDomainForward(
                full_parameter_values=parameter_candidate.parameter_values,
                log10_7d_parameters=parameter_candidate.seven_d_log10_values,
                solver=fixed_inputs["solver_factory"](), handoff=checkpoint.handoff,
                amount_tolerance_mol=fixed_inputs["amount_tolerance_mol"],
                volume_tolerance_m3=fixed_inputs["volume_tolerance_m3"],
                max_step_duration=fixed_inputs["max_step_duration"],
                var_pts=fixed_inputs["var_pts"], progress_callback=progress,
                capture_idaklu_failure_context=True, positive_current_candidate=True,
                material_volume_porosity_candidate=True, negative_jtot_atol_a_m2=1e-10,
                negative_jtot_atol_allow_cv=True, step_stderr_context=context_identity,
                step_stderr_callback=publish,
            )
            coupled = runner.run_coupled_rpt_batch(
                batch=batch, starting_solution=checkpoint.native_state,
                starting_state_provenance=checkpoint.provenance,
                boundary=checkpoint.boundary,
                mechanical_lam_increment_mol=checkpoint.mechanical_lam_increment_mol,
                ec_partial_molar_volume_m3_mol=fixed_inputs["ec_partial_molar_volume_m3_mol"],
            )
            if not isinstance(coupled, Mapping):
                raise TypeError("IC step-context runner returned no coupled record")
            forward = coupled.get("forward", {})
    except StorageFailure:
        raise
    except Exception:
        failure = traceback.format_exc()

    audit = _ic_step_context_window_audit(records, callback_errors, target)
    audit.update({
        "source_job_id": "40318", "candidate_id": 5,
        "source_manifest_sha256": source["source"]["source_manifest_sha256"],
        "source_record_sha256": source["source"]["checkpoint_record_sha256"],
        "target_batch": batch, "execution_scope": dict(block["scope"]),
        "resource_proposal": dict(block["resource_proposal"]),
        "stderr_fd_identity": dict(stderr_identity),
    })
    record = dict(coupled) if isinstance(coupled, Mapping) else {}
    if isinstance(forward, Mapping):
        record["forward"] = {
            k: _to_json_value(v) for k, v in forward.items()
            if k not in ("continuation_solution", "final_state")
        }
    else:
        forward = {}
    record.pop("continuation_solution", None)
    record.pop("final_state", None)
    record["batch"] = batch

    phases = [step["phase"] for step in batch["steps"]]
    step_results = forward.get("step_results") if isinstance(forward, Mapping) else None
    steps_complete = (
        isinstance(step_results, list) and len(step_results) == len(phases)
        and all(isinstance(s, Mapping) and s.get("phase") == phases[i]
                and s.get("event_completed") is True for i, s in enumerate(step_results))
    )
    jtot = getattr(locals().get("runner"), "negative_jtot_atol_audit", [])
    jtot_ok = (
        isinstance(jtot, list) and len(jtot) == target["step_count"]
        and all(isinstance(a, Mapping) and a.get("step_index") == i
                and a.get("phase") == phases[i] for i, a in enumerate(jtot))
        and _negative_jtot_atol_audit_matches_batch(jtot, batch, 1e-10)
    )
    residual = record.get("whole_cell_lithium_balance_residual_mol")
    provenance = forward.get("continuation_state_provenance", {}) if isinstance(forward, Mapping) else {}
    physical = (
        record.get("status") == "completed" and record.get("accepted_for_continuation") is True
        and record.get("full_rpt_protocol_complete") is False
        and nested_flag(record, "boundary_update", "accepted")
        and nested_flag(record, "dryout_observables", "physical_state_valid")
        and isinstance(residual, (int, float)) and not isinstance(residual, bool)
        and math.isfinite(float(residual))
        and abs(float(residual)) <= fixed_inputs["amount_tolerance_mol"]
        and isinstance(forward, Mapping) and forward.get("status") == "completed"
        and forward.get("cycle_number") == 500
        and forward.get("phase") == "rpt_protocol_batch"
        and forward.get("protocol_code") == "DMMMM"
        and forward.get("material_volume_porosity_candidate") is True
        and isinstance(provenance, Mapping)
        and provenance.get("rpt_cycle") == 500 and provenance.get("batch_index") == 18
        and provenance.get("mode_c_rate") == 0.1 and provenance.get("kind") == "full_discharge"
        and provenance.get("reference_id") == batch["reference_id"]
        and provenance.get("full_rpt_protocol_complete") is False
        and provenance.get("next_m_cycle") is None
        and forward.get("completed_event_count") == 2
        and forward.get("all_named_events_completed") is True
        and steps_complete and jtot_ok
    )
    accepted = physical
    diagnostic_complete = audit["window_metadata_complete"]
    status = ("completed_single_rpt_batch_with_step_context" if physical and diagnostic_complete else
              "accepted_batch_ic_context_incomplete" if physical else
              "original_physical_gate_rejected" if record.get("status") == "completed" else
              str(record.get("status", "stopped_at_rpt_batch_exception")))
    record["ic_step_context_acceptance"] = {
        "original_physical_gates_passed": physical,
        "python_step_windows_complete": diagnostic_complete,
        "accepted_rpt_batch_count": int(accepted),
        "next_m_cycle": None,
    }

    solver_error = forward.get("solver_error_event") if isinstance(forward, Mapping) else None
    failure_context = solver_error.get("idaklu_failure_context") if isinstance(solver_error, Mapping) else None
    sidecar, failure_context_error = None, None
    if isinstance(failure_context, Mapping) and not _idaklu_failure_context_within_limits(failure_context):
        failure_context_error = "captured y/yp sample exceeds the configured 512-entry bound"
    elif isinstance(failure_context, Mapping):
        path = output_dir / "idaklu_failure_context.json"
        try:
            _write_json_atomic(path, failure_context)
        except Exception as exc:
            original_error = f"{solver_error.get('exception_type')}: {solver_error.get('exception_message')}" if isinstance(solver_error, Mapping) else "original SolverError unavailable"
            print(f"Original SolverError before returned-state sidecar failure: {original_error}", file=sys.stderr, flush=True)
            raise StorageFailure(f"cannot persist bounded IDAKLU failure context: {exc}") from exc
        sidecar = {"path": path.name, "sha256": _sha256(path), "bytes": path.stat().st_size}
    compact_solver_error = _compact_failure_diagnostics(solver_error)
    if compact_solver_error is _DROP_DIAGNOSTIC:
        compact_solver_error = None

    return {
        "status": status, "purpose": "cell_1_candidate_ic_step_context", "job_id": job_id,
        "candidate_id": 5, "candidate_role": "explicit_prior_draw",
        "seven_d_log10": source["candidate"]["seven_d_log10"],
        "rpt_protocol_attempts": 0, "rpt_batch_attempts": 1,
        "rpt_step_attempts": audit["terminal_record_count"],
        "rpt_step_completed_count": forward.get("completed_event_count", 0),
        "m_cycle_attempts": 0, "accepted_rpt_batch_count": int(accepted),
        "batch": batch, "record": _to_json_value(record),
        "failure_traceback": failure or forward.get("failure_traceback"),
        "solver_error_event": compact_solver_error,
        "failure_context_sidecar": sidecar,
        "failure_context_sidecar_error": failure_context_error,
        "source_execution_snapshot": {
            "job_id": "40318", "execution_config_sha256": source["source"]["execution_config_sha256"],
            "source_manifest_sha256": source["source"]["source_manifest_sha256"],
            "checkpoint_record_sha256": source["source"]["checkpoint_record_sha256"],
            "candidate_id": 5, "seven_d_log10": source["candidate"]["seven_d_log10"],
        },
        "source_checkpoint": {
            **checkpoint.source_metadata, "native_state_position": checkpoint.native_state_position,
            "full_rpt_protocol_complete": False, "next_m_cycle": None,
        },
        "ic_step_context": {
            "context_identity": context_identity,
            "step_stderr_jsonl": {
                "path": step_log_path.name, "sha256": _sha256(step_log_path),
                "bytes": step_log_path.stat().st_size,
            },
            "step_stderr_association_audit": audit,
            "diagnostic_complete": diagnostic_complete,
            "physical_batch_accepted": physical,
            "progress_started_count": progress_counts["solver_step_started"],
            "progress_ended_count": progress_counts["solver_step_ended"],
            "callback_errors": callback_errors,
            "native_idacalcic_return_observed": False,
            "recovery_or_causal_effect_established": False,
            "historical_call_identified": False,
            "source_matched": False, "full_rpt_protocol_complete": False,
            "next_m_cycle": None, "parameter_truth_available": False,
            "verdict_emitted": False, "likelihood_defined": False,
            "dataset_ready_for_training": False, "training_authorized": False,
        },
        "positive_current_candidate": True, "material_volume_porosity_candidate": True,
        "negative_jtot_atol_a_m2": 1e-10, "base_atol": 1e-12,
        "source_matched": False, "full_rpt_protocol_complete": False,
        "next_m_cycle": None, "parameter_truth_available": False,
        "verdict_emitted": False, "likelihood_defined": False,
        "dataset_ready_for_training": False, "posterior_training_authorized": False,
        "retry_failed_batches": False, "replace_failed_batches": False,
    }


def _execute_ic_step_context(
    contract: Mapping[str, Any], *, config_path: Path, output_dir: Path,
    data_root: Path | None, results_root: Path | None,
    environ: Mapping[str, str] | None = None,
) -> int:
    block = _ic_step_context_execution_gate(contract)
    job_id = _require_slurm_scope(
        {"resource_scope": block["resource_proposal"]},
        os.environ if environ is None else environ,
    )
    stderr_identity = _require_readable_stderr_fd(stderr_fd=2)
    source = preflight_ic_step_context_sources(contract, block=block)
    loaded = source["loaded_contract_inputs"]
    requested = output_dir if output_dir.name in {job_id, f"job-{job_id}"} else output_dir / job_id
    readme = (
        "# Candidate 5 IC step-context diagnostic\n\n"
        "This separately authorized entry is limited to one registered RPT500 batch18 "
        "attempt from the accepted candidate5 batch17 checkpoint. It records bounded "
        "stderr byte windows around actual Python BaseSolver.step calls. Such a window "
        "associates text with a Python call only; it does not expose native IC return "
        "values, recovery, or cause. The run does not complete RPT500 or release M501.\n"
    )
    prepared, warnings = _prepare_output(
        requested, job_id, results_root=results_root, readme_text=readme,
    )
    config_sha256 = _sha256(config_path)
    _write_source_manifest(
        prepared, contract, config_path=config_path, config_sha256=config_sha256,
    )
    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr, flush=True)

    try:
        fixed_inputs = _build_fixed_inputs(
            loaded, data_root=data_root, results_root=results_root,
        )
        _require_rpt_batch_diagnostic_fixed_identity(fixed_inputs, source)
        solver_provenance = _attach_solver_factory(fixed_inputs, loaded)

        from degradation.joule_mj1_checkpoint import load_coupled_checkpoint

        src = source["source"]
        checkpoint = load_coupled_checkpoint(
            project_root=PROJECT_ROOT,
            source_run=str(Path(src["source_manifest"]).parent),
            source_summary=src["checkpoint_record"],
            source_manifest=src["source_manifest"],
            source_state=src["checkpoint_state"],
            source_summary_sha256=src["checkpoint_record_sha256"],
            source_manifest_sha256=src["source_manifest_sha256"],
            source_state_sha256=src["checkpoint_state_sha256"],
            case_name=src["case_name"],
            completed_cycle=500,
            batch_index=src["accepted_batch_index"],
            amount_tolerance_mol=fixed_inputs["amount_tolerance_mol"],
        )
        _require_ic_step_context_checkpoint(checkpoint, source)

        from degradation.joule_mj1_7d_fixed_parameters import (
            build_joule_mj1_7d_fixed_parameter_candidate,
        )
        parameter_candidate = build_joule_mj1_7d_fixed_parameter_candidate(
            eleven_d_draw=fixed_inputs["eleven_d_draw"],
            mechanistic_state=fixed_inputs["mechanistic_state"],
            reservoir_state=fixed_inputs["reservoir_state"],
            seven_d_log10_values=source["candidate"]["seven_d_log10"],
            seven_d_role=source["candidate"]["role"],
            plating_state_scale_mol_m3=fixed_inputs["plating_state_scale_mol_m3"],
            function_overrides=fixed_inputs["function_overrides"],
        )
        if (not parameter_candidate.parameter_keys_complete_for_audited_dfn
                or parameter_candidate.draw_index != 942
                or parameter_candidate.seven_d_role != "explicit_prior_draw"
                or not _strict_json_equal(
                    list(parameter_candidate.seven_d_log10_values),
                    source["candidate"]["seven_d_log10"],
                )):
            raise ContractError("assembled candidate5 parameters differ from registered draw942")
        result = _run_ic_step_context_batch(
            contract=contract,
            source=source,
            fixed_inputs=fixed_inputs,
            parameter_candidate=parameter_candidate,
            checkpoint=checkpoint,
            output_dir=prepared,
            job_id=job_id,
            stderr_identity=stderr_identity,
        )
        result["config_sha256"] = config_sha256
        result["output_directory"] = str(prepared)
        result["storage_warnings"] = warnings
        result["solver_provenance"] = solver_provenance
        result["ic_step_context"]["step_stderr_association_audit"]["audit_path"] = (
            "step_stderr_association_audit.json"
        )
        _write_json_atomic(
            prepared / "step_stderr_association_audit.json",
            result["ic_step_context"]["step_stderr_association_audit"],
        )
        _write_json_atomic(prepared / "summary.json", result)
        terminal = {
            "job_id": job_id,
            "candidate_id": 5,
            "status": result["status"],
            "terminal": True,
            "rpt_protocol_attempts": result["rpt_protocol_attempts"],
            "rpt_batch_attempts": result["rpt_batch_attempts"],
            "rpt_step_attempts": result["rpt_step_attempts"],
            "rpt_step_completed_count": result["rpt_step_completed_count"],
            "m_cycle_attempts": 0,
            "accepted_rpt_batch_count": result["accepted_rpt_batch_count"],
            "step_context_diagnostic_complete": result["ic_step_context"]["diagnostic_complete"],
            "python_step_windows_complete": result["ic_step_context"][
                "step_stderr_association_audit"
            ]["window_metadata_complete"],
            "native_idacalcic_return_observed": False,
        }
        _write_json_atomic(prepared / "terminal.json", terminal)
        print(json.dumps(_to_json_value(result), indent=2, allow_nan=False), flush=True)
        return 0 if result["accepted_rpt_batch_count"] == 1 else 1
    except Exception:
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        raise


def _require_slurm_scope(contract: Mapping[str, Any], environ: Mapping[str, str]) -> str:
    resources = contract["resource_scope"]
    job_id = environ.get("SLURM_JOB_ID", "")
    if not job_id.isdigit():
        raise ContractError("execution requires a numeric SLURM_JOB_ID")
    if environ.get("SLURM_JOB_PARTITION") != resources["partition"]:
        raise ContractError("execution requires the registered CPUcompute partition")
    nodes = environ.get("SLURM_JOB_NODELIST", environ.get("SLURM_NODELIST", ""))
    if nodes != resources["node"]:
        raise ContractError("execution requires the registered c9 node")
    if environ.get("SLURM_CPUS_PER_TASK") != str(resources["cpus_per_task"]):
        raise ContractError("execution requires exactly four CPUs per task")
    if environ.get("SLURM_JOB_NUM_NODES", "1") != "1":
        raise ContractError("execution requires one node")
    return job_id


def _to_json_value(value: Any) -> Any:
    """Create strict JSON, turning missing numeric values into JSON null."""
    if hasattr(value, "__dataclass_fields__"):
        return _to_json_value(asdict(value))
    if isinstance(value, Mapping):
        return {
            str(key): _to_json_value(item)
            for key, item in value.items()
            if key not in _NATIVE_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_to_json_value(item) for item in value]
    if hasattr(value, "tolist"):
        return _to_json_value(value.tolist())
    if hasattr(value, "item"):
        return _to_json_value(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    pending = path.with_name(f".{path.name}.{os.getpid()}.pending")
    if path.exists() or pending.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    try:
        with pending.open("x", encoding="utf-8") as handle:
            json.dump(_to_json_value(payload), handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def _write_source_manifest(
    output_dir: Path,
    contract: Mapping[str, Any],
    *,
    config_path: Path,
    config_sha256: str,
) -> None:
    """Save the complete authority before any candidate can consume it."""
    try:
        config_label = str(config_path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        config_label = config_path.name
    _write_json_atomic(output_dir / "source_manifest.json", {
        "purpose": PURPOSE,
        "config_path": config_label,
        "config_sha256": config_sha256,
        "contract_snapshot": contract,
    })


def _prepare_output(
    requested: Path, job_id: str, *, results_root: Path | None = None,
    readme_text: str | None = None,
) -> tuple[Path, list[str]]:
    """Probe the requested destination, falling back only from the lab tier."""
    requested = requested.expanduser().resolve()
    warnings: list[str] = []
    fallback_root = (
        results_root
        or os.getenv("BETABATTERY_RESULTS_DIR")
        or os.getenv("PROJECT_RESULTS_DIR")
        or os.getenv("RESULTS_DIR")
        or PROJECT_ROOT / "results"
    )
    fallback = Path(fallback_root).expanduser().resolve() / (
        "degradation_priors/joule_mj1_7d_simulation"
    ) / job_id
    try:
        requested.relative_to(LAB_SIMULATION_ROOT)
        is_lab = True
    except ValueError:
        is_lab = False

    def prepare(path: Path) -> None:
        if path.exists():
            raise FileExistsError(f"output already exists; refusing resume/overwrite: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        index = path.parent / "README.md"
        if not index.exists():
            with index.open("x", encoding="utf-8") as handle:
                handle.write(
                    "# Conditional Joule MJ1 7D simulation runs\n\n"
                    "Each job-ID directory holds one authorized bounded candidate run. "
                    "Keep its contract snapshot, terminal records and reproduction artifacts; "
                    "never overwrite a run or reuse its consumed budget.\n"
                )
        path.mkdir()
        probe = path / f".write_probe_{os.getpid()}.tmp"
        try:
            with probe.open("x", encoding="utf-8") as handle:
                handle.write("probe\n")
                handle.flush()
                os.fsync(handle.fileno())
            if shutil.disk_usage(path).free < MINIMUM_FREE_BYTES:
                raise OSError("less than 5 GiB free in the selected output filesystem")
        finally:
            probe.unlink(missing_ok=True)

    try:
        prepare(requested)
        destination = requested
    except FileExistsError:
        raise
    except OSError as exc:
        if not is_lab:
            raise StorageFailure(f"output preflight failed at {requested}: {exc}") from exc
        try:
            if requested.exists():
                requested.rmdir()
        except OSError:
            pass
        warnings.append(f"lab storage unavailable; using project results fallback: {exc}")
        prepare(fallback)
        destination = fallback

    readme = readme_text or (
        "# Conditional Joule MJ1 7D candidate simulation\n\n"
        "This directory contains one explicitly authorized fixed-condition job. Each candidate starts from the same verified cell-1 RPT100 draw-942 parameter anchor and fixed hidden/reservoir conditions, with a fresh phi-dependent assembly. It does not reuse evolved native state. Candidate failures stop only that candidate; IDs are never retried or replaced. This is forward data production only: source matching, parameter truth, verdicts, likelihood, and training readiness remain false.\n"
    )
    try:
        with (destination / "README.md").open("x", encoding="utf-8") as handle:
            handle.write(readme)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise StorageFailure(f"cannot initialize output README: {exc}") from exc
    return destination, warnings


def _candidate_dir(output_dir: Path, candidate_id: int) -> Path:
    return output_dir / f"candidate_{candidate_id:02d}"


def _fixed_source_identity(fixed_inputs: Mapping[str, Any]) -> dict[str, Any]:
    draw = fixed_inputs.get("eleven_d_draw")
    draw_fields = (
        "cell_id", "rpt_cycle", "draw_index", "parameter_semantics",
        "parameter_names", "source_member", "posterior_sha256",
        "observation_sha256", "training_manifest_sha256",
    )
    identity = {
        "eleven_d_draw": {
            key: getattr(draw, key) for key in draw_fields if hasattr(draw, key)
        },
        "mechanistic_state": _to_json_value(fixed_inputs.get("mechanistic_state")),
        "reservoir_state": _to_json_value(fixed_inputs.get("reservoir_state")),
        "initial_boundary": _to_json_value(fixed_inputs.get("initial_boundary")),
        "plating_state_scale_mol_m3": fixed_inputs.get("plating_state_scale_mol_m3"),
    }
    reference = fixed_inputs.get("reference")
    if isinstance(reference, Mapping):
        identity["reference_source"] = _to_json_value(reference.get("source"))
        identity["reference_id"] = reference.get("reference_id")
    observed = fixed_inputs.get("observed")
    if isinstance(observed, Mapping):
        identity["observed_identity"] = {
            "cell_id": observed.get("cell_id"),
            "conditional_start_cycle": observed.get("conditional_start_cycle"),
            "protocol_code": observed.get("protocol_code"),
            "available_channels": _to_json_value(observed.get("available_channels")),
            "unavailable_channels": _to_json_value(observed.get("unavailable_channels")),
        }
    return identity


def _require_rpt_batch_diagnostic_fixed_identity(
    fixed_inputs: Mapping[str, Any], source: Mapping[str, Any],
) -> None:
    """Require the loaded public 11D/hidden anchors to match candidate 5 JSON."""
    identity = source["candidate_identity"]
    draw = fixed_inputs["eleven_d_draw"]
    expected_draw = source["candidate_summary"]["candidate_identity"]
    draw_fields = (
        "cell_id", "rpt_cycle", "draw_index", "parameter_semantics",
        "parameter_names", "source_member", "posterior_sha256",
        "observation_sha256", "training_manifest_sha256",
    )
    actual_draw = {
        "cell_id": draw.cell_id,
        "rpt_cycle": draw.rpt_cycle,
        "draw_index": draw.draw_index,
        "parameter_semantics": draw.parameter_semantics,
        "parameter_names": list(draw.parameter_names),
        "source_member": draw.source_member,
        "posterior_sha256": draw.posterior_sha256,
        "observation_sha256": draw.observation_sha256,
        "training_manifest_sha256": draw.training_manifest_sha256,
    }
    if any(not _strict_json_equal(actual_draw[key], expected_draw.get(key)) for key in draw_fields):
        raise ContractError("loaded candidate5 11D draw metadata differs from its frozen summary")
    if list(draw.physical_values) != expected_draw.get("physical_values"):
        raise ContractError("loaded candidate5 11D physical values differ from its frozen summary")

    for key in ("mechanistic_state", "reservoir_state", "initial_boundary"):
        if not _strict_json_equal(_to_json_value(fixed_inputs[key]), identity.get(key)):
            raise ContractError(f"loaded candidate5 {key} differs from its frozen identity")
    if fixed_inputs.get("plating_state_scale_mol_m3") != identity.get("plating_state_scale_mol_m3"):
        raise ContractError("loaded candidate5 plating state scale differs from its frozen identity")
    if (identity.get("positive_current_candidate") is not True
            or identity.get("material_volume_porosity_candidate") is not True
            or identity.get("negative_jtot_atol_a_m2") != 1e-10
            or identity.get("seven_d_role") != source["candidate"]["role"]
            or not _strict_json_equal(
                identity.get("seven_d_log10_values"), source["candidate"]["seven_d_log10"],
            )):
        raise ContractError("loaded candidate5 phi or physical candidate identity differs")
    function_hypotheses = identity.get("function_hypotheses")
    expected_function_hypotheses = {
        name: {
            "source_reference": hypothesis.source_reference,
            "status": hypothesis.status,
            "rationale": hypothesis.rationale,
        }
        for name, hypothesis in fixed_inputs["function_overrides"].items()
    }
    if not _strict_json_equal(function_hypotheses, expected_function_hypotheses):
        raise ContractError("loaded candidate5 volume-function hypothesis differs from its frozen identity")


# Nominal cell-1 RPT boundaries. RPT100 is the conditional anchor; 200–500 follow
# each completed 100-cycle M block. RPT500 has no M501.
_NOMINAL_RPT_COMPLETE_CYCLES = frozenset({100, 200, 300, 400, 500})


def _persist_accepted_step(candidate_dir: Path, event: Mapping[str, Any], state: Any) -> dict[str, Any]:
    """Persist one accepted M cycle or RPT batch, or acknowledge RPT completion.

    The trajectory callback contract is exactly ``m_cycle``, ``rpt_batch``, and
    ``rpt_complete``. The first two are compact forward steps and use the
    existing writer. ``rpt_complete`` is the aggregate protocol completion:
    every accepted batch was already written, and the aggregate record has no
    compact ``forward`` step, so no second artifact is stored. Any other kind
    remains a contract error.
    """
    kind = event.get("kind")
    cycle = event.get("cycle")
    if kind == "m_cycle":
        if type(cycle) is not int:
            raise ContractError("accepted M-cycle callback has an invalid cycle")
        artifact_kind, name = "accepted_m_cycle", f"m_cycle_{cycle}"
    elif kind == "rpt_batch":
        event_record = event.get("record")
        batch = event_record.get("batch") if isinstance(event_record, dict) else None
        batch_index = batch.get("batch_index") if isinstance(batch, dict) else None
        if type(cycle) is not int or type(batch_index) is not int:
            raise ContractError("accepted RPT-batch callback has an invalid identity")
        artifact_kind = f"accepted_rpt{cycle}_batch"
        name = f"rpt{cycle}_batch_{batch_index:02d}"
    elif kind == "rpt_complete":
        record = event.get("record")
        if type(cycle) is not int or cycle not in _NOMINAL_RPT_COMPLETE_CYCLES:
            raise ContractError("accepted RPT-complete callback has an invalid cycle")
        if not isinstance(record, dict):
            raise ContractError("accepted RPT-complete callback has no record")
        if (record.get("rpt_cycle") != cycle
                or record.get("full_rpt_protocol_complete") is not True):
            raise ContractError("accepted RPT-complete callback is not a completed protocol")
        return {
            "kind": "rpt_complete_acknowledged",
            "cycle": cycle,
            "persisted_step_artifact": False,
        }
    else:
        raise ContractError(f"unsupported accepted-step callback kind: {kind!r}")

    try:
        from scripts.joule_mj1_7d_rpt_pilot import _save_to_rpt200_acceptance
        record = event.get("record")
        if not isinstance(record, dict):
            raise TypeError("accepted trajectory callback has no mutable record")
        forward = record.get("forward")
        if not isinstance(forward, dict):
            raise TypeError("accepted trajectory callback has no compact forward record")
        solved = dict(forward)
        solved["continuation_solution"] = state
        return _save_to_rpt200_acceptance(
            candidate_dir, artifact_kind, record, solved, name,
        )
    except Exception as exc:
        raise StorageFailure(f"accepted-step persistence failed: {exc}") from exc


def simulate_cell_1_7d_candidate(**kwargs: Any) -> dict[str, Any]:
    """Lazy adapter import so the default disabled CLI remains inert."""
    from calibration.joule_mj1_7d_simulator import simulate_cell_1_7d_candidate as run
    return run(**kwargs)


def _compact_failure_diagnostics(value: Any, key: str = "") -> Any:
    """Keep failure scalars and text while dropping arrays and accepted history."""
    if hasattr(value, "__dataclass_fields__"):
        return _compact_failure_diagnostics(asdict(value), key)
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for name, item in value.items():
            if name in _NATIVE_KEYS or name in _BULK_DIAGNOSTIC_KEYS:
                continue
            if name in {"batches", "accepted_batches"}:
                if isinstance(item, (list, tuple)):
                    failed = [
                        batch for batch in item if isinstance(batch, Mapping)
                        and (
                            batch.get("accepted_for_continuation") is False
                            or batch.get("status") not in {"completed", "accepted", "running"}
                        )
                    ]
                    if failed:
                        result["failed_batch"] = _compact_failure_diagnostics(failed[-1])
                continue
            if isinstance(item, Mapping) or name == "step_results":
                compact = _compact_failure_diagnostics(item, name)
                if compact is not _DROP_DIAGNOSTIC:
                    result[str(name)] = compact
                continue
            lower = str(name).lower()
            relevant = any(part in lower for part in _DIAGNOSTIC_KEY_PARTS)
            if not relevant:
                continue
            if isinstance(item, (list, tuple)):
                if len(item) <= 32 and all(
                    child is None or isinstance(child, (str, int, float, bool))
                    for child in item
                ):
                    result[str(name)] = _to_json_value(item)
                continue
            if hasattr(item, "shape") and getattr(item, "shape", ()) != ():
                continue
            if hasattr(item, "item"):
                try:
                    item = item.item()
                except (TypeError, ValueError):
                    continue
            if item is None or isinstance(item, (str, int, float, bool)):
                result[str(name)] = _to_json_value(item)
        return result if result else _DROP_DIAGNOSTIC
    if isinstance(value, (list, tuple)):
        if key == "step_results":
            compact = [
                _compact_failure_diagnostics(item)
                for item in value if isinstance(item, Mapping)
            ]
            compact = [item for item in compact if item is not _DROP_DIAGNOSTIC]
            return compact if compact else _DROP_DIAGNOSTIC
        return _DROP_DIAGNOSTIC
    return _DROP_DIAGNOSTIC


def _compact_trajectory(trajectory: Any) -> dict[str, Any]:
    if not isinstance(trajectory, Mapping):
        return {"status": "missing_trajectory", "steps": []}
    step_fields = (
        "kind", "cycle", "cycle_number", "rpt_cycle", "status",
        "accepted_for_continuation", "anchor_at_0p1c_discharge",
        "accepted_batch_count", "completed_batch_count", "completed_step_count",
        "exception", "traceback",
    )
    steps = []
    raw_steps = trajectory.get("steps", [])
    if isinstance(raw_steps, list):
        for index, raw in enumerate(raw_steps):
            if isinstance(raw, Mapping):
                step = {key: _to_json_value(raw[key]) for key in step_fields if key in raw}
                failed = (
                    raw.get("accepted_for_continuation") is False
                    or (trajectory.get("status") != "completed" and index == len(raw_steps) - 1)
                )
                if failed and isinstance(raw.get("record"), Mapping):
                    diagnostic = _compact_failure_diagnostics(raw["record"])
                    if diagnostic is not _DROP_DIAGNOSTIC:
                        step["failure_diagnostics"] = diagnostic
                steps.append(step)
    compact = {
        "status": trajectory.get("status", "missing_status"),
        "completed_through_cycle": trajectory.get("completed_through_cycle"),
        "attempted_m_cycle_count": trajectory.get("attempted_m_cycle_count"),
        "accepted_m_cycle_count": trajectory.get("accepted_m_cycle_count"),
        "attempted_rpt_cycle_count": trajectory.get("attempted_rpt_cycle_count"),
        "completed_rpt_cycle_count": trajectory.get("completed_rpt_cycle_count"),
        "steps": steps,
    }
    qualification_fields = (
        "full_cell_1_trajectory_complete", "full_rpt_protocol_complete",
        "conditioned_prefix_not_simulated", "positive_current_candidate",
        "material_volume_porosity_candidate", "negative_jtot_atol_a_m2",
        "base_atol", "source_matched", "parameter_truth_available",
        "verdict_emitted", "trajectory_scope", "completed_event",
    )
    compact.update({
        key: _to_json_value(trajectory[key])
        for key in qualification_fields if key in trajectory
    })
    if isinstance(trajectory.get("failure"), Mapping):
        failure = _compact_failure_diagnostics(trajectory["failure"])
        if failure is not _DROP_DIAGNOSTIC:
            compact["failure"] = failure
    if trajectory.get("traceback"):
        compact["traceback"] = str(trajectory["traceback"])
    return compact


def _compact_trajectory_with_rpt_record_counts(trajectory: Any) -> dict[str, Any]:
    compact = _compact_trajectory(trajectory)
    raw_steps = trajectory.get("steps", []) if isinstance(trajectory, Mapping) else []
    rpt_steps = [step for step in raw_steps if isinstance(step, Mapping) and step.get("kind") == "rpt"]
    counts = []
    for step in rpt_steps:
        record = step.get("record")
        batches = record.get("accepted_batch_count") if isinstance(record, Mapping) else None
        completed = record.get("completed_step_count") if isinstance(record, Mapping) else None
        if (type(batches) is not int or batches < 0 or type(completed) is not int or completed < 0):
            counts = []
            break
        counts.append((batches, completed))
    compact["accepted_rpt_batch_count"] = sum(value[0] for value in counts) if len(counts) == len(rpt_steps) else None
    compact["completed_rpt_step_count"] = sum(value[1] for value in counts) if len(counts) == len(rpt_steps) else None
    return compact


def _run_fixed_candidates(
    contract: Mapping[str, Any],
    fixed_inputs: Mapping[str, Any],
    output_dir: Path,
    *,
    contract_sha256: str,
    job_id: str,
    candidates: list[dict[str, Any]] | None = None,
    aggregate_rpt_record_counts: bool = False,
) -> dict[str, Any]:
    if candidates is None:
        candidates = _validate_candidate_design(
            contract,
            _read_json(
                _project_file(contract["source_contracts"]["prior_config"], "prior config"),
                "prior config",
            ),
        )
    terminal: list[dict[str, Any]] = []
    failed_ids: list[int] = []
    for candidate in candidates:
        candidate_id = candidate["candidate_id"]
        case_dir = _candidate_dir(output_dir, candidate_id)
        try:
            case_dir.mkdir()
            readme = (
                f"# Candidate {candidate_id:02d}\n\n"
                f"Role: `{candidate['role']}`.\n\n"
                f"Registered log10 7D vector: `{json.dumps(candidate['seven_d_log10'])}`.\n\n"
                "This case starts from the fixed cell-1 RPT100 draw-942 anchor. It performs one fresh phi-dependent assembly, does not consume evolved state, and is never retried or replaced.\n"
            )
            with (case_dir / "README.md").open("x", encoding="utf-8") as handle:
                handle.write(readme)
                handle.flush()
                os.fsync(handle.fileno())
            claim = case_dir / ".claim.json"
            with claim.open("x", encoding="utf-8") as handle:
                json.dump({
                    "candidate_id": candidate_id,
                    "job_id": job_id,
                    "contract_sha256": contract_sha256,
                    "claim_policy": "one_attempt_no_resume_no_retry",
                }, handle, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            raise StorageFailure(f"cannot claim candidate {candidate_id}: {exc}") from exc

        accepted_artifacts: list[dict[str, Any]] = []
        storage_errors: list[Exception] = []

        def persist(event: Mapping[str, Any], state: Any) -> None:
            try:
                artifact = _persist_accepted_step(case_dir, event, state)
            except (StorageFailure, ContractError) as exc:
                storage_errors.append(exc)
                raise
            if isinstance(artifact, Mapping) and artifact.get("persisted_step_artifact") is False:
                return
            accepted_artifacts.append({
                "kind": artifact.get("kind") if isinstance(artifact, Mapping) else None,
                "callback_kind": event.get("kind"),
                "cycle": event.get("cycle"),
                "batch_index": (event.get("record", {}).get("batch", {}).get("batch_index")
                                if isinstance(event.get("record"), dict)
                                and isinstance(event["record"].get("batch"), dict) else None),
                "artifact": artifact,
            })

        def progress(event: Mapping[str, Any]) -> None:
            _emit_progress({
                "event": "candidate_progress",
                "job_id": job_id,
                "candidate_id": candidate_id,
                **_to_json_value(event),
            })

        arguments = dict(fixed_inputs)
        arguments.update({
            "log10_7d_values": candidate["seven_d_log10"],
            "seven_d_role": candidate["role"],
            "on_accepted_step": persist,
            "publish_progress": progress,
        })
        failure_traceback = None
        try:
            result = simulate_cell_1_7d_candidate(**arguments)
            if not isinstance(result, Mapping):
                raise TypeError("candidate adapter did not return a mapping")
            result = dict(result)
        except StorageFailure:
            raise
        except Exception as exc:
            failure_traceback = traceback.format_exc()
            result = {
                "status": "stopped_at_candidate_exception",
                "candidate_exception": f"{type(exc).__name__}: {exc}",
                "trajectory": {"status": "stopped_at_candidate_exception", "steps": []},
                "prediction": {},
                "comparison": {},
            }
        if storage_errors:
            raise storage_errors[0]

        status = str(result.get("status", "missing_status"))
        if status != "completed":
            failed_ids.append(candidate_id)
        prediction = dict(result.get("prediction", {})) if isinstance(result.get("prediction"), Mapping) else {}
        prediction["source_matched"] = False
        prediction["parameter_truth_available"] = False
        prediction["verdict_emitted"] = False
        comparison = dict(result.get("comparison", {})) if isinstance(result.get("comparison"), Mapping) else {}
        comparison["source_matched"] = False
        comparison["parameter_truth_available"] = False
        comparison["verdict_emitted"] = False
        summary = {
            "status": status,
            "purpose": PURPOSE,
            "job_id": job_id,
            "candidate_id": candidate_id,
            "candidate_role": candidate["role"],
            "seven_d_log10": candidate["seven_d_log10"],
            "seven_d_source": candidate["source"],
            "fixed_condition": {
                "cell_id": 1,
                "rpt_cycle": 100,
                "draw_index": 942,
                "base_pilot_config": contract["fixed_condition_source"]["base_pilot_config"],
                "base_pilot_config_sha256": contract["fixed_condition_source"]["base_pilot_config_sha256"],
                "conditioned_prefix_not_simulated": True,
                "eleven_d_uncertainty_propagated": False,
                "hidden_state_uncertainty_propagated": False,
                "source_identity": _fixed_source_identity(fixed_inputs),
            },
            "candidate_identity": result.get("candidate_identity", {}),
            "trajectory": (
                _compact_trajectory_with_rpt_record_counts(result.get("trajectory"))
                if aggregate_rpt_record_counts else _compact_trajectory(result.get("trajectory"))
            ),
            "accepted_records": accepted_artifacts,
            "prediction": prediction,
            "comparison": comparison,
            "candidate_exception": result.get("candidate_exception"),
            "traceback": failure_traceback,
            "source_matched": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "likelihood_defined": False,
            "dataset_ready_for_training": False,
            "contract_sha256": contract_sha256,
        }
        try:
            _write_json_atomic(case_dir / "summary.json", summary)
            _write_json_atomic(case_dir / "terminal.json", {
                "candidate_id": candidate_id,
                "status": status,
                "terminal": True,
                "accepted_record_count": len(accepted_artifacts),
            })
        except OSError as exc:
            raise StorageFailure(f"cannot write candidate {candidate_id} terminal record: {exc}") from exc
        terminal.append({
            "candidate_id": candidate_id,
            "role": candidate["role"],
            "status": status,
            "summary": f"{case_dir.name}/summary.json",
        })

    return {
        "status": "completed_with_candidate_failures" if failed_ids else "completed",
        "purpose": PURPOSE,
        "job_id": job_id,
        "config_sha256": contract_sha256,
        "candidate_count": len(candidates),
        "terminal_candidate_count": len(terminal),
        "failed_candidate_ids": failed_ids,
        "candidates": terminal,
        "budget_consumed": True,
        "source_matched": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "likelihood_defined": False,
        "training": False,
        "dataset_ready_for_training": False,
    }


def _build_fixed_inputs(
    loaded: Mapping[str, Any],
    *,
    data_root: Path | None,
    results_root: Path | None,
) -> dict[str, Any]:
    """Read only public registered RPT100/data inputs and assemble typed anchors."""
    from degradation.joule_mj1_11d_input import load_cell_1_100_cycle_11d_input
    from degradation.joule_mj1_7d_fixed_parameters import (
        PyBaMMFunctionHypothesis,
        RPT100MechanisticInitialState,
        RPT100ReservoirState,
        select_cell_1_100_cycle_11d_draw,
    )
    from degradation.joule_mj1_ageing_observation import (
        load_cell_1_7d_candidate_observations,
        load_cell_1_rpt_reference_voltages,
    )
    from degradation.joule_mj1_dryout_bridge import DryoutBoundary
    from degradation.joule_mj1_rpt import load_nominal_rpt_method_contract
    from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
    from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary

    base = loaded["base_pilot"]
    domain = loaded["accessible_domain"]
    bundle = load_cell_1_100_cycle_11d_input(data_root=data_root, results_root=results_root)
    draw = select_cell_1_100_cycle_11d_draw(bundle, 942)
    source_state = base["mechanistic_state"]
    state = RPT100MechanisticInitialState(
        **source_state["values"],
        source_status=source_state["source_status"],
        field_provenance=source_state["field_provenance"],
    )
    source_reservoir = base["reservoir_state"]
    reservoir = RPT100ReservoirState(
        **source_reservoir["values"],
        source_status=source_reservoir["source_status"],
        field_provenance=source_reservoir["field_provenance"],
    )
    seed = domain["accessible_domain_seed"]
    boundary = AccessibleDomainBoundary(
        accessible_fraction=seed["accessible_fraction"],
        dry_pore_volume_m3=seed["dry_pore_volume_m3"],
        local=DryoutBoundary.from_seed(reservoir.__dict__),
        dry_solid_increment=SolidLithiumInventory(**seed["dry_solid_increment_mol"]),
    )
    from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020

    function = PyBaMMFunctionHypothesis(
        function=graphite_volume_change_Ai2020,
        source_reference="PyBaMM 26.4.3 OKane2022 graphite_volume_change_Ai2020",
        status="source_transfer_hypothesis",
        rationale="Explicit inherited Ai2020 negative-electrode volume transfer hypothesis; not an MJ1 measurement.",
    )
    return {
        "eleven_d_draw": draw,
        "mechanistic_state": state,
        "reservoir_state": reservoir,
        "plating_state_scale_mol_m3": float(base["plating_state_scale_mol_m3"]),
        "function_overrides": {"Negative electrode volume change": function},
        "initial_boundary": boundary,
        "reference": load_cell_1_rpt_reference_voltages(data_root=data_root),
        "method_contract": load_nominal_rpt_method_contract(
            loaded["method_contract_path"]
        ),
        "observed": load_cell_1_7d_candidate_observations(data_root=data_root),
        "max_step_duration": base["solver"]["max_step_duration"],
        "var_pts": dict(base["solver"]["var_pts"]),
        "amount_tolerance_mol": float(domain["amount_tolerance_mol"]),
        "volume_tolerance_m3": float(domain["volume_tolerance_m3"]),
        "ec_partial_molar_volume_m3_mol": float(domain["ec_partial_molar_volume_m3_mol"]),
        "positive_current_candidate": True,
        "material_volume_porosity_candidate": True,
        "negative_jtot_atol_a_m2": 1e-10,
    }


def _attach_solver_factory(
    fixed_inputs: dict[str, Any], loaded: Mapping[str, Any]
) -> list[dict[str, Any]]:
    import pybamm
    from scripts.joule_mj1_7d_rpt_diagnostic import (
        _make_solver, _runtime_versions, _validate_runtime_versions,
    )

    versions = _runtime_versions()
    recipe = loaded["solver_recipe"]
    base = loaded["base_pilot"]
    _validate_runtime_versions(versions)
    effective = recipe.get("effective_solver", {})
    if not _strict_json_equal(effective.get("versions"), versions):
        raise ContractError("installed PyBaMM solver versions differ from the SHA-bound recipe")
    options = effective.get("effective_options")
    base_solver = base.get("solver", {})
    if (not isinstance(options, dict) or len(options) != 36
            or base_solver.get("kind") != "CasadiSolver"
            or base_solver.get("mode") != "safe"
            or base_solver.get("rtol") != 1e-7
            or base_solver.get("atol") != 1e-12):
        raise ContractError("SHA-bound base tolerances or 36-option IDAKLU recipe differs")
    provenance: list[dict[str, Any]] = []

    def solver_factory() -> Any:
        solver, record = _make_solver(pybamm, recipe, base, versions=versions)
        if record is None:
            raise ContractError("registered IDAKLU solver factory returned no provenance")
        if provenance and not _strict_json_equal(provenance[0], record):
            raise ContractError("IDAKLU solver factory changed effective solver provenance")
        if not provenance:
            provenance.append(record)
        return solver

    fixed_inputs["solver_factory"] = solver_factory
    return provenance


def _execute_approved_contract(
    contract: Mapping[str, Any],
    *,
    config_path: Path,
    output_dir: Path,
    data_root: Path | None,
    results_root: Path | None,
    environ: Mapping[str, str] | None = None,
) -> int:
    loaded = _validate_global_contract(contract)
    job_id = _require_slurm_scope(contract, os.environ if environ is None else environ)
    contract_hash = _sha256(config_path)
    requested = output_dir
    if requested.name not in {job_id, f"job-{job_id}"}:
        requested = requested / job_id
    prepared_output, warnings = _prepare_output(
        requested, job_id, results_root=results_root,
    )
    _write_source_manifest(
        prepared_output,
        contract,
        config_path=config_path,
        config_sha256=contract_hash,
    )
    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr, flush=True)

    fixed_inputs = _build_fixed_inputs(
        loaded, data_root=data_root, results_root=results_root,
    )
    solver_provenance = _attach_solver_factory(fixed_inputs, loaded)
    summary = _run_fixed_candidates(
        contract,
        fixed_inputs,
        prepared_output,
        contract_sha256=contract_hash,
        job_id=job_id,
        candidates=loaded["candidates"],
    )
    summary["output_directory"] = str(prepared_output)
    summary["storage_warnings"] = warnings
    summary["solver_provenance"] = solver_provenance
    _write_json_atomic(prepared_output / "summary.json", summary)
    print(json.dumps(_to_json_value(summary), indent=2, allow_nan=False), flush=True)
    return 0


def _require_rpt_batch_diagnostic_plan(
    reference: Mapping[str, Any], target: Mapping[str, Any],
) -> dict[str, Any]:
    from degradation.joule_mj1_protocol import nominal_rpt_batch_plan

    plan = nominal_rpt_batch_plan(100, reference, anchor_at_0p1c_discharge=True)
    batches = plan.get("batches")
    if not isinstance(batches, list) or len(batches) <= target["batch_index"]:
        raise ContractError("registered RPT100 plan does not contain batch9")
    batch = batches[target["batch_index"]]
    expected = {
        "rpt_cycle": 100,
        "batch_index": 9,
        "mode_c_rate": 0.5,
        "soc_index": 8,
        "nominal_soc_target_pct": 60.0,
        "kind": "pulse_point",
        "reference_id": reference.get("reference_id"),
    }
    if (not isinstance(batch, Mapping)
            or any(not _strict_json_equal(batch.get(key), value) for key, value in expected.items())
            or len(batch.get("steps", [])) != 4
            or batch["steps"][0].get("until_voltage_v")
                != target["declared_cc_cutoff_voltage_v"]):
        raise ContractError("canonical RPT100 batch9 differs from the frozen diagnostic target")
    return dict(batch)


def _require_rpt_batch_diagnostic_checkpoint(
    checkpoint: Any, source: Mapping[str, Any], amount_tolerance_mol: float,
) -> None:
    wrapper = source["checkpoint_record"]
    expected_record = wrapper["record"]
    metadata = checkpoint.source_metadata
    expected_source = source["source"]
    if (checkpoint.native_state_position != "saved_native_before_boundary_remap"
            or not isinstance(checkpoint.state_handoff_cache, Mapping)
            or not isinstance(checkpoint.provenance, Mapping)
            or not _strict_json_equal(
                _to_json_value(checkpoint.provenance),
                expected_record["forward"]["continuation_state_provenance"],
            )
            or checkpoint.provenance.get("material_volume_porosity_candidate") is not True
            or not isinstance(metadata, Mapping)
            or metadata.get("source_run") != str(Path(expected_source["job_manifest"]).parent)
            or metadata.get("source_summary") != expected_source["checkpoint_record"]
            or metadata.get("source_manifest") != expected_source["job_manifest"]
            or metadata.get("source_state") != expected_source["checkpoint_state"]
            or metadata.get("source_summary_sha256") != expected_source["checkpoint_record_sha256"]
            or metadata.get("source_manifest_sha256") != expected_source["job_manifest_sha256"]
            or metadata.get("source_state_sha256") != expected_source["checkpoint_state_sha256"]
            or metadata.get("source_case") != expected_source["case_name"]
            or metadata.get("source_cycle") != 100
            or metadata.get("source_batch_index") != 8
            or metadata.get("full_rpt_protocol_complete") is not False
            or not math.isfinite(float(checkpoint.mechanical_lam_increment_mol))
            or checkpoint.mechanical_lam_increment_mol < 0
            or not math.isfinite(float(
                expected_record.get("whole_cell_lithium_balance_residual_mol", math.nan)
            ))
            or abs(float(expected_record["whole_cell_lithium_balance_residual_mol"]))
                > amount_tolerance_mol):
        raise ContractError("loaded candidate5 batch8 checkpoint metadata differs from its JSON gate")


def _idaklu_failure_context_within_limits(context: Mapping[str, Any]) -> bool:
    raw_solution = context.get("raw_solution")
    if not isinstance(raw_solution, Mapping):
        return True
    for name, maximum in (("y", 512), ("yp", 512)):
        field = raw_solution.get(name)
        if not isinstance(field, Mapping):
            continue
        state = field.get("last_state")
        if not isinstance(state, Mapping) or "raw_scaled_values" not in state:
            continue
        values = state["raw_scaled_values"]
        if not isinstance(values, list) or len(values) > maximum:
            return False
    return True


def _run_rpt_batch_diagnostic_batch(
    *, contract: Mapping[str, Any], source: Mapping[str, Any], fixed_inputs: Mapping[str, Any],
    parameter_candidate: Any, checkpoint: Any, output_dir: Path,
) -> dict[str, Any]:
    from degradation.joule_mj1_rpt import _negative_jtot_atol_audit_matches_batch
    from degradation.joule_mj1_spatial_average import corrected_spatial_averages
    from degradation.joule_mj1_wetted_domain_forward import JouleMj1WettedDomainForward

    block = contract["rpt_batch_diagnostic"]
    target = block["target"]
    batch = _require_rpt_batch_diagnostic_plan(fixed_inputs["reference"], target)
    expected_source_batch = source["checkpoint_accepted_record"]["batch"]
    if batch["reference_id"] != expected_source_batch.get("reference_id"):
        raise ContractError("source and target batch9 reference identities differ")

    started_steps: set[tuple[Any, int, str]] = set()

    def progress(event: Mapping[str, Any]) -> None:
        if event.get("event") == "solver_step_started":
            step_index = event.get("step_index")
            phase = event.get("phase")
            cycle = event.get("forward_cycle_number")
            if type(step_index) is not int or not isinstance(phase, str) or not phase:
                raise ContractError("batch9 solver start did not report a bounded step identity")
            started_steps.add((cycle, target["batch_index"], phase))
            if len(started_steps) > target["step_count"]:
                raise ContractError("RPT batch diagnostic exceeded its four-step attempt cap")
            if step_index >= target["step_count"]:
                raise ContractError("RPT batch diagnostic observed a solver step beyond batch9")
        if event.get("event") in {
            "solver_step_started", "solver_step_ended", "pybamm_experiment_solver_error",
        }:
            _emit_progress({
                "event": "rpt_batch_diagnostic_progress",
                "rpt_cycle": 100,
                "batch_index": target["batch_index"],
                **_to_json_value(event),
            })

    failure_traceback = None
    coupled: dict[str, Any] | None = None
    runner: Any | None = None
    batch_attempted = False
    try:
        with corrected_spatial_averages():
            runner = JouleMj1WettedDomainForward(
                full_parameter_values=parameter_candidate.parameter_values,
                log10_7d_parameters=parameter_candidate.seven_d_log10_values,
                solver=fixed_inputs["solver_factory"](),
                handoff=checkpoint.handoff,
                amount_tolerance_mol=fixed_inputs["amount_tolerance_mol"],
                volume_tolerance_m3=fixed_inputs["volume_tolerance_m3"],
                max_step_duration=fixed_inputs["max_step_duration"],
                var_pts=fixed_inputs["var_pts"],
                progress_callback=progress,
                capture_idaklu_failure_context=True,
                positive_current_candidate=True,
                material_volume_porosity_candidate=True,
                negative_jtot_atol_a_m2=1e-10,
                negative_jtot_atol_allow_cv=True,
            )
            batch_attempted = True
            coupled_result = runner.run_coupled_rpt_batch(
                batch=batch,
                starting_solution=checkpoint.native_state,
                starting_state_provenance=checkpoint.provenance,
                boundary=checkpoint.boundary,
                mechanical_lam_increment_mol=checkpoint.mechanical_lam_increment_mol,
                ec_partial_molar_volume_m3_mol=fixed_inputs["ec_partial_molar_volume_m3_mol"],
            )
            if not isinstance(coupled_result, Mapping):
                raise TypeError("RPT batch diagnostic runner returned no coupled record")
            coupled = dict(coupled_result)
    except StorageFailure:
        raise
    except Exception:
        failure_traceback = traceback.format_exc()

    record: dict[str, Any] = {}
    forward: dict[str, Any] = {}
    accepted_artifact = None
    accepted = False
    status = "stopped_at_rpt_batch_exception"
    if isinstance(coupled, Mapping):
        raw_forward = coupled.get("forward")
        if isinstance(raw_forward, Mapping):
            forward = dict(raw_forward)
        returned_batch = coupled.get("batch")
        record = {
            key: _to_json_value(value)
            for key, value in coupled.items() if key != "forward"
        }
        record["batch"] = batch
        record["forward"] = {
            key: value for key, value in forward.items()
            if key not in ("continuation_solution", "final_state")
        }
        audits = getattr(runner, "negative_jtot_atol_audit", None)
        record["negative_jtot_atol_audit"] = list(audits) if isinstance(audits, list) else []
        expected_phases = [step["phase"] for step in batch["steps"]]
        step_results = forward.get("step_results")
        step_identity_matches = (
            isinstance(step_results, list)
            and len(step_results) == len(expected_phases)
            and all(
                isinstance(step, Mapping)
                and step.get("phase") == expected_phases[index]
                and step.get("event_completed") is True
                for index, step in enumerate(step_results)
            )
        )
        audit_identity_matches = (
            len(record["negative_jtot_atol_audit"]) == len(expected_phases)
            and all(
                isinstance(entry, Mapping)
                and entry.get("step_index") == index
                and entry.get("phase") == expected_phases[index]
                for index, entry in enumerate(record["negative_jtot_atol_audit"])
            )
        )
        audit_schema_matches = _negative_jtot_atol_audit_matches_batch(
            record["negative_jtot_atol_audit"], batch, 1e-10,
        )
        residual = record.get("whole_cell_lithium_balance_residual_mol")
        residual_ok = (
            isinstance(residual, (int, float)) and not isinstance(residual, bool)
            and math.isfinite(float(residual))
            and abs(float(residual)) <= fixed_inputs["amount_tolerance_mol"]
        )
        continuation_provenance = forward.get("continuation_state_provenance")
        accepted = (
            record.get("status") == "completed"
            and record.get("accepted_for_continuation") is True
            and record.get("full_rpt_protocol_complete") is False
            and isinstance(returned_batch, Mapping)
            and _strict_json_equal(_to_json_value(returned_batch), batch)
            and nested_flag(record, "boundary_update", "accepted")
            and nested_flag(record, "dryout_observables", "physical_state_valid")
            and residual_ok
            and forward.get("status") == "completed"
            and forward.get("cell_id") == 1
            and forward.get("cycle_number") == 100
            and forward.get("phase") == "rpt_protocol_batch"
            and forward.get("protocol_code") == "DMMMM"
            and forward.get("material_volume_porosity_candidate") is True
            and isinstance(continuation_provenance, Mapping)
            and continuation_provenance.get("batch_index") == target["batch_index"]
            and continuation_provenance.get("mode_c_rate") == target["mode_c_rate"]
            and continuation_provenance.get("kind") == "pulse_point"
            and continuation_provenance.get("reference_id") == batch["reference_id"]
            and continuation_provenance.get("material_volume_porosity_candidate") is True
            and continuation_provenance.get("full_rpt_protocol_complete") is False
            and continuation_provenance.get("next_m_cycle") is None
            and forward.get("completed_event_count") == 4
            and forward.get("all_named_events_completed") is True
            and step_identity_matches
            and audit_identity_matches
            and audit_schema_matches
        )
        if accepted:
            continuation = forward.get("continuation_solution")
            state = getattr(continuation, "last_state", None)
            if state is None:
                accepted = False
                record["status"] = "rpt_batch_missing_native_continuation_state"
                record["accepted_for_continuation"] = False
            else:
                accepted_artifact = _persist_accepted_step(
                    output_dir,
                    {"kind": "rpt_batch", "cycle": 100, "record": record},
                    state,
                )
        if accepted:
            status = "completed_single_rpt_batch"
        else:
            status = str(record.get("status", "rpt_batch_rejected"))
            if record.get("status") == "completed":
                status = "rpt_jtot_atol_or_acceptance_gate_rejected"
                record["status"] = status
                record["accepted_for_continuation"] = False

    failure_context = None
    solver_error_event = forward.get("solver_error_event")
    if isinstance(solver_error_event, Mapping):
        failure_context = solver_error_event.get("idaklu_failure_context")
    sidecar = None
    failure_context_sidecar_error = None
    if isinstance(failure_context, Mapping):
        if not _idaklu_failure_context_within_limits(failure_context):
            failure_context_sidecar_error = "captured y/yp sample exceeds the configured 512-entry bound"
        else:
            try:
                sidecar_path = output_dir / "idaklu_failure_context.json"
                _write_json_atomic(sidecar_path, failure_context)
                sidecar = {
                    "path": sidecar_path.name,
                    "sha256": _sha256(sidecar_path),
                    "bytes": sidecar_path.stat().st_size,
                }
            except Exception as exc:
                original = None
                if isinstance(solver_error_event, Mapping):
                    original = (
                        f"{solver_error_event.get('exception_type')}: "
                        f"{solver_error_event.get('exception_message')}\n"
                        f"{solver_error_event.get('traceback') or forward.get('failure_traceback') or ''}"
                    )
                print(
                    "Original SolverError before IDAKLU context sidecar storage failure:\n"
                    + (original or str(forward.get("failure_traceback") or "original trace unavailable")),
                    file=sys.stderr, flush=True,
                )
                raise StorageFailure(f"cannot persist bounded IDAKLU failure context: {exc}") from exc

    compact_solver_error = _compact_failure_diagnostics(solver_error_event)
    if compact_solver_error is _DROP_DIAGNOSTIC:
        compact_solver_error = None
    compact_record = _to_json_value(record) if accepted else _compact_failure_diagnostics(record)
    if compact_record is _DROP_DIAGNOSTIC:
        compact_record = None

    return {
        "status": status,
        "purpose": "cell_1_candidate_rpt_batch_diagnostic",
        "candidate_id": 5,
        "candidate_role": "explicit_prior_draw",
        "seven_d_log10": source["candidate"]["seven_d_log10"],
        "rpt_protocol_attempts": 0,
        "rpt_batch_attempts": 1 if batch_attempted else 0,
        "rpt_step_attempts": len(started_steps),
        "rpt_step_completed_count": forward.get("completed_event_count", 0),
        "m_cycle_attempts": 0,
        "accepted_rpt_batch_count": 1 if accepted else 0,
        "accepted_artifact": accepted_artifact,
        "batch": batch,
        "record": compact_record,
        "failure_traceback": (
            failure_traceback or forward.get("failure_traceback")
            or (solver_error_event.get("traceback")
                if isinstance(solver_error_event, Mapping) else None)
        ),
        "solver_error_event": compact_solver_error,
        "failure_context_sidecar": sidecar,
        "failure_context_sidecar_error": failure_context_sidecar_error,
        "source_execution_snapshot": source["source_execution_snapshot"],
        "source_checkpoint": {
            **checkpoint.source_metadata,
            "native_state_position": checkpoint.native_state_position,
            "source_state_handoff_cache": checkpoint.record.get("state_handoff_cache"),
            "loaded_state_handoff_variable_count": len(checkpoint.state_handoff_cache),
            "loaded_state_handoff_variable_names": sorted(checkpoint.state_handoff_cache),
            "full_rpt_protocol_complete": False,
            "next_m_cycle": None,
        },
        "positive_current_candidate": True,
        "material_volume_porosity_candidate": True,
        "negative_jtot_atol_a_m2": 1e-10,
        "base_atol": 1e-12,
        "source_matched": False,
        "full_rpt_protocol_complete": False,
        "next_m_cycle": None,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "likelihood_defined": False,
        "dataset_ready_for_training": False,
        "posterior_training_authorized": False,
        "retry_failed_batches": False,
        "replace_failed_batches": False,
    }


def _execute_rpt_batch_diagnostic(
    contract: Mapping[str, Any],
    *,
    config_path: Path,
    output_dir: Path,
    data_root: Path | None,
    results_root: Path | None,
    environ: Mapping[str, str] | None = None,
) -> int:
    block = _rpt_batch_diagnostic_execution_gate(contract)
    source = preflight_rpt_batch_diagnostic_sources(contract)
    loaded = source["loaded_contract_inputs"]
    job_id = _require_slurm_scope(
        {"resource_scope": block["resource_scope"]},
        os.environ if environ is None else environ,
    )
    requested = output_dir
    if requested.name not in {job_id, f"job-{job_id}"}:
        requested = requested / job_id
    readme = (
        "# Candidate 5 RPT100 batch diagnostic\n\n"
        "This single-batch diagnostic loads the accepted candidate 5 RPT100 batch 8 "
        "checkpoint and attempts canonical RPT100 batch 9 once. It is a checkpoint "
        "continuation, not a fresh full-window RPT run. The result does not complete "
        "the RPT protocol or release an M cycle; source matching and training readiness "
        "remain false.\n"
    )
    prepared_output, warnings = _prepare_output(
        requested, job_id, results_root=results_root, readme_text=readme,
    )
    _write_source_manifest(
        prepared_output, contract,
        config_path=config_path,
        config_sha256=_sha256(config_path),
    )
    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr, flush=True)
    try:
        fixed_inputs = _build_fixed_inputs(
            loaded, data_root=data_root, results_root=results_root,
        )
        _require_rpt_batch_diagnostic_fixed_identity(fixed_inputs, source)

        from degradation.joule_mj1_checkpoint import load_coupled_checkpoint

        src = source["source"]
        checkpoint = load_coupled_checkpoint(
            project_root=PROJECT_ROOT,
            source_run=str(Path(src["job_manifest"]).parent),
            source_summary=src["checkpoint_record"],
            source_manifest=src["job_manifest"],
            source_state=src["checkpoint_state"],
            source_summary_sha256=src["checkpoint_record_sha256"],
            source_manifest_sha256=src["job_manifest_sha256"],
            source_state_sha256=src["checkpoint_state_sha256"],
            case_name=src["case_name"],
            completed_cycle=100,
            batch_index=src["accepted_batch_index"],
            amount_tolerance_mol=fixed_inputs["amount_tolerance_mol"],
        )
        _require_rpt_batch_diagnostic_checkpoint(
            checkpoint, source, fixed_inputs["amount_tolerance_mol"],
        )

        from degradation.joule_mj1_7d_fixed_parameters import (
            build_joule_mj1_7d_fixed_parameter_candidate,
        )
        parameter_candidate = build_joule_mj1_7d_fixed_parameter_candidate(
            eleven_d_draw=fixed_inputs["eleven_d_draw"],
            mechanistic_state=fixed_inputs["mechanistic_state"],
            reservoir_state=fixed_inputs["reservoir_state"],
            seven_d_log10_values=source["candidate"]["seven_d_log10"],
            seven_d_role=source["candidate"]["role"],
            plating_state_scale_mol_m3=fixed_inputs["plating_state_scale_mol_m3"],
            function_overrides=fixed_inputs["function_overrides"],
        )
        if (not parameter_candidate.parameter_keys_complete_for_audited_dfn
                or parameter_candidate.draw_index != 942
                or parameter_candidate.seven_d_role != "explicit_prior_draw"
                or not _strict_json_equal(
                    list(parameter_candidate.seven_d_log10_values),
                    source["candidate"]["seven_d_log10"],
                )):
            raise ContractError("assembled candidate5 parameters differ from the registered draw")
        solver_provenance = _attach_solver_factory(fixed_inputs, loaded)

        result = _run_rpt_batch_diagnostic_batch(
            contract=contract,
            source=source,
            fixed_inputs=fixed_inputs,
            parameter_candidate=parameter_candidate,
            checkpoint=checkpoint,
            output_dir=prepared_output,
        )
        result["job_id"] = job_id
        result["config_sha256"] = _sha256(config_path)
        result["solver_provenance"] = solver_provenance
        result["output_directory"] = str(prepared_output)
        result["storage_warnings"] = warnings
        _write_json_atomic(prepared_output / "summary.json", result)
        _write_json_atomic(prepared_output / "terminal.json", {
            "candidate_id": 5,
            "status": result["status"],
            "terminal": True,
            "rpt_batch_attempts": result["rpt_batch_attempts"],
            "rpt_step_attempts": result["rpt_step_attempts"],
            "m_cycle_attempts": result["m_cycle_attempts"],
            "accepted_rpt_batch_count": result["accepted_rpt_batch_count"],
        })
        print(json.dumps(_to_json_value(result), indent=2, allow_nan=False), flush=True)
        return 0 if result["accepted_rpt_batch_count"] == 1 else 1
    except Exception:
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        raise


def _execute_candidate_trajectory_verification(
    contract: Mapping[str, Any], *, config_path: Path, output_dir: Path,
    data_root: Path | None, results_root: Path | None,
    environ: Mapping[str, str] | None = None,
) -> int:
    block = _candidate_trajectory_verification_execution_gate(contract)
    source = preflight_candidate_trajectory_verification_sources(contract, block=block)
    loaded = source["loaded_contract_inputs"]
    job_id = _require_slurm_scope(
        {"resource_scope": block["resource_scope"]},
        os.environ if environ is None else environ,
    )
    requested = output_dir if output_dir.name in {job_id, f"job-{job_id}"} else output_dir / job_id
    readme = (
        "# Candidate 5 full trajectory verification\n\n"
        "This run restarts candidate 5 from the original cell-1 RPT100 draw-942 anchor, "
        "reassembles its phi-dependent inventory, and uses the existing 100-500 trajectory "
        "runner. The accepted 40305 RPT100 batch9 is qualification evidence only; its "
        "native state is not consumed. This run contains one candidate ID and does not "
        "authorize training or claim source matching.\n"
    )
    prepared, warnings = _prepare_output(
        requested, job_id, results_root=results_root, readme_text=readme,
    )
    contract_sha = _sha256(config_path)
    _write_source_manifest(prepared, contract, config_path=config_path, config_sha256=contract_sha)
    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr, flush=True)

    try:
        fixed_inputs = _build_fixed_inputs(loaded, data_root=data_root, results_root=results_root)
        draw = fixed_inputs["eleven_d_draw"]
        candidate = source["candidate"]
        if (draw.cell_id != 1 or draw.rpt_cycle != 100 or draw.draw_index != 942
                or candidate["candidate_id"] != 5 or candidate["role"] != "explicit_prior_draw"
                or not _strict_json_equal(candidate["seven_d_log10"], loaded["candidates"][5]["seven_d_log10"])
                or fixed_inputs["positive_current_candidate"] is not True
                or fixed_inputs["material_volume_porosity_candidate"] is not True
                or fixed_inputs["negative_jtot_atol_a_m2"] != 1e-10):
            raise ContractError("candidate5 restart anchor or fixed candidate identity differs")
        solver_provenance = _attach_solver_factory(fixed_inputs, loaded)
        result = _run_fixed_candidates(
            contract, fixed_inputs, prepared, contract_sha256=contract_sha,
            job_id=job_id, candidates=[candidate], aggregate_rpt_record_counts=True,
        )
        if (result.get("candidate_count") != 1 or result.get("terminal_candidate_count") != 1
                or len(result.get("candidates", [])) != 1
                or result["candidates"][0].get("candidate_id") != 5):
            raise ContractError("trajectory verification runner did not preserve the single-ID scope")
        candidate_summary_path = prepared / "candidate_05" / "summary.json"
        candidate_summary = _read_json(candidate_summary_path, "candidate5 trajectory summary")
        trajectory = candidate_summary.get("trajectory", {})
        observed_counts = {
            "m_cycles": trajectory.get("accepted_m_cycle_count"),
            "rpt_cycles": trajectory.get("completed_rpt_cycle_count"),
            "rpt_batches": trajectory.get("accepted_rpt_batch_count"),
            "rpt_steps": trajectory.get("completed_rpt_step_count"),
            "accepted_artifact_records": len(candidate_summary.get("accepted_records", [])),
        }
        complete = (
            candidate_summary.get("status") == "completed"
            and trajectory.get("full_cell_1_trajectory_complete") is True
            and trajectory.get("completed_through_cycle") == 500
            and trajectory.get("attempted_m_cycle_count") == 400
            and observed_counts == {
                "m_cycles": 400, "rpt_cycles": 5, "rpt_batches": 172,
                "rpt_steps": 650, "accepted_artifact_records": 572,
            }
        )
        result["status"] = "completed" if complete else "candidate_trajectory_incomplete"
        result["candidate_trajectory_verification"] = {
            "candidate_id": 5, "restart_from_original_rpt100_anchor": True,
            "reused_40305_native_state": False,
            "source_40305": {
                "source_manifest_sha256": block["source"]["source_manifest_sha256"],
                "source_summary_sha256": block["source"]["source_summary_sha256"],
                "source_terminal_sha256": block["source"]["source_terminal_sha256"],
                "accepted_batch9_four_events": True,
            },
            "expected_counts": {"candidate_count": 1, "m_cycles": 400, "rpt_cycles": 5,
                                "rpt_batches": 172, "rpt_steps": 650},
            "observed_counts": observed_counts,
            "full_candidate_trajectory_complete": complete,
        }
        result.update(
            config_sha256=contract_sha, output_directory=str(prepared),
            storage_warnings=warnings, solver_provenance=solver_provenance,
            training_authorized=False,
        )
        _write_json_atomic(prepared / "summary.json", result)
        _write_json_atomic(prepared / "terminal.json", {
            "candidate_count": 1, "candidate_ids": [5], "status": result["status"],
            "terminal": True, "full_candidate_trajectory_complete": complete,
            **observed_counts,
        })
        print(json.dumps(_to_json_value(result), indent=2, allow_nan=False), flush=True)
        return 0 if complete else 1
    except Exception:
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/joule_mj1_7d_simulation.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--results-root", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--rpt-batch-diagnostic", action="store_true")
    modes.add_argument("--candidate-trajectory-verification", action="store_true")
    modes.add_argument("--ic-step-context", action="store_true")
    args = parser.parse_args(argv)

    # The disabled authority is checked before resolving or touching output and
    # before importing any model-facing package.
    try:
        contract = _read_json(args.config, "simulation config")
        if not isinstance(contract, dict):
            raise ContractError("simulation config must be a JSON object")
        if args.ic_step_context:
            _ic_step_context_execution_gate(contract)
            return _execute_ic_step_context(
                contract,
                config_path=args.config.resolve(),
                output_dir=args.output_dir,
                data_root=args.data_root,
                results_root=args.results_root,
            )
        if args.rpt_batch_diagnostic:
            _rpt_batch_diagnostic_execution_gate(contract)
            return _execute_rpt_batch_diagnostic(
                contract,
                config_path=args.config.resolve(),
                output_dir=args.output_dir,
                data_root=args.data_root,
                results_root=args.results_root,
            )
        if args.candidate_trajectory_verification:
            return _execute_candidate_trajectory_verification(
                contract,
                config_path=args.config.resolve(),
                output_dir=args.output_dir,
                data_root=args.data_root,
                results_root=args.results_root,
            )
        if contract.get("execution_approved") is not True:
            raise ContractError("execution_approved is false; no input, model, or output was accessed")
        return _execute_approved_contract(
            contract,
            config_path=args.config.resolve(),
            output_dir=args.output_dir,
            data_root=args.data_root,
            results_root=args.results_root,
        )
    except (ContractError, StorageFailure, OSError, ValueError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
