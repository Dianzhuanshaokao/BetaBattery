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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
from project_paths import data_root as _data_root, results_root as _results_root, lab_root as _lab_root
LAB_SIMULATION_ROOT = _lab_root()
MINIMUM_FREE_BYTES = 5 * 1024**3
PURPOSE = "joule_mj1_7d_conditional_candidate_simulation"
_NATIVE_KEYS = frozenset({
    "continuation_solution", "final_state", "final_boundary", "final_handoff",
    "native_state", "starting_solution", "parameter_values",
})
_REQUIRED_SOURCE_CODE = frozenset({
    "scripts/joule_mj1_7d_simulate.py",
    "src/calibration/joule_mj1_7d_solver_recipe.py",
    "scripts/joule_mj1_7d_acceptance.py",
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
            or fixed.get("base_pilot_config") != "configs/internal/joule_mj1_7d_plating_scale_0p00001.json"):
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
    if LAB_SIMULATION_ROOT is None:
        is_lab = False
    else:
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
        from scripts.joule_mj1_7d_acceptance import save_to_rpt200_acceptance
        record = event.get("record")
        if not isinstance(record, dict):
            raise TypeError("accepted trajectory callback has no mutable record")
        forward = record.get("forward")
        if not isinstance(forward, dict):
            raise TypeError("accepted trajectory callback has no compact forward record")
        solved = dict(forward)
        solved["continuation_solution"] = state
        return save_to_rpt200_acceptance(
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
    from calibration.joule_mj1_7d_solver_recipe import (
        make_solver, runtime_versions, validate_runtime_versions,
    )

    versions = runtime_versions()
    recipe = loaded["solver_recipe"]
    base = loaded["base_pilot"]
    validate_runtime_versions(versions)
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
        solver, record = make_solver(pybamm, recipe, base, versions=versions)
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














def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/joule_mj1_7d_simulation.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=_data_root())
    parser.add_argument("--results-root", type=Path, default=_results_root())
    parser.add_argument("--lab-root", type=Path)
    args = parser.parse_args(argv)
    if args.lab_root is not None:
        global LAB_SIMULATION_ROOT
        LAB_SIMULATION_ROOT = args.lab_root.expanduser().resolve()

    # The disabled authority is checked before resolving or touching output and
    # before importing any model-facing package.
    try:
        contract = _read_json(args.config, "simulation config")
        if not isinstance(contract, dict):
            raise ContractError("simulation config must be a JSON object")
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
