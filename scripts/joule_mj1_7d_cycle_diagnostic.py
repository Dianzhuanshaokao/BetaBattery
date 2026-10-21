"""Run two fixed M152 coupled solver diagnostics from the accepted M151 state."""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import json
import os
from pathlib import Path
import traceback

import cloudpickle
import numpy as np

from degradation.joule_mj1_dryout_bridge import DryoutBoundary
from degradation.li2025_7d_parameters import PARAMETER_ORDER, load_li2025_7d_prior
from degradation.joule_mj1_state_transfer import cache_physical_state
from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary
from degradation.joule_mj1_wetted_domain_forward import (
    JouleMj1WettedDomainForward,
    WettedDomainHandoff,
)
from degradation.joule_mj1_spatial_average import corrected_spatial_averages
from scripts.joule_mj1_7d_pilot import _candidate, _record, _sha256
from scripts.joule_mj1_7d_response import (
    _path_from_contract,
    _publish,
    _save_accepted_response_state,
)


SOURCE_BASE_CONFIG = "configs/joule_mj1_7d_plating_scale_0p00001.json"
SOURCE_DOMAIN_CONTRACT = "configs/joule_mj1_7d_wetted_domain_pilot.json"
SOURCE_TRAJECTORY_CONTRACT = "configs/joule_mj1_7d_bounded_trajectory.json"
PRIOR_CONFIG = "configs/mj1_li2025_7d_informative_prior.json"
CASE_PLAN = (
    {"name": "original_solver", "max_step_decrease_count": 5},
    {"name": "extended_backtracking", "max_step_decrease_count": 10},
)


def _load_prior_contract() -> tuple[tuple[float, ...], str]:
    prior_path = _project_path(PRIOR_CONFIG)
    specs = load_li2025_7d_prior(prior_path)
    if tuple(spec.name for spec in specs) != PARAMETER_ORDER:
        raise ValueError("registered 7D prior parameter order differs")
    return tuple(float(spec.mode) for spec in specs), _sha256(prior_path)


def _validate_contract(config: dict) -> None:
    """Reject unapproved or broadened contracts before touching saved state."""
    if config.get("execution_approved") is not True:
        raise ValueError("cycle diagnostic execution_approved must be true")
    if "budget_consumed" in config and config["budget_consumed"] is not False:
        raise ValueError("cycle diagnostic budget is consumed")
    if config.get("purpose") != "cell_1_coupled_cycle_solver_diagnostic":
        raise ValueError("cycle diagnostic purpose differs")
    expected = {
        "source_completed_cycle": 151,
        "cycle_number": 152,
        "case_name": "base",
        "case_design": ["original_solver", "extended_backtracking"],
        "case_max_step_decrease_count": [5, 10],
        "spatial_average_backend": "upstream_5813_backport_for_26.4.3",
        "maximum_m_cycle_attempts": 2,
        "maximum_rpt_discharge_attempts": 0,
        "replace_failed_candidates": False,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"cycle diagnostic contract differs: {key}")
    for key in (
        "source_run", "source_summary", "source_manifest", "source_state",
        "base_pilot_config", "accessible_domain_contract",
    ):
        if not isinstance(config.get(key), str) or not config[key]:
            raise ValueError(f"cycle diagnostic requires {key}")
    for key in (
        "source_summary_sha256", "source_manifest_sha256", "source_state_sha256",
        "base_pilot_config_sha256", "accessible_domain_contract_sha256",
    ):
        value = config.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
            raise ValueError(f"cycle diagnostic requires lowercase SHA-256 in {key}")


def _project_path(relative: str) -> Path:
    return _path_from_contract(relative)


def _load_source_files(config: dict) -> tuple[dict, dict, dict, dict, Path]:
    """Hash-check all explicit inputs before constructing a candidate or unpickling."""
    source_run = _project_path(config["source_run"])
    source_summary_path = _project_path(config["source_summary"])
    source_manifest_path = _project_path(config["source_manifest"])
    source_state_path = _project_path(config["source_state"])
    for path in (source_summary_path, source_manifest_path, source_state_path):
        if not path.is_relative_to(source_run):
            raise ValueError("source summary, manifest, and state must stay inside source_run")
    base_path = _project_path(config["base_pilot_config"])
    domain_path = _project_path(config["accessible_domain_contract"])
    expected_sha = {
        source_summary_path: config["source_summary_sha256"],
        source_manifest_path: config["source_manifest_sha256"],
        source_state_path: config["source_state_sha256"],
        base_path: config["base_pilot_config_sha256"],
        domain_path: config["accessible_domain_contract_sha256"],
    }
    for path, digest in expected_sha.items():
        if _sha256(path) != digest:
            raise ValueError(f"cycle diagnostic input SHA differs: {path}")

    summary = json.loads(source_summary_path.read_text(encoding="utf-8"))
    manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    base_config = json.loads(base_path.read_text(encoding="utf-8"))
    domain = json.loads(domain_path.read_text(encoding="utf-8"))
    return summary, manifest, base_config, domain, source_state_path


def _validate_source_records(
    config: dict, summary: dict, manifest: dict,
    prior_mode: tuple[float, ...], prior_sha256: str,
) -> dict:
    """Return only the fully accepted M151 record; reject failed M152 as a source."""
    if summary.get("status") != "all_fixed_attempts_terminal":
        raise ValueError("source trajectory must be terminal")
    if summary.get("purpose") != "cell_1_coupled_domain_bounded_trajectory":
        raise ValueError("source trajectory purpose differs")
    if summary.get("parameter_truth_available") is not False or summary.get(
        "posterior_or_identifiability_verdict_emitted"
    ) is not False:
        raise ValueError("source trajectory must remain diagnostic without a truth verdict")
    if summary.get("base_config_sha256") != config["base_pilot_config_sha256"]:
        raise ValueError("source trajectory base configuration SHA differs")
    if summary.get("accessible_domain_contract_sha256") != config["accessible_domain_contract_sha256"]:
        raise ValueError("source trajectory accessible-domain contract SHA differs")
    if summary.get("response_config_sha256") != manifest.get("source_sha256", {}).get(
        SOURCE_TRAJECTORY_CONTRACT
    ):
        raise ValueError("source trajectory config provenance differs from its manifest")
    if manifest.get("slurm_job_id") != 38705:
        raise ValueError("source manifest is not the terminal 38705 run")
    source_hashes = manifest.get("source_sha256", {})
    if (
        summary.get("prior_sha256") != prior_sha256
        or source_hashes.get(PRIOR_CONFIG) != prior_sha256
    ):
        raise ValueError("current 7D prior SHA differs from the source run manifest")
    if source_hashes.get(SOURCE_BASE_CONFIG) != config["base_pilot_config_sha256"]:
        raise ValueError("source manifest base configuration SHA differs")
    if source_hashes.get(SOURCE_DOMAIN_CONTRACT) != config["accessible_domain_contract_sha256"]:
        raise ValueError("source manifest accessible-domain contract SHA differs")

    attempts = summary.get("attempts")
    if not isinstance(attempts, list) or len(attempts) != 1:
        raise ValueError("source trajectory must contain its single fixed base attempt")
    attempt = attempts[0]
    if attempt.get("case_index") != 0 or attempt.get("case") != "base":
        raise ValueError("source trajectory base attempt identity differs")
    cycles = attempt.get("cycles")
    if not isinstance(cycles, list):
        raise ValueError("source trajectory cycle records are missing")
    selected = [entry for entry in cycles if entry.get("cycle_number") == 151]
    failed_152 = [entry for entry in cycles if entry.get("cycle_number") == 152]
    if len(selected) != 1 or len(failed_152) != 1:
        raise ValueError("source trajectory must contain one M151 anchor and one terminal M152 attempt")
    cycle = selected[0]
    if cycle.get("status") != "completed" or cycle.get("accepted_for_continuation") is not True:
        raise ValueError("M151 source cycle is not accepted")
    if cycle.get("dryout_observables", {}).get("physical_state_valid") is not True:
        raise ValueError("M151 physical-state validation did not pass")
    forward = cycle.get("forward", {})
    if (
        forward.get("status") != "completed"
        or forward.get("cycle_number") != 151
        or forward.get("protocol_code") != "M"
        or forward.get("completed_event_count") != 6
        or forward.get("all_named_events_completed") is not True
        or [step.get("phase") for step in forward.get("step_results", [])] != [
            "CC1", "CV1", "CC2", "CV2", "discharge_CC", "discharge_CV",
        ]
        or any(step.get("event_completed") is not True for step in forward.get("step_results", []))
    ):
        raise ValueError("M151 forward event evidence is incomplete")
    provenance = forward.get("continuation_state_provenance", {})
    if provenance != {
        "cell_id": 1,
        "completed_cycle": 151,
        "completed_event": "m_cycle_complete",
        "protocol_code": "M",
        "state_kind": "pybamm_solution",
        "source": "joule_mj1_7d_forward.run_m_cycle",
    }:
        raise ValueError("M151 step provenance differs")
    boundary_update = cycle.get("boundary_update", {})
    if boundary_update.get("accepted") is not True or not isinstance(boundary_update.get("state"), dict):
        raise ValueError("M151 accepted boundary update is missing")
    if not isinstance(boundary_update.get("solid_transfer", {}).get("wetted"), dict):
        raise ValueError("M151 accepted wetted solid inventory is missing")
    if cycle.get("mechanical_lam_increment_mol") is None:
        raise ValueError("M151 cumulative mechanical LAM is missing")
    state = cycle.get("continuation_state", {})
    if (
        state.get("sha256") != config["source_state_sha256"]
        or state.get("round_trip_verified") is not True
        or state.get("serialization") != "cloudpickle_trusted_local_pybamm_last_state"
        or state.get("state_position") != "completed_dfn_cycle_before_accepted_boundary_remap"
    ):
        raise ValueError("M151 native state provenance or round-trip verification differs")
    if cycle.get("state_handoff_cache", {}).get("scientific_state_modified") is not False:
        raise ValueError("M151 native-state cache does not preserve the scientific state")

    failed = failed_152[0]
    failed_forward = failed.get("forward", {})
    if (
        failed.get("accepted_for_continuation") is not False
        or failed_forward.get("status") != "failed"
        or failed_forward.get("continuation_state_provenance") is not None
        or failed.get("continuation_state") is not None
    ):
        raise ValueError("source M152 failure must not provide a continuation state")
    if any(entry.get("cycle_number", 0) > 152 for entry in cycles):
        raise ValueError("source trajectory extends past M152")
    attempt_input = attempt.get("input", {})
    if (
        attempt.get("seven_d_log10") != list(prior_mode)
        or attempt_input.get("draw_index") != 942
        or attempt_input.get("seven_d_role") != "feasibility_seed"
        or not attempt_input.get("posterior_sha256")
        or not attempt_input.get("observation_sha256")
    ):
        raise ValueError("source attempt candidate provenance differs")
    return {"attempt": attempt, "cycle": cycle, "state": state}


def _validate_domain_contract(
    config: dict, base_config: dict, domain: dict, prior_mode: tuple[float, ...],
) -> None:
    if (
        base_config.get("purpose") != "single_candidate_rpt100_to_m101_solver_feasibility_only"
        or base_config.get("draw_index") != 942
        or base_config.get("seven_d_role") != "feasibility_seed"
        or base_config.get("seven_d_log10") != list(prior_mode)
    ):
        raise ValueError("base candidate input differs from the frozen source attempt")
    if (
        domain.get("purpose") != "cell_1_accessible_domain_two_cycle_feasibility"
        or domain.get("cycles") != [101, 102]
        or domain.get("base_pilot_config") != config["base_pilot_config"]
        or domain.get("base_pilot_config_sha256") != config["base_pilot_config_sha256"]
    ):
        raise ValueError("accessible-domain contract identity differs")


def _validate_candidate(
    candidate, bundle, base_config: dict, source_attempt: dict, prior_mode: tuple[float, ...],
) -> None:
    source = source_attempt["input"]
    if (
        candidate.draw_index != source["draw_index"]
        or bundle.get("posterior_sha256") != source["posterior_sha256"]
        or bundle.get("observation_sha256") != source["observation_sha256"]
        or candidate.seven_d_role != source["seven_d_role"]
        or tuple(candidate.seven_d_log10_values) != prior_mode
        or tuple(base_config["seven_d_log10"]) != prior_mode
        or source_attempt["seven_d_log10"] != list(candidate.seven_d_log10_values)
    ):
        raise ValueError("candidate draw, posterior, observation, or 7D vector differs from source attempt")


def _rebuild_boundary_and_handoff(cycle: dict) -> tuple[AccessibleDomainBoundary, WettedDomainHandoff]:
    transition = cycle["boundary_update"]
    state = transition["state"]
    local = DryoutBoundary(**state["local"])
    boundary = AccessibleDomainBoundary(
        state["accessible_fraction"],
        state["dry_pore_volume_m3"],
        local,
        SolidLithiumInventory(**state["dry_solid_increment"]),
    )
    handoff = WettedDomainHandoff(
        transition["diagnostics"]["old_accessible_fraction"],
        boundary.accessible_fraction,
        transition["source_dfn_end_liquid_lithium_mol"],
        transition["target_mixed_liquid_lithium_mol"],
        boundary.local.pore_volume_m3,
        SolidLithiumInventory(**transition["solid_transfer"]["wetted"]),
    )
    return boundary, handoff


def _run_fixed_cases(summary: dict, run_case, *, publish) -> int:
    """Journal and execute each registered case once, continuing after failures."""
    for index, case in enumerate(CASE_PLAN):
        attempt = {
            "case_index": index,
            "case": case["name"],
            "cycle_number": 152,
            "max_step_decrease_count": case["max_step_decrease_count"],
            "status": "running",
        }
        summary["attempts"].append(attempt)
        publish()
        try:
            result = run_case(case, attempt)
            attempt.update(result)
        except Exception as exc:
            attempt["status"] = "failed"
            attempt["exception"] = f"{type(exc).__name__}: {exc}"
            attempt["traceback"] = traceback.format_exc()
        publish()
    errors = sum("exception" in attempt for attempt in summary["attempts"])
    summary["terminal_attempt_count"] = len(summary["attempts"])
    summary["execution_error_attempt_count"] = errors
    summary["status"] = (
        "fixed_cases_terminal_with_execution_errors" if errors else "all_fixed_cases_terminal"
    )
    return 1 if errors else 0


def _record_cycle_before_checkpoint(
    solved, cycle_record: dict, attempt: dict, output_dir: Path, name: str,
) -> None:
    """Journal the complete numerical cycle before attempting accepted-state I/O."""
    attempt["cycle"] = cycle_record
    attempt["status"] = cycle_record.get("status", "failed")
    attempt["accepted_for_continuation"] = cycle_record.get("accepted_for_continuation") is True
    if attempt["accepted_for_continuation"]:
        if (
            cycle_record.get("status") != "completed"
            or cycle_record.get("boundary_update", {}).get("accepted") is not True
        ):
            raise ValueError("M152 continuation state cannot be saved before full coupled acceptance")
        _save_accepted_response_state(solved, cycle_record, output_dir, name)


def _check_output_is_new(output_dir: Path) -> None:
    forbidden = [
        output_dir / "summary.json",
        output_dir / "trajectories.npz",
        output_dir / ".summary.json.pending",
        output_dir / ".trajectories.pending",
        *output_dir.glob("*_state.pkl"),
    ]
    existing = [path for path in forbidden if path.exists()]
    if existing:
        raise FileExistsError(f"cycle diagnostic output already exists: {existing[0]}")


def _execute_approved(config: dict, output_dir: Path) -> int:
    summary_path = output_dir / "summary.json"
    source_summary, source_manifest, base_config, domain, source_state_path = _load_source_files(config)
    prior_mode, prior_sha256 = _load_prior_contract()
    source_anchor = _validate_source_records(
        config, source_summary, source_manifest, prior_mode, prior_sha256,
    )
    _validate_domain_contract(config, base_config, domain, prior_mode)
    selected_state_path = _project_path(str(Path(config["source_run"]) / source_anchor["state"]["path"]))
    if selected_state_path != source_state_path:
        raise ValueError("explicit source_state path differs from the accepted M151 record")

    summary = {
        "status": "in_progress",
        "purpose": config["purpose"],
        "source_summary_sha256": config["source_summary_sha256"],
        "source_manifest_sha256": config["source_manifest_sha256"],
        "source_state_sha256": config["source_state_sha256"],
        "base_pilot_config_sha256": config["base_pilot_config_sha256"],
        "accessible_domain_contract_sha256": config["accessible_domain_contract_sha256"],
        "prior_config": PRIOR_CONFIG,
        "prior_sha256": prior_sha256,
        "source_completed_cycle": 151,
        "cycle_number": 152,
        "case_name": "base",
        "case_design": [
            {
                "name": case["name"],
                "solver_parameter": "CasadiSolver.max_step_decrease_count",
                "max_step_decrease_count": case["max_step_decrease_count"],
            }
            for case in CASE_PLAN
        ],
        "only_solver_difference": "CasadiSolver.max_step_decrease_count: 5 versus 10",
        "other_solver_or_model_settings_changed": False,
        "maximum_rpt_discharge_attempts": 0,
        "maximum_m_cycle_attempts": 2,
        "replace_failed_candidates": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "posterior_or_identifiability_verdict_emitted": False,
        "case_selection_by_real_curve_residual": False,
        "case_comparison_role": "solver_diagnostics_only_not_fit_or_selection",
        "source_paths": {
            "source_run": config["source_run"],
            "source_summary": config["source_summary"],
            "source_manifest": config["source_manifest"],
            "source_state": config["source_state"],
            "base_pilot_config": config["base_pilot_config"],
            "accessible_domain_contract": config["accessible_domain_contract"],
        },
        "source_run_git_head": source_manifest.get("git_head"),
        "attempts": [],
    }
    _publish(summary_path, summary)

    def run_case(case: dict, attempt: dict) -> dict:
        candidate, template, bundle = _candidate(base_config, None, None)
        _validate_candidate(
            candidate, bundle, base_config, source_anchor["attempt"], prior_mode,
        )
        attempt["candidate_identity"] = {
            "draw_index": candidate.draw_index,
            "posterior_sha256": bundle["posterior_sha256"],
            "observation_sha256": bundle["observation_sha256"],
            "seven_d_log10": list(candidate.seven_d_log10_values),
            "seven_d_role": candidate.seven_d_role,
            "pybamm_version": candidate.pybamm_version,
        }
        if _sha256(source_state_path) != config["source_state_sha256"]:
            raise ValueError("M151 native state SHA changed before restore")
        starting_solution = cloudpickle.loads(source_state_path.read_bytes())
        state_cache = cache_physical_state(starting_solution)
        boundary, handoff = _rebuild_boundary_and_handoff(source_anchor["cycle"])

        import pybamm

        solver = pybamm.CasadiSolver(
            mode="safe",
            rtol=float(base_config["solver"]["rtol"]),
            atol=float(base_config["solver"]["atol"]),
            max_step_decrease_count=case["max_step_decrease_count"],
        )
        forward = JouleMj1WettedDomainForward(
            full_parameter_values=candidate.parameter_values,
            log10_7d_parameters=base_config["seven_d_log10"],
            handoff=handoff,
            solver=solver,
            amount_tolerance_mol=domain["amount_tolerance_mol"],
            volume_tolerance_m3=domain["volume_tolerance_m3"],
            max_step_duration=template.max_step_duration,
            var_pts=template.var_pts,
        )
        attempt["source_start"] = {
            "cycle_number": 151,
            "native_state_sha256": config["source_state_sha256"],
            "state_position": source_anchor["state"]["state_position"],
            "state_handoff_cache": state_cache,
            "boundary_accessible_fraction": boundary.accessible_fraction,
            "mechanical_lam_increment_mol": source_anchor["cycle"]["mechanical_lam_increment_mol"],
        }
        coupled = forward.run_coupled_m_cycle(
            cycle_number=152,
            starting_solution=starting_solution,
            starting_state_provenance=dict(
                source_anchor["cycle"]["forward"]["continuation_state_provenance"]
            ),
            boundary=boundary,
            mechanical_lam_increment_mol=source_anchor["cycle"]["mechanical_lam_increment_mol"],
            ec_partial_molar_volume_m3_mol=domain["ec_partial_molar_volume_m3_mol"],
        )
        solved = coupled.pop("forward")
        boundary_update = coupled.pop("boundary_update", None)
        cycle_record = dict(coupled)
        if boundary_update is not None:
            cycle_record["boundary_update"] = asdict(boundary_update) if is_dataclass(
                boundary_update
            ) else boundary_update
        cycle_record["forward"] = _record(
            solved, f"{case['name']}_m152", attempt.setdefault("_arrays", {}),
        )
        attempt["solver_metadata"] = {
            "kind": "CasadiSolver",
            "mode": "safe",
            "rtol": float(base_config["solver"]["rtol"]),
            "atol": float(base_config["solver"]["atol"]),
            "max_step_decrease_count": case["max_step_decrease_count"],
        }
        _record_cycle_before_checkpoint(
            solved, cycle_record, attempt, output_dir, f"{case['name']}_m152",
        )
        return {
            "status": attempt["status"],
            "accepted_for_continuation": attempt["accepted_for_continuation"],
            "solver_metadata": attempt["solver_metadata"],
        }

    arrays: dict[str, np.ndarray] = {}

    def run_case_with_arrays(case: dict, attempt: dict) -> dict:
        try:
            return run_case(case, attempt)
        finally:
            attempt_arrays = attempt.pop("_arrays", None)
            if attempt_arrays:
                arrays.update(attempt_arrays)

    def publish_progress() -> None:
        _publish(summary_path, summary)

    try:
        with corrected_spatial_averages():
            exit_code = _run_fixed_cases(summary, run_case_with_arrays, publish=publish_progress)
    except Exception as exc:
        summary["execution_error"] = f"{type(exc).__name__}: {exc}"
        summary["execution_error_traceback"] = traceback.format_exc()
        summary["execution_error_attempt_count"] = summary.get("execution_error_attempt_count", 0) + 1
        summary["terminal_attempt_count"] = len(summary["attempts"])
        summary["status"] = "fixed_cases_terminal_with_execution_errors"
        _publish(summary_path, summary)
        return 1
    if arrays:
        pending = output_dir / ".trajectories.pending"
        with pending.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(pending, output_dir / "trajectories.npz")
        summary["trajectories_sha256"] = _sha256(output_dir / "trajectories.npz")
    _publish(summary_path, summary)
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    _validate_contract(config)
    output_dir = args.output_dir.resolve()
    if not output_dir.is_dir():
        raise FileNotFoundError(f"output directory and README must exist: {output_dir}")
    _check_output_is_new(output_dir)
    return _execute_approved(config, output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
