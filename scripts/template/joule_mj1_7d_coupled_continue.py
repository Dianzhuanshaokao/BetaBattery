"""Continue the accepted cell-1 M152 state through the fixed M153--M199 range."""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import json
import os
from pathlib import Path
import traceback
from typing import Any

import numpy as np

from degradation.joule_mj1_checkpoint import (
    load_coupled_checkpoint,
    rebuild_boundary_and_handoff,
)
from degradation.joule_mj1_spatial_average import corrected_spatial_averages
from degradation.joule_mj1_wetted_domain_forward import JouleMj1WettedDomainForward
from degradation.li2025_7d_parameters import PARAMETER_ORDER, load_li2025_7d_prior
from scripts.template.joule_mj1_7d_pilot import _candidate, _record, _sha256
from scripts.template.joule_mj1_7d_response import (
    _path_from_contract,
    _publish,
    _save_accepted_response_state,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PURPOSE = "cell_1_coupled_domain_continued_trajectory"
SOURCE_CASE_PLAN = (("original_solver", 5), ("extended_backtracking", 10))


def _validate_contract(config: dict[str, Any]) -> None:
    """Enforce the closed, fixed continuation scope before loading source data."""
    if config.get("execution_approved") is not True:
        raise ValueError("continued trajectory execution_approved must be true")
    if config.get("budget_consumed") is not False:
        raise ValueError("continued trajectory budget_consumed must be false")
    if config.get("purpose") != PURPOSE:
        raise ValueError("continued trajectory purpose differs")
    expected = {
        "source_run": "results/7D/degradation_priors/cell_1_wetted_domain/cycle_diagnostic",
        "source_summary": "results/7D/degradation_priors/cell_1_wetted_domain/cycle_diagnostic/summary.json",
        "source_manifest": "results/7D/degradation_priors/cell_1_wetted_domain/cycle_diagnostic/source_manifest.json",
        "source_state": "results/7D/degradation_priors/cell_1_wetted_domain/cycle_diagnostic/original_solver_m152_state.pkl",
        "source_case_name": "original_solver",
        "source_completed_cycle": 152,
        "first_cycle": 153,
        "last_cycle": 199,
        "maximum_m_cycle_attempts": 47,
        "maximum_rpt_discharge_attempts": 0,
        "retry_or_replace_failed_cycles": False,
        "stop_on_first_failure": True,
        "base_pilot_config": "configs/internal/joule_mj1_7d_plating_scale_0p00001.json",
        "accessible_domain_contract": "configs/internal/joule_mj1_7d_wetted_domain_pilot.json",
        "prior_config": "configs/internal/joule_mj1_7d_prior_margins.json",
        "spatial_average_backend": "upstream_5813_backport_for_26.4.3",
        "solver_max_step_decrease_count": 5,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"continued trajectory contract differs: {key}")
    for key in (
        "source_summary_sha256", "source_manifest_sha256", "source_state_sha256",
        "base_pilot_config_sha256", "accessible_domain_contract_sha256", "prior_config_sha256",
    ):
        value = config.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
            raise ValueError(f"continued trajectory requires lowercase SHA-256 in {key}")


def _project_path(relative: str) -> Path:
    return _path_from_contract(relative)


def _read_hash_bound_json(relative: str, expected_sha256: str, label: str) -> dict[str, Any]:
    path = _project_path(relative)
    if _sha256(path) != expected_sha256:
        raise ValueError(f"{label} SHA differs")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return value


def _preflight_source(config: dict[str, Any]) -> dict[str, Any]:
    """Hash-check and qualify the source contract before native-state loading."""
    source_run = _project_path(config["source_run"])
    if not source_run.is_dir():
        raise FileNotFoundError(f"source run is not a directory: {source_run}")
    summary_path = _project_path(config["source_summary"])
    manifest_path = _project_path(config["source_manifest"])
    state_path = _project_path(config["source_state"])
    for path in (summary_path, manifest_path, state_path):
        if not path.is_relative_to(source_run):
            raise ValueError("source summary, manifest, and state must stay inside source_run")
    if _sha256(state_path) != config["source_state_sha256"]:
        raise ValueError("source M152 state SHA differs")

    summary = _read_hash_bound_json(
        config["source_summary"], config["source_summary_sha256"], "source summary",
    )
    manifest = _read_hash_bound_json(
        config["source_manifest"], config["source_manifest_sha256"], "source manifest",
    )
    base_config = _read_hash_bound_json(
        config["base_pilot_config"], config["base_pilot_config_sha256"], "base pilot config",
    )
    domain = _read_hash_bound_json(
        config["accessible_domain_contract"],
        config["accessible_domain_contract_sha256"],
        "accessible-domain contract",
    )
    prior_path = _project_path(config["prior_config"])
    if _sha256(prior_path) != config["prior_config_sha256"]:
        raise ValueError("registered prior SHA differs")
    prior_specs = load_li2025_7d_prior(prior_path)
    if tuple(spec.name for spec in prior_specs) != PARAMETER_ORDER:
        raise ValueError("registered 7D prior parameter order differs")
    prior_mode = tuple(float(spec.mode) for spec in prior_specs)
    selected = _validate_source_metadata(
        config, summary, manifest, base_config, domain, config["prior_config_sha256"],
        prior_mode=prior_mode,
    )
    return {
        "source_run_path": source_run,
        "source_state_path": state_path,
        "summary": summary,
        "manifest": manifest,
        "base_config": base_config,
        "domain": domain,
        "prior_mode": prior_mode,
        **selected,
    }


def _validate_source_metadata(
    config: dict[str, Any],
    summary: dict[str, Any],
    manifest: dict[str, Any],
    base_config: dict[str, Any],
    domain: dict[str, Any],
    prior_sha256: str,
    *,
    prior_mode: tuple[float, ...] | None = None,
) -> dict[str, Any]:
    """Bind the source case/candidate and numerical settings to the M152 record."""
    if manifest.get("slurm_job_id") != 38708:
        raise ValueError("source manifest is not the 38708 run manifest")
    if (
        summary.get("status") != "all_fixed_cases_terminal"
        or summary.get("purpose") != "cell_1_coupled_cycle_solver_diagnostic"
        or summary.get("source_completed_cycle") != 151
        or summary.get("cycle_number") != 152
        or summary.get("case_name") != "base"
    ):
        raise ValueError("source summary is not the completed 38708 M152 diagnostic")
    if summary.get("base_pilot_config_sha256") != config["base_pilot_config_sha256"]:
        raise ValueError("source summary base configuration SHA differs")
    if summary.get("accessible_domain_contract_sha256") != config["accessible_domain_contract_sha256"]:
        raise ValueError("source summary accessible-domain contract SHA differs")
    if summary.get("prior_sha256") != prior_sha256:
        raise ValueError("source summary registered prior SHA differs")
    if (
        summary.get("parameter_truth_available") is not False
        or summary.get("verdict_emitted") is not False
        or summary.get("posterior_or_identifiability_verdict_emitted") is not False
    ):
        raise ValueError("source summary verdict boundary differs")
    source_hashes = manifest.get("source_sha256", {})
    for key, digest in (
        (config["base_pilot_config"], config["base_pilot_config_sha256"]),
        (config["accessible_domain_contract"], config["accessible_domain_contract_sha256"]),
        (config["prior_config"], prior_sha256),
    ):
        if source_hashes.get(key) != digest:
            raise ValueError(f"source manifest scientific input SHA differs: {key}")

    if (
        base_config.get("purpose") != "single_candidate_rpt100_to_m101_solver_feasibility_only"
        or base_config.get("draw_index") != 942
        or base_config.get("seven_d_role") != "feasibility_seed"
        or not isinstance(base_config.get("seven_d_log10"), list)
        or (prior_mode is not None and tuple(base_config["seven_d_log10"]) != prior_mode)
    ):
        raise ValueError("base candidate configuration differs from the source feasibility candidate")
    if (
        domain.get("purpose") != "cell_1_accessible_domain_two_cycle_feasibility"
        or domain.get("base_pilot_config") != config["base_pilot_config"]
        or domain.get("base_pilot_config_sha256") != config["base_pilot_config_sha256"]
    ):
        raise ValueError("source accessible-domain contract differs")
    for name in ("amount_tolerance_mol", "volume_tolerance_m3", "ec_partial_molar_volume_m3_mol"):
        value = domain.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"source accessible-domain contract requires explicit positive {name}")

    if summary.get("case_design") != [
        {"name": name, "solver_parameter": "CasadiSolver.max_step_decrease_count", "max_step_decrease_count": count}
        for name, count in SOURCE_CASE_PLAN
    ]:
        raise ValueError("source diagnostic case design differs")
    if (
        summary.get("only_solver_difference") != "CasadiSolver.max_step_decrease_count: 5 versus 10"
        or summary.get("other_solver_or_model_settings_changed") is not False
        or summary.get("maximum_rpt_discharge_attempts") != 0
        or summary.get("maximum_m_cycle_attempts") != 2
        or summary.get("replace_failed_candidates") is not False
    ):
        raise ValueError("source diagnostic fixed-case solver scope differs")
    attempts = summary.get("attempts")
    if not isinstance(attempts, list) or [entry.get("case") for entry in attempts if isinstance(entry, dict)] != [
        "original_solver", "extended_backtracking",
    ]:
        raise ValueError("source diagnostic attempts do not match the fixed two-case plan")
    matches = [entry for entry in attempts if entry.get("case") == config["source_case_name"]]
    if len(matches) != 1:
        raise ValueError("source summary must contain one original_solver case")
    attempt = matches[0]
    record = attempt.get("cycle")
    if (
        attempt.get("case_index") != 0
        or attempt.get("cycle_number") != config["source_completed_cycle"]
        or attempt.get("status") != "completed"
        or attempt.get("accepted_for_continuation") is not True
        or not isinstance(record, dict)
        or record.get("cycle_number") != config["source_completed_cycle"]
        or record.get("status") != "completed"
        or record.get("accepted_for_continuation") is not True
    ):
        raise ValueError("source original_solver M152 cycle is not completed and accepted")

    solver = base_config.get("solver")
    metadata = attempt.get("solver_metadata")
    if not isinstance(solver, dict) or not isinstance(metadata, dict) or (
        solver.get("kind") != "CasadiSolver"
        or solver.get("mode") != "safe"
        or metadata.get("kind") != solver.get("kind")
        or metadata.get("mode") != solver.get("mode")
        or metadata.get("rtol") != solver.get("rtol")
        or metadata.get("atol") != solver.get("atol")
        or metadata.get("max_step_decrease_count") != config["solver_max_step_decrease_count"]
    ):
        raise ValueError("source solver settings differ from the original_solver M152 case")

    candidate_identity = attempt.get("candidate_identity")
    if not isinstance(candidate_identity, dict):
        raise ValueError("source M152 candidate identity is missing")
    if (
        candidate_identity.get("draw_index") != base_config["draw_index"]
        or candidate_identity.get("seven_d_role") != base_config["seven_d_role"]
        or candidate_identity.get("seven_d_log10") != base_config["seven_d_log10"]
        or (prior_mode is not None and tuple(candidate_identity.get("seven_d_log10", ())) != prior_mode)
        or not _is_sha256(candidate_identity.get("posterior_sha256"))
        or not _is_sha256(candidate_identity.get("observation_sha256"))
        or not isinstance(candidate_identity.get("pybamm_version"), str)
        or not candidate_identity["pybamm_version"].strip()
    ):
        raise ValueError("source M152 candidate draw, prior, posterior or observation identity differs")
    return {
        "attempt": attempt,
        "record": record,
        "candidate_identity": candidate_identity,
        "solver_metadata": metadata,
        "source_metadata": {
            "slurm_job_id": manifest["slurm_job_id"],
            "git_head": manifest.get("git_head"),
            "manifest_role": "source_run_manifest",
            "source_case": config["source_case_name"],
            "source_cycle": config["source_completed_cycle"],
            # This summary field names its 38705 parent manifest, not this run's manifest.
            "parent_manifest_sha256": summary.get("source_manifest_sha256"),
        },
    }


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def _validate_candidate_identity(candidate, bundle: dict, base_config: dict, source: dict) -> None:
    if (
        candidate.draw_index != source["draw_index"]
        or bundle.get("posterior_sha256") != source["posterior_sha256"]
        or bundle.get("observation_sha256") != source["observation_sha256"]
        or candidate.seven_d_role != source["seven_d_role"]
        or tuple(candidate.seven_d_log10_values) != tuple(source["seven_d_log10"])
        or tuple(base_config["seven_d_log10"]) != tuple(source["seven_d_log10"])
        or candidate.pybamm_version != source["pybamm_version"]
    ):
        raise ValueError("constructed candidate identity differs from the accepted M152 source")


def _validate_template(template, base_config: dict) -> None:
    solver = base_config["solver"]
    if (
        template.max_step_duration != solver.get("max_step_duration")
        or template.var_pts != solver.get("var_pts")
    ):
        raise ValueError("constructed model max-step duration or mesh differs from the source base config")


def _make_forward(
    *, candidate, template, base_config: dict, domain: dict,
    boundary, handoff, solver_max_step_decrease_count: int,
):
    import pybamm

    solver_config = base_config["solver"]
    solver = pybamm.CasadiSolver(
        mode=solver_config["mode"],
        rtol=float(solver_config["rtol"]),
        atol=float(solver_config["atol"]),
        max_step_decrease_count=solver_max_step_decrease_count,
    )
    return JouleMj1WettedDomainForward(
        full_parameter_values=candidate.parameter_values,
        log10_7d_parameters=base_config["seven_d_log10"],
        handoff=handoff,
        solver=solver,
        amount_tolerance_mol=float(domain["amount_tolerance_mol"]),
        volume_tolerance_m3=float(domain["volume_tolerance_m3"]),
        max_step_duration=solver_config["max_step_duration"],
        var_pts=solver_config["var_pts"],
    )


def _ledger_payload(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return value
    raise TypeError("continuation boundary and handoff must be explicit dataclass or mapping values")


def _run_continuation_cycles(
    *, checkpoint, candidate, template, base_config: dict, domain: dict,
    config: dict, output_dir: Path, summary: dict, publish,
) -> tuple[int, dict[str, np.ndarray]]:
    """Run each registered M cycle once, advancing only accepted checkpoints."""
    arrays: dict[str, np.ndarray] = {}
    current_solution = checkpoint.native_state
    current_boundary = checkpoint.boundary
    current_handoff = checkpoint.handoff
    current_mechanical_lam = checkpoint.mechanical_lam_increment_mol
    current_provenance = dict(checkpoint.provenance)
    current_state_sha256 = checkpoint.source_metadata["source_state_sha256"]
    current_position = checkpoint.source_metadata["source_state_position"]
    current_state_marker = checkpoint.native_state_position
    accepted_count = 0
    restart_saved_count = 0
    stop_reason = None
    publish()

    for cycle_number in range(config["first_cycle"], config["last_cycle"] + 1):
        attempt = {
            "case": f"base_m{cycle_number}",
            "case_index": cycle_number - config["first_cycle"],
            "cycle_number": cycle_number,
            "protocol_code": "M",
            "status": "running",
            "accepted_for_continuation": False,
            "forward_started": False,
            "candidate_identity": summary.get("source_candidate_identity"),
            "solver_metadata": {
                "kind": base_config["solver"]["kind"],
                "mode": base_config["solver"]["mode"],
                "rtol": float(base_config["solver"]["rtol"]),
                "atol": float(base_config["solver"]["atol"]),
                "max_step_decrease_count": config["solver_max_step_decrease_count"],
            },
            "solver_max_step_decrease_count": config["solver_max_step_decrease_count"],
            "source_start": {
                "completed_cycle": cycle_number - 1,
                "native_state_sha256": current_state_sha256,
                "state_position": current_position,
                "native_state_position": current_state_marker,
                "boundary": _ledger_payload(current_boundary),
                "handoff": _ledger_payload(current_handoff),
                "mechanical_lam_increment_mol": current_mechanical_lam,
                "provenance": dict(current_provenance),
            },
        }
        summary["attempts"].append(attempt)
        publish()
        try:
            forward = _make_forward(
                candidate=candidate,
                template=template,
                base_config=base_config,
                domain=domain,
                boundary=current_boundary,
                handoff=current_handoff,
                solver_max_step_decrease_count=config["solver_max_step_decrease_count"],
            )
            attempt["forward_started"] = True
            coupled = forward.run_coupled_m_cycle(
                cycle_number=cycle_number,
                starting_solution=current_solution,
                starting_state_provenance=dict(current_provenance),
                boundary=current_boundary,
                mechanical_lam_increment_mol=current_mechanical_lam,
                ec_partial_molar_volume_m3_mol=float(domain["ec_partial_molar_volume_m3_mol"]),
            )
            solved = coupled.pop("forward")
            boundary_update = coupled.pop("boundary_update", None)
            cycle_record = dict(coupled)
            if boundary_update is not None:
                cycle_record["boundary_update"] = asdict(boundary_update) if is_dataclass(
                    boundary_update
                ) else boundary_update
            cycle_record["forward"] = _record(
                solved, f"m{cycle_number}", arrays,
            )
            attempt["cycle"] = cycle_record
            attempt["status"] = cycle_record.get("status", "failed")
            attempt["accepted_for_continuation"] = (
                cycle_record.get("accepted_for_continuation") is True
            )
            if attempt["accepted_for_continuation"]:
                if (
                    cycle_record.get("status") != "completed"
                    or cycle_record.get("boundary_update", {}).get("accepted") is not True
                    or solved.get("status") != "completed"
                    or not isinstance(solved.get("continuation_state_provenance"), dict)
                ):
                    raise ValueError("M cycle cannot continue before coupled acceptance and provenance")
                accepted_count += 1
                current_solution = _save_accepted_response_state(
                    solved, cycle_record, output_dir, f"m{cycle_number}",
                )
                restart_saved_count += 1
                current_boundary, current_handoff = rebuild_boundary_and_handoff(cycle_record)
                current_mechanical_lam = float(cycle_record["mechanical_lam_increment_mol"])
                current_provenance = dict(solved["continuation_state_provenance"])
                current_state_sha256 = cycle_record["continuation_state"]["sha256"]
                current_position = cycle_record["continuation_state"]["state_position"]
                current_state_marker = "saved_native_before_boundary_remap"
        except Exception as exc:
            attempt["status"] = "execution_error"
            attempt["exception"] = f"{type(exc).__name__}: {exc}"
            attempt["traceback"] = traceback.format_exc()
            stop_reason = "stopped_on_execution_error"

        publish()
        if stop_reason is not None:
            break
        if attempt["accepted_for_continuation"] is not True:
            stop_reason = "stopped_on_first_failed_cycle"
            break

    summary["cycle_attempt_record_count"] = len(summary["attempts"])
    summary["attempted_m_cycle_count"] = sum(
        attempt.get("forward_started") is True for attempt in summary["attempts"]
    )
    summary["accepted_cycle_count"] = accepted_count
    summary["restart_saved_cycle_count"] = restart_saved_count
    summary["rpt_discharge_attempt_count"] = 0
    summary["terminal_attempt_count"] = len(summary["attempts"])
    if (
        accepted_count == config["maximum_m_cycle_attempts"]
        and restart_saved_count == config["maximum_m_cycle_attempts"]
    ):
        summary["status"] = "all_registered_cycles_completed"
        summary["completed_through_cycle"] = config["last_cycle"]
        return 0, arrays
    summary["status"] = stop_reason or "stopped_before_registered_end"
    if summary["attempts"]:
        summary["stopped_at_cycle"] = summary["attempts"][-1]["cycle_number"]
    return 1, arrays


def _check_output_is_new(output_dir: Path) -> None:
    if not output_dir.is_dir() or not (output_dir / "README.md").is_file():
        raise FileNotFoundError(f"output directory and README must exist: {output_dir}")
    forbidden = [
        output_dir / "summary.json",
        output_dir / "trajectories.npz",
        output_dir / ".summary.json.pending",
        output_dir / ".trajectories.pending",
        *output_dir.glob("*_state.pkl"),
        *output_dir.glob(".*_state.pending"),
    ]
    existing = [path for path in forbidden if path.exists()]
    if existing:
        raise FileExistsError(f"continued trajectory output already exists: {existing[0]}")


def _execute_approved(config: dict[str, Any], output_dir: Path) -> int:
    _validate_contract(config)
    _check_output_is_new(output_dir)
    preflight = _preflight_source(config)
    with corrected_spatial_averages():
        return _execute_preflighted(config, output_dir, preflight)


def _execute_preflighted(
    config: dict[str, Any], output_dir: Path, preflight: dict[str, Any],
) -> int:
    candidate, template, bundle = _candidate(preflight["base_config"], None, None)
    _validate_candidate_identity(
        candidate, bundle, preflight["base_config"], preflight["candidate_identity"],
    )
    _validate_template(template, preflight["base_config"])
    checkpoint = load_coupled_checkpoint(
        project_root=PROJECT_ROOT,
        source_run=config["source_run"],
        source_summary=config["source_summary"],
        source_manifest=config["source_manifest"],
        source_state=config["source_state"],
        source_summary_sha256=config["source_summary_sha256"],
        source_manifest_sha256=config["source_manifest_sha256"],
        source_state_sha256=config["source_state_sha256"],
        case_name=config["source_case_name"],
        completed_cycle=config["source_completed_cycle"],
        amount_tolerance_mol=float(preflight["domain"]["amount_tolerance_mol"]),
    )
    if (
        checkpoint.source_metadata.get("source_slurm_job_id") != 38708
        or checkpoint.source_metadata.get("source_case") != config["source_case_name"]
        or checkpoint.source_metadata.get("source_cycle") != config["source_completed_cycle"]
    ):
        raise ValueError("shared checkpoint loader returned a different source run/case/cycle")

    summary = {
        "status": "in_progress",
        "purpose": PURPOSE,
        "execution_approved": True,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "posterior_or_identifiability_verdict_emitted": False,
        "source_checkpoint": {
            **checkpoint.source_metadata,
            "source_run_manifest_role": "own_38708_source_manifest",
            "parent_manifest_sha256": preflight["source_metadata"]["parent_manifest_sha256"],
            "parent_manifest_role": "38705_manifest_named_by_38708_summary_source_manifest_sha256",
        },
        "source_candidate_identity": preflight["candidate_identity"],
        "solver_contract": {
            **preflight["solver_metadata"],
            "max_step_duration": preflight["base_config"]["solver"]["max_step_duration"],
            "var_pts": preflight["base_config"]["solver"]["var_pts"],
            "spatial_average_backend": config["spatial_average_backend"],
        },
        "first_cycle": config["first_cycle"],
        "last_cycle": config["last_cycle"],
        "maximum_m_cycle_attempts": config["maximum_m_cycle_attempts"],
        "maximum_rpt_discharge_attempts": 0,
        "retry_or_replace_failed_cycles": False,
        "stop_on_first_failure": True,
        "attempts": [],
    }
    summary_path = output_dir / "summary.json"
    publish = lambda: _publish(summary_path, summary)
    publish()
    arrays: dict[str, np.ndarray] = {}
    try:
        exit_code, arrays = _run_continuation_cycles(
            checkpoint=checkpoint,
            candidate=candidate,
            template=template,
            base_config=preflight["base_config"],
            domain=preflight["domain"],
            config=config,
            output_dir=output_dir,
            summary=summary,
            publish=publish,
        )
    except Exception as exc:
        summary["execution_error"] = f"{type(exc).__name__}: {exc}"
        summary["execution_error_traceback"] = traceback.format_exc()
        summary["status"] = "fixed_continuation_terminal_with_execution_error"
        exit_code = 1
    if arrays:
        pending = output_dir / ".trajectories.pending"
        with pending.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(pending, output_dir / "trajectories.npz")
        summary["trajectories_sha256"] = _sha256(output_dir / "trajectories.npz")
    summary["execution_approved"] = True
    summary["budget_consumed"] = True
    publish()
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    _validate_contract(config)
    if not config_path.is_relative_to(PROJECT_ROOT):
        raise ValueError("continuation config must stay inside the project")
    output_dir = args.output_dir.resolve()
    if not output_dir.is_relative_to(PROJECT_ROOT):
        raise ValueError("continuation output directory must stay inside the project")
    return _execute_approved(config, output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
