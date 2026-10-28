"""Run the approved RPT100 tail or the legacy RPT100-plus-M101 pilot."""

from __future__ import annotations

import argparse
from dataclasses import asdict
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
from degradation.joule_mj1_rpt import (
    _negative_jtot_atol_audit_matches_batch, load_nominal_rpt_method_contract,
    run_cell_1_nominal_rpt,
)
from degradation.joule_mj1_spatial_average import corrected_spatial_averages
from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary
from degradation.joule_mj1_wetted_domain_forward import JouleMj1WettedDomainForward
from scripts.joule_mj1_7d_pilot import _candidate, _record, _sha256
from scripts.joule_mj1_7d_response import _publish, _save_accepted_response_state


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


def _require_compute_job():
    if (not os.getenv("SLURM_JOB_ID", "").isdigit()
            or os.getenv("SLURM_JOB_PARTITION") != "CPUcompute"
            or os.getenv("SLURM_CPUS_PER_TASK") != "4"):
        raise ValueError("nominal RPT pilot requires a CPUcompute Slurm job with4 CPUs")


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
    manifest["runtime_sources_sha256"].update({
        path.relative_to(PROJECT_ROOT).as_posix(): _sha256(path) for path in sorted(paths)
    })
    _publish(manifest_path, manifest)


def _positive_current_tail_complete(rpt, expected_negative_jtot_atol_a_m2=None):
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
    )


def _run_positive_current_tail(args, authority, loaded, versions):
    import pybamm

    base, domain, method = loaded["base"], loaded["domain"], loaded["method"]
    output = args.output_dir.resolve()
    if output.exists() and any(path.name != "README.md" for path in output.iterdir()):
        raise FileExistsError("positive-current RPT tail output already contains run artifacts")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution_claim.json").open("x", encoding="utf-8") as handle:
        json.dump({
            "slurm_job_id": os.environ["SLURM_JOB_ID"],
            "tail_contract_sha256": _sha256(loaded["contract_path"]),
            "config_sha256": _sha256(args.config),
        }, handle)
    if not (output / "README.md").exists():
        (output / "README.md").write_text(
            "# 正极局部消元 RPT100 条件尾段\n\n"
            "只记录以 RPT100 放电锚点为条件的 20 批、74 步计算；未模拟的源协议前缀不补造。"
            "39393 仅为接受态资格证据，运行不读取或续接其状态文件。此运行不自动执行后续 M。\n",
            encoding="utf-8",
        )
    summary = {
        "purpose": authority["purpose"], "mode": "positive_current_tail",
        "status": "initializing", "rpt_protocol_attempts": 0,
        "accepted_rpt_batches": 0, "completed_rpt_steps": 0,
        "m_cycle_attempts": 0, "parameter_truth_available": False,
        "verdict_emitted": False, "source_matched": False,
        "conditioned_prefix_not_simulated": True,
        "full_rpt_protocol_complete": False, "full_144_step_replay_complete": False,
        "completion_scope": "conditioned_rpt100_tail",
        "rpt100_tail_complete": False, "eligible_next_m": False,
        "m_execution_authorized": False,
        "attempts": [{"case": "positive_current_candidate", "cycles": []}],
        "solver_progress": None, "solver_provenance": None,
    }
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
            if _positive_current_tail_complete(rpt, negative_jtot_atol_a_m2):
                summary.update(
                    status="completed_rpt100_tail",
                    rpt100_tail_complete=True,
                    eligible_next_m=True,
                    full_rpt_protocol_complete=True,
                    full_144_step_replay_complete=False,
                )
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
    parser.add_argument("--positive-current-tail", action="store_true",
                        help="run the separately contracted 20-batch positive-current RPT100 tail; never run M")
    args = parser.parse_args(argv)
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
