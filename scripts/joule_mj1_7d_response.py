"""Run bounded cell-1 7D coupled responses and spatial-average regressions."""

from __future__ import annotations

import argparse
import cloudpickle
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import traceback

import numpy as np

from degradation.joule_mj1_7d_forward import (
    PARAMETER_VALUES_STATE_KIND,
    RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
    RPT100_EFFECTIVE_STATE_SEMANTICS,
)
from degradation.joule_mj1_dryout_observables import extract_joule_mj1_dryout_observables
from degradation.li2025_7d_parameters import PARAMETER_ORDER, load_li2025_7d_prior
from degradation.joule_mj1_dryout_bridge import DryoutBoundary
from degradation.joule_mj1_ageing_observation import load_cell_1_7d_candidate_observations
from degradation.joule_mj1_7d_comparison import (
    build_cell_1_7d_candidate_prediction, compare_cell_1_7d_candidate_prediction,
)
from degradation.joule_mj1_state_transfer import cache_physical_state
from degradation.joule_mj1_wetted_domain import (
    ACCESSIBLE_DOMAIN_INPUT, SolidLithiumInventory, build_joule_mj1_wetted_domain_dfn,
)
from degradation.joule_mj1_wetted_domain_boundary import (
    AccessibleDomainBoundary, advance_accessible_domain_boundary,
)
from degradation.joule_mj1_wetted_domain_forward import (
    JouleMj1WettedDomainForward, WettedDomainHandoff, evaluate_wetted_initial_state,
)
from degradation.joule_mj1_spatial_average import corrected_spatial_averages
from scripts.joule_mj1_7d_pilot import _candidate, _record, _save_solution, _sha256


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _path_from_contract(relative: str) -> Path:
    path = (PROJECT_ROOT / relative).resolve()
    if not path.is_relative_to(PROJECT_ROOT):
        raise ValueError("response contract paths must stay inside the project")
    return path


def _publish(path: Path, payload: dict) -> None:
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(pending, path)


def _discharge_capacity(step_results: list[dict], indices: tuple[int, ...]) -> float:
    return sum(float(step_results[index]["discharge_capacity_change_ah"]) for index in indices)


def _metrics(rpt: dict, m_cycle: dict, rpt_obs: dict, m_obs: dict) -> dict:
    loss = m_obs["loss_increments_mol"]
    return {
        "rpt100_discharge_capacity_ah": _discharge_capacity(rpt["step_results"], (0, 1)),
        "m101_discharge_capacity_ah": _discharge_capacity(m_cycle["step_results"], (4, 5)),
        "rpt100_pore_volume_change_m3": rpt_obs["pore_volume_m3"][1] - rpt_obs["pore_volume_m3"][0],
        "m101_pore_volume_change_m3": m_obs["pore_volume_m3"][1] - m_obs["pore_volume_m3"][0],
        "m101_planar_sei_lithium_loss_mol": loss["planar_sei_lithium_loss_mol"],
        "m101_crack_sei_lithium_loss_mol": loss["crack_sei_lithium_loss_mol"],
        "m101_plating_lithium_loss_mol": loss["plating_lithium_loss_mol"],
        "m101_negative_lam_lithium_loss_mol": loss["negative_lam_lithium_loss_mol"],
        "m101_positive_lam_lithium_loss_mol": loss["positive_lam_lithium_loss_mol"],
        "m101_minimum_local_plated_lithium_mol_m3": (
            m_obs["minimum_local_concentration_mol_m3"]["plated_lithium_concentration_mol_m3"]
        ),
    }


def _metric_difference_report(metrics: dict, baseline_metrics: dict) -> dict:
    differences = {}
    unavailable = []
    for key, value in metrics.items():
        if key not in baseline_metrics:
            unavailable.append(key)
        else:
            differences[key] = float(value - baseline_metrics[key])
    return {
        "metric_difference_from_base": differences,
        "metric_difference_unavailable_from_base": unavailable,
    }


def _update_coupled_observation_report(attempt: dict, rpt: dict, rpt_obs: dict) -> None:
    """Store the RPT100 anchor and every accepted coupled cycle completed so far."""
    observed = load_cell_1_7d_candidate_observations()
    accepted_cycles = [
        record for record in attempt.get("cycles", [])
        if record.get("accepted_for_continuation") is True
    ]
    prediction = build_cell_1_7d_candidate_prediction(
        observed, cycling_results=accepted_cycles, rpt_results=[{
            "cycle_number": 100, "accepted_for_continuation": True,
            "forward": rpt, "dryout_observables": rpt_obs,
            "boundary_update": attempt.get("rpt100_boundary_update"),
        }],
    )
    comparison = compare_cell_1_7d_candidate_prediction(
        observed, prediction, require_complete=False,
    )
    # The calculation API uses numpy; run reports store ordinary JSON arrays.
    attempt["observation_prediction"] = json.loads(json.dumps(prediction, default=np.ndarray.tolist))
    attempt["observation_comparison"] = json.loads(json.dumps(comparison, default=np.ndarray.tolist))


def _fixed_cases(specs, base_vector):
    cases = [("base", None, base_vector.copy())]
    for index, spec in enumerate(specs):
        perturbed = base_vector.copy()
        perturbed[index] = (spec.mode + spec.upper) / 2
        cases.append((spec.name, index, perturbed))
    return cases


def _load_response_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("purpose") in (
        "cell_1_coupled_domain_seven_d_parameter_response_not_inference",
        "cell_1_spatial_average_two_case_regression",
        "cell_1_coupled_domain_bounded_trajectory",
    ):
        design_path = _path_from_contract(config["response_design"])
        if _sha256(design_path) != config["response_design_sha256"]:
            raise ValueError("registered eight-case response design SHA differs")
        design = json.loads(design_path.read_text())
        design.pop("conditions", None)
        design.update(config)
        config = design
    return config


def _complete_summary(summary):
    attempts = summary["attempts"]
    summary["terminal_attempt_count"] = len(attempts)
    summary["physical_valid_attempt_count"] = sum(
        attempt["status"] == "completed_physical_state_valid" for attempt in attempts
    )
    errors = sum("exception" in attempt for attempt in attempts)
    summary["execution_error_attempt_count"] = errors
    summary["status"] = "fixed_attempts_terminal_with_execution_errors" if errors else "all_fixed_attempts_terminal"
    return 1 if errors else 0


def _save_accepted_response_state(solved, record, output_dir, name):
    """Persist the pre-remap DFN state only after the coupled acceptance gates."""
    if (
        record.get("accepted_for_continuation") is not True
        or record.get("boundary_update", {}).get("accepted") is not True
        or solved.get("status") != "completed"
    ):
        raise ValueError("only a completed, coupled-accepted cycle can produce a resume checkpoint")
    info = _save_solution(solved["continuation_solution"], output_dir, name, compact=True)
    record["continuation_state"] = {
        **info,
        "round_trip_verified": False,
        "state_position": "completed_dfn_cycle_before_accepted_boundary_remap",
    }
    path = output_dir / info["path"]
    if _sha256(path) != info["sha256"]:
        raise ValueError("response checkpoint SHA differs after writing")
    restored = cloudpickle.loads(path.read_bytes())
    np.testing.assert_array_equal(
        np.asarray(restored.y), np.asarray(solved["continuation_solution"].last_state.y),
    )
    record["state_handoff_cache"] = cache_physical_state(restored)
    record["continuation_state"]["round_trip_verified"] = True
    return restored


def _run_coupled_cycles(
    candidate, template, config, domain, rpt, rpt_obs, attempt, arrays,
    *, output_dir, publish_progress,
):
    """Use the same inventory gates as the accepted coupled-domain pilot."""
    import pybamm

    tolerances = {
        "sei_partial_molar_volume_m3_mol": 10 ** float(config["seven_d_log10"][1]),
        "ec_partial_molar_volume_m3_mol": domain["ec_partial_molar_volume_m3_mol"],
        "amount_tolerance_mol": domain["amount_tolerance_mol"],
        "volume_tolerance_m3": domain["volume_tolerance_m3"],
    }
    seed = domain["accessible_domain_seed"]
    boundary = AccessibleDomainBoundary(
        seed["accessible_fraction"], seed["dry_pore_volume_m3"],
        DryoutBoundary.from_seed(config["reservoir_state"]["values"]),
        SolidLithiumInventory(**seed["dry_solid_increment_mol"]),
    )
    state = rpt["continuation_solution"].last_state
    cache_physical_state(state)
    model = build_joule_mj1_wetted_domain_dfn()
    model.set_initial_conditions_from(state, inputs={ACCESSIBLE_DOMAIN_INPUT: 1})
    initial = evaluate_wetted_initial_state(
        model, template.parameter_values, template.solver, template.var_pts, fraction=1,
    )
    solid = SolidLithiumInventory(**initial["solid_lithium_mol"])
    transition = advance_accessible_domain_boundary(boundary, rpt_obs, solid, **tolerances)
    attempt["rpt100_boundary_update"] = asdict(transition)
    if not transition.accepted:
        return "rpt_boundary_rejected"
    attempt["cycles"] = []
    metrics = {}
    provenance = rpt["continuation_state_provenance"]
    lam = sum(rpt_obs["loss_increments_mol"][key] for key in (
        "negative_lam_lithium_loss_mol", "positive_lam_lithium_loss_mol",
    ))
    cumulative_residual = 0.0
    for cycle in domain["cycles"]:
        print(json.dumps({"event": "cycle_started", "case": attempt["case"], "cycle": cycle}), flush=True)
        boundary = transition.state
        handoff = WettedDomainHandoff(
            transition.diagnostics["old_accessible_fraction"], boundary.accessible_fraction,
            transition.source_dfn_end_liquid_lithium_mol,
            transition.target_mixed_liquid_lithium_mol,
            boundary.local.pore_volume_m3, transition.solid_transfer.wetted,
        )
        forward = JouleMj1WettedDomainForward(
            full_parameter_values=candidate.parameter_values,
            log10_7d_parameters=config["seven_d_log10"], handoff=handoff,
            solver=pybamm.CasadiSolver(
                mode="safe", rtol=float(config["solver"]["rtol"]), atol=float(config["solver"]["atol"]),
            ),
            amount_tolerance_mol=tolerances["amount_tolerance_mol"],
            volume_tolerance_m3=tolerances["volume_tolerance_m3"],
            max_step_duration=template.max_step_duration, var_pts=template.var_pts,
        )
        coupled = forward.run_coupled_m_cycle(
            cycle_number=cycle, starting_solution=state, starting_state_provenance=provenance,
            boundary=boundary, mechanical_lam_increment_mol=lam,
            ec_partial_molar_volume_m3_mol=tolerances["ec_partial_molar_volume_m3_mol"],
        )
        solved = coupled.pop("forward")
        transition = coupled.pop("boundary_update", None)
        record = dict(coupled)
        record["forward"] = _record(solved, f"{attempt['case']}_m{cycle}", arrays)
        if transition is not None:
            record["boundary_update"] = asdict(transition)
        attempt["cycles"].append(record)
        print(json.dumps({
            "event": "cycle_finished", "case": attempt["case"], "cycle": cycle,
            "status": coupled["status"], "accepted_for_continuation": coupled["accepted_for_continuation"],
        }), flush=True)
        if not coupled["accepted_for_continuation"]:
            _update_coupled_observation_report(attempt, rpt, rpt_obs)
            return coupled["status"]
        cumulative_residual += coupled["whole_cell_lithium_balance_residual_mol"]
        record["cumulative_lithium_balance_residual_mol"] = cumulative_residual
        current_metrics = _metrics(rpt, solved, rpt_obs, coupled["dryout_observables"])
        for key, value in current_metrics.items():
            metrics[key.replace("m101_", f"m{cycle}_")] = value
        metrics[f"m{cycle}_next_accessible_fraction"] = transition.state.accessible_fraction
        metrics[f"m{cycle}_dry_solid_lithium_increment_mol"] = sum(asdict(transition.state.dry_solid_increment).values())
        attempt["metrics"] = metrics
        lam = coupled["mechanical_lam_increment_mol"]
        provenance = solved["continuation_state_provenance"]
        # The boundary update remains in this record: the saved native DFN
        # state precedes its remap and must not be interpreted as already mixed.
        state = _save_accepted_response_state(
            solved, record, output_dir, f"{attempt['case']}_m{cycle}",
        )
        publish_progress()
    _update_coupled_observation_report(attempt, rpt, rpt_obs)
    return "completed_physical_state_valid"


def _execute_response(args, response_config, output_dir) -> int:
    summary_path = output_dir / "summary.json"
    trajectories_path = output_dir / "trajectories.npz"
    if summary_path.exists() or trajectories_path.exists() or list(output_dir.glob("*_state.pkl")):
        raise FileExistsError("response output exists; use another semantic directory")
    if response_config.get("purpose") == "cell_1_rpt100_m101_seven_d_parameter_response_not_inference":
        raise ValueError("legacy response budget was consumed by job 38666; it cannot be executed again")
    purpose = response_config.get("purpose")
    regression = purpose == "cell_1_spatial_average_two_case_regression"
    bounded_trajectory = purpose == "cell_1_coupled_domain_bounded_trajectory"
    count = 1 if bounded_trajectory else (2 if regression else 8)
    if (
        purpose not in (
            "cell_1_coupled_domain_seven_d_parameter_response_not_inference",
            "cell_1_spatial_average_two_case_regression",
            "cell_1_coupled_domain_bounded_trajectory",
        )
        or response_config.get("attempt_count") != count
        or response_config.get("replace_failed_candidates") is not False
        or response_config.get("base_case_first") is not True
        or response_config.get("perturbation_rule") != (
            "one_coordinate_at_a_time_midpoint_between_prior_mode_and_upper_bound_in_log10_space"
        )
    ):
        raise ValueError("7D response contract identity or attempt count differs")
    base_path = _path_from_contract(response_config["base_pilot_config"])
    prior_path = _path_from_contract(response_config["prior_config"])
    if _sha256(base_path) != response_config["base_pilot_config_sha256"] or _sha256(
        prior_path
    ) != response_config["prior_config_sha256"]:
        raise ValueError("response input config or 7D prior SHA differs")
    base_config = json.loads(base_path.read_text(encoding="utf-8"))
    if response_config.get("execution_approved") is not True:
        raise ValueError("coupled response implementation is ready; its distinct CPU budget is not approved")
    if response_config.get("budget_consumed"):
        raise ValueError("coupled response budget is consumed; a new distinct contract is required")
    if regression:
        if (response_config.get("case_names") != ["base", "negative_lam_rate"]
                or response_config.get("spatial_average_backend") != "upstream_5813_backport_for_26.4.3"):
            raise ValueError("spatial-average regression scope differs")
        preceding = _path_from_contract(response_config["preceding_response_summary"])
        if _sha256(preceding) != response_config["preceding_response_summary_sha256"]:
            raise ValueError("preceding eight-case response SHA differs")
        failure = json.loads(preceding.read_text())["attempts"][6]
        if failure["case"] != "negative_lam_rate" or failure["status"] != "cycle_boundary_rejected":
            raise ValueError("spatial-average regression requires the preserved negative-LAM rejection")
    if bounded_trajectory and (
        response_config.get("case_names") != ["base"]
        or response_config.get("ageing_cycle_range") != [101, 199]
        or response_config.get("maximum_rpt_discharge_attempts") != 1
        or response_config.get("maximum_m_cycle_attempts") != 99
        or response_config.get("spatial_average_backend") != "upstream_5813_backport_for_26.4.3"
    ):
        raise ValueError("bounded-trajectory response scope differs")
    domain_path = _path_from_contract(response_config["accessible_domain_contract"])
    if _sha256(domain_path) != response_config["accessible_domain_contract_sha256"]:
        raise ValueError("accessible-domain scientific contract SHA differs")
    domain = json.loads(domain_path.read_text())
    expected_m_cycle_attempts = 99 if bounded_trajectory else 2 * count
    if (
        domain["cycles"] != [101, 102]
        or domain["base_pilot_config_sha256"] != _sha256(base_path)
        or response_config["maximum_m_cycle_attempts"] != expected_m_cycle_attempts
        or response_config["maximum_rpt_discharge_attempts"] != count
    ):
        raise ValueError("coupled response cycle scope differs")
    if bounded_trajectory:
        first_cycle, last_cycle = response_config["ageing_cycle_range"]
        domain = dict(domain)
        domain["cycles"] = list(range(first_cycle, last_cycle + 1))
    specs = load_li2025_7d_prior(prior_path)
    base_vector = np.asarray(base_config["seven_d_log10"], dtype=np.float64)
    if tuple(spec.name for spec in specs) != PARAMETER_ORDER or not np.array_equal(
        base_vector, np.asarray([spec.mode for spec in specs])
    ):
        raise ValueError("base seven-dimensional vector is not the frozen prior mode")
    cases = _fixed_cases(specs, base_vector)
    if regression or bounded_trajectory:
        cases = [case for case in cases if case[0] in response_config["case_names"]]
    summary: dict = {
        "status": "in_progress",
        "purpose": response_config["purpose"],
        "response_config_sha256": _sha256(args.config),
        "base_config_sha256": _sha256(base_path),
        "prior_sha256": _sha256(prior_path),
        "planned_attempt_count": len(cases),
        "replace_failed_candidates": False,
        "selection_by_real_curve_residual": False,
        "external_dryout_feedback_applied": True,
        "spatial_average_backend": response_config.get("spatial_average_backend", "installed_PyBaMM_26.4.3"),
        "accessible_domain_contract_sha256": _sha256(domain_path),
        "parameter_truth_available": False,
        "posterior_or_identifiability_verdict_emitted": False,
        "attempts": [],
    }
    arrays: dict[str, np.ndarray] = {}
    _publish(summary_path, summary)
    for case_index, (case_name, index, vector) in enumerate(cases):
        attempt = {
            "case_index": case_index,
            "case": case_name,
            "changed_coordinate_index": index,
            "seven_d_log10": vector.tolist(),
            "coordinate_delta_log10": None if index is None else float(vector[index] - base_vector[index]),
            "status": "running",
        }
        summary["attempts"].append(attempt)
        _publish(summary_path, summary)
        print(json.dumps({"event": "attempt_started", "case_index": case_index, "case": case_name}), flush=True)
        try:
            config = dict(base_config)
            config["seven_d_log10"] = vector.tolist()
            candidate, forward, bundle = _candidate(config, None, None)
            attempt["input"] = {
                "draw_index": candidate.draw_index,
                "posterior_sha256": bundle["posterior_sha256"],
                "observation_sha256": bundle["observation_sha256"],
                "seven_d_role": candidate.seven_d_role,
            }
            print(json.dumps({"event": "rpt_started", "case": case_name, "rpt_cycle": 100}), flush=True)
            rpt = forward.run_rpt_discharge_conditioning(
                rpt_cycle=100,
                starting_state_provenance={
                    "cell_id": 1,
                    "rpt_cycle": 100,
                    "completed_event": RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
                    "state_kind": PARAMETER_VALUES_STATE_KIND,
                    "state_semantics": RPT100_EFFECTIVE_STATE_SEMANTICS,
                    "complete_7d_initial_conditions": True,
                    "source": "SHA-bound 7D response contract explicit sensitivity state",
                },
            )
            attempt["rpt100"] = _record(rpt, case_name + "_rpt100", arrays)
            _publish(summary_path, summary)
            print(json.dumps({"event": "rpt_finished", "case": case_name, "status": rpt["status"]}), flush=True)
            if rpt["status"] != "completed":
                attempt["status"] = "rpt_solver_failed"
                continue
            rpt_obs = extract_joule_mj1_dryout_observables(
                rpt["continuation_solution"].cycles[-1]
            )
            attempt["rpt100_dryout_observables"] = rpt_obs
            if not rpt_obs["physical_state_valid"]:
                attempt["status"] = "rpt_physical_state_rejected"
                continue
            attempt["status"] = _run_coupled_cycles(
                candidate, forward, config, domain, rpt, rpt_obs, attempt, arrays,
                output_dir=output_dir,
                publish_progress=lambda: _publish(summary_path, summary),
            )
        except Exception as exc:
            attempt["status"] = "failed"
            attempt["exception"] = f"{type(exc).__name__}: {exc}"
            attempt["traceback"] = traceback.format_exc()
        finally:
            _publish(summary_path, summary)
            gc.collect()
    baseline = summary["attempts"][0]
    baseline_metrics = baseline.get("metrics") or {}
    for attempt in summary["attempts"][1:]:
        metrics = attempt.get("metrics")
        if metrics is not None:
            attempt.update(_metric_difference_report(metrics, baseline_metrics))
    exit_code = _complete_summary(summary)
    if arrays:
        pending = output_dir / ".trajectories.pending"
        with pending.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(pending, trajectories_path)
        summary["trajectories_sha256"] = _sha256(trajectories_path)
    _publish(summary_path, summary)
    print(json.dumps({"status": summary["status"], "summary": str(summary_path)}))
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if not output_dir.is_dir():
        raise FileNotFoundError(f"output directory and README must exist: {output_dir}")
    config = _load_response_config(args.config)
    if (config.get("purpose") in (
            "cell_1_spatial_average_two_case_regression",
            "cell_1_coupled_domain_bounded_trajectory",
        )
            and config.get("execution_approved") is True):
        with corrected_spatial_averages():
            return _execute_response(args, config, output_dir)
    return _execute_response(args, config, output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
