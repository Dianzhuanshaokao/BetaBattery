"""Run the bounded cell 1 RPT100→M102 accessible-domain feasibility chain."""

from __future__ import annotations

import argparse
import cloudpickle
from dataclasses import asdict
import json
import os
from pathlib import Path
import traceback

import numpy as np

from degradation.joule_mj1_ageing_observation import (
    load_cell_1_capacity_observations, load_cell_1_7d_candidate_observations,
)
from degradation.joule_mj1_7d_comparison import (
    build_cell_1_7d_candidate_prediction, compare_cell_1_7d_candidate_prediction,
)
from degradation.joule_mj1_dryout_bridge import DryoutBoundary
from degradation.joule_mj1_state_transfer import cache_physical_state
from degradation.joule_mj1_wetted_domain import (
    ACCESSIBLE_DOMAIN_INPUT, SolidLithiumInventory, build_joule_mj1_wetted_domain_dfn,
)
from degradation.joule_mj1_wetted_domain_boundary import (
    AccessibleDomainBoundary, advance_accessible_domain_boundary,
)
from degradation.joule_mj1_wetted_domain_forward import (
    JouleMj1WettedDomainForward, WettedDomainHandoff,
    evaluate_wetted_initial_state,
)
from scripts.template.joule_mj1_7d_pilot import _candidate, _record, _save_solution, _sha256


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _project_path(relative: str) -> Path:
    path = (PROJECT_ROOT / relative).resolve()
    if not path.is_relative_to(PROJECT_ROOT):
        raise ValueError("pilot source paths must stay inside the project")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--results-root", type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_dir() or not (output / "README.md").is_file():
        raise FileNotFoundError("output directory and its README must exist")
    if any((output / p).exists() for p in ("summary.json", "trajectories.npz")) or list(output.glob("*_state.pkl")):
        raise FileExistsError("pilot outputs already exist; use another semantic directory")
    arrays = {}
    summary = {
        "status": "failed", "cell_id": 1, "cycles": [],
        "parameter_truth_available": False, "verdict_emitted": False,
        "seven_d_posterior_produced": False,
        "source_initial_states_and_mixing_are_transfer_hypotheses": True,
        "model_form": "fully_wetted_accessible_domain_with_external_dry_pools",
        "simulation_clock_is_measured_source_time": False,
    }
    try:
        import pybamm

        contract = json.loads(args.config.read_text())
        if contract.get("purpose") == "cell_1_accessible_loss_output_regression":
            if (
                contract.get("maximum_m_cycle_attempts") != 2
                or contract.get("replace_failed_attempts") is not False
                or contract.get("stop_on_failure") is not True
            ):
                raise ValueError("loss-output regression scope differs")
            preceding_path = _project_path(contract["preceding_run_summary"])
            if _sha256(preceding_path) != contract["preceding_run_summary_sha256"]:
                raise ValueError("preceding failed-run SHA differs")
            preceding = json.loads(preceding_path.read_text())
            if preceding["status"] != "cycle_boundary_rejected":
                raise ValueError("loss-output regression requires the preserved boundary failure")
            pilot_path = _project_path(contract["pilot_contract"])
            if _sha256(pilot_path) != contract["pilot_contract_sha256"]:
                raise ValueError("inherited scientific contract SHA differs")
            summary["technical_regression"] = contract
            contract = json.loads(pilot_path.read_text())
        if (
            contract.get("purpose") != "cell_1_accessible_domain_two_cycle_feasibility"
            or contract.get("cycles") != [101, 102]
            or contract.get("maximum_m_cycle_attempts") != 2
            or contract.get("replace_failed_attempts") is not False
            or contract.get("posterior_or_identifiability_verdict_enabled") is not False
        ):
            raise ValueError("bounded pilot identity or execution scope differs")
        base_path = _project_path(contract["base_pilot_config"])
        if _sha256(base_path) != contract["base_pilot_config_sha256"]:
            raise ValueError("base 11D/7D config SHA differs")
        base = json.loads(base_path.read_text())
        source_dir = _project_path(contract["source_rpt100_run"])
        source_path = source_dir / "summary.json"
        if _sha256(source_path) != contract["source_rpt100_summary_sha256"]:
            raise ValueError("source RPT100 summary SHA differs")
        source = json.loads(source_path.read_text())
        if (
            source["rpt100"]["status"] != "completed"
            or source["rpt100"]["completed_event_count"] != 2
            or source["rpt100_dryout_observables"]["physical_state_valid"] is not True
        ):
            raise ValueError("source RPT100 event or physical gate is incomplete")
        info = source["rpt100_state"]
        state_path = source_dir / info["path"]
        if state_path.name != info["path"] or _sha256(state_path) != info["sha256"]:
            raise ValueError("source state path or SHA differs")
        if info["serialization"] != "cloudpickle_trusted_local_pybamm_solution":
            raise ValueError("source state format differs")
        source_state = cloudpickle.loads(state_path.read_bytes())
        summary["source_state_cache"] = cache_physical_state(source_state)
        candidate, template, bundle = _candidate(base, args.data_root, args.results_root)
        if source["input"]["draw_index"] != candidate.draw_index or source["input"]["posterior_sha256"] != bundle["posterior_sha256"]:
            raise ValueError("source and current 11D joint draw differ")
        tolerances = {
            "sei_partial_molar_volume_m3_mol": 10 ** float(base["seven_d_log10"][1]),
            "ec_partial_molar_volume_m3_mol": float(contract["ec_partial_molar_volume_m3_mol"]),
            "amount_tolerance_mol": float(contract["amount_tolerance_mol"]),
            "volume_tolerance_m3": float(contract["volume_tolerance_m3"]),
        }
        seed = contract["accessible_domain_seed"]
        boundary = AccessibleDomainBoundary(
            accessible_fraction=float(seed["accessible_fraction"]),
            dry_pore_volume_m3=float(seed["dry_pore_volume_m3"]),
            local=DryoutBoundary.from_seed(base["reservoir_state"]["values"]),
            dry_solid_increment=SolidLithiumInventory(**seed["dry_solid_increment_mol"]),
        )
        model = build_joule_mj1_wetted_domain_dfn()
        model.set_initial_conditions_from(source_state, inputs={ACCESSIBLE_DOMAIN_INPUT: 1})
        initial = evaluate_wetted_initial_state(model, template.parameter_values, template.solver, template.var_pts, fraction=1)
        source_solid = SolidLithiumInventory(**initial["solid_lithium_mol"])
        expected_particle = source["rpt100_dryout_observables"]["endpoint_values"]["particle_lithium_mol"][-1]
        if abs(source_solid.negative_particles_mol + source_solid.positive_particles_mol - expected_particle) > tolerances["amount_tolerance_mol"]:
            raise ValueError("mapped source RPT100 particle lithium differs")
        transition = advance_accessible_domain_boundary(boundary, source["rpt100_dryout_observables"], source_solid, **tolerances)
        summary["rpt100_boundary_update"] = asdict(transition)
        summary["input"] = {
            "contract_sha256": _sha256(args.config), "base_config_sha256": _sha256(base_path),
            "source_rpt100_summary_sha256": _sha256(source_path), "source_state_sha256": info["sha256"],
            "posterior_sha256": bundle["posterior_sha256"], "draw_index": candidate.draw_index,
            "seven_d_log10": base["seven_d_log10"], "solver": base["solver"],
        }
        if not transition.accepted:
            summary["status"] = "rpt100_boundary_rejected"
        else:
            provenance = source["rpt100"]["continuation_state_provenance"]
            lam_increment = sum(source["rpt100_dryout_observables"]["loss_increments_mol"][k] for k in ("negative_lam_lithium_loss_mol", "positive_lam_lithium_loss_mol"))
            elapsed = 0.0
            cumulative_residual = 0.0
            measured = load_cell_1_capacity_observations(data_root=args.data_root)
            for cycle in contract["cycles"]:
                boundary = transition.state
                expected_solid = transition.solid_transfer.wetted
                handoff = WettedDomainHandoff(
                    source_fraction=transition.diagnostics["old_accessible_fraction"],
                    target_fraction=boundary.accessible_fraction,
                    source_liquid_lithium_mol=transition.source_dfn_end_liquid_lithium_mol,
                    target_liquid_lithium_mol=transition.target_mixed_liquid_lithium_mol,
                    target_pore_volume_m3=boundary.local.pore_volume_m3,
                    target_solid_lithium=expected_solid,
                )
                solver = pybamm.CasadiSolver(mode="safe", rtol=float(base["solver"]["rtol"]), atol=float(base["solver"]["atol"]))
                forward = JouleMj1WettedDomainForward(
                    full_parameter_values=candidate.parameter_values,
                    log10_7d_parameters=base["seven_d_log10"], solver=solver, handoff=handoff,
                    amount_tolerance_mol=tolerances["amount_tolerance_mol"],
                    volume_tolerance_m3=tolerances["volume_tolerance_m3"],
                    max_step_duration=base["solver"]["max_step_duration"], var_pts=base["solver"]["var_pts"],
                )
                entry = {"cycle_number": cycle, "handoff": asdict(handoff)}
                summary["cycles"].append(entry)
                print(json.dumps({"event": "cycle_started", "cycle": cycle, "fraction": boundary.accessible_fraction}), flush=True)
                coupled = forward.run_coupled_m_cycle(
                    cycle_number=cycle, starting_solution=source_state,
                    starting_state_provenance=provenance, boundary=boundary,
                    mechanical_lam_increment_mol=lam_increment,
                    ec_partial_molar_volume_m3_mol=tolerances["ec_partial_molar_volume_m3_mol"],
                )
                result = coupled.pop("forward")
                next_transition = coupled.pop("boundary_update", None)
                entry.update(coupled)
                entry["forward"] = _record(result, f"m{cycle}", arrays)
                if next_transition is not None:
                    entry["boundary_update"] = asdict(next_transition)
                if not coupled["accepted_for_continuation"]:
                    summary["status"] = coupled["status"]
                    break
                residual = coupled["whole_cell_lithium_balance_residual_mol"]
                cumulative_residual += residual
                entry["cumulative_lithium_balance_residual_mol"] = cumulative_residual
                next_lam = coupled["mechanical_lam_increment_mol"]
                solution = result["continuation_solution"].cycles[-1]
                state_info = _save_solution(result["continuation_solution"], output, f"m{cycle}", compact=True)
                restored_path = output / state_info["path"]
                if _sha256(restored_path) != state_info["sha256"]:
                    raise ValueError("written checkpoint SHA differs")
                restored = cloudpickle.loads(restored_path.read_bytes())
                np.testing.assert_array_equal(np.asarray(restored.y), np.asarray(result["continuation_solution"].last_state.y))
                entry["state_handoff_cache"] = cache_physical_state(restored)
                entry["continuation_state"] = state_info
                capacity = sum(result["step_results"][i]["discharge_capacity_change_ah"] for i in (4, 5))
                reference = float(measured["cycling_discharge_capacity_ah"][cycle - 1])
                entry["capacity_comparison"] = {"simulated_capacity_ah": capacity, "measured_capacity_ah": reference, "difference_ah": capacity-reference, "source_sha256": measured["source_sha256"]["cycling"], "verdict_emitted": False}
                elapsed += float(solution.t[-1] - solution.t[0])
                entry["simulated_elapsed_since_rpt100_discharge_end_s"] = elapsed
                entry["accepted_for_continuation"] = True
                source_state, provenance = restored, result["continuation_state_provenance"]
                transition, lam_increment = next_transition, next_lam
                print(json.dumps({"event": "cycle_accepted", "cycle": cycle, "capacity_ah": capacity, "next_fraction": transition.state.accessible_fraction}), flush=True)
            else:
                summary["status"] = "accessible_domain_two_cycle_completed"
            accepted = [entry for entry in summary["cycles"] if entry.get("accepted_for_continuation") is True]
            if accepted:
                observed = load_cell_1_7d_candidate_observations(data_root=args.data_root)
                prediction = build_cell_1_7d_candidate_prediction(
                    observed, cycling_results=accepted, rpt_results=[{
                        "cycle_number": 100, "accepted_for_continuation": True,
                        "forward": source["rpt100"],
                        "dryout_observables": source["rpt100_dryout_observables"],
                        "boundary_update": summary["rpt100_boundary_update"],
                    }],
                )
                comparison = compare_cell_1_7d_candidate_prediction(observed, prediction, require_complete=False)
                summary["observation_prediction"] = json.loads(json.dumps(prediction, default=np.ndarray.tolist))
                summary["observation_comparison"] = json.loads(json.dumps(comparison, default=np.ndarray.tolist))
    except Exception as exc:
        summary["status"] = "failed"
        summary["exception"] = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = traceback.format_exc()
    if arrays:
        pending = output / ".trajectories.pending"
        with pending.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(pending, output / "trajectories.npz")
        summary["trajectories_sha256"] = _sha256(output / "trajectories.npz")
    pending = output / ".summary.pending"
    pending.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(pending, output / "summary.json")
    print(json.dumps({"status": summary["status"], "summary": str(output / 'summary.json')}), flush=True)
    return 0 if summary["status"] == "accessible_domain_two_cycle_completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
