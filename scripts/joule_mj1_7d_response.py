"""Run eight fixed-attempt cell-1 7D local parameter-response candidates."""

from __future__ import annotations

import argparse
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
from scripts.joule_mj1_7d_pilot import _candidate, _record, _sha256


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if not output_dir.is_dir():
        raise FileNotFoundError(f"output directory and README must exist: {output_dir}")
    summary_path = output_dir / "summary.json"
    trajectories_path = output_dir / "trajectories.npz"
    if summary_path.exists() or trajectories_path.exists():
        raise FileExistsError("response output exists; use another semantic directory")
    response_config = json.loads(args.config.read_text(encoding="utf-8"))
    if (
        response_config.get("purpose") != "cell_1_rpt100_m101_seven_d_parameter_response_not_inference"
        or response_config.get("attempt_count") != 8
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
    specs = load_li2025_7d_prior(prior_path)
    base_vector = np.asarray(base_config["seven_d_log10"], dtype=np.float64)
    if tuple(spec.name for spec in specs) != PARAMETER_ORDER or not np.array_equal(
        base_vector, np.asarray([spec.mode for spec in specs])
    ):
        raise ValueError("base seven-dimensional vector is not the frozen prior mode")
    cases = [("base", None, base_vector)]
    for index, spec in enumerate(specs):
        perturbed = base_vector.copy()
        perturbed[index] = (spec.mode + spec.upper) / 2
        cases.append((spec.name, index, perturbed))
    summary: dict = {
        "status": "in_progress",
        "purpose": response_config["purpose"],
        "response_config_sha256": _sha256(args.config),
        "base_config_sha256": _sha256(base_path),
        "prior_sha256": _sha256(prior_path),
        "planned_attempt_count": len(cases),
        "replace_failed_candidates": False,
        "selection_by_real_curve_residual": False,
        "external_dryout_feedback_applied": False,
        "parameter_truth_available": False,
        "posterior_or_identifiability_verdict_emitted": False,
        "attempts": [],
    }
    arrays: dict[str, np.ndarray] = {}
    for case_name, index, vector in cases:
        attempt = {
            "case": case_name,
            "changed_coordinate_index": index,
            "seven_d_log10": vector.tolist(),
            "coordinate_delta_log10": None if index is None else float(vector[index] - base_vector[index]),
            "status": "failed",
        }
        summary["attempts"].append(attempt)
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
            m_cycle = forward.run_m_cycle(
                cycle_number=101,
                starting_solution=rpt["continuation_solution"],
                starting_state_provenance=rpt["continuation_state_provenance"],
            )
            attempt["m101"] = _record(m_cycle, case_name + "_m101", arrays)
            if m_cycle["status"] != "completed":
                attempt["status"] = "m_solver_failed"
                continue
            m_obs = extract_joule_mj1_dryout_observables(
                m_cycle["continuation_solution"].cycles[-1]
            )
            attempt["m101_dryout_observables"] = m_obs
            attempt["metrics"] = _metrics(rpt, m_cycle, rpt_obs, m_obs)
            attempt["status"] = (
                "completed_physical_state_valid"
                if m_obs["physical_state_valid"] else "m_physical_state_rejected"
            )
        except Exception as exc:
            attempt["exception"] = f"{type(exc).__name__}: {exc}"
            attempt["traceback"] = traceback.format_exc()
        finally:
            _publish(summary_path, summary)
            gc.collect()
    baseline = summary["attempts"][0]
    if baseline.get("metrics") is not None:
        for attempt in summary["attempts"][1:]:
            metrics = attempt.get("metrics")
            if metrics is not None:
                attempt["metric_difference_from_base"] = {
                    key: float(value - baseline["metrics"][key])
                    for key, value in metrics.items()
                }
    summary["terminal_attempt_count"] = len(summary["attempts"])
    summary["physical_valid_attempt_count"] = sum(
        attempt["status"] == "completed_physical_state_valid"
        for attempt in summary["attempts"]
    )
    summary["status"] = "all_fixed_attempts_terminal"
    if arrays:
        pending = output_dir / ".trajectories.pending"
        with pending.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(pending, trajectories_path)
        summary["trajectories_sha256"] = _sha256(trajectories_path)
    _publish(summary_path, summary)
    print(json.dumps({"status": summary["status"], "summary": str(summary_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
