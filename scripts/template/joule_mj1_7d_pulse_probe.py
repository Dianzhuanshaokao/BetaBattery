"""Run two model-side nominal RPT pulses from a capacity-defined SOC hypothesis."""

from __future__ import annotations

import argparse
import cloudpickle
import json
import os
from pathlib import Path
import traceback

import numpy as np

from degradation.joule_mj1_ageing_observation import load_cell_1_7d_candidate_observations
from degradation.joule_mj1_dryout_observables import extract_joule_mj1_dryout_observables
from degradation.joule_mj1_protocol import NOMINAL_CAPACITY_AH
from degradation.joule_mj1_pulse_diagnostic import run_nominal_rpt_pulse
from degradation.joule_mj1_wetting import WETTING_INPUT
from scripts.joule_mj1_7d_continue import _cache_serialized_state_variables
from scripts.joule_mj1_7d_dryout_transport_pilot import _inside_project
from scripts.template.joule_mj1_7d_pilot import _candidate, _sha256


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dryout-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_dir():
        raise FileNotFoundError("pulse output directory and README must exist")
    if any((output / name).exists() for name in ("summary.json", "trajectories.npz")):
        raise FileExistsError("pulse outputs exist; use another semantic directory")
    summary = {
        "status": "failed",
        "purpose": "two_mode_model_pulse_feasibility_with_capacity_defined_SOC",
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "source_preparation_soc_state_verified": False,
        "source_matched_resistance_claimed": False,
        "external_ledger_updated_during_preparation_or_pulse": False,
        "state_hypothesis": "charge_from_model_RPT100_discharge_end_by_actual_source_SOC_fraction_times_model_RPT_capacity",
        "modes": {},
    }
    arrays = {}
    try:
        import pybamm

        contract = json.loads(args.config.read_text())
        dryout = json.loads((args.dryout_run / "summary.json").read_text())
        if (
            dryout.get("status") != "transport_feedback_m101_completed"
            or dryout["input"]["contract_sha256"] != _sha256(args.config)
            or dryout["rpt100_external_dryout"]["update"]["accepted"] is not True
        ):
            raise ValueError("source dryout run has no accepted matching RPT100 ledger")
        fraction = float(dryout["rpt100_external_dryout"]["update"]["state"]["effective_wetted_fraction"])
        base_path = _inside_project(contract["base_pilot_config"])
        if _sha256(base_path) != contract["base_pilot_config_sha256"]:
            raise ValueError("base candidate config SHA differs")
        base = json.loads(base_path.read_text())
        source_dir = _inside_project(contract["source_rpt100_run"])
        source_path = source_dir / "summary.json"
        if _sha256(source_path) != contract["source_rpt100_summary_sha256"]:
            raise ValueError("source RPT100 summary SHA differs")
        source = json.loads(source_path.read_text())
        state_info = source["rpt100_state"]
        state_path = source_dir / state_info["path"]
        if state_path.name != state_info["path"] or _sha256(state_path) != state_info["sha256"]:
            raise ValueError("source RPT100 state path or SHA differs")
        if source["rpt100"]["status"] != "completed" or source["rpt100_dryout_observables"]["physical_state_valid"] is not True:
            raise ValueError("source RPT100 event or physical gate is incomplete")
        model_capacity = sum(float(step["discharge_capacity_change_ah"]) for step in source["rpt100"]["step_results"])
        if not np.isfinite(model_capacity) or model_capacity <= 0:
            raise ValueError("source model RPT100 capacity is invalid")
        observed = load_cell_1_7d_candidate_observations()
        summary["input"] = {
            "config_sha256": _sha256(args.config),
            "base_config_sha256": _sha256(base_path),
            "source_rpt100_summary_sha256": _sha256(source_path),
            "source_rpt100_state_sha256": state_info["sha256"],
            "accepted_dryout_summary_sha256": _sha256(args.dryout_run / "summary.json"),
            "model_rpt100_capacity_ah": model_capacity,
            "fixed_wetting_fraction": fraction,
            "fixed_mode_attempts": 2,
            "replace_failed_attempts": False,
            "source_soc_is_target_label_not_verified_model_SOC": True,
        }
        state_bytes = state_path.read_bytes()
        for index, rate in enumerate((0.1, 0.5)):
            key = "charge_0p1c" if index == 0 else "charge_0p5c"
            entry = {"status": "failed"}
            summary["modes"][key] = entry
            try:
                soc = float(observed["pulse_actual_soc_targets_pct"][0, index, 0])
                charge_ah = model_capacity * soc / 100
                duration = charge_ah / (rate * NOMINAL_CAPACITY_AH) * 3600
                state = cloudpickle.loads(state_bytes)
                entry["state_handoff"] = _cache_serialized_state_variables(state)
                _, forward, _ = _candidate(
                    base, None, None,
                    electrolyte_wetting_fraction=fraction,
                    electrolyte_reaction_area_feedback=contract["reaction_effective_area_feedback_applied"],
                )
                prep = pybamm.step.c_rate(-rate, duration=duration, direction="charge", skip_ok=False)
                simulation = pybamm.Simulation(
                    model=forward.model,
                    parameter_values=forward.parameter_values,
                    solver=forward.solver,
                    var_pts=forward.var_pts,
                    experiment=pybamm.Experiment([(prep,)]),
                )
                inputs = {WETTING_INPUT: fraction}
                prepared = simulation.solve(starting_solution=state, calc_esoh=False, inputs=inputs)
                prep_solution = prepared.cycles[-1].steps[0]
                q = np.asarray(prep_solution["Discharge capacity [A.h]"].entries).reshape(-1)
                delivered = float(q[0] - q[-1])
                if not np.isclose(delivered, charge_ah, rtol=1e-6, atol=1e-8):
                    raise ValueError("model charge preparation did not reach the declared capacity target")
                prep_observables = extract_joule_mj1_dryout_observables(prepared.cycles[-1])
                entry["preparation_dryout_observables"] = prep_observables
                if not prep_observables["physical_state_valid"]:
                    raise ValueError("model charge preparation failed the local physical-state gate")
                pulse, diagnostic = run_nominal_rpt_pulse(
                    model=forward.model,
                    parameter_values=forward.parameter_values,
                    solver=forward.solver,
                    starting_solution=prepared,
                    preparation_charge_c_rate=rate,
                    var_pts=forward.var_pts,
                    inputs=inputs,
                )
                local = extract_joule_mj1_dryout_observables(pulse.cycles[-1])
                entry.update({
                    "status": "completed" if local["physical_state_valid"] else "physical_state_rejected",
                    "source_rpt_cycle": 100,
                    "nominal_source_soc_label_pct": 40.0,
                    "source_actual_soc_target_pct": soc,
                    "capacity_defined_model_soc_target_pct": soc,
                    "preparation_charge_ah": delivered,
                    "model_preparation_duration_s": duration,
                    "duration_is_measured_source_time": False,
                    "pulse_diagnostic": diagnostic,
                    "pulse_dryout_observables": local,
                })
                for phase_index, step in enumerate(pulse.cycles[-1].steps):
                    prefix = f"{key}_step_{phase_index}"
                    arrays[f"{prefix}_time_s"] = np.asarray(step.t)
                    arrays[f"{prefix}_voltage_v"] = np.asarray(step["Terminal voltage [V]"].entries)
                    arrays[f"{prefix}_current_a"] = np.asarray(step["Current [A]"].entries)
            except Exception as exc:
                entry["exception"] = f"{type(exc).__name__}: {exc}"
                entry["traceback"] = traceback.format_exc()
        if all(entry["status"] == "completed" for entry in summary["modes"].values()):
            summary["status"] = "model_pulse_probe_completed"
    except Exception as exc:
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
    print(json.dumps({"status": summary["status"], "summary": str(output / 'summary.json')}))
    return 0 if summary["status"] == "model_pulse_probe_completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
