"""Compare M and A5 across registered D_SEI perturbations and native states."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import traceback
import warnings

import numpy as np

from cccv_simulation.ageing_forward import _m_cycle_start_provenance
from cccv_simulation.cccv_engine import JouleMj1CCCVEngine, _compact_rpt, validate_nominal_cccv_checkpoint_provenance
from cccv_simulation.endpoint_state import load_endpoint_checkpoint
from cccv_simulation.rpt_protocol import load_nominal_rpt_method_contract, nominal_rpt_batch_plan
from cccv_simulation.spatial_average import corrected_spatial_averages
from cccv_simulation.wetted_domain_forward import JouleMj1WettedDomainForward
from identification_11d.endpoint_sbi import decode_endpoint_11d_candidate
from identification_7d.fixed_parameters import build_endpoint_fixed_parameter_candidate
from identification_7d.prior import apply_li2025_7d_parameters
from scripts.joule_mj1_continuous_action_study import FIRST_FOUR_PHASES, _probe_is_accepted, _write_json, action_design
from scripts.joule_mj1_native_forward import (
    check_conservation, inventory_change, net_discharge_1c, prepare, rpt_discharge_capacities, save_last_accepted,
)

ROOT = Path(__file__).resolve().parents[1]
STUDY = Path("CCCV/issue33_digital_twin/round4")
C9 = Path("MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells/cell_9/rpt_200")
C8_RPT300 = Path("CCCV/issue33_digital_twin/round3/physics/native_forward/rpt_300/endpoint_checkpoint.json")
DS = (-17.85, -17.30)
WINDOW = 10
FROZEN_POINT = -17.54


class ResearchForward(JouleMj1WettedDomainForward):
    """Read potential and stoichiometry from accepted step solutions."""

    def _step_evidence(self, spec, step, step_solution):
        row = super()._step_evidence(spec, step, step_solution)
        if not row["event_completed"]:
            return row
        diagnostics = {}
        for name in ("Negative electrode surface potential difference [V]",
                     "X-averaged negative particle stoichiometry"):
            try:
                values = np.asarray(step_solution[name].entries)
                if values.ndim == 0 or values.size == 0 or not np.all(np.isfinite(values)):
                    raise ValueError("empty or non-finite solver output")
                diagnostics[name] = {"status": "sampled", "min": float(np.min(values)),
                                     "end_mean": float(np.mean(values[..., -1]))}
            except Exception as exc:
                diagnostics[name] = {"status": "unavailable", "reason": str(exc)}
        row["research_observables"] = diagnostics
        return row


def native_states(data: Path, results: Path):
    first, _, initial_metadata = prepare(data, results)
    settings = {key: getattr(first, key) for key in (
        "solver_factory", "var_pts", "amount_tolerance_mol", "volume_tolerance_m3",
        "ec_partial_molar_volume_m3_mol", "max_step_duration", "equation_diagnostic",
    )}
    settings["forward_factory"] = ResearchForward
    first.forward_factory = ResearchForward
    c8_before = Path(initial_metadata["source_checkpoint"])
    c8_after = results / C8_RPT300
    later = JouleMj1CCCVEngine.from_counterfactual_checkpoint(
        c8_after, candidate=first.candidate, protocol_history=first.protocol_history,
        expected_action_history=("M",) * 200, **settings,
    )
    c9_path = results / C9 / "continuation_tail/endpoint_checkpoint.json"
    c9_metadata = json.loads(c9_path.read_text())
    provenance = c9_metadata["provenance"]
    history = provenance["protocol_code"]
    full_charge_path = results / C9 / "endpoint_full_charge/endpoint_checkpoint.json"
    validate_nominal_cccv_checkpoint_provenance(
        json.loads(full_charge_path.read_text()), cell_id=9, rpt_cycle=200,
        protocol_history=history, checkpoint_path=full_charge_path,
    )
    _m_cycle_start_provenance(provenance, 201, cell_id=9, protocol_code=history[2], history_code=history)
    checkpoint = load_endpoint_checkpoint(c9_path)
    prior_config = json.loads((ROOT / "configs/sbi_0p1c_prior.json").read_text())
    decoded = decode_endpoint_11d_candidate(provenance["sampling_coordinates_11d"], prior_config=prior_config)
    candidate = build_endpoint_fixed_parameter_candidate(
        source_parameter_values=first.candidate.source_parameter_values,
        sampling_parameter_names=decoded.parameter_names,
        physical_parameters_by_name=decoded.physical_parameters_by_name,
        seven_d_log10_values=checkpoint.seven_d_log10_values,
        seven_d_role="native_checkpoint_preserved", sei_reference_thickness_m=checkpoint.sei_reference_thickness_m,
    )
    other = JouleMj1CCCVEngine(
        candidate=candidate, protocol_history=history, state=checkpoint.native_solution,
        state_provenance=dict(checkpoint.provenance), boundary=checkpoint.boundary,
        pending_handoff=checkpoint.pending_handoff, mechanical_lam_increment_mol=checkpoint.mechanical_lam_increment_mol,
        model_time_s=checkpoint.model_time_s, research_full_nominal_rpt_tail=True, **settings,
    )
    return {"cell8_rpt200": (first, c8_before), "cell8_rpt300": (later, c8_after), "cell9_rpt200": (other, c9_path)}


def _capacity(engine):
    probe = engine.probe_capacity(cycle_index=engine.last_accepted_cycle)
    if not _probe_is_accepted(probe):
        raise ValueError(f"isolated 0.1C probe failed: {probe.get('failure_message')}")
    return float(probe["capacity_ah"])


def _design(states):
    scenarios = {"cell8_rpt200": DS, "cell8_rpt300": (FROZEN_POINT,), "cell9_rpt200": (FROZEN_POINT,)}
    return [(key, initial, checkpoint, ds) for key, (initial, checkpoint) in states.items() for ds in scenarios[key]]


def run(data, results, output):
    output.mkdir(parents=True, exist_ok=False)
    source = json.loads((results / STUDY / "continuous_action/summary.json").read_text())
    states = native_states(data, results)
    chosen = {action.action_id: action for action in action_design() if action.action_id in ("M", "A5")}
    plan = _design(states)
    manifest = {"job_id": os.environ["SLURM_JOB_ID"], "window_cycles": WINDOW, "expected_sensitivity_arms": len(plan) * 2,
                "calibration": "registered-domain sensitivity, no fitted posterior",
                "sources": [{"state": key, "checkpoint": str(path), "log10_d_sei": ds,
                             "baseline_7d_log10": engine.log10_7d_parameters} for key, engine, path, ds in plan],
                "reused_frozen_point": "60493 M/A5 ten-cycle result at cell8_rpt200",
                "telemetry": "local negative solid-minus-electrolyte potential and stoichiometry on solver samples"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    arms = []
    with corrected_spatial_averages(), (output / "cycles.jsonl").open("x", encoding="utf-8") as log:
        nominal, _ = states["cell8_rpt200"]
        branch = nominal.fork_counterfactual(protocol_code="D")
        result = branch.run_cycle(201, explicit_protocol_code="D")
        check_conservation(result, branch)
        archived_d = source["stage1"]["actions"]["D"]
        named_d = {"one_c_capacity_difference_ah": net_discharge_1c(result) - archived_d["one_c_net_discharge_capacity_ah"],
                   "phase_differences_s": {step["phase"]: step["end_time_s"] - step["start_time_s"]
                                           - archived_d["phase_duration_s"][step["phase"]]
                                           for step in result["forward"]["step_results"]}}
        (output / "named_D.json").write_text(json.dumps(named_d, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for key, initial, _, ds in plan:
            for action_name, action in chosen.items():
                arm = {"state": key, "log10_d_sei": ds, "action": action_name, "status": "failed"}
                records = []
                parent = initial._snapshot()
                parent_params = initial.log10_7d_parameters
                try:
                    with warnings.catch_warnings(record=True) as seen_warnings:
                        warnings.simplefilter("always", RuntimeWarning)
                        branch = initial.fork_continuous_actions([action] * WINDOW)
                        vector = (ds, *branch.log10_7d_parameters[1:])
                        branch.parameter_values = apply_li2025_7d_parameters(branch.parameter_values, vector)
                        branch.log10_7d_parameters = vector
                        start = _capacity(branch)
                        for cycle in range(branch.last_accepted_cycle + 1, branch.last_accepted_cycle + WINDOW + 1):
                            row = branch.run_cycle(cycle, explicit_action=action)
                            log.write(json.dumps({"state": key, "log10_d_sei": ds, "action": action_name,
                                                  "record": row}, allow_nan=False) + "\n")
                            log.flush()
                            net_discharge_1c(row)
                            check_conservation(row, branch)
                            records.append(row)
                        end = _capacity(branch)
                        unchanged = initial._snapshot()
                        if (unchanged.state is not parent.state or unchanged.boundary != parent.boundary
                            or unchanged.provenance != parent.provenance or unchanged.model_time_s != parent.model_time_s
                            or initial.log10_7d_parameters != parent_params):
                            raise RuntimeError("sensitivity arm changed the native source state")
                        charge_seconds = math.fsum(step["end_time_s"] - step["start_time_s"] for row in records
                                                   for step in row["forward"]["step_results"] if step["phase"] in FIRST_FOUR_PHASES)
                        arm.update(status="completed", parent_isolated=True, start_probe_ah=start, end_probe_ah=end,
                                   health_loss_mah=(start - end) * 1000.0, mean_charge_minutes=charge_seconds / WINDOW / 60.0,
                                   end_1c_ah=net_discharge_1c(records[-1]), inventory=inventory_change(records))
                except Exception:
                    arm["traceback"] = traceback.format_exc()
                arm["accepted_cycles"] = len(records)
                arm["warnings"] = sorted({str(entry.message) for entry in seen_warnings})
                arms.append(arm)
                with (output / "arms.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(arm, allow_nan=False) + "\n")
    summary = {"completed_arms": sum(arm["status"] == "completed" for arm in arms), "attempted_arms": len(arms),
               "named_D_comparison": named_d, "real_cell_lifetime_gain_verified": False, "verdict_emitted": False}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if summary["completed_arms"] < len(arms):
        raise RuntimeError("one or more sensitivity arms failed; consult arms.jsonl")


def run_a5_to_rpt300(data, results, output):
    """Follow the selected fixed A5 protocol through a native RPT and reload."""
    output.mkdir(parents=True, exist_ok=False)
    m_run = results / C8_RPT300.parents[1]
    archived_m = json.loads((m_run / "run_report.json").read_text())
    initial, reference, input_meta = prepare(data, results)
    if Path(archived_m["source_checkpoint"]).resolve() != Path(input_meta["source_checkpoint"]).resolve():
        raise ValueError("the archived M arm has a different native start")
    if archived_m["seven_d_log10"] != input_meta["seven_d_log10"] or archived_m["rpt_reference"] != input_meta["rpt_reference"]:
        raise ValueError("the archived M arm uses a different 7D vector or RPT reference")
    initial.forward_factory = ResearchForward
    parent = initial._snapshot()
    action = next(point for point in action_design() if point.action_id == "A5")
    branch = initial.fork_continuous_actions([action] * 100)
    report = {"job_id": os.environ["SLURM_JOB_ID"], "status": "running", "stage": "ageing",
              "action": action.to_record(), "input": input_meta, "reused_M_job": archived_m["slurm_job_id"],
              "exact_waveform_match": False, "parameter_truth_available": False, "verdict_emitted": False,
              "release_ready": False, "real_cell_lifetime_gain_verified": False}

    def interrupt(signum, _frame):
        raise KeyboardInterrupt(f"Slurm signal {signum}")

    signal.signal(signal.SIGUSR1, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    _write_json(output / "run_report.json", report)
    records = []
    try:
        with corrected_spatial_averages(), (output / "cycles.jsonl").open("x", encoding="utf-8") as log:
            for cycle in range(201, 301):
                row = branch.run_cycle(cycle, explicit_action=action)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                net_discharge_1c(row)
                check_conservation(row, branch)
                records.append(row)
            report.update(stage="simulated_rpt300", accepted_cycles=len(records), pre_rpt_0p1c_probe_ah=_capacity(branch))
            _write_json(output / "run_report.json", report)
            rpt, checkpoint = branch.run_simulated_rpt(
                rpt_cycle=300, reference=reference, method_contract=load_nominal_rpt_method_contract(),
                checkpoint_dir=output / "rpt_300",
            )
            r = rpt["rpt"]
            report["rpt300"] = {**rpt, "rpt": _compact_rpt(r)}
            expected = nominal_rpt_batch_plan(300, reference)
            if (rpt["status"] != "completed" or not checkpoint or r["full_rpt_protocol_complete"] is not True
                or r["accepted_batch_count"] != expected["batch_count"] or r["completed_step_count"] != expected["step_count"]):
                raise RuntimeError(f"simulated continuous RPT failed: {rpt['status']}")
            for batch in r["batches"]:
                check_conservation(batch, branch)
            report["rpt300"]["net_discharge_ah_by_c_rate"] = rpt_discharge_capacities(r, 300)
            report["stage"] = "reload_and_continue"
            _write_json(output / "run_report.json", report)
            settings = {key: getattr(branch, key) for key in (
                "candidate", "protocol_history", "solver_factory", "var_pts", "amount_tolerance_mol",
                "volume_tolerance_m3", "ec_partial_molar_volume_m3_mol", "max_step_duration", "equation_diagnostic",
                "forward_factory",
            )}
            reloaded = JouleMj1CCCVEngine.from_counterfactual_checkpoint(
                checkpoint, expected_action_history=["M"] * 100 + [action.to_record()] * 100, **settings,
            )
            if (not np.array_equal(reloaded.state.all_ys[-1][:, -1], branch.state.all_ys[-1][:, -1])
                or reloaded.model_time_s != branch.model_time_s or reloaded.boundary != branch.boundary):
                raise ValueError("the continuous checkpoint changed the reloaded RPT300 state")
            after = reloaded.run_cycle(301, explicit_action=action)
            _write_json(output / "reloaded_cycle_301.json", after)
            net_discharge_1c(after)
            check_conservation(after, reloaded)
            if initial._snapshot() != parent:
                raise RuntimeError("A5 rollout changed the source state")

        m_records = [json.loads(line) for line in (m_run / "cycle_records.jsonl").read_text().splitlines()]
        if [row["cycle_number"] for row in m_records] != list(range(201, 301)):
            raise ValueError("archived M arm is missing matched cycles")
        def mean_charge_minutes(rows):
            return math.fsum(step["end_time_s"] - step["start_time_s"] for row in rows
                             for step in row["forward"]["step_results"] if step["phase"] in FIRST_FOUR_PHASES) / len(rows) / 60.0

        report.update(status="completed", stage="paired_simulation", parent_isolated=True,
                      reload_native_equals_live=True, reloaded_completed_cycle=301,
                      mean_charge_minutes={"M": mean_charge_minutes(m_records), "A5": mean_charge_minutes(records)},
                      rpt300_0p1c_ah={"M": archived_m["rpt_300"]["capacity_0p1c_ah"],
                                      "A5": report["rpt300"]["net_discharge_ah_by_c_rate"]["0.1"]},
                      end_1c_ah={"M": net_discharge_1c(m_records[-1]), "A5": net_discharge_1c(records[-1])},
                      ageing_inventory=inventory_change(records), rpt_inventory=inventory_change(r["batches"]))
    except BaseException:
        report.update(status="failed", traceback=traceback.format_exc(), accepted_cycles=len(records),
                      last_accepted_cycle=branch.last_accepted_cycle)
        _write_json(output / "run_report.json", report)
        report["last_accepted_snapshot"] = save_last_accepted(branch, output)
        raise
    finally:
        _write_json(output / "run_report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--long-a5", action="store_true", help="paired A5 RPT300 experiment using the archived M arm")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data")))
    parser.add_argument("--results-dir", type=Path, default=Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results")))
    args = parser.parse_args()
    if args.preflight:
        for key, engine, path, ds in _design(native_states(args.data_dir, args.results_dir)):
            print(key, engine.last_accepted_cycle, engine.log10_7d_parameters, ds, path)
    elif os.environ.get("SLURM_JOB_PARTITION") == "CPUcompute" and os.environ.get("SLURM_CPUS_PER_TASK") == "1":
        if args.long_a5:
            run_a5_to_rpt300(args.data_dir, args.results_dir, args.results_dir / STUDY / "a5_rpt300")
        else:
            run(args.data_dir, args.results_dir, args.results_dir / STUDY / "sensitivity")
    else:
        parser.error("use a one-core CPUcompute allocation for new solves")


if __name__ == "__main__":
    main()
