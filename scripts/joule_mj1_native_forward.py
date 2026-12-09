"""Continue the archived cell 8 RPT200 native checkpoint along M on one CPU."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import signal
import traceback

from cccv_simulation.cccv_engine import JouleMj1CCCVEngine, _compact_rpt
from cccv_simulation.endpoint_state import save_endpoint_checkpoint
from cccv_simulation.rpt_protocol import load_nominal_rpt_method_contract, nominal_rpt_batch_plan
from cccv_simulation.spatial_average import corrected_spatial_averages
from cccv_simulation.twin_rollout import _internal_diagnostics
from data_processing.mj1_raw_qv import concatenate_cc_cv_discharge_steps, load_rpt_reference_voltages
from results.CCCV.issue33_digital_twin.track_b_physical_smoke.run_physical_smoke import build_cell8_engine


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path("CCCV/issue33_digital_twin/track_b_full_rollout")
OUTPUT = Path("CCCV/issue33_digital_twin/round3/physics/native_forward")


def net_discharge_1c(record):
    steps = [step for step in record["forward"]["step_results"] if step["direction"] == "discharge"]
    if (
        record["accepted_for_continuation"] is not True
        or [step["phase"] for step in steps] != ["discharge_CC", "discharge_CV"]
        or steps[0]["target"]["c_rate"] != 1.0
        or any(step["event_completed"] is not True for step in steps)
    ):
        raise ValueError("missing accepted full 1C CC–CV discharge")
    net = math.fsum(float(step["discharge_capacity_change_ah"]) for step in steps)
    if not math.isfinite(net) or net <= 0:
        raise ValueError("invalid net 1C discharge capacity")
    return net


def prepare(data, results):
    archive = results / ARCHIVE
    experiment = json.loads((archive / "rollout_report.json").read_text())
    if (experiment["status"], str(experiment["job_id"]), experiment["cell_id"]) != ("completed", "60377", 8):
        raise ValueError("the source is not the accepted archived job 60377 for cell 8")
    before = experiment["intervals"][0]["cycle_records"][-1]
    if (before["cycle_number"], before["protocol_code"]) != (200, "M"):
        raise ValueError("the archived pre-RPT discharge is not cell 8 cycle 200 M")
    parent, seed_checkpoint = build_cell8_engine(data, results)
    config_names = (
        "candidate", "protocol_history", "solver_factory", "var_pts", "amount_tolerance_mol",
        "volume_tolerance_m3", "ec_partial_molar_volume_m3_mol", "max_step_duration", "equation_diagnostic",
    )
    checkpoint = archive / "rpt_200/endpoint_checkpoint.json"
    branch = JouleMj1CCCVEngine.from_counterfactual_checkpoint(
        checkpoint, expected_action_history=("M",) * 100,
        **{name: getattr(parent, name) for name in config_names},
    )
    if (branch.cell_id, branch.last_accepted_cycle, branch.protocol_history[:3]) != (8, 200, "DMM"):
        raise ValueError("unexpected cell, cycle, or registered action at the restored checkpoint")
    reference = load_rpt_reference_voltages(8, branch.protocol_history, data_root=data)
    if reference["reference_id"] != experiment["rpt_reference"]:
        raise ValueError("the simulated RPT reference differs from job 60377")
    meta = {
        "source_job_id": 60377, "source_checkpoint": str(checkpoint), "fixed_candidate_seed": str(seed_checkpoint),
        "start_cycle": 200, "end_cycle": 300, "cell_id": 8, "explicit_action": "M",
        "archived_cycle_200_1c_ah": net_discharge_1c(before),
        "seven_d_log10": list(branch.log10_7d_parameters), "rpt_reference": reference["reference_id"],
        "start_model_time_s": branch.model_time_s, "start_boundary": asdict(branch.boundary),
        "start_mechanical_lam_mol": branch.mechanical_lam_increment_mol,
        "amount_tolerance_mol": branch.amount_tolerance_mol, "volume_tolerance_m3": branch.volume_tolerance_m3,
    }
    return branch, reference, meta


def save_last_accepted(branch, output):
    cycle = branch.last_accepted_cycle
    return str(save_endpoint_checkpoint(output / "failed_run_last_accepted_state", {
        "cell_id": 8, "rpt_cycle": cycle,
        "batch": {"kind": "failed_run_last_accepted_state", "cell_id": 8, "rpt_cycle": cycle},
        "provenance": {**branch.state_provenance, "diagnostic_snapshot_of_failed_run": True},
        "solution": branch.state, "boundary": branch.boundary, "handoff": branch._pending_handoff,
        "mechanical_lam_increment_mol": branch.mechanical_lam_increment_mol,
        "model_time_s": branch.model_time_s, "seven_d_log10_values": branch.log10_7d_parameters,
        "sei_reference_thickness_m": branch.sei_reference_thickness_m,
    }))


def check_conservation(record, branch):
    lithium = float(record["whole_cell_lithium_balance_residual_mol"])
    pore = float(record["boundary_update"]["diagnostics"]["physical_pore_volume_conservation_residual_m3"])
    if not math.isfinite(lithium) or abs(lithium) > branch.amount_tolerance_mol:
        raise ValueError("registered whole-cell lithium balance exceeded")
    if not math.isfinite(pore) or abs(pore) > branch.volume_tolerance_m3:
        raise ValueError("registered physical pore-volume balance exceeded")


def run(data, results, output):
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running", "stage": "restore_checkpoint", "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "last_accepted_cycle": None, "probes": {}, "simulated_model_prediction_only": True,
        "release_ready": False, "parameter_truth_available": False, "verdict_emitted": False,
        "exact_waveform_match": False,
    }
    branch = None
    records = []

    def persist():
        pending = output / ".run_report.json"
        pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(output / "run_report.json")

    def probe(cycle):
        report["stage"] = f"probe_{cycle}"
        result = branch.probe_capacity(cycle_index=cycle)
        report["probes"][str(cycle)] = result
        persist()
        if (
            result["status"] != "completed" or result["main_state_isolated"] is not True
            or result["branch_state_isolated"] is not True or branch.last_accepted_cycle != cycle
            or not math.isfinite(float(result["capacity_ah"])) or result["capacity_ah"] <= 0.0
        ):
            raise RuntimeError(f"isolated 0.1C probe failed at cycle {cycle}")

    def alarm(signum, _frame):
        raise KeyboardInterrupt(f"Slurm termination signal {signum}")

    signal.signal(signal.SIGUSR1, alarm)
    signal.signal(signal.SIGTERM, alarm)
    persist()
    try:
        branch, reference, meta = prepare(data, results)
        report.update(meta, last_accepted_cycle=200)
        method = load_nominal_rpt_method_contract()
        with corrected_spatial_averages(), (output / "cycle_records.jsonl").open("x", encoding="utf-8") as log:
            probe(200)
            for cycle in range(201, 301):
                report["stage"] = f"cycle_{cycle}"
                record = branch.run_cycle(cycle, explicit_protocol_code="M")
                records.append(record)
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                report["last_accepted_cycle"] = branch.last_accepted_cycle
                if (record["status"], record["accepted_for_continuation"], record["protocol_code"]) != ("completed", True, "M"):
                    raise RuntimeError(f"cycle {cycle} stopped: {record['status']}")
                check_conservation(record, branch)
                net = net_discharge_1c(record)
                report.setdefault("accepted_1c_ah", {})[str(cycle)] = net
                if cycle == 201:
                    probe(201)
                if cycle % 10 == 0:
                    persist()

            report["stage"] = "simulated_RPT300"
            persist()
            rpt, checkpoint = branch.run_simulated_rpt(
                rpt_cycle=300, reference=reference, method_contract=method, checkpoint_dir=output / "rpt_300",
            )
            detail = rpt["rpt"]
            report["rpt_300"] = {**rpt, "rpt": _compact_rpt(detail)}
            expected = nominal_rpt_batch_plan(300, reference)
            if (
                rpt["status"] != "completed" or not checkpoint or detail["full_rpt_protocol_complete"] is not True
                or tuple(detail["continuation_state_provenance"]["completed_mode_rates"]) != (0.1, 0.5)
                or detail["accepted_batch_count"] != expected["batch_count"]
                or detail["completed_step_count"] != expected["step_count"]
                or branch._counterfactual_action_history != ["M"] * 200
            ):
                raise RuntimeError(f"simulated RPT300 contract failed: {rpt['status']}")
            for batch in detail["batches"]:
                check_conservation(batch, branch)
            steps = detail["capacity_observation_record"]["forward"]["step_results"]
            capacity, _, _ = concatenate_cc_cv_discharge_steps(steps)
            report["rpt_300"]["capacity_0p1c_ah"] = float(capacity[-1] - capacity[0])
            report.update(status="completed", stage="complete", terminal_checkpoint=checkpoint)
    except BaseException:
        report.update(status="failed", traceback=traceback.format_exc())
        persist()
        if branch is not None:
            try:
                report["failed_run_snapshot"] = save_last_accepted(branch, output)
            except Exception:
                report["snapshot_traceback"] = traceback.format_exc()
        raise
    finally:
        if branch is not None:
            report["terminal_diagnostics"] = _internal_diagnostics(branch, [{"cycle_records": records}])
            report["terminal_boundary"] = asdict(branch.boundary)
        persist()


def rpt_discharge_capacities(rpt, cycle):
    results = [step for batch in rpt["batches"] for step in batch["forward"]["step_results"]]
    capacities = {}
    for rate, tag in ((0.1, "0p1c"), (0.5, "0p5c")):
        names = [f"rpt{cycle}_{tag}_full_discharge_cc_00", f"rpt{cycle}_{tag}_full_discharge_cv_01"]
        steps = [step for step in results if step["phase"] in names]
        if [step["phase"] for step in steps] != names or any(step["event_completed"] is not True for step in steps):
            raise ValueError(f"missing {rate}C full-discharge events in simulated RPT{cycle}")
        q = math.fsum(float(step["discharge_capacity_change_ah"]) for step in steps)
        if not math.isfinite(q) or q <= 0.0:
            raise ValueError(f"invalid {rate}C full-discharge capacity in simulated RPT{cycle}")
        capacities[str(rate)] = q
    return capacities


def inventory_change(records):
    diagnostics = [entry["dryout_observables"] for entry in records]
    totals = [entry["loss_increments_mol"] for entry in diagnostics]
    begin = diagnostics[0]["endpoint_values"]
    end = diagnostics[-1]["endpoint_values"]
    return {
        "modeled_loss_increments_mol": {key: math.fsum(item[key] for item in totals) for key in totals[0]},
        "modeled_pool_endpoints_mol": {key: {"start": begin[key][0], "end": end[key][-1],
                                            "change": end[key][-1] - begin[key][0]}
                                      for key in ("electrolyte_lithium_mol", "particle_lithium_mol")},
        "max_abs_whole_cell_lithium_closure_mol": max(abs(item["whole_cell_lithium_balance_residual_mol"]) for item in records),
        "max_abs_physical_pore_volume_closure_m3": max(
            abs(item["boundary_update"]["diagnostics"]["physical_pore_volume_conservation_residual_m3"])
            for item in records
        ),
    }


def score(data, results, output, *, score_path=None):
    """Score the accepted M run against the measured M path after simulation has ended."""
    from cccv_simulation.twin_observation import load_joule_observation_history
    from identification_7d.action_conditioned_degradation import evaluate_1c_cycle_trajectory

    report = json.loads((output / "run_report.json").read_text())
    if (report["status"], report.get("cell_id"), report["last_accepted_cycle"]) != ("completed", 8, 300):
        raise ValueError("a completed cell 8 M continuation is required for the full scientific score")
    records = [json.loads(line) for line in (output / "cycle_records.jsonl").read_text().splitlines()]
    if [(row["cycle_number"], row["protocol_code"]) for row in records] != [(cycle, "M") for cycle in range(201, 301)]:
        raise ValueError("scientific score requires the complete M path")
    history = load_joule_observation_history(cell_id=8, as_of_cycle=300, data_dir=data, include_qv_cycles=(200, 300))
    if any(history.executed_action_by_cycle[cycle] != "M" for cycle in range(200, 301)):
        raise ValueError("the real cell 8 observations do not follow the scored M path")
    observed = {cycle: history.retention_1c_ah[cycle] for cycle in range(200, 301)}
    simulated = {200: report["archived_cycle_200_1c_ah"], **{row["cycle_number"]: net_discharge_1c(row) for row in records}}
    if {str(cycle): simulated[cycle] for cycle in range(201, 301)} != report["accepted_1c_ah"]:
        raise ValueError("accepted capacity rollup differs from the original per-cycle evidence")

    measured = evaluate_1c_cycle_trajectory(observed, start_rpt_cycle=200, predicted_curve=simulated)
    model = evaluate_1c_cycle_trajectory(simulated, start_rpt_cycle=200)
    shape = ("jump_J_mah", "e10_mah", "e10_excess_mah", "slope_10_50_mah_cyc", "slope_50_100_mah_cyc",
             "quadratic_curvature_mah_cyc2", "knee_depth_min_d2_mah")

    archive = json.loads((results / ARCHIVE / "rollout_report.json").read_text())
    h_records = [*archive["cycle_201_reload"]["cycle_records"], *archive["intervals"][1]["cycle_records"]]
    h_curve = {200: simulated[200], **{row["cycle_number"]: net_discharge_1c(row) for row in h_records}}
    h_model = evaluate_1c_cycle_trajectory(h_curve, start_rpt_cycle=200)
    rpts = rpt_discharge_capacities(report["rpt_300"]["rpt"], 300)
    q0_sim_rpt = archive["intervals"][0]["simulated_rpt"]["capacity_0p1c_ah"]
    q0_obs_rpt = history.qv_observations[200].endpoint_capacity_ah
    q1_obs_rpt = history.qv_observations[300].endpoint_capacity_ah
    q0_probe = report["probes"]["200"]["capacity_ah"]
    q1_probe = report["probes"]["201"]["capacity_ah"]
    summary = {
        "slurm_job_id": report["slurm_job_id"], "cell_id": 8, "measured_action": "M", "simulated_action": "M",
        "paired_1c_aging_cycles": 100, "paired_J_boundaries": 1,
        "1c_mae_mah": measured["predicted_mae_mah"], "1c_rmse_mah": measured["predicted_rmse_mah"],
        "1c_bias_mah": 1000.0 * math.fsum(simulated[cycle] - observed[cycle] for cycle in range(201, 301)) / len(records),
        "1c_shape": {key: {"observed": measured[key], "simulated": model[key],
                           "signed_error": model[key] - measured[key]} for key in shape},
        "1c_observed_ah_by_cycle": observed, "1c_simulated_ah_by_cycle": simulated,
        "0p1c_probe_ah": {"200_post_rpt": q0_probe, "201_post_ageing": q1_probe,
                          "change_mah": (q1_probe - q0_probe) * 1000.0},
        "rpt_capacity_ah": {"measured_0p1c": {200: q0_obs_rpt, 300: q1_obs_rpt},
                            "simulated_0p1c": {200: q0_sim_rpt, 300: rpts["0.1"]},
                            "simulated_0p5c": {300: rpts["0.5"]},
                            "0p1c_end_rpt_signed_error_mah": (rpts["0.1"] - q1_obs_rpt) * 1000.0,
                            "0p1c_change_signed_error_mah": ((rpts["0.1"] - q0_sim_rpt) - (q1_obs_rpt - q0_obs_rpt)) * 1000.0},
        "ageing_inventory": inventory_change(records),
        "rpt300_inventory": inventory_change(report["rpt_300"]["rpt"]["batches"]),
        "archived_H_same_start_simulation": {"job_id": 60377, "1c_ah_by_cycle": h_curve,
                                             "1c_shape": {key: h_model[key] for key in shape},
                                             "rpt300_0p1c_ah": archive["intervals"][1]["simulated_rpt"]["capacity_0p1c_ah"]},
        "equivalent_counterfactual_real_observation": False,
        "stage_a_m1_m2_m3_joint_assessment": None,
        "release_ready": False, "parameter_truth_available": False, "verdict_emitted": False,
        "exact_waveform_match": False,
    }
    destination = score_path if score_path is not None else output / "scoring.json"
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"1c_rmse_mah": summary["1c_rmse_mah"], "J": summary["1c_shape"]["jump_J_mah"],
                      "0p1c": summary["rpt_capacity_ah"]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data")))
    parser.add_argument("--results-dir", type=Path, default=Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results")))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="restore and validate inputs without a DFN solve")
    mode.add_argument("--score", action="store_true", help="pair an accepted simulation with real M observations")
    parser.add_argument("--score-output", type=Path, help="optional new output file for offline scoring")
    args = parser.parse_args()
    if args.score_output is not None and not args.score:
        parser.error("--score-output requires --score")
    if args.preflight:
        _, _, meta = prepare(args.data_dir, args.results_dir)
        print(json.dumps({key: meta[key] for key in ("cell_id", "source_job_id", "start_cycle", "rpt_reference", "archived_cycle_200_1c_ah")}, indent=2))
    elif args.score:
        score(args.data_dir, args.results_dir, args.results_dir / OUTPUT, score_path=args.score_output)
    elif os.environ.get("SLURM_JOB_PARTITION") == "CPUcompute" and os.environ.get("SLURM_CPUS_PER_TASK") == "1":
        run(args.data_dir, args.results_dir, args.results_dir / OUTPUT)
    else:
        parser.error("run on one allocated CPUcompute core")


if __name__ == "__main__":
    main()
