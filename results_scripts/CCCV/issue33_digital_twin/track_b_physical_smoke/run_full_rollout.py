"""Run the authorized cell_8 M→H test on one CPUcompute core."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
import traceback

import numpy as np

from cccv_simulation.cccv_engine import JouleMj1CCCVEngine, _compact_rpt
from cccv_simulation.rpt_protocol import load_nominal_rpt_method_contract, nominal_rpt_batch_plan
from cccv_simulation.spatial_average import corrected_spatial_averages
from cccv_simulation.twin_rollout import _internal_diagnostics, run_multi_interval_counterfactual_rollout
from data_processing.mj1_raw_qv import concatenate_cc_cv_discharge_steps, load_rpt_reference_voltages
from run_physical_smoke import build_cell8_engine


def record_interval(interval, engine):
    entry = {key: value for key, value in interval.items() if key != "simulated_rpt"}
    entry["diagnostics"] = _internal_diagnostics(engine, (interval,))
    rpt = interval.get("simulated_rpt")
    if rpt is not None:
        entry["simulated_rpt"] = {**rpt, "rpt": _compact_rpt(rpt["rpt"])}
        if rpt["status"] == "completed":
            steps = rpt["rpt"]["capacity_observation_record"]["forward"]["step_results"]
            capacity, _, _ = concatenate_cc_cv_discharge_steps(steps)
            entry["simulated_rpt"]["capacity_0p1c_ah"] = float(capacity[-1] - capacity[0])
    return entry


def final_state(engine):
    return np.asarray(engine.state.all_ys[-1][:, -1])


def comparison(live, reloaded):
    y_live, y_reload = final_state(live), final_state(reloaded)
    return {
        "same_cycle": live.last_accepted_cycle == reloaded.last_accepted_cycle,
        "same_native_state": bool(np.array_equal(y_live, y_reload)),
        "native_state_close": bool(np.allclose(y_live, y_reload, rtol=1e-9, atol=1e-10)),
        "max_abs_scaled_state_difference": float(np.max(np.abs(y_live - y_reload))),
        "same_model_time": live.model_time_s == reloaded.model_time_s,
        "model_time_difference_s": abs(live.model_time_s - reloaded.model_time_s),
        "same_boundary": live.boundary == reloaded.boundary,
        "same_handoff": live._pending_handoff == reloaded._pending_handoff,
        "same_mechanical_lam": live.mechanical_lam_increment_mol == reloaded.mechanical_lam_increment_mol,
        "same_sei_reference": live.sei_reference_thickness_m == reloaded.sei_reference_thickness_m,
        "same_action_history": live._counterfactual_action_history == reloaded._counterfactual_action_history,
    }


def main():
    started = time.perf_counter()
    root = Path(__file__).resolve().parents[4]
    data = Path(os.environ.get("BETABATTERY_DATA_DIR", root / "data"))
    results = Path(os.environ.get("BETABATTERY_RESULTS_DIR", root / "results"))
    output = results / "CCCV/issue33_digital_twin/track_b_full_rollout"
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "cell_id": 8,
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "action_sequence": ["M", "H"],
        "future_real_observations_read": False,
        "simulated_model_prediction_only": True,
        "real_cell_policy_ranking_verified": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "release_ready": False,
        "intervals": [],
    }

    def persist():
        report["elapsed_seconds"] = time.perf_counter() - started
        pending = output / ".rollout_report.json"
        pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        pending.replace(output / "rollout_report.json")
        print(f"{report['status']}: {report.get('phase')}", flush=True)

    try:
        parent, checkpoint = build_cell8_engine(data, results)
        parent_snapshot = parent._snapshot()
        report["start_checkpoint"] = str(checkpoint)
        report["seven_d_log10"] = list(parent.log10_7d_parameters)
        reference = load_rpt_reference_voltages(8, parent.protocol_history, data_root=data)
        method = load_nominal_rpt_method_contract()
        report["rpt_reference"] = reference["reference_id"]
        plan = nominal_rpt_batch_plan(200, reference)
        report["expected_rpt_batches"] = plan["batch_count"]
        report["expected_rpt_steps"] = plan["step_count"]

        with corrected_spatial_averages():
            report["phase"] = "M_to_RPT200"
            persist()
            first = run_multi_interval_counterfactual_rollout(
                parent, interval_actions=("M",), cycles_per_interval=100,
                rpt_reference=reference, rpt_method_contract=method, checkpoint_dir=str(output),
            )
            live = first["belief_state"].physical_state_ref
            report["intervals"].extend(record_interval(interval, live) for interval in first["intervals"])
            if first["status"] != "completed":
                raise RuntimeError(first["status"])

            report["phase"] = "reload_RPT200_and_compare_cycle_201"
            persist()
            reload_kwargs = {
                key: getattr(parent, key) for key in (
                    "candidate", "protocol_history", "solver_factory", "var_pts",
                    "amount_tolerance_mol", "volume_tolerance_m3", "ec_partial_molar_volume_m3_mol",
                    "max_step_duration", "equation_diagnostic",
                )
            }
            reloaded = JouleMj1CCCVEngine.from_counterfactual_checkpoint(
                first["belief_state"].checkpoint_ref, expected_action_history=("M",) * 100, **reload_kwargs,
            )
            report["reload_at_200"] = comparison(live, reloaded)
            live_step = live.run_counterfactual_interval(cycles=1, protocol_code="H")
            reload_step = reloaded.run_counterfactual_interval(cycles=1, protocol_code="H")
            report["cycle_201_live"] = record_interval(live_step, live)
            report["cycle_201_reload"] = record_interval(reload_step, reloaded)
            if live_step["status"] != "completed" or reload_step["status"] != "completed":
                raise RuntimeError("cycle_201_continuation_failed")
            report["resume_at_201"] = comparison(live, reloaded)
            if any(value is False for key, value in report["reload_at_200"].items() if key.startswith("same_")):
                raise RuntimeError("checkpoint differs immediately after reload")
            resume = report["resume_at_201"]
            if (
                not resume["native_state_close"]
                or resume["model_time_difference_s"] > 1e-6
                or not resume["same_cycle"]
                or not resume["same_action_history"]
                or not resume["same_sei_reference"]
                or abs(live.mechanical_lam_increment_mol - reloaded.mechanical_lam_increment_mol) > parent.amount_tolerance_mol
            ):
                raise RuntimeError("reloaded continuation differs at cycle 201")

            report["phase"] = "H_to_RPT300"
            persist()
            second = run_multi_interval_counterfactual_rollout(
                reloaded, interval_actions=("H",), cycles_per_interval=99,
                rpt_reference=reference, rpt_method_contract=method, checkpoint_dir=str(output),
            )
            terminal = second["belief_state"].physical_state_ref
            report["intervals"].extend(record_interval(interval, terminal) for interval in second["intervals"])
            report["final_cycle"] = terminal.last_accepted_cycle
            report["parent_isolated"] = parent._snapshot() == parent_snapshot
            if second["status"] != "completed":
                raise RuntimeError(second["status"])
            if not report["parent_isolated"] or terminal._counterfactual_action_history != ["M"] * 100 + ["H"] * 100:
                raise RuntimeError("incorrect parent isolation or final executed history")
            report["status"] = "completed"
    except Exception:
        report["status"] = "failed"
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        persist()


if __name__ == "__main__":
    main()
