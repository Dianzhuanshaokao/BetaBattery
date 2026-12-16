"""Pair existing simulated normal-cycle 1C discharge capacities with dev retention."""

import argparse
import json
import os
from pathlib import Path
import re

import numpy as np

from cccv_simulation.twin_observation import load_joule_observation_history
from identification_7d.action_conditioned_degradation import evaluate_1c_cycle_trajectory


ROOT = Path(__file__).resolve().parents[4]
DATA = Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data"))
RESULTS = Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results"))
FORECASTS = RESULTS / "CCCV/stage_a_wave7/dev15_dual_k20_k50_b0fix/intervals"
OUTPUT = RESULTS / "CCCV/issue33_digital_twin/round2/archived_1c_pairs.json"
SHAPE_METRICS = (
    "e10_mah", "e10_excess_mah", "slope_10_50_mah_cyc", "slope_50_100_mah_cyc",
    "accel_mah_cyc", "quadratic_curvature_mah_cyc2", "knee_depth_min_d2_mah",
)


def capacity(record):
    steps = [step for step in record["forward"]["step_results"] if step["direction"] == "discharge"]
    if (
        record["accepted_for_continuation"] is not True
        or [step["phase"] for step in steps] != ["discharge_CC", "discharge_CV"]
        or steps[0]["target"]["c_rate"] != 1.0
        or not all(step["event_completed"] is True for step in steps)
    ):
        raise ValueError("no accepted normal 1C CC-CV discharge")
    return sum(float(step["discharge_capacity_change_ah"]) for step in steps)


def main(output_path=OUTPUT):
    dev = set(json.loads((ROOT / "configs/internal/sbi_0p1c_real_split.json").read_text())["cell_ids"]["development"])
    forecasts = sorted(FORECASTS.glob("*/cccv_interval_report.json"))
    pairs, excluded = [], []
    for path in forecasts:
        match = re.search(r"_cell_(\d+)_rpt_(\d+)_(\d+)$", path.parent.name)
        if not match or int(match[1]) not in dev:
            raise ValueError(f"archive interval identity is outside the development cohort: {path.parent.name}")
        cell, start, end = map(int, match.groups())
        run = json.loads(path.read_text())
        if (run["cell_id"], run["start_rpt_cycle"], run["end_rpt_cycle"]) != (cell, start, end):
            raise ValueError(f"archive interval identity disagrees with report: {path.parent.name}")
        observed = load_joule_observation_history(
            cell_id=cell, as_of_cycle=end, data_dir=DATA, include_qv_cycles=(),
        )
        records = run["cycle_records"]
        if [r["cycle_number"] for r in records] != list(range(start + 1, end + 1)):
            excluded.append({"cell": cell, "start_cycle": start, "reason": "incomplete_cycle_records"})
            continue
        if any(r["protocol_code"] != observed.executed_action_by_cycle[r["cycle_number"]] for r in records):
            excluded.append({"cell": cell, "start_cycle": start, "reason": "protocol_mismatch"})
            continue
        simulated = {r["cycle_number"]: capacity(r) for r in records}
        actual = {cycle: observed.retention_1c_ah[cycle] for cycle in range(start, end + 1)}
        obs_shape = evaluate_1c_cycle_trajectory(actual, start_rpt_cycle=start, predicted_curve=simulated)
        sim_shape = evaluate_1c_cycle_trajectory(simulated, start_rpt_cycle=start, include_rpt_jump=False)
        errors = np.array([simulated[c] - actual[c] for c in simulated]) * 1000.0
        pairs.append({
            "cell": cell, "start_cycle": start, "protocol": records[0]["protocol_code"],
            "capacity_rmse_mah": obs_shape["predicted_rmse_mah"],
            "mean_bias_mah": float(errors.mean()),
            "capacity_change_rmse_mah": float(np.sqrt(np.mean((errors - errors[0]) ** 2))),
            "observed_jump_mah": obs_shape["jump_J_mah"],
            "simulated_jump_mah": None,
            "observed": {k: obs_shape[k] for k in SHAPE_METRICS},
            "simulated": {k: sim_shape[k] for k in SHAPE_METRICS},
            "simulated_normal_1c_ah": list(simulated.values()),
            "observed_normal_1c_ah": [actual[c] for c in simulated],
        })

    if not pairs:
        raise ValueError("no comparable archived intervals")
    cells = sorted({row["cell"] for row in pairs})

    def cell_weighted(values):
        by_cell = [np.mean([v for row, v in zip(pairs, values, strict=True) if row["cell"] == c]) for c in cells]
        return float(np.mean(by_cell))

    output = {
        "archive": str(FORECASTS.relative_to(RESULTS)),
        "assimilation": "historical_wave7_K20_K50_native_within_interval",
        "requested_intervals": len(forecasts),
        "paired_intervals": len(pairs),
        "paired_cells": len(cells),
        "paired_jumps": 0,
        "jump_exclusion": "archive lacks the prior 1C simulated cycle in each independently started interval",
        "cell_weighted_mean_curve_rmse_mah": cell_weighted([p["capacity_rmse_mah"] for p in pairs]),
        "cell_weighted_mean_change_rmse_mah": cell_weighted([p["capacity_change_rmse_mah"] for p in pairs]),
        "cell_weighted_mean_bias_mah": cell_weighted([p["mean_bias_mah"] for p in pairs]),
        "cell_weighted_absolute_shape_errors": {
            k: cell_weighted([abs(row["simulated"][k] - row["observed"][k]) for row in pairs])
            for k in SHAPE_METRICS
        },
        "exclusions": excluded,
        "pairs": pairs,
    }
    with output_path.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    main(parser.parse_args().output)
