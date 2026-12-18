#!/usr/bin/env python3
"""Audit fixed-k mechanical exposure drivers on clean cell-conditioned 11D/prior-7D trajectories.

Mechanism screening only: reports causal protocol-stage exposure histories and
history completeness.  It does not fit per-cell thresholds, invert observed
knees, perform formal clean 7D shared-Dc calibration, or claim cell knee prediction.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cccv_simulation.issue39_weibull import audit_damage_histories  # noqa: E402
from cccv_simulation.issue39_weibull_trajectory import (  # noqa: E402
    DRIVER_DEFINITION,
    damage_quantile_cycles,
    extract_mechanical_lam_history,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", required=True, help="CELL_ID::PROTOCOL::CHECKPOINT_JSON::RUN_DIR[::RUN_DIR2...]")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    args = parser.parse_args(argv)
    outputs = [args.output_json.expanduser().resolve(), args.output_csv.expanduser().resolve(), args.plot.expanduser().resolve()]
    for output in outputs:
        if output.exists():
            print(json.dumps({"status": "rejected", "error": f"refusing to overwrite {output}"}))
            return 3
    cases = []
    histories = {}
    rows = []
    for index, item in enumerate(args.case):
        parts = item.split("::")
        if len(parts) < 4:
            print(json.dumps({"status": "rejected", "error": f"bad --case: {item}"}))
            return 2
        cell_id = int(parts[0])
        protocol = parts[1]
        checkpoint_path = Path(parts[2]).expanduser().resolve()
        run_dirs = [Path(p).expanduser().resolve() for p in parts[3:]]
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        initial = float(checkpoint["mechanical_lam_increment_mol"])
        state_dirs = []
        for run_dir in run_dirs:
            candidate = run_dir / "states" / "u0_uniform_k0"
            if not candidate.is_dir():
                candidate = run_dir
            state_dirs.append(candidate)
        history, meta = extract_mechanical_lam_history(
            state_dirs,
            cell_id=cell_id,
            initial_lam_mol=initial,
            start_cycle=int(checkpoint["rpt_cycle"]),
            reference_scale=1.0,
        )
        histories[index] = history
        cycles, damage = history.cumulative_damage()
        for cycle, exposure in zip(cycles[1:], damage[1:]):
            rows.append(
                {
                    "cell_id": cell_id,
                    "protocol_history": protocol,
                    "lineage_tier": "clean_dev51_cell_conditioned_11d_prior7d_mechanism",
                    "cycle": int(cycle),
                    "cumulative_exposure_mol_s": float(exposure),
                }
            )
        stage_summary = []
        for stage_index, (start, end) in enumerate(
            ((101, 200), (201, 300), (301, 400), (401, 500)), start=1
        ):
            stage_history = history.truncated(end)
            stage_cycles, stage_damage = stage_history.cumulative_damage()
            mask = (stage_cycles >= start) & (stage_cycles <= end)
            before_mask = stage_cycles < start
            before_val = float(stage_damage[before_mask][-1]) if np.any(before_mask) else 0.0
            available_cycles = stage_cycles[mask]
            end_val = float(stage_damage[mask][-1]) if np.any(mask) else None
            n_available = int(available_cycles.size)
            stage_summary.append(
                {
                    "stage_index": stage_index,
                    "cycles": [start, end],
                    "available_cycle_range": (
                        [int(available_cycles[0]), int(available_cycles[-1])]
                        if n_available else None
                    ),
                    "n_available_cycles": n_available,
                    "protocol_code": protocol[stage_index] if stage_index < len(protocol) else None,
                    "exposure_start_mol_s": before_val,
                    "exposure_end_mol_s": end_val,
                    "stage_increment_mol_s": None if end_val is None else float(end_val - before_val),
                    "mean_increment_per_active_cycle_mol_s": (
                        None
                        if end_val is None or n_available == 0
                        else float((end_val - before_val) / n_available)
                    ),
                    "note": "stage start delta includes the preceding RPT boundary damage except stage2" if stage_index > 1 else "cycles1-100 not simulated; stage2 is first recorded window",
                }
            )
        last_cycle = int(cycles[-1])
        record_complete = bool(last_cycle >= 500)
        exposure_at = {}
        for c in (101, 200, 300, 400, 500):
            exposure_at[str(c)] = (
                float(history.cumulative_damage(upto_cycle=c)[1][-1])
                if c <= last_cycle
                else None
            )
        cases.append(
            {
                "cell_id": cell_id,
                "protocol_history": protocol,
                "lineage_tier": "clean_dev51_cell_conditioned_11d_prior7d_mechanism",
                "lineage_label": checkpoint.get("provenance", {}).get("lineage_label"),
                "checkpoint_path": str(checkpoint_path),
                "run_dirs": [str(p) for p in run_dirs],
                "start_cycle": int(checkpoint["rpt_cycle"]),
                "end_cycle": last_cycle,
                "trajectory_status": "completed" if record_complete else "failed_partial",
                "trajectory_status_note": (
                    "last recorded cycle >= 500: completed scheduled cycles (may combine original + chunked continuation)"
                    if record_complete
                    else "solver failed mid-trajectory; driver history truncated at last valid cycle, failure retained without blind retry"
                ),
                "history_completeness": {
                    "pre_start_cycles_not_simulated": int(checkpoint["rpt_cycle"]),
                    "conditional_on_rpt100_checkpoint_state": True,
                    "recorded_cycles": [int(cycles[1]), last_cycle],
                },
                "extraction": meta,
                "quantile_cycles": damage_quantile_cycles(history),
                "exposure_at_cycles": exposure_at,
                "total_exposure_mol_s": float(damage[-1]),
                "stages": stage_summary,
            }
        )
    audit = audit_damage_histories(histories, required_cells=list(range(len(cases))))
    payload = {
        "schema_version": 1,
        "artifact_kind": "issue39_clean11d_prior7d_weibull_mechanism_driver_screen",
        "calibration_status": "clean_cell_conditioned_11d_plus_fixed_prior_7d_mechanism_only_no_formal_7d_calibration_or_knee_prediction",
        "note": (
            "11D theta are clean Dev51 RPT100-identified for training cells 54/55/71; 7D is a shared "
            "registered prior-center reference, not cell-conditioned; cycles1-100 not simulated; "
            "no observed knee or future capacity used for driver normalization/fitting; "
            "three training cells have no approved clean holdout and protocols differ, so formal "
            "cross-cell Weibull calibration/prediction is not claimed."
        ),
        "driver_definition": dict(DRIVER_DEFINITION),
        "audit": audit,
        "cases": cases,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["cell_id", "protocol_history", "lineage_tier", "cycle", "cumulative_exposure_mol_s"])
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#257de0", "#f47230", "#00b894"]
    fig, axes = plt.subplots(1, len(cases), figsize=(4.8 * len(cases), 4.0))
    if len(cases) == 1:
        axes = [axes]
    for ax, case, color in zip(axes, cases, colors):
        cell_rows = [row for row in rows if row["cell_id"] == case["cell_id"]]
        xs = [row["cycle"] for row in cell_rows]
        ys = [row["cumulative_exposure_mol_s"] for row in cell_rows]
        ax.plot(xs, ys, lw=2.0, color=color)
        for rpt_cycle in (200, 300, 400):
            ax.axvline(rpt_cycle, color="#9c9c9c", ls="--", lw=0.8)
        status_tag = "complete" if case["trajectory_status"] == "completed" else f"partial to cycle {case['end_cycle']}"
        ax.set_title(f"cell {case['cell_id']} | {case['protocol_history']} | clean 11D + fixed 7D prior | {status_tag}", fontsize=8)
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Fixed-k mechanical exposure (mol.s)")
        ax.grid(True, color="#e6e6e6", lw=0.6)
        ax.tick_params(labelsize=7)
    fig.suptitle("Issue #39 clean cell-conditioned 11D mechanical exposure histories (RPT100-conditioned; cycles101-500)", fontsize=9)
    fig.tight_layout()
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot, dpi=170, bbox_inches="tight", facecolor="white")
    print(json.dumps({"status": "completed", "json": str(args.output_json), "csv": str(args.output_csv), "plot": str(args.plot)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
