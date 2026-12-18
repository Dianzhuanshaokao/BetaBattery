#!/usr/bin/env python3
"""Offline Weibull fixed-reference driver sensitivity over phi_max, m and shared Dc grid.

Mechanism-response only: uses fixed-k mechanical LAM exposure histories, a fixed
absolute Dc grid (not fitted, no observed knee, no future capacity), and does
not claim cell-level knee prediction or clean formal calibration.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cccv_simulation.issue39_weibull import (  # noqa: E402
    predict_knee_cycle,
    weibull_disconnected_fraction,
)
from cccv_simulation.issue39_weibull_trajectory import (  # noqa: E402
    extract_mechanical_lam_history,
)

PHI_MAX_CANDIDATES = (0.05, 0.10, 0.20)
M_CANDIDATES = (2.0, 3.0, 5.0)
DC_GRID = tuple(float(v) for v in np.logspace(1.0, 5.0, 17))
ARMS = ("u0_uniform_k0", "t1_twin_r1", "t2_twin_r4", "t3_twin_lambda3", "u3_uniform_lambda3")
PALETTE = ["#257de0", "#f47230", "#00b894"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weibull-json", action="append", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    parser.add_argument("--threshold-fraction", type=float, default=0.5)
    args = parser.parse_args(argv)
    outputs = [args.output_json.expanduser().resolve(), args.output_csv.expanduser().resolve(), args.plot.expanduser().resolve()]
    for output in outputs:
        if output.exists():
            print(json.dumps({"status": "rejected", "error": f"refusing to overwrite {output}"}))
            return 3
    payloads = [json.loads(Path(p).expanduser().resolve().read_text(encoding="utf-8")) for p in args.weibull_json]
    rows = []
    run_summaries = []
    plotted = {}
    for payload in payloads:
        run_label = f"cell{payload['cell_id']}_{payload['lineage_tier']}_{payload['protocol_history']}"
        run_dir = Path(payload["run_dir"])
        checkpoint = json.loads(Path(payload["checkpoint"]).read_text(encoding="utf-8"))
        initial = float(checkpoint["mechanical_lam_increment_mol"])
        start_cycle = int(payload["start_cycle"])
        end_cycle = int(payload["end_cycle"])
        histories = {}
        run_entry = {
            "run": run_label,
            "cell_id": int(payload["cell_id"]),
            "lineage_tier": payload["lineage_tier"],
            "lineage_label": payload["lineage_label"],
            "protocol_history": payload["protocol_history"],
            "formal_calibration_allowed": bool(payload["formal_calibration_allowed"]),
            "start_cycle": start_cycle,
            "end_cycle": end_cycle,
            "arms": [],
        }
        for arm in ARMS:
            state_dir = run_dir / "states" / arm
            if not state_dir.is_dir():
                continue
            history, meta = extract_mechanical_lam_history(
                state_dir,
                cell_id=int(payload["cell_id"]),
                initial_lam_mol=initial,
                start_cycle=start_cycle,
                reference_scale=1.0,
            )
            histories[arm] = (history, meta)
            cycles_axis, damage_axis = history.cumulative_damage()
            final_damage = float(damage_axis[-1])
            arm_summary = {
                "arm": arm,
                "final_exposure_mol_s": final_damage,
                "raw_actual_lam_loss_mol": float(meta["raw_actual_lam_loss_sum_mol"]),
                "branch_lam_rates_mol_per_s": meta["branch_lam_rates_mol_per_s"],
                "candidate_ranges": [],
            }
            for phi_max in PHI_MAX_CANDIDATES:
                for m in M_CANDIDATES:
                    phi_finals = []
                    crossings = []
                    for dc in DC_GRID:
                        phi = weibull_disconnected_fraction(
                            damage_axis, dc=dc, m=m, phi_max=phi_max
                        )
                        phi_final = float(phi[-1])
                        crossing = predict_knee_cycle(
                            history,
                            dc=dc,
                            m=m,
                            phi_max=phi_max,
                            threshold_fraction=args.threshold_fraction,
                        )
                        phi_finals.append(phi_final)
                        crossings.append(crossing)
                        rows.append(
                            {
                                "run": run_label,
                                "cell_id": int(payload["cell_id"]),
                                "lineage_tier": payload["lineage_tier"],
                                "protocol_history": payload["protocol_history"],
                                "arm": arm,
                                "phi_max": phi_max,
                                "m": m,
                                "dc_mol_s": dc,
                                "final_exposure_mol_s": final_damage,
                                "phi_final": phi_final,
                                "threshold_crossing_cycle": crossing,
                                "crossing_within_available_window": (
                                    crossing is not None and start_cycle < crossing <= end_cycle
                                ),
                            }
                        )
                    within = [
                        dc for dc, crossing in zip(DC_GRID, crossings)
                        if crossing is not None and start_cycle < crossing <= end_cycle
                    ]
                    arm_summary["candidate_ranges"].append(
                        {
                            "phi_max": phi_max,
                            "m": m,
                            "phi_final_at_dc_grid_min": min(phi_finals),
                            "phi_final_at_dc_grid_max": max(phi_finals),
                            "dc_grid_crossing_within_window_min_mol_s": min(within) if within else None,
                            "dc_grid_crossing_within_window_max_mol_s": max(within) if within else None,
                        }
                    )
                    if arm == "t3_twin_lambda3":
                        plotted[(run_label, phi_max, m)] = (phi_finals, crossings)
            run_entry["arms"].append(arm_summary)
        run_entry["final_exposure_by_arm_mol_s"] = {
            arm: float(histories[arm][0].cumulative_damage()[1][-1]) for arm in histories
        }
        run_entry["exposure_ratios_vs_u0"] = {
            arm: float(
                histories[arm][0].cumulative_damage()[1][-1]
                / histories["u0_uniform_k0"][0].cumulative_damage()[1][-1]
            )
            for arm in histories
            if "u0_uniform_k0" in histories
        }
        run_summaries.append(run_entry)
    summary = {
        "schema_version": 1,
        "artifact_kind": "issue39_weibull_fixed_k_offline_dc_sensitivity",
        "calibration_status": "mechanism_response_only_no_formal_cell_prediction_no_knee_fit",
        "note": (
            "Fixed absolute shared Dc grid (mol.s), fixed drive definition from branch mechanical LAM "
            "Li-loss divided by actual branch k_b; no observed knee/future capacity used; no per-cell "
            "lifetime-maximum normalization; synthetic/historical lineage trajectories are not formal "
            "real-cell knee predictions."
        ),
        "driver_units": "mol.s per unit k",
        "dc_grid_mol_s": list(DC_GRID),
        "phi_max_candidates": list(PHI_MAX_CANDIDATES),
        "m_candidates": list(M_CANDIDATES),
        "threshold_fraction": float(args.threshold_fraction),
        "runs": run_summaries,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    # Plot T3 final disconnected fraction vs Dc for each run (rows m, columns run, lines phi_max)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_labels = [r["run"] for r in run_summaries]
    fig, axes = plt.subplots(len(M_CANDIDATES), len(run_labels), figsize=(4.6 * len(run_labels), 3.2 * len(M_CANDIDATES)), sharex=True)
    if len(M_CANDIDATES) == 1:
        axes = np.asarray([axes])
    for col, run_label in enumerate(run_labels):
        for row_idx, m in enumerate(M_CANDIDATES):
            ax = axes[row_idx, col]
            for phi_idx, phi_max in enumerate(PHI_MAX_CANDIDATES):
                key = (run_label, phi_max, m)
                if key not in plotted:
                    continue
                vals = plotted[key][0]
                ax.plot(np.log10(DC_GRID), vals, lw=1.8, color=PALETTE[phi_idx], label=f"phi_max={phi_max:g}")
            ax.grid(True, color="#e6e6e6", lw=0.6)
            ax.set_title(f"{run_label}\nm={m:g}, T3 arm", fontsize=7)
            if col == 0:
                ax.set_ylabel("phi at cycle end", fontsize=7)
            if row_idx == len(M_CANDIDATES) - 1:
                ax.set_xlabel("log10(Dc [mol.s])", fontsize=7)
            ax.tick_params(labelsize=6)
            if row_idx == 0 and col == 0:
                ax.legend(fontsize=6, frameon=False)
    fig.suptitle("Issue #39 offline fixed-k Weibull Dc magnitude sensitivity (mechanism response only; not cell prediction)", fontsize=9)
    fig.tight_layout()
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot, dpi=170, bbox_inches="tight", facecolor="white")
    print(json.dumps({"status": "completed", "json": str(args.output_json), "csv": str(args.output_csv), "plot": str(args.plot)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
