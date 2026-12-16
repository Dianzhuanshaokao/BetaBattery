#!/usr/bin/env python3
"""Offline Weibull Dc/m/phi_max sensitivity on clean cell-conditioned 11D drivers.

Uses the same pre-fixed absolute shared Dc grid and candidate grid as the
synthetic/historical screening; compares clean trajectories in the common
observed window cycles101-242 (all cells available) and full available window
separately.  Mechanism response only; no Dc fitting, no observed-knee use, no
per-cell lifetime-max normalization, no capacity prediction claim.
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

from cccv_simulation.issue39_weibull import predict_knee_cycle, weibull_disconnected_fraction  # noqa: E402
from cccv_simulation.issue39_weibull_trajectory import extract_mechanical_lam_history  # noqa: E402

PHI_MAX_CANDIDATES = (0.05, 0.10, 0.20)
M_CANDIDATES = (2.0, 3.0, 5.0)
DC_GRID = tuple(float(v) for v in np.logspace(1.0, 5.0, 17))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", required=True, help="CELL_ID::PROTOCOL::CHECKPOINT::STATE_DIR[::STATE_DIR2...]")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    parser.add_argument("--common-end-cycle", type=int, default=242)
    args = parser.parse_args(argv)
    outputs = [args.output_json.expanduser().resolve(), args.output_csv.expanduser().resolve(), args.plot.expanduser().resolve()]
    for output in outputs:
        if output.exists():
            print(json.dumps({"status": "rejected", "error": f"refusing to overwrite {output}"}))
            return 3
    rows = []
    cases_payload = []
    for item in args.case:
        parts = item.split("::")
        if len(parts) < 4:
            print(json.dumps({"status": "rejected", "error": f"bad --case: {item}"}))
            return 2
        cell_id = int(parts[0]); protocol = parts[1]
        checkpoint_path = Path(parts[2]).expanduser().resolve()
        state_dirs = [Path(p).expanduser().resolve() for p in parts[3:]]
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        initial = float(checkpoint["mechanical_lam_increment_mol"])
        history, meta = extract_mechanical_lam_history(
            state_dirs, cell_id=cell_id, initial_lam_mol=initial, start_cycle=100, reference_scale=1.0
        )
        last_cycle = int(meta["last_cycle"])
        common_history = history.truncated(args.common_end_cycle) if last_cycle >= args.common_end_cycle else history
        cycles, damage = common_history.cumulative_damage()
        full_cycles, full_damage = history.cumulative_damage()
        case = {
            "cell_id": cell_id,
            "protocol_history": protocol,
            "checkpoint": str(checkpoint_path),
            "state_dirs": [str(p) for p in state_dirs],
            "first_cycle": int(meta["first_cycle"]),
            "last_cycle": last_cycle,
            "n_snapshots": int(meta["n_snapshots"]),
            "pre_start_cycles_not_simulated": 100,
            "conditional_on_rpt100_checkpoint_state": True,
            "driver_definition_units": "mol.s per unit LAM rate coefficient",
            "driver_rates": meta["branch_lam_rates_mol_per_s"],
            "driver_weights": meta["branch_weights"],
            "full_window_exposure_mol_s": float(full_damage[-1]),
            "common_window": [101, int(cycles[-1])],
            "common_window_exposure_mol_s": float(damage[-1]),
            "common_window_available": bool(last_cycle >= args.common_end_cycle),
            "candidate_ranges_common_window": [],
        }
        for phi_max in PHI_MAX_CANDIDATES:
            for m in M_CANDIDATES:
                phi_finals = []
                crossings_common = []
                for dc in DC_GRID:
                    phi = weibull_disconnected_fraction(damage, dc=dc, m=m, phi_max=phi_max)
                    phi_final = float(phi[-1])
                    crossing = predict_knee_cycle(
                        common_history, dc=dc, m=m, phi_max=phi_max, threshold_fraction=0.5
                    )
                    phi_finals.append(phi_final)
                    crossings_common.append(crossing)
                    # Full-available-window response recorded only as diagnostic for this cell, never mixed across cells.
                    phi_full = weibull_disconnected_fraction(full_damage, dc=dc, m=m, phi_max=phi_max)
                    crossing_full = predict_knee_cycle(
                        history, dc=dc, m=m, phi_max=phi_max, threshold_fraction=0.5
                    )
                    rows.append(
                        {
                            "cell_id": cell_id,
                            "protocol_history": protocol,
                            "phi_max": phi_max,
                            "m": m,
                            "dc_mol_s": dc,
                            "common_window": "101-242",
                            "common_exposure_mol_s": float(damage[-1]),
                            "phi_final_common": phi_final,
                            "crossing_cycle_common": crossing,
                            "crossing_within_common_window": bool(crossing is not None and 101 < crossing <= int(cycles[-1])),
                            "available_last_cycle": last_cycle,
                            "phi_final_available": float(phi_full[-1]),
                            "crossing_cycle_available": crossing_full,
                        }
                    )
                within = [dc for dc, crossing in zip(DC_GRID, crossings_common) if crossing is not None and 101 < crossing <= int(cycles[-1])]
                case["candidate_ranges_common_window"].append(
                    {
                        "phi_max": phi_max,
                        "m": m,
                        "phi_final_at_dc_grid_min": min(phi_finals),
                        "phi_final_at_dc_grid_max": max(phi_finals),
                        "dc_grid_crossing_within_common_min_mol_s": min(within) if within else None,
                        "dc_grid_crossing_within_common_max_mol_s": max(within) if within else None,
                    }
                )
        cases_payload.append(case)
    payload = {
        "schema_version": 1,
        "artifact_kind": "issue39_clean11d_offline_dc_sensitivity",
        "calibration_status": "mechanism_response_only_no_formal_dc_fit_no_clean_7d_holdout_prediction",
        "driver_definition": "fixed-k mechanical exposure Delta_E=sum_branch(Delta_lam_branch/k_branch), mol.s",
        "note": (
            "all three clean trajectories share fixed registered 7D prior center and k0; 11D theta cell-conditioned; "
            "common window101-242 used for cross-cell comparison to avoid partial-endpoint bias; D=0 at RPT100, cycles1-100 missing; "
            "pre-fixed absolute shared Dc grid (not normalized by per-cell lifetime maximum); no observed knee used; "
            "offline phi is not a capacity prediction"
        ),
        "dc_grid_mol_s": list(DC_GRID),
        "phi_max_candidates": list(PHI_MAX_CANDIDATES),
        "m_candidates": list(M_CANDIDATES),
        "threshold_fraction": 0.5,
        "common_end_cycle": int(args.common_end_cycle),
        "cases": cases_payload,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#257de0", "#f47230", "#00b894"]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), sharey=False)
    for ax, phi_max, color in zip(axes, PHI_MAX_CANDIDATES, colors):
        for case in cases_payload:
            subset = [r for r in rows if r["cell_id"] == case["cell_id"] and abs(r["phi_max"] - phi_max) < 1e-12 and abs(r["m"] - 3.0) < 1e-12]
            ax.plot(np.log10(DC_GRID), [r["phi_final_common"] for r in subset], lw=1.8, color=colors[cases_payload.index(case)], label=f"cell {case['cell_id']} {case['protocol_history']}")
        ax.set_title(f"phi_max={phi_max:g}, m=3, common window101-242", fontsize=8)
        ax.set_xlabel("log10(Dc [mol.s])")
        ax.set_ylabel("phi at cycle242 (common window)")
        ax.grid(True, color="#e6e6e6", lw=0.6)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, frameon=False)
    fig.suptitle("Issue #39 clean 11D+prior-7D fixed-k Weibull Dc magnitude sensitivity (mechanism only; not cell prediction)", fontsize=9)
    fig.tight_layout()
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot, dpi=170, bbox_inches="tight", facecolor="white")
    print(json.dumps({"status": "completed", "json": str(args.output_json), "csv": str(args.output_csv), "plot": str(args.plot)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
