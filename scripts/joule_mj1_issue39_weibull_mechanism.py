#!/usr/bin/env python3
"""Extract Issue #39 mechanical-LAM damage drivers and offline Weibull screening.

Reads completed continuous twin RPT runs, builds nonnegative monotone mechanical
LAM histories per arm, audits causal completeness, and reports relative driver
timing/ratios.  Synthetic-reference and historical-mechanism runs are reported
as mechanism-only evidence; no formal clean cross-cell calibration or prediction
is made here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cccv_simulation.issue39_weibull import (  # noqa: E402
    WeibullModelError,
    audit_damage_histories,
)
from cccv_simulation.issue39_weibull_trajectory import (  # noqa: E402
    DRIVER_DEFINITION,
    damage_quantile_cycles,
    extract_mechanical_lam_history,
)


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0.0:
        return None
    return float(numerator / denominator)


def _quantile_shift(a: dict[str, float | None], b: dict[str, float | None]) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for key, va in a.items():
        vb = b.get(key)
        result[key] = None if va is None or vb is None else float(va - vb)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-scale", type=float, default=1.0)
    parser.add_argument("--start-cycle", type=int, default=None)
    args = parser.parse_args(argv)
    run_dir = args.run_dir.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        print(json.dumps({"status": "rejected", "error": f"refusing to overwrite {output}"}))
        return 3
    summary_path = run_dir / "run_summary.json"
    if not summary_path.is_file():
        print(json.dumps({"status": "rejected", "error": f"run_summary.json missing in {run_dir}"}))
        return 3
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    checkpoint_path = args.checkpoint.expanduser().resolve()
    if not checkpoint_path.is_file():
        print(json.dumps({"status": "rejected", "error": f"checkpoint missing: {checkpoint_path}"}))
        return 3
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    cell_id = int(checkpoint["cell_id"])
    start_cycle = int(args.start_cycle if args.start_cycle is not None else checkpoint["rpt_cycle"])
    initial_lam = float(checkpoint["mechanical_lam_increment_mol"])
    arm_names = [str(item["name"]) for item in summary.get("arms", [])]
    if not arm_names:
        print(json.dumps({"status": "rejected", "error": "no arms in run_summary"}))
        return 3
    histories = {}
    extraction_meta = {}
    for index, arm_name in enumerate(arm_names):
        state_dir = run_dir / "states" / arm_name
        history, meta = extract_mechanical_lam_history(
            state_dir,
            cell_id=index,
            initial_lam_mol=initial_lam,
            start_cycle=start_cycle,
            reference_scale=args.reference_scale,
        )
        histories[index] = history
        extraction_meta[arm_name] = dict(meta, arm=arm_name)
    audit = audit_damage_histories(histories, required_cells=list(range(len(arm_names))))
    arm_reports = []
    quantiles_by_arm = {}
    total_by_arm = {}
    for index, arm_name in enumerate(arm_names):
        history = histories[index]
        cycles, damage = history.cumulative_damage()
        total = float(damage[-1])
        total_by_arm[arm_name] = total
        quantiles = damage_quantile_cycles(history)
        quantiles_by_arm[arm_name] = quantiles
        increments = list(history.delta_damage)
        arm_reports.append(
            {
                "arm": arm_name,
                "extraction": extraction_meta[arm_name],
                "audit": audit["cells"][str(index)],
                "total_damage_mol": total,
                "normalized_total_damage": float(total / args.reference_scale),
                "quantile_cycles": quantiles,
                "increment_mean_mol": float(sum(increments) / len(increments)),
                "increment_max_mol": float(max(increments)),
                "increment_min_mol": float(min(increments)),
                "cycle_series_points": int(cycles.size),
            }
        )
    comparisons = {}
    pairs = (
        ("t1_vs_u0", "t1_twin_r1", "u0_uniform_k0"),
        ("t3_vs_u3", "t3_twin_lambda3", "u3_uniform_lambda3"),
        ("t2_vs_u0", "t2_twin_r4", "u0_uniform_k0"),
    )
    for label, treatment, control in pairs:
        if treatment in total_by_arm and control in total_by_arm:
            comparisons[label] = {
                "treatment": treatment,
                "control": control,
                "total_damage_ratio": _ratio(total_by_arm[treatment], total_by_arm[control]),
                "quantile_cycle_shift_treatment_minus_control": _quantile_shift(
                    quantiles_by_arm[treatment], quantiles_by_arm[control]
                ),
            }
    payload = {
        "schema_version": 1,
        "artifact_kind": "issue39_weibull_mechanism_driver_screen",
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "cell_id": cell_id,
        "protocol_history": summary.get("protocol_history"),
        "lineage_tier": summary.get("lineage_tier"),
        "lineage_label": summary.get("lineage_label"),
        "formal_calibration_allowed": bool(summary.get("formal_calibration_allowed", False)),
        "formal_prediction_claim": False,
        "calibration_status": (
            "mechanism_only_no_formal_cross_cell_calibration_or_prediction"
            if not summary.get("formal_calibration_allowed", False)
            else "clean_lineage_driver_extraction_only_no_fit_performed"
        ),
        "driver_units": DRIVER_DEFINITION["units"],
        "driver_definition": dict(DRIVER_DEFINITION),
        "raw_vs_fixed_reference_note": (
            "driver_audit per arm reports both raw actual-parameter mechanical LAM loss (mol, k-weighted) "
            "and the fixed-reference exposure computed by dividing each branch increment by its actual k_b "
            "(mol.s); only the fixed-reference exposure is used for DamageHistory/Weibull comparisons"
        ),
        "reference_scale": float(args.reference_scale),
        "start_cycle": start_cycle,
        "end_cycle": int(summary.get("end_cycle", arm_reports[0]["extraction"]["last_cycle"])),
        "history_completeness": {
            "history_starts_at_checkpoint_cycle": start_cycle,
            "pre_start_cycles_not_simulated": int(start_cycle),
            "within_window_cycle_gaps": audit.get("cells_with_history_gaps", []),
            "conditional_on_checkpoint_state": True,
            "all_required_arms_present": len(audit.get("cells_missing", [])) == 0,
            "note": (
                "cycles 1..start_cycle were not simulated in this RPT100-anchored run; "
                "D=0 is defined at the checkpoint cycle and driver histories are conditional "
                "on the saved checkpoint state, not full BOL histories"
            ),
        },
        "checkpoint_seven_d_log10_values": checkpoint.get("seven_d_log10_values"),
        "audit": audit,
        "arms": arm_reports,
        "arm_comparisons": comparisons,
        "weibull_sensitivity_note": (
            "For fixed candidate phi_max in {0.05,0.10,0.20} and m in {2,3,5}, "
            "phi(D)/phi_max = 1-exp(-(D/Dc)^m) is a monotone transform of the reported "
            "cumulative damage D; relative arm ordering and arm damage ratios are "
            "independent of Dc, m and phi_max. Absolute predicted knee cycles require a "
            "shared Dc calibrated only on clean-registered training trajectories; no "
            "such calibration or knee fit is performed on synthetic/historical mechanism runs."
        ),
        "candidate_grid_not_fitted": {
            "phi_max": [0.05, 0.10, 0.20],
            "m": [2, 3, 5],
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "completed", "output": str(output), "arms": arm_names}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
