"""Summaries and figures for Issue #37 local-LAM ablation outputs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _variable(record: Mapping[str, Any], branch_index: int, name: str, stat: str = "mean") -> float | None:
    branches = record.get("diagnostics", {}).get("branches", [])
    if branch_index >= len(branches):
        return None
    variables = branches[branch_index].get("variables", {})
    entry = variables.get(name)
    if not isinstance(entry, Mapping):
        return None
    value = entry.get(stat)
    return None if value is None else float(value)


def _branch_current_share(record: Mapping[str, Any], branch_index: int) -> float | None:
    branches = record.get("diagnostics", {}).get("branches", [])
    if branch_index >= len(branches):
        return None
    value = branches[branch_index].get("current_share")
    return None if value is None else float(value)


def _branch_current(record: Mapping[str, Any], branch_index: int) -> float | None:
    branches = record.get("diagnostics", {}).get("branches", [])
    if branch_index >= len(branches):
        return None
    return float(branches[branch_index]["current_a"])


def _branch_voltage(record: Mapping[str, Any], branch_index: int) -> float | None:
    branches = record.get("diagnostics", {}).get("branches", [])
    if branch_index >= len(branches):
        return None
    return float(branches[branch_index]["voltage_v"])


def _initial_variable(arm: Mapping[str, Any], branch_index: int, name: str, stat: str = "mean") -> float | None:
    return _variable({"diagnostics": arm.get("initial_diagnostics", {})}, branch_index, name, stat)


def summarize_arm(arm: Mapping[str, Any]) -> dict[str, Any]:
    cycles = list(arm["cycles"])
    caps = np.asarray([float(c["discharge_capacity_mah"]) for c in cycles])
    cycle_numbers = [int(c["cycle_number"]) for c in cycles]
    n = caps.size
    summary: dict[str, Any] = {
        "name": arm["name"],
        "weights": arm["weights"],
        "lam_log10": arm["lam_log10"],
        "lam_ratio_to_base": arm["lam_ratio_to_base"],
        "area_weighted_mean_lam_ratio": float(
            arm["area_weighted_mean_lam"] / arm["base_lam_value"]
        )
        if "base_lam_value" in arm
        else None,
        "cycle_numbers": cycle_numbers,
        "discharge_capacity_mah": caps.tolist(),
        "wall_time_s": arm["wall_time_s"],
    }
    if n >= 2:
        summary["capacity_first_mah"] = float(caps[0])
        summary["capacity_last_mah"] = float(caps[-1])
        summary["capacity_fade_mah"] = float(caps[0] - caps[-1])
        early_end = min(n - 1, 9)
        summary["early_fade_to_cycle10_mah"] = float(caps[0] - caps[early_end])
        summary["early_fade_cycles"] = int(early_end)
        late_start = max(0, n - 10)
        summary["late_fade_mah"] = float(caps[late_start] - caps[-1])
        summary["late_fade_cycles"] = int(n - 1 - late_start)
        slopes = np.diff(caps)
        summary["fade_per_cycle_mah"] = (-slopes).tolist()
        summary["linear_slope_mah_per_cycle"] = float(
            np.polyfit(np.arange(n, dtype=float), caps, 1)[0]
        )
        if n >= 4:
            coeff = np.polyfit(np.arange(n, dtype=float), caps, 2)
            summary["quadratic_coefficient_mah_per_cycle2"] = float(coeff[0])
    # Twin branch diagnostics at the end of each phase/cycle.
    n_branches = len(arm["weights"])
    if n_branches == 2:
        share_deviation = []
        voltage_mismatch = []
        lam_ratio = []
        branch_lam_increments = []
        branch_active_changes = []
        plating_overpotentials = []
        branch_plating_increments = []
        for record in arm.get("phase_records", []):
            total = float(record["diagnostics"]["total_current_a"])
            w0, w1 = [float(w) for w in arm["weights"]]
            if abs(total) > 1e-6:
                share0 = _branch_current_share(record, 0)
                share1 = _branch_current_share(record, 1)
                if share0 is not None and share1 is not None:
                    share_deviation.append(
                        {
                            "cycle": int(record["cycle_number"]),
                            "phase": record["phase"],
                            "branch_0_share_minus_weight": share0 - w0,
                            "branch_1_share_minus_weight": share1 - w1,
                            "abs_deviation": 0.5 * (abs(share0 - w0) + abs(share1 - w1)),
                        }
                    )
            v0 = _branch_voltage(record, 0)
            v1 = _branch_voltage(record, 1)
            if v0 is not None and v1 is not None:
                voltage_mismatch.append(abs(v0 - v1))
            lam0 = _variable(record, 0, "Loss of lithium due to loss of active material in negative electrode [mol]")
            lam1 = _variable(record, 1, "Loss of lithium due to loss of active material in negative electrode [mol]")
            lam0_init = _initial_variable(arm, 0, "Loss of lithium due to loss of active material in negative electrode [mol]")
            lam1_init = _initial_variable(arm, 1, "Loss of lithium due to loss of active material in negative electrode [mol]")
            if None not in (lam0, lam1, lam0_init, lam1_init):
                inc0 = (lam0 - lam0_init) / w0
                inc1 = (lam1 - lam1_init) / w1
                branch_lam_increments.append(
                    {
                        "cycle": int(record["cycle_number"]),
                        "phase": record["phase"],
                        "branch_0_areal_mol": float(inc0),
                        "branch_1_areal_mol": float(inc1),
                        "ratio_b1_over_b0": float(inc1 / inc0) if abs(inc0) > 1e-30 else None,
                    }
                )
            for b_index in (0, 1):
                active = _variable(record, b_index, "Negative electrode active material volume fraction")
                active_init = _initial_variable(arm, b_index, "Negative electrode active material volume fraction")
                plat_v = _variable(record, b_index, "X-averaged negative electrode lithium plating reaction overpotential [V]", "min")
                plat_loss = _variable(record, b_index, "Loss of lithium to negative lithium plating [mol]")
                plat_loss_init = _initial_variable(arm, b_index, "Loss of lithium to negative lithium plating [mol]")
                if active is not None and active_init is not None:
                    branch_active_changes.append(
                        {
                            "cycle": int(record["cycle_number"]),
                            "phase": record["phase"],
                            "branch": b_index,
                            "active_material_change": active - active_init,
                        }
                    )
                if plat_v is not None:
                    plating_overpotentials.append(
                        {
                            "cycle": int(record["cycle_number"]),
                            "phase": record["phase"],
                            "branch": b_index,
                            "plating_overpotential_min_v": plat_v,
                        }
                    )
                if plat_loss is not None and plat_loss_init is not None:
                    branch_plating_increments.append(
                        {
                            "cycle": int(record["cycle_number"]),
                            "phase": record["phase"],
                            "branch": b_index,
                            "plating_loss_increment_mol": plat_loss - plat_loss_init,
                        }
                    )
        summary["current_share_deviation"] = share_deviation
        summary["max_abs_voltage_mismatch_v"] = max(voltage_mismatch) if voltage_mismatch else None
        summary["branch_lam_increments"] = branch_lam_increments
        summary["branch_active_material_changes"] = branch_active_changes
        summary["plating_overpotentials"] = plating_overpotentials
        summary["branch_plating_increments"] = branch_plating_increments
        if share_deviation:
            summary["max_abs_current_share_deviation"] = max(
                row["abs_deviation"] for row in share_deviation
            )
            summary["mean_abs_current_share_deviation"] = float(
                np.mean([row["abs_deviation"] for row in share_deviation])
            )
        if branch_lam_increments:
            last = branch_lam_increments[-1]
            summary["final_areal_lam_increment_branch_0_mol"] = last["branch_0_areal_mol"]
            summary["final_areal_lam_increment_branch_1_mol"] = last["branch_1_areal_mol"]
            summary["final_areal_lam_ratio_b1_over_b0"] = last["ratio_b1_over_b0"]
            for label, key in [
                ("early", branch_lam_increments[min(len(branch_lam_increments) - 1, 5)]),
                ("mid", branch_lam_increments[len(branch_lam_increments) // 2]),
                ("last", last),
            ]:
                summary[f"{label}_areal_lam_ratio_b1_over_b0"] = key["ratio_b1_over_b0"]
    return summary


def _boundary_summary(arm: Mapping[str, Any]) -> dict[str, Any] | None:
    rows = []
    weights = [float(w) for w in arm.get("weights", [])]
    for cycle in arm.get("cycles", []):
        update = cycle.get("boundary_update")
        if not isinstance(update, Mapping):
            continue
        branches = update.get("branches") or []
        if not branches:
            continue
        new_fractions = [float(b["new_fraction"]) for b in branches]
        total_fraction = sum(new_fractions)
        beta = [float(b["beta"]) for b in branches]
        dry_pore = [float(b["dry_pore_after_m3"]) for b in branches]
        local_pore = [float(b["next_local"]["pore_volume_m3"]) for b in branches]
        row = {
            "cycle": int(cycle["cycle_number"]),
            "branch_new_fractions": new_fractions,
            "total_fraction": total_fraction,
            "beta": beta,
            "dry_pore_sum_m3": float(sum(dry_pore)),
            "accessible_pore_sum_m3": float(sum(local_pore)),
            "physical_pore_sum_m3": float(sum(dry_pore) + sum(local_pore)),
            "fraction_weight_deviation": [
                (new_fractions[i] / total_fraction - weights[i]) if total_fraction and i < len(weights) else None
                for i in range(len(new_fractions))
            ],
            "max_fraction_weight_deviation": max(
                (
                    abs(new_fractions[i] / total_fraction - weights[i])
                    for i in range(min(len(new_fractions), len(weights)))
                    if total_fraction
                ),
                default=None,
            ),
            "max_beta_branch_spread": max(beta) - min(beta) if len(beta) > 1 else 0.0,
            "whole_cell_lithium_residual_sum_mol": float(
                update.get("whole_cell_lithium_residual_sum_mol", 0.0)
            ),
            "conserved_ec_consumed_sum_mol": float(
                sum(
                    float(b["external_diagnostics"].get("conserved_ec_moles_consumed_mol", 0.0))
                    for b in branches
                )
            ),
            "reaction_ec_balance_residual_max_mol": max(
                abs(float(b["external_diagnostics"].get("reaction_ec_balance_residual_mol", 0.0)))
                for b in branches
            ),
            "reaction_lithium_balance_residual_max_mol": max(
                abs(float(b["external_diagnostics"].get("reaction_lithium_balance_residual_mol", 0.0)))
                for b in branches
            ),
            "physical_pore_conservation_residual_max_m3": max(
                abs(float(b["external_diagnostics"].get("physical_pore_volume_conservation_residual_m3", 0.0)))
                for b in branches
            ),
            "audit_passed": all(bool(b["audit"]["passed"]) for b in branches),
        }
        rows.append(row)
    if not rows:
        return None
    return {
        "rows": rows,
        "total_fraction_first_last": [rows[0]["total_fraction"], rows[-1]["total_fraction"]],
        "max_fraction_weight_deviation": max(
            (r["max_fraction_weight_deviation"] or 0.0) for r in rows
        ),
        "max_beta_branch_spread": max(r["max_beta_branch_spread"] for r in rows),
        "max_whole_cell_lithium_residual_mol": max(
            abs(r["whole_cell_lithium_residual_sum_mol"]) for r in rows
        ),
        "max_reaction_ec_balance_residual_mol": max(
            r["reaction_ec_balance_residual_max_mol"] for r in rows
        ),
        "max_reaction_lithium_balance_residual_mol": max(
            r["reaction_lithium_balance_residual_max_mol"] for r in rows
        ),
        "max_physical_pore_conservation_residual_m3": max(
            r["physical_pore_conservation_residual_max_m3"] for r in rows
        ),
        "all_audits_passed": all(r["audit_passed"] for r in rows),
    }


def analyze_ablation_report(report_path: Path) -> dict[str, Any]:
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    base_lam = float(payload["base_lam_value"])
    arm_summaries = []
    for arm in payload["arms"]:
        arm_with_base = dict(arm)
        arm_with_base["base_lam_value"] = base_lam
        summary = summarize_arm(arm_with_base)
        boundary = _boundary_summary(arm)
        if boundary is not None:
            summary["boundary_summary"] = boundary
        arm_summaries.append(summary)
    by_name = {item["name"]: item for item in arm_summaries}
    comparisons = {}
    names = list(by_name)
    for reference in ("u0_uniform_k0", "t1_twin_r1"):
        if reference not in by_name:
            continue
        ref_caps = np.asarray(by_name[reference]["discharge_capacity_mah"])
        for name in names:
            if name == reference:
                continue
            caps = np.asarray(by_name[name]["discharge_capacity_mah"])
            length = min(caps.size, ref_caps.size)
            differences = caps[:length] - ref_caps[:length]
            comparisons[f"{name}_minus_{reference}"] = {
                "cycle_count": int(length),
                "capacity_difference_mah": differences.tolist(),
                "max_abs_difference_mah": float(np.max(np.abs(differences))),
                "final_difference_mah": float(differences[-1]),
                "difference_slope_mah_per_cycle": float(
                    np.polyfit(np.arange(length, dtype=float), differences, 1)[0]
                )
                if length >= 2
                else None,
            }
    return {
        "report_path": str(report_path),
        "source": {
            "checkpoint": payload.get("checkpoint"),
            "cell_id": payload.get("cell_id"),
            "rpt_cycle": payload.get("rpt_cycle"),
            "protocol_history": payload.get("protocol_history"),
            "protocol_code": payload.get("protocol_code"),
            "start_cycle": payload.get("start_cycle"),
            "cycle_count": payload.get("cycle_count"),
            "base_lam_value": base_lam,
        },
        "arm_summaries": arm_summaries,
        "comparisons": comparisons,
    }




def _growth_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    raw = json.loads(Path(payload["report_path"]).read_text(encoding="utf-8"))
    raw_arms = {arm["name"]: arm for arm in raw["arms"]}
    result: dict[str, Any] = {}
    for name, arm in raw_arms.items():
        if len(arm.get("weights", [])) != 2:
            continue
        weights = [float(w) for w in arm["weights"]]
        by_cycle: dict[int, list[float]] = {}
        for phase in arm.get("phase_records", []):
            total = float(phase["diagnostics"]["total_current_a"])
            if abs(total) <= 1e-6:
                continue
            s0 = _branch_current_share(phase, 0)
            s1 = _branch_current_share(phase, 1)
            if s0 is None or s1 is None:
                continue
            cycle = int(phase["cycle_number"])
            by_cycle.setdefault(cycle, []).append(
                0.5 * (abs(s0 - weights[0]) + abs(s1 - weights[1]))
            )
        cycles = sorted(by_cycle)
        if len(cycles) < 2:
            continue
        max_dev = np.asarray([max(by_cycle[c]) for c in cycles], dtype=float)
        mean_dev = np.asarray([float(np.mean(by_cycle[c])) for c in cycles], dtype=float)
        x = np.arange(len(cycles), dtype=float)
        lin = np.polyfit(x, max_dev, 1) if len(cycles) >= 2 else None
        quad = np.polyfit(x, max_dev, 2) if len(cycles) >= 3 else None
        early_window = min(10, len(cycles))
        late_window = min(10, len(cycles))
        early_slope = (
            float(np.polyfit(np.arange(early_window, dtype=float), max_dev[:early_window], 1)[0])
            if early_window >= 2
            else None
        )
        late_slope = (
            float(np.polyfit(np.arange(late_window, dtype=float), max_dev[-late_window:], 1)[0])
            if late_window >= 2
            else None
        )
        crossings = {}
        for threshold in (1e-6, 1e-5, 1e-4, 1e-3):
            hit = next((cycles[i] for i in range(len(cycles)) if max_dev[i] >= threshold), None)
            crossings[str(threshold)] = hit
        result[name] = {
            "cycles_first_last": [int(cycles[0]), int(cycles[-1])],
            "max_share_deviation_first": float(max_dev[0]),
            "max_share_deviation_last": float(max_dev[-1]),
            "mean_share_deviation_first": float(mean_dev[0]),
            "mean_share_deviation_last": float(mean_dev[-1]),
            "linear_slope_per_cycle": float(lin[0]) if lin is not None else None,
            "quadratic_coefficient_per_cycle2": float(quad[0]) if quad is not None else None,
            "early_10cyc_slope_per_cycle": early_slope,
            "late_10cyc_slope_per_cycle": late_slope,
            "slope_ratio_late_over_early": (
                late_slope / early_slope if (early_slope not in (None, 0) and late_slope is not None) else None
            ),
            "first_cycle_crossing": crossings,
        }
    return result


def _write_report(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Issue #37 local-LAM ablation analysis",
        "",
        f"- Source: `{payload['source']['checkpoint']}`; cell {payload['source']['cell_id']}, RPT{payload['source']['rpt_cycle']}, protocol {payload['source']['protocol_history']} cycles {payload['source']['start_cycle']}..{payload['source']['start_cycle'] + payload['source']['cycle_count'] - 1}.",
        "",
        "## Arm capacity summaries",
        "",
        "| Arm | k/k0 | Area-weighted k/k0 | First cap (mAh) | Last cap (mAh) | Fade (mAh) | Early fade to cycle10 (mAh) | Max share deviation | Max |V_A−V_B| (V) | Final areal LAM ratio B/A |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in payload["arm_summaries"]:
        lines.append(
            f"| {arm['name']} | {[round(v, 4) for v in arm['lam_ratio_to_base']]} | "
            f"{arm['area_weighted_mean_lam_ratio']:.4f} | "
            f"{arm.get('capacity_first_mah', float('nan')):.3f} | "
            f"{arm.get('capacity_last_mah', float('nan')):.3f} | "
            f"{arm.get('capacity_fade_mah', float('nan')):.3f} | "
            f"{arm.get('early_fade_to_cycle10_mah', float('nan')):.3f} | "
            f"{arm.get('max_abs_current_share_deviation', 0.0) or 0.0:.4e} | "
            f"{arm.get('max_abs_voltage_mismatch_v', 0.0) or 0.0:.3e} | "
            f"{arm.get('final_areal_lam_ratio_b1_over_b0', 0.0) or 0.0:.3f} |"
        )
    lines.extend(["", "## Boundary / wetting conservation", ""])
    for arm in payload["arm_summaries"]:
        boundary = arm.get("boundary_summary")
        if not boundary:
            continue
        lines.append(
            f"- `{arm['name']}`: total fraction {boundary['total_fraction_first_last'][0]:.9f}→{boundary['total_fraction_first_last'][1]:.9f}; "
            f"max weight deviation {boundary['max_fraction_weight_deviation']:.3e}; max beta spread {boundary['max_beta_branch_spread']:.3e}; "
            f"Li residual max {boundary['max_whole_cell_lithium_residual_mol']:.3e} mol; EC residual max {boundary['max_reaction_ec_balance_residual_mol']:.3e} mol; "
            f"pore residual max {boundary['max_physical_pore_conservation_residual_m3']:.3e} m3; audits all passed {boundary['all_audits_passed']}."
        )
    lines.extend(["", "## Comparisons", ""])
    for key, comp in payload["comparisons"].items():
        lines.append(
            f"- `{key}`: max |ΔQ| {comp['max_abs_difference_mah']:.6g} mAh, final ΔQ {comp['final_difference_mah']:.6g} mAh, slope {comp['difference_slope_mah_per_cycle']} mAh/cycle."
        )
    early = payload.get("early_calibration")
    if early:
        lines.extend(["", "## Early calibration (first 10 cycles)", ""])
        for key, value in early.items():
            lines.append(f"- `{key}`: {value}")
    growth = payload.get("growth_summary")
    if growth:
        lines.extend(["", "## Twin-branch current-share growth", ""])
        for name, values in growth.items():
            lines.append(
                f"- `{name}`: max share deviation {values['max_share_deviation_first']:.3e} → {values['max_share_deviation_last']:.3e}; "
                f"linear slope {values['linear_slope_per_cycle']:.3e}/cycle; early10 slope {values['early_10cyc_slope_per_cycle']:.3e}; "
                f"late10 slope {values['late_10cyc_slope_per_cycle']:.3e}; ratio {values['slope_ratio_late_over_early']}; "
                f"crossings {values['first_cycle_crossing']}."
            )
    if payload.get("figures"):
        lines.extend(["", "## Figures", ""])
        for figure in payload["figures"]:
            lines.append(f"- `{figure}`")
    (output_dir / "analysis_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")




def _cycle_end_records(arm: Mapping[str, Any]) -> list[dict[str, Any]]:
    grouped: dict[int, list[Mapping[str, Any]]] = {}
    for record in arm.get("phase_records", []):
        grouped.setdefault(int(record["cycle_number"]), []).append(record)
    result = []
    for cycle in sorted(grouped):
        phases = grouped[cycle]
        end = phases[-1]
        result.append({"cycle": cycle, "phase": end["phase"], "record": end})
    return result


def _early_calibration_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    arms = {arm["name"]: arm for arm in payload["arm_summaries"]}
    p3 = arms.get("p3_twin_r4")
    u0 = arms.get("u0_uniform_k0")
    if p3 is None or u0 is None:
        return {}
    raw = json.loads(Path(payload["report_path"]).read_text(encoding="utf-8"))
    raw_arms = {arm["name"]: arm for arm in raw["arms"]}
    def cumulative_lam(name: str) -> float | None:
        arm = raw_arms[name]
        weights = [float(w) for w in arm["weights"]]
        records = _cycle_end_records(arm)
        if not records:
            return None
        last = records[-1]["record"]
        total = 0.0
        for b_index, weight in enumerate(weights):
            value = _variable(last, b_index, "Loss of lithium due to loss of active material in negative electrode [mol]")
            initial = _initial_variable(arm, b_index, "Loss of lithium due to loss of active material in negative electrode [mol]")
            if value is None or initial is None:
                return None
            total += weight * (value - initial) / weight
        return total
    lam_p3 = cumulative_lam("p3_twin_r4")
    lam_u0 = cumulative_lam("u0_uniform_k0")
    early_p3 = p3.get("early_fade_to_cycle10_mah")
    early_u0 = u0.get("early_fade_to_cycle10_mah")
    result = {
        "cumulative_negative_lam_loss_p3_mol": lam_p3,
        "cumulative_negative_lam_loss_u0_mol": lam_u0,
        "lam_loss_ratio_p3_over_u0": (lam_p3 / lam_u0) if (lam_p3 and lam_u0 and lam_u0 != 0) else None,
        "early_capacity_fade_p3_mah": early_p3,
        "early_capacity_fade_u0_mah": early_u0,
        "early_capacity_fade_ratio_p3_over_u0": (
            early_p3 / early_u0 if (early_p3 is not None and early_u0 not in (None, 0)) else None
        ),
    }
    return result


def build_ablation_figures(payload: Mapping[str, Any], output_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#e5e4df",
            "grid.linewidth": 0.6,
        }
    )
    blue = "#2a78d6"
    orange = "#eb6834"
    aqua = "#1baf7a"
    violet = "#6250d6"
    colors = {
        "u0_uniform_k0": blue,
        "t1_twin_r1": orange,
        "p3_twin_r4": aqua,
    }
    labels = {
        "u0_uniform_k0": "U0 uniform k0",
        "t1_twin_r1": "T1 same-param twin (r=1)",
        "p3_twin_r4": "P3 twin r=4 (kA=0.625, kB=2.5 k0)",
    }
    raw = json.loads(Path(payload["report_path"]).read_text(encoding="utf-8"))
    raw_arms = {arm["name"]: arm for arm in raw["arms"]}
    summaries = {arm["name"]: arm for arm in payload["arm_summaries"]}
    arm_names = [name for name in summaries if name in raw_arms]
    # Color any additional uniform-match arms with later palette slots.
    extra_colors = [violet, "#e87ba4", "#008300", "#eda100"]
    for name in arm_names:
        if name not in colors:
            colors[name] = extra_colors.pop(0) if extra_colors else "#52514e"
            labels[name] = name
    figures = []
    # Figure 1: capacity trajectories and differences.
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), dpi=200)
    ax = axes[0]
    for name in arm_names:
        summary = summaries[name]
        cycles = summary["cycle_numbers"]
        caps = summary["discharge_capacity_mah"]
        markevery = max(1, len(cycles) // 20)
        ax.plot(cycles, caps, color=colors[name], lw=1.6, marker="o", ms=2.4, markevery=markevery, label=labels[name])
    ax.set_xlabel("Cycle")
    ax.set_ylabel("1C discharge capacity (mAh)")
    ax.set_title("Capacity trajectories from shared RPT200 state", loc="left")
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False, loc="best")
    ax = axes[1]
    ref = summaries.get("t1_twin_r1")
    if ref is None:
        ref = summaries[arm_names[0]]
    ref_caps = np.asarray(ref["discharge_capacity_mah"])
    for name in arm_names:
        if name == ref["name"]:
            continue
        summary = summaries[name]
        caps = np.asarray(summary["discharge_capacity_mah"])
        length = min(caps.size, ref_caps.size)
        markevery = max(1, length // 20)
        ax.plot(summary["cycle_numbers"][:length], caps[:length] - ref_caps[:length], color=colors[name], lw=1.5, marker="o", ms=2.2, markevery=markevery, label=f"{name} − {ref['name']}")
    ax.axhline(0.0, color="#8a8984", lw=0.7)
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Capacity difference (mAh)")
    ax.set_title("Difference versus twin r=1", loc="left")
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False, loc="best")
    cap_path = output_dir / "ablation_capacity.png"
    fig.tight_layout()
    fig.savefig(cap_path, dpi=200)
    plt.close(fig)
    figures.append(cap_path)
    # Figure 2: P3 causal diagnostics.
    p3 = raw_arms.get("p3_twin_r4")
    if p3 is not None:
        records = _cycle_end_records(p3)
        cycles = np.asarray([row["cycle"] for row in records], dtype=float)
        lam_a = []
        lam_b = []
        active_a = []
        active_b = []
        plating_a = []
        plating_b = []
        share_dev_cycle = []
        lam_a_init = _initial_variable(p3, 0, "Loss of lithium due to loss of active material in negative electrode [mol]")
        lam_b_init = _initial_variable(p3, 1, "Loss of lithium due to loss of active material in negative electrode [mol]")
        active_a_init = _initial_variable(p3, 0, "Negative electrode active material volume fraction")
        active_b_init = _initial_variable(p3, 1, "Negative electrode active material volume fraction")
        weights = [float(w) for w in p3["weights"]]
        by_cycle: dict[int, list[float]] = {}
        for phase in p3["phase_records"]:
            total = float(phase["diagnostics"]["total_current_a"])
            if abs(total) > 1e-6:
                s0 = _branch_current_share(phase, 0)
                s1 = _branch_current_share(phase, 1)
                if s0 is not None and s1 is not None:
                    by_cycle.setdefault(int(phase["cycle_number"]), []).append(
                        0.5 * (abs(s0 - weights[0]) + abs(s1 - weights[1]))
                    )
        for row in records:
            record = row["record"]
            la = _variable(record, 0, "Loss of lithium due to loss of active material in negative electrode [mol]")
            lb = _variable(record, 1, "Loss of lithium due to loss of active material in negative electrode [mol]")
            aa = _variable(record, 0, "Negative electrode active material volume fraction")
            ab = _variable(record, 1, "Negative electrode active material volume fraction")
            pa = _variable(record, 0, "X-averaged negative electrode lithium plating reaction overpotential [V]", "min")
            pb = _variable(record, 1, "X-averaged negative electrode lithium plating reaction overpotential [V]", "min")
            lam_a.append((la - lam_a_init) / weights[0] if None not in (la, lam_a_init) else np.nan)
            lam_b.append((lb - lam_b_init) / weights[1] if None not in (lb, lam_b_init) else np.nan)
            active_a.append(aa - active_a_init if None not in (aa, active_a_init) else np.nan)
            active_b.append(ab - active_b_init if None not in (ab, active_b_init) else np.nan)
            plating_a.append(pa if pa is not None else np.nan)
            plating_b.append(pb if pb is not None else np.nan)
            share_dev_cycle.append(float(np.mean(by_cycle.get(int(row["cycle"]), [np.nan]))))
        fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.8), dpi=200)
        ax = axes[0, 0]
        ax.plot(cycles, lam_a, color=blue, lw=1.5, marker="o", ms=2.3, label=f"Branch A (weight {weights[0]:.2f})")
        ax.plot(cycles, lam_b, color=orange, lw=1.5, marker="o", ms=2.3, label=f"Branch B (weight {weights[1]:.2f})")
        ax.set_title("P3: areal negative LAM loss increment", loc="left")
        ax.set_ylabel("ΔLoss / weight (mol)")
        ax.grid(True, alpha=0.5)
        ax.legend(frameon=False, loc="best")
        ax = axes[0, 1]
        ax.plot(cycles, active_a, color=blue, lw=1.5, marker="o", ms=2.3, label="Branch A")
        ax.plot(cycles, active_b, color=orange, lw=1.5, marker="o", ms=2.3, label="Branch B")
        ax.set_title("P3: mean negative active material change", loc="left")
        ax.set_ylabel("Δε_s,negative (mean)")
        ax.grid(True, alpha=0.5)
        ax.legend(frameon=False, loc="best")
        ax = axes[1, 0]
        ax.plot(cycles, share_dev_cycle, color=aqua, lw=1.5, marker="o", ms=2.3, label="mean |share − weight|")
        ax.set_title("P3: current-share deviation from area weight", loc="left")
        ax.set_ylabel("Mean absolute share deviation")
        ax.grid(True, alpha=0.5)
        ax.legend(frameon=False, loc="best")
        ax = axes[1, 1]
        ax.plot(cycles, plating_a, color=blue, lw=1.5, marker="o", ms=2.3, label="Branch A min η_plating")
        ax.plot(cycles, plating_b, color=orange, lw=1.5, marker="o", ms=2.3, label="Branch B min η_plating")
        ax.set_title("P3: negative plating overpotential", loc="left")
        ax.set_ylabel("min η_plating (V)")
        ax.grid(True, alpha=0.5)
        ax.legend(frameon=False, loc="best")
        for ax in axes.flat:
            ax.set_xlabel("Cycle")
        diag_path = output_dir / "p3_twin_diagnostics.png"
        fig.tight_layout()
        fig.savefig(diag_path, dpi=200)
        plt.close(fig)
        figures.append(diag_path)
    # Figure 3: official boundary / wetting trajectories for two-branch arms.
    boundary_rows = []
    boundary_arm = None
    for name in arm_names:
        arm = raw_arms[name]
        if len(arm.get("weights", [])) != 2:
            continue
        try:
            has_boundary = any(
                isinstance(cycle.get("boundary_update"), Mapping)
                for cycle in arm.get("cycles", [])
            )
        except TypeError:
            has_boundary = False
        if not has_boundary:
            continue
        if boundary_arm is None or name == "p3_twin_r4" or name.startswith("p2_"):
            boundary_arm = arm
        weights = [float(w) for w in arm["weights"]]
        for cycle in arm.get("cycles", []):
            update = cycle.get("boundary_update")
            if not isinstance(update, Mapping):
                continue
            branches = update.get("branches") or []
            total_fraction = sum(float(b["new_fraction"]) for b in branches)
            for b_index, branch in enumerate(branches):
                fraction = float(branch["new_fraction"])
                fraction_share = fraction / total_fraction if total_fraction else np.nan
                boundary_rows.append(
                    {
                        "arm": name,
                        "cycle": int(cycle["cycle_number"]),
                        "branch": b_index,
                        "area_weight": weights[b_index],
                        "new_fraction": fraction,
                        "total_fraction": total_fraction,
                        "fraction_share": fraction_share,
                        "fraction_share_minus_weight": fraction_share - weights[b_index],
                        "beta": float(branch["beta"]),
                        "dry_pore_after_m3": float(branch["dry_pore_after_m3"]),
                        "accessible_pore_volume_m3": float(branch["next_local"]["pore_volume_m3"]),
                        "lam_after_mol": float(branch["lam_after_mol"]),
                    }
                )
    if boundary_rows:
        import csv
        with (output_dir / "wetting_trajectories.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(boundary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(boundary_rows)
    if boundary_arm is not None and boundary_rows:
        name = boundary_arm["name"]
        rows = [row for row in boundary_rows if row["arm"] == name]
        cycles = np.asarray(sorted({row["cycle"] for row in rows}), dtype=float)
        weights = [float(w) for w in boundary_arm["weights"]]
        by_branch = {
            b: [next(row for row in rows if row["branch"] == b and row["cycle"] == int(c)) for c in cycles]
            for b in (0, 1)
        }
        fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.8), dpi=200)
        ax = axes[0, 0]
        for b_index, color in ((0, blue), (1, orange)):
            series = by_branch[b_index]
            ax.plot(
                cycles,
                [row["fraction_share"] - row["area_weight"] for row in series],
                color=color,
                lw=1.5,
                marker="o",
                ms=2.3,
                label=f"Branch {b_index} share − area weight",
            )
        ax.axhline(0.0, color="#8a8984", lw=0.7)
        ax.set_title(f"{name}: wetting fraction weight deviation", loc="left")
        ax.set_ylabel("fraction share − weight")
        ax.grid(True, alpha=0.5)
        ax.legend(frameon=False, loc="best")
        ax = axes[0, 1]
        ax.plot(
            cycles,
            [row["total_fraction"] for row in by_branch[0]],
            color=violet,
            lw=1.5,
            marker="o",
            ms=2.3,
            label="total accessible fraction",
        )
        ax.set_title(f"{name}: total accessible wetting fraction", loc="left")
        ax.set_ylabel("total new_fraction")
        ax.grid(True, alpha=0.5)
        ax.legend(frameon=False, loc="best")
        ax = axes[1, 0]
        for b_index, color in ((0, blue), (1, orange)):
            ax.plot(
                cycles,
                [row["beta"] for row in by_branch[b_index]],
                color=color,
                lw=1.5,
                marker="o",
                ms=2.3,
                label=f"Branch {b_index} β",
            )
        ax.set_title(f"{name}: boundary beta", loc="left")
        ax.set_ylabel("β")
        ax.grid(True, alpha=0.5)
        ax.legend(frameon=False, loc="best")
        ax = axes[1, 1]
        for b_index, color in ((0, blue), (1, orange)):
            ax.plot(
                cycles,
                [row["dry_pore_after_m3"] for row in by_branch[b_index]],
                color=color,
                lw=1.5,
                marker="o",
                ms=2.3,
                label=f"Branch {b_index} dry pore after",
            )
        ax.set_title(f"{name}: dry-out pore volume", loc="left")
        ax.set_ylabel("dry pore volume (m³)")
        ax.grid(True, alpha=0.5)
        ax.legend(frameon=False, loc="best")
        for ax in axes.flat:
            ax.set_xlabel("Cycle")
        wetting_path = output_dir / "boundary_wetting.png"
        fig.tight_layout()
        fig.savefig(wetting_path, dpi=200)
        plt.close(fig)
        figures.append(wetting_path)
    return figures


def publish_analysis(report_path: Path, output_dir: Path) -> dict[str, Any]:
    payload = analyze_ablation_report(report_path)
    output_dir.mkdir(parents=True, exist_ok=False)
    payload["early_calibration"] = _early_calibration_summary(payload)
    payload["growth_summary"] = _growth_summary(payload)
    figures = build_ablation_figures(payload, output_dir)
    payload["figures"] = [str(p) for p in figures]
    (output_dir / "analysis_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    _write_report(payload, output_dir)
    return payload


def _difference_fit(values: np.ndarray) -> dict[str, Any]:
    x = np.arange(values.size, dtype=float)
    result = {
        "first": float(values[0]),
        "final": float(values[-1]),
        "max_abs": float(np.max(np.abs(values))),
    }
    if values.size >= 2:
        result["linear_slope"] = float(np.polyfit(x, values, 1)[0])
    if values.size >= 3:
        result["quadratic_coefficient"] = float(np.polyfit(x, values, 2)[0])
    for label, indices in (
        ("early_10", slice(0, min(10, values.size))),
        ("mid_10", slice(max(0, values.size // 2 - 5), min(values.size, values.size // 2 + 5))),
        ("late_10", slice(max(0, values.size - 10), values.size)),
    ):
        if values[indices].size >= 2:
            result[f"{label}_slope"] = float(
                np.polyfit(np.arange(values[indices].size, dtype=float), values[indices], 1)[0]
            )
    relative = values - values[0]
    result["relative_to_first"] = {
        "final": float(relative[-1]),
        "linear_slope": float(np.polyfit(x, relative, 1)[0]) if values.size >= 2 else None,
        "quadratic_coefficient": float(np.polyfit(x, relative, 2)[0]) if values.size >= 3 else None,
        "early_10_slope": float(np.polyfit(np.arange(min(10, values.size), dtype=float), relative[: min(10, values.size)], 1)[0]) if values.size >= 2 else None,
        "mid_10_slope": float(np.polyfit(np.arange(relative[max(0, values.size // 2 - 5): min(values.size, values.size // 2 + 5)].size, dtype=float), relative[max(0, values.size // 2 - 5): min(values.size, values.size // 2 + 5)], 1)[0]) if values.size >= 2 else None,
        "late_10_slope": float(np.polyfit(np.arange(relative[max(0, values.size - 10):].size, dtype=float), relative[max(0, values.size - 10):], 1)[0]) if values.size >= 6 else None,
    }
    return result


def _stage2_ablation_summary(report_dir: Path, reference_names: Mapping[str, str]) -> dict[str, Any]:
    raw = json.loads((report_dir / "ablation_report.json").read_text(encoding="utf-8"))
    arms = {arm["name"]: arm for arm in raw["arms"]}
    caps = {
        name: np.asarray([c["discharge_capacity_mah"] for c in arm["cycles"]], dtype=float)
        for name, arm in arms.items()
    }
    differences = {}
    for label, (a_name, b_name) in reference_names.items():
        if a_name in caps and b_name in caps:
            differences[label] = _difference_fit(caps[a_name] - caps[b_name])
    two_branch = []
    for name, arm in arms.items():
        if len(arm.get("weights", [])) != 2:
            continue
        weights = [float(w) for w in arm["weights"]]
        share_by_cycle: dict[int, list[float]] = {}
        share_max_by_cycle: dict[int, float] = {}
        for phase in arm.get("phase_records", []):
            if abs(float(phase["diagnostics"]["total_current_a"])) <= 1e-6:
                continue
            s0 = _branch_current_share(phase, 0)
            s1 = _branch_current_share(phase, 1)
            if s0 is None or s1 is None:
                continue
            dev = 0.5 * (abs(s0 - weights[0]) + abs(s1 - weights[1]))
            share_by_cycle.setdefault(int(phase["cycle_number"]), []).append(dev)
            share_max_by_cycle[int(phase["cycle_number"])] = max(
                share_max_by_cycle.get(int(phase["cycle_number"]), 0.0), dev
            )
        cycles_with_share = sorted(share_by_cycle)
        share_mean = np.asarray([np.mean(share_by_cycle[c]) for c in cycles_with_share])
        share_max = np.asarray([share_max_by_cycle[c] for c in cycles_with_share])
        records = _cycle_end_records(arm)
        lam_ratios = []
        for row in records:
            record = row["record"]
            lam0 = _variable(record, 0, "Loss of lithium due to loss of active material in negative electrode [mol]")
            lam1 = _variable(record, 1, "Loss of lithium due to loss of active material in negative electrode [mol]")
            init0 = _initial_variable(arm, 0, "Loss of lithium due to loss of active material in negative electrode [mol]")
            init1 = _initial_variable(arm, 1, "Loss of lithium due to loss of active material in negative electrode [mol]")
            if None not in (lam0, lam1, init0, init1):
                inc0 = (lam0 - init0) / weights[0]
                inc1 = (lam1 - init1) / weights[1]
                lam_ratios.append(inc1 / inc0 if abs(inc0) > 1e-30 else np.nan)
        boundary_dev = []
        dry_pore_last = None
        beta_last = None
        for cycle in arm.get("cycles", []):
            update = cycle.get("boundary_update")
            if not isinstance(update, Mapping):
                continue
            branches = update.get("branches") or []
            if len(branches) != 2:
                continue
            total = sum(float(b["new_fraction"]) for b in branches)
            boundary_dev.append(
                [
                    float(b["new_fraction"]) / total - weights[i]
                    for i, b in enumerate(branches)
                ]
            )
            dry_pore_last = [float(b["dry_pore_after_m3"]) for b in branches]
            beta_last = [float(b["beta"]) for b in branches]
        plating = []
        for row in records:
            record = row["record"]
            vals = [
                _variable(record, index, "X-averaged negative electrode lithium plating reaction overpotential [V]", "min")
                for index in (0, 1)
            ]
            plating.append(vals)
        two_branch.append(
            {
                "name": name,
                "weights": weights,
                "share_mean_first_last": [float(share_mean[0]), float(share_mean[-1])],
                "share_max_first_last": [float(share_max[0]), float(share_max[-1])],
                "share_mean_fit": _difference_fit(share_mean),
                "share_max_fit": _difference_fit(share_max),
                "areal_lam_ratio_b1_over_b0_first_last": [
                    float(lam_ratios[0]) if lam_ratios else None,
                    float(lam_ratios[-1]) if lam_ratios else None,
                ],
                "boundary_weight_deviation_branch0_first_last": [
                    float(boundary_dev[0][0]) if boundary_dev else None,
                    float(boundary_dev[-1][0]) if boundary_dev else None,
                ],
                "boundary_weight_deviation_branch1_first_last": [
                    float(boundary_dev[0][1]) if boundary_dev else None,
                    float(boundary_dev[-1][1]) if boundary_dev else None,
                ],
                "boundary_weight_deviation_max_abs": float(
                    np.max(np.abs(np.asarray(boundary_dev)))
                ) if boundary_dev else None,
                "dry_pore_last_m3": dry_pore_last,
                "beta_last": beta_last,
                "plating_overpotential_min_first_last": [
                    [float(v) if v is not None else None for v in plating[0]],
                    [float(v) if v is not None else None for v in plating[-1]],
                ] if plating else None,
            }
        )
    return {
        "report_dir": str(report_dir),
        "arm_names": list(arms),
        "fade_mah": {name: float(caps[name][0] - caps[name][-1]) for name in caps},
        "first_last_capacity_mah": {
            name: [float(caps[name][0]), float(caps[name][-1])] for name in caps
        },
        "differences": differences,
        "two_branch": two_branch,
        "extra_metadata": raw.get("extra_metadata"),
    }


def build_stage2_summary(results_root: Path, output_dir: Path) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results_root = Path(results_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    long_consistency = json.loads(
        (results_root / "official_boundary_p0p1_201_300" / "consistency_report.json").read_text(encoding="utf-8")
    )
    short_consistency = json.loads(
        (results_root / "official_boundary_short_201_203" / "consistency_report.json").read_text(encoding="utf-8")
    )
    p3 = _stage2_ablation_summary(
        results_root / "official_boundary_p3_100cyc_201_300",
        {
            "p3_minus_u0": ("p3_twin_r4", "u0_uniform_k0"),
            "p3_minus_matched_uniform": ("p3_twin_r4", "u_uniform_scale_1.00001"),
            "matched_uniform_minus_u0": ("u_uniform_scale_1.00001", "u0_uniform_k0"),
        },
    )
    p2 = _stage2_ablation_summary(
        results_root / "official_boundary_p2_100cyc_201_300",
        {
            "p2_minus_u0": ("p2_twin_contact_0.0005", "u0_uniform_k0"),
            "p2_minus_matched_uniform": ("p2_twin_contact_0.0005", "u_contact_match_7.83943e-05"),
            "matched_uniform_minus_u0": ("u_contact_match_7.83943e-05", "u0_uniform_k0"),
        },
    )
    p3_pilot = _stage2_ablation_summary(
        results_root / "official_boundary_p3_pilot_201_220",
        {
            "p3_minus_u0": ("p3_twin_r4", "u0_uniform_k0"),
            "p3_minus_matched_uniform": ("p3_twin_r4", "t1_twin_r1"),
        },
    )
    p2_pilot = _stage2_ablation_summary(
        results_root / "official_boundary_p2_pilot_201_220",
        {
            "p2_minus_matched_uniform": ("p2_twin_contact_0.0005", "u_contact_match_7.83943e-05"),
        },
    )
    summary = {
        "schema_version": 1,
        "experiment": "issue37_stage2_official_boundary_summary",
        "baseline_consistency_long_100cyc": {
            "passed": bool(long_consistency["passed"]),
            "gates": long_consistency["gates"],
            "summary": long_consistency["summary"],
        },
        "baseline_consistency_short_3cyc_rest_reload": {
            "passed": bool(short_consistency["passed"]),
            "rest_reload": short_consistency.get("rest_reload"),
        },
        "p3_official_100cyc": p3,
        "p2_official_100cyc": p2,
        "p3_pilot_20cyc": p3_pilot,
        "p2_pilot_20cyc": p2_pilot,
    }
    (output_dir / "stage2_summary.json").write_text(
        json.dumps(payload := summary, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    # Combined overview figure.
    raw_p3 = json.loads((results_root / "official_boundary_p3_100cyc_201_300" / "ablation_report.json").read_text(encoding="utf-8"))
    raw_p2 = json.loads((results_root / "official_boundary_p2_100cyc_201_300" / "ablation_report.json").read_text(encoding="utf-8"))
    arms_p3 = {a["name"]: a for a in raw_p3["arms"]}
    arms_p2 = {a["name"]: a for a in raw_p2["arms"]}
    cap = lambda arm: np.asarray([c["discharge_capacity_mah"] for c in arm["cycles"]], dtype=float)
    cycles_axis = np.arange(201, 301, dtype=float)
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e5e4df", "grid.linewidth": 0.6})
    blue, orange, aqua, violet = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.8), dpi=200)
    ax = axes[0, 0]
    p3_diff = cap(arms_p3["p3_twin_r4"]) - cap(arms_p3["u_uniform_scale_1.00001"])
    p3_diff0 = cap(arms_p3["p3_twin_r4"]) - cap(arms_p3["u0_uniform_k0"])
    ax.plot(cycles_axis, p3_diff - p3_diff[0], color=aqua, lw=1.5, marker="o", ms=2.3, markevery=5, label="P3 − matched uniform (rel. cycle 201)")
    ax.plot(cycles_axis, p3_diff0 - p3_diff0[0], color=blue, lw=1.2, ms=2.0, markevery=5, label="P3 − U0 (rel. cycle 201)")
    ax.set_title("P3 official 100 cycles: capacity difference", loc="left")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("ΔQ relative to cycle 201 (mAh)")
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False, loc="best")
    ax = axes[0, 1]
    p2_diff = cap(arms_p2["p2_twin_contact_0.0005"]) - cap(arms_p2["u_contact_match_7.83943e-05"])
    p2_diff0 = cap(arms_p2["p2_twin_contact_0.0005"]) - cap(arms_p2["u0_uniform_k0"])
    ax.plot(cycles_axis, p2_diff - p2_diff[0], color=orange, lw=1.5, marker="o", ms=2.3, markevery=5, label="P2 − contact-matched uniform (rel. cycle 201)")
    ax.plot(cycles_axis, p2_diff0 - p2_diff0[0], color=blue, lw=1.2, ms=2.0, markevery=5, label="P2 − U0 (rel. cycle 201)")
    ax.set_title("P2 official 100 cycles: capacity difference", loc="left")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("ΔQ relative to cycle 201 (mAh)")
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False, loc="best")
    ax = axes[1, 0]
    for raw, name, color, label in ((raw_p3, "p3_twin_r4", aqua, "P3 twin r=4"), (raw_p2, "p2_twin_contact_0.0005", orange, "P2 contact")):
        arm = {a["name"]: a for a in raw["arms"]}[name]
        weights = [float(w) for w in arm["weights"]]
        by_cycle: dict[int, float] = {}
        for phase in arm["phase_records"]:
            if abs(float(phase["diagnostics"]["total_current_a"])) <= 1e-6:
                continue
            s0 = _branch_current_share(phase, 0)
            s1 = _branch_current_share(phase, 1)
            if s0 is None or s1 is None:
                continue
            dev = 0.5 * (abs(s0 - weights[0]) + abs(s1 - weights[1]))
            by_cycle[int(phase["cycle_number"])] = max(by_cycle.get(int(phase["cycle_number"]), 0.0), dev)
        cs = np.asarray(sorted(by_cycle), dtype=float)
        vals = np.asarray([by_cycle[int(c)] for c in cs])
        ax.plot(cs, vals, color=color, lw=1.5, marker="o", ms=2.0, markevery=5, label=label)
    ax.set_yscale("log")
    ax.set_title("Current-share deviation from area weight (max per cycle)", loc="left")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("max |share − weight|")
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False, loc="best")
    ax = axes[1, 1]
    for raw, name, color, label in ((raw_p3, "p3_twin_r4", aqua, "P3 twin r=4"), (raw_p2, "p2_twin_contact_0.0005", orange, "P2 contact")):
        arm = {a["name"]: a for a in raw["arms"]}[name]
        weights = [float(w) for w in arm["weights"]]
        cs, devs = [], []
        for cycle in arm["cycles"]:
            update = cycle.get("boundary_update")
            if not isinstance(update, Mapping):
                continue
            branches = update.get("branches") or []
            if len(branches) != 2:
                continue
            total = sum(float(b["new_fraction"]) for b in branches)
            devs.append(abs(float(branches[1]["new_fraction"]) / total - weights[1]))
            cs.append(float(cycle["cycle_number"]))
        ax.plot(cs, devs, color=color, lw=1.5, marker="o", ms=2.0, markevery=5, label=label)
    ax.set_yscale("log")
    ax.set_title("Wetting fraction share deviation, branch B", loc="left")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("|fraction share_B − weight_B|")
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    figure_path = output_dir / "stage2_overview.png"
    fig.savefig(figure_path, dpi=200)
    plt.close(fig)
    summary["figure"] = str(figure_path)
    (output_dir / "stage2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Issue #37 stage 2: official-boundary twin summary",
        "",
        "## Baseline recovery and twin consistency (Cell55 RPT200 -> M, cycles 201-300)",
        "",
        f"- Long P0/P1 passed: {long_consistency['passed']}; gates all true: {all(long_consistency['gates'].values())}.",
        f"- P0 capacity: {long_consistency['summary']['p0_first_capacity_mah']:.6f} -> {long_consistency['summary']['p0_last_capacity_mah']:.6f} mAh (fade {long_consistency['summary']['p0_first_capacity_mah'] - long_consistency['summary']['p0_last_capacity_mah']:.6f} mAh/100 cycles; official archive 29.96 mAh/100 cycles).",
        f"- Max P1-P0 capacity diff {long_consistency['summary']['max_capacity_abs_diff_mah']:.3e} mAh; phase duration {long_consistency['summary']['max_phase_duration_abs_diff_s']:.3e} s; phase dq {long_consistency['summary']['max_phase_dq_abs_diff_mah']:.3e} mAh; voltage {long_consistency['summary']['max_phase_voltage_abs_diff_v']:.3e} V.",
        f"- Max fraction-sum diff {long_consistency['summary']['max_fraction_sum_abs_diff']:.3e}; dry-pore-sum diff {long_consistency['summary']['max_dry_pore_sum_abs_diff_m3']:.3e} m3; LAM-sum diff {long_consistency['summary']['max_lam_sum_abs_diff_mol']:.3e} mol; whole-cell Li residual {long_consistency['summary']['max_whole_cell_lithium_residual_mol']:.3e} mol; EC diff {long_consistency['summary']['max_conserved_ec_diff_mol']:.3e} mol.",
        f"- Archive max capacity diff {long_consistency['summary']['archive_max_capacity_abs_diff_mah']:.3e} mAh; fraction {long_consistency['summary']['archive_max_fraction_abs_diff']:.3e}; dry pore {long_consistency['summary']['archive_max_dry_pore_abs_diff_m3']:.3e} m3.",
        f"- Short 3-cycle rest/reload: passed {short_consistency['passed']}; rest voltage diff {short_consistency['rest_reload']['rest_comparison']['voltage_max_abs_diff_v']:.3e} V; reload capacity/state diff {short_consistency['rest_reload']['reload_cycle_comparison']['p0_capacity_abs_diff_mah']:.3e}/{short_consistency['rest_reload']['reload_cycle_comparison']['p1_capacity_abs_diff_mah']:.3e} mAh.",
        "",
        "## P3 official 100 cycles (local LAM r=1 vs 4, equal area-weighted mean)",
        "",
    ]
    for label, value in p3["differences"].items():
        rel = value["relative_to_first"]
        lines.append(
            f"- `{label}`: absolute final {value['final']:.6e} mAh, relative-to-first final {rel['final']:.6e} mAh, linear slope {value.get('linear_slope', 0):.3e} mAh/cycle, quadratic {value.get('quadratic_coefficient', 0):.3e} mAh/cycle^2, early/mid/late slopes {value.get('early_10_slope', 0):.3e}/{value.get('mid_10_slope', 0):.3e}/{value.get('late_10_slope', 0):.3e}."
        )
    tb = p3["two_branch"][-1]
    lines.append(
        f"- P3 feedback: share max deviation {tb['share_max_first_last'][0]:.3e} -> {tb['share_max_first_last'][1]:.3e}; wetting fraction weight deviation max {tb['boundary_weight_deviation_max_abs']:.3e}; areal LAM B/A first/last {tb['areal_lam_ratio_b1_over_b0_first_last'][0]:.4f}/{tb['areal_lam_ratio_b1_over_b0_first_last'][1]:.4f}; plating eta min first/last {tb['plating_overpotential_min_first_last'][0]} -> {tb['plating_overpotential_min_first_last'][1]}."
    )
    lines.extend(["", "## P2 official 100 cycles (contact resistance r_B=5e-4 ohm m2 vs initial-drop-matched uniform)", ""])
    for label, value in p2["differences"].items():
        rel = value["relative_to_first"]
        lines.append(
            f"- `{label}`: absolute final {value['final']:.6e} mAh, relative-to-first final {rel['final']:.6e} mAh, linear slope {value.get('linear_slope', 0):.3e} mAh/cycle, quadratic {value.get('quadratic_coefficient', 0):.3e} mAh/cycle^2, early/mid/late slopes {value.get('early_10_slope', 0):.3e}/{value.get('mid_10_slope', 0):.3e}/{value.get('late_10_slope', 0):.3e}."
        )
    tb2 = next(item for item in p2["two_branch"] if item["name"] == "p2_twin_contact_0.0005")
    lines.append(
        f"- P2 feedback: share max deviation {tb2['share_max_first_last'][0]:.3e} -> {tb2['share_max_first_last'][1]:.3e}; wetting fraction weight deviation max {tb2['boundary_weight_deviation_max_abs']:.3e}; areal LAM B/A first/last {tb2['areal_lam_ratio_b1_over_b0_first_last'][0]:.4f}/{tb2['areal_lam_ratio_b1_over_b0_first_last'][1]:.4f}; plating eta min first/last {tb2['plating_overpotential_min_first_last'][0]} -> {tb2['plating_overpotential_min_first_last'][1]}."
    )
    if p2["extra_metadata"]:
        lines.append(f"- Contact match metadata: `{json.dumps(p2['extra_metadata'].get('contact_match'))}`")
    lines.extend(["", f"Figure: `{figure_path}`", ""])
    (output_dir / "stage2_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return summary
