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


def analyze_ablation_report(report_path: Path) -> dict[str, Any]:
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    base_lam = float(payload["base_lam_value"])
    arm_summaries = []
    for arm in payload["arms"]:
        arm_with_base = dict(arm)
        arm_with_base["base_lam_value"] = base_lam
        arm_summaries.append(summarize_arm(arm_with_base))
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
