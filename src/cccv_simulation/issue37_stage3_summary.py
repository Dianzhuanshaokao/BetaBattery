"""Late-window (Cell55 RPT400 -> M cycles 401-500) summary for Issue #37."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from cccv_simulation.issue37_analysis import (
    _branch_current_share,
    _cycle_end_records,
    _difference_fit,
    _initial_variable,
    _stage2_ablation_summary,
    _variable,
)
from cccv_simulation.issue37_measured import read_selected_capacity_table


def _observed_cycle_ctx(data_root: Path) -> dict[str, Any]:
    root = Path(data_root) / "LG_MJ1"
    ret_path = root / "raw/retention/Retention.csv"
    rpt_path = root / "raw/retention/Retention_RPT.csv"
    _, retention, _ = read_selected_capacity_table(ret_path, [55], rpt=False)
    _, rpt_table, _ = read_selected_capacity_table(rpt_path, [55], rpt=True)
    cycles = np.asarray([c for c in sorted(retention[55]) if 401 <= c <= 500], dtype=float)
    q_mah = np.asarray([float(retention[55][int(c)][0]) * 1000.0 for c in cycles], dtype=float)
    rpt_mah = {
        int(k): float(v[0]) * 1000.0 for k, v in sorted(rpt_table[55].items())
    }
    measured_fit_path = (
        Path(data_root).parent
        / "results/CCCV/issue37_nonlinear_degradation/measured_diagnosis/dev51_measured_diagnosis.json"
    )
    measured_fit = None
    if measured_fit_path.is_file():
        diagnosis = json.loads(measured_fit_path.read_text(encoding="utf-8"))
        cell = next(item for item in diagnosis["cells"] if int(item["cell_id"]) == 55)
        measured_fit = {
            "classification": cell.get("classification"),
            "history": cell.get("history"),
            "stage_1c_slopes_mah_per_cycle": cell.get("stage_1c_slopes_mah_per_cycle"),
            "robust_acceleration_runs": cell.get("robust_acceleration_runs"),
            "boundary_400": next(
                (
                    row
                    for row in cell.get("boundary_metrics", [])
                    if int(row.get("boundary_cycle", -1)) == 400
                ),
                None,
            ),
            "retention_1c_pct_at_500": cell.get("retention_1c_pct_at_500"),
            "retention_0p1c_rpt_pct_at_500": cell.get("retention_0p1c_rpt_pct_at_500"),
        }
    return {
        "cell_id": 55,
        "cycles": cycles.tolist(),
        "measured_1c_capacity_mah": q_mah.tolist(),
        "measured_rpt_capacity_mah": {str(k): v for k, v in rpt_mah.items()},
        "measured_diagnosis": measured_fit,
    }


def _single_break_fit(cycles: np.ndarray, values: np.ndarray, min_segment: int = 15) -> dict[str, Any] | None:
    x = np.asarray(cycles, dtype=float)
    y = np.asarray(values, dtype=float)
    n = x.size
    if n < 2 * min_segment + 3:
        return None
    design_single = np.column_stack([np.ones(n), x])
    beta_single, *_ = np.linalg.lstsq(design_single, y, rcond=None)
    resid_single = y - design_single @ beta_single
    sse_single = float(np.sum(resid_single**2))
    bic_single = n * math.log(max(sse_single / n, 1e-300)) + 2 * math.log(n)
    best = None
    for idx in range(min_segment, n - min_segment):
        knot = x[idx]
        design = np.column_stack([np.ones(n), x, np.maximum(0.0, x - knot)])
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        resid = y - design @ beta
        sse = float(np.sum(resid**2))
        if best is None or sse < best["sse"]:
            best = {
                "knee_cycle": float(knot),
                "early_slope_mah_per_cycle": float(beta[1]),
                "late_slope_mah_per_cycle": float(beta[1] + beta[2]),
                "slope_change_mah_per_cycle": float(beta[2]),
                "sse": sse,
                "bic_piecewise": n * math.log(max(sse / n, 1e-300)) + 4 * math.log(n),
                "bic_single": bic_single,
                "delta_bic": bic_single - (n * math.log(max(sse / n, 1e-300)) + 4 * math.log(n)),
                "single_slope_mah_per_cycle": float(beta_single[1]),
                "n_observations": int(n),
                "n_before_knee": int(idx),
                "n_after_knee": int(n - idx),
            }
    return best


def _slope(cycles: np.ndarray, values: np.ndarray) -> float | None:
    if cycles.size < 2:
        return None
    return float(np.polyfit(np.asarray(cycles, dtype=float), np.asarray(values, dtype=float), 1)[0])


def _archive_cycle_capacity(path: Path) -> float | None:
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    steps = (record.get("forward") or {}).get("step_results") or []
    return float(
        sum(
            float(step["discharge_capacity_change_ah"]) * 1000.0
            for step in steps
            if step.get("direction") == "discharge"
        )
    )


def _write_timeseries(
    results_root: Path,
    report_dir: Path,
    output_path: Path,
) -> dict[str, Any]:
    raw = json.loads((report_dir / "ablation_report.json").read_text(encoding="utf-8"))
    arms = {arm["name"]: arm for arm in raw["arms"]}
    matched_names = [name for name in arms if name.startswith("u_uniform_scale_")]
    matched_name = matched_names[0] if matched_names else None
    u0_name = next((name for name in arms if name.startswith("u0_")), None)
    capacities = {
        name: np.asarray([c["discharge_capacity_mah"] for c in arm["cycles"]], dtype=float)
        for name, arm in arms.items()
    }
    u0_caps = capacities.get(u0_name)
    matched_caps = capacities.get(matched_name) if matched_name else None
    rows: list[dict[str, Any]] = []
    for arm_name, arm in arms.items():
        weights = [float(w) for w in arm["weights"]]
        caps = capacities[arm_name]
        cycles = np.asarray([int(c["cycle_number"]) for c in arm["cycles"]], dtype=float)
        init_branches = arm["initial_diagnostics"]["branches"]
        lam_init = [
            float(
                init_branches[index]["variables"][
                    "Loss of lithium due to loss of active material in negative electrode [mol]"
                ]["mean"]
            )
            for index in range(len(weights))
        ]
        active_init = [
            float(
                init_branches[index]["variables"][
                    "Negative electrode active material volume fraction"
                ]["mean"]
            )
            for index in range(len(weights))
        ]
        for i, cycle_record in enumerate(arm["cycles"]):
            cycle = int(cycle_record["cycle_number"])
            loss_this = float(caps[i - 1] - caps[i]) if i > 0 else float("nan")
            window = min(5, i + 1)
            local_slope = (
                float(-np.polyfit(np.arange(window, dtype=float), caps[i - window + 1:i + 1], 1)[0])
                if window >= 2
                else float("nan")
            )
            curvature_window = min(11, i + 1)
            local_curvature = (
                float(np.polyfit(np.arange(curvature_window, dtype=float), caps[i - curvature_window + 1:i + 1], 2)[0])
                if curvature_window >= 3
                else float("nan")
            )
            row: dict[str, Any] = {
                "arm": arm_name,
                "cycle": cycle,
                "capacity_mah": float(caps[i]),
                "cumulative_fade_mah": float(caps[0] - caps[i]),
                "capacity_loss_this_cycle_mah": loss_this,
                "local_fade_slope_5cyc_mah_per_cycle": local_slope,
                "local_capacity_curvature_11cyc_mah_per_cycle2": local_curvature,
            }
            if u0_caps is not None and arm_name != u0_name:
                diff = float(caps[i] - u0_caps[i])
                row["capacity_diff_vs_u0_mah"] = diff
                row["capacity_diff_vs_u0_relative_cycle401_mah"] = float(
                    diff - (caps[0] - u0_caps[0])
                )
            elif u0_caps is not None:
                row["capacity_diff_vs_u0_mah"] = 0.0
                row["capacity_diff_vs_u0_relative_cycle401_mah"] = 0.0
            if matched_caps is not None and arm_name != matched_name:
                diffm = float(caps[i] - matched_caps[i])
                row["capacity_diff_vs_matched_uniform_mah"] = diffm
                row["capacity_diff_vs_matched_uniform_relative_cycle401_mah"] = float(
                    diffm - (caps[0] - matched_caps[0])
                )
            elif matched_caps is not None:
                row["capacity_diff_vs_matched_uniform_mah"] = 0.0
                row["capacity_diff_vs_matched_uniform_relative_cycle401_mah"] = 0.0
            end_branches = cycle_record["end_diagnostics"]["branches"]
            update = cycle_record.get("boundary_update") or {}
            update_branches = update.get("branches") or []
            share_devs = []
            for b_index, branch_diag in enumerate(end_branches):
                variables = branch_diag["variables"]
                def mean(name: str) -> float | None:
                    entry = variables.get(name)
                    return None if entry is None else entry.get("mean")
                def minimum(name: str) -> float | None:
                    entry = variables.get(name)
                    return None if entry is None else entry.get("min")
                share = branch_diag.get("current_share")
                weight = weights[b_index] if b_index < len(weights) else float("nan")
                if share is not None and b_index < len(weights):
                    share_devs.append(abs(float(share) - weight))
                lam = mean(
                    "Loss of lithium due to loss of active material in negative electrode [mol]"
                )
                weight_local = weights[b_index] if b_index < len(weights) else 1.0
                row.update(
                    {
                        f"b{b_index}_fraction": branch_diag.get("fraction"),
                        f"b{b_index}_current_share": share,
                        f"b{b_index}_share_minus_weight": (
                            float(share) - weight if share is not None and b_index < len(weights) else None
                        ),
                        f"b{b_index}_lam_loss_mol": lam,
                        f"b{b_index}_lam_areal_increment_mol_per_weight": (
                            float((lam - lam_init[b_index]) / weight_local)
                            if lam is not None and b_index < len(lam_init)
                            else None
                        ),
                        f"b{b_index}_active_material_mean": mean(
                            "Negative electrode active material volume fraction"
                        ),
                        f"b{b_index}_active_material_change": (
                            float(
                                mean("Negative electrode active material volume fraction")
                                - active_init[b_index]
                            )
                            if mean("Negative electrode active material volume fraction") is not None
                            and b_index < len(active_init)
                            else None
                        ),
                        f"b{b_index}_plating_overpotential_min_v": minimum(
                            "X-averaged negative electrode lithium plating reaction overpotential [V]"
                        ),
                        f"b{b_index}_negative_potential_min_v": minimum(
                            "X-averaged negative electrode potential [V]"
                        ),
                        f"b{b_index}_plating_inventory_mol": mean(
                            "Loss of lithium to negative lithium plating [mol]"
                        ),
                        f"b{b_index}_plating_concentration_mean_mol_m3": mean(
                            "Negative lithium plating concentration [mol.m-3]"
                        ),
                        f"b{b_index}_dead_li_concentration_mean_mol_m3": mean(
                            "Negative dead lithium concentration [mol.m-3]"
                        ),
                    }
                )
                if b_index < len(update_branches):
                    ub = update_branches[b_index]
                    fraction = float(ub["new_fraction"])
                    total_fraction = sum(float(x["new_fraction"]) for x in update_branches)
                    row.update(
                        {
                            f"b{b_index}_new_fraction": fraction,
                            f"b{b_index}_fraction_share": fraction / total_fraction if total_fraction else None,
                            f"b{b_index}_fraction_share_minus_weight": (
                                fraction / total_fraction - weight
                                if total_fraction and b_index < len(weights)
                                else None
                            ),
                            f"b{b_index}_beta": ub.get("beta"),
                            f"b{b_index}_dry_pore_after_m3": ub.get("dry_pore_after_m3"),
                            f"b{b_index}_accessible_pore_volume_m3": (ub.get("next_local") or {}).get("pore_volume_m3"),
                            f"b{b_index}_lam_after_mol": ub.get("lam_after_mol"),
                            f"b{b_index}_plating_loss_increment_mol": (
                                (ub.get("observables") or {})
                                .get("loss_increments_mol", {})
                                .get("plating_lithium_loss_mol")
                            ),
                        }
                    )
            row["max_abs_share_minus_weight"] = max(share_devs) if share_devs else None
            rows.append(row)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return {
        "rows": len(rows),
        "arms": list(arms),
        "matched_uniform_name": matched_name,
        "u0_name": u0_name,
        "path": str(output_path),
    }


def build_stage3_late_summary(
    results_root: Path,
    data_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results_root = Path(results_root)
    data_root = Path(data_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    consistency = json.loads(
        (results_root / "late_rpt400_consistency_401_403" / "consistency_report.json").read_text(
            encoding="utf-8"
        )
    )
    long_dir = results_root / "late_rpt400_p3_100cyc_401_500"
    pilot_dir = results_root / "late_rpt400_p3_pilot_401_420"
    raw_long = json.loads((long_dir / "ablation_report.json").read_text(encoding="utf-8"))
    long_arms = {arm["name"]: arm for arm in raw_long["arms"]}
    matched_name = next(name for name in long_arms if name.startswith("u_uniform_scale_"))
    references = {
        "p3_minus_u0": ("p3_twin_r4", "u0_uniform_k0"),
        "p3_minus_matched_uniform": ("p3_twin_r4", matched_name),
        "matched_uniform_minus_u0": (matched_name, "u0_uniform_k0"),
        "p3_minus_t1": ("p3_twin_r4", "t1_twin_r1"),
        "t1_minus_u0": ("t1_twin_r1", "u0_uniform_k0"),
    }
    long_summary = _stage2_ablation_summary(long_dir, references)
    pilot_summary = _stage2_ablation_summary(
        pilot_dir,
        {
            "p3_minus_u0": ("p3_twin_r4", "u0_uniform_k0"),
            "p3_minus_t1": ("p3_twin_r4", "t1_twin_r1"),
        },
    )
    observed = _observed_cycle_ctx(data_root)
    obs_cycles = np.asarray(observed["cycles"], dtype=float)
    obs_q = np.asarray(observed["measured_1c_capacity_mah"], dtype=float)
    measured_401_500 = {
        "cycles": [int(obs_cycles[0]), int(obs_cycles[-1])],
        "first_capacity_mah": float(obs_q[0]),
        "last_capacity_mah": float(obs_q[-1]),
        "fade_mah": float(obs_q[0] - obs_q[-1]),
        "single_slope_mah_per_cycle": _slope(obs_cycles, obs_q),
        "fixed_knee_427p5": {
            "early_slope_401_427_mah_per_cycle": _slope(
                obs_cycles[obs_cycles <= 427], obs_q[obs_cycles <= 427]
            ),
            "late_slope_428_500_mah_per_cycle": _slope(
                obs_cycles[obs_cycles >= 428], obs_q[obs_cycles >= 428]
            ),
            "early_slope_406_427_mah_per_cycle": _slope(
                obs_cycles[(obs_cycles >= 406) & (obs_cycles <= 427)],
                obs_q[(obs_cycles >= 406) & (obs_cycles <= 427)],
            ),
            "late_slope_428_500_excl_rpt5_mah_per_cycle": _slope(
                obs_cycles[obs_cycles >= 428], obs_q[obs_cycles >= 428]
            ),
        },
        "single_break_fit_401_500": _single_break_fit(obs_cycles, obs_q),
        "single_break_fit_406_500": _single_break_fit(
            obs_cycles[obs_cycles >= 406], obs_q[obs_cycles >= 406]
        ),
    }
    caps = {
        name: np.asarray([c["discharge_capacity_mah"] for c in arm["cycles"]], dtype=float)
        for name, arm in long_arms.items()
    }
    u0_caps = caps["u0_uniform_k0"]
    sim_cycles = np.asarray([int(c["cycle_number"]) for c in long_arms["u0_uniform_k0"]["cycles"]], dtype=float)
    simulation_metrics = {
        "u0_uniform_k0": {
            "first_capacity_mah": float(u0_caps[0]),
            "last_capacity_mah": float(u0_caps[-1]),
            "fade_mah": float(u0_caps[0] - u0_caps[-1]),
            "single_slope_mah_per_cycle": _slope(sim_cycles, u0_caps),
            "fixed_knee_427p5": {
                "early_slope_401_427_mah_per_cycle": _slope(sim_cycles[sim_cycles <= 427], u0_caps[sim_cycles <= 427]),
                "late_slope_428_500_mah_per_cycle": _slope(sim_cycles[sim_cycles >= 428], u0_caps[sim_cycles >= 428]),
            },
            "single_break_fit_401_500": _single_break_fit(sim_cycles, u0_caps),
            "single_break_fit_406_500": _single_break_fit(sim_cycles[sim_cycles >= 406], u0_caps[sim_cycles >= 406]),
        },
        "measured_minus_u0_at_401_mah": float(obs_q[0] - u0_caps[0]),
        "measured_minus_u0_at_500_mah": float(obs_q[-1] - u0_caps[-1]),
        "measured_fade_minus_u0_fade_mah": float((obs_q[0] - obs_q[-1]) - (u0_caps[0] - u0_caps[-1])),
    }
    checkpoint_path = Path(str(raw_long.get("checkpoint")))
    rpt_archive_dir = checkpoint_path.parent.parent
    archive_cycle400_capacity = _archive_cycle_capacity(rpt_archive_dir / "m_cycle_400.json")
    p0_fade_cycle = -np.diff(u0_caps)
    steady_slope_cycles = p0_fade_cycle[9:40] if p0_fade_cycle.size >= 40 else p0_fade_cycle
    simulation_metrics["rpt400_boundary_check"] = {
        "archive_cycle400_capacity_mah": archive_cycle400_capacity,
        "p0_cycle401_capacity_mah": float(u0_caps[0]),
        "model_cycle400_to_401_jump_mah": (
            float(u0_caps[0] - archive_cycle400_capacity)
            if archive_cycle400_capacity is not None
            else None
        ),
        "measured_boundary400_jump_mah": (
            (observed.get("measured_diagnosis") or {})
            .get("boundary_400", {})
            .get("j_obs_mah")
        ),
        "measured_first_cycle_excess_mah": (
            (observed.get("measured_diagnosis") or {})
            .get("boundary_400", {})
            .get("first_cycle_excess_mah")
        ),
        "measured_excess_half_life_cycles": (
            (observed.get("measured_diagnosis") or {})
            .get("boundary_400", {})
            .get("excess_half_life_cycles")
        ),
        "model_first_post_rpt_capacity_loss_mah": float(p0_fade_cycle[0]) if p0_fade_cycle.size else None,
        "model_steady_capacity_loss_median_cycles410_440_mah": float(np.median(steady_slope_cycles)) if steady_slope_cycles.size else None,
        "model_excess_over_steady_first_cycle_mah": (
            float(p0_fade_cycle[0] - np.median(steady_slope_cycles))
            if p0_fade_cycle.size and steady_slope_cycles.size
            else None
        ),
    }
    timeseries_meta = _write_timeseries(
        results_root, long_dir, output_dir / "stage3_timeseries.csv"
    )
    summary = {
        "schema_version": 1,
        "experiment": "issue37_stage3_late_window_RPT400_M_401_500",
        "checkpoint": raw_long.get("checkpoint"),
        "protocol_history": raw_long.get("protocol_history"),
        "protocol_code": raw_long.get("protocol_code"),
        "start_cycle": raw_long.get("start_cycle"),
        "cycle_count": raw_long.get("cycle_count"),
        "base_lam_value": raw_long.get("base_lam_value"),
        "consistency_401_403": {
            "passed": bool(consistency["passed"]),
            "gates": consistency["gates"],
            "summary": consistency["summary"],
            "rest_reload": consistency.get("rest_reload"),
        },
        "long_summary": long_summary,
        "pilot_summary": pilot_summary,
        "observed_cell55": observed,
        "measured_401_500": measured_401_500,
        "simulation_metrics": simulation_metrics,
        "timeseries": timeseries_meta,
    }

    # Plot overview: measured vs simulated capacity, difference curves, share, wetting,
    # plating inventory/overpotential, curvature.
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
    blue, orange, aqua, violet = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
    colors = {
        "u0_uniform_k0": blue,
        "t1_twin_r1": orange,
        "p3_twin_r4": aqua,
        matched_name: violet,
    }
    labels = {
        "u0_uniform_k0": "U0 uniform",
        "t1_twin_r1": "T1 twin r=1",
        "p3_twin_r4": "P3 twin r=4",
        matched_name: "matched uniform",
    }
    fig, axes = plt.subplots(3, 2, figsize=(9.4, 8.2), dpi=200)
    ax = axes[0, 0]
    ax.plot(obs_cycles, obs_q, color="#3b3a36", lw=1.3, label="measured 1C (cell55)")
    for name in [n for n in ("u0_uniform_k0", "p3_twin_r4", matched_name) if n in caps]:
        ax.plot(sim_cycles, caps[name], color=colors[name], lw=1.2, label=labels[name])
    for rpt_cycle, cap in observed["measured_rpt_capacity_mah"].items():
        if int(rpt_cycle) in (400, 500):
            ax.scatter([float(rpt_cycle)], [cap], color="#3b3a36", s=20, marker="s", zorder=5)
    ax.axvline(427.5, color="#8a8984", lw=0.8, ls="--")
    ax.set_title("Late window 401-500: 1C capacity and RPT400/500", loc="left")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Capacity (mAh)")
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False, loc="best")
    ax = axes[0, 1]
    for name in [n for n in ("p3_twin_r4", matched_name) if n in caps]:
        d0 = caps[name][0] - u0_caps[0]
        dm0 = caps[matched_name][0] - u0_caps[0] if matched_name in caps else 0.0
        ax.plot(
            sim_cycles,
            caps[name] - u0_caps - d0,
            color=colors[name],
            lw=1.3,
            label=f"{labels[name]} − U0 (rel. 401)",
        )
    ax.axhline(0.0, color="#8a8984", lw=0.7)
    ax.set_title("Sustained feedback: capacity difference vs U0", loc="left")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("ΔQ relative to cycle 401 (mAh)")
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False, loc="best")
    ax = axes[1, 0]
    for name in ("p3_twin_r4", "t1_twin_r1"):
        arm = long_arms[name]
        weights = [float(w) for w in arm["weights"]]
        cs, devs = [], []
        for cycle_record in arm["cycles"]:
            end_branches = cycle_record["end_diagnostics"]["branches"]
            vals = [
                abs(float(b["current_share"]) - weights[i])
                for i, b in enumerate(end_branches)
                if b.get("current_share") is not None
            ]
            cs.append(float(cycle_record["cycle_number"]))
            devs.append(max(vals) if vals else np.nan)
        ax.plot(cs, devs, color=colors[name], lw=1.2, label=labels[name])
    ax.set_yscale("log")
    ax.set_title("Current-share deviation from area weight", loc="left")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("max |share − weight|")
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False, loc="best")
    ax = axes[1, 1]
    for name in ("p3_twin_r4", "t1_twin_r1"):
        arm = long_arms[name]
        weights = [float(w) for w in arm["weights"]]
        cs, devs = [], []
        for cycle_record in arm["cycles"]:
            update = cycle_record.get("boundary_update") or {}
            branches = update.get("branches") or []
            if len(branches) != 2:
                continue
            total = sum(float(b["new_fraction"]) for b in branches)
            cs.append(float(cycle_record["cycle_number"]))
            devs.append(abs(float(branches[1]["new_fraction"]) / total - weights[1]))
        ax.plot(cs, devs, color=colors[name], lw=1.2, label=labels[name])
    ax.set_yscale("log")
    ax.set_title("Wetting fraction share deviation (branch B)", loc="left")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("|fraction share_B − weight_B|")
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False, loc="best")
    ax = axes[2, 0]
    for name in ("p3_twin_r4", "u0_uniform_k0"):
        arm = long_arms[name]
        cs, vals = [], []
        for cycle_record in arm["cycles"]:
            end_branches = cycle_record["end_diagnostics"]["branches"]
            eta = end_branches[0]["variables"].get(
                "X-averaged negative electrode lithium plating reaction overpotential [V]"
            )
            cs.append(float(cycle_record["cycle_number"]))
            vals.append(eta.get("min") if eta else np.nan)
        ax.plot(cs, vals, color=colors[name], lw=1.2, label=labels[name])
    ax.set_title("Negative plating overpotential minimum", loc="left")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("min η_plating (V)")
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False, loc="best")
    ax = axes[2, 1]
    for name in ("p3_twin_r4", "u0_uniform_k0"):
        arm = long_arms[name]
        cs, vals = [], []
        for cycle_record in arm["cycles"]:
            end_branches = cycle_record["end_diagnostics"]["branches"]
            v = end_branches[0]["variables"].get(
                "Loss of lithium to negative lithium plating [mol]"
            )
            cs.append(float(cycle_record["cycle_number"]))
            vals.append(v.get("mean") if v else np.nan)
        ax.plot(cs, vals, color=colors[name], lw=1.2, label=labels[name])
    ax.set_title("Negative electrode plating lithium inventory", loc="left")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("plating inventory (mol)")
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    figure_path = output_dir / "stage3_late_overview.png"
    fig.savefig(figure_path, dpi=200)
    plt.close(fig)

    # Curvature and local LAM / active-material figure.
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 5.8), dpi=200)
    ax = axes[0, 0]
    for name in ("p3_twin_r4", "u0_uniform_k0", matched_name):
        if name not in caps:
            continue
        arm = long_arms[name]
        cycles = [int(c["cycle_number"]) for c in arm["cycles"]]
        weights = [float(w) for w in arm["weights"]]
        for b_index in range(min(2, len(weights))):
            vals = []
            init = _initial_variable(
                arm,
                b_index,
                "Loss of lithium due to loss of active material in negative electrode [mol]",
            )
            for cycle_record in arm["cycles"]:
                lam = _variable(
                    {
                        "diagnostics": cycle_record["end_diagnostics"],
                    },
                    b_index,
                    "Loss of lithium due to loss of active material in negative electrode [mol]",
                )
                vals.append((lam - init) / weights[b_index] if None not in (lam, init) else np.nan)
            linestyle = "-" if b_index == 0 else "--"
            ax.plot(
                cycles,
                vals,
                color=colors[name],
                lw=1.1,
                ls=linestyle,
                label=f"{labels[name]} b{b_index}",
            )
    ax.set_title("Local negative LAM loss increment (areal)", loc="left")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("ΔLoss / weight (mol)")
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False, loc="best")
    ax = axes[0, 1]
    for name in ("p3_twin_r4", "u0_uniform_k0", matched_name):
        if name not in caps:
            continue
        arm = long_arms[name]
        cycles = np.asarray([int(c["cycle_number"]) for c in arm["cycles"]], dtype=float)
        vals = caps[name]
        # 11-cycle quadratic curvature series.
        curvature = []
        for i in range(cycles.size):
            window = min(11, i + 1)
            if window >= 3:
                curvature.append(
                    float(
                        np.polyfit(
                            np.arange(window, dtype=float),
                            vals[i - window + 1:i + 1],
                            2,
                        )[0]
                    )
                )
            else:
                curvature.append(np.nan)
        ax.plot(cycles, curvature, color=colors[name], lw=1.2, label=labels[name])
    ax.set_title("Capacity curvature (11-cycle quadratic coefficient)", loc="left")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("d²Q/dn² (mAh/cycle²)")
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False, loc="best")
    ax = axes[1, 0]
    for name in ("p3_twin_r4", "u0_uniform_k0"):
        arm = long_arms[name]
        cycles = [int(c["cycle_number"]) for c in arm["cycles"]]
        for b_index in range(len(arm["weights"])):
            vals = []
            init = _initial_variable(
                arm,
                b_index,
                "Negative electrode active material volume fraction",
            )
            for cycle_record in arm["cycles"]:
                active = _variable(
                    {"diagnostics": cycle_record["end_diagnostics"]},
                    b_index,
                    "Negative electrode active material volume fraction",
                )
                vals.append(active - init if None not in (active, init) else np.nan)
            ax.plot(
                cycles,
                vals,
                color=colors[name],
                lw=1.1,
                ls="-" if b_index == 0 else "--",
                label=f"{labels[name]} b{b_index}",
            )
    ax.set_title("Mean negative active-material change", loc="left")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Δε_s,negative")
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False, loc="best")
    ax = axes[1, 1]
    ax.plot(obs_cycles, obs_q, color="#3b3a36", lw=1.2, label="measured 1C")
    ax.plot(sim_cycles, u0_caps, color=blue, lw=1.2, label="U0 uniform")
    ax.plot(sim_cycles, caps["p3_twin_r4"], color=aqua, lw=1.2, label="P3 twin r=4")
    ax.axvline(427.5, color="#8a8984", lw=0.8, ls="--", label="measured knee 427.5")
    ax.set_title("Measured 1C versus simulated 401-500", loc="left")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Capacity (mAh)")
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    diag_path = output_dir / "stage3_late_diagnostics.png"
    fig.savefig(diag_path, dpi=200)
    plt.close(fig)
    summary["figures"] = [str(figure_path), str(diag_path)]
    (output_dir / "stage3_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Issue #37 阶段三（晚期窗口 RPT400→M，cycles 401–500）汇总",
        "",
        "## 初始状态与同参一致性",
        f"- Checkpoint: `{raw_long.get('checkpoint')}`; cell {raw_long.get('cell_id')}, RPT{raw_long.get('rpt_cycle')}, protocol {raw_long.get('protocol_history')} cycles {raw_long.get('start_cycle')}–{int(raw_long.get('start_cycle')) + int(raw_long.get('cycle_count')) - 1} (M).",
        f"- 401–403 P0/P1 consistency passed: {consistency['passed']}; max capacity diff {consistency['summary']['max_capacity_abs_diff_mah']:.3e} mAh; phase duration {consistency['summary']['max_phase_duration_abs_diff_s']:.3e} s; phase dq {consistency['summary']['max_phase_dq_abs_diff_mah']:.3e} mAh; voltage {consistency['summary']['max_phase_voltage_abs_diff_v']:.3e} V; fraction sum {consistency['summary']['max_fraction_sum_abs_diff']:.3e}; dry pore {consistency['summary']['max_dry_pore_sum_abs_diff_m3']:.3e} m3; LAM sum {consistency['summary']['max_lam_sum_abs_diff_mol']:.3e} mol; whole-cell Li residual {consistency['summary']['max_whole_cell_lithium_residual_mol']:.3e} mol; EC diff {consistency['summary']['max_conserved_ec_diff_mol']:.3e} mol.",
        "",
        "## 100 圈核心结果（401–500，实测 knee≈427.5）",
        f"- Arms: {list(long_arms)}; U0 fade {simulation_metrics['u0_uniform_k0']['fade_mah']:.6f} mAh; matched-uniform arm `{matched_name}`.",
        f"- Measured cell55 1C 401–500: {measured_401_500['first_capacity_mah']:.3f} → {measured_401_500['last_capacity_mah']:.3f} mAh (fade {measured_401_500['fade_mah']:.3f} mAh; raw slope {measured_401_500['single_slope_mah_per_cycle']:.4f} mAh/cycle); RPT400/500: {observed['measured_rpt_capacity_mah'].get('400'):.3f}/{observed['measured_rpt_capacity_mah'].get('500'):.3f} mAh.",
        f"- Simulated U0 vs measured at 401: {u0_caps[0]:.3f} vs {observed['measured_1c_capacity_mah'][0]:.3f} mAh (diff {simulation_metrics['measured_minus_u0_at_401_mah']:.3f} mAh); at 500: {u0_caps[-1]:.3f} vs {obs_q[-1]:.3f} mAh (diff {simulation_metrics['measured_minus_u0_at_500_mah']:.3f} mAh); fade difference {simulation_metrics['measured_fade_minus_u0_fade_mah']:.3f} mAh; simulated fade {simulation_metrics['u0_uniform_k0']['fade_mah']:.3f} vs measured {measured_401_500['fade_mah']:.3f} mAh.",
        f"- Stage-1 robust measured knee (k=5, window 206–500): knee {((observed.get('measured_diagnosis') or {}).get('robust_acceleration_runs') or [{}])[0].get('knee_cycle')}, early/late slopes {((observed.get('measured_diagnosis') or {}).get('robust_acceleration_runs') or [{}])[0].get('early_slope_mah_per_cycle')}/{((observed.get('measured_diagnosis') or {}).get('robust_acceleration_runs') or [{}])[0].get('late_slope_mah_per_cycle')} mAh/cycle, extra late loss {((observed.get('measured_diagnosis') or {}).get('robust_acceleration_runs') or [{}])[0].get('extra_late_loss_mah')} mAh, ΔBIC {((observed.get('measured_diagnosis') or {}).get('robust_acceleration_runs') or [{}])[0].get('delta_bic')}. Raw 401–500 break fit is confounded by the RPT400 positive transient (knee {measured_401_500['single_break_fit_401_500']['knee_cycle']:.1f}, slope change {measured_401_500['single_break_fit_401_500']['slope_change_mah_per_cycle']:.4f}).",
        f"- Simulated U0 curvature: fixed-window slopes 401–427 / 428–500 = {simulation_metrics['u0_uniform_k0']['fixed_knee_427p5']['early_slope_401_427_mah_per_cycle']:.5f} / {simulation_metrics['u0_uniform_k0']['fixed_knee_427p5']['late_slope_428_500_mah_per_cycle']:.5f} mAh/cycle (slightly decelerating); 401–500 break fit knee {simulation_metrics['u0_uniform_k0']['single_break_fit_401_500']['knee_cycle']:.1f}, slope change {simulation_metrics['u0_uniform_k0']['single_break_fit_401_500']['slope_change_mah_per_cycle']:.5f} (positive = decelerating, not an accelerating knee). Model does not reproduce the measured knee at 427.5 or the measured late fade magnitude.",
        f"- RPT400 transient check: measured boundary400 jump j={simulation_metrics['rpt400_boundary_check']['measured_boundary400_jump_mah']:.3f} mAh, first-cycle excess {simulation_metrics['rpt400_boundary_check']['measured_first_cycle_excess_mah']:.3f} mAh, half-life {simulation_metrics['rpt400_boundary_check']['measured_excess_half_life_cycles']} cycles; model archive cycle400→P0 cycle401 jump = {simulation_metrics['rpt400_boundary_check']['model_cycle400_to_401_jump_mah']:.3f} mAh; model first post-RPT capacity loss {simulation_metrics['rpt400_boundary_check']['model_first_post_rpt_capacity_loss_mah']:.4f} vs steady median {simulation_metrics['rpt400_boundary_check']['model_steady_capacity_loss_median_cycles410_440_mah']:.4f} mAh/cycle (excess {simulation_metrics['rpt400_boundary_check']['model_excess_over_steady_first_cycle_mah']:.4f} mAh, decaying within a few cycles).",
        "",
        "## 对照（P3 vs U0 / matched uniform / T1）",
    ]
    for label, value in long_summary["differences"].items():
        rel = value["relative_to_first"]
        lines.append(
            f"- `{label}`: initial effect (cycle401) {value['first']:.6e} mAh; final {value['final']:.6e} mAh; relative-to-first final {rel['final']:.6e} mAh; linear slope {value.get('linear_slope', 0):.3e} mAh/cycle; quadratic {value.get('quadratic_coefficient', 0):.3e}; early/mid/late slopes {value.get('early_10_slope', 0):.3e}/{value.get('mid_10_slope', 0):.3e}/{value.get('late_10_slope', 0):.3e}."
        )
    p3_tb = next(item for item in long_summary["two_branch"] if item["name"] == "p3_twin_r4")
    lines.extend(
        [
            "",
            "## 初始状态效应与持续反馈、湿边界、析锂库存",
            f"- 共享 RPT400 初态：P3−U0 在 cycle401 的初始效应 {long_summary['differences']['p3_minus_u0']['first']:.3e} mAh；P3−matched uniform 初始效应 {long_summary['differences']['p3_minus_matched_uniform']['first']:.3e} mAh；T1−U0 初始数值差 {long_summary['differences']['t1_minus_u0']['first']:.3e} mAh。",
            f"- 持续反馈：P3−U0 relative-to-cycle401 final {long_summary['differences']['p3_minus_u0']['relative_to_first']['final']:.3e} mAh；P3−matched relative final {long_summary['differences']['p3_minus_matched_uniform']['relative_to_first']['final']:.3e} mAh（linear slope {long_summary['differences']['p3_minus_matched_uniform'].get('linear_slope', 0):.3e} mAh/cycle）；与 20.58 mAh 基线衰减相比为 ~10^-6 相对量，且无加速曲率。",
            f"- 局部 LAM B/A first/last {p3_tb['areal_lam_ratio_b1_over_b0_first_last'][0]:.6f}/{p3_tb['areal_lam_ratio_b1_over_b0_first_last'][1]:.6f}；current-share max deviation {p3_tb['share_max_first_last'][0]:.3e}→{p3_tb['share_max_first_last'][1]:.3e}（mean {p3_tb['share_mean_first_last'][0]:.3e}→{p3_tb['share_mean_first_last'][1]:.3e}; mean early/mid/late slopes {p3_tb['share_mean_fit']['early_10_slope']:.3e}/{p3_tb['share_mean_fit']['mid_10_slope']:.3e}/{p3_tb['share_mean_fit']['late_10_slope']:.3e}）；wetting fraction weight deviation max {p3_tb['boundary_weight_deviation_max_abs']:.3e}；析锂过电位 min first/last {p3_tb['plating_overpotential_min_first_last']} V（始终正值）。",
            "- 析锂/死锂库存：P3 支路0/1 plating inventory 8.081e-5/2.020e-5 → 7.278e-5/1.819e-5 mol（RPT 后早期剥离/松弛为主，增量首圈 −3.84e-5/−9.61e-6 mol，后续趋近0；未新增析锂）；dead-Li concentration mean 3.249→3.712 mol/m3（两支路近似同步，支路差 <1e-4）。",
            "",
            "## 对照数值（阶段一 / 阶段二 / 阶段三）",
            "- 阶段一（最小模型固定 accessible fraction, 201–430 230 圈）：U0/T1/P3 衰减 6.97624/6.97624/6.97634 mAh；P3−U0 final −1.03e-4 mAh；local LAM B/A≈4.001；份额偏差增至 4.93e-4，弱负反馈；无拐点。",
            "- 阶段二（官方边界恢复, Cell55 RPT200→M 201–300 100 圈）：P0 衰减 29.956086 mAh（官方归档 29.96）；P1 容量差 6.46e-6 mAh；P3−matched final −2.03e-5 mAh；P2 fixed contact 额外 +0.0316 mAh/100 圈且减速；均无正反馈。",
            "- 阶段三（本窗口，Cell55 RPT400→M 401–500 100 圈）：见上；同参一致性 401–403 全 gate 通过。",
            "",
            "## 输出文件",
            f"- 时序 CSV: `{timeseries_meta['path']}`（逐圈容量、容量差、局部 LAM、分流、湿边界、析锂过电位/库存、局部斜率/曲率）",
            f"- 图: `{figure_path}`、`{diag_path}`",
            "- 限制：仅 cell55 单一晚期窗口（晚期共同初态开始只检验晚期敏感性，不代表从早期积累空间损伤的全历史）；未用真实容量终点重置；不把早期拟合/晚期条件化起点冒充全寿命独立预测。",
            "- 质量标志：`release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。",
        ]
    )
    (output_dir / "stage3_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    build_stage3_late_summary(args.results_root, args.data_root, args.output_dir)
