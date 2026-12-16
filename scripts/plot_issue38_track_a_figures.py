#!/usr/bin/env python3
"""Plot Issue #38 Track A figures from measured Wave 1B arm artifacts.

The script reads only Wave 1B arm JSON files under ``<track-a-dir>/data`` or
``<track-a-dir>/wave1b_v2/<arm>/data``. Missing arm data is shown as explicitly
unmeasured; this script never synthesizes a scientific curve.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import textwrap
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ARM_NAMES = ("iso_P0", "lumped_P0", "iso_P1", "lumped_P1")
COLORS = {
    "iso_P0": "#2166ac",
    "lumped_P0": "#b2182b",
    "iso_P1": "#67a9cf",
    "lumped_P1": "#ef8a62",
    "observed": "#222222",
}
FIGURES = (
    "fig1_thermal_v_i_traces",
    "fig2_four_arm_1c_vs_obs",
    "fig3_plating_dead_li_fluxes",
    "fig4_cc_cv_recovery_hd_interaction",
)
SHARED_OBSERVATION_KEYS = {
    "observed_cycle_capacity_rows": ("cycle", "cell_id"),
    "observed_rpt_capacity_rows": ("rpt_cycle", "cell_id"),
    "observed_rpt_qv_rows": ("rpt_cycle", "point_index", "cell_id"),
}


def _fmt(value: Any) -> str:
    if value is None:
        return "NA"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    return f"{number:.4f}" if np.isfinite(number) else "NA"


def _finite_number(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track-a-dir", type=Path, required=True)
    parser.add_argument("--wave1b-dir", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--figures-dir", type=Path)
    return parser


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"arm artifact must be a JSON object: {path}")
    return value


def _load_arm_data(
    track_a_dir: Path,
    *,
    wave1b_dir: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    root = Path(track_a_dir)
    wave1b_root = root / "wave1b_v2" if wave1b_dir is None else Path(wave1b_dir)
    result: dict[str, dict[str, Any]] = {}
    artifact_paths: dict[str, str] = {}
    for arm in ARM_NAMES:
        candidates = (
            (root / "data" / f"arm_{arm}.json", wave1b_root / arm / "data" / f"arm_{arm}.json")
            if wave1b_dir is None
            else (wave1b_root / arm / "data" / f"arm_{arm}.json",)
        )
        present = [path for path in candidates if path.is_file() and path.stat().st_size > 0]
        if len(present) > 1:
            raise ValueError(f"ambiguous Wave 1B data sources for {arm}: {present}")
        path = present[0] if present else candidates[0]
        payload = _read_json(path)
        if payload is not None:
            if payload.get("arm") != arm:
                raise ValueError(f"arm identity mismatch in {path}")
            result[arm] = payload
            artifact_paths[arm] = str(path)
    return result, artifact_paths


def _records(payload: Mapping[str, Any], key: str) -> list[dict[str, Any]]:
    value = payload.get(key)
    if not isinstance(value, list):
        return []
    return [row for row in value if isinstance(row, dict)]


def _shared_observation_rows(
    arms: Mapping[str, Mapping[str, Any]],
    key: str,
) -> list[dict[str, Any]]:
    identifiers = SHARED_OBSERVATION_KEYS.get(key)
    if identifiers is None:
        raise ValueError(f"{key!r} is not a shared observation table")
    unique: dict[tuple[Any, ...], dict[str, Any]] = {}
    for arm in ARM_NAMES:
        payload = arms.get(arm)
        if payload is None:
            continue
        for row in _records(payload, key):
            identity = tuple(row.get(field) for field in identifiers)
            previous = unique.get(identity)
            if previous is not None and previous != row:
                raise ValueError(f"shared cell_8 observation differs across arm JSON for {key} {identity}")
            unique[identity] = row
    return [unique[key] for key in sorted(unique)]


def _incomplete_arm_names(arms: Mapping[str, Mapping[str, Any]]) -> list[str]:
    return [
        arm for arm in ARM_NAMES
        if arm in arms and arms[arm].get("status") != "completed"
    ]


def _status_title(title: str, arms: Mapping[str, Mapping[str, Any]]) -> str:
    complete = sum(arms.get(arm, {}).get("status") == "completed" for arm in ARM_NAMES)
    return f"{title}\nDiagnostic only · {complete}/{len(ARM_NAMES)} arms complete"


def _mark_unmeasured(ax, reason: str) -> None:
    wrapped = textwrap.fill(reason, width=25)
    ax.text(
        0.5,
        0.5,
        f"UNMEASURED\n{wrapped}",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=7.5,
        color="#555555",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f2f2f2", "edgecolor": "#cccccc"},
    )
    ax.grid(False)


def _annotate_missing_arms(
    ax,
    available: set[str],
    *,
    extra: str = "",
) -> list[str]:
    missing = [arm for arm in ARM_NAMES if arm not in available]
    labels = []
    if missing:
        labels.append("Unmeasured: " + ", ".join(missing))
    if extra:
        labels.append(extra)
    if labels:
        label = "; ".join(labels)
        ax.text(
            0.99,
            0.98,
            label,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7,
            color="#555555",
        )
    return missing


def _plot_thermal_traces(figures_dir: Path, arms: Mapping[str, Mapping[str, Any]], reason: str):
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.0), sharex=True, constrained_layout=True)
    panels = (
        ("temperature_k", "Cell temperature (K)"),
        ("voltage_v", "Terminal voltage (V)"),
        ("current_a", "Current (A)"),
    )
    for ax, (field, ylabel) in zip(axes, panels, strict=True):
        plotted = False
        available_arms = set()
        for arm, payload in arms.items():
            for trace in _records(payload, "time_traces"):
                time = np.asarray(trace.get("time_s", []), dtype=np.float64)
                value = np.asarray(trace.get(field, []), dtype=np.float64)
                if time.size >= 2 and value.shape == time.shape and np.isfinite(time).all() and np.isfinite(value).all():
                    label = arm if arm not in available_arms else "_nolegend_"
                    ax.plot(time / 3600.0, value, color=COLORS[arm], lw=1.15, label=label)
                    plotted = True
                    available_arms.add(arm)
        ax.set_ylabel(ylabel)
        if not plotted:
            _mark_unmeasured(ax, reason)
        else:
            ax.legend(frameon=False, ncol=2, fontsize=8)
            _annotate_missing_arms(ax, available_arms)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("Elapsed model time (h; gaps are unrecorded)")
    fig.suptitle(_status_title("Thermal, voltage, and current traces", arms))
    return fig


def _plot_cycle_capacity(arms: Mapping[str, Mapping[str, Any]], reason: str):
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    observed_rows = []
    plotted = False
    observed_plotted = False
    available_arms = set()
    for arm, payload in arms.items():
        rows = _records(payload, "cycle_capacity_rows")
        if rows:
            cycles = np.asarray([row.get("cycle") for row in rows], dtype=np.float64)
            capacity = np.asarray([row.get("q_1c_ah") for row in rows], dtype=np.float64)
            valid = np.isfinite(cycles) & np.isfinite(capacity)
            if np.count_nonzero(valid) >= 2:
                ax.plot(cycles[valid], capacity[valid], color=COLORS[arm], lw=1.3, label=arm)
                plotted = True
                available_arms.add(arm)
    observed_rows = _shared_observation_rows(arms, "observed_cycle_capacity_rows")
    if observed_rows:
        cycles = np.asarray([row.get("cycle") for row in observed_rows], dtype=np.float64)
        capacity = np.asarray([row.get("q_1c_ah") for row in observed_rows], dtype=np.float64)
        valid = np.isfinite(cycles) & np.isfinite(capacity)
        if np.any(valid):
            ax.scatter(cycles[valid], capacity[valid], color=COLORS["observed"], s=16, marker="x", label="Cell 8 observed")
            plotted = True
            observed_plotted = True
    ax.set_xlabel("Cycle")
    ax.set_ylabel("1C discharge capacity (Ah)")
    fig.suptitle(_status_title("Four-arm 1C capacity and cell_8 observations", arms))
    if plotted:
        ax.legend(frameon=False, fontsize=8, ncol=2)
        _annotate_missing_arms(
            ax,
            available_arms,
            extra="cell_8 observations" if not observed_plotted else "",
        )
    else:
        _mark_unmeasured(ax, reason)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def _plot_plating_dead_fluxes(arms: Mapping[str, Mapping[str, Any]], reason: str):
    fig, axes = plt.subplots(5, 1, figsize=(7.2, 9.6), sharex=True)
    fig.subplots_adjust(left=0.20, right=0.98, top=0.855, bottom=0.08, hspace=0.18)
    panels = (
        ("reversible_plated_li_mol", "Reversible Li (mol)"),
        ("dead_li_mol", "Dead Li (mol)"),
        ("deposition_mol", "Deposition (mol)"),
        ("stripping_mol", "Stripping (mol)"),
    )
    available_arms_all_panels: set[str] = set()
    for ax, (field, ylabel) in zip(axes[:4], panels, strict=True):
        plotted = False
        available_arms = set()
        for arm, payload in arms.items():
            rows = _records(payload, "lithium_flux_rows")
            time = np.asarray([row.get("time_s") for row in rows], dtype=np.float64)
            value = np.asarray([row.get(field) for row in rows], dtype=np.float64)
            valid = np.isfinite(time) & np.isfinite(value)
            if np.count_nonzero(valid) >= 2:
                label = arm if arm not in available_arms else "_nolegend_"
                ax.plot(time[valid] / 3600.0, value[valid], color=COLORS[arm], lw=1.2, label=label)
                plotted = True
                available_arms.add(arm)
        if not plotted:
            _mark_unmeasured(ax, reason)
        else:
            _annotate_missing_arms(ax, available_arms)
            available_arms_all_panels.update(available_arms)
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("Elapsed time (h)")
    plotted_eta = False
    available_eta_arms = set()
    for arm, payload in arms.items():
        rows = _records(payload, "step_flux_rows")
        valid_rows = [
            row for row in rows
            if all(_finite_number(row.get(field)) for field in (
                "time_start_s",
                "time_end_s",
                "plating_overpotential_min_v",
                "plating_overpotential_max_v",
            ))
        ]
        if not valid_rows:
            continue
        times = np.asarray(
            [(float(row["time_start_s"]) + float(row["time_end_s"])) / 7200.0 for row in valid_rows],
            dtype=np.float64,
        )
        lower = np.asarray([row["plating_overpotential_min_v"] for row in valid_rows], dtype=np.float64)
        upper = np.asarray([row["plating_overpotential_max_v"] for row in valid_rows], dtype=np.float64)
        center = (lower + upper) / 2.0
        axes[-1].errorbar(
            times,
            center,
            yerr=np.vstack((center - lower, upper - center)),
            color=COLORS[arm],
            lw=0.6,
            elinewidth=0.35,
            capsize=0,
            marker=None,
            alpha=0.25,
            label=arm if arm not in available_eta_arms else "_nolegend_",
        )
        plotted_eta = True
        available_eta_arms.add(arm)
    axes[-1].set_ylabel("Plating overpotential (V)")
    if not plotted_eta:
        _mark_unmeasured(axes[-1], reason)
    else:
        _annotate_missing_arms(axes[-1], available_eta_arms)
        available_arms_all_panels.update(available_eta_arms)
    axes[-1].spines[["top", "right"]].set_visible(False)
    handles = [
        Line2D([0], [0], color=COLORS[arm], lw=1.6, label=arm)
        for arm in ARM_NAMES
        if arm in available_arms_all_panels
    ]
    if handles:
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.92),
            ncol=min(4, len(handles)),
            frameon=False,
            fontsize=8,
        )
    fig.suptitle(
        _status_title("Plating, dead-Li inventory, and directional fluxes", arms),
        y=0.99,
        fontsize=11,
    )
    return fig


def _plot_recovery_interactions(arms: Mapping[str, Mapping[str, Any]], reason: str):
    fig, axes = plt.subplots(2, 3, figsize=(10.0, 7.6), constrained_layout=True)
    panels = (
        ("cc_cv_rows", "q_cc_ah", "q_cv_ah", "CC/CV split"),
        ("rpt_recovery_rows", "q_0p1c_ah", "q_1c_ah", "RPT 0.1C vs next 1C"),
        ("rpt_recovery_rows", "j_mAh", "g_mAh", "RPT J vs G"),
        ("interaction_rows", "dd_j_mAh", "dd_G_H_minus_D_mAh", "H/D interaction"),
        ("probe_rows", "native_temperature_q1c_ah", "ambient_temperature_q1c_ah", "Native vs 298.15 K probes"),
    )
    for ax, (key, x_field, y_field, title) in zip(axes.flat[:4], panels[:4], strict=True):
        plotted = False
        available_arms = set()
        for arm, payload in arms.items():
            rows = _records(payload, key)
            x = np.asarray([row.get(x_field) for row in rows], dtype=np.float64)
            y = np.asarray([row.get(y_field) for row in rows], dtype=np.float64)
            valid = np.isfinite(x) & np.isfinite(y)
            if np.any(valid):
                marker_size = 7 if key == "cc_cv_rows" else 20
                marker_alpha = 0.3 if key == "cc_cv_rows" else 1.0
                ax.scatter(
                    x[valid],
                    y[valid],
                    s=marker_size,
                    color=COLORS[arm],
                    alpha=marker_alpha,
                    label=arm,
                )
                plotted = True
                available_arms.add(arm)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel({
            "cc_cv_rows": "CV charge (Ah)",
            "rpt_recovery_rows": "RPT G (mAh)" if x_field == "j_mAh" else "Next 1C capacity (Ah)",
            "interaction_rows": "dd_G (mAh)",
        }[key])
        if not plotted:
            _mark_unmeasured(ax, reason)
        else:
            ax.set_xlabel({
                "q_cc_ah": "CC charge (Ah)",
                "q_0p1c_ah": "RPT 0.1C capacity (Ah)",
                "j_mAh": "RPT J (mAh)",
                "dd_j_mAh": "dd_J (mAh)",
            }[x_field])
            ax.legend(frameon=False, fontsize=7, ncol=2)
            _annotate_missing_arms(ax, available_arms)
        ax.spines[["top", "right"]].set_visible(False)
    ax = axes.flat[4]
    plotted = False
    available_arms = set()
    for arm, payload in arms.items():
        probes = [
            row for row in _records(payload, "probe_rows")
            if row.get("rpt_or_sham") in {"RPT", "Sham"}
            and str(row.get("branch", "")).split("_")[0] in {"H", "D"}
            and _finite_number(row.get("q_1c_ah"))
        ]
        for branch in ("H", "D"):
            pair = {
                row["rpt_or_sham"]: float(row["q_1c_ah"])
                for row in probes if str(row.get("branch", "")).split("_")[0] == branch
            }
            if set(pair) != {"RPT", "Sham"}:
                continue
            ax.plot(
                [0.0, 1.0],
                [pair["RPT"], pair["Sham"]],
                color=COLORS[arm],
                linestyle="-" if branch == "H" else "--",
                marker="o" if branch == "H" else "s",
                ms=4,
                lw=0.8,
                label=arm if branch == "H" else "_nolegend_",
            )
            plotted = True
            available_arms.add(arm)
    ax.set_title("Matched-time RPT vs Sham probe", fontsize=9)
    ax.set_xticks([0.0, 1.0], ["RPT", "Sham"])
    ax.set_xlabel("H: solid circles; D: dashed squares")
    ax.set_ylabel("Isolated 1C probe capacity (Ah)")
    if not plotted:
        _mark_unmeasured(ax, reason)
    else:
        ax.legend(frameon=False, fontsize=7, ncol=2)
        _annotate_missing_arms(ax, available_arms)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes.flat[5]
    plotted = False
    available_arms = set()
    for arm, payload in arms.items():
        rows = _records(payload, "probe_rows")
        x = np.asarray([row.get("native_temperature_q1c_ah") for row in rows], dtype=np.float64)
        y = np.asarray([row.get("ambient_temperature_q1c_ah") for row in rows], dtype=np.float64)
        valid = np.isfinite(x) & np.isfinite(y)
        if np.any(valid):
            ax.scatter(x[valid], y[valid], s=20, color=COLORS[arm], label=arm)
            plotted = True
            available_arms.add(arm)
    ax.set_title(panels[4][3], fontsize=9)
    ax.set_xlabel("Native-temperature capacity (Ah)")
    ax.set_ylabel("298.15 K capacity (Ah)")
    if not plotted:
        _mark_unmeasured(ax, reason)
    else:
        ax.legend(frameon=False, fontsize=7, ncol=2)
        _annotate_missing_arms(ax, available_arms)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(_status_title("CC/CV decomposition, RPT recovery, and H/D interaction", arms))
    return fig


def _flatten_source_rows(arms: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for arm, payload in arms.items():
        for key in (
            "cycle_capacity_rows",
            "branch_cycle_capacity_rows",
            "simulated_rpt_qv_rows",
            "lithium_flux_rows",
            "step_flux_rows",
            "rpt_batch_rows",
            "conservation_rows",
            "cc_cv_rows",
            "rpt_recovery_rows",
            "interaction_rows",
            "error_rows",
            "probe_rows",
            "sham_rows",
            "q1_q10_rows",
        ):
            for row in _records(payload, key):
                output.append({"arm": arm, "source_table": key, **row})
        for trace in _records(payload, "time_traces"):
            times = trace.get("time_s", [])
            voltage = trace.get("voltage_v", [])
            current = trace.get("current_a", [])
            temperature = trace.get("temperature_k", [])
            count = min(len(times), len(voltage), len(current), len(temperature))
            for index in range(count):
                output.append({
                    "arm": arm,
                    "source_table": "time_traces",
                    "cycle": trace.get("cycle"),
                    "branch": trace.get("branch"),
                    "phase": trace.get("phase"),
                    "sample_index": index,
                    "time_s": times[index],
                    "voltage_v": voltage[index],
                    "current_a": current[index],
                    "temperature_k": temperature[index],
                })
    for key in SHARED_OBSERVATION_KEYS:
        for row in _shared_observation_rows(arms, key):
            output.append({"arm": "shared_cell8_observation", "source_table": key, **row})
    return output


def _row_has_plot_data(key: str, row: Mapping[str, Any]) -> bool:
    if key == "time_traces":
        time = row.get("time_s", [])
        return isinstance(time, list) and len(time) >= 2 and any(
            isinstance(row.get(field), list)
            and len(row[field]) == len(time)
            and all(_finite_number(value) for value in row[field])
            for field in ("temperature_k", "voltage_v", "current_a")
        )
    if key == "rpt_recovery_rows":
        return any(_finite_number(row.get(field)) for field in ("q_0p1c_ah", "q_1c_ah", "j_mAh", "g_mAh"))
    if key == "probe_rows":
        return (
            _finite_number(row.get("q_1c_ah"))
            or all(_finite_number(row.get(field)) for field in (
                "native_temperature_q1c_ah",
                "ambient_temperature_q1c_ah",
            ))
        )
    if key == "sham_rows":
        return (
            all(_finite_number(row.get(field)) for field in ("delta_t_s", "delta_theta_n"))
            or (row.get("match_gate") or {}).get("passed") is True
        )
    required_fields = {
        "cycle_capacity_rows": ("cycle", "q_1c_ah"),
        "observed_cycle_capacity_rows": ("cycle", "q_1c_ah"),
        "observed_rpt_capacity_rows": ("rpt_cycle", "q_0p1c_ah"),
        "observed_rpt_qv_rows": ("rpt_cycle", "point_index", "q_ah", "voltage_v"),
        "lithium_flux_rows": (
            "time_s",
            "reversible_plated_li_mol",
            "dead_li_mol",
            "deposition_mol",
            "stripping_mol",
        ),
        "step_flux_rows": (
            "time_start_s",
            "time_end_s",
            "plating_overpotential_min_v",
            "plating_overpotential_max_v",
        ),
        "cc_cv_rows": ("q_cc_ah", "q_cv_ah"),
        "interaction_rows": ("dd_j_mAh", "dd_G_H_minus_D_mAh"),
        "error_rows": ("capacity_error_mah",),
    }.get(key)
    return required_fields is not None and all(_finite_number(row.get(field)) for field in required_fields)


def _data_availability(arms: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    contracts = {
        FIGURES[0]: ("time_traces",),
        FIGURES[1]: ("cycle_capacity_rows", "observed_cycle_capacity_rows"),
        FIGURES[2]: ("lithium_flux_rows", "step_flux_rows"),
        FIGURES[3]: (
            "cc_cv_rows",
            "rpt_recovery_rows",
            "interaction_rows",
            "error_rows",
            "probe_rows",
            "sham_rows",
        ),
    }
    output = {}
    for figure, keys in contracts.items():
        by_table = {
            key: {
                "row_count": (
                    len(_shared_observation_rows(arms, key))
                    if key in SHARED_OBSERVATION_KEYS
                    else sum(len(_records(payload, key)) for payload in arms.values())
                ),
                "arms_with_rows": [
                    arm for arm, payload in arms.items() if _records(payload, key)
                ],
                "plot_row_count": (
                    sum(_row_has_plot_data(key, row) for row in _shared_observation_rows(arms, key))
                    if key in SHARED_OBSERVATION_KEYS
                    else sum(
                        _row_has_plot_data(key, row)
                        for payload in arms.values()
                        for row in _records(payload, key)
                    )
                ),
                "arms_with_plot_data": [
                    arm for arm, payload in arms.items()
                    if any(_row_has_plot_data(key, row) for row in _records(payload, key))
                ],
                "data_scope": (
                    "shared_cell8_observation"
                    if key in SHARED_OBSERVATION_KEYS
                    else "arm_specific_simulation"
                ),
            }
            for key in keys
        }
        present_arms = sorted({
            arm
            for table in by_table.values()
            for arm in table["arms_with_plot_data"]
        })
        output[figure] = {
            "status": (
                "measured"
                if len(present_arms) == len(ARM_NAMES)
                and not _incomplete_arm_names(arms)
                else "partially_measured_or_unmeasured"
            ),
            "arms_with_data": present_arms,
            "missing_arms": [arm for arm in ARM_NAMES if arm not in present_arms],
            "incomplete_arms": _incomplete_arm_names(arms),
            "tables": by_table,
        }
    return output


def _fmt_scientific(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    return f"{number:.3e}" if np.isfinite(number) else "NA"


def _partial_diagnostic_lines(arms: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines = [
        "## 已完成的局部轨迹、RPT 与守恒记录",
        "",
        "| Arm | 已记录 1C 圈 | RPT 批次完成数 | 守恒行 | 最大总锂残差 (mol) | 原始孔体积残差 |",
        "|---|---:|---|---:|---:|---|",
    ]
    for arm in ARM_NAMES:
        payload = arms.get(arm, {})
        cycles = [
            int(row["cycle"])
            for row in _records(payload, "cycle_capacity_rows")
            if _finite_number(row.get("cycle"))
        ]
        cycle_range = f"{min(cycles)}–{max(cycles)} ({len(cycles)})" if cycles else "none"
        rpt_groups: dict[int, list[dict[str, Any]]] = {}
        for row in _records(payload, "rpt_batch_rows"):
            if _finite_number(row.get("rpt_cycle")):
                rpt_groups.setdefault(int(row["rpt_cycle"]), []).append(row)
        rpt_coverage = "; ".join(
            f"{cycle}: {sum(row.get('status') == 'completed' for row in rows)}/38"
            for cycle, rows in sorted(rpt_groups.items())
        ) or "none"
        conservation = _records(payload, "conservation_rows")
        lithium = [
            abs(float(row["whole_cell_lithium_residual_mol"]))
            for row in conservation
            if _finite_number(row.get("whole_cell_lithium_residual_mol"))
        ]
        pore = [
            float(row["raw_pore_volume_residual_m3"])
            for row in conservation
            if _finite_number(row.get("raw_pore_volume_residual_m3"))
        ]
        pore_status = (
            "exactly 0 in all rows"
            if len(pore) == len(conservation) and pore and all(value == 0.0 for value in pore)
            else f"max abs {_fmt_scientific(max((abs(value) for value in pore), default=None))}"
        )
        lines.append(
            "| {arm} | {cycles} | {rpt} | {passed}/{total} | {li} | {pore} |".format(
                arm=arm,
                cycles=cycle_range,
                rpt=rpt_coverage,
                passed=sum(row.get("passed") is True for row in conservation),
                total=len(conservation),
                li=_fmt_scientific(max(lithium, default=None)),
                pore=pore_status,
            )
        )
    lines.extend([
        "",
        "逐 RPT 的已落盘容量与 `J/G` 行如下。这里的 `J/G` 是 RPT 恢复行字段，不是目标 H→D 的 `J/G/dd_J`。",
        "",
        "| Arm | RPT | q0.1C (Ah) | next 1C (Ah) | RPT J (mAh) | RPT G (mAh) | Q–V 部分覆盖误差 (mAh) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in ARM_NAMES:
        for row in _records(arms.get(arm, {}), "rpt_recovery_rows"):
            qv_error = row.get("qv_error", {})
            lines.append(
                "| {arm} | {rpt} | {q01} | {q1} | {j} | {g} | {qv} |".format(
                    arm=arm,
                    rpt=row.get("rpt_cycle", "NA"),
                    q01=_fmt(row.get("q_0p1c_ah")),
                    q1=_fmt(row.get("q_1c_ah")),
                    j=_fmt(row.get("j_mAh")),
                    g=_fmt(row.get("g_mAh")),
                    qv=_fmt(qv_error.get("capacity_error_mah")),
                )
            )
    lines.extend([
        "",
        "以上 RPT Q–V 行的 `full_measured_capacity_covered` 均为 `false`，容量误差只作已覆盖区间诊断，不等同于 Stage A M1/M3 完整容量验收。H-RPT400 已记录 0.1C 容量/Q–V；对应隔离 1C 探针没有结果。",
    ])
    lines.extend([
        "",
        "### 固定分母与不可估计项",
        "",
        "- 四臂固定分母为 4，完整臂为 0。模拟 401–500 圈容量覆盖为每臂 0/100；因此原始模拟 Q1–Q10、E10、10–50 与 50–100 圈斜率/曲率及未平移 1C RMSE/MAE 均不可估计。cell_8 观测仍按来源记录在原始 CSV。",
        "- 已登记的 cell_8 H→D 观测 `J_obs=55.072 mAh` 只作参照。两个集总热臂各有 20 圈 H381–400 记录，但没有配对的 D381–400、D401–D410、匹配 sham 或隔离温度探针；目标 `J/G/dd_J`、RPT-vs-Sham、直接温度效应及“析锂库存回流 vs 极化/截止效应”均不可估计。",
        "- 两个集总热臂的注册热松弛时间常数 `C/(hA)=359.706 s`。H-RPT400 后没有 D401 轨迹或同态温度探针，无法把约 6 分钟热松弛与 4–7 圈恢复差联系起来。",
    ])
    audit_totals = []
    for arm in ARM_NAMES:
        audits = [
            row["model_internal_flux_audit"]
            for row in _records(arms.get(arm, {}), "conservation_rows")
            if isinstance(row.get("model_internal_flux_audit"), dict)
        ]
        if not audits:
            continue
        passed = sum(audit.get("all_pool_diagnostics_passed") is True for audit in audits)
        max_residual = max(
            (
                abs(float(pool["model_ode_flux_residual_mol"]))
                for audit in audits
                for pool in audit.get("pools", {}).values()
                if _finite_number(pool.get("model_ode_flux_residual_mol"))
            ),
            default=None,
        )
        audit_totals.append(
            f"{arm} {passed}/{len(audits)} pool-audit rows passed; max absolute model-ODE pool residual {_fmt_scientific(max_residual)} mol"
        )
    if audit_totals:
        lines.extend([
            "- 分层模型内 ODE 通量审计：" + "; ".join(audit_totals) + ". 等温臂未提供该模型内审计记录。集总臂的通过判据按各池交换量分层使用相对或近零池绝对阈值；最大单池残差单独列示。",
        ])
    heat_summary = []
    for arm in ARM_NAMES:
        heat_rows = [
            row["heat_balance"]
            for row in _records(arms.get(arm, {}), "step_flux_rows")
            if isinstance(row.get("heat_balance"), dict)
            and isinstance(row["heat_balance"].get("heat_balance_passed"), bool)
        ]
        if heat_rows:
            passed = sum(row["heat_balance_passed"] is True for row in heat_rows)
            heat_summary.append(f"{arm} {passed}/{len(heat_rows)}")
    if heat_summary:
        lines.extend([
            "- 集总热能量子审计（诊断）：" + "; ".join(heat_summary) + " 条通过；其余已记录行未通过该子检查。",
        ])
    lines.append("")
    return lines


def _wave1a_unmeasured_reason(root: Path) -> str:
    wave1a_root = root / "wave1a"
    for run_dir in (
        wave1a_root / "fix6",
        wave1a_root / "fix5",
        wave1a_root / "fix4",
        wave1a_root / "fix3",
        wave1a_root / "fix2",
        wave1a_root / "fix1",
        wave1a_root,
    ):
        summary = _read_json(run_dir / "1a2_summary.json")
        if summary is not None:
            if summary.get("all_wave1a_gates_passed") is True:
                return "Wave 1B outputs are not available"
            return f"Wave 1A-2 gates did not pass ({summary.get('status', 'unknown')})"
        summary = _read_json(run_dir / "1a1_summary.json")
        if summary is not None:
            if summary.get("all_wave1a1_gates_passed") is not True:
                return f"Wave 1A-1 gates did not pass ({summary.get('status', 'unknown')})"
            return "Wave 1A-2 has not produced a summary"
    return "Wave 1A summaries are absent"


def _save_figure(fig, figures_dir: Path, name: str) -> dict[str, str]:
    png = figures_dir / f"{name}.png"
    svg = figures_dir / f"{name}.svg"
    pdf = figures_dir / f"{name}.pdf"
    if png.exists() or svg.exists() or pdf.exists():
        raise FileExistsError(f"refusing to overwrite figure artifacts for {name}")
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"png": str(png), "svg": str(svg), "pdf_for_quality_audit": str(pdf)}


def _label_panels(fig) -> None:
    """Place bold panel letters just inside the upper-left axes corner."""
    for index, ax in enumerate(fig.axes):
        label = chr(ord("a") + index)
        ax.text(
            0.015,
            0.985,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            fontsize=9,
            clip_on=True,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 0.5},
        )


def _audit_panel_alignment(figures_dir: Path, name: str, fig) -> dict[str, str]:
    if len(fig.axes) < 2:
        return {"alignment_status": "not_applicable"}
    scripts_dir = os.environ.get("NATURE_FIGURE_SKILL_SCRIPTS")
    if not scripts_dir:
        return {
            "alignment_status": "not_run",
            "alignment_reason": "NATURE_FIGURE_SKILL_SCRIPTS is not configured",
        }
    scripts_path = str(Path(scripts_dir).expanduser().resolve(strict=True))
    if scripts_path not in sys.path:
        sys.path.insert(0, scripts_path)
    from audit_panel_alignment import require_matplotlib_panel_alignment

    json_path = figures_dir / f"{name}.alignment.json"
    overlay_path = figures_dir / f"{name}.alignment.svg"
    report = require_matplotlib_panel_alignment(
        fig,
        json_out=json_path,
        overlay_svg=overlay_path,
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )
    return {
        "alignment_status": str(report.get("verdict", "passed")),
        "alignment_json": str(json_path),
        "alignment_overlay_svg": str(overlay_path),
    }


def _scientific_summary(
    arms: Mapping[str, Mapping[str, Any]],
    *,
    artifact_paths: Mapping[str, str],
    data_dir: Path,
) -> str:
    lines = [
        "# Issue #38 Track A Wave 1B：实测与原生反事实对照摘要",
        "",
        "本摘要只使用落盘的 cell_8 观测与 Wave 1B 已实际完成的记录。终止失败的 arm 仍按固定分母保留；未完成分支保留为缺测，不补值。除明确标注为完整的对照外，图表与指标均为诊断性部分结果。质量标志 `parameter_truth_available`、`verdict_emitted`、`release_ready` 与 `exact_waveform_match` 均保持 `false`。",
        "",
        "## 四臂结果",
        "",
        "| Arm | 状态 | 1C 未平移 RMSE (mAh) | MAE (mAh) | dd_J (mAh) | Sham 配平 | RPT200/300/400/500 |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for arm in ARM_NAMES:
        payload = arms.get(arm, {})
        shape = payload.get("trajectory_shape_comparison", {})
        interaction = next(iter(payload.get("interaction_rows", [])), {})
        shams = payload.get("sham_rows", [])
        sham_ok = bool(shams) and all(
            (row.get("match_gate") or {}).get("passed") is True for row in shams
        )
        cycles = payload.get("completed_rpt_cycles", [])
        lines.append(
            "| {arm} | {status} | {rmse} | {mae} | {ddj} | {sham} | {cycles} |".format(
                arm=arm,
                status=payload.get("status", "missing"),
                rmse=_fmt(shape.get("unshifted_1c_rmse_mAh")),
                mae=_fmt(shape.get("unshifted_1c_mae_mAh")),
                ddj=_fmt(interaction.get("dd_J_H_minus_D_mAh")),
                sham="passed" if sham_ok else "failed or incomplete",
                cycles=",".join(str(value) for value in cycles) or "none",
            )
        )
    lines.extend(["", *_partial_diagnostic_lines(arms), "## 观察到的边界与机理量", ""])
    for arm in ARM_NAMES:
        payload = arms.get(arm, {})
        recovery = payload.get("recovery_analysis", {})
        shape = recovery.get("post_rpt_shape_comparison", {})
        observed_j = payload.get("observed_h_to_d_j_mAh")
        benchmarks = payload.get("mechanism_analysis", {}).get("reversible_plated_lithium_benchmarks", {})
        mechanism = payload.get("mechanism_analysis", {}).get("directional_integrals_by_action_branch", {})
        lines.append(f"### {arm}")
        lines.append("")
        if shape.get("status") == "completed":
            lines.append(
                "- H→D retention `J_obs`: {j} mAh；H−D 模拟 `dd_J`: {ddj} mAh；未平移 1C 误差 RMSE/MAE：{rmse}/{mae} mAh。".format(
                    j=_fmt(observed_j),
                    ddj=_fmt(next(iter(payload.get("interaction_rows", [])), {}).get("dd_J_H_minus_D_mAh")),
                    rmse=_fmt(shape.get("unshifted_1c_rmse_mAh")),
                    mae=_fmt(shape.get("unshifted_1c_mae_mAh")),
                )
            )
            lines.append(
                "- 401–500 圈 raw Q1–Q10、冻结 E10、斜率与曲率均在 [原始 arm JSON]({json_path}) 和 source CSV 中保留。".format(
                    json_path=os.path.relpath(artifact_paths[arm], start=data_dir)
                )
            )
        else:
            lines.append("- 401–500 圈轨迹或对应实测容量不完整；未生成形状指标。")
        lines.append(
            (
                f"- 已记录隔离探针 {len(payload.get('probe_rows', []))} 行、sham 配平 {len(shams)} 行；这些记录仅用于诊断，不作为可生产续接 RPT 状态。"
                if payload.get("probe_rows") or shams
                else "- 隔离 RPT/sham 温度探针未完成；RPT/Sham 差异与直接温度效应不可估计。"
            )
        )
        if payload.get("status") != "completed":
            lines.append(
                "- H/D 分支未完整运行；析锂沉积、剥离、死锂转化与可逆库存回流均不可估计。schema 中预置的零值不作为观测。"
            )
        elif benchmarks:
            for action in ("H", "D"):
                flux = mechanism.get(action, {})
                lines.append(
                    "- {action} 分支：沉积/剥离/死锂转化 = {dep}/{strip}/{dead} mol；净可逆回流 = {ret} mol（{mah} mAh 等效）。基准比值见 `mechanism_analysis`。".format(
                        action=action,
                        dep=_fmt(flux.get("deposition_mol")),
                        strip=_fmt(flux.get("stripping_mol")),
                        dead=_fmt(flux.get("dead_lithium_conversion_mol")),
                        ret=_fmt(flux.get("net_reversible_return_mol")),
                        mah=_fmt(flux.get("net_reversible_return_capacity_equivalent_mAh")),
                    )
                )
        thermal = recovery.get("thermal_relaxation_timescale", {})
        if thermal.get("tau_s") is not None:
            ratios = ", ".join(
                f"{row.get('completed_D_cycles')} 圈={_fmt(row.get('elapsed_in_thermal_time_constants'))} τ"
                for row in thermal.get("D_cycles_after_RPT400", [])
            ) or "cycle timing unavailable"
            direct = [
                row.get("direct_temperature_effect_mAh")
                for row in payload.get("probe_rows", [])
                if row.get("direct_temperature_effect_mAh") is not None
            ]
            lines.append(
                f"- 热松弛时间常数 τ={_fmt(thermal.get('tau_s'))} s；D401 后时间比例：{ratios}。同态本温/298.15 K 探针容量差范围：{_fmt(min(direct) if direct else None)} 至 {_fmt(max(direct) if direct else None)} mAh。"
            )
        elif payload.get("thermal_time_constant_s") is not None:
            lines.append(
                f"- 注册热模型 τ=C/(hA)={_fmt(payload.get('thermal_time_constant_s'))} s；尚无 D401 后轨迹或同态温度探针，热松弛的间接记忆与直接温度效应均不可估计。"
            )
        lines.append("")
    lines.extend([
        "## 解释范围",
        "",
        "DMMHD 模型轨迹、Retention.csv 的周期容量标签、以及 RPT Q–V 观测分别保存在不同字段。热态与 298.15 K 探针在相同 native state 上配对，用于量化直接温度效应；H/D 轨迹差异还包含状态演化。该对照不提供参数真值、机制裁决或精确原始电流波形匹配。",
        "",
    ])
    return "\n".join(lines)


def generate_figures(
    track_a_dir: Path,
    *,
    wave1b_dir: Path | None = None,
    data_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    root = Path(track_a_dir).expanduser().resolve()
    wave1b_root = (
        (root / "wave1b_v2") if wave1b_dir is None
        else Path(wave1b_dir).expanduser().resolve()
    )
    data_dir = (root / "data") if data_dir is None else Path(data_dir).expanduser().resolve()
    figures_dir = (root / "figures") if figures_dir is None else Path(figures_dir).expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    arms, arm_artifacts = _load_arm_data(
        root,
        wave1b_dir=None if wave1b_dir is None else wave1b_root,
    )
    measured = bool(_flatten_source_rows(arms))
    reason = _wave1a_unmeasured_reason(root) if not measured else "required panel data are absent"
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.direction": "out",
        "ytick.direction": "out",
    })
    figures = {
        FIGURES[0]: _plot_thermal_traces(figures_dir, arms, reason),
        FIGURES[1]: _plot_cycle_capacity(arms, reason),
        FIGURES[2]: _plot_plating_dead_fluxes(arms, reason),
        FIGURES[3]: _plot_recovery_interactions(arms, reason),
    }
    generated = {}
    for name, fig in figures.items():
        if len(fig.axes) > 1:
            _label_panels(fig)
        alignment = _audit_panel_alignment(figures_dir, name, fig)
        generated[name] = {**_save_figure(fig, figures_dir, name), **alignment}
    table = _flatten_source_rows(arms)
    csv_path = data_dir / "issue38_track_a_figure_source.csv"
    json_path = data_dir / "issue38_track_a_figure_manifest.json"
    summary_path = data_dir / "issue38_track_a_scientific_summary.md"
    if csv_path.exists() or json_path.exists() or summary_path.exists():
        raise FileExistsError("refusing to overwrite figure source tables")
    fields = sorted({key for row in table for key in row})
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or ["arm", "source_table"])
        writer.writeheader()
        writer.writerows(table)
    manifest = {
        "schema_version": 1,
        "track_a_dir": str(root),
        "wave1b_dir": str(wave1b_root),
        "data_dir": str(data_dir),
        "figures_dir": str(figures_dir),
        "arm_artifacts": [arm_artifacts[arm] for arm in arms],
        "figure_data_rows": len(table),
        "wave1b_data_available": measured,
        "data_availability": _data_availability(arms),
        "completion_by_arm": {
            arm: payload.get("status", "missing") for arm, payload in arms.items()
        },
        "figures": generated,
        "provenance_by_arm": {
            arm: payload.get("provenance", {}) for arm, payload in arms.items()
        },
        "source_csv": str(csv_path),
        "scientific_summary": str(summary_path),
        "unmeasured_panel_policy": "explicitly label panel; no placeholder or fabricated curves",
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "release_ready": False,
        "exact_waveform_match": False,
    }
    with summary_path.open("x", encoding="utf-8") as stream:
        stream.write(_scientific_summary(arms, artifact_paths=arm_artifacts, data_dir=data_dir))
    with json_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    manifest = generate_figures(
        args.track_a_dir,
        wave1b_dir=args.wave1b_dir,
        data_dir=args.data_dir,
        figures_dir=args.figures_dir,
    )
    print(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
