"""Plot sampled numerical responses from the fourth-round CCCV study."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def action_response(summary):
    rows = summary["stage1"]["actions"]
    phases = ("CC1", "CV1", "CC2", "CV2")
    nominal = ("M", "D", "H")
    accent = "#16736e"
    reference = "#516078"
    phase_colors = ("#445472", "#a9b5c7", "#20817b", "#8ac4bd")
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42,
                        "axes.spines.right": False, "axes.spines.top": False, "legend.frameon": False})
    fig, (design, response, stack) = plt.subplots(1, 3, figsize=(7.35, 2.6))
    for ax, label in zip((design, response, stack), ("a", "b", "c"), strict=True):
        ax.annotate(label, (0, 1), xycoords="axes fraction", xytext=(-13, 10), textcoords="offset points",
                    fontsize=9, fontweight="bold", clip_on=False)

    hull = np.array(summary["design_hull_C_rate_V"])
    design.fill(hull[:, 0], hull[:, 1], color="#edf1f4", edgecolor="#b3bdc8", linewidth=0.8)
    offsets = {"M": (10, 19), "D": (5, -3), "H": (5, -2), "A1": (5, -2), "A2": (5, -2), "A3": (5, -2),
               "A4": (-5, 9), "A5": (8, -1)}
    response_offsets = {"M": (-10, 7), "D": (-17, -8), "H": (6, 4), "A1": (-17, 6), "A2": (6, 6),
                        "A3": (-16, 4), "A4": (6, 1), "A5": (0, -13)}
    for action_id, row in rows.items():
        action = row["action"]
        color = reference if action_id in nominal else accent
        xy = (action["c1_c_rate"], action["v1_cutoff_voltage_v"])
        design.scatter(*xy, c=color, s=22, zorder=3)
        design.annotate(action_id, xy, xytext=offsets[action_id], textcoords="offset points", fontsize=7, color=color)
        mins = sum(row["phase_duration_s"][phase] for phase in phases) / 60.0
        loss = -row["isolated_0p1c_probe_ah"]["delta_mAh"]
        response.scatter(mins, loss, c=color, s=22)
        response.annotate(action_id, (mins, loss), xytext=response_offsets[action_id], textcoords="offset points",
                          fontsize=7, color=color)
    design.set(xlabel="First-stage current (C-rate)", ylabel="First cutoff voltage (V)", xlim=(0.40, 2.36), ylim=(3.775, 4.025),
               xticks=(0.5, 1.0, 1.5, 2.0), yticks=(3.8, 3.9, 4.0))
    response.set(xlabel="First-cycle charge time (min)", ylabel="0.1C probe loss (mAh)", xlim=(54, 123), ylim=(.701, .865),
                 yticks=(.72, .76, .80, .84))
    action_ids = summary["stage2"]["selected_action_ids"]
    average = np.asarray([
        [np.mean([row["phase_duration_s"][phase] for row in
                  (rows[action_id], *summary["stage2"]["cycle_records_after_cycle201"][action_id])]) / 60.0 for phase in phases]
        for action_id in action_ids
    ])
    for index, phase in enumerate(phases):
        stack.barh(action_ids, average[:, index], left=average[:, :index].sum(axis=1), height=.47,
                   color=phase_colors[index], label=phase)
    stack.invert_yaxis()
    stack.set(xlabel="Ten-cycle mean time (min)", xlim=(0, 125), xticks=(0, 40, 80, 120))
    stack.legend(loc="lower center", bbox_to_anchor=(.5, .97), ncol=2, handlelength=1.2,
                 columnspacing=0.8, fontsize=7)
    fig.subplots_adjust(left=.095, right=.992, bottom=.22, top=.79, wspace=.70)

    return fig


def sensitivity_response(summary, arms):
    phases = ("CC1", "CV1", "CC2", "CV2")
    grouped = defaultdict(dict)
    for arm in arms:
        if arm["status"] == "completed" and arm["accepted_cycles"] == 10:
            grouped[(arm["state"], arm["log10_d_sei"])][arm["action"]] = arm
    baseline = {}
    for action in ("M", "A5"):
        start = summary["stage1"]["actions"][action]
        short = summary["stage2"]["cycle_records_after_cycle201"][action]
        baseline[action] = {"mean_charge_minutes": np.mean([sum(row["phase_duration_s"][p] for p in phases)
                                                                   for row in (start, *short)]) / 60.0,
                            "health_loss_mah": -summary["stage2"]["terminal_0p1c_probes"][action]["delta_mAh"]}
    grouped[("cell8_rpt200", -17.54)] = baseline
    labels, fade, time = [], [], []
    for (state, diffusivity), pair in sorted(grouped.items()):
        if set(pair) != {"M", "A5"}:
            continue
        cell, rpt = state.split("_")
        labels.append(f"{cell.replace('cell', 'Cell ')} · {rpt.upper()} · {diffusivity:.2f}")
        fade.append(pair["A5"]["health_loss_mah"] - pair["M"]["health_loss_mah"])
        time.append(pair["M"]["mean_charge_minutes"] - pair["A5"]["mean_charge_minutes"])

    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42,
                        "axes.spines.right": False, "axes.spines.top": False})
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.35, 2.5))
    for ax, panel in zip(axes, ("a", "b"), strict=True):
        ax.annotate(panel, (0, 1), xycoords="axes fraction", xytext=(-14, 9), textcoords="offset points",
                    fontweight="bold", fontsize=9, clip_on=False)
        ax.grid(axis="y", alpha=0.18, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].axvline(0, color="#a6adb4", linewidth=0.8)
    axes[0].scatter(fade, labels, c="#16736e", s=24, zorder=3)
    axes[1].scatter(time, labels, c="#516078", s=24, zorder=3)
    axes[0].set(xlabel="A5 minus M health loss (mAh)", xlim=(-.055, .123))
    axes[1].set(xlabel="A5 charge time saved (min/cycle)", xlim=(41.6, 42.88))
    axes[0].invert_yaxis()
    fig.subplots_adjust(left=.30, right=.978, bottom=.25, top=.88, wspace=.30)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path, help="new output stem")
    parser.add_argument("--sensitivity-arms", type=Path, help="plot ten-cycle sensitivity comparisons")
    args = parser.parse_args()
    if any(args.output.with_suffix(suffix).exists() for suffix in (".pdf", ".svg", ".png")):
        parser.error("figure output already exists")
    summary = json.loads(args.summary.read_text())
    if args.sensitivity_arms is None:
        fig = action_response(summary)
    else:
        with args.sensitivity_arms.open() as handle:
            fig = sensitivity_response(summary, map(json.loads, handle))
    for suffix in (".pdf", ".svg", ".png"):
        fig.savefig(args.output.with_suffix(suffix), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
