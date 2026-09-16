"""
Stage F Microphysics & Degradation Mode Analysis (DMA) Benchmark Dashboard.

Produces 9-panel publication-quality dashboard:
- results/evaluation/benchmark_microphysics_dashboard.png
"""

import argparse
from pathlib import Path
import json
import sys

# Ensure src is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np


def plot_microphysics_dashboard(
    summary_path: str | Path = "results/evaluation/benchmark_summary.json",
    output_path: str | Path = "results/evaluation/benchmark_microphysics_dashboard.png",
) -> None:
    with open(summary_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    policies = data["policies"]
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
    })

    palette = {
        "1C CC-CV": "#64748b",          # Slate gray
        "1.5C CC-CV": "#f59e0b",        # Amber
        "Attia 2020 MSCC": "#0284c7",   # Sky blue
        "Unconstrained SAC": "#ef4444", # Red
        "AlphaLIB Proposed": "#10b981", # Emerald green (Ours)
    }

    linestyles = {
        "1C CC-CV": "--",
        "1.5C CC-CV": "-.",
        "Attia 2020 MSCC": ":",
        "Unconstrained SAC": "--",
        "AlphaLIB Proposed": "-",
    }

    linewidths = {
        "1C CC-CV": 1.8,
        "1.5C CC-CV": 1.8,
        "Attia 2020 MSCC": 2.0,
        "Unconstrained SAC": 2.0,
        "AlphaLIB Proposed": 2.8,
    }

    fig = plt.figure(figsize=(22, 18), dpi=300)
    gs = fig.add_gridspec(3, 3, hspace=0.32, wspace=0.28)

    # -------------------------------------------------------------
    # (a) Loss of Lithium Inventory (LLI, %)
    # -------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    for name, res in policies.items():
        hist = res["history"]
        cycles = hist["cycle"]
        lli = hist.get("lli_pct", [0.0] * len(cycles))
        ax_a.plot(cycles, lli, label=name, color=palette[name], linestyle=linestyles[name], linewidth=linewidths[name])
    ax_a.set_xlabel("Cycle Number")
    ax_a.set_ylabel("LLI: Loss of Lithium Inventory (%)")
    ax_a.set_title("(a) Active Lithium Inventory Loss (LLI)")
    ax_a.legend(loc="upper left")

    # -------------------------------------------------------------
    # (b) Loss of Active Material at Negative Electrode (LAM_NE, %)
    # -------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    for name, res in policies.items():
        hist = res["history"]
        cycles = hist["cycle"]
        lam_ne = hist.get("lam_ne_pct", [0.0] * len(cycles))
        ax_b.plot(cycles, lam_ne, label=name, color=palette[name], linestyle=linestyles[name], linewidth=linewidths[name])
    ax_b.set_xlabel("Cycle Number")
    ax_b.set_ylabel("LAM_NE (%)")
    ax_b.set_title("(b) Negative Electrode Material Loss (LAM_NE)")
    ax_b.legend(loc="upper left")

    # -------------------------------------------------------------
    # (c) Loss of Active Material at Positive Electrode (LAM_PE, %)
    # -------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 2])
    for name, res in policies.items():
        hist = res["history"]
        cycles = hist["cycle"]
        lam_pe = hist.get("lam_pe_pct", [0.0] * len(cycles))
        ax_c.plot(cycles, lam_pe, label=name, color=palette[name], linestyle=linestyles[name], linewidth=linewidths[name])
    ax_c.set_xlabel("Cycle Number")
    ax_c.set_ylabel("LAM_PE (%)")
    ax_c.set_title("(c) Positive Electrode Material Loss (LAM_PE)")
    ax_c.legend(loc="upper left")

    # -------------------------------------------------------------
    # (d) SEI Layer Cumulative Growth (delta_l_sei, nm)
    # -------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 0])
    for name, res in policies.items():
        hist = res["history"]
        cycles = hist["cycle"]
        # Convert m to nm
        delta_l_sei = np.array(hist.get("delta_l_sei", [0.0] * len(cycles))) * 1e9
        cum_sei = np.cumsum(delta_l_sei)
        ax_d.plot(cycles, cum_sei, label=name, color=palette[name], linestyle=linestyles[name], linewidth=linewidths[name])
    ax_d.set_xlabel("Cycle Number")
    ax_d.set_ylabel("Cumulative SEI Growth (nm)")
    ax_d.set_title("(d) SEI Passivation Film Growth Kinetics")
    ax_d.legend(loc="upper left")

    # -------------------------------------------------------------
    # (e) Liquid-Phase Ohmic Polarization Drop (delta_phi_e, V)
    # -------------------------------------------------------------
    ax_e = fig.add_subplot(gs[1, 1])
    for name, res in policies.items():
        hist = res["history"]
        cycles = hist["cycle"]
        phi_e = hist.get("delta_phi_e", [0.0] * len(cycles))
        ax_e.plot(cycles, phi_e, label=name, color=palette[name], linestyle=linestyles[name], linewidth=linewidths[name])
    ax_e.set_xlabel("Cycle Number")
    ax_e.set_ylabel("Ohmic Drop ΔΦ_e (V)")
    ax_e.set_title("(e) Electrolyte Ohmic Polarization Drop")
    ax_e.legend(loc="upper left")

    # -------------------------------------------------------------
    # (f) Core-to-Surface Thermal Difference (delta_temp_core_surf, K)
    # -------------------------------------------------------------
    ax_f = fig.add_subplot(gs[1, 2])
    for name, res in policies.items():
        hist = res["history"]
        cycles = hist["cycle"]
        d_temp = hist.get("delta_temp_core_surf", [0.0] * len(cycles))
        ax_f.plot(cycles, d_temp, label=name, color=palette[name], linestyle=linestyles[name], linewidth=linewidths[name])
    ax_f.set_xlabel("Cycle Number")
    ax_f.set_ylabel("Core-Surface ΔT (K)")
    ax_f.set_title("(f) Core-to-Surface Thermal Strain Dynamics")
    ax_f.legend(loc="upper left")

    # -------------------------------------------------------------
    # (g) AlphaLIB Closed-Loop Adaptive Action Evolution vs Static Protocols
    # -------------------------------------------------------------
    ax_g = fig.add_subplot(gs[2, 0])
    alpha_hist = policies["AlphaLIB Proposed"]["history"]
    cyc = alpha_hist["cycle"]
    ax_g.plot(cyc, alpha_hist["c_rate_1"], label="AlphaLIB C1 (0-20% SOC)", color="#059669", linewidth=2.4)
    ax_g.plot(cyc, alpha_hist["c_rate_2"], label="AlphaLIB C2 (20-40% SOC)", color="#10b981", linewidth=2.2, linestyle="--")
    ax_g.plot(cyc, alpha_hist["c_rate_3"], label="AlphaLIB C3 (40-60% SOC)", color="#34d399", linewidth=2.0, linestyle=":")
    if "c_rate_4" in alpha_hist and len(alpha_hist["c_rate_4"]) == len(cyc):
        ax_g.plot(cyc, alpha_hist["c_rate_4"], label="AlphaLIB C4 (60-80% SOC)", color="#6ee7b7", linewidth=1.8, linestyle="-.")

    # Overlay Attia static C1 and 1C
    attia_hist = policies["Attia 2020 MSCC"]["history"]
    ax_g.plot(attia_hist["cycle"], attia_hist["c_rate_1"], label="Attia Static C1 (2.4C)", color="#0284c7", linewidth=1.5, linestyle="-.")
    ax_g.axhline(1.0, color="#64748b", linestyle="--", linewidth=1.2, label="1C Baseline (1.0C)")

    ax_g.set_xlabel("Cycle Number")
    ax_g.set_ylabel("Charging C-rate")
    ax_g.set_title("(g) Closed-Loop Adaptive Action Modulation")
    ax_g.legend(loc="upper right", fontsize=8.5)

    # -------------------------------------------------------------
    # (h) Constraint Violations Breakdown
    # -------------------------------------------------------------
    ax_h = fig.add_subplot(gs[2, 1])
    policy_labels = ["1C", "1.5C", "Attia", "Uncons SAC", "AlphaLIB"]
    t_viols = [p["total_time_violations"] for p in policies.values()]
    temp_viols = [p["total_temp_violations"] for p in policies.values()]
    plate_viols = [p["total_plating_violations"] for p in policies.values()]

    x_indices = np.arange(len(policy_labels))
    width = 0.26
    ax_h.bar(x_indices - width, t_viols, width=width, label="Time Violations (>±0.08h)", color="#6366f1", alpha=0.85)
    ax_h.bar(x_indices, temp_viols, width=width, label="Thermal Violations (>318.15K)", color="#ef4444", alpha=0.85)
    ax_h.bar(x_indices + width, plate_viols, width=width, label="Plating Violations (<0V)", color="#dc2626", alpha=0.85)

    ax_h.set_xticks(x_indices)
    ax_h.set_xticklabels(policy_labels)
    ax_h.set_ylabel("Violation Count (out of 60 cycles)")
    ax_h.set_title("(h) 4-Channel Safety Constraint Violations")
    ax_h.legend(loc="upper left")

    # -------------------------------------------------------------
    # (i) Cumulative Throughput vs SOH Retention (Pareto Frontier)
    # -------------------------------------------------------------
    ax_i = fig.add_subplot(gs[2, 2])
    for name, res in policies.items():
        hist = res["history"]
        soh = hist["soh"]
        # Cumulative throughput: approx 2 * 0.74 Ah per cycle
        cum_ah = np.arange(1, len(soh) + 1) * 0.74 * 2.0
        ax_i.plot(cum_ah, soh, label=name, color=palette[name], linestyle=linestyles[name], linewidth=linewidths[name])

    ax_i.set_xlabel("Cumulative Throughput (Ah)")
    ax_i.set_ylabel("State of Health (%)")
    ax_i.set_title("(i) Energy Throughput vs Capacity Retention")
    ax_i.legend(loc="lower left")

    fig.suptitle(
        "AlphaLIB Stage F: Microscopic Physical Mechanisms & Degradation Mode Analysis (DMA) Across 5 Charging Policies",
        fontsize=17,
        weight="bold",
        y=0.98,
    )

    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"Microphysics dashboard successfully saved to {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot Stage F Microphysics Dashboard")
    parser.add_argument("--summary", type=str, default="results/evaluation/benchmark_summary.json")
    parser.add_argument("--output", type=str, default="results/evaluation/benchmark_microphysics_dashboard.png")
    args = parser.parse_args()

    plot_microphysics_dashboard(args.summary, args.output)
