"""
Single-Cycle Transient Dynamics & Safety Shield Intervention Dashboard.

Produces 9-panel publication-quality dashboard from real PyBaMM DFN simulation data:
- results/evaluation/single_charge_transient_dynamics.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure src is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np


def plot_transient_dashboard(
    data_path: str | Path = "results/evaluation/single_charge_transients.npz",
    output_path: str | Path = "results/evaluation/single_charge_transient_dynamics.png",
) -> None:
    data_file = Path(data_path)
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if not data_file.exists():
        raise FileNotFoundError(
            f"Physical simulation data file {data_file} not found. "
            f"Please run scripts/simulate_single_charge_transients.py first on the cluster."
        )

    npz = np.load(data_file, allow_pickle=True)
    policy_names = list(npz["policy_names"])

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
        "1C CC-CV": 2.0,
        "1.5C CC-CV": 2.0,
        "Attia 2020 MSCC": 2.2,
        "Unconstrained SAC": 2.2,
        "AlphaLIB Proposed": 2.8,
    }

    # Load timeseries per policy
    sim_results = {}
    for p_name in policy_names:
        prefix = p_name.replace(" ", "_").replace(".", "p")
        sim_results[p_name] = {
            "time_min": npz[f"{prefix}__time_min"],
            "c_rate": npz[f"{prefix}__c_rate"],
            "voltage": npz[f"{prefix}__voltage"],
            "soc": npz[f"{prefix}__soc"],
            "temp_k": npz[f"{prefix}__temp_k"],
            "eta_plating_mv": npz[f"{prefix}__eta_plating_mv"],
            "delta_phi_e_mv": npz[f"{prefix}__delta_phi_e_mv"],
            "theta_ne": npz[f"{prefix}__theta_ne"],
            "theta_pe": npz[f"{prefix}__theta_pe"],
        }

    fig = plt.figure(figsize=(22, 18), dpi=300)
    gs = fig.add_gridspec(3, 3, hspace=0.32, wspace=0.28)

    # Determine maximum display time limit
    max_time = max(float(np.max(res["time_min"])) for res in sim_results.values())
    x_limit = min(110.0, max(75.0, max_time + 5.0))

    # -------------------------------------------------------------
    # (a) Current / C-rate Profile
    # -------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    for p, res in sim_results.items():
        ax_a.plot(
            res["time_min"],
            res["c_rate"],
            label=p,
            color=palette.get(p, "#333"),
            linestyle=linestyles.get(p, "-"),
            linewidth=linewidths.get(p, 2.0),
        )
    ax_a.set_xlabel("Time (min)")
    ax_a.set_ylabel("Applied Current (C-rate)")
    ax_a.set_title("(a) Dynamic Charging Current Profile (CC & CV Taper)")
    ax_a.set_xlim(0, x_limit)
    ax_a.set_ylim(0, 3.2)
    ax_a.legend(loc="upper right")

    # -------------------------------------------------------------
    # (b) Terminal Voltage V(t) & 4.2V Threshold
    # -------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    for p, res in sim_results.items():
        ax_b.plot(
            res["time_min"],
            res["voltage"],
            label=p,
            color=palette.get(p, "#333"),
            linestyle=linestyles.get(p, "-"),
            linewidth=linewidths.get(p, 2.0),
        )
    ax_b.axhline(4.20, color="#b91c1c", linestyle=":", linewidth=2.0, label="V_limit = 4.20 V (CV Hold)")
    ax_b.set_xlabel("Time (min)")
    ax_b.set_ylabel("Terminal Voltage (V)")
    ax_b.set_title("(b) Terminal Voltage Evolution & 4.2V CV Hold")
    ax_b.set_xlim(0, x_limit)
    ax_b.set_ylim(3.4, 4.25)
    ax_b.legend(loc="lower right")

    # -------------------------------------------------------------
    # (c) State of Charge SOC(t)
    # -------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 2])
    for p, res in sim_results.items():
        ax_c.plot(
            res["time_min"],
            res["soc"],
            label=p,
            color=palette.get(p, "#333"),
            linestyle=linestyles.get(p, "-"),
            linewidth=linewidths.get(p, 2.0),
        )
    ax_c.axhline(100.0, color="#64748b", linestyle=":", alpha=0.8, label="100% Full Charge")
    ax_c.set_xlabel("Time (min)")
    ax_c.set_ylabel("State of Charge (SOC, %)")
    ax_c.set_title("(c) Continuous SOC Charging Trajectory")
    ax_c.set_xlim(0, x_limit)
    ax_c.set_ylim(0, 105)
    ax_c.legend(loc="lower right")

    # -------------------------------------------------------------
    # (d) Plating Overpotential eta_plating(t)
    # -------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 0])
    for p, res in sim_results.items():
        ax_d.plot(
            res["time_min"],
            res["eta_plating_mv"],
            label=p,
            color=palette.get(p, "#333"),
            linestyle=linestyles.get(p, "-"),
            linewidth=linewidths.get(p, 2.0),
        )
    ax_d.axhline(0.0, color="#dc2626", linestyle="--", linewidth=2.0, label="Plating Threshold (0 mV)")
    ax_d.fill_between([0, x_limit], -120.0, 0.0, color="#fee2e2", alpha=0.45, label="Dangerous Plating Zone")
    ax_d.set_xlabel("Time (min)")
    ax_d.set_ylabel(r"$\eta_{plating}$ Overpotential (mV)")
    ax_d.set_title("(d) Lithium Plating Overpotential Dynamics")
    ax_d.set_xlim(0, x_limit)
    ax_d.set_ylim(-120, 120)
    ax_d.legend(loc="lower left")

    # -------------------------------------------------------------
    # (e) Cell Core Temperature Dynamics T(t)
    # -------------------------------------------------------------
    ax_e = fig.add_subplot(gs[1, 1])
    for p, res in sim_results.items():
        ax_e.plot(
            res["time_min"],
            res["temp_k"],
            label=p,
            color=palette.get(p, "#333"),
            linestyle=linestyles.get(p, "-"),
            linewidth=linewidths.get(p, 2.0),
        )
    ax_e.axhline(318.15, color="#dc2626", linestyle="--", linewidth=2.0, label="Thermal Limit (318.15 K / 45°C)")
    ax_e.fill_between([0, x_limit], 318.15, 330.0, color="#fee2e2", alpha=0.45, label="Thermal Violation Zone")
    ax_e.set_xlabel("Time (min)")
    ax_e.set_ylabel("Cell Temperature (K)")
    ax_e.set_title("(e) Transient Temperature Response & Cooling")
    ax_e.set_xlim(0, x_limit)
    ax_e.set_ylim(296.0, 322.0)
    ax_e.legend(loc="upper right")

    # -------------------------------------------------------------
    # (f) Electrolyte Ohmic Drop Delta Phi_e(t)
    # -------------------------------------------------------------
    ax_f = fig.add_subplot(gs[1, 2])
    for p, res in sim_results.items():
        ax_f.plot(
            res["time_min"],
            res["delta_phi_e_mv"],
            label=p,
            color=palette.get(p, "#333"),
            linestyle=linestyles.get(p, "-"),
            linewidth=linewidths.get(p, 2.0),
        )
    ax_f.set_xlabel("Time (min)")
    ax_f.set_ylabel(r"Electrolyte Drop $\Delta\Phi_e$ (mV)")
    ax_f.set_title(r"(f) Liquid Electrolyte Ohmic Polarization $\Delta\Phi_e(t)$")
    ax_f.set_xlim(0, x_limit)
    ax_f.set_ylim(0, 50)
    ax_f.legend(loc="upper right")

    # -------------------------------------------------------------
    # (g) Negative Electrode Surface Lithium Concentration
    # -------------------------------------------------------------
    ax_g = fig.add_subplot(gs[2, 0])
    for p, res in sim_results.items():
        ax_g.plot(
            res["time_min"],
            res["theta_ne"],
            label=p,
            color=palette.get(p, "#333"),
            linestyle=linestyles.get(p, "-"),
            linewidth=linewidths.get(p, 2.0),
        )
    ax_g.axhline(1.0, color="#dc2626", linestyle=":", label="NE Saturation Limit (1.0)")
    ax_g.set_xlabel("Time (min)")
    ax_g.set_ylabel(r"NE Surface Stoichiometry $\theta_{ne}$")
    ax_g.set_title(r"(g) Negative Electrode Surface Lithium Conc.")
    ax_g.set_xlim(0, x_limit)
    ax_g.set_ylim(0, 1.05)
    ax_g.legend(loc="lower right")

    # -------------------------------------------------------------
    # (h) Positive Electrode Surface Delithiation
    # -------------------------------------------------------------
    ax_h = fig.add_subplot(gs[2, 1])
    for p, res in sim_results.items():
        ax_h.plot(
            res["time_min"],
            res["theta_pe"],
            label=p,
            color=palette.get(p, "#333"),
            linestyle=linestyles.get(p, "-"),
            linewidth=linewidths.get(p, 2.0),
        )
    ax_h.set_xlabel("Time (min)")
    ax_h.set_ylabel(r"PE Surface Stoichiometry $\theta_{pe}$")
    ax_h.set_title(r"(h) Positive Electrode Surface Delithiation")
    ax_h.set_xlim(0, x_limit)
    ax_h.set_ylim(0, 1.05)
    ax_h.legend(loc="upper right")

    # -------------------------------------------------------------
    # (i) Safety Shield Intervention Vector: Delta a = a_shield - a_raw
    # -------------------------------------------------------------
    ax_i = fig.add_subplot(gs[2, 2])
    soh_levels = npz["soh_levels"]
    delta_c1 = npz["delta_c1"]
    delta_c2 = npz["delta_c2"]
    delta_c3 = npz["delta_c3"]
    delta_c4 = npz["delta_c4"]

    x = np.arange(len(soh_levels))
    w = 0.18
    ax_i.bar(x - 1.5 * w, delta_c1, width=w, label=r"Stage 1 Shift $\Delta C_1$", color="#0284c7", alpha=0.85)
    ax_i.bar(x - 0.5 * w, delta_c2, width=w, label=r"Stage 2 Shift $\Delta C_2$", color="#f59e0b", alpha=0.85)
    ax_i.bar(x + 0.5 * w, delta_c3, width=w, label=r"Stage 3 Shift $\Delta C_3$", color="#10b981", alpha=0.85)
    ax_i.bar(x + 1.5 * w, delta_c4, width=w, label=r"Stage 4 Shift $\Delta C_4$", color="#8b5cf6", alpha=0.85)
    ax_i.axhline(0, color="#64748b", linestyle="--")
    ax_i.set_xticks(x)
    ax_i.set_xticklabels([f"SOH {s:.0f}%" for s in soh_levels])
    ax_i.set_ylabel(r"Safety Shield Correction $\Delta C$ (C-rate)")
    ax_i.set_title("(i) SafetyShield 4-Stage Intervention Vector")
    min_delta = min(float(np.min(delta_c1)), float(np.min(delta_c2)), float(np.min(delta_c3)), float(np.min(delta_c4)))
    ax_i.set_ylim(min(-0.7, min_delta - 0.1), 0.1)
    ax_i.legend(loc="lower left", fontsize=8)

    fig.suptitle(
        "AlphaLIB vs Baselines: High-Fidelity PyBaMM DFN Single-Cycle Transient Dynamics & 4.2V CV Potentiostatic Hold",
        fontsize=16,
        fontweight="bold",
        y=0.995,
    )

    plt.savefig(out_file, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Transient dynamics dashboard saved to {out_file}")


def main():
    parser = argparse.ArgumentParser(description="Generate single-charge transient dynamics dashboard.")
    parser.add_argument(
        "--data-path",
        type=str,
        default="results/evaluation/single_charge_transients.npz",
        help="Path to real simulation timeseries npz",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/evaluation/single_charge_transient_dynamics.png",
        help="Path to output PNG image",
    )
    args = parser.parse_args()
    plot_transient_dashboard(data_path=args.data_path, output_path=args.output)


if __name__ == "__main__":
    main()
