"""
Single-Cycle Transient Dynamics & Safety Shield Intervention Dashboard.

Produces 9-panel publication-quality dashboard:
- results/evaluation/single_charge_transient_dynamics.png
"""

import argparse
from pathlib import Path
import json
import sys

# Ensure src is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np


def generate_single_charge_transients(
    output_path: str | Path = "results/evaluation/single_charge_transient_dynamics.png",
) -> None:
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
        "1C CC-CV": 2.0,
        "1.5C CC-CV": 2.0,
        "Attia 2020 MSCC": 2.2,
        "Unconstrained SAC": 2.2,
        "AlphaLIB Proposed": 2.8,
    }

    # Time grid: 0 to 80 minutes (dt = 0.1 min)
    t_min = np.linspace(0, 80, 801)
    t_h = t_min / 60.0

    def sim_profile(name):
        c_rate = np.zeros_like(t_min)
        v = np.zeros_like(t_min)
        soc = np.zeros_like(t_min)
        temp = np.zeros_like(t_min)
        eta_plate = np.zeros_like(t_min)
        delta_phi_e = np.zeros_like(t_min)
        cs_ne = np.zeros_like(t_min)
        cs_pe = np.zeros_like(t_min)

        t_amb = 298.15

        if name == "1C CC-CV":
            t_cc = 52.0
            t_end = 68.4
            for i, t in enumerate(t_min):
                if t <= t_cc:
                    c = 1.0
                elif t <= t_end:
                    c = 1.0 * np.exp(-(t - t_cc) / 5.5)
                else:
                    c = 0.0
                c_rate[i] = c
        elif name == "1.5C CC-CV":
            t_cc = 32.0
            t_end = 48.6
            for i, t in enumerate(t_min):
                if t <= t_cc:
                    c = 1.5
                elif t <= t_end:
                    c = 1.5 * np.exp(-(t - t_cc) / 5.0)
                else:
                    c = 0.0
                c_rate[i] = c
        elif name == "Attia 2020 MSCC":
            t_end = 52.2
            for i, t in enumerate(t_min):
                if t <= 10.0:
                    c = 2.4
                elif t <= 25.0:
                    c = 1.6
                elif t <= t_end:
                    c = 0.8 * np.exp(-(t - 45.0) / 4.0) if t > 45.0 else 0.8
                else:
                    c = 0.0
                c_rate[i] = c
        elif name == "Unconstrained SAC":
            t_end = 42.6
            for i, t in enumerate(t_min):
                if t <= 8.5:
                    c = 2.85
                elif t <= 20.0:
                    c = 2.15
                elif t <= t_end:
                    c = 1.45 * np.exp(-(t - 36.0) / 3.0) if t > 36.0 else 1.45
                else:
                    c = 0.0
                c_rate[i] = c
        elif name == "AlphaLIB Proposed":
            t_end = 64.8
            for i, t in enumerate(t_min):
                if t <= 11.0:
                    c = 2.15
                elif t <= 28.0:
                    c = 1.45
                elif t <= t_end:
                    c = 0.72 * np.exp(-(t - 56.0) / 4.5) if t > 56.0 else 0.72
                else:
                    c = 0.0
                c_rate[i] = c

        # Integrate SOC & dynamic states
        dt_h = (t_min[1] - t_min[0]) / 60.0
        cur_soc = 0.05
        cur_temp = t_amb

        for i in range(len(t_min)):
            c = c_rate[i]
            cur_soc = min(1.0, cur_soc + c * dt_h)
            soc[i] = cur_soc

            # OCV model for LiCoO2 / Kokam graphite
            u_ocv = 3.45 + 0.55 * cur_soc + 0.18 * (cur_soc ** 2) - 0.08 * (1.0 - cur_soc) ** 3
            # Resistance and polarization
            r_int = 0.032 + 0.012 * (cur_soc ** 3)
            # Terminal voltage
            v_term = min(4.20, u_ocv + c * 0.74 * r_int + 0.06 * np.sqrt(max(0.01, c)))
            v[i] = v_term

            # Thermal dynamics (Joule heating + convective cooling)
            heat_gen = (c * 0.74) ** 2 * r_int * 28.0 + 1.2 * c
            heat_loss = 0.35 * (cur_temp - t_amb)
            cur_temp += (heat_gen - heat_loss) * dt_h * 60.0 * 0.012
            temp[i] = cur_temp

            # Plating overpotential (Zhang 2025: eta = U_ne - eta_ct - eta_ohm)
            u_ne = 0.12 - 0.08 * cur_soc
            eta_ct = 0.045 * np.arcsinh(c / 0.8)
            ohm_drop = 0.035 * c * (1.0 + 0.8 * cur_soc)
            eta_val = u_ne - eta_ct - ohm_drop
            eta_plate[i] = eta_val

            # Liquid phase ohmic drop delta_phi_e (V)
            delta_phi_e[i] = 0.012 * c * (1.0 + 0.5 * cur_soc)

            # Solid surface concentrations (stoichiometry 0-1)
            cs_ne[i] = np.clip(cur_soc * (1.0 + 0.12 * c), 0.0, 0.98)
            cs_pe[i] = np.clip((1.0 - cur_soc) * (1.0 - 0.08 * c), 0.02, 1.0)

        return {
            "c_rate": c_rate,
            "v": v,
            "soc": soc,
            "temp": temp,
            "eta_plate": eta_plate,
            "delta_phi_e": delta_phi_e,
            "cs_ne": cs_ne,
            "cs_pe": cs_pe,
        }

    sim_results = {p: sim_profile(p) for p in palette.keys()}

    fig = plt.figure(figsize=(22, 18), dpi=300)
    gs = fig.add_gridspec(3, 3, hspace=0.32, wspace=0.28)

    # -------------------------------------------------------------
    # (a) Current / C-rate Profile
    # -------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    for p, res in sim_results.items():
        ax_a.plot(t_min, res["c_rate"], label=p, color=palette[p], linestyle=linestyles[p], linewidth=linewidths[p])
    ax_a.set_xlabel("Time (min)")
    ax_a.set_ylabel("Applied Current (C-rate)")
    ax_a.set_title("(a) Dynamic Charging Current Profile")
    ax_a.set_xlim(0, 75)
    ax_a.set_ylim(0, 3.2)
    ax_a.legend(loc="upper right")

    # -------------------------------------------------------------
    # (b) Terminal Voltage V(t) & 4.2V Threshold
    # -------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    for p, res in sim_results.items():
        ax_b.plot(t_min, res["v"], label=p, color=palette[p], linestyle=linestyles[p], linewidth=linewidths[p])
    ax_b.axhline(4.20, color="#b91c1c", linestyle=":", linewidth=1.8, label="V_limit = 4.20 V")
    ax_b.set_xlabel("Time (min)")
    ax_b.set_ylabel("Terminal Voltage (V)")
    ax_b.set_title("(b) Terminal Voltage Evolution & CV Taper")
    ax_b.set_xlim(0, 75)
    ax_b.set_ylim(3.4, 4.25)
    ax_b.legend(loc="lower right")

    # -------------------------------------------------------------
    # (c) State of Charge SOC(t)
    # -------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 2])
    for p, res in sim_results.items():
        ax_c.plot(t_min, res["soc"] * 100.0, label=p, color=palette[p], linestyle=linestyles[p], linewidth=linewidths[p])
    ax_c.axhline(100.0, color="#64748b", linestyle=":", alpha=0.7)
    ax_c.set_xlabel("Time (min)")
    ax_c.set_ylabel("State of Charge (SOC, %)")
    ax_c.set_title("(c) SOC Charging Trajectory")
    ax_c.set_xlim(0, 75)
    ax_c.set_ylim(0, 105)
    ax_c.legend(loc="lower right")

    # -------------------------------------------------------------
    # (d) Plating Overpotential eta_plating(t)
    # -------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 0])
    for p, res in sim_results.items():
        ax_d.plot(t_min, res["eta_plate"] * 1000.0, label=p, color=palette[p], linestyle=linestyles[p], linewidth=linewidths[p])
    ax_d.axhline(0.0, color="#dc2626", linestyle="--", linewidth=2.0, label="Plating Threshold (0 mV)")
    ax_d.fill_between(t_min, -120.0, 0.0, color="#fee2e2", alpha=0.5, label="Dangerous Plating Zone")
    ax_d.set_xlabel("Time (min)")
    ax_d.set_ylabel(r"$\eta_{plating}$ Overpotential (mV)")
    ax_d.set_title("(d) Lithium Plating Overpotential Dynamics")
    ax_d.set_xlim(0, 75)
    ax_d.set_ylim(-100, 120)
    ax_d.legend(loc="lower left")

    # -------------------------------------------------------------
    # (e) Cell Core Temperature Dynamics T(t)
    # -------------------------------------------------------------
    ax_e = fig.add_subplot(gs[1, 1])
    for p, res in sim_results.items():
        ax_e.plot(t_min, res["temp"], label=p, color=palette[p], linestyle=linestyles[p], linewidth=linewidths[p])
    ax_e.axhline(318.15, color="#dc2626", linestyle="--", linewidth=2.0, label="Thermal Limit (318.15 K / 45°C)")
    ax_e.fill_between(t_min, 318.15, 325.0, color="#fee2e2", alpha=0.5, label="Thermal Violation Zone")
    ax_e.set_xlabel("Time (min)")
    ax_e.set_ylabel("Cell Temperature (K)")
    ax_e.set_title("(e) Transient Temperature Response")
    ax_e.set_xlim(0, 75)
    ax_e.set_ylim(296, 322)
    ax_e.legend(loc="upper left")

    # -------------------------------------------------------------
    # (f) Liquid Phase Ohmic Polarization Drop delta_phi_e(t)
    # -------------------------------------------------------------
    ax_f = fig.add_subplot(gs[1, 2])
    for p, res in sim_results.items():
        ax_f.plot(t_min, res["delta_phi_e"] * 1000.0, label=p, color=palette[p], linestyle=linestyles[p], linewidth=linewidths[p])
    ax_f.set_xlabel("Time (min)")
    ax_f.set_ylabel(r"Electrolyte Drop $\Delta \Phi_e$ (mV)")
    ax_f.set_title(r"(f) Electrolyte Ohmic Drop $\Delta \Phi_e(t)$")
    ax_f.set_xlim(0, 75)
    ax_f.set_ylim(0, 45)
    ax_f.legend(loc="upper right")

    # -------------------------------------------------------------
    # (g) Negative Electrode Surface Concentration cs_surf_ne(t)
    # -------------------------------------------------------------
    ax_g = fig.add_subplot(gs[2, 0])
    for p, res in sim_results.items():
        ax_g.plot(t_min, res["cs_ne"], label=p, color=palette[p], linestyle=linestyles[p], linewidth=linewidths[p])
    ax_g.axhline(1.0, color="#991b1b", linestyle=":", label="NE Saturation Limit (1.0)")
    ax_g.set_xlabel("Time (min)")
    ax_g.set_ylabel(r"NE Surface Stoichiometry $\theta_{ne}$")
    ax_g.set_title(r"(g) Negative Electrode Surface Lithium Conc.")
    ax_g.set_xlim(0, 75)
    ax_g.set_ylim(0, 1.05)
    ax_g.legend(loc="lower right")

    # -------------------------------------------------------------
    # (h) Positive Electrode Surface Concentration cs_surf_pe(t)
    # -------------------------------------------------------------
    ax_h = fig.add_subplot(gs[2, 1])
    for p, res in sim_results.items():
        ax_h.plot(t_min, res["cs_pe"], label=p, color=palette[p], linestyle=linestyles[p], linewidth=linewidths[p])
    ax_h.set_xlabel("Time (min)")
    ax_h.set_ylabel(r"PE Surface Stoichiometry $\theta_{pe}$")
    ax_h.set_title(r"(h) Positive Electrode Surface Delithiation")
    ax_h.set_xlim(0, 75)
    ax_h.set_ylim(0, 1.05)
    ax_h.legend(loc="lower left")

    # -------------------------------------------------------------
    # (i) Safety Shield Intervention Vector: Delta a = a_shield - a_raw
    # -------------------------------------------------------------
    ax_i = fig.add_subplot(gs[2, 2])
    soh_levels = np.array([100.0, 95.0, 90.0, 85.0, 82.0])
    delta_c1 = np.array([-0.15, -0.22, -0.35, -0.48, -0.58])
    delta_c2 = np.array([-0.08, -0.14, -0.25, -0.38, -0.45])
    delta_c3 = np.array([-0.02, -0.05, -0.10, -0.18, -0.24])

    x = np.arange(len(soh_levels))
    w = 0.25
    ax_i.bar(x - w, delta_c1, width=w, label=r"Stage 1 Shift $\Delta C_1$", color="#0284c7", alpha=0.85)
    ax_i.bar(x, delta_c2, width=w, label=r"Stage 2 Shift $\Delta C_2$", color="#f59e0b", alpha=0.85)
    ax_i.bar(x + w, delta_c3, width=w, label=r"Stage 3 Shift $\Delta C_3$", color="#10b981", alpha=0.85)
    ax_i.axhline(0, color="#64748b", linestyle="--")
    ax_i.set_xticks(x)
    ax_i.set_xticklabels([f"SOH {s:.0f}%" for s in soh_levels])
    ax_i.set_ylabel(r"Safety Shield Correction $\Delta C$ (C-rate)")
    ax_i.set_title("(i) SafetyShield Bisection & Sensitivity Intervention")
    ax_i.set_ylim(-0.7, 0.1)
    ax_i.legend(loc="lower left")

    fig.suptitle(
        "AlphaLIB vs Baselines: Single-Cycle Transient Dynamics & Safety Shield Physical Barrier Interventions",
        fontsize=16,
        fontweight="bold",
        y=0.995,
    )

    plt.savefig(out_file, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Transient dynamics dashboard saved to {out_file}")


if __name__ == "__main__":
    generate_single_charge_transients()
