"""
Plot calibration comparison between real Oxford Kokam cell 1 data and P2D simulation.
Explains the origin of validation loss (0.340040) and visualizes multi-metric degradation.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Set clean aesthetic style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 15,
})

def main():
    root = Path("/home/zxsun/BetaBattery")
    summary_path = root / "data/Oxford_Kokam/cleaned/40T_DriveCycle_Oxford_Kokam_cell_1/summary.csv"
    residual_path = root / "results/surrogate_calibration/residual_bias.json"
    validation_path = root / "results/surrogate_calibration/surrogate_validation.json"
    output_png = root / "results/surrogate_calibration/calibration_vs_real_degradation.png"

    # Load data
    df_summary = pd.read_csv(summary_path)
    with open(residual_path, "r") as f:
        residual_data = json.load(f)
    with open(validation_path, "r") as f:
        val_data = json.load(f)

    checkpoints = [int(cp) for cp in residual_data["checkpoints"]]
    df_calib = df_summary[df_summary["checkpoint"].isin(checkpoints)].copy()
    cycles = df_calib["cycle"].values

    features = ["soh_pct", "lli_pct", "lam_ne_pct", "lam_pe_pct"]
    feature_labels = {
        "soh_pct": "SOH [%]",
        "lli_pct": "LLI [%] (Loss of Li Inventory)",
        "lam_ne_pct": "LAM_NE [%] (Loss of Neg Active Material)",
        "lam_pe_pct": "LAM_PE [%] (Loss of Pos Active Material)",
    }
    feature_weights = {
        "soh_pct": 0.50,
        "lli_pct": 1.0 / 6.0,
        "lam_ne_pct": 1.0 / 6.0,
        "lam_pe_pct": 1.0 / 6.0,
    }

    obs_dict = {feat: df_calib[feat].values for feat in features}
    sim_dict = {}
    res_dict = {}

    for feat in features:
        deltas = [residual_data["checkpoint_residuals"][str(cp)][feat] for cp in checkpoints]
        res_dict[feat] = np.array(deltas)
        sim_dict[feat] = obs_dict[feat] - res_dict[feat]

    # Create figure with 2 rows x 3 columns
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)

    colors_real = "#1f77b4"      # Deep Blue
    colors_sim = "#d62728"       # Crimson Red
    colors_marker_sim = "#ff7f0e"# Bright Orange

    # Subplot 1: SOH Degradation
    ax = axes[0, 0]
    ax.plot(cycles, obs_dict["soh_pct"], "o-", color=colors_real, lw=2.2, ms=7, label="Observed (Oxford Kokam)")
    ax.plot(cycles, sim_dict["soh_pct"], "s--", color=colors_sim, lw=2.2, ms=7, label="Simulated (Calibrated P2D)")
    ax.set_title("Capacity Retention (SOH)")
    ax.set_xlabel("Cycle Number")
    ax.set_ylabel("SOH [%]")
    ax.set_ylim(96.0, 100.5)
    ax.legend(frameon=True)
    for i, c in enumerate(cycles):
        ax.annotate(f"{obs_dict['soh_pct'][i]:.2f}%", (c, obs_dict["soh_pct"][i]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9, color=colors_real)
        ax.annotate(f"{sim_dict['soh_pct'][i]:.2f}%", (c, sim_dict["soh_pct"][i]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=9, color=colors_sim)

    # Subplot 2: LLI Degradation
    ax = axes[0, 1]
    ax.plot(cycles, obs_dict["lli_pct"], "o-", color=colors_real, lw=2.2, ms=7, label="Observed (OCV Fit)")
    ax.plot(cycles, sim_dict["lli_pct"], "s--", color=colors_sim, lw=2.2, ms=7, label="Simulated (P2D SEI+Plating)")
    ax.set_title("Loss of Lithium Inventory (LLI)")
    ax.set_xlabel("Cycle Number")
    ax.set_ylabel("LLI [%]")
    ax.legend(frameon=True)

    # Subplot 3: LAM_NE Degradation
    ax = axes[0, 2]
    ax.plot(cycles, obs_dict["lam_ne_pct"], "o-", color=colors_real, lw=2.2, ms=7, label="Observed (OCV Fit)")
    ax.plot(cycles, sim_dict["lam_ne_pct"], "s--", color=colors_sim, lw=2.2, ms=7, label="Simulated (P2D Cracking)")
    ax.set_title("Loss of Negative Electrode Material (LAM_NE)")
    ax.set_xlabel("Cycle Number")
    ax.set_ylabel("LAM_NE [%]")
    ax.legend(frameon=True)

    # Subplot 4: LAM_PE Degradation
    ax = axes[1, 0]
    ax.plot(cycles, obs_dict["lam_pe_pct"], "o-", color=colors_real, lw=2.2, ms=7, label="Observed (OCV Fit)")
    ax.plot(cycles, sim_dict["lam_pe_pct"], "s--", color=colors_sim, lw=2.2, ms=7, label="Simulated (P2D Cracking)")
    ax.set_title("Loss of Positive Electrode Material (LAM_PE)")
    ax.set_xlabel("Cycle Number")
    ax.set_ylabel("LAM_PE [%]")
    ax.legend(frameon=True)

    # Subplot 5: Residual Error delta = x_obs - x_sim
    ax = axes[1, 1]
    x_indices = np.arange(len(checkpoints))
    bar_width = 0.18
    palette = ["#2ca02c", "#1f77b4", "#9467bd", "#e377c2"]
    for idx, feat in enumerate(features):
        bars = ax.bar(x_indices + (idx - 1.5) * bar_width, res_dict[feat], width=bar_width, label=feat.replace('_pct', '').upper(), color=palette[idx], alpha=0.85)
    ax.set_xticks(x_indices)
    ax.set_xticklabels([f"CP{cp}\n({cycles[i]} cyc)" for i, cp in enumerate(checkpoints)])
    ax.axhline(0, color="gray", linestyle="--", alpha=0.7)
    ax.set_title(r"Residual Bias Vector $\delta = x_{\mathrm{obs}} - x_{\mathrm{sim}}$")
    ax.set_xlabel("Checkpoint")
    ax.set_ylabel(r"Absolute Residual [%]")
    ax.legend(frameon=True, ncol=2)

    # Subplot 6: Full Lifecycle Context (0 ~ 8200 cycles)
    ax = axes[1, 2]
    ax.plot(df_summary["cycle"], df_summary["soh_pct"], color="#7f7f7f", lw=1.5, label="Full Life Oxford Kokam (78 CPs)")
    ax.plot(cycles, obs_dict["soh_pct"], "o", color=colors_real, ms=6, label="Calibrated Region (CP0~3)")
    ax.axvspan(0, 300, color="#ffeb3b", alpha=0.35, label="Stage A Window (300 cycles)")
    ax.set_title("Full Oxford Kokam Aging Context (8200 Cycles)")
    ax.set_xlabel("Cycle Number")
    ax.set_ylabel("SOH [%]")
    ax.set_ylim(70.0, 102.0)
    ax.legend(frameon=True, loc="upper right")

    fig.suptitle(
        f"AlphaLIB Digital Twin Calibration vs Real Data (Oxford Kokam Cell 1)\n"
        f"Validation Loss (Weighted MPE) = {val_data.get('loss', 0.34004):.4f} (34.0%) | "
        f"SOH RMSE = {residual_data['rmse']['soh_pct']:.2f}% | LLI RMSE = {residual_data['rmse']['lli_pct']:.2f}%",
        fontweight="bold"
    )

    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=200)
    plt.close()
    print(f"Saved comparison figure to: {output_png}")

if __name__ == "__main__":
    main()
