"""
Publication-Grade Visualization Dashboard for AlphaLIB Stage D:
Asymmetric SAC-Lagrangian Multi-Channel Policy Training.

Visualizes:
1. Evaluation Return (Micro-damage reward minimization)
2. Multi-Channel Constraint Costs (Time, Temperature, Voltage proxy, Plating overpotential)
3. Multi-Channel Adaptive Dual Multipliers (lambda_time, lambda_temp, lambda_volt, lambda_plate)
4. Action Feasibility Rate (%)
5. Policy Action Evolution (C1, C2, C3 MSCC charging rates)
6. Digital Twin Anchor Verification (P2D Residual RMSE & Max Error)
7. Final SOH Retention (%)
8. Critic & Actor Loss Convergence
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 16,
})


def plot_rl_training(history_path: str | Path, output_png: str | Path) -> None:
    history_path = Path(history_path)
    output_png = Path(output_png)

    if not history_path.exists():
        print(f"[Warning] History file {history_path} does not exist.")
        return

    with open(history_path, "r") as f:
        history = json.load(f)

    if not history:
        print("[Warning] History log is empty.")
        return

    steps = [h["step"] for h in history]
    returns = [h.get("eval_mean_return", 0.0) for h in history]
    costs = [h.get("eval_mean_cost", 0.0) for h in history]

    # Multi-channel costs
    c_time = [h.get("eval_cost_time", 0.0) for h in history]
    c_temp = [h.get("eval_cost_temp", 0.0) for h in history]
    c_volt = [h.get("eval_cost_volt", 0.0) for h in history]
    c_plate = [h.get("eval_cost_plate", 0.0) for h in history]

    feasibility = [h.get("eval_feasibility_rate", 0.0) * 100.0 for h in history]

    # Multi-channel lambdas
    lam_time = [h.get("lambda_time", h.get("lambda", 1.0)) for h in history]
    lam_temp = [h.get("lambda_temp", h.get("lambda", 1.0)) for h in history]
    lam_volt = [h.get("lambda_volt", h.get("lambda", 1.0)) for h in history]
    lam_plate = [h.get("lambda_plate", h.get("lambda", 1.0)) for h in history]

    # Actions
    c1_mean = [h.get("eval_c1_mean", 1.8) for h in history]
    c2_mean = [h.get("eval_c2_mean", 1.4) for h in history]
    c3_mean = [h.get("eval_c3_mean", 1.0) for h in history]
    c4_mean = [h.get("eval_c4_mean", 0.6) for h in history]

    # SOH & Anchor
    sohs = [h.get("eval_mean_final_soh", 100.0) for h in history]
    anchor_rmse = [h.get("anchor_rmse", 0.0) for h in history]

    # Losses
    critic_loss = [h.get("critic_loss", 0.0) for h in history]
    cost_critic_loss = [h.get("cost_critic_loss", 0.0) for h in history]

    fig, axes = plt.subplots(2, 4, figsize=(24, 11), constrained_layout=True)

    # 1. Evaluation Return
    ax = axes[0, 0]
    ax.plot(steps, returns, "o-", color="#1f77b4", lw=2.2, ms=6, label=r"$J(\pi)$ (Return)")
    ax.set_title("1. Evaluation Return (Damage Reward)")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Mean Episode Return")
    ax.legend(loc="best")

    # 2. Multi-Channel Constraint Costs
    ax = axes[0, 1]
    ax.plot(steps, c_time, "o-", color="#e41a1c", lw=1.8, ms=5, label=r"$c_{\rm time}$")
    ax.plot(steps, c_temp, "s-", color="#ff7f00", lw=1.8, ms=5, label=r"$c_{\rm temp}$")
    ax.plot(steps, c_volt, "^-", color="#984ea3", lw=1.8, ms=5, label=r"$c_{\rm volt}$")
    ax.plot(steps, c_plate, "d-", color="#377eb8", lw=1.8, ms=5, label=r"$c_{\rm plate}$")
    ax.axhline(0.05, color="black", linestyle="--", alpha=0.7, label="Limit (0.05)")
    ax.set_title("2. Multi-Channel Constraint Costs")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Violation Cost")
    ax.legend(loc="upper right", ncol=2)

    # 3. Multi-Channel Adaptive Multipliers (Lambdas)
    ax = axes[0, 2]
    ax.plot(steps, lam_time, "o-", color="#e41a1c", lw=2.0, ms=5, label=r"$\lambda_{\rm time}$")
    ax.plot(steps, lam_temp, "s-", color="#ff7f00", lw=2.0, ms=5, label=r"$\lambda_{\rm temp}$")
    ax.plot(steps, lam_volt, "^-", color="#984ea3", lw=2.0, ms=5, label=r"$\lambda_{\rm volt}$")
    ax.plot(steps, lam_plate, "d-", color="#377eb8", lw=2.0, ms=5, label=r"$\lambda_{\rm plate}$")
    ax.set_title(r"3. Adaptive Dual Multipliers $\boldsymbol{\lambda}$")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel(r"Dual Multiplier $\lambda_k$")
    ax.legend(loc="upper right", ncol=2)

    # 4. Action Feasibility Rate
    ax = axes[0, 3]
    ax.plot(steps, feasibility, "^-", color="#2ca02c", lw=2.2, ms=6, label="Safety Shield Feasible")
    ax.axhline(100.0, color="gray", linestyle=":", alpha=0.6)
    ax.set_title("4. Action Feasibility Rate [%]")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Feasible Steps [%]")
    ax.set_ylim(-5, 105)
    ax.legend(loc="lower right")

    # 5. Policy Action Evolution (C1, C2, C3, C4)
    ax = axes[1, 0]
    ax.plot(steps, c1_mean, "o-", color="#e377c2", lw=2.0, ms=5, label=r"$C_1$ (0-20% SOC)")
    ax.plot(steps, c2_mean, "s-", color="#bcbd22", lw=2.0, ms=5, label=r"$C_2$ (20-40% SOC)")
    ax.plot(steps, c3_mean, "^-", color="#17becf", lw=2.0, ms=5, label=r"$C_3$ (40-60% SOC)")
    ax.plot(steps, c4_mean, "d-", color="#7f7f7f", lw=2.0, ms=5, label=r"$C_4$ (60-80% SOC)")
    ax.set_title("5. Policy Protocol Evolution (4-Stage MSCC C-rates)")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Charging Current [C]")
    ax.legend(loc="best")

    # 6. Anchor Residual Verification (RMSE)
    ax = axes[1, 1]
    if any(r > 0 for r in anchor_rmse):
        ax.plot(steps, anchor_rmse, "d-", color="#8c564b", lw=2.0, ms=6, label="P2D Anchor RMSE")
        ax.set_ylabel("Surrogate-P2D RMSE")
    else:
        ax.plot(steps, costs, "s-", color="#d62728", lw=2.0, ms=5, label="Composite Cost")
        ax.set_ylabel("Cost")
    ax.set_title("6. Digital Twin Anchor Consistency")
    ax.set_xlabel("Environment Steps")
    ax.legend(loc="best")

    # 7. SOH Retention
    ax = axes[1, 2]
    ax.plot(steps, sohs, "p-", color="#2ca02c", lw=2.2, ms=6, label="End-of-Episode SOH")
    ax.axhline(80.0, color="crimson", linestyle="--", label="EOL Threshold (80%)")
    ax.set_title("7. SOH Retention Capacity")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("SOH [%]")
    ax.set_ylim(75, 102)
    ax.legend(loc="lower left")

    # 8. Training Loss Convergence
    ax = axes[1, 3]
    ax.plot(steps, critic_loss, "-", color="#1f77b4", lw=1.8, label="Task Critic")
    ax.plot(steps, cost_critic_loss, "-", color="#d62728", lw=1.8, label="Cost Critic")
    ax.set_title("8. Value Function Loss Convergence")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("MSE Loss")
    ax.set_yscale("log")
    ax.legend(loc="best")

    final_ret = returns[-1]
    final_feas = feasibility[-1]
    fig.suptitle(
        "AlphaLIB Phase 1 (Stage D): Multi-Channel Asymmetric SAC-Lagrangian Training Dashboard\n"
        f"Evaluation Return: {final_ret:+.4f} | Feasibility Rate: {final_feas:.1f}% | "
        f"Lambdas: [time={lam_time[-1]:.2f}, temp={lam_temp[-1]:.2f}, volt={lam_volt[-1]:.2f}, plate={lam_plate[-1]:.2f}]",
        fontweight="bold",
    )

    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=300)
    plt.close()
    print(f"Saved publication-grade training dashboard to: {output_png}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=str, default="results/rl_training/training_history.json")
    parser.add_argument("--output", type=str, default="results/rl_training/rl_training_curves.png")
    args = parser.parse_args()
    plot_rl_training(args.history, args.output)

