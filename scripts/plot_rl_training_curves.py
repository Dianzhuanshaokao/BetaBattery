"""
Plot RL training curves for AlphaLIB Asymmetric SAC-Lagrangian Agent.
Visualizes:
1. Evaluation Return (Damage Minimization)
2. Cumulative Constraint Cost (Safety & Time Violations)
3. Adaptive Lagrangian Multiplier lambda
4. Feasibility Rate (%)
5. Entropy Temperature alpha
6. Final SOH Retention per Evaluation Episode
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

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
    feasibility = [h.get("eval_feasibility_rate", 0.0) * 100.0 for h in history]
    lambdas = [h.get("lambda", 1.0) for h in history]
    alphas = [h.get("alpha", 0.2) for h in history]
    sohs = [h.get("eval_mean_final_soh", 100.0) for h in history]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)

    # 1. Eval Return
    ax = axes[0, 0]
    ax.plot(steps, returns, "o-", color="#1f77b4", lw=2.2, ms=6)
    ax.set_title("Evaluation Return (Damage Reward)")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Mean Episode Return")

    # 2. Constraint Cost
    ax = axes[0, 1]
    ax.plot(steps, costs, "s-", color="#d62728", lw=2.2, ms=6)
    ax.axhline(0.05, color="gray", linestyle="--", label="Cost Limit (0.05)")
    ax.set_title("Constraint Violation Cost")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Mean Composite Cost")
    ax.legend()

    # 3. Feasibility Rate
    ax = axes[0, 2]
    ax.plot(steps, feasibility, "^-", color="#2ca02c", lw=2.2, ms=6)
    ax.set_title("Action Feasibility Rate")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Feasible Steps [%]")
    ax.set_ylim(-5, 105)

    # 4. Lagrangian Multiplier lambda
    ax = axes[1, 0]
    ax.plot(steps, lambdas, "d-", color="#ff7f0e", lw=2.2, ms=6)
    ax.set_title(r"Adaptive Multiplier $\lambda$ (Dual Variable)")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel(r"$\lambda$ Value")

    # 5. Entropy Temperature alpha
    ax = axes[1, 1]
    ax.plot(steps, alphas, "v-", color="#9467bd", lw=2.2, ms=6)
    ax.set_title(r"Entropy Temperature $\alpha$")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel(r"$\alpha$ Value")

    # 6. SOH Retention
    ax = axes[1, 2]
    ax.plot(steps, sohs, "p-", color="#17becf", lw=2.2, ms=6)
    ax.set_title("Evaluation SOH Retention")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Mean SOH [%]")

    fig.suptitle(
        "AlphaLIB Stage D: Asymmetric SAC-Lagrangian Training Progress\n"
        f"Final Eval Return: {returns[-1]:.4f} | Feasibility: {feasibility[-1]:.1f}% | "
        f"Final Lambda: {lambdas[-1]:.3f}",
        fontweight="bold"
    )

    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=200)
    plt.close()
    print(f"Saved RL training curves to: {output_png}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=str, default="results/rl_training/training_history.json")
    parser.add_argument("--output", type=str, default="results/rl_training/rl_training_curves.png")
    args = parser.parse_args()
    plot_rl_training(args.history, args.output)
