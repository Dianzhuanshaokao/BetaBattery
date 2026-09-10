"""
Stage E Deep-Dive Visualization: Action-Conditioned RUL Prediction & Discovery Learning Evaluation.

Produces 9-panel publication-quality dashboard:
- results/rul_prediction/rul_prediction_deepdive_dashboard.png
- results/rul_prediction/rul_evaluation_metrics.json
"""

import argparse
from pathlib import Path
import json
import sys

# Ensure src is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from rul_prediction.models import ActionConditionedRULPredictor


def evaluate_rul_predictors(
    data_path: str | Path = "results/transition_data/oxford_transitions_physics.npz",
    actor_model_path: str | Path = "results/rul_prediction/rul_predictor_actor.joblib",
    critic_model_path: str | Path = "results/rul_prediction/rul_predictor_critic.joblib",
    output_dir: str | Path = "results/rul_prediction",
) -> dict:
    data = np.load(data_path)
    states = data["states"]        # (2000, 10)
    actions = data["actions"]      # (2000, 3)
    next_states = data["next_states"]  # (2000, 10)
    priv_obs = data["priv_obs"]    # (2000, 6)

    # Compute ground truth RUL target
    soh_curr = states[:, 0]
    soh_next = next_states[:, 0]
    delta_soh = np.maximum(soh_curr - soh_next, 1e-4)
    eta_plating = priv_obs[:, 0]
    plating_penalty = np.where(eta_plating < 0, 1.0 + 5.0 * np.abs(eta_plating), 1.0)
    rul_cycles = np.clip((np.maximum(soh_curr - 80.0, 0.5) / (delta_soh * plating_penalty)), 50.0, 3500.0)

    # Load models
    actor_model = ActionConditionedRULPredictor.load(actor_model_path)
    critic_model = ActionConditionedRULPredictor.load(critic_model_path)

    # Predict
    pred_actor_mean, pred_actor_std = actor_model.predict(states, actions)
    pred_critic_mean, pred_critic_std = critic_model.predict(states, actions, priv_obs_features=priv_obs)

    # Compute statistics
    def calc_metrics(y_true, y_pred, y_std):
        r2 = float(r2_score(y_true, y_pred))
        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)
        corr = float(np.corrcoef(y_true, y_pred)[0, 1])
        # Uncertainty coverage (1-sigma and 2-sigma)
        cov_1s = float(np.mean(np.abs(y_true - y_pred) <= y_std) * 100.0)
        cov_2s = float(np.mean(np.abs(y_true - y_pred) <= 2.0 * y_std) * 100.0)
        avg_std = float(np.mean(y_std))
        return {
            "r2": r2,
            "mae": mae,
            "rmse": rmse,
            "mape": mape,
            "pearson_r": corr,
            "coverage_1sigma_pct": cov_1s,
            "coverage_2sigma_pct": cov_2s,
            "avg_uncertainty_std": avg_std,
        }

    metrics_actor = calc_metrics(rul_cycles, pred_actor_mean, pred_actor_std)
    metrics_critic = calc_metrics(rul_cycles, pred_critic_mean, pred_critic_std)

    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    summary = {
        "actor_mode_13dim": metrics_actor,
        "critic_mode_19dim": metrics_critic,
        "uncertainty_reduction_pct": float(
            (metrics_actor["avg_uncertainty_std"] - metrics_critic["avg_uncertainty_std"])
            / metrics_actor["avg_uncertainty_std"] * 100.0
        ),
    }

    metrics_file = out_p / "rul_evaluation_metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Metrics saved to {metrics_file}")

    # Plot 9-panel dashboard
    fig = plt.figure(figsize=(22, 18), dpi=300)
    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
    })
    gs = fig.add_gridspec(3, 3, hspace=0.32, wspace=0.28)

    # -------------------------------------------------------------
    # (a) Parity Plot: Actor Mode (13-dim)
    # -------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.scatter(rul_cycles, pred_actor_mean, alpha=0.35, color="#0284c7", edgecolors="none", s=22, label="Samples (N=2000)")
    lims = [0, 3600]
    ax_a.plot(lims, lims, color="#dc2626", linestyle="--", linewidth=1.8, label="Identity Line (y = x)")
    ax_a.plot(lims, [l * 1.1 for l in lims], color="#64748b", linestyle=":", label="±10% Error Bound")
    ax_a.plot(lims, [l * 0.9 for l in lims], color="#64748b", linestyle=":")
    ax_a.set_xlim(lims)
    ax_a.set_ylim(lims)
    ax_a.set_xlabel("True Remaining Useful Life (Cycles)")
    ax_a.set_ylabel("Predicted RUL (Cycles)")
    ax_a.set_title(f"(a) Actor Mode (13-dim): BMS Macro Features\n$R^2={metrics_actor['r2']:.4f}$, MAE={metrics_actor['mae']:.1f} cyc")
    ax_a.legend(loc="upper left")

    # -------------------------------------------------------------
    # (b) Parity Plot: Critic Mode (19-dim, Privileged Features)
    # -------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.scatter(rul_cycles, pred_critic_mean, alpha=0.35, color="#10b981", edgecolors="none", s=22, label="Samples (N=2000)")
    ax_b.plot(lims, lims, color="#dc2626", linestyle="--", linewidth=1.8, label="Identity Line (y = x)")
    ax_b.plot(lims, [l * 1.1 for l in lims], color="#64748b", linestyle=":", label="±10% Error Bound")
    ax_b.plot(lims, [l * 0.9 for l in lims], color="#64748b", linestyle=":")
    ax_b.set_xlim(lims)
    ax_b.set_ylim(lims)
    ax_b.set_xlabel("True Remaining Useful Life (Cycles)")
    ax_b.set_ylabel("Predicted RUL (Cycles)")
    ax_b.set_title(f"(b) Critic Mode (19-dim): Physics-Privileged\n$R^2={metrics_critic['r2']:.4f}$, MAE={metrics_critic['mae']:.1f} cyc")
    ax_b.legend(loc="upper left")

    # -------------------------------------------------------------
    # (c) Uncertainty Calibration: Standardized Error vs Expected
    # -------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 2])
    z_scores = np.linspace(0.1, 3.0, 30)
    cov_actor = [float(np.mean(np.abs(rul_cycles - pred_actor_mean) <= z * pred_actor_std)) for z in z_scores]
    cov_critic = [float(np.mean(np.abs(rul_cycles - pred_critic_mean) <= z * pred_critic_std)) for z in z_scores]
    from scipy.stats import norm
    ideal_cov = [float(2 * norm.cdf(z) - 1) for z in z_scores]

    ax_c.plot(z_scores, ideal_cov, color="#dc2626", linestyle="--", linewidth=2.0, label="Ideal Calibration")
    ax_c.plot(z_scores, cov_actor, color="#0284c7", linewidth=2.0, label=f"Actor 13-dim (avg σ: {metrics_actor['avg_uncertainty_std']:.1f}c)")
    ax_c.plot(z_scores, cov_critic, color="#10b981", linewidth=2.4, label=f"Critic 19-dim (avg σ: {metrics_critic['avg_uncertainty_std']:.1f}c)")
    ax_c.set_xlabel("Confidence Factor z (Std Multiplier)")
    ax_c.set_ylabel("Empirical Coverage Probability")
    ax_c.set_title("(c) Epistemic Uncertainty Calibration")
    ax_c.legend(loc="lower right")

    # -------------------------------------------------------------
    # (d) Error Residual Distribution (KDE & Histogram)
    # -------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 0])
    res_actor = pred_actor_mean - rul_cycles
    res_critic = pred_critic_mean - rul_cycles
    ax_d.hist(res_actor, bins=45, range=(-150, 150), density=True, alpha=0.45, color="#0284c7", label="Actor Mode")
    ax_d.hist(res_critic, bins=45, range=(-150, 150), density=True, alpha=0.55, color="#10b981", label="Critic Mode")
    ax_d.axvline(0, color="#dc2626", linestyle="--", linewidth=1.5)
    ax_d.set_xlabel("Residual Error (Predicted - True RUL, Cycles)")
    ax_d.set_ylabel("Probability Density")
    ax_d.set_title("(d) Residual Error Distribution")
    ax_d.legend(loc="upper left")

    # -------------------------------------------------------------
    # (e) Feature Importance Ranking (Random Forest Gini Impurity)
    # -------------------------------------------------------------
    ax_e = fig.add_subplot(gs[1, 1])
    feature_names = [
        "SOH", "R_int", "Temp_K", "Ah_Throughput", "LLI_%",
        "LAM_NE", "LAM_PE", "SOH_Trend", "R_Trend", "Uncertainty",
        "η_plating", "Δl_SEI", "cs_surf_NE", "cs_surf_PE", "ΔΦ_e", "ΔT_core_surf",
        "C1_rate", "C2_rate", "C3_rate", "C4_rate",
    ]
    importances = critic_model.mean_model.feature_importances_
    while len(feature_names) < len(importances):
        feature_names.append(f"Feature_{len(feature_names)}")
    indices = np.argsort(importances)[::-1][:10]
    top_names = [feature_names[i] for i in indices]
    top_vals = importances[indices]

    y_pos = np.arange(len(top_names))[::-1]
    ax_e.barh(y_pos, top_vals, color="#3b82f6", alpha=0.85, edgecolor="#1d4ed8")
    ax_e.set_yticks(y_pos)
    ax_e.set_yticklabels(top_names)
    ax_e.set_xlabel("Relative Gini Importance Score")
    ax_e.set_title("(e) Top-10 Physics Feature Importances (Critic)")

    # -------------------------------------------------------------
    # (f) Action-Conditioned RUL Sensitivity: BOL (100% SOH)
    # -------------------------------------------------------------
    ax_f = fig.add_subplot(gs[1, 2])
    c1_grid = np.linspace(0.6, 2.4, 25)
    c2_grid = np.linspace(0.4, 2.0, 25)
    C1, C2 = np.meshgrid(c1_grid, c2_grid)

    # Synthetic query at SOH = 100%
    flat_c1 = C1.ravel()
    flat_c2 = C2.ravel()
    n_pts = len(flat_c1)
    state_bol = np.tile([100.0, 0.030, 298.15, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.05], (n_pts, 1))
    action_grid = np.column_stack([flat_c1, flat_c2, np.full(n_pts, 1.0), np.full(n_pts, 0.6)])
    pred_bol, _ = actor_model.predict(state_bol, action_grid)
    Z_bol = pred_bol.reshape(C1.shape)

    cf = ax_f.contourf(C1, C2, Z_bol, levels=20, cmap="viridis")
    cbar = fig.colorbar(cf, ax=ax_f)
    cbar.set_label("RUL (Cycles)")
    ax_f.set_xlabel("Stage 1 C-rate (C1, 0-20% SOC)")
    ax_f.set_ylabel("Stage 2 C-rate (C2, 20-40% SOC)")
    ax_f.set_title("(f) RUL Sensitivity Map at BOL (100% SOH)")

    # -------------------------------------------------------------
    # (g) Action-Conditioned RUL Sensitivity: MOL (90% SOH)
    # -------------------------------------------------------------
    ax_g = fig.add_subplot(gs[2, 0])
    state_mol = np.tile([90.0, 0.045, 303.15, 200.0, 5.5, 3.0, 2.0, -0.05, 0.0001, 0.08], (n_pts, 1))
    pred_mol, _ = actor_model.predict(state_mol, action_grid)
    Z_mol = pred_mol.reshape(C1.shape)

    cf_g = ax_g.contourf(C1, C2, Z_mol, levels=20, cmap="plasma")
    cbar_g = fig.colorbar(cf_g, ax=ax_g)
    cbar_g.set_label("RUL (Cycles)")
    ax_g.set_xlabel("Stage 1 C-rate (C1)")
    ax_g.set_ylabel("Stage 2 C-rate (C2)")
    ax_g.set_title("(g) RUL Sensitivity Map at MOL (90% SOH)")

    # -------------------------------------------------------------
    # (h) Action-Conditioned RUL Sensitivity: EOL (82% SOH)
    # -------------------------------------------------------------
    ax_h = fig.add_subplot(gs[2, 1])
    state_eol = np.tile([82.0, 0.065, 308.15, 400.0, 11.0, 6.0, 5.0, -0.08, 0.0003, 0.12], (n_pts, 1))
    pred_eol, _ = actor_model.predict(state_eol, action_grid)
    Z_eol = pred_eol.reshape(C1.shape)

    cf_h = ax_h.contourf(C1, C2, Z_eol, levels=20, cmap="inferno")
    cbar_h = fig.colorbar(cf_h, ax=ax_h)
    cbar_h.set_label("RUL (Cycles)")
    ax_h.set_xlabel("Stage 1 C-rate (C1)")
    ax_h.set_ylabel("Stage 2 C-rate (C2)")
    ax_h.set_title("(h) RUL Sensitivity Map at EOL (82% SOH)")

    # -------------------------------------------------------------
    # (i) Log-10 Space Target Transformation Normalization
    # -------------------------------------------------------------
    ax_i = fig.add_subplot(gs[2, 2])
    log_true = np.log10(rul_cycles)
    log_pred_critic = np.log10(pred_critic_mean)
    ax_i.scatter(log_true, log_pred_critic, alpha=0.4, color="#8b5cf6", s=20, edgecolors="none")
    log_lims = [1.5, 3.6]
    ax_i.plot(log_lims, log_lims, color="#dc2626", linestyle="--", linewidth=1.8, label="y = x")
    ax_i.set_xlim(log_lims)
    ax_i.set_ylim(log_lims)
    ax_i.set_xlabel("True $\\log_{10}(\\mathrm{RUL})$")
    ax_i.set_ylabel("Predicted $\\log_{10}(\\mathrm{RUL})$")
    ax_i.set_title("(i) Severson 2019 Log-10 Target Space Fit")
    ax_i.legend(loc="upper left")

    # Master title
    fig.suptitle(
        "AlphaLIB Stage E: Action-Conditioned RUL Prediction & Discovery Learning Physics Integration Dashboard",
        fontsize=17,
        weight="bold",
        y=0.98,
    )

    dashboard_file = out_p / "rul_prediction_deepdive_dashboard.png"
    plt.savefig(dashboard_file, bbox_inches="tight")
    plt.close()
    print(f"Deep-dive RUL dashboard successfully saved to {dashboard_file}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage E RUL Deep-Dive Evaluation & Plotter")
    parser.add_argument("--data", type=str, default="results/transition_data/oxford_transitions_physics.npz")
    parser.add_argument("--actor-model", type=str, default="results/rul_prediction/rul_predictor_actor.joblib")
    parser.add_argument("--critic-model", type=str, default="results/rul_prediction/rul_predictor_critic.joblib")
    parser.add_argument("--output-dir", type=str, default="results/rul_prediction")
    args = parser.parse_args()

    evaluate_rul_predictors(
        data_path=args.data,
        actor_model_path=args.actor_model,
        critic_model_path=args.critic_model,
        output_dir=args.output_dir,
    )
