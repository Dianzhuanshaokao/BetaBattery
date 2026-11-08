"""Render the current 11D/7D results as a small set of review figures.

The figures are descriptive.  They do not define coverage, parameter truth or
scientific acceptance.  Data are read from the existing result directories;
no DFN, GP or P2D run is started here.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

BLUE = "#2a78d6"
ORANGE = "#eb6834"
GREEN = "#1baf7a"
GREY = "#898781"
LIGHT_GREY = "#d9d8d2"
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e1e0d9"

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb",
    "savefig.facecolor": "#fcfcfb",
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": "#c3c2b7",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9,
    "axes.titlesize": 10,
    "legend.frameon": False,
    "legend.fontsize": 8,
})


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _short_11d(name: str) -> str:
    return {
        "D_s_n [m2/s]": "D_s,n",
        "D_s_p [m2/s]": "D_s,p",
        "k_n [(A/m2)(mol/m3)^(-1.5)]": "k_n",
        "k_p [(A/m2)(mol/m3)^(-1.5)]": "k_p",
        "D_e": "D_e",
        "sigma_e": "σ_e",
        "R_f [ohm*m^2]": "R_f",
    }[name]


def plot_11d_sensitivity(root: Path, out: Path):
    rows = list(csv.DictReader(
        (root / "results/11D/dfn_pilot/37256/acceptance/endpoint_responses.csv").open(newline="")
    ))
    by_parameter = defaultdict(list)
    for row in rows:
        if not row["parameter"]:
            continue
        by_parameter[row["parameter"]].append(row)
    order = [
        "D_s_n [m2/s]", "D_s_p [m2/s]",
        "k_n [(A/m2)(mol/m3)^(-1.5)]", "k_p [(A/m2)(mol/m3)^(-1.5)]",
        "D_e", "sigma_e", "R_f [ohm*m^2]",
    ]
    max_q = np.array([
        max(abs(float(row["capacity_change_from_baseline_ah"])) for row in by_parameter[name])
        for name in order
    ])
    max_v = np.array([
        max(float(row["same_q_endpoint_minus_baseline_rms_v"]) for row in by_parameter[name])
        for name in order
    ])
    labels = [_short_11d(name) for name in order]
    y = np.arange(len(order))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    axes[0].barh(y, max_q, color=BLUE, height=0.62)
    axes[0].set_xscale("log")
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("max |ΔQ| (Ah), log scale")
    axes[0].set_title("Discharge-capacity response", loc="left")
    for yi, value in zip(y, max_q):
        axes[0].text(value * 1.35, yi, f"{value:.3g}", va="center", fontsize=8, color=MUTED)

    axes[1].barh(y, max_v * 1000.0, color=ORANGE, height=0.62)
    axes[1].set_xscale("log")
    axes[1].set_yticks(y, labels)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("max same-Q endpoint RMS voltage change (mV), log scale")
    axes[1].set_title("Voltage-shape response", loc="left")
    for yi, value in zip(y, max_v * 1000.0):
        axes[1].text(value * 1.35, yi, f"{value:.2f}", va="center", fontsize=8, color=MUTED)

    fig.suptitle(
        "11D forward sensitivity: one-coordinate endpoint DFN response",
        x=0.01, ha="left", fontsize=12,
    )
    fig.text(
        0.01, -0.02,
        "Max over two near-data centers and low/high endpoints. This is a finite endpoint response, "
        "not a local derivative or a variance-based sensitivity index. The design covers the seven "
        "transport coordinates; eps_s and theta were not perturbed in this endpoint batch.",
        fontsize=8, color=MUTED, ha="left",
    )
    _save(fig, out / "11d_parameter_sensitivity.png")


def _prior_lookup(prior: list[dict]) -> dict[str, dict]:
    lookup = {}
    for item in prior:
        base = item["name"].split(" ")[0]
        lookup[base] = item
    return lookup


def _coord(value: float, log: bool) -> float:
    value = float(value)
    if log:
        if value <= 0.0:
            return -np.inf
        return float(np.log10(value))
    return value


def plot_11d_ranges(root: Path, out: Path):
    prior = _json(root / "configs/sbi_0p1c_prior.json")["prior"]["parameters"]
    lookup = _prior_lookup(prior)
    trajectory = list(csv.DictReader(
        (root / "results/11D/parameter_trajectory_cell_1/posterior_summary.csv").open(newline="")
    ))
    cell_one = [row for row in trajectory if int(row["cell_id"]) == 1]
    parameters = [
        "D_s_n", "D_s_p", "k_n", "k_p", "D_e", "sigma_e", "R_f",
        "eps_s_n", "eps_s_p", "theta_n_init", "theta_p_init",
    ]
    labels = [
        "D_s,n", "D_s,p", "k_n", "k_p", "D_e", "σ_e", "R_f",
        "ε_s,n", "ε_s,p", "θ_n,0", "θ_p,0",
    ]
    rows = []
    for parameter in parameters:
        item = lookup[parameter]
        low, high = float(item["low"]), float(item["high"])
        is_log = bool(item.get("log10", False))
        rpt_rows = {
            int(row["rpt_cycle"]): row for row in cell_one if row["parameter"] == parameter
        }
        values = {}
        for cycle in (100, 500):
            row = rpt_rows[cycle]
            values[cycle] = (
                _coord(row["posterior_q10"], is_log),
                _coord(row["posterior_median"], is_log),
                _coord(row["posterior_q90"], is_log),
            )
        rows.append((labels[parameters.index(parameter)], low, high, values))

    fig, ax = plt.subplots(figsize=(11, 6.4), constrained_layout=True)
    y = np.arange(len(rows))
    ax.barh(y, np.ones(len(rows)), left=0.0, height=0.58, color=LIGHT_GREY, edgecolor="none")
    for yi, (label, low, high, values) in zip(y, rows):
        for cycle, color, offset in ((100, BLUE, -0.16), (500, ORANGE, 0.16)):
            q10, median, q90 = values[cycle]
            x10 = (q10 - low) / (high - low)
            xm = (median - low) / (high - low)
            x90 = (q90 - low) / (high - low)
            ax.plot([x10, x90], [yi + offset, yi + offset], color=color, lw=3.0,
                    solid_capstyle="round")
            ax.plot([xm], [yi + offset], marker="o", ms=5, color=color,
                    markeredgecolor="white", markeredgewidth=0.7)
    ax.set_yticks(y, [row[0] for row in rows])
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("position within registered prior box (0 = lower bound, 1 = upper bound)")
    ax.set_title("11D prior and cell-1 posterior ranges", loc="left", fontsize=12)
    ax.legend(
        handles=[
            Patch(facecolor=LIGHT_GREY, label="registered prior box"),
            Line2D([0], [0], color=BLUE, lw=3, label="posterior 10–90%, RPT100"),
            Line2D([0], [0], color=ORANGE, lw=3, label="posterior 10–90%, RPT500"),
        ],
        loc="lower right",
    )
    fig.text(
        0.01, -0.02,
        "Per-dimension projection of the joint conditioned prior. Posterior intervals are descriptive "
        "cell-1 SBI_0.1C summaries (401-curve closed loop); no 11D parameter truth exists.",
        fontsize=8, color=MUTED, ha="left",
    )
    _save(fig, out / "11d_prior_posterior_ranges.png")


def plot_11d_closed_loop(root: Path, out: Path):
    rows = list(csv.DictReader((root / "results/11D/closed_loop/metrics.csv").open(newline="")))
    labels = [
        ("posterior_mean", "posterior mean", BLUE),
        ("posterior_draw_low", "posterior q10", ORANGE),
        ("posterior_draw_high", "posterior q90", GREEN),
    ]
    cycles = np.array([100, 200, 300, 400, 500])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.0, 1.0, 1.05]})

    for label, display, color in labels:
        subset = [row for row in rows if row["label"] == label and row["status"] == "ok"]
        rms = defaultdict(list)
        cap = defaultdict(list)
        for row in subset:
            cycle = int(row["nominal_checkpoint_cycles"])
            rms[cycle].append(float(row["voltage_rmse_v"]) * 1000.0)
            cap[cycle].append(abs(float(row["capacity_relative_error"])) * 100.0)
        med_v = np.array([np.median(rms[int(cycle)]) for cycle in cycles])
        lo_v = np.array([np.percentile(rms[int(cycle)], 10) for cycle in cycles])
        hi_v = np.array([np.percentile(rms[int(cycle)], 90) for cycle in cycles])
        med_c = np.array([np.median(cap[int(cycle)]) for cycle in cycles])
        lo_c = np.array([np.percentile(cap[int(cycle)], 10) for cycle in cycles])
        hi_c = np.array([np.percentile(cap[int(cycle)], 90) for cycle in cycles])
        axes[0].plot(cycles, med_v, marker="o", ms=4, lw=2, color=color, label=display)
        axes[0].fill_between(cycles, lo_v, hi_v, color=color, alpha=0.14, linewidth=0)
        axes[1].plot(cycles, med_c, marker="o", ms=4, lw=2, color=color, label=display)
        axes[1].fill_between(cycles, lo_c, hi_c, color=color, alpha=0.14, linewidth=0)

    axes[0].set_ylabel("RPT Q–V RMSE (mV)")
    axes[0].set_xlabel("nominal RPT checkpoint (cycles)")
    axes[0].set_title("Voltage residual by checkpoint", loc="left")
    axes[1].set_ylabel("absolute capacity relative error (%)")
    axes[1].set_xlabel("nominal RPT checkpoint (cycles)")
    axes[1].set_title("Capacity residual by checkpoint", loc="left")
    for ax in axes[:2]:
        ax.set_xticks(cycles)
        ax.grid(axis="y", alpha=0.45)
        ax.legend(loc="best")
    # Scatter for the posterior mean.
    mean_rows = [row for row in rows if row["label"] == "posterior_mean" and row["status"] == "ok"]
    measured = np.array([float(row["measured_capacity_ah"]) for row in mean_rows])
    simulated = np.array([float(row["simulated_capacity_ah"]) for row in mean_rows])
    axes[2].scatter(measured, simulated, s=12, alpha=0.55, color=BLUE, edgecolors="none")
    low = min(measured.min(), simulated.min()) - 0.03
    high = max(measured.max(), simulated.max()) + 0.03
    axes[2].plot([low, high], [low, high], color=GREY, lw=1, ls="--", label="1:1")
    axes[2].set_xlim(low, high)
    axes[2].set_ylim(low, high)
    axes[2].set_aspect("equal")
    axes[2].set_xlabel("measured RPT capacity (Ah)")
    axes[2].set_ylabel("simulated RPT capacity (Ah)")
    axes[2].set_title("Posterior-mean capacity reproduction", loc="left")
    axes[2].legend(loc="upper left")
    fig.suptitle(
        "11D closed-loop P2D validation: 401 encoded RPT curves",
        x=0.01, ha="left", fontsize=12,
    )
    fig.text(
        0.01, -0.02,
        "Median and 10–90% bands over cells/checkpoints; six failed forward solves are excluded. "
        "No 11D truth exists; this is a descriptive reproduction check, not a coverage or acceptance verdict.",
        fontsize=8, color=MUTED, ha="left",
    )
    _save(fig, out / "11d_closed_loop_p2d.png")


def _seven_d_labels() -> dict[str, str]:
    return {
        "sei_lithium_diffusivity": "D_SEI",
        "inner_outer_sei_partial_molar_volume": "Ω_SEI",
        "dead_lithium_decay_constant": "k_dead",
        "plating_rate_constant": "k_plating",
        "positive_lam_rate": "LAM_PE",
        "negative_lam_rate": "LAM_NE",
        "negative_cracking_rate_factor": "k_cr",
    }


def plot_7d_sensitivity(root: Path, out: Path):
    summary = _json(root / "results/7D/degradation_priors/cell_1_parameter_response/summary.json")
    labels = _seven_d_labels()
    order = [
        "sei_lithium_diffusivity", "inner_outer_sei_partial_molar_volume",
        "dead_lithium_decay_constant", "plating_rate_constant",
        "positive_lam_rate", "negative_lam_rate", "negative_cracking_rate_factor",
    ]
    values = []
    for case in order:
        attempt = next(item for item in summary["attempts"] if item["case"] == case)
        values.append(float(attempt["metric_difference_from_base"]["m101_discharge_capacity_ah"]))
    values = np.asarray(values)
    y = np.arange(len(order))
    colors = [BLUE if value < 0 else ORANGE for value in values]

    fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    ax.axvline(0.0, color=GREY, lw=1)
    ax.scatter(values, y, s=60, c=colors, edgecolors="white", linewidths=0.8, zorder=3)
    ax.set_xscale("symlog", linthresh=1e-5, linscale=0.7)
    ax.set_yticks(y, [labels[case] for case in order])
    ax.invert_yaxis()
    ax.set_xlabel("Δ M101 discharge capacity from base (Ah), symlog")
    ax.set_title("7D P2D sensitivity: one RPT100→M101 interval", loc="left", fontsize=12)
    for yi, value in zip(y, values):
        offset = 1.35 if value >= 0 else 0.62
        ax.text(value * offset if abs(value) > 1e-8 else 2e-6, yi,
                f"{value:+.2e}", va="center", fontsize=8, color=MUTED)
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markersize=7,
                   label="capacity decrease"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=ORANGE, markersize=7,
                   label="capacity increase"),
        ],
        loc="lower right",
    )
    fig.text(
        0.01, -0.02,
        "One-at-a-time perturbation from the prior mode to the upper or lower endpoint midpoint; "
        "one M cycle after RPT100. This is a fixed P2D response batch, not a local derivative, "
        "posterior likelihood or parameter-truth test.",
        fontsize=8, color=MUTED, ha="left",
    )
    _save(fig, out / "7d_parameter_sensitivity.png")


def plot_7d_ranges(root: Path, out: Path):
    prior = _json(root / "configs/internal/joule_mj1_7d_prior_margins.json")
    registered = _json(root / "results/7D/interval_identification/pilot_cell1_11dnoise/summary.json")
    literature = _json(root / "results/7D/interval_identification/pilot_cell1_lamprior/summary.json")
    local = _json(root / "results/7D/interval_identification/pilot_cell1_local55/summary.json")
    labels = _seven_d_labels()
    order = [
        "sei_lithium_diffusivity", "inner_outer_sei_partial_molar_volume",
        "dead_lithium_decay_constant", "plating_rate_constant",
        "positive_lam_rate", "negative_lam_rate", "negative_cracking_rate_factor",
    ]
    prior_by_name = {item["name"]: item for item in prior}
    posterior_sets = {
        "registered posterior": (registered, BLUE),
        "order-prior posterior": (literature, ORANGE),
        "local anchor posterior": (local, GREEN),
    }

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.2), constrained_layout=True)
    axes = axes.ravel()
    for index, name in enumerate(order):
        ax = axes[index]
        item = prior_by_name[name]
        low, high = float(item["bounds"][0]), float(item["bounds"][1])
        mode = float(item["center"])
        intervals = []
        for label, (payload, color) in posterior_sets.items():
            q05 = float(payload["q05"][index])
            q95 = float(payload["q95"][index])
            mean = float(payload["mean"][index])
            intervals.append((label, q05, q95, mean, color))
        xmin = min([low] + [item[1] for item in intervals]) - 0.25
        xmax = max([high] + [item[2] for item in intervals]) + 0.25
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(-0.7, 4.7)
        ax.barh([4], [high - low], left=low, height=0.50, color=LIGHT_GREY)
        ax.plot([mode], [4], marker="|", ms=16, color=MUTED, mew=1.5)
        for row, (label, q05, q95, mean, color) in zip((2, 1, 0), intervals):
            ax.plot([q05, q95], [row, row], color=color, lw=4, solid_capstyle="round")
            ax.plot([mean], [row], marker="o", ms=5, color=color,
                    markeredgecolor="white", markeredgewidth=0.7)
        ax.set_yticks([4, 2, 1, 0], ["prior", "registered", "order prior", "local"])
        ax.set_title(labels[name], loc="left", fontsize=10)
        ax.grid(axis="x", alpha=0.45)
        ax.tick_params(axis="x", labelsize=8)
    axes[-1].axis("off")
    handles = [
        Patch(facecolor=LIGHT_GREY, label="registered prior range"),
        Line2D([0], [0], color=BLUE, lw=4, label="registered posterior 5–95%"),
        Line2D([0], [0], color=ORANGE, lw=4, label="order-prior posterior 5–95%"),
        Line2D([0], [0], color=GREEN, lw=4, label="local anchor posterior 5–95%"),
    ]
    axes[-1].legend(handles=handles, loc="center left")
    fig.suptitle("7D prior and posterior ranges by coordinate (log10)",
                 x=0.01, ha="left", fontsize=12)
    fig.text(
        0.01, -0.02,
        "The order-prior scenario narrows k_dead/LAM/k_cr to Table-3 mode ±0.5 decade; its ranges are "
        "prior-limited. The registered-prior LAM/NE intervals are data-unidentifiable, not a solver artifact.",
        fontsize=8, color=MUTED, ha="left",
    )
    _save(fig, out / "7d_prior_posterior_ranges.png")


def plot_7d_closed_loop(root: Path, out: Path):
    from calibration.joule_mj1_7d_interval import candidate_rpt_qv, real_rpt_qv

    validation = _json(
        root / "results/7D/interval_identification/pilot_cell1_lamprior/p2d_validation.json"
    )
    draws = [420, 421, 422]
    colors = [BLUE, ORANGE, GREEN]
    cycles = (300, 400, 500)
    fig = plt.figure(figsize=(16, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 6)

    for panel, cycle in enumerate(cycles):
        ax = fig.add_subplot(gs[0, panel * 2:(panel + 1) * 2])
        real_v, real_capacity = real_rpt_qv(
            root / "data/LG_MJ1/observations", 1, cycle, points=100,
        )
        real_q = np.linspace(0.0, real_capacity, len(real_v))
        ax.plot(real_q, real_v, color=INK, lw=2.4, label="real")
        for draw, color in zip(draws, colors):
            directory = (
                root / "results/7D/interval_identification/pilot_cell1_lamprior"
                / "forward" / f"candidate_{draw}"
            )
            v, capacity = candidate_rpt_qv(directory, cycle, points=100)
            q = np.linspace(0.0, capacity, len(v))
            ax.plot(q, v, color=color, lw=1.2, alpha=0.9, label=f"draw {draw}")
        ax.set_title(f"RPT{cycle} 0.1C discharge", loc="left")
        ax.set_xlabel("discharge capacity (Ah)")
        ax.set_ylabel("terminal voltage (V)")
        ax.grid(alpha=0.45)
        if panel == 0:
            ax.legend(loc="lower left", fontsize=7)

    ax_err = fig.add_subplot(gs[1, :3])
    width = 0.22
    x = np.arange(len(cycles))
    for offset, (draw, color) in enumerate(zip(draws, colors)):
        draw_record = next(item for item in validation["draws"] if item["candidate_id"] == draw)
        values = [
            next(row["capacity_relative_error"] for row in draw_record["intervals"]
                 if row["interval"][1] == cycle) * 100.0
            for cycle in cycles
        ]
        ax_err.bar(x + (offset - 1) * width, values, width=width, color=color,
                   label=f"draw {draw}")
        for xi, value in zip(x + (offset - 1) * width, values):
            ax_err.text(xi, value + 0.02, f"{value:.2f}", ha="center", fontsize=7,
                        color=MUTED)
    ax_err.axhline(1.0, color=INK, ls="--", lw=1, label="1% criterion")
    ax_err.set_xticks(x, [f"RPT{cycle}" for cycle in cycles])
    ax_err.set_ylabel("absolute capacity relative error (%)")
    ax_err.set_title("Capacity error by RPT", loc="left")
    ax_err.grid(axis="y", alpha=0.45)
    ax_err.legend(loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=2, fontsize=7)

    ax_fade = fig.add_subplot(gs[1, 3:])
    rpt_cycles = np.array([200, 300, 400, 500])
    real_capacity = np.array([
        real_rpt_qv(root / "data/LG_MJ1/observations", 1, cycle, points=100)[1]
        for cycle in rpt_cycles
    ])
    ax_fade.plot(rpt_cycles, real_capacity, color=INK, marker="o", lw=2.4, label="real")
    for draw, color in zip(draws, colors):
        directory = (
            root / "results/7D/interval_identification/pilot_cell1_lamprior"
            / "forward" / f"candidate_{draw}"
        )
        capacities = np.array([
            candidate_rpt_qv(directory, cycle, points=100)[1] for cycle in rpt_cycles
        ])
        ax_fade.plot(rpt_cycles, capacities, color=color, marker="o", ms=4, lw=1.4,
                     label=f"draw {draw}")
    ax_fade.set_xticks(rpt_cycles)
    ax_fade.set_xlabel("nominal RPT checkpoint (cycles)")
    ax_fade.set_ylabel("0.1C discharge capacity (Ah)")
    ax_fade.set_title("RPT capacity fade", loc="left")
    ax_fade.grid(alpha=0.45)
    ax_fade.legend(loc="lower left", ncol=2, fontsize=7)

    fig.suptitle(
        "7D closed-loop P2D validation: order-prior draws 420/421/422",
        x=0.01, ha="left", fontsize=12,
    )
    fig.text(
        0.01, -0.02,
        "All three draws completed 500 cycles; mean RPT Q–V RMSE 19.0 mV and max capacity error 0.59%. "
        "The local anchor run 55/410/411 also passes; draw 412 hit IDA_ERR_FAIL at M490 and is not "
        "included in this panel.",
        fontsize=8, color=MUTED, ha="left",
    )
    _save(fig, out / "7d_closed_loop_p2d.png")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    root = args.project_root.resolve()
    out11 = root / "results/11D/visualization"
    out7 = root / "results/7D/visualization"
    targets = [
        out11 / "11d_parameter_sensitivity.png",
        out11 / "11d_prior_posterior_ranges.png",
        out11 / "11d_closed_loop_p2d.png",
        out7 / "7d_parameter_sensitivity.png",
        out7 / "7d_prior_posterior_ranges.png",
        out7 / "7d_closed_loop_p2d.png",
    ]
    if not args.force and any(path.exists() for path in targets):
        raise FileExistsError("visualization output exists; pass --force to overwrite")

    plot_11d_sensitivity(root, out11)
    plot_11d_ranges(root, out11)
    plot_11d_closed_loop(root, out11)
    plot_7d_sensitivity(root, out7)
    plot_7d_ranges(root, out7)
    plot_7d_closed_loop(root, out7)
    print(json.dumps({"status": "completed", "figures": [str(path) for path in targets]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
