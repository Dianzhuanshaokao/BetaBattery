"""Plot 11D+7D simulation against the real cell-1 observations.

The figure is descriptive. It does not define coverage, parameter truth or a
likelihood; the prior band is the 5-95% range over the 50 completed prior draws
and the posterior lines are the two completed draws from identification 40697.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from project_paths import data_root as _data_root, results_root as _results_root

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from calibration.joule_mj1_7d_observation import build_cell_1_7d_difference_observation
from calibration.joule_mj1_7d_series_resistance import apply_series_resistance, load_series_resistance
from degradation.joule_mj1_ageing_observation import (
    load_cell_1_7d_candidate_observations,
    load_cell_1_rpt_reference_voltages,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = _data_root()
RESULTS_ROOT = _results_root()
REAL = "#2a78d6"
POSTERIOR = ("#eb6834", "#1baf7a")
PRIOR_FILL = "#d9d8d2"
PRIOR_LINE = "#898781"
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
NEGATIVE = "#d03b3b"
RPT_CYCLES = (100, 200, 300, 400, 500)
PULSE_CYCLES = (200, 300, 400)

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb",
    "savefig.facecolor": "#fcfcfb",
    "text.color": INK,
    "axes.labelcolor": "#52514e",
    "xtick.color": "#52514e",
    "ytick.color": "#52514e",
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


def _campaign_summary(candidate_id: int) -> Path:
    job = "40543" if candidate_id < 48 else "40614"
    return RESULTS_ROOT / "joule_mj1_7d_candidate_campaign" / job / f"candidate_{candidate_id:02d}"


def _raw_prediction(summary, observations, reference_voltages, template):
    difference = build_cell_1_7d_difference_observation(
        observations, summary["prediction"], reference_voltages=reference_voltages, config=template
    )
    return difference["representations"]["raw_506"], difference["representations"]["difference_488"]


def _full_discharge_qv(directory: Path, cycle: int) -> tuple[np.ndarray, np.ndarray] | None:
    batch = 0 if cycle == 100 else 18
    path = directory / f"rpt{cycle}_batch_{batch:02d}_trajectory.npz"
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        prefix = f"rpt{cycle}_batch_{batch:02d}_step_"
        q0 = data[prefix + "0_discharge_capacity_ah"]
        v0 = data[prefix + "0_terminal_voltage_v"]
        q1 = data[prefix + "1_discharge_capacity_ah"]
        v1 = data[prefix + "1_terminal_voltage_v"]
    q = np.concatenate([q0, q1])
    v = np.concatenate([v0, v1])
    q = q - q[0]
    order = np.argsort(q, kind="stable")
    q, v = q[order], v[order]
    keep = np.concatenate([[True], np.diff(q) > 1e-9])
    return q[keep], v[keep]


def _interp(q, v, grid):
    result = np.full(grid.shape, np.nan)
    inside = (grid >= q[0]) & (grid <= q[-1])
    result[inside] = np.interp(grid[inside], q, v)
    return result


def _band(curves):
    stack = np.vstack(curves)
    return np.nanpercentile(stack, 5, axis=0), np.nanpercentile(stack, 95, axis=0)


def _real_qv(cycle: int) -> tuple[np.ndarray, np.ndarray]:
    array = np.load(
        DATA_ROOT / "LG_MJ1/observations/cell_1" / f"rpt_{cycle}" / "observation_qv.npy",
        allow_pickle=False,
    ).astype(np.float64)
    return array[:, 0] * 3.5, array[:, 1] * 1.7 + 2.5


def _load() -> dict:
    observations = load_cell_1_7d_candidate_observations()
    reference_voltages = load_cell_1_rpt_reference_voltages()
    template = json.loads((ROOT / "configs/internal/joule_mj1_7d_observation.json").read_text())
    posterior_root = RESULTS_ROOT / "joule_mj1_7d_posterior_forward/40697/forward"
    posterior = []
    real_delta = None
    for candidate in (401, 402):
        directory = posterior_root / f"candidate_{candidate}"
        summary = json.loads((directory / "summary.json").read_text())
        raw, diff = _raw_prediction(summary, observations, reference_voltages, template)
        if real_delta is None:
            real_delta = np.asarray(diff["observed_values"]["pulse_resistance_ohm"])
        posterior.append({
            "label": "posterior q10" if candidate == 401 else "posterior q90",
            "cycling": np.asarray(raw["predicted_values"]["cycling_discharge_capacity_ah"]),
            "rpt": np.asarray(summary["prediction"]["rpt_discharge_capacity_ah"]),
            "pulse": np.asarray(raw["predicted_values"]["pulse_resistance_ohm"]),
            "pulse_delta": np.asarray(diff["predicted_values"]["pulse_resistance_ohm"]),
            "directory": directory,
        })
    ids = np.load(RESULTS_ROOT / "joule_mj1_7d_frozen_dataset/40543_40614_splitA/candidate_ids.npy")
    prior = []
    for candidate in ids:
        directory = _campaign_summary(int(candidate))
        summary = json.loads((directory / "summary.json").read_text())
        if summary.get("status") != "completed":
            continue
        raw, diff = _raw_prediction(summary, observations, reference_voltages, template)
        prior.append({
            "cycling": np.asarray(raw["predicted_values"]["cycling_discharge_capacity_ah"]),
            "rpt": np.asarray(summary["prediction"]["rpt_discharge_capacity_ah"]),
            "pulse": np.asarray(raw["predicted_values"]["pulse_resistance_ohm"]),
            "pulse_delta": np.asarray(diff["predicted_values"]["pulse_resistance_ohm"]),
            "directory": directory,
        })
    if real_delta is None:
        raise ValueError("no posterior forward candidate was loaded for the observed pulse delta")
    return {
        "observations": observations,
        "posterior": posterior,
        "prior": prior,
        "template": template,
        "pulse_delta_real": np.asarray(real_delta),
    }


def plot_capacity(data: dict, output: Path) -> None:
    observations = data["observations"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    cycles = np.asarray(observations["cycling_cycles"], dtype=int)
    real = np.asarray(observations["cycling_discharge_capacity_ah"], dtype=float)
    real_delta = real - real[0]
    grid = cycles[1:]
    prior = np.vstack([item["cycling"][1:] - item["cycling"][0] for item in data["prior"]])
    low, high = np.nanpercentile(prior, [5, 95], axis=0)
    axes[0].fill_between(grid, low, high, color=PRIOR_FILL, alpha=0.65, linewidth=0, label="prior 5-95%")
    axes[0].plot(grid, np.nanmedian(prior, axis=0), color=PRIOR_LINE, linewidth=1.0, linestyle="--", label="prior median")
    axes[0].plot(cycles, real_delta, color=REAL, linewidth=2.0, marker="o", markersize=0, label="real cell 1")
    for index, (color, item) in enumerate(zip(POSTERIOR, data["posterior"])):
        axes[0].plot(grid, item["cycling"][1:] - item["cycling"][0], color=color, linewidth=2.0, linestyle="-" if index == 0 else "--", label=item["label"])
    axes[0].set_title("Cycle capacity change relative to cycle 101")
    axes[0].set_xlabel("cycle")
    axes[0].set_ylabel("Delta capacity (Ah)")
    axes[0].grid(axis="y", alpha=0.6)
    axes[0].legend(loc="lower left")

    rpt_cycles = np.asarray(observations["rpt_cycles"], dtype=int)
    real_rpt = np.asarray(observations["rpt_discharge_capacity_ah"], dtype=float)
    prior_rpt = np.vstack([item["rpt"] - item["rpt"][0] for item in data["prior"]])
    low, high = np.nanpercentile(prior_rpt, [5, 95], axis=0)
    axes[1].fill_between(rpt_cycles, low, high, color=PRIOR_FILL, alpha=0.65, linewidth=0, label="prior 5-95%")
    axes[1].plot(rpt_cycles, np.nanmedian(prior_rpt, axis=0), color=PRIOR_LINE, linewidth=1.0, linestyle="--", label="prior median")
    axes[1].plot(rpt_cycles, real_rpt - real_rpt[0], color=REAL, linewidth=2.0, marker="o", markersize=5, label="real cell 1")
    for index, (color, item) in enumerate(zip(POSTERIOR, data["posterior"])):
        axes[1].plot(rpt_cycles, item["rpt"] - item["rpt"][0], color=color, linewidth=2.0, linestyle="-" if index == 0 else "--", marker="o", markersize=4, label=item["label"])
    axes[1].set_title("RPT capacity change relative to RPT100")
    axes[1].set_xlabel("RPT cycle")
    axes[1].set_ylabel("Delta capacity (Ah)")
    axes[1].grid(axis="y", alpha=0.6)
    axes[1].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_qv(data: dict, output: Path) -> None:
    grid = np.linspace(0.0, 3.35, 240)
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4), sharey=True)
    for axis, cycle in zip(axes, RPT_CYCLES):
        curves = []
        for item in data["prior"]:
            qv = _full_discharge_qv(item["directory"], cycle)
            if qv is not None:
                curves.append(_interp(qv[0], qv[1], grid))
        if curves:
            low, high = _band(curves)
            axis.fill_between(grid, low, high, color=PRIOR_FILL, alpha=0.65, linewidth=0)
        q_real, v_real = _real_qv(cycle)
        axis.plot(q_real, v_real, color=REAL, linewidth=2.0, label="real cell 1")
        for index, (color, item) in enumerate(zip(POSTERIOR, data["posterior"])):
            qv = _full_discharge_qv(item["directory"], cycle)
            if qv is not None:
                axis.plot(qv[0], qv[1], color=color, linewidth=1.8, linestyle="-" if index == 0 else "--", label=item["label"])
        axis.set_title(f"RPT{cycle}")
        axis.set_xlabel("Q (Ah)")
        axis.grid(axis="y", alpha=0.6)
        axis.set_xlim(0, 3.35)
        axis.set_ylim(2.45, 4.25)
    axes[0].set_ylabel("terminal voltage (V)")
    axes[0].legend(loc="upper right")
    fig.suptitle("0.1C full CC-CV discharge: real cell vs 11D+7D simulations", y=1.02)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_pulse(data: dict, output: Path) -> None:
    soc = np.asarray(data["observations"]["pulse_nominal_soc_targets_pct"], dtype=float)
    real = np.asarray(data["observations"]["pulse_resistance_ohm"], dtype=float)
    real_cycles = np.asarray(data["observations"]["pulse_rpt_cycles"], dtype=int)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for axis, cycle in zip(axes, PULSE_CYCLES):
        row = int(np.flatnonzero(real_cycles == cycle)[0])
        curves = [
            apply_series_resistance(item["pulse"][PULSE_CYCLES.index(cycle), 1, :])
            for item in data["prior"]
        ]
        low, high = _band(curves)
        axis.fill_between(soc, low, high, color=PRIOR_FILL, alpha=0.65, linewidth=0)
        axis.plot(soc, np.nanmedian(curves, axis=0), color=PRIOR_LINE, linewidth=1.0, linestyle="--")
        axis.plot(soc, real[row, 1, :], color=REAL, linewidth=2.0, marker="o", markersize=4, label="real cell 1")
        for index, (color, item) in enumerate(zip(POSTERIOR, data["posterior"])):
            axis.plot(
                soc,
                apply_series_resistance(item["pulse"][PULSE_CYCLES.index(cycle), 1, :]),
                color=color,
                linewidth=1.8,
                linestyle="-" if index == 0 else "--",
                label=item["label"],
            )
        axis.set_title(f"RPT{cycle} 0.5C pulse")
        axis.set_xlabel("nominal SOC (%)")
        axis.grid(axis="y", alpha=0.6)
    axes[0].set_ylabel("pulse resistance (ohm)")
    axes[0].legend(loc="center left")
    series = load_series_resistance()["series_resistance_ohm"] * 1000.0
    fig.suptitle(
        f"Pulse resistance vs SOC: real cell vs 11D+7D simulations (+{series:.2f} mOhm model series term)",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_residuals(output: Path) -> None:
    payload = json.loads(
        (RESULTS_ROOT / "joule_mj1_7d_posterior_forward/40697/residual/posterior_predictive.json").read_text()
    )
    noise = np.asarray(
        json.loads((RESULTS_ROOT / "joule_mj1_7d_identification/40697/summary.json").read_text())["noise_std"]
    )
    names = list(payload["per_feature"])
    z = []
    for index, name in enumerate(names):
        entry = payload["per_feature"][name]
        predicted = np.asarray(list(entry["predicted"].values()), dtype=float)
        z.append((entry["observed"] - predicted.mean()) / noise[index])
    z = np.asarray(z)
    order = np.argsort(z)
    fig, axis = plt.subplots(figsize=(8.6, 5.2))
    colors = [REAL if value >= 0 else NEGATIVE for value in z[order]]
    axis.axvspan(-1, 1, color=PRIOR_FILL, alpha=0.55, linewidth=0)
    axis.barh(np.arange(len(z)), z[order], color=colors, height=0.7)
    axis.set_yticks(np.arange(len(z)))
    axis.set_yticklabels([names[i] for i in order], fontsize=7)
    axis.axvline(0, color="#52514e", linewidth=1.0)
    axis.set_xlabel("(observed - posterior forecast) / registered working-error sigma")
    axis.set_title("19D summary residuals (2 completed posterior draws)")
    axis.grid(axis="x", alpha=0.5)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_posterior_marginals(output: Path) -> None:
    samples = np.load(
        RESULTS_ROOT / "joule_mj1_7d_identification/40697/posterior_samples_log10.npy",
        allow_pickle=False,
    )
    prior = json.loads((ROOT / "configs/internal/joule_mj1_7d_prior_margins.json").read_text())
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.2))
    axes = axes.ravel()
    for index, margin in enumerate(prior):
        low, high = margin["bounds"]
        mode = margin["center"]
        grid = np.linspace(low, high, 240)
        left = np.log(2 / (high - low)) + np.log((grid - low) / (mode - low))
        right = np.log(2 / (high - low)) + np.log((high - grid) / (high - mode))
        density = np.exp(np.where(grid <= mode, left, right))
        axes[index].plot(grid, density / density.max(), color=PRIOR_LINE, linewidth=1.5, label="prior")
        axes[index].hist(samples[:, index], bins=40, density=True, color=REAL, alpha=0.45, label="posterior")
        axes[index].set_title(margin["name"].replace("_", " "), fontsize=8)
        axes[index].set_yticks([])
        axes[index].grid(axis="x", alpha=0.4)
    axes[0].legend(loc="upper right")
    axes[-1].axis("off")
    fig.suptitle("Posterior vs prior (log10 coordinates, job 40697)", y=1.01)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_qv_delta(data: dict, output: Path) -> None:
    """Voltage residual against the real cell on a common capacity grid."""
    grid = np.linspace(0.0, 2.75, 240)
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4), sharey=True)
    for axis, cycle in zip(axes, RPT_CYCLES):
        q_real, v_real = _real_qv(cycle)
        real_grid = _interp(q_real, v_real, grid)
        curves = []
        for item in data["prior"]:
            qv = _full_discharge_qv(item["directory"], cycle)
            if qv is not None:
                curves.append((_interp(qv[0], qv[1], grid) - real_grid) * 1000.0)
        if curves:
            low, high = _band(curves)
            axis.fill_between(grid, low, high, color=PRIOR_FILL, alpha=0.65, linewidth=0)
        for index, (color, item) in enumerate(zip(POSTERIOR, data["posterior"])):
            qv = _full_discharge_qv(item["directory"], cycle)
            if qv is not None:
                axis.plot(grid, (_interp(qv[0], qv[1], grid) - real_grid) * 1000.0, color=color, linewidth=1.8, linestyle="-" if index == 0 else "--", label=item["label"])
        axis.axhline(0.0, color="#52514e", linewidth=1.0, label="real cell (zero)")
        axis.set_title(f"RPT{cycle}")
        axis.set_xlabel("Q (Ah)")
        axis.grid(axis="y", alpha=0.6)
        axis.set_xlim(0, 2.75)
        axis.set_ylim(-150, 150)
    axes[0].set_ylabel("V_sim - V_real (mV)")
    axes[0].legend(
        handles=[
            Patch(facecolor=PRIOR_FILL, alpha=0.65, label="prior 5-95%"),
            plt.Line2D([], [], color=POSTERIOR[0], linewidth=2.0, label="posterior q10"),
            plt.Line2D([], [], color=POSTERIOR[1], linewidth=2.0, label="posterior q90"),
            plt.Line2D([], [], color="#52514e", linewidth=1.0, label="real cell (zero)"),
        ],
        loc="lower left",
    )
    fig.suptitle("0.1C full CC-CV voltage residual against the real cell", y=1.02)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_pulse_delta(data: dict, output: Path) -> None:
    """0.5C pulse resistance change vs the same-SOC RPT100 reference."""
    soc = np.asarray(data["observations"]["pulse_nominal_soc_targets_pct"], dtype=float)
    real = data["pulse_delta_real"][:51].reshape(3, 17)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for axis, index, cycle in zip(axes, range(3), PULSE_CYCLES):
        curves = [item["pulse_delta"][:51].reshape(3, 17)[index] for item in data["prior"]]
        low, high = _band(curves)
        axis.fill_between(soc, low, high, color=PRIOR_FILL, alpha=0.65, linewidth=0)
        axis.plot(soc, np.nanmedian(curves, axis=0), color=PRIOR_LINE, linewidth=1.0, linestyle="--")
        axis.plot(soc, real[index], color=REAL, linewidth=2.0, marker="o", markersize=4, label="real cell 1")
        for index, (color, item) in enumerate(zip(POSTERIOR, data["posterior"])):
            axis.plot(soc, item["pulse_delta"][:51].reshape(3, 17)[index], color=color, linewidth=1.8, linestyle="-" if index == 0 else "--", label=item["label"])
        axis.axhline(0.0, color="#52514e", linewidth=1.0)
        axis.set_title(f"RPT{cycle} - RPT100, 0.5C pulse")
        axis.set_xlabel("nominal SOC (%)")
        axis.grid(axis="y", alpha=0.6)
    axes[0].set_ylabel("Delta pulse resistance (ohm)")
    axes[0].legend(loc="upper left")
    fig.suptitle("Pulse resistance change vs SOC: the quantity used by the difference summary", y=1.02)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=_data_root())
    parser.add_argument("--results-root", type=Path, default=_results_root())
    parser.add_argument(
        "--output-dir", type=Path,
        default=_results_root() / "joule_mj1_7d_simulation_comparison",
    )
    args = parser.parse_args(argv)
    global DATA_ROOT, RESULTS_ROOT
    DATA_ROOT, RESULTS_ROOT = args.data_root, args.results_root
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = _load()
    plot_capacity(data, args.output_dir / "capacity_fade.png")
    plot_qv(data, args.output_dir / "rpt_qv.png")
    plot_pulse(data, args.output_dir / "pulse_resistance.png")
    plot_qv_delta(data, args.output_dir / "rpt_qv_delta.png")
    plot_pulse_delta(data, args.output_dir / "pulse_resistance_delta.png")
    plot_residuals(args.output_dir / "residuals.png")
    plot_posterior_marginals(args.output_dir / "posterior_marginals.png")
    print(json.dumps({"event": "comparison_figures_written", "output": str(args.output_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
