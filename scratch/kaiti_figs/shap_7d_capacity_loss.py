#!/usr/bin/env python
"""Compute and plot 7D TreeSHAP for simulated interval capacity loss."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import shap
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from shap_physical import _load_7d  # noqa: E402
sys.path.insert(0, str(Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from plot_shap_beeswarm_nature import load_origin_panels  # noqa: E402


OUT = ROOT / "results" / "parameter_shap"
STEM = "shap_beeswarm_11d_7d_capacity"
PARAMETER_LABELS = {
    "sei_lithium_diffusivity": r"$D_{\mathrm{Li,SEI}}$",
    "inner_outer_sei_partial_molar_volume": r"$\bar{V}_{\mathrm{SEI}}$",
    "dead_lithium_decay_constant": r"$\gamma_{\mathrm{dead,Li}}$",
    "plating_rate_constant": r"$k_{\mathrm{plate}}$",
    "positive_lam_rate": r"$k_{\mathrm{LAM,pos}}$",
    "negative_lam_rate": r"$k_{\mathrm{LAM,neg}}$",
    "negative_cracking_rate_factor": r"$k_{\mathrm{crack,neg}}$",
}


def _parameter_percentiles(values: np.ndarray) -> np.ndarray:
    if len(values) <= 1:
        return np.full(len(values), 0.5, dtype=float)
    return (rankdata(values, method="average") - 1.0) / (len(values) - 1.0)


def _beeswarm_offsets(values: np.ndarray, percentiles: np.ndarray,
                      x_limit: float, bin_count: int) -> np.ndarray:
    edges = np.linspace(-x_limit, x_limit, bin_count + 1)
    bins = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, bin_count - 1)
    counts = np.bincount(bins, minlength=bin_count)
    peak = max(1, int(counts.max()))
    offsets = np.zeros(len(values), dtype=float)
    for bin_id in np.flatnonzero(counts):
        selected = np.flatnonzero(bins == bin_id)
        selected = selected[np.argsort(percentiles[selected], kind="stable")]
        spread = 0.36 * math.sqrt(len(selected) / peak)
        if len(selected) > 1:
            offsets[selected] = np.linspace(-spread, spread, len(selected))
    return offsets


def _bold_mathtext(label: str) -> str:
    expression = label.strip("$")
    if r"\boldsymbol{" in expression or r"\mathbf{" in expression:
        return label
    bold_prefixes = (
        (r"\bar{V}", r"\bar{\mathbf{V}}"),
        (r"\varepsilon", r"\boldsymbol{\varepsilon}"),
        (r"\theta", r"\boldsymbol{\theta}"),
        (r"\gamma", r"\boldsymbol{\gamma}"),
        (r"\sigma", r"\boldsymbol{\sigma}"),
        ("D", r"\mathbf{D}"),
        ("R", r"\mathbf{R}"),
        ("k", r"\mathbf{k}"),
        ("V", r"\mathbf{V}"),
    )
    for prefix, replacement in bold_prefixes:
        if expression.startswith(prefix):
            return f"${replacement}{expression[len(prefix):]}$"
    raise ValueError(f"cannot bold parameter label {label!r}")


def _register_fonts() -> tuple[str, str]:
    from matplotlib import font_manager

    match = subprocess.run(
        ["fc-match", "-f", "%{family}", "Arial"],
        check=True, capture_output=True, text=True,
    ).stdout.strip().split(",", 1)[0]
    latin = "Arial" if match.lower().startswith("arial") else "Liberation Sans"
    for style in ("Regular", "Bold", "Italic", "Bold Italic"):
        path = subprocess.run(
            ["fc-match", "-f", "%{file}", f"{latin}:style={style}"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        if not path or not Path(path).is_file():
            raise RuntimeError(f"{latin} {style} font is unavailable")
        font_manager.fontManager.addfont(path)

    cjk_path = subprocess.run(
        ["fc-match", "-f", "%{file}", "Noto Sans CJK SC:style=Bold"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if not cjk_path or not Path(cjk_path).is_file():
        raise RuntimeError("Noto Sans CJK bold font is unavailable")
    font_manager.fontManager.addfont(cjk_path)
    cjk = font_manager.FontProperties(fname=cjk_path).get_name()
    return latin, cjk


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot(panel11: dict, summary7: list[dict], metadata: dict) -> None:
    figure_paths = [OUT / f"{STEM}.{suffix}" for suffix in ("png", "pdf", "tiff", "svg")]
    if any(path.exists() for path in figure_paths):
        raise FileExistsError("refusing to overwrite existing requested SHAP figure outputs")

    latin, cjk = _register_fonts()
    mpl.rcParams.update({
        "font.family": latin,
        "font.sans-serif": [latin, "Nimbus Sans", "DejaVu Sans"],
        "font.size": 20,
        "axes.labelsize": 22,
        "axes.titlesize": 22,
        "axes.linewidth": 3,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
        "xtick.major.size": 6,
        "ytick.major.size": 0,
        "xtick.major.width": 2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "custom",
        "mathtext.rm": latin,
        "mathtext.it": f"{latin}:italic",
        "mathtext.bf": f"{latin}:bold",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })

    width_mm = 435.0
    height_mm = 210.0
    panel_mm = 150.0
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), constrained_layout=False)
    axes = [
        fig.add_axes([46.0 / width_mm, 35.0 / height_mm,
                      panel_mm / width_mm, panel_mm / height_mm]),
        fig.add_axes([236.0 / width_mm, 35.0 / height_mm,
                      panel_mm / width_mm, panel_mm / height_mm]),
    ]
    cbar_gap = 18.0
    cbar_width = 8.0
    cax = fig.add_axes([(236.0 + panel_mm + cbar_gap) / width_mm,
                        35.0 / height_mm, cbar_width / width_mm,
                        panel_mm / height_mm])

    cmap = plt.get_cmap("coolwarm")
    norm = Normalize(vmin=0.0, vmax=1.0)
    panel_specs = (
        (axes[0], "11D", panel11["n"], panel11["x_limit_mAh"], panel11["summary"],
         panel11["grouped"], "对模拟容量的 SHAP 贡献（mAh）", 2.0, 0.48),
        (axes[1], "7D", 376, metadata["x_limit_mAh"], summary7, None,
         "对容量损失的 SHAP 贡献（mAh）", 22.0, 0.72),
    )
    for ax, domain, sample_count, x_limit, panel_summary, grouped, xlabel, point_size, alpha in panel_specs:
        ax.axvline(0.0, color="#646464", linewidth=0.65, zorder=0)
        for order, row in enumerate(panel_summary):
            if domain == "11D":
                group = grouped[row["parameter_name"]]
                values = group["shap_mAh"]
                percentiles = group["parameter_percentile"]
                y = group["y_position"]
            else:
                values = np.asarray(row["shap_values_mAh"], dtype=float)
                percentiles = np.asarray(row["parameter_percentiles"], dtype=float)
                offsets = _beeswarm_offsets(
                    values, percentiles, x_limit,
                    bin_count=min(80, max(30, int(math.sqrt(len(values))))),
                )
                y = order + offsets
            ax.scatter(values, y, c=percentiles, cmap=cmap, norm=norm,
                       s=point_size, alpha=alpha, linewidths=0,
                       rasterized=True, zorder=2)
        labels = [
            _bold_mathtext(row["parameter_mathtext"] if "parameter_mathtext" in row
                           else PARAMETER_LABELS[row["parameter_name"]])
            for row in panel_summary
        ]
        ax.set_yticks(np.arange(len(labels)))
        ax.set_yticklabels(labels, fontweight="bold", fontsize=20)
        ax.invert_yaxis()
        ax.set_xlim(-x_limit, x_limit)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
        ax.set_xlabel(xlabel, labelpad=9, fontsize=22,
                      fontweight="bold", fontfamily=cjk)
        ax.tick_params(axis="y", length=0, pad=8, labelsize=20, width=2,
                       top=False, right=False, labeltop=False, labelright=False)
        ax.tick_params(axis="x", direction="out", pad=7, labelsize=20, width=2,
                       top=False, right=False, labeltop=False, labelright=False)
        for tick in ax.get_xticklabels():
            tick.set_fontweight("bold")
        title = f"{domain} parameter set (n = {sample_count:,})"
        if domain == "7D":
            title = f"{domain} capacity-loss SHAP (n = {sample_count:,})"
        ax.set_title(title, pad=14, fontsize=22, fontweight="bold")
        for spine in ax.spines.values():
            spine.set_color("#333333")
            spine.set_linewidth(3)

    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[0, 1])
    colorbar.ax.set_yticklabels(["Low", "High"], fontsize=16, fontweight="bold")
    colorbar.ax.tick_params(labelsize=16, length=4, width=1.5, pad=5,
                            left=False, right=False)
    colorbar.outline.set_linewidth(2)
    fig.text(0.5, 0.035,
             "X-ranges are independent. 7D capacity loss = start capacity − simulated endpoint capacity. Colors show parameter percentiles.",
             ha="center", va="center", fontsize=11, color="#444444")

    alignment = require_matplotlib_panel_alignment(
        fig, axes=axes, panel_ids=["11D", "7D"], row_groups=[["11D", "7D"]],
        column_groups=[], json_out=OUT / f"{STEM}.alignment.json",
        overlay_svg=OUT / f"{STEM}.alignment.svg", tolerance_pt=1.5,
        gutter_tolerance_pt=1.5, require_panel_labels=False, strict=True,
    )
    if alignment.get("verdict") != "PASS":
        raise RuntimeError("11D/7D panels failed alignment audit")

    fig.savefig(OUT / f"{STEM}.svg")
    fig.savefig(OUT / f"{STEM}.pdf", dpi=600)
    fig.savefig(OUT / f"{STEM}.png", dpi=600)
    fig.savefig(OUT / f"{STEM}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    metadata["font_requested_latin"] = "Arial"
    metadata["font_used_latin"] = latin
    metadata["font_used_cjk"] = cjk
    metadata["figure_stem"] = STEM
    metadata["figure_size_mm"] = [width_mm, height_mm]
    metadata["plot_area_mm"] = [panel_mm, panel_mm]
    metadata["axis_line_width_pt"] = 3
    metadata["tick_label_size_pt"] = 20
    metadata["axis_label_size_pt"] = 22
    metadata["title_size_pt"] = 22
    metadata["top_right_spines_visible"] = True
    metadata["top_right_ticks_visible"] = False
    metadata["cbar_gap_mm"] = cbar_gap
    metadata["marker_area_pt2"] = {"11D": 2, "7D": 22}
    metadata["figure_scope"] = "11D capacity response; 7D interval capacity loss"
    metadata["x_axis_label_11D"] = "对模拟容量的 SHAP 贡献（mAh）"
    metadata["x_axis_label_7D"] = "对容量损失的 SHAP 贡献（mAh）"
    metadata["alignment_verdict"] = alignment.get("verdict")
    metadata["inset"] = False
    metadata["panel_letters"] = False
    (OUT / f"{STEM}.geometry.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUT / "shap_7d_capacity_loss_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = _load_7d()
    feature_names = data["feature_names"]
    start_index = feature_names.index("start_capacity_ah")
    start_capacity = data["x"][:, start_index]
    endpoint_capacity = data["y"][:, 0]
    capacity_loss = start_capacity - endpoint_capacity
    if not np.isfinite(capacity_loss).all():
        raise ValueError("non-finite simulated capacity loss")

    train = data["train_mask"]
    test = data["eval_mask"]
    model = RandomForestRegressor(**data["surrogate_parameters"])
    model.fit(data["x"][train], capacity_loss[train])
    predicted_loss = model.predict(data["x"][test])
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    shap_all = np.asarray(explainer.shap_values(data["x"][test]), dtype=np.float64)
    expected = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    if shap_all.shape != (int(test.sum()), data["x"].shape[1]):
        raise ValueError(f"unexpected TreeSHAP shape {shap_all.shape}")
    additivity_error = float(np.max(np.abs(shap_all.sum(axis=1) + expected - predicted_loss)))
    if additivity_error > 1e-9:
        raise ValueError(f"capacity-loss TreeSHAP additivity error is {additivity_error}")

    test_metadata = data["metadata"]
    parameter_names = data["parameter_names"]
    parameter_values = data["x"][test, :len(parameter_names)]
    parameter_percentiles = np.column_stack([
        _parameter_percentiles(parameter_values[:, index])
        for index in range(len(parameter_names))
    ])
    parameter_shap_ah = shap_all[:, :len(parameter_names)]
    parameter_shap_mAh = parameter_shap_ah * 1000.0
    summary = []
    for index, name in enumerate(parameter_names):
        summary.append({
            "parameter_name": name,
            "parameter_mathtext": PARAMETER_LABELS[name],
            "parameter_rank": 0,
            "mean_abs_shap_mAh": float(np.mean(np.abs(parameter_shap_mAh[:, index]))),
            "mean_shap_mAh": float(np.mean(parameter_shap_mAh[:, index])),
            "shap_q05_mAh": float(np.quantile(parameter_shap_mAh[:, index], 0.05)),
            "shap_q95_mAh": float(np.quantile(parameter_shap_mAh[:, index], 0.95)),
            "shap_values_mAh": parameter_shap_mAh[:, index].tolist(),
            "parameter_percentiles": parameter_percentiles[:, index].tolist(),
        })
    summary.sort(key=lambda row: row["mean_abs_shap_mAh"], reverse=True)
    for rank, row in enumerate(summary, start=1):
        row["parameter_rank"] = rank

    sample_rows = []
    for row_index, metadata in enumerate(test_metadata):
        for parameter_index, name in enumerate(parameter_names):
            sample_rows.append({
                "panel": "b",
                "dataset": "7D",
                **metadata,
                "parameter_name_en": name,
                "parameter_mathtext": PARAMETER_LABELS[name],
                "parameter_value_log10": float(parameter_values[row_index, parameter_index]),
                "parameter_percentile": float(parameter_percentiles[row_index, parameter_index]),
                "start_capacity_ah": float(start_capacity[test][row_index]),
                "simulated_endpoint_capacity_ah": float(endpoint_capacity[test][row_index]),
                "simulated_capacity_loss_ah": float(capacity_loss[test][row_index]),
                "predicted_capacity_loss_ah": float(predicted_loss[row_index]),
                "base_value_capacity_loss_ah": expected,
                "shap_value_loss_ah": float(parameter_shap_ah[row_index, parameter_index]),
                "shap_value_loss_mAh": float(parameter_shap_mAh[row_index, parameter_index]),
                "mean_abs_shap_loss_mAh": float(summary[
                    next(i for i, entry in enumerate(summary) if entry["parameter_name"] == name)
                ]["mean_abs_shap_mAh"]),
                "parameter_rank": next(
                    entry["parameter_rank"] for entry in summary if entry["parameter_name"] == name
                ),
            })
    loss_limit = float(np.max(np.abs(parameter_shap_mAh)) * 1.04)
    sample_position_by_id = {
        int(meta["sample_id"]): position for position, meta in enumerate(test_metadata)
    }
    beeswarm_y_by_parameter = {}
    for row in summary:
        positions = np.asarray(row["shap_values_mAh"], dtype=float)
        percentiles = np.asarray(row["parameter_percentiles"], dtype=float)
        offsets = _beeswarm_offsets(
            positions, percentiles, loss_limit,
            bin_count=min(80, max(30, int(math.sqrt(len(positions))))),
        )
        beeswarm_y_by_parameter[row["parameter_name"]] = row["parameter_rank"] - 1 + offsets
    for row in sample_rows:
        row["beeswarm_y"] = float(
            beeswarm_y_by_parameter[row["parameter_name_en"]][
                sample_position_by_id[int(row["sample_id"])]
            ]
        )
        row["panel_x_limit_mAh"] = loss_limit
    _write_csv(OUT / "shap_7d_capacity_loss_samples_origin.csv", sample_rows)
    summary_rows = [{key: value for key, value in row.items()
                     if key not in ("shap_values_mAh", "parameter_percentiles")}
                    for row in summary]
    _write_csv(OUT / "shap_7d_capacity_loss_summary_origin.csv", summary_rows)

    panel11 = load_origin_panels(OUT / "shap_beeswarm_capacity_origin.csv")[0]

    metadata = {
        "domain": "7D",
        "target": "start_capacity_ah - simulated_end_capacity_ah",
        "target_unit": "Ah",
        "shap_output_unit": "mAh",
        "parameter_coordinate": "registered log10 coordinates",
        "split": "development cells for fitting; independent test cells for SHAP",
        "training_rows": int(train.sum()),
        "test_rows": int(test.sum()),
        "test_cells": int(len({item["cell_id"] for item in test_metadata})),
        "parameter_names": parameter_names,
        "feature_names": data["feature_names"],
        "model": data["surrogate_parameters"],
        "feature_perturbation": "tree_path_dependent",
        "shap_version": shap.__version__,
        "test_capacity_loss_r2": float(r2_score(capacity_loss[test], predicted_loss)),
        "test_capacity_loss_mae_ah": float(mean_absolute_error(capacity_loss[test], predicted_loss)),
        "shap_max_additivity_error_ah": additivity_error,
        "x_limit_mAh": loss_limit,
        "parameter_truth_available": False,
        "target_interpretation": "simulation-derived interval capacity loss, not measured physical parameter truth",
    }
    _plot(panel11, summary, metadata)
    print(json.dumps({key: value for key, value in metadata.items()
                      if key not in ("feature_names", "parameter_names", "model")},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
