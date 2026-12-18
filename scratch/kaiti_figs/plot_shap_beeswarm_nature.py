#!/usr/bin/env python
"""Make an aligned 1x2 capacity SHAP beeswarm from saved SHAP samples."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[2]
SKILL_SCRIPTS = Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402


OUT = ROOT / "results" / "parameter_shap"
FIGURE_STEM = "shap_beeswarm_11d_7d_capacity"
LOW_COLOR = "#3775BA"
HIGH_COLOR = "#B64342"
CMAP = "coolwarm"

# tuple: mathtext label, concise English/Origin label, input coordinate scale.
DISPLAY = {
    "11D": {
        "D_s_n [m2/s]": (r"$D_{s,n}$", "D_s,n", "log10"),
        "D_s_p [m2/s]": (r"$D_{s,p}$", "D_s,p", "log10"),
        "k_n [(A/m2)(mol/m3)^(-1.5)]": (r"$k_n$", "k_n", "log10"),
        "k_p [(A/m2)(mol/m3)^(-1.5)]": (r"$k_p$", "k_p", "log10"),
        "D_e": (r"$D_e$", "D_e", "linear"),
        "sigma_e": (r"$\sigma_e$", "sigma_e", "linear"),
        "R_f [ohm*m^2]": (r"$R_f$", "R_f", "log10"),
        "eps_s_n": (r"$\varepsilon_{s,n}$", "eps_s,n", "linear"),
        "eps_s_p": (r"$\varepsilon_{s,p}$", "eps_s,p", "linear"),
        "theta_n_init": (r"$\theta_{n,\mathrm{init}}$", "theta_n,init", "linear"),
        "theta_p_init": (r"$\theta_{p,\mathrm{init}}$", "theta_p,init", "linear"),
    },
    "7D": {
        "sei_lithium_diffusivity": (r"$D_{\mathrm{Li,SEI}}$", "D_Li,SEI", "log10"),
        "inner_outer_sei_partial_molar_volume": (r"$\bar{V}_{\mathrm{SEI}}$", "Vbar_SEI", "log10"),
        "dead_lithium_decay_constant": (r"$\gamma_{\mathrm{dead,Li}}$", "gamma_dead,Li", "log10"),
        "plating_rate_constant": (r"$k_{\mathrm{plate}}$", "k_plate", "log10"),
        "positive_lam_rate": (r"$k_{\mathrm{LAM,pos}}$", "k_LAM,pos", "log10"),
        "negative_lam_rate": (r"$k_{\mathrm{LAM,neg}}$", "k_LAM,neg", "log10"),
        "negative_cracking_rate_factor": (r"$k_{\mathrm{crack,neg}}$", "k_crack,neg", "log10"),
    },
}


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _parameter_percentiles(values: np.ndarray) -> np.ndarray:
    if len(values) <= 1:
        return np.full(len(values), 0.5, dtype=float)
    return (rankdata(values, method="average") - 1.0) / (len(values) - 1.0)


def _beeswarm_offsets(values: np.ndarray, percentiles: np.ndarray,
                      x_limit: float, bin_count: int = 80) -> np.ndarray:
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


def load_panel(domain: str) -> dict:
    path = ROOT / "results" / domain / "parameter_shap" / "capacity_shap_samples.csv"
    rows = _read_rows(path)
    expected_split = "validation" if domain == "11D" else "test"
    if not rows or {row["split"] for row in rows} != {expected_split}:
        raise ValueError(f"unexpected {domain} SHAP evaluation split")
    names = sorted({row["parameter_name"] for row in rows})
    if set(names) != set(DISPLAY[domain]):
        raise ValueError(f"unexpected {domain} parameters: {names}")
    n_per_parameter = {name: sum(row["parameter_name"] == name for row in rows) for name in names}
    if len(set(n_per_parameter.values())) != 1:
        raise ValueError(f"unequal sample counts per parameter in {domain}: {n_per_parameter}")

    grouped: dict[str, dict[str, np.ndarray]] = {}
    summary = []
    for name in names:
        group = [row for row in rows if row["parameter_name"] == name]
        feature = np.asarray([float(row["parameter_value"]) for row in group], dtype=float)
        shap_values_ah = np.asarray([float(row["shap_value_ah"]) for row in group], dtype=float)
        if not np.isfinite(feature).all() or not np.isfinite(shap_values_ah).all():
            raise ValueError(f"non-finite values in {domain}/{name}")
        percentile = _parameter_percentiles(feature)
        shap_mAh = shap_values_ah * 1000.0
        mean_abs = float(np.mean(np.abs(shap_mAh)))
        summary.append({
            "parameter_name": name,
            "parameter_mathtext": DISPLAY[domain][name][0],
            "parameter_label_origin": DISPLAY[domain][name][1],
            "parameter_coordinate_scale": DISPLAY[domain][name][2],
            "n": len(group),
            "mean_abs_shap_mAh": mean_abs,
            "mean_shap_mAh": float(np.mean(shap_mAh)),
            "shap_q05_mAh": float(np.quantile(shap_mAh, 0.05)),
            "shap_q95_mAh": float(np.quantile(shap_mAh, 0.95)),
        })
        grouped[name] = {
            "sample_id": np.asarray([row["sample_id"] for row in group], dtype=int),
            "split": np.asarray([row["split"] for row in group], dtype=object),
            "parameter_value": feature,
            "parameter_percentile": percentile,
            "shap_mAh": shap_mAh,
            "y_position": np.zeros(len(group), dtype=float),
        }
    summary.sort(key=lambda row: row["mean_abs_shap_mAh"], reverse=True)
    all_values = np.concatenate([grouped[name]["shap_mAh"] for name in names])
    x_limit = float(np.max(np.abs(all_values)) * 1.04)
    if not np.isfinite(x_limit) or x_limit <= 0:
        raise ValueError(f"invalid SHAP range in {domain}")
    for order, row in enumerate(summary):
        name = row["parameter_name"]
        group = grouped[name]
        base_y = float(order)
        group["y_position"] = base_y + _beeswarm_offsets(
            group["shap_mAh"], group["parameter_percentile"], x_limit,
            bin_count=min(80, max(30, int(math.sqrt(row["n"])))))
        row["parameter_rank"] = order + 1
        row["panel_y"] = base_y
    return {
        "domain": domain,
        "n": len(rows) // len(names),
        "split": expected_split,
        "x_limit_mAh": x_limit,
        "summary": summary,
        "grouped": grouped,
    }


def load_origin_panels(path: Path) -> list[dict]:
    """Rebuild the plotted panels from the saved, unit-annotated Origin table."""
    rows = _read_rows(path)
    expected = {
        "11D": {"panel": "a", "split": "validation", "n": 4975},
        "7D": {"panel": "b", "split": "test", "n": 376},
    }
    output = []
    for domain, contract in expected.items():
        domain_rows = [row for row in rows if row["dataset"] == domain]
        if not domain_rows or {row["panel"] for row in domain_rows} != {contract["panel"]}:
            raise ValueError(f"saved Origin table has no unique {domain} panel mapping")
        if {row["evaluation_split"] for row in domain_rows} != {contract["split"]}:
            raise ValueError(f"unexpected {domain} evaluation split in Origin table")
        names = {row["parameter_name_en"] for row in domain_rows}
        if names != set(DISPLAY[domain]):
            raise ValueError(f"unexpected {domain} parameter set in Origin table: {sorted(names)}")
        counts = {name: sum(row["parameter_name_en"] == name for row in domain_rows) for name in names}
        if set(counts.values()) != {contract["n"]}:
            raise ValueError(f"unequal or unexpected sample counts in {domain}: {counts}")
        limits = {float(row["panel_x_limit_mAh"]) for row in domain_rows}
        if len(limits) != 1:
            raise ValueError(f"inconsistent saved x limits in {domain}")

        summary = []
        grouped = {}
        for name in names:
            group_rows = [row for row in domain_rows if row["parameter_name_en"] == name]
            group_rows.sort(key=lambda row: int(row["sample_id"]))
            first = group_rows[0]
            summary.append({
                "parameter_name": name,
                "parameter_mathtext": first["parameter_mathtext"],
                "parameter_label_origin": first["parameter_label_origin"],
                "parameter_coordinate_scale": first["parameter_coordinate_scale"],
                "n": len(group_rows),
                "mean_abs_shap_mAh": float(first["mean_abs_shap_mAh"]),
                "parameter_rank": int(first["parameter_rank"]),
                "panel_y": float(int(first["parameter_rank"]) - 1),
            })
            grouped[name] = {
                "sample_id": np.asarray([int(row["sample_id"]) for row in group_rows], dtype=int),
                "split": np.asarray([row["evaluation_split"] for row in group_rows], dtype=object),
                "parameter_value": np.asarray([float(row["parameter_value"]) for row in group_rows]),
                "parameter_percentile": np.asarray([float(row["parameter_value_percentile"]) for row in group_rows]),
                "shap_mAh": np.asarray([float(row["shap_value_mAh"]) for row in group_rows]),
                "y_position": np.asarray([float(row["beeswarm_y"]) for row in group_rows]),
            }
        summary.sort(key=lambda row: row["parameter_rank"])
        output.append({
            "domain": domain,
            "n": contract["n"],
            "split": contract["split"],
            "x_limit_mAh": limits.pop(),
            "summary": summary,
            "grouped": grouped,
        })
    return output


def write_origin_files(panels: list[dict]) -> None:
    origin_rows = []
    summary_rows = []
    panel_letters = {"11D": "a", "7D": "b"}
    for panel in panels:
        domain = panel["domain"]
        for summary in panel["summary"]:
            summary_rows.append({
                "panel": panel_letters[domain],
                "dataset": domain,
                **summary,
                "x_limit_mAh": panel["x_limit_mAh"],
                "split": panel["split"],
            })
            group = panel["grouped"][summary["parameter_name"]]
            for index in range(panel["n"]):
                origin_rows.append({
                    "panel": panel_letters[domain],
                    "dataset": domain,
                    "evaluation_split": str(group["split"][index]),
                    "sample_id": int(group["sample_id"][index]),
                    "parameter_name_en": summary["parameter_name"],
                    "parameter_label_origin": summary["parameter_label_origin"],
                    "parameter_mathtext": summary["parameter_mathtext"],
                    "parameter_coordinate_scale": summary["parameter_coordinate_scale"],
                    "parameter_value": float(group["parameter_value"][index]),
                    "parameter_value_percentile": float(group["parameter_percentile"][index]),
                    "shap_value_ah": float(group["shap_mAh"][index] / 1000.0),
                    "shap_value_mAh": float(group["shap_mAh"][index]),
                    "mean_abs_shap_mAh": summary["mean_abs_shap_mAh"],
                    "parameter_rank": summary["parameter_rank"],
                    "beeswarm_y": float(group["y_position"][index]),
                    "panel_x_limit_mAh": panel["x_limit_mAh"],
                })
    target = OUT / "shap_beeswarm_capacity_origin.csv"
    summary_target = OUT / "shap_beeswarm_capacity_summary_origin.csv"
    if target.exists() or summary_target.exists():
        raise FileExistsError("refusing to overwrite existing Origin CSV")
    with target.open("x", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(origin_rows[0]))
        writer.writeheader()
        writer.writerows(origin_rows)
    with summary_target.open("x", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)


def _register_latin_sans_faces() -> str:
    """Use Arial if installed; otherwise register its metric-compatible fallback."""
    from matplotlib import font_manager

    requested_family = subprocess.run(
        ["fc-match", "-f", "%{family}", "Arial"],
        check=True, capture_output=True, text=True,
    ).stdout.strip().split(",", 1)[0]
    family = "Arial" if requested_family.lower().startswith("arial") else "Liberation Sans"
    for style in ("Regular", "Bold", "Italic", "Bold Italic"):
        path = subprocess.run(
            ["fc-match", "-f", "%{file}", f"{family}:style={style}"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        if not path or not Path(path).is_file():
            raise RuntimeError(f"{family} {style} font face is unavailable")
        font_manager.fontManager.addfont(path)
    return family


def _register_noto_cjk_bold() -> str:
    """Register the requested bold Chinese face for the capacity axis label."""
    from matplotlib import font_manager

    path = subprocess.run(
        ["fc-match", "-f", "%{file}", "Noto Sans CJK SC:style=Bold"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if not path or not Path(path).is_file():
        raise RuntimeError("Noto Sans CJK SC Bold is unavailable")
    font_manager.fontManager.addfont(path)
    return font_manager.FontProperties(fname=path).get_name()


def _bold_parameter_mathtext(label: str) -> str:
    """Bold parameter symbols explicitly; Text.fontweight does not bold math glyphs."""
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
    for prefix, bold_prefix in bold_prefixes:
        if expression.startswith(prefix):
            return f"${bold_prefix}{expression[len(prefix):]}$"
    raise ValueError(f"cannot bold parameter mathtext: {label}")


def render(panels: list[dict]) -> None:
    if any((OUT / f"{FIGURE_STEM}.{ext}").exists() for ext in ("pdf", "png", "tiff", "alignment.json")):
        raise FileExistsError(f"refusing to overwrite figure bundle in {OUT}")

    latin_family = _register_latin_sans_faces()
    cjk_bold_family = _register_noto_cjk_bold()
    mpl.rcParams.update({
        "font.family": latin_family,
        "font.sans-serif": [latin_family, "Nimbus Sans", "DejaVu Sans"],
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
        "ytick.major.width": 2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "custom",
        "mathtext.rm": latin_family,
        "mathtext.it": f"{latin_family}:italic",
        "mathtext.bf": f"{latin_family}:bold",
        "mathtext.sf": latin_family,
        "mathtext.cal": f"{latin_family}:italic",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })

    # Origin's "3" page-margin setting is interpreted as 3% of the page.
    # Each plotting panel is exactly 150 x 150 mm; extra width holds labels and colorbar.
    width_mm = 435.0
    height_mm = 210.0
    panel_mm = 150.0
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), constrained_layout=False)
    panel_bottom_mm = 35.0
    ax11 = fig.add_axes([46.0 / width_mm, panel_bottom_mm / height_mm,
                         panel_mm / width_mm, panel_mm / height_mm])
    ax7 = fig.add_axes([236.0 / width_mm, panel_bottom_mm / height_mm,
                        panel_mm / width_mm, panel_mm / height_mm])
    colorbar_gap_mm = 18.0
    colorbar_width_mm = 8.0
    cbar_x_mm = 236.0 + panel_mm + colorbar_gap_mm
    cax = fig.add_axes([cbar_x_mm / width_mm, panel_bottom_mm / height_mm,
                        colorbar_width_mm / width_mm, panel_mm / height_mm])
    axes = [ax11, ax7]
    panel_by_domain = {panel["domain"]: panel for panel in panels}
    shared_norm = Normalize(vmin=0.0, vmax=1.0)
    cmap = plt.get_cmap("coolwarm")

    point_sizes = {"11D": 2.0, "7D": 22.0}
    point_alpha = {"11D": 0.48, "7D": 0.72}
    for ax, domain in ((ax11, "11D"), (ax7, "7D")):
        panel = panel_by_domain[domain]
        ax.axvline(0.0, color="#646464", linewidth=0.65, zorder=0)
        for summary in panel["summary"]:
            group = panel["grouped"][summary["parameter_name"]]
            ax.scatter(
                group["shap_mAh"], group["y_position"],
                c=group["parameter_percentile"], cmap=cmap, norm=shared_norm,
                s=point_sizes[domain], alpha=point_alpha[domain],
                linewidths=0, rasterized=True, zorder=2,
            )
        labels = [_bold_parameter_mathtext(row["parameter_mathtext"])
                  for row in panel["summary"]]
        ax.set_yticks(np.arange(len(labels)))
        ax.set_yticklabels(labels, fontweight="bold", fontsize=20)
        ax.invert_yaxis()
        ax.set_xlim(-panel["x_limit_mAh"], panel["x_limit_mAh"])
        ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
        ax.set_xlabel("对模拟容量的 SHAP 贡献（mAh）", labelpad=9, fontsize=22,
                      fontweight="bold", fontfamily=cjk_bold_family)
        ax.tick_params(axis="y", length=0, pad=8, labelsize=20, width=2,
                       top=False, right=False, labeltop=False, labelright=False)
        ax.tick_params(axis="x", direction="out", pad=7, labelsize=20, width=2,
                       top=False, right=False, labeltop=False, labelright=False)
        for tick_label in ax.get_xticklabels():
            tick_label.set_fontweight("bold")
        ax.set_title(f"{domain} parameter set (n = {panel['n']:,})", loc="center",
                     pad=14, fontsize=22, fontweight="bold")
        for spine in ("bottom", "left", "top", "right"):
            ax.spines[spine].set_color("#333333")
            ax.spines[spine].set_linewidth(3)

    # The five lower-magnitude 7D effects are otherwise compressed next to zero
    # by the two SEI parameters. This inset keeps a linear mAh scale and repeats
    # only ranks 3–7, while the main 7D axis retains the full physical range.
    panel7 = panel_by_domain["7D"]
    zoom_rows = panel7["summary"][2:]
    zoom_values = np.concatenate([
        panel7["grouped"][row["parameter_name"]]["shap_mAh"] for row in zoom_rows
    ])
    zoom_limit = math.ceil(float(np.max(np.abs(zoom_values))) * 1.10 / 0.05) * 0.05
    ax_zoom = ax7.inset_axes([0.40, 0.10, 0.57, 0.55], facecolor="white", zorder=5)
    ax_zoom.axvline(0.0, color="#646464", linewidth=1.1, zorder=0)
    for summary in zoom_rows:
        group = panel7["grouped"][summary["parameter_name"]]
        ax_zoom.scatter(
            group["shap_mAh"], group["y_position"],
            c=group["parameter_percentile"], cmap=cmap, norm=shared_norm,
            s=22.0, alpha=0.72, linewidths=0, rasterized=True, zorder=2,
        )
    zoom_labels = [_bold_parameter_mathtext(row["parameter_mathtext"]) for row in zoom_rows]
    zoom_y = [row["panel_y"] for row in zoom_rows]
    ax_zoom.set_yticks(zoom_y)
    ax_zoom.set_yticklabels(zoom_labels, fontsize=20, fontweight="bold")
    ax_zoom.set_ylim(max(zoom_y) + 0.8, min(zoom_y) - 1.2)
    ax_zoom.set_xlim(-zoom_limit, zoom_limit)
    ax_zoom.set_xticks([-0.5, 0.0, 0.5])
    ax_zoom.text(0.5, 0.97, f"Ranks 3–7 expanded (±{zoom_limit:g} mAh)",
                 transform=ax_zoom.transAxes, ha="center", va="top",
                 fontsize=14, fontweight="bold")
    ax_zoom.tick_params(axis="both", labelsize=20, width=2, pad=3,
                        top=False, right=False, labeltop=False, labelright=False)
    for tick_label in ax_zoom.get_xticklabels() + ax_zoom.get_yticklabels():
        tick_label.set_fontweight("bold")
    for spine in ax_zoom.spines.values():
        spine.set_color("#555555")
        spine.set_linewidth(3)

    mappable = ScalarMappable(norm=shared_norm, cmap=cmap)
    mappable.set_array(np.array([0.0, 1.0]))
    cbar = fig.colorbar(mappable, cax=cax, ticks=[0.0, 1.0])
    cbar.ax.set_yticklabels(["Low", "High"], fontsize=16, fontweight="bold")
    cbar.ax.tick_params(labelsize=16, length=4, width=1.5, pad=5,
                        left=False, right=False)
    cbar.outline.set_linewidth(2)
    fig.text(0.5, 0.035,
             "Panel x-ranges are independent; inset expands 7D ranks 3–7 in mAh. Color: within-feature percentile.",
             ha="center", va="center", fontsize=12, color="#444444")

    alignment = require_matplotlib_panel_alignment(
        fig,
        axes=axes,
        panel_ids=["11D", "7D"],
        row_groups=[["11D", "7D"]],
        column_groups=[],
        json_out=OUT / f"{FIGURE_STEM}.alignment.json",
        overlay_svg=ROOT / "scratch" / "kaiti_figs" / f"{FIGURE_STEM}.alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=False,
        strict=True,
    )
    boxes = [ax.get_position().bounds for ax in axes]
    width_diff_pt = abs(boxes[0][2] - boxes[1][2]) * fig.get_figwidth() * 72
    height_diff_pt = abs(boxes[0][3] - boxes[1][3]) * fig.get_figheight() * 72
    if width_diff_pt > 1.5 or height_diff_pt > 1.5:
        raise RuntimeError(f"panel plot-area dimensions differ by {width_diff_pt:.3f}x{height_diff_pt:.3f} pt")
    page_width_mm = fig.get_figwidth() * 25.4
    page_height_mm = fig.get_figheight() * 25.4
    with (OUT / f"{FIGURE_STEM}.geometry.json").open("x", encoding="utf-8") as handle:
        json.dump({"page_size_mm": [page_width_mm, page_height_mm],
                   "plot_area_width_mm": boxes[0][2] * page_width_mm,
                   "plot_area_height_mm": boxes[0][3] * page_height_mm,
                   "requested_latin_font": "Arial",
                   "latin_font_used": latin_family,
                   "cjk_bold_font_used": cjk_bold_family,
                   "panel_plot_area_mm": [panel_mm, panel_mm],
                   "page_margin_assumption": "3% of page",
                   "axis_line_width_pt": 3,
                   "tick_label_size_pt": 20,
                   "axis_label_size_pt": 22,
                   "title_size_pt": 22,
                   "top_right_spines_visible": True,
                   "top_right_ticks_visible": False,
                   "colorbar_gap_mm": colorbar_gap_mm,
                   "scatter_size_pt2": point_sizes,
                   "panel_letter_tags": False,
                   "plot_area_width_difference_pt": width_diff_pt,
                   "plot_area_height_difference_pt": height_diff_pt,
                   "alignment_verdict": alignment.get("verdict")}, handle, indent=2)
        handle.write("\n")
    fig.savefig(OUT / f"{FIGURE_STEM}.pdf", dpi=600)
    fig.savefig(OUT / f"{FIGURE_STEM}.png", dpi=600)
    fig.savefig(OUT / f"{FIGURE_STEM}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("saved 1x2 capacity SHAP figure", flush=True)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true",
                        help="reuse the existing sample-level Origin table and only redraw figures")
    parser.add_argument("--origin-csv", type=Path,
                        default=OUT / "shap_beeswarm_capacity_origin.csv",
                        help="saved sample-level Origin table for --plot-only")
    args = parser.parse_args()
    outputs = ([
        OUT / "shap_beeswarm_capacity_origin.csv",
        OUT / "shap_beeswarm_capacity_summary_origin.csv",
    ] if not args.plot_only else []) + [
        OUT / f"{FIGURE_STEM}.pdf",
        OUT / f"{FIGURE_STEM}.png",
        OUT / f"{FIGURE_STEM}.tiff",
        OUT / f"{FIGURE_STEM}.alignment.json",
        OUT / f"{FIGURE_STEM}.geometry.json",
        ROOT / "scratch" / "kaiti_figs" / f"{FIGURE_STEM}.alignment.svg",
    ]
    existing = [path for path in outputs if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite: " + ", ".join(path.as_posix() for path in existing))
    if args.plot_only:
        panels = load_origin_panels(args.origin_csv)
    else:
        panels = [load_panel("11D"), load_panel("7D")]
        write_origin_files(panels)
    render(panels)
    print(json.dumps({"origin_rows": sum(panel["n"] * len(panel["summary"]) for panel in panels),
                      "origin_summary_rows": sum(len(panel["summary"]) for panel in panels),
                      "panels": {panel["domain"]: {"n": panel["n"], "x_limit_mAh": panel["x_limit_mAh"]}
                                 for panel in panels}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
