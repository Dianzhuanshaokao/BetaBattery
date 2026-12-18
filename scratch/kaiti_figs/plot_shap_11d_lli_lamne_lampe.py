#!/usr/bin/env python
"""Plot 11D capacity and 7D degradation-mode SHAP beeswarms as a 2x2 grid."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "parameter_shap"
QA = ROOT / "scratch" / "kaiti_figs" / "parameter_shap_qa"
FIGURE_STEM = "shap_11d_lli_lam_ne_lam_pe_composite"
SKILL_SCRIPTS = Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
sys.path.insert(0, str(SKILL_SCRIPTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from plot_shap_beeswarm_nature import (  # noqa: E402
    DISPLAY,
    _beeswarm_offsets,
    _bold_parameter_mathtext,
    _read_rows,
    _register_latin_sans_faces,
    _register_noto_cjk_bold,
    load_origin_panels,
)


GRID_GAP_MM = 36.0
PANEL_MM = 150.0
PAGE_WIDTH_MM = 448.0
PAGE_HEIGHT_MM = 392.0
PANEL_LEFT_MM = (46.0, 232.0)
PANEL_BOTTOM_MM = (35.0, 221.0)
COLORBAR_GAP_MM = 18.0
COLORBAR_WIDTH_MM = 8.0
CMAP = "coolwarm"
MODE_ORDER = ("LLI", "LAM_NE", "LAM_PE")
PARAMETER_ORDER = (
    "sei_lithium_diffusivity",
    "inner_outer_sei_partial_molar_volume",
    "negative_lam_rate",
    "dead_lithium_decay_constant",
    "positive_lam_rate",
    "negative_cracking_rate_factor",
    "plating_rate_constant",
)
LABELS = {
    "capacity_11D": "模拟容量贡献（mAh）",
    "LLI": "LLI 增量贡献（μmol Li）",
    "LAM_NE": "LAM_NE 锂损失贡献（μmol Li）",
    "LAM_PE": "LAM_PE 锂损失贡献（pmol Li）",
}
TITLES = {
    "capacity_11D": "11D 参数：模拟容量响应（n = 4,975）",
    "LLI": "7D 参数：LLI 增量（n = 376）",
    "LAM_NE": "7D 参数：LAM_NE 相关锂损失（n = 376）",
    "LAM_PE": "7D 参数：LAM_PE 相关锂损失（n = 376）",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _mode_beeswarm(rows: list[dict[str, str]], parameter_order: list[str]) -> tuple[list[dict], float]:
    if {row["output_name"] for row in rows} != set(MODE_ORDER):
        raise ValueError("mode SHAP table must contain LLI, LAM_NE and LAM_PE")
    all_panels = []
    for mode in MODE_ORDER:
        selected = [row for row in rows if row["output_name"] == mode]
        by_parameter: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in selected:
            by_parameter[row["parameter_name_en"]].append(row)
        if set(by_parameter) != set(parameter_order):
            raise ValueError(f"unexpected parameter set in {mode}: {sorted(by_parameter)}")
        counts = {name: len(values) for name, values in by_parameter.items()}
        if set(counts.values()) != {376}:
            raise ValueError(f"unexpected test-row counts in {mode}: {counts}")
        limits = {float(row["panel_x_limit_display"]) for row in selected}
        units = {row["display_unit"] for row in selected}
        if len(limits) != 1 or len(units) != 1:
            raise ValueError(f"inconsistent display scale or unit in {mode}")

        output_rows = []
        x_limit = limits.pop()
        for order, parameter_name in enumerate(parameter_order):
            group = sorted(by_parameter[parameter_name], key=lambda row: int(row["sample_id"]))
            values = np.asarray([float(row["shap_value_display"]) for row in group])
            percentiles = np.asarray([float(row["parameter_percentile"]) for row in group])
            offsets = _beeswarm_offsets(
                values, percentiles, x_limit,
                bin_count=min(80, max(30, int(math.sqrt(len(group))))),
            )
            for index, row in enumerate(group):
                output_rows.append({
                    "response": mode,
                    "parameter_name_en": parameter_name,
                    "parameter_mathtext": DISPLAY["7D"][parameter_name][0],
                    "cell_id": row["cell_id"],
                    "sample_id": row["sample_id"],
                    "start_rpt_cycle": row["start_rpt_cycle"],
                    "end_rpt_cycle": row["end_rpt_cycle"],
                    "split": row["split"],
                    "parameter_value_log10": row["parameter_value_log10"],
                    "parameter_percentile": percentiles[index],
                    "target_value_mol": row["target_value_mol"],
                    "target_value_display": row["target_value_display"],
                    "display_unit": row["display_unit"],
                    "shap_value_mol": row["shap_value_mol"],
                    "shap_value_display": values[index],
                    "beeswarm_y": order + offsets[index],
                    "parameter_rank_shared": order + 1,
                    "panel_x_limit_display": x_limit,
                    "pore_volume_scope": row["pore_volume_scope"],
                })
        all_panels.extend(output_rows)
    return all_panels, len(MODE_ORDER)


def _figure(axes_data: dict[str, dict], mode_rows: list[dict]) -> dict:
    QA.mkdir(parents=True, exist_ok=True)
    OUTPUTS = [
        OUT / f"{FIGURE_STEM}.png",
        OUT / f"{FIGURE_STEM}.tiff",
        QA / f"{FIGURE_STEM}.pdf",
        QA / f"{FIGURE_STEM}.svg",
        QA / f"{FIGURE_STEM}.alignment.json",
        QA / f"{FIGURE_STEM}.alignment.svg",
        QA / f"{FIGURE_STEM}.geometry.json",
    ]
    existing = [path for path in OUTPUTS if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite composite outputs: " + ", ".join(map(str, existing)))

    latin = _register_latin_sans_faces()
    cjk = _register_noto_cjk_bold()
    mpl.rcParams.update({
        "font.family": latin,
        "font.sans-serif": [latin, "DejaVu Sans"],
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
    fig = plt.figure(figsize=(PAGE_WIDTH_MM / 25.4, PAGE_HEIGHT_MM / 25.4), constrained_layout=False)
    axes = {}
    for name, left, bottom in (
        ("capacity_11D", PANEL_LEFT_MM[0], PANEL_BOTTOM_MM[1]),
        ("LLI", PANEL_LEFT_MM[1], PANEL_BOTTOM_MM[1]),
        ("LAM_NE", PANEL_LEFT_MM[0], PANEL_BOTTOM_MM[0]),
        ("LAM_PE", PANEL_LEFT_MM[1], PANEL_BOTTOM_MM[0]),
    ):
        axes[name] = fig.add_axes([
            left / PAGE_WIDTH_MM, bottom / PAGE_HEIGHT_MM,
            PANEL_MM / PAGE_WIDTH_MM, PANEL_MM / PAGE_HEIGHT_MM,
        ])
    colorbar_x = PANEL_LEFT_MM[1] + PANEL_MM + COLORBAR_GAP_MM
    cax = fig.add_axes([
        colorbar_x / PAGE_WIDTH_MM, PANEL_BOTTOM_MM[0] / PAGE_HEIGHT_MM,
        COLORBAR_WIDTH_MM / PAGE_WIDTH_MM,
        (2 * PANEL_MM + GRID_GAP_MM) / PAGE_HEIGHT_MM,
    ])
    norm = Normalize(vmin=0.0, vmax=1.0)
    cmap = plt.get_cmap(CMAP)
    panel_specs = []

    panel11 = axes_data["11D"]
    for summary in panel11["summary"]:
        name = summary["parameter_name"]
        group = panel11["grouped"][name]
        panel_specs.append((
            axes["capacity_11D"], "capacity_11D", summary["parameter_mathtext"],
            summary["parameter_rank"] - 1, group["shap_mAh"],
            group["parameter_percentile"], group["y_position"],
            2.0, 0.48, panel11["x_limit_mAh"],
        ))
    for response in MODE_ORDER:
        response_rows = [row for row in mode_rows if row["response"] == response]
        for row in response_rows:
            panel_specs.append((
                axes[response], response, row["parameter_mathtext"],
                int(row["parameter_rank_shared"]) - 1,
                float(row["shap_value_display"]),
                float(row["parameter_percentile"]), float(row["beeswarm_y"]),
                22.0, 0.72, float(row["panel_x_limit_display"]),
            ))

    for panel in ("capacity_11D", *MODE_ORDER):
        ax = axes[panel]
        x_limit = next(item[9] for item in panel_specs if item[1] == panel)
        ax.axvline(0.0, color="#646464", linewidth=0.65, zorder=0)
        group_items = [item for item in panel_specs if item[1] == panel]
        for item in group_items:
            _ax, _panel, _label, _rank, x, percentile, y, size, alpha, _limit = item
            ax.scatter(x, y, c=[percentile], cmap=cmap, norm=norm, s=size,
                       alpha=alpha, linewidths=0, rasterized=True, zorder=2)
        label_by_rank = {item[3]: item[2] for item in group_items}
        positions = sorted(label_by_rank)
        ax.set_yticks(positions)
        ax.set_yticklabels([_bold_parameter_mathtext(label_by_rank[pos]) for pos in positions],
                           fontweight="bold", fontsize=20)
        ax.invert_yaxis()
        ax.set_xlim(-x_limit, x_limit)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
        ax.set_xlabel(LABELS[panel], labelpad=9, fontsize=22, fontweight="bold", fontfamily=cjk)
        ax.tick_params(axis="y", length=0, pad=8, labelsize=20, width=2,
                       top=False, right=False, labeltop=False, labelright=False)
        ax.tick_params(axis="x", direction="out", pad=7, labelsize=20, width=2,
                       top=False, right=False, labeltop=False, labelright=False)
        for tick in ax.get_xticklabels():
            tick.set_fontweight("bold")
        ax.set_title(TITLES[panel], pad=14, fontsize=22,
                     fontweight="bold", fontfamily=cjk)
        for spine in ax.spines.values():
            spine.set_color("#333333")
            spine.set_linewidth(3)

    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[0.0, 1.0])
    cbar.ax.set_yticklabels(["低", "高"], fontsize=16,
                            fontweight="bold", fontfamily=cjk)
    cbar.ax.tick_params(labelsize=16, length=4, width=1.5, pad=5, left=False, right=False)
    cbar.set_label("参数值百分位", fontsize=16, fontweight="bold", labelpad=12, fontfamily=cjk)
    cbar.outline.set_linewidth(2)

    alignment = require_matplotlib_panel_alignment(
        fig,
        axes=[axes["capacity_11D"], axes["LLI"], axes["LAM_NE"], axes["LAM_PE"]],
        panel_ids=["11D", "LLI", "LAM_NE", "LAM_PE"],
        row_groups=[["11D", "LLI"], ["LAM_NE", "LAM_PE"]],
        column_groups=[["11D", "LAM_NE"], ["LLI", "LAM_PE"]],
        json_out=QA / f"{FIGURE_STEM}.alignment.json",
        overlay_svg=QA / f"{FIGURE_STEM}.alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=False,
        strict=True,
    )
    if alignment.get("verdict") != "PASS":
        raise RuntimeError("composite plot areas failed alignment")
    page_w, page_h = fig.get_size_inches()
    geometry = {
        "figure_stem": FIGURE_STEM,
        "page_size_mm": [page_w * 25.4, page_h * 25.4],
        "plot_area_mm": [PANEL_MM, PANEL_MM],
        "horizontal_subplot_gap_mm": GRID_GAP_MM,
        "vertical_subplot_gap_mm": GRID_GAP_MM,
        "requested_latin_font": "Arial",
        "latin_font_used": latin,
        "cjk_font_used": cjk,
        "top_right_spines_visible": True,
        "top_right_ticks_visible": False,
        "axis_line_width_pt": 3,
        "tick_label_size_pt": 20,
        "axis_label_size_pt": 22,
        "panel_title_size_pt": 22,
        "panel_letters": False,
        "colorbar_gap_mm": COLORBAR_GAP_MM,
        "colorbar_units": "within-feature parameter percentile",
        "panel_x_ranges": {panel: list(axes[panel].get_xlim()) for panel in axes},
        "alignment_verdict": alignment.get("verdict"),
        "seven_d_parameter_order": list(PARAMETER_ORDER),
        "inset": False,
    }
    (QA / f"{FIGURE_STEM}.geometry.json").write_text(
        json.dumps(geometry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    fig.savefig(OUT / f"{FIGURE_STEM}.png", dpi=600)
    fig.savefig(OUT / f"{FIGURE_STEM}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(QA / f"{FIGURE_STEM}.pdf", dpi=600)
    fig.savefig(QA / f"{FIGURE_STEM}.svg")
    plt.close(fig)
    return geometry


def main() -> None:
    qa_readme = QA / "README.md"
    if not qa_readme.exists():
        raise FileNotFoundError(f"create figure QA directory with README first: {qa_readme}")
    origin_path = OUT / "shap_beeswarm_capacity_origin.csv"
    panel11, _panel7_capacity = load_origin_panels(origin_path)
    if panel11["domain"] != "11D":
        raise ValueError("expected 11D saved capacity response panel")
    mode_rows = _read_csv(OUT / "shap_7d_degradation_modes_samples_origin.csv")
    if len(mode_rows) != 3 * 376 * 7:
        raise ValueError(f"unexpected 7D degradation-mode sample count {len(mode_rows)}")
    mode_panels, _ = _mode_beeswarm(mode_rows, PARAMETER_ORDER)
    figure_rows = []
    old_11d = [row for row in _read_csv(origin_path) if row["dataset"] == "11D"]
    for row in old_11d:
        figure_rows.append({
            "panel": "capacity_11D",
            "response": "simulated_capacity",
            "dataset": "11D",
            "evaluation_split": row["evaluation_split"],
            "sample_id": row["sample_id"],
            "cell_id": "",
            "parameter_name_en": row["parameter_name_en"],
            "parameter_mathtext": row["parameter_mathtext"],
            "parameter_value": row["parameter_value"],
            "parameter_percentile": row["parameter_value_percentile"],
            "target_unit": "mAh",
            "shap_value": row["shap_value_mAh"],
            "beeswarm_y": row["beeswarm_y"],
            "parameter_rank_shared": row["parameter_rank"],
            "panel_x_limit": row["panel_x_limit_mAh"],
        })
    for row in mode_panels:
        figure_rows.append({
            "panel": row["response"],
            "response": row["response"],
            "dataset": "7D",
            "evaluation_split": row["split"],
            "sample_id": row["sample_id"],
            "cell_id": row["cell_id"],
            "parameter_name_en": row["parameter_name_en"],
            "parameter_mathtext": row["parameter_mathtext"],
            "parameter_value": row["parameter_value_log10"],
            "parameter_percentile": row["parameter_percentile"],
            "target_unit": row["display_unit"],
            "shap_value": row["shap_value_display"],
            "beeswarm_y": row["beeswarm_y"],
            "parameter_rank_shared": row["parameter_rank_shared"],
            "panel_x_limit": row["panel_x_limit_display"],
        })
    if not (OUT / f"{FIGURE_STEM}_origin.csv").exists():
        with (OUT / f"{FIGURE_STEM}_origin.csv").open("x", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(figure_rows[0]))
            writer.writeheader()
            writer.writerows(figure_rows)
    _figure({"11D": panel11}, mode_panels)


if __name__ == "__main__":
    main()
