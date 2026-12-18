#!/usr/bin/env python
"""Plot 2x2 cross-cell MSCC dual-closed-loop accuracy and condition OOD drift figure.

Reads pre-extracted Origin CSV tables in ``results/mscc-engine-visualization/``
(from ``48002`` and ``48174-48177`` + 36 ``endpoint_shared_native`` endpoints)
and renders a publication-grade 2x2 figure matching ``scratch/kaiti_figs/``
geometry (15x15 cm aligned plot areas, 3 pt spines, 20 pt bold ticks, 22 pt
titles/labels, editable PDF/SVG text, 600 DPI PNG/TIFF) plus full QA audits.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "mscc-engine-visualization"
QA_DIR = Path(__file__).resolve().parent / "qa"
FIGURE_STEM = "mscc_closed_loop_accuracy_ood"
SKILL_SCRIPTS = Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
        "mathtext.fontset": "dejavusans",
    }
)


PANEL_MM = 150.0
LEFT_MARGIN_MM = 44.0
RIGHT_MARGIN_MM = 22.0
H_GAP_MM = 46.0
BOTTOM_MARGIN_MM = 34.0
TOP_MARGIN_MM = 24.0
V_GAP_MM = 44.0

PAGE_WIDTH_MM = LEFT_MARGIN_MM + PANEL_MM + H_GAP_MM + PANEL_MM + RIGHT_MARGIN_MM  # 412.0 mm
PAGE_HEIGHT_MM = BOTTOM_MARGIN_MM + PANEL_MM + V_GAP_MM + PANEL_MM + TOP_MARGIN_MM  # 402.0 mm
MM_TO_IN = 1.0 / 25.4


RUN_META = {
    "cell_8_rpt200_pm50": {
        "color": "#0F4C81",
        "marker": "s",
        "size": 170,
        "zorder": 6,
    },
    "cell_20_start100": {
        "color": "#1B8A6B",
        "marker": "o",
        "size": 150,
        "zorder": 5,
    },
    "cell_20_start200": {
        "color": "#D97706",
        "marker": "^",
        "size": 170,
        "zorder": 5,
    },
    "cell_20_start300": {
        "color": "#7C3AED",
        "marker": "D",
        "size": 135,
        "zorder": 5,
    },
    "cell_20_start400": {
        "color": "#C0392B",
        "marker": "v",
        "size": 170,
        "zorder": 5,
    },
}


def _register_fonts() -> tuple[str, str]:
    latin = "Arial"
    for style in ("Regular", "Bold", "Italic", "Bold Italic"):
        path = subprocess.run(
            ["fc-match", "-f", "%{file}", f"{latin}:style={style}"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if path and Path(path).is_file():
            font_manager.fontManager.addfont(path)

    cjk_mpl_name = "Noto Sans CJK JP"
    for style in ("Regular", "Bold"):
        path = subprocess.run(
            ["fc-match", "-f", "%{file}", f"Noto Sans CJK SC:style={style}"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if path and Path(path).is_file():
            font_manager.fontManager.addfont(path)
            cjk_mpl_name = font_manager.FontProperties(fname=path).get_name()
    return latin, cjk_mpl_name


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _style_axis(ax: plt.Axes, *, latin: str, cjk: str, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, pad=14, fontsize=22, fontweight="bold", fontfamily=cjk, color="#111827")
    ax.set_xlabel(xlabel, labelpad=10, fontsize=22, fontweight="bold", fontfamily=cjk, color="#111827")
    ax.set_ylabel(ylabel, labelpad=10, fontsize=22, fontweight="bold", fontfamily=cjk, color="#111827")
    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=7,
        width=2.2,
        pad=8,
        labelsize=20,
        top=False,
        right=False,
        labeltop=False,
        labelright=False,
        colors="#111827",
    )
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontfamily(latin)
        tick.set_fontweight("bold")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#222222")
        spine.set_linewidth(3.0)


def _draw_figure() -> dict:
    latin, cjk = _register_fonts()
    mpl.rcParams["font.sans-serif"] = [cjk, latin, "Liberation Sans", "DejaVu Sans"]

    iv_rows = _read_csv(OUT_DIR / "mscc_closed_loop_intervals_origin.csv")
    man_rows = _read_csv(OUT_DIR / "mscc_endpoint_manifold_origin.csv")
    viz_sum = json.loads((OUT_DIR / "mscc_closed_loop_viz_summary.json").read_text(encoding="utf-8"))

    by_run: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in iv_rows:
        by_run[r["run_id"]].append(r)
    for rid in by_run:
        by_run[rid].sort(key=lambda r: int(r["end_rpt_cycle"]))

    mdh_rows = [r for r in man_rows if r["series_kind"] == "mdh_training_manifold"]
    traj_rows = [r for r in man_rows if r["series_kind"] == "closed_loop_trajectory"]
    traj_by_run: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in traj_rows:
        traj_by_run[r["run_id"]].append(r)
    for rid in traj_by_run:
        traj_by_run[rid].sort(key=lambda r: int(r["rpt_cycle"]))

    fig = plt.figure(figsize=(PAGE_WIDTH_MM * MM_TO_IN, PAGE_HEIGHT_MM * MM_TO_IN), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    pw = PANEL_MM / PAGE_WIDTH_MM
    ph = PANEL_MM / PAGE_HEIGHT_MM
    x_cols = [
        LEFT_MARGIN_MM / PAGE_WIDTH_MM,
        (LEFT_MARGIN_MM + PANEL_MM + H_GAP_MM) / PAGE_WIDTH_MM,
    ]
    y_rows = [
        (BOTTOM_MARGIN_MM + PANEL_MM + V_GAP_MM) / PAGE_HEIGHT_MM,  # top row
        BOTTOM_MARGIN_MM / PAGE_HEIGHT_MM,  # bottom row
    ]

    ax_a = fig.add_axes([x_cols[0], y_rows[0], pw, ph])
    ax_b = fig.add_axes([x_cols[1], y_rows[0], pw, ph])
    ax_c = fig.add_axes([x_cols[0], y_rows[1], pw, ph])
    ax_d = fig.add_axes([x_cols[1], y_rows[1], pw, ph])

    # ------------------------------------------------------------------
    # Panel a: Endpoint Capacity Error vs 0.1C Q-V Voltage RMSE
    # ------------------------------------------------------------------
    ax_a.axvspan(0.0, 30.0, color="#ECFDF5", alpha=0.65, zorder=0)
    ax_a.axvline(30.0, color="#6B7280", linestyle="-.", linewidth=1.6, zorder=1)
    ax_a.axhline(0.0, color="#374151", linestyle="--", linewidth=1.8, zorder=1)

    for rid, rows in by_run.items():
        meta = RUN_META[rid]
        xs = [float(r["qv_rmse_mv"]) for r in rows]
        ys = [float(r["delta_q_mah"]) for r in rows]
        ax_a.plot(xs, ys, color=meta["color"], linewidth=2.5, alpha=0.88, zorder=meta["zorder"] - 1)
        for r, x, y in zip(rows, xs, ys):
            is_cold_or_fb = r["init_11d_source"] == "snapshot_0p1c"
            mfc = "#FFFFFF" if is_cold_or_fb else meta["color"]
            ax_a.scatter(
                [x],
                [y],
                s=meta["size"],
                marker=meta["marker"],
                facecolor=mfc,
                edgecolor=meta["color"],
                linewidths=2.4,
                zorder=meta["zorder"],
            )

    ax_a.text(
        15.0,
        233.0,
        "30 mV 域",
        fontsize=14.2,
        fontweight="bold",
        fontfamily=cjk,
        color="#047857",
        ha="center",
        va="top",
    )
    ax_a.annotate(
        "cell_8 锚点\n−4.4 mAh\n11.2 mV",
        xy=(11.23, -4.42),
        xytext=(2.5, 18.0),
        fontsize=14.2,
        fontfamily=cjk,
        fontweight="bold",
        color="#0F4C81",
        arrowprops={"arrowstyle": "->", "color": "#0F4C81", "lw": 1.6},
        zorder=7,
    )
    ax_a.annotate(
        "RPT400 (−13.7 mAh, 43.4 mV)",
        xy=(43.40, -13.70),
        xytext=(33.0, -39.0),
        fontsize=14.2,
        fontfamily=cjk,
        fontweight="bold",
        color="#0F4C81",
        arrowprops={"arrowstyle": "->", "color": "#0F4C81", "lw": 1.6},
        zorder=7,
    )
    ax_a.annotate(
        "Mode A 首切态 (+205.3 mAh)",
        xy=(27.38, 205.30),
        xytext=(34.5, 221.0),
        fontsize=14.5,
        fontfamily=cjk,
        fontweight="bold",
        color="#1B8A6B",
        arrowprops={"arrowstyle": "->", "color": "#1B8A6B", "lw": 1.6},
        zorder=7,
    )
    ax_a.annotate(
        "s100@400\n(+18.5 mAh)",
        xy=(77.21, 18.50),
        xytext=(88.0, 82.0),
        ha="right",
        fontsize=14.2,
        fontfamily=cjk,
        fontweight="bold",
        color="#1B8A6B",
        arrowprops={"arrowstyle": "->", "color": "#1B8A6B", "lw": 1.6},
        zorder=7,
    )

    legend_handles_a = [
        Line2D([0], [0], color="#0F4C81", lw=2.5, marker="s", markersize=9, mfc="#0F4C81", label="cell_8 p2d_anchor"),
        Line2D([0], [0], color="#1B8A6B", lw=2.5, marker="o", markersize=9, mfc="#1B8A6B", label="cell_20 RPT100起"),
        Line2D([0], [0], color="#D97706", lw=2.5, marker="^", markersize=9, mfc="#D97706", label="cell_20 RPT200起"),
        Line2D([0], [0], color="#7C3AED", lw=2.5, marker="D", markersize=8.5, mfc="#7C3AED", label="cell_20 RPT300起"),
        Line2D([0], [0], color="#C0392B", lw=2.5, marker="v", markersize=9, mfc="#FFFFFF", mew=2.2, label="cell_20 RPT400起"),
        Line2D([0], [0], color="#374151", lw=0, marker="o", markersize=9, mfc="#FFFFFF", mec="#374151", mew=2.2, label="空心: Mode B 冷启动"),
    ]
    ax_a.legend(
        handles=legend_handles_a,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.85),
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        framealpha=0.96,
        prop={"family": cjk, "size": 14.0, "weight": "bold"},
        borderpad=0.45,
        labelspacing=0.35,
    )

    ax_a.set_xlim(0.0, 90.0)
    ax_a.set_ylim(-52.0, 245.0)
    ax_a.xaxis.set_major_locator(mticker.MultipleLocator(20))
    ax_a.yaxis.set_major_locator(mticker.MultipleLocator(50))
    _style_axis(
        ax_a,
        latin=latin,
        cjk=cjk,
        title="双闭环终点容量偏差与 Q-V 误差",
        xlabel="终点 0.1C Q-V RMSE (mV)",
        ylabel="容量偏差 ΔQ = Twin − Ref (mAh)",
    )

    # ------------------------------------------------------------------
    # Panel b: Track A SEI-2D Diffusivity Posterior Convergence
    # ------------------------------------------------------------------
    prior_mu = float(viz_sum["prior_sei_diffusivity_mean_log10"])
    prior_sd = float(viz_sum["prior_sei_diffusivity_std_log10"])
    anchor_target_sei = float(viz_sum["cell8_anchor_target_sei_log10"][0])

    ax_b.axhspan(prior_mu - prior_sd, prior_mu + prior_sd, color="#E5E7EB", alpha=0.55, zorder=0)
    ax_b.axhline(prior_mu, color="#6B7280", linestyle=":", linewidth=1.8, zorder=1)
    ax_b.axhline(anchor_target_sei, color="#0F4C81", linestyle="--", linewidth=2.0, zorder=1)

    ax_b.errorbar(
        [100.0],
        [prior_mu],
        yerr=[prior_sd],
        fmt="P",
        markersize=12,
        color="#4B5563",
        ecolor="#4B5563",
        elinewidth=2.5,
        capsize=6,
        capthick=2.2,
        zorder=4,
    )
    ax_b.text(118.0, -18.58, "7D先验\n-18.33±0.62", fontsize=14.2, fontweight="bold", fontfamily=cjk, color="#374151", va="center")

    dodge_map = {
        "cell_8_rpt200_pm50": 0.0,
        "cell_20_start100": -12.0,
        "cell_20_start200": -4.0,
        "cell_20_start300": +4.0,
        "cell_20_start400": +12.0,
    }
    for rid, rows in by_run.items():
        meta = RUN_META[rid]
        dx = dodge_map[rid]
        xs = [float(r["end_rpt_cycle"]) + dx for r in rows]
        ys = [float(r["sei_d_mean_log10"]) for r in rows]
        es = [float(r["sei_d_std_log10"]) for r in rows]
        ax_b.errorbar(
            xs,
            ys,
            yerr=es,
            fmt=meta["marker"],
            color=meta["color"],
            ecolor=meta["color"],
            linewidth=2.4,
            markersize=9.5,
            elinewidth=2.2,
            capsize=5,
            capthick=2.0,
            zorder=meta["zorder"],
        )

    ax_b.text(
        135.0,
        anchor_target_sei + 0.055,
        "cell_8 锚点基准 (-17.65)",
        fontsize=14.5,
        fontweight="bold",
        fontfamily=cjk,
        color="#0F4C81",
        va="bottom",
    )
    ax_b.annotate(
        "cell_20 四起点同化收敛\n(-17.20~-17.17, ESS≤31.8)",
        xy=(388.0, -17.18),
        xytext=(155.0, -16.92),
        fontsize=14.2,
        fontfamily=cjk,
        fontweight="bold",
        color="#111827",
        arrowprops={"arrowstyle": "->", "color": "#374151", "lw": 1.6},
        zorder=7,
    )
    ax_b.annotate(
        "ESS 1.3→8.8\nstd缩至 55%",
        xy=(400.0, -18.126),
        xytext=(460.0, -18.82),
        fontsize=14.2,
        fontfamily=cjk,
        fontweight="bold",
        color="#0F4C81",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": "#0F4C81", "lw": 1.6},
        zorder=7,
    )

    ax_b.set_xlim(65.0, 545.0)
    ax_b.set_ylim(-19.16, -16.68)
    ax_b.set_xticks([100, 200, 300, 400, 500])
    ax_b.set_xticklabels(["Prior", "200", "300", "400", "500"])
    ax_b.yaxis.set_major_locator(mticker.MultipleLocator(0.5))
    _style_axis(
        ax_b,
        latin=latin,
        cjk=cjk,
        title="Track A 粒子滤波 SEI-2D 收敛",
        xlabel="同化终点 RPT 周期",
        ylabel=r"$\log_{10} D_{\mathrm{Li,SEI}}\ (\mathrm{m^2\,s^{-1}})$",
    )
    for tick in ax_b.get_xticklabels():
        tick.set_fontfamily(latin)
        tick.set_fontweight("bold")

    # ------------------------------------------------------------------
    # Panel c: Cumulative Throughput Drift vs 11D Acceptance Rate
    # ------------------------------------------------------------------
    tp_min = float(viz_sum["mdh_throughput_min_ah"])
    tp_max = float(viz_sum["mdh_throughput_max_ah"])
    ax_c.axvspan(tp_min, tp_max, color="#E2E8F0", alpha=0.85, zorder=0)
    ax_c.axvline(float(viz_sum["training_throughput_mean_ah"]), color="#475569", linestyle="--", linewidth=1.7, zorder=1)
    ax_c.axvspan(510.0, tp_min, color="#FEF3C7", alpha=0.45, zorder=0)

    for rid, rows in traj_by_run.items():
        meta = RUN_META[rid]
        valid_rows = [r for r in rows if r["proposal_valid_fraction"] != ""]
        if not valid_rows:
            continue
        xs = [float(r["throughput_ah"]) for r in valid_rows]
        ys = [float(r["proposal_valid_fraction"]) for r in valid_rows]
        ax_c.plot(xs, ys, color=meta["color"], linewidth=2.6, zorder=meta["zorder"] - 1)
        for r, x, y in zip(valid_rows, xs, ys):
            ax_c.scatter(
                [x],
                [y],
                s=meta["size"],
                marker=meta["marker"],
                facecolor=meta["color"],
                edgecolor="#FFFFFF",
                linewidths=1.4,
                zorder=meta["zorder"],
            )

    ax_c.annotate(
        "M/D/H 36端\n[617, 659] Ah\n(±1σ=9.4)",
        xy=(641.0, 0.57),
        xytext=(715.0, 0.535),
        fontsize=14.2,
        fontfamily=cjk,
        fontweight="bold",
        color="#334155",
        ha="left",
        va="bottom",
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.6},
        zorder=7,
    )
    ax_c.annotate(
        "Mode B 重置\n(567~585 Ah\n-6.0~-7.8σ)",
        xy=(578.0, 0.935),
        xytext=(720.0, 0.72),
        fontsize=14.2,
        fontfamily=cjk,
        fontweight="bold",
        color="#B45309",
        arrowprops={"arrowstyle": "->", "color": "#B45309", "lw": 1.6},
        zorder=7,
    )
    ax_c.annotate(
        "cell_8@400\n1872.4 Ah (+131.2σ)\n有效率 0.575",
        xy=(1872.4, 0.575),
        xytext=(1240.0, 0.54),
        fontsize=14.2,
        fontfamily=cjk,
        fontweight="bold",
        color="#0F4C81",
        arrowprops={"arrowstyle": "->", "color": "#0F4C81", "lw": 1.7},
        zorder=7,
    )
    ax_c.text(
        1965.0,
        1.015,
        "RPT500 无条件相位\n4/4 安全回退 snapshot_0p1c",
        fontsize=14.0,
        fontfamily=cjk,
        fontweight="bold",
        color="#C0392B",
        ha="right",
        va="top",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#FDF2F2", "edgecolor": "#C0392B", "lw": 1.2},
    )

    ax_c.set_xlim(450.0, 2030.0)
    ax_c.set_ylim(0.50, 1.045)
    ax_c.xaxis.set_major_locator(mticker.MultipleLocator(400))
    ax_c.yaxis.set_major_locator(mticker.MultipleLocator(0.1))
    _style_axis(
        ax_c,
        latin=latin,
        cjk=cjk,
        title="吞吐量漂移与 11D 先验提案通过率",
        xlabel="原生检查点累计吞吐量 (Ah)",
        ylabel="11D 提案盒有效率",
    )

    # ------------------------------------------------------------------
    # Panel d: 188D SVD-1 vs SVD-2 Condition Manifold Shift
    # ------------------------------------------------------------------
    mdh_s1 = np.asarray([float(r["svd1"]) for r in mdh_rows])
    mdh_s2 = np.asarray([float(r["svd2"]) for r in mdh_rows])
    rect = Rectangle(
        (float(mdh_s1.min()), float(mdh_s2.min())),
        float(mdh_s1.max() - mdh_s1.min()),
        float(mdh_s2.max() - mdh_s2.min()),
        facecolor="#E2E8F0",
        edgecolor="#475569",
        linestyle="--",
        linewidth=1.6,
        alpha=0.55,
        zorder=1,
    )
    ax_d.add_patch(rect)
    ax_d.scatter(
        mdh_s1,
        mdh_s2,
        s=55,
        facecolor="#94A3B8",
        edgecolor="#475569",
        linewidths=0.9,
        alpha=0.85,
        zorder=2,
    )

    for rid, rows in traj_by_run.items():
        meta = RUN_META[rid]
        xs = [float(r["svd1"]) for r in rows]
        ys = [float(r["svd2"]) for r in rows]
        ax_d.plot(xs, ys, color=meta["color"], linewidth=2.6, zorder=meta["zorder"] - 1)
        ax_d.scatter(
            xs,
            ys,
            s=meta["size"],
            marker=meta["marker"],
            facecolor=meta["color"],
            edgecolor="#FFFFFF",
            linewidths=1.4,
            zorder=meta["zorder"],
        )

    ax_d.annotate(
        "M/D/H 原生训练域\n[-2.4..2.2, -1.7..2.2]",
        xy=(0.0, 2.2),
        xytext=(-4.4, 8.2),
        fontsize=14.2,
        fontfamily=cjk,
        fontweight="bold",
        color="#334155",
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.6},
        zorder=7,
    )
    ax_d.annotate(
        "Mode B 首段偏移\n(-1.1..-3.2σ)",
        xy=(-1.9, -2.65),
        xytext=(4.8, -3.8),
        fontsize=14.2,
        fontfamily=cjk,
        fontweight="bold",
        color="#B45309",
        arrowprops={"arrowstyle": "->", "color": "#B45309", "lw": 1.6},
        zorder=7,
    )
    ax_d.annotate(
        "cell_8@400 (19.6, 13.8)",
        xy=(19.61, 13.80),
        xytext=(2.8, 13.5),
        fontsize=14.5,
        fontfamily=cjk,
        fontweight="bold",
        color="#0F4C81",
        arrowprops={"arrowstyle": "->", "color": "#0F4C81", "lw": 1.6},
        zorder=7,
    )
    ax_d.text(
        11.0,
        1.5,
        "多段滚动后\nSVD1 偏离 +11~+20σ",
        fontsize=14.2,
        fontfamily=cjk,
        fontweight="bold",
        color="#1B8A6B",
        ha="left",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#ECFDF5", "edgecolor": "#1B8A6B", "lw": 1.1},
    )

    ax_d.set_xlim(-5.2, 22.5)
    ax_d.set_ylim(-4.8, 16.5)
    ax_d.xaxis.set_major_locator(mticker.MultipleLocator(5))
    ax_d.yaxis.set_major_locator(mticker.MultipleLocator(4))
    _style_axis(
        ax_d,
        latin=latin,
        cjk=cjk,
        title="188D 条件 SVD 隐空间分布外迁移",
        xlabel="SVD 第一白化主分量 (SVD1, σ)",
        ylabel="SVD 第二白化主分量 (SVD2, σ)",
    )

    # ------------------------------------------------------------------
    # Multi-panel Alignment Gate + Export Bundle + Full Audits
    # ------------------------------------------------------------------
    QA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    alignment = require_matplotlib_panel_alignment(
        fig,
        axes=[ax_a, ax_b, ax_c, ax_d],
        panel_ids=["a", "b", "c", "d"],
        row_groups=[["a", "b"], ["c", "d"]],
        column_groups=[["a", "c"], ["b", "d"]],
        json_out=QA_DIR / f"{FIGURE_STEM}.alignment.json",
        overlay_svg=QA_DIR / f"{FIGURE_STEM}.alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=False,
        strict=True,
    )
    if alignment.get("verdict") != "PASS":
        raise RuntimeError(f"Panel alignment failed: {alignment}")

    png_path = OUT_DIR / f"{FIGURE_STEM}.png"
    tiff_path = OUT_DIR / f"{FIGURE_STEM}.tiff"
    pdf_path = OUT_DIR / f"{FIGURE_STEM}.pdf"
    svg_path = OUT_DIR / f"{FIGURE_STEM}.svg"

    fig.savefig(png_path, dpi=600)
    fig.savefig(tiff_path, dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(pdf_path, dpi=600)
    fig.savefig(svg_path)
    plt.close(fig)

    geometry = {
        "figure_stem": FIGURE_STEM,
        "page_size_mm": [PAGE_WIDTH_MM, PAGE_HEIGHT_MM],
        "plot_area_mm": [PANEL_MM, PANEL_MM],
        "horizontal_gap_mm": H_GAP_MM,
        "vertical_gap_mm": V_GAP_MM,
        "latin_font": latin,
        "cjk_font": cjk,
        "axis_line_width_pt": 3.0,
        "tick_label_size_pt": 20,
        "axis_label_size_pt": 22,
        "panel_title_size_pt": 22,
        "alignment_verdict": alignment.get("verdict"),
        "source_csvs": [
            "mscc_closed_loop_intervals_origin.csv",
            "mscc_endpoint_manifold_origin.csv",
        ],
    }
    (QA_DIR / f"{FIGURE_STEM}.geometry.json").write_text(
        json.dumps(geometry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return geometry


def main() -> None:
    _draw_figure()
    pdf_path = OUT_DIR / f"{FIGURE_STEM}.pdf"

    val = subprocess.run(
        [sys.executable, str(SKILL_SCRIPTS / "validate_figure.py"), __file__, "--json"],
        check=False,
        capture_output=True,
        text=True,
    )
    (QA_DIR / f"{FIGURE_STEM}.source-audit.json").write_text(val.stdout or val.stderr, encoding="utf-8")
    print(f"validate_figure exit={val.returncode}")
    print(val.stdout)

    pdf_t = subprocess.run(
        [sys.executable, str(SKILL_SCRIPTS / "audit_pdf_text.py"), str(pdf_path), "--min-pt", "5.0", "--json"],
        check=False,
        capture_output=True,
        text=True,
    )
    (QA_DIR / f"{FIGURE_STEM}.pdf-text-audit.json").write_text(pdf_t.stdout or pdf_t.stderr, encoding="utf-8")
    print(f"audit_pdf_text exit={pdf_t.returncode}")
    print(pdf_t.stdout)

    coll = subprocess.run(
        [
            sys.executable,
            str(SKILL_SCRIPTS / "audit_figure_collisions.py"),
            str(pdf_path),
            "--json-out",
            str(QA_DIR / f"{FIGURE_STEM}.collision-audit.json"),
            "--overlay-pdf",
            str(QA_DIR / f"{FIGURE_STEM}.collision-audit.pdf"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    print(f"audit_figure_collisions exit={coll.returncode}")
    print(coll.stdout)


if __name__ == "__main__":
    main()
