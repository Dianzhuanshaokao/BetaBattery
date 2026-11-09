#!/usr/bin/env python3
"""Create publication-ready figures for the corrected 7D interval validation."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import font_manager, pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = PROJECT_ROOT / "results/7D/interval_posterior/formal_seed7_corrected"
DEFAULT_ELEVEN_D_DIR = PROJECT_ROOT / "results/11D/closed_loop"
DEFAULT_INTERVAL_INDEX = (
    PROJECT_ROOT / "results/7D/interval_campaign/formal_seed7_8_per_interval_corrected"
    / "interval_index.json"
)
DEFAULT_OBSERVATION_ROOT = PROJECT_ROOT / "data/LG_MJ1/observations"
QV_POINTS = 100
NOMINAL_CAPACITY_AH = 3.5
LOWER_VOLTAGE_V = 2.5
VOLTAGE_SCALE_V = 1.7
INTERVALS = ((100, 200), (200, 300), (300, 400), (400, 500))
EXAMPLE_KEYS = ((2, 400, 500), (23, 100, 200), (23, 300, 400))
OUTPUT_NAMES = (
    "closed_loop_overview.png",
    "closed_loop_error_sources.png",
    "closed_loop_qv_examples.png",
    "closed_loop_figures.pdf",
)

STATUS_COLORS = {
    "pass": "#0072B2",
    "qv_fail": "#D55E00",
    "capacity_fail": "#E69F00",
    "qv_capacity_fail": "#CC79A7",
    "execution_fail": "#CC79A7",
    "excluded": "#999999",
}


def _key(row: dict) -> tuple[int, int, int]:
    return (
        int(row["cell_id"]),
        int(row["start_rpt_cycle"]),
        int(row["end_rpt_cycle"]),
    )


def _decode_qv(encoded: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(encoded, dtype=np.float64)
    if values.shape != (QV_POINTS, 2) or not np.isfinite(values).all():
        raise ValueError("Q-V input must be finite with shape (100, 2)")
    capacity = values[:, 0] * NOMINAL_CAPACITY_AH
    voltage = values[:, 1] * VOLTAGE_SCALE_V + LOWER_VOLTAGE_V
    if not np.isclose(capacity[0], 0.0, atol=1e-7) or np.any(np.diff(capacity) <= 0):
        raise ValueError("Q-V capacity must start at zero and strictly increase")
    return capacity, voltage


def _resample_voltage(capacity: np.ndarray, voltage: np.ndarray) -> np.ndarray:
    q = np.asarray(capacity, dtype=np.float64)
    v = np.asarray(voltage, dtype=np.float64)
    if q.shape != (QV_POINTS,) or v.shape != (QV_POINTS,):
        raise ValueError("Q-V curves must have 100 paired samples")
    u = (q - q[0]) / (q[-1] - q[0])
    return np.interp(np.linspace(0.0, 1.0, QV_POINTS), u, v)


def _rmse(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.mean(array**2)))


def _load_inputs(run_dir: Path, eleven_d_dir: Path, observation_root: Path,
                 interval_index_path: Path) -> dict:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    details = json.loads((run_dir / "summary.details.json").read_text(encoding="utf-8"))
    selection = json.loads(
        (run_dir / "selection/selected_draws.json").read_text(encoding="utf-8")
    )
    interval_index = json.loads(interval_index_path.read_text(encoding="utf-8"))

    expected_count = int(summary["expected_count"])
    threshold_config = summary["thresholds"]
    thresholds = {
        "qv_rmse_v_max": float(threshold_config["qv_rmse_v_max"]),
        "capacity_relative_error_max": float(threshold_config["capacity_relative_error_max"]),
    }
    if any(not np.isfinite(value) or value < 0 for value in thresholds.values()):
        raise ValueError("validation thresholds must be finite and non-negative")
    if len(details) != expected_count:
        raise ValueError("summary.details.json count differs from the expected interval count")

    detail_by_key = {_key(item): item for item in details}
    catalog_by_key = {_key(item): item for item in interval_index["intervals"]}
    selected_by_key = {_key(item): item for item in selection["selected_draws"]}
    if len(detail_by_key) != expected_count:
        raise ValueError("duplicate interval keys in summary details")
    if len(catalog_by_key) != expected_count:
        raise ValueError("duplicate interval keys in interval index")
    if len(selected_by_key) != len(selection["selected_draws"]):
        raise ValueError("duplicate selected draw keys")

    with (eleven_d_dir / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        metric_rows = list(csv.DictReader(stream))
    mean_rows = [
        row for row in metric_rows
        if row["label"] == "posterior_mean" and row["status"] == "ok"
    ]
    metrics_by_rpt: dict[tuple[int, int], dict] = {}
    metric_identities = set()
    for row in mean_rows:
        identity = (
            row["source_member"],
            int(row["cell_id"]),
            int(row["nominal_checkpoint_cycles"]),
            int(row["index"]),
        )
        rpt_key = (identity[1], identity[2])
        if identity in metric_identities or rpt_key in metrics_by_rpt:
            raise ValueError("11D posterior_mean metrics do not have unique source identities")
        metric_identities.add(identity)
        metrics_by_rpt[rpt_key] = row

    completed = [item for item in details if item["status"] == "completed"]
    categories = {}
    for item in details:
        key = _key(item)
        status = item["status"]
        if status == "completed":
            qv_error = float(item["end_qv_rmse_v"])
            cap_error = float(item["end_capacity_relative_error"])
            qv_failed = qv_error > thresholds["qv_rmse_v_max"]
            capacity_failed = cap_error > thresholds["capacity_relative_error_max"]
            if qv_failed and capacity_failed:
                category = "qv_capacity_fail"
            elif qv_failed:
                category = "qv_fail"
            elif capacity_failed:
                category = "capacity_fail"
            else:
                category = "pass"
            selected = selected_by_key[key]
            if int(item["selected_candidate_id"]) != int(selected["candidate_id"]):
                raise ValueError(f"selected draw mismatch for {key}")
            if int(selected.get("draw_index", -1)) != 0:
                raise ValueError(f"visualization expects the already selected draw 0 for {key}")
            start_source = catalog_by_key[key]["start_observation"]["source_member"]
            metric = metrics_by_rpt.get((key[0], key[1]))
            if metric is None or metric["source_member"] != start_source:
                raise ValueError(f"11D source identity does not match interval {key}")
        elif status in ("failed", "execution_failed"):
            category = "execution_fail"
        elif status == "excluded":
            category = "excluded"
        else:
            raise ValueError(f"unexpected interval status for {key}: {status}")
        categories[key] = category

    category_counts = Counter(categories.values())
    observation_cache: dict[tuple[int, int], dict] = {}

    def observation(cell: int, rpt: int) -> dict:
        key = (cell, rpt)
        if key not in observation_cache:
            encoded = np.load(
                observation_root / f"cell_{cell}" / f"rpt_{rpt}" / "observation_qv.npy",
                allow_pickle=False,
            )
            q, v = _decode_qv(encoded)
            observation_cache[key] = {
                "q": q,
                "v": v,
                "v_grid": _resample_voltage(q, v),
            }
        return observation_cache[key]

    metrics = []
    errors = []
    qv_archive = np.load(eleven_d_dir / "simulated_qv.npz", allow_pickle=False)
    try:
        for item in completed:
            cell, start, end = _key(item)
            metric = metrics_by_rpt[(cell, start)]
            archive_key = f"{cell}_{start}_posterior_mean"
            if archive_key not in qv_archive:
                raise ValueError(f"11D Q-V array is missing for metrics identity {metric}")
            q11, v11 = _decode_qv(qv_archive[archive_key])
            v11_grid = _resample_voltage(q11, v11)
            obs_start = observation(cell, start)
            obs_end = observation(cell, end)
            r11d = v11_grid - obs_start["v_grid"]
            e7_start = np.asarray(item["start_qv_error_v"], dtype=np.float64)
            e7_end = np.asarray(item["end_qv_error_v"], dtype=np.float64)
            if e7_start.shape != (QV_POINTS,) or e7_end.shape != (QV_POINTS,):
                raise ValueError(f"saved Q-V residuals do not have 100 values for {_key(item)}")
            v7_start = obs_start["v_grid"] + e7_start
            v7_end = obs_end["v_grid"] + e7_end
            if abs(_rmse(v7_start - obs_start["v_grid"]) - float(item["start_qv_rmse_v"])) > 1e-10:
                raise ValueError(f"saved start residual does not reproduce summary for {_key(item)}")
            if abs(_rmse(v7_end - obs_end["v_grid"]) - float(item["end_qv_rmse_v"])) > 1e-10:
                raise ValueError(f"saved end residual does not reproduce summary for {_key(item)}")
            dstart = e7_start - r11d
            devol = e7_end - e7_start
            closure = r11d + dstart + devol - e7_end
            if float(np.max(np.abs(closure))) > 1e-12:
                raise ValueError(f"saved vector decomposition does not close for {_key(item)}")
            case = {
                **item,
                "key": (cell, start, end),
                "category": categories[(cell, start, end)],
                "source_member_start": catalog_by_key[(cell, start, end)]["start_observation"]["source_member"],
                "source_member_end": catalog_by_key[(cell, start, end)]["observed_end_observation"]["source_member"],
                "protocol_code": catalog_by_key[(cell, start, end)].get("protocol_code"),
                "protocol_history": catalog_by_key[(cell, start, end)].get("protocol_history"),
                "metric_index": int(metric["index"]),
                "r11d": r11d,
                "dstart": dstart,
                "devol": devol,
                "v7_start": v7_start,
                "v7_end": v7_end,
                "obs_start": obs_start,
                "obs_end": obs_end,
                "q11_start": q11,
                "v11_start": v11,
                "rmse_11d_start_v": _rmse(r11d),
            }
            metrics.append(case)
            if float(item["end_qv_rmse_v"]) > thresholds["qv_rmse_v_max"]:
                errors.append(case)
    finally:
        qv_archive.close()

    quadrants = Counter(
        (
            float(item["start_qv_rmse_v"]) > thresholds["qv_rmse_v_max"],
            float(item["end_qv_rmse_v"]) > thresholds["qv_rmse_v_max"],
        )
        for item in metrics
    )
    new_crossings = [
        item for item in errors
        if float(item["start_qv_rmse_v"]) <= thresholds["qv_rmse_v_max"]
    ]

    examples = []
    by_key = {item["key"]: item for item in metrics}
    for key in EXAMPLE_KEYS:
        case = by_key.get(key)
        if case is None:
            raise ValueError(f"required Q-V example is unavailable: {key}")
        selected = selected_by_key[key]
        if int(selected.get("draw_index", -1)) != 0:
            raise ValueError(f"example does not use the selected draw 0: {key}")
        examples.append(case)

    return {
        "summary": summary,
        "metrics": metrics,
        "errors": errors,
        "examples": examples,
        "categories": categories,
        "category_counts": category_counts,
        "quadrants": quadrants,
        "new_crossings": new_crossings,
        "expected_count": expected_count,
        "thresholds": thresholds,
    }


def _set_font() -> bool:
    try:
        font_manager.findfont("Noto Sans CJK SC", fallback_to_default=False)
    except ValueError:
        plt.rcParams["font.family"] = "DejaVu Sans"
        plt.rcParams["axes.unicode_minus"] = False
        return False
    plt.rcParams["font.family"] = "Noto Sans CJK SC"
    plt.rcParams["axes.unicode_minus"] = False
    return True


def _figure_overview(data: dict, chinese: bool):
    expected_count = data["expected_count"]
    completed_count = len(data["metrics"])
    thresholds = data["thresholds"]
    qv_limit_mv = thresholds["qv_rmse_v_max"] * 1000.0
    capacity_limit_pct = thresholds["capacity_relative_error_max"] * 100.0
    cells = sorted({key[0] for key in data["categories"]})
    intervals = tuple(sorted({key[1:] for key in data["categories"]}, key=INTERVALS.index))
    if chinese:
        title = f"7D 区间闭环验证总览 · {expected_count} 个预期区间"
        matrix_title = f"{len(cells)} 个 cell × {len(intervals)} 个相邻 RPT 区间"
        scatter_title = f"已完成区间的终点误差（n={completed_count}）"
        x_label, y_label = "容量相对误差（%）", "完整 CC-CV Q–V RMSE（mV）"
        x_threshold = f"容量 {capacity_limit_pct:g}%"
        y_threshold = f"Q–V {qv_limit_mv:g} mV"
        note = (
            f"矩阵分母为 {expected_count}；仅 {completed_count} 个完成项有终点误差。"
            "失败和排除项不填零。容量误差按观测容量计算。"
        )
    else:
        title = f"7D interval closed-loop validation · {expected_count} expected intervals"
        matrix_title = f"{len(cells)} cells × {len(intervals)} adjacent RPT intervals"
        scatter_title = f"Completed endpoints (n={completed_count})"
        x_label, y_label = "Capacity relative error (%)", "Full CC-CV Q–V RMSE (mV)"
        x_threshold = f"Capacity {capacity_limit_pct:g}%"
        y_threshold = f"Q–V {qv_limit_mv:g} mV"
        note = (
            f"Denominator: {expected_count} expected; endpoint metrics exist for {completed_count} completed intervals. "
            "Failed/excluded values are not imputed."
        )

    status_order = ("pass", "qv_fail", "capacity_fail", "qv_capacity_fail", "execution_fail", "excluded")
    category_code = {name: i for i, name in enumerate(status_order)}
    matrix = np.full((len(cells), len(intervals)), -1, dtype=np.int8)
    cell_row = {cell: i for i, cell in enumerate(cells)}
    interval_column = {interval: i for i, interval in enumerate(intervals)}
    for (cell, start, end), category in data["categories"].items():
        matrix[cell_row[cell], interval_column[(start, end)]] = category_code[category]
    if np.any(matrix < 0):
        raise ValueError("status matrix has an unclassified expected interval")

    fig = plt.figure(figsize=(15.5, 9.5), constrained_layout=True)
    grid = fig.add_gridspec(1, 2, width_ratios=(1.0, 1.12))
    ax_matrix = fig.add_subplot(grid[0, 0])
    cmap = ListedColormap([
        STATUS_COLORS[name] for name in status_order
    ])
    norm = BoundaryNorm(np.arange(-0.5, len(status_order) + 0.5, 1), cmap.N)
    ax_matrix.imshow(matrix, origin="lower", aspect="auto", cmap=cmap, norm=norm,
                     interpolation="nearest")
    ax_matrix.set_title(matrix_title, fontsize=13, pad=12)
    ax_matrix.set_xticks(range(len(intervals)), [f"{start}→{end}" for start, end in intervals])
    y_ticks = list(range(0, len(cells), 5))
    if cells and y_ticks[-1] != len(cells) - 1:
        y_ticks.append(len(cells) - 1)
    ax_matrix.set_yticks(y_ticks, [str(cells[i]) for i in y_ticks])
    ax_matrix.set_xlabel("Start → end RPT cycle")
    ax_matrix.set_ylabel("Cell ID")
    ax_matrix.set_xticks(np.arange(-0.5, len(intervals), 1), minor=True)
    ax_matrix.set_yticks(np.arange(-0.5, len(cells), 1), minor=True)
    ax_matrix.grid(which="minor", color="white", linewidth=0.45, alpha=0.8)
    ax_matrix.tick_params(which="minor", bottom=False, left=False)
    if chinese:
        status_labels = {
            "pass": "通过", "qv_fail": "Q–V 超限", "capacity_fail": "容量超限",
            "qv_capacity_fail": "Q–V与容量超限", "execution_fail": "执行失败", "excluded": "排除",
        }
    else:
        status_labels = {
            "pass": "Pass", "qv_fail": "Q–V fail", "capacity_fail": "Capacity fail",
            "qv_capacity_fail": "Q–V and capacity fail", "execution_fail": "Execution fail", "excluded": "Excluded",
        }
    handles = [
        Patch(facecolor=STATUS_COLORS[name], label=f"{status_labels[name]}: {data['category_counts'][name]}")
        for name in status_order if data["category_counts"].get(name, 0)
    ]
    ax_matrix.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.10),
                     ncol=2, frameon=False, fontsize=9)

    ax = fig.add_subplot(grid[0, 1])
    completed = data["metrics"]
    scatter_colors = {"pass": "#377EB8", **STATUS_COLORS}
    for category in status_order[:4]:
        subset = [item for item in completed if item["category"] == category]
        if not subset:
            continue
        ax.scatter(
            [item["end_capacity_relative_error"] * 100 for item in subset],
            [item["end_qv_rmse_v"] * 1000 for item in subset],
            color=scatter_colors[category], alpha=0.78, s=30, linewidths=0,
            label=f"{status_labels[category]} ({len(subset)})",
        )
    ax.axvline(capacity_limit_pct, color="#444444", linestyle="--", linewidth=1.2, label=x_threshold)
    ax.axhline(qv_limit_mv, color="#444444", linestyle=":", linewidth=1.5, label=y_threshold)
    xmax = max(capacity_limit_pct * 1.10, max(item["end_capacity_relative_error"] * 100 for item in completed) * 1.08, 1.0)
    ymax = max(qv_limit_mv * 1.16, max(item["end_qv_rmse_v"] * 1000 for item in completed) * 1.10, 1.0)
    ax.set_xlim(0.0, xmax)
    ax.set_ylim(0.0, ymax)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(scatter_title, fontsize=13, pad=12)
    ax.grid(alpha=0.22)
    ax.legend(loc="lower left", frameon=True, fontsize=9)
    fig.suptitle(title, fontsize=17, fontweight="bold")
    fig.text(0.5, -0.015, note, ha="center", fontsize=9, color="#444444")
    return fig


def _figure_error_sources(data: dict, chinese: bool):
    errors = sorted(data["errors"], key=lambda item: item["key"])
    completed_count = len(data["metrics"])
    qv_limit_mv = data["thresholds"]["qv_rmse_v_max"] * 1000.0
    fig, (ax_scatter, ax_box) = plt.subplots(
        1, 2, figsize=(15.5, 7.2), gridspec_kw={"width_ratios": (1.12, 0.88)},
        constrained_layout=True,
    )
    if chinese:
        fig.suptitle("起点重放与区间终点误差", fontsize=17, fontweight="bold")
        ax_scatter.set_title(f"{completed_count} 个已完成区间：起点 vs 终点 Q–V RMSE", fontsize=13)
        ax_scatter.set_xlabel("起点 RPT RMSE（mV）")
        ax_scatter.set_ylabel("终点 RPT RMSE（mV）")
        ax_box.set_title(f"{len(errors)} 个终点 Q–V 超限区间的向量 RMS", fontsize=13)
        ax_box.set_ylabel("Residual RMS（mV）")
        note = (
            "r11d：11D 快照 forward 残差（含 SBI 与固定模型差异）；"
            "dstart：两种 forward 起点曲线差；devol：7D 区间变化相对实测变化的残差。"
            "这些是描述性向量幅度，不作因果百分比分解。"
        )
        labels = ("11D 起点残差", "起点曲线差", "区间变化残差", "7D 终点残差")
    else:
        fig.suptitle("Starting replay and interval endpoint residuals", fontsize=17, fontweight="bold")
        ax_scatter.set_title(f"Start vs endpoint Q–V RMSE ({completed_count} completed intervals)", fontsize=13)
        ax_scatter.set_xlabel("Starting RPT RMSE (mV)")
        ax_scatter.set_ylabel("Endpoint RPT RMSE (mV)")
        ax_box.set_title(f"Vector RMS for {len(errors)} endpoint Q–V failures", fontsize=13)
        ax_box.set_ylabel("Residual RMS (mV)")
        note = (
            "r11d is the 11D snapshot-forward residual (SBI and fixed-model effects remain mixed); "
            "dstart is the difference between two starting forward curves; devol is the 7D interval-change "
            "residual relative to observed change. Descriptive vectors, not causal percentages."
        )
        labels = ("11D start residual", "Start-curve difference", "Interval-change residual", "7D endpoint residual")

    quadrants = data["quadrants"]
    point_colors = {
        (False, False): "#4C9F70", (False, True): "#E6863B",
        (True, False): "#3973AC", (True, True): "#C74440",
    }
    limit_label = f"{qv_limit_mv:g}"
    for quadrant, color in point_colors.items():
        subset = [
            item for item in data["metrics"]
            if (float(item["start_qv_rmse_v"]) > data["thresholds"]["qv_rmse_v_max"],
                float(item["end_qv_rmse_v"]) > data["thresholds"]["qv_rmse_v_max"]) == quadrant
        ]
        if not subset:
            continue
        start_text = f">{limit_label}" if quadrant[0] else f"≤{limit_label}"
        end_text = f">{limit_label}" if quadrant[1] else f"≤{limit_label}"
        if chinese:
            quadrant_label = f"起{start_text} / 终{end_text} (n={len(subset)})"
        else:
            quadrant_label = f"start {start_text} / end {end_text} (n={len(subset)})"
        ax_scatter.scatter(
            [item["start_qv_rmse_v"] * 1000 for item in subset],
            [item["end_qv_rmse_v"] * 1000 for item in subset],
            color=color, alpha=0.75, s=27, linewidths=0,
            label=quadrant_label,
        )
    max_axis = max(
        qv_limit_mv * 1.4,
        max(max(item["start_qv_rmse_v"], item["end_qv_rmse_v"]) * 1000 for item in data["metrics"]) * 1.08,
    )
    ax_scatter.plot([0, max_axis], [0, max_axis], color="#555555", linestyle="--", linewidth=1, label="y = x")
    ax_scatter.axvline(
        qv_limit_mv, color="#222222", linestyle=":", linewidth=1.3,
        label=f"Start threshold {qv_limit_mv:g} mV",
    )
    ax_scatter.axhline(
        qv_limit_mv, color="#222222", linestyle=":", linewidth=1.3,
        label=f"Endpoint threshold {qv_limit_mv:g} mV",
    )
    preferred_offsets = {
        (23, 300, 400): (-105, 21),
        (23, 400, 500): (14, 18),
        (24, 400, 500): (-108, -42),
    }
    fallback_offsets = ((-105, 16), (14, 16), (-105, -18))
    for index, case in enumerate(data["new_crossings"]):
        cell, start, end = case["key"]
        ax_scatter.scatter(
            [case["start_qv_rmse_v"] * 1000], [case["end_qv_rmse_v"] * 1000],
            marker="*", s=190, color="#FFD166", edgecolors="#333333", linewidths=0.7,
            zorder=5,
        )
        ax_scatter.annotate(
            f"{cell}:{start}→{end}",
            (case["start_qv_rmse_v"] * 1000, case["end_qv_rmse_v"] * 1000),
            xytext=preferred_offsets.get(case["key"], fallback_offsets[index % len(fallback_offsets)]),
            textcoords="offset points", fontsize=8,
            arrowprops={"arrowstyle": "-", "color": "#555555", "linewidth": 0.7},
        )
    ax_scatter.set_xlim(0, max_axis)
    ax_scatter.set_ylim(0, max_axis)
    ax_scatter.grid(alpha=0.2)
    ax_scatter.legend(loc="upper left", fontsize=8, frameon=True)

    if errors:
        values = [
            [item["rmse_11d_start_v"] * 1000 for item in errors],
            [_rmse(item["dstart"]) * 1000 for item in errors],
            [_rmse(item["devol"]) * 1000 for item in errors],
            [item["end_qv_rmse_v"] * 1000 for item in errors],
        ]
        box = ax_box.boxplot(
            values, patch_artist=True, showfliers=False, widths=0.58,
            medianprops={"color": "#222222", "linewidth": 1.6},
            whiskerprops={"color": "#555555"}, capprops={"color": "#555555"},
        )
        colors = ("#6A6C9A", "#8895A7", "#E2A03F", "#C55A5A")
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.72)
        jitter = np.linspace(-0.12, 0.12, len(errors))
        for i, (samples, color) in enumerate(zip(values, colors), 1):
            ax_box.scatter(
                i + jitter, samples, s=18, color=color, alpha=0.7,
                edgecolors="white", linewidths=0.25, zorder=3,
            )
            ax_box.text(i, max(samples) + 1.1, f"median {np.median(samples):.1f}",
                        ha="center", va="bottom", fontsize=8, color="#333333")
        ax_box.set_xticks(range(1, 5), labels, rotation=18, ha="right")
        ax_box.set_ylim(0, max(values[0] + values[2] + values[3]) * 1.18)
    else:
        empty_text = "无 Q–V 超限区间" if chinese else "No endpoint Q–V failures"
        ax_box.text(0.5, 0.5, empty_text, ha="center", va="center",
                    transform=ax_box.transAxes)
        ax_box.set_xticks([])
    ax_box.grid(axis="y", alpha=0.2)
    fig.text(0.5, -0.015, note, ha="center", va="top", fontsize=8.5, color="#444444", wrap=True)
    return fig


def _figure_examples(data: dict, chinese: bool):
    cases = data["examples"]
    if chinese:
        title = "固定示例：11D 起点重放与 7D 区间闭环"
        note = (
            "Q–V RMSE 使用每条曲线自身的放电容量跨度归一化后100点比较；容量误差另算。"
            "数据源 Q=0 行不解释为 OCV。所有曲线展示完整 CC-CV。"
        )
        obs_label, eleven_label, seven_label = "实测", "11D posterior_mean 重放", "7D 前向"
        left_title, right_title = "起点 RPT", "终点 RPT"
    else:
        title = "Fixed examples: 11D starting replay and 7D interval closure"
        note = (
            "Reported Q–V RMSE compares each curve on 100 points after normalizing its own discharge-capacity span; "
            "capacity error is separate. Source Q=0 is not labeled OCV. Full CC-CV is shown."
        )
        obs_label, eleven_label, seven_label = "Observed", "11D posterior_mean replay", "7D forward"
        left_title, right_title = "Starting RPT", "Endpoint RPT"

    fig, axes = plt.subplots(3, 2, figsize=(15.5, 11.0), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.10, top=0.82, hspace=0.72, wspace=0.06)
    fig.suptitle(title, fontsize=17, fontweight="bold", y=0.985)
    colors = {"obs": "#222222", "11d": "#377EB8", "7d": "#D95F02"}
    for row, case in enumerate(cases):
        cell, start, end = case["key"]
        if chinese:
            status_labels = {
                "pass": "通过", "qv_fail": "Q–V 超限", "capacity_fail": "容量超限",
                "qv_capacity_fail": "Q–V与容量超限",
            }
        else:
            status_labels = {
                "pass": "pass", "qv_fail": "Q–V fail", "capacity_fail": "capacity fail",
                "qv_capacity_fail": "Q–V and capacity fail",
            }
        status = status_labels[case["category"]]
        ax_start, ax_end = axes[row]
        q_obs_s = case["obs_start"]["q"]
        v_obs_s = case["obs_start"]["v"]
        q_obs_e = case["obs_end"]["q"]
        v_obs_e = case["obs_end"]["v"]
        q_7_start = np.linspace(0.0, float(case["model_start_capacity_ah"]), QV_POINTS)
        q_7_end = np.linspace(0.0, float(case["model_end_capacity_ah"]), QV_POINTS)
        ax_start.plot(q_obs_s, v_obs_s, color=colors["obs"], linewidth=1.8, label=obs_label)
        ax_start.plot(case["q11_start"], case["v11_start"], color=colors["11d"],
                      linestyle="--", linewidth=1.5, label=eleven_label)
        ax_start.plot(q_7_start, case["v7_start"], color=colors["7d"],
                      linestyle="-.", linewidth=1.6, label=seven_label)
        ax_end.plot(q_obs_e, v_obs_e, color=colors["obs"], linewidth=1.8, label=obs_label)
        ax_end.plot(q_7_end, case["v7_end"], color=colors["7d"], linewidth=1.6, label=seven_label)

        source_start = case["source_member_start"]
        source_end = case["source_member_end"]
        protocol = case["protocol_code"]
        history = case["protocol_history"]
        ax_start.set_title(
            f"Cell {cell} · RPT {start} · {protocol} ({history}) · {source_start}\n"
            f"11D RMSE {_rmse(case['r11d']) * 1000:.2f} mV; 7D start RMSE {case['start_qv_rmse_v'] * 1000:.2f} mV",
            fontsize=9.5,
        )
        ax_end.set_title(
            f"RPT {end} · {source_end} · 7D {status}\n"
            f"Endpoint RMSE {case['end_qv_rmse_v'] * 1000:.2f} mV; capacity error {case['end_capacity_relative_error'] * 100:.2f}%",
            fontsize=9.5,
        )
        ax_start.set_ylabel("Voltage (V)")
        for ax in (ax_start, ax_end):
            ax.set_xlabel("Discharged capacity (Ah)")
            ax.set_ylim(2.43, 4.27)
            ax.grid(alpha=0.2)
        ax_start.text(0.02, 0.04, left_title, transform=ax_start.transAxes, fontsize=8,
                      color="#555555", va="bottom")
        ax_end.text(0.02, 0.04, right_title, transform=ax_end.transAxes, fontsize=8,
                    color="#555555", va="bottom")

    handles = [
        plt.Line2D([], [], color=colors["obs"], linewidth=1.8, label=obs_label),
        plt.Line2D([], [], color=colors["11d"], linestyle="--", linewidth=1.5, label=eleven_label),
        plt.Line2D([], [], color=colors["7d"], linestyle="-.", linewidth=1.6, label=seven_label),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.93),
               ncol=3, frameon=False, fontsize=9)
    fig.text(0.5, 0.018, note, ha="center", va="bottom", fontsize=9, color="#444444", wrap=True)
    return fig


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--eleven-d-dir", type=Path, default=DEFAULT_ELEVEN_D_DIR)
    parser.add_argument("--interval-index", type=Path, default=DEFAULT_INTERVAL_INDEX)
    parser.add_argument("--observation-root", type=Path, default=DEFAULT_OBSERVATION_ROOT)
    parser.add_argument("--output-dir", type=Path,
                        help="defaults to --run-dir; existing corrected result directory")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace the four named figure files")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    run_dir = args.run_dir.expanduser().resolve()
    eleven_d_dir = args.eleven_d_dir.expanduser().resolve()
    interval_index_path = args.interval_index.expanduser().resolve()
    observation_root = args.observation_root.expanduser().resolve()
    output_dir = (args.output_dir or run_dir).expanduser().resolve()
    if not output_dir.is_dir():
        raise FileNotFoundError(f"output directory must already exist: {output_dir}")
    targets = [output_dir / name for name in OUTPUT_NAMES]
    existing = [str(path) for path in targets if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "figure output already exists; pass --overwrite to replace: " + ", ".join(existing)
        )

    data = _load_inputs(run_dir, eleven_d_dir, observation_root, interval_index_path)
    chinese = _set_font()
    figures = [
        _figure_overview(data, chinese),
        _figure_error_sources(data, chinese),
        _figure_examples(data, chinese),
    ]
    for fig, path in zip(figures, targets[:3]):
        fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    with PdfPages(targets[3]) as pdf:
        for fig in figures:
            pdf.savefig(fig, bbox_inches="tight", facecolor="white")
    for fig in figures:
        plt.close(fig)

    print(json.dumps({
        "status": "completed",
        "output_dir": str(output_dir),
        "counts": dict(data["category_counts"]),
        "completed": len(data["metrics"]),
        "quadrants": {str(k): v for k, v in data["quadrants"].items()},
        "qv_fail_examples": [list(case["key"]) for case in data["new_crossings"]],
        "files": [{"path": str(path), "bytes": path.stat().st_size} for path in targets],
        "font": "Noto Sans CJK SC" if chinese else "DejaVu Sans (English labels)",
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
