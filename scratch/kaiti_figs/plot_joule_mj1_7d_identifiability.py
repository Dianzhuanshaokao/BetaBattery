#!/usr/bin/env python
"""Render the Joule MJ1 7D parameter-recovery identifiability figure.

The input CSV is an Origin-ready long table with one row per parameter and
feature set.  The left panel compares start-context, endpoint-capacity, and
endpoint-Q–V inputs.  The right panel compares endpoint-Q–V with simulated
internal-mechanism observations.  Scores and cell-bootstrap intervals are
read from the CSV without recomputation.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# Keep editable text in SVG and use the requested sans-serif family first.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"

import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
SKILL_SCRIPTS = Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402


FIGURE_STEM = "joule_mj1_7d_identifiability"
DEFAULT_OUT = ROOT / "results" / "7d-parameter-identifiability"
DEFAULT_INPUT = DEFAULT_OUT / "inverse_recovery_origin.csv"

REQUIRED_COLUMNS = (
    "feature_set",
    "parameter_name",
    "score",
    "ci_low",
    "ci_high",
    "n_test_cells",
    "n_test_rows",
)

PARAMETER_LABELS = OrderedDict(
    (
        ("sei_lithium_diffusivity", r"$D_{\mathrm{Li,SEI}}$"),
        ("inner_outer_sei_partial_molar_volume", r"$\bar{V}_{\mathrm{SEI}}$"),
        ("dead_lithium_decay_constant", r"$\gamma_{\mathrm{dead,Li}}$"),
        ("plating_rate_constant", r"$k_{\mathrm{plate}}$"),
        ("positive_lam_rate", r"$k_{\mathrm{LAM,pos}}$"),
        ("negative_lam_rate", r"$k_{\mathrm{LAM,neg}}$"),
        ("negative_cracking_rate_factor", r"$k_{\mathrm{crack,neg}}$"),
    )
)

FEATURE_LABELS = {
    "start_context": "Start only",
    "capacity": "+ Capacity",
    "qv": "+ Q–V",
    "mechanism": "+ Internal signals (P2D only)",
}

SERIES_STYLE = {
    "start_context": {"color": "#0F4D92", "marker": "o"},
    "capacity": {"color": "#D17A27", "marker": "s"},
    "qv": {"color": "#2E8B57", "marker": "D"},
    "mechanism": {"color": "#8A4F9E", "marker": "^"},
}

PANEL_FEATURES = OrderedDict(
    (
        ("left", ("start_context", "capacity", "qv")),
        ("right", ("qv", "mechanism")),
    )
)


def _register_latin_sans_faces() -> str:
    """Register Arial when present, otherwise a metric-compatible fallback."""
    from matplotlib import font_manager

    requested = subprocess.run(
        ["fc-match", "-f", "%{family}", "Arial"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip().split(",", 1)[0]
    family = "Arial" if requested.lower().startswith("arial") else "Liberation Sans"
    for style in ("Regular", "Bold", "Italic", "Bold Italic"):
        path = subprocess.run(
            ["fc-match", "-f", "%{file}", f"{family}:style={style}"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if not path or not Path(path).is_file():
            raise RuntimeError(f"{family} {style} font face is unavailable")
        font_manager.fontManager.addfont(path)
    return family


def _register_cjk_bold() -> str:
    """Register the available bold CJK face for the requested Chinese x label."""
    from matplotlib import font_manager

    path = subprocess.run(
        ["fc-match", "-f", "%{file}", "Noto Sans CJK SC:style=Bold"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not path or not Path(path).is_file():
        raise RuntimeError("Noto Sans CJK SC Bold is unavailable")
    font_manager.fontManager.addfont(path)
    return font_manager.FontProperties(fname=path).get_name()


def _bold_parameter_mathtext(label: str) -> str:
    """Bold the math symbol explicitly; Text.fontweight does not bold math glyphs."""
    expression = label.strip("$")
    prefixes = (
        (r"\bar{V}", r"\bar{\mathbf{V}}"),
        (r"\gamma", r"\boldsymbol{\gamma}"),
        ("D", r"\mathbf{D}"),
        ("k", r"\mathbf{k}"),
        ("V", r"\mathbf{V}"),
    )
    for prefix, bold_prefix in prefixes:
        if expression.startswith(prefix):
            return f"${bold_prefix}{expression[len(prefix):]}$"
    raise ValueError(f"cannot bold parameter mathtext: {label}")


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"input CSV does not exist: {path}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("input CSV has no header")
        missing = [name for name in REQUIRED_COLUMNS if name not in reader.fieldnames]
        if missing:
            raise ValueError(f"input CSV is missing required columns: {missing}")
        rows = list(reader)
    if not rows:
        raise ValueError("input CSV has no data rows")
    return rows


def _finite_float(row: dict[str, str], column: str, row_number: int) -> float:
    raw = row.get(column, "")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"row {row_number}: {column} is not numeric: {raw!r}") from exc
    if not np.isfinite(value):
        raise ValueError(f"row {row_number}: {column} is not finite")
    return value


def _positive_integer(row: dict[str, str], column: str, row_number: int) -> int:
    value = _finite_float(row, column, row_number)
    if value <= 0 or not value.is_integer():
        raise ValueError(f"row {row_number}: {column} must be a positive integer")
    return int(value)


def load_data(path: Path) -> dict:
    """Read and validate the fixed 4×7 recovery table."""
    rows = _read_rows(path)
    expected_features = set(FEATURE_LABELS)
    expected_parameters = set(PARAMETER_LABELS)
    observed_keys: set[tuple[str, str]] = set()
    records: dict[tuple[str, str], dict] = {}
    for row_number, row in enumerate(rows, start=2):
        feature_set = str(row.get("feature_set", "")).strip()
        parameter_name = str(row.get("parameter_name", "")).strip()
        if feature_set not in expected_features:
            raise ValueError(f"row {row_number}: unexpected feature_set {feature_set!r}")
        if parameter_name not in expected_parameters:
            raise ValueError(f"row {row_number}: unexpected parameter_name {parameter_name!r}")
        key = (feature_set, parameter_name)
        if key in observed_keys:
            raise ValueError(f"duplicate feature_set/parameter_name row: {key}")
        observed_keys.add(key)
        score = _finite_float(row, "score", row_number)
        ci_low = _finite_float(row, "ci_low", row_number)
        ci_high = _finite_float(row, "ci_high", row_number)
        if ci_low > ci_high:
            raise ValueError(f"row {row_number}: ci_low exceeds ci_high")
        records[key] = {
            "feature_set": feature_set,
            "parameter_name": parameter_name,
            "score": score,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "n_test_cells": _positive_integer(row, "n_test_cells", row_number),
            "n_test_rows": _positive_integer(row, "n_test_rows", row_number),
        }

    expected_keys = {(feature, parameter) for feature in expected_features for parameter in expected_parameters}
    missing = sorted(expected_keys - observed_keys)
    unexpected = sorted(observed_keys - expected_keys)
    if missing or unexpected:
        raise ValueError(f"input CSV must contain exactly 4×7 rows; missing={missing}, unexpected={unexpected}")

    # Scores are compared within equal-cell groups.  A differing test-cell or
    # test-row count would change the estimand across parameters and panels.
    for feature_set in FEATURE_LABELS:
        cell_counts = {records[(feature_set, parameter)]["n_test_cells"] for parameter in PARAMETER_LABELS}
        row_counts = {records[(feature_set, parameter)]["n_test_rows"] for parameter in PARAMETER_LABELS}
        if len(cell_counts) != 1 or len(row_counts) != 1:
            raise ValueError(
                f"{feature_set} does not use equal test groups: "
                f"n_test_cells={sorted(cell_counts)}, n_test_rows={sorted(row_counts)}"
            )

    return {
        "records": records,
        "source_rows": len(rows),
        "source_name": path.name,
    }


def _x_limits(records: dict[tuple[str, str], dict]) -> tuple[float, float]:
    values = np.asarray(
        [value for record in records.values() for value in (record["score"], record["ci_low"], record["ci_high"])],
        dtype=float,
    )
    low = min(0.0, float(np.min(values)))
    high = max(0.0, float(np.max(values)))
    span = high - low
    padding = 0.08 * span if span > 0 else 0.1
    return low - padding, high + padding


def _legend_handles(feature_sets: tuple[str, ...]) -> list[Line2D]:
    handles = []
    for feature_set in feature_sets:
        style = SERIES_STYLE[feature_set]
        handles.append(
            Line2D(
                [0],
                [0],
                marker=style["marker"],
                color=style["color"],
                markerfacecolor=style["color"],
                markeredgecolor="white",
                markeredgewidth=0.7,
                linewidth=0,
                markersize=8,
                label=FEATURE_LABELS[feature_set],
            )
        )
    return handles


def _draw_panel(
    ax: mpl.axes.Axes,
    records: dict[tuple[str, str], dict],
    feature_sets: tuple[str, ...],
    x_limits: tuple[float, float],
    cjk_family: str,
    title: str,
) -> None:
    offsets = {
        3: (-0.24, 0.0, 0.24),
        2: (-0.16, 0.16),
    }[len(feature_sets)]
    y_values = np.arange(len(PARAMETER_LABELS), dtype=float)
    ax.axvline(0.0, color="#555555", linewidth=1.4, zorder=1)
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.7, zorder=0)
    for feature_set, offset in zip(feature_sets, offsets):
        style = SERIES_STYLE[feature_set]
        for parameter_index, parameter_name in enumerate(PARAMETER_LABELS):
            record = records[(feature_set, parameter_name)]
            score = record["score"]
            interval_center = 0.5 * (record["ci_low"] + record["ci_high"])
            interval_half_width = 0.5 * (record["ci_high"] - record["ci_low"])
            ax.errorbar(
                interval_center,
                y_values[parameter_index] + offset,
                xerr=interval_half_width,
                fmt="none",
                ecolor=style["color"],
                color=style["color"],
                elinewidth=2.3,
                capsize=4.5,
                capthick=2.0,
                zorder=2,
            )
            ax.plot(
                score,
                y_values[parameter_index] + offset,
                marker=style["marker"],
                color=style["color"],
                markerfacecolor=style["color"],
                markeredgecolor="white",
                markeredgewidth=0.7,
                markersize=8,
                linestyle="none",
                zorder=3,
            )
            # Keep interval and point separate so a valid bootstrap interval
            # remains interpretable even if its percentile bounds do not
            # strictly bracket the point estimate.

    labels = [_bold_parameter_mathtext(label) for label in PARAMETER_LABELS.values()]
    ax.set_yticks(y_values)
    ax.set_yticklabels(labels, fontsize=20, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(*x_limits)
    tick_values = (0.00, 0.25, 0.50, 0.75, 1.00)
    visible_ticks = [value for value in tick_values if x_limits[0] <= value <= x_limits[1]]
    ax.xaxis.set_major_locator(mticker.FixedLocator(visible_ticks))
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.set_xlabel(
        "相对先验的参数恢复得分",
        labelpad=10,
        fontsize=22,
        fontweight="bold",
        fontfamily=cjk_family,
    )
    ax.set_title(title, fontsize=22, fontweight="bold", pad=17)
    ax.tick_params(axis="y", length=0, pad=8, labelsize=20, width=2, top=False, right=False)
    ax.tick_params(axis="x", direction="out", pad=7, labelsize=20, width=2, top=False, right=False)
    for tick_label in ax.get_xticklabels():
        tick_label.set_fontweight("bold")
    for spine in ax.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(3)
    ax.legend(
        handles=_legend_handles(feature_sets),
        loc="lower center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=len(feature_sets),
        frameon=False,
        fontsize=15,
        handletextpad=0.5,
        columnspacing=1.0,
        borderaxespad=0.0,
    )


def render(data: dict, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        output_dir / f"{FIGURE_STEM}.{extension}"
        for extension in ("svg", "pdf", "png", "tiff", "alignment.json", "geometry.json")
    ]
    alignment_overlay = output_dir / f"{FIGURE_STEM}.alignment.svg"
    outputs.append(alignment_overlay)
    existing = [path for path in outputs if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite existing figure outputs: " + ", ".join(str(path) for path in existing))

    latin_family = _register_latin_sans_faces()
    cjk_family = _register_cjk_bold()
    mpl.rcParams.update(
        {
            "font.family": latin_family,
            "font.sans-serif": [latin_family, "Arial", "DejaVu Sans", "Liberation Sans"],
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
            "legend.frameon": False,
        }
    )

    width_mm = 435.0
    # The requested plot areas remain 150 × 150 mm.  Extra page height keeps
    # the 22 pt titles and 15 pt legends physically separate at final size.
    height_mm = 230.0
    panel_mm = 150.0
    panel_bottom_mm = 35.0
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), constrained_layout=False)
    ax_left = fig.add_axes([46.0 / width_mm, panel_bottom_mm / height_mm, panel_mm / width_mm, panel_mm / height_mm])
    ax_right = fig.add_axes([236.0 / width_mm, panel_bottom_mm / height_mm, panel_mm / width_mm, panel_mm / height_mm])
    x_limits = _x_limits(data["records"])
    _draw_panel(
        ax_left,
        data["records"],
        PANEL_FEATURES["left"],
        x_limits,
        cjk_family,
        "Input feature sets",
    )
    _draw_panel(
        ax_right,
        data["records"],
        PANEL_FEATURES["right"],
        x_limits,
        cjk_family,
        "Q–V versus internal mechanisms",
    )
    fig.text(
        0.5,
        0.035,
        "Score = 1 - MSE / MSE_prior; error bars: 95% cell-bootstrap intervals.",
        ha="center",
        va="center",
        fontsize=12,
        color="#444444",
    )

    fig.canvas.draw()
    alignment = require_matplotlib_panel_alignment(
        fig,
        axes=[ax_left, ax_right],
        panel_ids=["left", "right"],
        row_groups=[["left", "right"]],
        column_groups=[],
        json_out=output_dir / f"{FIGURE_STEM}.alignment.json",
        overlay_svg=alignment_overlay,
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=False,
        strict=True,
    )
    boxes = [ax.get_position().bounds for ax in (ax_left, ax_right)]
    width_diff_pt = abs(boxes[0][2] - boxes[1][2]) * fig.get_figwidth() * 72
    height_diff_pt = abs(boxes[0][3] - boxes[1][3]) * fig.get_figheight() * 72
    if width_diff_pt > 1.5 or height_diff_pt > 1.5:
        raise RuntimeError(f"panel plot-area dimensions differ by {width_diff_pt:.3f}x{height_diff_pt:.3f} pt")

    geometry = {
        "figure_stem": FIGURE_STEM,
        "page_size_mm": [width_mm, height_mm],
        "plot_area_mm": [panel_mm, panel_mm],
        "requested_latin_font": "Arial",
        "latin_font_used": latin_family,
        "cjk_bold_font_used": cjk_family,
        "axis_line_width_pt": 3,
        "tick_label_size_pt": 20,
        "axis_label_size_pt": 22,
        "title_size_pt": 22,
        "top_right_spines_visible": True,
        "top_right_ticks_visible": False,
        "panel_letter_tags": False,
        "panel_width_difference_pt": width_diff_pt,
        "panel_height_difference_pt": height_diff_pt,
        "alignment_verdict": alignment.get("verdict"),
        "x_limits_shared": list(x_limits),
        "metric": "1 - MSE / MSE_prior",
        "interval": "95% cell-bootstrap interval",
        "source_csv": data["source_name"],
        "source_rows": data["source_rows"],
        "feature_sets": {key: list(value) for key, value in PANEL_FEATURES.items()},
        "n_test_cells_by_feature_set": {
            feature: sorted({data["records"][(feature, parameter)]["n_test_cells"] for parameter in PARAMETER_LABELS})
            for feature in FEATURE_LABELS
        },
        "n_test_rows_by_feature_set": {
            feature: sorted({data["records"][(feature, parameter)]["n_test_rows"] for parameter in PARAMETER_LABELS})
            for feature in FEATURE_LABELS
        },
    }
    with (output_dir / f"{FIGURE_STEM}.geometry.json").open("w", encoding="utf-8") as handle:
        json.dump(geometry, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    fig.savefig(output_dir / f"{FIGURE_STEM}.svg")
    fig.savefig(output_dir / f"{FIGURE_STEM}.pdf", dpi=600)
    fig.savefig(output_dir / f"{FIGURE_STEM}.png", dpi=600)
    fig.savefig(output_dir / f"{FIGURE_STEM}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    return geometry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Origin-ready recovery CSV")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT, help="figure output directory")
    args = parser.parse_args()
    data = load_data(args.input)
    geometry = render(data, args.output_dir)
    print(
        json.dumps(
            {
                "figure": FIGURE_STEM,
                "source_rows": data["source_rows"],
                "x_limits": geometry["x_limits_shared"],
                "alignment_verdict": geometry["alignment_verdict"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
