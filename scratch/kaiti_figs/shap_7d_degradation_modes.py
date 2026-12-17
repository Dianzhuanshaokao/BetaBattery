#!/usr/bin/env python
"""Explain simulated 7D interval LLI, LAM_NE and LAM_PE with TreeSHAP."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import shap
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from shap_physical import _load_7d


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_7d_identifiability import (  # noqa: E402
    CANDIDATE_RELATIVE,
    DATASET_RELATIVE,
    INDEX_RELATIVE,
    PRIOR_RELATIVE,
    _load_dataset,
    _mechanism_features,
)
from shap_7d_capacity_loss import (  # noqa: E402
    OUT,
    PARAMETER_LABELS,
    _beeswarm_offsets,
    _bold_mathtext,
    _parameter_percentiles,
    _register_fonts,
    _write_csv,
)
sys.path.insert(0, str(Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402


SEED = 20261117
BOOTSTRAP_CONFIG = {
    "n_estimators": 120,
    "max_depth": 12,
    "min_samples_leaf": 4,
    "max_features": 0.8,
    "n_jobs": 1,
    "random_state": SEED,
}
RESPONSES = (
    {
        "output_name": "LLI",
        "mechanism_name": "mcycle_delta_total_lithium_lost_mol",
        "title": "LLI increment",
        "xlabel": "SHAP contribution to LLI increment (µmol Li)",
        "unit": "µmol Li",
        "target_scale": 1e6,
        "interpretation": "recorded total lithium-loss increment over the interval",
    },
    {
        "output_name": "LAM_NE",
        "mechanism_name": "mcycle_delta_negative_lam_lithium_loss_mol",
        "title": "LAM_NE-associated lithium loss",
        "xlabel": "SHAP contribution to LAM_NE-associated Li loss (µmol Li)",
        "unit": "µmol Li",
        "target_scale": 1e6,
        "interpretation": "recorded lithium-loss increment associated with negative-electrode LAM",
    },
    {
        "output_name": "LAM_PE",
        "mechanism_name": "mcycle_delta_positive_lam_lithium_loss_mol",
        "title": "LAM_PE-associated lithium loss",
        "xlabel": "SHAP contribution to LAM_PE-associated Li loss (pmol Li)",
        "unit": "pmol Li",
        "target_scale": 1e12,
        "interpretation": "recorded lithium-loss increment associated with positive-electrode LAM",
    },
)


def _plot_response(summary: list[dict], response: dict, metadata: dict) -> None:
    stem = f"shap_7d_{response['output_name'].lower()}"
    expected = [OUT / f"{stem}.{extension}" for extension in ("png", "pdf", "tiff", "svg")]
    if any(path.exists() for path in expected):
        raise FileExistsError(f"refusing to overwrite existing outputs for {stem}")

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

    width_mm = 246.0
    height_mm = 210.0
    panel_mm = 150.0
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), constrained_layout=False)
    ax = fig.add_axes([46.0 / width_mm, 35.0 / height_mm,
                       panel_mm / width_mm, panel_mm / height_mm])
    cbar_gap, cbar_width = 18.0, 8.0
    cax = fig.add_axes([(46.0 + panel_mm + cbar_gap) / width_mm,
                        35.0 / height_mm, cbar_width / width_mm,
                        panel_mm / height_mm])

    cmap = plt.get_cmap("coolwarm")
    norm = Normalize(vmin=0.0, vmax=1.0)
    x_limit = max(float(metadata["x_limit_display"]), 0.5)
    for order, row in enumerate(summary):
        values = np.asarray(row["shap_values_display"], dtype=np.float64)
        percentiles = np.asarray(row["parameter_percentiles"], dtype=np.float64)
        offsets = _beeswarm_offsets(
            values, percentiles, x_limit,
            bin_count=min(80, max(30, int(math.sqrt(len(values))))),
        )
        ax.scatter(
            values, order + offsets, c=percentiles, cmap=cmap, norm=norm,
            s=22.0, alpha=0.72, linewidths=0, rasterized=True, zorder=2,
        )

    ax.axvline(0.0, color="#646464", linewidth=0.65, zorder=0)
    labels = [_bold_mathtext(PARAMETER_LABELS[row["parameter_name"]]) for row in summary]
    ax.set_yticks(np.arange(len(summary)))
    ax.set_yticklabels(labels, fontweight="bold", fontsize=20)
    ax.invert_yaxis()
    ax.set_xlim(-x_limit, x_limit)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
    ax.set_xlabel(response["xlabel"], labelpad=9, fontsize=22,
                  fontweight="bold", fontfamily=cjk)
    ax.tick_params(axis="y", length=0, pad=8, labelsize=20, width=2,
                   top=False, right=False, labeltop=False, labelright=False)
    ax.tick_params(axis="x", direction="out", pad=7, labelsize=20, width=2,
                   top=False, right=False, labeltop=False, labelright=False)
    for tick in ax.get_xticklabels():
        tick.set_fontweight("bold")
    ax.set_title(f"7D {response['title']} SHAP (n = 376)", pad=14,
                 fontsize=22, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(3)

    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[0, 1])
    colorbar.ax.set_yticklabels(["Low", "High"], fontsize=16, fontweight="bold")
    colorbar.ax.tick_params(labelsize=16, length=4, width=1.5, pad=5,
                            left=False, right=False)
    colorbar.outline.set_linewidth(2)
    model_r2 = float(metadata["output"]["r2"])
    fig.text(0.5, 0.035,
             f"100-cycle M/D/H interval; 12 held-out cells; RF test R²={model_r2:.3f}. "
             "Local model-derived changes; color: within-feature percentile.",
             ha="center", va="center", fontsize=11, color="#444444")
    alignment = require_matplotlib_panel_alignment(
        fig,
        axes=[ax],
        panel_ids=[response["output_name"]],
        row_groups=[],
        column_groups=[],
        json_out=OUT / f"{stem}.alignment.json",
        overlay_svg=OUT / f"{stem}.alignment.svg",
        require_panel_labels=False,
        strict=True,
    )
    fig.savefig(OUT / f"{stem}.svg")
    fig.savefig(OUT / f"{stem}.pdf", dpi=600)
    fig.savefig(OUT / f"{stem}.png", dpi=600)
    fig.savefig(OUT / f"{stem}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

    metadata.update({
        "figure_stem": stem,
        "figure_size_mm": [width_mm, height_mm],
        "plot_area_mm": [panel_mm, panel_mm],
        "axis_line_width_pt": 3,
        "tick_label_size_pt": 20,
        "axis_label_size_pt": 22,
        "title_size_pt": 22,
        "top_right_spines_visible": True,
        "top_right_ticks_visible": False,
        "colorbar_gap_mm": cbar_gap,
        "marker_area_pt2": 22.0,
        "alignment_verdict": alignment.get("verdict"),
        "x_axis_label": response["xlabel"],
        "font_requested_latin": "Arial",
        "font_used_latin": latin,
        "font_used_cjk": cjk,
        "inset": False,
        "panel_letters": False,
    })
    (OUT / f"{stem}.metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    data = _load_7d()
    audit = _load_dataset(
        ROOT, ROOT / DATASET_RELATIVE, ROOT / INDEX_RELATIVE,
        ROOT / PRIOR_RELATIVE,
    )
    if not np.array_equal(data["x"][:, :7], audit["theta"]):
        raise ValueError("7D TreeSHAP rows do not align with the audited mechanism rows")
    mechanisms, mechanism_names, mechanism_audit = _mechanism_features(audit)
    mechanism_index = {name: index for index, name in enumerate(mechanism_names)}
    mechanism_positions = [mechanism_index[row["mechanism_name"]] for row in RESPONSES]
    targets = mechanisms[:, mechanism_positions]
    if not np.isfinite(targets).all():
        raise ValueError("mechanism targets include non-finite values")

    train, test = data["train_mask"], data["eval_mask"]
    if int(train.sum()) != 1805 or int(test.sum()) != 376:
        raise ValueError(f"unexpected split sizes {int(train.sum())}/{int(test.sum())}")
    test_cells = {int(row["cell_id"]) for row in data["metadata"]}
    if len(test_cells) != 12:
        raise ValueError(f"expected twelve independent test cells, found {len(test_cells)}")

    x_train, x_test = data["x"][train], data["x"][test]
    feature_count = int(data["parameter_count"])
    model_options = data["surrogate_parameters"]
    all_rows, all_summary, all_metadata = [], [], []
    for target_index, response in enumerate(RESPONSES):
        scale = float(response["target_scale"])
        target_train_mol = targets[train, target_index]
        target_test_mol = targets[test, target_index]
        target_train_display = target_train_mol * scale
        target_test_display = target_test_mol * scale
        model = RandomForestRegressor(**model_options)
        model.fit(x_train, target_train_display)
        predicted_display = model.predict(x_test)
        predicted_mol = predicted_display / scale
        explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
        shap_all = np.asarray(explainer.shap_values(x_test), dtype=np.float64)
        base = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        if shap_all.shape != (len(x_test), data["x"].shape[1]):
            raise ValueError(f"unexpected SHAP dimensions for {response['output_name']}: {shap_all.shape}")
        additivity_display = float(np.max(np.abs(shap_all.sum(axis=1) + base - predicted_display)))
        if additivity_display > 1e-8:
            raise ValueError(
                f"TreeSHAP additivity error for {response['output_name']} is "
                f"{additivity_display:g} {response['unit']}"
            )

        parameter_values = x_test[:, :feature_count]
        parameter_percentiles = np.column_stack([
            _parameter_percentiles(parameter_values[:, index])
            for index in range(feature_count)
        ])
        parameter_shap = shap_all[:, :feature_count]
        summary = []
        for index, parameter_name in enumerate(data["parameter_names"]):
            summary.append({
                "output_name": response["output_name"],
                "parameter_name": parameter_name,
                "parameter_mathtext": PARAMETER_LABELS[parameter_name],
                "display_unit": response["unit"],
                "mean_abs_shap_display": float(np.mean(np.abs(parameter_shap[:, index]))),
                "mean_abs_shap_mol": float(np.mean(np.abs(parameter_shap[:, index]))) / scale,
                "mean_shap_display": float(np.mean(parameter_shap[:, index])),
                "shap_q05_display": float(np.quantile(parameter_shap[:, index], 0.05)),
                "shap_q95_display": float(np.quantile(parameter_shap[:, index], 0.95)),
                "shap_values_display": parameter_shap[:, index].tolist(),
                "parameter_percentiles": parameter_percentiles[:, index].tolist(),
            })
        summary.sort(key=lambda row: row["mean_abs_shap_display"], reverse=True)
        for rank, row in enumerate(summary, start=1):
            row["parameter_rank"] = rank

        row_index_by_sample = {
            int(meta["sample_id"]): position for position, meta in enumerate(data["metadata"])
        }
        output_rows = []
        x_limit = max(float(np.max(np.abs(parameter_shap)) * 1.04), 0.5)
        summary_by_name = {row["parameter_name"]: row for row in summary}
        y_by_name = {}
        for row in summary:
            offsets = _beeswarm_offsets(
                np.asarray(row["shap_values_display"]),
                np.asarray(row["parameter_percentiles"]), x_limit,
                bin_count=min(80, max(30, int(math.sqrt(len(x_test))))),
            )
            y_by_name[row["parameter_name"]] = row["parameter_rank"] - 1 + offsets
        for row_index, meta in enumerate(data["metadata"]):
            for parameter_index, parameter_name in enumerate(data["parameter_names"]):
                output_rows.append({
                    "output_name": response["output_name"],
                    "cell_id": int(meta["cell_id"]),
                    "sample_id": int(meta["sample_id"]),
                    "start_rpt_cycle": int(meta["start_rpt_cycle"]),
                    "end_rpt_cycle": int(meta["end_rpt_cycle"]),
                    "split": "test",
                    "parameter_name_en": parameter_name,
                    "parameter_mathtext": PARAMETER_LABELS[parameter_name],
                    "parameter_value_log10": float(parameter_values[row_index, parameter_index]),
                    "parameter_percentile": float(parameter_percentiles[row_index, parameter_index]),
                    "target_value_mol": float(target_test_mol[row_index]),
                    "target_value_display": float(target_test_display[row_index]),
                    "display_unit": response["unit"],
                    "predicted_target_mol": float(predicted_mol[row_index]),
                    "shap_value_mol": float(shap_all[row_index, parameter_index] / scale),
                    "shap_value_display": float(parameter_shap[row_index, parameter_index]),
                    "mean_abs_shap_display": summary_by_name[parameter_name]["mean_abs_shap_display"],
                    "parameter_rank": summary_by_name[parameter_name]["parameter_rank"],
                    "beeswarm_y": float(y_by_name[parameter_name][row_index]),
                    "panel_x_limit_display": x_limit,
                    "pore_volume_scope": "accessible_domain_only",
                })
        all_rows.extend(output_rows)
        all_summary.extend([
            {key: value for key, value in row.items()
             if key not in ("shap_values_display", "parameter_percentiles")}
            for row in summary
        ])
        output_metadata = {
            **response,
            "n_train_rows": int(train.sum()),
            "n_test_rows": int(test.sum()),
            "n_test_cells": len(test_cells),
            "r2": float(r2_score(target_test_mol, predicted_mol)),
            "mae_mol": float(mean_absolute_error(target_test_mol, predicted_mol)),
            "mae_display": float(mean_absolute_error(target_test_display, predicted_display)),
            "shap_additivity_error_display": additivity_display,
            "shap_additivity_error_mol": additivity_display / scale,
            "x_limit_display": x_limit,
            "target_scope": "recorded accessible-domain model change; not conserved whole-cell cumulative amount",
        }
        _plot_response(summary, response, {
            "domain": "7D",
            "feature_names": data["feature_names"],
            "parameter_names": data["parameter_names"],
            "model": model_options,
            "feature_perturbation": "tree_path_dependent",
            "shap_version": shap.__version__,
            "parameter_truth_available": False,
            "x_limit_display": output_metadata["x_limit_display"],
            "output": output_metadata,
        })
        all_metadata.append(output_metadata)
        print(json.dumps(output_metadata, ensure_ascii=False, indent=2), flush=True)

    _write_csv(OUT / "shap_7d_degradation_modes_samples_origin.csv", all_rows)
    _write_csv(OUT / "shap_7d_degradation_modes_summary_origin.csv", all_summary)
    retained_audit = [row for row in mechanism_audit
                      if row["feature_name"] in {item["mechanism_name"] for item in RESPONSES}]
    _write_csv(OUT / "shap_7d_degradation_modes_source_audit.csv", retained_audit)
    (OUT / "shap_7d_degradation_modes_metadata.json").write_text(
        json.dumps({
            "domain": "7D",
            "target_count": len(RESPONSES),
            "results": all_metadata,
            "sample_count": len(data["x"]),
            "source_semantics": "paired first/last accepted m_cycle endpoint values within each interval",
            "pore_volume_scope": "accessible_domain_only",
            "whole_cell_cumulative_amount_claimed": False,
            "lam_definition": "lithium-loss amount associated with LAM_NE or LAM_PE, mol Li; not LAM percentage",
            "parameter_truth_available": False,
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(all_rows)} sample SHAP rows and {len(all_summary)} summaries", flush=True)


if __name__ == "__main__":
    main()
