#!/usr/bin/env python3
"""Analyze completed Issue #39 continuous-history twin RPT pairing runs.

Reads run_summary.json, full_report.json and the diagnostics bundle produced by
issue39_twin_rpt.py; writes a combined JSON/CSV summary and static PNG figures.
Mechanism-only synthetic/historical runs are labelled; no formal cross-cell
calibration or prediction claim is emitted.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cccv_simulation.issue39_twin import calculate_pairing_effects  # noqa: E402


PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ARM_COLORS = {
    "u0_uniform_k0": PALETTE[0],
    "t1_twin_r1": PALETTE[1],
    "t2_twin_r4": PALETTE[2],
    "t3_twin_lambda3": PALETTE[3],
    "u3_uniform_lambda3": PALETTE[4],
    "u3_recal_uniform": PALETTE[5],
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _diagnostics_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = {}
            for key, value in raw.items():
                if value is None or value == "":
                    row[key] = None
                    continue
                try:
                    row[key] = float(value)
                except ValueError:
                    row[key] = value
            rows.append(row)
    return rows


def _rpt_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in report.get("arms", []):
        records = []
        for rpt in arm.get("rpt_records", []) or []:
            full_discharge = {}
            pulse_discharge = []
            max_share_dev = None
            weights = [float(w) for w in arm.get("weights", [1.0])]
            for batch in rpt.get("batches", []) or []:
                kind = str(batch.get("kind"))
                mode = batch.get("mode_c_rate")
                if kind == "full_discharge":
                    full_discharge[f"{float(mode):g}"] = float(batch.get("batch_discharge_mah", float("nan")))
                if kind == "pulse_point":
                    pulse_discharge.append(float(batch.get("batch_discharge_mah", float("nan"))))
                end_branch = (batch.get("end_diagnostics") or {}).get("branches", []) or []
                for b, w in zip(end_branch, weights):
                    share = b.get("current_share")
                    if share is not None:
                        dev = abs(float(share) - w)
                        max_share_dev = dev if max_share_dev is None else max(max_share_dev, dev)
            records.append(
                {
                    "rpt_cycle": int(rpt.get("rpt_cycle")),
                    "status": rpt.get("status"),
                    "full_rpt_protocol_complete": bool(rpt.get("full_rpt_protocol_complete")),
                    "batch_count": int(rpt.get("batch_count", len(rpt.get("batches", []) or []))),
                    "total_discharge_mah": float(rpt.get("total_discharge_mah", float("nan"))),
                    "total_charge_mah": float(rpt.get("total_charge_mah", float("nan"))),
                    "full_discharge_mah_by_mode": full_discharge,
                    "pulse_discharge_sum_mah": float(np.sum(pulse_discharge)) if pulse_discharge else None,
                    "max_abs_share_minus_weight": max_share_dev,
                }
            )
        out[str(arm.get("name"))] = records
    return out


def _write_plot(path: Path, fig: Any) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)


def _plot_run(label: str, run: Mapping[str, Any], rows: list[dict[str, Any]], output_dir: Path) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = list(run["capacity_by_arm"])
    cycles = np.asarray(run["cycles"], dtype=float)
    info = run["summary"]
    tier = str(info.get("lineage_tier"))
    history = str(info.get("protocol_history"))
    cell_id = info.get("checkpoint_attestation", {}).get("cell_id")
    title = f"{label} | cell {cell_id} | {history} | {tier}"
    outputs: dict[str, str] = {}

    # 1. capacity trajectories + offset from U0 (small-effect arms overlap on absolute scale)
    rpt_cycles = sorted({int(r) for recs in run["rpt_summary"].values() for r in (x["rpt_cycle"] for x in recs)})
    u0_name = "u0_uniform_k0" if "u0_uniform_k0" in run["capacity_by_arm"] else None
    if u0_name is not None:
        fig, (ax, ax_diff) = plt.subplots(2, 1, figsize=(8.8, 6.8), sharex=True)
    else:
        fig, ax = plt.subplots(figsize=(8.8, 4.8))
        ax_diff = None
    u0_caps = np.asarray(run["capacity_by_arm"][u0_name], dtype=float) if u0_name else None
    for arm in arms:
        caps = np.asarray(run["capacity_by_arm"][arm], dtype=float)
        ax.plot(cycles, caps, lw=1.8, color=ARM_COLORS.get(arm, PALETTE[0]), label=arm)
        if ax_diff is not None and u0_caps is not None and arm != u0_name:
            ax_diff.plot(cycles, caps - u0_caps, lw=1.6, color=ARM_COLORS.get(arm, PALETTE[0]), label=arm + " - U0")
    for rc in rpt_cycles:
        ax.axvline(rc, color="#9c9c9c", lw=0.8, ls="--", zorder=0)
        if ax_diff is not None:
            ax_diff.axvline(rc, color="#9c9c9c", lw=0.8, ls="--", zorder=0)
    ax.set_ylabel("1C discharge capacity (mAh)")
    ax.set_title(title + " — continuous 1C capacity")
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.legend(fontsize=7, frameon=False, loc="best")
    if ax_diff is not None:
        ax_diff.axhline(0.0, color="#666666", lw=0.7, zorder=0)
        ax_diff.set_xlabel("Cycle")
        ax_diff.set_ylabel("Capacity minus U0 (mAh)")
        ax_diff.set_title("Arm capacity offset from U0 (small spatial/mean effects)", fontsize=9)
        ax_diff.grid(True, color="#e6e6e6", lw=0.6)
        ax_diff.legend(fontsize=7, frameon=False, loc="best")
    p1 = output_dir / f"{label}_continuous_capacities.png"
    _write_plot(p1, fig)
    outputs["capacities_png"] = str(p1)

    # 2. mean coefficient vs spatial effects using cumulative loss L = Q_start - Q_cycle
    loss = {arm: np.asarray(run["capacity_by_arm"][arm], dtype=float)[0] - np.asarray(run["capacity_by_arm"][arm], dtype=float) for arm in arms}
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 6.4), sharex=True)
    ax_top, ax_bot = axes
    if "u3_uniform_lambda3" in loss and "u0_uniform_k0" in loss:
        ax_top.plot(cycles, loss["u3_uniform_lambda3"] - loss["u0_uniform_k0"], lw=2.0,
                    color=ARM_COLORS["u3_uniform_lambda3"], label="L(U3) - L(U0): mean coefficient")
    if "t2_twin_r4" in loss and "u0_uniform_k0" in loss:
        ax_top.plot(cycles, loss["t2_twin_r4"] - loss["u0_uniform_k0"], lw=1.8,
                    color=ARM_COLORS["t2_twin_r4"], label="L(T2 r4) - L(U0): fixed-mean twin")
    if "t3_twin_lambda3" in loss and "u3_uniform_lambda3" in loss:
        spatial = loss["t3_twin_lambda3"] - loss["u3_uniform_lambda3"]
        ax_bot.plot(cycles, spatial, lw=2.0, color=ARM_COLORS["t3_twin_lambda3"],
                    label="L(T3 λ3) - L(U3): spatial increment")
        ax_bot.annotate(f"final {spatial[-1]:+.3e} mAh", xy=(cycles[-1], spatial[-1]), xytext=(4, 0),
                        textcoords="offset points", fontsize=7, va="center")
    if "t1_twin_r1" in loss and "u0_uniform_k0" in loss:
        same = loss["t1_twin_r1"] - loss["u0_uniform_k0"]
        ax_bot.plot(cycles, same, lw=1.5, ls="--", color=ARM_COLORS["t1_twin_r1"],
                    label="L(T1) - L(U0): same-parameter check")
    ax_top.set_ylabel("Loss difference (mAh)")
    ax_top.set_title(title + " — paired loss effects")
    ax_top.grid(True, color="#e6e6e6", lw=0.6)
    ax_bot.set_xlabel("Cycle")
    ax_bot.set_ylabel("Spatial / consistency (mAh)")
    ax_bot.grid(True, color="#e6e6e6", lw=0.6)
    for ax in axes:
        ax.legend(fontsize=7, frameon=False, loc="best")
        ax.margins(x=0.12)
    p2 = output_dir / f"{label}_pairing_effects.png"
    _write_plot(p2, fig)
    outputs["pairing_effects_png"] = str(p2)

    # 3. causal diagnostics (from diagnostics CSV)
    arm_rows = {arm: [r for r in rows if r.get("arm") == arm] for arm in arms}
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.6), sharex=True)
    panels = [
        (axes[0, 0], "max_abs_share_minus_weight", "max |branch share - weight|", "current share deviation"),
        (axes[0, 1], "b1_plating_overpotential_min_v", "min plating overpotential (V) [branch B]", "plating overpotential"),
        (axes[1, 0], "b1_lam_loss_mol", "branch B LAM loss (mol)", "local mechanical LAM loss"),
        (axes[1, 1], "b1_wetting_fraction_share_minus_weight", "branch B wetting share - weight", "wetting boundary"),
    ]
    for ax, key, ylabel, subtitle in panels:
        for arm in arms:
            subset = arm_rows.get(arm, [])
            if not subset:
                continue
            xs = [float(r["cycle"]) for r in subset if r.get(key) is not None]
            ys = [float(r[key]) for r in subset if r.get(key) is not None]
            if not xs:
                continue
            ax.plot(xs, ys, lw=1.8, color=ARM_COLORS.get(arm, PALETTE[0]), label=arm)
        ax.set_title(subtitle, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.grid(True, color="#e6e6e6", lw=0.6)
    axes[1, 0].set_xlabel("Cycle")
    axes[1, 1].set_xlabel("Cycle")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(5, len(labels)), frameon=False, fontsize=7)
    fig.suptitle(title + " — causal diagnostics", fontsize=10)
    p3 = output_dir / f"{label}_mechanism_diagnostics.png"
    _write_plot(p3, fig)
    outputs["mechanism_diagnostics_png"] = str(p3)
    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="LABEL::/absolute/path/to/run_dir")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        print(json.dumps({"status": "rejected", "error": f"refusing to overwrite {output_dir}"}))
        return 3
    specs = []
    for item in args.run:
        if "::" not in item:
            print(json.dumps({"status": "rejected", "error": f"bad --run item (need LABEL::PATH): {item}"}))
            return 2
        label, path = item.split("::", 1)
        specs.append((label.strip(), Path(path).expanduser().resolve()))
    if any(not label for label, _ in specs):
        print(json.dumps({"status": "rejected", "error": "empty run label"}))
        return 2
    if len({label for label, _ in specs}) != len(specs):
        print(json.dumps({"status": "rejected", "error": "duplicate run labels"}))
        return 2
    output_dir.mkdir(parents=True)
    combined: dict[str, Any] = {
        "schema_version": 1,
        "artifact_kind": "issue39_continuous_pairing_combined_analysis",
        "note": "synthetic_reference_mechanism and historical_mechanism outputs are mechanism-only; not formal clean Dev51 calibration/prediction",
        "runs": [],
    }
    combined_rows: list[dict[str, Any]] = []
    for label, run_dir in specs:
        summary_path = run_dir / "run_summary.json"
        report_path = run_dir / "full_report.json"
        diag_summary_path = run_dir / "diagnostics" / "issue39_twin_diagnostics_summary.json"
        diag_csv_path = run_dir / "diagnostics" / "issue39_twin_diagnostics.csv"
        for path in (summary_path, report_path, diag_summary_path, diag_csv_path):
            if not path.is_file():
                print(json.dumps({"status": "rejected", "error": f"missing required output: {path}"}))
                return 3
        summary = _load_json(summary_path)
        report = _load_json(report_path)
        diag_summary = _load_json(diag_summary_path)
        rows = _diagnostics_rows(diag_csv_path)
        capacity_by_arm = {}
        cycles_ref = None
        for arm in report.get("arms", []):
            cycles = [int(c["cycle_number"]) for c in arm.get("cycles", [])]
            if cycles_ref is None:
                cycles_ref = cycles
            elif cycles != cycles_ref:
                print(json.dumps({"status": "rejected", "error": f"cycle mismatch across arms in {run_dir}"}))
                return 3
            capacity_by_arm[str(arm["name"])] = [float(c["discharge_capacity_mah"]) for c in arm.get("cycles", [])]
        if cycles_ref is None:
            print(json.dumps({"status": "rejected", "error": f"no arms in {report_path}"}))
            return 3
        effects = calculate_pairing_effects(capacity_by_arm, summary.get("pairing_config", {}))
        run = {
            "label": label,
            "run_dir": str(run_dir),
            "summary": summary,
            "cycles": cycles_ref,
            "capacity_by_arm": capacity_by_arm,
            "pairing_effects": effects,
            "diagnostics_summary": diag_summary,
            "rpt_summary": _rpt_summary(report),
        }
        plots = _plot_run(label, run, rows, output_dir)
        run_entry = {
            "label": label,
            "run_dir": str(run_dir),
            "cell_id": summary.get("checkpoint_attestation", {}).get("cell_id"),
            "protocol_history": summary.get("protocol_history"),
            "end_cycle": summary.get("end_cycle"),
            "lineage_tier": summary.get("lineage_tier"),
            "lineage_label": summary.get("lineage_label"),
            "formal_calibration_allowed": bool(summary.get("formal_calibration_allowed", False)),
            "solver_numerics": summary.get("solver_numerics"),
            "pairing_effects": effects,
            "conservation": diag_summary.get("conservation"),
            "rpt_summary": run["rpt_summary"],
            "plots": plots,
        }
        combined["runs"].append(run_entry)
        for row in rows:
            row_copy = dict(row)
            row_copy["run_label"] = label
            row_copy["cell_id"] = run_entry["cell_id"]
            row_copy["lineage_tier"] = run_entry["lineage_tier"]
            combined_rows.append(row_copy)
    combined_path = output_dir / "continuous_pairing_combined_summary.json"
    combined_path.write_text(json.dumps(combined, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    csv_path = output_dir / "continuous_pairing_timeseries.csv"
    fieldnames: list[str] = []
    for row in combined_rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(combined_rows)
    print(json.dumps({"status": "completed", "output_dir": str(output_dir), "summary": str(combined_path), "runs": [r["label"] for r in combined["runs"]]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
