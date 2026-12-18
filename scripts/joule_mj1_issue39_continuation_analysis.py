#!/usr/bin/env python3
"""Merge and analyze Issue #39 Cell55 101-339 run with per-arm 340-458 continuations."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cccv_simulation.issue39_twin import calculate_pairing_effects  # noqa: E402
from cccv_simulation.issue39_twin_rpt import _rpt_conservation_summary  # noqa: E402

PALETTE = {
    "u0_uniform_k0": "#257de0",
    "t1_twin_r1": "#f47230",
    "t2_twin_r4": "#00b894",
    "t3_twin_lambda3": "#f2a600",
    "u3_uniform_lambda3": "#ee7fac",
}


def _load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _window_fit(cycles: list[int], values: list[float], start: int, end: int) -> dict:
    xs = np.asarray([c for c in cycles if start <= c <= end], dtype=float)
    ys = np.asarray([v for c, v in zip(cycles, values) if start <= c <= end], dtype=float)
    out = {"window": [start, end], "n": int(xs.size)}
    if xs.size:
        out["first"] = float(ys[0])
        out["last"] = float(ys[-1])
        out["loss_mah"] = float(ys[0] - ys[-1])
        out["linear_slope_mah_per_cycle"] = float(np.polyfit(xs, ys, 1)[0]) if xs.size >= 2 else None
        out["quadratic_coefficient_mah_per_cycle2"] = float(np.polyfit(xs - xs[0], ys, 2)[0]) if xs.size >= 3 else None
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-run-dir", type=Path, required=True)
    parser.add_argument("--continuation-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    original_dir = args.original_run_dir.expanduser().resolve()
    cont_root = args.continuation_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        print(json.dumps({"status": "rejected", "error": f"refusing to overwrite {output_dir}"}))
        return 3
    original_summary = _load_json(original_dir / "run_summary.json")
    original_report = _load_json(original_dir / "full_report.json")
    original_arms = {str(a["name"]): a for a in original_report["arms"]}
    merged_arms = []
    continuation_meta = {}
    rpt_conservation_all = []
    for name, orig_arm in original_arms.items():
        cont_dir = cont_root / name
        cont_summary_path = cont_dir / "run_summary.json"
        cont_report_path = cont_dir / "full_report.json"
        if not cont_summary_path.is_file() or not cont_report_path.is_file():
            print(json.dumps({"status": "rejected", "error": f"missing continuation output for {name}: {cont_dir}"}))
            return 3
        cont_summary = _load_json(cont_summary_path)
        cont_report = _load_json(cont_report_path)
        cont_arm = cont_report["arms"][0]
        if str(cont_arm["name"]) != name:
            print(json.dumps({"status": "rejected", "error": f"arm mismatch in {cont_dir}"}))
            return 3
        orig_cycles = [int(c["cycle_number"]) for c in orig_arm["cycles"]]
        cont_cycles = [int(c["cycle_number"]) for c in cont_arm["cycles"]]
        expected = list(range(orig_cycles[0], cont_cycles[-1] + 1))
        if orig_cycles + cont_cycles != expected:
            print(json.dumps({"status": "rejected", "error": f"non-contiguous merged cycles for {name}"}))
            return 3
        meta = cont_summary["continuation"]
        if int(meta["resume_last_cycle"]) != orig_cycles[-1] or int(meta["next_cycle"]) != cont_cycles[0]:
            print(json.dumps({"status": "rejected", "error": f"continuation boundary mismatch for {name}"}))
            return 3
        if cont_summary.get("lineage_tier") != original_summary.get("lineage_tier") or cont_summary.get("lineage_label") != original_summary.get("lineage_label"):
            print(json.dumps({"status": "rejected", "error": f"lineage mismatch for {name}"}))
            return 3
        merged_arms.append(
            {
                "name": name,
                "weights": list(orig_arm["weights"]),
                "lam_values": list(orig_arm["lam_values"]),
                "initial_diagnostics": orig_arm.get("initial_diagnostics"),
                "cycles": list(orig_arm["cycles"]) + list(cont_arm["cycles"]),
                "rpt_records": list(orig_arm.get("rpt_records", [])) + list(cont_arm.get("rpt_records", [])),
                "wall_time_s": float(orig_arm.get("wall_time_s", 0.0)) + float(cont_arm.get("wall_time_s", 0.0)),
            }
        )
        continuation_meta[name] = {
            "continuation_dir": str(cont_dir),
            "resume_state_path": meta.get("resume_state_path"),
            "resume_state_npz_sha256": meta.get("resume_state_npz_sha256"),
            "resume_last_cycle": meta.get("resume_last_cycle"),
            "new_cycle_range": [cont_cycles[0], cont_cycles[-1]],
            "rpt_conservation": cont_summary.get("rpt_conservation"),
        }
        rpt_conservation_all.append({"arm": name, **(cont_summary.get("rpt_conservation") or {})})
    merged_report = {"arms": merged_arms}
    config = original_summary["pairing_config"]
    # Diagnostics bundle creates output_dir/diagnostics; output_dir itself must exist first.
    output_dir.mkdir(parents=True)
    from cccv_simulation.issue39_twin import write_diagnostic_bundle

    diagnostics = write_diagnostic_bundle(merged_report, output_dir / "diagnostics", config=config)
    capacities = {a["name"]: [float(c["discharge_capacity_mah"]) for c in a["cycles"]] for a in merged_arms}
    effects = calculate_pairing_effects(capacities, config)
    cycles = [int(c["cycle_number"]) for c in merged_arms[0]["cycles"]]
    window_fits = {}
    for arm in merged_arms:
        caps = capacities[arm["name"]]
        window_fits[arm["name"]] = {
            "101_339_existing": _window_fit(cycles, caps, 101, 339),
            "340_458_continuation": _window_fit(cycles, caps, 340, 458),
            "101_427_pre_knee": _window_fit(cycles, caps, 101, 427),
            "428_458_post_knee_30": _window_fit(cycles, caps, 428, 458),
            "101_400_before_rpt400": _window_fit(cycles, caps, 101, 400),
            "401_458_after_rpt400": _window_fit(cycles, caps, 401, 458),
        }
    # Numerical consistency T1-U0 and RPT effects
    u0 = capacities["u0_uniform_k0"]
    t1 = capacities["t1_twin_r1"]
    t1_diff = [float(a - b) for a, b in zip(t1, u0)]
    numerical_scale = {
        "t1_minus_u0_max_abs_mah": float(np.max(np.abs(t1_diff))),
        "t1_minus_u0_final_mah": float(t1_diff[-1]),
        "t1_minus_u0_max_abs_post400_mah": float(np.max(np.abs(t1_diff[299:]))),
    }
    rpt_effects = []
    for arm in merged_arms:
        for rpt in arm.get("rpt_records", []):
            if int(rpt["rpt_cycle"]) == 400:
                full_discharge = {}
                for batch in rpt.get("batches", []):
                    if batch.get("kind") == "full_discharge":
                        full_discharge[f"{float(batch['mode_c_rate']):g}"] = float(batch["batch_discharge_mah"])
                rpt_effects.append(
                    {
                        "arm": arm["name"],
                        "rpt_cycle": 400,
                        "batch_count": int(rpt["batch_count"]),
                        "status": rpt["status"],
                        "full_rpt_protocol_complete": bool(rpt["full_rpt_protocol_complete"]),
                        "total_discharge_mah": float(rpt["total_discharge_mah"]),
                        "full_discharge_mah_by_mode": full_discharge,
                    }
                )
    def rpt_value(arm: str, rpt_cycle: int, mode: str):
        for arm_entry in merged_arms:
            if arm_entry["name"] != arm:
                continue
            for rpt in arm_entry.get("rpt_records", []):
                if int(rpt["rpt_cycle"]) != rpt_cycle:
                    continue
                for batch in rpt.get("batches", []):
                    if batch.get("kind") == "full_discharge" and abs(float(batch["mode_c_rate"]) - float(mode)) < 1e-12:
                        return float(batch["batch_discharge_mah"])
        return None
    rpt_pair_differences = {}
    for rpt_cycle in (200, 300, 400):
        for mode in ("0.1", "0.5"):
            u0v = rpt_value("u0_uniform_k0", rpt_cycle, mode)
            u3v = rpt_value("u3_uniform_lambda3", rpt_cycle, mode)
            t3v = rpt_value("t3_twin_lambda3", rpt_cycle, mode)
            if None in (u0v, u3v, t3v):
                continue
            rpt_pair_differences[f"rpt{rpt_cycle}_{mode}C"] = {
                "u0": u0v,
                "u3": u3v,
                "t3": t3v,
                "mean_coefficient_U3_minus_U0_mah": float(u3v - u0v),
                "spatial_T3_minus_U3_mah": float(t3v - u3v),
            }
    # Causal diagnostics rows from merged CSV
    rows = []
    with (output_dir / "diagnostics" / "issue39_twin_diagnostics.csv").open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row = {}
            for key, value in raw.items():
                if value in (None, ""):
                    row[key] = None
                else:
                    try:
                        row[key] = float(value)
                    except ValueError:
                        row[key] = value
            rows.append(row)
    def arm_row(arm: str, cycle: int):
        for row in rows:
            if row.get("arm") == arm and int(row["cycle"]) == cycle:
                return row
        return None
    causal = {}
    for arm in ("t3_twin_lambda3", "t2_twin_r4", "t1_twin_r1", "u3_uniform_lambda3", "u0_uniform_k0"):
        first = arm_row(arm, 101)
        pre400 = arm_row(arm, 400)
        post400 = arm_row(arm, 401)
        knee = arm_row(arm, 428)
        last = arm_row(arm, 458)
        entry = {"first_cycle101": first, "cycle400": pre400, "cycle401_after_rpt400": post400, "cycle428": knee, "last_cycle458": last}
        # normalized load proxy for twin branches relative cycle101
        if first is not None and last is not None:
            proxies = {}
            for b in (0, 1):
                w_key = f"b{b}_active_material_mean"
                s_key = f"b{b}_current_share"
                if first.get(w_key) and last.get(w_key) and last.get(s_key) is not None:
                    weight = float(merged_arms[0]["weights"][b]) if b < len(merged_arms[0]["weights"]) else None
                    arms_weights = next((list(a["weights"]) for a in merged_arms if a["name"] == arm), [1.0] * 2)
                    weight = float(arms_weights[b]) if b < len(arms_weights) else 1.0
                    proxies[f"branch{b}_relative_unit_active_load"] = float(
                        (float(last[s_key]) / weight) / (float(last[w_key]) / float(first[w_key]))
                    )
                    proxies[f"branch{b}_share_weight_ratio"] = float((float(last[s_key]) / weight))
            entry["normalized_load_last"] = proxies
        causal[arm] = entry
    merged_summary = {
        "schema_version": 1,
        "experiment": "issue39_cell55_continuation_merged_analysis",
        "original_run_dir": str(original_dir),
        "continuation_root": str(cont_root),
        "checkpoint_attestation": original_summary["checkpoint_attestation"],
        "lineage_tier": original_summary.get("lineage_tier"),
        "lineage_label": original_summary.get("lineage_label"),
        "formal_calibration_allowed": bool(original_summary.get("formal_calibration_allowed", False)),
        "protocol_history": original_summary.get("protocol_history"),
        "cycles": [cycles[0], cycles[-1]],
        "cycle_count": len(cycles),
        "continuation_provenance": continuation_meta,
        "solver_numerics": original_summary.get("solver_numerics"),
        "pairing_effects": effects,
        "window_fits": window_fits,
        "numerical_consistency_scale": numerical_scale,
        "rpt400_full_discharge": rpt_effects,
        "rpt_pair_differences": rpt_pair_differences,
        "rpt_conservation_all_arms": rpt_conservation_all,
        "diagnostics_conservation": diagnostics.get("conservation"),
        "causal_selected": causal,
        "note": "Cell55 historical Stage-A RPT100 lineage-limited mechanism run, f=0.2 lambda=1,3; cycles1-100 history missing; not formal clean prediction.",
    }
    (output_dir / "run_summary.json").write_text(json.dumps(merged_summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    (output_dir / "full_report.json").write_text(json.dumps(merged_report, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    # Plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, ax_diff) = plt.subplots(2, 1, figsize=(9.2, 7.0), sharex=True)
    u0_caps = np.asarray(capacities["u0_uniform_k0"], dtype=float)
    for arm in capacities:
        caps = np.asarray(capacities[arm], dtype=float)
        ax.plot(cycles, caps, lw=1.8, color=PALETTE.get(arm, "#257de0"), label=arm)
        if arm != "u0_uniform_k0":
            ax_diff.plot(cycles, caps - u0_caps, lw=1.6, color=PALETTE.get(arm, "#257de0"), label=arm + " - U0")
    for rpt_cycle in (200, 300, 400):
        ax.axvline(rpt_cycle, color="#9c9c9c", ls="--", lw=0.8)
        ax_diff.axvline(rpt_cycle, color="#9c9c9c", ls="--", lw=0.8)
    ax.axvline(427.5, color="#ec4647", ls=":", lw=1.0, label="measured knee ~427.5")
    ax_diff.axvline(427.5, color="#ec4647", ls=":", lw=1.0)
    ax.set_ylabel("1C discharge capacity (mAh)")
    ax.set_title("Cell55 historical DHMMM continuous 101-458 RPT pairing (f=0.2, lambda=3)")
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.legend(fontsize=7, frameon=False)
    ax_diff.axhline(0.0, color="#666666", lw=0.7)
    ax_diff.set_xlabel("Cycle")
    ax_diff.set_ylabel("Capacity minus U0 (mAh)")
    ax_diff.grid(True, color="#e6e6e6", lw=0.6)
    ax_diff.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "cell55_101_458_capacities.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    # paired effects
    loss = {arm: np.asarray(capacities[arm], dtype=float)[0] - np.asarray(capacities[arm], dtype=float) for arm in capacities}
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 6.4), sharex=True)
    ax, bx = axes
    ax.plot(cycles, loss["u3_uniform_lambda3"] - loss["u0_uniform_k0"], lw=2.0, color=PALETTE["u3_uniform_lambda3"], label="mean coefficient L(U3)-L(U0)")
    ax.plot(cycles, loss["t2_twin_r4"] - loss["u0_uniform_k0"], lw=1.8, color=PALETTE["t2_twin_r4"], label="T2 fixed-mean L(T2)-L(U0)")
    bx.plot(cycles, loss["t3_twin_lambda3"] - loss["u3_uniform_lambda3"], lw=2.0, color=PALETTE["t3_twin_lambda3"], label="spatial L(T3)-L(U3)")
    bx.plot(cycles, loss["t1_twin_r1"] - loss["u0_uniform_k0"], lw=1.4, ls="--", color=PALETTE["t1_twin_r1"], label="same-param L(T1)-L(U0)")
    for rpt_cycle in (200, 300, 400):
        ax.axvline(rpt_cycle, color="#9c9c9c", ls="--", lw=0.8)
        bx.axvline(rpt_cycle, color="#9c9c9c", ls="--", lw=0.8)
    ax.axvline(427.5, color="#ec4647", ls=":", lw=1.0)
    bx.axvline(427.5, color="#ec4647", ls=":", lw=1.0)
    ax.set_ylabel("Loss difference (mAh)")
    ax.set_title("Cell55 DHMMM 101-458 paired loss effects (historical mechanism only)")
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.legend(fontsize=7, frameon=False)
    bx.set_xlabel("Cycle")
    bx.set_ylabel("Spatial / consistency (mAh)")
    bx.grid(True, color="#e6e6e6", lw=0.6)
    bx.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "cell55_101_458_pairing_effects.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    # causal diagnostics figure for twin arms (local LAM, normalized active load, share, plating, wetting)
    fig, axes = plt.subplots(3, 2, figsize=(10.2, 9.2), sharex=True)
    twin_arms = ("t3_twin_lambda3", "t2_twin_r4", "t1_twin_r1")
    arm_weights = {a["name"]: list(a["weights"]) for a in merged_arms}
    base_active = {}
    for arm in twin_arms:
        r101 = arm_row(arm, 101)
        if r101 is not None:
            base_active[arm] = [r101.get("b0_active_material_mean"), r101.get("b1_active_material_mean")]
    panels = [
        (axes[0, 0], "max_abs_share_minus_weight", "max |share - weight|", "branch current share deviation", None),
        (axes[0, 1], None, "relative unit active load (branch B)", "local normalized active-material load", "load"),
        (axes[1, 0], "b1_lam_areal_increment_mol_per_weight", "branch B LAM per weight (mol)", "local mechanical LAM", None),
        (axes[1, 1], "b1_plating_overpotential_min_v", "min plating overpotential (V)", "plating overpotential", None),
        (axes[2, 0], "b1_wetting_fraction_share_minus_weight", "branch B wetting share - weight", "wetting boundary", None),
        (axes[2, 1], "b1_active_material_change", "branch B active material change", "active material loss", None),
    ]
    for ax, key, ylabel, subtitle, special in panels:
        for arm in twin_arms:
            subset = [row for row in rows if row.get("arm") == arm]
            if special == "load":
                xs, ys = [], []
                w = arm_weights[arm][1]
                base = base_active.get(arm, [None, None])[1]
                if base is None:
                    continue
                for row in subset:
                    share = row.get("b1_current_share")
                    active = row.get("b1_active_material_mean")
                    if share is None or active is None:
                        continue
                    xs.append(float(row["cycle"]))
                    ys.append(float((float(share) / w) / (float(active) / float(base))))
            else:
                xs = [float(r["cycle"]) for r in subset if r.get(key) is not None]
                ys = [float(r[key]) for r in subset if r.get(key) is not None]
            if xs:
                ax.plot(xs, ys, lw=1.7, color=PALETTE.get(arm, "#257de0"), label=arm)
        for rpt_cycle in (200, 300, 400):
            ax.axvline(rpt_cycle, color="#9c9c9c", ls="--", lw=0.8)
        ax.axvline(427.5, color="#ec4647", ls=":", lw=1.0)
        ax.set_title(subtitle, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.grid(True, color="#e6e6e6", lw=0.6)
    axes[2, 0].set_xlabel("Cycle")
    axes[2, 1].set_xlabel("Cycle")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=7)
    fig.suptitle("Cell55 DHMMM 101-458 twin causal diagnostics (historical mechanism only)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_dir / "cell55_101_458_mechanism_diagnostics.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(json.dumps({"status": "completed", "output_dir": str(output_dir), "cycles": [cycles[0], cycles[-1]], "arms": list(capacities)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
