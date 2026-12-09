"""S3 physics evidence: per-cell/protocol 1C trajectory + 7D anchor inverse mapping.

Reads only development-cell artefacts already archived in ``results/`` and the
registered observation data. No DFN/HPC forward, no validation/test read, no
scientific-contract change. Produces a JSON evidence bundle, static figures and
a summary under ``round3/physics/``.

The entry point is read-only with respect to every source artefact it does not
own; the only files it writes are inside ``--output-dir``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

DATA = Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data")).expanduser().resolve()
RESULTS = Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results")).expanduser().resolve()

from cccv_simulation.twin_observation import load_joule_observation_history  # noqa: E402
from identification_7d.action_conditioned_degradation import (  # noqa: E402
    evaluate_1c_cycle_trajectory,
)
from identification_7d.cccv_interval_model import (  # noqa: E402
    ANCHOR_D_SEI_LOG10,
    EXTENDED_ANCHOR_D_SEI_LOG10,
    REGISTERED_LI2025_D_SEI_UPPER_LOG10,
    RPT100_ANCHOR_D_SEI_LOG10,
)

ARCHIVED_1C = RESULTS / "CCCV/issue33_digital_twin/round2/archived_1c_pairs.json"
WAVE7_INTERVALS = RESULTS / "CCCV/stage_a_wave7/dev15_dual_k20_k50_b0fix/intervals"
ANCHOR_POOL_SUMMARY = RESULTS / "CCCV/stage_a_wave5/rpt100_stage2_anchor_pool/rpt100_pool_summary.json"
ANCHOR_POOL_RUNS = RESULTS / "CCCV/stage_a_wave5/rpt100_stage2_anchor_pool/runs"
EXTENDED_POOL = RESULTS / "CCCV/stage_a_wave3/seven_d_pool_extended_dsei"
SEVEN_DC_REPORT = RESULTS / "CCCV/stage_a_7dc_closed_loop/seven_d_fit_report_7dc.json"
SPLIT = ROOT / "configs/internal/sbi_0p1c_real_split.json"

SHAPE_KEYS = ("e10_mah", "slope_10_50_mah_cyc", "slope_50_100_mah_cyc", "quadratic_curvature_mah_cyc2")

# nature-figure Python backend (subset of the skill's quick-start)
def _setup_mpl() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "axes.grid": False,
    })


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_split() -> dict[str, set[int]]:
    ids = _json(SPLIT)["cell_ids"]
    return {k: {int(v) for v in ids[k]} for k in ("development", "validation", "test")}


def _assert_dev_only(cells: set[int], split: dict[str, set[int]]) -> None:
    forbidden = cells - split["development"]
    if forbidden:
        raise ValueError(f"refusing non-development cells: {sorted(forbidden)}")


def _obs_01c_endpoint(cell: int, rpt: int) -> float:
    report = _json(DATA / "LG_MJ1" / "observations" / f"cell_{cell}" / f"rpt_{rpt}" / "report.json")
    if report.get("cell_id") != cell or report.get("nominal_checkpoint_cycles") != rpt:
        raise ValueError(f"observation metadata mismatch for cell {cell} rpt {rpt}")
    return float(report["endpoint_capacity_ah"])


# --------------------------------------------------------------------------- #
# Part A — archived 1C paired trajectories
# --------------------------------------------------------------------------- #
def _read_health_and_inventory(cell: int, start: int, end: int, protocol: str) -> dict[str, Any]:
    paths = sorted(WAVE7_INTERVALS.glob(f"*_cell_{cell}_rpt_{start}_{end}/cccv_interval_report.json"))
    if len(paths) != 1:
        raise ValueError(f"expected one native report for cell {cell} RPT{start}→{end}")
    run = _json(paths[0])
    if (run["cell_id"], run["start_rpt_cycle"], run["end_rpt_cycle"]) != (cell, start, end):
        raise ValueError(f"interval identity mismatch in {paths[0]}")
    probes = run["capacity_probes"]
    if [probe["absolute_cycle"] for probe in probes] != list(range(start, end + 1)) or any(
        probe["status"] != "completed" or probe["protocol_tag"] != "nominal_cccv_0p1c_capacity_probe"
        or probe["main_state_isolated"] is not True or probe["branch_state_isolated"] is not True
        for probe in probes
    ):
        raise ValueError(f"incomplete or non-isolated health probes in {paths[0]}")
    capacity = [float(probe["capacity_ah"]) for probe in probes]
    if not all(math.isfinite(q) and q > 0.0 for q in capacity):
        raise ValueError(f"invalid health-probe capacities in {paths[0]}")
    records = run["cycle_records"]
    if [record["cycle_number"] for record in records] != list(range(start + 1, end + 1)) or any(
        record["protocol_code"] != protocol or record["accepted_for_continuation"] is not True for record in records
    ):
        raise ValueError(f"mismatched accepted cycle history in {paths[0]}")
    begin, finish = [record["dryout_observables"]["endpoint_values"] for record in (records[0], records[-1])]
    pools = {
        key: {"start": begin[key][0], "end": finish[key][-1], "change": finish[key][-1] - begin[key][0]}
        for key in ("electrolyte_lithium_mol", "particle_lithium_mol")
        if key in begin and key in finish
    }
    return {
        "source": str(paths[0].relative_to(RESULTS)),
        "isolated_capacity_probes_ah": capacity,
        "simulated_probe_delta_q_ah": capacity[-1] - capacity[0],
        "terminal_rpt_capacity_ah": run["terminal_rpt"]["q_pred_end_ah"],
        "modeled_inventory_pools_mol": pools,
        "modeled_loss_increments_mol": run["loss_increments_cumulative_mol"],
        "max_abs_lithium_closure_residual_mol": max(abs(row["whole_cell_lithium_balance_residual_mol"]) for row in records),
    }


def analyze_1c_pairs(split: dict[str, set[int]]) -> dict[str, Any]:
    archive = _json(ARCHIVED_1C)
    pairs = archive["pairs"]
    cells = sorted({p["cell"] for p in pairs})
    _assert_dev_only(set(cells), split)

    rows = []
    for p in pairs:
        cell, start, protocol = p["cell"], p["start_cycle"], p["protocol"]
        end = start + 100
        history = load_joule_observation_history(
            cell_id=cell, as_of_cycle=end, data_dir=DATA, include_qv_cycles=(start, end),
        )
        # observed dict includes the boundary cycle for the J-jump term; simulated starts at start+1
        obs_ah = {c: float(history.retention_1c_ah[c]) for c in range(start, end + 1)}
        sim_ah = {start + 1 + i: float(v) for i, v in enumerate(p["simulated_normal_1c_ah"])}

        obs_shape = evaluate_1c_cycle_trajectory(obs_ah, start_rpt_cycle=start, predicted_curve=sim_ah)
        sim_shape = evaluate_1c_cycle_trajectory(sim_ah, start_rpt_cycle=start, include_rpt_jump=False)
        q01c_start = history.qv_observations[start].endpoint_capacity_ah
        q01c_end = history.qv_observations[end].endpoint_capacity_ah
        q1c_start = history.retention_1c_ah[start]
        q1c_end = history.retention_1c_ah[end]
        archived_health = _read_health_and_inventory(cell, start, end, protocol)
        bias = float(np.mean([simulated - obs_ah[cycle] for cycle, simulated in sim_ah.items()]) * 1000.0)

        row = {
            "cell": cell,
            "start_cycle": start,
            "end_cycle": end,
            "protocol": protocol,
            "capacity_rmse_mah": obs_shape["predicted_rmse_mah"],
            "capacity_mae_mah": obs_shape["predicted_mae_mah"],
            "mean_bias_mah": bias,
            "observed": {k: obs_shape[k] for k in SHAPE_KEYS},
            "simulated": {k: sim_shape[k] for k in SHAPE_KEYS},
            "absolute_shape_errors_mah": {
                k: abs(sim_shape[k] - obs_shape[k]) for k in SHAPE_KEYS
            },
            "health_gap_1c_minus_01c_start_mah": (q1c_start - q01c_start) * 1000.0,
            "health_gap_1c_minus_01c_end_mah": (q1c_end - q01c_end) * 1000.0,
            "health_fade_01c_obs_mah": (q01c_end - q01c_start) * 1000.0,
            "observed_rpt_capacity_ah": [q01c_start, q01c_end],
            "observed_jump_mah": obs_shape["jump_J_mah"],
            "simulated_jump_mah": None,
            "archived_health_and_inventory": archived_health,
            "one_c_per_cycle": True,
            "zero_point_one_c_boundary_only": True,
        }
        rows.append(row)

    def cell_weighted(values: list[float], key) -> float:
        by_cell = [np.mean([v for r, v in zip(rows, values, strict=True) if r[key] == c]) for c in cells]
        return float(np.mean(by_cell))

    def by_protocol() -> dict[str, dict[str, float]]:
        out = {}
        for proto in ("M", "D", "H"):
            sel = [r for r in rows if r["protocol"] == proto]
            if not sel:
                continue
            out[proto] = {
                "n_intervals": len(sel),
                "n_cells": len({r["cell"] for r in sel}),
                "cell_weighted_rmse_mah": float(np.mean([
                    np.mean([r["capacity_rmse_mah"] for r in sel if r["cell"] == c])
                    for c in sorted({r["cell"] for r in sel})
                ])),
                "cell_weighted_abs_e10_err_mah": float(np.mean([
                    np.mean([r["absolute_shape_errors_mah"]["e10_mah"] for r in sel if r["cell"] == c])
                    for c in sorted({r["cell"] for r in sel})
                ])),
                "cell_weighted_abs_slope10_50_err_mah_cyc": float(np.mean([
                    np.mean([r["absolute_shape_errors_mah"]["slope_10_50_mah_cyc"] for r in sel if r["cell"] == c])
                    for c in sorted({r["cell"] for r in sel})
                ])),
                "cell_weighted_abs_slope50_100_err_mah_cyc": float(np.mean([
                    np.mean([r["absolute_shape_errors_mah"]["slope_50_100_mah_cyc"] for r in sel if r["cell"] == c])
                    for c in sorted({r["cell"] for r in sel})
                ])),
                "cell_weighted_abs_curvature_err_mah_cyc2": float(np.mean([
                    np.mean([r["absolute_shape_errors_mah"]["quadratic_curvature_mah_cyc2"] for r in sel if r["cell"] == c])
                    for c in sorted({r["cell"] for r in sel})
                ])),
            }
        return out

    return {
        "source": "round2/archived_1c_pairs.json",
        "n_intervals": len(rows),
        "n_cells": len(cells),
        "cell_weighted_mean_rmse_mah": cell_weighted([r["capacity_rmse_mah"] for r in rows], "cell"),
        "cell_weighted_mean_bias_mah": cell_weighted([r["mean_bias_mah"] for r in rows], "cell"),
        "cell_weighted_abs_e10_err_mah": cell_weighted(
            [r["absolute_shape_errors_mah"]["e10_mah"] for r in rows], "cell"),
        "cell_weighted_abs_slope10_50_err_mah_cyc": cell_weighted(
            [r["absolute_shape_errors_mah"]["slope_10_50_mah_cyc"] for r in rows], "cell"),
        "cell_weighted_abs_slope50_100_err_mah_cyc": cell_weighted(
            [r["absolute_shape_errors_mah"]["slope_50_100_mah_cyc"] for r in rows], "cell"),
        "cell_weighted_abs_curvature_err_mah_cyc2": cell_weighted(
            [r["absolute_shape_errors_mah"]["quadratic_curvature_mah_cyc2"] for r in rows], "cell"),
        "by_protocol": by_protocol(),
        "intervals": rows,
    }


# --------------------------------------------------------------------------- #
# Part B1 — Wave5 RPT100 24-anchor registered pool
# --------------------------------------------------------------------------- #
def analyze_24_anchors(split: dict[str, set[int]]) -> dict[str, Any]:
    summary = _json(ANCHOR_POOL_SUMMARY)
    cells = [int(c) for c in summary["development_cells_read"]]
    _assert_dev_only(set(cells), split)
    anchors = [float(v) for v in summary["anchor_d_sei_log10"]]

    rows = []
    for cid in cells:
        rec = summary["per_cell_span"][str(cid)]
        dq = [float(v) for v in rec["dq_sim_by_anchor_mAh"]]
        dq_obs = float(rec["dq_obs_mAh"])
        slopes = (np.diff(dq) / np.diff(anchors)).tolist()
        monotone = all(slope < 0.0 for slope in slopes)
        in_span = min(dq) <= dq_obs <= max(dq)
        d_inv = None
        if monotone and in_span:
            d_inv = float(np.interp(-dq_obs, -np.asarray(dq), anchors))
        rows.append({
            "cell": cid,
            "protocol": rec["protocol_code"],
            "anchors": anchors,
            "dq_sim_mah": dq,
            "dq_obs_mah": dq_obs,
            "strictly_monotone": monotone,
            "obs_inside_anchor_span": in_span,
            "local_slopes_mah_per_log10": slopes,
            "inverse_d_sei_log10": d_inv,
        })

    # cross-state: slope grouped by protocol
    by_protocol = {}
    for proto in ("M", "D", "H"):
        sel = [r for r in rows if r["protocol"] == proto]
        if not sel:
            continue
        all_slopes = [s for r in sel for s in r["local_slopes_mah_per_log10"]]
        by_protocol[proto] = {
            "n_cells": len(sel),
            "mean_slope_mah_per_log10": float(np.mean(all_slopes)),
            "slope_spread_mah_per_log10": [float(np.min(all_slopes)), float(np.max(all_slopes))],
        }

    return {
        "source": "stage_a_wave5/rpt100_stage2_anchor_pool",
        "n_runs": summary["n_runs"],
        "n_cells": len(cells),
        "anchor_d_sei_log10": anchors,
        "all_strictly_monotone": all(r["strictly_monotone"] for r in rows),
        "all_obs_inside_span": all(r["obs_inside_anchor_span"] for r in rows),
        "n_inverse_failures": sum(r["inverse_d_sei_log10"] is None for r in rows),
        "inverse_d_sei_log10_by_cell": {r["cell"]: r["inverse_d_sei_log10"] for r in rows},
        "by_protocol": by_protocol,
        "cells": rows,
    }


# --------------------------------------------------------------------------- #
# Part B2 — Wave3 extended 30-context 6-anchor pool
# --------------------------------------------------------------------------- #
def _read_extended_anc45_delta_q(prefix: str) -> list[float]:
    """Read anc_4/anc_5 simulated 0.1C delta-q from the two extended pool reports."""
    out = []
    for anc in (4, 5):
        path = EXTENDED_POOL / f"{prefix}_anc_{anc}" / "cccv_interval_report.json"
        rep = _json(path)
        m1 = rep["m1_gate"]
        term = rep["terminal_rpt"]
        q_sim_m1 = float(m1["q_sim_ah"])
        q_sim_end = float(term["capacity_qv"]["model_capacity_ah"])
        out.append(q_sim_end - q_sim_m1)
    return out


def analyze_30_extended(split: dict[str, set[int]]) -> dict[str, Any]:
    report = _json(SEVEN_DC_REPORT)
    sdl = report["strict_double_loo"]
    contexts = sdl["contexts"]
    cells = {int(c["cell_id"]) for c in contexts}
    _assert_dev_only(cells, split)

    rows = []
    for c in contexts:
        cid, rpt = int(c["cell_id"]), int(c["start_rpt_cycle"])
        group = c["roster_groups"][0]
        anc4 = [float(v) for v in c["actual_delta_q_sim_ah"]]  # anc_0..3
        prefix = f"{group}_cell_{cid}_rpt_{rpt}"
        anc45 = _read_extended_anc45_delta_q(prefix)
        dqs_ah = anc4 + anc45
        anchors = list(EXTENDED_ANCHOR_D_SEI_LOG10)

        dq_obs_ah = (_obs_01c_endpoint(cid, rpt + 100) - _obs_01c_endpoint(cid, rpt))
        history = load_joule_observation_history(cell_id=cid, as_of_cycle=rpt + 100, data_dir=DATA)
        protocol = history.executed_action_by_cycle[rpt + 1]

        dqs = [x * 1000.0 for x in dqs_ah]
        dq_obs = dq_obs_ah * 1000.0
        monotone = all(dqs[i + 1] < dqs[i] for i in range(len(dqs) - 1))

        # inverse mapping: can dq_obs be inverted inside the 4-anchor span and 6-anchor span?
        in4 = (min(dqs[:4]) <= dq_obs <= max(dqs[:4])) and monotone
        in6 = (min(dqs) <= dq_obs <= max(dqs)) and monotone
        d_inv4 = None
        d_inv6 = None
        if in4:
            d_inv4 = float(np.interp(-dq_obs, -np.asarray(dqs[:4]), anchors[:4]))
        if in6:
            d_inv6 = float(np.interp(-dq_obs, -np.asarray(dqs), anchors))
        # saturation: observed fade beyond the 4-anchor upper reach (D_sei > -17.0)
        saturated_upper4 = bool(monotone and dq_obs < min(dqs[:4]))

        rows.append({
            "cell": cid,
            "start_rpt": rpt,
            "protocol": protocol,
            "group": group,
            "dq_sim_mah": dqs,
            "dq_obs_mah": dq_obs,
            "strictly_monotone_6": monotone,
            "obs_inside_4anchor_span": bool(in4),
            "obs_inside_6anchor_span": bool(in6),
            "saturated_upper_4anchor": saturated_upper4,
            "inverse_d_sei_log10_4": d_inv4,
            "inverse_d_sei_log10_6": d_inv6,
        })

    def slopes(r):
        dqs, anchors = r["dq_sim_mah"], EXTENDED_ANCHOR_D_SEI_LOG10
        return [(dqs[i + 1] - dqs[i]) / (anchors[i + 1] - anchors[i]) for i in range(len(dqs) - 1)]

    for r in rows:
        r["local_slopes_mah_per_log10"] = slopes(r)

    n_sat4 = sum(r["saturated_upper_4anchor"] for r in rows)
    resolved = [r for r in rows if r["saturated_upper_4anchor"] and r["obs_inside_6anchor_span"]]

    # cross-state / action non-identifiability: slope and inverse-d spread by protocol
    by_protocol = {}
    for proto in ("M", "D", "H"):
        sel = [r for r in rows if r["protocol"] == proto]
        if not sel:
            continue
        inv = [r["inverse_d_sei_log10_6"] for r in sel if r["inverse_d_sei_log10_6"] is not None]
        all_slopes = [s for r in sel for s in r["local_slopes_mah_per_log10"]]
        by_protocol[proto] = {
            "n_contexts": len(sel),
            "mean_slope_mah_per_log10": float(np.mean(all_slopes)),
            "slope_spread_mah_per_log10": [float(np.min(all_slopes)), float(np.max(all_slopes))],
            "n_inverse_6": len(inv),
            "inverse_d_sei_6_range_log10": (
                [float(np.min(inv)), float(np.max(inv))] if inv else None
            ),
        }

    return {
        "source": "stage_a_wave3/seven_d_pool_extended_dsei (7DC strict double-LOO + anc4/5)",
        "n_contexts": len(rows),
        "n_cells": len(cells),
        "anchor_d_sei_log10": list(EXTENDED_ANCHOR_D_SEI_LOG10),
        "registered_li2025_upper_log10": REGISTERED_LI2025_D_SEI_UPPER_LOG10,
        "all_strictly_monotone_6": all(r["strictly_monotone_6"] for r in rows),
        "n_saturated_upper_4anchor": n_sat4,
        "n_resolved_by_extended_6anchor": len(resolved),
        "resolved_contexts": [
            {"cell": r["cell"], "start_rpt": r["start_rpt"], "protocol": r["protocol"],
             "dq_obs_mah": r["dq_obs_mah"], "inverse_d_sei_6": r["inverse_d_sei_log10_6"]}
            for r in resolved
        ],
        "by_protocol": by_protocol,
        "contexts": rows,
    }


# --------------------------------------------------------------------------- #
# Part C — minimal native-forward recommendation (no execution)
# --------------------------------------------------------------------------- #
def recommend_minimal_forward() -> dict[str, Any]:
    anchor_wall = []
    for p in sorted(ANCHOR_POOL_RUNS.glob("*/rpt100_anchor_summary.json")):
        d = _json(p)
        if d.get("status") == "completed" and isinstance(d.get("wall_time_s"), (int, float)):
            anchor_wall.append(float(d["wall_time_s"]))
    ck = _json(RESULTS / "CCCV/issue33_digital_twin/track_b_full_rollout/rpt_200/endpoint_checkpoint.json")
    prov = ck["provenance"]
    wall_stats = None
    if anchor_wall:
        a = np.asarray(anchor_wall)
        wall_stats = {
            "n_samples": int(a.size),
            "min_s": float(a.min()), "median_s": float(np.median(a)),
            "mean_s": float(a.mean()), "max_s": float(a.max()),
            "mean_core_hours": float(a.mean() / 3600.0),
            "max_core_hours": float(a.max() / 3600.0),
        }
    return {
        "cell": int(ck["cell_id"]),
        "checkpoint": str(RESULTS / "CCCV/issue33_digital_twin/track_b_full_rollout/rpt_200"),
        "rpt_cycle": int(prov["rpt_cycle"]),
        "completed_cycle": int(prov["completed_cycle"]),
        "completed_event": prov["completed_event"],
        "protocol_history": prov["protocol_code"],
        "next_m_cycle": prov["next_m_cycle"],
        "scope": prov["scope"],
        "proposed_action": "M",
        "proposed_cycles": "201-300 (counterfactual fork with M matching the cell's recorded action)",
        "objective": (
            "reuse the recorded cycle-200 1C discharge and record cycles 201-300 on the M fork to score J, "
            "E10 and curvature on the executed schedule. The existing H fork provides a same-state simulated comparison."
        ),
        "solver_budget": (
            "one CPU core, with a requested one-hour cap for 100 ageing cycles, two isolated 0.1C probes "
            "and the terminal two-mode RPT; the archived RPT100->200 timings are reference only"
        ),
        "required_records": [
            "accepted 1C net discharge per cycle, including the archived pre-RPT cycle 200",
            "isolated 0.1C capacity at the common start and after cycle 201, terminal two-mode RPT capacity",
            "fixed D_SEI and native handoff, modeled lithium pools, LLI/LAM increments and closure residuals",
        ],
        "wall_time_anchor": wall_stats,
        "stop_conditions": [
            "completed_cycles == 100 and terminal two-mode RPT (0.1C/0.5C) completed",
            "continuous conservation pass within registered lithium/pore-volume tolerances",
            "M2 strict per-cycle capacity decrease preserved as a diagnostic (not a gate)",
        ],
        "candidate_actions": ["M new branch", "H archived 60377 branch at the same native start"],
        "controls": [
            "read-only load of RPT200 native state; no re-run of job 60377",
            "development cell 8 only; validation/test not read",
            "output written to round3/physics/native_forward/ only after Dispatcher authorization",
        ],
        "not_committed_without_authorization": True,
    }


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _save(fig, stem: str, out_dir: Path, qa: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    alignment_ok = "NOT_RUN"
    try:
        sys.path.insert(0, str(Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"))
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(
            fig, json_out=str(out_dir / f"{stem}.alignment.json"),
            overlay_svg=str(out_dir / f"{stem}.alignment.svg"),
            tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True,
        )
        alignment_ok = "PASS"
    except Exception as exc:  # noqa: BLE001
        alignment_ok = f"FAIL/NA: {type(exc).__name__}"
    qa[f"{stem}.alignment"] = alignment_ok
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


def fig_paired_1c(out_dir: Path, part_a: dict[str, Any], qa: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    _setup_mpl()
    rows = part_a["intervals"]
    n = len(rows)
    ncols = 3
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.2, 2.2 * nrows), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, r in zip(axes, rows, strict=False):
        x = np.arange(1, 101)
        ax.plot(x, r["obs_1c_mah"], color="#0F4D92", lw=1.0, label="Observed")
        ax.plot(x, r["sim_1c_mah"], color="#D17A27", lw=1.0, label="Simulated")
        ax.set_title(f"Cell {r['cell']} · RPT{r['start_cycle']} · {r['protocol']}  "
                     f"RMSE {r['capacity_rmse_mah']:.1f} mAh", fontsize=6)
        ax.set_xticks([1, 50, 100])
        ax.tick_params(labelsize=6)
    for ax in axes[n:]:
        ax.set_visible(False)
    if rows:
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=2)
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.06, top=0.93, wspace=0.44, hspace=0.36)
    fig.supxlabel("Cycle in interval", y=0.015, fontsize=7)
    fig.supylabel("1C capacity (mAh)", x=0.018, fontsize=7)
    _save(fig, "fig_paired_1c_trajectories", out_dir, qa)


def fig_health_probes(out_dir: Path, part_a: dict[str, Any], qa: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    _setup_mpl()
    colors = {"M": "#0F4D92", "D": "#D17A27", "H": "#2E8B57"}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45), sharex=True, sharey=True)
    for axis, (protocol, color) in zip(axes, colors.items(), strict=True):
        rows = [row for row in part_a["intervals"] if row["protocol"] == protocol]
        for row in rows:
            q = np.asarray(row["archived_health_and_inventory"]["isolated_capacity_probes_ah"])
            axis.plot(np.arange(q.size), (q - q[0]) * 1000.0, color=color, alpha=0.72, lw=0.85)
            axis.plot([0, 100], [0.0, row["health_fade_01c_obs_mah"]], ls="none", marker="o",
                      markerfacecolor="white", markeredgecolor="0.2", markeredgewidth=0.75, ms=3.4)
        axis.set_title(f"{protocol} · {len(rows)} intervals")
        axis.set_xticks([0, 50, 100])
        axis.set_xlim(-4, 104)
    fig.legend(handles=[
        Line2D([], [], color="0.35", lw=1.0, label="Isolated simulation probes"),
        Line2D([], [], color="0.2", lw=0, marker="o", markerfacecolor="white", ms=4,
               label="Measured RPT endpoints"),
    ], loc="upper center", ncol=2)
    fig.supxlabel("Cycle in interval", y=0.03)
    fig.supylabel("0.1C capacity change (mAh)", x=0.02)
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.17, top=0.8, wspace=0.19)
    _save(fig, "fig_isolated_health_probes", out_dir, qa)


def fig_24_anchors(out_dir: Path, part: dict[str, Any], qa: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    _setup_mpl()
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    colors = {"M": "#0F4D92", "D": "#D17A27", "H": "#2E8B57"}
    for r in part["cells"]:
        ax.plot(r["anchors"], r["dq_sim_mah"], marker="o", ms=3, lw=1.0,
                color=colors[r["protocol"]], label=r["protocol"] if r is part["cells"][0] else None)
        ax.axhline(r["dq_obs_mah"], color=colors[r["protocol"]], lw=0.7, ls="--", alpha=0.7)
        if r["inverse_d_sei_log10"] is not None:
            ax.plot(r["inverse_d_sei_log10"], r["dq_obs_mah"], marker="x", ms=5,
                    color=colors[r["protocol"]], mew=1.2)
    ax.axvline(REGISTERED_LI2025_D_SEI_UPPER_LOG10, color="0.4", lw=0.6, ls=":")
    ax.set_xlabel(r"$\log_{10}(D_{\mathrm{SEI}})$", fontsize=8)
    ax.set_ylabel("0.1C capacity change (mAh)")
    ax.set_title("Wave5 24-anchor registered pool", fontsize=7)
    ax.tick_params(labelsize=6)
    handles = [plt.Line2D([], [], color=c, marker="o", lw=0, label=f"{p} (n={sum(1 for r in part['cells'] if r['protocol']==p)})")
               for p, c in colors.items() if any(r["protocol"] == p for r in part["cells"])]
    ax.legend(handles=handles, fontsize=6, loc="best")
    _save(fig, "fig_anchor_pool_24_inverse_mapping", out_dir, qa)


def fig_30_extended(out_dir: Path, part: dict[str, Any], qa: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    _setup_mpl()
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    colors = {"M": "#0F4D92", "D": "#D17A27", "H": "#2E8B57"}
    anchors = part["anchor_d_sei_log10"]
    for r in part["contexts"]:
        ax.plot(anchors, r["dq_sim_mah"], marker="o", ms=2.5, lw=0.7,
                color=colors[r["protocol"]], alpha=0.55)
        ax.axhline(r["dq_obs_mah"], color=colors[r["protocol"]], lw=0.4, ls="--", alpha=0.35)
    ax.axvline(REGISTERED_LI2025_D_SEI_UPPER_LOG10, color="0.3", lw=0.8, ls=":")
    ax.set_xlabel(r"$\log_{10}(D_{\mathrm{SEI}})$", fontsize=8)
    ax.set_ylabel("0.1C capacity change (mAh)")
    ax.tick_params(labelsize=6)
    handles = [plt.Line2D([], [], color=c, marker="o", lw=0, label=p) for p, c in colors.items()]
    handles.append(plt.Line2D([], [], color="0.3", lw=0.8, ls=":", label="Registered upper bound"))
    ax.legend(handles=handles, fontsize=6, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.015))
    _save(fig, "fig_extended_pool_30_fade_vs_dsei", out_dir, qa)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(output_dir: Path, skip_extended: bool = False) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"scientific output directory is not empty: {output_dir}")
    split = _load_split()
    qa: dict[str, Any] = {}

    part_a = analyze_1c_pairs(split)
    part_b1 = analyze_24_anchors(split)
    part_b2 = {} if skip_extended else analyze_30_extended(split)
    part_c = recommend_minimal_forward()

    bundle = {
        "status": "evaluated",
        "track": "issue33_round3_S3_physics",
        "dev_cells_only": True,
        "validation_cells_read": 0,
        "test_cells_read": 0,
        "roster_json_read": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
        "release_ready": False,
        "anchors": {
            "registered_4": list(ANCHOR_D_SEI_LOG10),
            "extended_6": list(EXTENDED_ANCHOR_D_SEI_LOG10),
            "rpt100_registered_4": list(RPT100_ANCHOR_D_SEI_LOG10),
            "registered_li2025_upper_log10": REGISTERED_LI2025_D_SEI_UPPER_LOG10,
        },
        "part_a_1c_trajectories": part_a,
        "part_b1_24_anchors": part_b1,
        "part_b2_30_extended": part_b2,
        "part_c_minimal_forward_recommendation": part_c,
        "figure_qa": qa,
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # augment interval rows with raw mAh lists for plotting
    archive = _json(ARCHIVED_1C)
    for r, p in zip(part_a["intervals"], archive["pairs"], strict=True):
        r["obs_1c_mah"] = [v * 1000.0 for v in p["observed_normal_1c_ah"]]
        r["sim_1c_mah"] = [v * 1000.0 for v in p["simulated_normal_1c_ah"]]

    fig_paired_1c(out_dir, part_a, qa)
    fig_health_probes(out_dir, part_a, qa)
    fig_24_anchors(out_dir, part_b1, qa)
    if not skip_extended:
        fig_30_extended(out_dir, part_b2, qa)

    bundle["figure_qa"] = qa
    with (out_dir / "physics_evidence.json").open("x", encoding="utf-8") as f:
        json.dump(bundle, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")

    print(json.dumps({
        "output_dir": str(out_dir),
        "n_1c_intervals": part_a["n_intervals"],
        "cell_weighted_rmse_mah": round(part_a["cell_weighted_mean_rmse_mah"], 3),
        "n_24_anchors": part_b1["n_runs"],
        "n_extended_contexts": part_b2.get("n_contexts", 0),
        "n_saturated_4anchor": part_b2.get("n_saturated_upper_4anchor", None),
        "n_resolved_6anchor": part_b2.get("n_resolved_by_extended_6anchor", None),
        "figures": list(qa.keys()),
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=RESULTS / "CCCV/issue33_digital_twin/round3/physics",
        help="write JSON/figures here (exclusive to this worker)",
    )
    parser.add_argument("--skip-extended", action="store_true", help="skip the 60-file anc4/5 read")
    args = parser.parse_args()
    main(args.output_dir, skip_extended=args.skip_extended)
