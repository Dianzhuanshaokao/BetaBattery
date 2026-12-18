"""Dev51 measured degradation diagnosis for Issue #37.

Only the 51 Dev51 cells (development split minus the six preregistered sealed
cells) are read.  Sealed, validation and test columns are never selected.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np

from cccv_simulation.round5_preregistration import PREREGISTERED_CELL_IDS


SPLIT_RELATIVE = Path("configs/internal/sbi_0p1c_real_split.json")
RETENTION_RELATIVE = Path("LG_MJ1/raw/retention/Retention.csv")
RETENTION_RPT_RELATIVE = Path("LG_MJ1/raw/retention/Retention_RPT.csv")
OBSERVATIONS_RELATIVE = Path("LG_MJ1/observations")
RPT_CYCLES = (0, 100, 200, 300, 400, 500)
BOUNDARIES = (100, 200, 300, 400)
ACTIONS = ("M", "D", "H")
QUALITY_FLAGS = {
    "release_ready": False,
    "parameter_truth_available": False,
    "verdict_emitted": False,
    "exact_waveform_match": False,
}
CRITERIA = {
    "analysis_cycles": [101, 500],
    "primary_post_rpt_exclusion_cycles": 5,
    "sensitivity_post_rpt_exclusion_cycles": [0, 5, 10],
    "min_segment_observations": 15,
    "min_post_knee_observations": 30,
    "min_delta_bic": 10.0,
    "min_slope_acceleration_mah_per_cycle": 0.20,
    "min_extra_late_loss_mah": 5.0,
    "max_breakpoint_shift_cycles": 25.0,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def dev51_cell_ids(split_path: Path) -> list[int]:
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    development = [int(v) for v in payload["cell_ids"]["development"]]
    dev51 = sorted(set(development) - set(PREREGISTERED_CELL_IDS))
    if len(development) != 57 or len(dev51) != 51:
        raise ValueError("registered split must contain 57 development and 51 Dev51 cells")
    if not set(dev51).isdisjoint(PREREGISTERED_CELL_IDS):
        raise ValueError("Dev51 overlaps the preregistered sealed cells")
    return dev51


def read_selected_capacity_table(
    path: Path, cell_ids: Sequence[int], *, rpt: bool
) -> tuple[dict[int, str], dict[int, dict[int, tuple[float | None, str | None]]], dict[str, Any]]:
    allowed = {int(c): None for c in cell_ids}
    histories: dict[int, str] = {}
    values: dict[int, dict[int, tuple[float | None, str | None]]] = {c: {} for c in cell_ids}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        indices = {int(label): i for i, label in enumerate(header) if label.isdigit()}
        selected = {cid: indices[cid] for cid in cell_ids}
        history_row = next(reader)
        if not history_row or history_row[0].strip() != "CYC":
            raise ValueError(f"missing CYC action-history row in {path}")
        for cid, idx in selected.items():
            histories[cid] = history_row[idx].strip() if idx < len(history_row) else ""
        for row in reader:
            if not row or not row[0].strip():
                continue
            try:
                cycle_number = int(float(row[0]))
            except ValueError:
                continue
            if rpt:
                if not 1 <= cycle_number <= 6:
                    continue
                cycle_key = RPT_CYCLES[cycle_number - 1]
            else:
                if not 1 <= cycle_number <= 500:
                    continue
                cycle_key = cycle_number
            for cid, idx in selected.items():
                if idx >= len(row):
                    values[cid][cycle_key] = (None, "missing_selected_value")
                    continue
                token = row[idx].strip()
                try:
                    number = float(token)
                except ValueError:
                    values[cid][cycle_key] = (None, "non_numeric_selected_value")
                    continue
                if not math.isfinite(number) or number <= 0.0:
                    values[cid][cycle_key] = (None, "non_positive_or_nonfinite_selected_value")
                else:
                    values[cid][cycle_key] = (number, None)
    provenance = {
        "source_path": str(path.resolve()),
        "selected_cell_count": len(selected),
        "selected_cell_ids": sorted(selected),
        "sealed_columns_unread": True,
        "test48_read": False,
    }
    return histories, values, provenance


def _observation_capacity(data_root: Path, cell_id: int, rpt_cycle: int) -> tuple[float | None, str | None]:
    path = data_root / OBSERVATIONS_RELATIVE / f"cell_{cell_id}" / f"rpt_{rpt_cycle}" / "report.json"
    if not path.is_file():
        return None, "missing_observation_report"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        value = float(report["endpoint_capacity_ah"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return None, f"unreadable_observation_report:{type(exc).__name__}"
    if not math.isfinite(value) or value <= 0.0:
        return None, "non_positive_observation_capacity"
    return value, None


def _action_runs(history: str) -> list[tuple[int, int, str]]:
    runs: list[tuple[int, int, str]] = []
    start = 0
    while start < len(history):
        end = start
        while end + 1 < len(history) and history[end + 1] == history[start]:
            end += 1
        runs.append((start, end, history[start]))
        start = end + 1
    return runs


def _fit_piecewise(x: np.ndarray, y: np.ndarray, min_side: int) -> dict[str, Any]:
    order = np.argsort(x)
    x = x[order].astype(float)
    y = y[order].astype(float)
    n = x.size
    design0 = np.column_stack([np.ones(n), x])
    beta0, _, _, _ = np.linalg.lstsq(design0, y, rcond=None)
    sse0 = float(np.sum((y - design0 @ beta0) ** 2))
    best: tuple[float, float, np.ndarray, int, int] | None = None
    for i in range(min_side, n - min_side + 1):
        knot = 0.5 * (x[i - 1] + x[i])
        design = np.column_stack([np.ones(n), x, np.maximum(0.0, x - knot)])
        beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
        sse = float(np.sum((y - design @ beta) ** 2))
        if best is None or sse < best[0]:
            best = (sse, knot, beta, i, n - i)
    if best is None:
        raise ValueError("insufficient observations for piecewise fit")
    sse1, knot, beta, nleft, nright = best
    safe = 1e-12
    bic0 = n * math.log(max(sse0, safe) / n) + 2 * math.log(n)
    bic1 = n * math.log(max(sse1, safe) / n) + 4 * math.log(n)
    slope1 = float(beta[1])
    slope2 = float(beta[1] + beta[2])
    return {
        "single_slope_mah_per_cycle": float(beta0[1]),
        "early_slope_mah_per_cycle": slope1,
        "late_slope_mah_per_cycle": slope2,
        "slope_change_mah_per_cycle": slope2 - slope1,
        "knee_cycle": float(knot),
        "n_observations": int(n),
        "n_before_knee": int(nleft),
        "n_after_knee": int(nright),
        "delta_bic": float(bic0 - bic1),
        "bic_single": float(bic0),
        "bic_piecewise": float(bic1),
        "extra_late_loss_mah": float(max(0.0, slope1 - slope2) * nright),
        "window_start_cycle": float(x[0]),
        "window_end_cycle": float(x[-1]),
    }


def _weak_acceleration(fit: Mapping[str, Any]) -> bool:
    return bool(
        fit["delta_bic"] >= CRITERIA["min_delta_bic"]
        and fit["late_slope_mah_per_cycle"]
        <= fit["early_slope_mah_per_cycle"] - CRITERIA["min_slope_acceleration_mah_per_cycle"]
        and fit["late_slope_mah_per_cycle"] < 0.0
    )


def _full_acceleration(fit: Mapping[str, Any]) -> bool:
    return bool(
        _weak_acceleration(fit)
        and fit["n_after_knee"] >= CRITERIA["min_post_knee_observations"]
        and fit["extra_late_loss_mah"] >= CRITERIA["min_extra_late_loss_mah"]
    )


def _fit_runs(
    cell_id: int,
    history: str,
    q_mah: np.ndarray,
    *,
    k: int,
    min_side: int,
) -> list[dict[str, Any]]:
    fits: list[dict[str, Any]] = []
    for start_stage, end_stage, action in _action_runs(history):
        first_stage = max(start_stage, 1)  # stages 1..4 => cycles 101..500
        if end_stage < 1:
            continue
        c0 = first_stage * 100 + 1
        c1 = (end_stage + 1) * 100
        cycles = np.arange(c0, c1 + 1)
        keep = ((cycles - 1) % 100) >= k
        x = cycles[keep]
        if x.size < 2 * min_side + 2:
            continue
        y = q_mah[x - 1]
        fit = _fit_piecewise(x, y, min_side)
        fit.update(
            cell_id=cell_id,
            history=history,
            action=action,
            stage_span=[first_stage, end_stage],
            post_rpt_exclusion=k,
        )
        fits.append(fit)
    return fits


def _boundary_metrics(q_mah: np.ndarray, history: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for boundary in BOUNDARIES:
        preceding = history[(boundary // 100) - 1]
        current = history[boundary // 100]
        q_b = q_mah[boundary - 1]
        q_next = q_mah[boundary]
        a, b = np.polyfit(np.arange(boundary - 20, boundary + 1), q_mah[boundary - 21:boundary], 1)
        excess = [float(q_mah[boundary + k - 1] - (q_b + a * k)) for k in range(1, 21)]
        first = excess[0]
        half = next(
            (k for k, value in enumerate(excess, start=1) if k > 1 and first > 0 and value < 0.5 * first),
            None,
        )
        # Core pre/post line levels around the boundary, skipping 10 RPT-transient cycles.
        pre_x = np.arange(max(boundary - 39, (boundary // 100 - 1) * 100 + 11), boundary - 9)
        post_x = np.arange(boundary + 11, min(boundary + 40, (boundary // 100 + 1) * 100 - 9) + 1)
        step = None
        if pre_x.size >= 10 and post_x.size >= 10:
            pre_fit = np.polyfit(pre_x, q_mah[pre_x - 1], 1)
            post_fit = np.polyfit(post_x, q_mah[post_x - 1], 1)
            step = float(np.polyval(post_fit, boundary) - np.polyval(pre_fit, boundary))
        rows.append(
            {
                "boundary_cycle": boundary,
                "preceding_action": preceding,
                "current_action": current,
                "relation": "same_action" if preceding == current else "switched_action",
                "j_obs_mah": float((q_next - q_b)),
                "first_cycle_excess_mah": first,
                "excess_half_life_cycles": half,
                "protocol_switch_core_step_mah": step,
            }
        )
    return rows


def _eol_cycle(cycles: Sequence[int], capacities: Sequence[float], fraction: float = 0.8) -> int | None:
    if not capacities:
        return None
    reference = capacities[0]
    for cycle, value in zip(cycles, capacities):
        if value <= fraction * reference:
            return int(cycle)
    return None


def _pair_lookup(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_id = {int(r["cell_id"]): r for r in records}
    clear = [r for r in records if r["classification"] == "clear_sustained_acceleration"]
    others = [r for r in records if r["classification"] != "clear_sustained_acceleration"]
    pairs: list[dict[str, Any]] = []
    used_other: set[int] = set()
    for row in clear:
        best = None
        for other in others:
            if int(other["cell_id"]) in used_other:
                continue
            hamming = sum(a != b for a, b in zip(row["history"], other["history"]))
            q1_diff_mah = abs(row["fresh_1c_capacity_ah"] - other["fresh_1c_capacity_ah"]) * 1000.0
            rpt_diff_mah = abs(row["rpt0_capacity_ah"] - other["rpt0_capacity_ah"]) * 1000.0
            score = 50.0 * hamming + q1_diff_mah + rpt_diff_mah
            if best is None or score < best[0]:
                best = (score, other, hamming, q1_diff_mah, rpt_diff_mah)
        if best is not None:
            used_other.add(int(best[1]["cell_id"]))
            pairs.append(
                {
                    "accelerating_cell_id": int(row["cell_id"]),
                    "accelerating_history": row["history"],
                    "comparison_cell_id": int(best[1]["cell_id"]),
                    "comparison_history": best[1]["history"],
                    "comparison_classification": best[1]["classification"],
                    "history_hamming_distance": int(best[2]),
                    "fresh_1c_capacity_diff_mah": float(best[3]),
                    "rpt0_capacity_diff_mah": float(best[4]),
                    "match_score": float(best[0]),
                }
            )
    return pairs


def analyze_dev51(data_root: Path, repo_root: Path) -> dict[str, Any]:
    cell_ids = dev51_cell_ids(repo_root / SPLIT_RELATIVE)
    histories, cycle_values, ret_prov = read_selected_capacity_table(
        data_root / RETENTION_RELATIVE, cell_ids, rpt=False
    )
    _, rpt_values, rpt_prov = read_selected_capacity_table(
        data_root / RETENTION_RPT_RELATIVE, cell_ids, rpt=True
    )
    records: list[dict[str, Any]] = []
    boundary_rows: list[dict[str, Any]] = []
    for cid in cell_ids:
        history = histories[cid]
        if len(history) != 5 or any(code not in ACTIONS for code in history):
            raise ValueError(f"cell {cid} has invalid history {history!r}")
        cycle_caps: dict[int, float] = {}
        issues: list[str] = []
        for cycle in range(1, 501):
            value, reason = cycle_values[cid].get(cycle, (None, "missing_cycle_row"))
            if reason is not None or value is None:
                issues.append(f"cycle_{cycle}:{reason}")
            else:
                cycle_caps[cycle] = value
        rpt_caps: dict[int, float] = {}
        for cycle in RPT_CYCLES:
            value, reason = rpt_values[cid].get(cycle, (None, "missing_rpt_row"))
            if reason is not None or value is None:
                issues.append(f"rpt_{cycle}:{reason}")
            else:
                rpt_caps[cycle] = value
        obs_mismatches = []
        for cycle in RPT_CYCLES[1:]:
            obs_cap, obs_reason = _observation_capacity(data_root, cid, cycle)
            if obs_reason is not None:
                obs_mismatches.append({"rpt_cycle": cycle, "reason": obs_reason})
            elif cycle in rpt_caps:
                delta_mah = (obs_cap - rpt_caps[cycle]) * 1000.0
                if abs(delta_mah) > 0.1:
                    obs_mismatches.append(
                        {
                            "rpt_cycle": cycle,
                            "retention_rpt_capacity_ah": rpt_caps[cycle],
                            "observation_endpoint_capacity_ah": obs_cap,
                            "delta_observation_minus_retention_mah": delta_mah,
                        }
                    )
        if issues:
            records.append(
                {
                    "cell_id": cid,
                    "history": history,
                    "classification": "insufficient_evidence",
                    "quality_issues": issues,
                    "observation_mismatches": obs_mismatches,
                }
            )
            continue
        q_ah = np.asarray([cycle_caps[c] for c in range(1, 501)], dtype=float)
        q_mah = q_ah * 1000.0
        rpt_ah = np.asarray([rpt_caps[c] for c in RPT_CYCLES], dtype=float)
        fits_by_k = {
            k: _fit_runs(cid, history, q_mah, k=k, min_side=CRITERIA["min_segment_observations"])
            for k in CRITERIA["sensitivity_post_rpt_exclusion_cycles"]
        }
        primary_fits = fits_by_k[5]
        weak = [fit for fit in primary_fits if _weak_acceleration(fit)]
        full = [fit for fit in primary_fits if _full_acceleration(fit)]
        robust: list[dict[str, Any]] = []
        for fit in full:
            stable = True
            sensitivity = {}
            for k in (0, 10):
                match = next(
                    (
                        item
                        for item in fits_by_k[k]
                        if item["action"] == fit["action"]
                        and item["stage_span"] == fit["stage_span"]
                    ),
                    None,
                )
                sensitivity[str(k)] = None if match is None else {
                    "full_acceleration": _full_acceleration(match),
                    "knee_cycle": match["knee_cycle"],
                    "slope_change_mah_per_cycle": match["slope_change_mah_per_cycle"],
                    "delta_bic": match["delta_bic"],
                    "extra_late_loss_mah": match["extra_late_loss_mah"],
                }
                if (
                    match is None
                    or not _full_acceleration(match)
                    or abs(match["knee_cycle"] - fit["knee_cycle"])
                    > CRITERIA["max_breakpoint_shift_cycles"]
                ):
                    stable = False
            if stable:
                item = dict(fit)
                item["sensitivity"] = sensitivity
                robust.append(item)
        if robust:
            classification = "clear_sustained_acceleration"
        elif weak:
            classification = "insufficient_evidence"
        else:
            classification = "no_clear_acceleration"
        boundaries = _boundary_metrics(q_mah, history)
        for boundary in boundaries:
            boundary["cell_id"] = cid
            boundary["history"] = history
            boundary_rows.append(boundary)
        j_values = [b["j_obs_mah"] for b in boundaries]
        half_values = [b["excess_half_life_cycles"] for b in boundaries if b["excess_half_life_cycles"] is not None]
        switch_steps = [
            b["protocol_switch_core_step_mah"]
            for b in boundaries
            if b["relation"] == "switched_action" and b["protocol_switch_core_step_mah"] is not None
        ]
        stage_slopes = []
        for stage in range(5):
            seg = q_mah[stage * 100:(stage + 1) * 100]
            x = np.arange(11, 101)
            stage_slopes.append(float(np.polyfit(x, seg[10:], 1)[0]))
        records.append(
            {
                "cell_id": cid,
                "history": history,
                "classification": classification,
                "available_cycles": 500,
                "fresh_1c_capacity_ah": float(q_ah[0]),
                "final_1c_capacity_ah": float(q_ah[-1]),
                "retention_1c_pct_at_500": float(100.0 * q_ah[-1] / q_ah[0]),
                "rpt0_capacity_ah": float(rpt_ah[0]),
                "rpt500_capacity_ah": float(rpt_ah[-1]),
                "retention_0p1c_rpt_pct_at_500": float(100.0 * rpt_ah[-1] / rpt_ah[0]),
                "eol_80pct_1c_cycle": _eol_cycle(range(1, 501), q_ah.tolist()),
                "eol_80pct_0p1c_rpt_cycle": _eol_cycle(RPT_CYCLES, rpt_ah.tolist()),
                "eol_1c_reached_by_500": bool(_eol_cycle(range(1, 501), q_ah.tolist()) is not None),
                "eol_0p1c_reached_by_500": bool(_eol_cycle(RPT_CYCLES, rpt_ah.tolist()) is not None),
                "stage_1c_slopes_mah_per_cycle": stage_slopes,
                "fits_by_k": fits_by_k,
                "robust_acceleration_runs": robust,
                "weak_acceleration_runs": weak,
                "boundary_metrics": boundaries,
                "rpt_boundary_j_median_mah": float(np.median(j_values)),
                "rpt_excess_half_life_median_cycles": float(np.median(half_values)) if half_values else None,
                "protocol_switch_core_step_median_mah": float(np.median(switch_steps)) if switch_steps else None,
                "quality_issues": issues,
                "observation_mismatches": obs_mismatches,
            }
        )
    counts = {
        label: sum(1 for r in records if r["classification"] == label)
        for label in (
            "clear_sustained_acceleration",
            "insufficient_evidence",
            "no_clear_acceleration",
        )
    }
    all_boundaries = boundary_rows
    same = [b for b in all_boundaries if b["relation"] == "same_action"]
    switched = [b for b in all_boundaries if b["relation"] == "switched_action"]
    boundary_summary = {
        "expected_window_count": len(cell_ids) * len(BOUNDARIES),
        "observed_window_count": len(all_boundaries),
        "positive_j_count": sum(1 for b in all_boundaries if b["j_obs_mah"] > 0.0),
        "j_obs_median_mah": float(np.median([b["j_obs_mah"] for b in all_boundaries])),
        "j_obs_same_action_median_mah": float(np.median([b["j_obs_mah"] for b in same])),
        "j_obs_switched_action_median_mah": float(np.median([b["j_obs_mah"] for b in switched])),
        "first_cycle_excess_median_mah": float(
            np.median([b["first_cycle_excess_mah"] for b in all_boundaries])
        ),
        "excess_half_life_median_cycles": float(
            np.median(
                [
                    b["excess_half_life_cycles"]
                    for b in all_boundaries
                    if b["excess_half_life_cycles"] is not None
                ]
            )
        ),
        "protocol_switch_core_step_median_mah": float(
            np.median(
                [
                    b["protocol_switch_core_step_mah"]
                    for b in switched
                    if b["protocol_switch_core_step_mah"] is not None
                ]
            )
        ),
        "max_boundary_j": max(all_boundaries, key=lambda b: b["j_obs_mah"]),
    }
    paired = _pair_lookup(records)
    return {
        "schema_version": 1,
        "analysis": "issue37_dev51_measured_nonlinear_degradation",
        "created_at_utc": _utc_now(),
        "cohort": {
            "dev51_cell_count": len(cell_ids),
            "dev51_cell_ids": cell_ids,
            "sealed_cell_ids_excluded": list(PREREGISTERED_CELL_IDS),
            "sealed_columns_unread": True,
            "test48_read": False,
        },
        "criteria": CRITERIA,
        "data_provenance": {"retention": ret_prov, "retention_rpt": rpt_prov},
        "classification_counts": counts,
        "cells": records,
        "boundary_summary": boundary_summary,
        "paired_samples": paired,
        "quality_flags": dict(QUALITY_FLAGS),
    }


def _write_exclusive(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite scientific output: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".pending", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, path)
        tmp.unlink()
    finally:
        if tmp.exists():
            tmp.unlink()


def _render_report(payload: Mapping[str, Any]) -> str:
    counts = payload["classification_counts"]
    bs = payload["boundary_summary"]
    lines = [
        "# Issue #37 first round: Dev51 measured nonlinear degradation diagnosis",
        "",
        f"- Created: `{payload['created_at_utc']}`",
        f"- Cohort: **{payload['cohort']['dev51_cell_count']} Dev51 cells**; sealed six cells unread; `test48_read=false`.",
        f"- Analysis window: cycles 101–500 in maximal same-action runs; primary RPT-exclusion k=5 cycles; sensitivity k=0/10.",
        f"- Criteria: ΔBIC≥10, late slope ≥0.20 mAh/cycle more negative and <0, ≥30 post-knee observations, ≥5 mAh extra late loss, knee shift ≤25 cycles across k=0/5/10.",
        "",
        "## Classification",
        "",
        "| Class | Cells |",
        "|---|---:|",
        f"| Clear sustained acceleration (1C within-protocol) | {counts['clear_sustained_acceleration']} |",
        f"| Insufficient evidence / sensitivity or short post-knee span | {counts['insufficient_evidence']} |",
        f"| No clear acceleration | {counts['no_clear_acceleration']} |",
        "",
        "## RPT-boundary transients and protocol switches",
        "",
        f"- Cross-RPT boundary jumps `Q[b+1]-Q[b]`: **{bs['positive_j_count']}/{bs['expected_window_count']} positive**, median **{bs['j_obs_median_mah']:.2f} mAh** (same-action median {bs['j_obs_same_action_median_mah']:.2f} mAh; switched-action median {bs['j_obs_switched_action_median_mah']:.2f} mAh).",
        f"- Detrended first-cycle excess median **{bs['first_cycle_excess_median_mah']:.2f} mAh**; median half-life **{bs['excess_half_life_median_cycles']:.1f} cycles**.",
        f"- Protocol-switch core-level step median (switched actions) **{bs['protocol_switch_core_step_median_mah']:.2f} mAh**.",
        f"- Largest boundary jump: cell {bs['max_boundary_j']['cell_id']} at RPT{bs['max_boundary_j']['boundary_cycle']} **{bs['max_boundary_j']['j_obs_mah']:.2f} mAh** ({bs['max_boundary_j']['preceding_action']}→{bs['max_boundary_j']['current_action']}).",
        "",
        "## 80% EOL counted separately from slope knees",
        "",
        "| Cell | History | 1C Q500/Q1 | 0.1C RPT500/RPT0 | 1C 80% cycle | 0.1C 80% cycle | Classification |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in payload["cells"]:
        if row.get("available_cycles") != 500:
            continue
        if row["eol_1c_reached_by_500"] or row["eol_0p1c_reached_by_500"] or row["classification"] == "clear_sustained_acceleration":
            lines.append(
                f"| {row['cell_id']} | {row['history']} | {row['retention_1c_pct_at_500']:.2f}% | "
                f"{row['retention_0p1c_rpt_pct_at_500']:.2f}% | "
                f"{row['eol_80pct_1c_cycle'] if row['eol_80pct_1c_cycle'] else 'right-censored'} | "
                f"{row['eol_80pct_0p1c_rpt_cycle'] if row['eol_80pct_0p1c_rpt_cycle'] else 'right-censored'} | "
                f"{row['classification']} |"
            )
    lines.extend(
        [
            "",
            "## Within-protocol 1C slope knees (clear group)",
            "",
            "| Cell | History | Action/run | Knee cycle | Early slope (mAh/cycle) | Late slope (mAh/cycle) | ΔBIC | Post-knee obs | Extra late loss (mAh) |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["cells"]:
        if row.get("classification") != "clear_sustained_acceleration":
            continue
        fit = max(row["robust_acceleration_runs"], key=lambda f: f["delta_bic"])
        lines.append(
            f"| {row['cell_id']} | {row['history']} | {fit['action']} stages {fit['stage_span'][0]}–{fit['stage_span'][1]} | "
            f"{fit['knee_cycle']:.1f} | {fit['early_slope_mah_per_cycle']:.2f} | {fit['late_slope_mah_per_cycle']:.2f} | "
            f"{fit['delta_bic']:.0f} | {fit['n_after_knee']} | {fit['extra_late_loss_mah']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Insufficient-evidence cells",
            "",
            "| Cell | History | Primary weak run | Knee cycle | Post-knee obs | Reason |",
            "|---:|---|---|---:|---:|---|",
        ]
    )
    for row in payload["cells"]:
        if row.get("classification") != "insufficient_evidence" or "weak_acceleration_runs" not in row:
            continue
        fit = max(row["weak_acceleration_runs"], key=lambda f: f["delta_bic"])
        reasons = []
        if fit["n_after_knee"] < CRITERIA["min_post_knee_observations"]:
            reasons.append(f"post-knee span {fit['n_after_knee']}<30")
        if fit["extra_late_loss_mah"] < CRITERIA["min_extra_late_loss_mah"]:
            reasons.append(f"extra loss {fit['extra_late_loss_mah']:.1f}<5 mAh")
        if not reasons:
            reasons.append("k=0/10 sensitivity or knee-shift criterion not met")
        lines.append(
            f"| {row['cell_id']} | {row['history']} | {fit['action']} stages {fit['stage_span'][0]}–{fit['stage_span'][1]} | "
            f"{fit['knee_cycle']:.1f} | {fit['n_after_knee']} | {', '.join(reasons)} |"
        )
    lines.extend(
        [
            "",
            "## Representative matched pairs",
            "",
            "| Accelerating cell | History | Comparison cell | History | Comparison class | History Hamming | ΔQ1 (mAh) | ΔRPT0 (mAh) |",
            "|---:|---|---:|---|---|---:|---:|---:|",
        ]
    )
    for pair in payload["paired_samples"]:
        lines.append(
            f"| {pair['accelerating_cell_id']} | {pair['accelerating_history']} | {pair['comparison_cell_id']} | "
            f"{pair['comparison_history']} | {pair['comparison_classification']} | {pair['history_hamming_distance']} | "
            f"{pair['fresh_1c_capacity_diff_mah']:.1f} | {pair['rpt0_capacity_diff_mah']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "- Clear acceleration here is **within constant-protocol 1C capacity** after excluding the first 5 cycles after each RPT; it is not automatically a 0.1C capacity diving event.",
            "- In Dev51, no cell reaches 80% SOH on the 0.1C RPT capacity scale (0/51); four cells reach 80% on 1C capacity normalized to cycle 1 (17, 53, 54, 71), with 0.1C RPT fade much weaker than 1C fade.",
            "- RPT-boundary recovery is ubiquitous (204/204 positive jumps, decaying in a few cycles) and protocol switches add steps; these are separated from persistent same-protocol slope knees.",
            "- Missing observations for a definitive diving claim: no fresh complete Q–V, no mid-100-cycle 0.1C or Q–V checkpoints (only every 100 cycles), no measured I/time/step channel, no measured pressure/in-plane preload or LLI/LAM labels, and short 100-cycle protocol blocks that cap post-knee persistence windows.",
            "- Quality flags: " + ", ".join(f"`{k}={v}`" for k, v in payload["quality_flags"].items()) + ".",
            "",
        ]
    )
    return "\n".join(lines)


def _build_figure(payload: Mapping[str, Any], data_root: Path, output_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#8a8984",
            "axes.labelcolor": "#0b0b0b",
            "text.color": "#0b0b0b",
            "xtick.color": "#52514e",
            "ytick.color": "#52514e",
            "grid.color": "#e5e4df",
            "grid.linewidth": 0.6,
        }
    )
    blue = "#2a78d6"
    orange = "#eb6834"
    aqua = "#1baf7a"
    neutral = "#52514e"
    records = {int(r["cell_id"]): r for r in payload["cells"] if r.get("available_cycles") == 500}
    cells = dev51_cell_ids(Path("configs/internal/sbi_0p1c_real_split.json"))
    histories, cyc_vals, _ = read_selected_capacity_table(
        data_root / RETENTION_RELATIVE, cells, rpt=False
    )
    _, rpt_vals, _ = read_selected_capacity_table(
        data_root / RETENTION_RPT_RELATIVE, cells, rpt=True
    )

    # Representative panels: 4 clear, 2 insufficient, 2 no-clear (cell 55 paired with 56).
    selected = [
        (55, "Clear sustained acceleration"),
        (18, "Clear sustained acceleration"),
        (53, "Clear sustained acceleration"),
        (54, "Clear sustained acceleration"),
        (10, "Insufficient (late-onset)"),
        (46, "Insufficient (sensitive)"),
        (56, "No clear acceleration"),
        (8, "No clear acceleration"),
    ]
    fig = plt.figure(figsize=(10.4, 6.3), dpi=200)
    gs = GridSpec(2, 4, figure=fig, wspace=0.30, hspace=0.52, left=0.06, right=0.985, top=0.80, bottom=0.09)
    action_colors = {"M": "#eef4fc", "D": "#f3f2ef", "H": "#fdeee7"}
    for index, (cid, label) in enumerate(selected):
        ax = fig.add_subplot(gs[index // 4, index % 4])
        rec = records[cid]
        history = histories[cid]
        q = np.array([cyc_vals[cid][c][0] for c in range(1, 501)]) * 1000.0
        rpt_cycles = list(RPT_CYCLES)
        rpt_q = np.array([rpt_vals[cid][c][0] for c in rpt_cycles]) * 1000.0
        cycles = np.arange(1, 501)
        for stage in range(5):
            ax.axvspan(stage * 100 + 0.5, (stage + 1) * 100 + 0.5, color=action_colors[history[stage]], zorder=0)
            ax.text(stage * 100 + 50, 0.975, history[stage], ha="center", va="top", transform=ax.get_xaxis_transform(), color=neutral, fontweight="bold", fontsize=8)
        for boundary in BOUNDARIES:
            ax.axvline(boundary, color="#b9b8b2", lw=0.7, ls=(0, (2, 3)), zorder=1)
        ax.plot(cycles, q, color=blue, lw=1.35, label="1C per-cycle", zorder=2)
        ax.plot(rpt_cycles, rpt_q, color=orange, lw=1.2, marker="o", ms=3.2, label="0.1C RPT (endpoint)", zorder=3)
        if rec["classification"] == "clear_sustained_acceleration":
            fit = max(rec["robust_acceleration_runs"], key=lambda f: f["delta_bic"])
            t = fit["knee_cycle"]
            ax.axvline(t, color="#0b0b0b", lw=0.9, ls="--", zorder=2)
            x0, x1 = fit["window_start_cycle"], fit["window_end_cycle"]
            # draw fitted two-segment lines from stored fit parameters reconstructed via refit
            mask = ((np.arange(int(x0), int(x1) + 1) - 1) % 100) >= 5
            xx = np.arange(int(x0), int(x1) + 1)[mask]
            yy = q[xx - 1]
            design = np.column_stack([np.ones(len(xx)), xx, np.maximum(0.0, xx - t)])
            beta, _, _, _ = np.linalg.lstsq(design, yy, rcond=None)
            xa = np.linspace(xx[0], min(t, xx[-1]), 40)
            xb = np.linspace(max(t, xx[0]), xx[-1], 40)
            ax.plot(xa, beta[0] + beta[1] * xa, color="#0b3d6e", lw=1.1, zorder=4)
            ax.plot(xb, beta[0] + beta[1] * xb + beta[2] * np.maximum(0.0, xb - t), color="#8a2f13", lw=1.1, zorder=4)
        elif rec["classification"] == "insufficient_evidence":
            fit = max(rec["weak_acceleration_runs"], key=lambda f: f["delta_bic"])
            ax.axvline(fit["knee_cycle"], color=neutral, lw=0.8, ls=":", zorder=2)
        ax.set_title(f"cell {cid} · {history}\n{label}", loc="left", pad=5)
        ax.set_xlim(0, 505)
        ax.set_xticks([0, 100, 200, 300, 400, 500])
        lo = min(q.min(), rpt_q.min()) - 15
        hi = max(q.max(), rpt_q.max()) + 15
        ax.set_ylim(lo, hi)
        ax.grid(True, axis="y", alpha=0.55)
        if index % 4 == 0:
            ax.set_ylabel("Capacity (mAh)")
        if index // 4 == 1:
            ax.set_xlabel("Cycle")
        if index == 0:
            ax.legend(loc="lower left", frameon=False, ncol=1, handlelength=1.8)
    fig.suptitle(
        "Dev51 measured degradation: 1C per-cycle capacity with 0.1C RPT endpoints, protocol stages and detected slope knees",
        x=0.06, y=0.985, ha="left", fontsize=9.5, fontweight="bold",
    )
    fig.text(
        0.06, 0.945,
        "Blue: full 1C capacity (Retention.csv); orange: 0.1C RPT endpoint (Retention_RPT.csv). Shaded blocks = protocol stage; dashed gray = RPT/switch boundary; dashed black = knee (k=5).",
        ha="left", fontsize=6.8, color=neutral,
    )
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

    # Overview figure: classification scatter + RPT interval fade medians.
    fig2, axes = plt.subplots(1, 3, figsize=(10.4, 3.2), dpi=200, gridspec_kw={"width_ratios": [1.25, 1.0, 1.0], "wspace": 0.32})
    palette = {
        "clear_sustained_acceleration": blue,
        "insufficient_evidence": orange,
        "no_clear_acceleration": aqua,
    }
    labels = {
        "clear_sustained_acceleration": "Clear sustained acceleration",
        "insufficient_evidence": "Insufficient evidence",
        "no_clear_acceleration": "No clear acceleration",
    }
    ax = axes[0]
    for status in palette:
        pts = [r for r in records.values() if r["classification"] == status]
        x = [r["retention_0p1c_rpt_pct_at_500"] for r in pts]
        y = [r["retention_1c_pct_at_500"] for r in pts]
        ax.scatter(x, y, s=26, color=palette[status], edgecolor="white", linewidth=0.6, label=f"{labels[status]} ({len(pts)})", zorder=3)
        for r in pts:
            if r["eol_1c_reached_by_500"] or r["cell_id"] == 55:
                offset = (4, -9) if r["cell_id"] in {54, 71} else (3, 2)
                ax.annotate(str(r["cell_id"]), (r["retention_0p1c_rpt_pct_at_500"], r["retention_1c_pct_at_500"]), xytext=offset, textcoords="offset points", fontsize=6.5, color=neutral)
    ax.axhline(80.0, color="#d03b3b", lw=0.8, ls="--")
    ax.axvline(80.0, color="#d03b3b", lw=0.8, ls="--")
    ax.text(80.4, 88.3, "80% SOH", color="#d03b3b", fontsize=6.5)
    ax.set_xlabel("0.1C RPT retention at 500 (%)")
    ax.set_ylabel("1C retention at 500 (%)")
    ax.set_title("Final retention: 1C vs 0.1C RPT", loc="left")
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False, fontsize=6.3, loc="lower right")

    ax = axes[1]
    intervals = np.arange(1, 5)
    for status in palette:
        pts = [r for r in records.values() if r["classification"] == status]
        drops = []
        for r in pts:
            rpt = np.array([rpt_vals[r["cell_id"]][c][0] for c in RPT_CYCLES]) * 1000.0
            drops.append(np.diff(rpt[1:]))
        med = np.median(np.array(drops), axis=0)
        ax.plot(intervals, -med, color=palette[status], lw=1.6, marker="o", ms=4, label=labels[status])
    ax.set_xticks(intervals)
    ax.set_xticklabels(["100→200", "200→300", "300→400", "400→500"])
    ax.set_ylabel("Median 0.1C fade per interval (mAh)")
    ax.set_title("0.1C RPT interval fade by class", loc="left")
    ax.grid(True, axis="y", alpha=0.5)
    ax.legend(frameon=False, fontsize=6.3, loc="upper left")

    ax = axes[2]
    labels_order = list(palette)
    counts = [payload["classification_counts"][s] for s in labels_order]
    bars = ax.bar(range(3), counts, color=[palette[s] for s in labels_order], width=0.68, edgecolor="white", linewidth=1)
    for bar, value in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, str(value), ha="center", va="bottom", fontsize=8, color="#0b0b0b")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Clear", "Insufficient", "No clear"], fontsize=7)
    ax.set_ylabel("Dev51 cells (n=51)")
    ax.set_ylim(0, max(counts) + 4)
    ax.set_title("Same-protocol 1C knee classification", loc="left")
    ax.grid(True, axis="y", alpha=0.5)
    fig2.savefig(output_path.with_name("dev51_overview_classification.png"), dpi=200)
    plt.close(fig2)


def publish_measured_diagnosis(
    *, data_root: Path, repo_root: Path, output_dir: Path
) -> tuple[dict[str, Any], list[Path]]:
    payload = analyze_dev51(data_root, repo_root)
    output_dir.mkdir(parents=True, exist_ok=False)
    json_path = output_dir / "dev51_measured_diagnosis.json"
    _write_exclusive(json_path, json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    report_path = output_dir / "report.md"
    _write_exclusive(report_path, _render_report(payload))
    csv_path = output_dir / "dev51_cell_classification.csv"
    fieldnames = [
        "cell_id", "history", "classification", "available_cycles",
        "fresh_1c_capacity_ah", "final_1c_capacity_ah", "retention_1c_pct_at_500",
        "rpt0_capacity_ah", "rpt500_capacity_ah", "retention_0p1c_rpt_pct_at_500",
        "eol_80pct_1c_cycle", "eol_80pct_0p1c_rpt_cycle",
        "rpt_boundary_j_median_mah", "rpt_excess_half_life_median_cycles",
        "protocol_switch_core_step_median_mah", "quality_issues", "observation_mismatches",
    ]
    lines = [",".join(fieldnames)]
    for row in sorted(payload["cells"], key=lambda r: int(r["cell_id"])):
        values = []
        for name in fieldnames:
            value = row.get(name, "")
            if isinstance(value, (list, dict)):
                value = json.dumps(value, ensure_ascii=False).replace('"', '""')
                values.append(f'"{value}"')
            elif value is None:
                values.append("")
            else:
                values.append(str(value))
        lines.append(",".join(values))
    _write_exclusive(csv_path, "\n".join(lines) + "\n")
    figure_path = output_dir / "dev51_representative_degradation.png"
    _build_figure(payload, data_root, figure_path)
    overview_path = output_dir / "dev51_overview_classification.png"
    return payload, [json_path, report_path, csv_path, figure_path, overview_path]
