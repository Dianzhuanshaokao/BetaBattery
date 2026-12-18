"""Offline RPT-boundary and early-1C signature for round-five Dev51 cells.

Only development-cell columns are selected from Retention.csv.  In particular,
the preregistered six-cell cohort, validation cells, and test cells are never
converted or retained as capacity values.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from cccv_simulation.round5_preregistration import PREREGISTERED_CELL_IDS, QUALITY_FLAGS
from cccv_simulation.rpt_shape_metrics import shape_metrics


SPLIT_CONFIG_RELATIVE = Path("configs/internal/sbi_0p1c_real_split.json")
RETENTION_RELATIVE = Path("LG_MJ1/raw/retention/Retention.csv")
RPT_CYCLES = (100, 200, 300, 400)
ACTION_CODES = ("M", "D", "H")
ACTION_PAIRS = ("M->M", "D->D", "H->H", "M->D", "D->M", "M->H", "H->M", "D->H", "H->D")
EXPECTED_WINDOW_COUNT = 51 * len(RPT_CYCLES)
METRIC_KEYS = (
    "j_obs_mah",
    "raw_drop_q1_q10_mah",
    "wave_frozen_e10_mah",
    "slope_10_50_mah_per_cycle",
    "slope_50_100_mah_per_cycle",
    "slope_20_100_mah_per_cycle",
    "quadratic_second_derivative_mah_per_cycle2",
    "late_slope_adjusted_raw_mah",
    "within_adj_k20_21_mah",
    "within_adj_k50_51_mah",
    "within_adj_all_median_mah",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_split(split_path: Path) -> tuple[list[int], set[int], set[int]]:
    with split_path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    groups = payload.get("cell_ids")
    if not isinstance(groups, Mapping):
        raise ValueError("registered real split config lacks cell_ids")
    development = [int(value) for value in groups.get("development", ())]
    validation = {int(value) for value in groups.get("validation", ())}
    test = {int(value) for value in groups.get("test", ())}
    dev51 = sorted(set(development) - set(PREREGISTERED_CELL_IDS))
    if len(development) != 57 or len(dev51) != 51:
        raise ValueError("registered split must contain 57 development cells and 51 Dev51 cells")
    if 8 not in dev51:
        raise ValueError("cell 8 must remain in the Dev51 development cohort")
    if not set(dev51).isdisjoint(set(PREREGISTERED_CELL_IDS)):
        raise ValueError("Dev51 overlaps the preregistered sealed cells")
    if not set(dev51).isdisjoint(validation | test):
        raise ValueError("Dev51 overlaps validation or test cells")
    return dev51, validation, test


def _selected_retention_values(
    path: Path,
    dev51_cell_ids: Sequence[int],
) -> tuple[dict[int, str], dict[int, dict[int, tuple[float | None, str | None]]], dict[str, Any]]:
    """Read histories and capacities only from the 51 explicitly selected columns."""
    allowed = set(int(value) for value in dev51_cell_ids)
    histories: dict[int, str] = {}
    capacities: dict[int, dict[int, tuple[float | None, str | None]]] = {
        cell_id: {} for cell_id in dev51_cell_ids
    }
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"Retention.csv is empty: {path}")
        allowed_columns: dict[int, int] = {}
        for cell_id in dev51_cell_ids:
            matches = [index for index, label in enumerate(header) if label == str(cell_id)]
            if not matches:
                raise ValueError(f"Retention.csv is missing Dev51 cell {cell_id}")
            if len(matches) != 1:
                raise ValueError(f"Retention.csv has duplicate Dev51 header for cell {cell_id}")
            allowed_columns[cell_id] = matches[0]

        action_row = next(reader, None)
        if action_row is None or not action_row or action_row[0].strip() != "CYC":
            raise ValueError(f"Retention.csv lacks its CYC/action-history row: {path}")
        for cell_id, col_idx in allowed_columns.items():
            if col_idx >= len(action_row):
                histories[cell_id] = ""
            else:
                histories[cell_id] = action_row[col_idx].strip()

        seen_cycles: set[int] = set()
        for row in reader:
            if not row or not row[0].strip():
                continue
            try:
                cycle = int(row[0].strip())
            except ValueError:
                continue
            if not 1 <= cycle <= 500:
                continue
            if cycle in seen_cycles:
                raise ValueError(f"duplicate numeric Retention.csv CYC row {cycle}")
            seen_cycles.add(cycle)
            for cell_id, col_idx in allowed_columns.items():
                if col_idx >= len(row):
                    capacities[cell_id][cycle] = (None, "missing_selected_cell_value")
                    continue
                token = row[col_idx].strip()
                try:
                    value = float(token)
                except ValueError:
                    capacities[cell_id][cycle] = (None, "non_numeric_selected_cell_value")
                    continue
                if not math.isfinite(value):
                    capacities[cell_id][cycle] = (None, "non_finite_selected_cell_value")
                elif value <= 0.0:
                    capacities[cell_id][cycle] = (None, "non_positive_selected_cell_value")
                else:
                    capacities[cell_id][cycle] = (value, None)

    provenance = {
        "source_path": str(path.resolve()),
        "allowed_cell_count": len(allowed),
        "allowed_cell_ids": list(dev51_cell_ids),
        "excluded_sealed_cell_ids": list(PREREGISTERED_CELL_IDS),
        "sealed_columns_unread": True,
        "test48_read": False,
        "retention_content_hash_recorded": False,
    }
    return histories, capacities, provenance


def _capacity(
    capacities: Mapping[int, Mapping[int, tuple[float | None, str | None]]],
    cell_id: int,
    cycle: int,
) -> tuple[float | None, str | None]:
    return capacities[cell_id].get(cycle, (None, "missing_cycle_row"))


def _analyze_window(
    cell_id: int,
    start_rpt: int,
    history_code: str,
    capacities: Mapping[int, Mapping[int, tuple[float | None, str | None]]],
) -> dict[str, Any]:
    preceding_index = (start_rpt // 100) - 1
    current_index = start_rpt // 100
    preceding_action = history_code[preceding_index] if preceding_index < len(history_code) else None
    current_action = history_code[current_index] if current_index < len(history_code) else None
    row: dict[str, Any] = {
        "cell_id": cell_id,
        "rpt_cycle": start_rpt,
        "preceding_action": preceding_action,
        "current_action": current_action,
        "action_pair": (
            f"{preceding_action}->{current_action}"
            if preceding_action in ACTION_CODES and current_action in ACTION_CODES
            else None
        ),
        "action_relation": (
            "same_action_cross_rpt"
            if preceding_action in ACTION_CODES and preceding_action == current_action
            else "switched_action_cross_rpt"
            if preceding_action in ACTION_CODES and current_action in ACTION_CODES
            else None
        ),
        "status": "complete",
        "missing_reason": None,
    }

    required_cycles = range(start_rpt, start_rpt + 101)
    missing_cycles: list[int] = []
    invalid_cycles: list[dict[str, Any]] = []
    values: dict[int, float] = {}
    for cycle in required_cycles:
        value, reason = _capacity(capacities, cell_id, cycle)
        if reason == "missing_cycle_row":
            missing_cycles.append(cycle)
        elif reason is not None:
            invalid_cycles.append({"cycle": cycle, "reason": reason})
        elif value is not None:
            values[cycle] = value
    if missing_cycles or invalid_cycles:
        row["status"] = "missing_or_incomplete"
        row["missing_reason"] = {
            "missing_cycle_rows": missing_cycles,
            "invalid_selected_cell_values": invalid_cycles,
        }
        return row
    if preceding_action not in ACTION_CODES or current_action not in ACTION_CODES:
        row["status"] = "missing_or_incomplete"
        row["missing_reason"] = {"invalid_or_missing_action_history": True}
        return row

    q_start = values[start_rpt]
    q = np.asarray([values[cycle] for cycle in range(start_rpt + 1, start_rpt + 101)], dtype=np.float64)
    shape = shape_metrics(q * 1000.0)
    cycle_index = np.arange(1.0, 101.0)
    slope, intercept = np.polyfit(cycle_index[19:], q[19:] * 1000.0, 1)
    detrended = {
        str(k): float(q[k - 1] * 1000.0 - (intercept + slope * k))
        for k in range(1, 21)
    }
    adjacent_deltas = (q[20:100] - q[19:99]) * 1000.0
    row.update(
        {
            "j_obs_mah": float((q[0] - q_start) * 1000.0),
            "raw_drop_q1_q10_mah": shape["raw_drop_q1_q10_mah"],
            "wave_frozen_e10_mah": shape["wave_frozen_e10_mah"],
            "slope_10_50_mah_per_cycle": shape["slope_10_50_mah_per_cycle"],
            "slope_50_100_mah_per_cycle": shape["slope_50_100_mah_per_cycle"],
            "slope_20_100_mah_per_cycle": shape["slope_20_100_mah_per_cycle"],
            "quadratic_second_derivative_mah_per_cycle2": shape[
                "quadratic_second_derivative_mah_per_cycle2"
            ],
            "late_slope_adjusted_raw_mah": shape["late_slope_adjusted_raw_mah"],
            "within_adj_k20_21_mah": float((q[20] - q[19]) * 1000.0),
            "within_adj_k50_51_mah": float((q[50] - q[49]) * 1000.0),
            "within_adj_all_median_mah": float(np.median(adjacent_deltas)),
            "detrended_excess_mah": detrended,
        }
    )
    return row


def _distribution(values: Sequence[float], expected_count: int, unique_cell_count: int) -> dict[str, Any]:
    finite = np.asarray([float(value) for value in values if math.isfinite(float(value))], dtype=np.float64)
    if finite.size:
        q25, median, q75 = (float(value) for value in np.percentile(finite, [25, 50, 75]))
        p10, p90 = (float(value) for value in np.percentile(finite, [10, 90]))
        positive_fraction = float(np.count_nonzero(finite > 0.0) / finite.size)
        positive_ge_3mah_fraction = float(np.count_nonzero(finite >= 3.0) / finite.size)
    else:
        q25 = median = q75 = p10 = p90 = positive_fraction = positive_ge_3mah_fraction = None
    return {
        "expected_count": int(expected_count),
        "valid_count": int(finite.size),
        "missing_count": int(expected_count - finite.size),
        "unique_cell_count": int(unique_cell_count),
        "median": median,
        "q25": q25,
        "q75": q75,
        "iqr": float(q75 - q25) if q25 is not None else None,
        "p10": p10,
        "p90": p90,
        "positive_fraction": positive_fraction,
        "positive_ge_3mah_fraction": positive_ge_3mah_fraction,
    }


def _summarize_rows(rows: Sequence[Mapping[str, Any]], expected_count: int | None = None) -> dict[str, Any]:
    expected = len(rows) if expected_count is None else int(expected_count)
    complete = [row for row in rows if row.get("status") == "complete"]
    metrics: dict[str, Any] = {}
    for key in METRIC_KEYS:
        values = [float(row[key]) for row in complete if row.get(key) is not None]
        cells = {int(row["cell_id"]) for row in complete if row.get(key) is not None}
        metrics[key] = _distribution(values, expected, len(cells))
    return {
        "expected_count": expected,
        "valid_count": len(complete),
        "missing_count": expected - len(complete),
        "unique_cell_count": len({int(row["cell_id"]) for row in complete}),
        "metrics": metrics,
    }


def _group_rows(rows: Sequence[Mapping[str, Any]], key_fn, group_keys: Iterable[str]) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = {key: [] for key in group_keys}
    for row in rows:
        key = key_fn(row)
        if key in grouped:
            grouped[key].append(row)
    return {key: _summarize_rows(grouped[key]) for key in grouped}


def _profile_for_group(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    expected = len(rows)
    complete = [row for row in rows if row.get("status") == "complete"]
    profile: dict[str, Any] = {}
    medians: list[float | None] = []
    for k in range(1, 21):
        values = [float(row["detrended_excess_mah"][str(k)]) for row in complete]
        summary = _distribution(values, expected, len({int(row["cell_id"]) for row in complete}))
        profile[str(k)] = {
            "expected_count": summary["expected_count"],
            "valid_count": summary["valid_count"],
            "missing_count": summary["missing_count"],
            "median": summary["median"],
            "q25": summary["q25"],
            "q75": summary["q75"],
            "iqr": summary["iqr"],
        }
        medians.append(summary["median"])

    def first_crossing(fraction: float) -> int | None:
        start = medians[0]
        if start is None or not math.isfinite(start) or start <= 0.0:
            return None
        threshold = fraction * start
        return next((k for k, value in enumerate(medians, start=1) if k > 1 and value is not None and value < threshold), None)

    return {
        "expected_count": expected,
        "valid_count": len(complete),
        "missing_count": expected - len(complete),
        "by_cycle": profile,
        "median_excess_k1_mah": medians[0],
        "first_cycle_below_50_percent_of_k1": first_crossing(0.5),
        "first_cycle_below_1_over_e_of_k1": first_crossing(1.0 / math.e),
    }


def _summaries(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    action_pairs = ACTION_PAIRS
    same_switch = ("same_action_cross_rpt", "switched_action_cross_rpt")
    by_rpt_cycle = {str(cycle): _summarize_rows([row for row in rows if row["rpt_cycle"] == cycle]) for cycle in RPT_CYCLES}
    by_action_pair = _group_rows(rows, lambda row: row.get("action_pair"), action_pairs)
    by_same_vs_switched = _group_rows(rows, lambda row: row.get("action_relation"), same_switch)
    by_rpt_and_action_pair: dict[str, Any] = {}
    for rpt_cycle, action_pair in itertools.product(RPT_CYCLES, action_pairs):
        group = [
            row for row in rows
            if row["rpt_cycle"] == rpt_cycle and row.get("action_pair") == action_pair
        ]
        by_rpt_and_action_pair[f"{rpt_cycle}|{action_pair}"] = _summarize_rows(group)

    complete = [row for row in rows if row.get("status") == "complete"]
    within_expected = len(rows)
    within_metrics = {
        "cross_rpt_j_obs_mah": [float(row["j_obs_mah"]) for row in complete],
        "within_adj_k20_21_mah": [float(row["within_adj_k20_21_mah"]) for row in complete],
        "within_adj_k50_51_mah": [float(row["within_adj_k50_51_mah"]) for row in complete],
        "within_adj_all_median_mah": [float(row["within_adj_all_median_mah"]) for row in complete],
        "j_obs_minus_within_adj_k20_21_mah": [
            float(row["j_obs_mah"] - row["within_adj_k20_21_mah"]) for row in complete
        ],
        "j_obs_minus_within_adj_k50_51_mah": [
            float(row["j_obs_mah"] - row["within_adj_k50_51_mah"]) for row in complete
        ],
        "j_obs_minus_within_adj_all_median_mah": [
            float(row["j_obs_mah"] - row["within_adj_all_median_mah"]) for row in complete
        ],
    }
    within_summary = {
        "expected_count": within_expected,
        "valid_count": len(complete),
        "missing_count": within_expected - len(complete),
        "unique_cell_count": len({int(row["cell_id"]) for row in complete}),
        "metrics": {
            key: _distribution(values, within_expected, len({int(row["cell_id"]) for row in complete}))
            for key, values in within_metrics.items()
        },
        "interpretation": "cross-RPT J_obs is compared with ordinary adjacent-cycle changes within the same nominal interval, where no RPT boundary occurs",
    }

    profile_groups: dict[str, list[Mapping[str, Any]]] = {"overall_dev51": list(rows)}
    for action in ACTION_CODES:
        pair = f"{action}->{action}"
        profile_groups[pair] = [row for row in rows if row.get("action_pair") == pair]
    profiles = {key: _profile_for_group(group) for key, group in profile_groups.items()}
    return {
        "overall_dev51": _summarize_rows(rows, expected_count=EXPECTED_WINDOW_COUNT),
        "by_same_vs_switched_action": by_same_vs_switched,
        "by_action_pair": by_action_pair,
        "by_rpt_cycle": by_rpt_cycle,
        "by_rpt_and_action_pair": by_rpt_and_action_pair,
        "within_interval_adjacent_controls": within_summary,
        "detrended_excess_profile_k1_to_20": profiles,
    }


def build_dev51_boundary_signature(
    *,
    data_root: Path,
    repo_root: Path,
    created_at_utc: str | None = None,
    git_commit_sha: str | None = None,
) -> dict[str, Any]:
    data_root = Path(data_root).expanduser().resolve()
    repo_root = Path(repo_root).expanduser().resolve()
    dev51, validation, test = _read_split(repo_root / SPLIT_CONFIG_RELATIVE)
    histories, capacities, source_provenance = _selected_retention_values(
        data_root / RETENTION_RELATIVE,
        dev51,
    )
    windows = [
        _analyze_window(cell_id, start_rpt, histories[cell_id], capacities)
        for cell_id in dev51
        for start_rpt in RPT_CYCLES
    ]
    if len(windows) != EXPECTED_WINDOW_COUNT:
        raise AssertionError("Dev51 output must retain all 204 expected windows")
    grouped = _summaries(windows)
    cell8 = [row for row in windows if row["cell_id"] == 8]
    overall_metrics = grouped["overall_dev51"]["metrics"]
    for row in cell8:
        pair_key = row.get("action_pair")
        matched_key = f"{row['rpt_cycle']}|{pair_key}" if pair_key else None
        row["dev51_group_comparison"] = {
            "overall_dev51_medians": {
                key: overall_metrics[key]["median"] for key in METRIC_KEYS
            },
            "matched_rpt_and_action_pair": (
                {
                    "group": matched_key,
                    "expected_count": grouped["by_rpt_and_action_pair"][matched_key]["expected_count"],
                    "valid_count": grouped["by_rpt_and_action_pair"][matched_key]["valid_count"],
                    "medians": {
                        key: grouped["by_rpt_and_action_pair"][matched_key]["metrics"][key]["median"]
                        for key in METRIC_KEYS
                    },
                }
                if matched_key
                else None
            ),
        }

    if git_commit_sha is None:
        try:
            git_commit_sha = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=repo_root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            git_commit_sha = "unavailable"

    return {
        "schema_version": 1,
        "analysis": "round5_dev51_rpt_boundary_recovery_and_early_1c_signature",
        "created_at_utc": created_at_utc or _utc_now(),
        "git_commit_sha": git_commit_sha,
        "cohort": {
            "development_cell_count": 57,
            "allowed_cell_count": len(dev51),
            "allowed_cell_ids": dev51,
            "excluded_sealed_cell_ids": list(PREREGISTERED_CELL_IDS),
            "validation_cell_count": len(validation),
            "test_cell_count": len(test),
            "sealed_columns_unread": True,
            "test48_read": False,
        },
        "fixed_denominator": {
            "expected_window_count": EXPECTED_WINDOW_COUNT,
            "cells": len(dev51),
            "rpt_cycles": list(RPT_CYCLES),
            "missing_windows_retained": True,
        },
        "source_provenance": source_provenance,
        "action_indexing": {
            "preceding_action_index": "(start_rpt // 100) - 1",
            "current_action_index": "start_rpt // 100",
            "verified_against": "cccv_simulation.round5_preregistration source action-history indexing",
        },
        "definitions": {
            "j_obs_mah": "(Q[start_rpt+1] - Q[start_rpt]) * 1000",
            "raw_drop_q1_q10_mah": "(q[0] - q[9]) * 1000",
            "wave_frozen_e10_mah": "((q[0]-q[10]) - (10/99)*(q[0]-q[99])) * 1000",
            "detrended_excess": "fit a+b*k over k=20..100; q[k-1]*1000 - (a+b*k), k=1..20",
            "within_interval_controls": "ordinary adjacent-cycle capacity changes within the same interval, with no intervening RPT",
        },
        "windows": windows,
        "summaries": grouped,
        "cell_8_windows": cell8,
        "quality_flags": dict(QUALITY_FLAGS),
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _write_exclusive(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite scientific output: {path}")
    fd, pending_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".pending", dir=path.parent)
    pending = Path(pending_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(pending, path)
        pending.unlink()
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except Exception:
        try:
            pending.unlink()
        except FileNotFoundError:
            pass
        raise


def output_paths(output_dir: Path) -> tuple[Path, Path]:
    return (
        Path(output_dir) / "dev51_boundary_signature.json",
        Path(output_dir) / "dev51_boundary_signature_report.md",
    )


def ensure_output_paths_available(output_dir: Path) -> None:
    for path in output_paths(output_dir):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite scientific output: {path}")


def _fmt(value: Any) -> str:
    return "—" if value is None else f"{float(value):.4f}"


def render_report(payload: Mapping[str, Any]) -> str:
    summaries = payload["summaries"]
    metric_labels = {
        "j_obs_mah": "J_obs (mAh)",
        "raw_drop_q1_q10_mah": "raw Q1–Q10 (mAh)",
        "wave_frozen_e10_mah": "Wave E10 (mAh)",
        "slope_10_50_mah_per_cycle": "slope 10–50 (mAh/cycle)",
        "slope_50_100_mah_per_cycle": "slope 50–100 (mAh/cycle)",
        "quadratic_second_derivative_mah_per_cycle2": "curvature (mAh/cycle²)",
        "within_adj_all_median_mah": "within adjacent median (mAh)",
    }
    selected = tuple(metric_labels)
    lines = [
        "# Round 5 Dev51 RPT-boundary and early-1C signature",
        "",
        f"- Created: `{payload['created_at_utc']}`",
        f"- Git commit: `{payload['git_commit_sha']}`",
        f"- Fixed denominator: **{payload['fixed_denominator']['expected_window_count']}** windows; "
        f"{summaries['overall_dev51']['valid_count']} complete, {summaries['overall_dev51']['missing_count']} missing/incomplete.",
        "- Column isolation: 51 Dev51 columns selected; sealed columns unread; `test48_read=false`.",
        "",
        "## Overall and action relation",
        "",
        "| Group | Expected | Valid | Missing | Metric | Median | IQR | Positive | ≥3 mAh |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    relation_groups = [("overall_dev51", summaries["overall_dev51"])] + [
        (name, item) for name, item in summaries["by_same_vs_switched_action"].items()
    ]
    for group_name, group in relation_groups:
        for key in selected:
            stat = group["metrics"][key]
            lines.append(
                f"| {group_name} | {group['expected_count']} | {group['valid_count']} | {group['missing_count']} | "
                f"{metric_labels[key]} | {_fmt(stat['median'])} | {_fmt(stat['iqr'])} | "
                f"{_fmt(stat['positive_fraction'])} | {_fmt(stat['positive_ge_3mah_fraction'])} |"
            )
    lines.extend(["", "## Same-action action pairs", "", "| Pair | Expected | Valid | J_obs median | J_obs IQR | J_obs positive |", "|---|---:|---:|---:|---:|---:|"])
    for pair in ("M->M", "D->D", "H->H"):
        group = summaries["by_action_pair"][pair]
        stat = group["metrics"]["j_obs_mah"]
        lines.append(
            f"| {pair} | {group['expected_count']} | {group['valid_count']} | {_fmt(stat['median'])} | "
            f"{_fmt(stat['iqr'])} | {_fmt(stat['positive_fraction'])} |"
        )
    lines.extend(["", "## Detrended excess decay", "", "| Group | k=1 median (mAh) | First below 50% | First below 1/e |", "|---|---:|---:|---:|"])
    for name, profile in summaries["detrended_excess_profile_k1_to_20"].items():
        lines.append(
            f"| {name} | {_fmt(profile['median_excess_k1_mah'])} | "
            f"{profile['first_cycle_below_50_percent_of_k1'] or '—'} | "
            f"{profile['first_cycle_below_1_over_e_of_k1'] or '—'} |"
        )
    lines.extend(["", "## Cell 8 boundary comparison", "", "| RPT | Action pair | Status | J_obs (mAh) | raw Q1–Q10 | Wave E10 | Dev51 matched J median |", "|---:|---|---|---:|---:|---:|---:|"])
    for row in payload["cell_8_windows"]:
        comparison = row["dev51_group_comparison"]["matched_rpt_and_action_pair"]
        matched_j = comparison["medians"]["j_obs_mah"] if comparison else None
        lines.append(
            f"| {row['rpt_cycle']} | {row['action_pair'] or '—'} | {row['status']} | "
            f"{_fmt(row.get('j_obs_mah'))} | {_fmt(row.get('raw_drop_q1_q10_mah'))} | "
            f"{_fmt(row.get('wave_frozen_e10_mah'))} | {_fmt(matched_j)} |"
        )
    lines.extend(
        [
            "",
            "Detailed per-window metrics, all grouped distributions, and the cycle-by-cycle detrended profile are in the JSON artifact.",
            "",
            "Quality flags: " + ", ".join(f"`{key}={value}`" for key, value in payload["quality_flags"].items()),
            "",
        ]
    )
    return "\n".join(lines)


def publish_dev51_boundary_signature(
    *,
    data_root: Path,
    repo_root: Path,
    output_dir: Path,
    created_at_utc: str | None = None,
    git_commit_sha: str | None = None,
) -> tuple[dict[str, Any], tuple[Path, Path]]:
    output_dir = Path(output_dir).expanduser().resolve()
    ensure_output_paths_available(output_dir)
    payload = build_dev51_boundary_signature(
        data_root=data_root,
        repo_root=repo_root,
        created_at_utc=created_at_utc,
        git_commit_sha=git_commit_sha,
    )
    json_path, report_path = output_paths(output_dir)
    json_text = json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    report_text = render_report(payload)
    _write_exclusive(json_path, json_text)
    _write_exclusive(report_path, report_text)
    return payload, (json_path, report_path)
