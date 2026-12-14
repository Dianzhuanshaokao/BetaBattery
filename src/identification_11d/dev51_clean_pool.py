"""Strict Dev51-only pool audit and round-three offline fits.

The file guard is deliberately small and runs before every access to a cell
path.  Pool artifacts and observation reports are only opened after their
cell id has passed that guard.  Retention.csv is projected onto Dev51 action
history columns; capacity fields from other cells are never converted.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np

from cccv_simulation.round5_preregistration import PREREGISTERED_CELL_IDS, QUALITY_FLAGS
from project_paths import PROJECT_ROOT


SPLIT_CONFIG_RELATIVE = Path("configs/internal/sbi_0p1c_real_split.json")
RETENTION_RELATIVE = Path("LG_MJ1/raw/retention/Retention.csv")
OBSERVATION_RELATIVE = Path("LG_MJ1/observations")
STAGE_A_POOL_RELATIVE = Path(
    "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d/pools"
)
STAGE_A_R1_POOL_RELATIVE = Path(
    "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r1/pools"
)
STAGE_A_R2_POOL_RELATIVE = Path(
    "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r2/pools"
)
ENDPOINT_PRIOR_POOL_RELATIVE = Path("MSCC/endpoint_shared_prior_1000_spatial_product")
STAGE_A_CELL_RUN_RELATIVE = Path(
    "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells"
)
SHARED_ENDPOINT_CONFIG_RELATIVE = Path("configs/joule_mj1_endpoint_sbi_shared.json")
INTERVAL_START_RPTS = (200, 300, 400)
EXPECTED_INTERVAL_COUNT = 51 * len(INTERVAL_START_RPTS)
ACTION_CODES = ("M", "D", "H")
NOMINAL_CAPACITY_AH = 3.5
OUTPUT_JSON_NAMES = (
    "dev51_11d_condition_scaler_projector.json",
    "dev51_7d_stage1_fit.json",
    "dev51_pool_audit.json",
)
OUTPUT_MARKDOWN_NAMES = ("summary.md", "dev51_round3_report.md")
OUTPUT_FILE_NAMES = (*OUTPUT_JSON_NAMES, *OUTPUT_MARKDOWN_NAMES)

_CELL_PATH_PATTERN = re.compile(r"(?<![A-Za-z0-9])cell[_-](\d+)(?!\d)", re.IGNORECASE)
_CSV_CELL_PATTERN = re.compile(r"_(\d+)\.csv(?:$|[?#])", re.IGNORECASE)
_CELL_DIR_PATTERN = re.compile(r"cell[_-](\d+)", re.IGNORECASE)


class Dev51PathRejected(ValueError):
    """A requested path names data outside the registered Dev51 allowlist."""


def assert_dev51_path_allowed(path: Path, *, allowed_cell_ids: Sequence[int]) -> None:
    """Reject held-out paths before opening or descending into them.

    ``allowed_cell_ids`` must be the registered Dev51 cohort (or a subset of
    it).  The registered six-cell preregistration cohort is rejected even if a
    caller accidentally includes one of those ids in its allowlist.
    """

    candidate = Path(path)
    value = candidate.as_posix()
    lowered = value.lower()
    blocked_tokens = ("test48", "heldout", "sac")
    if any(token in lowered for token in blocked_tokens):
        raise Dev51PathRejected(f"blocked path token in {candidate}")

    allowed = {int(value) for value in allowed_cell_ids}
    sealed = {int(value) for value in PREREGISTERED_CELL_IDS}
    if allowed & sealed:
        raise Dev51PathRejected("allowlist contains a preregistered sealed cell")

    referenced = {int(match.group(1)) for match in _CELL_PATH_PATTERN.finditer(value)}
    referenced.update(int(match.group(1)) for match in _CSV_CELL_PATTERN.finditer(value))
    blocked = referenced - allowed
    blocked.update(referenced & sealed)
    if blocked:
        raise Dev51PathRejected(
            f"path names cell ids outside the Dev51 allowlist: {sorted(blocked)}"
        )


class AuditSession:
    """Tracks every opened input file while retaining pre-open path guards."""

    def __init__(self) -> None:
        self.opened_files: list[str] = []

    def read_json(self, path: Path, *, allowed_cell_ids: Sequence[int]) -> Any:
        assert_dev51_path_allowed(path, allowed_cell_ids=allowed_cell_ids)
        with Path(path).open("r", encoding="utf-8") as handle:
            self.opened_files.append(str(Path(path).resolve()))
            return json.load(handle)

    def read_jsonl(self, path: Path, *, allowed_cell_ids: Sequence[int]) -> list[Any]:
        assert_dev51_path_allowed(path, allowed_cell_ids=allowed_cell_ids)
        rows: list[Any] = []
        with Path(path).open("r", encoding="utf-8") as handle:
            self.opened_files.append(str(Path(path).resolve()))
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        return rows


def _registered_dev51_cells(
    project_root: Path, session: AuditSession
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    split_path = project_root / SPLIT_CONFIG_RELATIVE
    payload = session.read_json(split_path, allowed_cell_ids=())
    groups = payload.get("cell_ids")
    if not isinstance(groups, Mapping):
        raise ValueError("registered real split config lacks cell_ids")
    development = tuple(int(value) for value in groups.get("development", ()))
    validation = tuple(int(value) for value in groups.get("validation", ()))
    test = tuple(int(value) for value in groups.get("test", ()))
    sealed = set(int(value) for value in PREREGISTERED_CELL_IDS)
    dev51 = tuple(sorted(set(development) - sealed))
    if len(development) != 57 or len(validation) != 12 or len(test) != 12 or len(dev51) != 51:
        raise ValueError("registered split must contain 57 development, 12 validation/test, and 51 Dev51 cells")
    if 8 not in dev51:
        raise ValueError("cell 8 must remain in the Dev51 cohort")
    if set(dev51) & (sealed | set(validation) | set(test)):
        raise ValueError("Dev51 overlaps preregistered, validation, or test cells")
    return dev51, validation, test


def _collect_cell_references(value: Any, *, context: str = "") -> set[int]:
    found: set[int] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            name = str(key).lower()
            nested_context = context
            if (
                "cell" in name
                or name in {"train", "validation", "test"} and "cell_groups" in context
                or name == "cell_groups"
            ):
                nested_context = f"{context}.{name}"
            found.update(_collect_cell_references(child, context=nested_context))
        return found
    if isinstance(value, (list, tuple, set, frozenset)):
        for child in value:
            found.update(_collect_cell_references(child, context=context))
        return found
    if isinstance(value, str):
        found.update(int(match.group(1)) for match in _CELL_PATH_PATTERN.finditer(value))
        found.update(int(match.group(1)) for match in _CSV_CELL_PATTERN.finditer(value))
        return found
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        if "cell" in context or context.endswith((".train", ".validation", ".test")):
            found.add(int(value))
    return found


def assess_upstream_provenance(
    document: Any, *, dev51_cell_ids: Sequence[int] | None = None
) -> dict[str, Any]:
    """Return a conservative sealed-cell exposure verdict for provenance data."""

    referenced = _collect_cell_references(document)
    sealed = sorted(referenced & {int(value) for value in PREREGISTERED_CELL_IDS})
    outside_dev51 = (
        []
        if dev51_cell_ids is None
        else sorted(referenced - {int(value) for value in dev51_cell_ids})
    )
    return {
        "referenced_cell_ids": sorted(referenced),
        "sealed_cell_references": sealed,
        "outside_dev51_cell_references": outside_dev51,
        "upstream_sealed_exposure": bool(sealed),
        "upstream_outside_dev51_exposure": bool(outside_dev51),
        "heldout_cells_excluded_verified": not bool(sealed or outside_dev51),
    }


def _stable_cell_key(cell_id: int) -> str:
    return hashlib.sha256(f"round3-dev51-v1|{int(cell_id)}".encode("ascii")).hexdigest()


def deterministic_dev51_split(
    dev51_cell_ids: Sequence[int],
    *,
    actions_by_cell: Mapping[int, Sequence[str]] | None = None,
    available_pool_cell_ids: Sequence[int] = (),
    validation_count: int = 11,
) -> dict[str, Any]:
    """Make a stable whole-cell split, forcing cell 8 into validation.

    Greedy pair swaps balance M/D/H coverage by start RPT and keep available
    pool cells in both partitions when at least two are available.
    """

    cells = tuple(sorted(set(int(value) for value in dev51_cell_ids)))
    if len(cells) != 51 or 8 not in cells:
        raise ValueError("Dev51 split requires the registered 51 cells including cell 8")
    if validation_count < 2 or validation_count >= len(cells):
        raise ValueError("validation_count must leave at least one train and two validation cells")
    if set(cells) & {int(value) for value in PREREGISTERED_CELL_IDS}:
        raise ValueError("Dev51 split cannot contain preregistered sealed cells")

    action_map = {
        int(cell): tuple(str(code) for code in codes)
        for cell, codes in (actions_by_cell or {}).items()
    }
    pool_cells = set(int(value) for value in available_pool_cell_ids) & set(cells)
    ordered = sorted((cell for cell in cells if cell != 8), key=lambda cell: (_stable_cell_key(cell), cell))
    val = {8, *ordered[: validation_count - 1]}
    train = set(cells) - val

    def score(candidate_val: set[int]) -> float:
        candidate_train = set(cells) - candidate_val
        target_fraction = len(candidate_val) / len(cells)
        total = 0.0
        for start_index in range(len(INTERVAL_START_RPTS)):
            for action in ACTION_CODES:
                total_count = sum(
                    start_index < len(action_map.get(cell, ()))
                    and action_map[cell][start_index] == action
                    for cell in cells
                )
                val_count = sum(
                    start_index < len(action_map.get(cell, ()))
                    and action_map[cell][start_index] == action
                    for cell in candidate_val
                )
                target = target_fraction * total_count
                total += (val_count - target) ** 2 / max(1.0, total_count)
        if len(pool_cells) >= 2:
            val_pool = len(candidate_val & pool_cells)
            target_pool = target_fraction * len(pool_cells)
            total += 4.0 * (val_pool - target_pool) ** 2 / len(pool_cells)
            if val_pool == 0 or val_pool == len(pool_cells):
                total += 1000.0
        for partition in (candidate_val, candidate_train):
            seen = {
                code
                for cell in partition
                for code in action_map.get(cell, ())
                if code in ACTION_CODES
            }
            total += 1000.0 * len(set(ACTION_CODES) - seen)
        return total

    # Deterministic local swaps remove any initial action/pool imbalance.
    while True:
        current = score(val)
        best_score = current
        best_swap: tuple[int, int] | None = None
        for leaving in sorted(val - {8}):
            for entering in sorted(train, key=lambda cell: (_stable_cell_key(cell), cell)):
                candidate = (val - {leaving}) | {entering}
                candidate_score = score(candidate)
                if candidate_score + 1e-12 < best_score:
                    best_score = candidate_score
                    best_swap = (leaving, entering)
        if best_swap is None:
            break
        leaving, entering = best_swap
        val.remove(leaving)
        val.add(entering)
        train.remove(entering)
        train.add(leaving)

    train_ids = tuple(sorted(train))
    val_ids = tuple(sorted(val))
    if len(train_ids) + len(val_ids) != 51 or set(train_ids) & set(val_ids) or 8 not in val_ids:
        raise RuntimeError("deterministic Dev51 split invariants failed")
    if set(train_ids) | set(val_ids) != set(cells):
        raise RuntimeError("deterministic Dev51 split lost registered cells")
    if set(train_ids + val_ids) & {int(value) for value in PREREGISTERED_CELL_IDS}:
        raise RuntimeError("deterministic Dev51 split contains a sealed cell")
    if len(pool_cells) >= 2 and (not set(train_ids) & pool_cells or not set(val_ids) & pool_cells):
        raise RuntimeError("available pool cells were not represented in both split partitions")
    return {
        "algorithm": "sha256-ranked initialization with deterministic action/pool balancing swaps",
        "validation_count": len(val_ids),
        "training_cell_ids": list(train_ids),
        "val_cell_ids": list(val_ids),
        "cell_8_in_validation": 8 in val_ids,
        "available_pool_cell_ids": sorted(pool_cells),
        "training_pool_cell_ids": sorted(set(train_ids) & pool_cells),
        "validation_pool_cell_ids": sorted(set(val_ids) & pool_cells),
        "action_counts_by_start_rpt": {
            str(start_rpt): {
                partition: {
                    action: sum(
                        start_index < len(action_map.get(cell, ()))
                        and action_map[cell][start_index] == action
                        for cell in ids
                    )
                    for action in ACTION_CODES
                }
                for partition, ids in (("dev51_train", train_ids), ("dev51_val", val_ids))
            }
            for start_index, start_rpt in enumerate(INTERVAL_START_RPTS)
        },
    }


def read_dev51_retention_actions(
    path: Path,
    *,
    allowed_cell_ids: Sequence[int],
    session: AuditSession,
) -> dict[int, str]:
    """Project only the registered Dev51 action-history columns from Retention.csv."""

    assert_dev51_path_allowed(path, allowed_cell_ids=allowed_cell_ids)
    allowed = tuple(sorted(set(int(value) for value in allowed_cell_ids)))
    actions: dict[int, str] = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        session.opened_files.append(str(Path(path).resolve()))
        reader = csv.reader(handle)
        header = next(reader, None)
        if not header:
            raise ValueError(f"Retention.csv is empty: {path}")
        column_indices: dict[int, int] = {}
        for cell_id in allowed:
            matches = [index for index, label in enumerate(header) if label.strip() == str(cell_id)]
            if len(matches) != 1:
                raise ValueError(f"Retention.csv must contain exactly one Dev51 column for cell {cell_id}")
            column_indices[cell_id] = matches[0]
        action_row = next(reader, None)
        if action_row is None or not action_row or action_row[0].strip() != "CYC":
            raise ValueError("Retention.csv lacks its CYC/action-history row")
        # Read only selected Dev51 cells.  Remaining rows are not consumed.
        for cell_id, index in column_indices.items():
            actions[cell_id] = action_row[index].strip() if index < len(action_row) else ""
    for cell_id, history in actions.items():
        if not history or any(code not in ACTION_CODES for code in history):
            raise ValueError(f"Dev51 cell {cell_id} has an invalid M/D/H action history")
    return actions


def _capacity_from_report(
    observations_dir: Path,
    *,
    cell_id: int,
    rpt_cycle: int,
    allowed_cell_ids: Sequence[int],
    session: AuditSession,
    cache: dict[tuple[int, int], tuple[float | None, str | None]],
) -> tuple[float | None, str | None]:
    key = (int(cell_id), int(rpt_cycle))
    if key in cache:
        return cache[key]
    report_path = observations_dir / f"cell_{cell_id}" / f"rpt_{rpt_cycle}" / "report.json"
    assert_dev51_path_allowed(report_path, allowed_cell_ids=allowed_cell_ids)
    if not report_path.is_file():
        cache[key] = (None, "missing_qv_report")
        return cache[key]
    report = session.read_json(report_path, allowed_cell_ids=allowed_cell_ids)
    if (
        report.get("cell_id") != cell_id
        or report.get("nominal_checkpoint_cycles") != rpt_cycle
        or report.get("status") != "encoded_not_inferred"
    ):
        cache[key] = (None, "invalid_qv_report_identity_or_status")
        return cache[key]
    try:
        value = float(report.get("endpoint_capacity_ah"))
    except (TypeError, ValueError):
        cache[key] = (None, "missing_or_non_numeric_endpoint_capacity")
        return cache[key]
    if not math.isfinite(value) or not 0.0 < value <= NOMINAL_CAPACITY_AH:
        cache[key] = (None, "invalid_endpoint_capacity")
        return cache[key]
    cache[key] = (value, None)
    return cache[key]


def construct_stage1_intervals(
    *,
    dev51_cell_ids: Sequence[int],
    action_histories: Mapping[int, str],
    capacities_by_cell_rpt: Mapping[int, Mapping[int, float | None]],
) -> list[dict[str, Any]]:
    """Construct all 153 expected intervals, preserving unavailable targets."""

    cells = tuple(sorted(set(int(value) for value in dev51_cell_ids)))
    if len(cells) != 51 or set(cells) & {int(value) for value in PREREGISTERED_CELL_IDS}:
        raise ValueError("interval construction requires the registered Dev51 cohort")
    rows: list[dict[str, Any]] = []
    for cell_id in cells:
        history = str(action_histories.get(cell_id, ""))
        for start_rpt in INTERVAL_START_RPTS:
            end_rpt = start_rpt + 100
            action_index = start_rpt // 100
            action = history[action_index] if action_index < len(history) else None
            previous = capacities_by_cell_rpt.get(cell_id, {}).get(start_rpt - 100)
            q_start = capacities_by_cell_rpt.get(cell_id, {}).get(start_rpt)
            q_end = capacities_by_cell_rpt.get(cell_id, {}).get(end_rpt)
            reasons: list[str] = []
            if action not in ACTION_CODES:
                reasons.append("missing_or_invalid_action_history")
            if previous is None:
                reasons.append(f"missing_qv_rpt_{start_rpt - 100}")
            if q_start is None:
                reasons.append(f"missing_qv_rpt_{start_rpt}")
            if q_end is None:
                reasons.append(f"missing_qv_rpt_{end_rpt}")
            row: dict[str, Any] = {
                "cell_id": cell_id,
                "start_rpt_cycle": start_rpt,
                "end_rpt_cycle": end_rpt,
                "action_code": action if action in ACTION_CODES else None,
                "status": "complete" if not reasons else "missing_input",
                "missing_reasons": reasons,
                "features_5d": None,
                "delta_q_obs_ah": None,
                "q_start_ah": q_start,
                "q_end_ah": q_end,
            }
            if not reasons:
                row["features_5d"] = [
                    float(action == "D"),
                    float(action == "H"),
                    float(start_rpt),
                    float(q_start) / NOMINAL_CAPACITY_AH,
                    (float(previous) - float(q_start)) / NOMINAL_CAPACITY_AH,
                ]
                row["delta_q_obs_ah"] = float(q_end) - float(q_start)
            rows.append(row)
    if len(rows) != EXPECTED_INTERVAL_COUNT:
        raise RuntimeError("Dev51 Stage-1 denominator changed from 153")
    return rows


def _interval_metrics(
    records: Sequence[Mapping[str, Any]], *, expected_count: int
) -> dict[str, Any]:
    errors = np.asarray([float(row["error_mah"]) for row in records], dtype=np.float64)
    return {
        "expected_count": int(expected_count),
        "scored_count": int(errors.size),
        "missing_count": int(max(0, expected_count - errors.size)),
        "mae_mah": None if not errors.size else float(np.mean(np.abs(errors))),
        "rmse_mah": None if not errors.size else float(np.sqrt(np.mean(errors**2))),
    }


def _group_metrics(
    records: Sequence[Mapping[str, Any]],
    *,
    group_key: str,
    group_values: Sequence[Any],
    expected_counts: Mapping[Any, int],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for value in group_values:
        subset = [row for row in records if row.get(group_key) == value]
        output[str(value)] = _interval_metrics(
            subset, expected_count=int(expected_counts.get(value, len(subset)))
        )
    return output


def _fit_and_score_stage1(
    interval_rows: Sequence[Mapping[str, Any]],
    *,
    training_cell_ids: Sequence[int],
    val_cell_ids: Sequence[int],
) -> dict[str, Any]:
    from sklearn.model_selection import GroupKFold

    from identification_7d.cccv_interval_model import (
        STAGE1_FEATURE_NAMES,
        STAGE1_GBR_PARAMS,
        _fit_stage1_gbr_l1,
        _predict_gbr_l1_scalar,
        _stage1_feature_vector,
    )

    train_set = set(int(value) for value in training_cell_ids)
    val_set = set(int(value) for value in val_cell_ids)
    valid_rows = [row for row in interval_rows if row.get("status") == "complete"]
    train_rows = [row for row in valid_rows if int(row["cell_id"]) in train_set]
    val_rows = [row for row in valid_rows if int(row["cell_id"]) in val_set]
    train_cells_present = sorted({int(row["cell_id"]) for row in train_rows})
    if any(int(row["cell_id"]) not in train_set for row in train_rows):
        raise RuntimeError("Stage-1 training row escaped Dev51-train")

    cv_records: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    fold_count = 0
    if len(train_cells_present) >= 5:
        splitter = GroupKFold(n_splits=5)
        x = np.vstack([_stage1_feature_vector(row["features_5d"]) for row in train_rows])
        y = np.asarray([float(row["delta_q_obs_ah"]) for row in train_rows], dtype=np.float64)
        groups = np.asarray([int(row["cell_id"]) for row in train_rows], dtype=np.int64)
        for fold_idx, (fit_idx, score_idx) in enumerate(splitter.split(x, y, groups), start=1):
            fit_rows = [train_rows[index] for index in fit_idx]
            test_rows = [train_rows[index] for index in score_idx]
            if set(int(row["cell_id"]) for row in fit_rows) & set(int(row["cell_id"]) for row in test_rows):
                raise RuntimeError("whole-cell Stage-1 CV fold leaked a cell")
            payload = _fit_stage1_gbr_l1(fit_rows)
            for row in test_rows:
                features = _stage1_feature_vector(row["features_5d"])
                predicted_delta = float(_predict_gbr_l1_scalar(payload, features))
                actual_delta = float(row["delta_q_obs_ah"])
                cv_records.append({
                    "cell_id": int(row["cell_id"]),
                    "start_rpt_cycle": int(row["start_rpt_cycle"]),
                    "action_code": str(row["action_code"]),
                    "actual_delta_q_obs_ah": actual_delta,
                    "predicted_delta_q_obs_ah": predicted_delta,
                    "predicted_end_capacity_ah": float(row["q_start_ah"]) + predicted_delta,
                    "error_mah": 1000.0 * (predicted_delta - actual_delta),
                })
            fold_rows.append({
                "fold": fold_idx,
                "training_cell_ids": sorted(set(int(train_rows[index]["cell_id"]) for index in fit_idx)),
                "heldout_cell_ids": sorted(set(int(train_rows[index]["cell_id"]) for index in score_idx)),
                "training_interval_count": len(fit_rows),
                "heldout_interval_count": len(test_rows),
                "metrics": _interval_metrics(
                    [
                        {"error_mah": record["error_mah"]}
                        for record in cv_records[-len(test_rows):]
                    ],
                    expected_count=len(test_rows),
                ),
            })
            fold_count += 1

    final_model: dict[str, Any] | None = None
    final_model_error: str | None = None
    if train_rows:
        try:
            final_model = _fit_stage1_gbr_l1(train_rows)
        except (ValueError, FloatingPointError) as exc:
            final_model_error = f"{type(exc).__name__}: {exc}"

    val_records: list[dict[str, Any]] = []
    if final_model is not None:
        for row in val_rows:
            predicted_delta = float(
                _predict_gbr_l1_scalar(final_model, _stage1_feature_vector(row["features_5d"]))
            )
            actual_delta = float(row["delta_q_obs_ah"])
            val_records.append({
                "cell_id": int(row["cell_id"]),
                "start_rpt_cycle": int(row["start_rpt_cycle"]),
                "action_code": str(row["action_code"]),
                "actual_delta_q_obs_ah": actual_delta,
                "predicted_delta_q_obs_ah": predicted_delta,
                "actual_end_capacity_ah": float(row["q_end_ah"]),
                "predicted_end_capacity_ah": float(row["q_start_ah"]) + predicted_delta,
                "error_mah": 1000.0 * (predicted_delta - actual_delta),
            })

    cv_expected = len(train_set) * len(INTERVAL_START_RPTS)
    val_expected = len(val_set) * len(INTERVAL_START_RPTS)
    cv_action_expected: dict[str, int] = {action: 0 for action in ACTION_CODES}
    val_action_expected: dict[str, int] = {action: 0 for action in ACTION_CODES}
    cv_rpt_expected = {rpt: len(train_set) for rpt in INTERVAL_START_RPTS}
    val_rpt_expected = {rpt: len(val_set) for rpt in INTERVAL_START_RPTS}
    for row in interval_rows:
        cid = int(row["cell_id"])
        action = row.get("action_code")
        if action in ACTION_CODES:
            if cid in train_set:
                cv_action_expected[action] += 1
            elif cid in val_set:
                val_action_expected[action] += 1
    status = "fitted" if final_model is not None and fold_count == 5 else "incomplete"
    return {
        "status": status,
        "feature_order": list(STAGE1_FEATURE_NAMES),
        "target": "delta_q_obs_ah = Q_0.1C,end - Q_0.1C,start; predicted end capacity = start capacity + predicted delta",
        "target_units": "Ah",
        "estimator": "GradientBoostingRegressor with cell-equal sample weights",
        "estimator_params": dict(STAGE1_GBR_PARAMS),
        "expected_interval_denominator": EXPECTED_INTERVAL_COUNT,
        "valid_interval_count": len(valid_rows),
        "missing_interval_count": EXPECTED_INTERVAL_COUNT - len(valid_rows),
        "training_cell_ids_requested": sorted(train_set),
        "training_cell_ids_used": train_cells_present,
        "val_cell_ids": sorted(val_set),
        "whole_cell_cv": {
            "fold_count": fold_count,
            "folds": fold_rows,
            "overall": _interval_metrics(cv_records, expected_count=cv_expected),
            "by_action": _group_metrics(
                cv_records,
                group_key="action_code",
                group_values=ACTION_CODES,
                expected_counts=cv_action_expected,
            ),
            "by_start_rpt": _group_metrics(
                cv_records,
                group_key="start_rpt_cycle",
                group_values=INTERVAL_START_RPTS,
                expected_counts=cv_rpt_expected,
            ),
            "predictions": cv_records,
        },
        "holdout": {
            "overall": _interval_metrics(val_records, expected_count=val_expected),
            "by_action": _group_metrics(
                val_records,
                group_key="action_code",
                group_values=ACTION_CODES,
                expected_counts=val_action_expected,
            ),
            "by_start_rpt": _group_metrics(
                val_records,
                group_key="start_rpt_cycle",
                group_values=INTERVAL_START_RPTS,
                expected_counts=val_rpt_expected,
            ),
            "cell_8": _interval_metrics(
                [record for record in val_records if int(record["cell_id"]) == 8],
                expected_count=len(INTERVAL_START_RPTS),
            ),
            "predictions": val_records,
        },
        "fitted_parameters": final_model,
        "fit_error": final_model_error,
    }


def _source_provenance_files(
    *,
    results_root: Path,
    cell_id: int,
    pool_record: Mapping[str, Any],
    allowed_cell_ids: Sequence[int],
    session: AuditSession,
) -> dict[str, Any]:
    """Read only this Dev51 cell's upstream run and checkpoint metadata."""

    source_root = results_root / STAGE_A_CELL_RUN_RELATIVE / f"cell_{cell_id}"
    assert_dev51_path_allowed(source_root, allowed_cell_ids=allowed_cell_ids)
    cell_run_path = source_root / "cell_run.json"
    run: Mapping[str, Any] | None = None
    assert_dev51_path_allowed(cell_run_path, allowed_cell_ids=allowed_cell_ids)
    if cell_run_path.is_file():
        raw_run = session.read_json(cell_run_path, allowed_cell_ids=allowed_cell_ids)
        run = raw_run if isinstance(raw_run, Mapping) else None
    source_files: list[dict[str, Any]] = []
    seven_d = None if run is None else run.get("seven_d_log10_values")
    if run is None:
        return {
            "cell_run_path": str(cell_run_path),
            "cell_run_verified": False,
            "upstream_checkpoint_metadata": [],
            "seven_d_log10_values": None,
            "upstream_cell_references": [],
            "source_provenance_complete": False,
        }

    refs = _collect_cell_references(run)
    candidate_spec_path = (
        results_root
        / STAGE_A_CELL_RUN_RELATIVE
        / "candidate_specs"
        / f"cell_{cell_id}_rpt_200.json"
    )
    assert_dev51_path_allowed(candidate_spec_path, allowed_cell_ids=allowed_cell_ids)
    candidate_spec: Mapping[str, Any] | None = None
    if candidate_spec_path.is_file():
        raw_spec = session.read_json(candidate_spec_path, allowed_cell_ids=allowed_cell_ids)
        if isinstance(raw_spec, Mapping):
            candidate_spec = raw_spec
            refs.update(_collect_cell_references(candidate_spec))
    expected_ids = (100, 200, 300, 400)
    for rpt in expected_ids:
        if rpt == 100:
            checkpoint_meta_path = source_root / "rpt_100" / "rpt100_effective_state.json"
        else:
            checkpoint_meta_path = (
                source_root / f"rpt_{rpt}" / "endpoint_full_charge" / "endpoint_checkpoint.json"
            )
        assert_dev51_path_allowed(checkpoint_meta_path, allowed_cell_ids=allowed_cell_ids)
        item: dict[str, Any] = {
            "rpt_cycle": rpt,
            "path": str(checkpoint_meta_path),
            "exists": checkpoint_meta_path.is_file(),
            "identity_verified": False,
            "seven_d_matches_cell_run": False,
        }
        if item["exists"]:
            try:
                document = session.read_json(checkpoint_meta_path, allowed_cell_ids=allowed_cell_ids)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                item["read_error"] = f"{type(exc).__name__}: {exc}"
            else:
                provenance = document.get("provenance", {}) if isinstance(document, Mapping) else {}
                declared_cell = document.get("cell_id") if isinstance(document, Mapping) else None
                declared_rpt = document.get("rpt_cycle") if isinstance(document, Mapping) else None
                if not isinstance(provenance, Mapping):
                    provenance = {}
                declared_cell = declared_cell if declared_cell is not None else provenance.get("cell_id")
                declared_rpt = declared_rpt if declared_rpt is not None else provenance.get("rpt_cycle")
                candidate_7d = document.get("seven_d_log10_values") if isinstance(document, Mapping) else None
                if candidate_7d is None and isinstance(run, Mapping):
                    candidate_7d = provenance.get("seven_d_log10_values")
                matches_7d = False
                if seven_d is not None and candidate_7d is not None:
                    try:
                        matches_7d = bool(np.array_equal(
                            np.asarray(seven_d, dtype=np.float64),
                            np.asarray(candidate_7d, dtype=np.float64),
                        ))
                    except (TypeError, ValueError):
                        matches_7d = False
                item.update({
                    "identity_verified": declared_cell == cell_id and declared_rpt == rpt,
                    "seven_d_matches_cell_run": matches_7d,
                    "provenance": dict(provenance),
                    "cell_references": sorted(_collect_cell_references(document)),
                })
                refs.update(_collect_cell_references(document))
        source_files.append(item)
    candidate_spec_7d_matches = False
    if isinstance(candidate_spec, Mapping) and seven_d is not None:
        try:
            candidate_spec_7d_matches = bool(np.array_equal(
                np.asarray(seven_d, dtype=np.float64),
                np.asarray(candidate_spec.get("theta_log10"), dtype=np.float64),
            ))
        except (TypeError, ValueError):
            candidate_spec_7d_matches = False
    complete = bool(
        run.get("status") == "completed"
        and set(int(value) for value in run.get("completed_rpt_ages", ())) >= {100, 200, 300, 400}
        and isinstance(candidate_spec, Mapping)
        and candidate_spec.get("cell_id") == cell_id
        and candidate_spec.get("end_rpt_cycle") == 200
        and candidate_spec.get("candidate_source") == "stage_a_18cell_manifest_uniform_7d"
        and candidate_spec_7d_matches
        and all(item["exists"] and item["identity_verified"] and item["seven_d_matches_cell_run"] for item in source_files)
    )
    return {
        "cell_run_path": str(cell_run_path),
        "candidate_spec_path": str(candidate_spec_path),
        "candidate_spec_verified": bool(
            isinstance(candidate_spec, Mapping)
            and candidate_spec.get("cell_id") == cell_id
            and candidate_spec.get("end_rpt_cycle") == 200
            and candidate_spec.get("candidate_source") == "stage_a_18cell_manifest_uniform_7d"
            and candidate_spec_7d_matches
        ),
        "cell_run_verified": run.get("cell_id") == cell_id and run.get("status") == "completed",
        "source_group": (
            "train" if cell_id in _stage_a_training_ids()
            else "validation" if cell_id in _stage_a_validation_ids()
            else "test" if cell_id in _stage_a_test_ids()
            else "unregistered"
        ),
        "upstream_checkpoint_metadata": source_files,
        "seven_d_log10_values": seven_d,
        "upstream_cell_references": sorted(refs),
        "source_provenance_complete": complete,
    }


def _stage_a_training_ids() -> tuple[int, ...]:
    from scripts.joule_mj1_endpoint_pool_shard import STAGE_A_TRAIN_CELL_IDS

    return tuple(int(value) for value in STAGE_A_TRAIN_CELL_IDS)


def _stage_a_validation_ids() -> tuple[int, ...]:
    from scripts.joule_mj1_endpoint_pool_shard import STAGE_A_VALIDATION_CELL_IDS

    return tuple(int(value) for value in STAGE_A_VALIDATION_CELL_IDS)


def _stage_a_test_ids() -> tuple[int, ...]:
    from scripts.joule_mj1_endpoint_pool_shard import STAGE_A_TEST_CELL_IDS

    return tuple(int(value) for value in STAGE_A_TEST_CELL_IDS)


def _pool_children(
    root: Path, *, allowed_cell_ids: Sequence[int]
) -> dict[int, tuple[Path, list[Path]]]:
    """List a root and descend only into allowlisted ``cell_<id>`` directories."""

    assert_dev51_path_allowed(root, allowed_cell_ids=allowed_cell_ids)
    if not root.is_dir():
        return {}
    allowed = {int(value) for value in allowed_cell_ids}
    children: dict[int, tuple[Path, list[Path]]] = {}
    for entry in root.iterdir():
        match = _CELL_DIR_PATTERN.fullmatch(entry.name)
        if match is None:
            continue
        cell_id = int(match.group(1))
        if cell_id not in allowed:
            continue
        assert_dev51_path_allowed(entry, allowed_cell_ids=allowed_cell_ids)
        if not entry.is_dir():
            continue
        files: list[Path] = []
        for child in entry.iterdir():
            assert_dev51_path_allowed(child, allowed_cell_ids=allowed_cell_ids)
            files.append(child)
        children[cell_id] = (entry, files)
    return children


def audit_dev51_pools(
    *,
    results_root: Path,
    allowed_cell_ids: Sequence[int],
    session: AuditSession,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Audit only allowlisted cell directories in the registered pool roots."""

    stage_a_train_ids = _stage_a_training_ids()
    stage_a_validation_ids = _stage_a_validation_ids()
    stage_a_test_ids = _stage_a_test_ids()
    families = (
        (
            "conditional_11d",
            results_root / STAGE_A_POOL_RELATIVE,
            "prior_p_phys",
        ),
        (
            "conditional_11d_r1",
            results_root / STAGE_A_R1_POOL_RELATIVE,
            "proposal",
        ),
        (
            "conditional_11d_r2",
            results_root / STAGE_A_R2_POOL_RELATIVE,
            "proposal",
        ),
        (
            "endpoint_shared_prior_1000_spatial_product",
            results_root / ENDPOINT_PRIOR_POOL_RELATIVE,
            "proposal",
        ),
    )
    shared_config_path = project_root / SHARED_ENDPOINT_CONFIG_RELATIVE
    shared_config: Mapping[str, Any] | None = None
    if shared_config_path.is_file():
        value = session.read_json(shared_config_path, allowed_cell_ids=allowed_cell_ids)
        if isinstance(value, Mapping):
            shared_config = value
    shared_training_ids: tuple[int, ...] = ()
    shared_endpoint_by_cell: dict[int, Mapping[str, Any]] = {}
    if isinstance(shared_config, Mapping):
        cell_groups = shared_config.get("cell_groups", {})
        if isinstance(cell_groups, Mapping):
            shared_training_ids = tuple(int(value) for value in cell_groups.get("train", ()))
        raw_endpoints = shared_config.get("cell_endpoints", ())
        if isinstance(raw_endpoints, list):
            shared_endpoint_by_cell = {
                int(entry["cell_id"]): entry
                for entry in raw_endpoints
                if isinstance(entry, Mapping) and entry.get("cell_id") is not None
            }

    family_reports: dict[str, Any] = {}
    all_records: list[dict[str, Any]] = []
    for family_name, root, pool_kind in families:
        cells = _pool_children(root, allowed_cell_ids=allowed_cell_ids)
        family_records: list[dict[str, Any]] = []
        for cell_id, (cell_dir, children) in sorted(cells.items()):
            by_name = {child.name: child for child in children}

            def read_optional_json(name: str) -> Any:
                candidate = by_name.get(name)
                if candidate is None:
                    return None
                assert_dev51_path_allowed(candidate, allowed_cell_ids=allowed_cell_ids)
                if not candidate.is_file():
                    return None
                return session.read_json(candidate, allowed_cell_ids=allowed_cell_ids)

            manifest = read_optional_json("manifest.json")
            summary = read_optional_json("smoke_summary.json")
            attempts = read_optional_json("attempts.json")
            native_condition = read_optional_json("native_condition.json")
            attempt_status_counts: dict[str, int] = {}
            if isinstance(attempts, list):
                for attempt in attempts:
                    if isinstance(attempt, Mapping):
                        status = str(attempt.get("status", "unknown"))
                        attempt_status_counts[status] = attempt_status_counts.get(status, 0) + 1
            elif isinstance(summary, Mapping) and isinstance(summary.get("attempt_status_counts"), Mapping):
                attempt_status_counts = {
                    str(key): int(value) for key, value in summary["attempt_status_counts"].items()
                }

            source = _source_provenance_files(
                results_root=results_root,
                cell_id=cell_id,
                pool_record={},
                allowed_cell_ids=allowed_cell_ids,
                session=session,
            ) if family_name == "conditional_11d" else {
                "cell_run_verified": False,
                "upstream_checkpoint_metadata": [],
                "seven_d_log10_values": None,
                "upstream_cell_references": [],
                "source_provenance_complete": False,
            }
            shared_source_spec: Mapping[str, Any] | None = None
            shared_source_path: Path | None = None
            if family_name == "endpoint_shared_prior_1000_spatial_product":
                endpoint_entry = shared_endpoint_by_cell.get(cell_id, {})
                raw_spec_path = endpoint_entry.get("source_7d_spec_path")
                if isinstance(raw_spec_path, str) and raw_spec_path:
                    spec_path = Path(raw_spec_path).expanduser()
                    if spec_path.is_absolute():
                        shared_source_path = spec_path.resolve()
                    elif spec_path.parts and spec_path.parts[0] == "results":
                        shared_source_path = (results_root / Path(*spec_path.parts[1:])).resolve()
                    else:
                        shared_source_path = (project_root / spec_path).resolve()
                    assert_dev51_path_allowed(
                        shared_source_path, allowed_cell_ids=allowed_cell_ids
                    )
                    if shared_source_path.is_file():
                        raw_shared_spec = session.read_json(
                            shared_source_path, allowed_cell_ids=allowed_cell_ids
                        )
                        if isinstance(raw_shared_spec, Mapping):
                            shared_source_spec = raw_shared_spec
                source_spec_cell_matches = False
                if isinstance(shared_source_spec, Mapping):
                    try:
                        source_spec_cell_matches = int(shared_source_spec.get("cell_id", -1)) == cell_id
                    except (TypeError, ValueError):
                        source_spec_cell_matches = False
                source = {
                    "source_7d_spec_path": None if shared_source_path is None else str(shared_source_path),
                    "source_7d_spec_present": shared_source_spec is not None,
                    "source_7d_spec_identity_verified": source_spec_cell_matches,
                    "source_7d_spec": shared_source_spec,
                    "source_7d_role": endpoint_entry.get("source_7d_role"),
                    "source_7d_draw_index": endpoint_entry.get("source_7d_draw_index"),
                    "source_11d_role": endpoint_entry.get("source_11d_role"),
                    "source_provenance_complete": False,
                }
            upstream_sources: list[Any] = [manifest, summary, attempts, native_condition, source]
            reasons: list[str] = []
            if family_name == "conditional_11d":
                upstream_sources.append({"stage_a_training_cell_ids": stage_a_train_ids})
                upstream_sources.append({"stage_a_validation_cell_ids": stage_a_validation_ids})
                upstream_sources.append({"stage_a_test_cell_ids": stage_a_test_ids})
            else:
                upstream_sources.append({"shared_endpoint_training_cell_ids": shared_training_ids})
            provenance = assess_upstream_provenance(
                upstream_sources, dev51_cell_ids=allowed_cell_ids
            )
            if family_name == "conditional_11d":
                if set(stage_a_train_ids) & {int(value) for value in PREREGISTERED_CELL_IDS}:
                    provenance["upstream_sealed_exposure"] = True
                    provenance["sealed_cell_references"] = sorted(
                        set(provenance["sealed_cell_references"])
                        | (set(stage_a_train_ids) & {int(value) for value in PREREGISTERED_CELL_IDS})
                    )
                    reasons.append("stage_a_source_training_roster_includes_preregistered_cells")
            elif family_name == "endpoint_shared_prior_1000_spatial_product":
                if set(shared_training_ids) & {int(value) for value in PREREGISTERED_CELL_IDS}:
                    provenance["upstream_sealed_exposure"] = True
                    provenance["sealed_cell_references"] = sorted(
                        set(provenance["sealed_cell_references"])
                        | (set(shared_training_ids) & {int(value) for value in PREREGISTERED_CELL_IDS})
                    )
                    reasons.append("shared_endpoint_model_training_cohort_includes_preregistered_cells")

            candidate_spec = summary.get("candidate_spec", {}) if isinstance(summary, Mapping) else {}
            prior_report = summary.get("prior_report", {}) if isinstance(summary, Mapping) else {}
            if not isinstance(candidate_spec, Mapping):
                candidate_spec = {}
            if not isinstance(prior_report, Mapping):
                prior_report = {}
            sampling_mode = summary.get("sampling_mode") if isinstance(summary, Mapping) else None
            attempted = None
            succeeded = None
            if isinstance(manifest, Mapping):
                attempted = manifest.get("candidate_count")
                succeeded = manifest.get("completed_count")
            if isinstance(summary, Mapping):
                attempted = summary.get("candidate_count_generated", summary.get("candidate_count_requested", attempted))
                succeeded = summary.get("success_count", succeeded)
            shard_count = sum(
                1 for child in children
                if child.suffix.lower() in {".npz", ".npy"}
                and child.is_file()
            )
            is_prior = sampling_mode == "prior" and prior_report.get("solver_success_conditioned") is False
            is_proposal = (
                pool_kind == "proposal"
                or bool(candidate_spec.get("candidate_source"))
                and "posterior" in str(candidate_spec.get("candidate_source")).lower()
            )
            source_complete = bool(source.get("source_provenance_complete", False)) if isinstance(source, Mapping) else False
            upstream_exposure = bool(provenance["upstream_sealed_exposure"])
            heldout_verified = bool(
                source_complete and provenance["heldout_cells_excluded_verified"]
            )
            if not source_complete and family_name == "conditional_11d":
                reasons.append("per_cell_checkpoint_or_7d_source_provenance_incomplete")
            if upstream_exposure and not reasons:
                reasons.append("upstream_provenance_references_preregistered_cell")
            record = {
                "pool_family": family_name,
                "pool_kind": "prior_p_phys" if is_prior and not is_proposal else "proposal" if is_proposal else pool_kind,
                "cell_id": cell_id,
                "pool_path": str(cell_dir),
                "manifest_present": isinstance(manifest, Mapping),
                "shard_file_count": shard_count,
                "attempted_count": None if attempted is None else int(attempted),
                "succeeded_count": None if succeeded is None else int(succeeded),
                "attempt_status_counts": attempt_status_counts,
                "sampling_mode": sampling_mode,
                "prior_sampling": prior_report.get("sampling"),
                "prior_solver_success_conditioned": prior_report.get("solver_success_conditioned"),
                "candidate_source": candidate_spec.get("candidate_source"),
                "initial_11d_source": candidate_spec.get("initial_11d_source"),
                "seven_d_role": (
                    manifest.get("seven_d_role") if isinstance(manifest, Mapping)
                    else candidate_spec.get("source_7d_role")
                ),
                "checkpoint": summary.get("checkpoint") if isinstance(summary, Mapping) else None,
                "source_provenance": source,
                "referenced_cell_ids": provenance["referenced_cell_ids"],
                "sealed_cell_references": provenance["sealed_cell_references"],
                "outside_dev51_cell_references": provenance["outside_dev51_cell_references"],
                "upstream_sealed_exposure": upstream_exposure,
                "upstream_outside_dev51_exposure": provenance["upstream_outside_dev51_exposure"],
                "heldout_cells_excluded_verified": heldout_verified,
                "clean_for_dev51_condition_fit": bool(is_prior and heldout_verified),
                "provenance_notes": reasons,
            }
            family_records.append(record)
            all_records.append(record)
        present = bool(root.is_dir())
        family_clean = [record for record in family_records if record["clean_for_dev51_condition_fit"]]
        family_contaminated = [record for record in family_records if record["upstream_sealed_exposure"]]
        family_complete = bool(family_records) and all(
            record["heldout_cells_excluded_verified"] for record in family_records
        )
        family_reports[family_name] = {
            "path": str(root),
            "status": "audited" if present else "absent",
            "pool_count": len(family_records),
            "cell_ids": sorted(record["cell_id"] for record in family_records),
            "clean_prior_pool_count": len(family_clean),
            "clean_prior_cell_ids": sorted(record["cell_id"] for record in family_clean),
            "contaminated_pool_count": len(family_contaminated),
            "contaminated_cell_ids": sorted(record["cell_id"] for record in family_contaminated),
            "upstream_sealed_exposure": any(record["upstream_sealed_exposure"] for record in family_records),
            "upstream_outside_dev51_exposure": any(
                record["upstream_outside_dev51_exposure"] for record in family_records
            ),
            "heldout_cells_excluded_verified": family_complete,
            "pools": family_records,
        }
    total_clean = [record for record in all_records if record["clean_for_dev51_condition_fit"]]
    return {
        "families": family_reports,
        "pool_count": len(all_records),
        "pool_cell_ids": sorted({record["cell_id"] for record in all_records}),
        "clean_prior_pool_count": len(total_clean),
        "clean_prior_cell_ids": sorted({record["cell_id"] for record in total_clean}),
        "contaminated_pool_count": sum(
            1 for record in all_records if record["upstream_sealed_exposure"]
        ),
        "contaminated_cell_ids": sorted({
            record["cell_id"] for record in all_records if record["upstream_sealed_exposure"]
        }),
        "pools": all_records,
    }


def _condition_scaler_payload(
    *,
    pool_audit: Mapping[str, Any],
    training_cell_ids: Sequence[int],
    val_cell_ids: Sequence[int],
    results_root: Path,
    allowed_cell_ids: Sequence[int],
    session: AuditSession,
) -> dict[str, Any]:
    clean_pool_ids = set(int(value) for value in pool_audit.get("clean_prior_cell_ids", ()))
    training_ids = sorted(clean_pool_ids & set(int(value) for value in training_cell_ids))
    validation_ids = sorted(clean_pool_ids & set(int(value) for value in val_cell_ids))
    common = {
        "condition_dimension": 188,
        "training_cell_ids": training_ids,
        "val_cell_ids": validation_ids,
        "requested_dev51_train_cell_ids": sorted(int(value) for value in training_cell_ids),
        "requested_dev51_val_cell_ids": sorted(int(value) for value in val_cell_ids),
        "svd_explained_variance_ratio": [],
        "cumulative_explained_variance_ratio": None,
        "projector_output_dim": None,
        "scaler": None,
        "projector": None,
    }
    if len(training_ids) < 2:
        return {
            **common,
            "status": "not_fitted_no_verified_clean_contexts",
            "fit_selection_provenance": {
                "training_cell_ids": training_ids,
                "val_cell_ids": validation_ids,
                "heldout_cells_excluded_verified": False,
                "reason": "fewer than two verified clean Dev51-train condition contexts",
            },
        }

    from cccv_simulation.endpoint_state import (
        EndpointCheckpoint,
        NativeEndpointContext,
        _CHECKPOINT_SERIALIZATION,
        _CHECKPOINT_STATE_FILE,
        _CheckpointUnpickler,
    )
    from identification_11d.endpoint_condition import (
        EXPECTED_CONDITION_DIMENSION,
        extract_endpoint_native_condition,
        fit_endpoint_condition_projector,
        fit_endpoint_condition_scaler,
    )

    conditions = []
    for cell_id in training_ids:
        pool = next(
            item for item in pool_audit.get("pools", ())
            if int(item.get("cell_id", -1)) == cell_id and item.get("clean_for_dev51_condition_fit")
        )
        checkpoint_path = Path(str(pool.get("checkpoint")))
        assert_dev51_path_allowed(checkpoint_path, allowed_cell_ids=allowed_cell_ids)
        metadata = session.read_json(checkpoint_path, allowed_cell_ids=allowed_cell_ids)
        if not isinstance(metadata, Mapping) or metadata.get("state_serialization") != _CHECKPOINT_SERIALIZATION:
            raise ValueError(f"Dev51 clean checkpoint has unsupported serialization: {checkpoint_path}")
        state_path = checkpoint_path.with_name(_CHECKPOINT_STATE_FILE)
        assert_dev51_path_allowed(state_path, allowed_cell_ids=allowed_cell_ids)
        with state_path.open("rb") as handle:
            session.opened_files.append(str(state_path.resolve()))
            state = _CheckpointUnpickler(handle).load()
        if not isinstance(state, Mapping) or set(state) != {"solution", "boundary", "handoff"}:
            raise ValueError(f"Dev51 checkpoint state is incomplete: {state_path}")
        checkpoint = EndpointCheckpoint(
            native_solution=state["solution"],
            boundary=state["boundary"],
            pending_handoff=state["handoff"],
            mechanical_lam_increment_mol=metadata["mechanical_lam_increment_mol"],
            model_time_s=metadata["model_time_s"],
            seven_d_log10_values=tuple(metadata["seven_d_log10_values"]),
            sei_reference_thickness_m=metadata["sei_reference_thickness_m"],
            provenance=metadata.get("provenance", {}),
            metadata=metadata,
        )
        context = NativeEndpointContext.from_rpt_checkpoint(checkpoint)
        if context.cell_id != cell_id:
            raise ValueError("Dev51 clean checkpoint identity differs from its pool cell")
        condition = extract_endpoint_native_condition(context)
        if condition.dimension != EXPECTED_CONDITION_DIMENSION or condition.cell_id != cell_id:
            raise ValueError("Dev51 clean native condition differs from the registered 188D schema")
        conditions.append(condition)
    scaler = fit_endpoint_condition_scaler(
        conditions,
        training_cell_ids=training_ids,
    )
    projector = fit_endpoint_condition_projector(
        scaler,
        conditions,
        mode="svd",
        rank=None,
        whiten=True,
    )
    singular = np.asarray(projector.singular_values, dtype=np.float64)
    variance = singular**2
    ratios = variance / float(np.sum(variance)) if variance.size and float(np.sum(variance)) else np.zeros_like(variance)
    upstream_clean = all(
        bool(item.get("heldout_cells_excluded_verified"))
        for item in pool_audit.get("pools", ())
        if int(item.get("cell_id", -1)) in training_ids
    )
    if not upstream_clean:
        raise RuntimeError("condition scaler was selected from a pool with unverified sealed-cell provenance")
    return {
        **common,
        "status": "fitted",
        "training_cell_ids": list(scaler.training_cell_ids),
        "svd_explained_variance_ratio": [float(value) for value in ratios],
        "cumulative_explained_variance_ratio": float(np.sum(ratios)),
        "projector_output_dim": projector.output_dim,
        "scaler": scaler.to_dict(),
        "projector": projector.to_dict(),
        "fit_selection_provenance": {
            "training_cell_ids": list(scaler.training_cell_ids),
            "val_cell_ids": validation_ids,
            "heldout_cells_excluded_verified": bool(upstream_clean),
            "condition_sources": [
                str(Path(str(item.get("checkpoint"))).resolve())
                for item in pool_audit.get("pools", ())
                if int(item.get("cell_id", -1)) in training_ids
            ],
        },
    }


def _build_interval_rows_from_sources(
    *,
    data_root: Path,
    dev51_cell_ids: Sequence[int],
    action_histories: Mapping[int, str],
    session: AuditSession,
) -> list[dict[str, Any]]:
    observations_dir = data_root / OBSERVATION_RELATIVE
    assert_dev51_path_allowed(observations_dir, allowed_cell_ids=dev51_cell_ids)
    cache: dict[tuple[int, int], tuple[float | None, str | None]] = {}
    capacities: dict[int, dict[int, float | None]] = {}
    for cell_id in dev51_cell_ids:
        capacities[cell_id] = {}
        for rpt_cycle in (100, 200, 300, 400, 500):
            value, _ = _capacity_from_report(
                observations_dir,
                cell_id=cell_id,
                rpt_cycle=rpt_cycle,
                allowed_cell_ids=dev51_cell_ids,
                session=session,
                cache=cache,
            )
            capacities[cell_id][rpt_cycle] = value
    rows = construct_stage1_intervals(
        dev51_cell_ids=dev51_cell_ids,
        action_histories=action_histories,
        capacities_by_cell_rpt=capacities,
    )
    # Preserve the specific input failure reason for each fixed-denominator row.
    for row in rows:
        for rpt in (row["start_rpt_cycle"] - 100, row["start_rpt_cycle"], row["end_rpt_cycle"]):
            reason = cache.get((int(row["cell_id"]), int(rpt)), (None, None))[1]
            if reason and row["status"] != "complete":
                row["missing_reasons"] = [
                    item for item in row["missing_reasons"]
                    if item != f"missing_qv_rpt_{rpt}"
                ] + [reason]
    return rows


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git_commit_sha(project_root: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _atomic_write_exclusive(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".pending",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        # Hard-link publication fails atomically if another process created the
        # destination after the preflight check.
        os.link(temp_path, path)
    except FileExistsError:
        raise FileExistsError(f"refusing to overwrite existing output: {path}") from None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def publish_dev51_artifacts(
    *,
    output_dir: Path,
    condition_payload: Mapping[str, Any],
    stage1_payload: Mapping[str, Any],
    summary_markdown: str,
    pool_audit_payload: Mapping[str, Any],
    round3_report_markdown: str,
) -> dict[str, Any]:
    """Publish the complete Dev51 artifact set with exclusive atomic links."""

    targets = [Path(output_dir) / name for name in OUTPUT_FILE_NAMES]
    existing = [str(path) for path in targets if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite existing Dev51 output(s): " + ", ".join(existing))
    documents = (
        json.dumps(_jsonable(condition_payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        json.dumps(_jsonable(stage1_payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        json.dumps(_jsonable(pool_audit_payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        summary_markdown,
        round3_report_markdown,
    )
    for path, body in zip(targets, documents, strict=True):
        _atomic_write_exclusive(path, body)
    return {str(path): path.stat().st_size for path in targets}


def _render_summary_markdown(
    *,
    split: Mapping[str, Any],
    pool_audit: Mapping[str, Any],
    condition_payload: Mapping[str, Any],
    stage1_payload: Mapping[str, Any],
    commit_sha: str,
    created_at_utc: str,
) -> str:
    train_ids = ", ".join(str(value) for value in split["training_cell_ids"])
    val_ids = ", ".join(str(value) for value in split["val_cell_ids"])
    cv = stage1_payload.get("whole_cell_cv", {})
    holdout = stage1_payload.get("holdout", {})
    cv_overall = cv.get("overall", {}) if isinstance(cv, Mapping) else {}
    holdout_overall = holdout.get("overall", {}) if isinstance(holdout, Mapping) else {}
    return (
        "# Round 3 Dev51 offline fit\n\n"
        f"- Commit: `{commit_sha}`\n"
        f"- Created: `{created_at_utc}`\n"
        f"- Dev51 train ({len(split['training_cell_ids'])}): {train_ids}\n"
        f"- Dev51 validation ({len(split['val_cell_ids'])}, cell 8 included): {val_ids}\n"
        f"- 11D clean prior pools: {pool_audit.get('clean_prior_pool_count', 0)}; "
        f"contaminated pools: {pool_audit.get('contaminated_pool_count', 0)}\n"
        f"- 11D condition fit status: `{condition_payload.get('status')}`; "
        f"dimension: {condition_payload.get('condition_dimension')}; "
        f"SVD output: {condition_payload.get('projector_output_dim')}\n"
        f"- 7D Stage 1: {stage1_payload.get('valid_interval_count')}/153 valid intervals; "
        f"whole-cell CV MAE/RMSE: {cv_overall.get('mae_mah')} / {cv_overall.get('rmse_mah')} mAh; "
        f"Dev51-val MAE/RMSE: {holdout_overall.get('mae_mah')} / {holdout_overall.get('rmse_mah')} mAh\n"
        f"- `heldout_cells_excluded_verified` (11D): "
        f"`{condition_payload.get('fit_selection_provenance', {}).get('heldout_cells_excluded_verified')}`; "
        f"(7D): `{stage1_payload.get('fit_selection_provenance', {}).get('heldout_cells_excluded_verified')}`\n"
        "- Slurm jobs: 0\n"
    )


def _build_pool_audit_artifact(condition_payload: Mapping[str, Any]) -> dict[str, Any]:
    pool_audit = condition_payload.get("pool_audit")
    if not isinstance(pool_audit, Mapping):
        raise ValueError("condition-scaler artifact lacks a pool_audit object")
    return {
        "artifact_kind": "dev51_pool_audit",
        "created_at_utc": condition_payload.get("created_at_utc"),
        "git_commit_sha": condition_payload.get("git_commit_sha"),
        "condition_fit_status": condition_payload.get("status"),
        "heldout_cells_excluded_verified": bool(
            (condition_payload.get("fit_selection_provenance") or {}).get(
                "heldout_cells_excluded_verified", False
            )
        ),
        "QUALITY_FLAGS": dict(condition_payload.get("QUALITY_FLAGS") or {}),
        **dict(pool_audit),
    }


def _render_round3_report(
    *,
    condition_payload: Mapping[str, Any],
    stage1_payload: Mapping[str, Any],
) -> str:
    pool_audit = _build_pool_audit_artifact(condition_payload)
    split = condition_payload.get("split") or stage1_payload.get("split") or {}
    cv = stage1_payload.get("whole_cell_cv") or {}
    holdout = stage1_payload.get("holdout") or {}
    cv_overall = cv.get("overall") or {}
    holdout_overall = holdout.get("overall") or {}
    cell8 = holdout.get("cell_8") or {}
    lines = [
        "# Round 3 Dev51 report",
        "",
        "This report is rendered from the persisted Dev51 condition-scaler and 7D Stage 1 artifacts.",
        f"Commit: `{condition_payload.get('git_commit_sha')}`; created: `{condition_payload.get('created_at_utc')}`.",
        "",
        "## 11D pool audit",
        "",
        f"- Condition fit status: `{condition_payload.get('status')}`.",
        f"- Pools audited: {pool_audit.get('pool_count', 0)}; clean prior pools: {pool_audit.get('clean_prior_pool_count', 0)}; contaminated pools: {pool_audit.get('contaminated_pool_count', 0)}.",
        f"- Pools verified for Dev51 condition fitting: `{pool_audit.get('heldout_cells_excluded_verified')}`.",
        "",
        "## 7D Stage 1 fit",
        "",
        f"- Fit status: `{stage1_payload.get('status')}`; valid intervals: {stage1_payload.get('valid_interval_count')}/{stage1_payload.get('expected_interval_denominator', stage1_payload.get('fixed_denominator'))}; missing intervals: {stage1_payload.get('missing_interval_count')}.",
        f"- Whole-cell CV ({cv_overall.get('scored_count', 0)}/{cv_overall.get('expected_count', 0)} scored): MAE `{cv_overall.get('mae_mah')}` mAh; RMSE `{cv_overall.get('rmse_mah')}` mAh.",
        f"- Dev51 validation ({holdout_overall.get('scored_count', 0)}/{holdout_overall.get('expected_count', 0)} scored): MAE `{holdout_overall.get('mae_mah')}` mAh; RMSE `{holdout_overall.get('rmse_mah')}` mAh.",
        f"- Cell 8 validation ({cell8.get('scored_count', 0)}/{cell8.get('expected_count', 0)} scored): MAE `{cell8.get('mae_mah')}` mAh; RMSE `{cell8.get('rmse_mah')}` mAh.",
        f"- Cell 8 is in the Dev51 validation split: `{bool(split.get('cell_8_in_validation', 8 in split.get('val_cell_ids', ())))}`.",
        f"- Heldout-cell exclusion verified for 7D Stage 1: `{(stage1_payload.get('fit_selection_provenance') or {}).get('heldout_cells_excluded_verified')}`.",
        "",
        "The 11D pool audit and 7D Stage 1 fit have separate provenance and exclusion verdicts. `summary.md` remains the compact run summary.",
        "",
    ]
    return "\n".join(lines)


def publish_missing_dev51_reports(output_dir: str | Path) -> dict[str, Any]:
    """Publish only missing canonical reports from the two persisted fit inputs."""
    output_dir = Path(output_dir).expanduser().resolve()
    targets = [output_dir / "dev51_pool_audit.json", output_dir / "dev51_round3_report.md"]
    existing = [str(path) for path in targets if path.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite existing canonical Dev51 report(s): " + ", ".join(existing)
        )
    condition_path = output_dir / "dev51_11d_condition_scaler_projector.json"
    stage1_path = output_dir / "dev51_7d_stage1_fit.json"
    missing_inputs = [str(path) for path in (condition_path, stage1_path) if not path.is_file()]
    if missing_inputs:
        raise FileNotFoundError("persisted Dev51 report inputs are missing: " + ", ".join(missing_inputs))
    condition_payload = json.loads(condition_path.read_text(encoding="utf-8"))
    stage1_payload = json.loads(stage1_path.read_text(encoding="utf-8"))
    if not isinstance(condition_payload, Mapping) or not isinstance(stage1_payload, Mapping):
        raise ValueError("persisted Dev51 report inputs must be JSON objects")
    pool_audit_payload = _build_pool_audit_artifact(condition_payload)
    round3_report = _render_round3_report(
        condition_payload=condition_payload,
        stage1_payload=stage1_payload,
    )
    documents = (
        json.dumps(_jsonable(pool_audit_payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        round3_report,
    )
    for path, body in zip(targets, documents, strict=True):
        _atomic_write_exclusive(path, body)
    return {
        "status": "published_missing_reports",
        "output_files": {str(path): path.stat().st_size for path in targets},
    }


def run_dev51_clean_pool_fit(
    *,
    data_root: str | Path,
    results_root: str | Path,
    output_dir: str | Path,
    project_root: str | Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Run the guarded pool audit and both Dev51-only offline fit paths."""

    data_root = Path(data_root).expanduser().resolve()
    results_root = Path(results_root).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    project_root = Path(project_root).expanduser().resolve()
    session = AuditSession()
    dev51, validation_ids, test_ids = _registered_dev51_cells(project_root, session)
    pool_audit = audit_dev51_pools(
        results_root=results_root,
        allowed_cell_ids=dev51,
        session=session,
        project_root=project_root,
    )
    retention_path = data_root / RETENTION_RELATIVE
    action_histories = read_dev51_retention_actions(
        retention_path,
        allowed_cell_ids=dev51,
        session=session,
    )
    split = deterministic_dev51_split(
        dev51,
        actions_by_cell={
            cell_id: tuple(
                history[start_rpt // 100]
                for start_rpt in INTERVAL_START_RPTS
                if start_rpt // 100 < len(history)
            )
            for cell_id, history in action_histories.items()
        },
        available_pool_cell_ids=pool_audit["pool_cell_ids"],
    )
    interval_rows = _build_interval_rows_from_sources(
        data_root=data_root,
        dev51_cell_ids=dev51,
        action_histories=action_histories,
        session=session,
    )
    stage1_fit = _fit_and_score_stage1(
        interval_rows,
        training_cell_ids=split["training_cell_ids"],
        val_cell_ids=split["val_cell_ids"],
    )
    condition_fit = _condition_scaler_payload(
        pool_audit=pool_audit,
        training_cell_ids=split["training_cell_ids"],
        val_cell_ids=split["val_cell_ids"],
        results_root=results_root,
        allowed_cell_ids=dev51,
        session=session,
    )
    commit_sha = _git_commit_sha(project_root)
    created_at_utc = _utc_now()
    shared_metadata = {
        "git_commit_sha": commit_sha,
        "created_at_utc": created_at_utc,
        "QUALITY_FLAGS": dict(QUALITY_FLAGS),
    }
    condition_artifact = {
        **shared_metadata,
        **condition_fit,
        "split": split,
        "pool_audit": pool_audit,
        "opened_files": list(session.opened_files),
        "validation_cell_ids_excluded_from_fit": list(validation_ids),
        "test_cell_ids_excluded_from_fit": list(test_ids),
    }
    missing = [row for row in interval_rows if row["status"] != "complete"]
    stage1_artifact = {
        **shared_metadata,
        **stage1_fit,
        "split": split,
        "fixed_denominator": EXPECTED_INTERVAL_COUNT,
        "missing_intervals": [
            {
                "cell_id": int(row["cell_id"]),
                "start_rpt_cycle": int(row["start_rpt_cycle"]),
                "end_rpt_cycle": int(row["end_rpt_cycle"]),
                "action_code": row.get("action_code"),
                "missing_reasons": list(row["missing_reasons"]),
            }
            for row in missing
        ],
        "interval_status_counts": {
            "complete": len(interval_rows) - len(missing),
            "missing_input": len(missing),
        },
        "input_provenance": {
            "observation_reports_only": True,
            "retention_source": str(retention_path),
            "retention_projected_cell_ids": list(dev51),
            "sealed_retention_columns_unread": True,
            "test48_read": False,
        },
        "fit_selection_provenance": {
            "training_cell_ids": sorted(int(value) for value in split["training_cell_ids"]),
            "validation_cell_ids": sorted(int(value) for value in split["val_cell_ids"]),
            "whole_cell_cv": True,
            "source_files_are_dev51_only": True,
            "upstream_checkpoint_or_proposal_sources_used": [],
            "heldout_cells_excluded_verified": bool(
                set(split["training_cell_ids"]).issubset(set(dev51))
                and set(split["val_cell_ids"]).issubset(set(dev51))
                and all(int(row["cell_id"]) in set(dev51) for row in interval_rows)
            ),
        },
        "opened_files": list(session.opened_files),
    }
    summary_markdown = _render_summary_markdown(
        split=split,
        pool_audit=pool_audit,
        condition_payload=condition_artifact,
        stage1_payload=stage1_artifact,
        commit_sha=commit_sha,
        created_at_utc=created_at_utc,
    )
    pool_audit_artifact = _build_pool_audit_artifact(condition_artifact)
    round3_report_markdown = _render_round3_report(
        condition_payload=condition_artifact,
        stage1_payload=stage1_artifact,
    )
    sizes = publish_dev51_artifacts(
        output_dir=output_dir,
        condition_payload=condition_artifact,
        stage1_payload=stage1_artifact,
        summary_markdown=summary_markdown,
        pool_audit_payload=pool_audit_artifact,
        round3_report_markdown=round3_report_markdown,
    )
    return {
        "status": "completed",
        "git_commit_sha": commit_sha,
        "created_at_utc": created_at_utc,
        "dev51_cell_count": len(dev51),
        "training_cell_ids": split["training_cell_ids"],
        "val_cell_ids": split["val_cell_ids"],
        "cell_8_in_validation": split["cell_8_in_validation"],
        "clean_prior_pool_count": pool_audit["clean_prior_pool_count"],
        "contaminated_pool_count": pool_audit["contaminated_pool_count"],
        "condition_fit_status": condition_fit["status"],
        "condition_dimension": condition_fit["condition_dimension"],
        "condition_projector_output_dim": condition_fit["projector_output_dim"],
        "stage1_expected_interval_denominator": EXPECTED_INTERVAL_COUNT,
        "stage1_valid_interval_count": stage1_fit["valid_interval_count"],
        "stage1_missing_interval_count": stage1_fit["missing_interval_count"],
        "stage1_cv_overall": stage1_fit["whole_cell_cv"]["overall"],
        "stage1_val_overall": stage1_fit["holdout"]["overall"],
        "stage1_cell_8": stage1_fit["holdout"]["cell_8"],
        "opened_file_count": len(session.opened_files),
        "output_files": sizes,
    }
