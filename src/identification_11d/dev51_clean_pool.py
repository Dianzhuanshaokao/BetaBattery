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
TRACK2A_OUTPUT_RELATIVE = Path(
    "CCCV/issue33_digital_twin/round5/round5_track2a_audit"
)
TRACK2A_REPORT_NAME = "track2a_source_lineage_report.md"
TRACK2A_AUDIT_NAME = "track2a_source_lineage_audit.json"
TRACK2A_ROUND3_FILE_NAMES = (
    "dev51_11d_condition_scaler_projector.json",
    "dev51_7d_stage1_fit.json",
    "dev51_pool_audit.json",
    "dev51_round3_report.md",
    "summary.md",
)
TRACK2A_PRIOR_SEED = 20261214
TRACK2A_PRIOR_CANDIDATE_COUNT = 8
TRACK2A_PILOT_ATTEMPTS_PER_CONTEXT = 128

_CELL_PATH_PATTERN = re.compile(r"(?<![A-Za-z0-9])cell[_-](\d+)(?!\d)", re.IGNORECASE)
_CSV_CELL_PATTERN = re.compile(r"_(\d+)\.csv(?:$|[?#])", re.IGNORECASE)
_CELL_DIR_PATTERN = re.compile(r"cell[_-](\d+)", re.IGNORECASE)


class Dev51PathRejected(ValueError):
    """A requested path names data outside the registered Dev51 allowlist."""


def assert_dev51_path_allowed(path: Path, *, allowed_cell_ids: Sequence[int]) -> None:
    """Reject held-out paths before opening or descending into them.

    ``allowed_cell_ids`` must be the registered Dev51 cohort (or a subset of
    it).  The registered six-cell preregistration cohort is rejected even if a
    caller accidentally includes one of those ids in its allowlist.  Both the
    input spelling and the symlink-resolved target are checked before access.
    """

    candidate = Path(path)
    allowed = {int(value) for value in allowed_cell_ids}
    sealed = {int(value) for value in PREREGISTERED_CELL_IDS}
    if allowed & sealed:
        raise Dev51PathRejected("allowlist contains a preregistered sealed cell")
    resolved = candidate.resolve(strict=False)
    for checked in (candidate, resolved):
        value = checked.as_posix()
        lowered = value.lower()
        blocked_tokens = ("test48", "heldout", "sac")
        if any(token in lowered for token in blocked_tokens):
            raise Dev51PathRejected(f"blocked path token in {checked}")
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
        resolved = Path(path).resolve(strict=False)
        with resolved.open("r", encoding="utf-8") as handle:
            self.opened_files.append(str(resolved))
            return json.load(handle)

    def read_jsonl(self, path: Path, *, allowed_cell_ids: Sequence[int]) -> list[Any]:
        assert_dev51_path_allowed(path, allowed_cell_ids=allowed_cell_ids)
        resolved = Path(path).resolve(strict=False)
        rows: list[Any] = []
        with resolved.open("r", encoding="utf-8") as handle:
            self.opened_files.append(str(resolved))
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
    resolved = Path(path).resolve(strict=False)
    with resolved.open(newline="", encoding="utf-8-sig") as handle:
        session.opened_files.append(str(resolved))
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


def _track2a_safe_path(
    path: str | Path, *, allowed_cell_ids: Sequence[int] = ()
) -> Path:
    """Resolve aliases before rejecting disallowed paths and returning a target."""

    candidate = Path(path).expanduser()
    assert_dev51_path_allowed(candidate, allowed_cell_ids=allowed_cell_ids)
    return candidate.resolve(strict=False)


def _track2a_read_json(
    path: str | Path, *, allowed_cell_ids: Sequence[int] = ()
) -> tuple[Any, Path]:
    resolved = _track2a_safe_path(path, allowed_cell_ids=allowed_cell_ids)
    if not resolved.is_file():
        raise FileNotFoundError(f"allowlisted JSON source is missing: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, (dict, list)):
        raise ValueError(f"allowlisted JSON source must be an object or array: {resolved}")
    return value, resolved


def _track2a_sha256(path: str | Path, *, allowed_cell_ids: Sequence[int] = ()) -> str:
    resolved = _track2a_safe_path(path, allowed_cell_ids=allowed_cell_ids)
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _track2a_round3_hashes(round3_dir: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for name in TRACK2A_ROUND3_FILE_NAMES:
        path = round3_dir / name
        resolved = _track2a_safe_path(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"required Round 3 Dev51 source is missing: {resolved}")
        hashes[name] = _track2a_sha256(resolved)
    return hashes


def _track2a_source_record(
    *,
    source_id: str,
    path: str | Path,
    classification: str,
    evidence: Sequence[str],
    sha256: str | None = None,
    **metadata: Any,
) -> dict[str, Any]:
    resolved = _track2a_safe_path(path)
    record: dict[str, Any] = {
        "source_id": source_id,
        "path": str(Path(path)),
        "resolved_path": str(resolved),
        "classification": classification,
        "evidence": list(evidence),
    }
    if sha256 is not None:
        record["sha256"] = sha256
    record.update(metadata)
    return record


def deterministic_track2a_prior_candidates(
    *,
    project_root: str | Path = PROJECT_ROOT,
    prior_config_path: str | Path | None = None,
    seed: int = TRACK2A_PRIOR_SEED,
    candidate_count: int = TRACK2A_PRIOR_CANDIDATE_COUNT,
) -> dict[str, Any]:
    """Draw fixed 7D log10 vectors from the registered triangular prior only."""

    project_root = Path(project_root).expanduser().resolve()
    config_path = (
        Path(prior_config_path)
        if prior_config_path is not None
        else project_root / "configs/joule_mj1_7d_prior.json"
    )
    config, config_resolved = _track2a_read_json(config_path)
    margins_reference = config.get("prior_margins")
    if not isinstance(margins_reference, str) or not margins_reference:
        raise ValueError("7D prior config must name its registered prior_margins source")
    margins_path = project_root / margins_reference
    margins, margins_resolved = _track2a_read_json(margins_path)
    parameters = margins if isinstance(margins, list) else margins.get("parameters")
    if not isinstance(parameters, list) or len(parameters) != 7:
        raise ValueError("registered 7D prior margins must contain exactly seven parameters")

    names: list[str] = []
    triangular: list[tuple[float, float, float]] = []
    for item in parameters:
        if not isinstance(item, Mapping):
            raise ValueError("registered 7D prior parameter entries must be objects")
        name = str(item.get("name", ""))
        bounds = item.get("bounds")
        if (
            not name
            or item.get("prior_type") != "triangular"
            or item.get("transform") != "log10"
            or not isinstance(bounds, list)
            or len(bounds) != 2
        ):
            raise ValueError("7D candidates require named log10 triangular prior bounds")
        low, high = (float(bounds[0]), float(bounds[1]))
        mode = float(item.get("center"))
        if not low < mode < high:
            raise ValueError(f"invalid triangular bounds for {name}")
        names.append(name)
        triangular.append((low, mode, high))

    rng = np.random.default_rng(int(seed))
    columns = [
        rng.triangular(low, mode, high, size=int(candidate_count))
        for low, mode, high in triangular
    ]
    vectors = [
        {
            "candidate_id": f"prior_draw_{index:02d}",
            "values_log10": [float(columns[column][index]) for column in range(7)],
        }
        for index in range(int(candidate_count))
    ]
    return {
        "source": "registered 7D log10 triangular prior; no real-cell tuning or posterior conditioning",
        "prior_config_path": str(config_resolved),
        "prior_config_sha256": _track2a_sha256(config_resolved),
        "prior_margins_path": str(margins_resolved),
        "prior_margins_sha256": _track2a_sha256(margins_resolved),
        "parameter_order": names,
        "seed": int(seed),
        "bit_generator": "PCG64",
        "draw_order": "parameter-major; candidate index 0..7 within each parameter",
        "candidate_count": int(candidate_count),
        "prior_only": True,
        "real_cell_tuning_count": 0,
        "candidates": vectors,
    }


def deterministic_track2a_cohorts(
    *,
    training_cell_ids: Sequence[int],
    validation_cell_ids: Sequence[int],
    action_by_cell: Mapping[int, str],
    observed_rpts_by_cell: Mapping[int, Sequence[int]],
    dev_test_count: int = 3,
) -> dict[str, Any]:
    """Select stable action-balanced pilot and 6/3/3 Dev51 cohorts."""

    train_source = set(int(value) for value in training_cell_ids)
    val_source = set(int(value) for value in validation_cell_ids)
    sealed = {int(value) for value in PREREGISTERED_CELL_IDS}
    if len(train_source) != 40 or len(val_source) != 11 or train_source & val_source:
        raise ValueError("Track 2A selection requires the verified 40/11 Dev51 split")
    if 8 not in val_source or (train_source | val_source) & sealed:
        raise ValueError("Dev51 split must retain cell 8 in diagnostics and exclude sealed cells")
    dev51_cells = train_source | val_source

    def available(cells: set[int]) -> dict[str, list[int]]:
        grouped = {code: [] for code in ACTION_CODES}
        for cell_id in cells:
            if cell_id == 8:
                continue
            history = str(action_by_cell.get(cell_id, ""))
            rpts = {int(value) for value in observed_rpts_by_cell.get(cell_id, ())}
            if not {100, 200}.issubset(rpts):
                continue
            action = history
            if action in ACTION_CODES:
                grouped[action].append(cell_id)
        for code in ACTION_CODES:
            grouped[code].sort(key=lambda cell_id: (_stable_cell_key(cell_id), cell_id))
        return grouped

    train_by_action = available(train_source)
    val_by_action = available(val_source)
    for code in ACTION_CODES:
        if len(train_by_action[code]) < 2:
            raise ValueError(f"not enough RPT100→200 Dev51 train cells for action {code}")
        if len(val_by_action[code]) < 2:
            raise ValueError(f"not enough RPT100→200 Dev51 val cells for action {code}")

    train_selected = {
        code: train_by_action[code][:2] for code in ACTION_CODES
    }
    val_selected = {code: val_by_action[code][0] for code in ACTION_CODES}
    test_selected = {code: val_by_action[code][1] for code in ACTION_CODES}
    if int(dev_test_count) != 3:
        raise ValueError("the registered Track 2A dev-test cohort is fixed at three cells")

    def records(grouped: Mapping[str, Sequence[int]]) -> list[dict[str, Any]]:
        return [
            {
                "cell_id": int(cell_id),
                "action_code": code,
                "interval": "RPT100→RPT200",
                "required_observation_cycles": [100, 200],
            }
            for code in ACTION_CODES
            for cell_id in grouped[code]
        ]

    pilot_by_action = {code: train_selected[code][:1] for code in ACTION_CODES}
    train_rows = records(train_selected)
    val_rows = records({code: [val_selected[code]] for code in ACTION_CODES})
    test_rows = records({code: [test_selected[code]] for code in ACTION_CODES})
    pilot_rows = records(pilot_by_action)
    selected_ids = {
        "train": {row["cell_id"] for row in train_rows},
        "validation": {row["cell_id"] for row in val_rows},
        "dev_test": {row["cell_id"] for row in test_rows},
    }
    if any(selected_ids[left] & selected_ids[right] for left, right in (("train", "validation"), ("train", "dev_test"), ("validation", "dev_test"))):
        raise RuntimeError("Track 2A cohorts must be pairwise disjoint")
    selected_all = set.union(*selected_ids.values())
    if 8 in selected_all or selected_all - dev51_cells or selected_all & sealed:
        raise RuntimeError("Track 2A cohort escaped the verified Dev51 split")

    return {
        "source_split": {
            "training_cell_count": len(train_source),
            "validation_cell_count": len(val_source),
            "training_cell_ids": sorted(train_source),
            "validation_cell_ids": sorted(val_source),
            "cell_8_role": "dev_diagnostic_only_excluded_from_all_selected_cohorts",
        },
        "pilot_3x128": {
            "contexts": pilot_rows,
            "action_counts": {code: len(pilot_by_action[code]) for code in ACTION_CODES},
            "attempts_per_context": TRACK2A_PILOT_ATTEMPTS_PER_CONTEXT,
            "total_fixed_attempts": len(pilot_rows) * TRACK2A_PILOT_ATTEMPTS_PER_CONTEXT,
            "sampling_mode": "p_phys",
            "fixed_attempts_no_retry_or_replacement": True,
            "resources": {"partition": "CPUcompute", "cpus_per_task": 1, "gpu_count": 0},
        },
        "follow_up_6_3_3": {
            "train": train_rows,
            "validation": val_rows,
            "dev_test": test_rows,
            "action_counts": {
                "train": {code: len(train_selected[code]) for code in ACTION_CODES},
                "validation": {code: 1 for code in ACTION_CODES},
                "dev_test": {code: 1 for code in ACTION_CODES},
            },
            "pairwise_disjoint": True,
            "all_cells_inside_dev51": True,
            "sealed_cell_ids_selected": [],
            "cell_8_selected": False,
        },
    }


def _track2a_lineage_contract() -> dict[str, Any]:
    stages = (
        ("start_observation", []),
        ("initial_11d_seed", ["start_observation"]),
        ("7d_prior_candidate", ["initial_11d_seed"]),
        ("rpt200_native_checkpoint", ["initial_11d_seed", "7d_prior_candidate"]),
        ("conditional_11d_pool", ["rpt200_native_checkpoint"]),
        ("188d_scaler_projector", ["conditional_11d_pool"]),
        ("nsf_weights", ["conditional_11d_pool", "188d_scaler_projector"]),
        ("capacity_surrogate", ["nsf_weights"]),
    )
    return {
        "contract_id": "issue33_round5_track2a_lineage_v1",
        "artifact_chain": [
            {
                "stage": stage,
                "parent_stages": parents,
                "required_fields": [
                    "artifact_path",
                    "artifact_sha256",
                    "cell_id",
                    "group",
                    "input_artifact_sha256s",
                    "input_cell_ids",
                    "source_manifest_sha256",
                ],
            }
            for stage, parents in stages
        ],
        "global_machine_checks": [
            "all artifact_sha256 and source_manifest_sha256 values are lowercase 64-hex SHA-256",
            "each input_artifact_sha256s exactly matches the declared parent artifact_sha256 values",
            "every artifact path and resolved symlink target passes the pre-open Dev51 allowlist",
            "no artifact path contains test48, heldout, sac, or a sealed cell path",
            "the union of every input_cell_ids is a subset of the registered Dev51 40/3/3 roster",
            "cell_8 is absent from train, validation, and dev_test inputs and remains diagnostic only",
            "training artifacts use train cell IDs only; validation never fits scalers or weights; dev_test never fits or selects",
            "7D candidate IDs and log10 vectors match the registered prior-only candidate manifest",
            "all fixed-attempt ledgers are terminal with no retry, refill, or replacement",
            "all required stages and parent links are present; missing or unverifiable evidence fails closed",
        ],
        "emit_heldout_cells_excluded_verified_true_if_and_only_if": "all global_machine_checks pass for the complete artifact_chain",
        "fail_closed": True,
    }


def _render_track2a_report(payload: Mapping[str, Any]) -> str:
    sources = payload.get("source_lineage", [])
    cohorts = payload.get("cohorts", {})
    pilot = cohorts.get("pilot_3x128", {})
    follow = cohorts.get("follow_up_6_3_3", {})
    lines = [
        "# Track 2A offline source lineage audit",
        "",
        f"- Generated: `{payload.get('generated_at_utc')}`",
        "- Mode: offline source audit and manifest only; Slurm jobs `0`; DFN simulations `0`.",
        "- Heldout observation reads: `0`; `test48_read`: `false`.",
        "",
        "## Upstream lineage verdict",
        "",
        f"- Verified clean unconditional 11D prior pool/posterior for RPT100 initial state generation: **{payload.get('unconditional_11d_pool_assessment', {}).get('verified_clean_pool_or_posterior')}**.",
        f"- Verdict: `{payload.get('unconditional_11d_pool_assessment', {}).get('verdict')}`.",
        f"- Evidence: {payload.get('unconditional_11d_pool_assessment', {}).get('reason')}",
        "",
        "| Source | Classification | Evidence |",
        "| --- | --- | --- |",
    ]
    for source in sources:
        evidence = "; ".join(str(value) for value in source.get("evidence", ()))
        lines.append(
            f"| `{source.get('source_id')}` | `{source.get('classification')}` | {evidence} |"
        )
    pool_groups = payload.get("round3_pool_lineage", {}).get("by_family", {})
    lines.extend(["", "### Round 3 Dev51 pool references", ""])
    for family, summary in pool_groups.items():
        lines.append(
            f"- `{family}`: {summary.get('pool_count')} pools; sealed lineage IDs `{summary.get('sealed_cell_references')}`; classification `{summary.get('classification')}`."
        )
    lines.extend([
        "",
        "## Deterministic Dev51 RPT100→200 manifest",
        "",
        "### Pilot 3×128",
        "",
        f"- Fixed `p_phys` attempts: {pilot.get('total_fixed_attempts')} ({pilot.get('attempts_per_context')} × {len(pilot.get('contexts', []))}); CPUcompute 1 core, GPU 0; no retry or replacement.",
        "- Cohort: " + ", ".join(
            f"cell_{row['cell_id']} ({row['action_code']})" for row in pilot.get("contexts", [])
        ),
        "",
        "### Follow-up 6/3/3",
        "",
    ])
    for partition in ("train", "validation", "dev_test"):
        rows = follow.get(partition, [])
        lines.append(
            f"- {partition}: " + ", ".join(
                f"cell_{row['cell_id']} ({row['action_code']})" for row in rows
            )
        )
    lines.extend([
        "- cell_8 remains a Dev diagnostic and is excluded from all selected cohorts.",
        "- RPT100/RPT200 report existence was checked after symlink resolution; no observation report contents were opened.",
        "",
        "## 7D prior-only candidates",
        "",
        f"- Seed: `{payload.get('seven_d_prior_candidates', {}).get('seed')}`; candidates: {payload.get('seven_d_prior_candidates', {}).get('candidate_count')}; values are log10-space draws directly from the registered triangular prior.",
        "- Exact vectors are in `track2a_source_lineage_audit.json`.",
        "",
        "## Future lineage gate",
        "",
        "The JSON `lineage_chain_contract` defines the required start observation → 11D seed → 7D prior candidate → RPT200 native checkpoint → conditional 11D pool → 188D scaler/projector → NSF weights → capacity surrogate chain. Missing hashes, parent links, allowlist evidence, or disjoint fit roles force `heldout_cells_excluded_verified=false`.",
        "",
        "## round3_dev51/ immutability check",
        "",
        "| File | SHA-256 before | SHA-256 after source audit |",
        "| --- | --- | --- |",
    ])
    hashes = payload.get("round3_dev51_sha256", {})
    for name in TRACK2A_ROUND3_FILE_NAMES:
        lines.append(
            f"| `{name}` | `{hashes.get('before', {}).get(name)}` | `{hashes.get('after', {}).get(name)}` |"
        )
    return "\n".join(lines) + "\n"


def _publish_track2a_audit(payload: Mapping[str, Any], output_dir: str | Path) -> dict[str, Any]:
    output_dir = _track2a_safe_path(output_dir)
    report_path = output_dir / TRACK2A_REPORT_NAME
    audit_path = output_dir / TRACK2A_AUDIT_NAME
    existing = [str(path) for path in (report_path, audit_path) if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite Track 2A audit output(s): " + ", ".join(existing))

    report_text = _render_track2a_report(payload)
    audit_text = json.dumps(
        _jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False
    ) + "\n"
    _atomic_write_exclusive(report_path, report_text)
    _atomic_write_exclusive(audit_path, audit_text)
    return {
        "report_written_before_json": True,
        "output_files": {
            str(report_path): {"size_bytes": report_path.stat().st_size, "sha256": _track2a_sha256(report_path)},
            str(audit_path): {"size_bytes": audit_path.stat().st_size, "sha256": _track2a_sha256(audit_path)},
        },
    }


def run_track2a_source_audit(
    *,
    data_root: str | Path,
    results_root: str | Path,
    project_root: str | Path = PROJECT_ROOT,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Audit upstream priors and publish the deterministic Track 2A manifest offline."""

    data_root = Path(data_root).expanduser().resolve()
    results_root = Path(results_root).expanduser().resolve()
    project_root = Path(project_root).expanduser().resolve()
    round5_dir = results_root / "CCCV/issue33_digital_twin/round5"
    round3_dir = round5_dir / "round3_dev51"
    audit_output_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else results_root / TRACK2A_OUTPUT_RELATIVE
    )
    audit_output_dir = _track2a_safe_path(audit_output_dir)
    targets = [audit_output_dir / TRACK2A_REPORT_NAME, audit_output_dir / TRACK2A_AUDIT_NAME]
    existing = [str(path) for path in targets if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite Track 2A audit output(s): " + ", ".join(existing))

    hashes_before = _track2a_round3_hashes(round3_dir)
    sources: list[dict[str, Any]] = []
    sealed = {int(value) for value in PREREGISTERED_CELL_IDS}

    prior_path = project_root / "configs/sbi_0p1c_prior.json"
    prior, prior_resolved = _track2a_read_json(prior_path)
    prior_sha = _track2a_sha256(prior_resolved)
    prior_kind = str((prior.get("prior") or {}).get("kind", "unknown"))
    sources.append(_track2a_source_record(
        source_id="configs/sbi_0p1c_prior.json",
        path=prior_path,
        classification="clean_synthetic_prior_reusable",
        evidence=[
            f"static parameter prior kind={prior_kind}",
            "no cell-specific source or real-observation reference in the prior definition",
            "defines a candidate distribution only; it does not attest an executed pool",
        ],
        sha256=prior_sha,
        source_role="static_11d_prior_definition",
    ))

    simulation_config_path = project_root / "configs/sbi_0p1c_simulation.json"
    simulation_config, simulation_config_resolved = _track2a_read_json(simulation_config_path)
    sources.append(_track2a_source_record(
        source_id="configs/sbi_0p1c_simulation.json",
        path=simulation_config_path,
        classification="clean_synthetic_prior_reusable",
        evidence=[
            f"scope={simulation_config.get('scope')}",
            f"training_allowed={simulation_config.get('training_allowed')}",
            "recipe describes prior-forward outputs and contains no cell-specific source path",
        ],
        sha256=_track2a_sha256(simulation_config_resolved),
        source_role="static_11d_simulation_recipe",
    ))

    seven_d_prior_path = project_root / "configs/joule_mj1_7d_prior.json"
    seven_d_prior, seven_d_prior_resolved = _track2a_read_json(seven_d_prior_path)
    sources.append(_track2a_source_record(
        source_id="configs/joule_mj1_7d_prior.json",
        path=seven_d_prior_path,
        classification="clean_synthetic_prior_reusable",
        evidence=[
            "defines the registered Li2025 7D prior source",
            "parameter candidates below are drawn from prior margins only, without real-cell tuning",
        ],
        sha256=_track2a_sha256(seven_d_prior_resolved),
        prior_margins=seven_d_prior.get("prior_margins"),
    ))

    margins_path = project_root / str(seven_d_prior.get("prior_margins", ""))
    margins, margins_resolved = _track2a_read_json(margins_path)
    sources.append(_track2a_source_record(
        source_id="configs/internal/joule_mj1_7d_prior_margins.json",
        path=margins_path,
        classification="clean_synthetic_prior_reusable",
        evidence=[
            f"contains {len(margins) if isinstance(margins, list) else len(margins.get('parameters', []))} log10 triangular prior marginals",
            "all candidate coordinates are generated from these bounds and modes",
        ],
        sha256=_track2a_sha256(margins_resolved),
    ))

    model_11d_path = project_root / "model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2/estimator_spec.json"
    model_11d, model_11d_resolved = _track2a_read_json(model_11d_path)
    model_11d_scaler_ids = set(map(int, (model_11d.get("condition_scaler") or {}).get("training_cell_ids", ())))
    model_11d_projector_ids = set(map(int, (model_11d.get("condition_projector") or {}).get("training_cell_ids", ())))
    model_11d_sealed = sorted((model_11d_scaler_ids | model_11d_projector_ids) & sealed)
    sources.append(_track2a_source_record(
        source_id="model/11D/conditional endpoint estimator",
        path=model_11d_path,
        classification="contaminated_sealed_lineage" if model_11d_sealed else "unverifiable_fail_closed",
        evidence=[
            f"condition scaler training cell IDs include sealed IDs {sorted(model_11d_scaler_ids & sealed)}",
            f"condition projector training cell IDs include sealed IDs {sorted(model_11d_projector_ids & sealed)}",
            "this is a conditional endpoint estimator, not an unconditional synthetic-prior posterior",
        ],
        sha256=_track2a_sha256(model_11d_resolved),
        sealed_cell_references=model_11d_sealed,
        training_cell_ids=sorted(model_11d_scaler_ids | model_11d_projector_ids),
    ))

    model_7d_path = project_root / "model/7D/joule_mj1_cccv_interval_model.json"
    model_7d, model_7d_resolved = _track2a_read_json(model_7d_path)
    model_7d_ids = set(map(int, model_7d.get("training_cell_ids", ())))
    model_7d_sealed = sorted(model_7d_ids & sealed)
    sources.append(_track2a_source_record(
        source_id="model/7D/joule_mj1_cccv_interval_model.json",
        path=model_7d_path,
        classification="contaminated_sealed_lineage" if model_7d_sealed else "unverifiable_fail_closed",
        evidence=[
            f"trained model records {len(model_7d_ids)} training cells",
            f"training_cell_ids intersect sealed cells at {model_7d_sealed}",
            "trained degradation predictor is not the registered prior-only candidate source",
        ],
        sha256=_track2a_sha256(model_7d_resolved),
        sealed_cell_references=model_7d_sealed,
        training_cell_ids=sorted(model_7d_ids),
    ))

    endpoint_path = project_root / "configs/joule_mj1_endpoint_sbi_shared.json"
    endpoint, endpoint_resolved = _track2a_read_json(endpoint_path)
    endpoint_train = set(map(int, (endpoint.get("cell_groups") or {}).get("train", ())))
    endpoint_sealed = sorted(endpoint_train & sealed)
    sources.append(_track2a_source_record(
        source_id="configs/joule_mj1_endpoint_sbi_shared.json",
        path=endpoint_path,
        classification="contaminated_sealed_lineage" if endpoint_sealed else "unverifiable_fail_closed",
        evidence=[
            f"shared endpoint training roster includes sealed cell IDs {endpoint_sealed}",
            "registered 11D/7D endpoint sources point to cell-conditioned posterior summaries and candidate specs",
        ],
        sha256=_track2a_sha256(endpoint_resolved),
        sealed_cell_references=endpoint_sealed,
    ))

    split_config_path = project_root / "configs/internal/sbi_0p1c_real_split.json"
    real_split, real_split_resolved = _track2a_read_json(split_config_path)
    split_groups = real_split.get("cell_ids", {})
    split_references = {
        int(value)
        for group in split_groups.values()
        for value in group
    } if isinstance(split_groups, Mapping) else set()
    split_sealed = sorted(split_references & sealed)
    sources.append(_track2a_source_record(
        source_id="configs/internal/sbi_0p1c_real_split.json",
        path=split_config_path,
        classification="contaminated_sealed_lineage" if split_sealed else "unverifiable_fail_closed",
        evidence=[
            f"real-data split explicitly registers sealed cell IDs {split_sealed}",
            "this real-data split is not itself a synthetic pool or prior definition",
        ],
        sha256=_track2a_sha256(real_split_resolved),
        sealed_cell_references=split_sealed,
        group_counts={name: len(values) for name, values in split_groups.items()},
    ))

    pool_audit_path = round3_dir / "dev51_pool_audit.json"
    pool_audit, pool_audit_resolved = _track2a_read_json(pool_audit_path)
    pool_records = pool_audit.get("pools", [])
    by_family: dict[str, dict[str, Any]] = {}
    for item in pool_records:
        if not isinstance(item, Mapping):
            continue
        family = str(item.get("pool_family", "unknown"))
        group = by_family.setdefault(family, {"pool_count": 0, "sealed_cell_references": set(), "unverifiable_count": 0})
        group["pool_count"] += 1
        refs = set(map(int, item.get("sealed_cell_references", ())))
        group["sealed_cell_references"].update(refs)
        if not refs and not bool(item.get("source_provenance_complete", False)):
            group["unverifiable_count"] += 1
    pool_by_family: dict[str, dict[str, Any]] = {}
    for family, group in sorted(by_family.items()):
        refs = sorted(group["sealed_cell_references"])
        pool_by_family[family] = {
            "pool_count": group["pool_count"],
            "sealed_cell_references": refs,
            "unverifiable_count": group["unverifiable_count"],
            "classification": "contaminated_sealed_lineage" if refs else "unverifiable_fail_closed",
        }
    pool_audit_sealed = sorted({
        int(value)
        for item in pool_records
        if isinstance(item, Mapping)
        for value in item.get("sealed_cell_references", ())
    })
    sources.append(_track2a_source_record(
        source_id="round3_dev51/dev51_pool_audit.json",
        path=pool_audit_path,
        classification="contaminated_sealed_lineage" if pool_audit_sealed else "unverifiable_fail_closed",
        evidence=[
            f"clean_prior_pool_count={pool_audit.get('clean_prior_pool_count')}",
            f"{pool_audit.get('contaminated_pool_count')} of {pool_audit.get('pool_count')} audited pools are marked contaminated",
            f"sealed lineage references across pools are {pool_audit_sealed}",
        ],
        sha256=_track2a_sha256(pool_audit_resolved),
        sealed_cell_references=pool_audit_sealed,
        by_family=pool_by_family,
    ))

    registered_11d_root = results_root / "11D/simulations/registered_recipe/simulation"
    manifest_path = registered_11d_root / "manifest.json"
    run_manifest, run_manifest_resolved = _track2a_read_json(manifest_path)
    dataset_manifest_path = registered_11d_root / "dataset/manifest.json"
    dataset_manifest, dataset_manifest_resolved = _track2a_read_json(dataset_manifest_path)
    submission_path = registered_11d_root / "submission.json"
    submission, submission_resolved = _track2a_read_json(submission_path)
    submitted_run_value = str(submission.get("run_root", ""))
    submitted_run_path = Path(submitted_run_value)
    if not submitted_run_path.is_absolute():
        if submitted_run_path.parts and submitted_run_path.parts[0] == "results":
            submitted_run_path = results_root.joinpath(*submitted_run_path.parts[1:])
        else:
            submitted_run_path = results_root / submitted_run_path
    submitted_run_resolved = _track2a_safe_path(submitted_run_path)
    candidate_matrix_path = registered_11d_root / "candidates_11.npy"
    candidate_matrix_resolved = _track2a_safe_path(candidate_matrix_path)
    candidate_matrix_present = candidate_matrix_resolved.is_file()
    dataset_arrays: dict[str, Any] = {}
    for name in ("attempts.json", "completed_samples.npz", "train_ids.npy", "validation_ids.npy"):
        artifact_path = registered_11d_root / "dataset" / name
        artifact_resolved = _track2a_safe_path(artifact_path)
        dataset_arrays[name] = {
            "exists": artifact_resolved.is_file(),
            "size_bytes": artifact_resolved.stat().st_size if artifact_resolved.is_file() else None,
        }
    submitted_run_exists = submitted_run_resolved.exists()
    dataset_consistent = bool(
        run_manifest.get("status") == "completed"
        and run_manifest.get("simulation_started") is True
        and dataset_manifest.get("status") == "simulation_dataset_complete"
        and submitted_run_exists
    )
    sources.append(_track2a_source_record(
        source_id="results/11D/SBI_0.1C registered prior simulation root",
        path=registered_11d_root,
        classification="clean_synthetic_prior_reusable" if dataset_consistent else "unverifiable_fail_closed",
        evidence=[
            f"root manifest status={run_manifest.get('status')}, simulation_started={run_manifest.get('simulation_started')}, posterior_generated={run_manifest.get('posterior_generated')}",
            f"nested dataset manifest status={dataset_manifest.get('status')}, attempted/completed/failed={dataset_manifest.get('attempted_count')}/{dataset_manifest.get('completed_count')}/{dataset_manifest.get('forward_failed_count')}",
            f"nested dataset solver_success_conditioned_dataset={dataset_manifest.get('solver_success_conditioned_dataset')}",
            f"submission run_root exists={submitted_run_exists}; candidate theta matrix exists={candidate_matrix_present}",
            "root and dataset manifests disagree; submitted run_root is absent, so the output dataset is not hash-bound to an executed prior run",
        ],
        manifest_sha256=_track2a_sha256(run_manifest_resolved),
        dataset_manifest_sha256=_track2a_sha256(dataset_manifest_resolved),
        submission_sha256=_track2a_sha256(submission_resolved),
        dataset_artifacts=dataset_arrays,
        candidate_matrix_exists=candidate_matrix_present,
        submitted_run_root=str(submitted_run_resolved),
        submitted_run_root_exists=submitted_run_exists,
        reusable_for_rpt100_initial_state=False,
    ))

    seven_d_result_path = results_root / "7D/degradation_priors/joule_mj1_7d_simulation/40196/prior_candidates_observation_audit.json"
    seven_d_result, seven_d_result_resolved = _track2a_read_json(seven_d_result_path)
    source_identity = seven_d_result.get("source_identity", {})
    seven_d_real_prefix = str(source_identity.get("source_observation_snapshot_path", ""))
    sources.append(_track2a_source_record(
        source_id="results/7D/degradation_priors/joule_mj1_7d_simulation/40196",
        path=seven_d_result_path,
        classification="unverifiable_fail_closed",
        evidence=[
            f"source observation snapshot is {seven_d_real_prefix or 'undeclared'} (real cell-conditioned prefix)",
            f"source_matched={seven_d_result.get('source_matched')}, dataset_ready_for_training={seven_d_result.get('dataset_ready_for_training')}, training_authorized={seven_d_result.get('training_authorized')}",
            f"rpt100_conditioned_prefix_not_simulated={seven_d_result.get('rpt100_conditioned_prefix_not_simulated')}; this is not an unconditional 11D prior pool",
        ],
        sha256=_track2a_sha256(seven_d_result_resolved),
        source_observation_snapshot=seven_d_real_prefix,
        source_matched=seven_d_result.get("source_matched"),
        dataset_ready_for_training=seven_d_result.get("dataset_ready_for_training"),
    ))

    stage1_path = round3_dir / "dev51_7d_stage1_fit.json"
    stage1_fit, stage1_resolved = _track2a_read_json(stage1_path)
    stage1_split = stage1_fit.get("split")
    if not isinstance(stage1_split, Mapping):
        raise ValueError("Dev51 Stage 1 artifact lacks its verified split object")
    training_ids = tuple(int(value) for value in stage1_split.get("training_cell_ids", ()))
    validation_ids = tuple(int(value) for value in stage1_split.get("val_cell_ids", ()))
    if (
        len(training_ids) != 40
        or len(validation_ids) != 11
        or 8 not in validation_ids
        or set(training_ids) & set(validation_ids)
        or (set(training_ids) | set(validation_ids)) & sealed
    ):
        raise ValueError("Dev51 Stage 1 split is not the verified sealed-free 40/11 roster")

    signature_path = round5_dir / "round2_dev51_signature/dev51_boundary_signature.json"
    signature, signature_resolved = _track2a_read_json(signature_path)
    eligible_cells = set(training_ids) | set(validation_ids)
    action_by_cell: dict[int, str] = {}
    for window in signature.get("windows", ()):
        if not isinstance(window, Mapping):
            continue
        cell_id = int(window.get("cell_id", -1))
        if cell_id == 8 or cell_id not in eligible_cells:
            continue
        if int(window.get("rpt_cycle", -1)) != 200:
            continue
        action = str(window.get("current_action", ""))
        if window.get("status") != "complete" or action not in ACTION_CODES:
            continue
        previous = action_by_cell.get(cell_id)
        if previous is not None and previous != action:
            raise ValueError(f"conflicting RPT100→200 actions in signature for Dev51 cell {cell_id}")
        action_by_cell[cell_id] = action

    observation_presence: list[dict[str, Any]] = []
    observed_rpts_by_cell: dict[int, list[int]] = {}
    for cell_id in sorted(eligible_cells - {8}):
        present_cycles: list[int] = []
        cycle_presence: dict[str, bool] = {}
        for rpt_cycle in (100, 200):
            report_path = data_root / "LG_MJ1/observations" / f"cell_{cell_id}" / f"rpt_{rpt_cycle}" / "report.json"
            report_resolved = _track2a_safe_path(report_path, allowed_cell_ids=eligible_cells)
            present = report_resolved.is_file()
            cycle_presence[str(rpt_cycle)] = present
            if present:
                present_cycles.append(rpt_cycle)
        observed_rpts_by_cell[cell_id] = present_cycles
        observation_presence.append({"cell_id": cell_id, "rpt100_present": cycle_presence["100"], "rpt200_present": cycle_presence["200"]})

    cohorts = deterministic_track2a_cohorts(
        training_cell_ids=training_ids,
        validation_cell_ids=validation_ids,
        action_by_cell=action_by_cell,
        observed_rpts_by_cell=observed_rpts_by_cell,
    )
    seven_d_candidates = deterministic_track2a_prior_candidates(project_root=project_root)
    lineage_contract = _track2a_lineage_contract()

    hashes_after = _track2a_round3_hashes(round3_dir)
    if hashes_before != hashes_after:
        raise RuntimeError("round3_dev51 files changed during the read-only lineage audit")

    payload: dict[str, Any] = {
        "schema_version": 1,
        "artifact_kind": "track2a_source_lineage_audit",
        "generated_at_utc": _utc_now(),
        "execution_scope": {
            "offline_only": True,
            "slurm_jobs_submitted": 0,
            "dfn_simulations_run": 0,
            "sealed_cell_data_opened": False,
            "test48_read": False,
            "path_guard": "resolve symlink targets before pre-open allowlist rejection",
            "data_root": str(data_root),
            "results_root": str(results_root),
        },
        "source_lineage": sources,
        "round3_pool_lineage": {
            "pool_count": pool_audit.get("pool_count"),
            "clean_prior_pool_count": pool_audit.get("clean_prior_pool_count"),
            "contaminated_pool_count": pool_audit.get("contaminated_pool_count"),
            "sealed_cell_references": pool_audit_sealed,
            "by_family": pool_by_family,
        },
        "unconditional_11d_pool_assessment": {
            "verified_clean_pool_or_posterior": False,
            "verdict": "fail_closed_no_100_percent_verified_pool_or_posterior",
            "reason": "The only registered SBI_0.1C output root has a frozen_unexecuted root manifest and a contradictory nested complete-dataset manifest; its submitted run_root is absent and no source/config hash chain binds the nested arrays to the prior-only run. The separate conditional model includes sealed-cell training lineage, and posterior_generated is false.",
            "reusable_for_rpt100_initial_state_generation": False,
            "candidate_theta_matrix_exists": candidate_matrix_present,
            "posterior_generated": bool(run_manifest.get("posterior_generated")),
        },
        "round3_dev51_sha256": {"before": hashes_before, "after": hashes_after},
        "dev51_observation_presence": {
            "checked_cells": len(observation_presence),
            "both_rpt100_rpt200_present": sum(row["rpt100_present"] and row["rpt200_present"] for row in observation_presence),
            "cell_8_checked": False,
            "files": observation_presence,
        },
        "cohorts": cohorts,
        "seven_d_prior_candidates": seven_d_candidates,
        "lineage_chain_contract": lineage_contract,
        "input_evidence": {
            "stage1_split_path": str(stage1_resolved),
            "stage1_split_sha256": _track2a_sha256(stage1_resolved),
            "signature_path": str(signature_resolved),
            "signature_sha256": _track2a_sha256(signature_resolved),
            "stage1_split_source_only": ["split.training_cell_ids", "split.val_cell_ids"],
            "signature_source_only": ["windows.cell_id", "windows.rpt_cycle", "windows.current_action", "windows.status"],
        },
    }
    publish_result = _publish_track2a_audit(payload, audit_output_dir)
    hashes_after_publish = _track2a_round3_hashes(round3_dir)
    if hashes_before != hashes_after_publish:
        raise RuntimeError("round3_dev51 files changed while publishing the Track 2A audit")
    return {
        "status": "published_offline_track2a_audit",
        "report_written_before_json": publish_result["report_written_before_json"],
        "output_files": publish_result["output_files"],
        "round3_dev51_sha256_before": hashes_before,
        "round3_dev51_sha256_after": hashes_after_publish,
        "verified_clean_unconditional_11d_pool_or_posterior": False,
        "pilot_cells": cohorts["pilot_3x128"]["contexts"],
        "follow_up_cohorts": cohorts["follow_up_6_3_3"],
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
