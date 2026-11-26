"""Prepare and score the MSCC hot-load and 100-cycle capacity gates.

This is deliberately a thin acceptance layer.  The P2D solver and endpoint
continuation remain in the existing MSCC runners.  This module only builds the
fixed interval roster, reads their published JSON/NumPy evidence, and applies
the declared capacity rules.

The normal workflow is::

    python scripts/joule_mj1_mscc_capacity_acceptance.py prepare \
      --split validation --output-dir results/MSCC/capacity_acceptance/validation
    python scripts/joule_mj1_mscc_capacity_acceptance.py calibrate-resolution \
      --mdh-dir results/.../mdh_diagnostic --mscc-dir results/.../mscc_diagnostic \
      --output results/MSCC/capacity_acceptance/resolution.json
    python scripts/joule_mj1_mscc_capacity_acceptance.py aggregate \
      --split validation --roster results/.../roster.json \
      --results-root results/MSCC/capacity_acceptance/validation \
      --resolution-file results/.../resolution.json

The scorer intentionally refuses to call a missing or incomplete trace a
pass.  A diagnostic run can still be inspected with ``--diagnostic``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from project_paths import PROJECT_ROOT, data_root, results_root as _project_results_root
from mscc_simulation.capacity_metrics import (
    CAPACITY_TOLERANCE_AH as CAPACITY_TOLERANCE_DECIMAL,
    capacity_error_ah,
    passes_capacity_tolerance,
)


CAPACITY_TOLERANCE_AH = float(CAPACITY_TOLERANCE_DECIMAL)
INTERVAL_START_RPTS = (200, 300, 400)
EXPECTED_INTERVALS = {"validation": 27, "test": 18}
EXPECTED_TEST_CELLS = {22, 43, 66}
EXPECTED_INTERVALS["all"] = 81 * 4
EXPECTED_ENDPOINTS = 81 * 5
RPT_CYCLES = (100, 200, 300, 400, 500)
NAMED_MISSING_RPT100_OBSERVATION_CELLS = (67, 74, 75, 78)
STRATIFIED_TAIL_ERROR_AH = 0.066  # 66 mAh tail used by the D2:B distribution report
HISTORICAL_TEST_EXPOSURE = {
    22: ["phase1_rpt200_observation_residual_search", "phase2_mscc_chain_and_mdh_checkpoints"],
    43: ["phase2_mscc_chain_and_mdh_checkpoints"],
    66: ["phase2_mscc_chain_and_mdh_checkpoints"],
}


def results_root(value: str | Path | None = None) -> Path:
    """Resolve the shared results tree when running from an isolated worktree."""
    if value is not None or os.environ.get("BETABATTERY_RESULTS_DIR"):
        return _project_results_root(value)
    local_results = PROJECT_ROOT / "results"
    local_manifests = local_results / "MSCC/joule_mj1_phase2_ablation/eval_manifests"
    if local_manifests.exists():
        return local_results.resolve()
    try:
        common_dir_result = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return _project_results_root()
    common_dir = Path(common_dir_result.stdout.strip())
    if not common_dir.is_absolute():
        common_dir = PROJECT_ROOT / common_dir
    shared_results = common_dir.resolve().parent / "results"
    if shared_results.exists():
        return shared_results.resolve()
    if (local_results / "MSCC").exists():
        return local_results.resolve()
    return _project_results_root()


def _rooted(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    if candidate.parts and candidate.parts[0] == "results" and os.environ.get("BETABATTERY_RESULTS_DIR"):
        return results_root().joinpath(*candidate.parts[1:]).resolve()
    if candidate.parts and candidate.parts[0] == "data" and os.environ.get("BETABATTERY_DATA_DIR"):
        return data_root().joinpath(*candidate.parts[1:]).resolve()
    return (PROJECT_ROOT / candidate).resolve()


def _portable_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.resolve())


def _load_json(path: str | Path) -> dict[str, Any]:
    resolved = _rooted(path)
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected a JSON object at {resolved}")
    return dict(payload)


def _write_json(path: str | Path, payload: Mapping[str, Any], *, overwrite: bool = False) -> None:
    resolved = _rooted(path)
    if resolved.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp = resolved.with_name(f".{resolved.name}.pending")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, resolved)


def _manifest_rows(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = manifest.get("endpoints")
    if not isinstance(rows, list):
        raise ValueError("manifest must contain an endpoints list")
    return [dict(row) for row in rows if isinstance(row, Mapping)]


def _next_entry_map(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, int, int], dict[str, Any]]:
    return {
        (str(row["protocol_source"]), int(row["cell_id"]), int(row["target_rpt_cycle"])): dict(row)
        for row in rows
    }


def _load_mdh_action(protocol_code: str) -> tuple[float, float, float, float]:
    from mscc_simulation.mscc_protocol import mdh_to_mscc_action

    action, _ = mdh_to_mscc_action(str(protocol_code))
    return tuple(float(value) for value in action)


def _action_for_interval(
    *,
    source_entry: Mapping[str, Any],
    end_entry: Mapping[str, Any],
) -> tuple[float, float, float, float]:
    source = str(source_entry["protocol_source"])
    if source == "mdh":
        return _load_mdh_action(str(end_entry.get("protocol_code", source_entry.get("protocol_code", "M"))))
    report_path = end_entry.get("observation_report_path")
    if report_path:
        report = _load_json(str(report_path))
        action = report.get("action")
        if isinstance(action, Sequence) and not isinstance(action, (str, bytes)) and len(action) == 4:
            return tuple(float(value) for value in action)
    action = end_entry.get("action") or source_entry.get("action")
    if isinstance(action, Sequence) and not isinstance(action, (str, bytes)) and len(action) == 4:
        return tuple(float(value) for value in action)
    raise ValueError(f"no four-dimensional action metadata for {source_entry.get('slug')}")


def _registered_cell_ids() -> set[int]:
    """Return the canonical 81-cell key domain from the registered split."""
    split_doc = _load_json("configs/internal/sbi_0p1c_real_split.json")
    groups = split_doc.get("cell_ids")
    if not isinstance(groups, Mapping):
        raise ValueError("registered split lacks a cell_ids mapping")
    cell_ids = {int(value) for values in groups.values() for value in values}
    expected = set(range(1, 82))
    if cell_ids != expected:
        missing = sorted(expected - cell_ids)
        unexpected = sorted(cell_ids - expected)
        raise ValueError(
            "registered split cell key set differs from 1..81: "
            f"missing={missing[:8]} ({len(missing)} total), "
            f"unexpected={unexpected[:8]} ({len(unexpected)} total)"
        )
    return cell_ids


def _canonical_cell_split(cell_id: int) -> str:
    """Resolve one cell's split from the registered whole-cell assignment."""
    split_doc = _load_json("configs/internal/sbi_0p1c_real_split.json")
    groups = split_doc.get("cell_ids")
    expected_counts = {"development": 57, "validation": 12, "test": 12}
    if not isinstance(groups, Mapping) or set(groups) != set(expected_counts):
        raise ValueError("registered split must map development, validation, and test cell_ids")
    split_for_cell: dict[int, str] = {}
    for split, expected_count in expected_counts.items():
        cell_ids = groups[split]
        if not isinstance(cell_ids, Sequence) or isinstance(cell_ids, (str, bytes)) or len(cell_ids) != expected_count:
            raise ValueError(f"registered {split} split must contain {expected_count} cells")
        for value in cell_ids:
            registered_cell_id = int(value)
            if registered_cell_id in split_for_cell:
                raise ValueError(f"registered split assigns cell {registered_cell_id} more than once")
            split_for_cell[registered_cell_id] = split
    try:
        return split_for_cell[int(cell_id)]
    except KeyError as exc:
        raise ValueError(f"cell_id {cell_id} is not in the registered cell split") from exc


def _roster_cell_split(roster_entry: Mapping[str, Any]) -> str:
    cell_split = _canonical_cell_split(int(roster_entry["cell_id"]))
    if "cell_split" in roster_entry and str(roster_entry["cell_split"]) != cell_split:
        raise ValueError(
            f"roster cell_split {roster_entry['cell_split']!r} does not match "
            f"registered split {cell_split!r} for cell {roster_entry['cell_id']}"
        )
    return cell_split


def _classify_checkpoint_provenance(checkpoint_path: str | Path | None) -> str:
    """Classify where a native endpoint checkpoint came from, for D5:A accounting."""
    if checkpoint_path is None:
        return "unavailable"
    text = str(checkpoint_path).strip().replace("\\", "/")
    if not text:
        return "unavailable"
    if "joule_mj1_phase2_mscc_chains" in text:
        return "phase2_mscc_chain"
    if "endpoint_shared_native/multi_rpt" in text:
        return "mdh_multi_rpt"
    if "endpoint_shared_native/cell_" in text or "endpoint_rpt200_interval_mean" in text:
        return "mdh_rpt200_legacy"
    if "registered_mscc_chains" in text:
        return "registered_mscc_chain"
    return "other"


def _registered_cells_for_split(split: str) -> set[int]:
    """Return one frozen split's cell ids from the registered whole-cell assignment."""
    split_doc = _load_json("configs/internal/sbi_0p1c_real_split.json")
    groups = split_doc.get("cell_ids")
    if not isinstance(groups, Mapping) or split not in groups:
        raise ValueError(f"registered split lacks a {split!r} cell group")
    return {int(value) for value in groups[split]}


def _test_exposure_accounting() -> dict[str, Any]:
    """Report zero-contact vs historically exposed frozen test cells (D5:A)."""
    test_cells = _registered_cells_for_split("test")
    exposed = set(HISTORICAL_TEST_EXPOSURE)
    return {
        "zero_contact_cell_count": len(test_cells - exposed),
        "historical_exposure_cell_count": len(exposed & test_cells),
        "historical_exposure_cells": {
            cell: list(events) for cell, events in sorted(HISTORICAL_TEST_EXPOSURE.items())
        },
    }


def _full_interval_keyset() -> set[tuple[int, int, int]]:
    cell_ids = _registered_cell_ids()
    return {
        (cell_id, start_rpt, start_rpt + 100)
        for cell_id in cell_ids
        for start_rpt in (100, 200, 300, 400)
    }


def _full_endpoint_keyset() -> set[tuple[int, int]]:
    """Return the canonical 81×5 endpoint keys used by full acceptance."""
    return {
        (cell_id, rpt_cycle)
        for cell_id in _registered_cell_ids()
        for rpt_cycle in RPT_CYCLES
    }


def _assert_exact_keyset(
    actual: set[tuple[Any, ...]],
    expected: set[tuple[Any, ...]],
    *,
    label: str,
) -> None:
    """Reject a roster/artifact whose keys differ from the registered scope."""
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise ValueError(
            f"{label} key set differs from the registered scope: "
            f"missing={missing[:8]} ({len(missing)} total), "
            f"unexpected={unexpected[:8]} ({len(unexpected)} total)"
        )


def build_interval_roster(
    manifest: Mapping[str, Any],
    *,
    split: str,
    data_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Build the fixed 100-cycle interval roster from endpoint manifests.

    Endpoint manifests contain RPT observations at 200/300/400/500.  An
    interval starts at 200/300/400 and uses the following endpoint as its
    reference.  This gives 27 validation intervals and 18 holdout intervals.
    """
    if split == "all":
        return build_full_interval_roster(data_dir=data_dir)
    if split not in ("validation", "test"):
        raise ValueError(f"split must be one of {tuple(EXPECTED_INTERVALS)}, got {split!r}")
    rows = _manifest_rows(manifest)
    by_key = _next_entry_map(rows)
    roster: list[dict[str, Any]] = []
    for row in rows:
        start_rpt = int(row.get("target_rpt_cycle", -1))
        if str(row.get("group")) != split or start_rpt not in INTERVAL_START_RPTS:
            continue
        source = str(row["protocol_source"])
        cell_id = int(row["cell_id"])
        end_rpt = start_rpt + 100
        next_row = by_key.get((source, cell_id, end_rpt))
        if next_row is None and source == "mdh":
            # The endpoint split stops M/D/H rows at RPT400, while the raw
            # Joule observations include RPT500.  Build only the reference
            # metadata needed for the 400->500 interval from that read-only
            # observation path.
            history = str(row.get("protocol_history", ""))
            stage_index = end_rpt // 100 - 1
            protocol_code = history[stage_index] if stage_index < len(history) else str(row.get("protocol_code", "M"))
            next_row = {
                **row,
                "slug": f"mdh_cell_{cell_id}_rpt_{end_rpt}",
                "target_rpt_cycle": end_rpt,
                "protocol_code": protocol_code,
                "observation_qv_path": f"data/LG_MJ1/observations/cell_{cell_id}/rpt_{end_rpt}/observation_qv.npy",
            }
        if next_row is None:
            raise ValueError(
                f"manifest lacks {source} cell {cell_id} RPT{end_rpt} for {row.get('slug')}"
            )
        start_qv = _rooted(str(row["observation_qv_path"]))
        end_qv = _rooted(str(next_row["observation_qv_path"]))
        checkpoint = _rooted(str(row["checkpoint_path"]))
        roster.append(
            {
                "schema_version": 1,
                "slug": f"{source}_cell_{cell_id}_rpt_{start_rpt}_{end_rpt}",
                "split": split,
                "cell_id": cell_id,
                "protocol_source": source,
                "protocol_code": str(next_row.get("protocol_code", row.get("protocol_code", source))),
                "protocol_history": str(row.get("protocol_history", "")),
                "start_rpt_cycle": start_rpt,
                "end_rpt_cycle": end_rpt,
                "cycles": 100,
                "action": list(_action_for_interval(source_entry=row, end_entry=next_row)),
                "schedule_source": (
                    "mdh_protocol_rewrite" if source == "mdh" else "registered_action_schedule"
                ),
                "exact_waveform_match": False if source == "mdh" else None,
                "checkpoint_path": str(checkpoint),
                "start_observation_qv_path": str(start_qv),
                "end_observation_qv_path": str(end_qv),
                "source_11d_spec_path": row.get("source_7d_spec_path"),
                "source_endpoint_slug": str(row.get("slug", "")),
                "end_endpoint_slug": str(next_row.get("slug", "")),
                "result_dir": None,
                "source_matched": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }
        )
    roster.sort(key=lambda row: (row["protocol_source"], row["cell_id"], row["start_rpt_cycle"]))
    expected = EXPECTED_INTERVALS[split]
    if len(roster) != expected:
        raise ValueError(f"expected {expected} {split} intervals, found {len(roster)}")
    if split == "test" and {int(row["cell_id"]) for row in roster} != EXPECTED_TEST_CELLS:
        raise ValueError("test interval roster must contain exactly cells 22, 43, and 66")
    return roster


def build_full_interval_roster(
    *,
    data_dir: str | Path | None = None,
    split_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Build all 81×4 Joule intervals as explicit MSCC action rows."""
    from identification_7d.mscc_closed_loop import load_lg_mj1_real_rpt_trajectory

    data_path = data_root(data_dir)
    results_path = results_root()
    split_doc = _load_json(split_path or "configs/internal/sbi_0p1c_real_split.json")
    groups = split_doc.get("cell_ids", {})
    group_for_cell: dict[int, str] = {}
    for group, values in groups.items():
        for value in values:
            cell_id = int(value)
            if cell_id in group_for_cell:
                raise ValueError(f"cell {cell_id} appears in multiple split groups")
            group_for_cell[cell_id] = str(group)
    cell_ids = sorted({int(cell_id) for values in groups.values() for cell_id in values})
    _registered_cell_ids()

    from mscc_simulation.arbitrary_rpt_runner import resolve_endpoint_checkpoint_path

    roster: list[dict[str, Any]] = []
    for cell_id in cell_ids:
        trajectory = load_lg_mj1_real_rpt_trajectory(cell_id=cell_id, data_dir=data_path)
        history = trajectory.get("protocol_history")
        if not isinstance(history, str) or len(history) != 5 or any(code not in "MDH" for code in history):
            raise ValueError(f"cell {cell_id} lacks a registered five-stage M/D/H history")
        for start_rpt in (100, 200, 300, 400):
            end_rpt = start_rpt + 100
            stage_index = end_rpt // 100 - 1
            source_code = history[stage_index]
            action = _load_mdh_action(source_code)
            start_actual = data_path / f"LG_MJ1/observations/cell_{cell_id}/rpt_{start_rpt}/observation_qv.npy"
            end_actual = data_path / f"LG_MJ1/observations/cell_{cell_id}/rpt_{end_rpt}/observation_qv.npy"
            start_available = start_actual.is_file()
            end_available = end_actual.is_file()
            unavailable: list[str] = []
            if not start_available:
                unavailable.append("start_observation_qv")
            if not end_available:
                unavailable.append("end_observation_qv")
            checkpoint = resolve_endpoint_checkpoint_path(
                results_dir=results_path,
                cell_id=cell_id,
                start_rpt_cycle=start_rpt,
                allow_missing=True,
            )
            roster.append(
                {
                    "schema_version": 1,
                    "slug": f"joule_mj1_cell_{cell_id}_rpt_{start_rpt}_{end_rpt}",
                    "split": "all",
                    "cell_id": cell_id,
                    "protocol_source": "joule_mj1_real_rpt",
                    "cell_split": group_for_cell[cell_id],
                    "protocol_code": "MSCC",
                    "source_protocol_code": source_code,
                    "source_protocol_history": history,
                    "start_rpt_cycle": start_rpt,
                    "end_rpt_cycle": end_rpt,
                    "cycles": 100,
                    "action": list(action),
                    "schedule_source": "registered_mdh_to_mscc_action",
                    "exact_waveform_match": False,
                    "checkpoint_path": None if checkpoint is None else _portable_path(checkpoint),
                    "checkpoint_status": "available" if checkpoint is not None else "unavailable_checkpoint",
                    "checkpoint_provenance_class": _classify_checkpoint_provenance(checkpoint),
                    "result_path": None,
                    "start_observation_qv_path": _portable_path(start_actual),
                    "end_observation_qv_path": _portable_path(end_actual),
                    "observation_status": "ready" if start_available and end_available else "unavailable_observation",
                    "unavailable_observations": unavailable,
                    "physical_observation_source": "Joule_LG_MJ1_0p1C_RPT",
                    "source_matched": False,
                    "parameter_truth_available": False,
                    "verdict_emitted": False,
                }
            )
    interval_keys = {
        (int(row["cell_id"]), int(row["start_rpt_cycle"]), int(row["end_rpt_cycle"]))
        for row in roster
    }
    if len(roster) != EXPECTED_INTERVALS["all"] or len(interval_keys) != len(roster):
        raise AssertionError(
            "canonical Joule interval roster must contain 324 unique rows, "
            f"found rows={len(roster)}, unique_keys={len(interval_keys)}"
        )
    _assert_exact_keyset(
        interval_keys,
        _full_interval_keyset(),
        label="canonical Joule interval roster",
    )
    return roster


def build_full_endpoint_roster(
    *,
    data_dir: str | Path | None = None,
    split_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """List all 81×5 observed RPT endpoints, retaining missing inputs and checkpoints."""
    data_path = data_root(data_dir)
    interval_rows = build_full_interval_roster(data_dir=data_path, split_path=split_path)
    by_cell: dict[int, Mapping[str, Any]] = {}
    for row in interval_rows:
        by_cell.setdefault(int(row["cell_id"]), row)
    from mscc_simulation.arbitrary_rpt_runner import resolve_endpoint_checkpoint_path

    results_path = results_root()
    roster: list[dict[str, Any]] = []
    for cell_id, cell_row in sorted(by_cell.items()):
        history = str(cell_row["source_protocol_history"])
        for rpt_cycle in RPT_CYCLES:
            qv_path = data_path / f"LG_MJ1/observations/cell_{cell_id}/rpt_{rpt_cycle}/observation_qv.npy"
            checkpoint = resolve_endpoint_checkpoint_path(
                results_dir=results_path,
                cell_id=cell_id,
                start_rpt_cycle=rpt_cycle,
                allow_missing=True,
            )
            roster.append(
                {
                    "schema_version": 1,
                    "slug": f"joule_mj1_cell_{cell_id}_rpt_{rpt_cycle}",
                    "split": "all",
                    "cell_id": cell_id,
                    "cell_split": str(cell_row["cell_split"]),
                    "rpt_cycle": rpt_cycle,
                    "source_protocol_code": history[rpt_cycle // 100 - 1],
                    "protocol_history": history,
                    "observation_qv_path": _portable_path(qv_path),
                    "observation_status": "ready" if qv_path.is_file() else "unavailable_observation",
                    "checkpoint_path": None if checkpoint is None else _portable_path(checkpoint),
                    "checkpoint_status": "available" if checkpoint is not None else "unavailable_checkpoint",
                    "checkpoint_provenance_class": _classify_checkpoint_provenance(checkpoint),
                    "physical_observation_source": "Joule_LG_MJ1_0p1C_RPT",
                    "source_matched": False,
                    "parameter_truth_available": False,
                    "verdict_emitted": False,
                }
            )
    endpoint_keys = {(int(row["cell_id"]), int(row["rpt_cycle"])) for row in roster}
    if len(roster) != EXPECTED_ENDPOINTS or len(endpoint_keys) != len(roster):
        raise AssertionError(
            "canonical Joule endpoint roster must contain 405 unique rows, "
            f"found rows={len(roster)}, unique_keys={len(endpoint_keys)}"
        )
    _assert_exact_keyset(
        endpoint_keys,
        _full_endpoint_keyset(),
        label="canonical Joule endpoint roster",
    )
    return roster


def build_fit_replay_candidate_roster(
    *,
    interval_entry: Mapping[str, Any],
    interval_index_path: str | Path,
) -> dict[str, Any]:
    """Pair one non-test canonical interval with its fixed registered 7D prior particles."""
    if str(interval_entry.get("cell_split", interval_entry.get("split"))) == "test":
        raise ValueError("fit-replay candidate plans cannot be built for whole-cell test intervals")
    index_path = _rooted(interval_index_path)
    index_payload = _load_json(index_path)
    expected_key = (
        int(interval_entry["cell_id"]),
        int(interval_entry["start_rpt_cycle"]),
        int(interval_entry["end_rpt_cycle"]),
    )
    matches = [
        row for row in index_payload.get("intervals", ())
        if (int(row.get("cell_id", -1)), int(row.get("start_rpt_cycle", -1)), int(row.get("end_rpt_cycle", -1))) == expected_key
    ]
    if len(matches) != 1:
        raise ValueError(f"7D interval index has {len(matches)} rows for key {expected_key}")
    index_row = matches[0]
    if str(index_row.get("protocol_code", "")) != str(interval_entry.get("source_protocol_code", "")):
        raise ValueError("fixed 7D prior proposal has a different source protocol key")
    if str(index_row.get("protocol_history", "")) != str(interval_entry.get("source_protocol_history", "")):
        raise ValueError("fixed 7D prior proposal has a different cell protocol history")
    candidates: list[dict[str, Any]] = []
    for candidate_index, candidate in enumerate(index_row.get("candidates", ())):
        if candidate.get("candidate_role") != "training_prior_draw":
            continue
        if candidate.get("candidate_source") != "registered_li2025_7d_log10_triangular_prior":
            raise ValueError(f"candidate {candidate.get('candidate_id')} is not a registered prior draw")
        theta = candidate.get("theta_log10")
        if not isinstance(theta, Sequence) or isinstance(theta, (str, bytes)) or len(theta) != 7:
            raise ValueError(f"candidate {candidate.get('candidate_id')} lacks seven coordinates")
        candidates.append(
            {
                "candidate_index": candidate_index,
                "candidate_id": int(candidate["candidate_id"]),
                "candidate_role": str(candidate["candidate_role"]),
                "candidate_source": str(candidate["candidate_source"]),
                "candidate_status_in_nominal_campaign": str(candidate.get("status", "unknown")),
                "theta_log10": [float(value) for value in theta],
                "proposal_seed": candidate.get("seed"),
                "proposal": candidate.get("proposal"),
            }
        )
    if not candidates:
        raise ValueError(f"7D interval index has no fixed prior draws for key {expected_key}")
    from identification_7d.prior import load_li2025_7d_prior

    specs = load_li2025_7d_prior()
    for candidate in candidates:
        values = candidate["theta_log10"]
        if not np.isfinite(np.asarray(values, dtype=np.float64)).all() or any(
            value < spec.lower or value > spec.upper
            for value, spec in zip(values, specs, strict=True)
        ):
            raise ValueError(f"fixed prior candidate {candidate['candidate_id']} is outside registered support")
    return {
        "schema_version": 1,
        "purpose": "finite_prior_particle_MSCC_same_interval_fit_replay",
        "interval_key": list(expected_key),
        "interval": dict(interval_entry),
        "cell_split": str(interval_entry.get("cell_split", interval_entry.get("split"))),
        "action": [float(value) for value in interval_entry["action"]],
        "schedule_source": interval_entry.get("schedule_source"),
        "exact_waveform_match": interval_entry.get("exact_waveform_match"),
        "start_observation_qv_path": str(interval_entry["start_observation_qv_path"]),
        "end_observation_qv_path": str(interval_entry["end_observation_qv_path"]),
        "checkpoint_path": interval_entry.get("checkpoint_path"),
        "source_protocol_code": interval_entry.get("source_protocol_code"),
        "protocol_history": interval_entry.get("source_protocol_history"),
        "candidate_count": len(candidates),
        "inference_kind": "same_interval_fit_replay_candidate_pool",
        "terminal_observation_used_for_candidate_runs": False,
        "posterior_kernel": {
            "kind": "uniform_capacity_tolerance_abc",
            "capacity_tolerance_ah": CAPACITY_TOLERANCE_AH,
            "terminal_observation_used_after_all_candidate_predictions_are_saved": True,
            "measurement_noise_added": False,
        },
        "source_interval_index": str(index_path),
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "candidates": candidates,
    }


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _capacity_from_mapping(payload: Mapping[str, Any]) -> float | None:
    for key in (
        "capacity_ah",
        "discharge_capacity_ah",
        "model_capacity_ah",
        "q_ah",
        "q_discharge_ah",
        "q_reload_ah",
    ):
        value = _number(payload.get(key))
        if value is not None:
            return value
    qv_summary = payload.get("qv_summary")
    if isinstance(qv_summary, Mapping):
        for key in ("model_capacity_ah", "discharge_capacity_ah"):
            value = _number(qv_summary.get(key))
            if value is not None:
                return value
    return None


def _extract_series_value(payload: Mapping[str, Any]) -> float | None:
    for key in ("capacity_ah", "discharge_capacity_ah", "model_capacity_ah", "q_ah", "q_discharge_ah"):
        value = _number(payload.get(key))
        if value is not None:
            return value
    measurement = payload.get("measurement")
    if isinstance(measurement, Mapping):
        return _capacity_from_mapping(measurement)
    measurements = payload.get("measurements")
    if isinstance(measurements, Sequence) and not isinstance(measurements, (str, bytes)):
        values = [
            _capacity_from_mapping(item)
            for item in measurements
            if isinstance(item, Mapping) and item.get("status") == "completed"
        ]
        values = [value for value in values if value is not None]
        if values:
            return float(np.mean(values))
    diagnostic = payload.get("diagnostic")
    if isinstance(diagnostic, Mapping):
        return _capacity_from_mapping(diagnostic)
    result = payload.get("result")
    if isinstance(result, Mapping):
        return _extract_series_value(result)
    return None


def load_capacity_series(result_dir: str | Path) -> list[float] | None:
    """Read a 0..100 capacity trace from the published result directory."""
    root = _rooted(result_dir)
    candidates = [
        root / "capacity_measurement_summary.json",
        root / "capacity_series.json",
        root / "capacity_trace.json",
    ]
    summary_path = root / "continuation_summary.json"
    if summary_path.is_file():
        candidates.append(summary_path)
    for path in candidates:
        if not path.is_file():
            continue
        payload: Any = json.loads(path.read_text(encoding="utf-8"))
        values: Any = payload
        if isinstance(payload, Mapping):
            for key in ("capacity_series", "capacity_trace", "measurements", "series"):
                if key in payload:
                    values = payload[key]
                    break
            else:
                values = None
        if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
            extracted: list[float] = []
            for item in values:
                value = _number(item) if not isinstance(item, Mapping) else _extract_series_value(item)
                if value is None:
                    extracted = []
                    break
                extracted.append(value)
            if extracted:
                return extracted

    cycle_paths = sorted(root.glob("mscc_cycle_*.json"))
    cycle_values: list[float] = []
    for path in cycle_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        value = _extract_series_value(payload)
        if value is not None:
            cycle_values.append(value)
    if cycle_values:
        return cycle_values
    return None


def _read_terminal_evidence(result_dir: str | Path) -> tuple[float | None, bool, bool]:
    root = _rooted(result_dir)
    paths = [root / "terminal_nominal_rpt.json", root / "continuation_summary.json"]
    for path in paths:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if path.name == "continuation_summary.json":
            terminal = payload.get("terminal_nominal_rpt")
            if isinstance(terminal, Mapping):
                value = _capacity_from_mapping(terminal)
                if value is not None:
                    return (
                        value,
                        terminal.get("full_rpt_protocol_complete") is True,
                        terminal.get("checkpoint_exported") is True,
                    )
            continuation = payload.get("continuation")
            if isinstance(continuation, Mapping):
                terminal = continuation.get("terminal_nominal_rpt")
                if isinstance(terminal, Mapping):
                    value = _capacity_from_mapping(terminal)
                    if value is not None:
                        return (
                            value,
                            terminal.get("full_rpt_protocol_complete") is True,
                            terminal.get("checkpoint_exported") is True,
                        )
        value = _capacity_from_mapping(payload)
        if value is not None:
            return (
                value,
                payload.get("full_rpt_protocol_complete") is True,
                payload.get("checkpoint_exported") is True,
            )
    return None, False, False


def _read_reload_capacity(result_dir: str | Path) -> float | None:
    root = _rooted(result_dir)
    paths = sorted(root.glob("*tail*.json")) + [root / "reload.json", root / "hot_reload.json"]
    for path in paths:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        is_tail = "tail" in path.name
        if is_tail and payload.get("status") != "completed":
            continue
        qv = payload.get("qv_diagnostic")
        if is_tail and isinstance(qv, Mapping) and qv.get("status") == "completed":
            value = _number(qv.get("model_capacity_ah"))
            if value is not None:
                return value
        for key in ("reload_capacity_ah", "q_reload_ah", "tail_capacity_ah"):
            value = _number(payload.get(key)) if isinstance(payload, Mapping) else None
            if value is not None:
                return value
    return None


def _read_forward_status(result_dir: str | Path) -> str | None:
    root = _rooted(result_dir)
    for name in ("adjacent_rpt_mscc_summary.json", "continuation_summary.json"):
        path = root / name
        if not path.is_file():
            continue
        payload = _load_json(path)
        status = payload.get("status")
        if status is not None:
            return str(status)
        continuation = payload.get("continuation")
        if isinstance(continuation, Mapping) and continuation.get("status") is not None:
            return str(continuation["status"])
    return None


def _observed_capacity(path: str | Path) -> float:
    qv_path = _rooted(path)
    if qv_path.suffix == ".npy":
        qv = np.asarray(np.load(qv_path, allow_pickle=False), dtype=np.float64).reshape(100, 2)
        if not np.isfinite(qv).all():
            raise ValueError(f"non-finite observation Q-V at {qv_path}")
        return float(qv[-1, 0] * 3.5)
    payload = _load_json(qv_path)
    qv = payload.get("qv_summary", {}).get("model_encoded_qv")
    if qv is None:
        raise ValueError(f"no model_encoded_qv in {qv_path}")
    return float(np.asarray(qv, dtype=np.float64).reshape(100, 2)[-1, 0] * 3.5)


def score_capacity_series(
    *,
    roster_entry: Mapping[str, Any],
    result_dir: str | Path,
    resolution_ah: float,
    diagnostic: bool = False,
) -> dict[str, Any]:
    """Score one hot-load/100-cycle result without filling missing evidence."""
    if not math.isfinite(float(resolution_ah)) or float(resolution_ah) < 0:
        raise ValueError("resolution_ah must be finite and non-negative")
    root = _rooted(result_dir)
    cell_split = _roster_cell_split(roster_entry)
    metadata_path = root / "acceptance_metadata.json"
    rejection_base = {
        "schema_version": 1,
        "slug": str(roster_entry["slug"]),
        "split": str(roster_entry["split"]),
        "cell_id": int(roster_entry["cell_id"]),
        "protocol_source": str(roster_entry["protocol_source"]),
        "start_rpt_cycle": int(roster_entry["start_rpt_cycle"]),
        "end_rpt_cycle": int(roster_entry["end_rpt_cycle"]),
        "result_dir": str(root),
        "accepted": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    if not diagnostic and cell_split in {"validation", "test"}:
        simulation_artifacts = (
            "capacity_measurement_summary.json",
            "capacity_series.json",
            "continuation_summary.json",
            "reload.json",
            "hot_reload.json",
            "terminal_nominal_rpt.json",
            "adjacent_rpt_mscc_summary.json",
            "forward_status.json",
        )
        if not metadata_path.is_file() and root.is_dir() and any(
            (root / name).is_file() for name in simulation_artifacts
        ):
            return {
                **rejection_base,
                "status": "missing_acceptance_metadata_rejected",
                "diagnostic": False,
            }
    if metadata_path.is_file() and not diagnostic:
        metadata = _load_json(metadata_path)
        if metadata.get("diagnostic") is True:
            return {
                **rejection_base,
                "status": "diagnostic_result_rejected",
                "diagnostic": True,
            }
        seven_d_meta = metadata.get("seven_d")
        if cell_split in {"validation", "test"} and not (
            metadata.get("diagnostic") is False
            and metadata.get("fit_replay_candidate") is False
            and isinstance(seven_d_meta, Mapping)
            and seven_d_meta.get("inference_kind") == "holdout_prediction"
            and seven_d_meta.get("seven_d_role") == "holdout_frozen_prediction_draw"
            and isinstance(seven_d_meta.get("terminal_observation_used"), bool)
            and seven_d_meta.get("terminal_observation_used") is False
            and isinstance(seven_d_meta.get("fit_replay_only"), bool)
            and seven_d_meta.get("fit_replay_only") is False
        ):
            return {
                **rejection_base,
                "status": "terminal_conditioned_fit_replay_rejected",
                "diagnostic": False,
            }
    series = load_capacity_series(root)
    result: dict[str, Any] = {
        "schema_version": 1,
        "slug": str(roster_entry["slug"]),
        "split": str(roster_entry["split"]),
        "cell_id": int(roster_entry["cell_id"]),
        "protocol_source": str(roster_entry["protocol_source"]),
        "start_rpt_cycle": int(roster_entry["start_rpt_cycle"]),
        "end_rpt_cycle": int(roster_entry["end_rpt_cycle"]),
        "result_dir": str(root),
        "resolution_ah": float(resolution_ah),
        "q_start_reference_ah": None,
        "q_end_reference_ah": None,
        "q_reload_ah": None,
        "q_pred_end_ah": None,
        "schedule_source": roster_entry.get(
            "schedule_source",
            "mdh_protocol_rewrite"
            if str(roster_entry.get("protocol_source")) == "mdh"
            else "registered_action_schedule",
        ),
        "exact_waveform_match": roster_entry.get(
            "exact_waveform_match",
            False if str(roster_entry.get("protocol_source")) == "mdh" else None,
        ),
        "selected_model_dir": None,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    if metadata_path.is_file():
        metadata = _load_json(metadata_path)
        result["selected_model_dir"] = metadata.get("model_dir")
        result["schedule_source"] = metadata.get("schedule_source", result["schedule_source"])
        result["exact_waveform_match"] = metadata.get("exact_waveform_match", result["exact_waveform_match"])
    try:
        q_start_ref = _observed_capacity(str(roster_entry["start_observation_qv_path"]))
    except (FileNotFoundError, OSError, ValueError, KeyError) as exc:
        result.update(status="missing_start_reference", accepted=False, error=str(exc), diagnostic=bool(diagnostic))
        return result
    reload_q = _read_reload_capacity(root)
    forward_status = _read_forward_status(root)
    terminal_q, terminal_complete, terminal_exported = _read_terminal_evidence(root)
    q_end_ref: float | None = None
    terminal_prediction_saved = bool(
        forward_status in (None, "completed")
        and terminal_q is not None
        and terminal_complete
        and terminal_exported
    )
    if terminal_prediction_saved:
        try:
            q_end_ref = _observed_capacity(str(roster_entry["end_observation_qv_path"]))
        except (FileNotFoundError, OSError, ValueError, KeyError) as exc:
            result.update(
                status="missing_terminal_reference",
                accepted=False,
                q_start_reference_ah=q_start_ref,
                q_reload_ah=reload_q,
                q_pred_end_ah=terminal_q,
                forward_status=forward_status,
                full_rpt_protocol_complete=bool(terminal_complete),
                checkpoint_exported=bool(terminal_exported),
                q_reload_error_ah=(
                    None if reload_q is None else float(reload_q - q_start_ref)
                ),
                reload_pass=passes_capacity_tolerance(reload_q, q_start_ref),
                error=str(exc),
                diagnostic=bool(diagnostic),
            )
            return result
    result["q_start_reference_ah"] = q_start_ref
    result["q_end_reference_ah"] = q_end_ref
    result["q_reload_ah"] = reload_q
    result["q_pred_end_ah"] = terminal_q
    result["forward_status"] = forward_status
    result["full_rpt_protocol_complete"] = bool(terminal_complete)
    result["checkpoint_exported"] = bool(terminal_exported)
    reload_error = capacity_error_ah(reload_q, q_start_ref)
    endpoint_error = capacity_error_ah(terminal_q, q_end_ref)
    reload_pass = passes_capacity_tolerance(reload_q, q_start_ref)
    endpoint_capacity_tolerance_pass = bool(
        terminal_prediction_saved
        and passes_capacity_tolerance(terminal_q, q_end_ref)
    )
    result.update(
        q_reload_error_ah=None if reload_error is None else float(reload_error),
        q_end_error_ah=None if endpoint_error is None else float(endpoint_error),
        reload_pass=bool(reload_pass),
        endpoint_capacity_tolerance_pass=endpoint_capacity_tolerance_pass,
    )
    if series is None:
        result.update(status="missing_capacity_series", accepted=False, diagnostic=bool(diagnostic))
        return result
    series_arr = np.asarray(series, dtype=np.float64)
    finite = bool(series_arr.ndim == 1 and np.isfinite(series_arr).all())
    expected_length = int(roster_entry.get("cycles", 100)) + 1
    increments = np.diff(series_arr) if finite and len(series_arr) > 1 else np.array([], dtype=np.float64)
    monotonic = bool(finite and len(series_arr) == expected_length and np.all(increments <= float(resolution_ah)))
    decreasing = bool(finite and len(series_arr) == expected_length and float(series_arr[-1]) < float(series_arr[0]))
    q100_terminal_match = bool(
        terminal_q is not None
        and finite
        and capacity_error_ah(series_arr[-1], terminal_q) == 0
    )
    forward_complete = forward_status in (None, "completed")
    endpoint_pass = bool(
        forward_complete
        and
        terminal_q is not None
        and terminal_complete
        and terminal_exported
        and q100_terminal_match
        and endpoint_capacity_tolerance_pass
    )
    result.update(
        status=("completed" if finite and forward_complete else "forward_failed" if finite else "invalid_capacity_series"),
        capacity_series_ah=[float(value) for value in series_arr] if finite else None,
        capacity_series_length=int(len(series_arr)) if finite else None,
        finite=finite,
        max_upward_step_ah=(float(np.max(increments)) if increments.size else None),
        q0_ah=(float(series_arr[0]) if finite and len(series_arr) else None),
        q100_ah=(float(series_arr[-1]) if finite and len(series_arr) else None),
        q_reload_error_ah=(None if reload_q is None else float(reload_q - q_start_ref)),
        q_end_error_ah=(
            None
            if terminal_q is None or q_end_ref is None
            else float(terminal_q - q_end_ref)
        ),
        reload_pass=bool(reload_pass),
        endpoint_pass=bool(endpoint_pass),
        forward_complete=forward_complete,
        q100_terminal_match=q100_terminal_match,
        monotonic_pass=monotonic,
        decreasing_pass=decreasing,
        accepted=bool(reload_pass and endpoint_pass and monotonic and decreasing),
        diagnostic=bool(diagnostic),
    )
    return result


def _completed_repeat_capacities(point: Any) -> list[float]:
    """Extract finite repeat capacities from either summary or measurement rows."""
    if not isinstance(point, Mapping):
        return []
    raw_repeats = point.get("discharge_capacity_values_ah")
    if not isinstance(raw_repeats, Sequence) or isinstance(raw_repeats, (str, bytes)):
        measurements = point.get("measurements")
        raw_repeats = [
            item.get("discharge_capacity_ah")
            for item in (measurements if isinstance(measurements, Sequence) and not isinstance(measurements, (str, bytes)) else ())
            if isinstance(item, Mapping) and item.get("status") == "completed"
        ]
    values = [_number(value) for value in raw_repeats]
    return [value for value in values if value is not None]


def calibrate_resolution(
    *,
    mdh_dir: str | Path,
    mscc_dir: str | Path,
) -> dict[str, Any]:
    """Derive epsilon from n0/n100 repeat spreads in one MDH and one MSCC run."""

    def _spreads(directory: str | Path) -> dict[str, Any]:
        path = _rooted(directory) / "capacity_measurement_summary.json"
        payload = _load_json(path)
        series = payload.get("series")
        if not isinstance(series, list) or len(series) < 101:
            raise ValueError(f"capacity_measurement_summary.json needs 101 points: {path}")
        by_cycle = {
            int(item["cycle_number"]): item
            for item in series
            if isinstance(item, Mapping) and isinstance(item.get("cycle_number"), int)
        }
        out: dict[str, Any] = {}
        for cycle in (0, 100):
            point = by_cycle.get(cycle, series[cycle])
            values = _completed_repeat_capacities(point)
            if not values:
                raise ValueError(f"no completed repeats for cycle {cycle}: {path}")
            out[f"cycle_{cycle}"] = {
                "repeat_count": len(values),
                "min_ah": min(values),
                "max_ah": max(values),
                "spread_ah": max(values) - min(values),
            }
        return out

    mdh = _spreads(mdh_dir)
    mscc = _spreads(mscc_dir)
    resolution = max(
        mdh["cycle_0"]["spread_ah"],
        mdh["cycle_100"]["spread_ah"],
        mscc["cycle_0"]["spread_ah"],
        mscc["cycle_100"]["spread_ah"],
    )
    return {
        "schema_version": 1,
        "measurement_kind": "same_state_repeat_spread_n0_n100",
        "mdh_diagnostic_dir": str(_rooted(mdh_dir)),
        "mscc_diagnostic_dir": str(_rooted(mscc_dir)),
        "mdh": mdh,
        "mscc": mscc,
        "resolution_ah": resolution,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _interval_stratified_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Read-only D2:B distribution report over completed interval predictions."""
    completed = [row for row in rows if row.get("status") == "completed"]
    scored_rows = [row for row in completed if row.get("q_end_error_ah") is not None]
    abs_errors_mah = [abs(float(row["q_end_error_ah"])) * 1000.0 for row in scored_rows]
    scored = len(abs_errors_mah)
    lt5_hit_count = sum(value < 5.0 for value in abs_errors_mah)
    tail_threshold_mah = STRATIFIED_TAIL_ERROR_AH * 1000.0
    tail_rows = [
        row
        for row in scored_rows
        if row.get("q_start_reference_ah") is not None
        and row.get("q_end_reference_ah") is not None
        and (float(row["q_start_reference_ah"]) - float(row["q_end_reference_ah"])) * 1000.0
        >= tail_threshold_mah
    ]
    tail_ge66_count = len(tail_rows)
    tail_ge66_lt5_hit_count = sum(
        abs(float(row["q_end_error_ah"])) * 1000.0 < 5.0 for row in tail_rows
    )
    return {
        "rpt100_chain_origin_intervals": sum(
            int(row["start_rpt_cycle"]) == 100 for row in rows
        ),
        "completed_count": len(completed),
        "mae_mah": (sum(abs_errors_mah) / scored) if scored else None,
        "median_abs_err_mah": (float(np.median(abs_errors_mah)) if scored else None),
        "lt5_hit_count": lt5_hit_count,
        "lt5_hit_rate": (lt5_hit_count / scored) if scored else None,
        "tail_ge66_count": tail_ge66_count,
        "tail_ge66_lt5_hit_count": tail_ge66_lt5_hit_count,
    }


def _validated_run_inputs(
    result_dir: str | Path,
    *,
    cell_id: int,
    start_rpt_cycle: int,
    end_rpt_cycle: int | None = None,
) -> Mapping[str, Any] | None:
    """Return ``result_dir/inputs.json`` only if its cell, interval, and checkpoint identity match."""
    inputs_path = Path(result_dir) / "inputs.json"
    if not inputs_path.is_file():
        return None
    try:
        payload = _load_json(inputs_path)
    except (OSError, ValueError):
        return None
    try:
        if (
            int(payload["cell_id"]) != int(cell_id)
            or int(payload["start_rpt_cycle"]) != int(start_rpt_cycle)
        ):
            return None
        if end_rpt_cycle is not None and payload.get("end_rpt_cycle") is not None:
            if int(payload["end_rpt_cycle"]) != int(end_rpt_cycle):
                return None
        if payload.get("checkpoint_cell_id") is not None:
            if int(payload["checkpoint_cell_id"]) != int(cell_id):
                return None
        if payload.get("checkpoint_rpt_cycle") is not None:
            if int(payload["checkpoint_rpt_cycle"]) != int(start_rpt_cycle):
                return None
    except (KeyError, TypeError, ValueError):
        return None
    return payload


def _recorded_model_path(value: Any) -> Path | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return Path(text).expanduser().resolve()


def _aggregate_interval_model_dir(
    scored: Mapping[str, Any],
    validated_inputs: Mapping[str, Any] | None,
) -> str | None:
    recorded = scored.get("selected_model_dir") or scored.get("model_dir")
    if recorded:
        return str(recorded)
    if validated_inputs is not None:
        draw_11d = validated_inputs.get("draw_start_11d")
        if isinstance(draw_11d, Mapping) and draw_11d.get("model_dir"):
            return str(draw_11d["model_dir"])
        if validated_inputs.get("model_dir"):
            return str(validated_inputs["model_dir"])
    return None


def _normalize_selector_identity(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    mode = value.get("eleven_d_mode")
    if not isinstance(mode, str) or not mode:
        return None
    raw_path = value.get("surrogate_path")
    resolved_path = None if raw_path is None else str(_rooted(str(raw_path)))
    return {
        "eleven_d_mode": mode,
        "feature_schema": value.get("feature_schema"),
        "surrogate_sha256": value.get("surrogate_sha256"),
        "surrogate_path": resolved_path,
    }


def _selector_identities_match(first: Any, second: Any) -> bool:
    norm_a = _normalize_selector_identity(first)
    norm_b = _normalize_selector_identity(second)
    if norm_a is None or norm_b is None:
        return False
    return (
        norm_a["eleven_d_mode"] == norm_b["eleven_d_mode"]
        and norm_a["feature_schema"] == norm_b["feature_schema"]
        and norm_a["surrogate_sha256"] == norm_b["surrogate_sha256"]
        and norm_a["surrogate_path"] == norm_b["surrogate_path"]
    )


def _selector_identity_for_run(
    eleven_d_mode: str,
    eleven_d_capacity_surrogate: str | Path | None = None,
) -> dict[str, Any]:
    from identification_11d.endpoint_shared import (
        build_selector_identity,
        load_validated_capacity_surrogate,
    )

    mode = str(eleven_d_mode)
    if mode == "capacity_weighted_medoid":
        if eleven_d_capacity_surrogate is None:
            raise ValueError(
                "eleven_d_mode='capacity_weighted_medoid' requires eleven_d_capacity_surrogate"
            )
        bundle = load_validated_capacity_surrogate(_rooted(eleven_d_capacity_surrogate))
        return build_selector_identity(
            eleven_d_mode=mode,
            feature_schema=bundle["feature_schema"],
            surrogate_sha256=bundle["surrogate_sha256"],
            surrogate_path=bundle["surrogate_path"],
        )
    if eleven_d_capacity_surrogate is not None:
        raise ValueError(
            "eleven_d_capacity_surrogate is only supported with eleven_d_mode='capacity_weighted_medoid'"
        )
    return build_selector_identity(eleven_d_mode=mode)


def aggregate_acceptance(
    *,
    roster: Sequence[Mapping[str, Any]],
    results_root: str | Path,
    resolution_ah: float,
    release_artifacts: Mapping[str, str | Path] | None = None,
    model_dir: str | Path | None = None,
    diagnostic: bool = False,
    project_cell_split: str | None = None,
    eleven_d_mode: str | None = None,
    eleven_d_capacity_surrogate: str | Path | None = None,
) -> dict[str, Any]:
    if eleven_d_mode is not None:
        expected_selector = _selector_identity_for_run(
            eleven_d_mode, eleven_d_capacity_surrogate
        )
    elif eleven_d_capacity_surrogate is not None:
        raise ValueError(
            "eleven_d_capacity_surrogate requires eleven_d_mode='capacity_weighted_medoid'"
        )
    else:
        expected_selector = None

    split = str(roster[0]["split"]) if roster else "unknown"
    interval_keys = {
        (int(row["cell_id"]), int(row["start_rpt_cycle"]), int(row["end_rpt_cycle"]))
        for row in roster
    }
    if len(interval_keys) != len(roster):
        raise ValueError("interval roster contains duplicate (cell,start,end) keys")
    if project_cell_split is not None:
        if project_cell_split != "validation":
            raise ValueError(f"unsupported projected cell split {project_cell_split!r}")
        validation_cells = _registered_cells_for_split("validation")
        expected_keys = {
            (cell, start, start + 100)
            for cell in validation_cells
            for start in (100, 200, 300, 400)
        }
        selected = [row for row in roster if _roster_cell_split(row) == "validation"]
        selected_keys = [
            (int(row["cell_id"]), int(row["start_rpt_cycle"]), int(row["end_rpt_cycle"]))
            for row in selected
        ]
        if len(selected_keys) != len(set(selected_keys)):
            raise ValueError("validation interval projection contains duplicate keys")
        missing_keys = sorted(expected_keys - set(selected_keys))
        unexpected_keys = sorted(set(selected_keys) - expected_keys)
        if missing_keys or unexpected_keys:
            raise ValueError(
                "validation interval projection key set differs from the registered 12×4 scope: "
                f"missing={missing_keys[:8]} ({len(missing_keys)} total), "
                f"unexpected={unexpected_keys[:8]} ({len(unexpected_keys)} total)"
            )
        roster = selected
        interval_keys = expected_keys
        split = "validation"
    else:
        expected_keys = _full_interval_keyset() if split == "all" else interval_keys
        if split == "all" and interval_keys != expected_keys:
            missing_keys = sorted(expected_keys - interval_keys)
            unexpected_keys = sorted(interval_keys - expected_keys)
            raise ValueError(
                "full interval roster key set differs from the registered 81×4 scope: "
                f"missing={missing_keys[:8]} ({len(missing_keys)} total), "
                f"unexpected={unexpected_keys[:8]} ({len(unexpected_keys)} total)"
            )
    cell_splits = {_roster_cell_split(row) for row in roster}
    if split == "test" or "test" in cell_splits:
        if diagnostic:
            raise RuntimeError("diagnostic mode is allowed for validation only")
        _require_test_release_artifacts(
            release_artifacts=release_artifacts,
            model_dir=model_dir,
            selector_identity=expected_selector,
        )
    rows: list[dict[str, Any]] = []
    attempted_selectors: list[dict[str, Any] | None] = []
    for entry in roster:
        result_dir = entry.get("result_dir") or (Path(results_root) / str(entry["slug"]))
        scored = score_capacity_series(
            roster_entry=entry,
            result_dir=result_dir,
            resolution_ah=resolution_ah,
            diagnostic=diagnostic,
        )
        validated_inputs = _validated_run_inputs(
            result_dir,
            cell_id=int(entry["cell_id"]),
            start_rpt_cycle=int(entry["start_rpt_cycle"]),
            end_rpt_cycle=int(entry["end_rpt_cycle"]),
        )
        checkpoint_ref = (
            validated_inputs.get("checkpoint_path")
            if validated_inputs is not None and validated_inputs.get("checkpoint_path")
            else entry.get("checkpoint_path")
        )
        scored["checkpoint_provenance_class"] = _classify_checkpoint_provenance(
            checkpoint_ref
        )
        scored["selected_model_dir"] = _aggregate_interval_model_dir(scored, validated_inputs)
        meta_path = _rooted(result_dir) / "acceptance_metadata.json"
        row_selector: dict[str, Any] | None = None
        if meta_path.is_file():
            row_selector = _normalize_selector_identity(_load_json(meta_path).get("selector_identity"))
        if row_selector is None and validated_inputs is not None:
            row_selector = _normalize_selector_identity(validated_inputs.get("selector_identity"))
        scored["selector_identity"] = row_selector
        has_artifact = meta_path.is_file() or validated_inputs is not None
        if has_artifact:
            attempted_selectors.append(row_selector)
            if expected_selector is not None and not _selector_identities_match(
                row_selector, expected_selector
            ):
                raise ValueError(
                    f"interval {entry.get('slug')} selector_identity {row_selector!r} "
                    f"does not match requested {expected_selector!r}"
                )
        rows.append(scored)
    accepted = [row for row in rows if row.get("accepted") is True]
    accepted_keys = {
        (int(row["cell_id"]), int(row["start_rpt_cycle"]), int(row["end_rpt_cycle"]))
        for row in accepted
    }
    resolved_requested_model = None if model_dir is None else _rooted(model_dir)
    mismatched_model_rows = 0
    if resolved_requested_model is not None:
        for row in accepted:
            recorded_path = _recorded_model_path(row.get("selected_model_dir"))
            if recorded_path is None or recorded_path != resolved_requested_model:
                mismatched_model_rows += 1
        model_attribution_verified = mismatched_model_rows == 0
    else:
        model_attribution_verified = True
    if expected_selector is not None:
        selected_selector_identity: dict[str, Any] | None = expected_selector
        selector_attribution_verified = True
    else:
        non_null_selectors = [item for item in attempted_selectors if item is not None]
        if not non_null_selectors:
            selected_selector_identity = None
            selector_attribution_verified = True
        elif len(non_null_selectors) == len(attempted_selectors) and all(
            _selector_identities_match(item, non_null_selectors[0])
            for item in non_null_selectors[1:]
        ):
            selected_selector_identity = non_null_selectors[0]
            selector_attribution_verified = True
        else:
            selected_selector_identity = None
            selector_attribution_verified = False
    by_source = {
        source: {
            "total": sum(row["protocol_source"] == source for row in rows),
            "accepted": sum(row.get("accepted") is True and row["protocol_source"] == source for row in rows),
        }
        for source in sorted({str(row["protocol_source"]) for row in rows})
    }
    by_provenance = Counter(str(row["checkpoint_provenance_class"]) for row in rows)
    key_coverage_complete = interval_keys == expected_keys
    release_ready = (
        key_coverage_complete
        and accepted_keys == expected_keys
        and model_attribution_verified
        and selector_attribution_verified
    )
    return {
        "schema_version": 1,
        "status": "complete" if all(row.get("status") == "completed" for row in rows) else "incomplete",
        "split": split,
        "diagnostic": bool(diagnostic),
        "total": len(rows),
        "expected_key_count": len(expected_keys),
        "key_coverage_status": "complete" if key_coverage_complete else "incomplete",
        "accepted": len(accepted),
        "release_ready": bool(release_ready),
        "model_attribution_verified": bool(model_attribution_verified),
        "mismatched_model_rows": int(mismatched_model_rows),
        "selector_attribution_verified": bool(selector_attribution_verified),
        "selected_selector_identity": selected_selector_identity,
        "capacity_tolerance_ah": CAPACITY_TOLERANCE_AH,
        "resolution_ah": float(resolution_ah),
        "selected_model_dir": None if resolved_requested_model is None else str(resolved_requested_model),
        "by_protocol_source": by_source,
        "by_checkpoint_provenance": dict(sorted(by_provenance.items())),
        "stratified_metrics": _interval_stratified_metrics(rows),
        "test_exposure_accounting": _test_exposure_accounting(),
        "rows": rows,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _require_test_release_artifacts(
    *,
    release_artifacts: Mapping[str, str | Path] | None,
    model_dir: str | Path | None,
    selector_identity: Mapping[str, Any] | None = None,
) -> None:
    """Check validation summaries against the registered whole-cell key sets."""
    if release_artifacts is None:
        raise RuntimeError(
            "test run requires forward-validation and reload-validation summaries"
        )
    required = ("forward_validation", "reload_validation")
    missing = [name for name in required if name not in release_artifacts]
    if missing:
        raise RuntimeError(f"test run release artifacts missing {missing}")

    split_doc = _load_json("configs/internal/sbi_0p1c_real_split.json")
    validation_cells = {int(value) for value in split_doc["cell_ids"]["validation"]}
    test_cells = {int(value) for value in split_doc["cell_ids"]["test"]}
    expected_forward = {
        (cell_id, start_rpt, start_rpt + 100)
        for cell_id in validation_cells
        for start_rpt in (100, 200, 300, 400)
    }
    expected_reload_validation = {
        (cell_id, rpt_cycle) for cell_id in validation_cells for rpt_cycle in RPT_CYCLES
    }
    expected_reload_test = {
        (cell_id, rpt_cycle) for cell_id in test_cells for rpt_cycle in RPT_CYCLES
    }

    def _rows(payload: Mapping[str, Any], *, label: str) -> list[Mapping[str, Any]]:
        for name in ("rows", "intervals", "endpoints"):
            value = payload.get(name)
            if isinstance(value, list) and all(isinstance(row, Mapping) for row in value):
                return value
        raise RuntimeError(f"{label} artifact lacks keyed rows")

    def _interval_key(row: Mapping[str, Any], *, label: str) -> tuple[int, int, int]:
        try:
            return int(row["cell_id"]), int(row["start_rpt_cycle"]), int(row["end_rpt_cycle"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"{label} row lacks a valid (cell,start,end) key") from exc

    def _endpoint_key(row: Mapping[str, Any], *, label: str) -> tuple[int, int]:
        rpt_cycle = row.get("rpt_cycle", row.get("target_rpt_cycle"))
        try:
            return int(row["cell_id"]), int(rpt_cycle)
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"{label} row lacks a valid (cell,RPT) key") from exc

    def _check_keys(
        name: str,
        expected: set[tuple[int, ...]],
        key_fn: Any,
    ) -> dict[str, Any]:
        path = release_artifacts[name]
        payload = _load_json(path)
        if "diagnostic" in payload and payload.get("diagnostic") is not False:
            raise RuntimeError(f"{name} artifact is diagnostic-only")
        if payload.get("status") != "complete":
            raise RuntimeError(f"{name} artifact is not complete")
        if payload.get("release_ready") is not True:
            raise RuntimeError(f"{name} artifact is not release_ready")
        if payload.get("accepted") != len(expected):
            raise RuntimeError(f"{name} artifact accepted count does not match the expected key set")
        rows = _rows(payload, label=name)
        if any(
            row.get("accepted") is not True
            or ("diagnostic" in row and row.get("diagnostic") is not False)
            or row.get("status") != "completed"
            for row in rows
        ):
            raise RuntimeError(f"{name} artifact has incomplete, diagnostic, or unaccepted rows")
        actual = {key_fn(row, label=name) for row in rows}
        if len(actual) != len(rows):
            raise RuntimeError(f"{name} artifact contains duplicate keys")
        missing_keys = sorted(expected - actual)
        unexpected_keys = sorted(actual - expected)
        if missing_keys or unexpected_keys:
            raise RuntimeError(
                f"{name} key set differs from the whole-cell roster: "
                f"missing={missing_keys[:8]} ({len(missing_keys)} total), "
                f"unexpected={unexpected_keys[:8]} ({len(unexpected_keys)} total)"
            )
        return payload

    artifact_payloads = {
        "forward_validation": _check_keys(
            "forward_validation", expected_forward, _interval_key
        ),
        "reload_validation": _check_keys(
            "reload_validation", expected_reload_validation, _endpoint_key
        ),
    }
    if "reload_test" in release_artifacts:
        artifact_payloads["reload_test"] = _check_keys(
            "reload_test", expected_reload_test, _endpoint_key
        )
    resolved_model = (
        _rooted(model_dir)
        if model_dir is not None
        else PROJECT_ROOT / "model/11D/endpoint_sbi_multi_rpt_deepened"
    )
    if not (resolved_model / "estimator.pt").is_file() or not (resolved_model / "estimator_spec.json").is_file():
        raise RuntimeError(f"test run model artifact is incomplete: {resolved_model}")
    expected_model = str(resolved_model)
    expected_selector = (
        _normalize_selector_identity(selector_identity)
        if selector_identity is not None
        else None
    )
    if selector_identity is not None and expected_selector is None:
        raise RuntimeError("requested selector_identity is malformed")

    observed_selectors: list[dict[str, Any]] = []
    for name, payload in artifact_payloads.items():
        if payload.get("model_attribution_verified") is not True:
            raise RuntimeError(f"{name} artifact lacks verified per-row model attribution")
        top_models = [
            payload.get(key)
            for key in ("model_dir", "selected_model_dir")
            if payload.get(key) is not None
        ]
        if not top_models:
            raise RuntimeError(f"{name} artifact lacks selected model identity")
        if any(Path(str(recorded)).expanduser().resolve() != resolved_model for recorded in top_models):
            raise RuntimeError(f"{name} artifact selected model does not match {expected_model}")
        if payload.get("selector_attribution_verified") is False:
            raise RuntimeError(f"{name} artifact has unverified selector_identity attribution")
        recorded_selector = _normalize_selector_identity(payload.get("selected_selector_identity"))
        if expected_selector is not None:
            if payload.get("selector_attribution_verified") is not True:
                raise RuntimeError(
                    f"{name} artifact lacks verified per-row selector_identity attribution"
                )
            if recorded_selector is None or not _selector_identities_match(
                recorded_selector, expected_selector
            ):
                raise RuntimeError(
                    f"{name} artifact selected_selector_identity {payload.get('selected_selector_identity')!r} "
                    f"does not match requested {expected_selector!r}"
                )
        elif recorded_selector is not None:
            if payload.get("selector_attribution_verified") is not True:
                raise RuntimeError(
                    f"{name} artifact records selected_selector_identity without selector_attribution_verified=true"
                )
            observed_selectors.append(recorded_selector)
        row_required_selector = expected_selector if expected_selector is not None else recorded_selector
        for row in _rows(payload, label=name):
            row_models = [
                row.get(key)
                for key in ("model_dir", "selected_model_dir")
                if row.get(key) is not None
            ]
            if not row_models:
                raise RuntimeError(f"{name} artifact row lacks per-row model identity")
            if any(Path(str(recorded)).expanduser().resolve() != resolved_model for recorded in row_models):
                raise RuntimeError(
                    f"{name} artifact row model {row_models!r} does not match {expected_model}"
                )
            raw_row_sel = row.get("selector_identity")
            if row_required_selector is not None:
                if raw_row_sel is None:
                    raise RuntimeError(
                        f"{name} artifact row lacks per-row selector_identity required for {row_required_selector!r}"
                    )
                row_sel = _normalize_selector_identity(raw_row_sel)
                if not _selector_identities_match(row_sel, row_required_selector):
                    raise RuntimeError(
                        f"{name} artifact row selector_identity {row_sel!r} "
                        f"does not match required {row_required_selector!r}"
                    )
            elif raw_row_sel is not None:
                raise RuntimeError(
                    f"{name} artifact row has selector_identity {raw_row_sel!r} without top-level selected_selector_identity"
                )
    if len(observed_selectors) > 1 and any(
        not _selector_identities_match(item, observed_selectors[0])
        for item in observed_selectors[1:]
    ):
        raise RuntimeError("release artifacts record conflicting selected_selector_identity values")


def _load_interval_seven_d_posterior(
    path: str | Path,
    *,
    roster_entry: Mapping[str, Any],
    diagnostic: bool = False,
) -> tuple[tuple[float, ...], dict[str, Any]]:
    """Load a keyed 7D posterior result and reject protocol or terminal leakage."""
    payload = _load_json(path)
    cell_split = _roster_cell_split(roster_entry)
    payload_cell_split = payload.get("cell_split")
    if payload_cell_split is not None and str(payload_cell_split) != cell_split:
        raise ValueError("7D posterior cell_split does not match registered cell split")
    draw_index = payload.get("draw_index")
    if type(draw_index) is not int or draw_index != 0:
        raise ValueError("7D posterior artifact must contain draw_index 0")
    expected_key = (
        int(roster_entry["cell_id"]),
        int(roster_entry["start_rpt_cycle"]),
        int(roster_entry["end_rpt_cycle"]),
    )
    try:
        actual_key = (
            int(payload["cell_id"]),
            int(payload["start_rpt_cycle"]),
            int(payload["end_rpt_cycle"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"7D posterior artifact lacks an interval key: {_rooted(path)}") from exc
    if actual_key != expected_key:
        raise ValueError(f"7D posterior key {actual_key} does not match interval {expected_key}")
    action = payload.get("action")
    if not isinstance(action, Sequence) or isinstance(action, (str, bytes)) or len(action) != 4:
        raise ValueError(f"7D posterior artifact lacks its four-rate MSCC action: {_rooted(path)}")
    expected_action = tuple(float(value) for value in roster_entry["action"])
    if not np.allclose(np.asarray(action, dtype=np.float64), expected_action, rtol=0.0, atol=1e-12):
        raise ValueError("7D posterior action does not match the registered interval MSCC action")
    inference_kind = str(payload.get("inference_kind", ""))
    if inference_kind not in ("same_interval_fit_replay", "holdout_prediction"):
        raise ValueError(f"unsupported 7D inference_kind {inference_kind!r}")
    seven_d_role = str(payload.get("seven_d_role", ""))
    expected_role = (
        "same_interval_fit_posterior_draw"
        if inference_kind == "same_interval_fit_replay"
        else "holdout_frozen_prediction_draw"
    )
    if seven_d_role != expected_role:
        raise ValueError(f"7D posterior role must be {expected_role!r}, got {seven_d_role!r}")
    if payload.get("not_a_calibrated_posterior") is True or payload.get("orthogonal_design_artifact") is True:
        raise ValueError(
            "7D artifact is marked as a diagnostic orthogonal design artifact / not_a_calibrated_posterior "
            "and cannot be loaded as a calibrated 7D posterior"
        )
    if payload.get("parameter_source") != "posterior_draw":
        raise ValueError("7D artifact must contain a posterior draw; prior or feasibility seeds are not accepted")
    terminal_used = payload.get("terminal_observation_used")
    if not isinstance(terminal_used, bool):
        raise ValueError("7D posterior artifact must state terminal_observation_used")
    must_be_zero_leakage = inference_kind == "holdout_prediction" or (
        not diagnostic and cell_split in {"validation", "test"}
    )
    if must_be_zero_leakage:
        fit_replay_only = payload.get("fit_replay_only")
        if not isinstance(fit_replay_only, bool) or fit_replay_only is not False:
            if cell_split == "validation" and not diagnostic:
                raise ValueError(
                    "non-diagnostic validation run requires a zero-leakage holdout_prediction "
                    "with fit_replay_only explicitly false"
                )
            raise ValueError("holdout 7D posterior must explicitly set fit_replay_only to false")
    else:
        fit_replay_only = bool(payload.get("fit_replay_only", inference_kind == "same_interval_fit_replay"))
    if cell_split == "test" and (inference_kind != "holdout_prediction" or terminal_used or fit_replay_only):
        raise ValueError("whole-cell holdout cannot use a posterior conditioned on the terminal observation being scored")
    if cell_split == "validation" and not diagnostic and (
        inference_kind != "holdout_prediction" or terminal_used or fit_replay_only
    ):
        raise ValueError("non-diagnostic validation run requires a zero-leakage holdout_prediction 7D posterior without terminal observation")
    if inference_kind == "holdout_prediction" and (terminal_used or fit_replay_only):
        raise ValueError("holdout_prediction cannot use the terminal observation or fit_replay_only posterior")
    theta = payload.get("theta_log10")
    if not isinstance(theta, Sequence) or isinstance(theta, (str, bytes)) or len(theta) != 7:
        raise ValueError(f"7D posterior artifact must contain seven log10 coordinates: {_rooted(path)}")
    values = tuple(float(value) for value in theta)
    if not np.isfinite(np.asarray(values, dtype=np.float64)).all():
        raise ValueError("7D posterior contains a non-finite coordinate")
    from identification_7d.prior import load_li2025_7d_prior

    specs = load_li2025_7d_prior()
    if any(value < spec.lower or value > spec.upper for value, spec in zip(values, specs, strict=True)):
        raise ValueError("7D posterior coordinate is outside the registered 7D prior support")
    return values, {
        "path": str(_rooted(path)),
        "posterior_source": str(payload.get("posterior_source", "")),
        "posterior_model_dir": payload.get("posterior_model_dir"),
        "inference_kind": inference_kind,
        "seven_d_role": seven_d_role,
        "terminal_observation_used": terminal_used,
        "fit_replay_only": fit_replay_only,
        "draw_index": payload.get("draw_index"),
    }


def _load_fit_replay_prior_candidate(
    path: str | Path,
    *,
    roster_entry: Mapping[str, Any],
) -> tuple[tuple[float, ...], dict[str, Any]]:
    """Load one fixed registered prior particle for a non-test fit replay."""
    if _roster_cell_split(roster_entry) == "test":
        raise ValueError("same-interval fit candidates cannot be run on whole-cell test endpoints")
    payload = _load_json(path)
    expected_key = (
        int(roster_entry["cell_id"]),
        int(roster_entry["start_rpt_cycle"]),
        int(roster_entry["end_rpt_cycle"]),
    )
    try:
        actual_key = (
            int(payload["cell_id"]),
            int(payload["start_rpt_cycle"]),
            int(payload["end_rpt_cycle"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"fit-replay prior candidate lacks its interval key: {_rooted(path)}") from exc
    if actual_key != expected_key:
        raise ValueError(f"fit-replay prior key {actual_key} does not match interval {expected_key}")
    if payload.get("candidate_role") != "training_prior_draw":
        raise ValueError("fit-replay candidate must be a fixed registered prior draw")
    if payload.get("candidate_source") != "registered_li2025_7d_log10_triangular_prior":
        raise ValueError("fit-replay candidate does not name the registered 7D prior")
    if payload.get("protocol_code") != roster_entry.get("source_protocol_code"):
        raise ValueError("fit-replay prior draw was planned for a different source protocol")
    theta = payload.get("theta_log10")
    if not isinstance(theta, Sequence) or isinstance(theta, (str, bytes)) or len(theta) != 7:
        raise ValueError("fit-replay candidate must contain seven log10 coordinates")
    values = tuple(float(value) for value in theta)
    if not np.isfinite(np.asarray(values, dtype=np.float64)).all():
        raise ValueError("fit-replay candidate contains a non-finite coordinate")
    from identification_7d.prior import load_li2025_7d_prior

    specs = load_li2025_7d_prior()
    if any(value < spec.lower or value > spec.upper for value, spec in zip(values, specs, strict=True)):
        raise ValueError("fit-replay candidate is outside the registered 7D prior support")
    return values, {
        "parameter_source": "registered_prior_draw",
        "candidate_id": payload.get("candidate_id"),
        "candidate_role": str(payload["candidate_role"]),
        "candidate_source": str(payload["candidate_source"]),
        "path": str(_rooted(path)),
        "inference_kind": "same_interval_fit_replay_candidate",
        "terminal_observation_used": False,
        "seven_d_role": "explicit_prior_draw",
    }


def run_one_interval(
    *,
    roster_entry: Mapping[str, Any],
    output_dir: str | Path,
    eleven_d_model_dir: str | Path | None = None,
    eleven_d_mode: str = "draw",
    eleven_d_draw_count: int = 1,
    eleven_d_seed: int = 0,
    eleven_d_seed_mode: str = "fixed",
    eleven_d_capacity_surrogate: str | Path | None = None,
    checkpoint_path_override: str | Path | None = None,
    seven_d_posterior_path: str | Path | None = None,
    fit_replay_prior_candidate_path: str | Path | None = None,
    n_particles: int = 16,
    capacity_measurement_repeats: int = 1,
    hot_load_only: bool = False,
    diagnostic: bool = False,
    dry_run: bool = False,
    release_artifacts: Mapping[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Run one fixed interval through the direct Mode A hot-load runner.

    Only the start Q-V is loaded before the solver. The end observation is
    consumed later by :func:`score_capacity_series` after output is persisted.
    """
    cell_split = _roster_cell_split(roster_entry)
    output_path = _rooted(output_dir)
    if output_path.exists() and not dry_run:
        raise FileExistsError(f"refusing existing interval output: {output_path}")
    from mscc_simulation.arbitrary_rpt_runner import run_mscc_from_rpt

    selector_identity = _selector_identity_for_run(eleven_d_mode, eleven_d_capacity_surrogate)
    resolved_surrogate = (
        None if eleven_d_capacity_surrogate is None else _rooted(eleven_d_capacity_surrogate)
    )
    if cell_split == "test" and diagnostic:
        raise ValueError("diagnostic mode is allowed for validation only")
    split = str(roster_entry.get("split"))
    if cell_split == "test":
        _require_test_release_artifacts(
            release_artifacts=release_artifacts,
            model_dir=eleven_d_model_dir,
            selector_identity=selector_identity,
        )
    start_rpt = int(roster_entry["start_rpt_cycle"])
    end_rpt = int(roster_entry["end_rpt_cycle"])
    checkpoint_path = checkpoint_path_override or roster_entry.get("checkpoint_path")
    if not checkpoint_path:
        from mscc_simulation.arbitrary_rpt_runner import resolve_endpoint_checkpoint_path

        checkpoint_path = resolve_endpoint_checkpoint_path(
            results_dir=results_root(),
            cell_id=int(roster_entry["cell_id"]),
            start_rpt_cycle=start_rpt,
            allow_missing=True,
        )
    if not checkpoint_path:
        raise FileNotFoundError(
            f"mandatory native start checkpoint is unavailable for {roster_entry['slug']}"
        )
    checkpoint_path = _rooted(str(checkpoint_path))
    start_obs_path = _rooted(str(roster_entry["start_observation_qv_path"]))
    if not start_obs_path.is_file():
        raise FileNotFoundError(
            f"mandatory start observation Q-V is unavailable for {roster_entry['slug']}: {start_obs_path}"
        )
    start_qv = np.asarray(
        np.load(start_obs_path, allow_pickle=False),
        dtype=np.float32,
    ).reshape(100, 2)
    if hot_load_only:
        if seven_d_posterior_path is not None or fit_replay_prior_candidate_path is not None:
            raise ValueError("hot-load-only run preserves native 7D and takes no interval 7D input")
        checkpoint_payload = _load_json(checkpoint_path)
        seven_d_values = checkpoint_payload.get("seven_d_log10_values")
        if not isinstance(seven_d_values, Sequence) or isinstance(seven_d_values, (str, bytes)) or len(seven_d_values) != 7:
            raise ValueError(f"native checkpoint lacks its complete 7D vector: {checkpoint_path}")
        seven_d_log10 = tuple(float(value) for value in seven_d_values)
        seven_d_metadata = {
            "parameter_source": "native_checkpoint",
            "path": str(checkpoint_path),
            "terminal_observation_used": False,
            "seven_d_role": "native_checkpoint_preserved",
            "inference_kind": "hot_load_only",
        }
    else:
        if seven_d_posterior_path is not None and fit_replay_prior_candidate_path is not None:
            raise ValueError("specify a 7D posterior or fit-replay candidate, not both")
        if fit_replay_prior_candidate_path is not None:
            seven_d_log10, seven_d_metadata = _load_fit_replay_prior_candidate(
                fit_replay_prior_candidate_path,
                roster_entry=roster_entry,
            )
        elif seven_d_posterior_path is None:
            raise ValueError("100-cycle MSCC run requires a keyed 7D posterior artifact; prior fallback is disabled")
        else:
            seven_d_log10, seven_d_metadata = _load_interval_seven_d_posterior(
                seven_d_posterior_path,
                roster_entry=roster_entry,
                diagnostic=bool(diagnostic),
            )
    seven_d_info = {
        "seven_d_log10": [float(value) for value in seven_d_log10],
        "seven_d_source": "explicit",
        "seven_d_mode": "native_checkpoint" if hot_load_only else seven_d_metadata["inference_kind"],
        "seven_d_role": seven_d_metadata["seven_d_role"],
        "posterior_dir": seven_d_metadata.get("posterior_model_dir"),
        "posterior_mean_role": None,
        "draw_index": seven_d_metadata.get("draw_index"),
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    kwargs: dict[str, Any] = {
        "cell_id": int(roster_entry["cell_id"]),
        "start_rpt_cycle": start_rpt,
        "end_rpt_cycle": end_rpt,
        "cycles": 100,
        "action": tuple(float(value) for value in roster_entry["action"]),
        "checkpoint_path": checkpoint_path,
        "initialization_mode": "native_checkpoint",
        "eleven_d_source": "conditional_sbi",
        "eleven_d_model_dir": None if eleven_d_model_dir is None else _rooted(eleven_d_model_dir),
        "eleven_d_mode": str(eleven_d_mode),
        "eleven_d_draw_count": int(eleven_d_draw_count),
        "eleven_d_draw_index": 0,
        "eleven_d_seed": int(eleven_d_seed),
        "eleven_d_seed_mode": str(eleven_d_seed_mode),
        **(
            {"eleven_d_capacity_surrogate": resolved_surrogate}
            if resolved_surrogate is not None
            else {}
        ),
        "start_observation_qv": start_qv,
        "seven_d_source": "explicit",
        "seven_d_mode": seven_d_info["seven_d_mode"],
        "seven_d_log10": None,
        "seven_d_inferer": lambda: dict(seven_d_info),
        "weak_eval_policy": "fixed_prior_mode",
        "track_a_particles": int(n_particles),
        "seed": 0,
        "device": "cpu",
        "output_dir": output_path,
        "run_terminal_nominal_rpt": not hot_load_only,
        "export_terminal_rpt_checkpoint": not hot_load_only,
        "terminal_rpt_cycle": end_rpt,
        "run_per_cycle_capacity_measurement": not hot_load_only,
        "capacity_measurement_repeats": int(capacity_measurement_repeats),
        "require_reload_capacity_within_5mah": not bool(diagnostic),
        "stop_after_reload_capacity_check": bool(hot_load_only),
        "protocol_metadata_only": True,
        "dry_run": bool(dry_run),
    }
    result = dict(run_mscc_from_rpt(**kwargs))
    if not dry_run:
        if hot_load_only:
            continuation = result.get("continuation")
            continuation = continuation if isinstance(continuation, Mapping) else {}
            runner_status = str(result.get("status", "unknown"))
            reload_error = _number(continuation.get("reload_capacity_error_ah"))
            passed = (
                runner_status == "hot_load_only_completed"
                and reload_error is not None
                and abs(reload_error) < CAPACITY_TOLERANCE_AH
            )
            endpoint_result_status = (
                "completed"
                if runner_status == "hot_load_only_completed"
                else "capacity_failed"
                if runner_status == "reload_capacity_failed"
                else "execution_failed"
            )
            _write_json(
                output_path / "endpoint_reload_result.json",
                {
                    "schema_version": 1,
                    "status": endpoint_result_status,
                    "runner_status": runner_status,
                    "cell_id": int(roster_entry["cell_id"]),
                    "rpt_cycle": start_rpt,
                    "checkpoint_path": str(checkpoint_path),
                    "observation_qv_path": str(start_obs_path),
                    "reload_capacity_observed_ah": _number(continuation.get("reload_capacity_observed_ah")),
                    "reload_capacity_model_ah": _number(continuation.get("reload_capacity_model_ah")),
                    "reload_capacity_error_ah": reload_error,
                    "capacity_tolerance_ah": CAPACITY_TOLERANCE_AH,
                    "accepted": bool(passed),
                    "model_dir": str(
                        _rooted(eleven_d_model_dir)
                        if eleven_d_model_dir is not None
                        else PROJECT_ROOT / "model/11D/endpoint_sbi_multi_rpt_deepened"
                    ),
                    "selector_identity": selector_identity,
                    "source_matched": False,
                    "parameter_truth_available": False,
                    "verdict_emitted": False,
                },
            )
        _write_json(
            output_path / "acceptance_metadata.json",
            {
                "schema_version": 1,
                "slug": str(roster_entry["slug"]),
                "split": str(roster_entry["split"]),
                "diagnostic": bool(diagnostic),
                "hot_load_only": bool(hot_load_only),
                "seven_d": seven_d_metadata,
                "fit_replay_candidate": fit_replay_prior_candidate_path is not None,
                "capacity_measurement_repeats": int(capacity_measurement_repeats),
                "model_dir": str(
                    _rooted(eleven_d_model_dir)
                    if eleven_d_model_dir is not None
                    else PROJECT_ROOT / "model/11D/endpoint_sbi_multi_rpt_deepened"
                ),
                "selector_identity": selector_identity,
                "schedule_source": roster_entry.get(
                    "schedule_source",
                    "mdh_protocol_rewrite"
                    if str(roster_entry.get("protocol_source")) == "mdh"
                    else "registered_action_schedule",
                ),
                "exact_waveform_match": roster_entry.get(
                    "exact_waveform_match",
                    False if str(roster_entry.get("protocol_source")) == "mdh" else None,
                ),
                "parameter_truth_available": False,
                "verdict_emitted": False,
            },
        )
    result["acceptance_diagnostic"] = bool(diagnostic)
    result["acceptance_roster_slug"] = str(roster_entry["slug"])
    return result


def _load_passing_11d_endpoint_draw(
    path: str | Path,
    *,
    interval: Mapping[str, Any],
    expected_eleven_d_seed: int = 0,
) -> tuple[dict[str, Any], Path]:
    """Load an already evaluated same-cell/start-RPT fixed 11D draw for fit replay."""
    evidence_path = _rooted(path)
    local_endpoint_evidence = evidence_path.is_dir()
    if local_endpoint_evidence:
        endpoint_result = _load_json(evidence_path / "endpoint_reload_result.json")
        runner_inputs = _load_json(evidence_path / "inputs.json")
        draw = runner_inputs.get("draw_start_11d")
        if not isinstance(draw, Mapping):
            raise ValueError("hot-load output lacks the fixed 11D draw metadata")
        error = _number(endpoint_result.get("reload_capacity_error_ah"))
        payload = {
            "cell_id": endpoint_result.get("cell_id"),
            "target_rpt_cycle": endpoint_result.get("rpt_cycle"),
            "pass_5mah": endpoint_result.get("status") == "completed" and endpoint_result.get("accepted") is True,
            "abs_capacity_err_ah": None if error is None else abs(error),
            "draw_index": draw.get("draw_index"),
            "draw_seed": draw.get("seed"),
            "protocol_history": interval.get("source_protocol_history"),
            "protocol_code": str(interval.get("source_protocol_history", ""))[int(interval["start_rpt_cycle"]) // 100 - 1],
            "draw_0_coordinates": draw.get("sampling_coordinates_11d"),
            "model_dir": draw.get("model_dir"),
            "inference_summary_role": draw.get("summary_role"),
            "q_obs_ah": _observed_capacity(str(interval["start_observation_qv_path"])),
            "checkpoint_path": endpoint_result.get("checkpoint_path"),
        }
    else:
        payload = _load_json(evidence_path)
    cell_id = int(interval["cell_id"])
    rpt_cycle = int(interval["start_rpt_cycle"])
    if int(payload.get("cell_id", -1)) != cell_id:
        raise ValueError("11D endpoint evidence cell does not match the fit interval")
    if int(payload.get("target_rpt_cycle", -1)) != rpt_cycle:
        raise ValueError("11D endpoint evidence RPT does not match the fit interval start")
    if payload.get("pass_5mah") is not True:
        raise ValueError("fit replay requires an existing 11D endpoint draw that passed the strict 5 mAh gate")
    capacity_error = _number(payload.get("abs_capacity_err_ah"))
    if capacity_error is None or capacity_error >= CAPACITY_TOLERANCE_AH:
        raise ValueError("11D endpoint evidence does not meet the strict 5 mAh gate")
    if int(payload.get("draw_index", -1)) != 0 or int(payload.get("draw_seed", -1)) != int(expected_eleven_d_seed):
        raise ValueError(f"fit replay requires the registered fixed 11D draw0 at seed {int(expected_eleven_d_seed)}")
    history = str(interval.get("source_protocol_history", ""))
    expected_protocol = history[rpt_cycle // 100 - 1]
    if str(payload.get("protocol_history", "")) != history or str(payload.get("protocol_code", "")) != expected_protocol:
        raise ValueError("11D endpoint evidence protocol identity does not match the source RPT")
    coords = payload.get("draw_0_coordinates")
    if not isinstance(coords, Sequence) or isinstance(coords, (str, bytes)) or len(coords) != 11:
        raise ValueError("11D endpoint evidence lacks eleven fixed draw0 coordinates")
    coords = [float(value) for value in coords]
    if not np.isfinite(np.asarray(coords, dtype=np.float64)).all():
        raise ValueError("11D endpoint evidence contains non-finite coordinates")
    model_dir = _rooted(str(payload.get("model_dir", "")))
    if not (model_dir / "estimator.pt").is_file() or not (model_dir / "estimator_spec.json").is_file():
        raise FileNotFoundError(f"11D posterior model artifact is incomplete: {model_dir}")
    observed_start = _observed_capacity(str(interval["start_observation_qv_path"]))
    evidence_start = _number(payload.get("q_obs_ah"))
    if evidence_start is None or abs(evidence_start - observed_start) > 1e-6:
        raise ValueError("11D endpoint evidence Q-V capacity does not match the registered start observation")
    from mscc_simulation.arbitrary_rpt_runner import resolve_endpoint_checkpoint_path

    checkpoint = resolve_endpoint_checkpoint_path(
        results_dir=results_root(),
        cell_id=cell_id,
        start_rpt_cycle=rpt_cycle,
        allow_missing=False,
    )
    if local_endpoint_evidence:
        evidence_checkpoint = payload.get("checkpoint_path")
        if not evidence_checkpoint or _rooted(str(evidence_checkpoint)) != checkpoint:
            raise ValueError("hot-load evidence checkpoint is not the current registered same-phase checkpoint")
    else:
        validation_manifest = _load_json(_manifest_default("validation"))
        source_rows = _manifest_rows(validation_manifest)
        matching = [
            row for row in source_rows
            if str(row.get("protocol_source")) == str(payload.get("protocol_source"))
            and int(row.get("cell_id", -1)) == cell_id
            and int(row.get("target_rpt_cycle", -1)) == rpt_cycle
        ]
        if len(matching) != 1 or _rooted(str(matching[0].get("checkpoint_path", ""))) != checkpoint:
            raise ValueError("11D endpoint evidence checkpoint identity is not the current registered same-phase checkpoint")
    inference = {
        "sampling_coordinates_11d": coords,
        "eleven_d_source": "conditional_sbi",
        "inference_summary_role": str(payload.get("inference_summary_role", "bounded_posterior_draw")),
        "model_dir": str(model_dir),
        "seed": int(payload["draw_seed"]),
        "draw_index": int(payload["draw_index"]),
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    return inference, checkpoint


def run_fit_replay_candidate(
    *,
    candidate_roster: Mapping[str, Any],
    candidate_index: int,
    eleven_d_evidence_path: str | Path,
    output_dir: str | Path,
    eleven_d_seed: int = 0,
    capacity_measurement_repeats: int = 2,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run one fixed 7D prior particle under the interval's actual MSCC action."""
    candidates = candidate_roster.get("candidates")
    if not isinstance(candidates, list) or not 0 <= int(candidate_index) < len(candidates):
        raise IndexError(f"candidate index {candidate_index} is outside the fixed proposal list")
    candidate = candidates[int(candidate_index)]
    interval = candidate_roster.get("interval")
    if not isinstance(interval, Mapping):
        raise ValueError("fit candidate roster lacks its full interval record")
    if _roster_cell_split(interval) == "test":
        raise ValueError("terminal-conditioned fit candidates cannot run on whole-cell test intervals")
    from mscc_simulation.arbitrary_rpt_runner import run_mscc_from_rpt
    theta = candidate.get("theta_log10")
    if not isinstance(theta, Sequence) or isinstance(theta, (str, bytes)) or len(theta) != 7:
        raise ValueError("fit candidate must contain seven fixed prior coordinates")
    theta = tuple(float(value) for value in theta)
    if not np.isfinite(np.asarray(theta, dtype=np.float64)).all():
        raise ValueError("fit candidate contains non-finite coordinates")
    if not np.allclose(np.asarray(candidate_roster["action"], dtype=np.float64), np.asarray(interval["action"], dtype=np.float64), rtol=0.0, atol=1e-12):
        raise ValueError("fit candidate action differs from the canonical interval MSCC action")
    eleven_d_info, checkpoint_path = _load_passing_11d_endpoint_draw(
        eleven_d_evidence_path,
        interval=interval,
        expected_eleven_d_seed=int(eleven_d_seed),
    )
    start_qv_path = _rooted(str(interval["start_observation_qv_path"]))
    if not start_qv_path.is_file():
        raise FileNotFoundError(f"fit interval start Q-V is unavailable: {start_qv_path}")
    start_qv = np.asarray(np.load(start_qv_path, allow_pickle=False), dtype=np.float32).reshape(100, 2)
    output_path = _rooted(output_dir)
    if output_path.exists() and not dry_run:
        raise FileExistsError(f"refusing existing fit-replay candidate output: {output_path}")
    candidate_id = int(candidate["candidate_id"])
    seven_d_info = {
        "seven_d_log10": [float(value) for value in theta],
        "seven_d_source": "explicit",
        "seven_d_mode": "fixed_prior_draw_fit_replay_candidate",
        "seven_d_role": "explicit_prior_draw",
        "candidate_id": candidate_id,
        "candidate_source": str(candidate["candidate_source"]),
        "candidate_role": str(candidate["candidate_role"]),
        "proposal_seed": candidate.get("proposal_seed"),
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    result = dict(
        run_mscc_from_rpt(
            cell_id=int(interval["cell_id"]),
            start_rpt_cycle=int(interval["start_rpt_cycle"]),
            end_rpt_cycle=int(interval["end_rpt_cycle"]),
            cycles=100,
            action=tuple(float(value) for value in interval["action"]),
            checkpoint_path=checkpoint_path,
            initialization_mode="native_checkpoint",
            eleven_d_source="conditional_sbi",
            eleven_d_model_dir=eleven_d_info["model_dir"],
            eleven_d_mode="draw",
            eleven_d_draw_count=1,
            eleven_d_draw_index=0,
            eleven_d_seed=int(eleven_d_info["seed"]),
            eleven_d_info=eleven_d_info,
            start_observation_qv=start_qv,
            seven_d_source="explicit",
            seven_d_mode="fixed_prior_draw_fit_replay_candidate",
            seven_d_inferer=lambda: dict(seven_d_info),
            seed=0,
            device="cpu",
            output_dir=output_path,
            run_terminal_nominal_rpt=True,
            export_terminal_rpt_checkpoint=True,
            terminal_rpt_cycle=int(interval["end_rpt_cycle"]),
            run_per_cycle_capacity_measurement=True,
            capacity_measurement_repeats=int(capacity_measurement_repeats),
            require_reload_capacity_within_5mah=True,
            protocol_metadata_only=True,
            dry_run=bool(dry_run),
        )
    )
    if not dry_run:
        _write_json(
            output_path / "fit_candidate_metadata.json",
            {
                "schema_version": 1,
                "purpose": "same_interval_fit_replay_candidate",
                "interval_key": [int(interval["cell_id"]), int(interval["start_rpt_cycle"]), int(interval["end_rpt_cycle"])],
                "candidate_id": candidate_id,
                "candidate_index": int(candidate_index),
                "action": [float(value) for value in interval["action"]],
                "eleven_d_evidence_path": str(_rooted(eleven_d_evidence_path)),
                "eleven_d_model_dir": eleven_d_info["model_dir"],
                "seven_d_log10": list(theta),
                "seven_d_source": "registered_li2025_7d_log10_triangular_prior",
                "terminal_observation_used_during_forward": False,
                "terminal_observation_used_for_fit_reweighting_after_forward": True,
                "capacity_measurement_repeats": int(capacity_measurement_repeats),
                "parameter_truth_available": False,
                "verdict_emitted": False,
            },
        )
    result["fit_candidate_id"] = candidate_id
    result["fit_candidate_status"] = result.get("status")
    return result


def aggregate_fit_replay_candidates(
    *,
    candidate_roster: Mapping[str, Any],
    candidate_results_root: str | Path,
    summary_output: str | Path,
    posterior_output: str | Path,
    posterior_seed: int = 1106,
) -> dict[str, Any]:
    """Build a finite-particle ABC posterior after all interval predictions are saved.

    The hard 5 mAh capacity kernel is used only for a same-interval fit replay.
    Terminal observations are loaded here, after each candidate result exists.
    It is not a calibrated measurement-noise model or held-out evidence.
    """
    interval = candidate_roster.get("interval")
    candidates = candidate_roster.get("candidates")
    if not isinstance(interval, Mapping) or not isinstance(candidates, list) or not candidates:
        raise ValueError("fit-replay candidate roster is incomplete")
    if _roster_cell_split(interval) == "test":
        raise ValueError("fit-replay posterior aggregation cannot consume whole-cell test endpoints")
    key = (int(interval["cell_id"]), int(interval["start_rpt_cycle"]), int(interval["end_rpt_cycle"]))
    results_root_path = _rooted(candidate_results_root)
    attempt_state: dict[int, dict[str, Any]] = {}
    for candidate in candidates:
        candidate_id = int(candidate["candidate_id"])
        result_dir = results_root_path / f"candidate_{candidate_id:04d}"
        forward_status = _read_forward_status(result_dir)
        prediction_path = result_dir / "adjacent_rpt_mscc_summary.json"
        capacity_path = result_dir / "capacity_measurement_summary.json"
        terminal = forward_status not in (None, "running", "unknown")
        if forward_status == "completed" and not (prediction_path.is_file() and capacity_path.is_file()):
            terminal = False
        attempt_state[candidate_id] = {
            "result_dir": str(result_dir),
            "forward_status": forward_status,
            "prediction_saved": prediction_path.is_file(),
            "capacity_series_saved": capacity_path.is_file(),
            "attempt_terminal": terminal,
        }
    candidate_pool_terminal = all(state["attempt_terminal"] for state in attempt_state.values())
    if not candidate_pool_terminal:
        rows = []
        for candidate in candidates:
            candidate_id = int(candidate["candidate_id"])
            state = attempt_state[candidate_id]
            rows.append({
                "candidate_id": candidate_id,
                "theta_log10": list(candidate["theta_log10"]),
                "status": (
                    str(state["forward_status"])
                    if state["forward_status"] not in (None, "running", "unknown")
                    else "not_attempted"
                    if not Path(state["result_dir"]).exists()
                    else "incomplete_result"
                ),
                **state,
                "endpoint_scoring_deferred": True,
                "accepted_by_capacity_kernel": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            })
        summary = {
            "schema_version": 1,
            "purpose": "same_interval_fit_replay_not_held_out_prediction",
            "interval_key": list(key),
            "action": [float(value) for value in interval["action"]],
            "candidate_count": len(candidates),
            "completed_attempts": sum(state["attempt_terminal"] for state in attempt_state.values()),
            "candidate_pool_terminal": False,
            "accepted_by_capacity_kernel": 0,
            "posterior_status": "incomplete_candidate_pool",
            "posterior_path": None,
            "selected_candidate_id": None,
            "capacity_kernel": "uniform indicator(abs(Q_pred_end-Q_ref_end) < 0.005 Ah)",
            "measurement_noise_added": False,
            "endpoint_scoring_deferred_until_all_candidate_runs_terminal": True,
            "rows": rows,
            "source_matched": False,
            "parameter_truth_available": False,
            "scientific_acceptance": False,
            "verdict_emitted": False,
        }
        _write_json(summary_output, summary)
        return summary

    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        candidate_id = int(candidate["candidate_id"])
        result_dir = results_root_path / f"candidate_{candidate_id:04d}"
        forward_status = _read_forward_status(result_dir)
        if not (result_dir / "adjacent_rpt_mscc_summary.json").is_file():
            if forward_status is not None:
                row_status = forward_status
                attempt_terminal = forward_status not in {"running", "unknown"}
            elif result_dir.exists():
                row_status = "incomplete_result"
                attempt_terminal = False
            else:
                row_status = "not_attempted"
                attempt_terminal = False
            rows.append({
                "candidate_id": candidate_id,
                "theta_log10": list(candidate["theta_log10"]),
                "status": row_status,
                "result_dir": str(result_dir),
                "attempt_terminal": attempt_terminal,
                "accepted_by_capacity_kernel": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            })
            continue
        capacity_doc = _load_json(result_dir / "capacity_measurement_summary.json") if (result_dir / "capacity_measurement_summary.json").is_file() else {}
        series_rows = capacity_doc.get("series") if isinstance(capacity_doc.get("series"), list) else []
        by_cycle = {
            int(item.get("cycle_number", -1)): item
            for item in series_rows
            if isinstance(item, Mapping)
        }
        repeat_spreads: dict[int, float | None] = {}
        repeat_counts: dict[int, int] = {}
        for cycle in (0, 100):
            repeats = _completed_repeat_capacities(by_cycle.get(cycle, {}))
            repeat_counts[cycle] = len(repeats)
            repeat_spreads[cycle] = max(repeats) - min(repeats) if len(repeats) >= 2 else None
        trend_resolution_available = (
            max(float(repeat_spreads[0]), float(repeat_spreads[100]))
            if repeat_spreads[0] is not None and repeat_spreads[100] is not None
            and repeat_counts[0] >= 2 and repeat_counts[100] >= 2
            else None
        )
        resolution = 0.0 if trend_resolution_available is None else trend_resolution_available
        scored = score_capacity_series(
            roster_entry=interval,
            result_dir=result_dir,
            resolution_ah=resolution,
        )
        candidate_pass = bool(
            scored.get("reload_pass") is True
            and scored.get("endpoint_pass") is True
            and scored.get("monotonic_pass") is True
            and scored.get("decreasing_pass") is True
            and trend_resolution_available is not None
            and scored.get("capacity_series_length") == int(interval.get("cycles", 100)) + 1
        )
        rows.append({
            "candidate_id": candidate_id,
            "theta_log10": list(candidate["theta_log10"]),
            "status": str(scored.get("status", forward_status or "unknown")),
            "attempt_terminal": forward_status not in {None, "running", "unknown"},
            "forward_status": forward_status,
            "result_dir": str(result_dir),
            "reload_capacity_error_ah": scored.get("q_reload_error_ah"),
            "endpoint_capacity_error_ah": scored.get("q_end_error_ah"),
            "capacity_abs_error_ah": (
                None if scored.get("q_end_error_ah") is None else abs(float(scored["q_end_error_ah"]))
            ),
            "q0_ah": scored.get("q0_ah"),
            "q100_ah": scored.get("q100_ah"),
            "max_upward_step_ah": scored.get("max_upward_step_ah"),
            "local_repeat_resolution_ah": trend_resolution_available,
            "trend_resolution_available": trend_resolution_available is not None,
            "local_repeat_spreads_ah": {str(k): v for k, v in repeat_spreads.items()},
            "local_repeat_counts": {str(k): v for k, v in repeat_counts.items()},
            "reload_pass": scored.get("reload_pass"),
            "endpoint_pass": scored.get("endpoint_pass"),
            "q100_terminal_match": scored.get("q100_terminal_match"),
            "monotonic_pass": scored.get("monotonic_pass"),
            "decreasing_pass": scored.get("decreasing_pass"),
            "endpoint_capacity_tolerance_pass": scored.get("endpoint_capacity_tolerance_pass"),
            "accepted_by_capacity_kernel": candidate_pass,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        })

    supported = [row for row in rows if row.get("accepted_by_capacity_kernel") is True]
    candidate_pool_terminal = all(row.get("attempt_terminal") is True for row in rows)
    posterior_path: str | None = None
    posterior_candidate: dict[str, Any] | None = None
    if candidate_pool_terminal and supported:
        selected = int(np.random.default_rng(int(posterior_seed)).integers(len(supported)))
        posterior_candidate = supported[selected]
        posterior = {
            "schema_version": 1,
            "cell_id": key[0],
            "start_rpt_cycle": key[1],
            "end_rpt_cycle": key[2],
            "action": [float(value) for value in interval["action"]],
            "theta_log10": list(posterior_candidate["theta_log10"]),
            "parameter_source": "posterior_draw",
            "posterior_source": "finite_prior_particle_ABC_uniform_5mAh_kernel",
            "posterior_seed": int(posterior_seed),
            "draw_index": 0,
            "seven_d_role": "same_interval_fit_posterior_draw",
            "inference_kind": "same_interval_fit_replay",
            "terminal_observation_used": True,
            "posterior_support_count": len(supported),
            "posterior_support_candidate_ids": [int(row["candidate_id"]) for row in supported],
            "selected_candidate_id": int(posterior_candidate["candidate_id"]),
            "capacity_tolerance_ah": CAPACITY_TOLERANCE_AH,
            "fit_replay_only": True,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
        posterior_path = str(_rooted(posterior_output))
        _write_json(posterior_output, posterior)
    completed_attempts = sum(row.get("attempt_terminal") is True for row in rows)
    summary = {
        "schema_version": 1,
        "purpose": "same_interval_fit_replay_not_held_out_prediction",
        "interval_key": list(key),
        "action": [float(value) for value in interval["action"]],
        "candidate_count": len(candidates),
        "completed_attempts": completed_attempts,
        "candidate_pool_terminal": candidate_pool_terminal,
        "accepted_by_capacity_kernel": len(supported),
        "posterior_status": (
            "ready"
            if posterior_path is not None
            else "incomplete_candidate_pool"
            if not candidate_pool_terminal
            else "no_supported_prior_particle"
        ),
        "posterior_path": posterior_path,
        "selected_candidate_id": None if posterior_candidate is None else int(posterior_candidate["candidate_id"]),
        "capacity_kernel": "uniform indicator(abs(Q_pred_end-Q_ref_end) < 0.005 Ah)",
        "measurement_noise_added": False,
        "endpoint_scoring_deferred_until_all_candidate_runs_terminal": True,
        "local_trend_resolution_source": "same candidate cycle0/cycle100 independent fork repeats; provisional, not global dual-source resolution",
        "rows": rows,
        "source_matched": False,
        "parameter_truth_available": False,
        "scientific_acceptance": False,
        "verdict_emitted": False,
    }
    _write_json(summary_output, summary)
    return summary


def run_one_endpoint_reload(
    *,
    roster_entry: Mapping[str, Any],
    output_dir: str | Path,
    eleven_d_model_dir: str | Path | None = None,
    eleven_d_mode: str = "draw",
    eleven_d_draw_count: int = 1,
    eleven_d_seed: int = 0,
    eleven_d_seed_mode: str = "fixed",
    eleven_d_capacity_surrogate: str | Path | None = None,
    checkpoint_path_override: str | Path | None = None,
    dry_run: bool = False,
    release_artifacts: Mapping[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Run the fixed 11D reload check for one endpoint, without MSCC ageing."""
    from mscc_simulation.arbitrary_rpt_runner import run_mscc_from_rpt, resolve_endpoint_checkpoint_path

    selector_identity = _selector_identity_for_run(eleven_d_mode, eleven_d_capacity_surrogate)
    resolved_surrogate = (
        None if eleven_d_capacity_surrogate is None else _rooted(eleven_d_capacity_surrogate)
    )

    cell_id = int(roster_entry["cell_id"])
    rpt_cycle = int(roster_entry["rpt_cycle"])
    cell_split = _roster_cell_split(roster_entry)
    output_path = _rooted(output_dir)
    if output_path.exists() and not dry_run:
        raise FileExistsError(f"refusing existing endpoint reload output: {output_path}")
    checkpoint_path = checkpoint_path_override or roster_entry.get("checkpoint_path")
    if not checkpoint_path:
        checkpoint_path = resolve_endpoint_checkpoint_path(
            results_dir=results_root(),
            cell_id=cell_id,
            start_rpt_cycle=rpt_cycle,
            allow_missing=True,
        )
    observation_path = _rooted(str(roster_entry["observation_qv_path"]))
    status = None
    reason = None
    if not observation_path.is_file():
        status, reason = "not_attempted_missing_observation", "endpoint Q-V is unavailable"
    elif not checkpoint_path:
        status, reason = "not_attempted_missing_checkpoint", "same-phase native checkpoint is unavailable"
    if status is not None:
        result = {
            "schema_version": 1,
            "status": status,
            "reason": reason,
            "cell_id": cell_id,
            "rpt_cycle": rpt_cycle,
            "checkpoint_path": None,
            "observation_qv_path": str(observation_path),
            "selector_identity": selector_identity,
            "capacity_tolerance_ah": CAPACITY_TOLERANCE_AH,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
        if not dry_run:
            _write_json(output_path / "endpoint_reload_result.json", result)
        return result
    if cell_split == "test":
        _require_test_release_artifacts(
            release_artifacts=release_artifacts,
            model_dir=eleven_d_model_dir,
            selector_identity=selector_identity,
        )

    resolved_checkpoint = _rooted(str(checkpoint_path))
    checkpoint_payload = _load_json(resolved_checkpoint)
    seven_d_values = checkpoint_payload.get("seven_d_log10_values")
    if not isinstance(seven_d_values, Sequence) or isinstance(seven_d_values, (str, bytes)) or len(seven_d_values) != 7:
        raise ValueError(f"native checkpoint lacks its complete 7D vector: {resolved_checkpoint}")
    seven_d_values = tuple(float(value) for value in seven_d_values)
    if not np.isfinite(np.asarray(seven_d_values, dtype=np.float64)).all():
        raise ValueError(f"native checkpoint contains non-finite 7D values: {resolved_checkpoint}")
    history = str(roster_entry.get("protocol_history", ""))
    if not history:
        from identification_7d.mscc_closed_loop import load_lg_mj1_real_rpt_trajectory

        history = str(load_lg_mj1_real_rpt_trajectory(cell_id=cell_id, data_dir=data_root()).get("protocol_history", ""))
    if not history or any(code not in "MDH" for code in history):
        raise ValueError(f"endpoint roster lacks registered protocol history for cell {cell_id}")
    next_rpt = rpt_cycle + 100
    action_stage = min(next_rpt // 100 - 1, len(history) - 1)
    action = _load_mdh_action(history[action_stage])
    start_qv = np.asarray(np.load(observation_path, allow_pickle=False), dtype=np.float32).reshape(100, 2)
    try:
        runner_result = dict(
            run_mscc_from_rpt(
                cell_id=cell_id,
                start_rpt_cycle=rpt_cycle,
                end_rpt_cycle=next_rpt,
                cycles=100,
                action=action,
                checkpoint_path=resolved_checkpoint,
                initialization_mode="native_checkpoint",
                eleven_d_source="conditional_sbi",
                eleven_d_model_dir=None if eleven_d_model_dir is None else _rooted(eleven_d_model_dir),
                eleven_d_mode=str(eleven_d_mode),
                eleven_d_draw_count=int(eleven_d_draw_count),
                eleven_d_draw_index=0,
                eleven_d_seed=int(eleven_d_seed),
                eleven_d_seed_mode=str(eleven_d_seed_mode),
                **(
                    {"eleven_d_capacity_surrogate": resolved_surrogate}
                    if resolved_surrogate is not None
                    else {}
                ),
                start_observation_qv=start_qv,
                seven_d_source="explicit",
                seven_d_mode="explicit_vector",
                seven_d_log10=seven_d_values,
                seed=0,
                device="cpu",
                output_dir=output_path,
                run_terminal_nominal_rpt=False,
                export_terminal_rpt_checkpoint=False,
                run_per_cycle_capacity_measurement=False,
                require_reload_capacity_within_5mah=True,
                stop_after_reload_capacity_check=True,
                protocol_metadata_only=True,
                dry_run=bool(dry_run),
            )
        )
    except Exception as exc:
        result = {
            "schema_version": 1,
            "status": "execution_failed",
            "failure_message": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "cell_id": cell_id,
            "rpt_cycle": rpt_cycle,
            "checkpoint_path": str(resolved_checkpoint),
            "observation_qv_path": str(observation_path),
            "selector_identity": selector_identity,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
        if not dry_run:
            _write_json(output_path / "endpoint_reload_result.json", result)
        return result

    continuation = runner_result.get("continuation")
    continuation = continuation if isinstance(continuation, Mapping) else {}
    runner_status = str(runner_result.get("status", "unknown"))
    capacity_error = _number(continuation.get("reload_capacity_error_ah"))
    accepted = runner_status == "hot_load_only_completed" and capacity_error is not None and abs(capacity_error) < CAPACITY_TOLERANCE_AH
    if runner_status == "hot_load_only_completed":
        result_status = "completed"
    elif runner_status == "reload_capacity_failed":
        result_status = "capacity_failed"
    elif runner_status == "dry_run_ready":
        result_status = "dry_run_ready"
    else:
        result_status = "execution_failed"
    runner_selector = _normalize_selector_identity(runner_result.get("selector_identity"))
    final_selector = runner_selector if runner_selector is not None else selector_identity
    draw_start = runner_result.get("draw_start_11d")
    draw_start = draw_start if isinstance(draw_start, Mapping) else {}
    result = {
        "schema_version": 1,
        "status": result_status,
        "runner_status": runner_status,
        "cell_id": cell_id,
        "cell_split": cell_split,
        "rpt_cycle": rpt_cycle,
        "checkpoint_path": str(resolved_checkpoint),
        "observation_qv_path": str(observation_path),
        "reload_capacity_observed_ah": _number(continuation.get("reload_capacity_observed_ah")),
        "reload_capacity_model_ah": _number(continuation.get("reload_capacity_model_ah")),
        "reload_capacity_error_ah": capacity_error,
        "capacity_tolerance_ah": CAPACITY_TOLERANCE_AH,
        "accepted": bool(accepted),
        "model_dir": str(
            _rooted(eleven_d_model_dir)
            if eleven_d_model_dir is not None
            else PROJECT_ROOT / "model/11D/endpoint_sbi_multi_rpt_deepened"
        ),
        "eleven_d_mode": str(eleven_d_mode),
        "selector_identity": final_selector,
        **(
            {"eleven_d_capacity_surrogate": str(resolved_surrogate)}
            if resolved_surrogate is not None
            else {}
        ),
        **(
            {"selected_q_eq_bounded_ah": _number(draw_start.get("selected_q_eq_bounded_ah"))}
            if draw_start.get("selected_q_eq_bounded_ah") is not None
            else {}
        ),
        **(
            {"selected_predicted_capacity_ah": _number(draw_start.get("selected_predicted_capacity_ah"))}
            if draw_start.get("selected_predicted_capacity_ah") is not None
            else {}
        ),
        **(
            {"selected_draw_index": int(draw_start["draw_index"])}
            if draw_start.get("draw_index") is not None
            else {}
        ),
        "source_protocol_code": str(roster_entry.get("source_protocol_code", "")),
        "source_matched": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    if not dry_run:
        _write_json(output_path / "endpoint_reload_result.json", result)
    return result


def aggregate_endpoint_acceptance(
    *,
    roster: Sequence[Mapping[str, Any]],
    results_root: str | Path,
    model_dir: str | Path | None = None,
    split: str = "all",
    eleven_d_mode: str | None = None,
    eleven_d_capacity_surrogate: str | Path | None = None,
) -> dict[str, Any]:
    """Score the 405 endpoint reload keys, or project exactly the 60 validation keys."""
    if split not in ("all", "validation"):
        raise ValueError(f"split must be 'all' or 'validation', got {split!r}")
    if eleven_d_mode is not None:
        expected_selector = _selector_identity_for_run(
            eleven_d_mode, eleven_d_capacity_surrogate
        )
    elif eleven_d_capacity_surrogate is not None:
        raise ValueError(
            "eleven_d_capacity_surrogate requires eleven_d_mode='capacity_weighted_medoid'"
        )
    else:
        expected_selector = None

    if split == "validation":
        validation_cells = _registered_cells_for_split("validation")
        expected_keys = {(cell, rpt) for cell in validation_cells for rpt in RPT_CYCLES}
        selected = [entry for entry in roster if _roster_cell_split(entry) == "validation"]
        selected_keys = [(int(entry["cell_id"]), int(entry["rpt_cycle"])) for entry in selected]
        if len(selected_keys) != len(set(selected_keys)):
            raise ValueError("validation endpoint projection contains duplicate keys")
        missing_keys = sorted(expected_keys - set(selected_keys))
        unexpected_keys = sorted(set(selected_keys) - expected_keys)
        if missing_keys or unexpected_keys:
            raise ValueError(
                "validation endpoint projection key set differs from the registered 12×5 scope: "
                f"missing={missing_keys[:8]} ({len(missing_keys)} total), "
                f"unexpected={unexpected_keys[:8]} ({len(unexpected_keys)} total)"
            )
        roster = selected
    else:
        expected_keys = _full_endpoint_keyset()
    rows: list[dict[str, Any]] = []
    attempted_selectors: list[dict[str, Any] | None] = []
    for entry in roster:
        result_path = _rooted(
            Path(results_root) / str(entry["slug"]) / "endpoint_reload_result.json"
        )
        checkpoint_path = entry.get("checkpoint_path")
        if entry.get("observation_status") != "ready":
            row_status = "unavailable_observation"
            result = None
        elif entry.get("checkpoint_status") != "available":
            row_status = "unavailable_checkpoint"
            result = None
        elif not result_path.is_file():
            row_status = "not_attempted"
            result = None
        else:
            result = _load_json(result_path)
            row_status = str(result.get("status", "invalid_result"))
        error = _number(None if result is None else result.get("reload_capacity_error_ah"))
        row_model_dir = (
            None
            if result is None
            else (result.get("model_dir") or result.get("selected_model_dir"))
        )
        row_selector = (
            None if result is None else _normalize_selector_identity(result.get("selector_identity"))
        )
        if result is not None:
            attempted_selectors.append(row_selector)
            if expected_selector is not None and not _selector_identities_match(
                row_selector, expected_selector
            ):
                raise ValueError(
                    f"endpoint ({entry['cell_id']}, {entry['rpt_cycle']}) selector_identity "
                    f"{row_selector!r} does not match requested {expected_selector!r}"
                )
        accepted = bool(
            result is not None
            and result.get("accepted") is True
            and error is not None
            and abs(error) < CAPACITY_TOLERANCE_AH
        )
        rows.append(
            {
                "cell_id": int(entry["cell_id"]),
                "cell_split": str(entry["cell_split"]),
                "rpt_cycle": int(entry["rpt_cycle"]),
                "status": row_status,
                "result_path": str(result_path) if result is not None else None,
                "diagnostic_result_paths": list(entry.get("diagnostic_result_paths", ())),
                "checkpoint_provenance_class": _classify_checkpoint_provenance(checkpoint_path),
                "model_dir": None if row_model_dir is None else str(row_model_dir),
                "selector_identity": row_selector,
                "reload_capacity_error_ah": error,
                "accepted": accepted,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }
        )
    keys = {(row["cell_id"], row["rpt_cycle"]) for row in rows}
    if len(keys) != len(rows):
        raise ValueError("endpoint acceptance contains duplicate (cell,RPT) keys")
    if split == "all":
        if len(rows) != EXPECTED_ENDPOINTS:
            raise ValueError(
                "endpoint acceptance must retain 405 unique keys, "
                f"found rows={len(rows)}, unique_keys={len(keys)}"
            )
        _assert_exact_keyset(keys, expected_keys, label="endpoint acceptance")
    elif keys != expected_keys:
        raise ValueError(
            "validation endpoint projection key set differs from the registered 12×5 scope"
        )
    counts = Counter(str(row["status"]) for row in rows)
    accepted_rows = [row for row in rows if row["accepted"]]
    accepted_count = len(accepted_rows)
    resolved_requested_model = None if model_dir is None else _rooted(model_dir)
    mismatched_model_rows = 0
    if resolved_requested_model is not None:
        for row in accepted_rows:
            recorded_path = _recorded_model_path(row.get("model_dir"))
            if recorded_path is None or recorded_path != resolved_requested_model:
                mismatched_model_rows += 1
        model_attribution_verified = mismatched_model_rows == 0
    else:
        model_attribution_verified = True
    if expected_selector is not None:
        selected_selector_identity: dict[str, Any] | None = expected_selector
        selector_attribution_verified = True
    else:
        non_null_selectors = [item for item in attempted_selectors if item is not None]
        if not non_null_selectors:
            selected_selector_identity = None
            selector_attribution_verified = True
        elif len(non_null_selectors) == len(attempted_selectors) and all(
            _selector_identities_match(item, non_null_selectors[0])
            for item in non_null_selectors[1:]
        ):
            selected_selector_identity = non_null_selectors[0]
            selector_attribution_verified = True
        else:
            selected_selector_identity = None
            selector_attribution_verified = False
    all_attempted = all(
        row["status"] not in {"not_attempted", "unavailable_checkpoint", "unavailable_observation"}
        for row in rows
    )
    by_provenance = Counter(str(row["checkpoint_provenance_class"]) for row in rows)
    attemptable = 0
    attemptable_accepted = 0
    for entry, row in zip(roster, rows, strict=True):
        if int(entry["rpt_cycle"]) < 200:
            continue
        if (
            entry.get("observation_status", "ready") == "ready"
            and entry.get("checkpoint_status", "available") == "available"
        ):
            attemptable += 1
            attemptable_accepted += int(bool(row["accepted"]))
    present_cells = {int(entry["cell_id"]) for entry in roster}
    return {
        "schema_version": 1,
        "status": "complete" if all_attempted else "incomplete",
        "key_coverage_status": "complete",
        "split": split,
        "diagnostic": False,
        "total": len(rows),
        "expected_key_count": len(expected_keys),
        "accepted": accepted_count,
        "release_ready": (
            accepted_count == len(expected_keys)
            and model_attribution_verified
            and selector_attribution_verified
        ),
        "model_attribution_verified": bool(model_attribution_verified),
        "mismatched_model_rows": int(mismatched_model_rows),
        "selector_attribution_verified": bool(selector_attribution_verified),
        "selected_selector_identity": selected_selector_identity,
        "capacity_tolerance_ah": CAPACITY_TOLERANCE_AH,
        "selected_model_dir": None if resolved_requested_model is None else str(resolved_requested_model),
        "by_status": dict(sorted(counts.items())),
        "by_checkpoint_provenance": dict(sorted(by_provenance.items())),
        "stratified_metrics": {
            "rpt100_chain_origin_count": sum(int(row["rpt_cycle"]) == 100 for row in rows),
            "named_missing_rpt100_observation_cells": sorted(
                set(NAMED_MISSING_RPT100_OBSERVATION_CELLS) & present_cells
            ),
            "rpt200_500_attemptable": attemptable,
            "rpt200_500_accepted": attemptable_accepted,
            "rpt200_500_pass_rate": (
                attemptable_accepted / attemptable if attemptable else None
            ),
        },
        "test_exposure_accounting": _test_exposure_accounting(),
        "rows": rows,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _manifest_default(split: str) -> Path:
    return results_root() / "MSCC/joule_mj1_phase2_ablation/eval_manifests" / f"{split}_manifest.json"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare")
    prepare.add_argument("--split", choices=tuple(EXPECTED_INTERVALS), required=True)
    prepare.add_argument("--manifest", type=Path, default=None)
    prepare.add_argument("--output-dir", type=Path, required=True)

    calibrate = sub.add_parser("calibrate-resolution")
    calibrate.add_argument("--mdh-dir", type=Path, required=True)
    calibrate.add_argument("--mscc-dir", type=Path, required=True)
    calibrate.add_argument("--output", type=Path, required=True)

    aggregate = sub.add_parser("aggregate")
    aggregate.add_argument("--split", choices=tuple(EXPECTED_INTERVALS), required=True)
    aggregate.add_argument("--manifest", type=Path, default=None)
    aggregate.add_argument("--roster", type=Path, default=None)
    aggregate.add_argument("--results-root", type=Path, required=True)
    aggregate.add_argument("--resolution-file", type=Path, required=True)
    aggregate.add_argument("--output", type=Path, required=True)
    aggregate.add_argument("--model-dir", type=Path, default=None)
    aggregate.add_argument("--forward-validation-summary", type=Path, default=None)
    aggregate.add_argument("--reload-validation-summary", type=Path, default=None)
    aggregate.add_argument("--reload-test-summary", type=Path, default=None)
    aggregate.add_argument("--diagnostic", action="store_true")
    aggregate.add_argument("--project-cell-split", choices=("validation",), default=None)
    aggregate.add_argument(
        "--eleven-d-mode",
        choices=("draw", "posterior_mean", "in_domain_medoid", "capacity_weighted_medoid"),
        default=None,
    )
    aggregate.add_argument("--eleven-d-capacity-surrogate", type=Path, default=None)

    run_one = sub.add_parser("run-one")
    run_one.add_argument("--roster", type=Path, required=True)
    run_one.add_argument("--index", type=int, required=True)
    run_one.add_argument("--split", choices=tuple(EXPECTED_INTERVALS), default=None)
    run_one.add_argument("--output-dir", type=Path, required=True)
    run_one.add_argument("--eleven-d-model-dir", type=Path, default=None)
    run_one.add_argument(
        "--eleven-d-mode",
        choices=("draw", "posterior_mean", "in_domain_medoid", "capacity_weighted_medoid"),
        default="draw",
    )
    run_one.add_argument("--eleven-d-draw-count", type=int, default=1)
    run_one.add_argument("--eleven-d-seed", type=int, default=0)
    run_one.add_argument(
        "--eleven-d-seed-mode",
        choices=("fixed", "per_endpoint_hash"),
        default="fixed",
    )
    run_one.add_argument("--eleven-d-capacity-surrogate", type=Path, default=None)
    run_one.add_argument("--checkpoint-path", type=Path, default=None)
    run_one.add_argument("--seven-d-posterior", type=Path, default=None)
    run_one.add_argument("--n-particles", type=int, default=16)
    run_one.add_argument("--capacity-measurement-repeats", type=int, default=1)
    run_one.add_argument("--hot-load-only", action="store_true")
    run_one.add_argument("--forward-validation-summary", type=Path, default=None)
    run_one.add_argument("--reload-validation-summary", type=Path, default=None)
    run_one.add_argument("--reload-test-summary", type=Path, default=None)
    run_one.add_argument("--dry-run", action="store_true")
    run_one.add_argument("--diagnostic", action="store_true")

    run_endpoint = sub.add_parser("run-endpoint")
    run_endpoint.add_argument("--roster", type=Path, required=True)
    run_endpoint.add_argument("--index", type=int, required=True)
    run_endpoint.add_argument("--output-dir", type=Path, required=True)
    run_endpoint.add_argument("--eleven-d-model-dir", type=Path, default=None)
    run_endpoint.add_argument(
        "--eleven-d-mode",
        choices=("draw", "posterior_mean", "in_domain_medoid", "capacity_weighted_medoid"),
        default="draw",
    )
    run_endpoint.add_argument("--eleven-d-draw-count", type=int, default=1)
    run_endpoint.add_argument("--eleven-d-seed", type=int, default=0)
    run_endpoint.add_argument(
        "--eleven-d-seed-mode",
        choices=("fixed", "per_endpoint_hash"),
        default="fixed",
    )
    run_endpoint.add_argument("--eleven-d-capacity-surrogate", type=Path, default=None)
    run_endpoint.add_argument("--checkpoint-path", type=Path, default=None)
    run_endpoint.add_argument("--forward-validation-summary", type=Path, default=None)
    run_endpoint.add_argument("--reload-validation-summary", type=Path, default=None)
    run_endpoint.add_argument("--reload-test-summary", type=Path, default=None)
    run_endpoint.add_argument("--dry-run", action="store_true")

    aggregate_endpoints = sub.add_parser("aggregate-endpoints")
    aggregate_endpoints.add_argument("--roster", type=Path, required=True)
    aggregate_endpoints.add_argument("--results-root", type=Path, required=True)
    aggregate_endpoints.add_argument("--model-dir", type=Path, default=None)
    aggregate_endpoints.add_argument("--output", type=Path, required=True)
    aggregate_endpoints.add_argument("--split", choices=("all", "validation"), default="all")
    aggregate_endpoints.add_argument(
        "--eleven-d-mode",
        choices=("draw", "posterior_mean", "in_domain_medoid", "capacity_weighted_medoid"),
        default=None,
    )
    aggregate_endpoints.add_argument("--eleven-d-capacity-surrogate", type=Path, default=None)

    prepare_fit_replay = sub.add_parser("prepare-fit-replay")
    prepare_fit_replay.add_argument("--roster", type=Path, required=True)
    prepare_fit_replay.add_argument("--interval-index", type=Path, required=True)
    prepare_fit_replay.add_argument("--cell-id", type=int, required=True)
    prepare_fit_replay.add_argument("--start-rpt-cycle", type=int, required=True)
    prepare_fit_replay.add_argument("--end-rpt-cycle", type=int, required=True)
    prepare_fit_replay.add_argument("--output", type=Path, required=True)

    run_fit_candidate = sub.add_parser("run-fit-replay-candidate")
    run_fit_candidate.add_argument("--candidate-roster", type=Path, required=True)
    run_fit_candidate.add_argument("--candidate-index", type=int, required=True)
    run_fit_candidate.add_argument("--eleven-d-evidence", type=Path, required=True)
    run_fit_candidate.add_argument("--eleven-d-seed", type=int, default=0)
    run_fit_candidate.add_argument("--output-dir", type=Path, required=True)
    run_fit_candidate.add_argument("--capacity-measurement-repeats", type=int, default=2)
    run_fit_candidate.add_argument("--dry-run", action="store_true")

    aggregate_fit_replay = sub.add_parser("aggregate-fit-replay")
    aggregate_fit_replay.add_argument("--candidate-roster", type=Path, required=True)
    aggregate_fit_replay.add_argument("--candidate-results-root", type=Path, required=True)
    aggregate_fit_replay.add_argument("--summary", type=Path, required=True)
    aggregate_fit_replay.add_argument("--posterior", type=Path, required=True)
    aggregate_fit_replay.add_argument("--posterior-seed", type=int, default=1106)

    args = parser.parse_args(argv)
    if args.command == "prepare":
        if args.split == "all":
            roster = build_full_interval_roster()
            endpoints = build_full_endpoint_roster()
        else:
            manifest = _load_json(args.manifest or _manifest_default(args.split))
            roster = build_interval_roster(manifest, split=args.split)
        payload = {
            "schema_version": 1,
            "split": args.split,
            "intervals": roster,
            "expected_intervals": EXPECTED_INTERVALS[args.split],
        }
        roster_path = _rooted(Path(args.output_dir) / "roster.json")
        if roster_path.is_file():
            existing = _load_json(roster_path)
            existing_rows = existing.get("intervals")
            key = lambda row: (int(row["cell_id"]), int(row["start_rpt_cycle"]), int(row["end_rpt_cycle"]))
            old_keys = [key(row) for row in existing_rows or ()]
            if len(old_keys) != len(set(old_keys)):
                raise ValueError(f"existing interval roster contains duplicate keys: {roster_path}")
            old_by_key = {item: row for item, row in zip(old_keys, existing_rows or (), strict=True)}
            new_by_key = {key(row): row for row in roster}
            if set(old_by_key) != set(new_by_key) or any(
                list(old_by_key[item].get("action", ())) != list(new_by_key[item].get("action", ()))
                for item in new_by_key
            ):
                raise ValueError(f"existing interval roster differs from the registered plan: {roster_path}")
        else:
            _write_json(roster_path, payload)
        endpoint_path = None
        if args.split == "all":
            endpoint_path = _rooted(Path(args.output_dir) / "endpoint_roster.json")
            endpoint_payload = {
                "schema_version": 1,
                "split": "all",
                "endpoints": endpoints,
                "expected_endpoints": EXPECTED_ENDPOINTS,
            }
            if endpoint_path.is_file():
                existing = _load_json(endpoint_path)
                old_rows = existing.get("endpoints", ())
                old_keys = {(int(row["cell_id"]), int(row["rpt_cycle"])) for row in old_rows}
                new_keys = {(int(row["cell_id"]), int(row["rpt_cycle"])) for row in endpoints}
                if len(old_rows) != len(old_keys) or old_keys != new_keys:
                    raise ValueError(f"existing endpoint roster differs from the registered plan: {endpoint_path}")
            else:
                _write_json(endpoint_path, endpoint_payload)
        print(json.dumps({
            "split": args.split,
            "intervals": len(roster),
            "roster": str(roster_path),
            "endpoints": None if endpoint_path is None else len(endpoints),
            "endpoint_roster": None if endpoint_path is None else str(endpoint_path),
        }, indent=2))
        return 0
    if args.command == "calibrate-resolution":
        payload = calibrate_resolution(mdh_dir=args.mdh_dir, mscc_dir=args.mscc_dir)
        _write_json(args.output, payload)
        print(json.dumps(payload, indent=2))
        return 0
    if args.command == "aggregate-endpoints":
        endpoint_payload = _load_json(args.roster)
        endpoints = endpoint_payload.get("endpoints")
        if not isinstance(endpoints, list):
            raise ValueError("endpoint roster must contain an endpoints list")
        summary = aggregate_endpoint_acceptance(
            roster=endpoints,
            results_root=args.results_root,
            model_dir=args.model_dir,
            split=args.split,
            eleven_d_mode=args.eleven_d_mode,
            eleven_d_capacity_surrogate=args.eleven_d_capacity_surrogate,
        )
        _write_json(args.output, summary)
        print(
            json.dumps(
                {
                    key: summary[key]
                    for key in (
                        "split",
                        "status",
                        "total",
                        "accepted",
                        "release_ready",
                        "selected_selector_identity",
                        "by_status",
                    )
                },
                indent=2,
            )
        )
        return 0
    if args.command == "prepare-fit-replay":
        roster_payload = _load_json(args.roster)
        intervals = roster_payload.get("intervals")
        if not isinstance(intervals, list):
            raise ValueError("interval roster must contain an intervals list")
        key = (int(args.cell_id), int(args.start_rpt_cycle), int(args.end_rpt_cycle))
        matches = [
            row for row in intervals
            if (int(row.get("cell_id", -1)), int(row.get("start_rpt_cycle", -1)), int(row.get("end_rpt_cycle", -1))) == key
        ]
        if len(matches) != 1:
            raise ValueError(f"canonical interval roster has {len(matches)} rows for {key}")
        payload = build_fit_replay_candidate_roster(
            interval_entry=matches[0],
            interval_index_path=args.interval_index,
        )
        _write_json(args.output, payload)
        print(json.dumps({"interval_key": payload["interval_key"], "candidate_count": payload["candidate_count"], "output": str(_rooted(args.output))}, indent=2))
        return 0
    if args.command == "run-fit-replay-candidate":
        roster = _load_json(args.candidate_roster)
        result = run_fit_replay_candidate(
            candidate_roster=roster,
            candidate_index=args.candidate_index,
            eleven_d_evidence_path=args.eleven_d_evidence,
            output_dir=args.output_dir,
            eleven_d_seed=args.eleven_d_seed,
            capacity_measurement_repeats=args.capacity_measurement_repeats,
            dry_run=args.dry_run,
        )
        print(json.dumps({"candidate_id": result.get("fit_candidate_id"), "status": result.get("status"), "output_dir": str(_rooted(args.output_dir))}, indent=2))
        return 0 if result.get("status") in {"completed", "dry_run_ready"} else 1
    if args.command == "aggregate-fit-replay":
        candidate_roster = _load_json(args.candidate_roster)
        summary = aggregate_fit_replay_candidates(
            candidate_roster=candidate_roster,
            candidate_results_root=args.candidate_results_root,
            summary_output=args.summary,
            posterior_output=args.posterior,
            posterior_seed=args.posterior_seed,
        )
        print(json.dumps({key: summary[key] for key in ("candidate_count", "completed_attempts", "candidate_pool_terminal", "accepted_by_capacity_kernel", "posterior_status", "selected_candidate_id")}, indent=2))
        return 0
    if args.command == "run-endpoint":
        endpoint_payload = _load_json(args.roster)
        endpoints = endpoint_payload.get("endpoints")
        if not isinstance(endpoints, list) or not (0 <= int(args.index) < len(endpoints)):
            raise IndexError(f"roster index {args.index} is outside endpoint list")
        entry = endpoints[int(args.index)]
        release_artifacts = {
            name: path
            for name, path in (
                ("forward_validation", args.forward_validation_summary),
                ("reload_validation", args.reload_validation_summary),
                ("reload_test", args.reload_test_summary),
            )
            if path is not None
        }
        result = run_one_endpoint_reload(
            roster_entry=entry,
            output_dir=args.output_dir,
            eleven_d_model_dir=args.eleven_d_model_dir,
            eleven_d_mode=args.eleven_d_mode,
            eleven_d_draw_count=args.eleven_d_draw_count,
            eleven_d_seed=args.eleven_d_seed,
            eleven_d_seed_mode=args.eleven_d_seed_mode,
            eleven_d_capacity_surrogate=args.eleven_d_capacity_surrogate,
            checkpoint_path_override=args.checkpoint_path,
            dry_run=args.dry_run,
            release_artifacts=release_artifacts or None,
        )
        print(
            json.dumps(
                {
                    "slug": entry["slug"],
                    "status": result.get("status"),
                    "selector_identity": result.get("selector_identity"),
                    "output_dir": str(_rooted(args.output_dir)),
                },
                indent=2,
            )
        )
        return 1 if result.get("status") == "execution_failed" else 0
    if args.command == "run-one":
        roster_payload = _load_json(args.roster)
        intervals = roster_payload.get("intervals")
        if not isinstance(intervals, list) or not (0 <= int(args.index) < len(intervals)):
            raise IndexError(f"roster index {args.index} is outside interval list")
        entry = intervals[int(args.index)]
        if args.split is not None and str(entry.get("split")) != args.split:
            raise ValueError(f"roster entry split {entry.get('split')!r} != requested {args.split!r}")
        release_artifacts = None
        if args.forward_validation_summary or args.reload_validation_summary or args.reload_test_summary:
            release_artifacts = {
                name: path
                for name, path in (
                    ("forward_validation", args.forward_validation_summary),
                    ("reload_validation", args.reload_validation_summary),
                    ("reload_test", args.reload_test_summary),
                )
                if path is not None
            }
        result = run_one_interval(
            roster_entry=entry,
            output_dir=args.output_dir,
            eleven_d_model_dir=args.eleven_d_model_dir,
            eleven_d_mode=args.eleven_d_mode,
            eleven_d_draw_count=args.eleven_d_draw_count,
            eleven_d_seed=args.eleven_d_seed,
            eleven_d_seed_mode=args.eleven_d_seed_mode,
            eleven_d_capacity_surrogate=args.eleven_d_capacity_surrogate,
            checkpoint_path_override=args.checkpoint_path,
            seven_d_posterior_path=args.seven_d_posterior,
            n_particles=args.n_particles,
            capacity_measurement_repeats=args.capacity_measurement_repeats,
            hot_load_only=args.hot_load_only,
            dry_run=args.dry_run,
            release_artifacts=release_artifacts,
            diagnostic=args.diagnostic,
        )
        if args.hot_load_only and not args.dry_run:
            endpoint_roster_path = args.roster.expanduser().resolve().parent / "endpoint_roster.json"
            endpoint_result_path = _rooted(args.output_dir) / "endpoint_reload_result.json"
            if endpoint_roster_path.is_file() and endpoint_result_path.is_file():
                endpoint_payload = _load_json(endpoint_roster_path)
                matches = [
                    row
                    for row in endpoint_payload.get("endpoints", ())
                    if int(row.get("cell_id", -1)) == int(entry["cell_id"])
                    and int(row.get("rpt_cycle", -1)) == int(entry["start_rpt_cycle"])
                ]
                if len(matches) != 1:
                    raise ValueError(f"endpoint roster has {len(matches)} keys for {entry['slug']} start")
                row = matches[0]
                new_path = str(endpoint_result_path)
                frozen_default_model = (
                    PROJECT_ROOT / "model/11D/endpoint_sbi_multi_rpt_deepened"
                ).resolve()
                selected_model = (
                    _rooted(args.eleven_d_model_dir)
                    if args.eleven_d_model_dir is not None
                    else frozen_default_model
                )
                if row.get("result_path") is None or selected_model == frozen_default_model:
                    old_path = row.get("result_path")
                    if old_path and old_path != new_path:
                        diagnostics = list(row.get("diagnostic_result_paths", ()))
                        if old_path not in diagnostics:
                            diagnostics.append(old_path)
                        row["diagnostic_result_paths"] = diagnostics
                    row["result_path"] = new_path
                else:
                    diagnostics = list(row.get("diagnostic_result_paths", ()))
                    if new_path not in diagnostics:
                        diagnostics.append(new_path)
                    row["diagnostic_result_paths"] = diagnostics
                _write_json(endpoint_roster_path, endpoint_payload, overwrite=True)
        print(json.dumps({"slug": entry["slug"], "status": result.get("status"), "output_dir": str(_rooted(args.output_dir))}, indent=2))
        return 0 if result.get("status") in {"completed", "hot_load_only_completed", "dry_run_ready"} else 1
    if args.roster:
        roster_payload = _load_json(args.roster)
    elif args.split == "all":
        roster_payload = {"intervals": build_full_interval_roster()}
    else:
        roster_payload = {"intervals": build_interval_roster(_load_json(args.manifest or _manifest_default(args.split)), split=args.split)}
    roster = roster_payload.get("intervals")
    if not isinstance(roster, list):
        raise ValueError("roster must contain an intervals list")
    resolution_doc = _load_json(args.resolution_file)
    resolution = float(resolution_doc["resolution_ah"])
    release_artifacts = None
    if args.forward_validation_summary or args.reload_validation_summary or args.reload_test_summary:
        release_artifacts = {
            name: path
            for name, path in (
                ("forward_validation", args.forward_validation_summary),
                ("reload_validation", args.reload_validation_summary),
                ("reload_test", args.reload_test_summary),
            )
            if path is not None
        }
    summary = aggregate_acceptance(
        roster=roster,
        results_root=args.results_root,
        resolution_ah=resolution,
        release_artifacts=release_artifacts,
        model_dir=args.model_dir,
        diagnostic=args.diagnostic,
        project_cell_split=args.project_cell_split,
        eleven_d_mode=args.eleven_d_mode,
        eleven_d_capacity_surrogate=args.eleven_d_capacity_surrogate,
    )
    _write_json(args.output, summary)
    print(json.dumps({k: summary[k] for k in ("split", "status", "total", "accepted", "release_ready", "by_protocol_source")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
