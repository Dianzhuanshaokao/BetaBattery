"""Shared full-native, cross-cell endpoint SBI composition and training."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from calibration.joule_mj1_endpoint_sbi_condition import (
    CONDITION_SCHEMA_VERSION,
    EXPECTED_CONDITION_DIMENSION,
    EndpointConditionScaler,
    EndpointConditionUnsupported,
    EndpointNativeCondition,
    extract_endpoint_native_condition,
    fit_endpoint_condition_scaler,
)
from calibration.joule_mj1_endpoint_sbi_dataset import load_endpoint_sbi_dataset
from calibration.joule_mj1_endpoint_sbi_training import (
    FULL_NATIVE_CONDITION_SCHEMA,
    QV_OBSERVATION_DIM,
)
from degradation.joule_mj1_endpoint_state import (
    NativeEndpointContext,
    load_endpoint_checkpoint,
)


EXPECTED_INPUT_DIMENSION = QV_OBSERVATION_DIM + EXPECTED_CONDITION_DIMENSION
EXPECTED_SOURCE_PHASE = "rpt200_full_charge_after_soc_pulses"
EXPECTED_INITIALIZATION_SEMANTICS = "accepted_handoff_then_particle_projection"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class SharedEndpointInputError(ValueError):
    """One pool or context cannot enter the frozen 12-cell shared model."""


def load_shared_config(path: str | Path) -> dict[str, Any]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config.get("experiment") != "SBI_endpoint_shared_full_native":
        raise ValueError("not the registered shared full-native endpoint config")
    if config.get("expected_initialization_semantics") != EXPECTED_INITIALIZATION_SEMANTICS:
        raise ValueError("shared config must describe accepted handoff then particle projection semantics")
    cells = config.get("cell_endpoints")
    if not isinstance(cells, list) or not cells:
        raise ValueError("shared config must declare endpoint cells")
    ids = [int(entry["cell_id"]) for entry in cells]
    if len(set(ids)) != len(ids):
        raise ValueError("shared config endpoint cell IDs must be unique")
    groups = config.get("cell_groups", {})
    grouped = [
        int(cell)
        for group in ("train", "validation", "test")
        for cell in groups.get(group, [])
    ]
    if set(grouped) != set(ids) or len(grouped) != len(ids):
        raise ValueError("shared endpoint groups must partition the declared cells")
    group_by_cell = {
        int(cell): group
        for group in ("train", "validation", "test")
        for cell in groups.get(group, [])
    }
    if any(group_by_cell.get(int(entry["cell_id"])) != entry.get("group") for entry in cells):
        raise ValueError("cell_endpoints group declarations differ from the frozen cell_groups")
    return config


def parse_cell_paths(items: Sequence[str] | None, *, name: str) -> dict[int, Path]:
    """Parse repeated ``CELL_ID=PATH`` pool/checkpoint arguments."""
    result: dict[int, Path] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"{name} entries must use CELL_ID=PATH")
        cell_text, path_text = item.split("=", 1)
        cell_id = int(cell_text)
        if cell_id < 1 or not path_text or cell_id in result:
            raise ValueError(f"invalid or duplicate {name} entry {item!r}")
        result[cell_id] = Path(path_text)
    return result


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise SharedEndpointInputError(f"expected a JSON object at {path}")
    return dict(value)


def _initialization_semantics_evidence(
    *documents: tuple[str, Mapping[str, Any] | None],
) -> tuple[str | None, dict[str, str], bool]:
    """Collect actual initialization semantics from ordinary run documents."""
    evidence: dict[str, str] = {}
    for source, document in documents:
        if not isinstance(document, Mapping):
            continue
        candidates = [document.get("initialization_semantics")]
        metadata = document.get("metadata")
        if isinstance(metadata, Mapping):
            candidates.append(metadata.get("initialization_semantics"))
        for value in candidates:
            if isinstance(value, str) and value:
                evidence[source] = value
                break
    values = set(evidence.values())
    if len(values) > 1:
        return None, evidence, True
    return (next(iter(values)) if values else None), evidence, False


def _counts_by_status(attempts: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    result: dict[str, int] = {}
    for attempt in attempts:
        status = str(attempt.get("status", "unknown"))
        result[status] = result.get(status, 0) + 1
    return result


def _marker_attempt_count(document: Mapping[str, Any]) -> int | None:
    """Read an explicit count; never infer zero from a missing pool or marker."""
    count = document.get("actual_attempt_count")
    if count is None:
        count = document.get("attempted_count")
    if count is None:
        return None
    if isinstance(count, bool) or not isinstance(count, int):
        raise SharedEndpointInputError("pool marker attempt count must be an integer or null")
    value = count
    if value < 0:
        raise SharedEndpointInputError("pool marker attempt count must be a nonnegative integer")
    if value == 0 and not (
        document.get("status") == "not_attempted"
        and document.get("attempts_created") is False
    ):
        return None
    return value


def _coordinates_equal(first: Any, second: Any) -> bool:
    a, b = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    return a.shape == (11,) and b.shape == (11,) and bool(np.array_equal(a, b))


def _native_inventory_totals(context: NativeEndpointContext) -> dict[str, float]:
    from degradation.joule_mj1_wetted_domain_forward import extract_wetted_solid_lithium

    last_state = getattr(context.native_solution, "last_state", None)
    if last_state is None:
        raise SharedEndpointInputError("native checkpoint has no source last_state for inventory comparison")
    inventory = asdict(extract_wetted_solid_lithium(last_state, lithium_per_sei_mole=2.0))
    try:
        electrolyte = np.asarray(last_state["Total lithium in electrolyte [mol]"].entries, dtype=float).reshape(-1)
    except Exception as exc:
        raise SharedEndpointInputError("native checkpoint lacks its electrolyte lithium total") from exc
    if not electrolyte.size or not np.isfinite(electrolyte).all():
        raise SharedEndpointInputError("native checkpoint electrolyte lithium total is nonfinite")
    inventory["electrolyte_lithium_mol"] = float(electrolyte[-1])
    return {name: float(value) for name, value in inventory.items()}


def _read_candidate_spec(entry: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(entry["source_7d_spec_path"])
    return _read_json(path if path.is_absolute() else PROJECT_ROOT / path)


def _read_start_11d_source(config: Mapping[str, Any], entry: Mapping[str, Any]) -> dict[str, Any]:
    index_path = _resolve_project_path(config["source_contracts"]["source_11d_interval_index"])
    index = _read_json(index_path)
    matches = [
        item for item in index.get("intervals", [])
        if item.get("cell_id") == int(entry["cell_id"])
        and item.get("start_rpt_cycle") == 100
        and item.get("end_rpt_cycle") == 200
    ]
    if len(matches) != 1:
        raise SharedEndpointInputError(
            f"cell {entry['cell_id']} needs exactly one registered RPT100-to-200 interval index row"
        )
    interval = matches[0]
    initial = interval.get("initial_11d")
    coordinates = np.asarray(
        initial.get("sampling_coordinates") if isinstance(initial, Mapping) else None,
        dtype=np.float64,
    )
    if (
        interval.get("status") != "ready"
        or not isinstance(initial, Mapping)
        or initial.get("source") != entry["source_11d_role"]
        or coordinates.shape != (11,)
        or not np.isfinite(coordinates).all()
    ):
        raise SharedEndpointInputError(
            f"cell {entry['cell_id']} RPT100 11D start source is unavailable or differs from config"
        )
    return {
        "path": index_path.as_posix(),
        "role": initial["source"],
        "sampling_coordinates_11d": coordinates.tolist(),
        "coordinate_names": list(initial.get("coordinate_names", ())),
        "semantics": initial.get("semantics"),
    }


def _resolve_project_path(path: str | Path) -> Path:
    value = Path(path).expanduser()
    return value.resolve() if value.is_absolute() else (PROJECT_ROOT / value).resolve()


def _check_sampling_summary(
    summary: Mapping[str, Any], entry: Mapping[str, Any], expected_attempts: int,
    seed_base: int,
) -> dict[str, Any]:
    prior = summary.get("prior_report")
    expected_seed = seed_base + int(entry["cell_id"])
    if summary.get("status") != "completed" or summary.get("sampling_mode") != "prior":
        raise SharedEndpointInputError("pool generation must complete in prior sampling mode")
    if summary.get("candidate_count_requested") != expected_attempts or summary.get(
        "candidate_count_generated"
    ) != expected_attempts:
        raise SharedEndpointInputError("pool summary does not match attempts_per_endpoint")
    if not isinstance(prior, Mapping) or prior.get("seed") != expected_seed:
        raise SharedEndpointInputError(
            f"cell {entry['cell_id']} prior seed must follow the configured 1000+cell_id policy"
        )
    if prior.get("requested_count") not in (None, expected_attempts):
        raise SharedEndpointInputError(f"cell {entry['cell_id']} prior sample count differs from the fixed pool size")
    spec = summary.get("candidate_spec")
    registered = _read_candidate_spec(entry)
    if not isinstance(spec, Mapping):
        raise SharedEndpointInputError("pool summary lacks its per-cell candidate spec")
    for key in (
        "cell_id", "start_rpt_cycle", "end_rpt_cycle", "protocol_code",
        "protocol_history", "candidate_role", "draw_index", "initial_11d_source",
    ):
        expected = registered.get(key)
        if spec.get(key) != expected:
            raise SharedEndpointInputError(
                f"cell {entry['cell_id']} generated candidate spec differs at {key}"
            )
    if not np.array_equal(
        np.asarray(spec.get("theta_log10"), dtype=np.float64),
        np.asarray(registered.get("theta_log10"), dtype=np.float64),
    ):
        raise SharedEndpointInputError(
            f"cell {entry['cell_id']} 7D values differ from its configured posterior draw 0"
        )
    return {
        "sampling_mode": "prior",
        "prior_seed": expected_seed,
        "candidate_count_requested": expected_attempts,
        "candidate_count_generated": expected_attempts,
        "prior_proposals_drawn": prior.get("proposals_drawn"),
        "prior_accepted_proposals": prior.get("accepted_proposals"),
        "candidate_spec_path": Path(entry["source_7d_spec_path"]).as_posix(),
        "candidate_role": registered.get("candidate_role"),
        "seven_d_draw_index": registered.get("draw_index"),
    }


def _load_ready_pool(
    cell_id: int,
    entry: Mapping[str, Any],
    dataset_root: Path,
    checkpoint_path: Path | None,
    data_root: Path,
    *,
    expected_attempts: int,
    seed_base: int,
    initial_11d: Mapping[str, Any],
    expected_initialization_semantics: str,
) -> dict[str, Any]:
    if not dataset_root.is_dir():
        return {
            "cell_id": cell_id, "group": entry["group"], "status": "unknown",
            "expected_attempt_count": expected_attempts, "actual_attempt_count": None,
            "reason": "pool directory is absent; attempt state is unknown", "dataset_root": dataset_root.as_posix(),
            "native_checkpoint_path": None if checkpoint_path is None else checkpoint_path.as_posix(),
            "source_11d": dict(initial_11d),
        }
    marker = dataset_root / "not_attempted.json"
    if marker.is_file():
        info = _read_json(marker)
        marker_status = str(info.get("status", "not_attempted"))
        if marker_status not in {
            "not_attempted", "running", "failed", "cancelled", "configuration_error", "unknown"
        }:
            raise SharedEndpointInputError(f"cell {cell_id} has an unsupported no-pool status {marker_status!r}")
        if info.get("expected_attempt_count", expected_attempts) != expected_attempts:
            raise SharedEndpointInputError(f"cell {cell_id} marker has a different expected attempt count")
        return {
            "cell_id": cell_id, "group": entry["group"], "status": marker_status,
            "expected_attempt_count": expected_attempts,
            "actual_attempt_count": (
                _marker_attempt_count(info)
            ),
            "success_count": info.get("success_count"),
            "reason": info.get("reason"), "dataset_root": dataset_root.as_posix(),
            "native_checkpoint_path": None if checkpoint_path is None else checkpoint_path.as_posix(),
            "source_11d": dict(initial_11d),
        }
    status_path = dataset_root / "pool_status.json"
    if status_path.is_file():
        info = _read_json(status_path)
        pool_status = str(info.get("status", "unknown"))
        if pool_status not in {
            "running", "failed", "cancelled", "not_attempted", "configuration_error", "unknown"
        }:
            raise SharedEndpointInputError(f"cell {cell_id} has an unsupported pool status {pool_status!r}")
        return {
            "cell_id": cell_id,
            "group": entry["group"],
            "status": pool_status,
            "expected_attempt_count": expected_attempts,
            "actual_attempt_count": _marker_attempt_count(info),
            "success_count": info.get("success_count"),
            "reason": info.get("reason"),
            "dataset_root": dataset_root.as_posix(),
            "native_checkpoint_path": None if checkpoint_path is None else checkpoint_path.as_posix(),
            "source_11d": dict(initial_11d),
        }
    summary_path = dataset_root / "smoke_summary.json"
    if not summary_path.is_file():
        return {
            "cell_id": cell_id,
            "group": entry["group"],
            "status": "unknown",
            "expected_attempt_count": expected_attempts,
            "actual_attempt_count": None,
            "reason": "pool has no completed smoke summary or explicit status marker",
            "dataset_root": dataset_root.as_posix(),
            "native_checkpoint_path": checkpoint_path.as_posix(),
            "source_11d": dict(initial_11d),
        }
    if checkpoint_path is None or not checkpoint_path.is_file():
        raise SharedEndpointInputError(f"cell {cell_id} full-native checkpoint is missing")
    summary = _read_json(summary_path)
    sampling = _check_sampling_summary(summary, entry, expected_attempts, seed_base)
    manifest = _read_json(dataset_root / "manifest.json")
    pool_semantics, semantics_evidence, semantics_conflict = _initialization_semantics_evidence(
        ("smoke_summary", summary), ("manifest", manifest)
    )
    if semantics_conflict or pool_semantics != expected_initialization_semantics:
        raise SharedEndpointInputError(
            f"cell {cell_id} initialization semantics are missing or incompatible: "
            f"expected {expected_initialization_semantics!r}, found {semantics_evidence}"
        )
    summary_checkpoint = summary.get("checkpoint")
    if (
        not summary_checkpoint
        or _resolve_project_path(summary_checkpoint) != checkpoint_path.expanduser().resolve()
    ):
        raise SharedEndpointInputError(
            f"cell {cell_id} smoke_summary checkpoint path differs from the explicit native checkpoint"
        )
    dataset = load_endpoint_sbi_dataset(dataset_root)
    attempts = tuple(dataset.attempts)
    if dataset.metadata.get("initialization_semantics") != expected_initialization_semantics:
        raise SharedEndpointInputError(
            f"cell {cell_id} manifest does not record the accepted initialization semantics"
        )
    for attempt in attempts:
        if attempt.get("status") != "completed":
            continue
        attempt_diagnostics = attempt.get("diagnostics")
        attempt_semantics = attempt.get("initialization_semantics")
        if attempt_semantics is None and isinstance(attempt_diagnostics, Mapping):
            attempt_semantics = attempt_diagnostics.get("initialization_semantics")
        if attempt_semantics != expected_initialization_semantics:
            raise SharedEndpointInputError(
                f"cell {cell_id} completed attempt lacks the accepted initialization semantics"
            )
    for diagnostic in dataset.diagnostics:
        corrected = diagnostic.get("corrected_state", {})
        runner = diagnostic.get("runner_diagnostics", {})
        corrected_semantics = (
            corrected.get("initialization_semantics")
            if isinstance(corrected, Mapping) else None
        )
        if (
            not isinstance(runner, Mapping)
            or runner.get("initialization_semantics") != expected_initialization_semantics
            or corrected_semantics != expected_initialization_semantics
        ):
            raise SharedEndpointInputError(
                f"cell {cell_id} successful row lacks compatible corrected-state/runner semantics"
            )
    if len(attempts) != expected_attempts or int(dataset.metadata.get("candidate_count", -1)) != expected_attempts:
        raise SharedEndpointInputError(f"cell {cell_id} attempt count differs from the configured fixed pool")
    attempt_ids = [int(attempt["candidate_id"]) for attempt in attempts]
    if len(set(attempt_ids)) != expected_attempts or sorted(attempt_ids) != list(range(expected_attempts)):
        raise SharedEndpointInputError(f"cell {cell_id} attempt IDs are not the fixed local 0..N-1 pool")
    statuses = _counts_by_status(attempts)
    if statuses.get("configuration_error", 0):
        raise SharedEndpointInputError(f"cell {cell_id} has candidate configuration errors")
    if dataset.success_count != statuses.get("completed", 0):
        raise SharedEndpointInputError(f"cell {cell_id} successful rows do not match completed attempts")

    checkpoint = load_endpoint_checkpoint(checkpoint_path)
    context = NativeEndpointContext.from_rpt_checkpoint(checkpoint)
    configured_cycle = 200
    if context.cell_id != cell_id or context.rpt_cycle != configured_cycle:
        raise SharedEndpointInputError(f"cell {cell_id} native checkpoint identity is not RPT200")
    if context.source_phase != EXPECTED_SOURCE_PHASE or context.source_status != "pybamm_solution":
        raise SharedEndpointInputError(f"cell {cell_id} checkpoint phase/state kind is unsupported")
    spec = summary["candidate_spec"]
    expected_7d = np.asarray(spec["theta_log10"], dtype=np.float64)
    if not np.array_equal(np.asarray(context.seven_d_log10_values, dtype=np.float64), expected_7d):
        raise SharedEndpointInputError(f"cell {cell_id} checkpoint 7D differs from candidate draw 0")
    native = dict(dataset.native_condition)
    if (
        native.get("cell_id") != cell_id
        or native.get("rpt_cycle") != configured_cycle
        or native.get("source_phase") != context.source_phase
        or native.get("seven_d_role") != entry["source_7d_role"]
        or not np.array_equal(
            np.asarray(native.get("seven_d_log10_values"), dtype=np.float64), expected_7d
        )
    ):
        raise SharedEndpointInputError(f"cell {cell_id} dataset endpoint declaration differs from checkpoint")
    provenance = context.source_state_provenance
    scalar_context = {
        "source_status": context.source_status,
        "source_member": context.source_member,
        "model_time_s": float(context.model_time_s),
        "soc_zero_anchor_discharge_capacity_ah": context.soc_zero_anchor_discharge_capacity_ah,
        "mechanical_lam_increment_mol": float(context.mechanical_lam_increment_mol),
        "sei_reference_thickness_m": float(context.sei_reference_thickness_m),
        "accessible_fraction": float(context.boundary.accessible_fraction),
        "material_volume_porosity_candidate": provenance.get("material_volume_porosity_candidate"),
        "positive_current_candidate": provenance.get("positive_current_candidate"),
    }
    mismatches = [name for name, expected in scalar_context.items() if native.get(name) != expected]
    if mismatches:
        raise SharedEndpointInputError(
            f"cell {cell_id} dataset/native checkpoint declarations differ at {mismatches}"
        )
    native_inventories = native.get("native_inventories_before")
    checkpoint_inventories = _native_inventory_totals(context)
    if not isinstance(native_inventories, Mapping) or any(
        name not in native_inventories
        or float(native_inventories[name]) != checkpoint_inventories[name]
        for name in checkpoint_inventories
    ):
        raise SharedEndpointInputError(
            f"cell {cell_id} recorded native lithium inventories differ from checkpoint state"
        )

    from calibration.joule_mj1_endpoint_sbi_dataset import CONDITION_FEATURE_NAMES

    features = np.asarray(dataset.condition_features, dtype=np.float64)
    if (
        tuple(dataset.condition_feature_names) != tuple(CONDITION_FEATURE_NAMES)
        or features.shape != (dataset.success_count, len(CONDITION_FEATURE_NAMES))
    ):
        raise SharedEndpointInputError(f"cell {cell_id} 24D native summary axis is malformed")
    expected_features = {
        "cell_id": float(native["cell_id"]),
        "rpt_cycle": float(native["rpt_cycle"]),
        "model_time_s": float(native["model_time_s"]),
        "mechanical_lam_increment_mol": float(native["mechanical_lam_increment_mol"]),
        "sei_reference_thickness_m": float(native["sei_reference_thickness_m"]),
        "accessible_fraction": float(native["accessible_fraction"]),
        "soc_zero_anchor_available": (
            0.0 if native.get("soc_zero_anchor_discharge_capacity_ah") is None else 1.0
        ),
        "soc_zero_anchor_discharge_capacity_ah": (
            math.nan if native.get("soc_zero_anchor_discharge_capacity_ah") is None
            else float(native["soc_zero_anchor_discharge_capacity_ah"])
        ),
        "material_volume_porosity_candidate": (
            math.nan if native.get("material_volume_porosity_candidate") is None
            else float(native["material_volume_porosity_candidate"])
        ),
        "positive_current_candidate": (
            math.nan if native.get("positive_current_candidate") is None
            else float(native["positive_current_candidate"])
        ),
    }
    expected_features.update({
        f"seven_d_log10_{index}": float(value)
        for index, value in enumerate(native["seven_d_log10_values"])
    })
    expected_features.update({
        f"native_inventory_{name}": float(value)
        for name, value in native["native_inventories_before"].items()
    })
    expected_row = np.asarray(
        [expected_features[name] for name in CONDITION_FEATURE_NAMES], dtype=np.float64
    )
    if not all(np.array_equal(row, expected_row, equal_nan=True) for row in features):
        raise SharedEndpointInputError(
            f"cell {cell_id} 24D native summary differs across rows or from native declaration"
        )
    condition = extract_endpoint_native_condition(context)
    if condition.dimension != EXPECTED_CONDITION_DIMENSION or condition.cell_id != cell_id:
        raise SharedEndpointInputError(f"cell {cell_id} condition differs from the full-native v1 schema")
    if condition.context_metadata.get("source_protocol_history") != entry["protocol_history"]:
        raise SharedEndpointInputError(f"cell {cell_id} protocol history differs from the cohort config")
    from calibration.joule_mj1_endpoint_sbi_evaluation import load_query_provenance

    source_observation = (
        data_root / "LG_MJ1" / "observations" / f"cell_{cell_id}" / "rpt_200" / "observation_qv.npy"
    )
    query_provenance = load_query_provenance(
        dataset,
        dataset_root=dataset_root,
        source_qv_path=source_observation,
        source_report_path=source_observation.with_name("report.json"),
    )

    row_by_id = {int(candidate_id): row for row, candidate_id in enumerate(dataset.candidate_ids)}
    completed = {
        int(attempt["candidate_id"]): attempt
        for attempt in attempts if attempt.get("status") == "completed"
    }
    if set(row_by_id) != set(completed):
        raise SharedEndpointInputError(f"cell {cell_id} completed attempts do not match saved rows")
    for candidate_id, attempt in completed.items():
        if not _coordinates_equal(
            attempt.get("sampling_coordinates_11d"), dataset.sampling_coordinates[row_by_id[candidate_id]]
        ):
            raise SharedEndpointInputError(f"cell {cell_id} attempt coordinates differ from saved row")

    return {
        "cell_id": cell_id,
        "group": entry["group"],
        "status": "completed" if dataset.success_count == expected_attempts else "completed_with_failures",
        "dataset_root": dataset_root.as_posix(),
        "native_checkpoint_path": checkpoint_path.as_posix(),
        "expected_attempt_count": expected_attempts,
        "actual_attempt_count": len(attempts),
        "success_count": dataset.success_count,
        "attempt_status_counts": statuses,
        "initialization_semantics": pool_semantics,
        "initialization_semantics_evidence": semantics_evidence,
        "sampling": sampling,
        "source_11d_role": entry["source_11d_role"],
        "source_11d": dict(initial_11d),
        "seven_d_spec_path": sampling["candidate_spec_path"],
        "seven_d_role": sampling["candidate_role"],
        "seven_d_draw_index": sampling["seven_d_draw_index"],
        "source_protocol_history": entry["protocol_history"],
        "source_protocol_code": entry["protocol_code"],
        "query_provenance": query_provenance,
        "source_identity_verified": bool(native.get("source_identity_verified", False)),
        "measured_q0_event_verified": bool(native.get("measured_q0_event_verified", False)),
        "dataset": dataset,
        "native_context": context,
        "native_condition": condition,
    }


def summarize_shared_pool_status(
    config: Mapping[str, Any],
    *,
    dataset_roots: Mapping[int, str | Path],
    checkpoint_paths: Mapping[int, str | Path],
    pool_statuses: Mapping[int, str] | None = None,
    pool_reasons: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Report expected/observed pool states without loading native states or models."""
    expected_attempts = int(config["scope"]["attempts_per_endpoint"])
    pool_statuses = {} if pool_statuses is None else dict(pool_statuses)
    pool_reasons = {} if pool_reasons is None else dict(pool_reasons)
    expected_cells = {int(entry["cell_id"]) for entry in config["cell_endpoints"]}
    if set(pool_statuses) - expected_cells or set(pool_reasons) - expected_cells:
        raise ValueError("pool status inputs name cells outside the frozen cohort")
    records = []
    for entry in config["cell_endpoints"]:
        cell_id = int(entry["cell_id"])
        root = Path(dataset_roots[cell_id]) if cell_id in dataset_roots else None
        checkpoint = Path(checkpoint_paths[cell_id]) if cell_id in checkpoint_paths else None
        summary = marker = None
        manifest = native_condition = None
        if root is not None and root.is_dir():
            marker_path = root / "not_attempted.json"
            status_path = root / "pool_status.json"
            summary_path = root / "smoke_summary.json"
            manifest_path = root / "manifest.json"
            native_condition_path = root / "native_condition.json"
            if marker_path.is_file():
                marker = _read_json(marker_path)
            elif status_path.is_file():
                marker = _read_json(status_path)
            elif summary_path.is_file():
                summary = _read_json(summary_path)
            if manifest_path.is_file():
                manifest = _read_json(manifest_path)
            if native_condition_path.is_file():
                native_condition = _read_json(native_condition_path)

        declared = pool_statuses.get(cell_id)
        actual_count = None
        success_count = None
        initialization_semantics = None
        initialization_semantics_evidence: dict[str, str] = {}
        initialization_semantics_status = "unknown"
        generation_status = declared or "unknown"
        attempts_created = None
        status = declared or "unknown"
        status_counts = None
        reason = pool_reasons.get(cell_id)
        if marker is not None:
            status = declared or str(marker.get("status", "not_attempted"))
            generation_status = str(marker.get("status", status))
            actual_count = _marker_attempt_count(marker)
            success_count = marker.get("success_count")
            attempts_created = marker.get("attempts_created")
            reason = reason or marker.get("reason")
            status_counts = marker.get("attempt_status_counts")
        elif summary is not None:
            attempts = summary.get("attempts")
            success_count = summary.get("success_count")
            if isinstance(attempts, list):
                actual_count = len(attempts)
                status_counts = _counts_by_status(attempts)
                if success_count is None:
                    success_count = status_counts.get("completed", 0)
            elif summary.get("status") == "completed":
                actual_count = summary.get("candidate_count_generated")
            generated_status = str(summary.get("status", "unknown"))
            generation_status = generated_status
            initialization_semantics, initialization_semantics_evidence, conflict = (
                _initialization_semantics_evidence(
                    ("smoke_summary", summary),
                    ("manifest", manifest),
                    ("native_condition", native_condition),
                )
            )
            if generated_status != "completed":
                status = declared or generated_status
                initialization_semantics_status = "unknown"
            elif conflict:
                status = "initialization_semantics_mismatch"
                initialization_semantics_status = "conflicting_declarations"
                reason = reason or "pool documents disagree on initialization_semantics"
            elif initialization_semantics is None:
                status = "pre_fix_diagnostic_only"
                initialization_semantics_status = "unverified"
                reason = reason or "completed pool has no actual initialization_semantics declaration"
            elif initialization_semantics != config["expected_initialization_semantics"]:
                status = "initialization_semantics_mismatch"
                initialization_semantics_status = "mismatch"
                reason = reason or (
                    f"pool declares initialization_semantics={initialization_semantics!r}; "
                    f"expected {config['expected_initialization_semantics']!r}"
                )
            else:
                status = declared or generated_status
                initialization_semantics_status = "compatible"
            reason = reason or summary.get("failure_reason")
        elif declared is not None:
            status = declared
        elif root is None:
            reason = reason or "no pool root was supplied; attempt state is unknown"
        else:
            reason = reason or "no summary or status marker is published; attempt state is unknown"

        source_11d = _read_start_11d_source(config, entry)
        records.append({
            "cell_id": cell_id,
            "group": entry["group"],
            "protocol_code": entry["protocol_code"],
            "protocol_history": entry["protocol_history"],
            "expected_attempt_count": expected_attempts,
            "actual_attempt_count": None if actual_count is None else int(actual_count),
            "attempts_created": attempts_created,
            "success_count": None if success_count is None else int(success_count),
            "attempt_status_counts": status_counts,
            "initialization_semantics": initialization_semantics,
            "initialization_semantics_evidence": initialization_semantics_evidence,
            "initialization_semantics_status": initialization_semantics_status,
            "generation_status": generation_status,
            "status": status,
            "reason": reason,
            "dataset_root": None if root is None else root.as_posix(),
            "native_checkpoint_path": None if checkpoint is None else checkpoint.as_posix(),
            "native_checkpoint_exists": bool(checkpoint and checkpoint.is_file()),
            "source_11d": source_11d,
            "source_7d_spec_path": entry["source_7d_spec_path"],
            "source_7d_role": entry["source_7d_role"],
            "source_7d_draw_index": entry["source_7d_draw_index"],
        })
    statuses = _counts_by_status(records)
    known_counts = [record["actual_attempt_count"] for record in records]
    complete_counts = all(value is not None for value in known_counts)
    compatible = all(
        record["status"] in {"completed", "completed_with_failures"}
        for record in records
    )
    return {
        "schema_version": 1,
        "status": "pool_metadata_compatible" if compatible else "inputs_incomplete",
        "expected_initialization_semantics": config["expected_initialization_semantics"],
        "initialization_semantics_compatible": compatible,
        "training_performed": False,
        "model_loaded": False,
        "native_state_deserialized": False,
        "expected_endpoint_count": len(records),
        "expected_attempt_count_per_endpoint": expected_attempts,
        "expected_attempt_count_total": len(records) * expected_attempts,
        "actual_attempt_count_total": (
            sum(int(value) for value in known_counts) if complete_counts else None
        ),
        "known_attempt_count_sum": sum(int(value) for value in known_counts if value is not None),
        "actual_attempt_count_complete": complete_counts,
        "pool_status_counts": statuses,
        "attempts_by_group": _summarize_attempts_by_group(config, records),
        "cell_groups": dict(config["cell_groups"]),
        "pools": records,
        "attempts_are_not_fabricated": True,
    }


def _summarize_attempts_by_group(
    config: Mapping[str, Any], records: Sequence[Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    by_cell = {int(record["cell_id"]): record for record in records}
    result = {}
    expected_per_pool = int(config["scope"]["attempts_per_endpoint"])
    for group_name in ("train", "validation", "test"):
        cells = [int(cell_id) for cell_id in config["cell_groups"][group_name]]
        attempts = [by_cell[cell_id].get("actual_attempt_count") for cell_id in cells]
        successes = [by_cell[cell_id].get("success_count") for cell_id in cells]
        result[group_name] = {
            "cell_ids": cells,
            "expected_attempt_count": len(cells) * expected_per_pool,
            "known_attempt_count_sum": sum(int(value) for value in attempts if value is not None),
            "actual_attempt_count_complete": all(value is not None for value in attempts),
            "actual_attempt_count": (
                sum(int(value) for value in attempts) if all(value is not None for value in attempts) else None
            ),
            "known_success_count_sum": sum(int(value) for value in successes if value is not None),
            "success_count_complete": all(value is not None for value in successes),
            "success_count": (
                sum(int(value) for value in successes) if all(value is not None for value in successes) else None
            ),
        }
    return result


def prepare_shared_inputs(
    config: Mapping[str, Any],
    *,
    dataset_roots: Mapping[int, str | Path],
    checkpoint_paths: Mapping[int, str | Path],
    pool_statuses: Mapping[int, str] | None = None,
    pool_reasons: Mapping[int, str] | None = None,
    data_root: str | Path = "data",
) -> dict[str, Any]:
    """Validate all pools, fit only the training-cell scaler, and compose 388D matrices."""
    preflight = summarize_shared_pool_status(
        config,
        dataset_roots=dataset_roots,
        checkpoint_paths=checkpoint_paths,
        pool_statuses=pool_statuses,
        pool_reasons=pool_reasons,
    )
    if preflight["status"] != "pool_metadata_compatible":
        return {"status": "inputs_incomplete", "report": preflight}
    entries = {int(item["cell_id"]): item for item in config["cell_endpoints"]}
    groups = config["cell_groups"]
    expected_attempts = int(config["scope"]["attempts_per_endpoint"])
    seed_base = int(config["scope"]["candidate_seed_base"])
    data_root = _resolve_project_path(data_root)
    pool_statuses = {} if pool_statuses is None else dict(pool_statuses)
    pool_reasons = {} if pool_reasons is None else dict(pool_reasons)
    configured_cells = set(entries)
    if set(pool_statuses) - configured_cells or set(pool_reasons) - configured_cells:
        raise ValueError("pool status inputs name cells outside the frozen cohort")
    allowed_statuses = {
        "running", "failed", "cancelled", "unknown", "not_attempted", "configuration_error"
    }
    invalid_statuses = {status for status in pool_statuses.values() if status not in allowed_statuses}
    if invalid_statuses:
        raise ValueError(f"unsupported explicit pool statuses: {sorted(invalid_statuses)}")
    start_11d = {
        int(entry["cell_id"]): _read_start_11d_source(config, entry)
        for entry in config["cell_endpoints"]
    }
    pools = {}
    records = []
    for cell_id, entry in entries.items():
        declared_status = pool_statuses.get(cell_id)
        if declared_status in {
            "running", "failed", "cancelled", "unknown", "not_attempted", "configuration_error"
        }:
            root = Path(dataset_roots[cell_id]) if cell_id in dataset_roots else None
            marker_info = {}
            if root is not None and (root / "not_attempted.json").is_file():
                marker_info = _read_json(root / "not_attempted.json")
            pool = {
                "cell_id": cell_id,
                "group": entry["group"],
                "status": declared_status,
                "expected_attempt_count": expected_attempts,
                "actual_attempt_count": _marker_attempt_count(marker_info) if marker_info else None,
                "success_count": marker_info.get("success_count"),
                "reason": pool_reasons.get(cell_id, marker_info.get("reason")),
                "dataset_root": None if root is None else root.as_posix(),
                "native_checkpoint_path": (
                    None if cell_id not in checkpoint_paths else Path(checkpoint_paths[cell_id]).as_posix()
                ),
                "source_11d": start_11d[cell_id],
            }
            pools[cell_id] = pool
            records.append(pool)
            continue
        if cell_id not in dataset_roots:
            pool = {
                "cell_id": cell_id, "group": entry["group"], "status": "unknown",
                "expected_attempt_count": expected_attempts, "actual_attempt_count": None,
                "success_count": None,
                "reason": "no dataset root was supplied; attempt state is unknown",
                "source_11d": start_11d[cell_id],
            }
        else:
            root = Path(dataset_roots[cell_id])
            checkpoint = Path(checkpoint_paths[cell_id]) if cell_id in checkpoint_paths else None
            try:
                pool = _load_ready_pool(
                    cell_id, entry, root, checkpoint, expected_attempts=expected_attempts,
                    seed_base=seed_base, initial_11d=start_11d[cell_id], data_root=data_root,
                    expected_initialization_semantics=config["expected_initialization_semantics"],
                )
            except Exception as exc:
                pool = {
                    "cell_id": cell_id, "group": entry["group"], "status": "configuration_error",
                    "expected_attempt_count": expected_attempts,
                    "actual_attempt_count": None, "reason": str(exc),
                    "dataset_root": root.as_posix(),
                    "native_checkpoint_path": None if checkpoint is None else checkpoint.as_posix(),
                    "source_11d": start_11d[cell_id],
                }
        pools[cell_id] = pool
        records.append({key: value for key, value in pool.items() if key not in {
            "dataset", "native_context", "native_condition"
        }})

    ready = all(pool.get("status") in ("completed", "completed_with_failures") for pool in pools.values())
    known_attempt_counts = [pool.get("actual_attempt_count") for pool in pools.values()]
    attempts_fully_reported = all(value is not None for value in known_attempt_counts)
    status_counts = _counts_by_status([
        {"status": pool.get("status", "unknown")} for pool in pools.values()
    ])
    attempts_by_group = {}
    for group_name, group_cells in groups.items():
        if group_name not in {"train", "validation", "test"}:
            continue
        attempts_by_group[group_name] = {
            "expected_attempt_count": len(group_cells) * expected_attempts,
            "known_attempt_count_sum": sum(
                int(pools[int(cell_id)].get("actual_attempt_count") or 0)
                for cell_id in group_cells
            ),
            "actual_attempt_count_complete": all(
                pools[int(cell_id)].get("actual_attempt_count") is not None
                for cell_id in group_cells
            ),
            "known_success_count_sum": sum(
                int(pools[int(cell_id)].get("success_count") or 0)
                for cell_id in group_cells
                if pools[int(cell_id)].get("success_count") is not None
            ),
            "success_count_complete": all(
                pools[int(cell_id)].get("success_count") is not None
                for cell_id in group_cells
            ),
        }
        if attempts_by_group[group_name]["actual_attempt_count_complete"]:
            attempts_by_group[group_name]["actual_attempt_count"] = attempts_by_group[group_name]["known_attempt_count_sum"]
        else:
            attempts_by_group[group_name]["actual_attempt_count"] = None
        attempts_by_group[group_name]["success_count"] = (
            attempts_by_group[group_name]["known_success_count_sum"]
            if attempts_by_group[group_name]["success_count_complete"]
            else None
        )

    report = {
        "status": "inputs_ready" if ready else "inputs_incomplete",
        "expected_endpoint_count": len(entries),
        "expected_attempt_count_per_endpoint": expected_attempts,
        "expected_attempt_count_total": len(entries) * expected_attempts,
        "actual_attempt_count_total": (
            sum(int(value) for value in known_attempt_counts) if attempts_fully_reported else None
        ),
        "known_attempt_count_sum": sum(int(value) for value in known_attempt_counts if value is not None),
        "actual_attempt_count_complete": attempts_fully_reported,
        "pool_status_counts": status_counts,
        "pool_records": records,
        "attempts_by_group": attempts_by_group,
        "cell_groups": dict(groups),
        "train_cell_ids": list(groups["train"]),
        "validation_cell_ids": list(groups["validation"]),
        "test_cell_ids": list(groups["test"]),
        "training_updates": int(config["training"]["updates"]),
        "training_cell_scaler_fitted": False,
    }
    if not ready:
        return {"status": "inputs_incomplete", "report": report, "pools": pools}
    if any(int(pools[cell_id]["success_count"]) < 1 for cell_id in entries):
        report.update({
            "status": "inputs_incomplete",
            "zero_success_cells": [
                cell_id for cell_id in entries if int(pools[cell_id]["success_count"]) < 1
            ],
            "condition_error": "every configured group cell must contribute at least one successful row; no cell is dropped",
        })
        return {"status": "inputs_incomplete", "report": report, "pools": pools}

    train_cell_ids = tuple(int(value) for value in groups["train"])
    prior_config = _read_json(_resolve_project_path(config["source_contracts"]["prior"]))
    parameter_names = tuple(item["name"] for item in prior_config["prior"]["parameters"])
    from calibration.sbi_0p1c_prior import domain_diagnostics

    for cell_id, pool in pools.items():
        dataset = pool["dataset"]
        if tuple(dataset.parameter_names) != parameter_names:
            raise SharedEndpointInputError(f"cell {cell_id} 11D coordinate axis differs from p_phys")
        domain = domain_diagnostics(dataset.sampling_coordinates, prior_config)
        if not domain["valid"].all():
            raise SharedEndpointInputError(f"cell {cell_id} successful candidates leave the registered p_phys domain")
    train_conditions = [pools[cell_id]["native_condition"] for cell_id in train_cell_ids]
    try:
        scaler = fit_endpoint_condition_scaler(
            train_conditions, training_cell_ids=train_cell_ids
        )
        scaled_conditions = {
            cell_id: scaler.transform(pool["native_condition"])
            for cell_id, pool in pools.items()
        }
    except EndpointConditionUnsupported as exc:
        report.update({"status": "condition_schema_unsupported", "condition_error": str(exc)})
        return {"status": "condition_schema_unsupported", "report": report, "pools": pools}

    group_inputs = {}
    row_mapping = []
    global_row_id = 0
    for group_name in ("train", "validation", "test"):
        theta_parts, x_parts, mapping, query_inputs = [], [], [], {}
        group_row_id = 0
        for cell_id in groups[group_name]:
            cell_id = int(cell_id)
            dataset = pools[cell_id]["dataset"]
            theta = np.asarray(dataset.sampling_coordinates, dtype=np.float32)
            qv = np.ascontiguousarray(dataset.observations.reshape(-1, QV_OBSERVATION_DIM), dtype=np.float32)
            native = np.repeat(scaled_conditions[cell_id][None, :], len(theta), axis=0)
            x = np.ascontiguousarray(np.concatenate((qv, native), axis=1), dtype=np.float32)
            if x.shape != (len(theta), EXPECTED_INPUT_DIMENSION):
                raise SharedEndpointInputError(f"cell {cell_id} did not assemble the fixed 388D input")
            theta_parts.append(theta)
            x_parts.append(x)
            for row, candidate_id in enumerate(np.asarray(dataset.candidate_ids, dtype=np.int64)):
                item = {
                    "group": group_name,
                    "cell_id": cell_id,
                    "pool_candidate_id": int(candidate_id),
                    "pool_row": int(row),
                    "group_row_id": group_row_id,
                    "composite_row_id": global_row_id,
                }
                mapping.append(item)
                row_mapping.append(item)
                group_row_id += 1
                global_row_id += 1
            query_qv = np.asarray(dataset.measured_condition_qv, dtype=np.float32).reshape(200)
            query_inputs[cell_id] = np.ascontiguousarray(
                np.concatenate((query_qv, scaled_conditions[cell_id])).astype(np.float32)
            )
        group_inputs[group_name] = {
            "theta": np.concatenate(theta_parts, axis=0),
            "x": np.concatenate(x_parts, axis=0),
            "row_mapping": mapping,
            "query_inputs": query_inputs,
        }

    scaler_payload = scaler.to_dict()
    report.update({
        "status": "inputs_ready",
        "success_count_by_group": {
            group: int(group_inputs[group]["theta"].shape[0])
            for group in ("train", "validation", "test")
        },
        "condition_dimension": int(scaler_payload["condition_dimension"]),
        "network_input_dimension": EXPECTED_INPUT_DIMENSION,
        "condition_scaler_training_cell_ids": list(scaler_payload["training_cell_ids"]),
        "condition_scaler_fit_on_candidate_rows": False,
        "validation_test_rows_used_to_fit_scaler": False,
        "source_arrays_copied_to_composite_artifact": False,
    })
    return {
        "status": "inputs_ready",
        "report": report,
        "pools": pools,
        "groups": group_inputs,
        "scaler": scaler,
        "scaler_payload": scaler_payload,
        "row_mapping": row_mapping,
    }


def build_shared_estimator_spec(
    recipe_flow: Mapping[str, Any], prior_config: Mapping[str, Any], scaler_payload: Mapping[str, Any]
) -> dict[str, Any]:
    from calibration.joule_mj1_endpoint_sbi_train import build_endpoint_estimator_spec

    names = tuple(scaler_payload["field_names"])
    units = tuple(scaler_payload["field_units"])
    blocks = tuple(scaler_payload["blocks"])
    spec = build_endpoint_estimator_spec(
        recipe_flow,
        prior_config=prior_config,
        condition_dim=EXPECTED_CONDITION_DIMENSION,
        condition_feature_names=names,
        condition_feature_units=units,
        condition_blocks=blocks,
        condition_schema=FULL_NATIVE_CONDITION_SCHEMA,
    )
    spec["condition_scaler"] = dict(scaler_payload)
    spec["condition_layout_signature"] = scaler_payload["layout_signature"]
    spec["condition_input_transform"] = "train-cell equal-weight mean/std; only appended native block"
    spec["input_assembly"] = "registered 200D Q-V followed by frozen scaled full-native 188D"
    return spec


def _exact_update_batches(loader: Iterable[Any], updates: int):
    """Yield exactly N minibatches while cycling through shuffled full-pass loaders."""
    if updates < 1:
        raise ValueError("updates must be positive")
    iterator = iter(loader)
    for _ in range(updates):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            try:
                batch = next(iterator)
            except StopIteration as exc:
                raise ValueError("training loader has no full minibatch") from exc
        yield batch


class _SingleBatchLoader:
    """Wrap one minibatch with the ``len``/``iter``/``batch_size`` contract of a DataLoader."""

    def __init__(self, batch: Any, batch_size: int) -> None:
        self._batch = batch
        self.batch_size = int(batch_size)

    def __len__(self) -> int:
        return 1

    def __iter__(self):
        return iter((self._batch,))


def _run_exact_update_loop(
    inference: Any,
    loader: Iterable[Any],
    *,
    updates: int,
    clip_max_norm: float,
    loss_args: Any,
    training_example_count: int,
) -> tuple[list[float], dict[str, int]]:
    """Run exactly one ``_train_epoch`` call per optimizer minibatch."""
    if training_example_count < 1:
        raise ValueError("training_example_count must be positive")
    batches_per_pass = len(loader)  # type: ignore[arg-type]
    if batches_per_pass < 1:
        raise ValueError("training loader has no full minibatch")
    actual_batch_size = int(loader.batch_size)  # type: ignore[attr-defined]
    losses: list[float] = []
    for batch in _exact_update_batches(loader, updates):
        inference._neural_net.train()
        loss = float(
            inference._train_epoch(
                _SingleBatchLoader(batch, actual_batch_size),
                clip_max_norm,
                loss_args,
            )
        )
        if not math.isfinite(loss):
            raise ValueError("shared NPE-C update produced a nonfinite loss")
        losses.append(loss)
    inference._neural_net.eval()
    full_passes, partial_batches = divmod(len(losses), batches_per_pass)
    return losses, {
        "updates_planned": int(updates),
        "updates_completed": len(losses),
        "optimizer_steps": len(losses),
        "training_example_count": int(training_example_count),
        "actual_batch_size": actual_batch_size,
        "steps_per_full_data_pass": int(batches_per_pass),
        "full_data_passes_completed": int(full_passes),
        "partial_pass_batches": int(partial_batches),
        "rows_dropped_per_full_pass": int(training_example_count - batches_per_pass * actual_batch_size),
        "rows_presented_total": int(len(losses) * actual_batch_size),
    }


def train_shared_flow_updates(
    spec: Mapping[str, Any],
    prior: Any,
    theta: np.ndarray,
    x: np.ndarray,
    *,
    training_recipe: Mapping[str, Any],
    updates: int,
    seed: int,
    device: str = "cpu",
) -> tuple[Any, list[float], dict[str, Any]]:
    """Use registered NPE_C round-0 updates, stopping after exactly ``updates`` batches."""
    import torch
    from sbi.inference import NPE_C
    from sbi.inference.trainers._contracts import LossArgsNPE
    from calibration.joule_mj1_endpoint_sbi_training import build_endpoint_network_builder
    from calibration.sbi_0p1c_training import _all_rows_loader, _noop_tracker

    if device != "cpu":
        raise ValueError("the shared model run uses the registered CPU execution choice")
    theta = np.asarray(theta, dtype=np.float32)
    x = np.asarray(x, dtype=np.float32)
    if theta.ndim != 2 or theta.shape[1] != 11 or x.shape != (len(theta), EXPECTED_INPUT_DIMENSION):
        raise ValueError("shared training inputs must be matching (N,11) and (N,388) arrays")
    if not np.isfinite(theta).all() or not np.isfinite(x).all():
        raise ValueError("shared training inputs must be finite")
    if updates < 1 or seed < 0:
        raise ValueError("updates and seed must be positive/non-negative")
    batch_size = int(training_recipe["training_batch_size"])
    learning_rate = float(training_recipe["learning_rate"])
    clip_max_norm = float(training_recipe["clip_max_norm"])
    torch.manual_seed(seed)
    if torch.initial_seed() != seed:
        raise RuntimeError("the global torch seed did not take")
    theta_tensor = torch.as_tensor(np.ascontiguousarray(theta), dtype=torch.float32)
    x_tensor = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)
    builder = build_endpoint_network_builder(spec)
    inference = NPE_C(
        prior=prior,
        density_estimator=builder,
        device=device,
        logging_level="WARNING",
        tracker=_noop_tracker(),
        show_progress_bars=False,
    )
    inference._neural_net = builder(theta_tensor, x_tensor).to(device)
    inference._round = 0
    inference.optimizer = torch.optim.Adam(
        list(inference._neural_net.parameters()), lr=learning_rate
    )
    loader = _all_rows_loader(theta_tensor, x_tensor, batch_size)
    loss_args = LossArgsNPE(
        proposal=inference._prior,
        calibration_kernel=lambda values: torch.ones([len(values)], device=inference._device),
        force_first_round_loss=False,
    )
    losses, update_stats = _run_exact_update_loop(
        inference,
        loader,
        updates=updates,
        clip_max_norm=clip_max_norm,
        loss_args=loss_args,
        training_example_count=len(theta),
    )
    return inference._neural_net, losses, {
        **update_stats,
        "training_batch_size": int(training_recipe["training_batch_size"]),
        "last_update_loss": losses[-1],
        "seed": int(seed),
        "device": device,
        "loss": "registered round-0 SNPE-C conditional NLL",
    }


def _evaluate_shared_group(
    posterior: Any,
    group_name: str,
    group_inputs: Mapping[str, Any],
    *,
    prior_nll: float,
    shuffle_seed: int,
    row_mapping: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    from calibration.joule_mj1_endpoint_sbi_evaluation import (
        _nll_summary,
        pairwise_negative_log_density,
        shuffled_condition_pairs,
    )

    theta = np.asarray(group_inputs["theta"], dtype=np.float32)
    x = np.asarray(group_inputs["x"], dtype=np.float32)
    rows = np.arange(len(theta), dtype=np.int64)
    paired = pairwise_negative_log_density(
        posterior,
        theta=theta,
        observations=x,
        candidate_ids=rows,
    )
    shuffled_ids, shuffled_x = shuffled_condition_pairs(theta, x, rows, seed=shuffle_seed)
    shuffled = pairwise_negative_log_density(
        posterior,
        theta=theta,
        observations=shuffled_x,
        candidate_ids=rows,
        condition_candidate_ids=shuffled_ids,
    )
    cell_by_row = {
        int(item["group_row_id"]): int(item["cell_id"])
        for item in row_mapping
        if item["group"] == group_name
    }
    by_cell = {}
    for cell_id in sorted(set(cell_by_row.values())):
        selected = {row_id for row_id, owner in cell_by_row.items() if owner == cell_id}
        by_cell[str(cell_id)] = {
            "pairwise_nll": _nll_summary(
                [item for item in paired if item["candidate_id"] in selected]
            ),
            "condition_shuffled_nll": _nll_summary(
                [item for item in shuffled if item["candidate_id"] in selected]
            ),
        }
    return {
        "count": len(theta),
        "pairwise_nll": _nll_summary(paired),
        "condition_shuffled_baseline": {
            "seed": int(shuffle_seed),
            **_nll_summary(shuffled),
        },
        "prior_only_baseline": {
            "mean_negative_log_density": float(prior_nll),
            "count": len(theta),
            "note": "registered p_phys baseline; not conditioned on solver success",
        },
        "by_cell": by_cell,
    }


def _serialize_pool_index(prepared: Mapping[str, Any]) -> dict[str, Any]:
    report = dict(prepared["report"])
    return {
        "schema_version": 1,
        "status": report["status"],
        "expected_attempt_count_total": report["expected_attempt_count_total"],
        "actual_attempt_count_total": report["actual_attempt_count_total"],
        "known_attempt_count_sum": report["known_attempt_count_sum"],
        "cell_groups": report["cell_groups"],
        "pool_records": report["pool_records"],
        "row_mapping": prepared.get("row_mapping"),
        "source_arrays_copied": False,
    }


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{path.name}.pending")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def train_and_evaluate_shared(
    prepared: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    config_path: str | Path,
    model_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    diagnostic_seed: int | None = None,
    diagnostic_samples: int | None = None,
    max_sampling_time_s: float = 600.0,
) -> dict[str, Any]:
    """Train the frozen shared model once, evaluate frozen val/test groups, and publish artifacts."""
    import torch
    from sbi.inference.posteriors.direct_posterior import DirectPosterior

    from calibration.joule_mj1_endpoint_sbi_train import (
        EndpointSbiPosterior,
        build_endpoint_estimator_spec,
        load_registered_training_recipe,
    )
    from calibration.sbi_0p1c_observation import load_config as load_prior_config
    from calibration.sbi_0p1c_posterior import build_prior
    from calibration.joule_mj1_endpoint_sbi_evaluation import (
        estimate_raw_prior_domain,
        raw_posterior_domain_report,
    )

    if prepared.get("status") != "inputs_ready":
        raise ValueError("shared training requires all 12 complete endpoint pools and contexts")
    expected_semantics = config["expected_initialization_semantics"]
    if any(
        record.get("initialization_semantics") != expected_semantics
        for record in prepared["report"].get("pool_records", ())
    ):
        raise ValueError("shared training inputs do not all report the registered initialization semantics")
    if model_dir is None:
        model_dir = _resolve_project_path(config["model_artifact_root"])
    else:
        model_dir = Path(model_dir).expanduser().resolve()
    if output_dir is None:
        output_dir = _resolve_project_path(config["results_root"])
    else:
        output_dir = Path(output_dir).expanduser().resolve()
    model_dir, output_dir = Path(model_dir), Path(output_dir)
    if model_dir.exists() or output_dir.exists():
        raise FileExistsError(f"refusing existing shared model/results path: {model_dir}, {output_dir}")

    recipe_path = _resolve_project_path(config["source_contracts"]["training_recipe"])
    prior_path = _resolve_project_path(config["source_contracts"]["prior"])
    recipe = load_registered_training_recipe(recipe_path)
    prior_config = load_prior_config(prior_path)
    recipe_training = dict(recipe["training"])
    training_config = config["training"]
    updates = int(training_config["updates"])
    seed = int(training_config["seed"])
    device = str(training_config["device"])
    if updates != 2000 or seed != 0 or device != "cpu":
        raise ValueError("shared training config must retain the confirmed 2000-update/seed-0/CPU choice")

    scaler = prepared["scaler"]
    scaler_payload = dict(prepared["scaler_payload"])
    spec = build_endpoint_estimator_spec(
        recipe["flow"],
        prior_config=prior_config,
        condition_dim=EXPECTED_CONDITION_DIMENSION,
        condition_feature_names=scaler.field_names,
        condition_feature_units=scaler.field_units,
        condition_blocks=scaler_payload["blocks"],
        condition_schema=FULL_NATIVE_CONDITION_SCHEMA,
    )
    spec["condition_scaler"] = scaler_payload
    spec["condition_layout_signature"] = scaler_payload["layout_signature"]
    spec["condition_input_transform"] = "training-cell equal-weight mean/std; QV block unchanged"
    spec["input_assembly"] = "registered QV200 followed by standardized full-native condition188"
    if spec.get("observation_dim") != EXPECTED_INPUT_DIMENSION:
        raise ValueError("shared estimator must preserve the 388D QV plus full-native layout")

    prior = build_prior(prior_config, device)
    train_inputs = prepared["groups"]["train"]
    network, update_losses, update_stats = train_shared_flow_updates(
        spec,
        prior,
        train_inputs["theta"],
        train_inputs["x"],
        training_recipe=recipe_training,
        updates=updates,
        seed=seed,
        device=device,
    )
    direct = DirectPosterior(
        posterior_estimator=network,
        prior=build_prior(prior_config, device),
    )
    posterior = EndpointSbiPosterior(
        direct,
        prior_config,
        device=device,
        observation_dim=EXPECTED_INPUT_DIMENSION,
    )

    validation_recipe = recipe.get("validation", {})
    if diagnostic_seed is None:
        diagnostic_seed = int(validation_recipe.get("seed", seed))
    if diagnostic_samples is None:
        diagnostic_samples = int(validation_recipe.get("num_samples", 1000))
    author_prior = json.loads(
        _resolve_project_path("configs/internal/sbi_0p1c.json").read_text(encoding="utf-8")
    )
    prior_report = estimate_raw_prior_domain(
        author_prior, prior_config, sample_count=1000, seed=int(diagnostic_seed)
    )
    group_evaluations = {}
    for offset, group_name in enumerate(("train", "validation", "test")):
        group_evaluations[group_name] = _evaluate_shared_group(
            posterior,
            group_name,
            prepared["groups"][group_name],
            prior_nll=prior_report["prior_only_negative_log_density"],
            shuffle_seed=int(diagnostic_seed) + offset + 1,
            row_mapping=prepared["row_mapping"],
        )

    query_domain = {}
    for group_name in ("validation", "test"):
        query_domain[group_name] = {}
        for cell_id, query_x in prepared["groups"][group_name]["query_inputs"].items():
            query_domain[group_name][str(cell_id)] = raw_posterior_domain_report(
                posterior,
                query_x,
                author_config=author_prior,
                registered_config=prior_config,
                count=int(diagnostic_samples),
                seed=int(diagnostic_seed) + 100 + int(cell_id),
                max_time_s=max_sampling_time_s,
            )

    train_report = {
        "schema_version": 1,
        "experiment": config["experiment"],
        "status": "shared_endpoint_training_complete",
        "dataset_role": "Joule-adapted synthetic endpoint forwards",
        "config_path": Path(config_path).as_posix(),
        "training_recipe_path": recipe_path.as_posix(),
        "prior_config_path": prior_path.as_posix(),
        "model_dir": model_dir.as_posix(),
        "updates": update_stats,
        "training_example_count": int(len(train_inputs["theta"])),
        "success_count_by_group": prepared["report"]["success_count_by_group"],
        "attempt_count_by_group": prepared["report"]["attempts_by_group"],
        "update_loss_count": len(update_losses),
        "first_update_loss": float(update_losses[0]),
        "last_update_loss": float(update_losses[-1]),
        "parameter_truth_available": False,
        "synthetic_generating_coordinates_available": True,
        "scientific_acceptance": False,
        "verdict_emitted": False,
        "training_method_note": (
            "Round-0 NPE_C._train_epoch loss and Adam update are unchanged; each update consumes one "
            "minibatch from the registered shuffled/drop_last loader, stopping at exactly 2000 updates."
        ),
    }
    evaluation_report = {
        "schema_version": 1,
        "experiment": config["experiment"],
        "status": "shared_endpoint_group_evaluation_complete",
        "model_selection_frozen": True,
        "validation_test_used_for_model_selection": False,
        "parameter_truth_available": False,
        "synthetic_generating_coordinates_available": True,
        "scientific_acceptance": False,
        "verdict_emitted": False,
        "prior_domain": prior_report,
        "group_evaluations": group_evaluations,
        "raw_posterior_domain_by_query_cell": query_domain,
        "limitations": [
            "Each theta/QV pair is a synthetic successful forward; all failed attempts remain in the pool denominators.",
            "The split is by whole cell; per-cell NLL remains success-conditioned and descriptive.",
            "The 188D input is the declared full-native differential state plus fixed context blocks; candidate 7D role and cell/group identity remain metadata, not added continuous input.",
            "The real measured QV query source flags remain unverified; this report does not establish parameter truth or calibrated real-cell intervals.",
            "TARP is unsupported for the region-masked physical posterior; no SBC/coverage verdict or threshold is emitted.",
        ],
    }
    return _publish_shared_run(
        model_dir=model_dir,
        output_dir=output_dir,
        network=network,
        estimator_spec=spec,
        training_report=train_report,
        evaluation_report=evaluation_report,
        input_index=_serialize_pool_index(prepared),
        update_losses=update_losses,
    )


def _publish_shared_run(
    *, model_dir: Path, output_dir: Path, network: Any, estimator_spec: dict[str, Any],
    training_report: dict[str, Any], evaluation_report: dict[str, Any], input_index: dict[str, Any],
    update_losses: Sequence[float],
) -> dict[str, Any]:
    import torch

    if model_dir.exists() or output_dir.exists():
        raise FileExistsError(f"refusing existing shared output: {model_dir}, {output_dir}")
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{model_dir.name}_staging_", dir=model_dir.parent) as model_tmp:
        with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}_staging_", dir=output_dir.parent) as result_tmp:
            model_stage = Path(model_tmp)
            result_stage = Path(result_tmp)
            with (model_stage / "estimator.pt").open("wb") as stream:
                torch.save(network.state_dict(), stream)
                stream.flush()
                os.fsync(stream.fileno())
            _write_json(model_stage / "estimator_spec.json", estimator_spec)
            (model_stage / "README.md").write_text(
                "# Shared full-native endpoint SBI model\n\n"
                "This 11D NSF consumes the registered 200D Q-V block followed by the "
                "train-cell-scaled 188D native endpoint condition. The 188D field names, "
                "units, layout and frozen scaler are in `estimator_spec.json`. The weights "
                "are from one 2000-optimizer-update round-0 SNPE-C run; no test rows were "
                "used for training or model selection.\n",
                encoding="utf-8",
            )
            _write_json(result_stage / "shared_input_index.json", input_index)
            _write_json(result_stage / "training_report.json", training_report)
            _write_json(result_stage / "evaluation_report.json", evaluation_report)
            (result_stage / "README.md").write_text(
                "# Shared endpoint SBI run\n\n"
                "This result records a cell-grouped 2000-update shared full-native endpoint model. "
                "`shared_input_index.json` contains only source pool/checkpoint paths, group labels, "
                "attempt counts and pool-local row mappings; source arrays remain in their per-cell roots. "
                "Validation/test scores are descriptive and do not emit a scientific acceptance verdict.\n",
                encoding="utf-8",
            )
            if model_dir.exists() or output_dir.exists():
                raise FileExistsError(f"refusing existing shared output: {model_dir}, {output_dir}")
            model_stage.rename(model_dir)
            result_stage.rename(output_dir)
    return {
        "status": "shared_endpoint_training_and_evaluation_complete",
        "model_dir": model_dir.as_posix(),
        "results_dir": output_dir.as_posix(),
        "updates": len(update_losses),
    }
