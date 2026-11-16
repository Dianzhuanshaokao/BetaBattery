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

from identification_11d.endpoint_condition import (
    CONDITION_SCHEMA_VERSION,
    DEFAULT_NEAR_CONSTANT_STD_THRESHOLD,
    EXPECTED_CONDITION_DIMENSION,
    EndpointConditionProjector,
    EndpointConditionScaler,
    EndpointConditionUnsupported,
    EndpointNativeCondition,
    extract_endpoint_native_condition,
    fit_endpoint_condition_projector,
    fit_endpoint_condition_scaler,
)
from identification_11d.endpoint_dataset import load_endpoint_sbi_dataset
from identification_11d.endpoint_training import (
    FULL_NATIVE_CONDITION_SCHEMA,
    PROJECTED_NATIVE_CONDITION_SCHEMA,
    QV_OBSERVATION_DIM,
)
from mscc_simulation.endpoint_state import (
    NativeEndpointContext,
    load_endpoint_checkpoint,
)


EXPECTED_INPUT_DIMENSION = QV_OBSERVATION_DIM + EXPECTED_CONDITION_DIMENSION
EXPECTED_SOURCE_PHASE = "rpt200_full_charge_after_soc_pulses"
EXPECTED_INITIALIZATION_SEMANTICS = "accepted_handoff_then_particle_projection"
EXPERIMENT_FULL_NATIVE = "SBI_endpoint_shared_full_native"
EXPERIMENT_ABLATION = "SBI_endpoint_shared_ablation"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MULTI_RPT_MODEL_DIR = (PROJECT_ROOT / "model/11D/endpoint_sbi_multi_rpt_deepened").resolve()
DEFAULT_DEEPENED_MODEL_DIR = (PROJECT_ROOT / "model/11D/endpoint_sbi_deepened").resolve()
DEFAULT_SNAPSHOT_11D_MODEL_DIR = (PROJECT_ROOT / "model/11D/SBI_0.1C").resolve()
FROZEN_SHARED_MODEL_DIR = DEFAULT_MULTI_RPT_MODEL_DIR
FROZEN_SHARED_RESULTS_DIR = (PROJECT_ROOT / "results/MSCC").resolve()


class SharedEndpointInputError(ValueError):
    """One pool or context cannot enter the frozen 12-cell shared model."""


def _is_multi_rpt_config(config: Mapping[str, Any]) -> bool:
    scope = config.get("scope")
    if isinstance(scope, Mapping) and "target_rpt_cycles" in scope:
        return True
    return any(
        isinstance(entry, Mapping)
        and ("target_rpt_cycle" in entry or "source_rpt_cycle" in entry)
        for entry in config.get("cell_endpoints", ())
    )


def _entry_rpt_cycles(config: Mapping[str, Any], entry: Mapping[str, Any]) -> tuple[int, int]:
    scope = config.get("scope") if isinstance(config.get("scope"), Mapping) else {}
    src = int(entry.get("source_rpt_cycle", scope.get("source_rpt_cycle", 100)))
    tgt = int(entry.get("target_rpt_cycle", scope.get("target_rpt_cycle", 200)))
    return src, tgt


def _endpoint_key(cell_id: int, rpt_cycle: int, *, multi_rpt: bool) -> int | tuple[int, int]:
    return (int(cell_id), int(rpt_cycle)) if multi_rpt else int(cell_id)


def _endpoint_seed(config: Mapping[str, Any], entry: Mapping[str, Any]) -> int:
    scope = config.get("scope") if isinstance(config.get("scope"), Mapping) else {}
    base = int(scope.get("candidate_seed_base", 1000))
    policy = str(scope.get("candidate_seed_policy", "1000 + cell_id"))
    _, tgt = _entry_rpt_cycles(config, entry)
    if policy == "1000 + cell_id + 100000 * (target_rpt_cycle // 100 - 2)":
        return base + int(entry["cell_id"]) + 100000 * (tgt // 100 - 2)
    return base + int(entry["cell_id"])


def _allowed_source_phases(config: Mapping[str, Any]) -> tuple[str, ...] | None:
    if not _is_multi_rpt_config(config):
        return None
    cycles = sorted({_entry_rpt_cycles(config, item)[1] for item in config.get("cell_endpoints", ())})
    return tuple(f"rpt{cycle}_full_charge_after_soc_pulses" for cycle in cycles)


def load_shared_config_dict(payload: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(payload)
    experiment = config.get("experiment")
    if experiment not in {EXPERIMENT_FULL_NATIVE, EXPERIMENT_ABLATION}:
        raise ValueError("not a registered shared endpoint config")
    if config.get("expected_initialization_semantics") != EXPECTED_INITIALIZATION_SEMANTICS:
        raise ValueError("shared config must describe accepted handoff then particle projection semantics")
    cells = config.get("cell_endpoints")
    if not isinstance(cells, list) or not cells:
        raise ValueError("shared config must declare endpoint cells")
    multi_rpt = _is_multi_rpt_config(config)
    if multi_rpt:
        endpoint_keys = [
            (int(entry["cell_id"]), _entry_rpt_cycles(config, entry)[1])
            for entry in cells
        ]
        if len(set(endpoint_keys)) != len(endpoint_keys):
            raise ValueError("shared config endpoint (cell_id, target_rpt_cycle) pairs must be unique")
        ids_set = {cell_id for cell_id, _ in endpoint_keys}
    else:
        ids = [int(entry["cell_id"]) for entry in cells]
        if len(set(ids)) != len(ids):
            raise ValueError("shared config endpoint cell IDs must be unique")
        ids_set = set(ids)
    groups = config.get("cell_groups", {})
    grouped = [
        int(cell)
        for group in ("train", "validation", "test")
        for cell in groups.get(group, [])
    ]
    if set(grouped) != ids_set or len(grouped) != len(ids_set):
        raise ValueError("shared endpoint groups must partition the declared cells")
    group_by_cell = {
        int(cell): group
        for group in ("train", "validation", "test")
        for cell in groups.get(group, [])
    }
    if any(group_by_cell.get(int(entry["cell_id"])) != entry.get("group") for entry in cells):
        raise ValueError("cell_endpoints group declarations differ from the frozen cell_groups")
    return config


def load_shared_config(path: str | Path) -> dict[str, Any]:
    return load_shared_config_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _condition_projection_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    raw = config.get("condition_projection")
    if raw is None:
        return {
            "explicit": False,
            "mode": "identity",
            "rank": None,
            "whiten": False,
            "near_constant_std_threshold": DEFAULT_NEAR_CONSTANT_STD_THRESHOLD,
        }
    if not isinstance(raw, Mapping):
        raise ValueError("condition_projection must be a mapping")
    mode = str(raw.get("mode", "identity"))
    if mode not in ("identity", "svd"):
        raise ValueError(f"unsupported condition_projection mode: {mode!r}")
    rank = raw.get("rank")
    if rank is not None and (isinstance(rank, bool) or not isinstance(rank, int) or rank < 1):
        raise ValueError("condition_projection.rank must be a positive integer or null")
    whiten = raw.get("whiten", False)
    if not isinstance(whiten, bool):
        raise ValueError("condition_projection.whiten must be a boolean")
    if whiten and mode != "svd":
        raise ValueError("condition_projection.whiten requires mode='svd'")
    threshold = float(raw.get("near_constant_std_threshold", DEFAULT_NEAR_CONSTANT_STD_THRESHOLD))
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError("near_constant_std_threshold must be finite and non-negative")
    return {
        "explicit": True,
        "mode": mode,
        "rank": None if rank is None else int(rank),
        "whiten": whiten,
        "near_constant_std_threshold": threshold,
    }


def parse_endpoint_key(text: str) -> int | tuple[int, int]:
    """Parse ``CELL_ID`` or ``CELL_ID@RPT`` endpoint selector strings."""
    if "@" in text:
        cell_text, rpt_text = text.split("@", 1)
        cell_id, rpt_cycle = int(cell_text), int(rpt_text)
        if cell_id < 1 or rpt_cycle < 1:
            raise ValueError(f"invalid endpoint selector {text!r}")
        return (cell_id, rpt_cycle)
    cell_id = int(text)
    if cell_id < 1:
        raise ValueError(f"invalid cell selector {text!r}")
    return cell_id


def parse_cell_paths(items: Sequence[str] | None, *, name: str) -> dict[int | tuple[int, int], Path]:
    """Parse repeated ``CELL_ID=PATH`` or ``CELL_ID@RPT=PATH`` arguments."""
    result: dict[int | tuple[int, int], Path] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"{name} entries must use CELL_ID=PATH or CELL_ID@RPT=PATH")
        cell_text, path_text = item.split("=", 1)
        key = parse_endpoint_key(cell_text)
        if not path_text or key in result:
            raise ValueError(f"invalid or duplicate {name} entry {item!r}")
        result[key] = Path(path_text)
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
    from mscc_simulation.wetted_domain_forward import extract_wetted_solid_lithium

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
    start_rpt, end_rpt = _entry_rpt_cycles(config, entry)
    matches = [
        item for item in index.get("intervals", [])
        if item.get("cell_id") == int(entry["cell_id"])
        and item.get("start_rpt_cycle") == start_rpt
        and item.get("end_rpt_cycle") == end_rpt
    ]
    if len(matches) != 1:
        raise SharedEndpointInputError(
            f"cell {entry['cell_id']} needs exactly one registered RPT{start_rpt}-to-{end_rpt} interval index row"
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
            f"cell {entry['cell_id']} RPT{start_rpt} 11D start source is unavailable or differs from config"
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
    summary: Mapping[str, Any],
    entry: Mapping[str, Any],
    expected_attempts: int,
    seed_base: int,
    *,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    prior = summary.get("prior_report")
    if config is not None:
        expected_seed = _endpoint_seed(config, entry)
    else:
        expected_seed = seed_base + int(entry["cell_id"])
    if summary.get("status") != "completed" or summary.get("sampling_mode") != "prior":
        raise SharedEndpointInputError("pool generation must complete in prior sampling mode")
    if summary.get("candidate_count_requested") != expected_attempts or summary.get(
        "candidate_count_generated"
    ) != expected_attempts:
        raise SharedEndpointInputError("pool summary does not match attempts_per_endpoint")
    if not isinstance(prior, Mapping) or prior.get("seed") != expected_seed:
        raise SharedEndpointInputError(
            f"cell {entry['cell_id']} prior seed must follow the configured endpoint seed policy"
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
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    target_rpt = _entry_rpt_cycles(config or {}, entry)[1]
    if not dataset_root.is_dir():
        return {
            "cell_id": cell_id, "rpt_cycle": target_rpt, "group": entry["group"], "status": "unknown",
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
    sampling = _check_sampling_summary(
        summary, entry, expected_attempts, seed_base, config=config
    )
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
    configured_cycle = target_rpt
    expected_phase = f"rpt{configured_cycle}_full_charge_after_soc_pulses"
    if context.cell_id != cell_id or context.rpt_cycle != configured_cycle:
        raise SharedEndpointInputError(
            f"cell {cell_id} native checkpoint identity is not RPT{configured_cycle}"
        )
    if context.source_phase != expected_phase or context.source_status != "pybamm_solution":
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

    from identification_11d.endpoint_dataset import CONDITION_FEATURE_NAMES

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
    allowed_phases = None if config is None else _allowed_source_phases(config)
    condition = (
        extract_endpoint_native_condition(context)
        if allowed_phases is None
        else extract_endpoint_native_condition(context, allowed_source_phases=allowed_phases)
    )
    if condition.dimension != EXPECTED_CONDITION_DIMENSION or condition.cell_id != cell_id:
        raise SharedEndpointInputError(f"cell {cell_id} condition differs from the full-native v1 schema")
    if condition.context_metadata.get("source_protocol_history") != entry["protocol_history"]:
        raise SharedEndpointInputError(f"cell {cell_id} protocol history differs from the cohort config")
    from identification_11d.endpoint_evaluation import load_query_provenance

    source_observation = (
        data_root / "LG_MJ1" / "observations" / f"cell_{cell_id}" / f"rpt_{configured_cycle}" / "observation_qv.npy"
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
        "rpt_cycle": configured_cycle,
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
    dataset_roots: Mapping[int | tuple[int, int], str | Path],
    checkpoint_paths: Mapping[int | tuple[int, int], str | Path],
    pool_statuses: Mapping[int | tuple[int, int], str] | None = None,
    pool_reasons: Mapping[int | tuple[int, int], str] | None = None,
) -> dict[str, Any]:
    """Report expected/observed pool states without loading native states or models."""
    multi_rpt = _is_multi_rpt_config(config)
    expected_attempts = int(config["scope"]["attempts_per_endpoint"])
    pool_statuses = {} if pool_statuses is None else dict(pool_statuses)
    pool_reasons = {} if pool_reasons is None else dict(pool_reasons)
    expected_keys = {
        _endpoint_key(int(entry["cell_id"]), _entry_rpt_cycles(config, entry)[1], multi_rpt=multi_rpt)
        for entry in config["cell_endpoints"]
    }
    if set(pool_statuses) - expected_keys or set(pool_reasons) - expected_keys:
        raise ValueError("pool status inputs name cells outside the frozen cohort")
    records = []
    for entry in config["cell_endpoints"]:
        cell_id = int(entry["cell_id"])
        _, target_rpt = _entry_rpt_cycles(config, entry)
        ep_key = _endpoint_key(cell_id, target_rpt, multi_rpt=multi_rpt)
        root = Path(dataset_roots[ep_key]) if ep_key in dataset_roots else None
        checkpoint = Path(checkpoint_paths[ep_key]) if ep_key in checkpoint_paths else None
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

        declared = pool_statuses.get(ep_key)
        actual_count = None
        success_count = None
        initialization_semantics = None
        initialization_semantics_evidence: dict[str, str] = {}
        initialization_semantics_status = "unknown"
        generation_status = declared or "unknown"
        attempts_created = None
        status = declared or "unknown"
        status_counts = None
        reason = pool_reasons.get(ep_key)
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
            "rpt_cycle": target_rpt,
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
    result = {}
    expected_per_pool = int(config["scope"]["attempts_per_endpoint"])
    for group_name in ("train", "validation", "test"):
        cells = [int(cell_id) for cell_id in config["cell_groups"][group_name]]
        group_records = [r for r in records if int(r["cell_id"]) in set(cells)]
        attempts = [record.get("actual_attempt_count") for record in group_records]
        successes = [record.get("success_count") for record in group_records]
        result[group_name] = {
            "cell_ids": cells,
            "expected_attempt_count": len(group_records) * expected_per_pool,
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
    dataset_roots: Mapping[int | tuple[int, int], str | Path],
    checkpoint_paths: Mapping[int | tuple[int, int], str | Path],
    pool_statuses: Mapping[int | tuple[int, int], str] | None = None,
    pool_reasons: Mapping[int | tuple[int, int], str] | None = None,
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
    multi_rpt = _is_multi_rpt_config(config)
    entries = {
        _endpoint_key(int(item["cell_id"]), _entry_rpt_cycles(config, item)[1], multi_rpt=multi_rpt): item
        for item in config["cell_endpoints"]
    }
    groups = config["cell_groups"]
    expected_attempts = int(config["scope"]["attempts_per_endpoint"])
    seed_base = int(config["scope"]["candidate_seed_base"])
    data_root = _resolve_project_path(data_root)
    pool_statuses = {} if pool_statuses is None else dict(pool_statuses)
    pool_reasons = {} if pool_reasons is None else dict(pool_reasons)
    configured_keys = set(entries)
    if set(pool_statuses) - configured_keys or set(pool_reasons) - configured_keys:
        raise ValueError("pool status inputs name cells outside the frozen cohort")
    allowed_statuses = {
        "running", "failed", "cancelled", "unknown", "not_attempted", "configuration_error"
    }
    invalid_statuses = {status for status in pool_statuses.values() if status not in allowed_statuses}
    if invalid_statuses:
        raise ValueError(f"unsupported explicit pool statuses: {sorted(invalid_statuses)}")
    start_11d = {
        ep_key: _read_start_11d_source(config, entry)
        for ep_key, entry in entries.items()
    }
    pools = {}
    records = []
    for ep_key, entry in entries.items():
        cell_id = int(entry["cell_id"])
        _, target_rpt = _entry_rpt_cycles(config, entry)
        declared_status = pool_statuses.get(ep_key)
        if declared_status in {
            "running", "failed", "cancelled", "unknown", "not_attempted", "configuration_error"
        }:
            root = Path(dataset_roots[ep_key]) if ep_key in dataset_roots else None
            marker_info = {}
            if root is not None and (root / "not_attempted.json").is_file():
                marker_info = _read_json(root / "not_attempted.json")
            pool = {
                "cell_id": cell_id,
                "rpt_cycle": target_rpt,
                "group": entry["group"],
                "status": declared_status,
                "expected_attempt_count": expected_attempts,
                "actual_attempt_count": _marker_attempt_count(marker_info) if marker_info else None,
                "success_count": marker_info.get("success_count"),
                "reason": pool_reasons.get(ep_key, marker_info.get("reason")),
                "dataset_root": None if root is None else root.as_posix(),
                "native_checkpoint_path": (
                    None if ep_key not in checkpoint_paths else Path(checkpoint_paths[ep_key]).as_posix()
                ),
                "source_11d": start_11d[ep_key],
            }
            pools[ep_key] = pool
            records.append(pool)
            continue
        if ep_key not in dataset_roots:
            pool = {
                "cell_id": cell_id, "rpt_cycle": target_rpt, "group": entry["group"], "status": "unknown",
                "expected_attempt_count": expected_attempts, "actual_attempt_count": None,
                "success_count": None,
                "reason": "no dataset root was supplied; attempt state is unknown",
                "source_11d": start_11d[ep_key],
            }
        else:
            root = Path(dataset_roots[ep_key])
            checkpoint = Path(checkpoint_paths[ep_key]) if ep_key in checkpoint_paths else None
            try:
                pool = _load_ready_pool(
                    cell_id, entry, root, checkpoint, expected_attempts=expected_attempts,
                    seed_base=seed_base, initial_11d=start_11d[ep_key], data_root=data_root,
                    expected_initialization_semantics=config["expected_initialization_semantics"],
                    config=config,
                )
            except Exception as exc:
                pool = {
                    "cell_id": cell_id, "rpt_cycle": target_rpt, "group": entry["group"], "status": "configuration_error",
                    "expected_attempt_count": expected_attempts,
                    "actual_attempt_count": None, "reason": str(exc),
                    "dataset_root": root.as_posix(),
                    "native_checkpoint_path": None if checkpoint is None else checkpoint.as_posix(),
                    "source_11d": start_11d[ep_key],
                }
        pools[ep_key] = pool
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
        group_keys = [ep_key for ep_key, ep in entries.items() if ep["group"] == group_name]
        attempts_by_group[group_name] = {
            "expected_attempt_count": len(group_keys) * expected_attempts,
            "known_attempt_count_sum": sum(
                int(pools[ep_key].get("actual_attempt_count") or 0)
                for ep_key in group_keys
            ),
            "actual_attempt_count_complete": all(
                pools[ep_key].get("actual_attempt_count") is not None
                for ep_key in group_keys
            ),
            "known_success_count_sum": sum(
                int(pools[ep_key].get("success_count") or 0)
                for ep_key in group_keys
                if pools[ep_key].get("success_count") is not None
            ),
            "success_count_complete": all(
                pools[ep_key].get("success_count") is not None
                for ep_key in group_keys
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
    if any(int(pools[ep_key]["success_count"]) < 1 for ep_key in entries):
        report.update({
            "status": "inputs_incomplete",
            "zero_success_cells": [
                ep_key for ep_key in entries if int(pools[ep_key]["success_count"]) < 1
            ],
            "condition_error": "every configured group cell must contribute at least one successful row; no cell is dropped",
        })
        return {"status": "inputs_incomplete", "report": report, "pools": pools}

    train_cell_ids = tuple(int(value) for value in groups["train"])
    prior_config = _read_json(_resolve_project_path(config["source_contracts"]["prior"]))
    parameter_names = tuple(item["name"] for item in prior_config["prior"]["parameters"])
    from identification_11d.sbi_0p1c_prior import domain_diagnostics

    for ep_key, pool in pools.items():
        dataset = pool["dataset"]
        if tuple(dataset.parameter_names) != parameter_names:
            raise SharedEndpointInputError(f"endpoint {ep_key} 11D coordinate axis differs from p_phys")
        domain = domain_diagnostics(dataset.sampling_coordinates, prior_config)
        if not domain["valid"].all():
            raise SharedEndpointInputError(f"endpoint {ep_key} successful candidates leave the registered p_phys domain")
    allowed_phases = _allowed_source_phases(config)
    train_keys = [ep_key for ep_key, ep in entries.items() if ep["group"] == "train"]
    train_conditions = [pools[ep_key]["native_condition"] for ep_key in train_keys]
    proj_settings = _condition_projection_settings(config)
    try:
        scaler_kwargs: dict[str, Any] = {"training_cell_ids": train_cell_ids}
        if proj_settings["near_constant_std_threshold"] != DEFAULT_NEAR_CONSTANT_STD_THRESHOLD:
            scaler_kwargs["near_constant_std_threshold"] = proj_settings["near_constant_std_threshold"]
        if allowed_phases is not None:
            scaler_kwargs["allowed_source_phases"] = allowed_phases
        scaler = fit_endpoint_condition_scaler(train_conditions, **scaler_kwargs)
        if proj_settings["mode"] == "svd":
            projector: EndpointConditionProjector | None = fit_endpoint_condition_projector(
                scaler,
                train_conditions,
                mode="svd",
                rank=proj_settings["rank"],
                whiten=bool(proj_settings.get("whiten", False)),
            )
            transformer: Any = projector
            condition_dim = projector.output_dim
            condition_schema = PROJECTED_NATIVE_CONDITION_SCHEMA
        else:
            projector = None
            transformer = scaler
            condition_dim = EXPECTED_CONDITION_DIMENSION
            condition_schema = FULL_NATIVE_CONDITION_SCHEMA
        expected_input_dim = QV_OBSERVATION_DIM + condition_dim
        scaled_conditions = {
            ep_key: transformer.transform(pool["native_condition"])
            for ep_key, pool in pools.items()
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
        group_keys = [ep_key for ep_key, ep in entries.items() if ep["group"] == group_name]
        for ep_key in group_keys:
            ep = entries[ep_key]
            cell_id = int(ep["cell_id"])
            _, target_rpt = _entry_rpt_cycles(config, ep)
            dataset = pools[ep_key]["dataset"]
            theta = np.asarray(dataset.sampling_coordinates, dtype=np.float32)
            qv = np.ascontiguousarray(dataset.observations.reshape(-1, QV_OBSERVATION_DIM), dtype=np.float32)
            native = np.repeat(scaled_conditions[ep_key][None, :], len(theta), axis=0)
            x = np.ascontiguousarray(np.concatenate((qv, native), axis=1), dtype=np.float32)
            if x.shape != (len(theta), expected_input_dim):
                raise SharedEndpointInputError(
                    f"endpoint {ep_key} did not assemble the fixed {expected_input_dim}D input"
                )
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
                if multi_rpt:
                    item["rpt_cycle"] = target_rpt
                    item["endpoint_key"] = f"{cell_id}@{target_rpt}"
                mapping.append(item)
                row_mapping.append(item)
                group_row_id += 1
                global_row_id += 1
            query_qv = np.asarray(dataset.measured_condition_qv, dtype=np.float32).reshape(200)
            query_inputs[ep_key] = np.ascontiguousarray(
                np.concatenate((query_qv, scaled_conditions[ep_key])).astype(np.float32)
            )
        group_inputs[group_name] = {
            "theta": np.concatenate(theta_parts, axis=0),
            "x": np.concatenate(x_parts, axis=0),
            "row_mapping": mapping,
            "query_inputs": query_inputs,
        }

    scaler_payload = scaler.to_dict()
    projector_payload = None if projector is None else projector.to_dict()
    report.update({
        "status": "inputs_ready",
        "success_count_by_group": {
            group: int(group_inputs[group]["theta"].shape[0])
            for group in ("train", "validation", "test")
        },
        "condition_dimension": int(condition_dim),
        "condition_schema": condition_schema,
        "condition_projection": proj_settings,
        "network_input_dimension": int(expected_input_dim),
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
        "projector": projector,
        "projector_payload": projector_payload,
        "condition_dim": int(condition_dim),
        "input_dim": int(expected_input_dim),
        "condition_schema": condition_schema,
        "row_mapping": row_mapping,
    }


def build_shared_estimator_spec(
    recipe_flow: Mapping[str, Any], prior_config: Mapping[str, Any], scaler_payload: Mapping[str, Any]
) -> dict[str, Any]:
    from identification_11d.endpoint_train import build_endpoint_estimator_spec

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


SUPPORTED_LR_SCHEDULES = ("constant", "cosine")
SUPPORTED_TRAINABLE_SCOPES = ("all", "embedding_only", "flow_only")
SUPPORTED_ADAPT_MODES = ("finetune", "from_scratch")


def _select_trainable_parameters(neural_net: Any, trainable_scope: str) -> list[Any]:
    """Configure ``requires_grad`` for ``all``, ``embedding_only``, or ``flow_only`` updates."""
    if trainable_scope not in SUPPORTED_TRAINABLE_SCOPES:
        raise ValueError(f"unsupported trainable_scope: {trainable_scope!r}")
    all_params = list(neural_net.parameters())
    if trainable_scope == "all":
        for param in all_params:
            param.requires_grad_(True)
        return all_params
    embedding = getattr(getattr(neural_net, "net", None), "_embedding_net", None)
    if embedding is None:
        raise ValueError("selective layer training requires neural_net.net._embedding_net")
    embedding_ids = {id(param) for param in embedding.parameters()}
    want_embedding = trainable_scope == "embedding_only"
    selected: list[Any] = []
    for param in all_params:
        keep = (id(param) in embedding_ids) if want_embedding else (id(param) not in embedding_ids)
        param.requires_grad_(keep)
        if keep:
            selected.append(param)
    if not selected:
        raise ValueError(f"no trainable parameters selected for trainable_scope={trainable_scope!r}")
    return selected


def _augment_condition_batch(
    batch: Sequence[Any],
    *,
    aug_generator: Any,
    condition_noise_std: float,
    condition_dropout_prob: float,
) -> tuple[Any, Any, Any]:
    """Perturb only the appended condition slice during training updates."""
    import torch

    theta_b, x_b, masks_b = batch
    if x_b.shape[1] <= QV_OBSERVATION_DIM:
        raise ValueError("condition augmentation requires a non-empty appended condition slice")
    cond = x_b[:, QV_OBSERVATION_DIM:].clone()
    if condition_noise_std > 0.0:
        noise = torch.randn(cond.shape, generator=aug_generator, dtype=cond.dtype)
        cond = cond + float(condition_noise_std) * noise.to(cond.device)
    if condition_dropout_prob > 0.0:
        keep_mask = (
            torch.rand((cond.shape[0], 1), generator=aug_generator, dtype=cond.dtype)
            >= float(condition_dropout_prob)
        ).to(device=cond.device, dtype=cond.dtype)
        cond = cond * keep_mask
    x_aug = torch.cat((x_b[:, :QV_OBSERVATION_DIM], cond), dim=1)
    return theta_b, x_aug, masks_b


def _mean_eval_loss(
    inference: Any,
    val_theta: Any,
    val_x: Any,
    val_masks: Any,
    *,
    loss_args: Any,
) -> float:
    """Evaluate exact mean NLL on an internal validation tensor without gradients."""
    import torch

    total_sum = 0.0
    total_count = int(len(val_theta))
    inference._neural_net.eval()
    with torch.no_grad():
        for start in range(0, total_count, 512):
            stop = min(start + 512, total_count)
            losses = inference._get_losses(
                batch=(val_theta[start:stop], val_x[start:stop], val_masks[start:stop]),
                loss_args=loss_args,
            )
            total_sum += float(losses.sum().detach().item())
    mean_val = total_sum / float(total_count)
    if not math.isfinite(mean_val):
        raise ValueError("internal validation NLL evaluation produced a nonfinite value")
    return mean_val


def _run_exact_update_loop(
    inference: Any,
    loader: Iterable[Any],
    *,
    updates: int,
    clip_max_norm: float,
    loss_args: Any,
    training_example_count: int,
    weight_anchor: float = 0.0,
    anchor_params: Sequence[Any] | None = None,
    trainable_params: Sequence[Any] | None = None,
    scheduler: Any = None,
    condition_noise_std: float = 0.0,
    condition_dropout_prob: float = 0.0,
    seed: int = 0,
    validation_theta: np.ndarray | None = None,
    validation_x: np.ndarray | None = None,
    eval_interval: int = 5,
) -> tuple[list[float], dict[str, Any]]:
    """Run exactly one optimizer update per minibatch, with optional regularization/early stop."""
    if training_example_count < 1:
        raise ValueError("training_example_count must be positive")
    if weight_anchor < 0.0 or not math.isfinite(weight_anchor):
        raise ValueError("weight_anchor must be finite and non-negative")
    if condition_noise_std < 0.0 or not math.isfinite(condition_noise_std):
        raise ValueError("condition_noise_std must be finite and non-negative")
    if not math.isfinite(condition_dropout_prob) or not (0.0 <= condition_dropout_prob < 1.0):
        raise ValueError("condition_dropout_prob must be in [0.0, 1.0)")
    if (validation_theta is None) != (validation_x is None):
        raise ValueError("validation_theta and validation_x must both be provided or omitted")
    if eval_interval < 1:
        raise ValueError("eval_interval must be positive")
    batches_per_pass = len(loader)  # type: ignore[arg-type]
    if batches_per_pass < 1:
        raise ValueError("training loader has no full minibatch")
    actual_batch_size = int(loader.batch_size)  # type: ignore[attr-defined]
    losses: list[float] = []
    use_custom_loop = (
        weight_anchor > 0.0
        or scheduler is not None
        or condition_noise_std > 0.0
        or condition_dropout_prob > 0.0
        or trainable_params is not None
        or validation_theta is not None
    )
    early_stop_summary: dict[str, Any] | None = None
    if use_custom_loop:
        import torch
        from torch.nn.utils import clip_grad_norm_

        clip_params = list(inference._neural_net.parameters()) if trainable_params is None else list(trainable_params)
        if weight_anchor > 0.0 and anchor_params is None:
            raise ValueError("anchor_params is required when weight_anchor > 0")
        aug_generator = (
            torch.Generator(device="cpu").manual_seed(int(seed) + 9973)
            if (condition_noise_std > 0.0 or condition_dropout_prob > 0.0)
            else None
        )
        val_tensors = None
        best_val_loss = math.inf
        best_update = 0
        best_state_dict: dict[str, Any] | None = None
        val_history: list[dict[str, Any]] = []
        if validation_theta is not None and validation_x is not None:
            val_th_t = torch.as_tensor(np.ascontiguousarray(validation_theta), dtype=torch.float32)
            val_x_t = torch.as_tensor(np.ascontiguousarray(validation_x), dtype=torch.float32)
            val_mask_t = torch.ones((len(val_th_t), 1), dtype=torch.bool)
            val_tensors = (val_th_t, val_x_t, val_mask_t)
            best_val_loss = _mean_eval_loss(inference, *val_tensors, loss_args=loss_args)
            best_state_dict = {k: v.detach().cpu().clone() for k, v in inference._neural_net.state_dict().items()}
            val_history.append({"update": 0, "val_nll": float(best_val_loss)})

        for step_idx, batch in enumerate(_exact_update_batches(loader, updates), start=1):
            if aug_generator is not None:
                batch = _augment_condition_batch(
                    batch,
                    aug_generator=aug_generator,
                    condition_noise_std=condition_noise_std,
                    condition_dropout_prob=condition_dropout_prob,
                )
            inference._neural_net.train()
            inference.optimizer.zero_grad()
            nll = torch.mean(inference._get_losses(batch=batch, loss_args=loss_args))
            if weight_anchor > 0.0:
                penalty = sum(
                    ((param - ref.to(param.device)) ** 2).sum()
                    for param, ref in zip(clip_params, anchor_params, strict=True)
                )
                total = nll + 0.5 * float(weight_anchor) * penalty
            else:
                total = nll
            loss = float(total.detach().item())
            if not math.isfinite(loss):
                raise ValueError("regularized NPE-C update produced a nonfinite loss")
            total.backward()
            clip_grad_norm_(clip_params, max_norm=clip_max_norm)
            inference.optimizer.step()
            if scheduler is not None:
                scheduler.step()
            losses.append(loss)
            if val_tensors is not None and (step_idx % eval_interval == 0 or step_idx == updates):
                val_nll = _mean_eval_loss(inference, *val_tensors, loss_args=loss_args)
                val_history.append({"update": int(step_idx), "val_nll": float(val_nll)})
                if val_nll < best_val_loss:
                    best_val_loss = val_nll
                    best_update = step_idx
                    best_state_dict = {
                        k: v.detach().cpu().clone() for k, v in inference._neural_net.state_dict().items()
                    }
        if best_state_dict is not None:
            inference._neural_net.load_state_dict(
                {k: v.to(inference._device) for k, v in best_state_dict.items()}
            )
            early_stop_summary = {
                "enabled": True,
                "best_update": int(best_update),
                "best_internal_val_nll": float(best_val_loss),
                "initial_internal_val_nll": float(val_history[0]["val_nll"]),
                "final_internal_val_nll": float(val_history[-1]["val_nll"]),
                "history": val_history,
            }
    else:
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
    stats: dict[str, Any] = {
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
    if early_stop_summary is not None:
        stats["early_stopping"] = early_stop_summary
    return losses, stats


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
    initial_state_dict: Mapping[str, Any] | None = None,
    weight_anchor: float = 0.0,
    weight_decay: float = 0.0,
    lr_schedule: str = "constant",
    condition_noise_std: float = 0.0,
    condition_dropout_prob: float = 0.0,
    trainable_scope: str = "all",
    validation_theta: np.ndarray | None = None,
    validation_x: np.ndarray | None = None,
    eval_interval: int = 5,
) -> tuple[Any, list[float], dict[str, Any]]:
    """Use registered NPE_C round-0 updates, stopping after exactly ``updates`` batches."""
    import torch
    from sbi.inference import NPE_C
    from sbi.inference.trainers._contracts import LossArgsNPE
    from identification_11d.endpoint_training import build_endpoint_network_builder
    from identification_11d.sbi_0p1c_training import _all_rows_loader, _noop_tracker

    if device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'")
    if weight_decay < 0.0 or not math.isfinite(weight_decay):
        raise ValueError("weight_decay must be finite and non-negative")
    if lr_schedule not in SUPPORTED_LR_SCHEDULES:
        raise ValueError(f"unsupported lr_schedule: {lr_schedule!r}")
    if trainable_scope not in SUPPORTED_TRAINABLE_SCOPES:
        raise ValueError(f"unsupported trainable_scope: {trainable_scope!r}")
    expected_x_dim = int(spec.get("observation_dim", EXPECTED_INPUT_DIMENSION))
    theta = np.asarray(theta, dtype=np.float32)
    x = np.asarray(x, dtype=np.float32)
    if theta.ndim != 2 or theta.shape[1] != 11 or x.shape != (len(theta), expected_x_dim):
        raise ValueError(
            f"shared training inputs must be matching (N,11) and (N,{expected_x_dim}) arrays"
        )
    if not np.isfinite(theta).all() or not np.isfinite(x).all():
        raise ValueError("shared training inputs must be finite")
    if validation_theta is not None or validation_x is not None:
        if validation_theta is None or validation_x is None:
            raise ValueError("validation_theta and validation_x must both be provided or omitted")
        validation_theta = np.asarray(validation_theta, dtype=np.float32)
        validation_x = np.asarray(validation_x, dtype=np.float32)
        if (
            validation_theta.ndim != 2
            or validation_theta.shape[1] != 11
            or validation_x.shape != (len(validation_theta), expected_x_dim)
            or len(validation_theta) < 1
        ):
            raise ValueError("internal validation arrays must have non-empty matching (N,11) and (N,D) shapes")
        if not np.isfinite(validation_theta).all() or not np.isfinite(validation_x).all():
            raise ValueError("internal validation arrays must be finite")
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
    if initial_state_dict is not None:
        inference._neural_net.load_state_dict(initial_state_dict)
    use_custom_scope = trainable_scope != "all"
    optim_params = (
        _select_trainable_parameters(inference._neural_net, trainable_scope)
        if use_custom_scope
        else list(inference._neural_net.parameters())
    )
    anchor_params = (
        [param.detach().clone() for param in optim_params]
        if weight_anchor > 0.0
        else None
    )
    inference._round = 0
    if weight_decay > 0.0:
        inference.optimizer = torch.optim.AdamW(optim_params, lr=learning_rate, weight_decay=float(weight_decay))
    else:
        inference.optimizer = torch.optim.Adam(optim_params, lr=learning_rate)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            inference.optimizer, T_max=int(updates), eta_min=0.1 * learning_rate
        )
        if lr_schedule == "cosine"
        else None
    )
    loader = _all_rows_loader(theta_tensor, x_tensor, batch_size)
    loss_args = LossArgsNPE(
        proposal=inference._prior,
        calibration_kernel=lambda values: torch.ones([len(values)], device=inference._device),
        force_first_round_loss=False,
    )
    try:
        losses, update_stats = _run_exact_update_loop(
            inference,
            loader,
            updates=updates,
            clip_max_norm=clip_max_norm,
            loss_args=loss_args,
            training_example_count=len(theta),
            weight_anchor=weight_anchor,
            anchor_params=anchor_params,
            trainable_params=optim_params if use_custom_scope else None,
            scheduler=scheduler,
            condition_noise_std=condition_noise_std,
            condition_dropout_prob=condition_dropout_prob,
            seed=seed,
            validation_theta=validation_theta,
            validation_x=validation_x,
            eval_interval=eval_interval,
        )
    finally:
        for param in inference._neural_net.parameters():
            param.requires_grad_(True)
    loss_terms = ["registered round-0 SNPE-C conditional NLL"]
    if weight_anchor > 0.0:
        loss_terms.append("quadratic weight anchor")
    if weight_decay > 0.0:
        loss_terms.append("AdamW weight decay")
    if condition_noise_std > 0.0:
        loss_terms.append("condition Gaussian noise")
    if condition_dropout_prob > 0.0:
        loss_terms.append("condition dropout")
    return inference._neural_net, losses, {
        **update_stats,
        "training_batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_anchor": float(weight_anchor),
        "weight_decay": float(weight_decay),
        "lr_schedule": lr_schedule,
        "condition_noise_std": float(condition_noise_std),
        "condition_dropout_prob": float(condition_dropout_prob),
        "trainable_scope": trainable_scope,
        "trainable_parameter_count": int(sum(p.numel() for p in optim_params)),
        "last_update_loss": losses[-1],
        "seed": int(seed),
        "device": device,
        "loss": " + ".join(loss_terms),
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
    from identification_11d.endpoint_evaluation import (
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
    group_items = [item for item in row_mapping if item["group"] == group_name]
    cell_by_row = {
        int(item["group_row_id"]): int(item["cell_id"])
        for item in group_items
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
    result = {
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
    if any("endpoint_key" in item for item in group_items):
        ep_by_row = {
            int(item["group_row_id"]): str(item["endpoint_key"])
            for item in group_items
            if "endpoint_key" in item
        }
        by_endpoint = {}
        for ep_label in sorted(set(ep_by_row.values())):
            selected = {row_id for row_id, owner in ep_by_row.items() if owner == ep_label}
            by_endpoint[ep_label] = {
                "pairwise_nll": _nll_summary(
                    [item for item in paired if item["candidate_id"] in selected]
                ),
                "condition_shuffled_nll": _nll_summary(
                    [item for item in shuffled if item["candidate_id"] in selected]
                ),
            }
        result["by_endpoint"] = by_endpoint
    return result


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


def _guard_independent_outputs(
    model_dir: Path,
    output_dir: Path,
    *,
    base_model_dir: Path | None = None,
) -> tuple[Path, Path]:
    resolved_model = Path(model_dir).expanduser().resolve()
    resolved_output = Path(output_dir).expanduser().resolve()
    if resolved_model in {DEFAULT_MULTI_RPT_MODEL_DIR, DEFAULT_DEEPENED_MODEL_DIR, DEFAULT_SNAPSHOT_11D_MODEL_DIR} or resolved_output == FROZEN_SHARED_RESULTS_DIR:
        raise FileExistsError("refusing to overwrite the frozen published 47593 shared artifacts")
    if base_model_dir is not None and resolved_model == Path(base_model_dir).expanduser().resolve():
        raise FileExistsError("refusing to overwrite the base pretrained model directory")
    if resolved_model == resolved_output:
        raise ValueError("model_dir and output_dir must be distinct directories")
    if resolved_model.exists() or resolved_output.exists():
        raise FileExistsError(f"refusing existing shared model/results path: {resolved_model}, {resolved_output}")
    return resolved_model, resolved_output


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
    """Train a cross-cell shared endpoint model, evaluate frozen val/test groups, and publish."""
    import torch
    from sbi.inference.posteriors.direct_posterior import DirectPosterior

    from identification_11d.endpoint_train import (
        EndpointSbiPosterior,
        build_endpoint_estimator_spec,
        load_registered_training_recipe,
    )
    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from identification_11d.sbi_0p1c_posterior import build_prior
    from identification_11d.endpoint_evaluation import (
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
    model_dir = _resolve_project_path(config["model_artifact_root"]) if model_dir is None else Path(model_dir)
    output_dir = _resolve_project_path(config["results_root"]) if output_dir is None else Path(output_dir)
    model_dir, output_dir = _guard_independent_outputs(model_dir, output_dir)

    recipe_path = _resolve_project_path(config["source_contracts"]["training_recipe"])
    prior_path = _resolve_project_path(config["source_contracts"]["prior"])
    recipe = load_registered_training_recipe(recipe_path)
    prior_config = load_prior_config(prior_path)
    recipe_training = dict(recipe["training"])
    training_config = config["training"]
    updates = int(training_config["updates"])
    seed = int(training_config["seed"])
    device = str(training_config["device"])
    if config.get("experiment") == EXPERIMENT_FULL_NATIVE:
        if updates != 2000 or seed != 0 or device != "cpu":
            raise ValueError("shared training config must retain the confirmed 2000-update/seed-0/CPU choice")
        weight_decay = 0.0
        lr_schedule = "constant"
        condition_noise_std = 0.0
        condition_dropout_prob = 0.0
    else:
        for override_key in ("training_batch_size", "learning_rate", "clip_max_norm"):
            if isinstance(training_config.get(override_key), (int, float)) and not isinstance(
                training_config.get(override_key), bool
            ):
                recipe_training[override_key] = training_config[override_key]
        weight_decay = float(training_config.get("weight_decay", 0.0))
        lr_schedule = str(training_config.get("lr_schedule", "constant"))
        condition_noise_std = float(training_config.get("condition_noise_std", 0.0))
        condition_dropout_prob = float(training_config.get("condition_dropout_prob", 0.0))

    scaler = prepared["scaler"]
    scaler_payload = dict(prepared["scaler_payload"])
    projector = prepared.get("projector")
    projector_payload = prepared.get("projector_payload")
    if projector is not None and projector_payload is not None:
        condition_dim = int(projector.output_dim)
        condition_schema = PROJECTED_NATIVE_CONDITION_SCHEMA
        cond_names = projector.field_names
        cond_units = projector.field_units
        cond_blocks = projector_payload["blocks"]
    else:
        condition_dim = EXPECTED_CONDITION_DIMENSION
        condition_schema = FULL_NATIVE_CONDITION_SCHEMA
        cond_names = scaler.field_names
        cond_units = scaler.field_units
        cond_blocks = scaler_payload["blocks"]
    expected_input_dim = QV_OBSERVATION_DIM + condition_dim
    spec = build_endpoint_estimator_spec(
        recipe["flow"],
        prior_config=prior_config,
        condition_dim=condition_dim,
        condition_feature_names=cond_names,
        condition_feature_units=cond_units,
        condition_blocks=cond_blocks,
        condition_schema=condition_schema,
    )
    spec["condition_scaler"] = scaler_payload
    if projector_payload is not None:
        spec["condition_projector"] = dict(projector_payload)
    spec["condition_layout_signature"] = scaler_payload["layout_signature"]
    if projector is not None:
        proj_tag = f"{projector.mode}{'_whitened' if projector.whiten else ''}({condition_dim}D)"
        spec["condition_input_transform"] = (
            f"training-cell equal-weight mean/std + {proj_tag}; QV block unchanged"
        )
    else:
        spec["condition_input_transform"] = "training-cell equal-weight mean/std; QV block unchanged"
    spec["input_assembly"] = f"registered QV200 followed by frozen {condition_schema}({condition_dim}D)"
    if spec.get("observation_dim") != expected_input_dim:
        raise ValueError(f"shared estimator must preserve the {expected_input_dim}D QV plus condition layout")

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
        weight_decay=weight_decay,
        lr_schedule=lr_schedule,
        condition_noise_std=condition_noise_std,
        condition_dropout_prob=condition_dropout_prob,
    )
    direct = DirectPosterior(
        posterior_estimator=network,
        prior=build_prior(prior_config, device),
    )
    posterior = EndpointSbiPosterior(
        direct,
        prior_config,
        device=device,
        observation_dim=expected_input_dim,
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
        for query_key, query_x in prepared["groups"][group_name]["query_inputs"].items():
            if isinstance(query_key, tuple):
                cell_id, rpt_cycle = int(query_key[0]), int(query_key[1])
                q_label = f"{cell_id}@{rpt_cycle}"
                q_seed = int(diagnostic_seed) + 100 * (rpt_cycle // 100) + cell_id
            else:
                cell_id = int(query_key)
                q_label = str(cell_id)
                q_seed = int(diagnostic_seed) + 100 + cell_id
            query_domain[group_name][q_label] = raw_posterior_domain_report(
                posterior,
                query_x,
                author_config=author_prior,
                registered_config=prior_config,
                count=int(diagnostic_samples),
                seed=q_seed,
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
            f"minibatch from the registered shuffled/drop_last loader, stopping at exactly "
            f"{int(update_stats['updates_planned'])} updates."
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
            "The raw 188D context is the declared full-native differential state plus fixed context blocks; candidate 7D role and cell/group identity remain metadata, not added continuous input.",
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


def _render_shared_model_readme(
    estimator_spec: Mapping[str, Any],
    training_report: Mapping[str, Any],
) -> str:
    """Render an accurate model card from the frozen spec and training report."""
    obs_dim = int(estimator_spec["observation_dim"])
    cond_dim = int(estimator_spec.get("condition_dim", obs_dim - QV_OBSERVATION_DIM))
    cond_schema = str(estimator_spec.get("condition_schema", FULL_NATIVE_CONDITION_SCHEMA))
    cond_transform = str(
        estimator_spec.get("condition_input_transform")
        or ("projected condition block" if cond_schema == PROJECTED_NATIVE_CONDITION_SCHEMA else "scaled 188D condition block")
    )
    updates = training_report.get("updates", {})
    planned = int(updates.get("updates_planned", training_report.get("update_loss_count", 0)))
    lr_schedule = updates.get("lr_schedule", "constant")
    weight_decay = updates.get("weight_decay", 0.0)
    noise_std = updates.get("condition_noise_std", 0.0)
    dropout_prob = updates.get("condition_dropout_prob", 0.0)
    param_count = updates.get("trainable_parameter_count", "unknown")
    return (
        f"# Shared endpoint SBI model ({cond_schema})\n\n"
        f"- **Input**: `observation_dim={obs_dim}` (`{QV_OBSERVATION_DIM}D` flattened `Q-V` + `{cond_dim}D` condition)\n"
        f"- **Condition transform**: `{cond_transform}` (fit on training cells only; frozen in `estimator_spec.json`)\n"
        f"- **Training**: `{planned}` round-0 SNPE-C updates, `lr_schedule={lr_schedule}`, "
        f"`weight_decay={weight_decay}`, `condition_noise_std={noise_std}`, "
        f"`condition_dropout_prob={dropout_prob}`, `trainable_parameter_count={param_count}`; "
        "no test rows used for training or model selection.\n"
        "- **Usage & Fine-Tuning**: load via `EndpointSbiPosterior.load(model_dir, prior_config)` "
        "and `_condition_transformer_from_spec(spec)`; see `model/README.md`.\n"
        "- **Scientific boundary**: `parameter_truth_available=false`, "
        "`scientific_acceptance=false`, `verdict_emitted=false`.\n"
    )


def _render_finetune_model_readme(
    finetuned_spec: Mapping[str, Any],
    report: Mapping[str, Any],
) -> str:
    """Render an accurate model card for a target-cell adapted endpoint model."""
    prov = finetuned_spec.get("finetune_provenance", {})
    obs_dim = int(finetuned_spec["observation_dim"])
    cond_dim = int(finetuned_spec.get("condition_dim", obs_dim - QV_OBSERVATION_DIM))
    cond_schema = str(finetuned_spec.get("condition_schema", FULL_NATIVE_CONDITION_SCHEMA))
    updates = report.get("updates", {})
    before_mean = report.get("before_finetuning", {}).get("pairwise_nll", {}).get("mean")
    after_mean = report.get("after_finetuning", {}).get("pairwise_nll", {}).get("mean")
    nll_note = (
        f"{before_mean:.4f} -> {after_mean:.4f}"
        if isinstance(before_mean, (int, float)) and isinstance(after_mean, (int, float))
        else "recorded in finetune_report.json"
    )
    base_raw = str(prov.get("base_model_dir", report.get("base_model_dir", "")))
    try:
        base_display = Path(base_raw).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        base_display = base_raw
    return (
        f"# Target-cell fine-tuned endpoint SBI model (cell_{int(report['target_cell_id'])})\n\n"
        f"- **Base model**: `{base_display}`\n"
        f"- **Input**: `observation_dim={obs_dim}` (`{QV_OBSERVATION_DIM}D` `Q-V` + `{cond_dim}D` `{cond_schema}`, condition transform frozen)\n"
        f"- **Adaptation**: `adapt_mode={report['adapt_mode']}`, `adapt_layers={report['adapt_layers']}`, "
        f"`adapt_budget={report['adapt_example_count']}` (`eval_example_count={report['eval_example_count']}`), "
        f"`updates={prov.get('updates')}`, `lr={prov.get('learning_rate')}`, "
        f"`lr_schedule={prov.get('lr_schedule')}`, `weight_anchor={prov.get('weight_anchor')}`, "
        f"`weight_decay={prov.get('weight_decay')}`, `seed={prov.get('seed')}`, "
        f"`trainable_parameter_count={updates.get('trainable_parameter_count', 'unknown')}`\n"
        f"- **Held-out pairwise NLL (before -> after)**: `{nll_note}`\n"
        "- **Usage**: load via `EndpointSbiPosterior.load(model_dir, prior_config)` and "
        "`_condition_transformer_from_spec(spec)`; see `model/README.md`.\n"
        "- **Scientific boundary**: `parameter_truth_available=false`, "
        "`scientific_acceptance=false`, `verdict_emitted=false`.\n"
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
                _render_shared_model_readme(estimator_spec, training_report),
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


def _condition_transformer_from_spec(spec: Mapping[str, Any]):
    if isinstance(spec.get("condition_projector"), Mapping):
        return EndpointConditionProjector.from_dict(spec["condition_projector"])
    if isinstance(spec.get("condition_scaler"), Mapping):
        return EndpointConditionScaler.from_dict(spec["condition_scaler"])
    raise EndpointConditionUnsupported("estimator spec does not carry a frozen condition scaler or projector")


def _assemble_cell_observations(
    dataset: Any,
    condition_vector: np.ndarray,
    *,
    expected_input_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    theta = np.asarray(dataset.sampling_coordinates, dtype=np.float32)
    qv = np.ascontiguousarray(np.asarray(dataset.observations, dtype=np.float32).reshape(-1, QV_OBSERVATION_DIM))
    candidate_ids = np.asarray(dataset.candidate_ids, dtype=np.int64)
    if theta.ndim != 2 or theta.shape[1] != 11 or len(qv) != len(theta) or candidate_ids.shape != (len(theta),):
        raise ValueError("target dataset arrays must share matching (N,11), (N,100,2), and (N,) shapes")
    cond = np.asarray(condition_vector, dtype=np.float32).reshape(-1)
    repeated = np.repeat(cond[None, :], len(theta), axis=0)
    x = np.ascontiguousarray(np.concatenate((qv, repeated), axis=1), dtype=np.float32)
    if x.shape != (len(theta), expected_input_dim) or not np.isfinite(theta).all() or not np.isfinite(x).all():
        raise ValueError("assembled target-cell observations must be finite and match observation_dim")
    query_qv = np.asarray(dataset.measured_condition_qv, dtype=np.float32).reshape(QV_OBSERVATION_DIM)
    query_x = np.ascontiguousarray(np.concatenate((query_qv, cond)).astype(np.float32))
    if not np.isfinite(query_x).all():
        raise ValueError("target-cell measured query vector contains nonfinite entries")
    return theta, x, candidate_ids, query_x


def _evaluate_target_slice(
    posterior: Any,
    *,
    theta: np.ndarray,
    x: np.ndarray,
    candidate_ids: np.ndarray,
    query_x: np.ndarray,
    prior_config: Mapping[str, Any],
    author_prior: Mapping[str, Any],
    prior_nll: float,
    seed: int,
    diagnostic_samples: int,
    max_sampling_time_s: float,
) -> dict[str, Any]:
    from identification_11d.endpoint_evaluation import (
        _nll_summary,
        pairwise_negative_log_density,
        raw_posterior_domain_report,
        shuffled_condition_pairs,
    )

    paired = pairwise_negative_log_density(
        posterior, theta=theta, observations=x, candidate_ids=candidate_ids
    )
    shuffled_ids, shuffled_x = shuffled_condition_pairs(theta, x, candidate_ids, seed=seed + 1)
    shuffled = pairwise_negative_log_density(
        posterior,
        theta=theta,
        observations=shuffled_x,
        candidate_ids=candidate_ids,
        condition_candidate_ids=shuffled_ids,
    )
    query_domain = raw_posterior_domain_report(
        posterior,
        query_x,
        author_config=dict(author_prior),
        registered_config=dict(prior_config),
        count=int(diagnostic_samples),
        seed=seed + 101,
        max_time_s=max_sampling_time_s,
    )
    return {
        "count": int(len(theta)),
        "pairwise_nll": _nll_summary(paired),
        "condition_shuffled_baseline": {"seed": int(seed + 1), **_nll_summary(shuffled)},
        "prior_only_baseline": {"mean_negative_log_density": float(prior_nll), "count": int(len(theta))},
        "query_posterior_domain": query_domain,
    }


def finetune_endpoint_posterior_on_target_cell(
    *,
    base_model_dir: str | Path,
    target_cell_id: int,
    target_dataset: Any,
    target_condition: EndpointNativeCondition,
    output_model_dir: str | Path,
    output_results_dir: str | Path,
    adapt_budget: int = 150,
    eval_dataset: Any | None = None,
    updates: int = 80,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    weight_anchor: float = 0.0,
    weight_decay: float = 0.0,
    lr_schedule: str = "constant",
    adapt_layers: str = "all",
    adapt_mode: str = "finetune",
    internal_val_fraction: float = 0.0,
    early_stopping_eval_interval: int = 5,
    condition_noise_std: float = 0.0,
    clip_max_norm: float = 21.0,
    seed: int = 0,
    device: str = "cpu",
    prior_config_path: str | Path = "configs/sbi_0p1c_prior.json",
    diagnostic_samples: int = 1000,
    max_sampling_time_s: float = 600.0,
) -> dict[str, Any]:
    """Adapt or train from scratch on a small disjoint target-cell budget."""
    import torch
    from sbi.inference.posteriors.direct_posterior import DirectPosterior

    from identification_11d.endpoint_evaluation import estimate_raw_prior_domain
    from identification_11d.endpoint_train import EndpointSbiPosterior, build_endpoint_estimator
    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from identification_11d.sbi_0p1c_posterior import build_prior

    base_dir = Path(base_model_dir).expanduser().resolve()
    out_model_dir, out_results_dir = _guard_independent_outputs(
        Path(output_model_dir), Path(output_results_dir), base_model_dir=base_dir
    )
    if adapt_budget < 1 or updates < 1 or batch_size < 1 or learning_rate <= 0.0 or clip_max_norm <= 0.0 or seed < 0:
        raise ValueError("fine-tuning budget, updates, batch_size, lr, clip_norm must be positive and seed >= 0")
    if adapt_mode not in SUPPORTED_ADAPT_MODES:
        raise ValueError(f"unsupported adapt_mode: {adapt_mode!r}")
    if adapt_layers not in SUPPORTED_TRAINABLE_SCOPES:
        raise ValueError(f"unsupported adapt_layers: {adapt_layers!r}")
    if adapt_mode == "from_scratch" and (weight_anchor > 0.0 or adapt_layers != "all"):
        raise ValueError("from_scratch adapt_mode cannot be combined with weight_anchor or selective adapt_layers")
    if not math.isfinite(internal_val_fraction) or not (0.0 <= internal_val_fraction < 0.5):
        raise ValueError("internal_val_fraction must be in [0.0, 0.5)")
    if early_stopping_eval_interval < 1:
        raise ValueError("early_stopping_eval_interval must be positive")

    base_spec = _read_json(base_dir / "estimator_spec.json")
    transformer = _condition_transformer_from_spec(base_spec)
    cond_vec = np.asarray(transformer.transform(target_condition), dtype=np.float32)
    expected_input_dim = int(base_spec["observation_dim"])
    if int(target_condition.cell_id) != int(target_cell_id):
        raise ValueError("target_condition.cell_id must match target_cell_id")
    if cond_vec.shape != (expected_input_dim - QV_OBSERVATION_DIM,):
        raise ValueError("transformed target condition width disagrees with base estimator spec")

    theta_all, x_all, ids_all, query_x = _assemble_cell_observations(
        target_dataset, cond_vec, expected_input_dim=expected_input_dim
    )
    if eval_dataset is None:
        if len(theta_all) <= adapt_budget:
            raise ValueError("target_dataset must have strictly more rows than adapt_budget for disjoint evaluation")
        adapt_theta, adapt_x, adapt_ids = theta_all[:adapt_budget], x_all[:adapt_budget], ids_all[:adapt_budget]
        eval_theta, eval_x, eval_ids = theta_all[adapt_budget:], x_all[adapt_budget:], ids_all[adapt_budget:]
    else:
        if len(theta_all) < adapt_budget:
            raise ValueError("target_dataset has fewer rows than adapt_budget")
        adapt_theta, adapt_x, adapt_ids = theta_all[:adapt_budget], x_all[:adapt_budget], ids_all[:adapt_budget]
        eval_theta, eval_x, eval_ids, _ = _assemble_cell_observations(
            eval_dataset, cond_vec, expected_input_dim=expected_input_dim
        )
    if not set(adapt_ids.tolist()).isdisjoint(set(eval_ids.tolist())):
        raise ValueError("adaptation and evaluation candidate_ids must be strictly disjoint")

    if internal_val_fraction > 0.0:
        if len(adapt_theta) < 2:
            raise ValueError("internal_val_fraction > 0 requires at least 2 adaptation rows")
        n_val = max(1, int(round(len(adapt_theta) * float(internal_val_fraction))))
        if n_val >= len(adapt_theta):
            n_val = len(adapt_theta) - 1
        perm = np.random.default_rng(int(seed) + 4099).permutation(len(adapt_theta))
        train_idx, val_idx = perm[:-n_val], perm[-n_val:]
        fit_theta, fit_x, fit_ids = adapt_theta[train_idx], adapt_x[train_idx], adapt_ids[train_idx]
        val_theta, val_x, val_ids = adapt_theta[val_idx], adapt_x[val_idx], adapt_ids[val_idx]
    else:
        fit_theta, fit_x, fit_ids = adapt_theta, adapt_x, adapt_ids
        val_theta, val_x, val_ids = None, None, np.empty((0,), dtype=np.int64)
    effective_batch_size = min(int(batch_size), len(fit_theta))

    prior_config = load_prior_config(_resolve_project_path(prior_config_path))
    author_prior = _read_json(_resolve_project_path("configs/internal/sbi_0p1c.json"))
    prior_report = estimate_raw_prior_domain(
        author_prior, prior_config, sample_count=1000, seed=int(seed) + 17
    )
    prior_nll = float(prior_report["prior_only_negative_log_density"])

    state_dict = torch.load(base_dir / "estimator.pt", map_location=device, weights_only=True)
    base_net = build_endpoint_estimator(base_spec, device=device)
    base_net.load_state_dict(state_dict)
    base_net.eval()
    before_posterior = EndpointSbiPosterior(
        DirectPosterior(posterior_estimator=base_net, prior=build_prior(prior_config, device)),
        prior_config,
        device=device,
        observation_dim=expected_input_dim,
    )
    before_eval = _evaluate_target_slice(
        before_posterior,
        theta=eval_theta,
        x=eval_x,
        candidate_ids=eval_ids,
        query_x=query_x,
        prior_config=prior_config,
        author_prior=author_prior,
        prior_nll=prior_nll,
        seed=int(seed) + int(target_cell_id),
        diagnostic_samples=diagnostic_samples,
        max_sampling_time_s=max_sampling_time_s,
    )

    finetuned_spec = dict(base_spec)
    finetuned_spec["finetune_provenance"] = {
        "base_model_dir": base_dir.as_posix(),
        "adapt_mode": adapt_mode,
        "adapt_layers": adapt_layers,
        "target_cell_id": int(target_cell_id),
        "adapt_budget": int(len(adapt_theta)),
        "adapt_fit_count": int(len(fit_theta)),
        "adapt_internal_val_count": int(len(val_ids)),
        "internal_val_fraction": float(internal_val_fraction),
        "early_stopping_eval_interval": int(early_stopping_eval_interval),
        "updates": int(updates),
        "batch_size": int(effective_batch_size),
        "learning_rate": float(learning_rate),
        "weight_anchor": float(weight_anchor),
        "weight_decay": float(weight_decay),
        "lr_schedule": lr_schedule,
        "condition_noise_std": float(condition_noise_std),
        "seed": int(seed),
        "condition_scaler_refitted": False,
    }
    adapted_net, adapt_losses, update_stats = train_shared_flow_updates(
        finetuned_spec,
        build_prior(prior_config, device),
        fit_theta,
        fit_x,
        training_recipe={
            "training_batch_size": int(effective_batch_size),
            "learning_rate": float(learning_rate),
            "clip_max_norm": float(clip_max_norm),
        },
        updates=updates,
        seed=seed,
        device=device,
        initial_state_dict=None if adapt_mode == "from_scratch" else state_dict,
        weight_anchor=weight_anchor,
        weight_decay=weight_decay,
        lr_schedule=lr_schedule,
        condition_noise_std=condition_noise_std,
        trainable_scope=adapt_layers,
        validation_theta=val_theta,
        validation_x=val_x,
        eval_interval=early_stopping_eval_interval,
    )
    after_posterior = EndpointSbiPosterior(
        DirectPosterior(posterior_estimator=adapted_net, prior=build_prior(prior_config, device)),
        prior_config,
        device=device,
        observation_dim=expected_input_dim,
    )
    after_eval = _evaluate_target_slice(
        after_posterior,
        theta=eval_theta,
        x=eval_x,
        candidate_ids=eval_ids,
        query_x=query_x,
        prior_config=prior_config,
        author_prior=author_prior,
        prior_nll=prior_nll,
        seed=int(seed) + int(target_cell_id) + 500,
        diagnostic_samples=diagnostic_samples,
        max_sampling_time_s=max_sampling_time_s,
    )

    before_mean = float(before_eval["pairwise_nll"]["mean"])
    after_mean = float(after_eval["pairwise_nll"]["mean"])
    report = {
        "schema_version": 1,
        "experiment": "SBI_endpoint_target_cell_finetune",
        "dataset_role": "Joule-adapted synthetic target-cell forwards",
        "base_model_dir": base_dir.as_posix(),
        "output_model_dir": out_model_dir.as_posix(),
        "adapt_mode": adapt_mode,
        "adapt_layers": adapt_layers,
        "target_cell_id": int(target_cell_id),
        "condition_scaler_refitted": False,
        "adapt_example_count": int(len(adapt_theta)),
        "adapt_fit_count": int(len(fit_theta)),
        "adapt_internal_val_count": int(len(val_ids)),
        "eval_example_count": int(len(eval_theta)),
        "adapt_candidate_ids": [int(v) for v in adapt_ids.tolist()],
        "adapt_fit_candidate_ids": [int(v) for v in fit_ids.tolist()],
        "adapt_internal_val_candidate_ids": [int(v) for v in val_ids.tolist()],
        "eval_candidate_ids": [int(v) for v in eval_ids.tolist()],
        "updates": update_stats,
        "first_adapt_loss": float(adapt_losses[0]),
        "last_adapt_loss": float(adapt_losses[-1]),
        "before_finetuning": before_eval,
        "after_finetuning": after_eval,
        "eval_nll_delta_after_minus_before": after_mean - before_mean,
        "parameter_truth_available": False,
        "scientific_acceptance": False,
        "verdict_emitted": False,
    }
    out_model_dir.parent.mkdir(parents=True, exist_ok=True)
    out_results_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out_model_dir.name}_staging_", dir=out_model_dir.parent) as model_tmp:
        with tempfile.TemporaryDirectory(prefix=f".{out_results_dir.name}_staging_", dir=out_results_dir.parent) as result_tmp:
            model_stage = Path(model_tmp)
            result_stage = Path(result_tmp)
            with (model_stage / "estimator.pt").open("wb") as stream:
                torch.save(adapted_net.state_dict(), stream)
                stream.flush()
                os.fsync(stream.fileno())
            _write_json(model_stage / "estimator_spec.json", finetuned_spec)
            (model_stage / "README.md").write_text(
                _render_finetune_model_readme(finetuned_spec, report),
                encoding="utf-8",
            )
            _write_json(result_stage / "finetune_report.json", report)
            (result_stage / "README.md").write_text(
                f"# Target-cell fine-tuning evaluation (cell_{int(target_cell_id)})\n\n"
                "Descriptive before/after evaluation on disjoint held-out target-cell rows.\n",
                encoding="utf-8",
            )
            if out_model_dir.exists() or out_results_dir.exists():
                raise FileExistsError(f"refusing existing target fine-tune output: {out_model_dir}, {out_results_dir}")
            model_stage.rename(out_model_dir)
            result_stage.rename(out_results_dir)
    return report


def infer_endpoint_conditional_11d(
    *,
    context: Any,
    observation_qv: Any,
    model_dir: str | Path,
    prior_config: Mapping[str, Any] | None = None,
    prior_config_path: str | Path | None = None,
    mode: str = "draw",
    draw_count: int = 5,
    draw_index: int = 0,
    seed: int = 1106,
    device: str = "cpu",
    max_sampling_time_s: float = 600.0,
    allow_any_full_charge_cycle: bool = False,
    posterior_loader: Any | None = None,
    draw_sampler: Any | None = None,
) -> dict[str, Any]:
    """Infer 11D parameters conditioned on live NativeEndpointContext + 0.1C Q-V."""
    from identification_11d.endpoint_sbi import decode_endpoint_11d_candidate
    from identification_11d.endpoint_evaluation import (
        _CountingPosterior,
        bounded_posterior_draws,
    )
    from data_processing.mj1_raw_qv import load_config as load_prior_config

    if mode not in {"draw", "posterior_mean"}:
        raise ValueError(f"eleven_d_mode must be 'draw' or 'posterior_mean', got {mode!r}")
    if isinstance(draw_count, bool) or not isinstance(draw_count, int) or draw_count < 1:
        raise ValueError(f"draw_count must be >= 1 integer, got {draw_count!r}")
    if isinstance(draw_index, bool) or not isinstance(draw_index, int) or draw_index < 0 or draw_index >= draw_count:
        raise ValueError(f"draw_index {draw_index!r} out of range [0, {draw_count})")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    qv_arr = np.asarray(observation_qv, dtype=np.float32)
    if qv_arr.shape != (100, 2) or not np.isfinite(qv_arr).all():
        raise ValueError(f"observation_qv must be finite with shape (100, 2), got {qv_arr.shape}")

    model_path = Path(model_dir).expanduser().resolve()
    spec_path = model_path / "estimator_spec.json"
    if not spec_path.is_file():
        raise FileNotFoundError(f"conditional 11D estimator_spec.json not found: {spec_path}")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))

    prior_cfg = (
        dict(prior_config)
        if prior_config is not None
        else load_prior_config(Path(prior_config_path or (PROJECT_ROOT / "configs/sbi_0p1c_prior.json")).resolve())
    )

    transformer = _condition_transformer_from_spec(spec)
    allowed_phases = getattr(transformer, "allowed_source_phases", None)
    native_condition = (
        extract_endpoint_native_condition(
            context, allow_any_full_charge_cycle=allow_any_full_charge_cycle
        )
        if allowed_phases is None
        else extract_endpoint_native_condition(
            context,
            allowed_source_phases=allowed_phases,
            allow_any_full_charge_cycle=allow_any_full_charge_cycle,
        )
    )
    source_phase_extrapolated = bool(
        allow_any_full_charge_cycle
        and allowed_phases is not None
        and str(getattr(context, "source_phase", "")) not in set(allowed_phases)
    )
    cond_vec = np.asarray(transformer.transform(native_condition), dtype=np.float32).reshape(-1)
    query_x = np.ascontiguousarray(
        np.concatenate((qv_arr.reshape(QV_OBSERVATION_DIM), cond_vec)).astype(np.float32)
    )
    expected_dim = int(spec["observation_dim"])
    if query_x.shape != (expected_dim,) or not np.isfinite(query_x).all():
        raise ValueError(
            f"assembled conditional 11D query_x has shape {query_x.shape}, expected ({expected_dim},)"
        )

    loader = posterior_loader or (lambda path, cfg, *, device="cpu": _CountingPosterior.load(path, cfg, device=device))
    sampler = draw_sampler or bounded_posterior_draws
    posterior = loader(model_path, dict(prior_cfg), device=str(device))
    draws, rejection_report = sampler(
        posterior,
        query_x,
        count=int(draw_count),
        seed=int(seed),
        max_time_s=float(max_sampling_time_s),
    )
    draws_arr = np.asarray(draws, dtype=np.float64)
    if draws_arr.ndim != 2 or draws_arr.shape[0] < int(draw_count) or draws_arr.shape[1] != 11:
        raise RuntimeError(f"conditional 11D bounded sampling failed: {rejection_report}")

    if mode == "draw":
        coords = draws_arr[int(draw_index)]
        summary_role = "bounded_posterior_draw"
    else:
        coords = np.mean(draws_arr, axis=0)
        summary_role = "bounded_posterior_sample_mean"

    decoded = decode_endpoint_11d_candidate(coords, prior_config=prior_cfg)
    return {
        "eleven_d_source": "conditional_sbi",
        "eleven_d_mode": mode,
        "summary_role": summary_role,
        "model_dir": str(model_path),
        "condition_dim": int(cond_vec.shape[0]),
        "allowed_source_phases": list(allowed_phases) if allowed_phases is not None else None,
        "source_phase": str(getattr(context, "source_phase", "")),
        "source_phase_extrapolated_cycle": source_phase_extrapolated,
        "sampling_parameter_names": list(decoded.parameter_names),
        "sampling_coordinates_11d": list(decoded.sampling_coordinates_11d),
        "physical_parameters_by_name": dict(decoded.physical_parameters_by_name),
        "physical_values": [
            float(decoded.physical_parameters_by_name[name]) for name in decoded.parameter_names
        ],
        "draw_count": int(draw_count),
        "draw_index": int(draw_index) if mode == "draw" else None,
        "seed": int(seed),
        "rejection_report": dict(rejection_report),
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def infer_snapshot_11d_from_qv(
    *,
    observation_qv: Any,
    model_dir: str | Path | None = None,
    prior_config: Mapping[str, Any] | None = None,
    prior_config_path: str | Path | None = None,
    mode: str = "draw",
    draw_count: int = 5,
    draw_index: int = 0,
    seed: int = 1106,
    device: str = "cpu",
    max_sampling_time_s: float = 600.0,
    posterior_loader: Any | None = None,
) -> dict[str, Any]:
    """Protocol-agnostic 11D inference from a 0.1C Q-V curve via ``SBI_0.1C``."""
    import torch
    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from identification_11d.endpoint_sbi import decode_endpoint_11d_candidate
    from identification_11d.sbi_0p1c_posterior import Sbi0p1cPosterior

    if mode not in {"draw", "posterior_mean"}:
        raise ValueError(f"eleven_d_mode must be 'draw' or 'posterior_mean', got {mode!r}")
    if isinstance(draw_count, bool) or not isinstance(draw_count, int) or draw_count < 1:
        raise ValueError(f"draw_count must be >= 1 integer, got {draw_count!r}")
    if isinstance(draw_index, bool) or not isinstance(draw_index, int) or draw_index < 0 or draw_index >= draw_count:
        raise ValueError(f"draw_index {draw_index!r} out of range [0, {draw_count})")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    qv_arr = np.asarray(observation_qv, dtype=np.float32)
    if qv_arr.shape != (100, 2) or not np.isfinite(qv_arr).all():
        raise ValueError(f"observation_qv must be finite with shape (100, 2), got {qv_arr.shape}")

    model_path = (
        Path(model_dir).expanduser().resolve()
        if model_dir is not None
        else DEFAULT_SNAPSHOT_11D_MODEL_DIR
    )
    prior_cfg = (
        dict(prior_config)
        if prior_config is not None
        else load_prior_config(Path(prior_config_path or (PROJECT_ROOT / "configs/sbi_0p1c_prior.json")).resolve())
    )
    loader = posterior_loader or (
        lambda path, cfg, *, device="cpu": Sbi0p1cPosterior.load(path, cfg, device=device)
    )
    posterior = loader(model_path, dict(prior_cfg), device=str(device))
    torch.manual_seed(int(seed))
    raw_draws = posterior.sample(
        (int(draw_count),),
        x=qv_arr.reshape(1, QV_OBSERVATION_DIM),
        max_sampling_time=float(max_sampling_time_s),
        show_progress_bars=False,
    )
    draws_arr = (
        raw_draws.detach().cpu().numpy().astype(np.float64)
        if hasattr(raw_draws, "detach")
        else np.asarray(raw_draws, dtype=np.float64)
    )
    if draws_arr.ndim != 2 or draws_arr.shape[0] < int(draw_count) or draws_arr.shape[1] != 11:
        raise RuntimeError(f"snapshot SBI_0.1C sampling failed: shape {draws_arr.shape}")

    if mode == "draw":
        coords = draws_arr[int(draw_index)]
        summary_role = "snapshot_posterior_draw"
    else:
        coords = np.mean(draws_arr, axis=0)
        summary_role = "snapshot_posterior_sample_mean"

    decoded = decode_endpoint_11d_candidate(coords, prior_config=prior_cfg)
    return {
        "eleven_d_source": "snapshot_0p1c",
        "eleven_d_mode": mode,
        "summary_role": summary_role,
        "model_dir": str(model_path),
        "condition_dim": 0,
        "allowed_source_phases": None,
        "source_phase": None,
        "source_phase_extrapolated_cycle": False,
        "sampling_parameter_names": list(decoded.parameter_names),
        "sampling_coordinates_11d": list(decoded.sampling_coordinates_11d),
        "physical_parameters_by_name": dict(decoded.physical_parameters_by_name),
        "physical_values": [
            float(decoded.physical_parameters_by_name[name]) for name in decoded.parameter_names
        ],
        "draw_count": int(draw_count),
        "draw_index": int(draw_index) if mode == "draw" else None,
        "seed": int(seed),
        "leakage": getattr(posterior, "leakage", None),
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
