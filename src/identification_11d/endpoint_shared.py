"""Shared full-native, cross-cell endpoint SBI composition and training."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
import hashlib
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
    if "source_rpt_cycle" in entry and "start_rpt_cycle" in entry:
        if int(entry["source_rpt_cycle"]) != int(entry["start_rpt_cycle"]):
            raise ValueError("entry source_rpt_cycle and start_rpt_cycle disagree")
    src = int(
        entry.get(
            "source_rpt_cycle",
            entry.get(
                "start_rpt_cycle",
                scope.get("source_rpt_cycle", scope.get("start_rpt_cycle", 100)),
            ),
        )
    )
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
            "excluded_field_names": [],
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
    raw_excluded = raw.get("excluded_field_names", ())
    if isinstance(raw_excluded, (str, bytes)) or not isinstance(raw_excluded, Sequence):
        raise ValueError("condition_projection.excluded_field_names must be a sequence of field names")
    excluded = [str(name) for name in raw_excluded]
    if any(not name.strip() for name in excluded):
        raise ValueError("condition_projection.excluded_field_names must contain non-empty strings")
    return {
        "explicit": True,
        "mode": mode,
        "rank": None if rank is None else int(rank),
        "whiten": whiten,
        "near_constant_std_threshold": threshold,
        "excluded_field_names": excluded,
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
    if config.get("experiment") == EXPERIMENT_ABLATION and "initial_11d_coordinates" in entry:
        coordinates = np.asarray(entry["initial_11d_coordinates"], dtype=np.float64)
        if coordinates.shape != (11,) or not np.isfinite(coordinates).all():
            raise SharedEndpointInputError(
                f"cell {entry['cell_id']} explicit initial_11d_coordinates must be 11 finite floats"
            )
        source_path = config["source_contracts"].get(
            "source_11d_anchor_manifest",
            config["source_contracts"].get("source_11d_interval_index", ""),
        )
        return {
            "path": Path(source_path).as_posix(),
            "role": str(entry.get("source_11d_role", "mscc_continuous_native_chain")),
            "sampling_coordinates_11d": coordinates.tolist(),
            "coordinate_names": list(entry.get("coordinate_names", ())),
            "semantics": entry.get("source_11d_semantics", "continuous_mscc_chain"),
        }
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
    if "_expected_prior_seed" in entry:
        expected_seed = int(entry["_expected_prior_seed"])
    elif config is not None:
        expected_seed = _endpoint_seed(config, entry)
    else:
        expected_seed = seed_base + int(entry["cell_id"])
    allow_mixture = config is not None and config.get("experiment") == EXPERIMENT_ABLATION
    sampling_mode = summary.get("sampling_mode")
    mixture_modes = {"p_phys_ocv_mixture", "p_phys_stoich_mixture"}
    allowed_modes = ({"prior"} | mixture_modes) if allow_mixture else {"prior"}
    if summary.get("status") != "completed" or sampling_mode not in allowed_modes:
        raise SharedEndpointInputError(
            f"pool generation must complete in supported sampling mode ({sorted(allowed_modes)})"
        )
    if summary.get("candidate_count_requested") != expected_attempts or summary.get(
        "candidate_count_generated"
    ) != expected_attempts:
        raise SharedEndpointInputError("pool summary does not match attempts_per_endpoint")
    if not isinstance(prior, Mapping) or prior.get("seed") != expected_seed:
        raise SharedEndpointInputError(
            f"cell {entry['cell_id']} prior seed must follow the configured endpoint seed policy"
        )
    if sampling_mode in mixture_modes:
        expected_sampling = (
            "mixture_importance_within_physical_prior_domain"
            if sampling_mode == "p_phys_ocv_mixture"
            else "stoich_mixture_importance_within_physical_prior_domain"
        )
        if (
            prior.get("sampling") != expected_sampling
            or prior.get("solver_success_conditioned") is not False
            or not prior.get("tiers")
        ):
            raise SharedEndpointInputError(
                f"cell {entry['cell_id']} {sampling_mode} report failed unbiased domain check"
            )
    if prior.get("requested_count") not in (None, expected_attempts):
        raise SharedEndpointInputError(f"cell {entry['cell_id']} prior sample count differs from the fixed pool size")
    spec = summary.get("candidate_spec")
    registered = _read_candidate_spec(entry)
    if not isinstance(spec, Mapping):
        raise SharedEndpointInputError("pool summary lacks its per-cell candidate spec")
    is_mscc_ablation = allow_mixture and entry.get("protocol_source") == "mscc"
    spec_keys = (
        "cell_id", "start_rpt_cycle", "end_rpt_cycle",
        "candidate_role", "draw_index", "initial_11d_source",
    ) if is_mscc_ablation else (
        "cell_id", "start_rpt_cycle", "end_rpt_cycle", "protocol_code",
        "protocol_history", "candidate_role", "draw_index", "initial_11d_source",
    )
    for key in spec_keys:
        expected = registered.get(key)
        if spec.get(key) != expected:
            raise SharedEndpointInputError(
                f"cell {entry['cell_id']} generated candidate spec differs at {key}"
            )
    if is_mscc_ablation:
        for key in ("protocol_code", "protocol_history"):
            if spec.get(key) != entry.get(key):
                raise SharedEndpointInputError(
                    f"cell {entry['cell_id']} MSCC candidate spec differs from entry at {key}"
                )
    if not np.array_equal(
        np.asarray(spec.get("theta_log10"), dtype=np.float64),
        np.asarray(registered.get("theta_log10"), dtype=np.float64),
    ):
        raise SharedEndpointInputError(
            f"cell {entry['cell_id']} 7D values differ from its configured posterior draw 0"
        )
    accepted_proposals = (
        sum(int(c.get("accepted_count", 0)) for c in prior.get("components", ()))
        if sampling_mode in mixture_modes
        else prior.get("accepted_proposals")
    )
    result = {
        "sampling_mode": str(sampling_mode),
        "prior_seed": expected_seed,
        "candidate_count_requested": expected_attempts,
        "candidate_count_generated": expected_attempts,
        "prior_proposals_drawn": prior.get("proposals_drawn"),
        "prior_accepted_proposals": accepted_proposals,
        "candidate_spec_path": Path(entry["source_7d_spec_path"]).as_posix(),
        "candidate_role": registered.get("candidate_role"),
        "seven_d_draw_index": registered.get("draw_index"),
    }
    if sampling_mode in mixture_modes:
        result["mixture_tiers"] = prior.get("tiers")
        result["mixture_components"] = prior.get("components")
    return result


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

    if (
        config is not None
        and config.get("experiment") == EXPERIMENT_ABLATION
        and entry.get("protocol_source") == "mscc"
        and "observation_qv_path" in entry
    ):
        source_observation = _resolve_project_path(entry["observation_qv_path"])
        source_report = (
            _resolve_project_path(entry["observation_report_path"])
            if "observation_report_path" in entry
            else source_observation.with_name("report.json")
        )
    else:
        source_observation = (
            data_root / "LG_MJ1" / "observations" / f"cell_{cell_id}" / f"rpt_{configured_cycle}" / "observation_qv.npy"
        )
        source_report = source_observation.with_name("report.json")
    query_provenance = load_query_provenance(
        dataset,
        dataset_root=dataset_root,
        source_qv_path=source_observation,
        source_report_path=source_report,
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

    primary = {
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
        "sampling_sources": [sampling],
        "datasets": [dataset],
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
    extra_specs = entry.get("extra_pools")
    if extra_specs:
        for extra in extra_specs:
            extra_entry = {**entry, **extra, "extra_pools": ()}
            if "prior_seed" in extra:
                extra_entry["_expected_prior_seed"] = int(extra["prior_seed"])
            extra_root = _resolve_project_path(extra["pool_dir"])
            extra_attempts = int(extra.get("candidate_count", expected_attempts))
            extra_pool = _load_ready_pool(
                cell_id,
                extra_entry,
                extra_root,
                checkpoint_path,
                data_root,
                expected_attempts=extra_attempts,
                seed_base=seed_base,
                initial_11d=initial_11d,
                expected_initialization_semantics=expected_initialization_semantics,
                config=config,
            )
            if extra_pool.get("status") not in ("completed", "completed_with_failures"):
                return extra_pool
            extra_ds = extra_pool["dataset"]
            extra_cond = extra_pool["native_condition"]
            if (
                tuple(extra_ds.parameter_names) != tuple(dataset.parameter_names)
                or not np.array_equal(extra_ds.measured_condition_qv, dataset.measured_condition_qv)
                or tuple(extra_cond.field_names) != tuple(condition.field_names)
                or not np.array_equal(extra_cond.values, condition.values)
            ):
                raise SharedEndpointInputError(
                    f"cell {cell_id} extra_pool {extra_root} schema/condition differs from primary pool"
                )
            primary["expected_attempt_count"] += int(extra_pool["expected_attempt_count"])
            primary["actual_attempt_count"] += int(extra_pool["actual_attempt_count"])
            primary["success_count"] += int(extra_pool["success_count"])
            for k, v in extra_pool["attempt_status_counts"].items():
                primary["attempt_status_counts"][k] = primary["attempt_status_counts"].get(k, 0) + int(v)
            primary["datasets"].append(extra_ds)
            primary["sampling_sources"].append(extra_pool["sampling"])
        primary["status"] = (
            "completed"
            if primary["success_count"] == primary["expected_attempt_count"]
            else "completed_with_failures"
        )
    return primary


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
            "dataset", "datasets", "native_context", "native_condition"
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
            "expected_attempt_count": sum(
                int(pools[ep_key].get("expected_attempt_count", expected_attempts))
                for ep_key in group_keys
            ),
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
        "expected_attempt_count_total": sum(
            int(pools[ep_key].get("expected_attempt_count", expected_attempts))
            for ep_key in entries
        ),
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
        ds_list = tuple(pool.get("datasets") or (pool["dataset"],))
        ocv_list = []
        for dataset in ds_list:
            if tuple(dataset.parameter_names) != parameter_names:
                raise SharedEndpointInputError(f"endpoint {ep_key} 11D coordinate axis differs from p_phys")
            domain = domain_diagnostics(dataset.sampling_coordinates, prior_config)
            if not domain["valid"].all():
                raise SharedEndpointInputError(f"endpoint {ep_key} successful candidates leave the registered p_phys domain")
            ocv_list.append(np.asarray(domain["ocv_v"], dtype=np.float32))
        pool["ocv_v"] = np.concatenate(ocv_list, axis=0)

    train_sampling_lists = [
        list(pools[ep_key].get("sampling_sources") or (pools[ep_key].get("sampling", {}),))
        for ep_key in entries
        if entries[ep_key]["group"] == "train"
    ]
    mixture_spec = _build_combined_mixture_spec(train_sampling_lists, prior_config=prior_config)
    allowed_phases = _allowed_source_phases(config)
    train_keys = [ep_key for ep_key, ep in entries.items() if ep["group"] == "train"]
    train_conditions = [pools[ep_key]["native_condition"] for ep_key in train_keys]
    proj_settings = _condition_projection_settings(config)
    try:
        scaler_kwargs: dict[str, Any] = {"training_cell_ids": train_cell_ids}
        if proj_settings["near_constant_std_threshold"] != DEFAULT_NEAR_CONSTANT_STD_THRESHOLD:
            scaler_kwargs["near_constant_std_threshold"] = proj_settings["near_constant_std_threshold"]
        if proj_settings["excluded_field_names"]:
            scaler_kwargs["excluded_field_names"] = tuple(proj_settings["excluded_field_names"])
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
        theta_parts, x_parts, mask_parts, ocv_parts, mapping, query_inputs = [], [], [], [], [], {}
        group_row_id = 0
        group_keys = [ep_key for ep_key, ep in entries.items() if ep["group"] == group_name]
        for ep_key in group_keys:
            ep = entries[ep_key]
            cell_id = int(ep["cell_id"])
            _, target_rpt = _entry_rpt_cycles(config, ep)
            ds_list = tuple(pools[ep_key].get("datasets") or (pools[ep_key]["dataset"],))
            dataset = ds_list[0]
            theta = np.concatenate(
                [np.asarray(ds.sampling_coordinates, dtype=np.float32) for ds in ds_list],
                axis=0,
            )
            qv = np.ascontiguousarray(
                np.concatenate([ds.observations.reshape(-1, QV_OBSERVATION_DIM) for ds in ds_list], axis=0),
                dtype=np.float32,
            )
            native = np.repeat(scaled_conditions[ep_key][None, :], len(theta), axis=0)
            x = np.ascontiguousarray(np.concatenate((qv, native), axis=1), dtype=np.float32)
            if x.shape != (len(theta), expected_input_dim):
                raise SharedEndpointInputError(
                    f"endpoint {ep_key} did not assemble the fixed {expected_input_dim}D input"
                )
            mask_chunks = []
            cand_chunks = []
            for ds_idx, ds in enumerate(ds_list):
                diagnostics = getattr(ds, "diagnostics", None)
                if diagnostics is not None:
                    pm = np.asarray(
                        [
                            (int(diag.get("proposal_component_id", 0)) == 0 if ds_idx == 0 else False)
                            for diag in diagnostics
                        ],
                        dtype=bool,
                    )
                else:
                    pm = np.ones(len(ds.sampling_coordinates), dtype=bool)
                if pm.shape != (len(ds.sampling_coordinates),):
                    pm = np.ones(len(ds.sampling_coordinates), dtype=bool)
                mask_chunks.append(pm)
                cand_chunks.append(np.asarray(ds.candidate_ids, dtype=np.int64))
            prior_mask = np.concatenate(mask_chunks, axis=0)
            theta_parts.append(theta)
            x_parts.append(x)
            mask_parts.append(prior_mask)
            ocv_parts.append(np.asarray(pools[ep_key]["ocv_v"], dtype=np.float32))
            for row, candidate_id in enumerate(np.concatenate(cand_chunks, axis=0)):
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
        if not theta_parts:
            if config.get("experiment") != EXPERIMENT_ABLATION or group_name != "test":
                raise ValueError(f"group {group_name!r} contributed zero training/validation endpoints")
            group_inputs[group_name] = {
                "theta": np.empty((0, 11), dtype=np.float32),
                "x": np.empty((0, expected_input_dim), dtype=np.float32),
                "prior_mask": np.empty((0,), dtype=bool),
                "ocv_v": np.empty((0,), dtype=np.float32),
                "row_mapping": mapping,
                "query_inputs": query_inputs,
            }
        else:
            group_inputs[group_name] = {
                "theta": np.concatenate(theta_parts, axis=0),
                "x": np.concatenate(x_parts, axis=0),
                "prior_mask": np.concatenate(mask_parts, axis=0),
                "ocv_v": np.concatenate(ocv_parts, axis=0),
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
        "mixture_spec": mixture_spec,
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


def _mj1_ocv_torch(sto_n: Any, sto_p: Any) -> Any:
    """Vectorized PyTorch LG MJ1 OCV(sto_n, sto_p) matching lg_mj1_spec."""
    import torch

    sn = sto_n.to(dtype=torch.float64)
    sp = sto_p.to(dtype=torch.float64)
    a1, a2, a3, a4 = -2.09901437e+00, 6.35384968e+00, -2.38613565e+02, 2.52002108e+00
    a5, a6, a7, a8 = 6.37300924e+00, 2.94020752e-01, -6.26748326e-06, 1.47679135e+01
    b1, b2, b3 = 1.14019969e+00, -2.57294592e+01, 2.39521886e-02
    c1, c2, c3 = 1.95048580e+03, -3.24696837e+00, -1.40908634e+00
    d1, d2, d3 = 3.03950221e-02, -2.57729087e+01, -1.78695078e-01
    e1, e2, e3 = 2.54498737e+02, -4.45357904e+00, 2.11082141e+00
    f1, f2, f3 = 4.73190072e+02, -1.16490726e+01, 1.12036418e+00
    g1, g2, g3 = 3.53277403e+02, -3.68393711e+00, 3.44782030e+00
    h1, h2, h3 = 6.29679262e+02, -1.82156225e+02, 2.17594241e-02
    h4, h5, h6 = -1.43068638e-02, 6.71986256e+01, -4.69781321e-01
    u_n = (
        a1 * torch.exp(a2 * sn) + a3 + a4 * torch.exp(a5 * sn)
        + a6 * (sn - 0.55) ** 2 + a7 * torch.exp(a8 * sn)
        + b1 * torch.tanh(b2 * (sn + b3))
        + c1 * torch.tanh(c2 * (sn + c3))
        + d1 * torch.tanh(d2 * (sn + d3))
        + e1 * torch.tanh(e2 * (sn + e3))
        + f1 * torch.tanh(f2 * (sn + f3))
        + g1 * torch.tanh(g2 * (sn + g3))
        + h1 * torch.tanh(h2 * (sn + h3))
        + h4 * torch.atan(h5 * (sn + h6))
    )
    pa1, pa2 = -2.18493356e+02, 1.19712762e+02
    pb1, pb2, pb3 = 1.18752552e+02, -1.80371401e+00, -4.87054294e-01
    pc1, pc2, pc3 = 6.75715460e-02, 1.29537935e+01, -4.07723172e-01
    pd1, pd2, pd3 = 1.26951322e-01, 1.66532922e+01, -2.38124428e-01
    pe1, pe2, pe3 = -3.73311025e+00, 4.07914776e+00, -7.99705211e-01
    pf1, pf2, pf3 = 3.07216575e-01, -7.61133341e+01, -9.49909874e-01
    pg1, pg2, pg3 = 3.72655720e+02, 1.16916449e+00, -5.17062307e-01
    u_p = (
        pa1 * sp + pa2
        + pb1 * torch.tanh(pb2 * (sp + pb3))
        + pc1 * torch.tanh(pc2 * (sp + pc3))
        + pd1 * torch.tanh(pd2 * (sp + pd3))
        + pe1 * torch.tanh(pe2 * (sp + pe3))
        + pf1 * torch.tanh(pf2 * (sp + pf3))
        + pg1 * torch.tanh(pg2 * (sp + pg3))
    )
    return (u_p - u_n).to(dtype=sto_n.dtype)


def _build_combined_mixture_spec(
    train_sampling_lists: Sequence[Sequence[Mapping[str, Any]]],
    *,
    prior_config: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Pool exact analytical proposal density ratios across one or more sampling rounds."""
    all_sources = [src for src_list in train_sampling_lists for src in src_list]
    mixture_modes = {"p_phys_ocv_mixture", "p_phys_stoich_mixture"}
    if not all_sources or not all(s.get("sampling_mode") in mixture_modes for s in all_sources):
        return None
    total_attempts = sum(int(s["candidate_count_requested"]) for s in all_sources)
    if total_attempts <= 0:
        return None

    def _sig(comp: Mapping[str, Any]) -> tuple[Any, ...]:
        fl = None if comp.get("ocv_floor_v") is None else round(float(comp["ocv_floor_v"]), 8)
        qn = None if comp.get("qn_bounds_ah") is None else tuple(round(float(v), 8) for v in comp["qn_bounds_ah"])
        qp = None if comp.get("qp_bounds_ah") is None else tuple(round(float(v), 8) for v in comp["qp_bounds_ah"])
        return (fl, qn, qp)

    drawn_by_sig: dict[tuple[Any, ...], int] = {}
    acc_by_sig: dict[tuple[Any, ...], int] = {}
    weight_by_sig: dict[tuple[Any, ...], float] = {}
    for src in all_sources:
        src_share = float(int(src["candidate_count_requested"])) / float(total_attempts)
        for comp in src.get("mixture_components") or ():
            if comp.get("proposals_drawn") is None or int(comp["proposals_drawn"]) <= 0:
                continue
            sig = _sig(comp)
            drawn_by_sig[sig] = drawn_by_sig.get(sig, 0) + int(comp["proposals_drawn"])
            acc_by_sig[sig] = acc_by_sig.get(sig, 0) + int(comp["accepted_count"])
            weight_by_sig[sig] = weight_by_sig.get(sig, 0.0) + src_share * float(comp["weight"])

    base_sig = (None, None, None)
    if base_sig in drawn_by_sig and acc_by_sig.get(base_sig, 0) > 0:
        a0 = float(acc_by_sig[base_sig]) / float(drawn_by_sig[base_sig])
    elif prior_config is not None:
        from identification_11d.sbi_0p1c_prior import domain_diagnostics, validate_prior

        bounds = validate_prior(prior_config)
        draws = np.random.default_rng(0).uniform(bounds[:, 0], bounds[:, 1], (200000, 11))
        a0 = float(np.mean(domain_diagnostics(draws, prior_config)["valid"]))
    else:
        return None

    tiers = []
    for cid, sig in enumerate(sorted(drawn_by_sig, key=lambda s: (s[0] is not None, s[0] or 0.0, str(s[1]), str(s[2])))):
        drawn_n = int(drawn_by_sig[sig])
        acc_n = int(acc_by_sig[sig])
        if drawn_n <= 0 or acc_n <= 0:
            raise ValueError(f"mixture tier {sig} has nonpositive acceptance count ({acc_n}/{drawn_n})")
        ak = float(acc_n) / float(drawn_n)
        fl, qn, qp = sig
        is_base = fl is None and qn is None and qp is None
        tiers.append({
            "component_id": cid,
            "ocv_floor_v": fl,
            "qn_bounds_ah": None if qn is None else list(qn),
            "qp_bounds_ah": None if qp is None else list(qp),
            "weight": float(weight_by_sig[sig]),
            "relative_acceptance": (1.0 if is_base else (ak / a0)),
        })
    modes = {str(s.get("sampling_mode")) for s in all_sources}
    return {
        "sampling_mode": next(iter(modes)) if len(modes) == 1 else "combined_p_phys_mixture",
        "base_acceptance": float(a0),
        "tiers": tiers,
    }


def _p_phys_mixture_ratio_torch(
    theta: Any,
    *,
    bounds_t: Any,
    epse_n: float,
    epse_p: float,
    v_lb: float,
    v_ub: float,
    mixture_spec: Mapping[str, Any],
) -> Any:
    """Return proposal/p_phys density ratio r(theta) inside valid p_phys domain, 0 outside."""
    import torch
    from configs.cell_specs import lg_mj1_spec as mj1

    finite = torch.isfinite(theta).all(dim=-1)
    box_ok = finite & torch.all((theta >= bounds_t[:, 0]) & (theta <= bounds_t[:, 1]), dim=-1)
    geom_ok = box_ok & (theta[..., 7] + float(epse_n) <= 1.0) & (theta[..., 8] + float(epse_p) <= 1.0)
    sn = theta[..., 9].clamp(min=float(bounds_t[9, 0]), max=float(bounds_t[9, 1]))
    sp = theta[..., 10].clamp(min=float(bounds_t[10, 0]), max=float(bounds_t[10, 1]))
    ocv = _mj1_ocv_torch(sn, sp)
    valid = geom_ok & torch.isfinite(ocv) & (ocv >= float(v_lb)) & (ocv <= float(v_ub))
    needs_stoich = any(
        tier.get("qn_bounds_ah") is not None or tier.get("qp_bounds_ah") is not None
        for tier in mixture_spec["tiers"]
    )
    if needs_stoich:
        scale_n = float(mj1.CS_MAX_N * mj1.L_N * mj1.AREA * mj1.FARADAY) / 3600.0
        scale_p = float(mj1.CS_MAX_P * mj1.L_P * mj1.AREA * mj1.FARADAY) / 3600.0
        qn = theta[..., 7] * theta[..., 9] * scale_n
        qp = theta[..., 8] * (float(mj1.THETA_P_MAX) - theta[..., 10]) * scale_p
    else:
        qn = qp = None
    ratio = torch.zeros_like(ocv, dtype=torch.float32)
    for tier in mixture_spec["tiers"]:
        weight = float(tier["weight"])
        floor = tier.get("ocv_floor_v")
        qn_b = tier.get("qn_bounds_ah")
        qp_b = tier.get("qp_bounds_ah")
        rel_acc = float(tier["relative_acceptance"])
        if floor is None and qn_b is None and qp_b is None:
            ratio = ratio + weight
            continue
        in_tier = torch.ones_like(ocv, dtype=torch.bool)
        if floor is not None:
            in_tier = in_tier & (ocv >= float(floor))
        if qn_b is not None:
            in_tier = in_tier & (qn >= float(qn_b[0])) & (qn <= float(qn_b[1]))
        if qp_b is not None:
            in_tier = in_tier & (qp >= float(qp_b[0])) & (qp <= float(qp_b[1]))
        ratio = ratio + (weight / rel_acc) * in_tier.to(dtype=torch.float32)
    return torch.where(valid, ratio, torch.zeros_like(ratio))


def _p_phys_mixture_ratio_np(
    ocv_v: np.ndarray,
    mixture_spec: Mapping[str, Any],
    *,
    theta: np.ndarray | None = None,
) -> np.ndarray:
    """Compute proposal/p_phys density ratio r(theta) for valid rows from precomputed OCV (+ optional theta)."""
    ocv = np.asarray(ocv_v, dtype=np.float64)
    needs_stoich = any(
        tier.get("qn_bounds_ah") is not None or tier.get("qp_bounds_ah") is not None
        for tier in mixture_spec["tiers"]
    )
    if needs_stoich:
        if theta is None:
            raise ValueError("theta coordinates are required when mixture tiers include stoichiometric bounds")
        from identification_11d.endpoint_dataset import _mj1_stoich_capacities_np

        qn, qp = _mj1_stoich_capacities_np(theta)
    else:
        qn = qp = None
    ratio = np.zeros_like(ocv, dtype=np.float64)
    for tier in mixture_spec["tiers"]:
        weight = float(tier["weight"])
        floor = tier.get("ocv_floor_v")
        qn_b = tier.get("qn_bounds_ah")
        qp_b = tier.get("qp_bounds_ah")
        rel_acc = float(tier["relative_acceptance"])
        if floor is None and qn_b is None and qp_b is None:
            ratio = ratio + weight
            continue
        in_tier = np.ones_like(ocv, dtype=bool)
        if floor is not None:
            in_tier = in_tier & (ocv >= float(floor))
        if qn_b is not None:
            in_tier = in_tier & (qn >= float(qn_b[0])) & (qn <= float(qn_b[1]))
        if qp_b is not None:
            in_tier = in_tier & (qp >= float(qp_b[0])) & (qp <= float(qp_b[1]))
        ratio = ratio + (weight / rel_acc) * in_tier
    return np.asarray(ratio, dtype=np.float32)


def _compute_query_focus_weights(x: np.ndarray, query_focus: Mapping[str, Any] | None) -> np.ndarray:
    """Compute strictly x-only query importance focus weights g(x) >= 0."""
    if not isinstance(query_focus, Mapping) or not query_focus:
        return np.ones(len(x), dtype=np.float32)
    q_min = float(query_focus.get("q_min_ah", 2.60))
    v0_min = float(query_focus.get("v0_min_v", 4.14))
    high_w = float(query_focus.get("high_weight", 1.0))
    low_w = float(query_focus.get("low_weight", 1.0))
    if high_w <= 0.0 or low_w <= 0.0:
        raise ValueError("query_focus high_weight and low_weight must be positive")
    q_ah = x[:, 198] * 3.5
    v0_v = x[:, 1] * 1.7 + 2.5
    in_focus = (q_ah >= q_min) & (v0_v >= v0_min)
    return np.where(in_focus, high_w, low_w).astype(np.float32)


def _augment_condition_batch(
    batch: Sequence[Any],
    *,
    aug_generator: Any,
    condition_noise_std: float,
    condition_dropout_prob: float,
    v_curve_offset_std: float = 0.0,
    v_curve_point_noise_std: float = 0.0,
) -> tuple[Any, ...]:
    """Perturb condition slice (and optional V-curve shape, never Q) during training updates."""
    import torch

    theta_b, x_b, *rest = batch
    if x_b.shape[1] <= QV_OBSERVATION_DIM:
        raise ValueError("condition augmentation requires a non-empty appended condition slice")
    qv = x_b[:, :QV_OBSERVATION_DIM]
    if v_curve_offset_std > 0.0 or v_curve_point_noise_std > 0.0:
        qv = qv.clone()
        v_slice = qv[:, 1:QV_OBSERVATION_DIM:2]
        if v_curve_offset_std > 0.0:
            shift = torch.randn((x_b.shape[0], 1), generator=aug_generator, dtype=v_slice.dtype)
            v_slice = v_slice + float(v_curve_offset_std) * shift.to(v_slice.device)
        if v_curve_point_noise_std > 0.0:
            jitter = torch.randn(v_slice.shape, generator=aug_generator, dtype=v_slice.dtype)
            v_slice = v_slice + float(v_curve_point_noise_std) * jitter.to(v_slice.device)
        qv[:, 1:QV_OBSERVATION_DIM:2] = v_slice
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
    x_aug = torch.cat((qv, cond), dim=1)
    return (theta_b, x_aug, *rest)


def _batch_proposal_cv_loss(
    network: Any,
    theta_b: Any,
    x_b: Any,
    weight_b: Any,
    *,
    prior_bounds_t: Any,
    epse_n: float,
    epse_p: float,
    v_lb: float,
    v_ub: float,
    mixture_spec: Mapping[str, Any],
    cv_samples: int,
) -> Any:
    """Compute exact control-variate proposal-posterior NLL matching p_phys(theta|x)."""
    import torch

    log_q = network.log_prob(theta_b.unsqueeze(0), x_b).squeeze(0)
    with torch.no_grad():
        draws = _sample_endpoint_proposal_cv(
            network,
            (int(cv_samples),),
            x_b,
            context_label="proposal_cv_train",
        )
        r_valid = _p_phys_mixture_ratio_torch(
            draws,
            bounds_t=prior_bounds_t,
            epse_n=epse_n,
            epse_p=epse_p,
            v_lb=v_lb,
            v_ub=v_ub,
            mixture_spec=mixture_spec,
        )
        sum_r = r_valid.sum(dim=0)
        has_valid = sum_r > 0.0
        adv = torch.where(
            has_valid.unsqueeze(0),
            r_valid / sum_r.clamp_min(1e-12).unsqueeze(0) - (1.0 / float(cv_samples)),
            torch.zeros_like(r_valid),
        )
        need_cv = has_valid & (adv.abs().max(dim=0).values > 1e-6)
    cv_term = torch.zeros_like(log_q)
    if bool(need_cv.any()):
        log_q_draws = network.log_prob(draws[:, need_cv], x_b[need_cv])
        cv_term[need_cv] = (adv[:, need_cv].detach() * log_q_draws).sum(dim=0)
    return weight_b * (-log_q + cv_term)


def _install_endpoint_proposal_cv_spline_fallback(network: Any) -> None:
    """Attach an out-of-place float64 inverse retry to endpoint RQS transforms."""
    import torch
    from nflows.transforms.coupling import PiecewiseRationalQuadraticCouplingTransform

    for module in network.modules():
        if not isinstance(module, PiecewiseRationalQuadraticCouplingTransform):
            continue
        if getattr(module, "_endpoint_proposal_cv_float64_hooked", False):
            continue
        original_piecewise_cdf = module._piecewise_cdf

        def _piecewise_cdf_with_float64_retry(
            inputs: Any,
            transform_params: Any,
            inverse: bool = False,
            *,
            _original_piecewise_cdf: Any = original_piecewise_cdf,
        ) -> Any:
            if not inverse or inputs.dtype != torch.float32:
                return _original_piecewise_cdf(inputs, transform_params, inverse)
            # nflows scales width/height slices in place. Snapshot once before
            # the legacy call, then retry from this untouched pre-scaling copy.
            raw_params = transform_params.clone()
            try:
                return _original_piecewise_cdf(inputs, transform_params, inverse)
            except AssertionError as float32_error:
                if not inverse:
                    raise
                if not torch.isfinite(inputs).all() or not torch.isfinite(raw_params).all():
                    raise RuntimeError(
                        "endpoint RQS inverse inputs/logits are non-finite"
                    ) from float32_error
                try:
                    outputs64, logabsdet64 = _original_piecewise_cdf(
                        inputs.to(dtype=torch.float64),
                        raw_params.to(dtype=torch.float64),
                        inverse,
                    )
                except AssertionError as float64_error:
                    raise RuntimeError(
                        "endpoint RQS inverse assertion persisted in float64"
                    ) from float64_error
                outputs = outputs64.to(dtype=inputs.dtype)
                logabsdet = logabsdet64.to(dtype=inputs.dtype)
                if not torch.isfinite(outputs).all() or not torch.isfinite(logabsdet).all():
                    raise RuntimeError(
                        "endpoint RQS float64 retry returned non-finite values"
                    ) from float32_error
                return outputs, logabsdet

        module._piecewise_cdf = _piecewise_cdf_with_float64_retry
        module._endpoint_proposal_cv_float64_hooked = True


def _sample_endpoint_proposal_cv(
    network: Any,
    sample_shape: tuple[int, ...],
    condition: Any,
    *,
    context_label: str,
) -> Any:
    """Sample endpoint NSF draws with the proposal-CV RQS stability hook."""
    import torch

    if not torch.isfinite(condition).all():
        raise ValueError(f"{context_label}: proposal-CV condition contains non-finite values")
    _install_endpoint_proposal_cv_spline_fallback(network)
    try:
        draws = network.sample(sample_shape, condition=condition)
    except RuntimeError as exc:
        raise RuntimeError(f"{context_label}: {exc}") from exc
    if not torch.isfinite(draws).all():
        raise RuntimeError(f"{context_label}: proposal-CV sample returned non-finite draws")
    return draws


def _mean_eval_loss(
    inference: Any,
    val_theta: Any,
    val_x: Any,
    val_aux: Any,
    *,
    loss_args: Any,
    loss_mode: str = "round0",
    proposal_cv_ctx: Mapping[str, Any] | None = None,
    eval_seed: int = 12345,
) -> float:
    """Evaluate exact mean NLL on an internal validation tensor without gradients."""
    import torch

    total_sum = 0.0
    weight_sum = 0.0
    total_count = int(len(val_theta))
    inference._neural_net.eval()
    is_atomic = loss_mode == "atomic_proposal" or (
        loss_mode == "round0" and int(getattr(inference, "_round", 0)) > 0
    )
    uses_rng = is_atomic or loss_mode == "proposal_cv"
    if is_atomic and total_count > 1:
        min_chunk = max(2, int(getattr(inference, "_num_atoms", 2)))
        n_chunks = 1 if total_count <= 512 else max(1, min(math.ceil(total_count / 512), total_count // min_chunk))
        slices = [
            (int(idx[0]), int(idx[-1]) + 1)
            for idx in np.array_split(np.arange(total_count), n_chunks)
        ]
    else:
        slices = [(start, min(start + 512, total_count)) for start in range(0, total_count, 512)]
    dev_str = str(getattr(inference, "_device", "cpu"))
    devices = [inference._device] if dev_str.startswith("cuda") else []
    with torch.no_grad():
        with torch.random.fork_rng(devices=devices, enabled=uses_rng):
            if uses_rng:
                torch.manual_seed(int(eval_seed))
            for start, stop in slices:
                if loss_mode == "importance_weighted":
                    th_s = val_theta[start:stop].to(inference._device)
                    x_s = val_x[start:stop].to(inference._device)
                    w_s = val_aux[start:stop].to(inference._device).reshape(-1)
                    log_q = inference._neural_net.log_prob(th_s.unsqueeze(0), x_s).squeeze(0)
                    total_sum += float((w_s * (-log_q)).sum().detach().item())
                    weight_sum += float(w_s.sum().detach().item())
                elif loss_mode == "proposal_cv":
                    assert proposal_cv_ctx is not None
                    th_s = val_theta[start:stop].to(inference._device)
                    x_s = val_x[start:stop].to(inference._device)
                    w_s = val_aux[start:stop].to(inference._device).reshape(-1)
                    log_q = inference._neural_net.log_prob(th_s.unsqueeze(0), x_s).squeeze(0)
                    k_eval = int(proposal_cv_ctx["cv_samples"])
                    draws = _sample_endpoint_proposal_cv(
                        inference._neural_net,
                        (k_eval,),
                        x_s,
                        context_label="proposal_cv_validation",
                    )
                    r_valid = _p_phys_mixture_ratio_torch(
                        draws,
                        bounds_t=proposal_cv_ctx["prior_bounds_t"],
                        epse_n=float(proposal_cv_ctx["epse_n"]),
                        epse_p=float(proposal_cv_ctx["epse_p"]),
                        v_lb=float(proposal_cv_ctx["v_lb"]),
                        v_ub=float(proposal_cv_ctx["v_ub"]),
                        mixture_spec=proposal_cv_ctx["mixture_spec"],
                    )
                    w0_floor = min(
                        (
                            float(t["weight"])
                            for t in proposal_cv_ctx["mixture_spec"]["tiers"]
                            if t.get("ocv_floor_v") is None and t.get("qn_bounds_ah") is None and t.get("qp_bounds_ah") is None
                        ),
                        default=1e-3,
                    )
                    mean_r = r_valid.mean(dim=0).clamp_min(max(w0_floor, 1e-3) * 1e-3)
                    losses = w_s * (-log_q + torch.log(mean_r))
                    total_sum += float(losses.sum().detach().item())
                    weight_sum += float(w_s.sum().detach().item())
                else:
                    losses = inference._get_losses(
                        batch=(val_theta[start:stop], val_x[start:stop], val_aux[start:stop]),
                        loss_args=loss_args,
                    )
                    total_sum += float(losses.sum().detach().item())
                    weight_sum += float(stop - start)
    mean_val = total_sum / float(weight_sum if weight_sum > 0.0 else total_count)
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
    v_curve_offset_std: float = 0.0,
    v_curve_point_noise_std: float = 0.0,
    loss_mode: str = "round0",
    proposal_cv_ctx: Mapping[str, Any] | None = None,
    seed: int = 0,
    validation_theta: np.ndarray | None = None,
    validation_x: np.ndarray | None = None,
    validation_masks: np.ndarray | None = None,
    validation_weights: np.ndarray | None = None,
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
    if v_curve_offset_std < 0.0 or not math.isfinite(v_curve_offset_std):
        raise ValueError("v_curve_offset_std must be finite and non-negative")
    if v_curve_point_noise_std < 0.0 or not math.isfinite(v_curve_point_noise_std):
        raise ValueError("v_curve_point_noise_std must be finite and non-negative")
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
        or v_curve_offset_std > 0.0
        or v_curve_point_noise_std > 0.0
        or trainable_params is not None
        or validation_theta is not None
        or loss_mode in ("proposal_cv", "importance_weighted")
    )
    early_stop_summary: dict[str, Any] | None = None
    if use_custom_loop:
        import torch
        from torch.nn.utils import clip_grad_norm_

        clip_params = list(inference._neural_net.parameters()) if trainable_params is None else list(trainable_params)
        if weight_anchor > 0.0 and anchor_params is None:
            raise ValueError("anchor_params is required when weight_anchor > 0")
        has_aug = (
            condition_noise_std > 0.0
            or condition_dropout_prob > 0.0
            or v_curve_offset_std > 0.0
            or v_curve_point_noise_std > 0.0
        )
        aug_generator = torch.Generator(device="cpu").manual_seed(int(seed) + 9973) if has_aug else None
        val_tensors = None
        best_val_loss = math.inf
        best_update = 0
        best_state_dict: dict[str, Any] | None = None
        val_history: list[dict[str, Any]] = []
        if validation_theta is not None and validation_x is not None:
            val_th_t = torch.as_tensor(np.ascontiguousarray(validation_theta), dtype=torch.float32)
            val_x_t = torch.as_tensor(np.ascontiguousarray(validation_x), dtype=torch.float32)
            if loss_mode in ("proposal_cv", "importance_weighted"):
                if validation_weights is not None:
                    val_aux_t = torch.as_tensor(
                        np.ascontiguousarray(validation_weights, dtype=np.float32).reshape(-1),
                        dtype=torch.float32,
                    )
                else:
                    val_aux_t = torch.ones((len(val_th_t),), dtype=torch.float32)
            elif validation_masks is not None:
                val_aux_t = torch.as_tensor(
                    np.ascontiguousarray(validation_masks, dtype=bool).reshape(-1, 1), dtype=torch.bool
                )
            else:
                val_aux_t = torch.ones((len(val_th_t), 1), dtype=torch.bool)
            val_tensors = (val_th_t, val_x_t, val_aux_t)
            best_val_loss = _mean_eval_loss(
                inference,
                *val_tensors,
                loss_args=loss_args,
                loss_mode=loss_mode,
                proposal_cv_ctx=proposal_cv_ctx,
            )
            best_state_dict = {k: v.detach().cpu().clone() for k, v in inference._neural_net.state_dict().items()}
            val_history.append({"update": 0, "val_nll": float(best_val_loss)})

        for step_idx, batch in enumerate(_exact_update_batches(loader, updates), start=1):
            if aug_generator is not None:
                batch = _augment_condition_batch(
                    batch,
                    aug_generator=aug_generator,
                    condition_noise_std=condition_noise_std,
                    condition_dropout_prob=condition_dropout_prob,
                    v_curve_offset_std=v_curve_offset_std,
                    v_curve_point_noise_std=v_curve_point_noise_std,
                )
            inference._neural_net.train()
            inference.optimizer.zero_grad()
            if loss_mode == "importance_weighted":
                th_b = batch[0].to(inference._device)
                x_b = batch[1].to(inference._device)
                w_b = batch[2].to(inference._device).reshape(-1)
                log_q = inference._neural_net.log_prob(th_b.unsqueeze(0), x_b).squeeze(0)
                nll = torch.mean(w_b * (-log_q))
            elif loss_mode == "proposal_cv":
                assert proposal_cv_ctx is not None
                th_b = batch[0].to(inference._device)
                x_b = batch[1].to(inference._device)
                w_b = batch[2].to(inference._device).reshape(-1)
                nll = torch.mean(
                    _batch_proposal_cv_loss(
                        inference._neural_net,
                        th_b,
                        x_b,
                        w_b,
                        prior_bounds_t=proposal_cv_ctx["prior_bounds_t"],
                        epse_n=float(proposal_cv_ctx["epse_n"]),
                        epse_p=float(proposal_cv_ctx["epse_p"]),
                        v_lb=float(proposal_cv_ctx["v_lb"]),
                        v_ub=float(proposal_cv_ctx["v_ub"]),
                        mixture_spec=proposal_cv_ctx["mixture_spec"],
                        cv_samples=int(proposal_cv_ctx["cv_samples"]),
                    )
                )
            else:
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
                val_nll = _mean_eval_loss(
                    inference,
                    *val_tensors,
                    loss_args=loss_args,
                    loss_mode=loss_mode,
                    proposal_cv_ctx=proposal_cv_ctx,
                )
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
    v_curve_offset_std: float = 0.0,
    v_curve_point_noise_std: float = 0.0,
    trainable_scope: str = "all",
    validation_theta: np.ndarray | None = None,
    validation_x: np.ndarray | None = None,
    validation_masks: np.ndarray | None = None,
    validation_weights: np.ndarray | None = None,
    eval_interval: int = 5,
    loss_mode: str = "round0",
    prior_masks: np.ndarray | None = None,
    sample_weights: np.ndarray | None = None,
    proposal_cv_ctx: Mapping[str, Any] | None = None,
    num_atoms: int = 64,
) -> tuple[Any, list[float], dict[str, Any]]:
    """Use registered NPE_C round-0 or proposal-corrected updates, stopping after ``updates`` batches."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from torch.utils.data.sampler import SubsetRandomSampler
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
    if loss_mode not in ("round0", "atomic_proposal", "proposal_cv", "importance_weighted"):
        raise ValueError(f"unsupported loss_mode: {loss_mode!r}")
    if isinstance(num_atoms, bool) or int(num_atoms) < 2:
        raise ValueError("num_atoms must be an integer >= 2")
    if loss_mode == "proposal_cv" and proposal_cv_ctx is None:
        raise ValueError("loss_mode='proposal_cv' requires proposal_cv_ctx")
    expected_x_dim = int(spec.get("observation_dim", EXPECTED_INPUT_DIMENSION))
    theta = np.asarray(theta, dtype=np.float32)
    x = np.asarray(x, dtype=np.float32)
    if theta.ndim != 2 or theta.shape[1] != 11 or x.shape != (len(theta), expected_x_dim):
        raise ValueError(
            f"shared training inputs must be matching (N,11) and (N,{expected_x_dim}) arrays"
        )
    if not np.isfinite(theta).all() or not np.isfinite(x).all():
        raise ValueError("shared training inputs must be finite")
    if prior_masks is not None:
        prior_masks_arr = np.asarray(prior_masks, dtype=bool).reshape(-1)
        if prior_masks_arr.shape != (len(theta),):
            raise ValueError(f"prior_masks must have shape ({len(theta)},)")
        if loss_mode == "round0" and not prior_masks_arr.all():
            raise ValueError("non-prior proposal samples require atomic_proposal/proposal_cv/importance_weighted")
    else:
        prior_masks_arr = None
    if sample_weights is not None:
        sample_weights_arr = np.asarray(sample_weights, dtype=np.float32).reshape(-1)
        if sample_weights_arr.shape != (len(theta),) or not np.isfinite(sample_weights_arr).all() or np.any(sample_weights_arr < 0.0):
            raise ValueError(f"sample_weights must be finite non-negative ({len(theta)},)")
    else:
        sample_weights_arr = np.ones(len(theta), dtype=np.float32)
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
        if validation_masks is not None:
            validation_masks = np.asarray(validation_masks, dtype=bool).reshape(-1)
            if validation_masks.shape != (len(validation_theta),):
                raise ValueError(f"validation_masks must have shape ({len(validation_theta)},)")
        if validation_weights is not None:
            validation_weights = np.asarray(validation_weights, dtype=np.float32).reshape(-1)
            if validation_weights.shape != (len(validation_theta),) or not np.isfinite(validation_weights).all():
                raise ValueError(f"validation_weights must have shape ({len(validation_theta)},)")
    elif validation_masks is not None or validation_weights is not None:
        raise ValueError("validation_masks/validation_weights require validation_theta and validation_x")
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
    effective_batch = min(batch_size, len(theta))
    if loss_mode == "atomic_proposal":
        if effective_batch < 2:
            raise ValueError("atomic_proposal loss requires batch size >= 2")
        inference._round = 1
        inference.use_non_atomic_loss = False
        inference._num_atoms = min(int(num_atoms), effective_batch)
        inference._use_combined_loss = prior_masks_arr is not None and bool(prior_masks_arr.any())
    else:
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
    if loss_mode in ("proposal_cv", "importance_weighted"):
        weights_tensor = torch.as_tensor(np.ascontiguousarray(sample_weights_arr).reshape(-1), dtype=torch.float32)
        dataset = TensorDataset(theta_tensor, x_tensor, weights_tensor)
        loader = DataLoader(
            dataset,
            batch_size=effective_batch,
            drop_last=True,
            sampler=SubsetRandomSampler(list(range(len(theta)))),
        )
    elif prior_masks_arr is not None:
        masks_tensor = torch.as_tensor(np.ascontiguousarray(prior_masks_arr).reshape(-1, 1), dtype=torch.bool)
        dataset = TensorDataset(theta_tensor, x_tensor, masks_tensor)
        loader = DataLoader(
            dataset,
            batch_size=effective_batch,
            drop_last=True,
            sampler=SubsetRandomSampler(list(range(len(theta)))),
        )
    else:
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
            v_curve_offset_std=v_curve_offset_std,
            v_curve_point_noise_std=v_curve_point_noise_std,
            loss_mode=loss_mode,
            proposal_cv_ctx=proposal_cv_ctx,
            seed=seed,
            validation_theta=validation_theta,
            validation_x=validation_x,
            validation_masks=validation_masks,
            validation_weights=validation_weights,
            eval_interval=eval_interval,
        )
    finally:
        for param in inference._neural_net.parameters():
            param.requires_grad_(True)
    if loss_mode == "proposal_cv":
        loss_terms = ["exact self-normalized proposal-posterior control-variate NLL"]
    elif loss_mode == "importance_weighted":
        loss_terms = ["exact closed-form importance-weighted p_phys MLE"]
    elif loss_mode == "atomic_proposal":
        loss_terms = ["registered atomic proposal SNPE-C NLL"]
    else:
        loss_terms = ["registered round-0 SNPE-C conditional NLL"]
    if loss_mode == "atomic_proposal" and getattr(inference, "_use_combined_loss", False):
        loss_terms.append("prior-component combined MLE regularizer")
    if weight_anchor > 0.0:
        loss_terms.append("quadratic weight anchor")
    if weight_decay > 0.0:
        loss_terms.append("AdamW weight decay")
    if condition_noise_std > 0.0:
        loss_terms.append("condition Gaussian noise")
    if condition_dropout_prob > 0.0:
        loss_terms.append("condition dropout")
    if v_curve_offset_std > 0.0 or v_curve_point_noise_std > 0.0:
        loss_terms.append("V-curve perturbation")
    return inference._neural_net, losses, {
        **update_stats,
        "loss_mode": loss_mode,
        "num_atoms": int(inference._num_atoms) if loss_mode == "atomic_proposal" else None,
        "proposal_cv_samples": int(proposal_cv_ctx["cv_samples"]) if loss_mode == "proposal_cv" and proposal_cv_ctx else None,
        "use_combined_loss": bool(getattr(inference, "_use_combined_loss", False))
        if loss_mode == "atomic_proposal"
        else False,
        "training_batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_anchor": float(weight_anchor),
        "weight_decay": float(weight_decay),
        "lr_schedule": lr_schedule,
        "condition_noise_std": float(condition_noise_std),
        "condition_dropout_prob": float(condition_dropout_prob),
        "v_curve_offset_std": float(v_curve_offset_std),
        "v_curve_point_noise_std": float(v_curve_point_noise_std),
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
        v_curve_offset_std = 0.0
        v_curve_point_noise_std = 0.0
        loss_mode = "round0"
        num_atoms = 64
        proposal_cv_samples = 8
        query_focus = None
        early_stopping = False
        eval_interval = 5
        flow_spec_base = recipe["flow"]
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
        v_curve_offset_std = float(training_config.get("v_curve_offset_std", 0.0))
        v_curve_point_noise_std = float(training_config.get("v_curve_point_noise_std", 0.0))
        loss_mode = str(training_config.get("loss_mode", "round0"))
        num_atoms = int(training_config.get("num_atoms", 64))
        proposal_cv_samples = int(training_config.get("proposal_cv_samples", 8))
        query_focus = training_config.get("query_focus")
        early_stopping = bool(training_config.get("early_stopping", False))
        eval_interval = int(training_config.get("eval_interval", 200))
        flow_spec_base = dict(recipe["flow"])
        flow_overrides = config.get("flow")
        if isinstance(flow_overrides, Mapping):
            for k, v in flow_overrides.items():
                if k == "embedding" and isinstance(v, Mapping):
                    base_emb = flow_spec_base.get("embedding", {})
                    if v.get("kind") and v.get("kind") != base_emb.get("kind"):
                        flow_spec_base["embedding"] = dict(v)
                    else:
                        flow_spec_base["embedding"] = {**base_emb, **v}
                else:
                    flow_spec_base[k] = v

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
        flow_spec_base,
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
    val_inputs = prepared["groups"]["validation"]
    sample_weights = None
    validation_weights = None
    proposal_cv_ctx = None
    if loss_mode in ("proposal_cv", "importance_weighted"):
        from configs.cell_specs import lg_mj1_spec as mj1
        from identification_11d.sbi_0p1c_prior import validate_prior

        mixture_spec = prepared.get("mixture_spec")
        if mixture_spec is None:
            if not np.all(train_inputs.get("prior_mask", True)):
                raise ValueError(f"loss_mode={loss_mode!r} requires mixture_spec for non-prior pools")
            mixture_spec = {
                "sampling_mode": "prior",
                "tiers": [{"component_id": 0, "ocv_floor_v": None, "weight": 1.0, "relative_acceptance": 1.0}],
            }
        g_train = _compute_query_focus_weights(train_inputs["x"], query_focus)
        g_scale = float(np.mean(g_train))
        g_train = (g_train / g_scale).astype(np.float32)
        g_val = (_compute_query_focus_weights(val_inputs["x"], query_focus) / g_scale).astype(np.float32)
        if loss_mode == "importance_weighted":
            r_train = _p_phys_mixture_ratio_np(train_inputs["ocv_v"], mixture_spec, theta=train_inputs["theta"])
            r_val = _p_phys_mixture_ratio_np(val_inputs["ocv_v"], mixture_spec, theta=val_inputs["theta"])
            w_train = (g_train / r_train).astype(np.float32)
            iw_scale = float(np.mean(w_train))
            sample_weights = (w_train / iw_scale).astype(np.float32)
            validation_weights = ((g_val / r_val) / iw_scale).astype(np.float32)
        else:
            sample_weights = g_train
            validation_weights = g_val
            bounds_np = validate_prior(prior_config)
            proposal_cv_ctx = {
                "prior_bounds_t": torch.as_tensor(bounds_np, dtype=torch.float32, device=device),
                "epse_n": float(mj1.EPSE_N),
                "epse_p": float(mj1.EPSE_P),
                "v_lb": float(mj1.V_CUT_LB),
                "v_ub": float(mj1.V_CUT_UB),
                "mixture_spec": mixture_spec,
                "cv_samples": int(proposal_cv_samples),
            }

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
        v_curve_offset_std=v_curve_offset_std,
        v_curve_point_noise_std=v_curve_point_noise_std,
        loss_mode=loss_mode,
        prior_masks=train_inputs.get("prior_mask") if loss_mode == "atomic_proposal" else None,
        sample_weights=sample_weights,
        proposal_cv_ctx=proposal_cv_ctx,
        num_atoms=num_atoms,
        validation_theta=val_inputs["theta"] if early_stopping else None,
        validation_x=val_inputs["x"] if early_stopping else None,
        validation_masks=(
            val_inputs.get("prior_mask")
            if early_stopping and loss_mode == "atomic_proposal"
            else None
        ),
        validation_weights=validation_weights if early_stopping else None,
        eval_interval=eval_interval,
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
        if len(prepared["groups"][group_name]["theta"]) == 0:
            group_evaluations[group_name] = {
                "count": 0,
                "skipped_reason": "held_out_for_p2d_replay_only",
            }
            continue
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


SUPPORTED_CAPACITY_SURROGATE_SCHEMAS = (
    "baseline_14d",
    "qeq_local_phys",
    "q25_local_phys_mmse",
)
QUANTILE_90_10_NORMAL_SPAN = 2.5631031310892007
_LEGACY_14D_SURROGATE_SCHEMA = (
    "theta_11d + accessible_fraction + eps_s_n*theta_n + eps_s_p*(1-theta_p)"
)


def compute_file_sha256(path: str | Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    resolved = Path(path).expanduser().resolve()
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_canonical_real_split() -> tuple[set[int], set[int], set[int]]:
    split_path = (PROJECT_ROOT / "configs/internal/sbi_0p1c_real_split.json").resolve()
    split_doc = json.loads(split_path.read_text(encoding="utf-8"))
    groups = split_doc.get("cell_ids")
    if not isinstance(groups, Mapping):
        raise ValueError("canonical split config lacks cell_ids")
    dev = {int(c) for c in groups.get("development", ())}
    val = {int(c) for c in groups.get("validation", ())}
    test = {int(c) for c in groups.get("test", ())}
    if not dev or not val or not test or (dev & val) or (dev & test) or (val & test):
        raise ValueError("canonical split cell groups are invalid or overlapping")
    return dev, val, test


def _assert_not_dummy_regressor(estimator: Any) -> None:
    from sklearn.dummy import DummyRegressor
    from sklearn.pipeline import Pipeline

    if isinstance(estimator, DummyRegressor):
        raise ValueError("bare or wrapped DummyRegressor surrogates are forbidden")
    if isinstance(estimator, Pipeline):
        for _, step in estimator.steps:
            _assert_not_dummy_regressor(step)


def build_selector_identity(
    *,
    eleven_d_mode: str,
    feature_schema: str | None = None,
    surrogate_sha256: str | None = None,
    surrogate_path: str | Path | None = None,
) -> dict[str, Any]:
    """Construct canonical frozen selector_identity metadata."""
    mode = str(eleven_d_mode)
    if mode not in {"capacity_weighted_medoid", "capacity_anchored"}:
        return {
            "eleven_d_mode": mode,
            "feature_schema": None,
            "surrogate_sha256": None,
            "surrogate_path": None,
        }
    if feature_schema not in SUPPORTED_CAPACITY_SURROGATE_SCHEMAS:
        raise ValueError(
            f"{mode} selector_identity requires feature_schema in "
            f"{SUPPORTED_CAPACITY_SURROGATE_SCHEMAS}, got {feature_schema!r}"
        )
    if not isinstance(surrogate_sha256, str) or len(surrogate_sha256) != 64:
        raise ValueError(f"{mode} selector_identity requires valid surrogate_sha256")
    resolved_path = None if surrogate_path is None else str(Path(surrogate_path).expanduser().resolve())
    return {
        "eleven_d_mode": mode,
        "feature_schema": str(feature_schema),
        "surrogate_sha256": str(surrogate_sha256),
        "surrogate_path": resolved_path,
    }


def load_validated_capacity_surrogate(surrogate_path: str | Path) -> dict[str, Any]:
    """Load a capacity surrogate bundle or sidecar-verified joblib with fail-closed provenance checks."""
    import joblib

    resolved = Path(surrogate_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"capacity surrogate not found: {resolved}")
    actual_sha256 = compute_file_sha256(resolved)
    try:
        loaded = joblib.load(resolved)
    except Exception as exc:
        raise ValueError(f"failed to load capacity surrogate joblib {resolved}: {exc}") from exc

    sidecar_path = resolved.with_suffix(".json")
    sidecar_meta: dict[str, Any] | None = None
    if sidecar_path.is_file():
        raw_sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if not isinstance(raw_sidecar, Mapping):
            raise ValueError(f"capacity surrogate sidecar must be a JSON object: {sidecar_path}")
        sidecar_meta = dict(raw_sidecar)

    if isinstance(loaded, Mapping):
        if "estimator" not in loaded:
            raise ValueError(f"structured surrogate bundle lacks 'estimator': {resolved}")
        estimator = loaded["estimator"]
        meta = dict(loaded)
        if sidecar_meta is not None:
            sidecar_sha = sidecar_meta.get("surrogate_sha256")
            if not isinstance(sidecar_sha, str) or sidecar_sha != actual_sha256:
                raise ValueError(
                    f"surrogate sidecar SHA-256 mismatch for {resolved}: "
                    f"expected {actual_sha256}, got {sidecar_sha!r}"
                )
            for key in ("feature_schema", "train_cells", "zero_validation_leakage", "zero_test_leakage"):
                if key in sidecar_meta and key in meta and sidecar_meta[key] != meta[key]:
                    raise ValueError(f"surrogate bundle and sidecar disagree at {key!r}")
            meta = {**meta, **sidecar_meta}
        is_legacy_14d = False
    else:
        if sidecar_meta is None:
            raise ValueError(
                f"capacity surrogate lacks paired provenance sidecar JSON: {sidecar_path}"
            )
        estimator = loaded
        meta = sidecar_meta
        raw_schema = meta.get("feature_schema")
        is_legacy_14d = (
            raw_schema == _LEGACY_14D_SURROGATE_SCHEMA
            and meta.get("feature_dim") == 14
            and isinstance(meta.get("estimator"), str)
            and "HistGradientBoostingRegressor" in meta["estimator"]
        )
        recorded_sha = meta.get("surrogate_sha256")
        if is_legacy_14d:
            if recorded_sha is not None and recorded_sha != actual_sha256:
                raise ValueError(
                    f"legacy surrogate sidecar SHA-256 mismatch for {resolved}"
                )
        else:
            if not isinstance(recorded_sha, str) or recorded_sha != actual_sha256:
                raise ValueError(
                    f"capacity surrogate SHA-256 missing or mismatched in {sidecar_path}: "
                    f"expected {actual_sha256}, got {recorded_sha!r}"
                )

    if not hasattr(estimator, "predict"):
        raise ValueError(f"capacity surrogate estimator lacks .predict(): {resolved}")
    _assert_not_dummy_regressor(estimator)

    raw_schema = meta.get("feature_schema")
    feature_schema = "baseline_14d" if is_legacy_14d else raw_schema
    if feature_schema not in SUPPORTED_CAPACITY_SURROGATE_SCHEMAS:
        raise ValueError(
            f"unsupported surrogate feature_schema {raw_schema!r}; "
            f"expected one of {SUPPORTED_CAPACITY_SURROGATE_SCHEMAS}"
        )

    if meta.get("zero_validation_leakage") is not True:
        raise ValueError("capacity surrogate must explicitly certify zero_validation_leakage=true")
    if meta.get("zero_test_leakage") is not True:
        raise ValueError("capacity surrogate must explicitly certify zero_test_leakage=true")
    if meta.get("validation_overlap_count", 0) != 0 or meta.get("test_overlap_count", 0) != 0:
        raise ValueError("capacity surrogate reports non-zero validation or test overlap")

    raw_cells = meta.get("train_cells")
    if (
        not isinstance(raw_cells, Sequence)
        or isinstance(raw_cells, (str, bytes))
        or len(raw_cells) == 0
        or any(isinstance(c, bool) or not isinstance(c, int) for c in raw_cells)
    ):
        raise ValueError("capacity surrogate must declare non-empty integer train_cells")
    train_cells = {int(c) for c in raw_cells}
    canonical_dev, canonical_val, canonical_test = _load_canonical_real_split()
    if (
        not train_cells.issubset(canonical_dev)
        or not train_cells.isdisjoint(canonical_val)
        or not train_cells.isdisjoint(canonical_test)
    ):
        raise ValueError(
            "capacity surrogate train_cells must be a strict subset of canonical development cells "
            "with zero validation/test intersection"
        )

    expected_dim = 14 if feature_schema == "baseline_14d" else 41
    declared_dim = meta.get("feature_dim")
    if declared_dim is not None:
        if isinstance(declared_dim, bool) or not isinstance(declared_dim, int) or int(declared_dim) != expected_dim:
            raise ValueError(
                f"capacity surrogate declares feature_dim={declared_dim!r}, "
                f"but schema {feature_schema!r} requires {expected_dim}"
            )
    declared_target = meta.get("prediction_target")
    q10_estimator: Any | None = None
    q90_estimator: Any | None = None
    if feature_schema == "qeq_local_phys":
        if declared_target != "Q_P2D - Q_eq_bounded":
            raise ValueError(
                f"qeq_local_phys surrogate must declare prediction_target='Q_P2D - Q_eq_bounded', "
                f"got {declared_target!r}"
            )
    elif feature_schema == "q25_local_phys_mmse":
        if declared_target != "Q_P2D - q_25_bounded":
            raise ValueError(
                f"q25_local_phys_mmse surrogate must declare prediction_target='Q_P2D - q_25_bounded', "
                f"got {declared_target!r}"
            )
        if not isinstance(loaded, Mapping):
            raise ValueError(
                f"q25_local_phys_mmse surrogate must be a structured mapping bundle: {resolved}"
            )
        q10_estimator = loaded.get("q10_estimator")
        q90_estimator = loaded.get("q90_estimator")
        for label, q_est in (("q10_estimator", q10_estimator), ("q90_estimator", q90_estimator)):
            if q_est is None or not hasattr(q_est, "predict"):
                raise ValueError(f"q25_local_phys_mmse bundle lacks valid {label}: {resolved}")
            _assert_not_dummy_regressor(q_est)
            q_nf = getattr(q_est, "n_features_in_", None)
            if q_nf is not None and int(q_nf) != expected_dim:
                raise ValueError(
                    f"capacity surrogate {label} expects {q_nf} features, "
                    f"but schema {feature_schema!r} produces {expected_dim}"
                )
    elif declared_target is not None and declared_target not in {"Q_P2D", "q_p2d", "q_p2d_ah"}:
        raise ValueError(
            f"baseline_14d surrogate declares incompatible prediction_target={declared_target!r}"
        )

    n_features = getattr(estimator, "n_features_in_", None)
    if n_features is not None and int(n_features) != expected_dim:
        raise ValueError(
            f"capacity surrogate estimator expects {n_features} features, "
            f"but schema {feature_schema!r} produces {expected_dim}"
        )

    bundle = {
        "estimator": estimator,
        "feature_schema": str(feature_schema),
        "surrogate_sha256": actual_sha256,
        "surrogate_path": str(resolved),
        "train_cells": sorted(train_cells),
        "metadata": meta,
    }
    if q10_estimator is not None and q90_estimator is not None:
        bundle["q10_estimator"] = q10_estimator
        bundle["q90_estimator"] = q90_estimator
    return bundle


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
    seed_mode: str = "fixed",
    device: str = "cpu",
    max_sampling_time_s: float = 600.0,
    allow_any_full_charge_cycle: bool = False,
    posterior_loader: Any | None = None,
    draw_sampler: Any | None = None,
    capacity_surrogate_path: str | Path | None = None,
    capacity_scale_ah: float = 0.005,
) -> dict[str, Any]:
    """Infer 11D parameters conditioned on live NativeEndpointContext + 0.1C Q-V."""
    from identification_11d.endpoint_sbi import decode_endpoint_11d_candidate
    from identification_11d.sbi_0p1c_posterior import physical_domain_mask
    from identification_11d.endpoint_evaluation import (
        _CountingPosterior,
        bounded_posterior_draws,
        capacity_features,
        deterministic_endpoint_seed,
        select_capacity_anchored,
        select_capacity_weighted_medoid,
        select_in_domain_medoid,
    )
    from identification_11d.layer2_qeq import (
        build_layer2_feature_matrix,
        compute_quasi_static_capacity_window,
        extract_context_local_summary,
    )
    from data_processing.mj1_raw_qv import load_config as load_prior_config

    surrogate_modes = {"capacity_weighted_medoid", "capacity_anchored"}
    if mode not in {"draw", "posterior_mean", "in_domain_medoid", *surrogate_modes}:
        raise ValueError(
            "eleven_d_mode must be 'draw', 'posterior_mean', 'in_domain_medoid', "
            f"'capacity_weighted_medoid', or 'capacity_anchored', got {mode!r}"
        )
    surrogate_path: Path | None = None
    surrogate_bundle: dict[str, Any] | None = None
    if mode in surrogate_modes:
        if capacity_surrogate_path is None:
            raise ValueError(f"{mode} requires capacity_surrogate_path")
        surrogate_path = Path(capacity_surrogate_path).expanduser().resolve()
        surrogate_bundle = load_validated_capacity_surrogate(surrogate_path)
    if seed_mode not in ("fixed", "per_endpoint_hash"):
        raise ValueError(f"seed_mode must be 'fixed' or 'per_endpoint_hash', got {seed_mode!r}")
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
    effective_seed = int(seed)
    if seed_mode == "per_endpoint_hash":
        try:
            cell_id = context.cell_id
            rpt_cycle = context.rpt_cycle
        except AttributeError as exc:
            raise ValueError("per_endpoint_hash requires context.cell_id and context.rpt_cycle") from exc
        effective_seed = deterministic_endpoint_seed(
            cell_id=cell_id, rpt_cycle=rpt_cycle, base_seed=int(seed)
        )
    draws, rejection_report = sampler(
        posterior,
        query_x,
        count=int(draw_count),
        seed=effective_seed,
        max_time_s=float(max_sampling_time_s),
    )
    draws_arr = np.asarray(draws, dtype=np.float64)
    if draws_arr.ndim != 2 or draws_arr.shape[0] < int(draw_count) or draws_arr.shape[1] != 11:
        raise RuntimeError(f"conditional 11D bounded sampling failed: {rejection_report}")

    selected_index = None
    selected_original_draw_index = None
    medoid_report = None
    predicted_capacity_ah: np.ndarray | None = None
    predicted_sigma_ah: np.ndarray | None = None
    quantile_crossed_mask: np.ndarray | None = None
    qeq_window: dict[str, np.ndarray] | None = None
    option_h_applied = False
    option_h_kinetic_median_7d: np.ndarray | None = None
    option_h_valid_indices: np.ndarray | None = None
    if mode == "draw":
        coords = draws_arr[int(draw_index)]
        summary_role = "bounded_posterior_draw"
        selector_identity = build_selector_identity(eleven_d_mode=mode)
    elif mode == "posterior_mean":
        coords = np.mean(draws_arr, axis=0)
        summary_role = "bounded_posterior_sample_mean"
        selector_identity = build_selector_identity(eleven_d_mode=mode)
    elif mode == "in_domain_medoid":
        coords, selected_index, medoid_report = select_in_domain_medoid(
            draws_arr, prior_config=prior_cfg
        )
        selected_original_draw_index = selected_index
        summary_role = "bounded_posterior_in_domain_medoid"
        selector_identity = build_selector_identity(eleven_d_mode=mode)
    else:
        assert surrogate_path is not None and surrogate_bundle is not None
        feature_schema = surrogate_bundle["feature_schema"]
        surrogate_sha256 = surrogate_bundle["surrogate_sha256"]
        predictor = surrogate_bundle["estimator"]
        candidate_draws = draws_arr
        if mode == "capacity_anchored" and feature_schema == "q25_local_phys_mmse":
            option_h_applied = True
            option_h_kinetic_median_7d = np.median(draws_arr[:, :7], axis=0)
            hybrid_all = draws_arr.copy()
            hybrid_all[:, :7] = option_h_kinetic_median_7d[None, :]
            hybrid_domain_mask = np.asarray(physical_domain_mask(hybrid_all, prior_cfg), dtype=bool)
            option_h_valid_indices = np.flatnonzero(hybrid_domain_mask)
            if len(option_h_valid_indices) == 0:
                raise ValueError(
                    "Option H posterior-median kinetics yielded zero candidates inside the joint physical domain"
                )
            candidate_draws = hybrid_all[option_h_valid_indices]
        if feature_schema == "baseline_14d":
            accessible_fraction = float(context.boundary.accessible_fraction)
            predicted_capacity_ah = np.asarray(
                predictor.predict(capacity_features(candidate_draws, accessible_fraction)),
                dtype=np.float64,
            )
        else:
            ckpt_summary = extract_context_local_summary(context)
            qeq_window = compute_quasi_static_capacity_window(
                candidate_draws, ckpt_summary["accessible_fraction"]
            )
            features_41d = build_layer2_feature_matrix(
                candidate_draws,
                ckpt_summary,
                feature_set="qeq_local_phys",
                qeq_window=qeq_window,
            )
            pred_residual_ah = np.asarray(predictor.predict(features_41d), dtype=np.float64)
            if feature_schema == "q25_local_phys_mmse":
                q_base_ah = np.asarray(qeq_window["q_25_bounded_ah"], dtype=np.float64)
                predicted_capacity_ah = q_base_ah + pred_residual_ah
                q10_ah = q_base_ah + np.asarray(
                    surrogate_bundle["q10_estimator"].predict(features_41d), dtype=np.float64
                )
                q90_ah = q_base_ah + np.asarray(
                    surrogate_bundle["q90_estimator"].predict(features_41d), dtype=np.float64
                )
                if (
                    q10_ah.shape != (len(candidate_draws),)
                    or q90_ah.shape != (len(candidate_draws),)
                    or not np.isfinite(q10_ah).all()
                    or not np.isfinite(q90_ah).all()
                ):
                    raise ValueError(
                        "q25_local_phys_mmse quantile estimators produced malformed or non-finite predictions"
                    )
                quantile_crossed_mask = q90_ah < q10_ah
                if bool(quantile_crossed_mask.all()):
                    raise ValueError(
                        "all q25_local_phys_mmse draws exhibited quantile crossing (q90 < q10)"
                    )
                predicted_sigma_ah = np.where(
                    quantile_crossed_mask,
                    np.inf,
                    (q90_ah - q10_ah) / QUANTILE_90_10_NORMAL_SPAN,
                )
            else:
                predicted_capacity_ah = (
                    np.asarray(qeq_window["q_eq_bounded_ah"], dtype=np.float64) + pred_residual_ah
                )
        if (
            predicted_capacity_ah.shape != (len(candidate_draws),)
            or not np.isfinite(predicted_capacity_ah).all()
        ):
            raise ValueError("capacity surrogate produced malformed or non-finite predictions")
        if mode == "capacity_weighted_medoid":
            coords, selected_index, medoid_report = select_capacity_weighted_medoid(
                candidate_draws,
                predicted_capacity_ah,
                prior_config=prior_cfg,
                capacity_scale_ah=float(capacity_scale_ah),
            )
            selected_original_draw_index = selected_index
            summary_role = "bounded_posterior_capacity_weighted_medoid"
        else:
            q_query_ah = float(qv_arr[-1, 0]) * 3.5
            use_q42_consistency = (
                feature_schema == "q25_local_phys_mmse" and qeq_window is not None
            )
            coords, selected_index, medoid_report = select_capacity_anchored(
                candidate_draws,
                predicted_capacity_ah,
                q_query_ah=q_query_ah,
                prior_config=prior_cfg,
                predicted_sigma_ah=predicted_sigma_ah,
                q_42_bounded_ah=(
                    np.asarray(qeq_window["q_42_bounded_ah"], dtype=np.float64)
                    if use_q42_consistency
                    else None
                ),
                v_at_q0_v=(
                    np.asarray(qeq_window["v_at_q0_v"], dtype=np.float64)
                    if qeq_window is not None
                    else None
                ),
                root_42_feasible=(
                    np.asarray(qeq_window["root_42_feasible"], dtype=bool)
                    if qeq_window is not None
                    else None
                ),
                quantile_crossed_mask=quantile_crossed_mask,
                medoid_risk_gate_ah=(
                    0.0025
                    if option_h_applied
                    else (0.0035 if use_q42_consistency else None)
                ),
                medoid_dims=(7, 8, 9, 10) if option_h_applied else None,
            )
            if option_h_applied and option_h_valid_indices is not None and option_h_kinetic_median_7d is not None:
                selected_original_draw_index = int(option_h_valid_indices[selected_index])
                medoid_report["option_h_applied"] = True
                medoid_report["option_h_kinetic_median_7d"] = option_h_kinetic_median_7d.tolist()
                medoid_report["option_h_domain_valid_count"] = int(len(option_h_valid_indices))
                medoid_report["option_h_domain_rejected_count"] = int(
                    len(draws_arr) - len(option_h_valid_indices)
                )
                medoid_report["selected_original_draw_index"] = selected_original_draw_index
                summary_role = "bounded_posterior_option_h_median_kinetics_medoid"
            else:
                selected_original_draw_index = selected_index
                summary_role = (
                    "bounded_posterior_capacity_anchored_mmse_full_charge_medoid"
                    if (predicted_sigma_ah is not None and use_q42_consistency)
                    else (
                        "bounded_posterior_capacity_anchored_mmse"
                        if predicted_sigma_ah is not None
                        else "bounded_posterior_capacity_anchored"
                    )
                )
        selector_identity = build_selector_identity(
            eleven_d_mode=mode,
            feature_schema=feature_schema,
            surrogate_sha256=surrogate_sha256,
            surrogate_path=surrogate_path,
        )

    decoded = decode_endpoint_11d_candidate(coords, prior_config=prior_cfg)
    reported_draw_index = int(draw_index) if mode == "draw" else selected_original_draw_index
    result = {
        "eleven_d_source": "conditional_sbi",
        "eleven_d_mode": mode,
        "summary_role": summary_role,
        "selector_identity": selector_identity,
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
        "draw_index": reported_draw_index,
        "seed": int(seed),
        "rejection_report": dict(rejection_report),
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    if mode in {"in_domain_medoid", "capacity_weighted_medoid", "capacity_anchored"}:
        if mode == "capacity_anchored":
            result["capacity_anchored_report"] = medoid_report
        else:
            result["medoid_report"] = medoid_report
        result["effective_seed"] = int(effective_seed)
        result["seed_mode"] = seed_mode
    elif seed_mode == "per_endpoint_hash":
        result["effective_seed"] = int(effective_seed)
        result["seed_mode"] = seed_mode
    if mode in surrogate_modes:
        assert (
            surrogate_path is not None
            and surrogate_bundle is not None
            and predicted_capacity_ah is not None
            and selected_index is not None
        )
        result["capacity_surrogate_path"] = str(surrogate_path)
        result["capacity_surrogate_feature_schema"] = surrogate_bundle["feature_schema"]
        result["capacity_surrogate_sha256"] = surrogate_bundle["surrogate_sha256"]
        if mode == "capacity_weighted_medoid":
            result["capacity_scale_ah"] = float(capacity_scale_ah)
        draw0_pos = (
            (int(np.flatnonzero(option_h_valid_indices == 0)[0]) if np.any(option_h_valid_indices == 0) else None)
            if option_h_applied and option_h_valid_indices is not None
            else 0
        )
        result["selected_predicted_capacity_ah"] = float(predicted_capacity_ah[selected_index])
        result["draw0_predicted_capacity_ah"] = (
            None if draw0_pos is None else float(predicted_capacity_ah[draw0_pos])
        )
        result["draw0_sampling_coordinates_11d"] = [float(v) for v in draws_arr[0]]
        if option_h_applied and option_h_valid_indices is not None and option_h_kinetic_median_7d is not None:
            result["option_h_applied"] = True
            result["option_h_kinetic_median_7d"] = option_h_kinetic_median_7d.tolist()
            result["option_h_domain_valid_count"] = int(len(option_h_valid_indices))
            result["option_h_domain_rejected_count"] = int(
                len(draws_arr) - len(option_h_valid_indices)
            )
            result["selected_original_draw_index"] = selected_original_draw_index
        if predicted_sigma_ah is not None:
            result["selected_predicted_sigma_ah"] = float(predicted_sigma_ah[selected_index])
            result["draw0_predicted_sigma_ah"] = (
                None
                if (
                    draw0_pos is None
                    or (quantile_crossed_mask is not None and bool(quantile_crossed_mask[draw0_pos]))
                )
                else float(predicted_sigma_ah[draw0_pos])
            )
            if isinstance(medoid_report, Mapping) and "selected_mmse_score_ah2" in medoid_report:
                result["selected_mmse_score_ah2"] = float(medoid_report["selected_mmse_score_ah2"])
            if isinstance(medoid_report, Mapping) and "selected_risk_terms_ah2" in medoid_report:
                result["selected_risk_terms_ah2"] = dict(medoid_report["selected_risk_terms_ah2"])
        if quantile_crossed_mask is not None:
            result["quantile_crossed_count"] = int(np.sum(quantile_crossed_mask))
        if isinstance(medoid_report, Mapping) and "medoid_fallback_used" in medoid_report:
            result["medoid_risk_gate_ah"] = medoid_report.get("medoid_risk_gate_ah")
            result["medoid_eligible_count"] = medoid_report.get("medoid_eligible_count")
            result["medoid_fallback_used"] = medoid_report.get("medoid_fallback_used")
            result["selected_medoid_mean_l2_distance"] = medoid_report.get(
                "selected_medoid_mean_l2_distance"
            )
        if qeq_window is not None:
            result["selected_q_eq_bounded_ah"] = float(
                qeq_window["q_eq_bounded_ah"][selected_index]
            )
            result["selected_q_25_bounded_ah"] = float(
                qeq_window["q_25_bounded_ah"][selected_index]
            )
            result["q_25_bounded_ah"] = float(qeq_window["q_25_bounded_ah"][selected_index])
            result["selected_q_42_bounded_ah"] = float(
                qeq_window["q_42_bounded_ah"][selected_index]
            )
            result["selected_v_at_q0_v"] = float(qeq_window["v_at_q0_v"][selected_index])
            result["selected_root_42_feasible"] = bool(
                qeq_window["root_42_feasible"][selected_index]
            )
    return result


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
    from identification_11d.endpoint_evaluation import select_in_domain_medoid
    from identification_11d.endpoint_sbi import decode_endpoint_11d_candidate
    from identification_11d.sbi_0p1c_posterior import Sbi0p1cPosterior

    if mode not in {"draw", "posterior_mean", "in_domain_medoid"}:
        raise ValueError(
            f"eleven_d_mode must be 'draw', 'posterior_mean', or 'in_domain_medoid', got {mode!r}"
        )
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

    selected_index = None
    medoid_report = None
    if mode == "draw":
        coords = draws_arr[int(draw_index)]
        summary_role = "snapshot_posterior_draw"
    elif mode == "posterior_mean":
        coords = np.mean(draws_arr, axis=0)
        summary_role = "snapshot_posterior_sample_mean"
    else:
        coords, selected_index, medoid_report = select_in_domain_medoid(
            draws_arr, prior_config=prior_cfg
        )
        summary_role = "bounded_posterior_in_domain_medoid"

    decoded = decode_endpoint_11d_candidate(coords, prior_config=prior_cfg)
    reported_draw_index = int(draw_index) if mode == "draw" else selected_index
    result = {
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
        "draw_index": reported_draw_index,
        "seed": int(seed),
        "leakage": getattr(posterior, "leakage", None),
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    if mode == "in_domain_medoid":
        result["medoid_report"] = medoid_report
        result["effective_seed"] = int(seed)
        result["seed_mode"] = "fixed"
    return result
