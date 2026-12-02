"""Arbitrary-RPT warm-load & cold-Q-V MSCC forward orchestration (Mode A & Mode B).

Supports two scientific entry modes:
- **Mode A (``native_checkpoint``)**: Warm-loads any existing RPT ``endpoint_checkpoint.json`` +
  ``native_state.pkl`` at arbitrary ``start_rpt_cycle >= 0``, infers 11D parameters via the
  native-conditioned multi-RPT SBI model (``model/11D/endpoint_sbi_multi_rpt_deepened``),
  inherits Track A (or prior/explicit) 7D degradation parameters, applies conserved spatial
  particle projection + wetted-domain handoff, runs ``N`` MSCC cycles (default 100), and
  concludes with a two-mode nominal RPT + optional checkpoint export at ``end_rpt_cycle``.
- **Mode B (``cold_qv``)**: Starts from pure external ``0.1C Q-V`` observations (CSV/NPY/NPZ/JSON
  or numpy/mapping) with no upstream ``native_state.pkl``, infers 11D effective snapshot
  parameters via the protocol-agnostic ``model/11D/SBI_0.1C`` posterior, constructs a uniform
  wetted-domain PyBaMM state at ``accessible_fraction=1.0`` + ``5 nm`` SEI + Li2025 7D parameters,
  anchors the ``0.1C`` discharge SOC zero point via the coupled RPT tail, runs ``N`` MSCC cycles,
  and finishes with the two-mode nominal RPT + checkpoint export (enabling Mode A on cycle ``N+1``).

Literature ``M`` / ``D`` / ``H`` protocols can also be rewritten onto the 4D MSCC C-rate envelope
via :mod:`mscc_simulation.mscc_protocol`.
"""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mscc_simulation.config import (
    DEFAULT_MSCC_SIMULATION_CONFIG,
    load_mscc_runtime_config,
)
from mscc_simulation.endpoint_continuation import (
    ContinuationTarget,
    SUMMARY_FILENAME,
    load_action_schedule,
    load_endpoint_continuation_context,
    normalize_action_schedule,
    prepare_endpoint_targets,
    run_continuation_from_context,
    write_json_atomic,
)
from mscc_simulation.mscc_protocol import (
    DEFAULT_MSCC_ACTION,
    MSCC_ACTION_BOUNDS,
    expand_mscc_schedule,
    validate_mscc_action,
)
from mscc_simulation.spatial_average import corrected_spatial_averages
from project_paths import PROJECT_ROOT, data_root, results_root


VALID_RPT_CYCLES = (100, 200, 300, 400, 500)
RPT_INTERVAL_STEP = 100
DEFAULT_SIMULATION_CONFIG = DEFAULT_MSCC_SIMULATION_CONFIG
DEFAULT_PRIOR_CONFIG = Path("configs/sbi_0p1c_prior.json")
DEFAULT_CONDITIONAL_11D_MODEL_RELATIVE = Path("model/11D/endpoint_sbi_multi_rpt_deepened")
DEFAULT_SNAPSHOT_11D_MODEL_RELATIVE = Path("model/11D/SBI_0.1C")
DEFAULT_REAL_SPLIT_RELATIVE = Path("configs/internal/sbi_0p1c_real_split.json")


def _parse_registered_split_sets(split_path: Path) -> tuple[set[int], set[int], set[int]]:
    if not split_path.is_file():
        raise FileNotFoundError(
            f"equation diagnostics require the registered split config: {split_path}"
        )
    split_doc = _load_json(split_path)
    cell_ids = split_doc.get("cell_ids")
    if not isinstance(cell_ids, Mapping):
        raise ValueError(f"registered split config is missing cell_ids: {split_path}")
    dev_cells = {int(c) for c in (cell_ids.get("development") or ())}
    val_cells = {int(c) for c in (cell_ids.get("validation") or ())}
    test_cells = {int(c) for c in (cell_ids.get("test") or ())}
    if (
        not dev_cells
        or (dev_cells & val_cells)
        or (dev_cells & test_cells)
        or (val_cells & test_cells)
    ):
        raise ValueError(f"registered split config has invalid or overlapping cell sets: {split_path}")
    return dev_cells, val_cells, test_cells


def _require_registered_development_cell(cell_id: int, *, root: Path) -> None:
    """Fail-closed split check against the canonical repo split config before loading checkpoints."""
    if isinstance(cell_id, (bool, np.bool_)) or not isinstance(cell_id, (int, np.integer)):
        raise TypeError(f"cell_id must be an integer, got {type(cell_id).__name__}")
    cid = int(cell_id)
    canonical_root = Path(__file__).resolve().parents[2]
    canonical_path = (canonical_root / DEFAULT_REAL_SPLIT_RELATIVE).resolve()
    dev_cells, val_cells, test_cells = _parse_registered_split_sets(canonical_path)
    caller_path = (root / DEFAULT_REAL_SPLIT_RELATIVE).resolve()
    if caller_path != canonical_path and caller_path.is_file():
        caller_sets = _parse_registered_split_sets(caller_path)
        if caller_sets != (dev_cells, val_cells, test_cells):
            raise ValueError(
                f"caller project_root split config differs from canonical registered split: {caller_path}"
            )
    if cid in val_cells:
        raise ValueError(
            f"equation diagnostics are restricted to registered development cells; cell_id={cid} is in validation"
        )
    if cid in test_cells:
        raise ValueError(
            f"equation diagnostics are restricted to registered development cells; cell_id={cid} is in test"
        )
    if cid not in dev_cells:
        raise ValueError(
            f"equation diagnostics are restricted to registered development cells; cell_id={cid} is not registered in development"
        )
DEFAULT_INTERVAL_INDEX_RELATIVE = Path(
    "7D/interval_campaign/formal_seed7_8_per_interval_corrected/interval_index.json"
)
DEFAULT_QUERY_RESULTS_RELATIVE = Path("7D/interval_posterior/formal_seed7_corrected")
VALID_ELEVEN_D_SOURCES = ("conditional_sbi", "snapshot_0p1c", "legacy_posterior_summary")
VALID_ELEVEN_D_MODES = (
    "draw",
    "posterior_mean",
    "in_domain_medoid",
    "capacity_weighted_medoid",
    "capacity_anchored",
)
SURROGATE_ELEVEN_D_MODES = (
    "capacity_weighted_medoid",
    "capacity_anchored",
)
VALID_ELEVEN_D_SEED_MODES = ("fixed", "per_endpoint_hash")
VALID_SEVEN_D_SOURCES = ("track_a", "prior_mode", "explicit")
VALID_INITIALIZATION_MODES = ("auto", "native_checkpoint", "cold_qv")


def _require_non_bool_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _effective_eleven_d_seed(
    *, base_seed: int, seed_mode: str, cell_id: int, rpt_cycle: int
) -> int:
    if seed_mode not in VALID_ELEVEN_D_SEED_MODES:
        raise ValueError(
            f"eleven_d_seed_mode must be one of {VALID_ELEVEN_D_SEED_MODES}, got {seed_mode!r}"
        )
    if seed_mode == "fixed":
        return base_seed
    from identification_11d.endpoint_evaluation import deterministic_endpoint_seed

    return deterministic_endpoint_seed(
        cell_id=cell_id,
        rpt_cycle=rpt_cycle,
        base_seed=_require_non_bool_int(base_seed, name="eleven_d_seed"),
    )


def validate_rpt_interval(
    cell_id: int,
    start_rpt_cycle: int,
    *,
    cycles: int | None = None,
    end_rpt_cycle: int | None = None,
) -> tuple[int, int, int, int]:
    """Validate arbitrary starting RPT cycle (>= 0), end milestone, and cycle count (>= 1)."""
    cid = _require_non_bool_int(cell_id, name="cell_id")
    if cid <= 0:
        raise ValueError(f"cell_id must be a positive integer, got {cid!r}")
    start_rpt = _require_non_bool_int(start_rpt_cycle, name="start_rpt_cycle")
    if start_rpt < 0:
        raise ValueError(f"start_rpt_cycle must be >= 0, got {start_rpt!r}")
    if cycles is not None:
        n_cycles: int | None = _require_non_bool_int(cycles, name="cycles")
        if n_cycles <= 0:
            raise ValueError(f"cycles must be positive, got {n_cycles!r}")
    else:
        n_cycles = None
    if end_rpt_cycle is not None:
        end_rpt = _require_non_bool_int(end_rpt_cycle, name="end_rpt_cycle")
        if end_rpt <= start_rpt:
            raise ValueError(
                f"end_rpt_cycle ({end_rpt}) must exceed start_rpt_cycle ({start_rpt})"
            )
        if n_cycles is None:
            n_cycles = end_rpt - start_rpt
    else:
        if n_cycles is None:
            n_cycles = 100
        end_rpt = start_rpt + n_cycles
    return cid, start_rpt, end_rpt, int(n_cycles)


def validate_adjacent_rpt_pair(
    cell_id: int,
    start_rpt_cycle: int,
    end_rpt_cycle: int,
) -> tuple[int, int, int]:
    """Validate ``(cell_id, start_rpt_cycle, end_rpt_cycle)`` for arbitrary >=0 RPT milestones."""
    cid, start_rpt, end_rpt, _ = validate_rpt_interval(
        cell_id,
        start_rpt_cycle,
        end_rpt_cycle=end_rpt_cycle,
    )
    return cid, start_rpt, end_rpt


def expand_action_schedule(
    *,
    action: Sequence[float] | None = None,
    mdh_protocol: str | None = None,
    action_schedule: Sequence[Sequence[float]] | None = None,
    cycles: int | None = None,
) -> tuple[tuple[float, float, float, float], ...]:
    """Return validated per-cycle 4D MSCC actions from explicit action, M/D/H code, or schedule."""
    if action_schedule is not None and cycles is None:
        target_cycles = len(action_schedule)
        if target_cycles <= 0:
            raise ValueError("action_schedule cannot be empty")
    else:
        target_cycles = 100 if cycles is None else int(cycles)
    schedule, _ = expand_mscc_schedule(
        cycles=target_cycles,
        action=action,
        mdh_protocol=mdh_protocol,
        action_schedule=action_schedule,
    )
    return schedule


def expand_action_schedule_with_meta(
    *,
    action: Sequence[float] | None = None,
    mdh_protocol: str | None = None,
    action_schedule: Sequence[Sequence[float]] | None = None,
    cycles: int | None = None,
) -> tuple[tuple[tuple[float, float, float, float], ...], dict[str, Any]]:
    """Return both per-cycle 4D MSCC actions and protocol provenance metadata."""
    target_cycles = len(action_schedule) if (action_schedule is not None and cycles is None) else (100 if cycles is None else int(cycles))
    return expand_mscc_schedule(
        cycles=target_cycles,
        action=action,
        mdh_protocol=mdh_protocol,
        action_schedule=action_schedule,
    )


def resolve_endpoint_checkpoint_path(
    *,
    results_dir: Path,
    cell_id: int,
    start_rpt_cycle: int,
    checkpoint_path: str | Path | None = None,
    allow_missing: bool = False,
) -> Path | None:
    """Resolve an upstream RPT endpoint checkpoint JSON, or raise unless ``allow_missing=True``."""
    cid = _require_non_bool_int(cell_id, name="cell_id")
    start_rpt = _require_non_bool_int(start_rpt_cycle, name="start_rpt_cycle")
    if checkpoint_path is not None:
        explicit = Path(checkpoint_path).expanduser().resolve()
        if not explicit.is_file():
            if allow_missing:
                return None
            raise FileNotFoundError(f"endpoint checkpoint not found: {explicit}")
        return explicit

    candidates: list[Path] = [
        results_dir / f"MSCC/cell_{cid}/rpt_{start_rpt}/endpoint_checkpoint.json",
        results_dir / f"MSCC/endpoint_shared_native/cell_{cid}/rpt_{start_rpt}/endpoint_checkpoint.json",
    ]
    if start_rpt == 200:
        candidates.append(
            results_dir
            / f"MSCC/endpoint_shared_native/cell_{cid}/interval/endpoint_full_charge/endpoint_checkpoint.json"
        )
        if cid == 1:
            candidates.append(
                results_dir
                / "MSCC/endpoint_rpt200_interval_mean/interval/endpoint_full_charge/endpoint_checkpoint.json"
            )
    if start_rpt >= 300:
        candidates.append(
            results_dir
            / f"MSCC/endpoint_shared_native/multi_rpt/rpt_{start_rpt}/cell_{cid}/interval/endpoint_full_charge/endpoint_checkpoint.json"
        )
    if start_rpt in (200, 300, 400, 500):
        previous_rpt = start_rpt - 100
        candidates.append(
            results_dir
            / f"MSCC/joule_mj1_phase2_mscc_chains/cell_{cid}/interval_{previous_rpt}_{start_rpt}/rpt_{start_rpt}_checkpoint/endpoint_checkpoint.json"
        )
    candidates.append(
        results_dir / f"7D/interval_campaign/cell_{cid}/rpt_{start_rpt}/endpoint_checkpoint.json"
    )
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file():
            return resolved
    if allow_missing:
        return None
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"no native RPT{start_rpt} endpoint checkpoint found for cell {cid}; searched: {searched}"
    )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_observation_qv(data_dir: Path, *, cell_id: int, rpt_cycle: int) -> np.ndarray:
    """Load the (100, 2) float32 encoded 0.1C Q-V array for one ``(cell_id, rpt_cycle)``."""
    from data_processing.mj1_raw_qv import load_observation_qv as _load_obs

    return _load_obs(data_dir, cell_id=int(cell_id), rpt_cycle=int(rpt_cycle))


def _load_11d_sampling_coordinates(
    results_dir: Path, *, cell_id: int, rpt_cycle: int
) -> tuple[np.ndarray, dict[str, Any]]:
    """Optional legacy fallback: read 11D posterior mean from ``results/11D/closed_loop/posterior_summary.npz``."""
    summary_path = (results_dir / "11D/closed_loop/posterior_summary.npz").resolve()
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"legacy 11D posterior_summary.npz not found: {summary_path}; "
            "use conditional_sbi or snapshot_0p1c instead"
        )
    with np.load(summary_path) as data:
        cell_ids = data["cell_ids"].astype(int)
        rpt_cycles = data["rpt_cycles"].astype(int)
        mask = (cell_ids == int(cell_id)) & (rpt_cycles == int(rpt_cycle))
        matches = np.flatnonzero(mask)
        if matches.size != 1:
            raise KeyError(
                f"expected unique (cell_id={cell_id}, rpt_cycle={rpt_cycle}) in {summary_path}, found {matches.size}"
            )
        idx = int(matches[0])
        coords = np.asarray(data["posterior_mean"][idx], dtype=np.float64)
        return coords, {
            "summary_path": str(summary_path),
            "summary_index": idx,
            "cell_id": int(cell_id),
            "rpt_cycle": int(rpt_cycle),
            "statistic": "posterior_mean",
            "eleven_d_source": "legacy_posterior_summary",
            "parameter_truth_available": False,
        }


def _build_cell_rpt_11d_draw_from_coords(
    *,
    coords: Sequence[float],
    prior_config: Mapping[str, Any],
    cell_id: int,
    rpt_cycle: int,
    protocol_history: str,
    summary_meta: Mapping[str, Any],
) -> Any:
    """Decode 11D sampling coordinates into ``CellRPT11DDraw`` preserving exact provenance."""
    from identification_11d.endpoint_sbi import decode_endpoint_11d_candidate
    from identification_7d.fixed_parameters import (
        CellRPT11DDraw,
        RPT100_PARAMETER_SEMANTICS,
        _ENDPOINT_PRIOR_TO_SHORT,
        _EXPECTED_11D_CONFIG_NAMES,
        _EXPECTED_11D_NAMES,
    )

    candidate = decode_endpoint_11d_candidate(coords, prior_config=prior_config)
    config_by_short = {
        _ENDPOINT_PRIOR_TO_SHORT[cfg_name]: float(candidate.physical_parameters_by_name[cfg_name])
        for cfg_name in _EXPECTED_11D_CONFIG_NAMES
    }
    physical_values = tuple(config_by_short[name] for name in _EXPECTED_11D_NAMES)
    return CellRPT11DDraw(
        draw_index=0,
        draw_count=1,
        parameter_names=_EXPECTED_11D_NAMES,
        physical_values=physical_values,
        cell_id=int(cell_id),
        rpt_cycle=int(rpt_cycle),
        parameter_semantics=RPT100_PARAMETER_SEMANTICS,
        source_member=str(protocol_history or f"cell_{int(cell_id)}_rpt_{int(rpt_cycle)}"),
        posterior_sha256=None,
        observation_sha256=None,
        training_manifest_sha256=None,
    )


def _load_protocol_metadata_without_mdh_feature(
    *,
    root: Path,
    cell_id: int,
    start_rpt_cycle: int,
    end_rpt_cycle: int,
    data_dir: Path,
    results_dir: Path,
    query_dir: Path | None = None,
    interval_index_path: Path | None = None,
    default_protocol_code: str = "MSCC",
    protocol_metadata_only: bool = False,
) -> dict[str, Any]:
    """Resolve optional MJ1 split & protocol metadata cleanly for both registered & external cells."""
    import csv

    idx_path = (
        Path(interval_index_path).expanduser().resolve()
        if interval_index_path is not None
        else (results_dir / DEFAULT_INTERVAL_INDEX_RELATIVE).resolve()
    )
    if idx_path.is_file() and not protocol_metadata_only:
        index_payload = _load_json(idx_path)
        target_key = (int(cell_id), int(start_rpt_cycle), int(end_rpt_cycle))
        for row in index_payload.get("intervals", ()):
            if (row.get("cell_id"), row.get("start_rpt_cycle"), row.get("end_rpt_cycle")) == target_key:
                protocol_history = row.get("protocol_history") or (row.get("protocol") or {}).get("protocol_history")
                protocol_code = row.get("protocol_code") or (row.get("protocol") or {}).get("protocol_code")
                if isinstance(protocol_history, str) and protocol_history:
                    start_obs = row.get("start_observation") or {}
                    end_obs = row.get("observed_end_observation") or {}
                    return {
                        "interval_index_path": str(idx_path),
                        "protocol_history": protocol_history,
                        "protocol_code": protocol_code or protocol_history[-1],
                        "split": row.get("split"),
                        "feature": None,
                        "feature_source": "protocol_history_only_no_mdh_feature",
                        "query_row": None,
                        "start_observation_capacity_ah": (
                            None if start_obs.get("capacity_ah") is None else float(start_obs["capacity_ah"])
                        ),
                        "observed_end_capacity_ah": (
                            None if end_obs.get("capacity_ah") is None else float(end_obs["capacity_ah"])
                        ),
                    }

    protocol_history: str | None = None
    records_path = data_dir / "LG_MJ1/observations/records.csv"
    if records_path.is_file():
        with records_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if int(row["cell_id"]) == int(cell_id):
                    protocol_history = Path(row["source_member"]).parts[0]
                    break

    split_name = None
    split_path = root / DEFAULT_REAL_SPLIT_RELATIVE
    if split_path.is_file():
        split_doc = _load_json(split_path)
        for name, cids in (split_doc.get("cell_ids") or {}).items():
            if int(cell_id) in cids:
                split_name = name
                break

    if protocol_history:
        stage_idx = min(max(int(end_rpt_cycle) // 100 - 1, 0), len(protocol_history) - 1)
        code = protocol_history[stage_idx]
        source_tag = "lg_mj1_records_protocol_only"
    else:
        protocol_history = str(default_protocol_code)
        code = str(default_protocol_code)
        source_tag = "external_mscc_default_metadata"

    return {
        "interval_index_path": str(idx_path) if idx_path.is_file() else None,
        "protocol_history": protocol_history,
        "protocol_code": code,
        "split": split_name,
        "feature": None,
        "feature_source": source_tag,
        "query_row": None,
        "start_observation_capacity_ah": None,
        "observed_end_capacity_ah": None,
    }


def validate_checkpoint_for_adjacent_rpt(
    checkpoint: Any,
    *,
    cell_id: int,
    start_rpt_cycle: int,
) -> None:
    """Validate that loaded native endpoint checkpoint matches requested cell and start RPT."""
    prov = getattr(checkpoint, "provenance", None)
    if isinstance(prov, Mapping):
        ckpt_cell = prov.get("cell_id", getattr(checkpoint, "cell_id", None))
        ckpt_rpt = prov.get("rpt_cycle", getattr(checkpoint, "rpt_cycle", None))
    else:
        ckpt_cell = getattr(checkpoint, "cell_id", None)
        ckpt_rpt = getattr(checkpoint, "rpt_cycle", None)
    if ckpt_cell is None or int(ckpt_cell) != int(cell_id):
        raise ValueError(f"checkpoint cell_id {ckpt_cell!r} != requested cell_id {cell_id}")
    if ckpt_rpt is None or int(ckpt_rpt) != int(start_rpt_cycle):
        raise ValueError(
            f"checkpoint rpt_cycle {ckpt_rpt!r} != requested start_rpt_cycle {start_rpt_cycle}"
        )


def _resolve_rpt_reference(
    *,
    cell_id: int,
    protocol_code: str,
    data_dir: Path,
    rpt_reference: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load MJ1 Fresh reference voltages for registered cells or external proxy for arbitrary cells."""
    from data_processing.mj1_raw_qv import (
        build_custom_rpt_reference_proxy,
        load_rpt_reference_voltages,
    )

    if rpt_reference is not None:
        return dict(rpt_reference)
    try:
        return load_rpt_reference_voltages(int(cell_id), protocol_code, data_root=data_dir)
    except FileNotFoundError:
        return build_custom_rpt_reference_proxy(
            cell_id=int(cell_id),
            protocol_code=protocol_code,
            data_root=data_dir,
        )


def _resolve_selector_identity(
    *,
    eleven_d_mode: str,
    eleven_d_capacity_surrogate: str | Path | None,
    eleven_d_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    from identification_11d.endpoint_shared import (
        build_selector_identity,
        load_validated_capacity_surrogate,
    )

    if eleven_d_info is not None and isinstance(eleven_d_info.get("selector_identity"), Mapping):
        return dict(eleven_d_info["selector_identity"])
    if eleven_d_mode in SURROGATE_ELEVEN_D_MODES:
        if eleven_d_capacity_surrogate is None:
            raise ValueError(
                f"eleven_d_mode={eleven_d_mode!r} requires eleven_d_capacity_surrogate"
            )
        bundle = load_validated_capacity_surrogate(eleven_d_capacity_surrogate)
        return build_selector_identity(
            eleven_d_mode=eleven_d_mode,
            feature_schema=bundle["feature_schema"],
            surrogate_sha256=bundle["surrogate_sha256"],
            surrogate_path=bundle["surrogate_path"],
        )
    return build_selector_identity(eleven_d_mode=eleven_d_mode)


def _build_default_target_assembler(
    *,
    root: Path,
    data_dir: Path,
    results_dir: Path,
    simulation_config_path: Path,
    prior_config_path: Path,
    cell_id: int,
    start_rpt_cycle: int,
    end_rpt_cycle: int,
    protocol_history: str,
    seven_d_info: Mapping[str, Any],
    eleven_d_source: str = "conditional_sbi",
    eleven_d_model_dir: Path | None = None,
    eleven_d_mode: str = "draw",
    eleven_d_draw_count: int = 5,
    eleven_d_draw_index: int = 0,
    eleven_d_seed: int = 1106,
    eleven_d_seed_mode: str = "fixed",
    eleven_d_capacity_surrogate: str | Path | None = None,
    eleven_d_device: str = "cpu",
    eleven_d_inferer: Callable[..., Mapping[str, Any]] | None = None,
    eleven_d_info: Mapping[str, Any] | None = None,
    start_observation_qv: Any | None = None,
    context: Any | None = None,
    rpt_reference: Mapping[str, Any] | None = None,
    dry_run: bool = False,
    equation_diagnostic: Any | None = None,
) -> tuple[Callable[[Any, Any], ContinuationTarget], dict[str, Any]]:
    """Build Mode A ``ContinuationTarget`` assembler for any native RPT checkpoint >= 0."""
    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from identification_11d.endpoint_sbi import EndpointRPTCondition, build_endpoint_state_mapping_request
    from identification_7d.fixed_parameters import (
        PyBaMMFunctionHypothesis,
        RPT100MechanisticInitialState,
        RPT100ReservoirState,
        build_joule_mj1_7d_fixed_parameter_candidate,
    )
    from mscc_simulation.rpt_protocol import load_nominal_rpt_method_contract
    from mscc_simulation.wetted_domain_forward import (
        JouleMj1WettedDomainForward,
        build_registered_idaklu_solver,
    )

    sim_cfg, base_cfg, domain_cfg, _ = load_mscc_runtime_config(simulation_config_path, root=root)
    prior_cfg = load_prior_config(prior_config_path)
    if eleven_d_mode not in VALID_ELEVEN_D_MODES:
        raise ValueError(
            f"eleven_d_mode must be one of {VALID_ELEVEN_D_MODES}, got {eleven_d_mode!r}"
        )
    if eleven_d_mode in SURROGATE_ELEVEN_D_MODES and eleven_d_info is None:
        if eleven_d_source != "conditional_sbi":
            raise ValueError(
                f"eleven_d_mode={eleven_d_mode!r} requires eleven_d_source='conditional_sbi'"
            )
        if eleven_d_capacity_surrogate is None:
            raise ValueError(
                f"eleven_d_mode={eleven_d_mode!r} requires eleven_d_capacity_surrogate"
            )
    resolved_capacity_surrogate = (
        None
        if eleven_d_capacity_surrogate is None
        else Path(eleven_d_capacity_surrogate).expanduser().resolve()
    )
    if resolved_capacity_surrogate is not None and not resolved_capacity_surrogate.is_file():
        raise FileNotFoundError(f"capacity surrogate not found: {resolved_capacity_surrogate}")
    if eleven_d_seed_mode not in VALID_ELEVEN_D_SEED_MODES:
        raise ValueError(
            f"eleven_d_seed_mode must be one of {VALID_ELEVEN_D_SEED_MODES}, got {eleven_d_seed_mode!r}"
        )
    if eleven_d_source not in VALID_ELEVEN_D_SOURCES:
        raise ValueError(
            f"eleven_d_source must be one of {VALID_ELEVEN_D_SOURCES}, got {eleven_d_source!r}"
        )

    mech_state = RPT100MechanisticInitialState(
        **base_cfg["mechanistic_state"]["values"],
        source_status=base_cfg["mechanistic_state"]["source_status"],
        field_provenance=base_cfg["mechanistic_state"]["field_provenance"],
    )
    res_state = RPT100ReservoirState(
        **base_cfg["reservoir_state"]["values"],
        source_status=base_cfg["reservoir_state"]["source_status"],
        field_provenance=base_cfg["reservoir_state"]["field_provenance"],
    )
    solver_cfg = dict(sim_cfg["solver"])
    method_contract = load_nominal_rpt_method_contract(
        root / sim_cfg["source_contracts"].get("method_contract", "configs/internal/joule_mj1_rpt_protocol.json")
    )

    if start_observation_qv is not None:
        start_obs_qv = np.asarray(start_observation_qv, dtype=np.float32)
        if start_obs_qv.shape != (100, 2) or not np.isfinite(start_obs_qv).all():
            raise ValueError(
                f"start_observation_qv must be finite with shape (100, 2), got {start_obs_qv.shape}"
            )
    else:
        start_obs_qv = load_observation_qv(data_dir, cell_id=cell_id, rpt_cycle=start_rpt_cycle)

    resolved_model_dir = (
        Path(eleven_d_model_dir).expanduser().resolve()
        if eleven_d_model_dir is not None
        else (root / DEFAULT_CONDITIONAL_11D_MODEL_RELATIVE).resolve()
    )
    resolved_protocol = (
        protocol_history[min(max(int(end_rpt_cycle) // 100 - 1, 0), len(protocol_history) - 1)]
        if isinstance(protocol_history, str)
        and len(protocol_history) > 0
        and all(ch in ("M", "D", "H") for ch in protocol_history)
        else "MSCC"
    )
    reference = _resolve_rpt_reference(
        cell_id=cell_id,
        protocol_code=resolved_protocol,
        data_dir=data_dir,
        rpt_reference=rpt_reference,
    )

    def _infer_eager_11d(live_context: Any | None) -> tuple[np.ndarray, dict[str, Any]]:
        if eleven_d_info is not None:
            meta = dict(eleven_d_info)
            if "sampling_coordinates_11d" not in meta:
                raise ValueError("eleven_d_info override must include sampling_coordinates_11d")
            coords = np.asarray(meta["sampling_coordinates_11d"], dtype=np.float64)
            meta.setdefault("eleven_d_source", str(eleven_d_source))
            return coords, meta

        if eleven_d_source == "legacy_posterior_summary":
            coords, meta = _load_11d_sampling_coordinates(
                results_dir, cell_id=cell_id, rpt_cycle=start_rpt_cycle
            )
            return coords, {**meta, "eleven_d_source": "legacy_posterior_summary"}

        if eleven_d_source == "snapshot_0p1c":
            from identification_11d.endpoint_shared import infer_snapshot_11d_from_qv

            inferrer = eleven_d_inferer or infer_snapshot_11d_from_qv
            effective_seed = _effective_eleven_d_seed(
                base_seed=eleven_d_seed,
                seed_mode=eleven_d_seed_mode,
                cell_id=cell_id,
                rpt_cycle=start_rpt_cycle,
            )
            info = dict(
                inferrer(
                    observation_qv=start_obs_qv,
                    model_dir=resolved_model_dir
                    if eleven_d_model_dir is not None
                    else (root / DEFAULT_SNAPSHOT_11D_MODEL_RELATIVE).resolve(),
                    prior_config=prior_cfg,
                    prior_config_path=prior_config_path,
                    mode=eleven_d_mode,
                    draw_count=eleven_d_draw_count,
                    draw_index=eleven_d_draw_index,
                    seed=effective_seed,
                    device=eleven_d_device,
                )
            )
            if eleven_d_seed_mode == "per_endpoint_hash":
                info["effective_seed"] = int(effective_seed)
                info["seed_mode"] = eleven_d_seed_mode
            coords = np.asarray(info["sampling_coordinates_11d"], dtype=np.float64)
            return coords, info

        if live_context is None:
            raise ValueError("conditional_sbi 11D inference requires a live NativeEndpointContext")
        from identification_11d.endpoint_shared import infer_endpoint_conditional_11d

        inferrer = eleven_d_inferer or infer_endpoint_conditional_11d
        effective_seed = _effective_eleven_d_seed(
            base_seed=eleven_d_seed,
            seed_mode=eleven_d_seed_mode,
            cell_id=cell_id,
            rpt_cycle=start_rpt_cycle,
        )
        info = dict(
            inferrer(
                context=live_context,
                observation_qv=start_obs_qv,
                model_dir=resolved_model_dir,
                prior_config=prior_cfg,
                prior_config_path=prior_config_path,
                mode=eleven_d_mode,
                draw_count=eleven_d_draw_count,
                draw_index=eleven_d_draw_index,
                seed=eleven_d_seed,
                device=eleven_d_device,
                allow_any_full_charge_cycle=True,
                **(
                    {"seed_mode": eleven_d_seed_mode}
                    if eleven_d_seed_mode != "fixed"
                    else {}
                ),
                **(
                    {"capacity_surrogate_path": resolved_capacity_surrogate}
                    if resolved_capacity_surrogate is not None
                    else {}
                ),
            )
        )
        if eleven_d_seed_mode == "per_endpoint_hash":
            info["effective_seed"] = int(effective_seed)
            info["seed_mode"] = eleven_d_seed_mode
        coords = np.asarray(info["sampling_coordinates_11d"], dtype=np.float64)
        return coords, info

    eager_coords_11d: np.ndarray | None = None
    eager_meta_11d: dict[str, Any] | None = None
    if (
        eleven_d_source in {"legacy_posterior_summary", "snapshot_0p1c"}
        or eleven_d_info is not None
        or (context is not None and not dry_run)
    ):
        eager_coords_11d, eager_meta_11d = _infer_eager_11d(context)

    def solver_factory():
        return build_registered_idaklu_solver(
            rtol=float(solver_cfg["rtol"]),
            atol=float(solver_cfg["atol"]),
            root_tol=float(solver_cfg["registered_algebraic_root_tol"]),
            root_step_tol=float(solver_cfg["registered_algebraic_root_step_tol"]),
        )

    def assemble(checkpoint: Any, ctx: Any) -> ContinuationTarget:
        nonlocal eager_coords_11d, eager_meta_11d
        if eager_coords_11d is None or eager_meta_11d is None:
            coords_11d, meta_11d = _infer_eager_11d(ctx)
            eager_coords_11d, eager_meta_11d = coords_11d, meta_11d
        else:
            coords_11d, meta_11d = eager_coords_11d, eager_meta_11d

        eleven_d_draw = _build_cell_rpt_11d_draw_from_coords(
            coords=coords_11d,
            prior_config=prior_cfg,
            cell_id=cell_id,
            rpt_cycle=start_rpt_cycle,
            protocol_history=protocol_history,
            summary_meta=meta_11d,
        )

        from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020

        function_overrides = {
            "Negative electrode volume change": PyBaMMFunctionHypothesis(
                function=graphite_volume_change_Ai2020,
                source_reference="PyBaMM OKane2022 Ai2020",
                status="source_transfer_hypothesis",
                rationale=str(
                    sim_cfg.get(
                        "negative_volume_change_function",
                        "PyBaMM26.4.3_OKane2022_graphite_volume_change_Ai2020_transfer_hypothesis",
                    )
                ),
            )
        }
        seven_d_tuple = tuple(float(v) for v in seven_d_info["seven_d_log10"])
        seven_d_role = str(seven_d_info["seven_d_role"])
        rpt_tail_seven_d = tuple(float(v) for v in ctx.seven_d_log10_values)
        rpt_tail_seven_d_role = "native_checkpoint_preserved"
        rpt_source_candidate = build_joule_mj1_7d_fixed_parameter_candidate(
            eleven_d_draw=eleven_d_draw,
            mechanistic_state=mech_state,
            reservoir_state=res_state,
            seven_d_log10_values=rpt_tail_seven_d,
            seven_d_role=rpt_tail_seven_d_role,
            plating_state_scale_mol_m3=base_cfg["plating_state_scale_mol_m3"],
            function_overrides=function_overrides,
        )
        condition = EndpointRPTCondition(observation_qv=start_obs_qv, native_context=ctx)
        request = build_endpoint_state_mapping_request(condition, coords_11d, prior_config=prior_cfg)

        def forward_factory(parameter_values, seven_d_values, *, equation_diagnostic=None):
            with corrected_spatial_averages():
                return JouleMj1WettedDomainForward(
                    full_parameter_values=parameter_values,
                    log10_7d_parameters=seven_d_values,
                    solver=solver_factory(),
                    handoff=checkpoint.pending_handoff,
                    amount_tolerance_mol=float(domain_cfg["amount_tolerance_mol"]),
                    volume_tolerance_m3=float(domain_cfg["volume_tolerance_m3"]),
                    max_step_duration=solver_cfg["max_step_duration"],
                    var_pts=solver_cfg["var_pts"],
                    positive_current_candidate=True,
                    material_volume_porosity_candidate=True,
                    negative_jtot_atol_a_m2=1e-10,
                    negative_jtot_atol_allow_cv=True,
                    **(
                        {"equation_diagnostic": equation_diagnostic}
                        if equation_diagnostic is not None
                        else {}
                    ),
                )

        rpt_run_kwargs = {
            "boundary": checkpoint.boundary,
            "handoff": checkpoint.pending_handoff,
            "mechanical_lam_increment_mol": checkpoint.mechanical_lam_increment_mol,
            "solver_factory": solver_factory,
            "max_step_duration": solver_cfg["max_step_duration"],
            "var_pts": solver_cfg["var_pts"],
            "amount_tolerance_mol": float(domain_cfg["amount_tolerance_mol"]),
            "volume_tolerance_m3": float(domain_cfg["volume_tolerance_m3"]),
            "ec_partial_molar_volume_m3_mol": float(domain_cfg["ec_partial_molar_volume_m3_mol"]),
            "positive_current_candidate": True,
            "material_volume_porosity_candidate": True,
            "negative_jtot_atol_a_m2": 1e-10,
            "method_contract": method_contract,
            "observed": None,
        }
        engine_kwargs = {
            "solver_factory": solver_factory,
            "var_pts": solver_cfg["var_pts"],
            "amount_tolerance_mol": float(domain_cfg["amount_tolerance_mol"]),
            "volume_tolerance_m3": float(domain_cfg["volume_tolerance_m3"]),
            "ec_partial_molar_volume_m3_mol": float(domain_cfg["ec_partial_molar_volume_m3_mol"]),
            "max_step_duration": solver_cfg["max_step_duration"],
            "seven_d_source": {
                "cell_id": cell_id,
                "start_rpt_cycle": start_rpt_cycle,
                "end_rpt_cycle": end_rpt_cycle,
                "protocol_history": protocol_history,
                "role": seven_d_role,
                "seven_d_source": seven_d_info.get("seven_d_source", "prior_mode"),
                "seven_d_source_kind": seven_d_info.get("seven_d_source_kind"),
                "seven_d_mode": seven_d_info.get("seven_d_mode", "explicit_vector"),
                "posterior_mean_role": seven_d_info.get("posterior_mean_role"),
                "num_samples": seven_d_info.get("num_samples"),
                "seed": seven_d_info.get("seed"),
                "posterior_dir": seven_d_info.get("posterior_dir"),
                "track_a_checkpoint_path": seven_d_info.get("track_a_checkpoint_path"),
                "parameter_truth_available": False,
                "verdict_emitted": False,
            },
        }
        return prepare_endpoint_targets(
            request=request,
            source_parameter_values=rpt_source_candidate.parameter_values,
            seven_d_log10_values=seven_d_tuple,
            seven_d_role=seven_d_role,
            rpt_tail_seven_d_log10_values=rpt_tail_seven_d,
            rpt_tail_seven_d_role=rpt_tail_seven_d_role,
            sei_reference_thickness_m=float(ctx.sei_reference_thickness_m),
            accessible_fraction=float(checkpoint.boundary.accessible_fraction),
            reference=reference,
            rpt_run_kwargs=rpt_run_kwargs,
            engine_kwargs=engine_kwargs,
            forward_factory=forward_factory,
            equation_diagnostic=equation_diagnostic,
        )

    recorded_solver_cfg = {
        **{k: v for k, v in solver_cfg.items() if k != "mode"},
        "kind": "IDAKLUSolver",
        "configured_base_solver": dict(solver_cfg),
    }
    return assemble, {
        "draw_start_11d": eager_meta_11d,
        "reference_id": reference.get("reference_id"),
        "solver": recorded_solver_cfg,
    }


def _resolve_seven_d_parameters(
    *,
    seven_d_source: str,
    seven_d_log10: Sequence[float] | None,
    track_a_checkpoint_path: str | Path | None,
    track_a_prior_path: str | Path | None,
    seven_d_mode: str,
    weak_eval_policy: str,
    track_a_particles: int,
    seed: int,
    seven_d_inferer: Callable[..., Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """Resolve 7D degradation parameters from explicit vector, Track A checkpoint, or prior mode."""
    from identification_7d.prior import DEFAULT_PRIOR_PATH, load_li2025_7d_prior

    if seven_d_log10 is not None:
        vec = [float(v) for v in seven_d_log10]
        if len(vec) != 7 or not np.isfinite(vec).all():
            raise ValueError("seven_d_log10 override must provide 7 finite values")
        return {
            "seven_d_log10": vec,
            "seven_d_source": "explicit",
            "seven_d_mode": "explicit_vector",
            "seven_d_role": "feasibility_seed",
            "posterior_mean_role": None,
            "num_samples": None,
            "accepted_sample_count": None,
            "draw_index": None,
            "seed": None,
            "device": None,
            "posterior_dir": None,
            "track_a_checkpoint_path": None,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    if seven_d_inferer is not None:
        resolved_7d = dict(seven_d_inferer())
        resolved_7d.setdefault("seven_d_source", seven_d_source)
        resolved_7d.setdefault("parameter_truth_available", False)
        resolved_7d.setdefault("verdict_emitted", False)
        return resolved_7d

    prior_path = Path(track_a_prior_path or DEFAULT_PRIOR_PATH).resolve()
    if seven_d_source == "track_a":
        from identification_7d.mscc_track_a import infer_adjacent_rpt_track_a_seven_d

        resolved_7d = dict(
            infer_adjacent_rpt_track_a_seven_d(
                track_a_checkpoint_path=track_a_checkpoint_path,
                prior_config_path=prior_path,
                seven_d_mode=seven_d_mode,
                weak_eval_policy=weak_eval_policy,
                n_particles=track_a_particles,
                seed=seed,
            )
        )
        resolved_7d["seven_d_source"] = "track_a"
        return resolved_7d

    if seven_d_source in {"prior_mode", "explicit"}:
        specs = load_li2025_7d_prior(prior_path)
        return {
            "seven_d_log10": [float(s.mode) for s in specs],
            "seven_d_source": "prior_mode",
            "seven_d_mode": "registered_prior_mode",
            "seven_d_role": "explicit_prior_draw",
            "posterior_mean_role": None,
            "num_samples": None,
            "accepted_sample_count": None,
            "draw_index": None,
            "seed": None,
            "device": None,
            "posterior_dir": None,
            "track_a_checkpoint_path": None,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    raise ValueError(
        f"seven_d_source must be one of {VALID_SEVEN_D_SOURCES}, got {seven_d_source!r}"
    )


def build_mode_b_cold_qv_target(
    *,
    cell_id: int,
    start_rpt_cycle: int,
    end_rpt_cycle: int,
    protocol_history: str,
    start_observation_qv: Any,
    eleven_d_coords: Sequence[float],
    eleven_d_meta: Mapping[str, Any],
    seven_d_info: Mapping[str, Any],
    seven_d_source: str,
    simulation_config_path: str | Path,
    prior_config_path: str | Path,
    data_dir: str | Path,
    rpt_reference: Mapping[str, Any] | None = None,
    root: str | Path | None = None,
) -> tuple[ContinuationTarget, dict[str, Any]]:
    """Build Mode B cold-Q-V ``ContinuationTarget`` + context/boundary kwargs without duplication."""
    from types import SimpleNamespace

    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from identification_7d.fixed_parameters import (
        PyBaMMFunctionHypothesis,
        RPT100MechanisticInitialState,
        RPT100ReservoirState,
        build_joule_mj1_7d_fixed_parameter_candidate,
    )
    from mscc_simulation.dryout_bridge import DryoutBoundary
    from mscc_simulation.rpt_protocol import _initial_handoff, load_nominal_rpt_method_contract
    from mscc_simulation.wetted_domain import SolidLithiumInventory
    from mscc_simulation.wetted_domain_boundary import AccessibleDomainBoundary
    from mscc_simulation.wetted_domain_forward import build_registered_idaklu_solver
    from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020

    resolved_root = Path(root or PROJECT_ROOT).resolve()
    sim_cfg, base_cfg, domain_cfg, _ = load_mscc_runtime_config(
        Path(simulation_config_path).expanduser().resolve(), root=resolved_root
    )
    prior_cfg = load_prior_config(Path(prior_config_path).expanduser().resolve())
    solver_cfg = dict(sim_cfg["solver"])
    method_contract = load_nominal_rpt_method_contract(
        resolved_root
        / sim_cfg["source_contracts"].get("method_contract", "configs/internal/joule_mj1_rpt_protocol.json")
    )
    resolved_protocol = (
        protocol_history[min(max(int(end_rpt_cycle) // 100 - 1, 0), len(protocol_history) - 1)]
        if isinstance(protocol_history, str)
        and len(protocol_history) > 0
        and all(ch in ("M", "D", "H") for ch in protocol_history)
        else "MSCC"
    )
    resolved_reference = _resolve_rpt_reference(
        cell_id=int(cell_id),
        protocol_code=resolved_protocol,
        data_dir=Path(data_dir).expanduser().resolve(),
        rpt_reference=rpt_reference,
    )
    obs_qv_arr = np.asarray(start_observation_qv, dtype=np.float32)

    def solver_factory():
        return build_registered_idaklu_solver(
            rtol=float(solver_cfg["rtol"]),
            atol=float(solver_cfg["atol"]),
            root_tol=float(solver_cfg["registered_algebraic_root_tol"]),
            root_step_tol=float(solver_cfg["registered_algebraic_root_step_tol"]),
        )

    eleven_d_draw = _build_cell_rpt_11d_draw_from_coords(
        coords=np.asarray(eleven_d_coords, dtype=np.float64),
        prior_config=prior_cfg,
        cell_id=int(cell_id),
        rpt_cycle=int(start_rpt_cycle),
        protocol_history=protocol_history,
        summary_meta=eleven_d_meta,
    )
    mech_state = RPT100MechanisticInitialState(
        **base_cfg["mechanistic_state"]["values"],
        source_status=base_cfg["mechanistic_state"]["source_status"],
        field_provenance=base_cfg["mechanistic_state"]["field_provenance"],
    )
    res_state = RPT100ReservoirState(
        **base_cfg["reservoir_state"]["values"],
        source_status=base_cfg["reservoir_state"]["source_status"],
        field_provenance=base_cfg["reservoir_state"]["field_provenance"],
    )
    function_overrides = {
        "Negative electrode volume change": PyBaMMFunctionHypothesis(
            function=graphite_volume_change_Ai2020,
            source_reference="PyBaMM OKane2022 Ai2020",
            status="source_transfer_hypothesis",
            rationale=str(
                sim_cfg.get(
                    "negative_volume_change_function",
                    "PyBaMM26.4.3_OKane2022_graphite_volume_change_Ai2020_transfer_hypothesis",
                )
            ),
        )
    }
    seven_d_tuple = tuple(float(v) for v in seven_d_info["seven_d_log10"])
    seven_d_role = str(seven_d_info["seven_d_role"])
    candidate = build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=eleven_d_draw,
        mechanistic_state=mech_state,
        reservoir_state=res_state,
        seven_d_log10_values=seven_d_tuple,
        seven_d_role=seven_d_role,
        plating_state_scale_mol_m3=base_cfg["plating_state_scale_mol_m3"],
        function_overrides=function_overrides,
    )
    seed_cfg = domain_cfg["accessible_domain_seed"]
    local_dry = DryoutBoundary.from_seed(base_cfg["reservoir_state"]["values"])
    boundary = AccessibleDomainBoundary(
        accessible_fraction=float(seed_cfg["accessible_fraction"]),
        dry_pore_volume_m3=float(seed_cfg["dry_pore_volume_m3"]),
        local=local_dry,
        dry_solid_increment=SolidLithiumInventory(**seed_cfg["dry_solid_increment_mol"]),
    )
    handoff = _initial_handoff(
        full_parameter_values=candidate.parameter_values,
        log10_7d_parameters=seven_d_tuple,
        solver_factory=solver_factory,
        max_step_duration=solver_cfg["max_step_duration"],
        var_pts=solver_cfg["var_pts"],
        boundary=boundary,
        amount_tolerance_mol=float(domain_cfg["amount_tolerance_mol"]),
        volume_tolerance_m3=float(domain_cfg["volume_tolerance_m3"]),
        positive_current_candidate=True,
        material_volume_porosity_candidate=True,
    )
    rpt_run_kwargs = {
        "full_parameter_values": candidate.parameter_values,
        "log10_7d_parameters": seven_d_tuple,
        "boundary": boundary,
        "handoff": handoff,
        "mechanical_lam_increment_mol": 0.0,
        "solver_factory": solver_factory,
        "max_step_duration": solver_cfg["max_step_duration"],
        "var_pts": solver_cfg["var_pts"],
        "amount_tolerance_mol": float(domain_cfg["amount_tolerance_mol"]),
        "volume_tolerance_m3": float(domain_cfg["volume_tolerance_m3"]),
        "ec_partial_molar_volume_m3_mol": float(domain_cfg["ec_partial_molar_volume_m3_mol"]),
        "positive_current_candidate": True,
        "material_volume_porosity_candidate": True,
        "negative_jtot_atol_a_m2": 1e-10,
        "method_contract": method_contract,
        "observed": None,
    }
    engine_kwargs = {
        "candidate": candidate,
        "solver_factory": solver_factory,
        "var_pts": solver_cfg["var_pts"],
        "amount_tolerance_mol": float(domain_cfg["amount_tolerance_mol"]),
        "volume_tolerance_m3": float(domain_cfg["volume_tolerance_m3"]),
        "ec_partial_molar_volume_m3_mol": float(domain_cfg["ec_partial_molar_volume_m3_mol"]),
        "max_step_duration": solver_cfg["max_step_duration"],
        "seven_d_source": {
            "cell_id": int(cell_id),
            "start_rpt_cycle": int(start_rpt_cycle),
            "end_rpt_cycle": int(end_rpt_cycle),
            "protocol_history": protocol_history,
            "role": seven_d_role,
            "seven_d_source": seven_d_info.get("seven_d_source", seven_d_source),
            "seven_d_mode": seven_d_info.get("seven_d_mode", "registered_prior_mode"),
            "parameter_truth_available": False,
            "verdict_emitted": False,
        },
    }
    dummy_context = {
        "cell_id": int(cell_id),
        "rpt_cycle": int(start_rpt_cycle),
        "source_phase": f"rpt{int(start_rpt_cycle)}_cold_qv_snapshot",
        "source_status": "cold_qv_initialization",
        "model_time_s": 0.0,
        "seven_d_log10_values": seven_d_tuple,
        "sei_reference_thickness_m": float(candidate.parameter_values["Initial SEI thickness [m]"]),
        "soc_zero_anchor_discharge_capacity_ah": None,
    }
    target = ContinuationTarget(
        request=SimpleNamespace(
            cell_id=int(cell_id),
            rpt_cycle=int(start_rpt_cycle),
            sampling_parameter_names=tuple(eleven_d_draw.parameter_names),
            physical_parameters_by_name=dict(eleven_d_draw.values_by_name),
            observation_qv=obs_qv_arr,
        ),
        forward=None,
        accessible_fraction=float(boundary.accessible_fraction),
        reference=dict(resolved_reference),
        rpt_run_kwargs=rpt_run_kwargs,
        engine_kwargs=engine_kwargs,
        candidate=candidate,
    )
    return target, {
        "boundary": boundary,
        "handoff": handoff,
        "candidate": candidate,
        "reference": resolved_reference,
        "method_contract": method_contract,
        "dummy_context": dummy_context,
        "observation_qv": obs_qv_arr,
    }


def _create_new_output_dir(output_dir: Path) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def _outside_registered_prior_scope(method: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Enter the labelled outside-prior scope only when the caller opted in.

    The scope is context-local (thread-isolated) and always restored. Callers
    that omit the flag enter ``strict_registered_7d_prior()`` so they cannot
    accidentally inherit an ambient diagnostic scope from an outer frame.
    """

    @functools.wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        from identification_7d.prior import (
            outside_registered_7d_prior_diagnostic,
            strict_registered_7d_prior,
        )

        diagnostic = kwargs.get("equation_diagnostic")
        allow_outside = bool(kwargs.get("allow_outside_registered_7d_prior", False))
        if diagnostic is not None:
            allow_outside = allow_outside or bool(
                getattr(diagnostic, "allow_outside_registered_7d_prior", False)
            )
        if allow_outside:
            with outside_registered_7d_prior_diagnostic():
                return method(*args, **kwargs)
        with strict_registered_7d_prior():
            return method(*args, **kwargs)

    return wrapper


@_outside_registered_prior_scope
def run_mscc_from_rpt(
    *,
    cell_id: int = 1,
    start_rpt_cycle: int = 0,
    cycles: int | None = None,
    end_rpt_cycle: int | None = None,
    action: Sequence[float] | None = None,
    mdh_protocol: str | None = None,
    action_schedule: Sequence[Sequence[float]] | None = None,
    checkpoint_path: str | Path | None = None,
    initialization_mode: str = "auto",
    external_qv_input: str | Path | np.ndarray | Mapping[str, Any] | None = None,
    external_qv_capacity_unit: str = "auto",
    eleven_d_source: str | None = None,
    eleven_d_model_dir: str | Path | None = None,
    eleven_d_mode: str = "draw",
    eleven_d_draw_count: int = 5,
    eleven_d_draw_index: int = 0,
    eleven_d_seed: int = 1106,
    eleven_d_seed_mode: str = "fixed",
    eleven_d_capacity_surrogate: str | Path | None = None,
    eleven_d_device: str = "cpu",
    eleven_d_inferer: Callable[..., Mapping[str, Any]] | None = None,
    eleven_d_info: Mapping[str, Any] | None = None,
    start_observation_qv: Any | None = None,
    seven_d_source: str = "track_a",
    seven_d_mode: str = "posterior_mean",
    seven_d_log10: Sequence[float] | None = None,
    track_a_checkpoint_path: str | Path | None = None,
    track_a_prior_path: str | Path | None = None,
    weak_eval_policy: str = "fixed_prior_mode",
    track_a_particles: int = 16,
    num_samples: int = 1000,
    seed: int = 1106,
    device: str = "cpu",
    output_dir: str | Path | None = None,
    run_terminal_0p1c_diagnostic: bool | None = None,
    run_terminal_0p1c: bool | None = None,
    run_terminal_nominal_rpt: bool | None = None,
    export_terminal_rpt_checkpoint: bool | None = None,
    terminal_rpt_cycle: int | None = None,
    terminal_checkpoint_dir: str | Path | None = None,
    terminal_0p1c_observation_qv: Any | None = None,
    run_per_cycle_capacity_measurement: bool = False,
    capacity_measurement_observation_qv: Any | None = None,
    capacity_measurement_repeats: int = 1,
    require_reload_capacity_within_5mah: bool = False,
    run_start_only_capacity_measurement: bool = False,
    stop_after_reload_capacity_check: bool = False,
    rpt_reference: Mapping[str, Any] | None = None,
    dry_run: bool = False,
    data_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    project_root: str | Path | None = None,
    simulation_config_path: str | Path | None = None,
    prior_config_path: str | Path | None = None,
    metadata_loader: Callable[..., Mapping[str, Any]] | None = None,
    seven_d_inferer: Callable[..., Mapping[str, Any]] | None = None,
    target_assembler_builder: Callable[..., Any] | None = None,
    target_assembler: Callable[..., Any] | None = None,
    checkpoint_loader: Callable[[str | Path], Any] | None = None,
    context_factory: Callable[[Any], Any] | None = None,
    continuation_runner: Callable[..., Mapping[str, Any]] | None = None,
    posterior_dir: str | Path | None = None,
    query_dir: str | Path | None = None,
    interval_index_path: str | Path | None = None,
    draw_index: int = 0,
    protocol_metadata_only: bool = False,
    allow_outside_registered_7d_prior: bool = False,
    equation_diagnostic: Any | None = None,
) -> dict[str, Any]:
    """Run arbitrary-RPT -> N-cycle MSCC -> terminal RPT pipeline (Mode A or Mode B).

    - Mode A (``native_checkpoint``): Warm-loads an upstream ``endpoint_checkpoint.json``.
    - Mode B (``cold_qv``): Cold-starts from external 0.1C Q-V data via ``SBI_0.1C`` and
      uniform BOL wetted-domain PyBaMM state when no native checkpoint is used.
    """
    from data_processing.mj1_raw_qv import load_config as load_prior_config, load_external_rpt_qv

    if run_terminal_0p1c_diagnostic is not None and run_terminal_0p1c is not None and bool(run_terminal_0p1c_diagnostic) != bool(run_terminal_0p1c):
        raise ValueError("conflicting run_terminal_0p1c_diagnostic and run_terminal_0p1c values")
    term_0p1c = bool(run_terminal_0p1c if run_terminal_0p1c_diagnostic is None else run_terminal_0p1c_diagnostic)
    if term_0p1c and (run_terminal_nominal_rpt is True or export_terminal_rpt_checkpoint is True):
        raise ValueError(
            "run_terminal_0p1c and run_terminal_nominal_rpt/export_terminal_rpt_checkpoint cannot both be True"
        )
    term_export = (not term_0p1c) if export_terminal_rpt_checkpoint is None else bool(export_terminal_rpt_checkpoint)
    term_nominal = (True if term_export else (not term_0p1c)) if run_terminal_nominal_rpt is None else (bool(run_terminal_nominal_rpt) or term_export)
    if not isinstance(run_per_cycle_capacity_measurement, bool):
        raise ValueError("run_per_cycle_capacity_measurement must be boolean")
    if not isinstance(require_reload_capacity_within_5mah, bool):
        raise ValueError("require_reload_capacity_within_5mah must be boolean")
    if not isinstance(run_start_only_capacity_measurement, bool):
        raise ValueError("run_start_only_capacity_measurement must be boolean")
    if not isinstance(stop_after_reload_capacity_check, bool):
        raise ValueError("stop_after_reload_capacity_check must be boolean")
    if not isinstance(allow_outside_registered_7d_prior, bool):
        raise ValueError("allow_outside_registered_7d_prior must be boolean")
    if equation_diagnostic is not None:
        from mscc_simulation.equation_diagnostic import EquationDiagnosticSpec

        if not isinstance(equation_diagnostic, EquationDiagnosticSpec):
            raise TypeError("equation_diagnostic must be an EquationDiagnosticSpec or None")
        if equation_diagnostic.development_only is not True:
            raise ValueError("equation diagnostics are development-only")
        if equation_diagnostic.allow_outside_registered_7d_prior:
            allow_outside_registered_7d_prior = True
    if run_start_only_capacity_measurement and run_per_cycle_capacity_measurement:
        raise ValueError("start-only and per-cycle capacity measurements are mutually exclusive")
    if run_start_only_capacity_measurement and not term_nominal:
        raise ValueError("start-only capacity measurement requires terminal nominal RPT")
    if isinstance(capacity_measurement_repeats, bool) or not isinstance(capacity_measurement_repeats, int) or capacity_measurement_repeats < 1:
        raise ValueError("capacity_measurement_repeats must be a positive integer")
    capacity_measurement_enabled = bool(
        run_per_cycle_capacity_measurement or run_start_only_capacity_measurement
    )
    metadata_protocol_only = bool(protocol_metadata_only or capacity_measurement_enabled)

    if initialization_mode not in VALID_INITIALIZATION_MODES:
        raise ValueError(
            f"initialization_mode must be one of {VALID_INITIALIZATION_MODES}, got {initialization_mode!r}"
        )
    if seven_d_source not in VALID_SEVEN_D_SOURCES:
        raise ValueError(
            f"seven_d_source must be one of {VALID_SEVEN_D_SOURCES}, got {seven_d_source!r}"
        )
    if eleven_d_mode not in VALID_ELEVEN_D_MODES:
        raise ValueError(
            f"eleven_d_mode must be one of {VALID_ELEVEN_D_MODES}, got {eleven_d_mode!r}"
        )
    if eleven_d_seed_mode not in VALID_ELEVEN_D_SEED_MODES:
        raise ValueError(
            f"eleven_d_seed_mode must be one of {VALID_ELEVEN_D_SEED_MODES}, got {eleven_d_seed_mode!r}"
        )
    resolved_capacity_surrogate: Path | None = (
        None
        if eleven_d_capacity_surrogate is None
        else Path(eleven_d_capacity_surrogate).expanduser().resolve()
    )
    if resolved_capacity_surrogate is not None and not resolved_capacity_surrogate.is_file():
        raise FileNotFoundError(f"capacity surrogate not found: {resolved_capacity_surrogate}")
    if eleven_d_mode not in SURROGATE_ELEVEN_D_MODES and resolved_capacity_surrogate is not None:
        raise ValueError(
            f"eleven_d_capacity_surrogate is only supported with eleven_d_mode in {SURROGATE_ELEVEN_D_MODES}"
        )
    resolved_selector_identity: dict[str, Any] | None = None
    if eleven_d_mode not in SURROGATE_ELEVEN_D_MODES or eleven_d_info is None:
        resolved_selector_identity = _resolve_selector_identity(
            eleven_d_mode=eleven_d_mode,
            eleven_d_capacity_surrogate=resolved_capacity_surrogate,
            eleven_d_info=eleven_d_info,
        )

    if action_schedule is not None and len(action_schedule) == 0:
        raise ValueError("action_schedule cannot be empty")
    effective_cycles = (
        len(action_schedule)
        if (cycles is None and action_schedule is not None)
        else cycles
    )
    cid, start_rpt, end_rpt, n_cycles = validate_rpt_interval(
        cell_id, start_rpt_cycle, cycles=effective_cycles, end_rpt_cycle=end_rpt_cycle
    )
    root = Path(project_root or PROJECT_ROOT).resolve()
    if equation_diagnostic is not None:
        _require_registered_development_cell(cid, root=root)
    schedule, protocol_meta = expand_action_schedule_with_meta(
        action=action,
        mdh_protocol=mdh_protocol,
        action_schedule=action_schedule,
        cycles=n_cycles,
    )
    if equation_diagnostic is not None:
        protocol_meta = {
            **dict(protocol_meta),
            "exact_waveform_match": False,
        }
    if term_export and not term_nominal:
        term_nominal = True

    data_path = Path(data_dir or data_root()).expanduser().resolve()
    results_path = Path(results_dir or results_root()).expanduser().resolve()
    sim_cfg_path = (
        Path(simulation_config_path).expanduser().resolve()
        if simulation_config_path is not None
        else (root / DEFAULT_SIMULATION_CONFIG).resolve()
    )
    prior_cfg_path = (
        Path(prior_config_path).expanduser().resolve()
        if prior_config_path is not None
        else (root / DEFAULT_PRIOR_CONFIG).resolve()
    )

    sim_cfg, base_cfg, domain_cfg, sim_cfg_path = load_mscc_runtime_config(sim_cfg_path, root=root)
    if output_dir is None:
        if not dry_run:
            raise ValueError("output_dir is required unless dry_run=True")
        out_path = (results_path / "MSCC/dry_run_preview").resolve()
    else:
        out_path = Path(output_dir).expanduser().resolve()
        if not dry_run and out_path.exists():
            raise FileExistsError(f"refusing existing MSCC continuation output: {out_path}")

    # Load external Q-V input if provided.
    external_qv_meta: dict[str, Any] | None = None
    resolved_start_qv = start_observation_qv
    if external_qv_input is not None:
        if resolved_start_qv is not None:
            raise ValueError("specify at most one of external_qv_input or start_observation_qv")
        resolved_start_qv, external_qv_meta = load_external_rpt_qv(
            external_qv_input,
            prior_config=load_prior_config(prior_cfg_path),
            capacity_unit=external_qv_capacity_unit,
        )

    # Determine Mode A (native_checkpoint) vs Mode B (cold_qv).
    resolved_ckpt: Path | None = None
    if initialization_mode == "cold_qv":
        if checkpoint_path is not None:
            raise ValueError("checkpoint_path cannot be passed with initialization_mode='cold_qv'")
        selected_mode = "cold_qv"
    elif initialization_mode == "native_checkpoint":
        resolved_ckpt = resolve_endpoint_checkpoint_path(
            results_dir=results_path,
            cell_id=cid,
            start_rpt_cycle=start_rpt,
            checkpoint_path=checkpoint_path,
            allow_missing=False,
        )
        selected_mode = "native_checkpoint"
    else:
        resolved_ckpt = resolve_endpoint_checkpoint_path(
            results_dir=results_path,
            cell_id=cid,
            start_rpt_cycle=start_rpt,
            checkpoint_path=checkpoint_path,
            allow_missing=(checkpoint_path is None),
        )
        if resolved_ckpt is not None:
            selected_mode = "native_checkpoint"
        elif resolved_start_qv is not None or start_rpt == 0:
            selected_mode = "cold_qv"
        else:
            # Fail closed with clear missing checkpoint message if neither checkpoint nor cold Q-V exists.
            resolve_endpoint_checkpoint_path(
                results_dir=results_path,
                cell_id=cid,
                start_rpt_cycle=start_rpt,
                checkpoint_path=None,
                allow_missing=False,
            )
            selected_mode = "native_checkpoint"

    resolved_11d_source = (
        str(eleven_d_source)
        if eleven_d_source is not None
        else ("conditional_sbi" if selected_mode == "native_checkpoint" else "snapshot_0p1c")
    )
    if resolved_11d_source not in VALID_ELEVEN_D_SOURCES:
        raise ValueError(
            f"eleven_d_source must be one of {VALID_ELEVEN_D_SOURCES}, got {resolved_11d_source!r}"
        )
    if eleven_d_mode in SURROGATE_ELEVEN_D_MODES and eleven_d_info is None:
        if resolved_11d_source != "conditional_sbi":
            raise ValueError(
                f"eleven_d_mode={eleven_d_mode!r} requires eleven_d_source='conditional_sbi'"
            )
        if resolved_capacity_surrogate is None:
            raise ValueError(
                f"eleven_d_mode={eleven_d_mode!r} requires eleven_d_capacity_surrogate"
            )

    meta_fn = metadata_loader or _load_protocol_metadata_without_mdh_feature
    metadata_kwargs = {
        "root": root,
        "cell_id": cid,
        "start_rpt_cycle": start_rpt,
        "end_rpt_cycle": end_rpt,
        "data_dir": data_path,
        "results_dir": results_path,
        "query_dir": query_dir,
        "interval_index_path": interval_index_path,
        "default_protocol_code": str(protocol_meta.get("source_protocol", "MSCC")),
    }
    if meta_fn is _load_protocol_metadata_without_mdh_feature:
        metadata_kwargs["protocol_metadata_only"] = metadata_protocol_only
    proto_meta = dict(meta_fn(**metadata_kwargs))
    if equation_diagnostic is not None:
        if str(proto_meta.get("split", "")).lower() != "development":
            raise ValueError("equation diagnostics are restricted to the development split")
        if selected_mode != "native_checkpoint":
            raise ValueError("equation diagnostics require a native RPT checkpoint")
    seven_d_info = _resolve_seven_d_parameters(
        seven_d_source=seven_d_source,
        seven_d_log10=seven_d_log10,
        track_a_checkpoint_path=track_a_checkpoint_path,
        track_a_prior_path=track_a_prior_path,
        seven_d_mode=seven_d_mode,
        weak_eval_policy=weak_eval_policy,
        track_a_particles=track_a_particles,
        seed=seed,
        seven_d_inferer=seven_d_inferer,
    )
    from identification_7d.fixed_parameters import JouleMJ17DFixedParameterError
    from identification_7d.prior import (
        Li2025SevenDParameterError,
        decode_li2025_7d,
        is_outside_registered_li2025_7d_prior,
    )

    try:
        actual_outside_prior = is_outside_registered_li2025_7d_prior(
            seven_d_info["seven_d_log10"]
        )
        decode_li2025_7d(
            seven_d_info["seven_d_log10"],
            allow_outside_registered_prior=bool(allow_outside_registered_7d_prior),
        )
    except Li2025SevenDParameterError as exc:
        raise JouleMJ17DFixedParameterError(str(exc)) from exc
    seven_d_info = {
        **dict(seven_d_info),
        "outside_registered_li2025_prior": bool(actual_outside_prior),
    }
    if actual_outside_prior:
        seven_d_info["diagnostic"] = True
    is_diagnostic_run = bool(actual_outside_prior or seven_d_info.get("diagnostic", False))

    from mscc_simulation.rpt_protocol import load_nominal_rpt_method_contract

    method_contract = load_nominal_rpt_method_contract(
        root / sim_cfg["source_contracts"].get("method_contract", "configs/internal/joule_mj1_rpt_protocol.json")
    )
    resolved_protocol = (
        str(proto_meta["protocol_code"])
        if str(proto_meta.get("protocol_code", "")) in ("M", "D", "H")
        else "MSCC"
    )
    resolved_reference = _resolve_rpt_reference(
        cell_id=cid,
        protocol_code=resolved_protocol,
        data_dir=data_path,
        rpt_reference=rpt_reference,
    )
    term_rpt_cycle = int(end_rpt if terminal_rpt_cycle is None else terminal_rpt_cycle)
    term_ckpt_dir: Path | None = None
    if term_export:
        term_ckpt_dir = (
            Path(terminal_checkpoint_dir).expanduser().resolve()
            if terminal_checkpoint_dir is not None
            else (out_path / f"rpt_{term_rpt_cycle}_checkpoint").resolve()
        )

    # ------------------------------------------------------------------
    # Mode A: Warm-load existing native RPT checkpoint
    # ------------------------------------------------------------------
    if selected_mode == "native_checkpoint":
        assert resolved_ckpt is not None
        checkpoint, context = load_endpoint_continuation_context(
            resolved_ckpt,
            checkpoint_loader=checkpoint_loader,
            context_factory=context_factory,
        )
        validate_checkpoint_for_adjacent_rpt(checkpoint, cell_id=cid, start_rpt_cycle=start_rpt)

        if target_assembler is not None:
            assemble_fn = target_assembler
            target_meta = {
                "draw_start_11d": None,
                "reference_id": resolved_reference.get("reference_id"),
                "solver": dict(sim_cfg["solver"]),
            }
        else:
            assembler_builder = target_assembler_builder or _build_default_target_assembler
            assemble_fn, target_meta = assembler_builder(
                root=root,
                data_dir=data_path,
                results_dir=results_path,
                simulation_config_path=sim_cfg_path,
                prior_config_path=prior_cfg_path,
                cell_id=cid,
                start_rpt_cycle=start_rpt,
                end_rpt_cycle=end_rpt,
                protocol_history=proto_meta["protocol_history"],
                seven_d_info=seven_d_info,
                eleven_d_source=resolved_11d_source,
                eleven_d_model_dir=(None if eleven_d_model_dir is None else Path(eleven_d_model_dir)),
                eleven_d_mode=eleven_d_mode,
                eleven_d_draw_count=eleven_d_draw_count,
                eleven_d_draw_index=eleven_d_draw_index,
                eleven_d_seed=eleven_d_seed,
                **(
                    {"eleven_d_seed_mode": eleven_d_seed_mode}
                    if eleven_d_seed_mode != "fixed"
                    else {}
                ),
                **(
                    {"eleven_d_capacity_surrogate": resolved_capacity_surrogate}
                    if resolved_capacity_surrogate is not None
                    else {}
                ),
                eleven_d_device=eleven_d_device,
                eleven_d_inferer=eleven_d_inferer,
                eleven_d_info=eleven_d_info,
                start_observation_qv=resolved_start_qv,
                context=context,
                rpt_reference=resolved_reference,
                dry_run=dry_run,
                **(
                    {"equation_diagnostic": equation_diagnostic}
                    if equation_diagnostic is not None
                    else {}
                ),
            )

        term_qv = terminal_0p1c_observation_qv
        if term_0p1c and term_qv is None:
            try:
                term_qv = load_observation_qv(data_dir=data_path, cell_id=cid, rpt_cycle=end_rpt)
            except FileNotFoundError:
                term_qv = None

        planned_payload = {
            "status": "dry_run_ready" if dry_run else "running",
            "purpose": "arbitrary_rpt_mscc_forward",
            "initialization_mode": "native_checkpoint",
            "cell_id": cid,
            "start_rpt_cycle": start_rpt,
            "end_rpt_cycle": end_rpt,
            "cycles": n_cycles,
            "checkpoint_path": str(resolved_ckpt),
            "checkpoint_cell_id": int(getattr(checkpoint, "cell_id", cid)),
            "checkpoint_rpt_cycle": int(getattr(checkpoint, "rpt_cycle", start_rpt)),
            "split": proto_meta["split"],
            "protocol_history": proto_meta["protocol_history"],
            "protocol_code": proto_meta["protocol_code"],
            "mscc_protocol_adaptation": protocol_meta,
            "action_schedule_length": len(schedule),
            "action_first": list(schedule[0]),
            "external_qv_meta": external_qv_meta,
            "eleven_d_source": resolved_11d_source,
            "eleven_d_mode": eleven_d_mode,
            "selector_identity": (
                target_meta["draw_start_11d"].get("selector_identity", resolved_selector_identity)
                if isinstance(target_meta.get("draw_start_11d"), Mapping)
                else resolved_selector_identity
            ),
            **(
                {"eleven_d_capacity_surrogate": str(resolved_capacity_surrogate)}
                if resolved_capacity_surrogate is not None
                else {}
            ),
            "draw_start_11d": target_meta["draw_start_11d"],
            "seven_d_source": seven_d_info.get("seven_d_source", seven_d_source),
            "seven_d_inference": dict(seven_d_info),
            "reference_id": target_meta["reference_id"],
            "solver": target_meta["solver"],
            "simulation_config_path": str(sim_cfg_path),
            "prior_config_path": str(prior_cfg_path),
            "run_terminal_0p1c_diagnostic": term_0p1c,
            "run_terminal_nominal_rpt": term_nominal,
            "export_terminal_rpt_checkpoint": term_export,
            "run_per_cycle_capacity_measurement": run_per_cycle_capacity_measurement,
            "capacity_measurement_repeats": capacity_measurement_repeats,
            "protocol_metadata_only": metadata_protocol_only,
            "require_reload_capacity_within_5mah": require_reload_capacity_within_5mah,
            "run_start_only_capacity_measurement": run_start_only_capacity_measurement,
            "stop_after_reload_capacity_check": stop_after_reload_capacity_check,
            "terminal_rpt_cycle": term_rpt_cycle if term_nominal else None,
            "terminal_checkpoint_dir": None if term_ckpt_dir is None else str(term_ckpt_dir),
            "source_matched": False,
            "diagnostic": is_diagnostic_run,
            **(
                {"equation_diagnostic": equation_diagnostic.as_record()}
                if equation_diagnostic is not None
                else {}
            ),
            "outside_registered_li2025_prior": bool(actual_outside_prior),
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
        if dry_run:
            return planned_payload

        _create_new_output_dir(out_path)
        write_json_atomic(out_path / "run_manifest.json", planned_payload)
        write_json_atomic(
            out_path / "inputs.json",
            {
                **planned_payload,
                "checkpoint_upstream_seven_d_log10": [
                    float(v) for v in tuple(getattr(context, "seven_d_log10_values", ()) or ())
                ],
                "target_interval_seven_d_log10": [float(v) for v in seven_d_info["seven_d_log10"]],
                "action_schedule": {"actions": [list(a) for a in schedule]},
            },
        )
        runner = continuation_runner or run_continuation_from_context
        target = assemble_fn(checkpoint, context)
        continuation = runner(
            checkpoint,
            context,
            target=target,
            action_schedule=schedule,
            output_dir=out_path,
            run_terminal_0p1c_diagnostic=term_0p1c,
            terminal_0p1c_observation_qv=term_qv,
            run_terminal_nominal_rpt=term_nominal,
            terminal_rpt_cycle=term_rpt_cycle if term_nominal else None,
            terminal_rpt_reference=resolved_reference if term_nominal else None,
            terminal_rpt_method_contract=method_contract if term_nominal else None,
            terminal_checkpoint_dir=term_ckpt_dir,
            terminal_nominal_rpt_qv=term_qv,
            rpt_tail_filename=f"rpt{start_rpt}_tail.json",
            run_per_cycle_capacity_measurement=run_per_cycle_capacity_measurement,
            capacity_measurement_observation_qv=capacity_measurement_observation_qv,
            capacity_measurement_repeats=capacity_measurement_repeats,
            capacity_measurement_reference=resolved_reference if capacity_measurement_enabled else None,
            capacity_measurement_rpt_cycle=term_rpt_cycle if capacity_measurement_enabled else None,
            capacity_measurement_method_contract=method_contract if capacity_measurement_enabled else None,
            require_reload_capacity_within_5mah=require_reload_capacity_within_5mah,
            run_start_only_capacity_measurement=run_start_only_capacity_measurement,
            stop_after_reload_capacity_check=stop_after_reload_capacity_check,
        )
        final_summary = {**planned_payload, "status": str(continuation.get("status", "unknown")), "continuation": dict(continuation)}
        write_json_atomic(out_path / "adjacent_rpt_mscc_summary.json", final_summary)
        return final_summary

    # ------------------------------------------------------------------
    # Mode B: Pure external 0.1C Q-V cold-start (no native checkpoint)
    # ------------------------------------------------------------------
    if resolved_start_qv is None:
        resolved_start_qv = load_observation_qv(data_path, cell_id=cid, rpt_cycle=start_rpt)

    prior_cfg = load_prior_config(prior_cfg_path)
    if eleven_d_info is not None:
        meta_11d = dict(eleven_d_info)
        coords_11d = np.asarray(meta_11d["sampling_coordinates_11d"], dtype=np.float64)
    elif resolved_11d_source == "legacy_posterior_summary":
        coords_11d, meta_11d = _load_11d_sampling_coordinates(results_path, cell_id=cid, rpt_cycle=start_rpt)
    else:
        from identification_11d.endpoint_shared import infer_snapshot_11d_from_qv

        model_11d = (
            Path(eleven_d_model_dir).expanduser().resolve()
            if eleven_d_model_dir is not None
            else (root / DEFAULT_SNAPSHOT_11D_MODEL_RELATIVE).resolve()
        )
        inferrer = eleven_d_inferer or infer_snapshot_11d_from_qv
        effective_seed = _effective_eleven_d_seed(
            base_seed=eleven_d_seed,
            seed_mode=eleven_d_seed_mode,
            cell_id=cid,
            rpt_cycle=start_rpt,
        )
        meta_11d = dict(
            inferrer(
                observation_qv=resolved_start_qv,
                model_dir=model_11d,
                prior_config=prior_cfg,
                prior_config_path=prior_cfg_path,
                mode=eleven_d_mode,
                draw_count=eleven_d_draw_count,
                draw_index=eleven_d_draw_index,
                seed=effective_seed,
                device=eleven_d_device,
            )
        )
        if eleven_d_seed_mode == "per_endpoint_hash":
            meta_11d["effective_seed"] = int(effective_seed)
            meta_11d["seed_mode"] = eleven_d_seed_mode
        coords_11d = np.asarray(meta_11d["sampling_coordinates_11d"], dtype=np.float64)

    solver_cfg = dict(sim_cfg["solver"])
    recorded_solver_cfg = {
        **{k: v for k, v in solver_cfg.items() if k != "mode"},
        "kind": "IDAKLUSolver",
        "configured_base_solver": dict(solver_cfg),
    }
    planned_payload = {
        "status": "dry_run_ready" if dry_run else "running",
        "purpose": "arbitrary_rpt_mscc_forward",
        "initialization_mode": "cold_qv",
        "cell_id": cid,
        "start_rpt_cycle": start_rpt,
        "end_rpt_cycle": end_rpt,
        "cycles": n_cycles,
        "checkpoint_path": None,
        "split": proto_meta["split"],
        "protocol_history": proto_meta["protocol_history"],
        "protocol_code": proto_meta["protocol_code"],
        "mscc_protocol_adaptation": protocol_meta,
        "action_schedule_length": len(schedule),
        "action_first": list(schedule[0]),
        "external_qv_meta": external_qv_meta,
        "eleven_d_source": resolved_11d_source,
        "eleven_d_mode": eleven_d_mode,
        "selector_identity": resolved_selector_identity,
        "draw_start_11d": meta_11d,
        "seven_d_source": seven_d_info.get("seven_d_source", seven_d_source),
        "seven_d_inference": dict(seven_d_info),
        "reference_id": resolved_reference.get("reference_id"),
        "solver": recorded_solver_cfg,
        "simulation_config_path": str(sim_cfg_path),
        "prior_config_path": str(prior_cfg_path),
        "run_terminal_0p1c_diagnostic": term_0p1c,
        "run_terminal_nominal_rpt": term_nominal,
        "export_terminal_rpt_checkpoint": term_export,
        "run_per_cycle_capacity_measurement": run_per_cycle_capacity_measurement,
        "capacity_measurement_repeats": capacity_measurement_repeats,
        "protocol_metadata_only": metadata_protocol_only,
        "require_reload_capacity_within_5mah": require_reload_capacity_within_5mah,
        "run_start_only_capacity_measurement": run_start_only_capacity_measurement,
        "stop_after_reload_capacity_check": stop_after_reload_capacity_check,
        "terminal_rpt_cycle": term_rpt_cycle if term_nominal else None,
        "terminal_checkpoint_dir": None if term_ckpt_dir is None else str(term_ckpt_dir),
        "source_matched": False,
        "diagnostic": is_diagnostic_run,
        **(
            {"equation_diagnostic": equation_diagnostic.as_record()}
            if equation_diagnostic is not None
            else {}
        ),
        "outside_registered_li2025_prior": bool(actual_outside_prior),
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    if dry_run:
        return planned_payload

    from types import SimpleNamespace
    from mscc_simulation.endpoint_initial_state import run_bol_rpt_and_prepare

    target, mode_b_bundle = build_mode_b_cold_qv_target(
        cell_id=cid,
        start_rpt_cycle=start_rpt,
        end_rpt_cycle=end_rpt,
        protocol_history=proto_meta["protocol_history"],
        start_observation_qv=resolved_start_qv,
        eleven_d_coords=coords_11d,
        eleven_d_meta=meta_11d,
        seven_d_info=seven_d_info,
        seven_d_source=seven_d_source,
        simulation_config_path=sim_cfg_path,
        prior_config_path=prior_cfg_path,
        data_dir=data_path,
        rpt_reference=resolved_reference,
        root=root,
    )
    dummy_context = mode_b_bundle["dummy_context"]
    candidate = mode_b_bundle["candidate"]
    boundary = mode_b_bundle["boundary"]
    handoff = mode_b_bundle["handoff"]
    rpt_run_kwargs = target.rpt_run_kwargs
    engine_kwargs = target.engine_kwargs

    _create_new_output_dir(out_path)
    write_json_atomic(out_path / "run_manifest.json", planned_payload)
    runner = continuation_runner or run_continuation_from_context
    continuation = runner(
        None,
        SimpleNamespace(**dummy_context),
        target=target,
        action_schedule=schedule,
        output_dir=out_path,
        chain_runner=lambda _req, **_kw: run_bol_rpt_and_prepare(
            cell_id=cid,
            rpt_cycle=start_rpt,
            reference=mode_b_bundle["reference"],
            observation_qv=resolved_start_qv,
            candidate=candidate,
            boundary=boundary,
            handoff=handoff,
            mechanical_lam_increment_mol=0.0,
            rpt_run_kwargs=rpt_run_kwargs,
            engine_kwargs=engine_kwargs,
        ),
        run_terminal_0p1c_diagnostic=term_0p1c,
        terminal_0p1c_observation_qv=terminal_0p1c_observation_qv,
        run_terminal_nominal_rpt=term_nominal,
        terminal_rpt_cycle=term_rpt_cycle if term_nominal else None,
        terminal_rpt_reference=mode_b_bundle["reference"] if term_nominal else None,
        terminal_rpt_method_contract=mode_b_bundle["method_contract"] if term_nominal else None,
        terminal_checkpoint_dir=term_ckpt_dir,
        terminal_nominal_rpt_qv=terminal_0p1c_observation_qv,
        rpt_tail_filename=f"rpt{start_rpt}_tail.json",
        run_per_cycle_capacity_measurement=run_per_cycle_capacity_measurement,
        capacity_measurement_observation_qv=capacity_measurement_observation_qv,
        capacity_measurement_repeats=capacity_measurement_repeats,
        capacity_measurement_reference=mode_b_bundle["reference"] if capacity_measurement_enabled else None,
        capacity_measurement_rpt_cycle=term_rpt_cycle if capacity_measurement_enabled else None,
        capacity_measurement_method_contract=mode_b_bundle["method_contract"] if capacity_measurement_enabled else None,
        require_reload_capacity_within_5mah=require_reload_capacity_within_5mah,
        run_start_only_capacity_measurement=run_start_only_capacity_measurement,
        stop_after_reload_capacity_check=stop_after_reload_capacity_check,
    )
    final_summary = {
        **planned_payload,
        "status": str(continuation.get("status", "unknown")),
        "continuation": dict(continuation),
    }
    write_json_atomic(out_path / "adjacent_rpt_mscc_summary.json", final_summary)
    return final_summary


def run_adjacent_rpt_mscc(
    *,
    cell_id: int = 1,
    start_rpt_cycle: int = 200,
    end_rpt_cycle: int = 300,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compatibility wrapper forwarding arbitrary ``(cell_id, start_rpt_cycle, end_rpt_cycle)`` to :func:`run_mscc_from_rpt`."""
    return run_mscc_from_rpt(
        cell_id=cell_id,
        start_rpt_cycle=start_rpt_cycle,
        end_rpt_cycle=end_rpt_cycle,
        **kwargs,
    )
