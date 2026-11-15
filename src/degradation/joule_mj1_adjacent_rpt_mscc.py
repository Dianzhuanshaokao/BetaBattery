"""Generic adjacent-RPT 7D posterior inference + endpoint warm-load MSCC workflow.

Given an adjacent RPT pair ``(cell_id, start_rpt_cycle, end_rpt_cycle)`` and an
MSCC action schedule, this module:

1. validates the RPT pair and expands/validates the 4D MSCC actions;
2. resolves the saved ``start_rpt_cycle`` full-charge native endpoint checkpoint;
3. infers the interval 7D degradation parameters from the shared 7D posterior;
4. maps ``start_rpt_cycle`` 11D effective posterior coordinates via accepted
   wetted-domain handoff + particle projection while preserving ``L_SEI,ref``;
5. runs the ``start_rpt_cycle`` RPT tail, 0.5C preparation to 10% SOC, MSCC
   cycles, and optional terminal 0.1C full-charge + full-discharge Q-V check.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
import json
import math
from pathlib import Path
import traceback
from typing import Any

import numpy as np

from project_paths import PROJECT_ROOT, data_root, results_root
from degradation.joule_mj1_endpoint_continuation import (
    SUMMARY_FILENAME,
    load_action_schedule,
    normalize_action_schedule,
    prepare_endpoint_targets,
    run_endpoint_continuation,
    write_json_atomic,
)
from degradation.joule_mj1_mscc import validate_mscc_action
from degradation.joule_mj1_spatial_average import corrected_spatial_averages


VALID_RPT_CYCLES = (100, 200, 300, 400, 500)
RPT_INTERVAL_STEP = 100
DEFAULT_SIMULATION_CONFIG = Path("configs/joule_mj1_7d_simulation.json")
DEFAULT_PRIOR_CONFIG = Path("configs/sbi_0p1c_prior.json")
DEFAULT_POSTERIOR_MODEL_RELATIVE = Path("model/7D/joule_mj1_7d_interval_model_corrected")
DEFAULT_QUERY_RESULTS_RELATIVE = Path("7D/interval_posterior/formal_seed7_corrected")
DEFAULT_INTERVAL_INDEX_RELATIVE = Path(
    "7D/interval_campaign/formal_seed7_8_per_interval_corrected/interval_index.json"
)


def _require_non_bool_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def validate_adjacent_rpt_pair(
    cell_id: int,
    start_rpt_cycle: int,
    end_rpt_cycle: int,
) -> tuple[int, int, int]:
    """Validate cell identifier and adjacent RPT pair for endpoint warm-load."""
    cid = _require_non_bool_int(cell_id, name="cell_id")
    if cid <= 0:
        raise ValueError(f"cell_id must be a positive integer, got {cid!r}")
    start_rpt = _require_non_bool_int(start_rpt_cycle, name="start_rpt_cycle")
    end_rpt = _require_non_bool_int(end_rpt_cycle, name="end_rpt_cycle")
    if start_rpt not in VALID_RPT_CYCLES or end_rpt not in VALID_RPT_CYCLES:
        raise ValueError(
            f"RPT cycles must belong to {VALID_RPT_CYCLES}, got ({start_rpt}, {end_rpt})"
        )
    if start_rpt == 100:
        raise ValueError(
            "RPT100 has no upstream full_charge endpoint_checkpoint.json for warm-loading; "
            "use start_rpt_cycle >= 200 (200, 300, or 400)"
        )
    if end_rpt != start_rpt + RPT_INTERVAL_STEP:
        raise ValueError(
            f"expected adjacent RPT pair with step {RPT_INTERVAL_STEP}, "
            f"got ({start_rpt}, {end_rpt})"
        )
    return cid, start_rpt, end_rpt


def expand_action_schedule(
    *,
    action: Sequence[float] | None = None,
    action_schedule: Sequence[Sequence[float]] | None = None,
    cycles: int | None = None,
) -> tuple[tuple[float, float, float, float], ...]:
    """Build and bound-check a per-cycle 4D MSCC action schedule."""
    if (action is None) == (action_schedule is None):
        raise ValueError("specify exactly one of action or action_schedule")
    if action is not None:
        n_cycles = 100 if cycles is None else _require_non_bool_int(cycles, name="cycles")
        if n_cycles <= 0:
            raise ValueError(f"cycles must be positive, got {n_cycles!r}")
        validated = validate_mscc_action(action)
        return (validated,) * n_cycles
    schedule = normalize_action_schedule(action_schedule)  # type: ignore[arg-type]
    if cycles is not None:
        n_cycles = _require_non_bool_int(cycles, name="cycles")
        if n_cycles != len(schedule):
            raise ValueError(
                f"cycles ({n_cycles}) does not match explicit schedule length ({len(schedule)})"
            )
    return schedule


def resolve_endpoint_checkpoint_path(
    *,
    results_dir: Path,
    cell_id: int,
    start_rpt_cycle: int,
    checkpoint_path: str | Path | None = None,
) -> Path:
    """Resolve an explicit or canonical saved native RPT endpoint checkpoint."""
    if checkpoint_path is not None:
        explicit = Path(checkpoint_path).expanduser().resolve()
        if not explicit.is_file():
            raise FileNotFoundError(
                f"explicit RPT{start_rpt_cycle} endpoint checkpoint not found: {explicit}"
            )
        return explicit

    candidates: list[Path] = []
    if start_rpt_cycle == 200:
        candidates.append(
            results_dir
            / f"MSCC/endpoint_shared_native/cell_{cell_id}/interval/endpoint_full_charge/endpoint_checkpoint.json"
        )
        if cell_id == 1:
            candidates.append(
                results_dir
                / "MSCC/endpoint_rpt200_interval_mean/interval/endpoint_full_charge/endpoint_checkpoint.json"
            )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    searched = ", ".join(str(p) for p in candidates) if candidates else "(none registered for RPT300+)"
    raise FileNotFoundError(
        f"no saved RPT{start_rpt_cycle} full-charge endpoint_checkpoint.json found for "
        f"cell {cell_id} (checked: {searched}). Pass --checkpoint <path> or generate "
        "the upstream full-charge checkpoint first."
    )


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected JSON object in {path}")
    return dict(payload)


def load_observation_qv(
    data_dir: Path,
    *,
    cell_id: int,
    rpt_cycle: int,
) -> np.ndarray:
    """Load and validate an encoded float32 (100, 2) RPT Q-V observation."""
    path = (
        data_dir
        / "LG_MJ1/observations"
        / f"cell_{cell_id}/rpt_{rpt_cycle}/observation_qv.npy"
    )
    if not path.is_file():
        raise FileNotFoundError(f"missing encoded RPT Q-V observation: {path}")
    values = np.load(path, allow_pickle=False)
    if values.shape != (100, 2) or values.dtype != np.float32:
        raise ValueError(
            f"cell {cell_id} / RPT{rpt_cycle} observation must be float32 (100, 2), "
            f"got {values.dtype} {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError(f"cell {cell_id} / RPT{rpt_cycle} observation contains non-finite values")
    return values


def _resolve_interval_index_path(
    *,
    query_dir: Path,
    results_dir: Path,
    interval_index_path: str | Path | None,
) -> Path:
    if interval_index_path is not None:
        return Path(interval_index_path).expanduser().resolve()
    manifest_path = query_dir / "queries/query_manifest.json"
    if manifest_path.is_file():
        manifest = _load_json(manifest_path)
        recorded = manifest.get("interval_index")
        if isinstance(recorded, str) and recorded:
            candidate = Path(recorded)
            if candidate.is_file():
                return candidate.resolve()
    return (results_dir / DEFAULT_INTERVAL_INDEX_RELATIVE).resolve()


def _load_11d_sampling_coordinates(
    *,
    cell_id: int,
    rpt_cycle: int,
    data_dir: Path,
    results_dir: Path,
) -> tuple[float, ...]:
    from calibration.joule_mj1_7d_interval_dataset import (
        _read_csv_records,
        _sampling_summary,
    )

    records = _read_csv_records(data_dir / "LG_MJ1/observations/records.csv")
    coords = _sampling_summary(
        records, results_dir / "11D/closed_loop/posterior_summary.npz"
    )
    row = coords.get((cell_id, rpt_cycle))
    if row is None:
        raise KeyError(
            f"11D posterior summary missing for (cell={cell_id}, rpt={rpt_cycle})"
        )
    arr = np.asarray(row, dtype=np.float64)
    if arr.shape != (11,) or not np.isfinite(arr).all():
        raise ValueError(
            f"invalid 11D posterior coordinates for (cell={cell_id}, rpt={rpt_cycle})"
        )
    return tuple(float(v) for v in arr)


def _default_end_11d_loader(
    *,
    cell_id: int,
    end_rpt_cycle: int,
    data_dir: Path,
    results_dir: Path,
) -> np.ndarray:
    return np.asarray(
        _load_11d_sampling_coordinates(
            cell_id=cell_id,
            rpt_cycle=end_rpt_cycle,
            data_dir=data_dir,
            results_dir=results_dir,
        ),
        dtype=np.float64,
    )


def load_interval_metadata_and_feature(
    *,
    cell_id: int,
    start_rpt_cycle: int,
    end_rpt_cycle: int,
    query_dir: Path,
    interval_index_path: Path | None,
    data_dir: Path,
    results_dir: Path,
    feature_encoder: Callable[..., np.ndarray] | None = None,
    end_11d_loader: Callable[..., np.ndarray] | None = None,
) -> dict[str, Any]:
    """Load adjacent-interval metadata and its 433D 7D-posterior query feature."""
    idx_path = _resolve_interval_index_path(
        query_dir=query_dir,
        results_dir=results_dir,
        interval_index_path=interval_index_path,
    )
    if not idx_path.is_file():
        raise FileNotFoundError(f"interval_index.json not found: {idx_path}")
    index_payload = _load_json(idx_path)
    target_key = (cell_id, start_rpt_cycle, end_rpt_cycle)
    matched_interval = None
    for row in index_payload.get("intervals", ()):
        if (
            row.get("cell_id"),
            row.get("start_rpt_cycle"),
            row.get("end_rpt_cycle"),
        ) == target_key:
            matched_interval = row
            break
    if matched_interval is None:
        raise KeyError(f"interval {target_key} not found in {idx_path}")
    if matched_interval.get("status") != "ready":
        raise ValueError(
            f"interval {target_key} is not ready in {idx_path}: "
            f"{matched_interval.get('failure_reason') or matched_interval.get('status')}"
        )

    protocol_history = matched_interval.get("protocol_history") or matched_interval.get(
        "protocol", {}
    ).get("protocol_history")
    protocol_code = matched_interval.get("protocol_code") or matched_interval.get(
        "protocol", {}
    ).get("protocol_code")
    if not isinstance(protocol_history, str) or not protocol_history:
        raise ValueError(f"interval {target_key} lacks protocol_history in {idx_path}")

    start_obs = matched_interval.get("start_observation") or {}
    end_obs = matched_interval.get("observed_end_observation") or {}
    start_cap = start_obs.get("capacity_ah")
    end_cap = end_obs.get("capacity_ah")

    manifest_path = query_dir / "queries/query_manifest.json"
    features_path = query_dir / "queries/features.npy"
    if manifest_path.is_file() and features_path.is_file():
        manifest = _load_json(manifest_path)
        for row in manifest.get("row_order", ()):
            if (
                row.get("cell_id"),
                row.get("start_rpt_cycle"),
                row.get("end_rpt_cycle"),
            ) == target_key:
                query_row = int(row["query_row"])
                features = np.load(features_path, mmap_mode="r")
                if query_row < 0 or query_row >= features.shape[0]:
                    raise IndexError(
                        f"query_row {query_row} out of range for {features_path} ({features.shape})"
                    )
                feature_vec = np.asarray(features[query_row], dtype=np.float32).copy()
                if not np.isfinite(feature_vec).all():
                    raise ValueError(f"cached feature row {query_row} contains non-finite values")
                return {
                    "interval_index_path": str(idx_path),
                    "protocol_history": protocol_history,
                    "protocol_code": protocol_code,
                    "split": matched_interval.get("split"),
                    "feature": feature_vec,
                    "feature_source": "cached_query_features",
                    "query_row": query_row,
                    "start_observation_capacity_ah": (
                        None if start_cap is None else float(start_cap)
                    ),
                    "observed_end_capacity_ah": (
                        None if end_cap is None else float(end_cap)
                    ),
                }

    from calibration.joule_mj1_7d_interval_dataset import encode_interval_features

    encoder = feature_encoder or encode_interval_features
    get_end_11d = end_11d_loader or _default_end_11d_loader
    start_qv = load_observation_qv(data_dir, cell_id=cell_id, rpt_cycle=start_rpt_cycle)
    end_qv = load_observation_qv(data_dir, cell_id=cell_id, rpt_cycle=end_rpt_cycle)
    start_11d = np.asarray(
        matched_interval["initial_11d"]["sampling_coordinates"], dtype=np.float64
    )
    end_11d = get_end_11d(
        cell_id=cell_id,
        end_rpt_cycle=end_rpt_cycle,
        data_dir=data_dir,
        results_dir=results_dir,
    )
    protocol = matched_interval.get("protocol")
    if not isinstance(protocol, Mapping) or start_cap is None or end_cap is None:
        raise ValueError(f"interval {target_key} lacks complete encoding metadata")
    feature_vec = np.asarray(
        encoder(
            start_qv=start_qv,
            simulated_end_qv=end_qv,
            start_capacity_ah=float(start_cap),
            simulated_end_capacity_ah=float(end_cap),
            start_11d_coordinates=start_11d,
            simulated_end_11d_coordinates=end_11d,
            protocol=protocol,
        ),
        dtype=np.float32,
    )
    if not np.isfinite(feature_vec).all():
        raise ValueError(f"dynamically encoded feature for {target_key} contains non-finite values")
    return {
        "interval_index_path": str(idx_path),
        "protocol_history": protocol_history,
        "protocol_code": protocol_code,
        "split": matched_interval.get("split"),
        "feature": feature_vec,
        "feature_source": "encoded_interval_features_on_the_fly",
        "query_row": None,
        "start_observation_capacity_ah": float(start_cap),
        "observed_end_capacity_ah": float(end_cap),
    }


def _default_posterior_loader(
    posterior_dir: Path,
    *,
    device: str,
    prior_generator: Any,
) -> Any:
    from calibration.joule_mj1_7d_interval_model import load_interval_posterior

    return load_interval_posterior(
        posterior_dir, device=device, prior_generator=prior_generator
    )


def _default_posterior_predictor(
    posterior: Any,
    feature: np.ndarray,
    *,
    num_samples: int,
) -> Mapping[str, Any]:
    from calibration.joule_mj1_7d_interval_model import predict_interval_posterior

    return predict_interval_posterior(posterior, feature, num_samples=num_samples)


def infer_adjacent_rpt_seven_d(
    *,
    feature: np.ndarray,
    posterior_dir: Path,
    seven_d_mode: str = "posterior_mean",
    num_samples: int = 1000,
    seed: int = 1106,
    draw_index: int = 0,
    device: str = "cpu",
    posterior_loader: Callable[..., Any] | None = None,
    predictor: Callable[..., Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Infer adjacent-RPT 7D log10 parameters from the shared 7D posterior model."""
    if seven_d_mode not in {"posterior_mean", "draw"}:
        raise ValueError(f"seven_d_mode must be 'posterior_mean' or 'draw', got {seven_d_mode!r}")
    n_samples = _require_non_bool_int(num_samples, name="num_samples")
    if n_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {n_samples!r}")
    seed_int = _require_non_bool_int(seed, name="seed")
    idx = _require_non_bool_int(draw_index, name="draw_index")

    import torch

    torch.manual_seed(seed_int)
    prior_gen = torch.Generator(device="cpu")
    prior_gen.manual_seed(seed_int)
    loader = posterior_loader or _default_posterior_loader
    predict = predictor or _default_posterior_predictor

    posterior = loader(posterior_dir, device=device, prior_generator=prior_gen)
    prediction = predict(posterior, feature, num_samples=n_samples)
    raw_samples = np.asarray(prediction["samples"], dtype=np.float64)
    if raw_samples.ndim == 3 and raw_samples.shape[0] == 1:
        samples = raw_samples[0]
    elif raw_samples.ndim == 2:
        samples = raw_samples
    else:
        raise ValueError(f"invalid 7D posterior samples shape: {raw_samples.shape}")
    if samples.shape[1] != 7 or samples.shape[0] == 0:
        raise ValueError(f"invalid 7D posterior samples shape: {raw_samples.shape}")

    if seven_d_mode == "posterior_mean":
        raw_mean = np.asarray(prediction["posterior_mean"], dtype=np.float64)
        chosen = raw_mean[0] if raw_mean.ndim == 2 and raw_mean.shape[0] == 1 else raw_mean
        seven_d_role = "interval_posterior_mean"
        mean_role = str(prediction.get("posterior_mean_role", "diagnostic_summary_only"))
    else:
        if idx < 0 or idx >= samples.shape[0]:
            raise IndexError(f"draw_index {idx} out of range for {samples.shape[0]} samples")
        chosen = samples[idx]
        seven_d_role = "posterior_validation_draw"
        mean_role = None

    if chosen.shape != (7,) or not np.isfinite(chosen).all():
        raise ValueError(f"inferred 7D vector must be 7 finite scalars, got {chosen!r}")

    return {
        "seven_d_log10": [float(v) for v in chosen],
        "seven_d_mode": seven_d_mode,
        "seven_d_role": seven_d_role,
        "posterior_mean_role": mean_role,
        "num_samples": n_samples,
        "accepted_sample_count": int(samples.shape[0]),
        "draw_index": idx if seven_d_mode == "draw" else None,
        "seed": seed_int,
        "device": str(device),
        "posterior_dir": str(posterior_dir),
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _checkpoint_identity_field(checkpoint: Any, key: str) -> Any:
    candidates: list[Any] = []
    direct = getattr(checkpoint, key, None)
    if direct is not None:
        candidates.append(direct)
    for mapping_attr in ("metadata", "provenance"):
        mapping = getattr(checkpoint, mapping_attr, None)
        if isinstance(mapping, Mapping) and mapping.get(key) is not None:
            candidates.append(mapping[key])
    if not candidates:
        return None
    first = candidates[0]
    if any(value != first or type(value) is not type(first) for value in candidates[1:]):
        raise ValueError(f"checkpoint metadata/provenance disagree on {key}: {candidates!r}")
    return first


def validate_checkpoint_for_adjacent_rpt(
    checkpoint: Any,
    context: Any,
    *,
    cell_id: int,
    start_rpt_cycle: int,
) -> None:
    """Verify warm-load checkpoint matches target (cell_id, start_rpt_cycle) contract."""
    ckpt_cell = _checkpoint_identity_field(checkpoint, "cell_id")
    ckpt_rpt = _checkpoint_identity_field(checkpoint, "rpt_cycle")
    if (ckpt_cell, ckpt_rpt) != (cell_id, start_rpt_cycle):
        raise ValueError(
            f"checkpoint metadata {(ckpt_cell, ckpt_rpt)} "
            f"does not match cell {cell_id} / RPT{start_rpt_cycle}"
        )
    if (getattr(context, "cell_id", None), getattr(context, "rpt_cycle", None)) != (
        cell_id,
        start_rpt_cycle,
    ):
        raise ValueError(
            f"native context {(getattr(context, 'cell_id', None), getattr(context, 'rpt_cycle', None))} "
            f"does not identify cell {cell_id} / RPT{start_rpt_cycle}"
        )
    expected_phase = f"rpt{start_rpt_cycle}_full_charge_after_soc_pulses"
    if getattr(context, "source_phase", None) != expected_phase:
        raise ValueError(
            f"native context source_phase {getattr(context, 'source_phase', None)!r} "
            f"!= {expected_phase!r}"
        )
    if getattr(context, "source_status", None) != "pybamm_solution":
        raise ValueError(
            f"native context source_status must be 'pybamm_solution', "
            f"got {getattr(context, 'source_status', None)!r}"
        )
    if getattr(context, "soc_zero_anchor_discharge_capacity_ah", None) is not None:
        raise ValueError("pre-discharge RPT endpoint checkpoint must not carry an SOC zero anchor")
    seven_d = getattr(context, "seven_d_log10_values", ())
    if len(seven_d) != 7 or not all(math.isfinite(float(v)) for v in seven_d):
        raise ValueError("native context seven_d_log10_values must have 7 finite scalars")
    lsei = getattr(context, "sei_reference_thickness_m", None)
    if lsei is None or not math.isfinite(float(lsei)) or float(lsei) <= 0.0:
        raise ValueError(f"native context sei_reference_thickness_m must be finite positive: {lsei!r}")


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
):
    from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020
    import pybamm

    from calibration.joule_mj1_endpoint_sbi import (
        EndpointRPTCondition,
        build_endpoint_state_mapping_request,
    )
    from degradation.joule_mj1_7d_fixed_parameters import (
        PyBaMMFunctionHypothesis,
        RPT100MechanisticInitialState,
        RPT100ReservoirState,
        build_joule_mj1_7d_fixed_parameter_candidate,
        load_cell_rpt_11d_draw,
    )
    from degradation.joule_mj1_ageing_observation import load_rpt_reference_voltages
    from degradation.joule_mj1_rpt import load_nominal_rpt_method_contract
    from degradation.joule_mj1_wetted_domain_forward import JouleMj1WettedDomainForward

    sim_cfg = _load_json(simulation_config_path)
    base_cfg = _load_json(root / sim_cfg["fixed_condition_source"]["base_pilot_config"])
    domain_cfg = _load_json(root / sim_cfg["source_contracts"]["accessible_domain_contract"])
    method_contract = load_nominal_rpt_method_contract(
        root / sim_cfg["source_contracts"]["method_contract"]
    )
    prior_cfg = _load_json(prior_config_path)
    prior_names = tuple(item["name"] for item in prior_cfg["prior"]["parameters"])
    if len(prior_names) != 11:
        raise ValueError(f"expected 11 parameters in {prior_config_path}")

    draw_start = load_cell_rpt_11d_draw(
        root,
        cell_id,
        start_rpt_cycle,
        summary_path=results_dir / "11D/closed_loop/posterior_summary.npz",
        records_path=data_dir / "LG_MJ1/observations/records.csv",
    )
    start_11d_coords = _load_11d_sampling_coordinates(
        cell_id=cell_id,
        rpt_cycle=start_rpt_cycle,
        data_dir=data_dir,
        results_dir=results_dir,
    )
    start_obs_qv = load_observation_qv(data_dir, cell_id=cell_id, rpt_cycle=start_rpt_cycle)

    state = RPT100MechanisticInitialState(
        **base_cfg["mechanistic_state"]["values"],
        source_status=base_cfg["mechanistic_state"]["source_status"],
        field_provenance=base_cfg["mechanistic_state"]["field_provenance"],
    )
    reservoir = RPT100ReservoirState(
        **base_cfg["reservoir_state"]["values"],
        source_status=base_cfg["reservoir_state"]["source_status"],
        field_provenance=base_cfg["reservoir_state"]["field_provenance"],
    )
    function_overrides = {
        "Negative electrode volume change": PyBaMMFunctionHypothesis(
            graphite_volume_change_Ai2020,
            "PyBaMM OKane2022 Ai2020",
            "source_transfer_hypothesis",
            "Existing explicit volume-change transfer hypothesis.",
        )
    }
    seven_d_tuple = tuple(float(v) for v in seven_d_info["seven_d_log10"])
    seven_d_role = str(seven_d_info["seven_d_role"])
    source_candidate = build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=draw_start,
        mechanistic_state=state,
        reservoir_state=reservoir,
        seven_d_log10_values=seven_d_tuple,
        seven_d_role=seven_d_role,
        plating_state_scale_mol_m3=base_cfg["plating_state_scale_mol_m3"],
        function_overrides=function_overrides,
    )

    solver_cfg = base_cfg["solver"]

    def solver_factory():
        return pybamm.IDAKLUSolver(rtol=solver_cfg["rtol"], atol=solver_cfg["atol"])

    reference = load_rpt_reference_voltages(cell_id, protocol_history, data_root=data_dir)

    def assemble(checkpoint: Any, context: Any):
        validate_checkpoint_for_adjacent_rpt(
            checkpoint, context, cell_id=cell_id, start_rpt_cycle=start_rpt_cycle
        )
        condition = EndpointRPTCondition(
            observation_qv=start_obs_qv, native_context=context
        )
        request = build_endpoint_state_mapping_request(
            condition, start_11d_coords, prior_config=prior_cfg
        )

        def forward_factory(parameter_values, seven_d_values):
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
            "ec_partial_molar_volume_m3_mol": float(
                domain_cfg["ec_partial_molar_volume_m3_mol"]
            ),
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
            "ec_partial_molar_volume_m3_mol": float(
                domain_cfg["ec_partial_molar_volume_m3_mol"]
            ),
            "max_step_duration": solver_cfg["max_step_duration"],
            "seven_d_source": {
                "cell_id": cell_id,
                "start_rpt_cycle": start_rpt_cycle,
                "end_rpt_cycle": end_rpt_cycle,
                "protocol_history": protocol_history,
                "role": seven_d_role,
                "seven_d_mode": seven_d_info["seven_d_mode"],
                "posterior_mean_role": seven_d_info.get("posterior_mean_role"),
                "num_samples": seven_d_info["num_samples"],
                "seed": seven_d_info["seed"],
                "posterior_dir": seven_d_info.get("posterior_dir"),
                "parameter_truth_available": False,
                "verdict_emitted": False,
            },
        }
        return prepare_endpoint_targets(
            request=request,
            source_parameter_values=source_candidate.parameter_values,
            seven_d_log10_values=seven_d_tuple,
            seven_d_role=seven_d_role,
            sei_reference_thickness_m=float(context.sei_reference_thickness_m),
            accessible_fraction=float(checkpoint.boundary.accessible_fraction),
            reference=reference,
            rpt_run_kwargs=rpt_run_kwargs,
            engine_kwargs=engine_kwargs,
            forward_factory=forward_factory,
        )

    recorded_solver_cfg = {
        **{k: v for k, v in solver_cfg.items() if k != "mode"},
        "kind": "IDAKLUSolver",
        "configured_base_solver": dict(solver_cfg),
    }
    return assemble, {
        "draw_start_11d": {
            "cell_id": cell_id,
            "rpt_cycle": start_rpt_cycle,
            "sampling_coordinates": list(start_11d_coords),
            "physical_values": [float(v) for v in draw_start.physical_values],
        },
        "reference_id": reference.get("reference_id"),
        "solver": recorded_solver_cfg,
    }


def _create_new_output_dir(output_dir: Path) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def run_adjacent_rpt_mscc(
    *,
    cell_id: int,
    start_rpt_cycle: int,
    end_rpt_cycle: int,
    action: Sequence[float] | None = None,
    action_schedule: Sequence[Sequence[float]] | None = None,
    cycles: int | None = None,
    checkpoint_path: str | Path | None = None,
    posterior_dir: str | Path | None = None,
    query_dir: str | Path | None = None,
    interval_index_path: str | Path | None = None,
    simulation_config_path: str | Path | None = None,
    prior_config_path: str | Path | None = None,
    seven_d_mode: str = "posterior_mean",
    num_samples: int = 1000,
    seed: int = 1106,
    draw_index: int = 0,
    device: str = "cpu",
    run_terminal_0p1c: bool = False,
    output_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    project_root: str | Path | None = None,
    dry_run: bool = False,
    metadata_loader: Callable[..., dict[str, Any]] | None = None,
    seven_d_inferer: Callable[..., dict[str, Any]] | None = None,
    target_assembler: Callable[..., Any] | None = None,
    checkpoint_loader: Callable[[str | Path], Any] | None = None,
    context_factory: Callable[[Any], Any] | None = None,
    continuation_runner: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run (or dry-run) an adjacent-RPT MSCC warm-loaded continuation."""
    cid, start_rpt, end_rpt = validate_adjacent_rpt_pair(
        cell_id, start_rpt_cycle, end_rpt_cycle
    )
    schedule = expand_action_schedule(
        action=action, action_schedule=action_schedule, cycles=cycles
    )
    root = Path(project_root or PROJECT_ROOT).resolve()
    data_path = Path(data_dir or data_root()).expanduser().resolve()
    results_path = Path(results_dir or results_root()).expanduser().resolve()
    post_path = (
        Path(posterior_dir).expanduser().resolve()
        if posterior_dir is not None
        else (root / DEFAULT_POSTERIOR_MODEL_RELATIVE).resolve()
    )
    query_path = (
        Path(query_dir).expanduser().resolve()
        if query_dir is not None
        else (results_path / DEFAULT_QUERY_RESULTS_RELATIVE).resolve()
    )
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
    idx_path = (
        Path(interval_index_path).expanduser().resolve()
        if interval_index_path is not None
        else None
    )

    resolved_ckpt = resolve_endpoint_checkpoint_path(
        results_dir=results_path,
        cell_id=cid,
        start_rpt_cycle=start_rpt,
        checkpoint_path=checkpoint_path,
    )

    out_path: Path | None = None
    if not dry_run:
        if output_dir is None:
            raise ValueError("output_dir is required unless dry_run=True")
        out_path = Path(output_dir).expanduser().resolve()
        if out_path.exists():
            raise FileExistsError(f"refusing to overwrite existing output directory: {out_path}")

    meta_fn = metadata_loader or load_interval_metadata_and_feature
    meta = meta_fn(
        cell_id=cid,
        start_rpt_cycle=start_rpt,
        end_rpt_cycle=end_rpt,
        query_dir=query_path,
        interval_index_path=idx_path,
        data_dir=data_path,
        results_dir=results_path,
    )

    infer_fn = seven_d_inferer or infer_adjacent_rpt_seven_d
    seven_d_info = infer_fn(
        feature=meta["feature"],
        posterior_dir=post_path,
        seven_d_mode=seven_d_mode,
        num_samples=num_samples,
        seed=seed,
        draw_index=draw_index,
        device=device,
    )

    ckpt_load = checkpoint_loader
    ctx_build = context_factory
    if ckpt_load is None or ctx_build is None:
        from degradation.joule_mj1_endpoint_state import (
            NativeEndpointContext,
            load_endpoint_checkpoint,
        )

        ckpt_load = ckpt_load or load_endpoint_checkpoint
        ctx_build = ctx_build or NativeEndpointContext.from_rpt_checkpoint

    if dry_run:
        return {
            "status": "dry_run_ready",
            "cell_id": cid,
            "start_rpt_cycle": start_rpt,
            "end_rpt_cycle": end_rpt,
            "cycles": len(schedule),
            "action_first": list(schedule[0]),
            "checkpoint_path": str(resolved_ckpt),
            "protocol_history": meta["protocol_history"],
            "protocol_code": meta["protocol_code"],
            "split": meta.get("split"),
            "feature_source": meta["feature_source"],
            "query_row": meta.get("query_row"),
            "start_observation_capacity_ah": meta.get("start_observation_capacity_ah"),
            "observed_end_capacity_ah": meta.get("observed_end_capacity_ah"),
            "seven_d_inference": seven_d_info,
            "run_terminal_0p1c": bool(run_terminal_0p1c),
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    assert out_path is not None

    end_obs_qv = None
    if run_terminal_0p1c:
        end_obs_path = (
            data_path / f"LG_MJ1/observations/cell_{cid}/rpt_{end_rpt}/observation_qv.npy"
        )
        if end_obs_path.is_file():
            end_obs_qv = load_observation_qv(data_path, cell_id=cid, rpt_cycle=end_rpt)

    checkpoint = ckpt_load(resolved_ckpt)
    context = ctx_build(checkpoint)
    validate_checkpoint_for_adjacent_rpt(
        checkpoint, context, cell_id=cid, start_rpt_cycle=start_rpt
    )
    _create_new_output_dir(out_path)

    if target_assembler is not None:
        extra_input_meta: dict[str, Any] = {}

        def assemble_fn(ckpt: Any, ctx: Any):
            return target_assembler(
                checkpoint=ckpt,
                context=ctx,
                cell_id=cid,
                start_rpt_cycle=start_rpt,
                end_rpt_cycle=end_rpt,
                protocol_history=meta["protocol_history"],
                seven_d_info=seven_d_info,
            )

    else:
        assemble_fn, extra_input_meta = _build_default_target_assembler(
            root=root,
            data_dir=data_path,
            results_dir=results_path,
            simulation_config_path=sim_cfg_path,
            prior_config_path=prior_cfg_path,
            cell_id=cid,
            start_rpt_cycle=start_rpt,
            end_rpt_cycle=end_rpt,
            protocol_history=meta["protocol_history"],
            seven_d_info=seven_d_info,
        )

    inputs_record = {
        "purpose": "adjacent_rpt_warm_loaded_mscc",
        "cell_id": cid,
        "start_rpt_cycle": start_rpt,
        "end_rpt_cycle": end_rpt,
        "checkpoint_path": str(resolved_ckpt),
        "checkpoint_upstream_seven_d_log10": [
            float(v) for v in context.seven_d_log10_values
        ],
        "target_interval_seven_d_log10": list(seven_d_info["seven_d_log10"]),
        "seven_d_inference": seven_d_info,
        "sei_reference_thickness_m": float(context.sei_reference_thickness_m),
        "protocol_history": meta["protocol_history"],
        "protocol_code": meta["protocol_code"],
        "split": meta.get("split"),
        "feature_source": meta["feature_source"],
        "query_row": meta.get("query_row"),
        "start_observation_capacity_ah": meta.get("start_observation_capacity_ah"),
        "observed_end_capacity_ah": meta.get("observed_end_capacity_ah"),
        "action_schedule": {
            "cycles": len(schedule),
            "actions": [list(a) for a in schedule],
        },
        "run_terminal_0p1c": bool(run_terminal_0p1c),
        "has_observed_end_qv_for_diagnostic": end_obs_qv is not None,
        "source_matched": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "long_run_physical_validation": False,
        **extra_input_meta,
    }
    write_json_atomic(out_path / "inputs.json", inputs_record)

    runner = continuation_runner or run_endpoint_continuation
    try:
        return runner(
            checkpoint_path=resolved_ckpt,
            output_dir=out_path,
            action_schedule=schedule,
            assemble=assemble_fn,
            checkpoint_loader=lambda _: checkpoint,
            context_factory=lambda _: context,
            run_terminal_0p1c_diagnostic=bool(run_terminal_0p1c),
            terminal_0p1c_observation_qv=end_obs_qv,
            rpt_tail_filename=f"rpt{start_rpt}_tail.json",
        )
    except Exception as exc:
        err_summary = {
            "status": "execution_error",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "long_run_physical_validation": False,
        }
        write_json_atomic(out_path / SUMMARY_FILENAME, err_summary)
        raise
