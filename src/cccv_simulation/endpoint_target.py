"""Protocol-neutral MJ1 endpoint observation and target assembly helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cccv_simulation.config import DEFAULT_P2D_SIMULATION_CONFIG, load_p2d_runtime_config
from cccv_simulation.endpoint_continuation import ContinuationTarget, prepare_endpoint_targets
from cccv_simulation.spatial_average import corrected_spatial_averages

DEFAULT_SIMULATION_CONFIG = DEFAULT_P2D_SIMULATION_CONFIG
DEFAULT_PRIOR_CONFIG = Path("configs/sbi_0p1c_prior.json")
DEFAULT_CONDITIONAL_11D_MODEL_RELATIVE = Path("model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2")
DEFAULT_SNAPSHOT_11D_MODEL_RELATIVE = Path("model/11D/SBI_0.1C")
VALID_ELEVEN_D_SOURCES = ("conditional_sbi", "snapshot_0p1c", "legacy_posterior_summary")
SURROGATE_ELEVEN_D_MODES = ("capacity_weighted_medoid", "capacity_anchored")
VALID_ELEVEN_D_MODES = ("draw", "posterior_mean", "in_domain_medoid", *SURROGATE_ELEVEN_D_MODES)
VALID_ELEVEN_D_SEED_MODES = ("fixed", "per_endpoint_hash")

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
def load_observation_qv(data_dir: Path, *, cell_id: int, rpt_cycle: int) -> np.ndarray:
    """Load the (100, 2) float32 encoded 0.1C Q-V array for one ``(cell_id, rpt_cycle)``."""
    from data_processing.mj1_raw_qv import load_observation_qv as _load_obs

    return _load_obs(data_dir, cell_id=int(cell_id), rpt_cycle=int(rpt_cycle))


def _load_11d_sampling_coordinates(
    results_dir: Path, *, cell_id: int, rpt_cycle: int
) -> tuple[np.ndarray, dict[str, Any]]:
    """Optional legacy fallback: read 11D posterior mean from ``results/11d-closed-loop/posterior_summary.npz``."""
    summary_path = (results_dir / "11d-closed-loop/posterior_summary.npz").resolve()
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
    from cccv_simulation.rpt_protocol import load_nominal_rpt_method_contract
    from cccv_simulation.wetted_domain_forward import (
        JouleMj1WettedDomainForward,
        build_registered_idaklu_solver,
    )

    sim_cfg, base_cfg, domain_cfg, _ = load_p2d_runtime_config(simulation_config_path, root=root)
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
        else protocol_history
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
