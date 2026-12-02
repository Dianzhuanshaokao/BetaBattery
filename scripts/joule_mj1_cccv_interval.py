#!/usr/bin/env python3
"""Run a nominal Joule MJ1 CCCV interval from a verified native RPT checkpoint."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ValueError(f"expected a JSON object in {path}")
    return dict(value)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(pending, path)


def _seven_d_info(args: argparse.Namespace) -> dict[str, Any]:
    if args.seven_d_mode == "b0_corner":
        from mscc_simulation.equation_diagnostic import B0_LOG10

        values = [float(value) for value in B0_LOG10]
        role = "feasibility_seed"
        source = "b0_corner"
    elif args.seven_d_mode == "prior_mode":
        from identification_7d.prior import DEFAULT_PRIOR_PATH, load_li2025_7d_prior

        values = [float(spec.mode) for spec in load_li2025_7d_prior(DEFAULT_PRIOR_PATH)]
        role = "explicit_prior_draw"
        source = "prior_mode"
    else:
        if args.seven_d_values is None or len(args.seven_d_values) != 7:
            raise ValueError("--seven-d-mode explicit requires seven --seven-d-values")
        values = [float(value) for value in args.seven_d_values]
        role = "feasibility_seed"
        source = "explicit"
    if len(values) != 7:
        raise ValueError("seven-D vector must contain exactly seven values")
    return {
        "seven_d_log10": values,
        "seven_d_role": role,
        "seven_d_source": source,
        "seven_d_mode": args.seven_d_mode,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _explicit_eleven_d_info(args: argparse.Namespace) -> dict[str, Any] | None:
    if args.eleven_d_mode != "explicit":
        return None
    if args.eleven_d_values is None or len(args.eleven_d_values) != 11:
        raise ValueError("--eleven-d-mode explicit requires eleven --eleven-d-values")
    return {
        "sampling_coordinates_11d": [float(value) for value in args.eleven_d_values],
        "eleven_d_source": "explicit_coordinates",
        "eleven_d_mode": "explicit",
        "summary_role": "user_supplied_coordinates",
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _m1_reference_capacity(data_dir: Path, *, cell_id: int, rpt_cycle: int) -> tuple[float, Path]:
    path = (
        data_dir
        / "LG_MJ1"
        / "observations"
        / f"cell_{cell_id}"
        / f"rpt_{rpt_cycle}"
        / "report.json"
    )
    report = _json(path)
    capacity = float(report["endpoint_capacity_ah"])
    if not math.isfinite(capacity) or capacity <= 0:
        raise ValueError(f"endpoint_capacity_ah must be finite and positive in {path}")
    return capacity, path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-id", type=int, required=True)
    parser.add_argument("--start-rpt", type=int, required=True)
    parser.add_argument("--end-rpt", type=int, required=True)
    parser.add_argument("--max-cycles", type=int, required=True)
    parser.add_argument("--checkpoint-path", type=Path)
    parser.add_argument(
        "--eleven-d-mode",
        choices=("B2", "explicit", "snapshot_0p1c", "conditional_sbi"),
        default="B2",
    )
    parser.add_argument(
        "--eleven-d-selection",
        choices=("draw0", "capacity_weighted_medoid"),
        default="draw0",
    )
    parser.add_argument("--eleven-d-values", type=float, nargs=11)
    parser.add_argument("--eleven-d-seed", type=int, default=0)
    parser.add_argument("--eleven-d-count", type=int, default=64)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--capacity-surrogate", type=Path)
    parser.add_argument(
        "--seven-d-mode", choices=("b0_corner", "prior_mode", "explicit"), default="b0_corner"
    )
    parser.add_argument("--seven-d-values", type=float, nargs=7)
    parser.add_argument("--probe-every", type=int, default=1)
    parser.add_argument("--full-two-mode-rpt", action="store_true")
    parser.add_argument("--m1-only", action="store_true")
    parser.add_argument("--source-evidence-path", type=Path)
    parser.add_argument("--data-dir", type=Path, default=os.environ.get("BETABATTERY_DATA_DIR"))
    parser.add_argument("--results-dir", type=Path, default=os.environ.get("BETABATTERY_RESULTS_DIR"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-mscc-upstream-diagnostic", action="store_true")
    parser.add_argument("--counterfactual-protocol-code", choices=("M", "D", "H"))
    parser.add_argument("--enable-stress-lam-telemetry", action="store_true")
    parser.add_argument("--extra-reservoir-ul", type=float, default=0.0)
    parser.add_argument("--lam-mode", choices=("asymmetric_stress", "stress_and_reaction"))
    parser.add_argument("--lam-beta-n-log10", type=float)
    parser.add_argument("--volume-stress-mode", type=str)
    return parser


def _equation_diagnostic_spec(args: argparse.Namespace, seven_d_info: Mapping[str, Any]):
    from mscc_simulation.composite_anode_mechanics import FROZEN_GR_SIOX_MODE_NAME

    requested = bool(
        args.enable_stress_lam_telemetry
        or args.extra_reservoir_ul != 0.0
        or args.lam_mode is not None
        or args.volume_stress_mode is not None
    )
    if args.lam_beta_n_log10 is not None and args.lam_mode is None:
        raise ValueError("--lam-beta-n-log10 requires --lam-mode")
    if args.volume_stress_mode not in (None, FROZEN_GR_SIOX_MODE_NAME, "ai2020"):
        raise ValueError(
            f"unsupported --volume-stress-mode {args.volume_stress_mode!r}"
        )
    if not requested:
        from mscc_simulation.equation_diagnostic import EquationDiagnosticSpec

        return EquationDiagnosticSpec(
            track="joule_mj1_frozen_composite_mechanics",
            candidate_id=FROZEN_GR_SIOX_MODE_NAME,
            graphite_volume_stress_mode=FROZEN_GR_SIOX_MODE_NAME,
        )

    from identification_7d.prior import load_li2025_7d_prior
    from mscc_simulation.equation_diagnostic import (
        EquationDiagnosticSpec,
        equation_diagnostic_from_row,
    )

    graphite_mode = args.volume_stress_mode or FROZEN_GR_SIOX_MODE_NAME
    plain_frozen = (
        graphite_mode == FROZEN_GR_SIOX_MODE_NAME
        and not args.enable_stress_lam_telemetry
        and args.extra_reservoir_ul == 0.0
        and args.lam_mode is None
    )
    row = {
        "track": (
            "joule_mj1_frozen_composite_mechanics"
            if plain_frozen
            else "joule_mj1_cccv_interval"
        ),
        "candidate_id": (
            FROZEN_GR_SIOX_MODE_NAME if plain_frozen else "cccv_interval_diagnostic"
        ),
        "graphite_volume_stress_mode": graphite_mode,
        "extra_external_reservoir_ul": float(args.extra_reservoir_ul),
        "enable_stress_lam_telemetry": bool(args.enable_stress_lam_telemetry),
    }
    volume_spec = equation_diagnostic_from_row(row)
    model_options = dict(volume_spec.model_option_overrides)
    parameter_overrides = dict(volume_spec.parameter_overrides)
    if args.lam_mode is not None:
        from mscc_simulation.graphite_mechanics_diagnostic import (
            build_graphite_lam_diagnostic_spec,
        )

        seven_d = tuple(float(value) for value in seven_d_info["seven_d_log10"])
        beta_n_log10 = (
            seven_d[5]
            if args.lam_beta_n_log10 is None
            else float(args.lam_beta_n_log10)
        )
        prior = load_li2025_7d_prior()
        beta_prior = prior[5]
        if not beta_prior.lower <= beta_n_log10 <= beta_prior.upper:
            raise ValueError("--lam-beta-n-log10 lies outside the registered 7D prior")
        if not math.isclose(beta_n_log10, seven_d[5], rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("--lam-beta-n-log10 must match seven_d_log10[5]")
        lam_spec = build_graphite_lam_diagnostic_spec(
            args.lam_mode, beta_n_log10=beta_n_log10
        )
        model_options.update(lam_spec["model_option_overrides"])
        parameter_overrides.update(lam_spec["parameter_updates"])

    return EquationDiagnosticSpec(
        track=volume_spec.track,
        candidate_id=volume_spec.candidate_id,
        model_option_overrides=model_options,
        parameter_overrides=parameter_overrides,
        extra_external_reservoir_ul=float(args.extra_reservoir_ul),
        metal_porosity_lambda=volume_spec.metal_porosity_lambda,
        metal_porosity_reference_profile=volume_spec.metal_porosity_reference_profile,
        graphite_volume_stress_mode=volume_spec.graphite_volume_stress_mode,
        volume_change_spec=volume_spec.volume_change_spec,
        enable_stress_lam_telemetry=bool(args.enable_stress_lam_telemetry),
        submodel_hook=(
            None
            if volume_spec.volume_change_spec is not None
            else volume_spec.submodel_hook
        ),
    )


def _validate_cli_args(args: argparse.Namespace) -> tuple[dict[str, Any], Any | None, Path, Path, Path]:
    if args.data_dir is None or args.results_dir is None:
        raise ValueError("set BETABATTERY_DATA_DIR and BETABATTERY_RESULTS_DIR explicitly")
    data_dir = Path(args.data_dir).expanduser().resolve()
    results_dir = Path(args.results_dir).expanduser().resolve()
    if not data_dir.is_dir() or not results_dir.is_dir():
        raise FileNotFoundError("configured data/results directories must already exist")
    if args.start_rpt not in (100, 200, 300, 400) or args.end_rpt not in (200, 300, 400, 500):
        raise ValueError("start/end RPT must be registered adjacent milestones")
    if args.end_rpt != args.start_rpt + 100 or args.max_cycles <= 0:
        raise ValueError(
            "end RPT must immediately follow start RPT (end_rpt == start_rpt + 100) and max cycles must be positive"
        )
    if args.max_cycles > args.end_rpt - args.start_rpt:
        raise ValueError("max cycles cannot exceed the selected RPT interval length")
    if args.probe_every <= 0:
        raise ValueError("probe-every must be positive")
    if args.eleven_d_mode == "B2":
        if args.model_dir is None:
            raise ValueError("--eleven-d-mode B2 requires --model-dir")
        if args.eleven_d_selection == "capacity_weighted_medoid" and args.capacity_surrogate is None:
            raise ValueError("capacity_weighted_medoid requires --capacity-surrogate")
    if not math.isfinite(float(args.extra_reservoir_ul)) or args.extra_reservoir_ul < 0:
        raise ValueError("--extra-reservoir-ul must be finite and nonnegative")
    if (
        args.counterfactual_protocol_code is not None
        and args.allow_mscc_upstream_diagnostic
    ):
        raise ValueError(
            "--counterfactual-protocol-code cannot be combined with --allow-mscc-upstream-diagnostic"
        )
    seven_d_info = _seven_d_info(args)
    equation_diagnostic = _equation_diagnostic_spec(args, seven_d_info)
    from mscc_simulation.cccv_engine import _checkpoint_export_diagnostic_allowed

    if args.eleven_d_mode == "conditional_sbi" and args.model_dir is None:
        raise ValueError("--eleven-d-mode conditional_sbi requires --model-dir")
    if args.eleven_d_mode in {"snapshot_0p1c", "conditional_sbi"} and (
        args.eleven_d_selection != "draw0" or args.eleven_d_seed != 0
    ):
        raise ValueError(
            "snapshot_0p1c and conditional_sbi require draw0 with seed 0"
        )

    if args.full_two_mode_rpt and (
        args.counterfactual_protocol_code is not None
        or args.allow_mscc_upstream_diagnostic
        or not _checkpoint_export_diagnostic_allowed(equation_diagnostic)
    ):
        raise ValueError(
        "counterfactual or non-frozen physical diagnostic overrides cannot export a full two-mode nominal RPT checkpoint"
        )
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not output_dir.is_relative_to(results_dir):
        raise ValueError("output-dir must be inside BETABATTERY_RESULTS_DIR")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite CCCV output directory: {output_dir}")
    return seven_d_info, equation_diagnostic, data_dir, results_dir, output_dir


@contextmanager
def _scoped_path_env(data_dir: Path, results_dir: Path):
    previous = {
        "BETABATTERY_DATA_DIR": os.environ.get("BETABATTERY_DATA_DIR"),
        "BETABATTERY_RESULTS_DIR": os.environ.get("BETABATTERY_RESULTS_DIR"),
    }
    os.environ["BETABATTERY_DATA_DIR"] = str(data_dir)
    os.environ["BETABATTERY_RESULTS_DIR"] = str(results_dir)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run(args: argparse.Namespace) -> dict[str, Any]:
    seven_d_info, equation_diagnostic, data_dir, results_dir, output_dir = _validate_cli_args(args)
    with _scoped_path_env(data_dir, results_dir):
        return _run_validated(
            args,
            seven_d_info=seven_d_info,
            equation_diagnostic=equation_diagnostic,
            data_dir=data_dir,
            results_dir=results_dir,
            output_dir=output_dir,
        )


def _run_validated(
    args: argparse.Namespace,
    *,
    seven_d_info: dict[str, Any],
    equation_diagnostic: Any | None,
    data_dir: Path,
    results_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:

    from mscc_simulation.arbitrary_rpt_runner import (
        DEFAULT_PRIOR_CONFIG,
        DEFAULT_SIMULATION_CONFIG,
        _build_default_target_assembler,
        _resolve_rpt_reference,
        load_observation_qv,
        resolve_endpoint_checkpoint_path,
    )
    from mscc_simulation.config import load_mscc_runtime_config
    from mscc_simulation.cccv_engine import (
        JouleMj1CCCVEngine,
        _has_non_readonly_equation_overrides,
        validate_nominal_cccv_checkpoint_provenance,
    )
    from mscc_simulation.rpt_protocol import load_nominal_rpt_method_contract
    from mscc_simulation.wetted_domain_forward import (
        JouleMj1WettedDomainForward,
        build_registered_idaklu_solver,
    )
    from project_paths import PROJECT_ROOT

    checkpoint_path = resolve_endpoint_checkpoint_path(
        results_dir=results_dir,
        cell_id=args.cell_id,
        start_rpt_cycle=args.start_rpt,
        checkpoint_path=args.checkpoint_path,
    )
    checkpoint_metadata = _json(checkpoint_path)
    provenance = checkpoint_metadata.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("checkpoint metadata lacks source provenance")
    history = str(provenance.get("protocol_code", ""))
    source_evidence = (
        _json(Path(args.source_evidence_path).expanduser().resolve())
        if args.source_evidence_path is not None
        else None
    )
    provenance_validation = validate_nominal_cccv_checkpoint_provenance(
        checkpoint_metadata,
        cell_id=args.cell_id,
        rpt_cycle=args.start_rpt,
        protocol_history=history,
        checkpoint_path=checkpoint_path,
        source_evidence=source_evidence,
        allow_mscc_upstream_diagnostic=args.allow_mscc_upstream_diagnostic,
    )
    start_observation = load_observation_qv(
        data_dir=data_dir, cell_id=args.cell_id, rpt_cycle=args.start_rpt
    )
    m1_reference_ah, m1_reference_path = _m1_reference_capacity(
        data_dir, cell_id=args.cell_id, rpt_cycle=args.start_rpt
    )
    end_observation = load_observation_qv(
        data_dir=data_dir, cell_id=args.cell_id, rpt_cycle=args.end_rpt
    )
    eleven_d_info = _explicit_eleven_d_info(args)
    mode = "draw" if args.eleven_d_selection == "draw0" else "capacity_weighted_medoid"
    draw_count = 1 if mode == "draw" else args.eleven_d_count
    capacity_surrogate = (
        None if args.capacity_surrogate is None else Path(args.capacity_surrogate).expanduser().resolve()
    )
    reference = _resolve_rpt_reference(
        cell_id=args.cell_id,
        protocol_code=history,
        data_dir=data_dir,
    )
    sim_cfg, _, domain_cfg, sim_cfg_path = load_mscc_runtime_config(
        PROJECT_ROOT / DEFAULT_SIMULATION_CONFIG, root=PROJECT_ROOT
    )
    method_contract = load_nominal_rpt_method_contract(
        PROJECT_ROOT
        / sim_cfg["source_contracts"].get("method_contract", "configs/internal/joule_mj1_rpt_protocol.json")
    )
    solver_cfg = dict(sim_cfg["solver"])

    def solver_factory():
        return build_registered_idaklu_solver(
            rtol=float(solver_cfg["rtol"]),
            atol=float(solver_cfg["atol"]),
            root_tol=float(solver_cfg["registered_algebraic_root_tol"]),
            root_step_tol=float(solver_cfg["registered_algebraic_root_step_tol"]),
        )

    def target_builder(checkpoint: Any, context: Any):
        assembler, _meta = _build_default_target_assembler(
            root=PROJECT_ROOT,
            data_dir=data_dir,
            results_dir=results_dir,
            simulation_config_path=Path(sim_cfg_path),
            prior_config_path=(PROJECT_ROOT / DEFAULT_PRIOR_CONFIG).resolve(),
            cell_id=args.cell_id,
            start_rpt_cycle=args.start_rpt,
            end_rpt_cycle=args.end_rpt,
            protocol_history=history,
            seven_d_info=seven_d_info,
            eleven_d_source=(
                args.eleven_d_mode
                if args.eleven_d_mode in {"snapshot_0p1c", "conditional_sbi"}
                else "conditional_sbi"
            ),
            eleven_d_model_dir=(
                None if args.model_dir is None else Path(args.model_dir).expanduser().resolve()
            ),
            eleven_d_mode=mode,
            eleven_d_draw_count=draw_count,
            eleven_d_draw_index=0,
            eleven_d_seed=args.eleven_d_seed,
            eleven_d_capacity_surrogate=capacity_surrogate,
            eleven_d_info=eleven_d_info,
            start_observation_qv=start_observation,
            context=context,
            rpt_reference=reference,
            equation_diagnostic=equation_diagnostic,
            dry_run=False,
        )
        target = assembler(checkpoint, context)
        rpt_run_kwargs = dict(target.rpt_run_kwargs)
        rpt_run_kwargs.update(
            m1_reference_capacity_ah=m1_reference_ah,
            m1_reference_source=str(m1_reference_path),
            m1_only=bool(args.m1_only),
            publish_progress=publish_m1_progress,
        )
        return replace(
            target,
            reference={**dict(target.reference), "protocol_code": history},
            rpt_run_kwargs=rpt_run_kwargs,
        )

    def forward_factory(**kwargs: Any):
        return JouleMj1WettedDomainForward(**kwargs)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=False, exist_ok=False)
    m1_capture: dict[str, Any] = {}

    def publish_m1_progress(progress: Mapping[str, Any]) -> None:
        gate = progress.get("m1_gate")
        if gate is None or m1_capture:
            return
        m1_capture.update(dict(gate))
        _write_json(
            output_dir / "m1_gate.json",
            {
                **m1_capture,
                "batch_record": progress.get("current_batch_record"),
            },
        )

    manifest = {
        "status": "running",
        "purpose": "joule_mj1_cccv_interval",
        "cell_id": args.cell_id,
        "start_rpt_cycle": args.start_rpt,
        "end_rpt_cycle": args.end_rpt,
        "max_cycles": args.max_cycles,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_source_validation": provenance_validation,
        "protocol_history": history,
        "eleven_d_mode": args.eleven_d_mode,
        "eleven_d_selection": mode,
        "eleven_d_seed": args.eleven_d_seed,
        "seven_d_source": seven_d_info,
        "protocol_mode": (
            "counterfactual_cccv"
            if args.counterfactual_protocol_code is not None
            else "nominal_cccv"
        ),
        "is_counterfactual": args.counterfactual_protocol_code is not None,
        "nominal_history_matched": args.counterfactual_protocol_code is None,
        "counterfactual_protocol_code": args.counterfactual_protocol_code,
        "equation_diagnostic": (
            None if equation_diagnostic is None else equation_diagnostic.as_record()
        ),
        "equation_diagnostic_has_physics_overrides": _has_non_readonly_equation_overrides(
            equation_diagnostic
        ),
        "stress_lam_telemetry_enabled": bool(
            getattr(equation_diagnostic, "enable_stress_lam_telemetry", False)
        ),
        "diagnostic_reservoir_added": {
            "volume_m3": float(args.extra_reservoir_ul) * 1e-9,
            "lithium_mol": float(args.extra_reservoir_ul) * 1e-9 * 1000.0,
            "ec_mol": float(args.extra_reservoir_ul) * 1e-9 * 4541.0,
        },
        "model_dir": None if args.model_dir is None else str(Path(args.model_dir).resolve()),
        "m1_reference_capacity_ah": m1_reference_ah,
        "m1_reference_source": str(m1_reference_path),
        "m1_only": bool(args.m1_only),
        "simulation_config_path": str(sim_cfg_path),
        "data_dir": str(data_dir),
        "results_dir": str(results_dir),
        "output_dir": str(output_dir),
        "exact_waveform_match": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    _write_json(output_dir / "run_manifest.json", manifest)
    started = time.perf_counter()
    try:
        engine = JouleMj1CCCVEngine.from_nominal_checkpoint(
            checkpoint_path,
            cell_id=args.cell_id,
            rpt_cycle=args.start_rpt,
            protocol_history=history,
            target_builder=target_builder,
            source_evidence=source_evidence,
            allow_mscc_upstream_diagnostic=args.allow_mscc_upstream_diagnostic,
            forward_factory=forward_factory,
            seven_d_source=seven_d_info,
            counterfactual_protocol_code=args.counterfactual_protocol_code,
        )
        prepared = engine.post_rpt_state
        q_reload = (prepared.qv_diagnostic or {}).get("model_capacity_ah")
        q_obs_start = (
            None
            if prepared.observation_qv is None
            else float(prepared.observation_qv[-1, 0]) * 3.5
        )
        reload_error_mah = (
            None
            if q_reload is None or q_obs_start is None
            else 1000.0 * (float(q_reload) - q_obs_start)
        )
        preparation_record = {
            "status": "completed",
            "cell_id": args.cell_id,
            "rpt_cycle": args.start_rpt,
            "rpt_batches": prepared.rpt.get("accepted_batch_count"),
            "rpt_steps": prepared.rpt.get("completed_step_count"),
            "full_rpt_protocol_complete": prepared.rpt.get("full_rpt_protocol_complete"),
            "q_reload_ah": q_reload,
            "q_obs_start_ah": q_obs_start,
            "reload_error_mah": reload_error_mah,
            "qv_diagnostic": prepared.qv_diagnostic,
            "m1_gate": prepared.rpt.get("m1_gate"),
            "candidate_projection_delta": prepared.candidate_projection_delta,
            "engine_candidate_handoff_rebind": prepared.engine_candidate_handoff_rebind,
            "exact_waveform_match": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
        _write_json(output_dir / "preparation.json", preparation_record)
        if prepared.rpt.get("m1_gate") is not None:
            _write_json(
                output_dir / "m1_gate.json",
                {
                    **dict(prepared.rpt["m1_gate"]),
                    "batch_record": prepared.rpt.get("capacity_observation_record"),
                },
            )
        print(
            json.dumps(
                {
                    "status": "post_rpt_prepared",
                    "cell_id": args.cell_id,
                    "rpt_cycle": args.start_rpt,
                    "q_reload_ah": q_reload,
                    "q_obs_start_ah": q_obs_start,
                    "reload_error_mah": reload_error_mah,
                    "output_dir": str(output_dir),
                },
                ensure_ascii=False,
            )
        )
        run_terminal_rpt = (
            args.max_cycles == args.end_rpt - args.start_rpt
            and args.counterfactual_protocol_code is None
        )
        terminal_checkpoint_dir = (
            output_dir / f"rpt_{args.end_rpt}_checkpoint"
            if args.full_two_mode_rpt and not args.allow_mscc_upstream_diagnostic
            else None
        )
        report = engine.run_cycles(
            max_cycles=args.max_cycles,
            end_rpt_cycle=args.end_rpt,
            probe_every=args.probe_every,
            run_terminal_rpt=run_terminal_rpt,
            full_two_mode_rpt=args.full_two_mode_rpt,
            rpt_reference=reference,
            rpt_method_contract=method_contract,
            end_observation_qv=end_observation,
            checkpoint_dir=terminal_checkpoint_dir,
        )
        report.update(
            checkpoint_source_validation=provenance_validation,
            initial_post_rpt= {
                "status": engine.post_rpt_state.status,
                "rpt_batches": engine.post_rpt_state.rpt.get("accepted_batch_count"),
                "rpt_steps": engine.post_rpt_state.rpt.get("completed_step_count"),
                "full_rpt_protocol_complete": engine.post_rpt_state.rpt.get(
                    "full_rpt_protocol_complete"
                ),
                "qv_diagnostic": engine.post_rpt_state.qv_diagnostic,
                "m1_gate": engine.post_rpt_state.rpt.get("m1_gate"),
                "zero_anchor_discharge_capacity_ah": engine.post_rpt_state.zero_anchor_discharge_capacity_ah,
                "candidate_projection_delta": engine.post_rpt_state.candidate_projection_delta,
                "engine_candidate_handoff_rebind": engine.post_rpt_state.engine_candidate_handoff_rebind,
                "equation_diagnostic": (
                    None
                    if engine.post_rpt_state.equation_diagnostic is None
                    else engine.post_rpt_state.equation_diagnostic.as_record()
                ),
            },
            m1_gate=engine.post_rpt_state.rpt.get("m1_gate"),
            aging_cycles=report.get("completed_cycles", 0),
            wall_time_s=time.perf_counter() - started,
            exact_waveform_match=False,
            parameter_truth_available=False,
            verdict_emitted=False,
            diagnostic_reservoir_added=manifest["diagnostic_reservoir_added"],
        )
        for cycle_record in report.get("cycle_records", []):
            cycle_path = output_dir / f"m_cycle_{int(cycle_record['cycle_number'])}.json"
            _write_json(cycle_path, cycle_record)
        _write_json(output_dir / "cccv_interval_report.json", report)
        manifest.update(status=report["status"], report_path=str(output_dir / "cccv_interval_report.json"))
    except Exception as exc:
        report = {
            "status": "failed",
            "failure_message": f"{type(exc).__name__}: {exc}",
            "traceback": __import__("traceback").format_exc(),
            "checkpoint_source_validation": provenance_validation,
            "protocol_mode": (
                "counterfactual_cccv"
                if args.counterfactual_protocol_code is not None
                else "nominal_cccv"
            ),
            "is_counterfactual": args.counterfactual_protocol_code is not None,
            "nominal_history_matched": args.counterfactual_protocol_code is None,
            "counterfactual_protocol_code": args.counterfactual_protocol_code,
            "equation_diagnostic": (
                None if equation_diagnostic is None else equation_diagnostic.as_record()
            ),
            "equation_diagnostic_has_physics_overrides": _has_non_readonly_equation_overrides(
                equation_diagnostic
            ),
            "stress_lam_telemetry_enabled": bool(
                getattr(equation_diagnostic, "enable_stress_lam_telemetry", False)
            ),
            "diagnostic_reservoir_added": manifest["diagnostic_reservoir_added"],
            "wall_time_s": time.perf_counter() - started,
            "exact_waveform_match": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
        if m1_capture:
            report["m1_gate"] = dict(m1_capture)
            report.update(aging_cycles=0, completed_cycles=0, attempted_cycles=0, cycle_records=[])
            if m1_capture.get("m1_pass") is not True:
                report.update(
                    status="m1_gate_failed",
                    failure_message="strict M1 capacity gate failed; stopped before remaining RPT steps and aging",
                    traceback=None,
                )
            elif args.m1_only:
                report.update(
                    status="m1_only_complete",
                    failure_message=None,
                    traceback=None,
                )
        _write_json(output_dir / "cccv_interval_report.json", report)
        manifest.update(
            status=report["status"],
            report_path=str(output_dir / "cccv_interval_report.json"),
        )
    _write_json(output_dir / "run_manifest.json", manifest)
    print(
        json.dumps(
            {
                "status": report.get("status"),
                "cell_id": args.cell_id,
                "start_rpt_cycle": args.start_rpt,
                "last_accepted_cycle": report.get("last_accepted_cycle"),
                "q_reload_ah": report.get("q_reload_ah"),
                "q_obs_start_ah": report.get("q_obs_start_ah"),
                "reload_error_mah": report.get("reload_error_mah"),
                "named_event_passed": report.get("named_event_passed"),
                "named_event_expected": report.get("named_event_expected"),
                "max_abs_li_balance_residual_mol": report.get(
                    "max_abs_li_balance_residual_mol"
                ),
                "max_abs_ec_balance_residual_mol": report.get(
                    "max_abs_ec_balance_residual_mol"
                ),
                "max_abs_pore_volume_residual_m3": report.get(
                    "max_abs_pore_volume_residual_m3"
                ),
                "terminal_rpt": report.get("terminal_rpt"),
                "m1_gate": report.get("m1_gate"),
                "aging_cycles": report.get("aging_cycles", report.get("completed_cycles")),
                "protocol_mode": report.get("protocol_mode"),
                "is_counterfactual": report.get("is_counterfactual"),
                "nominal_history_matched": report.get("nominal_history_matched"),
                "counterfactual_protocol_code": report.get("counterfactual_protocol_code"),
                "equation_diagnostic": report.get("equation_diagnostic"),
                "diagnostic_reservoir_added": manifest.get("diagnostic_reservoir_added"),
                "exact_waveform_match": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
                "wall_time_s": report.get("wall_time_s"),
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
            default=str,
        )
    )
    return report


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    report = run(args)
    return 0 if report.get("status") in {"completed", "m1_only_complete", "m1_gate_failed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
