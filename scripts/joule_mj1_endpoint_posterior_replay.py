#!/usr/bin/env python
"""Posterior-predictive real 0.1C RPT200 P2D replay for endpoint-conditioned SBI models."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import time
import traceback
from typing import Any, Mapping

import numpy as np

from project_paths import PROJECT_ROOT


def _rooted(path: Path) -> Path:
    return path.expanduser().resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected JSON object at {path}")
    return dict(payload)


def _load_dataset_script_module():
    path = PROJECT_ROOT / "scripts/joule_mj1_endpoint_sbi_dataset.py"
    spec = importlib.util.spec_from_file_location("endpoint_sbi_dataset_cli", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _publish_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")
    pending = path.with_name(f".{path.name}.pending")
    try:
        pending.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def compute_qv_replay_metrics(model_obs: np.ndarray, measured_obs: np.ndarray) -> dict[str, float]:
    """Compare (100, 2) encoded Q-V curves in normalized and physical Volt/Ah units."""
    model = np.asarray(model_obs, dtype=np.float64)
    measured = np.asarray(measured_obs, dtype=np.float64)
    if model.shape != (100, 2) or measured.shape != (100, 2):
        raise ValueError("encoded observations must have shape (100, 2)")
    if not np.isfinite(model).all() or not np.isfinite(measured).all():
        raise ValueError("encoded observations must be finite")
    encoded_qv_rmse = float(np.sqrt(np.mean((model - measured) ** 2)))
    model_v = model[:, 1] * 1.7 + 2.5
    measured_v = measured[:, 1] * 1.7 + 2.5
    voltage_rmse_v = float(np.sqrt(np.mean((model_v - measured_v) ** 2)))
    model_end_cap = float(model[-1, 0] * 3.5)
    measured_end_cap = float(measured[-1, 0] * 3.5)
    return {
        "encoded_qv_rmse": encoded_qv_rmse,
        "voltage_rmse_v": voltage_rmse_v,
        "voltage_rmse_mv": 1000.0 * voltage_rmse_v,
        "model_end_capacity_ah": model_end_cap,
        "measured_end_capacity_ah": measured_end_cap,
        "end_capacity_error_ah": model_end_cap - measured_end_cap,
        "abs_end_capacity_error_ah": abs(model_end_cap - measured_end_cap),
    }


def summarize_replay_attempts(attempts: list[Mapping[str, Any]], *, requested_count: int) -> dict[str, Any]:
    """Summarize completion/failure counts and Q-V error distributions without selection."""
    completed = [a for a in attempts if a.get("status") == "completed"]
    state_failed = sum(1 for a in attempts if a.get("status") == "state_mapping_failed")
    forward_failed = sum(1 for a in attempts if a.get("status") == "forward_failed")
    summary: dict[str, Any] = {
        "requested_draw_count": int(requested_count),
        "attempted_count": len(attempts),
        "completed_count": len(completed),
        "state_mapping_failed_count": state_failed,
        "forward_failed_count": forward_failed,
        "completion_rate": (len(completed) / float(requested_count)) if requested_count > 0 else 0.0,
    }
    if completed:
        for key in ("voltage_rmse_v", "voltage_rmse_mv", "encoded_qv_rmse", "abs_end_capacity_error_ah"):
            vals = np.asarray([float(a["metrics"][key]) for a in completed], dtype=np.float64)
            summary[key] = {
                "mean": float(np.mean(vals)),
                "median": float(np.median(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }
    return summary


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--cell-id", type=int, required=True)
    p.add_argument("--rpt-cycle", type=int, default=200)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/joule_mj1_cccv_simulation.json"))
    p.add_argument("--shared-config", type=Path, default=Path("configs/joule_mj1_endpoint_sbi_shared.json"))
    p.add_argument("--pool-dir", type=Path, default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--candidate-spec", type=Path, default=None)
    p.add_argument("--interval-index", type=Path, default=None)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--results-root", type=Path, default=Path("results"))
    p.add_argument("--draw-count", type=int, default=5)
    p.add_argument("--draw-seed", type=int, default=0)
    p.add_argument("--max-sampling-time-s", type=float, default=600.0)
    return p


def _resolve_cell_entry(
    shared_config: Mapping[str, Any], cell_id: int, *, rpt_cycle: int = 200
) -> dict[str, Any]:
    for entry in shared_config.get("cell_endpoints", []):
        if int(entry["cell_id"]) == int(cell_id) and int(
            entry.get("target_rpt_cycle", 200)
        ) == int(rpt_cycle):
            return dict(entry)
    raise ValueError(f"cell_id={cell_id} rpt_cycle={rpt_cycle} not found in shared cohort config")


def run_replay(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from sbi.inference.posteriors.direct_posterior import DirectPosterior

    from identification_11d.endpoint_sbi import EndpointRPTCondition
    from identification_11d.endpoint_condition import extract_endpoint_native_condition
    from identification_11d.endpoint_dataset import (
        EndpointForwardFailure,
        EndpointRPTRunnerRequest,
        EndpointStateProjectionInfeasible,
        _encode_model_observation,
        build_endpoint_corrected_state,
        build_endpoint_sbi_candidate,
        build_endpoint_state_mapping_request,
        load_endpoint_sbi_dataset,
    )
    from identification_11d.endpoint_evaluation import (
        _CountingPosterior,
        bounded_posterior_draws,
    )
    from identification_11d.endpoint_runner import run_endpoint_rpt200_0p1c_batch
    from identification_11d.endpoint_shared import _condition_transformer_from_spec
    from identification_11d.endpoint_train import build_endpoint_estimator
    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from identification_11d.startpoint_posterior import build_prior
    from identification_7d.fixed_parameters import build_endpoint_fixed_parameter_candidate
    from cccv_simulation.endpoint_state import NativeEndpointContext, load_endpoint_checkpoint
    from cccv_simulation.spatial_average import corrected_spatial_averages
    from cccv_simulation.wetted_domain_forward import JouleMj1WettedDomainForward

    rpt_cycle_req = int(args.rpt_cycle)
    if args.draw_count < 1 or args.draw_seed < 0 or args.cell_id < 1 or rpt_cycle_req < 200:
        raise ValueError("cell_id >= 1, rpt_cycle >= 200, draw_count >= 1, and draw_seed >= 0 required")
    model_dir = _rooted(args.model_dir)
    output_dir = _rooted(args.output_dir)
    if (output_dir / "replay_summary.json").exists():
        raise FileExistsError(f"refusing existing replay summary in {output_dir}")

    shared_cfg = _load_json(_rooted(args.shared_config))
    cell_entry = _resolve_cell_entry(shared_cfg, int(args.cell_id), rpt_cycle=rpt_cycle_req)
    if args.pool_dir is not None:
        pool_dir = _rooted(args.pool_dir)
    elif rpt_cycle_req == 200:
        pool_dir = (
            PROJECT_ROOT / f"results/MSCC/endpoint_shared_prior_1000_spatial_product/cell_{args.cell_id}"
        ).resolve()
    else:
        pool_dir = (
            PROJECT_ROOT
            / f"results/MSCC/endpoint_shared_prior_1000_spatial_product/multi_rpt/rpt_{rpt_cycle_req}/cell_{args.cell_id}"
        ).resolve()
    if args.checkpoint is not None:
        checkpoint_path = _rooted(args.checkpoint)
    elif rpt_cycle_req == 200:
        checkpoint_path = (
            PROJECT_ROOT
            / f"results/MSCC/endpoint_shared_native/cell_{args.cell_id}/interval/endpoint_full_charge/endpoint_checkpoint.json"
        ).resolve()
    else:
        checkpoint_path = (
            PROJECT_ROOT
            / f"results/MSCC/endpoint_shared_native/multi_rpt/rpt_{rpt_cycle_req}/cell_{args.cell_id}/interval/endpoint_full_charge/endpoint_checkpoint.json"
        ).resolve()
    candidate_spec_path = (
        _rooted(args.candidate_spec)
        if args.candidate_spec is not None
        else _rooted(Path(cell_entry["source_7d_spec_path"]))
    )

    spec = _load_json(model_dir / "estimator_spec.json")
    prior_config = load_prior_config(_rooted(Path("configs/sbi_0p1c_prior.json")))
    transformer = _condition_transformer_from_spec(spec)
    checkpoint = load_endpoint_checkpoint(checkpoint_path)
    context = NativeEndpointContext.from_rpt_checkpoint(checkpoint)
    allowed_phases = getattr(transformer, "allowed_source_phases", None)
    native_condition = (
        extract_endpoint_native_condition(context)
        if allowed_phases is None
        else extract_endpoint_native_condition(context, allowed_source_phases=allowed_phases)
    )
    cond_vec = np.asarray(transformer.transform(native_condition), dtype=np.float32)

    pool_ds = load_endpoint_sbi_dataset(pool_dir)
    measured_qv = np.asarray(pool_ds.measured_condition_qv, dtype=np.float32).reshape(100, 2)
    expected_dim = int(spec["observation_dim"])
    query_x = np.ascontiguousarray(np.concatenate((measured_qv.reshape(200), cond_vec)).astype(np.float32))
    if query_x.shape != (expected_dim,):
        raise ValueError("assembled query_x does not match estimator observation_dim")

    net = build_endpoint_estimator(spec, device="cpu")
    net.load_state_dict(torch.load(model_dir / "estimator.pt", map_location="cpu", weights_only=True))
    net.eval()
    posterior = _CountingPosterior(
        DirectPosterior(posterior_estimator=net, prior=build_prior(prior_config, "cpu")),
        prior_config,
        device="cpu",
        observation_dim=expected_dim,
    )
    draws, rejection_report = bounded_posterior_draws(
        posterior,
        query_x,
        count=int(args.draw_count),
        seed=int(args.draw_seed),
        max_time_s=float(args.max_sampling_time_s),
    )

    dataset_cli = _load_dataset_script_module()
    validation = dataset_cli._load_validation_module()
    config = _load_json(_rooted(args.config))
    cand_spec = _load_json(candidate_spec_path)
    effective_config = dict(config)
    pilot = dict(effective_config.get("interval_pilot", {}))
    pilot.update({
        "candidate_id": int(cand_spec["candidate_id"]),
        "cell_id": int(cand_spec["cell_id"]),
        "start_rpt_cycle": int(cand_spec["start_rpt_cycle"]),
        "end_rpt_cycle": int(cand_spec["end_rpt_cycle"]),
        "seven_d_log10": list(cand_spec["theta_log10"]),
        "candidate_role": cand_spec["candidate_role"],
        "protocol_history": cand_spec["protocol_history"],
        "protocol_code": cand_spec["protocol_code"],
    })
    effective_config["interval_pilot"] = pilot
    data_dir = _rooted(args.data_root)
    results_dir = _rooted(args.results_root)
    hidden = validation._hidden_inputs(effective_config, data_dir=data_dir, results_dir=results_dir)
    checkpoint_metadata = validation._validate_endpoint_checkpoint_metadata(
        checkpoint_path, expected_cell_id=int(args.cell_id), expected_rpt_cycle=rpt_cycle_req
    )
    validation._validate_endpoint_checkpoint_context(context, checkpoint_metadata)
    observed, seven_d, seven_d_role, rpt_cycle = dataset_cli._endpoint_candidate_inputs(
        validation, data_dir, cand_spec, context, checkpoint_metadata
    )
    condition = EndpointRPTCondition(observation_qv=observed, native_context=context)
    if not np.allclose(condition.observation_qv, measured_qv, atol=1e-5):
        raise ValueError("dataset measured_condition_qv disagrees with raw observed Q-V encoding")
    base_candidate = validation._interval_candidate(effective_config, hidden, seven_d, seven_d_role=seven_d_role)
    solver_config = hidden["solver_config"]
    domain = hidden["domain"]
    source_lsei = float(base_candidate.parameter_values["Initial SEI thickness [m]"])
    fraction = float(checkpoint.boundary.accessible_fraction)

    attempts: list[dict[str, Any]] = []
    for idx, draw in enumerate(draws):
        started = time.perf_counter()
        candidate = build_endpoint_sbi_candidate(idx, tuple(float(v) for v in draw), prior_config=prior_config)
        attempt: dict[str, Any] = {
            "draw_index": idx,
            "sampling_coordinates_11d": list(candidate.sampling_coordinates_11d),
            "physical_parameters_by_name": dict(candidate.physical_parameters_by_name),
        }
        try:
            endpoint_candidate = build_endpoint_fixed_parameter_candidate(
                source_parameter_values=base_candidate.parameter_values,
                sampling_parameter_names=tuple(candidate.physical_parameters_by_name),
                physical_parameters_by_name=dict(candidate.physical_parameters_by_name),
                seven_d_log10_values=seven_d,
                seven_d_role=seven_d_role,
                sei_reference_thickness_m=source_lsei,
            )
            with corrected_spatial_averages():
                forward = JouleMj1WettedDomainForward(
                    full_parameter_values=endpoint_candidate.parameter_values,
                    log10_7d_parameters=seven_d,
                    solver=hidden["solver_factory"](),
                    handoff=checkpoint.pending_handoff,
                    amount_tolerance_mol=float(domain["amount_tolerance_mol"]),
                    volume_tolerance_m3=float(domain["volume_tolerance_m3"]),
                    max_step_duration=solver_config["max_step_duration"],
                    var_pts=solver_config["var_pts"],
                    positive_current_candidate=True,
                    material_volume_porosity_candidate=True,
                    negative_jtot_atol_a_m2=1e-10,
                    negative_jtot_atol_allow_cv=True,
                )
            req = build_endpoint_state_mapping_request(
                condition, candidate.sampling_coordinates_11d, prior_config=prior_config
            )
            corrected = build_endpoint_corrected_state(
                req,
                forward=forward,
                accessible_fraction=fraction,
                inputs=None,
                seven_d_role=seven_d_role,
            )
            runner_req = EndpointRPTRunnerRequest(
                mapping_request=req,
                corrected_state=corrected,
                forward=forward,
                candidate=candidate,
                accessible_fraction=fraction,
                rpt_cycle=rpt_cycle,
                seven_d_log10_values=seven_d,
                corrected_state_inputs=None,
            )
            with corrected_spatial_averages():
                res = run_endpoint_rpt200_0p1c_batch(
                    runner_req,
                    reference=hidden["reference"],
                    solver_factory=hidden["solver_factory"],
                    amount_tolerance_mol=float(domain["amount_tolerance_mol"]),
                    volume_tolerance_m3=float(domain["volume_tolerance_m3"]),
                    ec_partial_molar_volume_m3_mol=float(domain["ec_partial_molar_volume_m3_mol"]),
                    max_step_duration=solver_config["max_step_duration"],
                    var_pts=solver_config["var_pts"],
                    mechanical_lam_increment_mol=checkpoint.mechanical_lam_increment_mol,
                    positive_current_candidate=True,
                    material_volume_porosity_candidate=True,
                    negative_jtot_atol_a_m2=1e-10,
                )
            if res.get("status") != "completed":
                raise EndpointForwardFailure(str(res.get("failure_message", "non-completed status")))
            obs, concatenation = _encode_model_observation(res["step_results"], prior_config)
            metrics = compute_qv_replay_metrics(obs, measured_qv)
            attempt.update(
                status="completed",
                metrics=metrics,
                cc_cv_concatenation=concatenation,
                elapsed_s=time.perf_counter() - started,
            )
        except EndpointStateProjectionInfeasible as exc:
            attempt.update(
                status="state_mapping_failed",
                error=str(exc),
                elapsed_s=time.perf_counter() - started,
            )
        except EndpointForwardFailure as exc:
            attempt.update(
                status="forward_failed",
                error=str(exc),
                elapsed_s=time.perf_counter() - started,
            )
        except Exception as exc:
            attempt.update(
                status="configuration_error",
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
                elapsed_s=time.perf_counter() - started,
            )
            raise
        attempts.append(attempt)

    summary = summarize_replay_attempts(attempts, requested_count=int(args.draw_count))
    payload = {
        "schema_version": 1,
        "experiment": "SBI_endpoint_0p1c_posterior_predictive_replay",
        "dataset_role": f"Joule-adapted real RPT{rpt_cycle} posterior-predictive 0.1C check",
        "model_dir": model_dir.as_posix(),
        "cell_id": int(args.cell_id),
        "rpt_cycle": int(rpt_cycle),
        "draw_seed": int(args.draw_seed),
        "bounded_sampling": rejection_report,
        "summary": summary,
        "attempts": attempts,
        "parameter_truth_available": False,
        "scientific_acceptance": False,
        "verdict_emitted": False,
    }
    _publish_json(output_dir / "replay_summary.json", payload)
    print(json.dumps({
        "cell_id": int(args.cell_id),
        "model_dir": model_dir.name,
        "sampling_status": rejection_report.get("status"),
        **summary,
    }, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    return run_replay(parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
