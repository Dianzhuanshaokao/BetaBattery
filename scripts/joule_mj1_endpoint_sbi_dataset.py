"""Build an endpoint-conditioned 11D SBI dataset from a saved RPT200 checkpoint.

The caller provides a candidate sampling mode and count. The CLI connects the
dataset factory, fixed-endpoint runner, and native checkpoint; it does not train
or select a posterior model.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import traceback
from typing import Any, Mapping

import numpy as np

from project_paths import PROJECT_ROOT
from mscc_simulation.spatial_average import corrected_spatial_averages


def _load_validation_module():
    import identification_11d.endpoint_dataset as helpers

    return helpers


def _load_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ValueError(f"expected a JSON object: {path}")
    return dict(value)


def _publish(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n")
    os.replace(pending, path)


def _generate_candidates(prior_config, mean_coordinates, count, *, sampling_mode="local", prior_seed=0):
    from identification_11d.endpoint_dataset import build_endpoint_sbi_candidate

    parameters = prior_config["prior"]["parameters"]
    if len(parameters) != 11:
        raise ValueError("registered prior must define eleven parameters")
    coords = np.asarray(mean_coordinates, dtype=float)
    if coords.shape != (11,):
        raise ValueError("mean coordinates must have length eleven")
    candidates = []
    candidate_id = 0

    def add(values):
        nonlocal candidate_id
        try:
            candidate = build_endpoint_sbi_candidate(
                candidate_id, tuple(float(v) for v in values), prior_config=prior_config
            )
        except ValueError:
            return False
        candidates.append(candidate)
        candidate_id += 1
        return True

    if sampling_mode == "prior":
        from identification_11d.sbi_0p1c_prior import sample_prior

        sampled, report = sample_prior(prior_config, count, seed=prior_seed)
        for row in sampled:
            add(row)
        return tuple(candidates), report
    if sampling_mode != "local":
        raise ValueError("sampling_mode must be local or prior")
    add(coords)
    for axis, parameter in enumerate(parameters):
        low, high = float(parameter["low"]), float(parameter["high"])
        delta = 0.003 * (high - low)
        for sign in (1.0, -1.0):
            if len(candidates) >= count:
                return tuple(candidates), None
            values = coords.copy()
            values[axis] += sign * delta
            if low <= values[axis] <= high:
                add(values)
    return tuple(candidates), None


def _endpoint_candidate_inputs(validation, data_dir, candidate_spec, context, checkpoint_metadata):
    """Resolve the endpoint Q-V query and preserve the candidate's fixed 7D role."""
    cell_id = candidate_spec.get("cell_id")
    rpt_cycle = candidate_spec.get("end_rpt_cycle")
    if (
        isinstance(cell_id, bool)
        or not isinstance(cell_id, int)
        or isinstance(rpt_cycle, bool)
        or not isinstance(rpt_cycle, int)
        or cell_id < 1
        or rpt_cycle < 200
        or rpt_cycle % 100 != 0
    ):
        raise ValueError("endpoint SBI dataset candidates must identify an integer cell / RPT>=200")
    if (context.cell_id, context.rpt_cycle) != (cell_id, rpt_cycle):
        raise ValueError("native checkpoint context does not match the endpoint candidate")
    if (checkpoint_metadata["cell_id"], checkpoint_metadata["rpt_cycle"]) != (
        cell_id,
        rpt_cycle,
    ):
        raise ValueError("checkpoint metadata does not match the endpoint candidate")

    seven_d = tuple(float(value) for value in candidate_spec["theta_log10"])
    checkpoint_seven_d = tuple(
        float(value) for value in checkpoint_metadata["seven_d_log10_values"]
    )
    native_seven_d = tuple(float(value) for value in context.seven_d_log10_values)
    if (
        len(seven_d) != 7
        or not np.isfinite(np.asarray(seven_d, dtype=np.float64)).all()
        or seven_d != checkpoint_seven_d
        or seven_d != native_seven_d
    ):
        raise ValueError("candidate 7D vector must match the fixed native checkpoint 7D")
    seven_d_role = candidate_spec.get("candidate_role")
    if not isinstance(seven_d_role, str) or not seven_d_role.strip():
        raise ValueError("candidate spec must declare its seven_d role")
    observation = validation._observed_qv(
        data_dir, cell_id=cell_id, rpt_cycle=rpt_cycle
    )
    return observation, seven_d, seven_d_role, rpt_cycle


def _resolve_shared_endpoint_task(
    cohort_config_path: str | Path,
    task_index: int,
    *,
    project_root: str | Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Resolve one cell entry from the registered 12-cell endpoint cohort."""
    config = _load_json(cohort_config_path)
    scope = config.get("scope")
    entries = config.get("cell_endpoints")
    groups = config.get("cell_groups")
    if not isinstance(scope, Mapping) or not isinstance(entries, list) or not isinstance(groups, Mapping):
        raise ValueError("shared endpoint config must define scope, cell_endpoints, and cell_groups")
    multi_rpt = "target_rpt_cycles" in scope
    allowed_seed_policies = {
        "1000 + cell_id",
        "1000 + cell_id + 100000 * (target_rpt_cycle // 100 - 2)",
    }
    seed_policy = str(scope.get("candidate_seed_policy", ""))
    if (
        scope.get("attempts_per_endpoint") != 1000
        or scope.get("sampling_mode") != "registered_p_phys"
        or seed_policy not in allowed_seed_policies
        or scope.get("fixed_attempts_no_retry_or_replacement") is not True
        or (not multi_rpt and (scope.get("target_rpt_cycle") != 200 or seed_policy != "1000 + cell_id"))
    ):
        raise ValueError("shared endpoint scope differs from the confirmed fixed 1000-attempt prior plan")
    if isinstance(task_index, bool) or not isinstance(task_index, int) or not 0 <= task_index < len(entries):
        raise ValueError("shared endpoint task index is outside cell_endpoints")

    entry = entries[task_index]
    if not isinstance(entry, Mapping):
        raise ValueError("shared endpoint entry must be an object")
    cell_id = entry.get("cell_id")
    group = entry.get("group")
    if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id < 1:
        raise ValueError("shared endpoint cell_id must be a positive integer")
    if not isinstance(group, str) or group not in groups:
        raise ValueError(f"shared endpoint cell {cell_id} has an unknown group")
    group_cells = groups[group]
    if not isinstance(group_cells, list) or group_cells.count(cell_id) != 1:
        raise ValueError(f"shared endpoint cell {cell_id} does not occur once in group {group!r}")
    if entry.get("source_7d_role") != "posterior_validation_draw" or entry.get(
        "source_7d_draw_index"
    ) != 0:
        raise ValueError(f"shared endpoint cell {cell_id} must use declared 7D draw_index=0")

    source_rpt_raw = entry.get("source_rpt_cycle", scope.get("source_rpt_cycle"))
    target_rpt_raw = entry.get("target_rpt_cycle", scope.get("target_rpt_cycle"))
    if (
        isinstance(source_rpt_raw, bool)
        or not isinstance(source_rpt_raw, int)
        or isinstance(target_rpt_raw, bool)
        or not isinstance(target_rpt_raw, int)
        or target_rpt_raw < 200
        or target_rpt_raw % 100 != 0
        or source_rpt_raw != target_rpt_raw - 100
    ):
        raise ValueError(f"shared endpoint entry {cell_id} has invalid adjacent RPT cycles")
    if multi_rpt:
        allowed_cycles = scope.get("target_rpt_cycles")
        if not isinstance(allowed_cycles, list) or target_rpt_raw not in allowed_cycles:
            raise ValueError(f"shared endpoint target_rpt_cycle={target_rpt_raw} not in target_rpt_cycles")
    elif seed_policy == "1000 + cell_id" and target_rpt_raw != 200:
        raise ValueError("1000 + cell_id policy applies only to target_rpt_cycle=200")
    prior_seed = (
        1000 + cell_id
        if seed_policy == "1000 + cell_id"
        else 1000 + cell_id + 100000 * (target_rpt_raw // 100 - 2)
    )

    root = Path(project_root).expanduser().resolve()
    spec_path = Path(entry["source_7d_spec_path"]).expanduser()
    if not spec_path.is_absolute():
        spec_path = root / spec_path
    interval_path = Path(config["source_contracts"]["source_11d_interval_index"]).expanduser()
    if not interval_path.is_absolute():
        interval_path = root / interval_path
    return {
        "cell_id": cell_id,
        "group": group,
        "protocol_code": str(entry["protocol_code"]),
        "protocol_history": str(entry["protocol_history"]),
        "source_11d_role": str(entry["source_11d_role"]),
        "source_rpt_cycle": int(source_rpt_raw),
        "source_7d_role": str(entry["source_7d_role"]),
        "source_7d_draw_index": int(entry["source_7d_draw_index"]),
        "candidate_spec_path": spec_path.resolve(),
        "interval_index_path": interval_path.resolve(),
        "candidate_count": int(scope["attempts_per_endpoint"]),
        "sampling_mode": "prior",
        "prior_seed": int(prior_seed),
        "rpt_cycle": int(target_rpt_raw),
    }


def _validate_shared_endpoint_candidate_spec(endpoint, candidate_spec) -> None:
    """Match one per-cell draw-0 candidate spec to its shared-cohort entry."""
    identity = (
        candidate_spec.get("cell_id"),
        candidate_spec.get("start_rpt_cycle"),
        candidate_spec.get("end_rpt_cycle"),
    )
    expected_identity = (
        endpoint["cell_id"], endpoint["source_rpt_cycle"], endpoint["rpt_cycle"]
    )
    if identity != expected_identity:
        raise ValueError(f"candidate spec identity {identity} differs from cohort {expected_identity}")
    if (
        candidate_spec.get("candidate_role") != endpoint["source_7d_role"]
        or candidate_spec.get("draw_index") != endpoint["source_7d_draw_index"]
        or candidate_spec.get("protocol_code") != endpoint["protocol_code"]
        or candidate_spec.get("protocol_history") != endpoint["protocol_history"]
        or candidate_spec.get("initial_11d_source") != endpoint["source_11d_role"]
    ):
        raise ValueError("candidate spec roles/protocol differ from the shared endpoint config")
    seven_d = np.asarray(candidate_spec.get("theta_log10"), dtype=np.float64)
    if seven_d.shape != (7,) or not np.isfinite(seven_d).all():
        raise ValueError("shared endpoint candidate spec must contain seven finite 7D coordinates")


def _run_dataset(args, *, progress_ledger=None) -> int:
    from identification_11d.endpoint_sbi import EndpointRPTCondition
    from identification_11d.endpoint_dataset import (
        CONDITION_FEATURE_NAMES,
        build_endpoint_sbi_dataset,
        save_endpoint_sbi_dataset,
    )
    from identification_11d.endpoint_runner import run_endpoint_rpt200_0p1c_batch
    from identification_7d.fixed_parameters import (
        build_endpoint_fixed_parameter_candidate,
    )
    from mscc_simulation.endpoint_state import (
        NativeEndpointContext,
        load_endpoint_checkpoint,
    )
    from mscc_simulation.wetted_domain_forward import JouleMj1WettedDomainForward

    output_dir = args.output_dir.expanduser().resolve()
    data_dir = args.data_root.expanduser().resolve()
    results_dir = args.results_root.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing existing endpoint SBI dataset output: {output_dir}")

    config = _load_json(args.config)
    spec_path = args.candidate_spec
    if spec_path is None:
        raise ValueError("--candidate-spec is required for endpoint SBI dataset generation")
    spec = _load_json(spec_path)
    validation = _load_validation_module()
    effective_config = dict(config)
    pilot = dict(effective_config.get("interval_pilot", {}))
    pilot.update({
        "candidate_id": int(spec["candidate_id"]),
        "cell_id": int(spec["cell_id"]),
        "start_rpt_cycle": int(spec["start_rpt_cycle"]),
        "end_rpt_cycle": int(spec["end_rpt_cycle"]),
        "seven_d_log10": list(spec["theta_log10"]),
        "candidate_role": spec["candidate_role"],
        "protocol_history": spec["protocol_history"],
        "protocol_code": spec["protocol_code"],
    })
    effective_config["interval_pilot"] = pilot
    hidden = validation._hidden_inputs(effective_config, data_dir=data_dir, results_dir=results_dir)
    checkpoint_path = args.checkpoint.expanduser().resolve()
    expected_cell_id = int(spec["cell_id"])
    expected_rpt_cycle = int(spec["end_rpt_cycle"])
    checkpoint_metadata = validation._validate_endpoint_checkpoint_metadata(
        checkpoint_path,
        expected_cell_id=expected_cell_id,
        expected_rpt_cycle=expected_rpt_cycle,
    )
    checkpoint = load_endpoint_checkpoint(checkpoint_path)
    context = NativeEndpointContext.from_rpt_checkpoint(checkpoint)
    validation._validate_endpoint_checkpoint_context(context, checkpoint_metadata)
    observed, seven_d, seven_d_role, rpt_cycle = _endpoint_candidate_inputs(
        validation, data_dir, spec, context, checkpoint_metadata
    )
    condition = EndpointRPTCondition(observation_qv=observed, native_context=context)
    prior_config = _load_json(PROJECT_ROOT / "configs/sbi_0p1c_prior.json")
    base_candidate = validation._interval_candidate(
        effective_config, hidden, seven_d, seven_d_role=seven_d_role
    )
    interval_entry = validation._interval_entry(
        _load_json(args.interval_index.expanduser().resolve()),
        int(spec["cell_id"]),
        int(spec["start_rpt_cycle"]),
        int(spec["end_rpt_cycle"]),
    )
    mean_coordinates = tuple(
        float(value) for value in interval_entry["initial_11d"]["sampling_coordinates"]
    )
    candidates, prior_report = _generate_candidates(
        prior_config, mean_coordinates, args.candidate_count,
        sampling_mode=args.sampling_mode, prior_seed=args.prior_seed,
    )
    if len(candidates) < 2:
        raise ValueError("candidate generation produced fewer than two in-domain candidates")
    if args.dry_run:
        print(json.dumps({
            "status": "dry_run",
            "candidate_count": len(candidates),
            "candidate_ids": [c.candidate_id for c in candidates],
            "sampling_mode": args.sampling_mode,
            "prior_report": prior_report,
            "checkpoint": str(checkpoint_path),
            "cell_id": int(context.cell_id),
            "rpt_cycle": int(context.rpt_cycle),
            "seven_d_log10": list(seven_d),
            "seven_d_role": seven_d_role,
            "output_dir": str(output_dir),
        }, indent=2, default=str))
        return 0

    if progress_ledger is not None:
        progress_ledger.record_context({
            "requested_candidate_count": int(args.candidate_count),
            "generated_candidate_count": len(candidates),
            "sampling_mode": args.sampling_mode,
            "prior_seed": int(args.prior_seed),
            "prior_report": prior_report,
            "config_path": args.config,
            "candidate_spec_path": args.candidate_spec,
            "checkpoint_path": checkpoint_path,
            "interval_index_path": args.interval_index,
            "data_root": data_dir,
            "results_root": results_dir,
            "cell_id": int(context.cell_id),
            "rpt_cycle": int(context.rpt_cycle),
            "seven_d_log10_values": list(seven_d),
            "seven_d_role": seven_d_role,
            "accessible_fraction": float(checkpoint.boundary.accessible_fraction),
            "condition_feature_names": list(CONDITION_FEATURE_NAMES),
            "undefined_condition_feature_encoding": "JSON null; never replaced by zero",
            "native_context_declaration": {
                "source_phase": context.source_phase,
                "source_status": context.source_status,
                "source_member": context.source_member,
                "model_time_s": float(context.model_time_s),
                "soc_zero_anchor_discharge_capacity_ah": (
                    None
                    if context.soc_zero_anchor_discharge_capacity_ah is None
                    else float(context.soc_zero_anchor_discharge_capacity_ah)
                ),
                "mechanical_lam_increment_mol": float(context.mechanical_lam_increment_mol),
                "sei_reference_thickness_m": float(context.sei_reference_thickness_m),
                "seven_d_log10_values": list(context.seven_d_log10_values),
                "source_state_provenance": dict(context.source_state_provenance),
                "source_identity_verified": False,
                "measured_q0_event_verified": False,
            },
        })

    solver_config = hidden["solver_config"]
    domain = hidden["domain"]
    source_lsei = float(base_candidate.parameter_values["Initial SEI thickness [m]"])

    def forward_factory(candidate):
        print(json.dumps({
            "event": "candidate_started",
            "cell_id": int(context.cell_id),
            "rpt_cycle": int(context.rpt_cycle),
            "candidate_id": int(candidate.candidate_id),
        }, separators=(",", ":")), flush=True)
        endpoint_candidate = build_endpoint_fixed_parameter_candidate(
            source_parameter_values=base_candidate.parameter_values,
            sampling_parameter_names=tuple(candidate.physical_parameters_by_name),
            physical_parameters_by_name=dict(candidate.physical_parameters_by_name),
            seven_d_log10_values=seven_d,
            seven_d_role=seven_d_role,
            sei_reference_thickness_m=source_lsei,
        )
        with corrected_spatial_averages():
            return JouleMj1WettedDomainForward(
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

    def runner(request):
        with corrected_spatial_averages():
            result = run_endpoint_rpt200_0p1c_batch(
                request,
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
        print(json.dumps({
            "event": "runner_returned",
            "cell_id": int(context.cell_id),
            "rpt_cycle": int(context.rpt_cycle),
            "candidate_id": int(request.candidate_id),
            "runner_status": str(result.get("status", "unknown")),
            "note": "runner result only; final dataset attempt status is in attempts.json",
        }, separators=(",", ":")), flush=True)
        return result

    dataset = build_endpoint_sbi_dataset(
        condition,
        candidates,
        prior_config=prior_config,
        forward_factory=forward_factory,
        runner=runner,
        accessible_fraction=float(checkpoint.boundary.accessible_fraction),
        seven_d_role=seven_d_role,
        rpt_cycle=rpt_cycle,
        validation_fraction=0.1,
        split_seed=0,
        progress_ledger=progress_ledger,
    )
    save_endpoint_sbi_dataset(dataset, output_dir)
    summary = {
        "status": "completed",
        "candidate_count_requested": args.candidate_count,
        "candidate_count_generated": len(candidates),
        "success_count": dataset.success_count,
        "train_count": dataset.train_count,
        "validation_count": dataset.validation_count,
        "attempts": list(dataset.attempts),
        "metadata": dict(dataset.metadata),
        "candidate_spec": spec,
        "sampling_mode": args.sampling_mode,
        "prior_report": prior_report,
        "checkpoint": str(checkpoint_path),
    }
    _publish(output_dir / "smoke_summary.json", summary)
    if progress_ledger is not None:
        progress_ledger.publish_verified(expected_candidate_count=len(candidates))
    print(json.dumps({k: summary[k] for k in ("status", "success_count", "train_count", "validation_count")}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/mscc_simulation.json")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "results/MSCC/endpoint_rpt200_interval_mean/interval/endpoint_full_charge/endpoint_checkpoint.json",
    )
    parser.add_argument("--candidate-spec", type=Path, default=None)
    parser.add_argument(
        "--interval-index",
        type=Path,
        default=PROJECT_ROOT
        / "results/7D/interval_campaign/formal_seed7_8_per_interval_corrected/interval_index.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--candidate-count", type=int, default=12)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--recover-crashed-progress",
        action="store_true",
        help=(
            "Explicitly reopen an existing .progress directory after an abrupt native "
            "process crash (without failure_report.json), mark any trailing unclosed "
            "candidate_started as forward_failed, and continue from the next candidate."
        ),
    )
    parser.add_argument("--sampling-mode", choices=("local", "prior"), default="local")
    parser.add_argument("--prior-seed", type=int, default=0)
    args = parser.parse_args()

    if args.dry_run:
        return _run_dataset(args, progress_ledger=None)

    from identification_11d.endpoint_dataset import EndpointSbiProgressLedger

    output_dir = args.output_dir.expanduser().resolve()
    if args.recover_crashed_progress:
        ledger = EndpointSbiProgressLedger.open_for_crash_recovery(output_dir)
    else:
        ledger = EndpointSbiProgressLedger(output_dir)
    try:
        ledger.record_context({
            "requested_candidate_count": int(args.candidate_count),
            "sampling_mode": args.sampling_mode,
            "prior_seed": int(args.prior_seed),
            "config_path": args.config,
            "candidate_spec_path": args.candidate_spec,
            "checkpoint_path": args.checkpoint,
            "interval_index_path": args.interval_index,
            "data_root": args.data_root,
            "results_root": args.results_root,
        })
        return _run_dataset(args, progress_ledger=ledger)
    except BaseException as exc:
        ledger.record_failure(
            exc,
            traceback_text=traceback.format_exc(),
            attempts=getattr(exc, "attempts", ()),
        )
        raise
    finally:
        ledger.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise
