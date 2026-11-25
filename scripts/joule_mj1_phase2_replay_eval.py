"""Pure draw-0 P2D 0.1C reload evaluator for Phase 2 validation & held-out test gates."""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

import numpy as np

from data_processing.mj1_raw_qv import load_config as load_prior_config
from identification_11d.endpoint_dataset import (
    EndpointForwardFailure,
    EndpointRPTRunnerRequest,
    EndpointStateProjectionInfeasible,
    _corrected_state_diagnostics,
    _encode_model_observation,
    _hidden_inputs,
    _interval_candidate,
    _validate_endpoint_checkpoint_context,
    _validate_endpoint_checkpoint_metadata,
    build_endpoint_corrected_state,
    build_endpoint_sbi_candidate,
)
from identification_11d.endpoint_runner import run_endpoint_rpt200_0p1c_batch
from identification_11d.endpoint_sbi import EndpointRPTCondition, build_endpoint_state_mapping_request
from identification_11d.endpoint_shared import infer_endpoint_conditional_11d
from identification_7d.fixed_parameters import build_endpoint_fixed_parameter_candidate
from mscc_simulation.capacity_metrics import (
    CAPACITY_TOLERANCE_AH,
    capacity_error_ah,
    passes_capacity_tolerance,
)
from mscc_simulation.endpoint_state import NativeEndpointContext, load_endpoint_checkpoint
from mscc_simulation.spatial_average import corrected_spatial_averages
from mscc_simulation.wetted_domain_forward import JouleMj1WettedDomainForward
from project_paths import PROJECT_ROOT, data_root, results_root


RELOAD_CAPACITY_TOLERANCE_AH = float(CAPACITY_TOLERANCE_AH)


_capacity_error_ah = capacity_error_ah


def _passes_reload_capacity_tolerance(
    q_reload_ah: Any,
    q_reference_ah: Any | None = None,
) -> bool:
    """Return the strict reload gate used by Phase 2.

    The gate is deliberately strict. An error equal to 5 mAh does not pass,
    and non-finite values never pass. Keeping this in one helper also makes
    aggregation independent of stale ``pass_5mah`` fields in old result files.
    """
    if q_reference_ah is None:
        try:
            value = Decimal(str(q_reload_ah))
        except (InvalidOperation, TypeError, ValueError):
            return False
        if not value.is_finite():
            return False
        return bool(abs(value) < CAPACITY_TOLERANCE_AH)
    return passes_capacity_tolerance(q_reload_ah, q_reference_ah)


def _row_reload_pass(row: Mapping[str, Any]) -> bool:
    """Apply the q_reload/q_reference gate when both values are present."""
    if row.get("q_reload_ah") is not None and row.get("q_obs_ah") is not None:
        return _passes_reload_capacity_tolerance(row["q_reload_ah"], row["q_obs_ah"])
    return _passes_reload_capacity_tolerance(row.get("abs_capacity_err_ah"))


REGISTERED_PHASE2_VALIDATION_KEYS: frozenset[tuple[str, int, int]] = frozenset(
    {
        *(("mdh", cell_id, rpt) for cell_id in (12, 38, 73) for rpt in (200, 300, 400)),
        *(("mscc", cell_id, rpt) for cell_id in (5, 7, 26, 30, 45, 49) for rpt in (200, 300, 400, 500)),
    }
)


@lru_cache(maxsize=1)
def _registered_phase2_validation_keys() -> frozenset[tuple[str, int, int]]:
    manifest_path = (
        results_root() / "MSCC/joule_mj1_phase2_ablation/eval_manifests/validation_manifest.json"
    )
    if manifest_path.is_file():
        payload = _load_json(manifest_path)
        endpoints = payload.get("endpoints")
        if isinstance(endpoints, list) and endpoints:
            keys = frozenset(
                (str(row["protocol_source"]), int(row["cell_id"]), int(row["target_rpt_cycle"]))
                for row in endpoints
            )
            if keys != REGISTERED_PHASE2_VALIDATION_KEYS:
                raise ValueError(
                    "on-disk Phase 2 validation manifest key set disagrees with canonical 33-endpoint set"
                )
            return keys
    return REGISTERED_PHASE2_VALIDATION_KEYS


@lru_cache(maxsize=1)
def _canonical_cell_splits() -> dict[int, str]:
    payload = _load_json(PROJECT_ROOT / "configs/internal/sbi_0p1c_real_split.json")
    splits: dict[int, str] = {}
    for split_name, cell_ids in payload["cell_ids"].items():
        for raw_cell_id in cell_ids:
            cell_id = int(raw_cell_id)
            if cell_id in splits:
                raise ValueError(f"cell {cell_id} appears in multiple registered splits")
            splits[cell_id] = str(split_name)
    return splits


def _entry_cell_id(entry: Mapping[str, Any]) -> int | None:
    if entry.get("cell_id") is not None:
        return int(entry["cell_id"])
    slug = str(entry.get("slug") or "")
    match = re.search(r"cell[_-]?(\d+)", slug)
    return int(match.group(1)) if match else None


def _entry_canonical_split(entry: Mapping[str, Any]) -> str | None:
    cell_id = _entry_cell_id(entry)
    if cell_id is None:
        return None
    splits = _canonical_cell_splits()
    if cell_id not in splits:
        raise ValueError(f"cell {cell_id} is absent from the registered whole-cell split")
    return splits[cell_id]


def _enforce_holdout_replay_gate(
    endpoints: Sequence[Mapping[str, Any]],
    *,
    validation_summary_path: Path | None,
    model_dir: Path,
) -> dict[str, Any] | None:
    """Enforce the official test replay gate by canonical registered cell identity."""
    requires_gate = False
    for row in endpoints:
        explicit_group = row.get("group")
        canonical = _entry_canonical_split(row)
        if canonical == "test":
            if explicit_group is not None and str(explicit_group) != "test":
                raise ValueError(
                    f"mislabeled test cell {row.get('cell_id') or row.get('slug')!r}: "
                    f"manifest group={explicit_group!r} conflicts with registered split 'test'"
                )
            requires_gate = True
        elif str(explicit_group) == "test":
            requires_gate = True
    if not requires_gate:
        return None
    if validation_summary_path is None:
        raise ValueError(
            "official test replay requires --validation-summary for the same estimator"
        )
    return _validate_holdout_validation_summary(
        validation_summary_path,
        model_dir=model_dir,
    )


def _validate_holdout_validation_summary(
    validation_summary_path: Path,
    *,
    model_dir: Path,
) -> dict[str, Any]:
    """Require a complete strict validation gate for an official holdout run."""
    summary = _load_json(validation_summary_path)
    overall = summary.get("overall")
    missing = summary.get("missing_endpoints")
    if (
        summary.get("status") != "complete"
        or missing != []
        or not isinstance(overall, Mapping)
        or int(overall.get("total", -1)) != 33
        or int(overall.get("completed", -1)) != 33
        or int(overall.get("passed_5mah", -1)) != 33
        or summary.get("capacity_acceptance_rule") != "abs_capacity_err_ah < 0.005"
    ):
        raise ValueError(
            "official holdout replay requires a complete strict 33/33 validation summary"
        )
    endpoint_rows = summary.get("endpoints")
    if not isinstance(endpoint_rows, list) or len(endpoint_rows) != 33:
        raise ValueError("validation summary must contain all 33 endpoint rows")
    expected_model = model_dir.expanduser().resolve()
    canonical_splits = _canonical_cell_splits()
    seen_keys: set[tuple[str, int, int]] = set()
    model_paths: set[Path] = set()
    for row in endpoint_rows:
        if not isinstance(row, Mapping):
            raise ValueError("validation summary contains a non-mapping endpoint row")
        if row.get("status") != "completed":
            raise ValueError("validation summary contains an incomplete endpoint row")
        raw_model = row.get("model_dir")
        if not raw_model:
            raise ValueError("validation summary row lacks model_dir")
        model_paths.add(Path(str(raw_model)).expanduser().resolve())
        cell_id = _entry_cell_id(row)
        raw_rpt = row.get("target_rpt_cycle", row.get("rpt_cycle"))
        if cell_id is None or raw_rpt is None:
            raise ValueError("validation summary row lacks (cell_id, target_rpt_cycle) key")
        rpt_cycle = int(raw_rpt)
        if canonical_splits.get(cell_id) != "validation":
            raise ValueError(
                f"validation summary row cell_{cell_id} is not in registered validation split"
            )
        if row.get("group") is not None and str(row.get("group")) != "validation":
            raise ValueError("validation summary row has non-validation group label")
        protocol_source = str(row.get("protocol_source") or row.get("slug") or "").strip()
        if not protocol_source:
            raise ValueError("validation summary row lacks protocol_source or slug")
        key = (protocol_source, cell_id, rpt_cycle)
        if key in seen_keys:
            raise ValueError(f"validation summary repeats endpoint key {key}")
        seen_keys.add(key)
        if not _row_reload_pass(row):
            raise ValueError(
                f"validation summary row {row.get('slug') or key} fails strict <5 mAh reload gate"
            )
    expected_keys = _registered_phase2_validation_keys()
    if seen_keys != expected_keys:
        missing_keys = sorted(expected_keys - seen_keys)
        unexpected_keys = sorted(seen_keys - expected_keys)
        raise ValueError(
            "validation summary endpoint key set differs from registered 33-endpoint validation manifest: "
            f"missing={missing_keys[:5]} ({len(missing_keys)} total), "
            f"unexpected={unexpected_keys[:5]} ({len(unexpected_keys)} total)"
        )
    if model_paths != {expected_model}:
        raise ValueError(
            "validation summary estimator paths do not match the official holdout model"
        )
    return summary


def _rooted(path: str | Path) -> Path:
    p = Path(path).expanduser()
    return p.resolve() if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected JSON object at {path}")
    return dict(payload)


def _publish_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.pending")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def evaluate_pure_draw0_endpoint(
    *,
    model_dir: Path,
    entry: Mapping[str, Any],
    output_dir: Path,
    draw_seed: int = 0,
    max_sampling_time_s: float = 600.0,
) -> dict[str, Any]:
    """Infer pure draw-0 11D from endpoint Q-V + native condition and replay P2D 0.1C."""
    out_file = output_dir / f"{entry['slug']}.json"
    if out_file.exists():
        raise FileExistsError(f"refusing existing replay result: {out_file}")

    started = time.perf_counter()
    prior_cfg = load_prior_config(_rooted("configs/sbi_0p1c_prior.json"))
    sim_cfg = _load_json(_rooted("configs/mscc_simulation.json"))

    cell_id = int(entry["cell_id"])
    start_rpt = int(entry["start_rpt_cycle"])
    target_rpt = int(entry["target_rpt_cycle"])
    ckpt_path = _rooted(entry["checkpoint_path"])
    obs_path = _rooted(entry["observation_qv_path"])
    spec_7d_path = _rooted(entry["source_7d_spec_path"])

    ckpt_meta = _validate_endpoint_checkpoint_metadata(
        ckpt_path, expected_cell_id=cell_id, expected_rpt_cycle=target_rpt
    )
    ckpt = load_endpoint_checkpoint(ckpt_path)
    context = NativeEndpointContext.from_rpt_checkpoint(ckpt)
    _validate_endpoint_checkpoint_context(context, ckpt_meta)

    measured_qv = np.asarray(np.load(obs_path, allow_pickle=False), dtype=np.float32).reshape(100, 2)
    inferred = infer_endpoint_conditional_11d(
        context=context,
        observation_qv=measured_qv,
        model_dir=model_dir,
        prior_config=prior_cfg,
        mode="draw",
        draw_count=1,
        draw_index=0,
        seed=int(draw_seed),
        device="cpu",
        max_sampling_time_s=float(max_sampling_time_s),
        allow_any_full_charge_cycle=True,
    )
    draw0 = np.asarray(inferred["sampling_coordinates_11d"], dtype=np.float64)
    rejection_report = dict(inferred["rejection_report"])

    cand_spec = _load_json(spec_7d_path)
    seven_d = tuple(float(v) for v in cand_spec["theta_log10"])
    seven_d_role = str(cand_spec["candidate_role"])
    effective_cfg = dict(sim_cfg)
    effective_cfg["interval_pilot"] = {
        **dict(sim_cfg.get("interval_pilot", {})),
        "cell_id": cell_id,
        "start_rpt_cycle": start_rpt,
        "end_rpt_cycle": target_rpt,
        "seven_d_log10": list(seven_d),
        "candidate_role": seven_d_role,
        "protocol_history": str(entry["protocol_history"]),
        "protocol_code": str(entry["protocol_code"]),
    }
    data_dir = data_root().resolve()
    res_dir = results_root().resolve()
    hidden = _hidden_inputs(effective_cfg, data_dir=data_dir, results_dir=res_dir)
    base_cand = _interval_candidate(effective_cfg, hidden, seven_d, seven_d_role=seven_d_role)
    solver_cfg = hidden["solver_config"]
    domain = hidden["domain"]
    source_lsei = float(base_cand.parameter_values["Initial SEI thickness [m]"])
    fraction = float(ckpt.boundary.accessible_fraction)

    condition = EndpointRPTCondition(observation_qv=measured_qv, native_context=context)
    candidate = build_endpoint_sbi_candidate(0, tuple(float(v) for v in draw0), prior_config=prior_cfg)
    q_obs_ah = float(measured_qv[-1, 0]) * 3.5

    result: dict[str, Any] = {
        "slug": entry["slug"],
        "cell_id": cell_id,
        "group": entry["group"],
        "protocol_source": entry["protocol_source"],
        "protocol_code": entry["protocol_code"],
        "protocol_history": entry["protocol_history"],
        "start_rpt_cycle": start_rpt,
        "target_rpt_cycle": target_rpt,
        "model_dir": str(model_dir),
        "draw_seed": int(draw_seed),
        "draw_index": 0,
        "q_obs_ah": q_obs_ah,
        "draw_0_coordinates": [float(v) for v in candidate.sampling_coordinates_11d],
        "bounded_sampling": rejection_report,
        "inference_api": "infer_endpoint_conditional_11d",
        "inference_summary_role": inferred.get("summary_role"),
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    try:
        endpoint_cand = build_endpoint_fixed_parameter_candidate(
            source_parameter_values=base_cand.parameter_values,
            sampling_parameter_names=tuple(candidate.physical_parameters_by_name),
            physical_parameters_by_name=dict(candidate.physical_parameters_by_name),
            seven_d_log10_values=seven_d,
            seven_d_role=seven_d_role,
            sei_reference_thickness_m=source_lsei,
        )
        with corrected_spatial_averages():
            forward = JouleMj1WettedDomainForward(
                full_parameter_values=endpoint_cand.parameter_values,
                log10_7d_parameters=seven_d,
                solver=hidden["solver_factory"](),
                handoff=ckpt.pending_handoff,
                amount_tolerance_mol=float(domain["amount_tolerance_mol"]),
                volume_tolerance_m3=float(domain["volume_tolerance_m3"]),
                max_step_duration=solver_cfg["max_step_duration"],
                var_pts=solver_cfg["var_pts"],
                positive_current_candidate=True,
                material_volume_porosity_candidate=True,
                negative_jtot_atol_a_m2=1e-10,
                negative_jtot_atol_allow_cv=True,
            )
        req = build_endpoint_state_mapping_request(
            condition, candidate.sampling_coordinates_11d, prior_config=prior_cfg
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
            rpt_cycle=target_rpt,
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
                max_step_duration=solver_cfg["max_step_duration"],
                var_pts=solver_cfg["var_pts"],
                mechanical_lam_increment_mol=ckpt.mechanical_lam_increment_mol,
                positive_current_candidate=True,
                material_volume_porosity_candidate=True,
                negative_jtot_atol_a_m2=1e-10,
            )
        if res.get("status") != "completed":
            raise EndpointForwardFailure(str(res.get("failure_message", "non-completed status")))
        obs, _ = _encode_model_observation(res["step_results"], prior_cfg)
        q_reload_ah = float(obs[-1, 0]) * 3.5
        capacity_error = capacity_error_ah(q_reload_ah, q_obs_ah)
        if capacity_error is None:
            raise EndpointForwardFailure("non-finite reload or reference capacity")
        cap_diff_ah = float(capacity_error)
        abs_err_ah = float(abs(capacity_error))
        qv_rmse = float(np.sqrt(np.mean((obs - measured_qv) ** 2)))
        v_rmse_mv = float(np.sqrt(np.mean(((obs[:, 1] - measured_qv[:, 1]) * 1.7) ** 2)) * 1000.0)
        q_rmse_ah = float(np.sqrt(np.mean(((obs[:, 0] - measured_qv[:, 0]) * 3.5) ** 2)))
        result.update(
            status="completed",
            q_reload_ah=q_reload_ah,
            capacity_diff_ah=cap_diff_ah,
            abs_capacity_err_ah=abs_err_ah,
            pass_5mah=_passes_reload_capacity_tolerance(q_reload_ah, q_obs_ah),
            capacity_tolerance_ah=RELOAD_CAPACITY_TOLERANCE_AH,
            capacity_acceptance_rule="abs_capacity_err_ah < 0.005",
            qv_rmse_normalized=qv_rmse,
            voltage_rmse_mv=v_rmse_mv,
            capacity_curve_rmse_ah=q_rmse_ah,
            corrected_state=_corrected_state_diagnostics(corrected),
            elapsed_s=time.perf_counter() - started,
        )
    except EndpointStateProjectionInfeasible as exc:
        result.update(
            status="state_mapping_failed",
            pass_5mah=False,
            error=str(exc),
            elapsed_s=time.perf_counter() - started,
        )
    except EndpointForwardFailure as exc:
        result.update(
            status="forward_failed",
            pass_5mah=False,
            error=str(exc),
            elapsed_s=time.perf_counter() - started,
        )

    _publish_json(out_file, result)
    return result


def aggregate_eval_results(*, eval_manifest: Mapping[str, Any], output_dir: Path) -> dict[str, Any]:
    rows = []
    missing = []
    for entry in eval_manifest["endpoints"]:
        p = output_dir / f"{entry['slug']}.json"
        if not p.is_file():
            missing.append(entry["slug"])
            rows.append(
                {
                    "slug": str(entry["slug"]),
                    "cell_id": entry.get("cell_id"),
                    "group": entry.get("group"),
                    "protocol_source": entry.get("protocol_source"),
                    "target_rpt_cycle": entry.get("target_rpt_cycle"),
                    "status": "missing",
                    "missing_result": True,
                    "parameter_truth_available": False,
                    "verdict_emitted": False,
                }
            )
            continue
        rows.append(_load_json(p))
    completed = [r for r in rows if r.get("status") == "completed"]
    passed = [
        r
        for r in completed
        if _row_reload_pass(r)
    ]

    def _subset_summary(sub: list[dict[str, Any]]) -> dict[str, Any]:
        sub_comp = [r for r in sub if r.get("status") == "completed"]
        sub_pass = [
            r
            for r in sub_comp
            if _row_reload_pass(r)
        ]
        errs_mah = [float(r["abs_capacity_err_ah"]) * 1000.0 for r in sub_comp]
        v_rmses = [float(r["voltage_rmse_mv"]) for r in sub_comp]
        return {
            "total": len(sub),
            "completed": len(sub_comp),
            "passed_5mah": len(sub_pass),
            "pass_rate": float(len(sub_pass) / len(sub)) if sub else 0.0,
            "abs_err_mah_median": float(np.median(errs_mah)) if errs_mah else None,
            "abs_err_mah_max": float(np.max(errs_mah)) if errs_mah else None,
            "voltage_rmse_mv_median": float(np.median(v_rmses)) if v_rmses else None,
            "voltage_rmse_mv_max": float(np.max(v_rmses)) if v_rmses else None,
        }

    by_source = {
        src: _subset_summary([r for r in rows if r.get("protocol_source") == src])
        for src in sorted({str(r.get("protocol_source")) for r in rows if r.get("protocol_source") is not None})
    }
    by_rpt = {
        str(rpt): _subset_summary([r for r in rows if r.get("target_rpt_cycle") == rpt])
        for rpt in sorted({int(r["target_rpt_cycle"]) for r in rows if r.get("target_rpt_cycle") is not None})
    }
    summary = {
        "schema_version": 1,
        "capacity_tolerance_ah": RELOAD_CAPACITY_TOLERANCE_AH,
        "capacity_acceptance_rule": "abs_capacity_err_ah < 0.005",
        "status": "complete" if not missing else "incomplete",
        "missing_endpoints": missing,
        "overall": _subset_summary(rows),
        "by_protocol_source": by_source,
        "by_rpt_cycle": by_rpt,
        "endpoints": rows,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    _publish_json(output_dir / "aggregate_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run-one")
    p_run.add_argument("--model-dir", type=Path, required=True)
    p_run.add_argument("--eval-manifest", type=Path, required=True)
    p_run.add_argument("--index", type=int, required=True)
    p_run.add_argument("--output-dir", type=Path, required=True)
    p_run.add_argument("--draw-seed", type=int, default=0)
    p_run.add_argument(
        "--validation-summary",
        type=Path,
        default=None,
        help="Required for official test replay. Must be a complete strict 33/33 summary for this model.",
    )

    p_agg = sub.add_parser("aggregate")
    p_agg.add_argument("--eval-manifest", type=Path, required=True)
    p_agg.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    manifest = _load_json(_rooted(args.eval_manifest))
    out_dir = _rooted(args.output_dir)

    if args.cmd == "run-one":
        entry = manifest["endpoints"][int(args.index)]
        model_dir = _rooted(args.model_dir)
        _enforce_holdout_replay_gate(
            manifest["endpoints"],
            validation_summary_path=None if args.validation_summary is None else _rooted(args.validation_summary),
            model_dir=model_dir,
        )
        res = evaluate_pure_draw0_endpoint(
            model_dir=model_dir,
            entry=entry,
            output_dir=out_dir,
            draw_seed=int(args.draw_seed),
        )
        print(json.dumps({
            "slug": res["slug"],
            "status": res["status"],
            "abs_capacity_err_mah": (
                None if res.get("abs_capacity_err_ah") is None else round(res["abs_capacity_err_ah"] * 1000.0, 3)
            ),
            "pass_5mah": res.get("pass_5mah"),
            "voltage_rmse_mv": res.get("voltage_rmse_mv"),
        }, indent=2))
    else:
        agg = aggregate_eval_results(eval_manifest=manifest, output_dir=out_dir)
        print(json.dumps({k: agg[k] for k in ("status", "missing_endpoints", "overall", "by_protocol_source", "by_rpt_cycle")}, indent=2))


if __name__ == "__main__":
    main()
