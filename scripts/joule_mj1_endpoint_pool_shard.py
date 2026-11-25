"""Sharded Phase 2 endpoint dataset generator & merger for legal p_phys_ocv_mixture pools."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any, Mapping, Sequence

import numpy as np

from data_processing.mj1_raw_qv import load_config as load_prior_config, validate_output_root
from identification_11d.endpoint_dataset import (
    DEFAULT_VALIDATION_FRACTION,
    EndpointSbiDataset,
    EndpointSbiProgressLedger,
    _hidden_inputs,
    _interval_candidate,
    _validate_endpoint_checkpoint_context,
    _validate_endpoint_checkpoint_metadata,
    build_endpoint_sbi_candidate,
    build_endpoint_sbi_dataset,
    load_endpoint_sbi_dataset,
    sample_p_phys_ocv_mixture,
    sample_p_phys_stoich_mixture,
    save_endpoint_sbi_dataset,
)
from identification_11d.endpoint_runner import run_endpoint_rpt200_0p1c_batch
from identification_11d.endpoint_sbi import EndpointRPTCondition
from identification_7d.fixed_parameters import build_endpoint_fixed_parameter_candidate
from mscc_simulation.endpoint_state import NativeEndpointContext, load_endpoint_checkpoint
from mscc_simulation.spatial_average import corrected_spatial_averages
from mscc_simulation.wetted_domain_forward import JouleMj1WettedDomainForward
from project_paths import PROJECT_ROOT, data_root, results_root


DEFAULT_MIXTURE_TIERS: tuple[tuple[float | None, float], ...] = (
    (None, 0.20),
    (4.14, 0.30),
    (4.175, 0.50),
)


def _rooted(path: str | Path) -> Path:
    p = Path(path).expanduser()
    return p.resolve() if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected a JSON object at {path}")
    return dict(payload)


def _publish_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.pending")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _tiers_from_entry(manifest: Mapping[str, Any], entry: Mapping[str, Any]) -> tuple[tuple[float | None, float], ...]:
    raw = entry.get("mixture_tiers", manifest.get("mixture_tiers"))
    if raw is None:
        return DEFAULT_MIXTURE_TIERS
    return tuple((None if item[0] is None else float(item[0]), float(item[1])) for item in raw)


def _shard_slice(total_count: int, shard_index: int, num_shards: int) -> tuple[int, int]:
    if num_shards < 1 or not (0 <= shard_index < num_shards):
        raise ValueError(f"invalid shard_index={shard_index} for num_shards={num_shards}")
    base, rem = divmod(int(total_count), int(num_shards))
    start = shard_index * base + min(shard_index, rem)
    stop = start + base + (1 if shard_index < rem else 0)
    return start, stop


def _effective_candidate_spec(entry: Mapping[str, Any], raw_spec: Mapping[str, Any]) -> dict[str, Any]:
    spec = dict(raw_spec)
    if entry.get("protocol_source") == "mscc":
        spec["protocol_code"] = str(entry["protocol_code"])
        spec["protocol_history"] = str(entry["protocol_history"])
    return spec


DEFAULT_STOICH_TIERS: tuple[dict[str, Any], ...] = (
    {"ocv_floor_v": 4.145, "qn_bounds_ah": [2.85, 3.65], "qp_bounds_ah": [2.80, 3.60], "weight": 0.35},
    {"ocv_floor_v": 4.155, "qn_bounds_ah": [3.08, 3.46], "qp_bounds_ah": [3.04, 3.48], "weight": 0.65},
)


def _sampling_mode_and_tiers(
    manifest: Mapping[str, Any], entry: Mapping[str, Any]
) -> tuple[str, Any]:
    mode = str(entry.get("sampling_mode", manifest.get("sampling_mode", "p_phys_ocv_mixture")))
    if mode == "p_phys_ocv_mixture":
        return mode, _tiers_from_entry(manifest, entry)
    if mode == "p_phys_stoich_mixture":
        raw = entry.get("stoich_tiers", manifest.get("stoich_tiers"))
        return mode, (DEFAULT_STOICH_TIERS if raw is None else tuple(dict(item) for item in raw))
    raise ValueError(f"unsupported sampling_mode: {mode!r}")


def generate_mixture_candidates(
    *,
    prior_config: Mapping[str, Any],
    candidate_count: int,
    prior_seed: int,
    tiers: Sequence[Any],
    sampling_mode: str = "p_phys_ocv_mixture",
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    if sampling_mode == "p_phys_ocv_mixture":
        sampled, comp_ids, report = sample_p_phys_ocv_mixture(
            prior_config, int(candidate_count), seed=int(prior_seed), tiers=tiers
        )
    elif sampling_mode == "p_phys_stoich_mixture":
        sampled, comp_ids, report = sample_p_phys_stoich_mixture(
            prior_config, int(candidate_count), seed=int(prior_seed), tiers=tiers
        )
    else:
        raise ValueError(f"unsupported sampling_mode: {sampling_mode!r}")
    candidates = tuple(
        build_endpoint_sbi_candidate(
            idx,
            tuple(float(v) for v in row),
            prior_config=prior_config,
            proposal_component_id=int(comp_ids[idx]),
        )
        for idx, row in enumerate(sampled)
    )
    return candidates, report


def run_endpoint_shard(
    *,
    manifest: Mapping[str, Any],
    entry: Mapping[str, Any],
    shard_index: int,
    num_shards: int,
    shard_output_dir: Path,
    use_ledger: bool = False,
    recover_crash: bool = False,
) -> dict[str, Any]:
    """Execute one shard slice [start:stop] using 1 CPU thread per P2D solve."""
    if (shard_output_dir / "shard_done.json").is_file():
        raise FileExistsError(f"refusing existing shard output: {shard_output_dir}")
    shard_dataset_dir = shard_output_dir / "dataset"
    if shard_dataset_dir.exists():
        raise FileExistsError(f"refusing existing shard dataset: {shard_dataset_dir}")

    prior_cfg = load_prior_config(_rooted(manifest.get("prior_config_path", "configs/sbi_0p1c_prior.json")))
    sim_cfg = _load_json(_rooted(manifest.get("simulation_config_path", "configs/mscc_simulation.json")))
    data_dir = data_root().resolve()
    res_dir = results_root().resolve()

    cell_id = int(entry["cell_id"])
    start_rpt = int(entry["start_rpt_cycle"])
    target_rpt = int(entry["target_rpt_cycle"])
    candidate_count = int(entry["candidate_count"])
    prior_seed = int(entry["prior_seed"])
    sampling_mode, tiers = _sampling_mode_and_tiers(manifest, entry)
    start_idx, stop_idx = _shard_slice(candidate_count, shard_index, num_shards)
    if stop_idx <= start_idx:
        raise ValueError(f"empty shard slice [{start_idx}:{stop_idx}]")

    all_candidates, prior_report = generate_mixture_candidates(
        prior_config=prior_cfg,
        candidate_count=candidate_count,
        prior_seed=prior_seed,
        tiers=tiers,
        sampling_mode=sampling_mode,
    )
    shard_candidates = all_candidates[start_idx:stop_idx]

    ckpt_path = _rooted(entry["checkpoint_path"])
    ckpt_meta = _validate_endpoint_checkpoint_metadata(
        ckpt_path, expected_cell_id=cell_id, expected_rpt_cycle=target_rpt
    )
    ckpt = load_endpoint_checkpoint(ckpt_path)
    context = NativeEndpointContext.from_rpt_checkpoint(ckpt)
    _validate_endpoint_checkpoint_context(context, ckpt_meta)

    obs_qv_path = _rooted(
        entry.get(
            "observation_qv_path",
            data_dir / "LG_MJ1" / "observations" / f"cell_{cell_id}" / f"rpt_{target_rpt}" / "observation_qv.npy",
        )
    )
    observed = np.asarray(np.load(obs_qv_path, allow_pickle=False), dtype=np.float32)
    condition = EndpointRPTCondition(observation_qv=observed, native_context=context)

    spec_7d_raw = _load_json(_rooted(entry["source_7d_spec_path"]))
    seven_d = tuple(float(v) for v in spec_7d_raw["theta_log10"])
    seven_d_role = str(spec_7d_raw["candidate_role"])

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
    hidden = _hidden_inputs(effective_cfg, data_dir=data_dir, results_dir=res_dir)
    base_cand = _interval_candidate(effective_cfg, hidden, seven_d, seven_d_role=seven_d_role)
    solver_cfg = hidden["solver_config"]
    domain = hidden["domain"]
    source_lsei = float(base_cand.parameter_values["Initial SEI thickness [m]"])
    fraction = float(ckpt.boundary.accessible_fraction)

    def forward_factory(cand):
        ep_cand = build_endpoint_fixed_parameter_candidate(
            source_parameter_values=base_cand.parameter_values,
            sampling_parameter_names=tuple(cand.physical_parameters_by_name),
            physical_parameters_by_name=dict(cand.physical_parameters_by_name),
            seven_d_log10_values=seven_d,
            seven_d_role=seven_d_role,
            sei_reference_thickness_m=source_lsei,
        )
        with corrected_spatial_averages():
            return JouleMj1WettedDomainForward(
                full_parameter_values=ep_cand.parameter_values,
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

    def runner(req):
        with corrected_spatial_averages():
            return run_endpoint_rpt200_0p1c_batch(
                req,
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

    ledger: EndpointSbiProgressLedger | None = None
    if use_ledger or recover_crash:
        shard_output_dir.mkdir(parents=True, exist_ok=True)
        if recover_crash:
            ledger = EndpointSbiProgressLedger.open_for_crash_recovery(shard_dataset_dir)
        else:
            ledger = EndpointSbiProgressLedger(shard_dataset_dir)
            ledger.record_context({
                "slug": entry["slug"],
                "shard_index": int(shard_index),
                "num_shards": int(num_shards),
                "candidate_range": [start_idx, stop_idx],
            })

    try:
        dataset = build_endpoint_sbi_dataset(
            condition,
            shard_candidates,
            prior_config=prior_cfg,
            forward_factory=forward_factory,
            runner=runner,
            accessible_fraction=fraction,
            seven_d_role=seven_d_role,
            rpt_cycle=target_rpt,
            validation_fraction=DEFAULT_VALIDATION_FRACTION,
            split_seed=prior_seed,
            progress_ledger=ledger,
        )
        shard_output_dir.mkdir(parents=True, exist_ok=True)
        save_endpoint_sbi_dataset(dataset, shard_dataset_dir)
        if ledger is not None:
            _publish_json(
                shard_dataset_dir / "smoke_summary.json",
                {
                    "status": "completed",
                    "candidate_count_requested": len(shard_candidates),
                    "candidate_count_generated": len(shard_candidates),
                    "success_count": int(dataset.success_count),
                    "attempts": [
                        {"candidate_id": int(a["candidate_id"]), "status": str(a.get("status"))}
                        for a in dataset.attempts
                    ],
                },
            )
            ledger.publish_verified(expected_candidate_count=len(shard_candidates))
    except BaseException as exc:
        if ledger is not None:
            ledger.record_failure(
                exc,
                traceback_text=traceback.format_exc(),
                attempts=getattr(exc, "attempts", ()),
            )
        raise
    finally:
        if ledger is not None:
            ledger.close()

    done_payload = {
        "status": "completed",
        "slug": entry["slug"],
        "shard_index": int(shard_index),
        "num_shards": int(num_shards),
        "candidate_range": [start_idx, stop_idx],
        "completed_count": int(dataset.success_count),
        "attempt_count": len(dataset.attempts),
        "prior_report": prior_report,
    }
    _publish_json(shard_output_dir / "shard_done.json", done_payload)
    return done_payload


def merge_endpoint_shards(
    *,
    manifest: Mapping[str, Any],
    entry: Mapping[str, Any],
    num_shards: int,
    shards_root: Path,
    pools_root: Path,
) -> dict[str, Any]:
    """Merge completed shard datasets atomically into one published pool directory."""
    pool_dir = validate_output_root(pools_root / entry["pool_subdir"])
    if pool_dir.exists():
        raise FileExistsError(f"refusing to overwrite published pool: {pool_dir}")

    prior_cfg = load_prior_config(_rooted(manifest.get("prior_config_path", "configs/sbi_0p1c_prior.json")))
    candidate_count = int(entry["candidate_count"])
    prior_seed = int(entry["prior_seed"])
    sampling_mode, tiers = _sampling_mode_and_tiers(manifest, entry)
    _, prior_report = generate_mixture_candidates(
        prior_config=prior_cfg,
        candidate_count=candidate_count,
        prior_seed=prior_seed,
        tiers=tiers,
        sampling_mode=sampling_mode,
    )

    shard_datasets: list[EndpointSbiDataset] = []
    for k in range(int(num_shards)):
        shard_dir = shards_root / str(entry["slug"]) / f"shard_{k}"
        if not (shard_dir / "shard_done.json").is_file():
            raise FileNotFoundError(f"missing completed shard marker: {shard_dir / 'shard_done.json'}")
        shard_datasets.append(load_endpoint_sbi_dataset(shard_dir / "dataset"))

    ref_ds = shard_datasets[0]
    for ds in shard_datasets[1:]:
        if ds.native_condition != ref_ds.native_condition:
            raise ValueError("native_condition mismatch across shards")
        if not np.array_equal(ds.measured_condition_qv, ref_ds.measured_condition_qv):
            raise ValueError("measured_condition_qv mismatch across shards")
        if ds.parameter_names != ref_ds.parameter_names or ds.condition_feature_names != ref_ds.condition_feature_names:
            raise ValueError("parameter or condition schema mismatch across shards")

    all_attempts = sorted(
        (dict(item) for ds in shard_datasets for item in ds.attempts),
        key=lambda item: int(item["candidate_id"]),
    )
    attempt_ids = [int(item["candidate_id"]) for item in all_attempts]
    if attempt_ids != list(range(candidate_count)):
        raise ValueError(
            f"merged attempts do not cover 0..{candidate_count - 1}: count={len(attempt_ids)}"
        )

    cids = np.concatenate([ds.candidate_ids for ds in shard_datasets], axis=0)
    order = np.argsort(cids, kind="mergesort")
    cids = cids[order]
    theta = np.concatenate([ds.sampling_coordinates for ds in shard_datasets], axis=0)[order]
    phys = np.concatenate([ds.physical_parameters for ds in shard_datasets], axis=0)[order]
    obs = np.concatenate([ds.observations for ds in shard_datasets], axis=0)[order]
    cond_feat = np.concatenate([ds.condition_features for ds in shard_datasets], axis=0)[order]
    all_diags = [dict(diag) for ds in shard_datasets for diag in ds.diagnostics]
    diags = tuple(all_diags[int(i)] for i in order)

    perm = np.random.default_rng(prior_seed).permutation(cids)
    n_train = 9 * int(cids.size) // 10
    train_ids = np.asarray(perm[:n_train], dtype=np.int64)
    val_ids = np.asarray(perm[n_train:], dtype=np.int64)

    statuses = Counter(str(item.get("status")) for item in all_attempts)
    meta = dict(ref_ds.metadata)
    meta["candidate_count"] = int(candidate_count)
    meta["completed_count"] = int(cids.size)
    meta["forward_failed_count"] = int(statuses.get("forward_failed", 0))
    meta["state_mapping_failed_count"] = int(statuses.get("state_mapping_failed", 0))
    meta["configuration_error_count"] = int(statuses.get("configuration_error", 0))
    meta["split"] = {
        "validation_fraction": DEFAULT_VALIDATION_FRACTION,
        "split_seed": int(prior_seed),
        "train_count": int(train_ids.size),
        "validation_count": int(val_ids.size),
        "ready_for_training": 0 < int(train_ids.size) < int(cids.size),
    }

    merged = EndpointSbiDataset(
        candidate_ids=cids,
        sampling_coordinates=theta,
        physical_parameters=phys,
        parameter_names=ref_ds.parameter_names,
        observations=obs,
        condition_features=cond_feat,
        condition_feature_names=ref_ds.condition_feature_names,
        native_condition=ref_ds.native_condition,
        measured_condition_qv=ref_ds.measured_condition_qv,
        train_ids=train_ids,
        validation_ids=val_ids,
        attempts=tuple(all_attempts),
        diagnostics=diags,
        metadata=meta,
    )
    save_endpoint_sbi_dataset(merged, pool_dir)

    spec_7d_raw = _load_json(_rooted(entry["source_7d_spec_path"]))
    cand_spec = _effective_candidate_spec(entry, spec_7d_raw)
    smoke_attempts = [
        {
            "candidate_id": int(item["candidate_id"]),
            "status": str(item.get("status", "unknown")),
            **(
                {"proposal_component_id": int(item["proposal_component_id"])}
                if "proposal_component_id" in item
                else {}
            ),
        }
        for item in all_attempts
    ]
    smoke_summary = {
        "status": "completed",
        "sampling_mode": sampling_mode,
        "prior_seed": int(prior_seed),
        "candidate_count_requested": int(candidate_count),
        "candidate_count_generated": int(candidate_count),
        "success_count": int(merged.success_count),
        "train_count": int(merged.train_count),
        "validation_count": int(merged.validation_count),
        "attempts": smoke_attempts,
        "attempt_status_counts": dict(statuses),
        "metadata": dict(merged.metadata),
        "candidate_spec": cand_spec,
        "prior_report": prior_report,
        "checkpoint": str(_rooted(entry["checkpoint_path"])),
        "initialization_semantics": merged.metadata.get("initialization_semantics"),
    }
    _publish_json(pool_dir / "smoke_summary.json", smoke_summary)
    return {
        "slug": entry["slug"],
        "pool_dir": str(pool_dir),
        "success_count": int(merged.success_count),
        "attempt_count": int(candidate_count),
        "attempts": dict(statuses),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run-shard")
    p_run.add_argument("--manifest", type=Path, required=True)
    p_run.add_argument("--task-index", type=int, required=True)
    p_run.add_argument("--shards-root", type=Path, required=True)
    p_run.add_argument("--use-ledger", action="store_true")
    p_run.add_argument("--recover-crash", action="store_true")
    p_run.add_argument("--crash-safe", action="store_true")
    p_run.add_argument("--max-crashes", type=int, default=16)
    p_run.add_argument("--candidate-timeout-s", type=float, default=None)

    p_merge = sub.add_parser("merge")
    p_merge.add_argument("--manifest", type=Path, required=True)
    p_merge.add_argument("--shards-root", type=Path, required=True)
    p_merge.add_argument("--pools-root", type=Path, required=True)
    p_merge.add_argument("--endpoint-index", type=int, default=None)

    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    manifest = _load_json(_rooted(args.manifest))
    endpoints = manifest["endpoints"]
    num_shards = int(manifest["num_shards"])

    if args.cmd == "run-shard":
        ep_idx, shard_idx = divmod(int(args.task_index), num_shards)
        entry = endpoints[ep_idx]
        shard_out = _rooted(args.shards_root) / str(entry["slug"]) / f"shard_{shard_idx}"
        if args.crash_safe:
            progress_dir = shard_out / "dataset.progress"
            max_attempts = int(args.max_crashes) + 1
            for attempt in range(max_attempts):
                if (shard_out / "shard_done.json").is_file():
                    return
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "run-shard",
                    "--manifest",
                    str(args.manifest),
                    "--task-index",
                    str(args.task_index),
                    "--shards-root",
                    str(args.shards_root),
                    "--use-ledger",
                ]
                if attempt > 0 or (progress_dir / "attempts.jsonl").is_file():
                    cmd.append("--recover-crash")
                timeout_s = args.candidate_timeout_s
                if timeout_s is None:
                    proc = subprocess.run(cmd)
                    rc = proc.returncode
                else:
                    child = subprocess.Popen(cmd)
                    attempts_file = progress_dir / "attempts.jsonl"
                    last_activity = time.monotonic()
                    last_mtime = attempts_file.stat().st_mtime if attempts_file.is_file() else 0.0
                    timed_out = False
                    while True:
                        try:
                            rc = child.wait(timeout=5.0)
                            break
                        except subprocess.TimeoutExpired:
                            now_m = time.monotonic()
                            cur_mtime = attempts_file.stat().st_mtime if attempts_file.is_file() else 0.0
                            if cur_mtime > last_mtime:
                                last_mtime = cur_mtime
                                last_activity = now_m
                            elif (now_m - last_activity) > float(timeout_s):
                                timed_out = True
                                child.kill()
                                rc = child.wait()
                                break
                    if timed_out:
                        print(
                            f"[crash-safe] candidate watchdog timeout ({timeout_s}s) on {entry['slug']} shard_{shard_idx}",
                            file=sys.stderr,
                            flush=True,
                        )
                if rc == 0 and (shard_out / "shard_done.json").is_file():
                    return
                # Only recover from abrupt native signal/segfault where ledger has unclosed start & no failure_report
                abrupt = (
                    (progress_dir / "attempts.jsonl").is_file()
                    and not (progress_dir / "failure_report.json").is_file()
                    and rc != 0
                )
                if not abrupt:
                    raise SystemExit(rc or 1)
                print(
                    f"[crash-safe] abrupt worker exit rc={rc} on {entry['slug']} "
                    f"shard_{shard_idx}; marking crashed candidate forward_failed and continuing ({attempt + 1}/{max_attempts})",
                    file=sys.stderr,
                    flush=True,
                )
            raise SystemExit(1)

        res = run_endpoint_shard(
            manifest=manifest,
            entry=entry,
            shard_index=shard_idx,
            num_shards=num_shards,
            shard_output_dir=shard_out,
            use_ledger=bool(args.use_ledger),
            recover_crash=bool(args.recover_crash),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        shards_root = _rooted(args.shards_root)
        pools_root = _rooted(args.pools_root)
        indices = range(len(endpoints)) if args.endpoint_index is None else [int(args.endpoint_index)]
        results = [
            merge_endpoint_shards(
                manifest=manifest,
                entry=endpoints[i],
                num_shards=num_shards,
                shards_root=shards_root,
                pools_root=pools_root,
            )
            for i in indices
        ]
        print(json.dumps({"merged_count": len(results), "results": results}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
