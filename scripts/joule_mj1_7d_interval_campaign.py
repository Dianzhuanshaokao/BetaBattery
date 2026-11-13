"""Plan, run and collect independent 7D candidates for adjacent Joule RPT intervals."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import traceback
from typing import Any

import numpy as np

from project_paths import PROJECT_ROOT, data_root, lab_root, results_root
from calibration.joule_mj1_7d_interval_dataset import (
    build_interval_index,
    collect_interval_candidates,
    write_interval_index,
)


def _load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _publish_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(pending, path)


def _write_npz(path: Path, arrays: dict[str, np.ndarray], *, overwrite: bool = False) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to replace existing task table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending")
    with pending.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(pending, path)


def _slurm_array_task_limit() -> int:
    """Read live Slurm array limits for chunking large task lists."""
    result = subprocess.run(
        ["scontrol", "show", "config"], check=True, capture_output=True, text=True,
    )
    match = re.search(r"(?m)^\s*MaxArraySize\s*=\s*(\d+)\s*$", result.stdout)
    if match is None:
        raise RuntimeError("scontrol show config did not report MaxArraySize")
    limit = int(match.group(1))
    scheduler = re.search(r"(?m)^\s*SchedulerParameters\s*=\s*(.*)$", result.stdout)
    if scheduler and scheduler.group(1) != "(null)":
        max_tasks = re.search(r"(?:^|,)max_array_tasks=(\d+)(?:,|$)", scheduler.group(1))
        if max_tasks:
            limit = min(limit, int(max_tasks.group(1)))
    if limit < 1:
        raise RuntimeError(f"Slurm reported an unusable array task limit: {limit}")
    return limit


def _array_chunks(task_count: int, *, max_array_tasks: int, max_concurrent: int) -> list[dict[str, Any]]:
    if task_count < 0 or max_array_tasks < 1 or max_concurrent < 1:
        raise ValueError("task count and array limits must be nonnegative/positive")
    chunks = []
    offset = 0
    while offset < task_count:
        count = min(max_array_tasks, task_count - offset)
        chunks.append({
            "task_offset": offset,
            "task_count": count,
            "array_expression": f"0-{count - 1}%{max_concurrent}",
        })
        offset += count
    return chunks


def _findmnt(path: Path) -> tuple[str, str, str] | None:
    result = subprocess.run(
        ["findmnt", "-n", "-o", "TARGET,SOURCE,FSTYPE", "-T", str(path)],
        check=True, capture_output=True, text=True,
    )
    fields = result.stdout.strip().split()
    return tuple(fields[:3]) if len(fields) >= 3 else None


def _write_probe(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    probe = directory / f".write_probe_{os.getpid()}.tmp"
    try:
        with probe.open("wb") as handle:
            handle.write(b"interval campaign storage probe\n")
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        probe.unlink(missing_ok=True)


def _choose_candidate_root(
    *, output_dir: Path, results_root_path: Path, lab_root_path: Path | None,
    required_free_bytes: int, explicit_root: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Prefer shared lab storage when mounted and healthy; otherwise use results."""
    output_dir = output_dir.expanduser().resolve()
    results_root_path = results_root_path.expanduser().resolve()
    fallback_root = output_dir / "candidates"
    if explicit_root:
        return explicit_root.resolve(), {
            "storage_root": "explicit",
            "warning": None,
        }
    if not lab_root_path:
        fallback_root.mkdir(parents=True, exist_ok=True)
        _write_probe(fallback_root)
        usage = shutil.disk_usage(fallback_root)
        return fallback_root.resolve(), {
            "storage_root": "results",
            "mount": None,
            "free_bytes_at_preflight": usage.free,
            "required_free_bytes": required_free_bytes,
            "warning": None,
        }
    lab_root_path = lab_root_path.expanduser().resolve()
    preferred_root = (
        lab_root_path / "7D" / "interval_campaign" / output_dir.name / "candidates"
    )
    warning = None
    try:
        mount = _findmnt(lab_root_path)
        if (mount is None or mount[0] == "/") and preferred_root.is_relative_to(lab_root_path):
            raise OSError(f"{lab_root_path} resolves to the node root filesystem")
        usage = shutil.disk_usage(lab_root_path)
        if usage.free < required_free_bytes:
            raise OSError(
                f"preferred storage has {usage.free} free bytes; {required_free_bytes} are required"
            )
        preferred_root.mkdir(parents=True, exist_ok=True)
        _write_probe(preferred_root)
        return preferred_root.resolve(), {
            "storage_root": "lab",
            "mount": {"target": mount[0], "source": mount[1], "filesystem": mount[2]} if mount else None,
            "free_bytes_at_preflight": usage.free,
            "required_free_bytes": required_free_bytes,
            "warning": None,
        }
    except (OSError, subprocess.CalledProcessError) as exc:
        warning = f"lab storage unavailable for this run; using results: {type(exc).__name__}: {exc}"
        results_root_path.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(results_root_path)
        if usage.free < required_free_bytes:
            raise OSError(
                f"results fallback has {usage.free} free bytes; {required_free_bytes} are required"
            ) from exc
        _write_probe(results_root_path)
        fallback_root.mkdir(parents=True, exist_ok=True)
        _write_probe(fallback_root)
        print(f"WARNING: {warning}", flush=True)
        return fallback_root.resolve(), {
            "storage_root": "results",
            "mount": None,
            "free_bytes_at_preflight": usage.free,
            "required_free_bytes": required_free_bytes,
            "warning": warning,
        }


def _write_dataset(path: Path, arrays: dict[str, np.ndarray], *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"dataset already exists: {path}; pass --overwrite to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending")
    with pending.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(pending, path)


def _ensure_campaign_readme(output_dir: Path) -> None:
    readme = output_dir / "README.md"
    if not readme.exists():
        readme.write_text(
            "# Joule MJ1 7D interval campaign\n\n"
            "`interval_index.json` is the authoritative 81-cell/4-interval index and dataset manifest. "
            "Candidate run directories retain per-candidate forward evidence. `dataset.npz` contains "
            "only completed candidates with finite 7D labels and all endpoint features; candidate "
            "residuals do not filter training rows. The source data and historical results are read-only.\n",
            encoding="utf-8",
        )


def _ensure_candidate_root_readme(candidate_root: Path) -> None:
    readme = candidate_root / "README.md"
    if not readme.exists():
        candidate_root.mkdir(parents=True, exist_ok=True)
        readme.write_text(
            "# Independent 7D interval candidates\n\n"
            "Each child directory stores one independent cell/RPT candidate and its forward "
            "evidence. Candidate IDs are stable task identifiers from the plan. Failed "
            "runs and incomplete features remain recorded; runs are not replaced or filtered by fit residual.\n",
            encoding="utf-8",
        )


def create_catalog(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "interval_index.json"
    if index_path.exists():
        raise FileExistsError(f"interval index already exists: {index_path}")
    index = build_interval_index(
        data_root=args.data_root,
        results_root=args.results_root,
        split_config_path=args.split_config,
        records_path=args.records,
        posterior_summary_path=args.posterior_summary,
        cells=args.cells,
    )
    write_interval_index(index_path, index)
    _ensure_campaign_readme(output_dir)
    print(json.dumps({
        "interval_index": str(index_path),
        "expected_intervals": len(index["expected_keys"]),
        "ready_intervals": sum(row["status"] == "ready" for row in index["intervals"]),
        "excluded_intervals": sum(row["status"] != "ready" for row in index["intervals"]),
        "feature_dimension": index["feature_dimension"],
    }, ensure_ascii=False))
    return 0


def plan_candidates(args: argparse.Namespace) -> int:
    """Sample one fixed prior table in global task order and record array chunks."""
    import torch

    from calibration.joule_mj1_7d_prior import JouleMj1SevenDPrior

    index_path = args.index.expanduser().resolve()
    index = _load_json(index_path)
    config = _load_json(args.config)
    campaign_config = config["interval_campaign"]
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_json_path = output_dir / "candidate_plan.json"
    plan_npz_path = output_dir / "candidate_plan.npz"
    if plan_json_path.exists() or plan_npz_path.exists():
        raise FileExistsError(f"candidate plan already exists in {output_dir}")

    ready_intervals = sorted(
        (row for row in index["intervals"] if row["status"] == "ready"),
        key=lambda row: (int(row["cell_id"]), int(row["start_rpt_cycle"])),
    )
    if not ready_intervals:
        raise ValueError("the interval index contains no ready intervals")
    per_interval = int(
        args.candidates_per_interval
        if args.candidates_per_interval is not None
        else campaign_config["candidate_count_per_ready_interval"]
    )
    if per_interval < 1:
        raise ValueError("candidates_per_interval must be positive")
    seed = int(args.seed if args.seed is not None else campaign_config["seed"])
    total = len(ready_intervals) * per_interval
    generator = torch.Generator(device="cpu").manual_seed(seed)
    prior = JouleMj1SevenDPrior(generator=generator)
    theta = prior.sample((total,)).cpu().numpy().astype(np.float64, copy=False)

    task_ids = np.arange(total, dtype=np.int32)
    cell_ids = np.empty(total, dtype=np.int16)
    starts = np.empty(total, dtype=np.int16)
    ends = np.empty(total, dtype=np.int16)
    splits = np.empty(total, dtype="U12")
    protocol_codes = np.empty(total, dtype="U1")
    protocol_histories = np.empty(total, dtype="U5")
    candidate_within_interval = np.empty(total, dtype=np.int16)
    seeds = np.full(total, seed, dtype=np.int64)
    protocol_parameters = np.empty((total, 9), dtype=np.float32)
    row = 0
    for interval in ready_intervals:
        for local_draw in range(per_interval):
            cell_ids[row] = int(interval["cell_id"])
            starts[row] = int(interval["start_rpt_cycle"])
            ends[row] = int(interval["end_rpt_cycle"])
            splits[row] = str(interval["split"])
            protocol_codes[row] = str(interval["protocol_code"])
            protocol_histories[row] = str(interval["protocol_history"])
            candidate_within_interval[row] = local_draw
            protocol_parameters[row] = np.asarray(interval["protocol"]["numeric_parameters"], dtype=np.float32)
            row += 1
    arrays = {
        "task_id": task_ids,
        "candidate_id": task_ids.copy(),
        "draw_index": task_ids.copy(),
        "cell_id": cell_ids,
        "start_rpt_cycle": starts,
        "end_rpt_cycle": ends,
        "split": splits,
        "protocol_code": protocol_codes,
        "protocol_history": protocol_histories,
        "candidate_within_interval": candidate_within_interval,
        "seed": seeds,
        "protocol_parameters": protocol_parameters,
        "theta_log10": theta,
    }

    representative_task_ids: dict[str, int] = {}
    for code in ("M", "D", "H"):
        eligible = np.flatnonzero((protocol_codes == code) & (splits == "development"))
        if eligible.size:
            representative_task_ids[code] = int(task_ids[int(eligible[0])])
    if set(representative_task_ids) != {"M", "D", "H"}:
        raise ValueError("development split must contain at least one ready M, D and H interval")
    representative_ids = set(representative_task_ids.values())
    pending_task_ids = [int(task_id) for task_id in task_ids if int(task_id) not in representative_ids]
    arrays["pending_task_ids"] = np.asarray(pending_task_ids, dtype=np.int32)

    max_array_tasks = int(args.max_array_tasks) if args.max_array_tasks else _slurm_array_task_limit()
    max_concurrent = int(
        args.max_concurrent
        if args.max_concurrent is not None
        else campaign_config["resource_scope"]["global_array_concurrency"]
    )
    chunks = _array_chunks(
        len(pending_task_ids), max_array_tasks=max_array_tasks, max_concurrent=max_concurrent,
    )
    counts_by_protocol = {
        code: int(np.count_nonzero(protocol_codes == code)) for code in ("M", "D", "H")
    }
    counts_by_split = {
        split_name: int(np.count_nonzero(splits == split_name))
        for split_name in ("development", "validation", "test")
    }
    baseline_mib = float(
        args.storage_baseline_mib
        if args.storage_baseline_mib is not None
        else campaign_config["storage_estimate"]["baseline_mib_per_candidate"]
    )
    validation_count = int(campaign_config["storage_estimate"]["validation_candidate_count"])
    validation_mib = float(campaign_config["storage_estimate"]["validation_baseline_mib_per_candidate"])
    reserve_bytes = int(float(campaign_config["storage_estimate"]["free_space_reserve_gib"]) * (1024 ** 3))
    projected_bytes = int((total * baseline_mib + validation_count * validation_mib) * (1024 ** 2))
    required_free_bytes = projected_bytes + reserve_bytes
    lab_root_raw = args.lab_root or lab_root()
    lab_root_path = lab_root_raw.expanduser().resolve() if lab_root_raw else None
    results_root_path = args.results_root.expanduser().resolve()
    candidate_root, storage = _choose_candidate_root(
        output_dir=output_dir,
        results_root_path=results_root_path,
        lab_root_path=lab_root_path,
        required_free_bytes=required_free_bytes,
        explicit_root=args.candidate_root.expanduser().resolve() if args.candidate_root else None,
    )
    _ensure_candidate_root_readme(candidate_root)
    _ensure_campaign_readme(output_dir)
    _write_npz(plan_npz_path, arrays, overwrite=False)
    plan = {
        "schema_version": 1,
        "purpose": "fixed 7D training-candidate plan for all ready adjacent RPT intervals",
        "interval_index": os.path.relpath(index_path, output_dir).replace(os.sep, "/"),
        "task_table": plan_npz_path.name,
        "task_count": total,
        "candidate_count_per_interval": per_interval,
        "ready_interval_count": len(ready_intervals),
        "expected_intervals": len(index["expected_keys"]),
        "excluded_interval_count": len(index["intervals"]) - len(ready_intervals),
        "candidate_role": "training_prior_draw",
        "candidate_source": "registered_li2025_7d_log10_triangular_prior",
        "proposal": "independent registered triangular marginals; one global task-order RNG stream",
        "seed": seed,
        "rng": "torch.Generator(cpu), one vectorized draw call, float64",
        "parameter_order": [spec.name for spec in prior.specs],
        "theta_coordinate_space": "registered_log10_coordinates",
        "control_is_iid_prior_draw": False,
        "failure_policy": "one attempt per task; solver and endpoint-feature failures do not refill or replace candidates",
        "collection_policy": "include every completed P2D candidate with finite 7D target and all endpoint features; no residual screening",
        "split_counts": counts_by_split,
        "protocol_counts": counts_by_protocol,
        "representative_task_ids_by_protocol": representative_task_ids,
        "array": {
            "max_array_tasks": max_array_tasks,
            "max_concurrent": max_concurrent,
            "pilot_tasks_run_separately": sorted(representative_ids),
            "pending_task_count": len(pending_task_ids),
            "chunks": chunks,
            "dependency_between_chunks": "afterok",
        },
        "endpoint_11d_summary": {
            "api": "calibration.joule_mj1_7d_interval_model.summarize_simulated_endpoint_11d",
            "num_samples": int(campaign_config["endpoint_11d_summary"]["samples"]),
            "seed_base": int(campaign_config["endpoint_11d_summary"]["seed_base"]),
            "seed_rule": f"{int(campaign_config['endpoint_11d_summary']['seed_base'])} + global task_id",
            "device": campaign_config["endpoint_11d_summary"]["device"],
            "failure_policy": "feature failure only; completed P2D trajectory is retained and never rerun",
        },
        "resource_scope": {
            "partition": "CPUcompute",
            "cpus_per_task": 4,
            "array_concurrency_limit": max_concurrent,
            "memory_request": "omitted; live Slurm reports CR_CORE, no memory accounting",
            "time_limit": "48:00:00",
        },
        "candidate_root": str(candidate_root),
        "storage": {
            **storage,
            "candidate_baseline_mib": baseline_mib,
            "validation_candidate_count": validation_count,
            "validation_baseline_mib": validation_mib,
            "projected_bytes_before_reserve": projected_bytes,
            "reserve_bytes": reserve_bytes,
        },
        "submission": {"submitted_task_ids": [], "jobs": []},
    }
    _publish_json(plan_json_path, plan)
    print(json.dumps({
        "plan": str(plan_json_path),
        "task_table": str(plan_npz_path),
        "tasks": total,
        "candidate_count_per_interval": per_interval,
        "ready_intervals": len(ready_intervals),
        "protocol_counts": counts_by_protocol,
        "pilot_task_ids": representative_task_ids,
        "pending_array_tasks": len(pending_task_ids),
        "array_chunks": chunks,
        "candidate_root": str(candidate_root),
        "storage": storage,
    }, ensure_ascii=False))
    return 0


def _find_interval(index: dict[str, Any], cell_id: int, start: int, end: int) -> dict[str, Any]:
    matches = [row for row in index["intervals"] if (
        int(row["cell_id"]) == cell_id
        and int(row["start_rpt_cycle"]) == start
        and int(row["end_rpt_cycle"]) == end
    )]
    if len(matches) != 1:
        raise ValueError(f"expected one catalog interval for cell {cell_id}, {start}->{end}")
    return matches[0]


def _candidate_spec_from_task_row(table, row: int) -> dict[str, Any]:
    return {
        "task_id": int(table["task_id"][row]),
        "candidate_id": int(table["candidate_id"][row]),
        "draw_index": int(table["draw_index"][row]),
        "candidate_within_interval": int(table["candidate_within_interval"][row]),
        "cell_id": int(table["cell_id"][row]),
        "start_rpt_cycle": int(table["start_rpt_cycle"][row]),
        "end_rpt_cycle": int(table["end_rpt_cycle"][row]),
        "split": str(table["split"][row]),
        "protocol_code": str(table["protocol_code"][row]),
        "protocol_history": str(table["protocol_history"][row]),
        "theta_log10": np.asarray(table["theta_log10"][row], dtype=np.float64).tolist(),
        "candidate_role": "training_prior_draw",
        "candidate_source": "registered_li2025_7d_log10_triangular_prior",
        "proposal": "independent registered triangular marginals; global task-order RNG stream",
        "seed": int(table["seed"][row]),
    }


def _candidate_spec_from_task_table(task_table: Path, task_id: int) -> dict[str, Any]:
    with np.load(task_table, allow_pickle=False) as table:
        matches = np.flatnonzero(np.asarray(table["task_id"], dtype=np.int64) == task_id)
        if matches.size != 1:
            raise ValueError(f"task_id {task_id} is not present exactly once in the candidate plan")
        return _candidate_spec_from_task_row(table, int(matches[0]))


def _task_id_for_array_position(plan: dict[str, Any], task_table: Path, task_offset: int, array_id: int) -> int:
    submission = plan.get("submission", {})
    if submission.get("array_task_ids") is not None:
        pending = np.asarray(submission["array_task_ids"], dtype=np.int64)
    else:
        with np.load(task_table, allow_pickle=False) as table:
            if "pending_task_ids" not in table.files:
                raise ValueError("candidate plan task table is missing pending_task_ids")
            pending = np.asarray(table["pending_task_ids"], dtype=np.int64)
    position = task_offset + array_id
    if position < 0 or position >= pending.size:
        raise ValueError(f"array task position {position} is outside the pending candidate task list")
    return int(pending[position])


def _summarize_endpoint_11d(
    simulated_end_qv: np.ndarray,
    *,
    task_id: int,
    results_root_path: Path,
    project_root: Path,
    seed_base: int = 20261011,
    num_samples: int = 1000,
) -> dict[str, Any]:
    """Use the frozen 11D posterior on one simulated full CC-CV endpoint."""
    import torch

    from calibration.joule_mj1_7d_interval_model import summarize_simulated_endpoint_11d
    from calibration.sbi_0p1c_observation import load_config
    from calibration.sbi_0p1c_posterior import Sbi0p1cPosterior

    torch.manual_seed(int(seed_base) + int(task_id))
    config = load_config(project_root / "configs" / "sbi_0p1c_prior.json")
    posterior_root = results_root_path / "11D" / "training"
    model_path = results_root_path.parent / "model" / "11D" / "SBI_0.1C" / "estimator.pt"
    posterior = Sbi0p1cPosterior.load(
        posterior_root, config, device="cpu", model_path=model_path,
    )
    return summarize_simulated_endpoint_11d(
        posterior, simulated_end_qv, num_samples=int(num_samples),
    )


def _execute_candidate(args: argparse.Namespace, spec: dict[str, Any]) -> int:
    index_path = args.index.expanduser().resolve()
    index = _load_json(index_path)
    cell_id = int(spec["cell_id"])
    start = int(spec["start_rpt_cycle"])
    end = int(spec["end_rpt_cycle"])
    candidate_id = int(spec["candidate_id"])
    interval = _find_interval(index, cell_id, start, end)
    if interval["status"] != "ready":
        raise ValueError(f"interval is excluded from the source catalog: {interval['failure_reason']}")
    theta = np.asarray(spec.get("theta_log10"), dtype=np.float64)
    if theta.shape != (7,) or not np.isfinite(theta).all():
        raise ValueError("candidate spec must provide a finite theta_log10 vector of length seven")
    if interval["protocol_history"] is None:
        raise ValueError("interval catalog has no protocol history")
    candidate_root = args.candidate_root.expanduser().resolve()
    _ensure_candidate_root_readme(candidate_root)
    supplied_forward_dir = spec.get("forward_dir")
    if supplied_forward_dir is None:
        output_relative = Path(f"cell_{cell_id}/rpt_{start}_{end}/candidate_{candidate_id:04d}")
    else:
        output_relative = Path(supplied_forward_dir)
        if output_relative.is_absolute():
            output_dir = output_relative.resolve()
            try:
                output_relative = output_dir.relative_to(candidate_root)
            except ValueError:
                raise ValueError("forward_dir must be relative to candidate_root")
    output_dir = candidate_root / output_relative
    if output_dir.exists():
        record_path = output_dir / "candidate.json"
        if record_path.is_file():
            existing = _load_json(record_path)
            status = str(existing.get("status", ""))
            if status in {"completed", "failed", "execution_error"}:
                print(json.dumps({
                    "event": "candidate_already_terminal",
                    "candidate_id": candidate_id,
                    "status": status,
                    "output_dir": str(output_dir),
                    "rerun": False,
                }), flush=True)
                return 0
        raise FileExistsError(f"candidate output already exists without a terminal record: {output_dir}")
    output_dir.mkdir(parents=True)
    output_dir.joinpath("README.md").write_text(
        "# 7D interval candidate\n\n"
        "This directory contains one independent 100-cycle candidate, its input record, "
        "accepted-step evidence, endpoint Q-V comparison, and any failure traceback. "
        "The start state is the matching cell/RPT 11D SBI posterior mean. Candidate completion "
        "and curve fit do not establish 7D parameter truth.\n",
        encoding="utf-8",
    )
    candidate_record = {
        "candidate_id": candidate_id,
        "task_id": int(spec.get("task_id", candidate_id)),
        "draw_index": spec.get("draw_index"),
        "candidate_within_interval": spec.get("candidate_within_interval"),
        "cell_id": cell_id,
        "start_rpt_cycle": start,
        "end_rpt_cycle": end,
        "status": "running",
        "output_dir": output_relative.as_posix(),
        "failure_reason": None,
        "theta_log10": theta.tolist(),
        "initial_11d_source": interval["initial_11d"]["source"],
        "initial_11d_coordinates": interval["initial_11d"]["sampling_coordinates"],
        "simulated_end_11d_source": spec.get("simulated_end_11d_source"),
        "simulated_end_11d_coordinates": spec.get("simulated_end_11d_coordinates"),
        "protocol_code": interval["protocol_code"],
        "protocol_history": interval["protocol_history"],
        "candidate_role": spec.get("candidate_role", "caller_supplied_candidate"),
        "candidate_source": spec.get("candidate_source"),
        "proposal": spec.get("proposal"),
        "seed": spec.get("seed"),
        "split": spec.get("split", interval["split"]),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "feature_status": "not_attempted",
        "feature_failure": None,
        "parameter_truth_available": False,
        "residual_used_for_selection": False,
    }
    candidate_record_path = output_dir / "candidate.json"
    _publish_json(candidate_record_path, candidate_record)
    config = _load_json(args.config)
    endpoint_config = config.get("interval_campaign", {}).get("endpoint_11d_summary", {})
    pilot = dict(config["interval_pilot"])
    pilot.update({
        "candidate_id": candidate_id,
        "cell_id": cell_id,
        "start_rpt_cycle": start,
        "end_rpt_cycle": end,
        "protocol_history": interval["protocol_history"],
        "seven_d_log10": theta.tolist(),
        "candidate_role": candidate_record["candidate_role"],
    })
    config["interval_pilot"] = pilot
    try:
        from calibration.joule_mj1_7d_interval_runner import run_interval_candidate

        return_code = run_interval_candidate(
            config,
            output_dir=output_dir,
            data_dir=args.data_root.expanduser().resolve(),
            results_dir=args.results_root.expanduser().resolve(),
        )
        summary_path = output_dir / "summary.json"
        run_summary = _load_json(summary_path) if summary_path.is_file() else {}
        comparison = run_summary.get("rpt_comparisons", {}).get(str(end), {})
        simulated_qv = comparison.get("simulated_qv_encoded")
        simulated_capacity = comparison.get("model_capacity_ah")
        feature_path = None
        if simulated_qv is not None and simulated_capacity is not None:
            arrays = {
                "simulated_end_qv": np.asarray(simulated_qv, dtype=np.float32),
                "simulated_end_capacity_ah": np.asarray(float(simulated_capacity), dtype=np.float32),
            }
            provided_coordinates = spec.get("simulated_end_11d_coordinates")
            if provided_coordinates is not None:
                try:
                    summary = {
                        "coordinates": np.asarray(provided_coordinates, dtype=np.float64),
                        "std": np.asarray(spec.get("simulated_end_11d_std", np.full(11, np.nan)), dtype=np.float64),
                        "sample_count": spec.get("simulated_end_11d_sample_count"),
                        "coordinate_space": spec.get("simulated_end_11d_source", "caller_supplied_simulation"),
                        "summary_statistic": "caller_supplied_simulation",
                        "std_convention": spec.get("simulated_end_11d_std_convention"),
                    }
                    if summary["coordinates"].shape != (11,) or not np.isfinite(summary["coordinates"]).all():
                        raise ValueError("simulated endpoint 11D coordinates must be finite length 11")
                except Exception as exc:
                    candidate_record["feature_status"] = "failed"
                    candidate_record["feature_failure"] = {
                        "stage": "simulated_end_11d_input",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                else:
                    candidate_record["simulated_end_11d_source"] = spec.get(
                        "simulated_end_11d_source", "caller_supplied_simulation",
                    )
            elif run_summary.get("status") == "completed" and int(run_summary.get("accepted_cycle_count", 0)) == 100:
                try:
                    endpoint_summary = _summarize_endpoint_11d(
                        arrays["simulated_end_qv"],
                        task_id=int(candidate_record["task_id"]),
                        results_root_path=args.results_root.expanduser().resolve(),
                        project_root=PROJECT_ROOT,
                        seed_base=int(endpoint_config.get("seed_base", 20261011)),
                        num_samples=int(endpoint_config.get("samples", 1000)),
                    )
                    summary = endpoint_summary
                    candidate_record["simulated_end_11d_source"] = "sbi_from_simulated_qv"
                except Exception as exc:
                    candidate_record["feature_status"] = "failed"
                    candidate_record["feature_failure"] = {
                        "stage": "simulated_end_11d_sbi",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                    summary = None
            else:
                summary = None
                candidate_record["feature_status"] = "failed"
                candidate_record["feature_failure"] = {
                    "stage": "simulated_end_qv",
                    "error": "P2D candidate has no completed simulated endpoint Q-V",
                }
            if summary is not None:
                coordinates = np.asarray(summary["coordinates"], dtype=np.float64)
                if coordinates.shape == (11,) and np.isfinite(coordinates).all():
                    arrays["simulated_end_11d_coordinates"] = coordinates.astype(np.float32)
                    if summary.get("std") is not None:
                        standard_deviation = np.asarray(summary["std"], dtype=np.float64)
                        if standard_deviation.shape == (11,) and np.isfinite(standard_deviation).all():
                            arrays["simulated_end_11d_std"] = standard_deviation.astype(np.float32)
                    if summary.get("sample_count") is not None:
                        arrays["simulated_end_11d_sample_count"] = np.asarray(
                            int(summary["sample_count"]), dtype=np.int32,
                        )
                    candidate_record["feature_status"] = "complete"
                    candidate_record["endpoint_11d_summary"] = {
                        "coordinate_space": summary.get("coordinate_space"),
                        "summary_statistic": summary.get("summary_statistic"),
                        "std_convention": summary.get("std_convention"),
                        "sample_count": summary.get("sample_count"),
                    }
                else:
                    candidate_record["feature_status"] = "failed"
                    candidate_record["simulated_end_11d_source"] = None
                    candidate_record["feature_failure"] = {
                        "stage": "simulated_end_11d_validation",
                        "error": "endpoint 11D summary coordinates must be finite length 11",
                    }
            feature_path = output_dir / "candidate_features.npz"
            with feature_path.open("wb") as handle:
                np.savez_compressed(handle, **arrays)
        else:
            candidate_record["feature_status"] = (
                "failed" if run_summary.get("status") == "completed" else "not_attempted"
            )
            if candidate_record["feature_status"] == "failed":
                candidate_record["feature_failure"] = {
                    "stage": "simulated_end_qv",
                    "error": "completed P2D candidate has no simulated endpoint Q-V in summary",
                }
        completed = (
            run_summary.get("status") == "completed"
            and int(run_summary.get("accepted_cycle_count", 0)) == 100
        )
        candidate_record["status"] = "completed" if completed else "failed"
        if not completed:
            candidate_record["failure_reason"] = run_summary.get(
                "status", "candidate_did_not_complete_100_cycles",
            )
        candidate_record["summary_path"] = "summary.json"
        candidate_record["feature_path"] = feature_path.name if feature_path else None
        candidate_record["comparison"] = {
            key: comparison.get(key)
            for key in ("rpt_qv_rmse_v", "capacity_abs_error_ah", "capacity_relative_error",
                        "model_capacity_change_ah", "observed_capacity_change_ah",
                        "capacity_change_abs_error_ah", "start_capacity_bias_ah",
                        "start_capacity_abs_error_ah")
        }
        _publish_json(candidate_record_path, candidate_record)
        return int(return_code)
    except Exception as exc:
        candidate_record["status"] = "execution_error"
        candidate_record["failure_reason"] = f"{type(exc).__name__}: {exc}"
        candidate_record["traceback"] = traceback.format_exc()
        _publish_json(candidate_record_path, candidate_record)
        raise


def run_candidate(args: argparse.Namespace) -> int:
    return _execute_candidate(args, _load_json(args.candidate_spec))


def run_task(args: argparse.Namespace) -> int:
    plan_path = args.plan.expanduser().resolve()
    plan = _load_json(plan_path)
    task_table = (plan_path.parent / plan["task_table"]).resolve()
    args.index = (
        args.index.expanduser().resolve()
        if args.index is not None
        else (plan_path.parent / plan["interval_index"]).resolve()
    )
    args.candidate_root = (
        args.candidate_root.expanduser().resolve()
        if args.candidate_root is not None
        else Path(plan["candidate_root"]).expanduser().resolve()
    )
    task_offset = int(args.task_offset)
    if args.task_id is not None:
        task_id = int(args.task_id)
    elif os.environ.get("TASK_ID", "").strip():
        task_id = int(os.environ["TASK_ID"])
    elif os.environ.get("SLURM_ARRAY_TASK_ID") is not None:
        task_id = _task_id_for_array_position(
            plan, task_table, task_offset, int(os.environ["SLURM_ARRAY_TASK_ID"]),
        )
    else:
        raise ValueError("run-task needs --task-id, TASK_ID, or SLURM_ARRAY_TASK_ID")
    spec = _candidate_spec_from_task_table(task_table, task_id)
    return _execute_candidate(args, spec)


def _read_candidate_plan_outputs(task_table: Path, candidate_root: Path) -> list[dict[str, Any]]:
    """Read only planned task directories; avoid walking the many step artifacts."""
    candidates: list[dict[str, Any]] = []
    with np.load(task_table, allow_pickle=False) as table:
        for row in range(len(table["task_id"])):
            spec = _candidate_spec_from_task_row(table, row)
            key = (int(spec["cell_id"]), int(spec["start_rpt_cycle"]), int(spec["end_rpt_cycle"]))
            output_relative = Path(
                f"cell_{key[0]}/rpt_{key[1]}_{key[2]}/candidate_{int(spec['candidate_id']):04d}"
            )
            candidate_path = candidate_root / output_relative / "candidate.json"
            if candidate_path.is_file():
                candidate = _load_json(candidate_path)
                if candidate.get("status") == "running":
                    candidate["status"] = "interrupted"
                    candidate["failure_reason"] = candidate.get("failure_reason") or (
                        "candidate worker has no terminal status record"
                    )
            else:
                candidate = {
                    **spec,
                    "status": "missing_record",
                    "output_dir": output_relative.as_posix(),
                    "failure_reason": "no candidate.json was produced for the planned task",
                    "initial_11d_source": "posterior_summary_mean_at_start_rpt",
                    "simulated_end_11d_source": None,
                    "feature_status": "missing_record",
                }
            feature_name = candidate.get("feature_path")
            if feature_name:
                feature_path = candidate_root / output_relative / feature_name
                if feature_path.is_file():
                    with np.load(feature_path, allow_pickle=False) as feature_data:
                        for key_name in (
                            "simulated_end_qv", "simulated_end_capacity_ah",
                            "simulated_end_11d_coordinates",
                        ):
                            if key_name in feature_data.files:
                                candidate[key_name] = np.asarray(feature_data[key_name])
            candidates.append(candidate)
    return candidates


def collect_candidates(args: argparse.Namespace) -> int:
    plan_path = args.plan.expanduser().resolve()
    plan = _load_json(plan_path)
    index_path = (plan_path.parent / plan["interval_index"]).resolve()
    index = _load_json(index_path)
    for interval in index["intervals"]:
        interval["candidates"] = []
    candidate_root = Path(plan["candidate_root"]).expanduser().resolve()
    task_table = (plan_path.parent / plan["task_table"]).resolve()
    candidates = _read_candidate_plan_outputs(task_table, candidate_root)
    updated, arrays = collect_interval_candidates(
        index, candidates,
        observation_root=args.data_root.expanduser().resolve() / "LG_MJ1" / "observations",
    )
    output_dir = args.output_dir.expanduser().resolve() if args.output_dir else index_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = output_dir / "dataset.npz"
    _write_dataset(dataset_path, arrays, overwrite=args.overwrite)
    updated["dataset"]["path"] = Path(os.path.relpath(dataset_path, index_path.parent)).as_posix()
    write_interval_index(index_path, updated)
    _ensure_campaign_readme(output_dir)
    included = int(arrays["theta_log10"].shape[0])
    candidate_status_counts: dict[str, int] = {}
    for interval in updated["intervals"]:
        for candidate in interval["candidates"]:
            label = str(candidate["feature_status"])
            candidate_status_counts[label] = candidate_status_counts.get(label, 0) + 1
    print(json.dumps({
        "dataset": str(dataset_path),
        "interval_index": str(index_path),
        "candidate_count": len(candidates),
        "training_rows": included,
        "candidate_status_counts": candidate_status_counts,
    }, ensure_ascii=False))
    return 0


def _planned_output_relative(spec: Mapping[str, Any]) -> Path:
    return Path(
        f"cell_{int(spec['cell_id'])}/rpt_{int(spec['start_rpt_cycle'])}_{int(spec['end_rpt_cycle'])}"
        f"/candidate_{int(spec['candidate_id']):04d}"
    )


def _sbatch_environment(plan_path: Path, plan: Mapping[str, Any], *, task_id=None, task_offset=None,
                        data_root_path: Path, results_root_path: Path) -> str:
    index_path = (plan_path.parent / plan["interval_index"]).resolve()
    values = {
        "BETABATTERY_PROJECT_ROOT": str(PROJECT_ROOT),
        "BETABATTERY_DATA_DIR": str(data_root_path),
        "BETABATTERY_RESULTS_DIR": str(results_root_path),
        "INTERVAL_INDEX": str(index_path),
        "PLAN_MANIFEST": str(plan_path),
        "CANDIDATE_ROOT": str(Path(plan["candidate_root"]).resolve()),
    }
    if task_id is not None:
        values["TASK_ID"] = str(int(task_id))
    if task_offset is not None:
        values["TASK_OFFSET"] = str(int(task_offset))
    return "ALL," + ",".join(f"{key}={value}" for key, value in values.items())


def _submit_sbatch(*, export: str, array_expression=None, dependency=None,
                   dependency_type: str = "afterok",
                   script_path: Path | None = None) -> str:
    if dependency_type not in {"afterany", "afterok"}:
        raise ValueError("dependency_type must be afterany or afterok")
    command = ["sbatch", "--parsable"]
    if array_expression is not None:
        command.append(f"--array={array_expression}")
    if dependency is not None:
        command.append(f"--dependency={dependency_type}:{dependency}")
    command.extend((f"--export={export}", str(script_path or PROJECT_ROOT / "slurm/joule_mj1_7d_interval_campaign.sbatch")))
    result = subprocess.run(
        command, cwd=PROJECT_ROOT, capture_output=True, text=True, check=True,
    )
    return result.stdout.strip().split(";", 1)[0]


def submit_task(args: argparse.Namespace) -> int:
    plan_path = args.plan.expanduser().resolve()
    plan = _load_json(plan_path)
    task_table = plan_path.parent / plan["task_table"]
    spec = _candidate_spec_from_task_table(task_table, args.task_id)
    candidate_root = Path(plan["candidate_root"]).expanduser().resolve()
    output_path = candidate_root / _planned_output_relative(spec)
    submission = plan.setdefault("submission", {"submitted_task_ids": [], "jobs": []})
    submitted_ids = {int(value) for value in submission.get("submitted_task_ids", [])}
    if args.task_id in submitted_ids:
        raise ValueError(f"task {args.task_id} has already been submitted")
    if output_path.exists():
        raise FileExistsError(f"candidate output already exists; refusing to rerun task {args.task_id}: {output_path}")
    export = _sbatch_environment(
        plan_path, plan, task_id=args.task_id,
        data_root_path=args.data_root.expanduser().resolve(),
        results_root_path=args.results_root.expanduser().resolve(),
    )
    job_id = _submit_sbatch(export=export)
    submission.setdefault("submitted_task_ids", []).append(int(args.task_id))
    submission.setdefault("jobs", []).append({"kind": "single_task", "task_id": int(args.task_id), "job_id": job_id})
    _publish_json(plan_path, plan)
    print(json.dumps({"task_id": args.task_id, "candidate_id": int(spec["candidate_id"]), "job_id": job_id}))
    return 0


def submit_arrays(args: argparse.Namespace) -> int:
    plan_path = args.plan.expanduser().resolve()
    plan = _load_json(plan_path)
    task_table = plan_path.parent / plan["task_table"]
    with np.load(task_table, allow_pickle=False) as table:
        all_task_ids = np.asarray(table["task_id"], dtype=np.int64)
    submission = plan.setdefault("submission", {"submitted_task_ids": [], "jobs": []})
    pilot_ids = {int(value) for value in plan["representative_task_ids_by_protocol"].values()}
    pilot_jobs = {
        int(job["task_id"]): str(job["job_id"])
        for job in submission.get("jobs", [])
        if job.get("kind") == "single_task" and int(job.get("task_id", -1)) in pilot_ids
    }
    if set(pilot_jobs) != pilot_ids:
        raise ValueError("submit the plan's M/D/H representative tasks before the remaining array")
    if "array_task_ids" not in submission:
        already_submitted = {int(value) for value in submission.get("submitted_task_ids", [])}
        candidate_root = Path(plan["candidate_root"]).expanduser().resolve()
        pending = []
        for task_id in all_task_ids.tolist():
            if int(task_id) in pilot_ids or int(task_id) in already_submitted:
                continue
            spec = _candidate_spec_from_task_table(task_table, int(task_id))
            if (candidate_root / _planned_output_relative(spec)).exists():
                continue
            pending.append(int(task_id))
        submission["array_task_ids"] = pending
    task_ids = [int(value) for value in submission["array_task_ids"]]
    max_array_tasks = _slurm_array_task_limit()
    max_concurrent = int(plan["array"]["max_concurrent"])
    if "array_chunks" not in submission:
        submission["array_chunks"] = _array_chunks(
            len(task_ids), max_array_tasks=max_array_tasks, max_concurrent=max_concurrent,
        )
    _publish_json(plan_path, plan)
    chunks = submission["array_chunks"]
    jobs_by_chunk = {
        int(job["chunk_index"]): job for job in submission.get("jobs", [])
        if job.get("kind") == "array_chunk"
    }
    previous_job = ":".join(dict.fromkeys(pilot_jobs[task_id] for task_id in sorted(pilot_ids)))
    submitted = []
    for chunk_index, chunk in enumerate(chunks):
        existing_job = jobs_by_chunk.get(chunk_index)
        if existing_job is not None:
            previous_job = str(existing_job["job_id"])
            continue
        export = _sbatch_environment(
            plan_path, plan, task_offset=int(chunk["task_offset"]),
            data_root_path=args.data_root.expanduser().resolve(),
            results_root_path=args.results_root.expanduser().resolve(),
        )
        job_id = _submit_sbatch(
            export=export,
            array_expression=str(chunk["array_expression"]),
            dependency=previous_job,
            dependency_type=str(plan.get("array", {}).get("dependency_between_chunks", "afterany")),
        )
        job = {
            "kind": "array_chunk", "chunk_index": chunk_index,
            "task_offset": int(chunk["task_offset"]), "task_count": int(chunk["task_count"]),
            "array_expression": chunk["array_expression"], "dependency": previous_job,
            "job_id": job_id,
        }
        submission.setdefault("jobs", []).append(job)
        jobs_by_chunk[chunk_index] = job
        previous_job = job_id
        submitted.append(job)
        _publish_json(plan_path, plan)
    submission["array_submission_complete"] = len(jobs_by_chunk) == len(chunks)
    _publish_json(plan_path, plan)
    print(json.dumps({
        "submitted_array_jobs": submitted,
        "candidate_task_count": len(task_ids),
        "array_task_limit": max_array_tasks,
        "global_concurrency_limit": max_concurrent,
        "pilot_dependency_jobs": [pilot_jobs[task_id] for task_id in sorted(pilot_ids)],
    }, ensure_ascii=False))
    return 0


def select_validation_candidate(args: argparse.Namespace) -> int:
    index_path = args.index.expanduser().resolve()
    index = _load_json(index_path)
    interval = _find_interval(index, args.cell_id, args.start_rpt_cycle, args.end_rpt_cycle)
    matches = [row for row in interval["candidates"] if int(row["candidate_id"]) == args.candidate_id]
    if len(matches) != 1:
        raise ValueError("candidate_id must identify exactly one collected interval candidate")
    candidate = matches[0]
    if candidate.get("status") != "completed":
        raise ValueError("only a completed candidate can be explicitly selected for validation")
    output_dir = candidate.get("output_dir")
    if not output_dir:
        raise ValueError("selected candidate has no output_dir")
    forward_dir = args.candidate_root.expanduser().resolve() / output_dir
    summary_path = forward_dir / "summary.json"
    if not summary_path.is_file() or _load_json(summary_path).get("status") != "completed":
        raise ValueError("selected candidate output has no completed forward summary")
    interval["forward_dir"] = str(output_dir)
    interval["validation_candidate_id"] = args.candidate_id
    _publish_json(index_path, index)
    print(json.dumps({
        "cell_id": args.cell_id,
        "start_rpt_cycle": args.start_rpt_cycle,
        "end_rpt_cycle": args.end_rpt_cycle,
        "candidate_id": args.candidate_id,
        "forward_dir": interval["forward_dir"],
    }, ensure_ascii=False))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    catalog = subparsers.add_parser("catalog", help="build the complete cell/RPT source index")
    catalog.add_argument("--data-root", type=Path, default=data_root())
    catalog.add_argument("--results-root", type=Path, default=results_root())
    catalog.add_argument("--split-config", type=Path)
    catalog.add_argument("--records", type=Path)
    catalog.add_argument("--posterior-summary", type=Path)
    catalog.add_argument("--cells", type=int, nargs="+")
    catalog.add_argument("--output-dir", type=Path, required=True)
    catalog.set_defaults(func=create_catalog)

    plan = subparsers.add_parser("plan", help="sample a fixed prior table and prepare bounded Slurm array chunks")
    plan.add_argument("--index", type=Path, required=True)
    plan.add_argument("--output-dir", type=Path, required=True)
    plan.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/joule_mj1_7d_simulation.json")
    plan.add_argument("--results-root", type=Path, default=results_root())
    plan.add_argument("--lab-root", type=Path)
    plan.add_argument("--candidate-root", type=Path)
    plan.add_argument("--candidates-per-interval", type=int)
    plan.add_argument("--seed", type=int)
    plan.add_argument("--max-array-tasks", type=int)
    plan.add_argument("--max-concurrent", type=int)
    plan.add_argument("--storage-baseline-mib", type=float)
    plan.set_defaults(func=plan_candidates)

    run = subparsers.add_parser("run-candidate", help="run one caller-specified independent interval candidate")
    run.add_argument("--index", type=Path, required=True)
    run.add_argument("--candidate-spec", type=Path, required=True)
    run.add_argument("--candidate-root", type=Path, required=True)
    run.add_argument("--data-root", type=Path, default=data_root())
    run.add_argument("--results-root", type=Path, default=results_root())
    run.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/joule_mj1_7d_simulation.json")
    run.set_defaults(func=run_candidate)

    task = subparsers.add_parser("run-task", help="run one task-table candidate by global task ID or Slurm array slot")
    task.add_argument("--plan", type=Path, required=True)
    task.add_argument("--index", type=Path)
    task.add_argument("--task-id", type=int)
    task.add_argument("--task-offset", type=int, default=0)
    task.add_argument("--candidate-root", type=Path)
    task.add_argument("--data-root", type=Path, default=data_root())
    task.add_argument("--results-root", type=Path, default=results_root())
    task.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/joule_mj1_7d_simulation.json")
    task.set_defaults(func=run_task)

    collect = subparsers.add_parser("collect", help="collect every task in a formal plan into dataset.npz")
    collect.add_argument("--plan", type=Path, required=True)
    collect.add_argument("--data-root", type=Path, default=data_root())
    collect.add_argument("--output-dir", type=Path)
    collect.add_argument("--overwrite", action="store_true")
    collect.set_defaults(func=collect_candidates)

    submit = subparsers.add_parser("submit-task", help="submit one plan task; used for the M/D/H runtime checks")
    submit.add_argument("--plan", type=Path, required=True)
    submit.add_argument("--task-id", type=int, required=True)
    submit.add_argument("--data-root", type=Path, default=data_root())
    submit.add_argument("--results-root", type=Path, default=results_root())
    submit.set_defaults(func=submit_task)

    submit_array = subparsers.add_parser("submit-arrays", help="submit remaining plan tasks as serially chained array chunks")
    submit_array.add_argument("--plan", type=Path, required=True)
    submit_array.add_argument("--data-root", type=Path, default=data_root())
    submit_array.add_argument("--results-root", type=Path, default=results_root())
    submit_array.set_defaults(func=submit_arrays)

    select = subparsers.add_parser("select-validation-candidate", help="explicitly select one completed candidate for validation")
    select.add_argument("--index", type=Path, required=True)
    select.add_argument("--candidate-root", type=Path, required=True)
    select.add_argument("--cell-id", type=int, required=True)
    select.add_argument("--start-rpt-cycle", type=int, choices=(100, 200, 300, 400), required=True)
    select.add_argument("--end-rpt-cycle", type=int, choices=(200, 300, 400, 500), required=True)
    select.add_argument("--candidate-id", type=int, required=True)
    select.set_defaults(func=select_validation_candidate)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
