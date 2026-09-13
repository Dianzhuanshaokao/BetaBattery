"""Failure recovery and same-stratum Sobol replacement allocation."""

from __future__ import annotations

from dataclasses import replace
import fcntl
import json
import math
import os
from pathlib import Path
import traceback
from typing import Any, Mapping, Sequence

from degradation.eol_backend import PyBaMMCycleBackend, SolverProfile
from degradation.eol_inventory import EOLTrajectorySpec
from degradation.eol_storage import append_jsonl_locked
from degradation.eol_trajectory import EOLTrajectoryRunner


EXIT_COMPLETE = 0
EXIT_RETRYABLE_INFRASTRUCTURE = 10
EXIT_EXHAUSTED = 20
EXIT_GLOBAL_STOP = 30
EXIT_INVALID_INVENTORY = 40


def resolve_matrix_index(
    explicit_index: int | None,
    *,
    array_task_id: int | None,
    matrix_offset: int,
    total: int,
) -> int:
    if explicit_index is None:
        if array_task_id is None:
            raise ValueError("Either matrix index or SLURM_ARRAY_TASK_ID is required")
        resolved = int(matrix_offset) + int(array_task_id)
    else:
        resolved = int(explicit_index)
    if resolved < 0 or resolved >= int(total):
        raise ValueError(f"Resolved matrix index {resolved} is outside 0..{int(total) - 1}")
    return resolved


def _locked_jsonl(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+", encoding="utf-8")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    return handle


def record_original_failure(
    storage_root: str | Path,
    record: Mapping[str, Any],
    *,
    maximum_unique_failures: int,
) -> bool:
    root = Path(storage_root)
    path = root / "failures" / "original_failures.jsonl"
    handle = _locked_jsonl(path)
    try:
        handle.seek(0)
        records = [json.loads(line) for line in handle if line.strip()]
        trajectory_id = int(record["trajectory_id"])
        if trajectory_id not in {int(item["trajectory_id"]) for item in records}:
            handle.seek(0, os.SEEK_END)
            handle.write(json.dumps(dict(record), sort_keys=True, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            records.append(dict(record))
        stopped = len({int(item["trajectory_id"]) for item in records}) > int(maximum_unique_failures)
        if stopped:
            marker = root / "STOP_PRIMARY_FAILURE_RATE"
            marker.write_text(
                f"unique_original_failures={len(records)} maximum={int(maximum_unique_failures)}\n",
                encoding="utf-8",
            )
        return stopped
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _failure_record(
    spec: EOLTrajectorySpec,
    attempt: Mapping[str, Any],
    profile: SolverProfile,
    error: Exception,
) -> dict[str, Any]:
    state = getattr(error, "state", None)
    return {
        "trajectory_id": int(spec.trajectory_id),
        "simulation_attempt_id": spec.simulation_attempt_id,
        "attempt_index": int(attempt["attempt_index"]),
        "replacement_of": attempt.get("replacement_of"),
        "replacement_source_id": attempt.get("replacement_source_id"),
        "sampler": spec.sampler,
        "solver_profile": profile.value,
        "classification": type(error).__name__,
        "cycle": getattr(error, "cycle_index", None),
        "state": state.to_array() if hasattr(state, "to_array") else None,
        "message": str(error),
        "traceback": "".join(traceback.format_exception(type(error), error, error.__traceback__)),
    }


def _failed_replacement_sources(path: Path, trajectory_id: int) -> set[int]:
    if not path.exists():
        return set()
    failed: set[int] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        source = record.get("replacement_source_id")
        if int(record["trajectory_id"]) == int(trajectory_id) and source is not None:
            failed.add(int(source))
    return failed


def _claim_replacement(
    storage_root: Path,
    primary: EOLTrajectorySpec,
    replacements: Sequence[EOLTrajectorySpec],
    max_attempts: int,
) -> tuple[EOLTrajectorySpec, int] | None:
    claims_path = storage_root / "failures" / "replacement_claims.jsonl"
    failures_path = storage_root / "failures" / "failed_trajectories.jsonl"
    handle = _locked_jsonl(claims_path)
    try:
        handle.seek(0)
        claims = [json.loads(line) for line in handle if line.strip()]
        trajectory_claims = [item for item in claims if int(item["trajectory_id"]) == primary.trajectory_id]
        failed_sources = _failed_replacement_sources(failures_path, primary.trajectory_id)
        for item in trajectory_claims:
            source_id = int(item["replacement_source_id"])
            if source_id not in failed_sources:
                candidate = next(row for row in replacements if row.trajectory_id == source_id)
                return candidate, int(item["attempt_index"])
        if len(trajectory_claims) >= int(max_attempts):
            return None
        used_sources = {int(item["replacement_source_id"]) for item in claims}
        candidate = next(
            (
                row
                for row in replacements
                if row.stratum_index == primary.stratum_index and row.trajectory_id not in used_sources
            ),
            None,
        )
        if candidate is None:
            return None
        attempt_index = len(trajectory_claims) + 1
        claim = {
            "trajectory_id": primary.trajectory_id,
            "replacement_source_id": candidate.trajectory_id,
            "attempt_index": attempt_index,
            "stratum_index": primary.stratum_index,
        }
        handle.seek(0, os.SEEK_END)
        handle.write(json.dumps(claim, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        return candidate, attempt_index
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _logical_replacement(
    primary: EOLTrajectorySpec,
    candidate: EOLTrajectorySpec,
) -> EOLTrajectorySpec:
    return replace(
        candidate,
        matrix_index=primary.matrix_index,
        trajectory_id=primary.trajectory_id,
        simulation_attempt_id=f"{primary.simulation_attempt_id}-sobol-{candidate.trajectory_id:06d}",
        local_index=primary.local_index,
    )


def _try_profiles(
    runner: Any,
    spec: EOLTrajectorySpec,
    attempt: Mapping[str, Any],
    failures_path: Path,
    max_cycles_override: int | None,
) -> bool:
    for profile in (SolverProfile.IDAKLU_DEFAULT, SolverProfile.CASADI_CONSERVATIVE):
        try:
            summary = runner.run(
                spec,
                attempt,
                resume=True,
                solver_profile=profile,
                max_cycles_override=max_cycles_override,
            )
            if summary.status == "complete" or max_cycles_override is not None:
                return True
            error = RuntimeError(
                f"Trajectory reached max_cycles={summary.cycles_completed} without EOL"
            )
        except OSError:
            raise
        except Exception as caught:
            error = caught
        append_jsonl_locked(failures_path, _failure_record(spec, attempt, profile, error))
    return False


def run_logical_trajectory(
    matrix_index: int,
    inventory: Sequence[EOLTrajectorySpec],
    replacements: Sequence[EOLTrajectorySpec],
    config: Mapping[str, Any],
    storage_root: str | Path,
    *,
    runner: Any | None = None,
    max_cycles_override: int | None = None,
) -> int:
    root = Path(storage_root)
    if (root / "STOP_PRIMARY_FAILURE_RATE").exists():
        return EXIT_GLOBAL_STOP
    try:
        primary = next(row for row in inventory if row.matrix_index == int(matrix_index))
    except StopIteration:
        return EXIT_INVALID_INVENTORY
    if primary.sampler != "latin_hypercube" or primary.trajectory_id != int(matrix_index):
        return EXIT_INVALID_INVENTORY
    complete_path = root / "trajectories" / f"trajectory_{primary.trajectory_id:06d}.npz"
    if complete_path.exists():
        return EXIT_COMPLETE

    if runner is None:
        backend = PyBaMMCycleBackend(config)
        runner = EOLTrajectoryRunner(config, root, backend)
    failures_path = root / "failures" / "failed_trajectories.jsonl"
    original_attempt = {
        "attempt_index": 0,
        "replacement_of": None,
        "replacement_source_id": None,
    }
    try:
        if _try_profiles(runner, primary, original_attempt, failures_path, max_cycles_override):
            return EXIT_COMPLETE
    except OSError:
        return EXIT_RETRYABLE_INFRASTRUCTURE

    configured_primary_total = (
        len(config["ambient_temperatures_k"])
        * len(config["protocol_families"])
        * int(config["primary_per_stratum"])
    )
    maximum_failures = math.floor(
        configured_primary_total * float(config["original_failure_stop_fraction"])
    )
    if record_original_failure(
        root,
        {
            "trajectory_id": primary.trajectory_id,
            "simulation_attempt_id": primary.simulation_attempt_id,
            "sampler": primary.sampler,
        },
        maximum_unique_failures=maximum_failures,
    ):
        return EXIT_GLOBAL_STOP

    max_replacements = int(config["max_replacement_attempts"])
    while True:
        claimed = _claim_replacement(root, primary, replacements, max_replacements)
        if claimed is None:
            return EXIT_EXHAUSTED
        candidate, attempt_index = claimed
        replacement_spec = _logical_replacement(primary, candidate)
        attempt = {
            "attempt_index": attempt_index,
            "replacement_of": primary.simulation_attempt_id,
            "replacement_source_id": candidate.trajectory_id,
        }
        try:
            if _try_profiles(runner, replacement_spec, attempt, failures_path, max_cycles_override):
                return EXIT_COMPLETE
        except OSError:
            return EXIT_RETRYABLE_INFRASTRUCTURE
