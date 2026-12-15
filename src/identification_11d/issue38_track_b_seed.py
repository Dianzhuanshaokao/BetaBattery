"""Pure-synthetic 11D prior throughput smoke and guarded Dev51 M1 replays.

The first phase draws and solves a fixed 64-row prior sample without opening
cell observations. Only after every forward attempt is terminal does the code
open the three explicitly allowlisted Dev51 RPT100 Q-V observations.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import traceback
from typing import Any, Mapping, Sequence

import numpy as np

from data_processing.mj1_raw_qv import load_config, load_observation_qv
from identification_11d.sbi_0p1c_prior import sample_prior
from identification_11d.sbi_0p1c_simulation import (
    ForwardModelFailure,
    _validate_budget,
    qv_pair_metrics,
    run_dfn,
)


ROOT = Path(__file__).resolve().parents[2]
FIXED_ATTEMPT_COUNT = 64
FIXED_SEED = 20261007
DEV51_CELLS = {55, 71, 54}
FORBIDDEN_CELLS = {9, 13, 69, 80, 77, 21}
CELL_ACTIONS = {55: "M", 71: "D", 54: "H"}
TERMINAL_STATUSES = {"completed", "forward_failed"}
_FORBIDDEN_PATH_PARTS = {"test48", "sac", "cell_9", "cell_13", "cell_69", "cell_80", "cell_77", "cell_21"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix=f".{path.name}.", suffix=".tmp",
            dir=path.parent, delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False, default=_json_default)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_npy_atomic(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            np.save(handle, values, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix=f".{path.name}.", suffix=".tmp",
            dir=path.parent, delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_npz_atomic(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def verify_referenced_sha256(root: str | Path, references: Mapping[str, str]) -> bool:
    """Verify a set of parent-file digests without opening any other paths."""
    base = Path(root)
    try:
        return all(
            isinstance(name, str)
            and isinstance(expected, str)
            and len(expected) == 64
            and sha256_file(base / name) == expected
            for name, expected in references.items()
        )
    except (OSError, ValueError, TypeError):
        return False


def guard_dev51_observation_path(
    data_root: str | Path,
    *,
    cell_id: int,
    rpt_cycle: int = 100,
    cohort: str = "dev51",
) -> Path:
    """Return an allowlisted RPT100 path after lexical and realpath checks.

    This function performs no file open. The caller must use its returned path
    only after the check succeeds.
    """
    if not isinstance(cohort, str) or cohort.strip().lower() != "dev51":
        raise ValueError(f"cohort {cohort!r} is outside the positive Dev51 allowlist")
    if isinstance(cell_id, bool) or not isinstance(cell_id, (int, np.integer)):
        raise ValueError("cell_id must be one of the positive Dev51 integer IDs")
    cell_id = int(cell_id)
    if cell_id in FORBIDDEN_CELLS:
        raise ValueError(f"held-out cell {cell_id} is forbidden")
    if cell_id not in DEV51_CELLS:
        raise ValueError(f"cell {cell_id} is outside the positive Dev51 allowlist")
    if isinstance(rpt_cycle, bool) or rpt_cycle != 100:
        raise ValueError("only the allowlisted RPT100 observation may be opened")

    root = Path(os.path.realpath(os.fspath(data_root)))
    expected = root / "LG_MJ1" / "observations" / f"cell_{cell_id}" / "rpt_100" / "observation_qv.npy"
    resolved = Path(os.path.realpath(os.fspath(expected)))
    lower_parts = {part.lower() for part in resolved.parts}
    forbidden = lower_parts & _FORBIDDEN_PATH_PARTS
    if forbidden:
        raise ValueError(f"resolved observation path enters forbidden lineage: {sorted(forbidden)}")
    if resolved != expected:
        raise ValueError(f"observation path resolves through a symlink: {expected} -> {resolved}")
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ValueError(f"resolved observation path escapes the data root: {resolved}") from error
    return resolved


def load_dev51_observation(
    data_root: str | Path,
    *,
    cell_id: int,
    rpt_cycle: int = 100,
    cohort: str = "dev51",
) -> tuple[np.ndarray, Path]:
    """Guard then load a single encoded RPT100 Q-V observation."""
    path = guard_dev51_observation_path(
        data_root, cell_id=cell_id, rpt_cycle=rpt_cycle, cohort=cohort
    )
    # The positive allowlist and realpath checks above must finish before this call.
    values = load_observation_qv(Path(data_root), cell_id=int(cell_id), rpt_cycle=100)
    return values, path


def preflight_dev51_rpt100_paths(data_root: str | Path) -> dict[int, Path]:
    """Resolve and validate the complete fixed observation set before any is opened."""
    return {
        cell_id: guard_dev51_observation_path(
            data_root, cell_id=cell_id, rpt_cycle=100, cohort="dev51"
        )
        for cell_id in (55, 71, 54)
    }


def validate_fixed_attempt_ledger(records: Sequence[Mapping[str, Any]], count: int = FIXED_ATTEMPT_COUNT) -> bool:
    """Require exact fixed IDs and one terminal record per draw; never refill."""
    if isinstance(count, bool) or count != FIXED_ATTEMPT_COUNT or len(records) != count:
        return False
    ids = []
    for record in records:
        candidate_id = record.get("candidate_id")
        if isinstance(candidate_id, bool) or not isinstance(candidate_id, int):
            return False
        if record.get("status") not in TERMINAL_STATUSES:
            return False
        if record.get("retry_count") != 0 or record.get("refill_count") != 0:
            return False
        ids.append(candidate_id)
    return ids == list(range(count))


def rank_point_seed(scores: Sequence[Mapping[str, Any]]) -> tuple[Mapping[str, Any], bool]:
    """Select deterministically, returning (record, diagnostic_only)."""
    eligible = [
        score for score in scores
        if np.isfinite(float(score["qv_rmse_v"]))
        and np.isfinite(float(score["abs_capacity_error_mah"]))
        and float(score["abs_capacity_error_mah"]) < 5.0
    ]
    if eligible:
        pool = eligible
        diagnostic_only = False
    else:
        finite = [
            score for score in scores
            if np.isfinite(float(score["qv_rmse_v"]))
            and np.isfinite(float(score["abs_capacity_error_mah"]))
        ]
        if not finite:
            raise ValueError("no completed candidate has a finite Q-V and capacity score")
        closest_error = min(float(score["abs_capacity_error_mah"]) for score in finite)
        pool = [score for score in finite if float(score["abs_capacity_error_mah"]) == closest_error]
        diagnostic_only = True
    selected = min(
        pool,
        key=lambda score: (
            float(score["qv_rmse_v"]),
            float(score["abs_capacity_error_mah"]),
            int(score["candidate_id"]),
        ),
    )
    return selected, diagnostic_only


def m1_passed(independent_replay_error_mah: float | None) -> bool:
    return independent_replay_error_mah is not None and np.isfinite(independent_replay_error_mah) and abs(
        float(independent_replay_error_mah)
    ) < 5.0


def _load_contract(prior_config_path: Path, simulation_config_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    config = load_config(prior_config_path)
    budget = json.loads(simulation_config_path.read_text(encoding="utf-8"))
    _validate_budget(prior_config_path, budget)
    if budget.get("seed") != FIXED_SEED:
        raise ValueError(f"registered simulation seed must remain {FIXED_SEED}")
    if budget.get("replace_failed_candidates") is not False or budget.get("training_allowed") is not False:
        raise ValueError("B1 requires fixed attempts, zero refills and no training")
    return config, budget


def _source_digests() -> dict[str, str]:
    paths = (
        "src/identification_11d/issue38_track_b_seed.py",
        "scripts/joule_mj1_issue38_track_b_seed.py",
        "src/identification_11d/sbi_0p1c_prior.py",
        "src/identification_11d/sbi_0p1c_simulation.py",
        "src/identification_11d/bol_initialization.py",
        "src/data_processing/mj1_raw_qv.py",
        "configs/cell_specs/lg_mj1_spec.py",
    )
    return {name: sha256_file(ROOT / name) for name in paths}


def _simulation_artifact(path: Path, candidate_id: int, theta: np.ndarray, result: Mapping[str, Any]) -> None:
    trace = result["trace"]
    numeric = trace.select_dtypes(include=[np.number])
    _write_npz_atomic(
        path,
        candidate_id=np.asarray(candidate_id, dtype=np.int64),
        theta=np.asarray(theta, dtype="<f8"),
        observation_qv=np.asarray(result["observation"], dtype=np.float32),
        trace_values=numeric.to_numpy(dtype="<f8"),
        trace_columns=np.asarray(numeric.columns, dtype="U32"),
        trace_phase=np.asarray(trace["phase"], dtype="U2"),
    )


def _validate_parent_chain(run_root: Path) -> bool:
    try:
        prior = "inputs/sbi_0p1c_prior.json"
        simulation = "inputs/sbi_0p1c_simulation.json"
        provenance = json.loads((run_root / "provenance.json").read_text(encoding="utf-8"))
        config_refs = provenance["config_sha256"]
        if not verify_referenced_sha256(run_root, config_refs):
            return False
        if config_refs != {prior: sha256_file(run_root / prior), simulation: sha256_file(run_root / simulation)}:
            return False

        theta_name = "candidates/theta_11d.npy"
        theta_sha = sha256_file(run_root / theta_name)
        candidate_manifest = json.loads((run_root / "candidates/manifest.json").read_text(encoding="utf-8"))
        if candidate_manifest["parents_sha256"].get("provenance.json") != sha256_file(run_root / "provenance.json"):
            return False
        if candidate_manifest["parents_sha256"].get(prior) != config_refs[prior]:
            return False
        if candidate_manifest["parents_sha256"].get(simulation) != config_refs[simulation]:
            return False
        if candidate_manifest["candidate_theta_sha256"] != theta_sha:
            return False

        ledger_name = "attempt_ledger.json"
        ledger_sha = sha256_file(run_root / ledger_name)
        ledger = json.loads((run_root / ledger_name).read_text(encoding="utf-8"))
        if ledger["parents_sha256"].get("candidates/manifest.json") != sha256_file(run_root / "candidates/manifest.json"):
            return False
        if ledger["parents_sha256"].get(theta_name) != theta_sha:
            return False
        if ledger.get("status") != "all_attempts_terminal" or not validate_fixed_attempt_ledger(ledger["attempts"]):
            return False
        for record in ledger["attempts"]:
            artifact = record.get("artifact")
            if record["status"] == "completed":
                if not artifact or sha256_file(run_root / artifact) != record.get("artifact_sha256"):
                    return False

        observation_name = "observations/manifest.json"
        observation_manifest = json.loads((run_root / observation_name).read_text(encoding="utf-8"))
        if observation_manifest["parents_sha256"].get(ledger_name) != ledger_sha:
            return False
        for entry in observation_manifest["observations"].values():
            if sha256_file(run_root / entry["artifact"]) != entry["artifact_sha256"]:
                return False

        selection_name = "selection_replay.json"
        selection_sha = sha256_file(run_root / selection_name)
        selection = json.loads((run_root / selection_name).read_text(encoding="utf-8"))
        if selection["parents_sha256"].get(ledger_name) != ledger_sha:
            return False
        if selection["parents_sha256"].get(observation_name) != sha256_file(run_root / observation_name):
            return False
        for cell in selection["cells"].values():
            if cell.get("replay_artifact"):
                if sha256_file(run_root / cell["replay_artifact"]) != cell.get("replay_artifact_sha256"):
                    return False
        summary = json.loads((run_root / "summary.json").read_text(encoding="utf-8"))
        if summary.get("key_metrics", {}).get("sha256_chain_verified") is not True:
            return False
        expected_summary_parents = summary["parents_sha256"]
        if expected_summary_parents.get("attempt_ledger.json") != ledger_sha:
            return False
        if expected_summary_parents.get(observation_name) != sha256_file(run_root / observation_name):
            return False
        if expected_summary_parents.get(selection_name) != selection_sha:
            return False

        manifest = json.loads((run_root / "sha256_manifest.json").read_text(encoding="utf-8"))
        listed_files = set(manifest["files_sha256"])
        actual_files = {
            path.relative_to(run_root).as_posix()
            for path in run_root.rglob("*")
            if path.is_file() and path.name != "sha256_manifest.json"
        }
        if listed_files != actual_files:
            return False
        for name, expected in manifest["files_sha256"].items():
            if sha256_file(run_root / name) != expected:
                return False
        if manifest.get("report_parents_sha256", {}).get("summary.json") != sha256_file(run_root / "summary.json"):
            return False
        report_sha = manifest["files_sha256"].get("report.md")
        if not report_sha:
            return False
        return True
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return False


def _render_report(summary: Mapping[str, Any]) -> str:
    key = summary["key_metrics"]
    lines = [
        "# Issue #38 Round 0 · Track B B1 prior forward seed smoke",
        "",
        "本次运行从登记的 11D 联合物理 prior 独立抽取 64 组参数，并逐组执行名义 25°C、0.1C CC-CV 放电。抽样阶段未读取任何电芯数据；失败求解保留在固定尝试账本中，不重抽、不补位，也未设置人工墙钟超时。",
        "",
        f"- 候选前向：{key['completed_attempts']}/{key['total_attempts']} 完成，{key['failed_attempts']} 次求解失败；平均 {key['mean_sec_per_attempt']:.2f} s/次，中位数 {key['median_sec_per_attempt']:.2f} s/次，吞吐 {key['throughput_attempts_per_hour']:.1f} 次/小时。",
        "- 参数抽样只使用 `configs/sbi_0p1c_prior.json` 与固定 seed `20261007`；求解器、网格和 2 s 输出沿用 `configs/sbi_0p1c_simulation.json`。数据角色为 Joule-adapted Dev51 开发数据。",
        "- 64 次终止后，真实观测读取受正向名单限制，仅打开 55/M、71/D、54/H 的 RPT100 0.1C Q–V。未读取 test48、sac 或六颗留出芯；本轮尚未完成完整 6/3/3 排除核验。",
        "",
        "## 独立 M1 回放",
        "",
        "| 电芯 | 候选 | 选择依据 | Q–V RMSE (V) | 独立回放绝对容量误差 (mAh) | M1 `<5 mAh` |",
        "| --- | ---: | --- | ---: | ---: | --- |",
    ]
    for cell_id in (55, 71, 54):
        item = key["per_cell_m1_results"][str(cell_id)]
        cid = "未选择" if item["selected_candidate_id"] is None else str(item["selected_candidate_id"])
        rmse = "NA" if item["qv_rmse"] is None else f"{item['qv_rmse']:.6f}"
        error = "未能回放" if item["independent_replay_error_mah"] is None else f"{item['independent_replay_error_mah']:.3f}"
        passed = "通过" if item["m1_passed"] else "未通过 / 未验证"
        lines.append(f"| {cell_id} ({CELL_ACTIONS[cell_id]}) | {cid} | {item['selection_basis']} | {rmse} | {error} | {passed} |")
    lines.extend([
        "",
        "误差门槛严格为 `<5 mAh`。没有合格候选时，回放对象按容量误差最近者作诊断选择，并标记为 diagnostic-only；任何独立回放未达到门槛均不称为已验证干净 seed。",
        "",
        f"SHA-256 上游链及最终摘要/报告清单核验：`{str(key['sha256_chain_verified']).lower()}`。本轮仅为纯合成前向吞吐 smoke，不生成参数真值、科学 verdict 或 release-ready 声明。",
        "",
    ])
    return "\n".join(lines)


def run_track_b1_smoke(
    *,
    output_dir: str | Path,
    data_root: str | Path,
    prior_config_path: str | Path = ROOT / "configs/sbi_0p1c_prior.json",
    simulation_config_path: str | Path = ROOT / "configs/sbi_0p1c_simulation.json",
    runtime: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the fixed 64-attempt synthetic smoke, then three guarded replays."""
    output = Path(output_dir).expanduser().absolute()
    data = Path(data_root).expanduser().absolute()
    prior_path = Path(prior_config_path).resolve(strict=True)
    simulation_path = Path(simulation_config_path).resolve(strict=True)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite smoke output: {output}")
    resolved_data = Path(os.path.realpath(os.fspath(data)))
    if output == resolved_data or resolved_data in output.parents:
        raise ValueError("results output must not be written under the read-only data root")
    config, budget = _load_contract(prior_path, simulation_path)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    inputs_dir = output / "inputs"
    inputs_dir.mkdir()
    (inputs_dir / prior_path.name).write_bytes(prior_path.read_bytes())
    (inputs_dir / simulation_path.name).write_bytes(simulation_path.read_bytes())
    config_refs = {
        f"inputs/{prior_path.name}": sha256_file(inputs_dir / prior_path.name),
        f"inputs/{simulation_path.name}": sha256_file(inputs_dir / simulation_path.name),
    }
    provenance = {
        "schema_version": 1,
        "experiment": "SBI_0.1C",
        "dataset_role": "Joule-adapted",
        "scope": "issue38_round0_track_b_b1_pure_synthetic_prior_forward_seed_smoke",
        "created_utc": _utc_now(),
        "git_commit": os.getenv("BETABATTERY_GIT_COMMIT"),
        "config_sha256": config_refs,
        "source_sha256": _source_digests(),
        "sampling": {
            "candidate_count": FIXED_ATTEMPT_COUNT,
            "seed": FIXED_SEED,
            "prior_sampler": "identification_11d.sbi_0p1c_prior.sample_prior",
            "bit_generator": "PCG64 / numpy.default_rng",
            "uses_real_cells": False,
            "replace_failed_candidates": False,
            "retries": 0,
            "refills": 0,
        },
        "forward_recipe": {
            "solver": budget["solver"],
            "output_period_s": budget["output_period_s"],
            "protocol": config["protocol"],
            "artificial_attempt_timeout_s": None,
            "terminal_ledger": "attempt_ledger.json",
        },
        "runtime": dict(runtime or {}),
        "sealed_cells_accessed": [],
        "test48_read": False,
        "heldout_cells_excluded_verified": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "release_ready": False,
        "exact_waveform_match": False,
    }
    _write_json_atomic(output / "provenance.json", provenance)

    theta, sampling = sample_prior(
        config, FIXED_ATTEMPT_COUNT, seed=FIXED_SEED, max_proposals=budget["max_proposals"]
    )
    theta = np.asarray(theta, dtype="<f8")
    candidates_dir = output / "candidates"
    candidates_dir.mkdir()
    theta_path = candidates_dir / "theta_11d.npy"
    _write_npy_atomic(theta_path, theta)
    candidate_manifest = {
        "schema_version": 1,
        "candidate_count": FIXED_ATTEMPT_COUNT,
        "theta_shape": list(theta.shape),
        "theta_dtype": str(theta.dtype),
        "seed": FIXED_SEED,
        "sampling_report": sampling,
        "candidate_theta_sha256": sha256_file(theta_path),
        "parents_sha256": {
            "provenance.json": sha256_file(output / "provenance.json"),
            **config_refs,
        },
    }
    _write_json_atomic(candidates_dir / "manifest.json", candidate_manifest)

    attempts_dir = output / "attempts"
    attempts_dir.mkdir()
    ledger_path = output / "attempt_ledger.json"
    records: list[dict[str, Any]] = []
    completed_observations: dict[int, np.ndarray] = {}
    forward_phase_start = time.perf_counter()
    for candidate_id, coordinates in enumerate(theta):
        attempt_start = time.perf_counter()
        record: dict[str, Any] = {
            "candidate_id": candidate_id,
            "theta_sha256": hashlib.sha256(np.asarray(coordinates, dtype="<f8").tobytes()).hexdigest(),
            "attempt_started_utc": _utc_now(),
            "status": "forward_failed",
            "retry_count": 0,
            "refill_count": 0,
        }
        try:
            result = run_dfn(coordinates.copy(), config, budget)
            observation = np.asarray(result["observation"], dtype=np.float32)
            if observation.shape != (100, 2) or not np.isfinite(observation).all():
                raise ValueError("forward runner returned an invalid (100,2) float32 Q-V encoding")
            if observation.dtype != np.float32:
                raise ValueError(f"forward Q-V dtype changed: {observation.dtype}")
            artifact = attempts_dir / f"attempt_{candidate_id:03d}.npz"
            _simulation_artifact(artifact, candidate_id, coordinates, result)
            completed_observations[candidate_id] = observation.copy()
            record.update(
                status="completed",
                diagnostics=result["diagnostics"],
                artifact=artifact.relative_to(output).as_posix(),
                artifact_sha256=sha256_file(artifact),
            )
        except ForwardModelFailure as error:
            record.update(error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        except Exception as error:
            record.update(error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        record["elapsed_s"] = time.perf_counter() - attempt_start
        record["attempt_finished_utc"] = _utc_now()
        records.append(record)
        _write_json_atomic(
            ledger_path,
            {
                "schema_version": 1,
                "status": "running" if len(records) < FIXED_ATTEMPT_COUNT else "all_attempts_terminal",
                "candidate_count": FIXED_ATTEMPT_COUNT,
                "attempted_count": len(records),
                "retry_count": 0,
                "refill_count": 0,
                "parents_sha256": {
                    "candidates/manifest.json": sha256_file(candidates_dir / "manifest.json"),
                    "candidates/theta_11d.npy": sha256_file(theta_path),
                },
                "attempts": records,
            },
        )
        print(json.dumps({"candidate_id": candidate_id, "status": record["status"], "elapsed_s": record["elapsed_s"]}), flush=True)

    forward_phase_wall_s = time.perf_counter() - forward_phase_start
    if not validate_fixed_attempt_ledger(records):
        raise RuntimeError("fixed-attempt ledger is incomplete or contains duplicate/refilled IDs")
    # This is the gate: no observation loader is called until all 64 attempts are terminal.
    if len(records) != FIXED_ATTEMPT_COUNT or any(row["status"] not in TERMINAL_STATUSES for row in records):
        raise RuntimeError("RPT100 observations cannot be opened before all prior forwards terminate")

    observations_dir = output / "observations"
    observations_dir.mkdir()
    # Validate the entire fixed set before opening even the first observation.
    preflight_paths = preflight_dev51_rpt100_paths(data)
    observation_entries: dict[str, Any] = {}
    observed_qv: dict[int, np.ndarray] = {}
    for cell_id in (55, 71, 54):
        qv, source_path = load_dev51_observation(data, cell_id=cell_id, rpt_cycle=100, cohort="dev51")
        if source_path != preflight_paths[cell_id]:
            raise RuntimeError(f"pre-open observation path changed for cell {cell_id}")
        observed_qv[cell_id] = qv
        artifact = observations_dir / f"cell_{cell_id}_rpt100_qv.npy"
        _write_npy_atomic(artifact, qv)
        observation_entries[str(cell_id)] = {
            "cell_id": cell_id,
            "action": CELL_ACTIONS[cell_id],
            "rpt_cycle": 100,
            "source_realpath": os.path.realpath(os.fspath(source_path)),
            "source_sha256": sha256_file(source_path),
            "artifact": artifact.relative_to(output).as_posix(),
            "artifact_sha256": sha256_file(artifact),
            "endpoint_capacity_ah": float(qv[-1, 0]) * float(config["protocol"]["nominal_capacity_ah"]),
            "encoding": "float32 (100,2), [Q_Ah/3.5,(V_V-2.5)/1.7]",
        }
    observation_manifest = {
        "schema_version": 1,
        "status": "opened_after_all_forward_attempts_terminal",
        "all_64_attempts_terminal_before_open": True,
        "allowed_cell_ids": [55, 71, 54],
        "heldout_cells_excluded_verified": False,
        "sealed_cells_accessed": [],
        "test48_read": False,
        "observations": observation_entries,
        "parents_sha256": {"attempt_ledger.json": sha256_file(ledger_path)},
    }
    observation_manifest_path = observations_dir / "manifest.json"
    _write_json_atomic(observation_manifest_path, observation_manifest)

    cells_result: dict[str, Any] = {}
    replays_dir = output / "replays"
    replays_dir.mkdir()
    for cell_id in (55, 71, 54):
        measured = observed_qv[cell_id]
        scores = []
        for candidate_id in sorted(completed_observations):
            metrics = qv_pair_metrics(measured, completed_observations[candidate_id], config)
            scores.append({
                "candidate_id": candidate_id,
                "qv_rmse_v": float(metrics["voltage_rmse_v"]),
                "common_capacity_point_count": int(metrics["common_capacity_point_count"]),
                "capacity_error_mah": float(metrics["capacity_delta_ah"] * 1000.0),
                "abs_capacity_error_mah": float(abs(metrics["capacity_delta_ah"]) * 1000.0),
            })
        cell_record: dict[str, Any] = {
            "cell_id": cell_id,
            "action": CELL_ACTIONS[cell_id],
            "measured_rpt100_capacity_ah": observation_entries[str(cell_id)]["endpoint_capacity_ah"],
            "candidate_scores": scores,
            "selected_candidate_id": None,
            "selection_basis": "no_completed_candidate_available",
            "selected_candidate_diagnostic_only": True,
            "qv_rmse": None,
            "independent_replay_capacity_ah": None,
            "independent_replay_signed_error_mah": None,
            "independent_replay_error_mah": None,
            "m1_passed": False,
            "replay_status": "not_run_no_completed_candidate",
            "replay_elapsed_s": None,
            "replay_artifact": None,
            "replay_artifact_sha256": None,
        }
        if scores:
            selected, diagnostic_only = rank_point_seed(scores)
            candidate_id = int(selected["candidate_id"])
            cell_record.update(
                selected_candidate_id=candidate_id,
                selection_basis=(
                    "within_5_mAh_ranked_by_common_capacity_qv_rmse_capacity_error_candidate_id"
                    if not diagnostic_only
                    else "diagnostic_only_closest_capacity_then_common_capacity_qv_rmse_candidate_id"
                ),
                selected_candidate_diagnostic_only=diagnostic_only,
                qv_rmse=float(selected["qv_rmse_v"]),
            )
            replay_start = time.perf_counter()
            try:
                replay = run_dfn(theta[candidate_id].copy(), config, budget)
                replay_observation = np.asarray(replay["observation"], dtype=np.float32)
                replay_capacity = float(replay["diagnostics"]["endpoint_capacity_ah"])
                observed_capacity = float(cell_record["measured_rpt100_capacity_ah"])
                signed_error_mah = (replay_capacity - observed_capacity) * 1000.0
                replay_artifact = replays_dir / f"cell_{cell_id}_candidate_{candidate_id:03d}.npz"
                _simulation_artifact(replay_artifact, candidate_id, theta[candidate_id], replay)
                cell_record.update(
                    replay_status="completed",
                    independent_replay_capacity_ah=replay_capacity,
                    independent_replay_signed_error_mah=signed_error_mah,
                    independent_replay_error_mah=abs(signed_error_mah),
                    m1_passed=m1_passed(abs(signed_error_mah)),
                    replay_artifact=replay_artifact.relative_to(output).as_posix(),
                    replay_artifact_sha256=sha256_file(replay_artifact),
                    replay_diagnostics=replay["diagnostics"],
                )
            except Exception as error:
                cell_record.update(
                    replay_status="forward_failed",
                    replay_error_type=type(error).__name__,
                    replay_error=str(error),
                    replay_traceback=traceback.format_exc(),
                    m1_passed=False,
                )
            cell_record["replay_elapsed_s"] = time.perf_counter() - replay_start
        cells_result[str(cell_id)] = cell_record

    selection_path = output / "selection_replay.json"
    _write_json_atomic(
        selection_path,
        {
            "schema_version": 1,
            "selection_method": "per_cell deterministic point seed from completed prior candidates only",
            "eligible_capacity_error_threshold_mAh": "strictly less than 5",
            "rank_order": ["common_capacity_interval_qv_rmse_v", "absolute_capacity_error_mAh", "candidate_id"],
            "fallback": "if no candidate is within 5 mAh, use closest-capacity candidate and label diagnostic_only",
            "cells": cells_result,
            "parents_sha256": {
                "attempt_ledger.json": sha256_file(ledger_path),
                "observations/manifest.json": sha256_file(observation_manifest_path),
            },
        },
    )

    durations = np.asarray([float(row["elapsed_s"]) for row in records], dtype=float)
    completed_count = sum(row["status"] == "completed" for row in records)
    failed_count = FIXED_ATTEMPT_COUNT - completed_count
    per_cell_summary = {
        cell_id: {
            "selected_candidate_id": cells_result[cell_id]["selected_candidate_id"],
            "independent_replay_error_mah": cells_result[cell_id]["independent_replay_error_mah"],
            "m1_passed": bool(cells_result[cell_id]["m1_passed"]),
            "qv_rmse": cells_result[cell_id]["qv_rmse"],
            "selection_basis": cells_result[cell_id]["selection_basis"],
            "selected_candidate_diagnostic_only": cells_result[cell_id]["selected_candidate_diagnostic_only"],
            "replay_status": cells_result[cell_id]["replay_status"],
        }
        for cell_id in ("55", "71", "54")
    }
    summary: dict[str, Any] = {
        "schema_version": 1,
        "status": "completed" if len(completed_observations) else "completed_no_forward_candidates",
        "experiment": "Issue #38 Round 0 Track B B1 pure-synthetic 11D prior forward seed smoke",
        "candidate_sampling": {
            "prior_config_sha256": config_refs[f"inputs/{prior_path.name}"],
            "simulation_config_sha256": config_refs[f"inputs/{simulation_path.name}"],
            "candidate_theta_sha256": sha256_file(theta_path),
            "candidate_count": FIXED_ATTEMPT_COUNT,
            "seed": FIXED_SEED,
            "sampling_report": sampling,
            "real_cell_data_used_in_sampling": False,
        },
        "forward_recipe": {
            "solver": budget["solver"],
            "output_period_s": budget["output_period_s"],
            "artificial_timeout_s": None,
            "retries": 0,
            "refills": 0,
            "attempt_ledger_sha256": sha256_file(ledger_path),
            "forward_phase_wall_s": forward_phase_wall_s,
        },
        "observation_provenance": {
            "opened_after_all_64_attempts_terminal": True,
            "observed_cells": [55, 71, 54],
            "sealed_cells_accessed": [],
            "test48_read": False,
            "heldout_cells_excluded_verified": False,
            "observation_manifest_sha256": sha256_file(observation_manifest_path),
        },
        "key_metrics": {
            "total_attempts": FIXED_ATTEMPT_COUNT,
            "completed_attempts": completed_count,
            "failed_attempts": failed_count,
            "solver_success_rate": completed_count / FIXED_ATTEMPT_COUNT,
            "mean_sec_per_attempt": float(np.mean(durations)),
            "median_sec_per_attempt": float(np.median(durations)),
            "throughput_attempts_per_hour": FIXED_ATTEMPT_COUNT * 3600.0 / forward_phase_wall_s,
            "forward_phase_wall_s": forward_phase_wall_s,
            "per_attempt_sec": [float(item) for item in durations],
            "per_cell_m1_results": per_cell_summary,
            "sha256_chain_verified": False,
        },
        "quality_flags": {
            "heldout_cells_excluded_verified": False,
            "sealed_cells_accessed": [],
            "test48_read": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "release_ready": False,
            "exact_waveform_match": False,
        },
        "parents_sha256": {
            "attempt_ledger.json": sha256_file(ledger_path),
            "observations/manifest.json": sha256_file(observation_manifest_path),
            "selection_replay.json": sha256_file(selection_path),
        },
        "created_utc": _utc_now(),
    }
    summary["key_metrics"]["sha256_chain_verified"] = _validate_parent_chain_before_summary(
        output, summary["parents_sha256"]
    )
    if summary["key_metrics"]["sha256_chain_verified"] is not True:
        raise RuntimeError("upstream SHA-256 parent chain verification failed")
    _write_json_atomic(output / "summary.json", summary)
    summary_sha = sha256_file(output / "summary.json")
    report = _render_report(summary) + f"\n摘要文件 SHA-256：`{summary_sha}`。\n"
    _write_text_atomic(output / "report.md", report)

    files_sha256 = {
        path.relative_to(output).as_posix(): sha256_file(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "sha256_manifest.json"
    }
    _write_json_atomic(
        output / "sha256_manifest.json",
        {
            "schema_version": 1,
            "files_sha256": files_sha256,
            "report_parents_sha256": {"summary.json": summary_sha},
            "leaf_artifacts": ["summary.json", "report.md"],
            "parent_chain_root": "inputs/sbi_0p1c_prior.json + inputs/sbi_0p1c_simulation.json",
        },
    )
    summary["key_metrics"]["sha256_chain_verified"] = _validate_parent_chain(output)
    if summary["key_metrics"]["sha256_chain_verified"] is not True:
        raise RuntimeError("final SHA-256 chain or artifact manifest verification failed")
    # The verified value was serialized before final manifest creation. Since the
    # verifier confirms the serialized value and every file digest, it remains true.
    return summary


def _validate_parent_chain_before_summary(output: Path, parents: Mapping[str, str]) -> bool:
    try:
        if not verify_referenced_sha256(output, parents):
            return False
        ledger = json.loads((output / "attempt_ledger.json").read_text(encoding="utf-8"))
        if ledger.get("status") != "all_attempts_terminal" or not validate_fixed_attempt_ledger(ledger["attempts"]):
            return False
        candidate_manifest = json.loads((output / "candidates/manifest.json").read_text(encoding="utf-8"))
        if candidate_manifest.get("parents_sha256") is None:
            return False
        candidate_name = "candidates/theta_11d.npy"
        if candidate_manifest.get("candidate_theta_sha256") != sha256_file(output / candidate_name):
            return False
        observation_manifest = json.loads((output / "observations/manifest.json").read_text(encoding="utf-8"))
        if observation_manifest.get("all_64_attempts_terminal_before_open") is not True:
            return False
        for item in observation_manifest["observations"].values():
            if sha256_file(output / item["artifact"]) != item["artifact_sha256"]:
                return False
        selection = json.loads((output / "selection_replay.json").read_text(encoding="utf-8"))
        for item in selection["cells"].values():
            if item.get("replay_artifact") and sha256_file(output / item["replay_artifact"]) != item.get("replay_artifact_sha256"):
                return False
        return True
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return False

