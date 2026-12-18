"""Pure-synthetic 11D prior throughput smoke and guarded Dev51 M1 replays.

The first phase draws and solves a fixed 64-row prior sample without opening
cell observations. Only after every forward attempt is terminal does the code
open the three explicitly allowlisted Dev51 RPT100 Q-V observations.
"""

from __future__ import annotations

import csv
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
from identification_11d.startpoint_prior import sample_prior
from identification_11d.startpoint_prior import domain_diagnostics
from identification_11d.startpoint_simulation import (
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
_FORBIDDEN_PATH_PARTS = {"test48", "sac", "cell_8", "cell_9", "cell_13", "cell_69", "cell_80", "cell_77", "cell_21"}
R0_CANDIDATE_ROLE = "pure_synthetic_11d_prior_draw"
R1_CANDIDATE_ROLE = "observation_conditioned_local_candidate"
MEASURED_ROLE = "allowlisted_dev51_rpt100_observation"
ROUND1_WEIGHTS = {"capacity_error_mAh": 5.0, "common_qv_rmse_mV": 10.0}
ROUND1_OPTIMIZER = {
    "method": "deterministic_bounded_coordinate_pattern_search",
    "scaled_coordinates": "(theta-low)/(high-low), each axis in [0,1]",
    "start_count_per_cell": 3,
    "cycles": 5,
    "initial_step_scaled": 0.08,
    "step_halving_per_cycle": True,
    "coordinate_order": "registered 11D prior order",
    "directions_per_coordinate": [-1, 1],
    "out_of_domain_policy": "record_rejection_without_clipping_or_forward_solve",
    "sparse_front_rule": "retain every exact Pareto-front point; if fewer than three, add the most dispersed points with J <= 8 times the best pure-synthetic J, recording their fallback status",
}
ROUND1_PROFILE_OFFSETS = (-0.10, -0.05, 0.05, 0.10)
ROUND1_JACOBIAN_STEP = 0.01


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


def _reject_forbidden_lineage_path(path: str | Path) -> Path:
    """Resolve a candidate input path and reject sealed data/model lineage before opening it."""
    resolved = Path(os.path.realpath(os.fspath(path)))
    components = [part.lower() for part in resolved.parts]
    forbidden = set(components) & _FORBIDDEN_PATH_PARTS
    if forbidden:
        raise ValueError(f"path enters forbidden lineage: {sorted(forbidden)}")
    if any(
        component == "model" and index + 1 < len(components) and components[index + 1] in {"11d", "7d"}
        for index, component in enumerate(components)
    ):
        raise ValueError("path enters forbidden legacy model/11D or model/7D pool/posterior lineage")
    return resolved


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

    root = _reject_forbidden_lineage_path(data_root)
    expected = root / "LG_MJ1" / "observations" / f"cell_{cell_id}" / "rpt_100" / "observation_qv.npy"
    resolved = Path(os.path.realpath(os.fspath(expected)))
    resolved = _reject_forbidden_lineage_path(resolved)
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


def _fresh_independent_replay_provenance() -> dict[str, Any]:
    """Describe the one fresh solve retained in both curve and replay artifacts."""
    return {
        "solve_id": "selected_candidate_fresh_independent_forward",
        "forward_solve_count": 1,
        "fresh_relative_to_optimizer_evaluations": True,
        "identified_curve_and_independent_replay_share_solve": True,
        "independent_curve_solves": False,
        "interpretation": (
            "The identified_curve and independent_replay artifacts are two records of the same single fresh "
            "forward solve. It is independent of the optimizer evaluations, not an independent second curve solve."
        ),
    }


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
        "src/identification_11d/startpoint_prior.py",
        "src/identification_11d/startpoint_simulation.py",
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
    output = _reject_forbidden_lineage_path(Path(output_dir).expanduser().absolute())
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
            "prior_sampler": "identification_11d.startpoint_prior.sample_prior",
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


def _write_csv_atomic(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", prefix=f".{path.name}.", suffix=".tmp",
            dir=path.parent, delete=False,
        ) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _round1_scaled_coordinates(theta: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    return (np.asarray(theta, dtype=float) - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])


def _round1_theta_from_scaled(scaled: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    values = np.asarray(scaled, dtype=float)
    return bounds[:, 0] + values * (bounds[:, 1] - bounds[:, 0])


def _round1_objective(metrics: Mapping[str, Any]) -> float:
    delta_q_mAh = float(metrics["capacity_delta_ah"]) * 1000.0
    rmse_mV = float(metrics["voltage_rmse_v"]) * 1000.0
    return (delta_q_mAh / ROUND1_WEIGHTS["capacity_error_mAh"]) ** 2 + (
        rmse_mV / ROUND1_WEIGHTS["common_qv_rmse_mV"]
    ) ** 2


def _round1_is_pareto_front(scores: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    finite = [
        item for item in scores
        if np.isfinite(float(item["abs_capacity_error_mAh"]))
        and np.isfinite(float(item["common_qv_rmse_mV"]))
    ]
    ordered = sorted(
        finite,
        key=lambda item: (
            float(item["abs_capacity_error_mAh"]),
            float(item["common_qv_rmse_mV"]),
            int(item["candidate_id"]),
        ),
    )
    front: list[Mapping[str, Any]] = []
    best_rmse = float("inf")
    for item in ordered:
        rmse = float(item["common_qv_rmse_mV"])
        if rmse < best_rmse:
            front.append(item)
            best_rmse = rmse
    return front


def _round1_select_dispersed_starts(
    theta: np.ndarray,
    scores: Sequence[Mapping[str, Any]],
    *,
    bounds: np.ndarray,
    count: int = 3,
) -> list[Mapping[str, Any]]:
    """Pick deterministic, scaled-coordinate dispersed points from the Pareto front."""
    values = np.asarray(theta, dtype=float)
    prior_bounds = np.asarray(bounds, dtype=float)
    if prior_bounds.shape != (11, 2):
        raise ValueError("starting-point selection requires the registered 11D prior bounds")
    front = _round1_is_pareto_front(scores)
    finite = [
        item for item in scores
        if np.isfinite(float(item["abs_capacity_error_mAh"]))
        and np.isfinite(float(item["common_qv_rmse_mV"]))
    ]
    if len(finite) < count:
        raise ValueError(f"need {count} completed pure-synthetic candidates to seed multi-start search")
    span = prior_bounds[:, 1] - prior_bounds[:, 0]
    coords = {
        int(item["candidate_id"]): (values[int(item["candidate_id"])] - prior_bounds[:, 0]) / span
        for item in finite
    }
    objective = {
        int(item["candidate_id"]): _round1_objective({
            "capacity_delta_ah": float(item["capacity_error_ah"]),
            "voltage_rmse_v": float(item["common_qv_rmse_v"]),
        })
        for item in finite
    }
    front_ids = {int(item["candidate_id"]) for item in front}
    best_objective = min(objective.values())
    near_front = [item for item in finite if objective[int(item["candidate_id"])] <= 8.0 * best_objective]
    eligible_ids = (
        front_ids
        if len(front) >= count
        else front_ids | {int(item["candidate_id"]) for item in near_front}
    )
    eligible = [item for item in finite if int(item["candidate_id"]) in eligible_ids]
    eligible = sorted(eligible, key=lambda item: (objective[int(item["candidate_id"])], int(item["candidate_id"])))
    selected: list[Mapping[str, Any]] = []
    # Preserve every exact Pareto point when the front is sparse. Only the remaining
    # start slots use the pre-registered near-front objective cutoff.
    if len(front) < count:
        selected.extend(sorted(front, key=lambda item: (objective[int(item["candidate_id"])], int(item["candidate_id"]))))
    if not selected:
        selected.append(eligible[0])
    remaining = [item for item in eligible if int(item["candidate_id"]) not in {int(v["candidate_id"]) for v in selected}]
    while len(selected) < count:
        if not remaining:
            remaining = [item for item in finite if int(item["candidate_id"]) not in {int(v["candidate_id"]) for v in selected}]
        if not remaining:
            raise ValueError("could not select three distinct deterministic local starts")
        next_item = max(
            remaining,
            key=lambda item: (
                min(
                    float(np.linalg.norm(coords[int(item["candidate_id"])] - coords[int(chosen["candidate_id"])]))
                    for chosen in selected
                ),
                -int(item["candidate_id"]),
            ),
        )
        selected.append(next_item)
        remaining.remove(next_item)
    return [
        dict(item,
             pareto_front_member=int(item["candidate_id"]) in front_ids,
             start_selection_basis=(
                 "exact_capacity_vs_qv_pareto_front"
                 if int(item["candidate_id"]) in front_ids
                 else "dispersed_near_front_fallback_J_within_8x_best"
             ))
        for item in selected
    ]


def _round1_curve_arrays(qv: np.ndarray, nominal_capacity_ah: float) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(qv, dtype=float)
    if values.shape != (100, 2) or not np.isfinite(values).all():
        raise ValueError("Q-V curve must be finite with shape (100,2)")
    return values[:, 0] * float(nominal_capacity_ah), 2.5 + 1.7 * values[:, 1]


def _round1_observation_scores(
    *,
    cell_id: int,
    measured: np.ndarray,
    candidate_qv: Sequence[np.ndarray],
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    scores: list[dict[str, Any]] = []
    for candidate_id, simulated in enumerate(candidate_qv):
        metrics = qv_pair_metrics(measured, simulated, config)
        scores.append({
            "candidate_id": int(candidate_id),
            "cell_id": int(cell_id),
            "candidate_role": R0_CANDIDATE_ROLE,
            "capacity_error_ah": float(metrics["capacity_delta_ah"]),
            "capacity_error_mAh": float(metrics["capacity_delta_ah"] * 1000.0),
            "abs_capacity_error_mAh": float(abs(metrics["capacity_delta_ah"]) * 1000.0),
            "common_qv_rmse_v": float(metrics["voltage_rmse_v"]),
            "common_qv_rmse_mV": float(metrics["voltage_rmse_v"] * 1000.0),
            "common_capacity_point_count": int(metrics["common_capacity_point_count"]),
            "common_capacity_point_fraction": float(metrics["common_capacity_point_fraction"]),
            "full_measured_capacity_covered": bool(metrics["full_measured_capacity_covered"]),
            "objective_J": float(_round1_objective(metrics)),
        })
    return scores


def _round1_exploratory_associations(theta: np.ndarray, qv: np.ndarray, capacity_ah: np.ndarray) -> dict[str, Any]:
    """Rank associations to synthetic capacity and voltage-shape PCs; descriptive only."""
    from scipy.stats import rankdata

    values = np.asarray(theta, dtype=float)
    curves = np.asarray(qv, dtype=float)
    if values.shape != (FIXED_ATTEMPT_COUNT, 11) or curves.shape != (FIXED_ATTEMPT_COUNT, 100, 2):
        raise ValueError("exploratory associations require all 64 pure-synthetic 11D/Q-V records")
    centered_voltage = curves[:, :, 1] - curves[:, :, 1].mean(axis=0, keepdims=True)
    u, singular_values, _ = np.linalg.svd(centered_voltage, full_matrices=False)
    pc_scores = u[:, :3] * singular_values[:3]

    def corr(left: np.ndarray, right: np.ndarray) -> float | None:
        left_rank, right_rank = rankdata(left), rankdata(right)
        if np.std(left_rank) == 0 or np.std(right_rank) == 0:
            return None
        result = float(np.corrcoef(left_rank, right_rank)[0, 1])
        return result if np.isfinite(result) else None

    names = [item["name"] for item in load_config(ROOT / "configs/sbi_0p1c_prior.json")["prior"]["parameters"]]
    associations = []
    for index, name in enumerate(names):
        associations.append({
            "parameter_index": index,
            "parameter_name": name,
            "candidate_role": R0_CANDIDATE_ROLE,
            "spearman_capacity_ah": corr(values[:, index], capacity_ah),
            "spearman_qv_shape_pc1": corr(values[:, index], pc_scores[:, 0]),
            "spearman_qv_shape_pc2": corr(values[:, index], pc_scores[:, 1]),
            "spearman_qv_shape_pc3": corr(values[:, index], pc_scores[:, 2]),
        })
    return {
        "schema_version": 1,
        "analysis_role": R0_CANDIDATE_ROLE,
        "scope": "exploratory_association_of_64_converged_pure_synthetic_prior_draws",
        "n_converged": FIXED_ATTEMPT_COUNT,
        "qv_shape_representation": "PCA scores of the 100 encoded voltage values across normalized capacity",
        "pca_singular_values": singular_values[:3].tolist(),
        "associations": associations,
        "interpretation_limit": "Exploratory finite-sample associations only; 64 prior draws do not establish global sensitivity, causal effects, or identifiability.",
    }


def _round1_load_pure_synthetic_round0(r0_root: Path, config: Mapping[str, Any]) -> tuple[np.ndarray, list[np.ndarray], list[dict[str, Any]], dict[str, str]]:
    r0_root = _reject_forbidden_lineage_path(r0_root)
    if r0_root.name != "track_b_b1_smoke" or r0_root.parent.name != "issue-38-round0":
        raise ValueError("Round 1 accepts only the registered issue-38-round0/track_b_b1_smoke source")
    if not _validate_parent_chain(r0_root):
        raise ValueError(f"Round 0 SHA-256 chain failed: {r0_root}")
    provenance = json.loads((r0_root / "provenance.json").read_text(encoding="utf-8"))
    if (provenance.get("sampling", {}).get("uses_real_cells") is not False
            or provenance.get("sampling", {}).get("candidate_count") != FIXED_ATTEMPT_COUNT
            or provenance.get("sampling", {}).get("retries") != 0
            or provenance.get("sampling", {}).get("refills") != 0
            or provenance.get("sealed_cells_accessed") != []
            or provenance.get("test48_read") is not False):
        raise ValueError("Round 0 source is not the registered fixed pure-synthetic 64-draw dataset")
    ledger = json.loads((r0_root / "attempt_ledger.json").read_text(encoding="utf-8"))
    attempts = ledger.get("attempts", [])
    if not validate_fixed_attempt_ledger(attempts) or any(item["status"] != "completed" for item in attempts):
        raise ValueError("Round 1 requires all 64 Round 0 pure-synthetic forwards to be converged")
    theta = np.load(r0_root / "candidates/theta_11d.npy", allow_pickle=False)
    if theta.shape != (FIXED_ATTEMPT_COUNT, 11) or not domain_diagnostics(theta, config)["valid"].all():
        raise ValueError("Round 0 candidates are not all in the registered joint physical prior")
    qv: list[np.ndarray] = []
    capacities = np.full(FIXED_ATTEMPT_COUNT, np.nan, dtype=float)
    for candidate_id, record in enumerate(attempts):
        artifact = r0_root / record["artifact"]
        if sha256_file(artifact) != record["artifact_sha256"]:
            raise ValueError(f"Round 0 pure-synthetic artifact hash failed for candidate {candidate_id}")
        with np.load(artifact, allow_pickle=False) as data:
            if (int(data["candidate_id"]) != candidate_id
                    or not np.array_equal(data["theta"], theta[candidate_id])
                    or data["observation_qv"].shape != (100, 2)
                    or not np.isfinite(data["observation_qv"]).all()):
                raise ValueError(f"Round 0 pure-synthetic artifact identity failed for candidate {candidate_id}")
            curve = np.asarray(data["observation_qv"], dtype=np.float32).copy()
            columns = [str(item) for item in data["trace_columns"].tolist()]
            if "capacity_ah" not in columns:
                raise ValueError(f"Round 0 trace lacks capacity_ah for candidate {candidate_id}")
            capacities[candidate_id] = float(data["trace_values"][-1, columns.index("capacity_ah")])
            qv.append(curve)
    parent_names = (
        "inputs/sbi_0p1c_prior.json", "inputs/sbi_0p1c_simulation.json",
        "provenance.json", "candidates/theta_11d.npy", "candidates/manifest.json",
        "attempt_ledger.json", "observations/manifest.json", "selection_replay.json",
        "sha256_manifest.json",
    )
    parents = {name: sha256_file(r0_root / name) for name in parent_names}
    return np.asarray(theta, dtype=float), qv, [dict(item) for item in attempts], {
        **{f"round0/{name}": digest for name, digest in parents.items()},
        "round0_capacity_vector_sha256": hashlib.sha256(np.asarray(capacities, dtype="<f8").tobytes()).hexdigest(),
    }


def prepare_track_b1_identification(
    *,
    output_dir: str | Path,
    round0_root: str | Path,
    data_root: str | Path,
    prior_config_path: str | Path = ROOT / "configs/sbi_0p1c_prior.json",
    simulation_config_path: str | Path = ROOT / "configs/sbi_0p1c_simulation.json",
    commit_sha: str | None = None,
) -> dict[str, Any]:
    """Pre-register Round 1 inputs, three dispersed starts per cell and the synthetic bracket.

    This preparation command reads no disallowed lineage and performs no DFN solve.
    It verifies the complete Round 0 synthetic ledger before preflighting all three
    allowlisted RPT100 realpaths and opening any measurement.
    """
    output = _reject_forbidden_lineage_path(Path(output_dir).expanduser().absolute())
    data = Path(data_root).expanduser().absolute()
    r0 = Path(round0_root).expanduser().resolve(strict=True)
    prior_path = Path(prior_config_path).resolve(strict=True)
    simulation_path = Path(simulation_config_path).resolve(strict=True)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite Round 1 output: {output}")
    resolved_data = Path(os.path.realpath(os.fspath(data)))
    if output == resolved_data or resolved_data in output.parents:
        raise ValueError("results output must not be written under the read-only data root")
    config, budget = _load_contract(prior_path, simulation_path)
    # Resolve and validate the whole positive allowlist before Round 0 chain validation
    # reads its archived copies of these real observations.
    preflight_paths = preflight_dev51_rpt100_paths(data)
    theta, candidate_qv, attempts, r0_parents = _round1_load_pure_synthetic_round0(r0, config)
    candidate_capacities = np.asarray([
        float(record["diagnostics"]["endpoint_capacity_ah"]) for record in attempts
    ], dtype=float)
    output.mkdir(parents=True)
    data_dir = output / "data"
    figures_dir = output / "figures"
    data_dir.mkdir()
    figures_dir.mkdir()
    observations: dict[int, np.ndarray] = {}
    observation_parents: dict[str, str] = {}
    for cell_id in (55, 71, 54):
        measured, source_path = load_dev51_observation(data, cell_id=cell_id, rpt_cycle=100, cohort="dev51")
        if source_path != preflight_paths[cell_id]:
            raise RuntimeError(f"pre-open RPT100 path changed for cell {cell_id}")
        archived_path = r0 / "observations" / f"cell_{cell_id}_rpt100_qv.npy"
        archived = np.load(archived_path, allow_pickle=False)
        if not np.array_equal(measured, archived):
            raise ValueError(f"current Dev51 RPT100 data differ from the hash-bound Round 0 observation for cell {cell_id}")
        observations[cell_id] = np.asarray(measured, dtype=np.float32)
        observation_parents[f"cell_{cell_id}_source_sha256"] = sha256_file(source_path)
        observation_parents[f"round0/observations/cell_{cell_id}_rpt100_qv.npy"] = sha256_file(archived_path)

    prior_bounds = np.asarray([[item["low"], item["high"]] for item in config["prior"]["parameters"]], dtype=float)
    valid_domain = domain_diagnostics(theta, config)
    score_rows: list[dict[str, Any]] = []
    per_cell_inputs: dict[int, dict[str, Any]] = {}
    bracket_report: dict[str, Any] = {}
    score_csv_rows: list[dict[str, Any]] = []
    for cell_id in (55, 71, 54):
        measured = observations[cell_id]
        scores = _round1_observation_scores(
            cell_id=cell_id, measured=measured, candidate_qv=candidate_qv, config=config
        )
        score_rows.extend(scores)
        for item in scores:
            score_csv_rows.append({**item, "theta_11d": json.dumps(theta[int(item["candidate_id"])].tolist())})
        target_capacity = float(measured[-1, 0]) * float(config["protocol"]["nominal_capacity_ah"])
        under = [index for index, capacity in enumerate(candidate_capacities) if capacity <= target_capacity]
        over = [index for index, capacity in enumerate(candidate_capacities) if capacity >= target_capacity]
        lower_id = max(under, key=lambda index: (candidate_capacities[index], -index)) if under else None
        upper_id = min(over, key=lambda index: (candidate_capacities[index], index)) if over else None
        bracket_report[str(cell_id)] = {
            "candidate_role": R0_CANDIDATE_ROLE,
            "target_capacity_ah": target_capacity,
            "capacity_bracketed_by_round0_draws": lower_id is not None and upper_id is not None,
            "lower_draw": None if lower_id is None else {
                "candidate_id": int(lower_id), "capacity_ah": float(candidate_capacities[lower_id]),
                "theta_n_init": float(theta[lower_id, 9]), "theta_p_init": float(theta[lower_id, 10]),
                "ocv_v": float(valid_domain["ocv_v"][lower_id]), "joint_geometry_ocv_valid": bool(valid_domain["valid"][lower_id]),
            },
            "upper_draw": None if upper_id is None else {
                "candidate_id": int(upper_id), "capacity_ah": float(candidate_capacities[upper_id]),
                "theta_n_init": float(theta[upper_id, 9]), "theta_p_init": float(theta[upper_id, 10]),
                "ocv_v": float(valid_domain["ocv_v"][upper_id]), "joint_geometry_ocv_valid": bool(valid_domain["valid"][upper_id]),
            },
            "bracket_interpretation": "Empirical capacity bracket from valid Round 0 11D prior draws; the two bracket draws can differ on other 9 coordinates and are not a ceteris-paribus stoichiometry sweep.",
        }
        starts = _round1_select_dispersed_starts(
            theta, scores, bounds=prior_bounds, count=ROUND1_OPTIMIZER["start_count_per_cell"]
        )
        base_score = min(
            scores,
            key=lambda item: (
                float(item["abs_capacity_error_mAh"]),
                float(item["common_qv_rmse_mV"]),
                int(item["candidate_id"]),
            ),
        )
        bracket_base_id = int(base_score["candidate_id"])
        bracket_base = theta[bracket_base_id].copy()
        n_grid = np.linspace(prior_bounds[9, 0], prior_bounds[9, 1], 31)
        p_grid = np.linspace(prior_bounds[10, 0], prior_bounds[10, 1], 31)
        stoich_grid = []
        for n_value in n_grid:
            for p_value in p_grid:
                proposal = bracket_base.copy()
                proposal[9], proposal[10] = n_value, p_value
                stoich_grid.append(proposal)
        stoich_grid_array = np.asarray(stoich_grid, dtype=float)
        stoich_domain = domain_diagnostics(stoich_grid_array, config)
        feasible_grid = stoich_grid_array[stoich_domain["valid"]]
        if len(feasible_grid) == 0:
            raise ValueError(f"no feasible theta_n_init/theta_p_init bracket points for cell {cell_id}")
        # Orient the bracket axis using only exploratory prior-draw capacity associations;
        # every selected endpoint is then rechecked against joint geometry and OCV.
        from scipy.stats import rankdata
        capacity_ranks = rankdata(candidate_capacities)
        n_rank_corr = float(np.corrcoef(rankdata(theta[:, 9]), capacity_ranks)[0, 1])
        p_rank_corr = float(np.corrcoef(rankdata(theta[:, 10]), capacity_ranks)[0, 1])
        if not np.isfinite(n_rank_corr):
            n_rank_corr = 1.0
        if not np.isfinite(p_rank_corr):
            p_rank_corr = 0.0
        scaled_stoich = (feasible_grid[:, 9:11] - prior_bounds[9:11, 0]) / (
            prior_bounds[9:11, 1] - prior_bounds[9:11, 0]
        )
        direction = np.asarray([n_rank_corr, p_rank_corr], dtype=float)
        if np.linalg.norm(direction) == 0:
            direction = np.asarray([1.0, 0.0])
        projected = scaled_stoich @ direction
        low_bracket = feasible_grid[int(np.argmin(projected))]
        high_bracket = feasible_grid[int(np.argmax(projected))]
        fixed_other_bracket = {
            "candidate_role": R1_CANDIDATE_ROLE,
            "base_candidate_id": bracket_base_id,
            "base_candidate_role": R0_CANDIDATE_ROLE,
            "fixed_other_coordinate_indices": list(range(9)),
            "capacity_orientation_spearman_theta_n": n_rank_corr,
            "capacity_orientation_spearman_theta_p": p_rank_corr,
            "selected_endpoints_are_joint_domain_valid": True,
            "target_capacity_ah": target_capacity,
            "lower_projected_endpoint_theta_11d": low_bracket.tolist(),
            "upper_projected_endpoint_theta_11d": high_bracket.tolist(),
            "endpoint_selection": "feasible theta_n_init/theta_p_init grid extrema along exploratory 64-draw capacity association direction; first 9 coordinates fixed to the closest-capacity Round 0 draw",
            "capacity_bracketed_after_cpucompute_forward_solves": False,
        }
        before_path = r0 / "replays" / f"cell_{cell_id}_candidate_036.npz"
        before_sha = sha256_file(before_path)
        if before_sha != json.loads((r0 / "sha256_manifest.json").read_text(encoding="utf-8"))["files_sha256"].get(
            f"replays/cell_{cell_id}_candidate_036.npz"
        ):
            raise ValueError(f"Round 0 diagnostic #36 replay hash failed for cell {cell_id}")
        with np.load(before_path, allow_pickle=False) as before:
            if int(before["candidate_id"]) != 36:
                raise ValueError("Round 0 before curve is not diagnostic candidate #36")
            before_trace_values = np.asarray(before["trace_values"], dtype="<f8")
            before_trace_columns = np.asarray(before["trace_columns"], dtype="U64")
            before_trace_phase = np.asarray(before["trace_phase"], dtype="U8")
            before_qv = np.asarray(before["observation_qv"], dtype=np.float32)
            before_theta = np.asarray(before["theta"], dtype="<f8")
        metrics36 = qv_pair_metrics(measured, before_qv, config)
        input_npz = data_dir / f"cell_{cell_id}_prepared_inputs.npz"
        _write_npz_atomic(
            input_npz,
            cell_id=np.asarray(cell_id, dtype=np.int64),
            action=np.asarray(CELL_ACTIONS[cell_id]),
            candidate_roles=np.asarray([R0_CANDIDATE_ROLE, R1_CANDIDATE_ROLE, MEASURED_ROLE], dtype="U48"),
            start_candidate_ids=np.asarray([int(item["candidate_id"]) for item in starts], dtype=np.int64),
            start_theta_11d=np.asarray([theta[int(item["candidate_id"])] for item in starts], dtype="<f8"),
            stoichiometry_bracket_theta_11d=np.asarray([low_bracket, high_bracket], dtype="<f8"),
            stoichiometry_bracket_base_candidate_id=np.asarray(bracket_base_id, dtype=np.int64),
            measured_qv=np.asarray(measured, dtype=np.float32),
            round0_before_candidate_id=np.asarray(36, dtype=np.int64),
            round0_before_theta=np.asarray(before_theta, dtype="<f8"),
            round0_before_observation_qv=before_qv,
            round0_before_trace_values=before_trace_values,
            round0_before_trace_columns=before_trace_columns,
            round0_before_trace_phase=before_trace_phase,
        )
        input_json = {
            "schema_version": 1,
            "cell_id": cell_id,
            "action": CELL_ACTIONS[cell_id],
            "candidate_roles": {
                "round0_starts": R0_CANDIDATE_ROLE,
                "round1_candidates": R1_CANDIDATE_ROLE,
                "measurement": MEASURED_ROLE,
            },
            "prepared_input_artifact": input_npz.relative_to(output).as_posix(),
            "prepared_input_sha256": sha256_file(input_npz),
            "measured_observation_source_realpath": os.path.realpath(os.fspath(preflight_paths[cell_id])),
            "measured_observation_source_sha256": observation_parents[f"cell_{cell_id}_source_sha256"],
            "round0_before_candidate_id": 36,
            "round0_before_artifact_sha256": before_sha,
            "round0_before_metrics": {
                "capacity_error_ah": float(metrics36["capacity_delta_ah"]),
                "capacity_error_mAh": float(metrics36["capacity_delta_ah"] * 1000.0),
                "common_qv_rmse_v": float(metrics36["voltage_rmse_v"]),
                "common_qv_rmse_mV": float(metrics36["voltage_rmse_v"] * 1000.0),
                "common_capacity_point_count": int(metrics36["common_capacity_point_count"]),
            },
            "starts": [
                {
                    "start_index": index,
                    "candidate_id": int(item["candidate_id"]),
                    "candidate_role": R0_CANDIDATE_ROLE,
                    "pareto_front_member": bool(item["pareto_front_member"]),
                    "start_selection_basis": item["start_selection_basis"],
                    "theta_11d": theta[int(item["candidate_id"])].tolist(),
                    "capacity_error_mAh": float(item["capacity_error_mAh"]),
                    "common_qv_rmse_mV": float(item["common_qv_rmse_mV"]),
                    "objective_J": float(item["objective_J"]),
                }
                for index, item in enumerate(starts)
            ],
            "stoichiometry_bracket": bracket_report[str(cell_id)],
            "fixed_other_coordinate_stoichiometry_bracket": fixed_other_bracket,
        }
        _write_json_atomic(data_dir / f"cell_{cell_id}_prepared.json", input_json)
        per_cell_inputs[cell_id] = input_json

    score_fields = [
        "cell_id", "candidate_role", "candidate_id", "capacity_error_ah", "capacity_error_mAh",
        "abs_capacity_error_mAh", "common_qv_rmse_v", "common_qv_rmse_mV",
        "common_capacity_point_count", "common_capacity_point_fraction",
        "full_measured_capacity_covered", "objective_J", "theta_11d",
    ]
    _write_csv_atomic(data_dir / "round0_candidate_scores.csv", score_fields, score_csv_rows)
    associations = _round1_exploratory_associations(
        theta,
        np.asarray(candidate_qv, dtype=np.float32),
        candidate_capacities,
    )
    _write_json_atomic(data_dir / "exploratory_64_draw_associations.json", associations)
    _write_json_atomic(data_dir / "stoichiometry_capacity_brackets.json", {
        "schema_version": 1,
        "candidate_role": R0_CANDIDATE_ROLE,
        "source": "Round 0 converged pure-synthetic 64-draw ledger and traces",
        "domain_check": "all theta_n_init/theta_p_init rows passed registered box, joint geometry and OCV [2.5,4.2] V diagnostics",
        "cells": bracket_report,
    })
    parent_files = {
        **r0_parents,
        "configs/sbi_0p1c_prior.json": sha256_file(prior_path),
        "configs/sbi_0p1c_simulation.json": sha256_file(simulation_path),
        "src/identification_11d/issue38_track_b_seed.py": sha256_file(ROOT / "src/identification_11d/issue38_track_b_seed.py"),
        "src/identification_11d/startpoint_prior.py": sha256_file(ROOT / "src/identification_11d/startpoint_prior.py"),
        "src/identification_11d/startpoint_simulation.py": sha256_file(ROOT / "src/identification_11d/startpoint_simulation.py"),
        "scripts/joule_mj1_issue38_track_b_seed.py": sha256_file(ROOT / "scripts/joule_mj1_issue38_track_b_seed.py"),
        **observation_parents,
    }
    data_files = {
        path.relative_to(output).as_posix(): sha256_file(path)
        for path in sorted(output.rglob("*")) if path.is_file()
    }
    manifest = {
        "schema_version": 1,
        "experiment": "Issue #38 Round 1 Track B 11D local identification",
        "created_utc": _utc_now(),
        "worktree_path": str(ROOT),
        "git_commit": commit_sha or os.getenv("BETABATTERY_GIT_COMMIT"),
        "candidate_roles": [R0_CANDIDATE_ROLE, R1_CANDIDATE_ROLE, MEASURED_ROLE],
        "r0_dataset_role": R0_CANDIDATE_ROLE,
        "r1_dataset_role": R1_CANDIDATE_ROLE,
        "allowed_observed_cells": [55, 71, 54],
        "allowed_rpt_cycle": 100,
        "observation_preopen_guard": "positive Dev51 allowlist plus realpath/symlink resolution for the full 55/71/54 set before any raw observation loader call",
        "round0": {
            "root": str(r0),
            "candidate_count": FIXED_ATTEMPT_COUNT,
            "converged_count": sum(record["status"] == "completed" for record in attempts),
            "all_fixed_attempts_terminal": True,
            "new_pure_synthetic_batch": {"sample_count": 0, "seed": None, "goal": "not needed; observed capacities are bracketed by the existing 64 converged draws"},
        },
        "registered_objective": {
            "formula": "J(theta)=(delta_Q_mAh/5.0)^2+(RMSE_V_common_mV/10.0)^2",
            "capacity_weight_mAh": 5.0,
            "common_voltage_rmse_weight_mV": 10.0,
            "capacity_definition": "simulated endpoint Ah minus measured RPT100 endpoint Ah; full-curve capacity error",
            "qv_definition": "voltage RMSE interpolated in absolute Ah over measured points within the common simulated/measured coverage segment",
            "uncovered_and_excess_tails_reported": True,
        },
        "pre_registered_optimizer": ROUND1_OPTIMIZER,
        "pre_registered_jacobian_step_scaled": ROUND1_JACOBIAN_STEP,
        "pre_registered_conditional_profile_offsets_scaled": list(ROUND1_PROFILE_OFFSETS),
        "parent_sha256": parent_files,
        "prepared_data_files_sha256": data_files,
        "quality_flags": {
            "heldout_cells_excluded_verified": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "release_ready": False,
            "exact_waveform_match": False,
            "test48_read": False,
            "sac_read": False,
            "cell_8_read": False,
        },
    }
    _write_json_atomic(data_dir / "prepared_manifest.json", manifest)
    manifest["prepared_manifest_sha256"] = sha256_file(data_dir / "prepared_manifest.json")
    return manifest


class _Round1ObjectiveRecorder:
    """One no-cache objective solve per evaluation; every rejection and failure is retained."""

    def __init__(self, *, cell_id: int, measured: np.ndarray, config: Mapping[str, Any], budget: Mapping[str, Any],
                 bounds: np.ndarray, work_dir: Path, prepared_manifest_sha256: str):
        self.cell_id = cell_id
        self.measured = np.asarray(measured, dtype=np.float32)
        self.config = config
        self.budget = budget
        self.bounds = np.asarray(bounds, dtype=float)
        self.work_dir = work_dir
        self.prepared_manifest_sha256 = prepared_manifest_sha256
        self.ledger_path = work_dir / "local_evaluation_ledger.json"
        self.records: list[dict[str, Any]] = []
        self.counter = 0

    def _persist(self, *, state: str) -> None:
        _write_json_atomic(self.ledger_path, {
            "schema_version": 1,
            "cell_id": self.cell_id,
            "candidate_role": R1_CANDIDATE_ROLE,
            "status": state,
            "prepared_manifest_sha256": self.prepared_manifest_sha256,
            "objective_weights": ROUND1_WEIGHTS,
            "evaluation_count": len(self.records),
            "evaluations": self.records,
        })

    def evaluate(self, theta: np.ndarray, *, stage: str) -> tuple[float, dict[str, Any] | None, int]:
        evaluation_id = self.counter
        self.counter += 1
        coordinates = np.asarray(theta, dtype=float)
        started = time.perf_counter()
        record: dict[str, Any] = {
            "evaluation_id": evaluation_id,
            "stage": stage,
            "candidate_role": R1_CANDIDATE_ROLE,
            "theta_11d": coordinates.tolist(),
            "status": "pending",
        }
        try:
            if coordinates.shape != (11,) or not np.isfinite(coordinates).all():
                record.update(status="domain_rejected", rejection_reason="nonfinite_or_wrong_shape", objective_J=None)
                self.records.append(record)
                record["elapsed_s"] = time.perf_counter() - started
                self._persist(state="running")
                return float("inf"), None, evaluation_id
            domain = domain_diagnostics(coordinates[None, :], self.config)
            record["domain_diagnostics"] = {
                "valid": bool(domain["valid"][0]),
                "outside_box": bool(domain["outside_box"][0]),
                "outside_geometry": bool(domain["outside_geometry"][0]),
                "outside_ocv": bool(domain["outside_ocv"][0]),
                "ocv_v": float(domain["ocv_v"][0]) if np.isfinite(domain["ocv_v"][0]) else None,
            }
            if not domain["valid"][0]:
                record.update(status="domain_rejected", rejection_reason="joint_prior_box_geometry_or_ocv", objective_J=None)
                self.records.append(record)
                record["elapsed_s"] = time.perf_counter() - started
                self._persist(state="running")
                return float("inf"), None, evaluation_id
            # This is the sole point where a local candidate reaches the DFN. The joint prior
            # diagnostic above is mandatory on every call; coordinates are never clipped.
            result = run_dfn(coordinates.copy(), self.config, self.budget)
            metrics = qv_pair_metrics(self.measured, np.asarray(result["observation"], dtype=np.float32), self.config)
            objective = _round1_objective(metrics)
            record.update(
                status="completed",
                objective_J=float(objective),
                capacity_error_ah=float(metrics["capacity_delta_ah"]),
                capacity_error_mAh=float(metrics["capacity_delta_ah"] * 1000.0),
                abs_capacity_error_mAh=float(abs(metrics["capacity_delta_ah"]) * 1000.0),
                measured_capacity_ah=float(metrics["measured_capacity_ah"]),
                simulated_capacity_ah=float(metrics["simulated_capacity_ah"]),
                common_qv_rmse_v=float(metrics["voltage_rmse_v"]),
                common_qv_rmse_mV=float(metrics["voltage_rmse_v"] * 1000.0),
                common_capacity_point_count=int(metrics["common_capacity_point_count"]),
                common_capacity_point_fraction=float(metrics["common_capacity_point_fraction"]),
                full_measured_capacity_covered=bool(metrics["full_measured_capacity_covered"]),
                uncovered_measured_tail_ah=max(0.0, -float(metrics["capacity_delta_ah"])),
                excess_simulated_tail_ah=max(0.0, float(metrics["capacity_delta_ah"])),
                endpoint_capacity_ah=float(result["diagnostics"]["endpoint_capacity_ah"]),
            )
            self.records.append(record)
            record["elapsed_s"] = time.perf_counter() - started
            self._persist(state="running")
            return float(objective), result, evaluation_id
        except ForwardModelFailure as error:
            record.update(status="forward_failed", error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        except Exception as error:
            record.update(status="evaluation_failed", error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        self.records.append(record)
        record["elapsed_s"] = time.perf_counter() - started
        self._persist(state="running")
        return float("inf"), None, evaluation_id


def _round1_coordinate_pattern_search(
    *,
    start_theta: np.ndarray,
    start_id: int,
    recorder: _Round1ObjectiveRecorder,
) -> dict[str, Any]:
    bounds = recorder.bounds
    span = bounds[:, 1] - bounds[:, 0]
    scaled = _round1_scaled_coordinates(start_theta, bounds)
    initial_j, initial_result, initial_eval = recorder.evaluate(start_theta, stage=f"start_{start_id}_initial")
    best_theta = np.asarray(start_theta, dtype=float).copy()
    best_j = initial_j
    best_result = initial_result
    best_eval = initial_eval
    iterations = []
    for cycle in range(ROUND1_OPTIMIZER["cycles"]):
        step = float(ROUND1_OPTIMIZER["initial_step_scaled"]) / (2 ** cycle)
        cycle_start_j = best_j
        accepted_moves = 0
        for dimension in range(11):
            dimension_candidates: list[tuple[float, np.ndarray, dict[str, Any] | None, int]] = []
            for direction in ROUND1_OPTIMIZER["directions_per_coordinate"]:
                proposal = scaled.copy()
                proposal[dimension] += float(direction) * step
                proposal_theta = _round1_theta_from_scaled(proposal, bounds)
                value, result, evaluation_id = recorder.evaluate(
                    proposal_theta, stage=f"start_{start_id}_cycle_{cycle}_dimension_{dimension}_direction_{direction}"
                )
                dimension_candidates.append((value, proposal_theta, result, evaluation_id))
            value, proposal_theta, result, evaluation_id = min(
                dimension_candidates, key=lambda item: (item[0], tuple(item[1].tolist()))
            )
            if np.isfinite(value) and value < best_j:
                best_theta = proposal_theta.copy()
                scaled = _round1_scaled_coordinates(best_theta, bounds)
                best_j, best_result, best_eval = value, result, evaluation_id
                accepted_moves += 1
        iterations.append({
            "cycle": cycle,
            "step_scaled": step,
            "objective_before": None if not np.isfinite(cycle_start_j) else float(cycle_start_j),
            "objective_after": None if not np.isfinite(best_j) else float(best_j),
            "accepted_coordinate_moves": accepted_moves,
        })
        recorder._persist(state="running")
    return {
        "start_index": int(start_id),
        "start_candidate_id": int(start_id),
        "start_theta_11d": np.asarray(start_theta, dtype=float).tolist(),
        "start_objective_J": None if not np.isfinite(initial_j) else float(initial_j),
        "start_evaluation_id": int(initial_eval),
        "final_theta_11d": best_theta.tolist(),
        "final_scaled_coordinates": _round1_scaled_coordinates(best_theta, bounds).tolist(),
        "final_objective_J": None if not np.isfinite(best_j) else float(best_j),
        "final_evaluation_id": int(best_eval),
        "final_evaluation_status": None if best_result is None else "completed",
        "iterations": iterations,
    }


def _round1_residual_vector(measured: np.ndarray, simulated: np.ndarray, config: Mapping[str, Any], q_grid: np.ndarray) -> np.ndarray | None:
    q_sim, v_sim = _round1_curve_arrays(simulated, float(config["protocol"]["nominal_capacity_ah"]))
    q_measured, v_measured = _round1_curve_arrays(measured, float(config["protocol"]["nominal_capacity_ah"]))
    if np.any(q_grid < q_sim[0]) or np.any(q_grid > q_sim[-1]) or np.any(q_grid < q_measured[0]) or np.any(q_grid > q_measured[-1]):
        return None
    delta_capacity = float(q_sim[-1] - q_measured[-1])
    voltage_residual = np.interp(q_grid, q_sim, v_sim) - np.interp(q_grid, q_measured, v_measured)
    return np.concatenate(([delta_capacity / 0.005], voltage_residual / 0.010))


def _round1_local_jacobian(
    *,
    best_theta: np.ndarray,
    best_qv: np.ndarray,
    measured: np.ndarray,
    config: Mapping[str, Any],
    bounds: np.ndarray,
    recorder: _Round1ObjectiveRecorder,
) -> dict[str, Any]:
    q_measured, _ = _round1_curve_arrays(measured, float(config["protocol"]["nominal_capacity_ah"]))
    q_best, _ = _round1_curve_arrays(best_qv, float(config["protocol"]["nominal_capacity_ah"]))
    q_grid = np.linspace(0.0, min(float(q_measured[-1]), float(q_best[-1])), 30)
    base = _round1_residual_vector(measured, best_qv, config, q_grid)
    if base is None:
        return {"status": "base_common_coverage_unavailable", "jacobian": None, "singular_values": None}
    jac = np.full((len(base), 11), np.nan, dtype=float)
    column_records = []
    span = bounds[:, 1] - bounds[:, 0]
    center = _round1_scaled_coordinates(best_theta, bounds)
    for dimension in range(11):
        h = ROUND1_JACOBIAN_STEP
        side_residuals: dict[int, np.ndarray] = {}
        side_evaluation_ids: dict[int, int] = {}
        side_status: dict[int, str] = {}
        for direction in (-1, 1):
            proposal_scaled = center.copy()
            proposal_scaled[dimension] += direction * h
            proposal_theta = _round1_theta_from_scaled(proposal_scaled, bounds)
            _, result, evaluation_id = recorder.evaluate(proposal_theta, stage=f"jacobian_dimension_{dimension}_direction_{direction}")
            side_evaluation_ids[direction] = evaluation_id
            if result is None:
                side_status[direction] = recorder.records[-1]["status"]
                continue
            residual = _round1_residual_vector(measured, np.asarray(result["observation"], dtype=np.float32), config, q_grid)
            if residual is None:
                side_status[direction] = "completed_but_fixed_grid_not_covered"
                continue
            side_residuals[direction] = residual
            side_status[direction] = "completed"
        if -1 in side_residuals and 1 in side_residuals:
            jac[:, dimension] = (side_residuals[1] - side_residuals[-1]) / (2 * h)
            method = "central"
        elif 1 in side_residuals:
            jac[:, dimension] = (side_residuals[1] - base) / h
            method = "forward_one_sided"
        elif -1 in side_residuals:
            jac[:, dimension] = (base - side_residuals[-1]) / h
            method = "backward_one_sided"
        else:
            method = "unavailable"
        column_records.append({
            "parameter_index": dimension,
            "finite_difference_step_scaled": h,
            "method": method,
            "minus_status": side_status.get(-1),
            "plus_status": side_status.get(1),
            "minus_evaluation_id": side_evaluation_ids.get(-1),
            "plus_evaluation_id": side_evaluation_ids.get(1),
            "sensitivity_norm": None if not np.isfinite(jac[:, dimension]).all() else float(np.linalg.norm(jac[:, dimension])),
        })
    finite_columns = np.isfinite(jac).all(axis=0)
    if not finite_columns.any():
        jac_json = [[float(value) if np.isfinite(value) else None for value in row] for row in jac]
        return {"status": "no_finite_difference_columns", "jacobian": jac_json, "columns": column_records,
                "singular_values": None, "q_grid_ah": q_grid.tolist(), "residual_components": len(base)}
    finite_jacobian = jac[:, finite_columns]
    singular = np.linalg.svd(finite_jacobian, compute_uv=False)
    return {
        "status": "completed",
        "parameter_columns_available": int(finite_columns.sum()),
        "parameter_columns_total": 11,
        "finite_difference_step_scaled": ROUND1_JACOBIAN_STEP,
        "q_grid_ah": q_grid.tolist(),
        "residual_vector_definition": "[delta_Q_Ah/0.005, voltage residual at 30 fixed absolute-Ah points / 0.010 V]",
        "columns": column_records,
        "jacobian": [[float(value) if np.isfinite(value) else None for value in row] for row in jac],
        "singular_values": singular.tolist(),
        "condition_number": None if singular[-1] <= 0 else float(singular[0] / singular[-1]),
        "interpretation_limit": "Local finite-difference structure at one selected observation-conditioned solution; it does not establish global identifiability.",
    }


def _round1_parameter_profiles(
    *,
    best_theta: np.ndarray,
    best_metrics: Mapping[str, Any],
    measured: np.ndarray,
    config: Mapping[str, Any],
    bounds: np.ndarray,
    recorder: _Round1ObjectiveRecorder,
) -> list[dict[str, Any]]:
    center = _round1_scaled_coordinates(best_theta, bounds)
    profiles = []
    for dimension in range(11):
        samples = [{
            "offset_scaled": 0.0,
            "theta_value": float(best_theta[dimension]),
            "objective_J": float(_round1_objective(best_metrics)),
            "evaluation_id": None,
            "status": "center_solution_reused",
        }]
        for offset in ROUND1_PROFILE_OFFSETS:
            proposal_scaled = center.copy()
            proposal_scaled[dimension] += offset
            proposal_theta = _round1_theta_from_scaled(proposal_scaled, bounds)
            value, result, evaluation_id = recorder.evaluate(proposal_theta, stage=f"profile_dimension_{dimension}_offset_{offset:+.2f}")
            record = recorder.records[-1]
            samples.append({
                "offset_scaled": float(offset),
                "theta_value": float(proposal_theta[dimension]),
                "objective_J": None if not np.isfinite(value) else float(value),
                "capacity_error_mAh": record.get("capacity_error_mAh"),
                "common_qv_rmse_mV": record.get("common_qv_rmse_mV"),
                "evaluation_id": int(evaluation_id),
                "status": record["status"] if result is None else "completed",
            })
        profiles.append({
            "parameter_index": dimension,
            "profile_kind": "conditional_one_factor_at_a_time_fixed_other_10_coordinates",
            "candidate_role": R1_CANDIDATE_ROLE,
            "samples": sorted(samples, key=lambda item: float(item["offset_scaled"])),
        })
    return profiles


def run_track_b1_identification_cell(
    *,
    prepared_dir: str | Path,
    cell_id: int,
    prior_config_path: str | Path = ROOT / "configs/sbi_0p1c_prior.json",
    simulation_config_path: str | Path = ROOT / "configs/sbi_0p1c_simulation.json",
    runtime: Mapping[str, Any] | None = None,
    require_slurm: bool = True,
) -> dict[str, Any]:
    """Run one fixed three-start local search and independent 0.1C replay on CPUcompute."""
    if cell_id not in DEV51_CELLS:
        raise ValueError("only cells 55, 71 and 54 are authorized in Round 1")
    if require_slurm:
        if not os.getenv("SLURM_JOB_ID") or os.getenv("SLURM_JOB_PARTITION") != "CPUcompute":
            raise RuntimeError("real DFN execution requires the authorized CPUcompute Slurm job")
        if os.getenv("SLURM_CPUS_PER_TASK") != "1":
            raise RuntimeError("Round 1 requires exactly one Slurm CPU")
        if any(os.getenv(name) != "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")):
            raise RuntimeError("Round 1 requires OMP/OPENBLAS/MKL thread counts fixed to one")
        if os.getenv("GPU", "0") != "0" or os.getenv("CUDA_VISIBLE_DEVICES", "") != "":
            raise RuntimeError("Round 1 CPU jobs must run with GPU=0 and no visible CUDA devices")
    if cell_id not in DEV51_CELLS:
        raise ValueError("cell outside the fixed Dev51 positive allowlist")
    prepared = _reject_forbidden_lineage_path(Path(prepared_dir).expanduser().resolve(strict=True))
    data_dir = prepared / "data"
    manifest_path = data_dir / "prepared_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("candidate_roles") != [R0_CANDIDATE_ROLE, R1_CANDIDATE_ROLE, MEASURED_ROLE]:
        raise ValueError("prepared artifact candidate role contract changed")
    for relative, expected in manifest["prepared_data_files_sha256"].items():
        if sha256_file(prepared / relative) != expected:
            raise ValueError(f"prepared Round 1 input hash mismatch: {relative}")
    for source_name in (
        "src/identification_11d/issue38_track_b_seed.py",
        "src/identification_11d/startpoint_prior.py",
        "src/identification_11d/startpoint_simulation.py",
        "scripts/joule_mj1_issue38_track_b_seed.py",
    ):
        if sha256_file(ROOT / source_name) != manifest["parent_sha256"].get(source_name):
            raise ValueError(f"Round 1 implementation changed after preparation: {source_name}")
    input_json_path = data_dir / f"cell_{cell_id}_prepared.json"
    input_npz_path = data_dir / f"cell_{cell_id}_prepared_inputs.npz"
    input_record = json.loads(input_json_path.read_text(encoding="utf-8"))
    if sha256_file(input_npz_path) != input_record["prepared_input_sha256"]:
        raise ValueError("cell input bundle hash does not match pre-registration")
    config = load_config(prior_config_path)
    budget = json.loads(Path(simulation_config_path).read_text(encoding="utf-8"))
    _validate_budget(Path(prior_config_path), budget)
    if sha256_file(prior_config_path) != manifest["parent_sha256"]["configs/sbi_0p1c_prior.json"]:
        raise ValueError("registered prior changed after local search pre-registration")
    if sha256_file(simulation_config_path) != manifest["parent_sha256"]["configs/sbi_0p1c_simulation.json"]:
        raise ValueError("registered simulation config changed after local search pre-registration")
    with np.load(input_npz_path, allow_pickle=False) as inputs:
        if int(inputs["cell_id"]) != cell_id:
            raise ValueError("prepared input bundle cell identity mismatch")
        measured = np.asarray(inputs["measured_qv"], dtype=np.float32)
        start_ids = np.asarray(inputs["start_candidate_ids"], dtype=int)
        starts = np.asarray(inputs["start_theta_11d"], dtype=float)
        before_qv = np.asarray(inputs["round0_before_observation_qv"], dtype=np.float32)
        before_theta = np.asarray(inputs["round0_before_theta"], dtype=float)
        before_trace_values = np.asarray(inputs["round0_before_trace_values"], dtype=float)
        before_trace_columns = [str(item) for item in inputs["round0_before_trace_columns"].tolist()]
        before_trace_phase = [str(item) for item in inputs["round0_before_trace_phase"].tolist()]
        bracket_theta = np.asarray(inputs["stoichiometry_bracket_theta_11d"], dtype=float)
    if starts.shape != (3, 11) or not domain_diagnostics(starts, config)["valid"].all():
        raise ValueError("all three local search starts must satisfy the registered joint prior")
    work_dir = data_dir / f"cell_{cell_id}_local"
    if work_dir.exists():
        raise FileExistsError(f"refusing to overwrite local search output: {work_dir}")
    work_dir.mkdir()
    prepared_sha = sha256_file(manifest_path)
    bounds = np.asarray([[item["low"], item["high"]] for item in config["prior"]["parameters"]], dtype=float)
    recorder = _Round1ObjectiveRecorder(
        cell_id=cell_id, measured=measured, config=config, budget=budget, bounds=bounds,
        work_dir=work_dir, prepared_manifest_sha256=prepared_sha,
    )
    if bracket_theta.shape != (2, 11) or not domain_diagnostics(bracket_theta, config)["valid"].all():
        raise ValueError("fixed-other-coordinate stoichiometry bracket endpoints must satisfy joint prior constraints")
    bracket_eval_ids = []
    for endpoint_name, endpoint in zip(("lower", "upper"), bracket_theta):
        _, _, evaluation_id = recorder.evaluate(endpoint, stage=f"initial_stoichiometry_capacity_bracket_{endpoint_name}")
        bracket_eval_ids.append(evaluation_id)
    bracket_eval_records = [recorder.records[index] for index in bracket_eval_ids]
    bracket_capacities = [
        float(item["simulated_capacity_ah"]) for item in bracket_eval_records
        if item.get("status") == "completed" and item.get("simulated_capacity_ah") is not None
    ]
    target_capacity = float(measured[-1, 0]) * float(config["protocol"]["nominal_capacity_ah"])
    fixed_other_bracket_actual = {
        **input_record["fixed_other_coordinate_stoichiometry_bracket"],
        "endpoint_evaluation_ids": bracket_eval_ids,
        "endpoint_evaluations": [
            {
                "endpoint": endpoint_name,
                "theta_n_init": float(bracket_theta[index, 9]),
                "theta_p_init": float(bracket_theta[index, 10]),
                "status": bracket_eval_records[index].get("status"),
                "capacity_ah": bracket_eval_records[index].get("simulated_capacity_ah"),
                "objective_J": bracket_eval_records[index].get("objective_J"),
            }
            for index, endpoint_name in enumerate(("lower", "upper"))
        ],
        "capacity_bracketed_after_cpucompute_forward_solves": (
            len(bracket_capacities) == 2 and min(bracket_capacities) <= target_capacity <= max(bracket_capacities)
        ),
        "bracket_target_capacity_ah": target_capacity,
    }
    optimizer_results = []
    for start_id, start_theta in zip(start_ids.tolist(), starts):
        optimizer_results.append(_round1_coordinate_pattern_search(
            start_theta=start_theta, start_id=int(start_id), recorder=recorder
        ))
    finite_solutions = [item for item in optimizer_results if item["final_objective_J"] is not None]
    if not finite_solutions:
        recorder._persist(state="all_starts_failed")
        result = {
            "schema_version": 1,
            "status": "no_finite_local_candidate",
            "cell_id": cell_id,
            "action": CELL_ACTIONS[cell_id],
            "candidate_role": R1_CANDIDATE_ROLE,
            "optimizer_results": optimizer_results,
            "m1_passed": False,
            "independent_replay_status": "not_run_no_finite_local_candidate",
            "quality_flags": manifest["quality_flags"],
        }
        _write_json_atomic(data_dir / f"cell_{cell_id}_result.json", result)
        return result
    best_solution = min(finite_solutions, key=lambda item: (float(item["final_objective_J"]), int(item["start_index"])))
    best_theta = np.asarray(best_solution["final_theta_11d"], dtype=float)
    best_eval_record = recorder.records[int(best_solution["final_evaluation_id"])]
    # Reconstruct the fixed-grid base curve from the saved local evaluation only by running a
    # separate fresh solve; the required qualification replay below is this independent solve.
    replay_started = time.perf_counter()
    replay_result: dict[str, Any] | None = None
    replay_error: dict[str, Any] | None = None
    try:
        best_domain = domain_diagnostics(best_theta[None, :], config)
        if not best_domain["valid"][0]:
            raise ValueError("selected candidate failed mandatory joint prior check before replay")
        replay_result = run_dfn(best_theta.copy(), config, budget)
        replay_qv = np.asarray(replay_result["observation"], dtype=np.float32)
        replay_metrics = qv_pair_metrics(measured, replay_qv, config)
    except Exception as error:
        replay_error = {"error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc()}
        replay_metrics = None
    replay_elapsed = time.perf_counter() - replay_started
    replay_path = work_dir / f"cell_{cell_id}_independent_replay.npz"
    if replay_result is not None:
        trace = replay_result["trace"]
        numeric = trace.select_dtypes(include=[np.number])
        _write_npz_atomic(
            replay_path,
            cell_id=np.asarray(cell_id, dtype=np.int64),
            candidate_role=np.asarray(R1_CANDIDATE_ROLE),
            evaluation_role=np.asarray("fresh_independent_0p1c_cccv_replay"),
            theta_11d=np.asarray(best_theta, dtype="<f8"),
            observation_qv=replay_qv,
            trace_values=numeric.to_numpy(dtype="<f8"),
            trace_columns=np.asarray(numeric.columns, dtype="U64"),
            trace_phase=np.asarray(trace["phase"], dtype="U8"),
        )
    else:
        replay_path = Path()

    # One fresh result is retained as the identified curve. Finite differences and profiles
    # then use no hidden refills and persist every solve/rejection in the evaluation ledger.
    if replay_result is not None:
        best_simulated_qv = replay_qv
        best_metrics = replay_metrics
        best_diagnostics = replay_result["diagnostics"]
    else:
        best_simulated_qv = None
        best_metrics = None
        best_diagnostics = None
    jacobian: dict[str, Any] = {"status": "not_run_replay_failed", "singular_values": None}
    profiles: list[dict[str, Any]] = []
    if best_simulated_qv is not None and best_metrics is not None:
        jacobian = _round1_local_jacobian(
            best_theta=best_theta, best_qv=best_simulated_qv, measured=measured,
            config=config, bounds=bounds, recorder=recorder,
        )
        profiles = _round1_parameter_profiles(
            best_theta=best_theta, best_metrics=best_metrics, measured=measured,
            config=config, bounds=bounds, recorder=recorder,
        )
    recorder._persist(state="all_evaluations_terminal")

    separated_solutions = []
    if best_metrics is not None:
        good = []
        for item in finite_solutions:
            vector = np.asarray(item["final_theta_11d"], dtype=float)
            eval_record = recorder.records[int(item["final_evaluation_id"])]
            good_fit = (
                eval_record.get("abs_capacity_error_mAh") is not None
                and float(eval_record["abs_capacity_error_mAh"]) < 5.0
                and float(eval_record.get("common_qv_rmse_mV", np.inf)) < 10.0
            )
            good.append((item, vector, bool(good_fit)))
        for left_index in range(len(good)):
            for right_index in range(left_index + 1, len(good)):
                left, left_theta, left_fit = good[left_index]
                right, right_theta, right_fit = good[right_index]
                scaled_distance = float(np.linalg.norm(
                    _round1_scaled_coordinates(left_theta, bounds) - _round1_scaled_coordinates(right_theta, bounds)
                ) / np.sqrt(11.0))
                if left_fit and right_fit and scaled_distance >= 0.10:
                    separated_solutions.append({
                        "start_indices": [int(left["start_index"]), int(right["start_index"])],
                        "objective_J": [float(left["final_objective_J"]), float(right["final_objective_J"])],
                        "rms_scaled_prior_distance": scaled_distance,
                        "parameter_separated": True,
                        "both_meet_capacity_lt_5mAh_and_qv_rmse_lt_10mV": True,
                        "theta_left": left_theta.tolist(),
                        "theta_right": right_theta.tolist(),
                    })
    if replay_metrics is not None:
        signed_error = float(replay_metrics["capacity_delta_ah"] * 1000.0)
        absolute_error = abs(signed_error)
        m1 = m1_passed(absolute_error)
        replay_record = {
            "status": "completed",
            "provenance": _fresh_independent_replay_provenance(),
            "signed_capacity_error_mAh": signed_error,
            "absolute_capacity_error_mAh": absolute_error,
            "qv_rmse_v_common": float(replay_metrics["voltage_rmse_v"]),
            "qv_rmse_mV_common": float(replay_metrics["voltage_rmse_v"] * 1000.0),
            "simulated_capacity_ah": float(replay_metrics["simulated_capacity_ah"]),
            "measured_capacity_ah": float(replay_metrics["measured_capacity_ah"]),
            "common_capacity_point_count": int(replay_metrics["common_capacity_point_count"]),
            "common_capacity_point_fraction": float(replay_metrics["common_capacity_point_fraction"]),
            "full_measured_capacity_covered": bool(replay_metrics["full_measured_capacity_covered"]),
            "uncovered_measured_tail_ah": max(0.0, -float(replay_metrics["capacity_delta_ah"])),
            "excess_simulated_tail_ah": max(0.0, float(replay_metrics["capacity_delta_ah"])),
            "m1_passed": bool(m1),
            "elapsed_s": replay_elapsed,
            "artifact": replay_path.relative_to(prepared).as_posix(),
            "artifact_sha256": sha256_file(replay_path),
            "diagnostics": replay_result["diagnostics"],
            "same_curve_interpretation": "This RPT100 curve was used for identification; replay agreement demonstrates numerical consistency, not out-of-sample prediction.",
        }
    else:
        replay_record = {"status": "forward_failed", **(replay_error or {}), "elapsed_s": replay_elapsed,
                         "m1_passed": False, "artifact": None, "artifact_sha256": None}
        m1 = False
    measured_capacity = float(measured[-1, 0]) * float(config["protocol"]["nominal_capacity_ah"])
    before_metrics = qv_pair_metrics(measured, before_qv, config)
    final_eval = recorder.records[int(best_solution["final_evaluation_id"])]
    if final_eval.get("status") != "completed":
        raise RuntimeError("selected optimizer solution has no completed local evaluation")
    result_record = {
        "schema_version": 1,
        "experiment": "Issue #38 Round 1 Track B 11D local identification",
        "status": "completed" if replay_record["status"] == "completed" else "completed_replay_failed",
        "cell_id": cell_id,
        "action": CELL_ACTIONS[cell_id],
        "candidate_role": R1_CANDIDATE_ROLE,
        "measurement_role": MEASURED_ROLE,
        "worktree_path": str(ROOT),
        "git_commit": (runtime or {}).get("commit_sha") or os.getenv("BETABATTERY_GIT_COMMIT"),
        "runtime": dict(runtime or {}),
        "objective": {
            "formula": "J(theta)=(delta_Q_mAh/5.0)^2+(RMSE_V_common_mV/10.0)^2",
            "capacity_weight_mAh": 5.0,
            "common_qv_rmse_weight_mV": 10.0,
            "capacity_error_signed_definition": "independent replay endpoint Ah minus measured RPT100 endpoint Ah",
            "qv_rmse_domain": "common-coverage measured Q points in absolute Ah",
            "normalization": "dimensionless squared residual terms, summed without refitting weights",
        },
        "stoichiometry_bracket": {
            "round0_empirical_prior_draw_bracket": input_record["stoichiometry_bracket"],
            "fixed_other_coordinate_forward_bracket": fixed_other_bracket_actual,
        },
        "round0_before": {
            "candidate_id": 36,
            "candidate_role": R0_CANDIDATE_ROLE,
            "theta_11d": before_theta.tolist(),
            "capacity_error_mAh": float(before_metrics["capacity_delta_ah"] * 1000.0),
            "abs_capacity_error_mAh": float(abs(before_metrics["capacity_delta_ah"]) * 1000.0),
            "common_qv_rmse_mV": float(before_metrics["voltage_rmse_v"] * 1000.0),
            "common_capacity_point_count": int(before_metrics["common_capacity_point_count"]),
            "measured_capacity_ah": measured_capacity,
        },
        "multi_start_optimizer": {
            "settings": ROUND1_OPTIMIZER,
            "starts": input_record["starts"],
            "solutions": optimizer_results,
            "selected_start_index": int(best_solution["start_index"]),
            "selected_candidate_role": R1_CANDIDATE_ROLE,
            "selected_theta_11d": best_theta.tolist(),
            "selected_optimizer_objective_J": float(best_solution["final_objective_J"]),
            "selected_optimizer_metrics": {
                "capacity_error_mAh": float(final_eval["capacity_error_mAh"]),
                "common_qv_rmse_mV": float(final_eval["common_qv_rmse_mV"]),
                "common_capacity_point_count": int(final_eval["common_capacity_point_count"]),
            },
            "evaluation_count": len(recorder.records),
            "terminal_status_counts": {
                name: sum(record.get("status") == name for record in recorder.records)
                for name in ("completed", "domain_rejected", "forward_failed", "evaluation_failed")
            },
        },
        "local_identifiability": {
            "jacobian": jacobian,
            "parameter_profiles": profiles,
            "well_fitting_parameter_separated_solutions": separated_solutions,
            "well_fitting_definition": "independent local solution has |capacity error|<5 mAh and common Q-V RMSE<10 mV",
            "separation_definition": "pairwise RMS distance >=0.10 after scaling each registered prior box to [0,1]",
        },
        "independent_replay": replay_record,
        "m1_passed": bool(m1),
        "limitations": [
            "The identification and independent replay use the same RPT100 curve; agreement is numerical consistency, not out-of-sample prediction.",
            "The identified parameterization is isothermal at 298.15 K and requires re-verification before transfer to a non-isothermal model.",
            "No parameter truth is available; local fit and finite-difference structure do not establish physical parameter truth or global identifiability.",
        ],
        "quality_flags": manifest["quality_flags"],
        "parents_sha256": {
            "prepared_manifest.json": prepared_sha,
            f"data/cell_{cell_id}_prepared.json": sha256_file(input_json_path),
            f"data/cell_{cell_id}_prepared_inputs.npz": sha256_file(input_npz_path),
            "configs/sbi_0p1c_prior.json": sha256_file(prior_config_path),
            "configs/sbi_0p1c_simulation.json": sha256_file(simulation_config_path),
            "round0/attempt_ledger.json": manifest["parent_sha256"]["round0/attempt_ledger.json"],
            "round0/candidates/theta_11d.npy": manifest["parent_sha256"]["round0/candidates/theta_11d.npy"],
            "round0/sha256_manifest.json": manifest["parent_sha256"]["round0/sha256_manifest.json"],
            f"observation/cell_{cell_id}_source": input_record["measured_observation_source_sha256"],
            "local_evaluation_ledger.json": sha256_file(recorder.ledger_path),
            "independent_replay.npz": replay_record.get("artifact_sha256"),
        },
    }
    if replay_result is not None:
        best_trace = replay_result["trace"]
        best_numeric = best_trace.select_dtypes(include=[np.number])
        optimized_path = work_dir / f"cell_{cell_id}_identified_curve.npz"
        _write_npz_atomic(
            optimized_path,
            cell_id=np.asarray(cell_id, dtype=np.int64),
            candidate_role=np.asarray(R1_CANDIDATE_ROLE),
            evaluation_role=np.asarray("selected_local_candidate_independent_curve"),
            theta_11d=np.asarray(best_theta, dtype="<f8"),
            observation_qv=np.asarray(replay_qv, dtype=np.float32),
            trace_values=best_numeric.to_numpy(dtype="<f8"),
            trace_columns=np.asarray(best_numeric.columns, dtype="U64"),
            trace_phase=np.asarray(best_trace["phase"], dtype="U8"),
        )
        result_record["identified_curve_artifact"] = optimized_path.relative_to(prepared).as_posix()
        result_record["identified_curve_sha256"] = sha256_file(optimized_path)
        result_record["identified_curve_provenance"] = _fresh_independent_replay_provenance()
        result_record["parents_sha256"]["identified_curve.npz"] = result_record["identified_curve_sha256"]
    _write_json_atomic(data_dir / f"cell_{cell_id}_result.json", result_record)
    result_record["result_sha256"] = sha256_file(data_dir / f"cell_{cell_id}_result.json")
    return result_record
