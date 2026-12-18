#!/usr/bin/env python3
"""Offline preparation for the registered Stage A W13 191D pool and fit chain."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGE_RELATIVE = Path("MSCC/joule_mj1_stage_a_nonlinear_m3/coupled_191d_development")
NATIVE_TASK_RELATIVE = STAGE_RELATIVE / "native_chain_launch/native_chain_tasks.json"
SOURCE_MANIFEST_NAME = "coupled_native_w13_source_manifest.json"
DEFAULT_POOL_OUTPUT = "w13_stage_a_pools"
POOL_CLI_RELATIVE = Path("scripts/joule_mj1_endpoint_pool_shard.py")
Q25_CLI_RELATIVE = Path("scripts/joule_mj1_fit_stage_a_capacity_surrogate.py")
MODEL_RELATIVE = Path("model/11D/joule_mj1_stage_a_m1_conditional_11d")
Q25_MODEL_SUBDIR = "q25_capacity_surrogate"
FROZEN_COUPLING = (0.10, 4.0, 20.0)
EXPECTED_GROUPS = {
    "train": [2, 3, 4, 41, 46, 52, 70, 71, 76],
    "validation": [1, 40, 81],
    "test": [],
}
EXPECTED_MECHANICS = {
    "mode": "gr_siox_garrick2024_sturm2019",
    "volume_curve": "gr_siox_garrick2024_sturm2019",
    "lam_mode": "stress-driven",
}
TARGET_RPTS = (200, 300, 400)
SERIALIZATION = "cloudpickle_trusted_local_pybamm_last_state"


class FollowthroughError(RuntimeError):
    pass


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FollowthroughError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise FollowthroughError(f"expected JSON object: {path}")
    return payload


def _write_json_new(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _source_roster(task_manifest_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    task_manifest = _read_json(task_manifest_path)
    if task_manifest.get("task_count") != 12 or not isinstance(task_manifest.get("tasks"), list):
        raise FollowthroughError("native task manifest must retain the fixed 12-chain denominator")
    selection = task_manifest.get("calibration_selection") or {}
    try:
        coupling = tuple(float(selection[name]) for name in ("alpha", "tau_f_h", "tau_s_h"))
    except (KeyError, TypeError, ValueError):
        coupling = ()
    if coupling != FROZEN_COUPLING:
        raise FollowthroughError("native task manifest does not match frozen alpha/tau_f/tau_s")
    mapping = task_manifest.get("w13_source_manifest_mapping")
    if not isinstance(mapping, Mapping):
        raise FollowthroughError("native task manifest has no W13 source mapping")
    if mapping.get("cell_groups") != EXPECTED_GROUPS:
        raise FollowthroughError("W13 source mapping must retain the fixed 9/3/0 groups")
    if mapping.get("mechanics_identity") != EXPECTED_MECHANICS:
        raise FollowthroughError("W13 source mapping has a different registered mechanics identity")
    roster = mapping.get("cell_roster")
    expected_cells = set(EXPECTED_GROUPS["train"] + EXPECTED_GROUPS["validation"])
    if not isinstance(roster, list) or len(roster) != 12:
        raise FollowthroughError("W13 source mapping must contain exactly 12 chain sources")
    if {int(row.get("cell_id", -1)) for row in roster if isinstance(row, Mapping)} != expected_cells:
        raise FollowthroughError("W13 source roster differs from its registered 9/3 cells")
    task_rows = task_manifest["tasks"]
    if len(task_rows) != 12 or {int(row.get("cell_id", -1)) for row in task_rows if isinstance(row, Mapping)} != expected_cells:
        raise FollowthroughError("native task table is not the fixed 12-cell roster")

    checked: list[dict[str, Any]] = []
    for row in roster:
        if not isinstance(row, Mapping):
            raise FollowthroughError("W13 source roster entries must be objects")
        cell_id = int(row["cell_id"])
        history = str(row.get("protocol_history", ""))
        if len(history) < 4 or any(code not in "MDH" for code in history):
            raise FollowthroughError(f"cell {cell_id} has an unsupported protocol history")
        summary_path = Path(str(row["chain_summary_path"])).expanduser().resolve()
        summary = _read_json(summary_path)
        if summary.get("status") != "completed" or summary.get("cell_id") != cell_id:
            raise FollowthroughError(f"native chain is incomplete for cell {cell_id}: {summary_path}")
        if summary.get("protocol_history") != history:
            raise FollowthroughError(f"native chain history differs for cell {cell_id}: {summary_path}")
        pool = summary.get("trapping_pool")
        if not isinstance(pool, Mapping) or pool.get("enabled") is not True:
            raise FollowthroughError(f"native chain lacks its enabled conserved trapping pool: {summary_path}")
        try:
            pool_coupling = tuple(float(pool[name]) for name in ("alpha", "tau_f_h", "tau_s_h"))
        except (KeyError, TypeError, ValueError):
            pool_coupling = ()
        if pool_coupling != FROZEN_COUPLING:
            raise FollowthroughError(f"native chain trapping pool differs from the frozen coupling: {summary_path}")
        rpts = summary.get("rpts")
        if not isinstance(rpts, Mapping):
            raise FollowthroughError(f"native chain lacks its full-charge checkpoint map: {summary_path}")
        for rpt_cycle in TARGET_RPTS:
            item = rpts.get(str(rpt_cycle), rpts.get(rpt_cycle))
            if not isinstance(item, Mapping) or not item.get("full_charge_checkpoint"):
                raise FollowthroughError(f"cell {cell_id} lacks RPT{rpt_cycle} full-charge checkpoint")
            checkpoint_path = Path(str(item["full_charge_checkpoint"])).expanduser()
            if not checkpoint_path.is_absolute():
                checkpoint_path = (summary_path.parent / checkpoint_path).resolve()
            if not checkpoint_path.is_file():
                raise FollowthroughError(f"missing cell {cell_id} RPT{rpt_cycle} native checkpoint: {checkpoint_path}")
        checked.append({
            "cell_id": cell_id,
            "protocol_history": history,
            "chain_summary_path": summary_path.as_posix(),
        })
    return task_manifest, checked


def build_source_manifest(
    *, task_manifest_path: Path, data_root: Path, results_root: Path,
) -> tuple[Path, dict[str, Any]]:
    task_manifest_path = task_manifest_path.expanduser().resolve()
    data_root = data_root.expanduser().resolve()
    results_root = results_root.expanduser().resolve()
    if not data_root.is_dir():
        raise FollowthroughError(f"configured BETABATTERY_DATA_DIR does not exist: {data_root}")
    task_manifest, roster = _source_roster(task_manifest_path)
    mapping = task_manifest["w13_source_manifest_mapping"]
    manifest_path = Path(str(mapping["planned_manifest_path"])).expanduser().resolve()
    expected_parent = results_root / STAGE_RELATIVE
    if manifest_path.parent != expected_parent.resolve():
        raise FollowthroughError("planned W13 source manifest is outside the registered 191D result domain")
    source_manifest = {
        "schema_version": 1,
        "purpose": "Stage A W13 191D native endpoint source manifest",
        "source_native_task_manifest": task_manifest_path.as_posix(),
        "data_root": data_root.as_posix(),
        "results_root": results_root.as_posix(),
        "mechanics_identity": dict(mapping["mechanics_identity"]),
        "seven_d_log10_order": list(mapping["seven_d_log10_order"]),
        "seven_d_log10_values": list(mapping["seven_d_log10_values"]),
        "cell_groups": {name: list(mapping["cell_groups"][name]) for name in ("train", "validation", "test")},
        "cell_roster": roster,
        "sealed_test_cell_ids": [],
    }
    return manifest_path, source_manifest


def _python_setup() -> list[str]:
    return [
        "if command -v module >/dev/null 2>&1; then module load Miniforge/3; fi",
        "if env | grep -q '^BETABATTERY_PYTHON='; then",
        '    PYTHON_BIN="$(printenv BETABATTERY_PYTHON)"',
        "else",
        "    BETA_PP_PREFIX=$(conda env list --json | python -c 'import json,sys; print(next(p for p in json.load(sys.stdin)[\"envs\"] if p.rstrip(\"/\").endswith(\"/envs/pp\")))')",
        '    PYTHON_BIN="$BETA_PP_PREFIX/bin/python"',
        "fi",
        'if [[ ! -x "$PYTHON_BIN" ]]; then echo "pp environment Python is unavailable: $PYTHON_BIN" >&2; exit 2; fi',
    ]


def _write_followthrough_templates(
    *, output_dir: Path, worktree: Path, data_root: Path, results_root: Path, model_dir: Path,
) -> tuple[Path, Path]:
    slurm_dir = output_dir / "slurm"
    logs_dir = output_dir / "slurm_logs"
    shared_config = output_dir / "shared_config.json"
    pools_root = output_dir / "pools"
    q25_out = model_dir / Q25_MODEL_SUBDIR
    q25_script = slurm_dir / "fit_q25.sbatch"
    q25_cli = worktree / Q25_CLI_RELATIVE
    q25_command = " ".join([
        '"$PYTHON_BIN"', shlex.quote(q25_cli.as_posix()),
        "--shared-config", shlex.quote(shared_config.as_posix()),
        "--pools-root", shlex.quote(pools_root.as_posix()),
        "--out-dir", shlex.quote(q25_out.as_posix()),
    ])
    q25_lines = [
        "#!/bin/bash",
        "#SBATCH --partition=CPUcompute",
        "#SBATCH --cpus-per-task=1",
        "#SBATCH --mail-type=END,FAIL",
        f"#SBATCH --output={logs_dir}/q25-%j.out",
        f"#SBATCH --error={logs_dir}/q25-%j.err",
        "set -euo pipefail",
        f"cd {shlex.quote(worktree.as_posix())}",
        "export PYTHONPATH=src:.",
        "export OMP_NUM_THREADS=1",
        "export OPENBLAS_NUM_THREADS=1",
        "export MKL_NUM_THREADS=1",
        *_python_setup(),
        f"export BETABATTERY_DATA_DIR={shlex.quote(data_root.as_posix())}",
        f"export BETABATTERY_RESULTS_DIR={shlex.quote(results_root.as_posix())}",
        q25_command,
        "",
    ]
    q25_script.write_text("\n".join(q25_lines), encoding="utf-8")
    q25_script.chmod(0o755)

    submit_script = slurm_dir / "submit_chain.sh"
    submit_lines = [
        "#!/bin/bash",
        "set -euo pipefail",
        'if [[ $# -ne 1 || ! "$1" =~ ^[0-9]+$ ]]; then',
        '    echo "usage: $0 <completed-native-job-id>" >&2',
        "    exit 2",
        "fi",
        'script_dir=$(cd -- "$(dirname -- "$0")" && pwd)',
        'native_job="$1"',
        'shard_job=$(sbatch --parsable --dependency="afterok:${native_job}" "$script_dir/run_shards.sbatch" | cut -d ";" -f1)',
        'merge_job=$(sbatch --parsable --dependency="afterok:${shard_job}" "$script_dir/merge_pools.sbatch" | cut -d ";" -f1)',
        'train_job=$(sbatch --parsable --dependency="afterok:${merge_job}" "$script_dir/train_shared.sbatch" | cut -d ";" -f1)',
        'q25_job=$(sbatch --parsable --dependency="afterok:${train_job}" "$script_dir/fit_q25.sbatch" | cut -d ";" -f1)',
        'printf "native=%s shards=%s merge=%s train=%s q25=%s\\n" "$native_job" "$shard_job" "$merge_job" "$train_job" "$q25_job"',
        "",
    ]
    submit_script.write_text("\n".join(submit_lines), encoding="utf-8")
    submit_script.chmod(0o755)
    return submit_script, q25_script


def prepare(
    *, task_manifest_path: Path, worktree: Path, results_root: Path, data_root: Path,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    worktree = worktree.expanduser().resolve()
    results_root = results_root.expanduser().resolve()
    data_root = data_root.expanduser().resolve()
    pool_cli = worktree / POOL_CLI_RELATIVE
    if not pool_cli.is_file():
        raise FollowthroughError(f"execution worktree is missing the registered W13 CLI: {pool_cli}")
    if not (worktree / Q25_CLI_RELATIVE).is_file():
        raise FollowthroughError("execution worktree is missing the registered q25 fit CLI")

    source_path, source_manifest = build_source_manifest(
        task_manifest_path=task_manifest_path, data_root=data_root, results_root=results_root,
    )
    if source_path.exists():
        raise FollowthroughError(f"refusing to overwrite W13 source manifest: {source_path}")
    dev_root = results_root / STAGE_RELATIVE
    output_dir = (output_dir or dev_root / DEFAULT_POOL_OUTPUT).expanduser().resolve()
    try:
        output_dir.relative_to(dev_root.resolve())
    except ValueError as exc:
        raise FollowthroughError("W13 runtime output must remain under coupled_191d_development") from exc
    if output_dir == dev_root.resolve() or output_dir.exists():
        raise FollowthroughError(f"refusing to overwrite or place output at the 191D result root: {output_dir}")

    model_dir = worktree / MODEL_RELATIVE
    if model_dir.exists():
        raise FollowthroughError(f"refusing to reuse an existing 191D model path: {model_dir}")
    _write_json_new(source_path, source_manifest)

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(worktree / "src"), str(worktree), env.get("PYTHONPATH", ""))).rstrip(os.pathsep)
    env["BETABATTERY_DATA_DIR"] = data_root.as_posix()
    env["BETABATTERY_RESULTS_DIR"] = results_root.as_posix()
    completed = subprocess.run(
        [sys.executable, pool_cli.as_posix(), "prepare-stage-a", "--source-manifest", source_path.as_posix(), "--output-dir", output_dir.as_posix()],
        cwd=worktree, env=env, text=True, capture_output=True,
    )
    if completed.returncode != 0:
        raise FollowthroughError(
            "registered prepare-stage-a CLI failed without submitting work:\n"
            + completed.stdout + completed.stderr
        )

    pool_manifest = _read_json(output_dir / "pool_manifest.json")
    shared = _read_json(output_dir / "shared_config.json")
    if (
        pool_manifest.get("endpoint_count") != 36
        or pool_manifest.get("candidate_attempt_count") != 36 * 128
        or pool_manifest.get("num_shards") != 2
        or pool_manifest.get("cell_groups") != EXPECTED_GROUPS
    ):
        raise FollowthroughError("prepare-stage-a output does not match the registered 36-endpoint 2-shard pool")
    if shared.get("training", {}).get("updates") != 2000 or shared.get("training", {}).get("device") != "cuda":
        raise FollowthroughError("prepare-stage-a output does not retain the 2,000-update CUDA training recipe")
    if shared.get("model_artifact_root") != MODEL_RELATIVE.as_posix():
        raise FollowthroughError("W13 config model artifact path differs from its registered worktree slot")

    train_script = (output_dir / "slurm/train_shared.sbatch").read_text(encoding="utf-8")
    if f"--model-dir {model_dir.as_posix()}" not in train_script:
        raise FollowthroughError("GPU template does not target the independent W13 191D model slot")
    if "--array=0-71%64" not in (output_dir / "slurm/run_shards.sbatch").read_text(encoding="utf-8"):
        raise FollowthroughError("W13 CPU array template does not retain 72 shards capped at 64 concurrent tasks")

    submit_script, q25_script = _write_followthrough_templates(
        output_dir=output_dir, worktree=worktree, data_root=data_root,
        results_root=results_root, model_dir=model_dir,
    )
    for path in (
        output_dir / "slurm/run_shards.sbatch",
        output_dir / "slurm/merge_pools.sbatch",
        output_dir / "slurm/train_shared.sbatch",
        q25_script,
        submit_script,
    ):
        subprocess.run(["bash", "-n", path.as_posix()], check=True, capture_output=True, text=True)

    return {
        "status": "prepared_not_submitted",
        "native_chains": 12,
        "rpt_checkpoint_identities": 36,
        "cell_groups": EXPECTED_GROUPS,
        "endpoints": 36,
        "shards": 72,
        "attempts_per_endpoint": 128,
        "attempts_per_shard": 64,
        "gpu_updates": 2000,
        "gpu_device": "cuda",
        "model_dir": model_dir.as_posix(),
        "q25_out_dir": (model_dir / Q25_MODEL_SUBDIR).as_posix(),
        "source_manifest": source_path.as_posix(),
        "runtime_dir": output_dir.as_posix(),
        "submit_script": submit_script.as_posix(),
        "submit_example": f"bash {submit_script.as_posix()} <native_job_id>",
        "q25_fit_jobs": 1,
        "q25_dependency": "afterok on the 2,000-update GPU train job",
        "slurm_submit_not_run": True,
    }


def _make_synthetic_native_inputs(root: Path, worktree: Path) -> tuple[Path, Path, Path, Path]:
    sys.path.insert(0, (worktree / "src").as_posix())
    sys.path.insert(0, worktree.as_posix())
    from mscc_simulation.trapping_pool import ConservedTrappingPoolSpec

    data_root = root / "data"
    data_root.mkdir()
    results_root = root / "results"
    dev_root = results_root / STAGE_RELATIVE
    task_root = dev_root / "native_chain_launch"
    task_root.mkdir(parents=True)
    task_path = task_root / "native_chain_tasks.json"
    seven_d = [-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0]
    spec = ConservedTrappingPoolSpec(
        alpha=FROZEN_COUPLING[0], tau_f_h=FROZEN_COUPLING[1],
        tau_s_h=FROZEN_COUPLING[2], a_int_ref_m2=12.0, u_star_v=0.3,
    ).as_metadata()
    histories = {
        2: "MMMM", 3: "MMMM", 4: "MMMM",
        41: "DDDD", 46: "DDDD", 52: "DDDD",
        70: "HHHH", 71: "HHHH", 76: "HHHH",
        1: "MMMM", 40: "DDDD", 81: "HHHH",
    }
    roster: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    for group, cells in EXPECTED_GROUPS.items():
        for cell_id in cells:
            history = histories[cell_id]
            chain_dir = dev_root / "synthetic_native_chains" / f"cell_{cell_id}"
            chain_dir.mkdir(parents=True)
            coordinates = [0.1 * (index + 1) for index in range(11)]
            rpts: dict[str, Any] = {}
            checkpoint_map: dict[str, str] = {}
            for rpt_cycle in TARGET_RPTS:
                checkpoint = chain_dir / f"rpt_{rpt_cycle}/full_charge_checkpoint/endpoint_checkpoint.json"
                checkpoint.parent.mkdir(parents=True)
                event = f"rpt{rpt_cycle}_full_charge_after_soc_pulses"
                metadata = {
                    "checkpoint_version": 2,
                    "state_serialization": SERIALIZATION,
                    "cell_id": cell_id,
                    "rpt_cycle": rpt_cycle,
                    "batch": {
                        "cell_id": cell_id, "rpt_cycle": rpt_cycle,
                        "kind": "full_charge", "history_code": history, "mode_c_rate": 0.1,
                    },
                    "provenance": {
                        "cell_id": cell_id, "rpt_cycle": rpt_cycle,
                        "completed_event": event, "protocol_code": history,
                        "sampling_coordinates_11d": coordinates,
                    },
                    "trapping_pool": spec,
                    "seven_d_log10_values": seven_d,
                }
                _write_json_new(checkpoint, metadata)
                rpts[str(rpt_cycle)] = {"full_charge_checkpoint": checkpoint.as_posix()}
                checkpoint_map[str(rpt_cycle)] = checkpoint.as_posix()
            summary_path = chain_dir / "chain_summary.json"
            _write_json_new(summary_path, {
                "status": "completed", "cell_id": cell_id,
                "protocol_history": history, "sampling_coordinates_11d": coordinates,
                "seven_d_log10_values": seven_d, "trapping_pool": spec, "rpts": rpts,
            })
            roster.append({
                "cell_id": cell_id, "protocol_history": history,
                "chain_summary_path": summary_path.as_posix(),
            })
            tasks.append({
                "cell_id": cell_id, "group": group, "protocol_history": history,
                "chain_summary_path": summary_path.as_posix(),
                "required_full_charge_checkpoints": checkpoint_map,
            })

    planned_source = dev_root / SOURCE_MANIFEST_NAME
    manifest = {
        "schema_version": 1,
        "status": "prepared_not_submitted",
        "task_count": 12,
        "tasks": tasks,
        "calibration_selection": {
            "alpha": FROZEN_COUPLING[0], "tau_f_h": FROZEN_COUPLING[1],
            "tau_s_h": FROZEN_COUPLING[2],
        },
        "seven_d_log10_order": [f"theta_{index}" for index in range(7)],
        "seven_d_log10_values": seven_d,
        "w13_source_manifest_mapping": {
            "planned_manifest_path": planned_source.as_posix(),
            "cell_roster": roster,
            "cell_groups": EXPECTED_GROUPS,
            "mechanics_identity": EXPECTED_MECHANICS,
            "seven_d_log10_order": [f"theta_{index}" for index in range(7)],
            "seven_d_log10_values": seven_d,
        },
    }
    _write_json_new(task_path, manifest)
    return task_path, data_root, results_root, dev_root / DEFAULT_POOL_OUTPUT


def self_test(worktree: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="stage_a_191d_preflight_") as scratch:
        root = Path(scratch)
        task_manifest, data_root, results_root, output_dir = _make_synthetic_native_inputs(root, worktree)
        result = prepare(
            task_manifest_path=task_manifest, worktree=worktree,
            results_root=results_root, data_root=data_root, output_dir=output_dir,
        )
        if result["native_chains"] != 12 or result["rpt_checkpoint_identities"] != 36:
            raise FollowthroughError("synthetic source identity check failed")
        manifest = _read_json(output_dir / "pool_manifest.json")
        if manifest["num_shards"] != 2 or manifest["endpoint_count"] != 36:
            raise FollowthroughError("synthetic W13 pool manifest count check failed")
        if any(int(row["candidate_count"]) != 128 for row in manifest["endpoints"]):
            raise FollowthroughError("synthetic W13 endpoint attempt count differs from 128")
        if "56334" in (output_dir / "slurm/submit_chain.sh").read_text(encoding="utf-8"):
            raise FollowthroughError("synthetic submission wrapper retained the stale default upstream ID")
        q25_text = (output_dir / "slurm/fit_q25.sbatch").read_text(encoding="utf-8")
        if q25_text.count("joule_mj1_fit_stage_a_capacity_surrogate.py") != 1:
            raise FollowthroughError("synthetic dependency template must run q25 fitting once")
        if result["q25_out_dir"] not in q25_text or "#SBATCH --partition=CPUcompute" not in q25_text:
            raise FollowthroughError("synthetic q25 fit must be CPU-bound inside the 191D model slot")
        submit_text = (output_dir / "slurm/submit_chain.sh").read_text(encoding="utf-8")
        if "afterok:${native_job}" not in submit_text or "afterok:${train_job}" not in submit_text:
            raise FollowthroughError("synthetic dependency chain must gate W13 on native and q25 on GPU success")
        return {
            "status": "passed",
            "synthetic_native_chains": 12,
            "synthetic_rpt_identities": 36,
            "endpoint_count": manifest["endpoint_count"],
            "shard_count": manifest["endpoint_count"] * manifest["num_shards"],
            "attempts_per_endpoint": manifest["candidate_count_per_endpoint"],
            "attempts_per_shard": manifest["candidate_count_per_endpoint"] // manifest["num_shards"],
            "gpu_updates": 2000,
            "q25_fit_count": 1,
            "q25_dependency": "afterok GPU train",
            "temporary_outputs_cleaned": True,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run synthetic metadata-only preparation in a temporary directory")
    parser.add_argument("--task-manifest", type=Path, help="completed native_chain_tasks.json")
    parser.add_argument("--worktree", type=Path, default=PROJECT_ROOT / "worktrees/stage_a_nonlinear_m3")
    parser.add_argument("--results-root", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--data-root", type=Path, help="defaults to BETABATTERY_DATA_DIR")
    parser.add_argument("--output-dir", type=Path, help="defaults under coupled_191d_development")
    args = parser.parse_args()
    worktree = args.worktree.expanduser().resolve()
    if args.self_test:
        print(json.dumps(self_test(worktree), ensure_ascii=False, indent=2))
        return 0
    raw_data_root = args.data_root or (Path(os.environ["BETABATTERY_DATA_DIR"]) if os.environ.get("BETABATTERY_DATA_DIR") else None)
    if raw_data_root is None:
        parser.error("set BETABATTERY_DATA_DIR or pass --data-root after the native chains complete")
    task_manifest_path = args.task_manifest or (args.results_root / NATIVE_TASK_RELATIVE)
    if not task_manifest_path.is_absolute():
        task_manifest_path = args.results_root / task_manifest_path
    try:
        result = prepare(
            task_manifest_path=task_manifest_path, worktree=worktree,
            results_root=args.results_root, data_root=raw_data_root,
            output_dir=args.output_dir,
        )
    except (FollowthroughError, OSError, subprocess.CalledProcessError) as exc:
        print(f"preparation refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
