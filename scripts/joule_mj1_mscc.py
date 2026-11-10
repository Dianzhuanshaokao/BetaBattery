#!/usr/bin/env python
"""Run the fixed two-action, six-cycle Joule MJ1 P2D validation through Gymnasium."""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
from enum import Enum
import json
import math
import os
from pathlib import Path
import traceback
from typing import Any, Mapping

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "configs/joule_mj1_mscc.json")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.getenv("BETABATTERY_DATA_DIR", root / "data")),
        help="read-only project data root",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(os.getenv("BETABATTERY_RESULTS_DIR", root / "results")),
    )
    parser.add_argument("--output-dir", type=Path, help="new run directory; existing paths are refused")
    return parser


def load_config(path: str | Path) -> dict[str, Any]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config.get("purpose") != "fixed_cell_1_mscc_engine_validation":
        raise ValueError("unexpected MSCC validation config purpose")
    if config["source"]["dataset_role"] != "Joule-adapted":
        raise ValueError("MSCC inputs must retain their Joule-adapted source identity")
    if config["validation"]["prepare_count"] != 1:
        raise ValueError("the fixed run prepares one shared master state")
    if len(config["validation"]["branches"]) != 2:
        raise ValueError("the fixed run has exactly two action branches")
    branches = config["validation"]["branches"]
    expected_actions = ((1.0, 1.0, 1.0, 1.0), (1.5, 1.0, 0.75, 0.5))
    if tuple(tuple(float(value) for value in branch["action"]) for branch in branches) != expected_actions:
        raise ValueError("the fixed actions are [1,1,1,1] and [1.5,1,0.75,0.5]")
    if any(branch["cycles"] != 3 for branch in branches):
        raise ValueError("each action branch must contain three cycles")
    if config["environment"]["reward"] != 0 or config["environment"]["reward_enabled"]:
        raise ValueError("the minimal environment reward is disabled and fixed at zero")
    if (not config["validation"]["fixed_attempts_no_retry_or_replacement"]
            or config["validation"]["training"]
            or config["validation"]["surrogate"]
            or config["validation"]["rul"]
            or config["validation"]["parameter_truth_available"]
            or config["validation"]["scientific_verdict_enabled"]):
        raise ValueError("this validation has no retries, training, surrogate, RUL, or scientific verdict")
    return config


def build_run_plan(config: Mapping[str, Any]) -> dict[str, Any]:
    branches = []
    for branch in config["validation"]["branches"]:
        branches.append({
            "name": branch["name"],
            "action": [float(value) for value in branch["action"]],
            "cycles": [
                {"cycle_number": cycle, "status": "planned"}
                for cycle in range(1, int(branch["cycles"]) + 1)
            ],
        })
    return {
        "prepare_count": int(config["validation"]["prepare_count"]),
        "cycles_per_branch": int(config["validation"]["branches"][0]["cycles"]),
        "branches": branches,
    }


def create_output_dir(path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        output.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(f"refusing to overwrite existing run output: {output}") from exc
    return output


def _jsonable(value: Any) -> Any:
    if hasattr(value, "as_record") and callable(value.as_record):
        return _jsonable(value.as_record())
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_value": str(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported result value type: {type(value).__name__}")


def _write_json(path: Path, payload: Any) -> None:
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    pending.replace(path)


def _default_output_dir(results_root: Path) -> Path:
    run_name = os.getenv("SLURM_JOB_ID", "cell_1_rpt_100_two_actions_six_cycles")
    return results_root / "MSCC" / run_name


def _engine_inputs(config: Mapping[str, Any], project_root: Path, data_root: Path, results_root: Path):
    """Keep physical input selection and assembly out of the runtime CLI."""
    from degradation.joule_mj1_mscc_inputs import build_mscc_engine_factory

    return build_mscc_engine_factory(
        config,
        project_root=project_root,
        data_root=data_root,
        results_root=results_root,
    )


def _result_record(value: Any) -> dict[str, Any]:
    if hasattr(value, "as_record") and callable(value.as_record):
        return _jsonable(value.as_record())
    if isinstance(value, Mapping):
        return _jsonable(value)
    raise TypeError("Gymnasium info must expose the raw EngineResult or its record")


def _not_attempted(branch_name: str, cycle_number: int, reason: str) -> dict[str, Any]:
    return {
        "branch": branch_name,
        "cycle_number": cycle_number,
        "status": "not_attempted",
        "reason": reason,
        "result_path": f"{branch_name}_cycle_{cycle_number:03d}.json",
    }


_MSCC_LEDGER_FIELDS = (
    "inventory_loss",
    "total_lost_increment",
    "side_reaction_loss_increment",
    "lam_loss_increment",
)


def _lithium_balance_diagnostics(
    cycles: list[Mapping[str, Any]], *, amount_tolerance_mol: float | None
) -> dict[str, Any]:
    """Summarize each branch's recorded batch ledgers without filling missing values."""
    tolerance = amount_tolerance_mol
    if (isinstance(tolerance, bool) or not isinstance(tolerance, (int, float))
            or not math.isfinite(float(tolerance)) or float(tolerance) < 0):
        tolerance = None
    else:
        tolerance = float(tolerance)

    per_cycle = []
    inventory_batch_residuals = []
    whole_cell_residuals = []
    branch_ledger_values: dict[str, list[float]] = {
        name: [] for name in _MSCC_LEDGER_FIELDS
    }
    branch_ledger_batch_count = 0
    branch_ledger_batch_missing = 0
    ledger_cycles_with_values = 0
    inventory_batch_records = 0
    inventory_batch_missing = 0
    whole_cell_batch_records = 0
    whole_cell_batch_missing = 0
    inventory_cycles_with_diagnostics = 0
    inventory_cycles_missing_diagnostics = 0
    whole_cell_cycles_with_diagnostics = 0
    whole_cell_cycles_missing_diagnostics = 0
    attempted_cycles = 0
    not_attempted_cycles = 0
    trajectory_record_count = 0

    def finite_mol(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        value = float(value)
        return value if math.isfinite(value) else None

    def signed_sum(values: list[float]) -> float | None:
        return math.fsum(values) if values else None

    for cycle in cycles:
        attempted = cycle.get("status") != "not_attempted"
        if attempted:
            attempted_cycles += 1
        else:
            not_attempted_cycles += 1

        result = cycle.get("result")
        trajectory = result.get("trajectory") if isinstance(result, Mapping) else None
        trajectory = trajectory if isinstance(trajectory, (list, tuple)) else ()
        trajectory_record_count += len(trajectory)
        inventory_residuals = []
        inventory_missing = 0
        whole_cell_values = []
        whole_cell_missing = 0
        cycle_ledger_values: dict[str, list[float]] = {
            name: [] for name in _MSCC_LEDGER_FIELDS
        }
        cycle_ledger_batch_count = 0
        cycle_ledger_batch_missing = 0
        for record in trajectory:
            if not isinstance(record, Mapping):
                continue
            dryout = record.get("dryout_observables")
            if isinstance(dryout, Mapping):
                inventory_batch_records += 1
                ledger = dryout.get("lithium_balance_diagnostics_mol")
                inventory_residual = (
                    finite_mol(ledger.get("inventory_vs_side_reactions_plus_lam_residual"))
                    if isinstance(ledger, Mapping) else None
                )
                if inventory_residual is not None:
                    inventory_residuals.append(inventory_residual)
                else:
                    inventory_missing += 1

                if isinstance(ledger, Mapping):
                    cycle_ledger_batch_count += 1
                    batch_missing = False
                    for name in _MSCC_LEDGER_FIELDS:
                        value = finite_mol(ledger.get(name))
                        if value is None:
                            batch_missing = True
                        else:
                            cycle_ledger_values[name].append(value)
                            branch_ledger_values[name].append(value)
                    if batch_missing:
                        cycle_ledger_batch_missing += 1

                whole_cell_batch_records += 1
                whole_cell_residual = finite_mol(
                    record.get("whole_cell_lithium_balance_residual_mol")
                )
                if whole_cell_residual is not None:
                    whole_cell_values.append(whole_cell_residual)
                else:
                    whole_cell_missing += 1
            else:
                # Non-ledger trace/placeholders are not missing batch diagnostics.
                whole_cell_residual = finite_mol(
                    record.get("whole_cell_lithium_balance_residual_mol")
                )
                if whole_cell_residual is not None:
                    whole_cell_values.append(whole_cell_residual)

        branch_ledger_batch_count += cycle_ledger_batch_count
        branch_ledger_batch_missing += cycle_ledger_batch_missing
        cycle_has_ledger_values = any(cycle_ledger_values.values())
        if cycle_has_ledger_values:
            ledger_cycles_with_values += 1

        inventory_status = (
            "partial" if inventory_residuals and inventory_missing
            else "available" if inventory_residuals
            else "missing" if inventory_missing
            else "missing" if attempted
            else "not_attempted"
        )
        whole_cell_status = (
            "partial" if whole_cell_values and whole_cell_missing
            else "available" if whole_cell_values
            else "missing" if whole_cell_missing
            else "missing" if attempted
            else "not_attempted"
        )
        ledger_status = (
            "partial" if cycle_has_ledger_values and cycle_ledger_batch_missing
            else "available" if cycle_has_ledger_values
            else "missing" if cycle_ledger_batch_count
            else "missing" if attempted
            else "not_attempted"
        )
        if inventory_residuals:
            inventory_cycles_with_diagnostics += 1
            inventory_batch_residuals.extend(inventory_residuals)
        elif attempted:
            inventory_cycles_missing_diagnostics += 1
        if whole_cell_values:
            whole_cell_cycles_with_diagnostics += 1
            whole_cell_residuals.extend(whole_cell_values)
        elif attempted:
            whole_cell_cycles_missing_diagnostics += 1
        inventory_batch_missing += inventory_missing
        whole_cell_batch_missing += whole_cell_missing

        per_cycle.append({
            "cycle_number": cycle.get("cycle_number"),
            "status": cycle.get("status"),
            "inventory_diagnostic_status": inventory_status,
            "inventory_residual_signed_sum_mol": (
                math.fsum(inventory_residuals) if inventory_residuals else None
            ),
            "inventory_batch_count": len(inventory_residuals),
            "inventory_batch_missing_count": inventory_missing,
            "ledger_diagnostic_status": ledger_status,
            "inventory_loss_signed_sum_mol": signed_sum(cycle_ledger_values["inventory_loss"]),
            "total_lost_signed_sum_mol": signed_sum(cycle_ledger_values["total_lost_increment"]),
            "side_reaction_loss_signed_sum_mol": signed_sum(
                cycle_ledger_values["side_reaction_loss_increment"]
            ),
            "lam_loss_signed_sum_mol": signed_sum(
                cycle_ledger_values["lam_loss_increment"]
            ),
            "ledger_batch_count": cycle_ledger_batch_count,
            "ledger_batch_missing_count": cycle_ledger_batch_missing,
            "whole_cell_diagnostic_status": whole_cell_status,
            "whole_cell_residual_signed_sum_mol": (
                math.fsum(whole_cell_values) if whole_cell_values else None
            ),
            "whole_cell_residual_absolute_sum_mol": (
                math.fsum(abs(value) for value in whole_cell_values) if whole_cell_values else None
            ),
            "whole_cell_residual_count": len(whole_cell_values),
            "whole_cell_batch_missing_count": whole_cell_missing,
        })

    if inventory_batch_records:
        inventory_status = (
            "partial" if inventory_cycles_missing_diagnostics or inventory_batch_missing else "available"
        )
        maximum_single_batch_residual = (
            max(map(abs, inventory_batch_residuals)) if inventory_batch_residuals else None
        )
        batches_exceeding_tolerance = (
            sum(abs(value) > tolerance for value in inventory_batch_residuals)
            if inventory_batch_residuals and tolerance is not None else None
        )
    else:
        inventory_status = "unavailable"
        maximum_single_batch_residual = None
        batches_exceeding_tolerance = None

    if whole_cell_batch_records or whole_cell_residuals:
        whole_cell_status = (
            "partial" if whole_cell_cycles_missing_diagnostics or whole_cell_batch_missing else "available"
        )
        whole_cell_signed_cumulative = (
            math.fsum(whole_cell_residuals) if whole_cell_residuals else None
        )
        whole_cell_absolute_sum = (
            math.fsum(abs(value) for value in whole_cell_residuals) if whole_cell_residuals else None
        )
    else:
        whole_cell_status = "unavailable"
        whole_cell_signed_cumulative = None
        whole_cell_absolute_sum = None

    available_statuses = {inventory_status, whole_cell_status}
    overall_status = (
        "unavailable" if available_statuses == {"unavailable"}
        else "partial" if "partial" in available_statuses or "unavailable" in available_statuses
        else "available"
    )

    branch_ledger_value_count = sum(
        len(values) for values in branch_ledger_values.values()
    )
    branch_ledger_status = (
        "unavailable" if branch_ledger_batch_count == 0 or branch_ledger_value_count == 0
        else "partial" if (
            branch_ledger_batch_missing
            or any(not values for values in branch_ledger_values.values())
        )
        else "available"
    )
    return {
        "status": overall_status,
        "amount_tolerance_mol": tolerance,
        "per_cycle": per_cycle,
        "inventory_vs_side_reactions_plus_lam": {
            "status": inventory_status,
            "single_batch_count": len(inventory_batch_residuals),
            "single_batch_missing_count": inventory_batch_missing,
            "max_abs_single_batch_residual_mol": maximum_single_batch_residual,
            "batches_exceeding_amount_tolerance": batches_exceeding_tolerance,
        },
        "branch_cumulative_ledger": {
            "status": branch_ledger_status,
            "inventory_loss_mol": signed_sum(branch_ledger_values["inventory_loss"]),
            "total_lost_mol": signed_sum(branch_ledger_values["total_lost_increment"]),
            "side_reaction_loss_mol": signed_sum(
                branch_ledger_values["side_reaction_loss_increment"]
            ),
            "lam_loss_mol": signed_sum(branch_ledger_values["lam_loss_increment"]),
            "batch_count": branch_ledger_batch_count,
            "batch_missing_count": branch_ledger_batch_missing,
            "cycles_with_ledger": ledger_cycles_with_values,
            "cycles_without_ledger": max(
                0, attempted_cycles - ledger_cycles_with_values
            ),
        },
        "whole_cell_lithium_balance": {
            "status": whole_cell_status,
            "residual_count": len(whole_cell_residuals),
            "batch_missing_count": whole_cell_batch_missing,
            "signed_cumulative_residual_mol": whole_cell_signed_cumulative,
            "absolute_sum_residual_mol": whole_cell_absolute_sum,
        },
        "coverage": {
            "cycle_count": len(cycles),
            "attempted_cycles": attempted_cycles,
            "cycles_not_attempted": not_attempted_cycles,
            "trajectory_record_count": trajectory_record_count,
            "inventory_cycles_with_diagnostics": inventory_cycles_with_diagnostics,
            "inventory_cycles_missing_diagnostics": inventory_cycles_missing_diagnostics,
            "whole_cell_cycles_with_diagnostics": whole_cell_cycles_with_diagnostics,
            "whole_cell_cycles_missing_diagnostics": whole_cell_cycles_missing_diagnostics,
        },
    }


def _write_readme(output_dir: Path, summary: Mapping[str, Any]) -> None:
    (output_dir / "README.md").write_text(
        f"# Joule MJ1 MSCC：cell {summary['cell_id']} / RPT{summary['rpt_cycle']}\n\n"
        f"本目录保存一次连续 {summary['expected_cycle_count']} 圈的 P2D 运行。输入来源、11D/7D 参数、显式状态假设和 solver 设定见 `inputs.json`；"
        "一次准备过程见 `preparation.json`；每个 action branch/cycle 的原始 Gymnasium 结果见对应 JSON；"
        "全量完成、失败与未尝试状态见 `summary.json`。\n\n"
        f"当前状态：`{summary['status']}`。reward 固定为 0 且未启用；该等温运行不表示热安全验证，也不发出参数真值或科学判定。\n\n"
        "文件由 `scripts/joule_mj1_mscc.py` 写入。保留完整 named-event 轨迹及求解 traceback；不得覆盖本目录。\n",
        encoding="utf-8",
    )


def _write_summary(output_dir: Path, summary: dict[str, Any]) -> int:
    _write_json(output_dir / "summary.json", summary)
    _write_readme(output_dir, summary)
    return 0 if summary["status"] == "completed" else 1


def _protocol_matches_engine(protocol: Mapping[str, Any], engine_protocol: Mapping[str, Any]) -> bool:
    preparation = engine_protocol["preparation"]
    charge = engine_protocol["charge"]
    return_discharge = engine_protocol["return_discharge"]
    action_bounds = [[float(bound[0]), float(bound[1])] for bound in charge["action_bounds_c_rate"]]
    configured_bounds = [
        [float(minimum), float(maximum)]
        for minimum, maximum in zip(protocol["c_rate_min"], protocol["c_rate_max"], strict=True)
    ]
    return all((
        protocol["rated_capacity_ah"] == engine_protocol["nominal_capacity_ah"],
        protocol["temperature_k"] == engine_protocol["temperature_k"],
        protocol["preparation_discharge"]["c_rate"] == preparation["discharge_cc_c_rate"],
        protocol["preparation_discharge"]["cutoff_voltage_v"] == preparation["discharge_voltage_v"],
        protocol["preparation_discharge"]["cv_voltage_v"] == preparation["discharge_cv_voltage_v"],
        protocol["preparation_discharge"]["cv_cutoff_current_a"]
        == preparation["discharge_cv_cutoff_current_a"],
        protocol["preparation_charge"]["c_rate"] == preparation["recharge_cc_c_rate"],
        protocol["preparation_charge"]["target_soc"] == preparation["recharge_target_soc_fraction"],
        protocol["soc_boundaries"][0] == charge["start_soc_fraction"],
        tuple(float(value) for value in protocol["soc_boundaries"][1:])
        == tuple(float(value) for value in charge["stage_targets_soc_fraction"]),
        configured_bounds == action_bounds,
        protocol["pre_80_soc_cutoff_voltage_v"] == charge["pre_80_voltage_cutoff_v"],
        protocol["post_charge_tail"]["switch_to_cv"] == "soc_80pct_or_voltage_4p2v",
        protocol["post_charge_tail"]["cutoff_voltage_v"] == charge["cv_voltage_v"],
        protocol["post_charge_tail"]["cv_cutoff_current_a"] == charge["cv_cutoff_current_a"],
        charge["cv_stop"] == "current_below_0p05c",
        protocol["post_cycle_discharge"]["c_rate"] == return_discharge["c_rate"],
        protocol["post_cycle_discharge"]["target_soc"] == return_discharge["target_soc_fraction"],
        protocol["rest_between_stages_s"] == engine_protocol["extra_rest_s"],
        protocol["current_sign_convention"] == engine_protocol["current_sign"],
    ))


def run_validation(
    config: Mapping[str, Any],
    *,
    project_root: Path,
    data_root: Path,
    results_root: Path,
    output_dir: Path,
) -> int:
    plan = build_run_plan(config)
    summary: dict[str, Any] = {
        "status": "running",
        "dataset_role": config["source"]["dataset_role"],
        "cell_id": config["source"]["cell_id"],
        "rpt_cycle": config["source"]["rpt_cycle"],
        "expected_prepare_count": plan["prepare_count"],
        "attempted_prepare_count": 0,
        "preparation_status": "not_attempted",
        "expected_cycle_count": sum(len(branch["cycles"]) for branch in plan["branches"]),
        "attempted_cycle_count": 0,
        "completed_cycle_count": 0,
        "failed_cycle_count": 0,
        "not_attempted_count": 0,
        "branches": [],
    }
    amount_tolerance_mol = None
    _write_json(output_dir / "config.json", config)

    try:
        engine_factory, inputs = _engine_inputs(config, project_root, data_root, results_root)
        amount_tolerance_mol = inputs.get("amount_tolerance_mol")
        from degradation.joule_mj1_mscc import MSCC_PROTOCOL
        from rl.joule_mj1_mscc_env import JouleMj1MSCCEnv

        protocol = config["protocol"]
        if not _protocol_matches_engine(protocol, MSCC_PROTOCOL):
            raise ValueError("MSCC JSON protocol differs from the engine's registered protocol")
        _write_json(output_dir / "inputs.json", {
            "source": inputs["source"],
            "parameters_and_hypotheses": {key: value for key, value in inputs.items() if key != "source"},
            "protocol": protocol,
            "reward": config["environment"]["reward"],
            "reward_enabled": config["environment"]["reward_enabled"],
        })
    except Exception as exc:
        summary.update({
            "status": "input_or_engine_setup_failed",
            "setup_failure": {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
        })
        for branch in plan["branches"]:
            cycles = [
                _not_attempted(branch["name"], cycle["cycle_number"], "input_or_engine_setup_failed")
                for cycle in branch["cycles"]
            ]
            for cycle in cycles:
                _write_json(output_dir / cycle["result_path"], cycle)
            summary["branches"].append({
                "name": branch["name"],
                "action": branch["action"],
                "status": "not_attempted",
                "cycles": cycles,
                "lithium_balance_diagnostics": _lithium_balance_diagnostics(
                    cycles, amount_tolerance_mol=amount_tolerance_mol
                ),
            })
        summary["not_attempted_count"] = summary["expected_cycle_count"]
        return _write_summary(output_dir, summary)

    factory_calls = 0

    def counted_factory():
        nonlocal factory_calls
        factory_calls += 1
        return engine_factory()

    env = JouleMj1MSCCEnv(engine_factory=counted_factory, max_episode_steps=None)
    try:
        summary["attempted_prepare_count"] = 1
        summary["preparation_status"] = "running"
        observation, reset_info = env.reset()
        preparation = reset_info["preparation_result"]
        preparation_record = _result_record(preparation)
        summary["preparation_status"] = preparation_record.get("status", "unknown")
        _write_json(output_dir / "preparation.json", {
            "status": preparation_record.get("status"),
            "result": preparation_record,
            "initial_observation": observation,
        })
        if preparation_record.get("status") != "completed":
            raise RuntimeError("P2D preparation did not complete")
        if factory_calls != 1:
            raise RuntimeError(f"expected one fresh master engine, got {factory_calls}")
    except Exception as exc:
        if summary["preparation_status"] == "running":
            summary["preparation_status"] = "failed"
        summary.update({
            "status": "preparation_failed",
            "preparation_failure": {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
        })
        for branch in plan["branches"]:
            cycles = [
                _not_attempted(branch["name"], cycle["cycle_number"], "preparation_failed")
                for cycle in branch["cycles"]
            ]
            for cycle in cycles:
                _write_json(output_dir / cycle["result_path"], cycle)
            summary["branches"].append({
                "name": branch["name"],
                "action": branch["action"],
                "status": "not_attempted",
                "cycles": cycles,
                "lithium_balance_diagnostics": _lithium_balance_diagnostics(
                    cycles, amount_tolerance_mol=amount_tolerance_mol
                ),
            })
        summary["not_attempted_count"] = summary["expected_cycle_count"]
        return _write_summary(output_dir, summary)

    for branch_index, branch in enumerate(plan["branches"]):
        if branch_index > 0:
            try:
                observation, reset_info = env.reset()
                if reset_info.get("preparation_result") is not preparation:
                    raise RuntimeError("branch reset did not reuse the shared prepared master")
                if factory_calls != 1:
                    raise RuntimeError("branch reset constructed an additional P2D engine")
            except Exception as exc:
                remaining = [
                    _not_attempted(branch["name"], cycle["cycle_number"], "branch_reset_failed")
                    for cycle in branch["cycles"]
                ]
                for cycle in remaining:
                    _write_json(output_dir / cycle["result_path"], cycle)
                summary["branches"].append({
                    "name": branch["name"],
                    "action": branch["action"],
                    "status": "branch_reset_failed",
                    "reset_failure": {
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    },
                    "cycles": remaining,
                    "lithium_balance_diagnostics": _lithium_balance_diagnostics(
                        remaining, amount_tolerance_mol=amount_tolerance_mol
                    ),
                })
                for cycle in remaining:
                    summary["not_attempted_count"] = summary.get("not_attempted_count", 0) + 1
                continue

        cycle_entries = []
        branch_failed = False
        for cycle in branch["cycles"]:
            cycle_number = cycle["cycle_number"]
            if branch_failed:
                entry = _not_attempted(branch["name"], cycle_number, "prior_cycle_did_not_complete")
            else:
                try:
                    observation, reward, terminated, truncated, info = env.step(
                        np.asarray(branch["action"], dtype=np.float32)
                    )
                    engine_record = _result_record(info["engine_result"])
                    entry = {
                        "branch": branch["name"],
                        "cycle_number": cycle_number,
                        "action": branch["action"],
                        "status": engine_record.get("status"),
                        "terminal_reason": engine_record.get("terminal_reason"),
                        "reward": float(reward),
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                        "observation": observation,
                        "result": engine_record,
                    }
                    summary["attempted_cycle_count"] += 1
                    if reward != config["environment"]["reward"]:
                        entry["cli_contract_error"] = "environment reward differs from configured disabled reward"
                    if entry["status"] == "completed" and not terminated and not truncated and reward == 0:
                        summary["completed_cycle_count"] += 1
                    else:
                        branch_failed = True
                except Exception as exc:
                    summary["attempted_cycle_count"] += 1
                    branch_failed = True
                    entry = {
                        "branch": branch["name"],
                        "cycle_number": cycle_number,
                        "action": branch["action"],
                        "status": "exception",
                        "traceback": traceback.format_exc(),
                    }
            _write_json(output_dir / f"{branch['name']}_cycle_{cycle_number:03d}.json", entry)
            cycle_entries.append(entry)

        branch_status = "completed" if all(item["status"] == "completed" for item in cycle_entries) else "failed_or_incomplete"
        summary["branches"].append({
            "name": branch["name"],
            "action": branch["action"],
            "status": branch_status,
            "lithium_balance_diagnostics": _lithium_balance_diagnostics(
                cycle_entries, amount_tolerance_mol=amount_tolerance_mol
            ),
            "cycles": [
                {
                    "cycle_number": item["cycle_number"],
                    "status": item["status"],
                    "result_path": f"{branch['name']}_cycle_{item['cycle_number']:03d}.json",
                }
                for item in cycle_entries
            ],
        })
        summary["not_attempted_count"] = summary.get("not_attempted_count", 0) + sum(
            item["status"] == "not_attempted" for item in cycle_entries
        )

    summary["status"] = (
        "completed"
        if (summary["attempted_cycle_count"] == summary["expected_cycle_count"]
            and summary["completed_cycle_count"] == summary["expected_cycle_count"])
        else "failed_or_incomplete"
    )
    summary["failed_cycle_count"] = (
        summary["attempted_cycle_count"] - summary["completed_cycle_count"]
    )
    return _write_summary(output_dir, summary)


STUDY_PURPOSE = "cell1_rpt200_mscc_study"
LEGACY_STUDY_PURPOSE = "cell1_rpt200_mscc_100cycles"
STUDY_PURPOSES = frozenset({STUDY_PURPOSE, LEGACY_STUDY_PURPOSE})
STUDY_ACTION = (1.5, 1.0, 0.75, 0.5)


def load_rpt200_study_config(path: str | Path) -> dict[str, Any]:
    """Load the cell 1 post-RPT200 study, including legacy purpose metadata."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config.get("purpose") not in STUDY_PURPOSES:
        raise ValueError("unexpected RPT200 MSCC study purpose")
    source = config["source"]
    degradation = source["degradation"]
    if source["cell_id"] != 1 or source["rpt_cycle"] != 200 or source["source_member"] != "DM/DM_1.csv":
        raise ValueError("the study starts from cell 1 RPT200")
    if (degradation.get("parameter_source") != "interval_posterior_mean"
            or int(degradation.get("start_rpt_cycle", -1)) != 100
            or int(degradation.get("end_rpt_cycle", -1)) != 200):
        raise ValueError("the study inherits the RPT100 to RPT200 posterior mean")
    branches = config["validation"]["branches"]
    if len(branches) != 1:
        raise ValueError("the study runs one action branch")
    cycles = branches[0].get("cycles")
    if type(cycles) is not int or cycles <= 0:
        raise ValueError("study cycles must be a positive integer")
    action = tuple(float(value) for value in branches[0]["action"])
    if action != STUDY_ACTION:
        raise ValueError("the study action is [1.5, 1, 0.75, 0.5]")
    theta = degradation.get("theta_log10")
    if (not isinstance(theta, list) or len(theta) != 7
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(float(value)) for value in theta)):
        raise ValueError("the explicit RPT100 to RPT200 posterior mean needs seven finite log10 values")
    if config["environment"]["reward"] != 0 or config["environment"]["reward_enabled"]:
        raise ValueError("the minimal environment reward is disabled and fixed at zero")
    return config


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    project_root = Path(__file__).resolve().parents[1]
    config_path = args.config if args.config.is_absolute() else (Path.cwd() / args.config)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    output_dir = args.output_dir or _default_output_dir(args.results_root)
    output_dir = create_output_dir(output_dir)
    if raw.get("purpose") in STUDY_PURPOSES:
        config = load_rpt200_study_config(config_path)
    else:
        config = load_config(config_path)
    return run_validation(
        config,
        project_root=project_root,
        data_root=args.data_root,
        results_root=args.results_root,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
