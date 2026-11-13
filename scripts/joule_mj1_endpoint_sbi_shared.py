#!/usr/bin/env python
"""Prepare or run the frozen 12-cell, full-native endpoint SBI workflow."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from project_paths import PROJECT_ROOT


DEFAULT_CONFIG = Path("configs/joule_mj1_endpoint_sbi_shared.json")
DEFAULT_POOL_ROOT = Path("results/MSCC/endpoint_shared_prior_1000")
DEFAULT_NATIVE_ROOT = Path("results/MSCC/endpoint_shared_native")


def _rooted(path: Path) -> Path:
    return path.expanduser().resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _cell_values(items: list[str] | None, *, name: str) -> dict[int, str]:
    values: dict[int, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"{name} entries must use CELL_ID=VALUE")
        cell_text, value = item.split("=", 1)
        cell_id = int(cell_text)
        if cell_id < 1 or not value or cell_id in values:
            raise ValueError(f"invalid or duplicate {name} entry {item!r}")
        values[cell_id] = value
    return values


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite preflight report {path}")
    temporary = path.with_name(f".{path.name}.pending")
    try:
        temporary.write_text(
            json.dumps(_json_value(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    result.add_argument("--pool", action="append", metavar="CELL_ID=DATASET_ROOT")
    result.add_argument("--native-checkpoint", action="append", metavar="CELL_ID=CHECKPOINT_JSON")
    result.add_argument("--pool-root", type=Path, default=DEFAULT_POOL_ROOT)
    result.add_argument("--native-root", type=Path, default=DEFAULT_NATIVE_ROOT)
    result.add_argument("--pool-status", action="append", metavar="CELL_ID=STATUS")
    result.add_argument("--pool-reason", action="append", metavar="CELL_ID=TEXT")
    result.add_argument("--data-root", type=Path, default=Path("data"))
    result.add_argument("--model-dir", type=Path)
    result.add_argument("--output-dir", type=Path)
    result.add_argument("--report-path", type=Path, help="optional path for the preflight JSON report")
    result.add_argument("--train", action="store_true", help="train once only when the full contract and all inputs are ready")
    return result


def _resolved_paths(config: dict[str, Any], args: argparse.Namespace) -> tuple[dict[int, Path], dict[int, Path]]:
    from calibration.joule_mj1_endpoint_sbi_shared import parse_cell_paths

    cells = [int(item["cell_id"]) for item in config["cell_endpoints"]]
    if args.pool:
        pools = parse_cell_paths(args.pool, name="--pool")
    else:
        pool_root = _rooted(args.pool_root)
        pools = {cell_id: pool_root / f"cell_{cell_id}" for cell_id in cells}
    if args.native_checkpoint:
        checkpoints = parse_cell_paths(args.native_checkpoint, name="--native-checkpoint")
    else:
        native_root = _rooted(args.native_root)
        checkpoints = {
            cell_id: native_root / f"cell_{cell_id}/interval/endpoint_full_charge/endpoint_checkpoint.json"
            for cell_id in cells
        }
    unexpected = (set(pools) | set(checkpoints)) - set(cells)
    if unexpected:
        raise ValueError(f"pool/checkpoint paths name cells outside the frozen cohort: {sorted(unexpected)}")
    return pools, checkpoints


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    from calibration.joule_mj1_endpoint_sbi_shared import (
        load_shared_config,
        prepare_shared_inputs,
        train_and_evaluate_shared,
    )

    config_path = _rooted(args.config)
    config = load_shared_config(config_path)
    dataset_roots, checkpoint_paths = _resolved_paths(config, args)
    pool_statuses = _cell_values(args.pool_status, name="--pool-status")
    pool_reasons = _cell_values(args.pool_reason, name="--pool-reason")
    allowed_statuses = {
        "running", "failed", "cancelled", "unknown", "not_attempted", "configuration_error"
    }
    invalid_statuses = set(pool_statuses.values()) - allowed_statuses
    if invalid_statuses:
        raise ValueError(f"unsupported pool statuses: {sorted(invalid_statuses)}")
    prepared = prepare_shared_inputs(
        config,
        dataset_roots=dataset_roots,
        checkpoint_paths=checkpoint_paths,
        pool_statuses={cell: value for cell, value in pool_statuses.items()},
        pool_reasons=pool_reasons,
        data_root=_rooted(args.data_root),
    )

    if prepared.get("status") == "inputs_ready":
        if args.train:
            result = train_and_evaluate_shared(
                prepared,
                config,
                config_path=config_path,
                model_dir=None if args.model_dir is None else _rooted(args.model_dir),
                output_dir=None if args.output_dir is None else _rooted(args.output_dir),
            )
            print(json.dumps(_json_value(result), ensure_ascii=False, indent=2, allow_nan=False))
            return 0
        report = {
            "schema_version": 1,
            "status": "inputs_ready",
            "training_performed": False,
            "model_loaded": False,
            "expected_initialization_semantics": config["expected_initialization_semantics"],
            "preflight": prepared["report"],
        }
        exit_code = 0
    else:
        inner_report = prepared.get("report", {})
        status = prepared.get("status", "inputs_incomplete")
        report = {
            "schema_version": 1,
            "status": "inputs_incomplete",
            "preflight_status": status,
            "pool_metadata_status": inner_report.get("status"),
            "expected_initialization_semantics": config["expected_initialization_semantics"],
            "training_performed": False,
            "model_loaded": False,
            "native_state_deserialized": False,
            "expected_endpoint_count": inner_report.get("expected_endpoint_count"),
            "expected_attempt_count_per_endpoint": inner_report.get("expected_attempt_count_per_endpoint"),
            "expected_attempt_count_total": inner_report.get("expected_attempt_count_total"),
            "actual_attempt_count_total": inner_report.get("actual_attempt_count_total"),
            "known_attempt_count_sum": inner_report.get("known_attempt_count_sum"),
            "actual_attempt_count_complete": inner_report.get("actual_attempt_count_complete"),
            "pool_status_counts": inner_report.get("pool_status_counts"),
            "attempts_by_group": inner_report.get("attempts_by_group"),
            "attempts_are_not_fabricated": inner_report.get("attempts_are_not_fabricated", True),
            "pool_records": inner_report.get("pools", inner_report.get("pool_records", [])),
            "cell_groups": inner_report.get("cell_groups", config.get("cell_groups")),
        }
        if not inner_report.get("initialization_semantics_compatible", False):
            report["incomplete_reason"] = "pool semantics or required per-cell attempts are incomplete"
        exit_code = 2 if args.train else 0

    if args.report_path is not None:
        path = _rooted(args.report_path)
        report["report_path"] = path.as_posix()
        _write_report(path, report)
    print(json.dumps(_json_value(report), ensure_ascii=False, indent=2, allow_nan=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
