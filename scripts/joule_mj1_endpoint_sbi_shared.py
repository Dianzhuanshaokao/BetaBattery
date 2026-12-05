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
DEFAULT_POOL_ROOT = Path("results/MSCC/endpoint_shared_prior_1000_spatial_product")
DEFAULT_NATIVE_ROOT = Path("results/MSCC/endpoint_shared_native")


def _rooted(path: Path) -> Path:
    return path.expanduser().resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _cell_values(items: list[str] | None, *, name: str) -> dict[int | tuple[int, int], str]:
    from identification_11d.endpoint_shared import parse_endpoint_key

    values: dict[int | tuple[int, int], str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"{name} entries must use CELL_ID=VALUE or CELL_ID@RPT=VALUE")
        cell_text, value = item.split("=", 1)
        key = parse_endpoint_key(cell_text)
        if not value or key in values:
            raise ValueError(f"invalid or duplicate {name} entry {item!r}")
        values[key] = value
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
    result.add_argument("--condition-mode", choices=("identity", "svd"), default=None)
    result.add_argument("--condition-rank", type=int, default=None)
    result.add_argument("--condition-whiten", action="store_true")
    result.add_argument("--near-constant-std-threshold", type=float, default=None)
    result.add_argument("--updates", type=int, default=None)
    result.add_argument("--seed", type=int, default=None)
    result.add_argument("--device", choices=("cpu", "cuda"), default=None)
    result.add_argument("--batch-size", type=int, default=None)
    result.add_argument("--learning-rate", type=float, default=None)
    result.add_argument("--weight-decay", type=float, default=None)
    result.add_argument("--lr-schedule", choices=("constant", "cosine"), default=None)
    result.add_argument("--condition-noise-std", type=float, default=None)
    result.add_argument("--condition-dropout-prob", type=float, default=None)
    result.add_argument("--finetune-base-model", type=Path, default=None)
    result.add_argument("--target-cell-id", type=int, default=None)
    result.add_argument("--target-dataset", type=Path, default=None)
    result.add_argument("--target-checkpoint", type=Path, default=None)
    result.add_argument("--adapt-mode", choices=("finetune", "from_scratch"), default="finetune")
    result.add_argument("--adapt-layers", choices=("all", "embedding_only", "flow_only"), default="all")
    result.add_argument("--internal-val-fraction", type=float, default=0.0)
    result.add_argument("--early-stopping-eval-interval", type=int, default=5)
    result.add_argument("--adapt-budget", type=int, default=150)
    result.add_argument("--weight-anchor", type=float, default=0.0)
    result.add_argument("--diagnostic-samples", type=int, default=1000)
    return result


def _resolved_paths(
    config: dict[str, Any], args: argparse.Namespace
) -> tuple[dict[int | tuple[int, int], Path], dict[int | tuple[int, int], Path]]:
    from identification_11d.endpoint_shared import (
        _endpoint_key,
        _entry_rpt_cycles,
        _is_multi_rpt_config,
        parse_cell_paths,
    )

    multi_rpt = _is_multi_rpt_config(config)
    expected_keys = {
        _endpoint_key(
            int(item["cell_id"]),
            _entry_rpt_cycles(config, item)[1],
            multi_rpt=multi_rpt,
        )
        for item in config["cell_endpoints"]
    }
    pool_root = _rooted(args.pool_root)
    native_root = _rooted(args.native_root)
    if args.pool:
        pools = parse_cell_paths(args.pool, name="--pool")
    elif not multi_rpt:
        pools = {int(item["cell_id"]): pool_root / f"cell_{int(item['cell_id'])}" for item in config["cell_endpoints"]}
    else:
        pools = {}
        for item in config["cell_endpoints"]:
            cid = int(item["cell_id"])
            _, tgt_rpt = _entry_rpt_cycles(config, item)
            pools[(cid, tgt_rpt)] = (
                pool_root / f"cell_{cid}"
                if tgt_rpt == 200
                else pool_root / "multi_rpt" / f"rpt_{tgt_rpt}" / f"cell_{cid}"
            )
    if args.native_checkpoint:
        checkpoints = parse_cell_paths(args.native_checkpoint, name="--native-checkpoint")
    elif not multi_rpt:
        checkpoints = {
            int(item["cell_id"]): native_root
            / f"cell_{int(item['cell_id'])}/interval/endpoint_full_charge/endpoint_checkpoint.json"
            for item in config["cell_endpoints"]
        }
    else:
        checkpoints = {}
        for item in config["cell_endpoints"]:
            cid = int(item["cell_id"])
            _, tgt_rpt = _entry_rpt_cycles(config, item)
            checkpoints[(cid, tgt_rpt)] = (
                native_root / f"cell_{cid}/interval/endpoint_full_charge/endpoint_checkpoint.json"
                if tgt_rpt == 200
                else native_root / "multi_rpt" / f"rpt_{tgt_rpt}" / f"cell_{cid}/interval/endpoint_full_charge/endpoint_checkpoint.json"
            )
    unexpected = (set(pools) | set(checkpoints)) - expected_keys
    if unexpected:
        raise ValueError(f"pool/checkpoint paths name endpoints outside the configured cohort: {sorted(unexpected)}")
    return pools, checkpoints


def _apply_ablation_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    ablation = args.condition_whiten or any(
        value is not None
        for value in (
            args.condition_mode,
            args.condition_rank,
            args.near_constant_std_threshold,
            args.updates,
            args.seed,
            args.device,
            args.batch_size,
            args.learning_rate,
            args.weight_decay,
            args.lr_schedule,
            args.condition_noise_std,
            args.condition_dropout_prob,
        )
    )
    if not ablation:
        return config
    updated = json.loads(json.dumps(config))
    updated["experiment"] = "SBI_endpoint_shared_ablation"
    projection = dict(updated.get("condition_projection") or {})
    if args.condition_mode is not None:
        projection["mode"] = args.condition_mode
    if args.condition_rank is not None:
        projection["rank"] = int(args.condition_rank)
    if args.condition_whiten:
        projection["whiten"] = True
    if args.near_constant_std_threshold is not None:
        projection["near_constant_std_threshold"] = float(args.near_constant_std_threshold)
    if projection:
        updated["condition_projection"] = projection
    training = dict(updated.get("training") or {})
    if args.updates is not None:
        training["updates"] = int(args.updates)
    if args.seed is not None:
        training["seed"] = int(args.seed)
    if args.device is not None:
        training["device"] = args.device
    if args.batch_size is not None:
        training["training_batch_size"] = int(args.batch_size)
    if args.learning_rate is not None:
        training["learning_rate"] = float(args.learning_rate)
    if args.weight_decay is not None:
        training["weight_decay"] = float(args.weight_decay)
    if args.lr_schedule is not None:
        training["lr_schedule"] = args.lr_schedule
    if args.condition_noise_std is not None:
        training["condition_noise_std"] = float(args.condition_noise_std)
    if args.condition_dropout_prob is not None:
        training["condition_dropout_prob"] = float(args.condition_dropout_prob)
    updated["training"] = training
    if args.train and (args.model_dir is None or args.output_dir is None):
        raise ValueError("ablation training requires explicit independent --model-dir and --output-dir")
    return updated


def _run_finetune_cli(args: argparse.Namespace) -> int:
    from identification_11d.endpoint_condition import extract_endpoint_native_condition
    from identification_11d.endpoint_dataset import load_endpoint_sbi_dataset
    from identification_11d.endpoint_shared import finetune_endpoint_posterior_on_target_cell
    from cccv_simulation.endpoint_state import NativeEndpointContext, load_endpoint_checkpoint

    if args.target_cell_id is None or args.target_cell_id < 1:
        raise ValueError("--finetune-base-model requires a valid --target-cell-id")
    if args.model_dir is None or args.output_dir is None:
        raise ValueError("--finetune-base-model requires independent --model-dir and --output-dir")
    target_cell_id = int(args.target_cell_id)
    target_dataset_path = _rooted(
        args.target_dataset
        if args.target_dataset is not None
        else args.pool_root / f"cell_{target_cell_id}"
    )
    target_checkpoint_path = _rooted(
        args.target_checkpoint
        if args.target_checkpoint is not None
        else args.native_root / f"cell_{target_cell_id}/interval/endpoint_full_charge/endpoint_checkpoint.json"
    )
    checkpoint = load_endpoint_checkpoint(target_checkpoint_path)
    target_condition = extract_endpoint_native_condition(
        NativeEndpointContext.from_rpt_checkpoint(checkpoint)
    )
    target_dataset = load_endpoint_sbi_dataset(target_dataset_path)
    report = finetune_endpoint_posterior_on_target_cell(
        base_model_dir=_rooted(args.finetune_base_model),
        target_cell_id=target_cell_id,
        target_dataset=target_dataset,
        target_condition=target_condition,
        output_model_dir=_rooted(args.model_dir),
        output_results_dir=_rooted(args.output_dir),
        adapt_budget=int(args.adapt_budget),
        updates=int(args.updates if args.updates is not None else 80),
        batch_size=int(args.batch_size if args.batch_size is not None else 32),
        learning_rate=float(args.learning_rate if args.learning_rate is not None else 1e-4),
        weight_anchor=float(args.weight_anchor),
        weight_decay=float(args.weight_decay if args.weight_decay is not None else 0.0),
        lr_schedule=str(args.lr_schedule if args.lr_schedule is not None else "constant"),
        adapt_layers=str(args.adapt_layers),
        adapt_mode=str(args.adapt_mode),
        internal_val_fraction=float(args.internal_val_fraction),
        early_stopping_eval_interval=int(args.early_stopping_eval_interval),
        condition_noise_std=float(args.condition_noise_std if args.condition_noise_std is not None else 0.0),
        seed=int(args.seed if args.seed is not None else 0),
        device=str(args.device if args.device is not None else "cpu"),
        diagnostic_samples=int(args.diagnostic_samples),
    )
    print(json.dumps(_json_value({
        "status": "target_cell_finetune_complete",
        "adapt_mode": report["adapt_mode"],
        "adapt_layers": report["adapt_layers"],
        "target_cell_id": report["target_cell_id"],
        "adapt_example_count": report["adapt_example_count"],
        "eval_example_count": report["eval_example_count"],
        "before_eval_nll_mean": report["before_finetuning"]["pairwise_nll"]["mean"],
        "after_eval_nll_mean": report["after_finetuning"]["pairwise_nll"]["mean"],
        "eval_nll_delta_after_minus_before": report["eval_nll_delta_after_minus_before"],
        "output_model_dir": report["output_model_dir"],
    }), ensure_ascii=False, indent=2, allow_nan=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.finetune_base_model is not None:
        return _run_finetune_cli(args)
    from identification_11d.endpoint_shared import (
        load_shared_config,
        load_shared_config_dict,
        prepare_shared_inputs,
        train_and_evaluate_shared,
    )

    config_path = _rooted(args.config)
    config = load_shared_config_dict(_apply_ablation_overrides(load_shared_config(config_path), args))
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
