"""Phase 2 ablation trainer CLI reading explicit per-endpoint pool/checkpoint paths."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping

from identification_11d.endpoint_shared import (
    _endpoint_key,
    _entry_rpt_cycles,
    _is_multi_rpt_config,
    load_shared_config_dict,
    prepare_shared_inputs,
    train_and_evaluate_shared,
)
from project_paths import PROJECT_ROOT, data_root


def _rooted(path: str | Path) -> Path:
    p = Path(path).expanduser()
    return p.resolve() if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def build_path_maps(config: Mapping[str, Any]) -> tuple[dict[Any, Path], dict[Any, Path]]:
    multi_rpt = _is_multi_rpt_config(config)
    dataset_roots: dict[Any, Path] = {}
    checkpoint_paths: dict[Any, Path] = {}
    for entry in config["cell_endpoints"]:
        cid = int(entry["cell_id"])
        _, tr = _entry_rpt_cycles(config, entry)
        ep_key = _endpoint_key(cid, tr, multi_rpt=multi_rpt)
        dataset_roots[ep_key] = _rooted(entry["pool_dir"])
        checkpoint_paths[ep_key] = _rooted(entry["checkpoint_path"])
    return dataset_roots, checkpoint_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--diagnostic-samples", type=int, default=256)
    args = parser.parse_args()

    cfg_path = _rooted(args.config)
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    config = load_shared_config_dict(raw)
    dataset_roots, checkpoint_paths = build_path_maps(config)

    prepared = prepare_shared_inputs(
        config,
        dataset_roots=dataset_roots,
        checkpoint_paths=checkpoint_paths,
        data_root=data_root(),
    )
    if prepared.get("status") != "inputs_ready":
        raise RuntimeError(
            "prepare_shared_inputs failed: " + json.dumps(prepared.get("report"), indent=2, default=str)
        )
    prep_summary = {
        "status": prepared["report"]["status"],
        "condition_dimension": prepared["condition_dim"],
        "input_dim": prepared["input_dim"],
        "success_count_by_group": prepared["report"]["success_count_by_group"],
        "excluded_field_names": prepared["report"]["condition_projection"].get("excluded_field_names", []),
    }
    print(json.dumps(prep_summary, indent=2))
    if args.prepare_only:
        return

    res = train_and_evaluate_shared(
        prepared,
        config,
        config_path=cfg_path,
        diagnostic_samples=int(args.diagnostic_samples),
    )
    print(json.dumps({
        "model_dir": str(_rooted(config["model_artifact_root"])),
        "results_root": str(_rooted(config["results_root"])),
        "first_update_loss": res.get("training_report", {}).get("first_update_loss") if isinstance(res, dict) else None,
        "last_update_loss": res.get("training_report", {}).get("last_update_loss") if isinstance(res, dict) else None,
        "early_stopping": (res.get("training_report", {}).get("updates", {}).get("early_stopping") if isinstance(res, dict) else None),
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
