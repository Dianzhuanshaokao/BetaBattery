#!/usr/bin/env python3
"""Prepare observed interval queries and explicit posterior-draw P2D specs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from calibration.joule_mj1_7d_interval_validation import (
    build_interval_query_features,
    export_interval_candidate_specs,
)
from project_paths import data_root, results_root


def _query(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.expanduser().resolve()
    features_path = output_dir / "features.npy"
    manifest_path = output_dir / "query_manifest.json"
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite query output directory: {output_dir}")

    features, manifest = build_interval_query_features(
        index_path=args.index,
        data_root=args.data_root,
        results_root=args.results_root,
    )
    output_dir.mkdir(parents=True)
    import numpy as np

    np.save(features_path, features, allow_pickle=False)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "README.md").write_text(
        "# 7D interval inference queries\n\n"
        "`features.npy` contains observed-endpoint query features for an already trained model. "
        "Rows are mapped to interval keys by `query_manifest.json`. These real endpoint queries "
        "are inference inputs only and must not be collected into the synthetic training dataset.\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": "completed",
        "query_count": manifest["query_count"],
        "expected_count": len(manifest["expected_keys"]),
        "unavailable_count": len(manifest["unavailable_keys"]),
        "features": str(features_path),
        "manifest": str(manifest_path),
    }, ensure_ascii=False))
    return 0


def _select_draws(args: argparse.Namespace) -> int:
    report = export_interval_candidate_specs(
        query_manifest_path=args.query_manifest,
        query_features_path=args.features,
        posterior_draws_path=args.posterior_draws,
        selected_keys_path=args.selected_keys,
        candidate_root=args.candidate_root,
        output_dir=args.output_dir,
        draw_index=args.draw_index,
        inference_seed=args.inference_seed,
        all_queryable=args.all_queryable,
    )
    print(json.dumps({"status": "completed", **report}, ensure_ascii=False))
    return 0


def _candidate_spec(args: argparse.Namespace) -> int:
    selection_path = args.selection.expanduser().resolve()
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    matches = [
        row for row in selection.get("selected_draws", [])
        if int(row.get("task_id", -1)) == int(args.task_id)
    ]
    if len(matches) != 1:
        raise ValueError(f"task_id {args.task_id} must identify exactly one selected_draw")
    spec_path = Path(matches[0]["candidate_spec_path"]).expanduser().resolve()
    if not spec_path.is_file():
        raise FileNotFoundError(f"selected candidate spec is missing: {spec_path}")
    print(str(spec_path))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    query = subparsers.add_parser(
        "query", help="encode observed endpoint inputs for a trained interval model",
    )
    query.add_argument("--index", required=True, type=Path, help="authoritative interval_index.json")
    query.add_argument("--data-root", type=Path, default=data_root())
    query.add_argument("--results-root", type=Path, default=results_root())
    query.add_argument("--output-dir", required=True, type=Path)
    query.set_defaults(func=_query)

    select = subparsers.add_parser(
        "select-draws", help="export explicit draw-index candidate specs and validation overlay",
    )
    select.add_argument("--query-manifest", required=True, type=Path)
    select.add_argument("--features", required=True, type=Path)
    select.add_argument("--posterior-draws", required=True, type=Path)
    key_scope = select.add_mutually_exclusive_group(required=True)
    key_scope.add_argument("--selected-keys", type=Path,
                           help="JSON array of [cell_id,start_rpt_cycle,end_rpt_cycle] keys")
    key_scope.add_argument("--all-queryable", action="store_true",
                           help="select one draw for each query row; excluded intervals remain unavailable")
    select.add_argument("--candidate-root", required=True, type=Path,
                        help="separate root for posterior P2D runs; never collect into training data")
    select.add_argument("--output-dir", required=True, type=Path)
    select.add_argument("--draw-index", type=int, default=0,
                        help="actual posterior draw row to select (initially fixed to draw 0)")
    select.add_argument("--inference-seed", type=int, default=1106,
                        help="seed passed to the existing interval inference CLI; defaults to the registered seed")
    select.set_defaults(func=_select_draws)

    spec = subparsers.add_parser(
        "candidate-spec", help="print one task-table-compatible posterior candidate spec path",
    )
    spec.add_argument("--selection", required=True, type=Path)
    spec.add_argument("--task-id", required=True, type=int)
    spec.set_defaults(func=_candidate_spec)
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
