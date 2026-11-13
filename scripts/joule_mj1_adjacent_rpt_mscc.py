#!/usr/bin/env python
"""Run generic adjacent-RPT 7D inference + endpoint warm-loaded MSCC simulation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

from project_paths import PROJECT_ROOT, data_root, results_root
import degradation.joule_mj1_adjacent_rpt_mscc as adj_mod


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for adjacent-RPT MSCC warm-load simulation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-id", type=int, required=True, help="Joule MJ1 cell ID (1..81)")
    parser.add_argument("--start-rpt", type=int, required=True, help="Start RPT cycle (200/300/400)")
    parser.add_argument("--end-rpt", type=int, required=True, help="Adjacent end RPT cycle (start + 100)")

    action_group = parser.add_mutually_exclusive_group(required=True)
    action_group.add_argument(
        "--action",
        type=float,
        nargs=4,
        metavar=("C1", "C2", "C3", "C4"),
        help="Constant 4D MSCC charging action repeated for --cycles",
    )
    action_group.add_argument(
        "--action-schedule-json",
        type=Path,
        help="JSON file holding {'action_schedule': {'actions': [[...], ...]}} or a list of 4D actions",
    )

    parser.add_argument(
        "--cycles",
        type=int,
        default=None,
        help="Cycle count when using --action (default: end_rpt - start_rpt = 100)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to start-RPT endpoint_checkpoint.json (auto-resolved for registered RPT200 cells if omitted)",
    )
    parser.add_argument(
        "--posterior-dir",
        type=Path,
        default=None,
        help="Shared 7D posterior weights directory (default: model/7D/joule_mj1_7d_interval_model_corrected)",
    )
    parser.add_argument(
        "--query-dir",
        type=Path,
        default=None,
        help="Shared 7D interval query cache directory (default: results/7D/interval_posterior/formal_seed7_corrected)",
    )
    parser.add_argument(
        "--interval-index",
        type=Path,
        default=None,
        help="Path to interval_index.json (default: from query_manifest or formal campaign)",
    )
    parser.add_argument(
        "--simulation-config",
        type=Path,
        default=PROJECT_ROOT / "configs/joule_mj1_7d_simulation.json",
    )
    parser.add_argument(
        "--seven-d-mode",
        choices=("posterior_mean", "draw"),
        default="posterior_mean",
    )
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1106)
    parser.add_argument("--draw-index", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--run-terminal-0p1c",
        action="store_true",
        help="Measure 0.1C full-charge + 0.1C full-discharge capacity & Q-V at the end",
    )
    parser.add_argument("--data-root", type=Path, default=data_root())
    parser.add_argument("--results-root", type=Path, default=results_root())
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="New output directory (refuses to overwrite; defaults to results/MSCC/<SLURM_JOB_ID> on Slurm)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs, checkpoint, and 7D inference without running P2D ODE solves",
    )
    return parser


def _load_schedule_json(path: Path) -> Any:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "action_schedule" in payload:
        return adj_mod.load_action_schedule(payload)
    if isinstance(payload, list):
        return payload
    raise ValueError(
        f"action schedule JSON must be a list of 4D actions or contain 'action_schedule': {path}"
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cycles = (
        args.end_rpt - args.start_rpt
        if args.cycles is None and args.action is not None
        else args.cycles
    )
    action_schedule = (
        _load_schedule_json(args.action_schedule_json.expanduser().resolve())
        if args.action_schedule_json is not None
        else None
    )
    output_dir = args.output_dir
    if output_dir is None and not args.dry_run:
        job_id = os.getenv("SLURM_JOB_ID")
        if not job_id:
            raise SystemExit(
                "error: --output-dir is required outside a Slurm job (refusing ad-hoc path)"
            )
        output_dir = args.results_root / "MSCC" / job_id

    result = adj_mod.run_adjacent_rpt_mscc(
        cell_id=args.cell_id,
        start_rpt_cycle=args.start_rpt,
        end_rpt_cycle=args.end_rpt,
        action=args.action,
        action_schedule=action_schedule,
        cycles=cycles,
        checkpoint_path=args.checkpoint,
        posterior_dir=args.posterior_dir,
        query_dir=args.query_dir,
        interval_index_path=args.interval_index,
        simulation_config_path=args.simulation_config,
        seven_d_mode=args.seven_d_mode,
        num_samples=args.num_samples,
        seed=args.seed,
        draw_index=args.draw_index,
        device=args.device,
        run_terminal_0p1c=args.run_terminal_0p1c,
        output_dir=output_dir,
        data_dir=args.data_root,
        results_dir=args.results_root,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    return 0 if result.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
