"""CLI entrypoint for the 30-50 sample MSCC 7D identifiability precheck."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from identification_7d.mscc_precheck import (
    aggregate_mscc_7d_precheck,
    prepare_mscc_7d_precheck_design,
    run_mscc_7d_precheck,
    run_mscc_7d_precheck_sample,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run 30-50 sample MSCC 7D identifiability precheck on Joule MJ1 development cells."
    )
    parser.add_argument("--n-samples", type=int, default=40, help="Sample budget in [30, 50].")
    parser.add_argument("--cycles-per-run", type=int, default=5, help="MSCC cycles per sample interval.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for LHS design.")
    parser.add_argument("--output-dir", required=True, help="New or prepared directory for precheck outputs.")
    parser.add_argument("--data-dir", default=None, help="Override data root.")
    parser.add_argument("--results-dir", default=None, help="Override results root.")
    parser.add_argument("--simulation-config", default=None, help="Optional 7D simulation config path.")
    parser.add_argument("--prior-config", default=None, help="Optional 7D prior margins path.")
    parser.add_argument(
        "--recovery-study",
        action="store_true",
        help="Use the fixed two-anchor 40x100 synthetic blind-recovery diagnostic.",
    )
    parser.add_argument(
        "--anchor-cell-ids",
        type=int,
        nargs=2,
        metavar=("CELL_A", "CELL_B"),
        default=None,
        help="Two distinct development cells for --recovery-study (default: 8 33).",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--dry-run", action="store_true", help="Print plan summary without executing P2D forwards.")
    mode_group.add_argument("--prepare-design", action="store_true", help="Write precheck_design.json for parallel array execution.")
    mode_group.add_argument("--sample-index", type=int, default=None, help="Execute only one sample index from precheck_design.json.")
    mode_group.add_argument("--aggregate", action="store_true", help="Aggregate sharded samples/sample_*.json into precheck_summary.json.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.prepare_design:
        payload = prepare_mscc_7d_precheck_design(
            n_samples=args.n_samples,
            cycles_per_run=args.cycles_per_run,
            seed=args.seed,
            output_dir=Path(args.output_dir),
            data_dir=args.data_dir,
            results_dir=args.results_dir,
            simulation_config_path=args.simulation_config,
            prior_config_path=args.prior_config,
            recovery_study=args.recovery_study,
            anchor_cell_ids=args.anchor_cell_ids,
        )
        print(json.dumps(payload, indent=2))
        return 0
    if args.sample_index is not None:
        record = run_mscc_7d_precheck_sample(
            output_dir=Path(args.output_dir),
            sample_index=int(args.sample_index),
            data_dir=args.data_dir,
            results_dir=args.results_dir,
            simulation_config_path=args.simulation_config,
        )
        print(
            json.dumps(
                {k: v for k, v in record.items() if k != "y_obs"},
                indent=2,
            )
        )
        return 0
    if args.aggregate:
        report = aggregate_mscc_7d_precheck(output_dir=Path(args.output_dir))
        print(json.dumps({k: v for k, v in report.items() if k != "sample_records"}, indent=2))
        return 0

    report = run_mscc_7d_precheck(
        n_samples=args.n_samples,
        cycles_per_run=args.cycles_per_run,
        seed=args.seed,
        output_dir=Path(args.output_dir),
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        simulation_config_path=args.simulation_config,
        prior_config_path=args.prior_config,
        dry_run=args.dry_run,
        recovery_study=args.recovery_study,
        anchor_cell_ids=args.anchor_cell_ids,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "sample_records"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
