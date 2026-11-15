"""CLI entrypoint for Track A SEI-focused 7D MSCC particle filtering and RPT updates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from calibration.joule_mj1_mscc_track_a import (
    aggregate_track_a_update,
    prepare_track_a_ensemble,
    run_track_a_interval,
    run_track_a_particle,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run Track A SEI-focused Bayesian particle filtering over adjacent RPT MSCC intervals "
            "while keeping the five prior-dominated weak dimensions uncontracted."
        )
    )
    parser.add_argument("--output-dir", required=True, help="Target directory for design, particle shards, and checkpoint.")
    parser.add_argument("--cell-id", type=int, default=8, help="Joule cell identifier (default: 8).")
    parser.add_argument("--start-rpt", type=int, default=200, help="Start RPT cycle >= 200 (default: 200).")
    parser.add_argument("--end-rpt", type=int, default=300, help="Adjacent end RPT cycle (default: 300).")
    parser.add_argument(
        "--action",
        type=float,
        nargs=4,
        metavar=("C1", "C2", "C3", "C4"),
        default=[1.5, 1.0, 0.75, 0.5],
        help="Constant 4D MSCC C-rate action [C1, C2, C3, C4].",
    )
    parser.add_argument("--cycles", type=int, default=100, help="MSCC cycles in interval (default: 100).")
    parser.add_argument("--n-particles", type=int, default=32, help="SEI particle ensemble size (default: 32).")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for stratified sampling & resampling.")
    parser.add_argument(
        "--weak-eval-policy",
        choices=("fixed_prior_mode", "independent_prior_draw", "joint_prior_draw"),
        default="fixed_prior_mode",
        help="How the 5 prior-dominated weak coordinates are passed to forward P2D runs.",
    )
    parser.add_argument("--checkpoint", default=None, help="Optional explicit upstream full-charge endpoint_checkpoint.json (needed for RPT300+).")
    parser.add_argument("--resume-checkpoint", default=None, help="Optional upstream track_a_checkpoint.json to continue sequentially.")
    parser.add_argument("--init-twin", action="store_true", help="Initialize TwinEstimator/ResidualModel alongside SEI 2D particle filter.")
    parser.add_argument("--twin-init-soh", type=float, default=None, help="Initial SOH percentage for TwinEstimator when --init-twin is enabled.")
    parser.add_argument("--target-observation-json", default=None, help="JSON containing real RPT / P2D anchor observables for update.")
    parser.add_argument("--observation-source", default=None, help="Explicit real observation source ('real_rpt' or 'real_p2d_anchor').")
    parser.add_argument("--data-dir", default=None, help="Override data root.")
    parser.add_argument("--results-dir", default=None, help="Override results root.")
    parser.add_argument("--simulation-config", default=None, help="Override 7D simulation config path.")
    parser.add_argument("--prior-config", default=None, help="Override 7D prior margins path.")
    parser.add_argument("--eleven-d-prior-config", default=None, help="Override 11D prior config path.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--dry-run", action="store_true", help="Print plan metadata without executing P2D forwards.")
    mode_group.add_argument("--prepare-design", action="store_true", help="Write track_a_design.json for 1-CPU parallel array workers.")
    mode_group.add_argument("--particle-index", type=int, default=None, help="Execute only one particle shard index.")
    mode_group.add_argument("--aggregate", action="store_true", help="Aggregate sharded particles and update SEI 2D posterior.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.output_dir)
    if args.prepare_design:
        payload = prepare_track_a_ensemble(
            output_dir=out_dir,
            cell_id=args.cell_id,
            start_rpt_cycle=args.start_rpt,
            end_rpt_cycle=args.end_rpt,
            action=args.action,
            cycles=args.cycles,
            n_particles=args.n_particles,
            seed=args.seed,
            weak_eval_policy=args.weak_eval_policy,
            checkpoint_path=args.checkpoint,
            resume_checkpoint_path=args.resume_checkpoint,
            prior_config_path=args.prior_config,
            init_twin=args.init_twin,
            twin_init_soh=args.twin_init_soh,
            dry_run=False,
        )
        print(json.dumps(payload, indent=2))
        return 0
    if args.particle_index is not None:
        record = run_track_a_particle(
            output_dir=out_dir,
            particle_index=int(args.particle_index),
            data_dir=args.data_dir,
            results_dir=args.results_dir,
            simulation_config_path=args.simulation_config,
            eleven_d_prior_config_path=args.eleven_d_prior_config,
        )
        print(json.dumps({k: v for k, v in record.items() if k not in {"y_obs", "end_qv"}}, indent=2))
        return 0
    if args.aggregate:
        summary = aggregate_track_a_update(
            output_dir=out_dir,
            target_observation_path=args.target_observation_json,
            observation_source=args.observation_source,
        )
        print(json.dumps(summary, indent=2))
        return 0

    report = run_track_a_interval(
        output_dir=out_dir,
        cell_id=args.cell_id,
        start_rpt_cycle=args.start_rpt,
        end_rpt_cycle=args.end_rpt,
        action=args.action,
        cycles=args.cycles,
        n_particles=args.n_particles,
        seed=args.seed,
        weak_eval_policy=args.weak_eval_policy,
        checkpoint_path=args.checkpoint,
        resume_checkpoint_path=args.resume_checkpoint,
        target_observation_path=args.target_observation_json,
        observation_source=args.observation_source,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        simulation_config_path=args.simulation_config,
        prior_config_path=args.prior_config,
        eleven_d_prior_config_path=args.eleven_d_prior_config,
        init_twin=args.init_twin,
        twin_init_soh=args.twin_init_soh,
        dry_run=args.dry_run,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
