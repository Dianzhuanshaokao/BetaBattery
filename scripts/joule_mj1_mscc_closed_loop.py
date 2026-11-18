"""CLI entry point for Issue #29 RPT-gated multi-interval closed-loop MSCC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from identification_7d.mscc_closed_loop import (
    DEFAULT_ANCHOR_ACTION,
    DEFAULT_CONDITIONAL_11D_MODEL_RELATIVE,
    VALID_INITIAL_CHECKPOINT_MODES,
    VALID_OBSERVATION_QV_SOURCES,
    VALID_TERMINAL_UNSUPPORTED_11D_POLICIES,
    build_lg_mj1_hardware_interval_observations,
    build_lg_mj1_mdh_interval_action_schedule,
    run_mscc_closed_loop_rolling,
)


def _load_json_if_given(path: str | None) -> dict[str, Any] | None:
    if path is None:
        return None
    p = Path(path).expanduser().resolve()
    return dict(json.loads(p.read_text(encoding="utf-8")))


def _build_anchor_7d_info(args: argparse.Namespace) -> dict[str, Any] | None:
    from identification_7d.prior import DEFAULT_PRIOR_PATH, load_li2025_7d_prior

    if args.anchor_7d_log10 is not None:
        if len(args.anchor_7d_log10) != 7:
            raise ValueError("--anchor-7d-log10 expects exactly 7 floats")
        return {
            "seven_d_source": "explicit_cli_anchor",
            "seven_d_source_kind": "explicit_anchor_7d_log10",
            "seven_d_role": "feasibility_seed",
            "seven_d_mode": "explicit_vector",
            "num_samples": 1,
            "seed": 0,
            "seven_d_log10": [float(v) for v in args.anchor_7d_log10],
        }
    if args.anchor_7d_preset == "li2025_mode":
        specs = load_li2025_7d_prior(DEFAULT_PRIOR_PATH)
        return {
            "seven_d_source": "li2025_prior_mode_benchmark",
            "seven_d_source_kind": "li2025_mode_benchmark_anchor",
            "seven_d_role": "feasibility_seed",
            "seven_d_mode": "explicit_vector",
            "num_samples": 1,
            "seed": 0,
            "seven_d_log10": [float(s.mode) for s in specs],
        }
    if args.anchor_7d_preset == "sei_shifted_benchmark":
        # Non-prior-mode SEI benchmark vector inside prior bounds for closed-loop P2D-anchor testing.
        specs = load_li2025_7d_prior(DEFAULT_PRIOR_PATH)
        vals = [float(s.mode) for s in specs]
        vals[0] = -17.65
        vals[1] = -4.18
        return {
            "seven_d_source": "sei_shifted_benchmark_anchor",
            "seven_d_source_kind": "sei_shifted_p2d_anchor",
            "seven_d_role": "feasibility_seed",
            "seven_d_mode": "explicit_vector",
            "num_samples": 1,
            "seed": 0,
            "seven_d_log10": vals,
        }
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-id", type=int, required=True)
    parser.add_argument(
        "--rpt-cycles",
        type=int,
        nargs="+",
        default=[200, 300, 400],
        help="Strictly increasing RPT milestones >= 0 (e.g. 0 100 200 or 200 300 400).",
    )
    parser.add_argument(
        "--action",
        type=float,
        nargs=4,
        default=None,
        help="Constant 4D MSCC C-rate vector [C1 C2 C3 C4].",
    )
    parser.add_argument(
        "--use-cell-mdh-schedule",
        action="store_true",
        help="Rewrite the cell's registered LG MJ1 M/D/H protocol per interval onto 4D MSCC actions.",
    )
    parser.add_argument(
        "--cycles-per-interval",
        type=int,
        nargs="+",
        default=None,
        help="Cycle count per interval (one scalar or one per interval; defaults to RPT spacing).",
    )
    parser.add_argument("--initial-checkpoint", type=str, default=None)
    parser.add_argument(
        "--initialization-mode",
        choices=VALID_INITIAL_CHECKPOINT_MODES,
        default="auto",
        help="Initial interval mode: auto (native checkpoint if present, else Mode B cold Q-V), native_checkpoint, or cold_qv.",
    )
    parser.add_argument(
        "--terminal-unsupported-11d-policy",
        choices=VALID_TERMINAL_UNSUPPORTED_11D_POLICIES,
        default="strict",
        help="Terminal RPT 11D handling when end_rpt phase is outside conditional model support (e.g. RPT500): strict or snapshot_0p1c.",
    )
    parser.add_argument(
        "--eleven-d-model-dir",
        type=str,
        default=DEFAULT_CONDITIONAL_11D_MODEL_RELATIVE,
    )
    parser.add_argument("--eleven-d-mode", choices=("draw", "posterior_mean"), default="draw")
    parser.add_argument("--eleven-d-draw-count", type=int, default=5)
    parser.add_argument("--eleven-d-draw-index", type=int, default=0)
    parser.add_argument("--eleven-d-seed", type=int, default=1106)
    parser.add_argument("--eleven-d-device", type=str, default="cpu")
    parser.add_argument("--seven-d-mode", choices=("posterior_mean", "posterior_draw"), default="posterior_mean")
    parser.add_argument(
        "--weak-eval-policy",
        choices=("fixed_prior_mode", "independent_prior_draw", "joint_prior_draw"),
        default="fixed_prior_mode",
    )
    parser.add_argument("--n-particles", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--parallel-workers", type=int, default=1)
    parser.add_argument(
        "--observation-qv-source",
        choices=VALID_OBSERVATION_QV_SOURCES,
        default=None,
    )
    parser.add_argument(
        "--lg-mj1-hardware-observations",
        action="store_true",
        help="Load real LG MJ1 0.1C RPT observations from data_dir (zero fabricated MSCC telemetry).",
    )
    parser.add_argument(
        "--anchor-7d-preset",
        choices=("none", "li2025_mode", "sei_shifted_benchmark"),
        default="none",
        help="Explicit benchmark 7D vector preset for p2d_anchor_nominal_rpt mode.",
    )
    parser.add_argument("--anchor-7d-log10", type=float, nargs=7, default=None)
    parser.add_argument("--target-observations-json", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    cycles_arg = args.cycles_per_interval
    if cycles_arg is not None and len(cycles_arg) == 1:
        cycles_arg = cycles_arg[0]

    if args.lg_mj1_hardware_observations and args.target_observations_json is not None:
        raise ValueError("specify at most one of --lg-mj1-hardware-observations or --target-observations-json")

    obs_qv_source = (
        args.observation_qv_source
        if args.observation_qv_source is not None
        else ("hardware_0p1c" if args.lg_mj1_hardware_observations else "p2d_anchor_nominal_rpt")
    )
    if args.lg_mj1_hardware_observations and obs_qv_source != "hardware_0p1c":
        raise ValueError("--lg-mj1-hardware-observations requires observation_qv_source='hardware_0p1c'")

    target_obs = _load_json_if_given(args.target_observations_json)
    parsed_targets = None
    if args.lg_mj1_hardware_observations:
        parsed_targets = build_lg_mj1_hardware_interval_observations(
            cell_id=args.cell_id,
            rpt_cycles=args.rpt_cycles,
            data_dir=args.data_dir,
        )
    elif target_obs is not None:
        raw_intervals = target_obs.get("intervals", target_obs)
        parsed_targets = {}
        for k, v in raw_intervals.items():
            sep = "->" if "->" in k else ","
            parts = tuple(int(p.strip()) for p in k.split(sep))
            parsed_targets[parts] = v

    if args.action is not None and args.use_cell_mdh_schedule:
        raise ValueError("specify at most one of --action or --use-cell-mdh-schedule")

    action_arg: Any = list(args.action) if args.action is not None else list(DEFAULT_ANCHOR_ACTION)
    action_schedule_arg = None
    mdh_rewrites_arg = None
    if args.use_cell_mdh_schedule:
        action_arg = None
        action_schedule_arg, mdh_rewrites_arg = build_lg_mj1_mdh_interval_action_schedule(
            cell_id=args.cell_id,
            rpt_cycles=args.rpt_cycles,
            cycles_per_interval=cycles_arg,
            data_dir=args.data_dir,
        )

    anchor_7d = _build_anchor_7d_info(args)
    result = run_mscc_closed_loop_rolling(
        cell_id=args.cell_id,
        rpt_cycles=args.rpt_cycles,
        action=action_arg,
        action_schedule=action_schedule_arg,
        cycles_per_interval=cycles_arg,
        initial_checkpoint_path=args.initial_checkpoint,
        initial_checkpoint_mode=args.initialization_mode,
        terminal_unsupported_11d_policy=args.terminal_unsupported_11d_policy,
        eleven_d_model_dir=args.eleven_d_model_dir,
        eleven_d_mode=args.eleven_d_mode,
        eleven_d_draw_count=args.eleven_d_draw_count,
        eleven_d_draw_index=args.eleven_d_draw_index,
        eleven_d_seed=args.eleven_d_seed,
        eleven_d_device=args.eleven_d_device,
        seven_d_mode=args.seven_d_mode,
        weak_eval_policy=args.weak_eval_policy,
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        n_particles=args.n_particles,
        seed=args.seed,
        parallel_workers=args.parallel_workers,
        observation_qv_source=obs_qv_source,
        target_interval_observations=parsed_targets,
        anchor_7d_info=anchor_7d,
        mdh_protocol_rewrites=mdh_rewrites_arg,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
