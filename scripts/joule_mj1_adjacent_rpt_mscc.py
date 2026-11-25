#!/usr/bin/env python
"""Run arbitrary-RPT warm-loaded (Mode A) or cold Q-V (Mode B) MSCC forward simulation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from project_paths import PROJECT_ROOT, data_root, results_root
import mscc_simulation.arbitrary_rpt_runner as mscc_runner


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for arbitrary-RPT MSCC simulation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-id", type=int, default=1, help="Cell identifier (>= 1)")
    parser.add_argument("--start-rpt", type=int, default=0, help="Starting RPT cycle (>= 0, arbitrary)")
    parser.add_argument("--end-rpt", type=int, default=None, help="Optional explicit end RPT cycle (default: start_rpt + cycles)")
    parser.add_argument("--cycles", type=int, default=100, help="MSCC cycle count (default: 100)")

    action_group = parser.add_mutually_exclusive_group(required=True)
    action_group.add_argument(
        "--action",
        type=float,
        nargs=4,
        metavar=("C1", "C2", "C3", "C4"),
        help="Constant 4D MSCC charging action [C1, C2, C3, C4] repeated for --cycles",
    )
    action_group.add_argument(
        "--mdh-protocol",
        choices=("M", "D", "H", "m", "d", "h"),
        help="Rewrite literature Joule M/D/H protocol onto 4D MSCC charging envelope",
    )
    action_group.add_argument(
        "--action-schedule-json",
        type=Path,
        help="JSON file holding {'action_schedule': {'actions': [[...], ...]}} or a list of 4D actions",
    )

    parser.add_argument(
        "--initialization-mode",
        choices=("auto", "native_checkpoint", "cold_qv"),
        default="auto",
        help="Mode A warm checkpoint, Mode B cold external 0.1C Q-V, or auto-detect",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Mode A path to start-RPT endpoint_checkpoint.json",
    )
    parser.add_argument(
        "--external-qv",
        type=Path,
        default=None,
        help="Mode B external 0.1C Q-V input file (.csv, .npy, .npz, or .json)",
    )
    parser.add_argument(
        "--external-qv-unit",
        choices=("auto", "ah", "mah"),
        default="auto",
        help="Capacity unit when --external-qv is a raw Q-V file",
    )
    parser.add_argument(
        "--simulation-config",
        type=Path,
        default=PROJECT_ROOT / "configs/mscc_simulation.json",
    )
    parser.add_argument(
        "--seven-d-source",
        choices=("track_a", "prior_mode", "explicit"),
        default="track_a",
        help="7D degradation parameter source (default: track_a; prior_mode or explicit)",
    )
    parser.add_argument(
        "--seven-d-log10",
        type=float,
        nargs=7,
        default=None,
        metavar=("D1", "D2", "D3", "D4", "D5", "D6", "D7"),
        help="Optional explicit 7D log10 degradation vector",
    )
    parser.add_argument("--track-a-checkpoint", type=Path, default=None)
    parser.add_argument("--track-a-prior", type=Path, default=None)
    parser.add_argument(
        "--weak-eval-policy",
        choices=("fixed_prior_mode", "independent_prior_draw", "joint_prior_draw"),
        default="fixed_prior_mode",
    )
    parser.add_argument(
        "--eleven-d-source",
        choices=("conditional_sbi", "snapshot_0p1c", "legacy_posterior_summary"),
        default=None,
        help="11D parameter inference source (default: conditional_sbi for Mode A, snapshot_0p1c for Mode B)",
    )
    parser.add_argument("--eleven-d-model-dir", type=Path, default=None)
    parser.add_argument("--eleven-d-mode", choices=("draw", "posterior_mean"), default="draw")
    parser.add_argument("--eleven-d-draw-count", type=int, default=5)
    parser.add_argument("--eleven-d-draw-index", type=int, default=0)
    parser.add_argument("--seven-d-mode", choices=("posterior_mean", "draw"), default="posterior_mean")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1106)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--run-terminal-0p1c",
        action="store_true",
        help="Use 0.1C full-charge + discharge diagnostic only instead of full two-mode nominal RPT",
    )
    parser.add_argument(
        "--per-cycle-capacity-measurement",
        action="store_true",
        help="Fork each prepared state and record a 0.1C nominal capacity series before the final full RPT",
    )
    parser.add_argument(
        "--capacity-measurement-repeats",
        type=int,
        default=1,
        help="Independent same-state fork repeats for each per-cycle capacity measurement",
    )
    parser.add_argument(
        "--require-reload-capacity-within-5mah",
        action="store_true",
        help="Stop before preparation when the 0.1C hot-load capacity error is at least 5 mAh",
    )
    parser.add_argument(
        "--export-terminal-rpt-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Finish with full two-mode nominal RPT and export endpoint checkpoint (default: True)",
    )
    parser.add_argument("--terminal-checkpoint-dir", type=Path, default=None)
    parser.add_argument(
        "--rpt-reference-json",
        type=Path,
        default=None,
        help="Optional explicit 2x17 RPT reference voltage proxy JSON (required for arbitrary external cells lacking F_<cell>.csv)",
    )
    parser.add_argument("--data-root", type=Path, default=data_root())
    parser.add_argument("--results-root", type=Path, default=results_root())
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _load_schedule_json(path: Path) -> Any:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "action_schedule" in payload:
        return mscc_runner.load_action_schedule(payload)
    if isinstance(payload, list):
        return payload
    raise ValueError(
        f"action schedule JSON must be a list of 4D actions or contain 'action_schedule': {path}"
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    action_schedule = (
        _load_schedule_json(args.action_schedule_json.expanduser().resolve())
        if args.action_schedule_json is not None
        else None
    )
    cycles = (
        len(action_schedule)
        if action_schedule is not None
        else (args.end_rpt - args.start_rpt if args.end_rpt is not None else args.cycles)
    )
    output_dir = args.output_dir
    if output_dir is None:
        if args.dry_run:
            output_dir = args.results_root / "MSCC" / "dry_run_preview"
        else:
            job_id = os.getenv("SLURM_JOB_ID")
            if not job_id:
                raise SystemExit(
                    "error: --output-dir is required outside a Slurm job (refusing ad-hoc path)"
                )
            output_dir = args.results_root / "MSCC" / job_id

    rpt_reference = None
    if args.rpt_reference_json is not None:
        from data_processing.mj1_raw_qv import build_custom_rpt_reference_proxy

        ref_payload = json.loads(args.rpt_reference_json.expanduser().resolve().read_text(encoding="utf-8"))
        if isinstance(ref_payload, dict) and "nominal_soc_targets_pct" in ref_payload:
            rpt_reference = ref_payload
        else:
            voltages = ref_payload["reference_voltage_v"] if isinstance(ref_payload, dict) else ref_payload
            rpt_reference = build_custom_rpt_reference_proxy(
                cell_id=args.cell_id,
                protocol_code=args.mdh_protocol.upper() if args.mdh_protocol else "MSCC",
                reference_voltage_v=voltages,
            )

    run_terminal_0p1c = bool(args.run_terminal_0p1c)
    run_terminal_rpt = False if run_terminal_0p1c else True
    export_ckpt = bool(args.export_terminal_rpt_checkpoint) and not run_terminal_0p1c

    result = mscc_runner.run_mscc_from_rpt(
        cell_id=args.cell_id,
        start_rpt_cycle=args.start_rpt,
        cycles=cycles,
        end_rpt_cycle=args.end_rpt,
        action=args.action,
        mdh_protocol=args.mdh_protocol,
        action_schedule=action_schedule,
        checkpoint_path=args.checkpoint,
        initialization_mode=args.initialization_mode,
        external_qv_input=args.external_qv,
        external_qv_capacity_unit=args.external_qv_unit,
        rpt_reference=rpt_reference,
        eleven_d_source=args.eleven_d_source,
        eleven_d_model_dir=args.eleven_d_model_dir,
        eleven_d_mode=args.eleven_d_mode,
        eleven_d_draw_count=args.eleven_d_draw_count,
        eleven_d_draw_index=args.eleven_d_draw_index,
        seven_d_source=args.seven_d_source,
        seven_d_mode=args.seven_d_mode,
        seven_d_log10=args.seven_d_log10,
        track_a_checkpoint_path=args.track_a_checkpoint,
        track_a_prior_path=args.track_a_prior,
        weak_eval_policy=args.weak_eval_policy,
        num_samples=args.num_samples,
        seed=args.seed,
        device=args.device,
        output_dir=output_dir,
        run_terminal_0p1c_diagnostic=run_terminal_0p1c,
        run_terminal_nominal_rpt=run_terminal_rpt,
        export_terminal_rpt_checkpoint=export_ckpt,
        run_per_cycle_capacity_measurement=args.per_cycle_capacity_measurement,
        capacity_measurement_repeats=args.capacity_measurement_repeats,
        require_reload_capacity_within_5mah=args.require_reload_capacity_within_5mah,
        terminal_checkpoint_dir=args.terminal_checkpoint_dir,
        data_dir=args.data_root,
        results_dir=args.results_root,
        simulation_config_path=args.simulation_config,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    return 0 if result.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
