#!/usr/bin/env python3
"""Issue #37 stage-two official-boundary twin consistency / ablation CLI."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cccv_simulation.endpoint_state import load_endpoint_checkpoint  # noqa: E402
from cccv_simulation.issue37_experiments import ArmSpec, build_shared_components  # noqa: E402
from cccv_simulation.issue37_official_experiments import (  # noqa: E402
    compute_uniform_contact_match,
    run_official_ablation,
    run_official_consistency,
)
from cccv_simulation.issue37_twin import LAM_PARAMETER  # noqa: E402


DEFAULT_CHECKPOINT_RELATIVE = Path(
    "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells/"
    "cell_55/rpt_200/continuation_tail/endpoint_checkpoint.json"
)
DEFAULT_ARCHIVE_DIR_RELATIVE = Path(
    "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells/cell_55/rpt_300"
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("consistency", "ablation"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--archive-dir", type=Path, default=None)
    parser.add_argument("--no-rest-reload", action="store_true")
    parser.add_argument("--rest-duration", type=float, default=600.0)
    parser.add_argument("--skip-rest", action="store_true")
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data")))
    parser.add_argument("--results-root", type=Path, default=Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results")))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol-history", default=None)
    parser.add_argument("--protocol-code", default="M")
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--start-cycle", type=int, default=201)
    parser.add_argument("--arms", default="u0,t1,p3")
    parser.add_argument("--fractions", default="0.8,0.2")
    parser.add_argument("--uniform-match-scale", action="append", type=float, default=[])
    parser.add_argument("--contact-r-b", type=float, default=5e-4)
    parser.add_argument("--no-contact-match", action="store_true")
    parser.add_argument(
        "--branch-current-atol-a",
        type=float,
        default=None,
        help="optional absolute tolerance for coupled branch-current algebraic variables (Issue #39 diagnostic)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    data_root = args.data_root.expanduser().resolve()
    results_root = args.results_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    checkpoint_path = (
        args.checkpoint.expanduser().resolve()
        if args.checkpoint is not None
        else (results_root / DEFAULT_CHECKPOINT_RELATIVE).resolve()
    )
    if not checkpoint_path.is_file():
        print(f"error: checkpoint not found: {checkpoint_path}", file=sys.stderr)
        return 2
    checkpoint = load_endpoint_checkpoint(checkpoint_path)
    protocol_history = str(
        args.protocol_history or checkpoint.provenance.get("protocol_code")
    )
    comps = build_shared_components(
        checkpoint,
        protocol_history=protocol_history,
        data_root=data_root,
        repo_root=ROOT,
    )
    if args.branch_current_atol_a is not None:
        comps = dict(comps)
        solver_cfg = dict(comps["solver_cfg"])
        solver_cfg["branch_current_atol_a"] = float(args.branch_current_atol_a)
        comps["solver_cfg"] = solver_cfg
    if args.mode == "consistency":
        archive_dir = (
            args.archive_dir.expanduser().resolve()
            if args.archive_dir is not None
            else (results_root / DEFAULT_ARCHIVE_DIR_RELATIVE).resolve()
        )
        payload = run_official_consistency(
            checkpoint=checkpoint,
            checkpoint_path=checkpoint_path,
            protocol_history=protocol_history,
            comps=comps,
            data_root=data_root,
            repo_root=ROOT,
            output_dir=output_dir,
            cycles=args.cycles,
            start_cycle=args.start_cycle,
            protocol_code=args.protocol_code,
            archive_dir=archive_dir,
            rest_reload_cycles=not args.no_rest_reload,
            rest_duration_s=args.rest_duration,
            skip_rest=args.skip_rest,
        )
        print(json.dumps({
            "status": payload["status"],
            "passed": payload["passed"],
            "gates": payload["gates"],
            "summary": payload["summary"],
            "report": str(output_dir / "consistency_report.json"),
        }, ensure_ascii=False))
        return 0 if payload["passed"] else 3
    base_lam = float(comps["candidate"].parameter_values[LAM_PARAMETER])
    fractions = [float(v) for v in args.fractions.split(",") if v.strip()]
    if len(fractions) != 2 or abs(sum(fractions) - 1.0) > 1e-12 or any(v <= 0 for v in fractions):
        print("error: --fractions must contain two positive values summing to 1", file=sys.stderr)
        return 2
    arms = []
    for arm_id in [item.strip() for item in args.arms.split(",") if item.strip()]:
        if arm_id == "u0":
            arms.append(ArmSpec("u0_uniform_k0", [1.0], [base_lam]))
        elif arm_id == "t1":
            arms.append(ArmSpec("t1_twin_r1", fractions, [base_lam, base_lam]))
        elif arm_id == "p3":
            r = 4.0
            k_a = base_lam / (fractions[0] + fractions[1] * r)
            arms.append(ArmSpec("p3_twin_r4", fractions, [k_a, r * k_a]))
        elif arm_id == "p3_r2":
            r = 2.0
            k_a = base_lam / (fractions[0] + fractions[1] * r)
            arms.append(ArmSpec("p3_twin_r2", fractions, [k_a, r * k_a]))
        elif arm_id == "p2":
            arms.append(
                ArmSpec(
                    f"p2_twin_contact_{args.contact_r_b:g}",
                    fractions,
                    [base_lam, base_lam],
                    contact_resistances_ohm_m2=[0.0, float(args.contact_r_b)],
                )
            )
        elif arm_id.startswith("u"):
            scale = float(arm_id[1:])
            arms.append(ArmSpec(f"u_uniform_scale_{scale:g}", [1.0], [base_lam * scale]))
        else:
            print(f"error: unknown arm id {arm_id!r}", file=sys.stderr)
            return 2
    contact_match_metadata = None
    if any(arm.contact_resistances_ohm_m2 for arm in arms) and not args.no_contact_match:
        p2_arm = next(arm for arm in arms if arm.contact_resistances_ohm_m2)
        contact_match_metadata = compute_uniform_contact_match(
            checkpoint=checkpoint,
            protocol_history=protocol_history,
            comps=comps,
            data_root=data_root,
            repo_root=ROOT,
            contact_resistances=p2_arm.contact_resistances(),
            weights=p2_arm.weights,
        )
        matched_r = contact_match_metadata["uniform_contact_resistance_ohm_m2"]
        arms.append(
            ArmSpec(
                f"u_contact_match_{matched_r:g}",
                [1.0],
                [base_lam],
                contact_resistances_ohm_m2=[matched_r],
            )
        )
    payload = run_official_ablation(
        checkpoint=checkpoint,
        checkpoint_path=checkpoint_path,
        protocol_history=protocol_history,
        comps=comps,
        data_root=data_root,
        repo_root=ROOT,
        output_dir=output_dir,
        cycles=args.cycles,
        start_cycle=args.start_cycle,
        protocol_code=args.protocol_code,
        arms=arms,
        uniform_match_lam_scales=tuple(args.uniform_match_scale),
        extra_metadata={"contact_match": contact_match_metadata}
        if contact_match_metadata is not None
        else None,
    )
    print(json.dumps({
        "status": payload["status"],
        "output_dir": str(output_dir),
        "arms": [a["name"] for a in payload["arms"]],
        "cycle_count": payload["cycle_count"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
