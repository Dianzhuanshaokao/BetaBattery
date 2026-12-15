#!/usr/bin/env python3
"""Issue #37 twin-branch consistency and local-LAM paired ablation CLI."""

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
from cccv_simulation.issue37_experiments import (  # noqa: E402
    ArmSpec,
    DEFAULT_ARCHIVE_CYCLE201_RELATIVE,
    DEFAULT_CHECKPOINT_RELATIVE,
    build_shared_components,
    run_ablation_experiment,
    run_consistency_experiment,
)
from cccv_simulation.issue37_twin import LAM_PARAMETER  # noqa: E402


def _default_data_dir() -> Path:
    return Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data"))


def _default_results_dir() -> Path:
    return Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results"))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("consistency", "ablation"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=_default_data_dir())
    parser.add_argument("--results-root", type=Path, default=_default_results_dir())
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol-history", default=None)
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument("--start-cycle", type=int, default=201)
    parser.add_argument("--protocol-code", default="M")
    parser.add_argument(
        "--arms",
        default="u0,t1,p3",
        help="comma list of arm ids: u0 (single k0), t1 (twin r1), p3 (twin r4), p3_r2 (twin r2)",
    )
    parser.add_argument("--fractions", default="0.8,0.2")
    parser.add_argument(
        "--uniform-match-scale",
        action="append",
        type=float,
        default=[],
        help="additional single-branch uniform k/k0 scale arm(s)",
    )
    parser.add_argument("--skip-archive-check", action="store_true")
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
    if args.mode == "consistency":
        archive_path = (
            None
            if args.skip_archive_check
            else results_root / DEFAULT_ARCHIVE_CYCLE201_RELATIVE
        )
        payload = run_consistency_experiment(
            checkpoint=checkpoint,
            checkpoint_path=checkpoint_path,
            protocol_history=protocol_history,
            comps=comps,
            data_root=data_root,
            repo_root=ROOT,
            results_root=results_root,
            output_dir=output_dir,
            archive_cycle201_path=archive_path,
        )
        print(
            json.dumps(
                {
                    "status": payload["status"],
                    "passed": payload["passed"],
                    "gates": payload["gates"],
                    "report": str(output_dir / "consistency_report.json"),
                },
                ensure_ascii=False,
            )
        )
        return 0 if payload["passed"] else 3
    base_lam = float(comps["candidate"].parameter_values[LAM_PARAMETER])
    fractions = [float(v) for v in args.fractions.split(",") if v.strip()]
    if len(fractions) != 2 or abs(sum(fractions) - 1.0) > 1e-12 or any(v <= 0 for v in fractions):
        print("error: --fractions must contain two positive values summing to 1", file=sys.stderr)
        return 2
    arm_ids = [item.strip() for item in args.arms.split(",") if item.strip()]
    arms = []
    for arm_id in arm_ids:
        if arm_id == "u0":
            arms.append(ArmSpec("u0_uniform_k0", [1.0], [base_lam]))
        elif arm_id == "t1":
            arms.append(
                ArmSpec("t1_twin_r1", fractions, [base_lam, base_lam])
            )
        elif arm_id == "p3":
            r = 4.0
            k_a = base_lam / (fractions[0] + fractions[1] * r)
            k_b = r * k_a
            arms.append(ArmSpec("p3_twin_r4", fractions, [k_a, k_b]))
        elif arm_id == "p3_r2":
            r = 2.0
            k_a = base_lam / (fractions[0] + fractions[1] * r)
            k_b = r * k_a
            arms.append(ArmSpec("p3_twin_r2", fractions, [k_a, k_b]))
        elif arm_id.startswith("u"):
            # u<scale> shorthand e.g. u2.5
            scale = float(arm_id[1:])
            arms.append(
                ArmSpec(f"u_uniform_scale_{scale:g}", [1.0], [base_lam * scale])
            )
        else:
            print(f"error: unknown arm id {arm_id!r}", file=sys.stderr)
            return 2
    payload = run_ablation_experiment(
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
    )
    print(
        json.dumps(
            {
                "status": payload["status"],
                "output_dir": str(output_dir),
                "arms": [a["name"] for a in payload["arms"]],
                "cycle_count": payload["cycle_count"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
