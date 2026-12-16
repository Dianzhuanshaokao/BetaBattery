#!/usr/bin/env python3
"""Issue #39 clean-gated T3/U3 twin pairing runner (execution requires approval)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cccv_simulation.issue39_clean_gate import CleanCheckpointRejected  # noqa: E402
from cccv_simulation.issue39_runner import (  # noqa: E402
    RunnerContractError,
    run_issue39_pairing,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--clean-manifest", type=Path, default=None)
    parser.add_argument("--protocol-history", required=True)
    parser.add_argument("--protocol-code", required=True)
    parser.add_argument("--start-cycle", type=int, required=True)
    parser.add_argument("--cycles", type=int, required=True)
    parser.add_argument("--f", type=float, default=0.2)
    parser.add_argument("--lambdas", default="1,3")
    parser.add_argument("--t2-ratio", type=float, default=4.0)
    parser.add_argument("--u3-recal-lam-ratio", type=float, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--data-root", type=Path, default=Path("/home/zxsun/BetaBattery/data"))
    parser.add_argument("--resume-state", action="append", default=[])
    parser.add_argument("--save-final-only", action="store_true")
    parser.add_argument(
        "--lineage-tier",
        choices=("clean_dev51", "historical_mechanism", "synthetic_reference_mechanism", "clean_dev51_cell_conditioned_11d_prior7d_mechanism"),
        default="clean_dev51",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    resume = {}
    for item in args.resume_state:
        if "=" not in item:
            print("error: --resume-state expects arm=path", file=sys.stderr)
            return 2
        arm, path = item.split("=", 1)
        resume[arm] = Path(path)
    try:
        summary = run_issue39_pairing(
            checkpoint_path=args.checkpoint,
            clean_manifest_path=args.clean_manifest,
            results_root=args.results_root,
            data_root=args.data_root,
            repo_root=ROOT,
            output_dir=args.output_dir,
            protocol_history=args.protocol_history,
            protocol_code=args.protocol_code,
            start_cycle=args.start_cycle,
            cycles=args.cycles,
            f=args.f,
            lambdas=[float(v) for v in args.lambdas.split(",") if v.strip()],
            t2_ratio=args.t2_ratio,
            u3_recal_lam_ratio=args.u3_recal_lam_ratio,
            resume_states=resume or None,
            save_state_every_cycle=not args.save_final_only,
            lineage_tier=args.lineage_tier,
        )
    except (CleanCheckpointRejected, RunnerContractError, FileExistsError, ValueError) as exc:
        print(json.dumps({"status": "rejected", "error": str(exc)}, ensure_ascii=False))
        return 3
    print(json.dumps({"status": "completed", "output_dir": str(args.output_dir), "arms": [a["label"] for a in summary["pairing_config"]["arms"]]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
