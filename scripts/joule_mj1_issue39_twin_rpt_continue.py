#!/usr/bin/env python3
"""Issue #39 single-arm continuous-history twin RPT continuation from a saved state."""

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
from cccv_simulation.issue39_history import HistoryStateError  # noqa: E402
from cccv_simulation.issue39_twin_rpt import (  # noqa: E402
    TwinRPTContractError,
    run_issue39_continuation_single_arm,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--clean-manifest", type=Path, default=None)
    parser.add_argument("--protocol-history", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--resume-state", type=Path, required=True)
    parser.add_argument("--end-cycle", type=int, required=True)
    parser.add_argument("--f", type=float, default=0.2)
    parser.add_argument("--lambdas", default="1,3")
    parser.add_argument("--t2-ratio", type=float, default=4.0)
    parser.add_argument("--u3-recal-lam-ratio", type=float, default=None)
    parser.add_argument("--lineage-tier", default="historical_mechanism")
    parser.add_argument("--phase-chunk-duration-s", type=float, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--data-root", type=Path, default=Path("/home/zxsun/BetaBattery/data"))
    args = parser.parse_args(argv)
    try:
        summary = run_issue39_continuation_single_arm(
            checkpoint_path=args.checkpoint,
            results_root=args.results_root,
            data_root=args.data_root,
            repo_root=ROOT,
            output_dir=args.output_dir,
            protocol_history=args.protocol_history,
            arm_label=args.arm,
            resume_state_path=args.resume_state,
            end_cycle=args.end_cycle,
            f=args.f,
            lambdas=[float(v) for v in args.lambdas.split(",") if v.strip()],
            t2_ratio=args.t2_ratio,
            u3_recal_lam_ratio=args.u3_recal_lam_ratio,
            clean_manifest_path=args.clean_manifest,
            lineage_tier=args.lineage_tier,
            phase_chunk_duration_s=args.phase_chunk_duration_s,
        )
    except (
        CleanCheckpointRejected,
        TwinRPTContractError,
        HistoryStateError,
        FileExistsError,
        ValueError,
        RuntimeError,
    ) as exc:
        print(json.dumps({"status": "rejected", "error": str(exc)}, ensure_ascii=False))
        return 3
    print(
        json.dumps(
            {
                "status": "completed",
                "output_dir": str(args.output_dir),
                "arm": args.arm,
                "continuation": summary["continuation"],
                "rpt_conservation": summary["rpt_conservation"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
