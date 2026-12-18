#!/usr/bin/env python3
"""Issue #39 continuous-history twin pairing with real nominal RPT steps."""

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
from cccv_simulation.issue39_twin_rpt import (  # noqa: E402
    TwinRPTContractError,
    run_issue39_continuous_pairing,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--clean-manifest", type=Path, default=None)
    parser.add_argument("--protocol-history", required=True)
    parser.add_argument("--end-cycle", type=int, default=339)
    parser.add_argument("--f", type=float, default=0.2)
    parser.add_argument("--lambdas", default="1,3")
    parser.add_argument("--t2-ratio", type=float, default=4.0)
    parser.add_argument("--u3-recal-lam-ratio", type=float, default=None)
    parser.add_argument("--lineage-tier", default="synthetic_reference_mechanism")
    parser.add_argument("--only-arms", default="")
    parser.add_argument("--save-final-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--data-root", type=Path, default=Path("/home/zxsun/BetaBattery/data"))
    args = parser.parse_args(argv)
    try:
        summary = run_issue39_continuous_pairing(
            checkpoint_path=args.checkpoint,
            results_root=args.results_root,
            data_root=args.data_root,
            repo_root=ROOT,
            output_dir=args.output_dir,
            protocol_history=args.protocol_history,
            end_cycle=args.end_cycle,
            f=args.f,
            lambdas=[float(v) for v in args.lambdas.split(",") if v.strip()],
            t2_ratio=args.t2_ratio,
            u3_recal_lam_ratio=args.u3_recal_lam_ratio,
            clean_manifest_path=args.clean_manifest,
            lineage_tier=args.lineage_tier,
            save_state_every_cycle=not args.save_final_only,
            only_arms=[v.strip() for v in args.only_arms.split(",") if v.strip()] or None,
        )
    except (CleanCheckpointRejected, TwinRPTContractError, FileExistsError, ValueError) as exc:
        print(json.dumps({"status": "rejected", "error": str(exc)}, ensure_ascii=False))
        return 3
    print(json.dumps({"status": "completed", "output_dir": str(args.output_dir), "arms": [a["name"] for a in summary["arms"]]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
