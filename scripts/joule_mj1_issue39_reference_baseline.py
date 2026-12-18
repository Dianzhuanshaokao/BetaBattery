#!/usr/bin/env python3
"""Build an independent synthetic/reference RPT100 mechanism baseline (CPUcompute)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cccv_simulation.issue39_reference_baseline import build_fresh_rpt100_baseline  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-id", type=int, required=True)
    parser.add_argument("--protocol-history", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/home/zxsun/BetaBattery/data"))
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    summary = build_fresh_rpt100_baseline(
        cell_id=args.cell_id,
        protocol_history=args.protocol_history,
        output_dir=args.output_dir,
        data_root=args.data_root,
        repo_root=args.repo_root,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
