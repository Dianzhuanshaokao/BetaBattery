#!/usr/bin/env python3
"""Export first/next qualified VITO MJ1 constant-current observation curves."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from calibration.vito_observation import (
    select_qualified_constant_current_curves,
    write_observation_pair,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "VITO_MJ1")
    parser.add_argument("--clean-root", type=Path)
    parser.add_argument("--cell-id", type=int)
    parser.add_argument("--target-c-rate", type=float, default=1.0)
    parser.add_argument("--rate-tolerance", type=float, default=0.05)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    clean_root = args.clean_root or args.data_root / "cleaned" / "schema_v2" / "vito_4tu_2021" / "cells"
    cell_dirs = [clean_root / f"cell_{args.cell_id}"] if args.cell_id is not None else sorted(clean_root.glob("cell_*"))
    if not cell_dirs:
        raise FileNotFoundError(f"no cleaned VITO cell directories found under {clean_root}")
    processed = []
    for cell_dir in cell_dirs:
        traces = pd.read_csv(cell_dir / "traces.csv")
        inference, blind = select_qualified_constant_current_curves(
            traces, target_c_rate=args.target_c_rate, tolerance=args.rate_tolerance
        )
        report = write_observation_pair(cell_dir, inference, blind)
        processed.append({"cell_id": cell_dir.name, "source_rows": report["source_rows"]})
    print({"processed_cells": len(processed), "cells": processed})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
