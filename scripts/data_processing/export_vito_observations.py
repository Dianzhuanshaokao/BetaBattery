#!/usr/bin/env python3
"""Export first/next qualified VITO MJ1 constant-current observation curves."""

from __future__ import annotations

import argparse
import json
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
from data_ingestion.vito_compact import read_cell, measurement_curves


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "VITO_MJ1")
    parser.add_argument("--clean-root", type=Path)
    parser.add_argument("--cell-id", type=int)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT/'results/sbi_lg_mj1/inputs')
    parser.add_argument("--rate-tolerance", type=float, default=0.05)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    clean_root = args.clean_root or args.data_root / "cleaned"
    cell_dirs = [clean_root / f"cell_{args.cell_id}"] if args.cell_id is not None else sorted(clean_root.glob("cell_*"))
    if not cell_dirs:
        raise FileNotFoundError(f"no cleaned VITO cell directories found under {clean_root}")
    processed = []
    for cell_dir in cell_dirs:
        if (cell_dir/'metadata.json').exists():
            if args.rate_tolerance != .05:
                raise ValueError('canonical qualification is fixed in metadata; cannot silently change its tolerance')
            tables, metadata = read_cell(cell_dir)
            qualified = tables['sbi'].query('sbi_status == "training_protocol_unverified"').sort_values('source_row_start')
            if len(qualified) < 2:
                raise ValueError(f'{cell_dir.name}: fewer than two qualified CC measurements')
            ids = qualified.measurement_id.iloc[:2].astype(int).tolist()
            curves = measurement_curves(cell_dir, ids)
            inference, blind = [curves[mid] for mid in ids]
            protocol = dict(metadata['protocol'], nominal_capacity_ah=3.5)
        else:
            traces = pd.read_csv(cell_dir / "traces.csv")
            inference, blind = select_qualified_constant_current_curves(traces, tolerance=args.rate_tolerance)
            protocol = json.loads((cell_dir/'protocol.json').read_text())
        destination = args.output_dir/cell_dir.name
        if destination.resolve().is_relative_to(clean_root.resolve()):
            raise ValueError('SBI exports must not be written inside cleaned')
        report = write_observation_pair(destination, inference, blind)
        (destination/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
        processed.append({"cell_id": cell_dir.name, "source_rows": report["source_rows"]})
    print({"processed_cells": len(processed), "cells": processed})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
