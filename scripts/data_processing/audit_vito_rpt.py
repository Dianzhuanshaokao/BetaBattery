#!/usr/bin/env python
"""Read all rebuilt trace rows and validate ownership and diagnostic links."""
import argparse
import json
from pathlib import Path
from data_ingestion.vito_rpt_audit import audit_cell


def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    p.add_argument('--data-root', type=Path, default=root/'data/VITO_MJ1/cleaned', help='Directory containing cell_<id> directories')
    p.add_argument('--output-dir', type=Path, default=root/'results/vito_mj1/cleaning_audit')
    p.add_argument('--cells', type=int, nargs='+')
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for directory in sorted(args.data_root.glob('cell_*')):
        if directory.suffix or (args.cells and int(directory.name.split('_')[1]) not in args.cells):
            continue
        report = audit_cell(directory)
        (args.output_dir / (directory.name+'.json')).write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report), flush=True)
        reports.append(report)
    if not reports or not all(r['reconstruction_passed'] for r in reports):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
