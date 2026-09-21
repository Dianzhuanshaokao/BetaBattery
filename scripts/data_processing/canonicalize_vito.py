#!/usr/bin/env python
"""Migrate validated cell outputs to raw/cleaned naming without changing physics."""
import argparse
import json
from pathlib import Path
from data_ingestion.vito_compact import compact_cell


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path(__file__).resolve().parents[2]/'data/VITO_MJ1')
    parser.add_argument('--source-root', type=Path, required=True, help='Existing validated cell directories to consolidate')
    parser.add_argument('--cells', type=int, nargs='+')
    args = parser.parse_args()
    manifest = json.loads((args.data_root/'manifests/vito_4tu_2021_source.json').read_text())
    for entry in manifest['files']:
        cell = entry['cell_id']
        if args.cells and cell not in args.cells:
            continue
        target = args.data_root/'cleaned'/f'cell_{cell}'
        rows = compact_cell(args.source_root/f'cell_{cell}', target)
        print(json.dumps(dict(cell_id=cell, rows=rows, output=str(target))), flush=True)


if __name__ == '__main__':
    main()
