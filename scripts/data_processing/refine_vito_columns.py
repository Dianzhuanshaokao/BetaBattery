#!/usr/bin/env python
"""Publish lean columns in place, retaining a recoverable out-of-tree backup."""
import argparse
import json
import tempfile
from pathlib import Path

import pandas as pd

from data_ingestion.vito_compact import compact_cell, read_cell


def refine_cell(cell, backup_root, trial_root=None):
    original, meta=read_cell(cell)
    if meta.get('columns_layout')=='lean':
        return 'already_lean'
    backup=backup_root/cell.name
    if backup.exists():
        raise FileExistsError(f'backup already exists: {backup}')
    backup_root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.vito-columns-',dir=cell.parent) as temp:
        staged=Path(temp)/cell.name
        compact_cell(cell,staged)
        restored,new_meta=read_cell(staged)
        for key in ['summary','measurements','capacity','cccv','dcir','coverage','dva','sbi']:
            pd.testing.assert_frame_equal(original[key].reset_index(drop=True),restored[key].reset_index(drop=True),check_dtype=False)
        if not (staged/'traces.csv').samefile(cell/'traces.csv'):
            raise ValueError('in-place refinement must retain the identical trace file')
        if trial_root and (trial_root/f'{cell.name}.json').exists():
            report=json.loads((trial_root/f'{cell.name}.json').read_text())
            if report['source_sha256']!=meta['preprocessing']['source_sha256']:
                raise ValueError('DVA trial source hash mismatch')
            new_meta['dva']=dict(method=report['method'],requires_sbi=False,
                reference_kind=report['reference_kind'],reference_measurement_id=report['reference_measurement_id'],
                trial_report=str(trial_root/f'{cell.name}.json'),publication_authorized=False,
                reason='release_criteria_awaiting_user_review')
            (staged/'metadata.json').write_text(json.dumps(new_meta,indent=2,allow_nan=False)+'\n')
        cell.rename(backup)
        try:
            staged.rename(cell)
        except BaseException:
            backup.rename(cell)
            raise
    return 'refined'


def main():
    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=root/'data/VITO_MJ1/cleaned')
    p.add_argument('--backup-root',type=Path,default=root/'scratch/vito_columns_before_dva')
    p.add_argument('--trial-root',type=Path,default=root/'results/vito_mj1/dva_trial')
    p.add_argument('--cells',type=int,nargs='+')
    a=p.parse_args()
    for cell in sorted(a.data_root.glob('cell_*')):
        if cell.suffix: continue
        if a.cells and int(cell.name.split('_')[-1]) not in a.cells: continue
        print(cell.name,refine_cell(cell,a.backup_root,a.trial_root),flush=True)


if __name__=='__main__': main()
