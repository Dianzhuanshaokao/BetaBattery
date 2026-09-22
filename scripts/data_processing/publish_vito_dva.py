#!/usr/bin/env python
"""Publish the explicitly accepted DVA trial batch into existing cleaned cells."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import pandas as pd

from data_ingestion.vito_compact import COMPACT_FILES,link_or_copy
from data_ingestion.vito_dva_publication import attach_reviewed_labels


def publish_cell(cell, trial_path, backup_root, *, accept_reviewed_batch=False):
    payload=trial_path.read_bytes()
    report=json.loads(payload)
    root=Path(__file__).resolve().parents[2]
    ocp_hash=hashlib.sha256((root/'configs/cell_specs/lg_mj1_spec.py').read_bytes()).hexdigest()
    if report['ocp_sha256']!=ocp_hash:
        raise ValueError('OCP source changed since the reviewed trial')
    summary=pd.read_csv(cell/'summary.csv')
    measurements=pd.read_csv(cell/'measurements.csv')
    meta=json.loads((cell/'metadata.json').read_text())
    digest=hashlib.sha256(payload).hexdigest()
    out,new_meta=attach_reviewed_labels(summary,measurements,meta,report,digest,
                                        accept_reviewed_batch=accept_reviewed_batch)
    if meta.get('dva',{}).get('publication_authorized') and meta['dva'].get('trial_report_sha256')==digest:
        pd.testing.assert_frame_equal(summary,out,check_dtype=False)
        return 'already_published'
    backup=backup_root/cell.name
    if backup.exists():
        raise FileExistsError(f'refusing to overwrite backup {backup}')
    backup_root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.dva-publish-',dir=cell.parent) as temporary:
        stage=Path(temporary)/cell.name
        stage.mkdir()
        for name in COMPACT_FILES:
            if name not in ('summary.csv','metadata.json'):
                link_or_copy(cell/name,stage/name)
        out.to_csv(stage/'summary.csv',index=False)
        new_meta['dva']['trial_report']=str(trial_path)
        (stage/'metadata.json').write_text(json.dumps(new_meta,indent=2,allow_nan=False)+'\n')
        check=pd.read_csv(stage/'summary.csv')
        pd.testing.assert_frame_equal(summary.drop(columns=['lli_pct','lam_ne_pct','lam_pe_pct'],errors='ignore'),
                                      check[summary.columns.difference(['lli_pct','lam_ne_pct','lam_pe_pct'],sort=False)],check_dtype=False)
        cell.rename(backup)
        try:
            stage.rename(cell)
        except BaseException:
            backup.rename(cell)
            raise
    return f'published {len(report["results"])} RPT labels'


def main():
    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=root/'data/VITO_MJ1/cleaned')
    p.add_argument('--trial-root',type=Path,default=root/'results/vito_mj1/dva_trial')
    p.add_argument('--backup-root',type=Path,default=root/'scratch/vito_dva_before_publication')
    p.add_argument('--cells',type=int,nargs='+')
    p.add_argument('--accept-reviewed-batch',action='store_true',required=True)
    a=p.parse_args()
    for cell in sorted(a.data_root.glob('cell_*')):
        if cell.suffix or (a.cells and int(cell.name.split('_')[-1]) not in a.cells):continue
        print(cell.name,publish_cell(cell,a.trial_root/f'{cell.name}.json',a.backup_root,
              accept_reviewed_batch=a.accept_reviewed_batch),flush=True)


if __name__=='__main__':main()
