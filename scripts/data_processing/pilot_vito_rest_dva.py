#!/usr/bin/env python
"""Compare measured rest-endpoint inversion to same-RPT C/20; no publication."""
import argparse
import json
from pathlib import Path

import pandas as pd

from data_ingestion.vito_rest_ocv import rest_points
from degradation.mj1_dva import fit_curve,relative_labels


def main():
    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=root/'data/VITO_MJ1/cleaned')
    p.add_argument('--output-dir',type=Path,default=root/'results/vito_mj1/rest_ocv_trial')
    p.add_argument('--c20-root',type=Path,default=root/'results/vito_mj1/dva_trial')
    p.add_argument('--cells',type=int,nargs='+')
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    for cell in sorted(a.data_root.glob('cell_*')):
        if cell.suffix or (a.cells and int(cell.name.split('_')[-1]) not in a.cells):continue
        summary=pd.read_csv(cell/'summary.csv');m=pd.read_csv(cell/'measurements.csv')
        meta=json.loads((cell/'metadata.json').read_text())
        c20=json.loads((a.c20_root/f'{cell.name}.json').read_text())
        reference=next(r for r in c20['results'] if r['measurement_id']==c20['reference_measurement_id'])
        comparisons={r['rpt_id']:r for r in c20['results']}
        records=[]
        for rpt in summary.itertuples():
            points=rest_points(m,rpt.rpt_id,rpt.rpt_type,meta['protocol']['family'])
            fit=fit_curve(points.capacity_ah.to_numpy(),points.voltage_v.to_numpy(),min_points=8,resample=False)
            records.append(dict(rpt_id=int(rpt.rpt_id),rpt_type=rpt.rpt_type,
                source_rest_measurement_ids=points.measurement_id.astype(int).tolist(),
                source_rows=points.source_row.astype(int).tolist(),points=points.to_dict('records'),
                fit=fit,labels_using_c20_reference=relative_labels(reference['fit'],fit),
                c20_labels=comparisons.get(rpt.rpt_id,{}).get('labels',{}).get('values')))
        same_reference=next((r['fit'] for r in records if r['rpt_id']==reference['rpt_id']),{})
        for record in records:
            record['labels_using_same_rpt_rest_reference']=relative_labels(same_reference,record['fit'])
        report=dict(cell_id=int(cell.name.split('_')[-1]),source_sha256=meta['preprocessing']['source_sha256'],
            method='measured_pre_discharge_pulse_rest_endpoints_no_interpolation',
            minimum_measured_points=8,reference_rpt_id=reference['rpt_id'],publication_authorized=False,
            limitations='Sparse partial-voltage pseudo-OCV is not automatically equivalent to full C/20 diagnostics.',results=records)
        (a.output_dir/f'{cell.name}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(cell=cell.name,segments=len(records),with_8_points=sum(len(r['points'])>=8 for r in records),
                              numerical_fits=sum(r['fit']['accepted'] for r in records))),flush=True)


if __name__=='__main__':main()
