#!/usr/bin/env python
"""Official-positive DVA comparison on Cell78; no automatic publication."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from data_ingestion.vito_compact import measurement_curves
from degradation.mj1_dva import fit_curve,relative_labels,mj1_ocps,DOMAIN_N
from degradation.mj1_official_positive import load_official_positive
from degradation.mj1_scu_rc import polarization_voltage


def main():
    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=root/'data/VITO_MJ1')
    p.add_argument('--output-dir',type=Path,default=root/'results/vito_mj1/positive_ocp_trial')
    p.add_argument('--rc-report',type=Path,default=root/'results/vito_mj1/scu_validation/cell_78.json')
    a=p.parse_args();target=a.output_dir/'cell_78.json'
    if target.exists():raise FileExistsError('refusing to overwrite previous trial')
    cell=a.data_root/'cleaned/cell_78'
    metadata=json.loads((cell/'metadata.json').read_text())
    rc=json.loads(a.rc_report.read_text())
    if rc['cell_id']!=78 or rc['source_sha256']!=metadata['preprocessing']['source_sha256']:
        raise ValueError('RC report source mismatch')
    capacity=pd.read_csv(cell/'capacity_measurements.csv')
    c20=capacity[capacity.c_rate.eq(.05)].sort_values('source_row_start')
    rc_curves=[(r,c) for r in rc['results'] for c in r['cc_fits']]
    ids=c20.measurement_id.astype(int).tolist()+[c['measurement_id'] for _,c in rc_curves]
    curves=measurement_curves(cell,ids)
    negative=mj1_ocps()[0];variants=[]
    for policy in ['mean','last']:
        positive,provenance=load_official_positive(a.data_root/'raw/sturm_fast_charging.zip',duplicate_policy=policy)
        domains=(DOMAIN_N,tuple(provenance['domain']))
        records=[]
        for row in c20.itertuples():
            curve=curves[int(row.measurement_id)]
            fit=fit_curve(curve.discharge_capacity_ah,curve.voltage_v,ocps=(negative,positive),domains=domains)
            records.append(dict(rpt_id=int(row.rpt_id),measurement_id=int(row.measurement_id),
                source_kind='C20',step_index=int(row.step_index),fit=fit))
            print(json.dumps(dict(policy=policy,rpt=int(row.rpt_id),step=int(row.step_index),rmse_v=fit.get('rmse_v'))),flush=True)
        for r,c in rc_curves:
            curve=curves[c['measurement_id']];pars=r['rc_parameters']
            time=curve.timestamp_s.to_numpy()-curve.timestamp_s.iloc[0];current=curve.current_a.to_numpy()
            z=polarization_voltage(time,current,pars['r1_ohm']['median'],pars['tau_s']['median'])
            voltage=curve.voltage_v.to_numpy()-current*pars['r0_ohm']['median']-z
            fit=fit_curve(curve.discharge_capacity_ah,voltage,ocps=(negative,positive),domains=domains)
            records.append(dict(rpt_id=r['rpt_id'],measurement_id=c['measurement_id'],
                source_kind='RC_corrected_1C',step_index=c['step_index'],fit=fit))
            print(json.dumps(dict(policy=policy,rpt=r['rpt_id'],step=c['step_index'],rmse_v=fit.get('rmse_v'))),flush=True)
        references={kind:next(r for r in records if r['source_kind']==kind) for kind in ['C20','RC_corrected_1C']}
        for r in records:
            ref=references[r['source_kind']]
            r.update(labels=relative_labels(ref['fit'],r['fit']),reference_measurement_id=ref['measurement_id'],
                     reference_rpt_id=ref['rpt_id'])
            curve=curves[r['measurement_id']]
            r.update(source_row_start=int(curve.source_row.iloc[0]),source_row_end=int(curve.source_row.iloc[-1]),
                     timestamp_start_s=float(curve.timestamp_s.iloc[0]),timestamp_end_s=float(curve.timestamp_s.iloc[-1]))
        variants.append(dict(provenance=provenance,results=records))
    report=dict(cell_id=78,source_sha256=metadata['preprocessing']['source_sha256'],
        rc_report_sha256=hashlib.sha256(a.rc_report.read_bytes()).hexdigest(),
        negative_ocp='unchanged_local',positive_ocp='official_Fig2b_PCHIP',
        local_ocp_code_sha256=hashlib.sha256((root/'configs/cell_specs/lg_mj1_spec.py').read_bytes()).hexdigest(),
        assumptions=['source_delithiation_branch_used_as_diagnostic_comparison_on_discharge',
                     'same_frozen_RC_parameters_as_previous_trial','no_coordinate_or_voltage_offset_fit'],
        publication_authorized=False,role='development_not_blind_validation',variants=variants)
    a.output_dir.mkdir(parents=True,exist_ok=True);stage=target.with_suffix('.partial')
    stage.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');stage.replace(target)


if __name__=='__main__':main()
