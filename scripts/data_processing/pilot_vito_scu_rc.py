#!/usr/bin/env python
"""Development-only SCU-equivalent ECU trial. Never writes cleaned or loads SBI."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_ingestion.vito_scu_validation import ecu_validation_inventory,select_input_traces
from degradation.mj1_dva import fit_curve,relative_labels
from degradation.mj1_scu_rc import fit_pulse_relaxation,polarization_voltage


def run_cell(cell, output, comparison_root, baseline_root):
    meta=json.loads((cell/'metadata.json').read_text())
    m=pd.read_csv(cell/'measurements.csv'); dc=pd.read_csv(cell/'dcir_measurements.csv')
    cc=pd.read_csv(cell/'capacity_measurements.csv')
    cccv=pd.read_csv(cell/'cccv_capacity_measurements.csv')
    inventory=ecu_validation_inventory(m)
    ids={mid for r in inventory for mid in r['input_measurement_ids']}
    columns=['measurement_id','rpt_id','source_row','timestamp_s','voltage_v','current_a','discharge_capacity_ah']
    chunks=[]
    for chunk in pd.read_csv(cell/'traces.csv',usecols=columns,chunksize=250000):
        chunks.append(chunk[chunk.measurement_id.isin(ids)])
    traces=pd.concat(chunks,ignore_index=True)
    results=[]
    for record in inventory:
        rpt=record['rpt_id']; t=select_input_traces(traces,m,record)
        trace_by_mid={int(mid):g for mid,g in t.groupby('measurement_id',sort=False)}
        pulses=[]
        for pulse in dc[dc.rpt_id.eq(rpt)&dc.direction.eq('discharge')].itertuples():
            mid=int(pulse.measurement_id)
            if mid not in trace_by_mid or mid+1 not in trace_by_mid:continue
            p=trace_by_mid[mid];rest=trace_by_mid[mid+1]
            if rest.current_a.abs().max()>.01:continue
            fit=fit_pulse_relaxation(rest.timestamp_s.to_numpy()-p.timestamp_s.iloc[-1],rest.voltage_v,
                pulse_current_a=float(p.current_a.median()),
                pulse_duration_s=float(p.timestamp_s.iloc[-1]-p.timestamp_s.iloc[0]),
                pulse_end_voltage_v=float(p.voltage_v.iloc[-1]))
            pre=trace_by_mid.get(mid-1)
            pulses.append(dict(measurement_id=mid,rest_measurement_id=mid+1,
                source_row_start=int(p.source_row.iloc[0]),source_row_end=int(rest.source_row.iloc[-1]),
                pre_rest_drift_v=float(pre.voltage_v.iloc[-1]-pre.voltage_v.iloc[0]) if pre is not None else None,
                fit=fit))
        valid=[p['fit'] for p in pulses if p['fit']['numerically_identifiable']]
        parameters={k:dict(median=float(np.median([f[k] for f in valid])),
                           min=float(min(f[k] for f in valid)),max=float(max(f[k] for f in valid)))
                    for k in ['r0_ohm','r1_ohm','tau_s']} if valid else {}
        curves=[]
        for cap in cc[cc.rpt_id.eq(rpt)&cc.step_index.isin([19,29])].itertuples():
            if not valid:continue
            curve=trace_by_mid[int(cap.measurement_id)]
            time=curve.timestamp_s.to_numpy()-curve.timestamp_s.iloc[0]
            current=curve.current_a.to_numpy();voltage=curve.voltage_v.to_numpy()
            z=polarization_voltage(time,current,parameters['r1_ohm']['median'],parameters['tau_s']['median'])
            corrected=voltage-current*parameters['r0_ohm']['median']-z
            q=curve.discharge_capacity_ah.to_numpy();q=q-q[0]
            fit=fit_curve(q,corrected)
            curves.append(dict(measurement_id=int(cap.measurement_id),step_index=int(cap.step_index),
                source_row_start=int(curve.source_row.iloc[0]),source_row_end=int(curve.source_row.iloc[-1]),
                cc_capacity_ah=float(q[-1]),correction_range_v=[float((corrected-voltage).min()),float((corrected-voltage).max())],
                fit=fit))
        result=dict(**record,pulses=pulses,rc_parameters=parameters,cc_fits=curves,
            cccv_context_only_ah=cccv[cccv.rpt_id.eq(rpt)].capacity_ah.tolist())
        results.append(result)
        print(json.dumps(dict(cell=cell.name,rpt=rpt,usable_pulses=len(valid),cc_fits=len(curves))),flush=True)
    reference=next((r for r in results if r['cc_fits'] and r['cc_fits'][0]['fit'].get('accepted')),None)
    # Comparison assets are accessed only after all input-only fits are complete.
    c20_path=comparison_root/f'{cell.name}.json'; baseline_path=baseline_root/f'{cell.name}.json'
    c20=json.loads(c20_path.read_text());baseline=json.loads(baseline_path.read_text())
    c20_by_rpt={r['rpt_id']:r for r in c20['results']}
    rest_by_rpt={r['rpt_id']:r for r in baseline['results']}
    if c20['source_sha256']!=meta['preprocessing']['source_sha256'] or baseline['source_sha256']!=c20['source_sha256']:
        raise ValueError('comparison assets do not match source')
    c20_ref=next(r['rpt_id'] for r in c20['results'] if r['measurement_id']==c20['reference_measurement_id'])
    for r in results:
        r['reference_rpt_id']=reference['rpt_id'] if reference else None
        r['reference_matches_c20']=bool(reference and reference['rpt_id']==c20_ref)
        for curve in r['cc_fits']:
            curve['labels']=relative_labels(reference['cc_fits'][0]['fit'] if reference else {},curve['fit'])
        r['c20_comparison_labels']=c20_by_rpt.get(r['rpt_id'],{}).get('labels',{}).get('values')
        r['rest_baseline_labels']=rest_by_rpt.get(r['rpt_id'],{}).get('labels_using_same_rpt_rest_reference',{}).get('values')
    report=dict(cell_id=meta['cell_id'],source_sha256=meta['preprocessing']['source_sha256'],
        role='development_not_blind_validation',publication_authorized=False,
        model='fixed_OCP_plus_same_RPT_pulse_identified_R0_single_RC',
        assumptions=['zero_initial_polarization_after_rest','constant_effective_RC_per_RPT',
                     'median_of_numerically_identifiable_discharge_pulse_fits',
                     'post_pulse_rest_OCV_constant','CCCV_is_context_not_joint_fit_constraint'],
        ocp_and_domains='unchanged_from_accepted_C20_trial',
        comparison_sha256=hashlib.sha256(c20_path.read_bytes()).hexdigest(),
        baseline_sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest(),results=results)
    target=output/f'{cell.name}.json'
    if target.exists():raise FileExistsError(target)
    stage=target.with_suffix('.partial')
    stage.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');stage.replace(target)


def main():
    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=root/'data/VITO_MJ1/cleaned')
    p.add_argument('--output-dir',type=Path,default=root/'results/vito_mj1/scu_validation')
    p.add_argument('--comparison-root',type=Path,default=root/'results/vito_mj1/dva_trial')
    p.add_argument('--baseline-root',type=Path,default=root/'results/vito_mj1/rest_ocv_trial')
    p.add_argument('--cells',type=int,nargs='+',default=[78])
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    for c in a.cells:
        if (a.output_dir/f'cell_{c}.json').exists():raise FileExistsError('refusing to overwrite previous trial')
        run_cell(a.data_root/f'cell_{c}',a.output_dir,a.comparison_root,a.baseline_root)


if __name__=='__main__':main()
