#!/usr/bin/env python
"""Audit saved solutions with fixed OCP/RC, without optimization or label publication."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from data_ingestion.vito_compact import measurement_curves
from degradation.mj1_dva import mj1_ocps,DOMAIN_N
from degradation.mj1_official_positive import load_official_positive
from degradation.mj1_reference_audit import score_solution,inward_negative_probe
from degradation.mj1_scu_rc import polarization_voltage


def main():
    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=root/'data/VITO_MJ1')
    p.add_argument('--trial',type=Path,default=root/'results/vito_mj1/positive_ocp_trial/cell_78.json')
    p.add_argument('--rc-report',type=Path,default=root/'results/vito_mj1/scu_validation/cell_78.json')
    p.add_argument('--output-dir',type=Path,default=root/'results/vito_mj1/reference_fit_audit')
    a=p.parse_args();trial=json.loads(a.trial.read_text());rc=json.loads(a.rc_report.read_text())
    cell=a.data_root/'cleaned/cell_78';meta=json.loads((cell/'metadata.json').read_text())
    local_sha=hashlib.sha256((root/'configs/cell_specs/lg_mj1_spec.py').read_bytes()).hexdigest()
    if (trial['cell_id']!=78 or rc['cell_id']!=78 or trial['source_sha256']!=meta['preprocessing']['source_sha256']
            or rc['source_sha256']!=trial['source_sha256'] or local_sha!=trial['local_ocp_code_sha256']
            or hashlib.sha256(a.rc_report.read_bytes()).hexdigest()!=trial['rc_report_sha256']):
        raise ValueError('trial, local OCP or source identity changed')
    ids=sorted({r['measurement_id'] for v in trial['variants'] for r in v['results']})
    curves=measurement_curves(cell,ids)
    negative=mj1_ocps()[0];rc_by_rpt={r['rpt_id']:r for r in rc['results']};results=[]
    for variant in trial['variants']:
        policy=variant['provenance']['duplicate_policy']
        positive,provenance=load_official_positive(a.data_root/'raw/sturm_fast_charging.zip',duplicate_policy=policy)
        if provenance!=variant['provenance']:raise ValueError('fixed positive OCP changed')
        for r in variant['results']:
            curve=curves[r['measurement_id']];q=curve.discharge_capacity_ah.to_numpy();v=curve.voltage_v.to_numpy()
            if r['source_kind']=='RC_corrected_1C':
                pars=rc_by_rpt[r['rpt_id']]['rc_parameters'];i=curve.current_a.to_numpy()
                t=curve.timestamp_s.to_numpy()-curve.timestamp_s.iloc[0]
                v=v-i*pars['r0_ohm']['median']-polarization_voltage(t,i,pars['r1_ohm']['median'],pars['tau_s']['median'])
            solutions=[]
            for index,f in enumerate(r['fit']['solutions']):
                scores=score_solution(q,v,f,(negative,positive))
                if abs(scores['raw_rmse_v']-f['rmse_v'])>1e-10:raise ValueError('cannot reproduce stored residual')
                solutions.append(dict(index=index,**{k:f[k] for k in ['q_ne_ah','q_pe_ah','lithium_inventory_ah','x_empty','x_full','y_full','y_empty']},**scores))
            best_fit=min(solutions,key=lambda x:x['fit_axis_rmse_v'])
            cross_policy=[]
            # Re-evaluate existing candidates under THIS fixed OCP; do not refit or mix curves.
            for origin in trial['variants']:
                other=next(x for x in origin['results'] if x['measurement_id']==r['measurement_id'] and x['source_kind']==r['source_kind'])
                for index,f in enumerate(other['fit']['solutions']):
                    cross_policy.append(dict(origin_policy=origin['provenance']['duplicate_policy'],index=index,
                        **{k:f[k] for k in ['q_ne_ah','q_pe_ah','lithium_inventory_ah','x_empty','x_full','y_full','y_empty']},
                        **score_solution(q,v,f,(negative,positive))))
            probes=[inward_negative_probe(q,v,r['fit'],(negative,positive),d) for d in [1e-7,1e-6,1e-5]]
            results.append(dict(policy=policy,rpt_id=r['rpt_id'],kind=r['source_kind'],measurement_id=r['measurement_id'],
                step_index=r['step_index'],source_row_start=int(curve.source_row.iloc[0]),source_row_end=int(curve.source_row.iloc[-1]),
                current_median_a=float(curve.current_a.median()),q_span_ah=float(q[-1]-q[0]),
                stored_best_index=0,optimizer_objective_best_index=best_fit['index'],
                negative_boundary_distance=float(r['fit']['x_empty']-DOMAIN_N[0]),
                positive_boundary_distance=float(r['fit']['y_full']-provenance['domain'][0]),
                solutions=solutions,cross_policy_candidates=cross_policy,inward_negative_probes=probes))
    out=dict(source_sha256=trial['source_sha256'],trial_sha256=hashlib.sha256(a.trial.read_bytes()).hexdigest(),
        positive_and_RC='fixed_to_each_existing_variant',optimization_performed=False,
        labels_published=False,probe_definition='increase_x_empty_hold_x_full_and_PE_endpoints_fixed',results=results)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    stage=a.output_dir/'audit.partial';stage.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');stage.replace(a.output_dir/'audit.json')
    print(json.dumps(dict(curves=len(results),objective_order_disagreements=sum(r['optimizer_objective_best_index']!=0 for r in results))))


if __name__=='__main__':main()
