#!/usr/bin/env python
"""Read-only DVA trial: writes diagnostics to results, never publishes labels."""
import argparse
import hashlib
import json
from pathlib import Path

from data_ingestion.vito_compact import read_cell, measurement_curves
from degradation.mj1_dva import fit_curve, relative_labels, DOMAIN_N, DOMAIN_P


def main():
    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=root/'data/VITO_MJ1/cleaned')
    p.add_argument('--output-dir',type=Path,default=root/'results/vito_mj1/dva_trial')
    p.add_argument('--cells',type=int,nargs='+')
    args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for directory in sorted(args.data_root.glob('cell_*')):
        if directory.suffix: continue
        cell=int(directory.name.split('_')[-1])
        if args.cells and cell not in args.cells: continue
        tables,meta=read_cell(directory)
        selected=tables['dva'].sort_values('source_row_start')
        curves=measurement_curves(directory,selected.measurement_id.tolist())
        reference=None
        results=[]
        for row in selected.itertuples():
            curve=curves[int(row.measurement_id)]
            fit=fit_curve(curve.discharge_capacity_ah.to_numpy(),curve.voltage_v.to_numpy())
            if reference is None and fit['accepted']:
                reference=fit
                reference_id=int(row.measurement_id)
            result=dict(rpt_id=int(row.rpt_id),measurement_id=int(row.measurement_id),fit=fit,
                        labels=relative_labels(reference or {},fit))
            results.append(result)
            print(json.dumps(dict(cell_id=cell,rpt_id=int(row.rpt_id),rmse_v=fit.get('rmse_v'),
                                  labels=result['labels'],publication_authorized=False)),flush=True)
        report=dict(cell_id=cell,source_sha256=meta['preprocessing']['source_sha256'],
            ocp_source='configs/cell_specs/lg_mj1_spec.py',
            ocp_sha256=hashlib.sha256((root/'configs/cell_specs/lg_mj1_spec.py').read_bytes()).hexdigest(),
            ocp_provenance='repository_functions_author_identity_not_independently_verified',
            ocp_domains=dict(negative=DOMAIN_N,positive=DOMAIN_P),
            bounds_interpretation='repository_cell_stoichiometry_windows_used_as_trial_bounds_not_validated_half_cell_domains',
            reference_measurement_id=reference_id if reference else None,
            reference_kind='first_observed_diagnostic_reference_not_proven_bol',
            publication_authorized=False,release_gate='awaiting_user_review_of_trial',
            method='fixed_OCP_voltage_fit_no_SBI_no_voltage_offset_no_negative_loss_clipping',results=results)
        (args.output_dir/f'{directory.name}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
