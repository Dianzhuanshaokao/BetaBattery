"""Attach an explicitly reviewed DVA batch without refitting or filling gaps."""
from copy import deepcopy

import numpy as np

from data_ingestion.vito_columns import LABELS


def attach_reviewed_labels(summary, measurements, metadata, report, report_sha256, *, accept_reviewed_batch=False):
    if not accept_reviewed_batch:
        raise ValueError('explicit acceptance of this reviewed batch is required')
    if report['cell_id'] != metadata['cell_id'] or report['source_sha256'] != metadata['preprocessing']['source_sha256']:
        raise ValueError('DVA cell/source hash mismatch')
    records=report['results']
    ids=[r['measurement_id'] for r in records]
    rpts=[r['rpt_id'] for r in records]
    selected=metadata['selections']['dva_measurement_ids']
    if (len(ids)!=len(set(ids)) or len(rpts)!=len(set(rpts)) or set(ids)!=set(selected)
            or not set(rpts)<=set(summary.rpt_id) or not summary.rpt_id.is_unique):
        raise ValueError('DVA records do not match unique selected RPT measurements')
    by_id={r['measurement_id']:r for r in records}
    reference_id=report['reference_measurement_id']
    if reference_id not in by_id or not selected or reference_id != selected[0]:
        raise ValueError('invalid first diagnostic reference')
    keys=['lithium_inventory_ah','q_ne_ah','q_pe_ah']
    reference=np.array([by_id[reference_id]['fit'][k] for k in keys],float)
    if not np.isfinite(reference).all() or (reference<=0).any():
        raise ValueError('invalid DVA reference capacities')
    owners=measurements.set_index('measurement_id')
    out=summary.copy()
    for column in LABELS:
        out[column]=np.nan
    published=[]
    for record in records:
        mid,rpt=record['measurement_id'],record['rpt_id']
        if mid not in owners.index or owners.loc[mid,'rpt_id']!=rpt:
            raise ValueError('DVA measurement/RPT mapping mismatch')
        fit,labels=record['fit'],record['labels']
        if fit.get('accepted') is not True or labels.get('accepted') is not True:
            raise ValueError('failed DVA fits cannot be published')
        values=np.asarray(labels['values'],float)
        capacities=np.array([fit[k] for k in keys],float)
        if (values.shape!=(3,) or not np.isfinite(values).all() or not np.isfinite(capacities).all()
                or (capacities<=0).any() or not np.isfinite(fit['rmse_v'])):
            raise ValueError('nonfinite or invalid DVA result')
        if not np.allclose(values,100*(1-capacities/reference),rtol=1e-10,atol=1e-9):
            raise ValueError('DVA label/reference formula mismatch')
        out.loc[out.rpt_id.eq(rpt),LABELS]=values
        published.append(dict(rpt_id=int(rpt),measurement_id=int(mid),values=values.tolist(),rmse_v=float(fit['rmse_v'])))
    # Existing reviewed labels are idempotent; never replace other/user-edited labels.
    for column in LABELS:
        if column in summary:
            present=summary[column].notna()
            if not np.allclose(summary.loc[present,column],out.loc[present,column],rtol=0,atol=1e-12):
                raise ValueError('existing labels differ from reviewed batch')
    meta=deepcopy(metadata)
    dva=meta.setdefault('dva',{})
    dva.pop('reason',None)
    dva.update(publication_authorized=True,acceptance_scope='reviewed_trial_batch_only',
        acceptance_basis='user_accepted_current_fit_errors',trial_report_sha256=report_sha256,
        source_sha256=report['source_sha256'],ocp_sha256=report['ocp_sha256'],
        trial_stoichiometry_bounds=report['ocp_domains'],
        limitations='OCP validity domains and active-bound interpretation remain unverified; model-derived reference labels.',
        method=report['method'],requires_sbi=False,reference_kind=report['reference_kind'],
        reference_measurement_id=reference_id,published_records=published)
    return out,meta
