from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from data_ingestion.vito_dva_publication import attach_reviewed_labels


def inputs():
    summary=pd.DataFrame({'rpt_id':[0,1,2], 'capacity_ah':[3.4,3.3,3.1]})
    measurements=pd.DataFrame({'measurement_id':[10,30], 'rpt_id':[0,2]})
    meta={'cell_id':78,'preprocessing':{'source_sha256':'source'},
          'selections':{'dva_measurement_ids':[10,30]}}
    fit={'accepted':True,'rmse_v':.04,'lithium_inventory_ah':4.,'q_ne_ah':5.,'q_pe_ah':6.}
    aged=dict(fit,lithium_inventory_ah=3.6,q_ne_ah=5.5,q_pe_ah=5.4)
    report={'cell_id':78,'source_sha256':'source','reference_measurement_id':10,
            'reference_kind':'first_observed','method':'fixed_ocp','ocp_sha256':'ocp',
            'ocp_domains':{'negative':[.002,.873],'positive':[.193,.955]},
            'results':[{'rpt_id':0,'measurement_id':10,'fit':fit,'labels':{'accepted':True,'values':[0.,0.,0.]}},
                       {'rpt_id':2,'measurement_id':30,'fit':aged,'labels':{'accepted':True,'values':[10.,-10.,10.]}}]}
    return summary,measurements,meta,report


def test_exact_reviewed_labels_and_null_other_rpts_no_clipping():
    s,m,meta,r=inputs(); original=s.copy()
    out, provenance=attach_reviewed_labels(s,m,meta,r,'digest',accept_reviewed_batch=True)
    pd.testing.assert_frame_equal(s,original)
    np.testing.assert_allclose(out.loc[2,['lli_pct','lam_ne_pct','lam_pe_pct']].to_numpy(float),[10,-10,10])
    assert out.loc[1,['lli_pct','lam_ne_pct','lam_pe_pct']].isna().all()
    assert provenance['dva']['publication_authorized']
    assert provenance['dva']['trial_report_sha256']=='digest'


@pytest.mark.parametrize('problem',['unapproved','hash','cell','duplicate','mapping','nonfinite','formula','reference','failed'])
def test_invalid_publication_fails_closed(problem):
    s,m,meta,r=inputs(); r=deepcopy(r)
    if problem=='hash': r['source_sha256']='other'
    elif problem=='cell': r['cell_id']=79
    elif problem=='duplicate': r['results'].append(r['results'][0])
    elif problem=='mapping': r['results'][1]['rpt_id']=1
    elif problem=='nonfinite': r['results'][1]['labels']['values'][0]=float('nan')
    elif problem=='formula': r['results'][1]['labels']['values'][0]=70
    elif problem=='reference': r['reference_measurement_id']=99
    elif problem=='failed': r['results'][1]['fit']['accepted']=False
    with pytest.raises(ValueError):
        attach_reviewed_labels(s,m,meta,r,'digest',accept_reviewed_batch=problem!='unapproved')


def test_publication_is_inplace_idempotent_and_auditable(tmp_path):
    import hashlib
    import json
    from pathlib import Path
    from test_vito_compact_layout import legacy_cell
    from data_ingestion.vito_compact import compact_cell,COMPACT_FILES
    from data_ingestion.vito_rpt_audit import audit_cell
    from scripts.data_processing.publish_vito_dva import publish_cell
    src=tmp_path/'source';legacy_cell(src)
    cell=tmp_path/'cleaned/cell_78';compact_cell(src,cell)
    meta=json.loads((cell/'metadata.json').read_text())
    meta['preprocessing'].update(sbi_status='training_protocol_unverified',capacity_boundary='CC+CV')
    (cell/'metadata.json').write_text(json.dumps(meta))
    _,_,_,report=inputs()
    mid=meta['selections']['dva_measurement_ids'][0]
    report['source_sha256']=meta['preprocessing']['source_sha256']
    report['reference_measurement_id']=mid
    report['results']=report['results'][:1]
    report['results'][0]['measurement_id']=mid
    report['ocp_sha256']=hashlib.sha256((Path(__file__).resolve().parents[1]/'configs/cell_specs/lg_mj1_spec.py').read_bytes()).hexdigest()
    trial=tmp_path/'trial.json';trial.write_text(json.dumps(report))
    backup=tmp_path/'backup'
    publish_cell(cell,trial,backup,accept_reviewed_batch=True)
    assert set(p.name for p in cell.iterdir())==set(COMPACT_FILES)
    assert (cell/'traces.csv').samefile(backup/'cell_78/traces.csv')
    assert len(pd.read_csv(cell/'summary.csv').columns)==13
    assert publish_cell(cell,trial,backup,accept_reviewed_batch=True)=='already_published'
    assert audit_cell(cell)['reconstruction_passed']
    summary=pd.read_csv(cell/'summary.csv')
    summary.loc[0,'lli_pct']=50.
    summary.to_csv(cell/'summary.csv',index=False)
    assert not audit_cell(cell)['reconstruction_passed']
