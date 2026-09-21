import numpy as np
import pandas as pd

from degradation.mj1_dva import fit_curve,mj1_ocps,voltage_curve
from data_ingestion.vito_rest_ocv import rest_points


def test_sparse_trial_uses_only_measured_points_without_interpolation():
    q=np.array([0,.12,.27,.52,.81,1.1,1.4,1.7,2.1,2.5,2.9,3.3])
    neg,pos=mj1_ocps()
    v=voltage_curve(q,3.85,4.6,.868,.1955,neg,pos)
    assert not fit_curve(q,v)['accepted']  # dense C/20 default remains unchanged
    fit=fit_curve(q,v,min_points=8,resample=False)
    assert fit['accepted']
    assert fit['point_count']==fit['fit_point_count']==12
    assert not fit['publication_authorized']


def test_rest_extraction_keeps_measured_endpoints_and_protocol_shift():
    m=pd.DataFrame(dict(measurement_id=[1,2,3,4],rpt_id=[0]*4,step_index=[482,488,494,500],
        source_row_end=[100,200,300,400],current_median_a=[0,0,-3.5,0],
        duration_s=[299.9,300,300,10],timestamp_end_s=[1000,2000,3000,4000],
        capacity_end_ah=[0,.16,.32,.64],voltage_end_v=[4.18,4.1,4.,3.9]))
    points=rest_points(m,0,'SCU','driving_70_90')
    assert points.source_row.tolist()==[100,200]
    assert points.capacity_ah.tolist()==[0,.16]
    assert points.voltage_v.tolist()==[4.18,4.1]
