import numpy as np
import pytest

from degradation.mj1_reference_audit import score_solution,inward_negative_probe
from degradation.mj1_dva import voltage_curve


def model():
    n=lambda x:.2+.5*x*x
    p=lambda x:4.5-.3*x
    f=dict(q_ne_ah=4.,q_pe_ah=5.,x_full=.8,y_full=.25,x_empty=.3,y_empty=.65)
    return (n,p),f


def test_identical_curve_has_zero_errors_without_changing_parameters():
    ocps,f=model();q=np.linspace(0,2,50)
    v=voltage_curve(q,f['q_ne_ah'],f['q_pe_ah'],f['x_full'],f['y_full'],*ocps)
    before=dict(f);out=score_solution(q,v,f,ocps)
    assert out['raw_rmse_v']==pytest.approx(0,abs=1e-12)
    assert out['fit_axis_rmse_v']==pytest.approx(0,abs=1e-12)
    assert out['endpoint_residual_v']==pytest.approx(0,abs=1e-12)
    assert f==before


def test_raw_sampling_and_uniform_capacity_objective_are_distinguished():
    ocps,f=model();q=np.r_[np.linspace(0,.1,50),np.linspace(.2,2,20)]
    v=voltage_curve(q,4.,5.,.8,.25,*ocps);v[:50]+=.1
    out=score_solution(q,v,f,ocps)
    assert out['raw_rmse_v']>out['fit_axis_rmse_v']


def test_inward_probe_changes_only_negative_endpoint_and_capacity():
    ocps,f=model();q=np.linspace(0,2,50)
    v=voltage_curve(q,4.,5.,.8,.25,*ocps)
    before=dict(f);out=inward_negative_probe(q,v,f,ocps,.001)
    assert out['x_empty']==pytest.approx(.301)
    assert out['q_ne_ah']==pytest.approx(2/(.8-.301))
    assert out['scores']['raw_rmse_v']>0
    assert f==before


def test_invalid_probe_and_capacity_reset_are_rejected():
    ocps,f=model()
    with pytest.raises(ValueError):inward_negative_probe([0,2],[4,3],f,ocps,-.1)
    with pytest.raises(ValueError):score_solution([0,1,.5],[4,3,2],f,ocps)
