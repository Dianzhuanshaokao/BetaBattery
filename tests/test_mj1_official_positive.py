import numpy as np
import pytest

from degradation.mj1_official_positive import source_interpolator
from degradation.mj1_dva import fit_curve,mj1_ocps,voltage_curve,DOMAIN_N,DOMAIN_P


def test_duplicate_mean_and_last_are_explicit_and_no_extrapolation():
    points=np.array([[.2,4.3],[.2,4.1],[.5,3.8],[1.,3.0]])
    mean,info=source_interpolator(points,duplicate_policy='mean')
    last,last_info=source_interpolator(points,duplicate_policy='last')
    assert mean(.2)==pytest.approx(4.2)
    assert last(.2)==pytest.approx(4.1)
    assert info['max_duplicate_voltage_spread_v']==pytest.approx(.2)
    assert info['domain']==[.2,1.]
    assert np.isnan(mean(.199)) and np.isnan(last(1.001))
    assert last_info['duplicate_policy']=='last'


def test_nonmonotonic_or_nonfinite_source_is_rejected():
    for points in [np.array([[.2,4.],[.1,3.]]),np.array([[.2,4.],[.3,np.nan]])]:
        with pytest.raises(ValueError):source_interpolator(points,duplicate_policy='mean')


def test_custom_domain_fit_leaves_defaults_unchanged():
    n,p=mj1_ocps()
    # Coordinate transform here is a synthetic test oracle, never used on real data.
    transformed=lambda x:p(.193+(x-.3)*(.955-.193)/(.9-.3))
    domain=((.002,.873),(.3,.9))
    qp=4.6*(.955-.193)/(.9-.3)
    y=.3+(.1955-.193)*(.9-.3)/(.955-.193)
    q=np.linspace(0,3.3,150)
    v=voltage_curve(q,3.85,qp,.868,y,n,transformed)
    fit=fit_curve(q,v,ocps=(n,transformed),domains=domain)
    assert fit['accepted']
    assert fit['q_pe_ah']==pytest.approx(qp,rel=.01)
    assert .3<=fit['y_full']<fit['y_empty']<=.9
    assert DOMAIN_N==(.002,.873) and DOMAIN_P==(.193,.955)


def test_new_domain_requires_explicit_ocps():
    with pytest.raises(ValueError,match='explicit OCP'):
        fit_curve(np.linspace(0,3,50),np.linspace(4.2,2.5,50),domains=((.002,.873),(.21,1.)))


def test_archive_identity_is_required(tmp_path):
    from degradation.mj1_official_positive import load_official_positive
    path=tmp_path/'source.zip';path.write_bytes(b'not the approved source')
    with pytest.raises(ValueError,match='unverified'):
        load_official_positive(path)


def test_explicit_legacy_domains_reproduce_default_fit():
    n,p=mj1_ocps();q=np.linspace(0,3.3,80)
    v=voltage_curve(q,3.85,4.6,.868,.1955,n,p)
    a=fit_curve(q,v);b=fit_curve(q,v,ocps=(n,p),domains=(DOMAIN_N,DOMAIN_P))
    for key in ['rmse_v','q_ne_ah','q_pe_ah','lithium_inventory_ah']:
        assert a[key]==pytest.approx(b[key],rel=1e-10,abs=1e-10)
