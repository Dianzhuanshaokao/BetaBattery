import numpy as np
import pytest

from degradation.mj1_dva import fit_curve, relative_labels, mj1_ocps, voltage_curve


def test_fixed_ocps_match_repository_functions_without_sbi():
    import pybamm
    from configs.cell_specs.lg_mj1_spec import anode_ocp_mj1, cathode_ocp_mj1
    neg, pos = mj1_ocps()
    for f, original, lo, hi in [(neg, anode_ocp_mj1, .002, .873), (pos, cathode_ocp_mj1, .193, .955)]:
        x = np.random.default_rng(17).uniform(lo, hi, 101)
        np.testing.assert_allclose(f(x), original(pybamm.Vector(x)).evaluate().ravel(), atol=2e-6, rtol=0)


def test_recovers_known_capacity_inventory_losses_and_reference_zero():
    neg, pos = mj1_ocps()
    qn, qp, xn, yp = 3.85, 4.6, .868, .1955
    li = qn*xn+qp*yp
    q = np.linspace(0,3.3,401)
    reference = fit_curve(q, voltage_curve(q, qn, qp, xn, yp, neg, pos))
    assert reference['accepted'], reference
    q2 = np.linspace(0,2.96,401)
    aged_y = (li*.92-qn*.96*.81)/(qp*.98)
    aged = fit_curve(q2, voltage_curve(q2, qn*.96, qp*.98, .81, aged_y, neg, pos))
    assert aged['accepted'], aged
    np.testing.assert_allclose(relative_labels(reference, reference)['values'], [0,0,0], atol=1e-8)
    labels = relative_labels(reference, aged)
    assert labels['accepted'], labels
    np.testing.assert_allclose(labels['values'], [8,4,2], atol=.2)


@pytest.mark.parametrize('kind', ['nonfinite','reset','short'])
def test_bad_curves_never_become_zero_labels(kind):
    q = np.linspace(0,3.3,100)
    v = np.linspace(4.2,2.5,100)
    if kind=='nonfinite': v[20]=np.nan
    if kind=='reset': q[20]=q[18]
    if kind=='short': q,v=q[:3],v[:3]
    fit=fit_curve(q,v)
    assert not fit['accepted'] and fit['reason']
    assert relative_labels(fit,fit)['values'] is None


def test_linear_ocps_are_not_identifiable_even_with_small_residual():
    q=np.linspace(0,2,200)
    neg=lambda x:.1+.1*x
    pos=lambda x:4.5-.2*x
    v=voltage_curve(q,4,5,.8,.2,neg,pos)
    fit=fit_curve(q,v,ocps=(neg,pos))
    assert not fit['accepted']
    assert 'identif' in fit['reason']


def test_negative_diagnostic_changes_are_reported_not_clipped():
    reference=dict(accepted=True,lithium_inventory_ah=4.,q_ne_ah=4.,q_pe_ah=5.,rmse_v=.01)
    fit=dict(reference,q_ne_ah=4.2)
    result=relative_labels(reference,fit)
    assert result['values'][1]==pytest.approx(-5.)
    assert result['negative_loss']
    assert not result['publication_authorized']
