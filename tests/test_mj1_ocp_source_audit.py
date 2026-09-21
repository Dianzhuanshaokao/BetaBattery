import numpy as np
import pytest

from data_ingestion.mj1_ocp_source_audit import compare_ocp_points,parse_curve


def test_duplicates_and_source_order_are_preserved():
    a=parse_curve(b'0.3 4.0\n0.3 4.1\n0.2 4.2\n')
    np.testing.assert_array_equal(a[:,0],[.3,.3,.2])


@pytest.mark.parametrize('raw',[b'0.1 2 3\n0.2 3 4\n',b'0.1 nan\n0.2 3\n'])
def test_bad_shape_and_nonfinite_rejected(raw):
    with pytest.raises(ValueError):parse_curve(raw)


def test_comparison_never_evaluates_outside_declared_domain():
    points=np.array([[0.,4.],[.2,3.8],[.4,3.6],[1.,3.]])
    def local(x):
        assert (x>=.2).all() and (x<=.4).all()
        return 4.-x+.01
    result=compare_ocp_points(points,local,(.2,.4))
    assert result['compared_points']==2
    assert result['excluded_points']==2
    assert result['rmse_v']==pytest.approx(.01)
    assert result['mean_local_minus_source_v']==pytest.approx(.01)
    assert result['coordinate_mapping']=='identity_assumption_no_refit'


def test_no_overlap_does_not_fake_a_zero_error():
    result=compare_ocp_points(np.array([[0.,4.],[.1,3.9]]),lambda x:4.-x,(.2,.4))
    assert result['compared_points']==0
    assert result['rmse_v'] is None
