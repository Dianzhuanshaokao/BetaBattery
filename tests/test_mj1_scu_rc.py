import numpy as np
import pytest

from degradation.mj1_scu_rc import polarization_voltage, fit_pulse_relaxation


def test_discharge_sign_and_irregular_time_propagation():
    t=np.array([0.,1.,10.,30.]);i=np.full(4,-3.5)
    z=polarization_voltage(t,i,.04,20.)
    np.testing.assert_allclose(z,-3.5*.04*(1-np.exp(-t/20.)))
    v=4.+i*.02+z
    np.testing.assert_allclose(v-i*.02-z,4.)


def test_rest_decay_retains_memory():
    t=np.array([0.,30.,60.]);i=np.array([-3.5,0.,0.])
    z=polarization_voltage(t,i,.04,20.)
    assert z[1]<0
    assert z[2]==pytest.approx(z[1]*np.exp(-30/20))


def test_known_pulse_and_relaxation_recover_r0_r1_tau():
    current=-3.5;duration=30.;r0=.02;r1=.04;tau=25.;u=3.8
    z=current*r1*(1-np.exp(-duration/tau))
    t=np.linspace(.002,300,301)
    v=u+z*np.exp(-t/tau)
    fit=fit_pulse_relaxation(t,v,pulse_current_a=current,pulse_duration_s=duration,
                             pulse_end_voltage_v=u+current*r0+z)
    assert fit['numerically_identifiable']
    assert fit['r0_ohm']==pytest.approx(r0,rel=1e-4)
    assert fit['r1_ohm']==pytest.approx(r1,rel=1e-4)
    assert fit['tau_s']==pytest.approx(tau,rel=1e-4)
    assert fit['publication_authorized'] is False


def test_flat_rest_cannot_identify_a_time_constant():
    fit=fit_pulse_relaxation(np.linspace(0,300,301),np.full(301,4.),
        pulse_current_a=-3.5,pulse_duration_s=30.,pulse_end_voltage_v=3.93)
    assert not fit['numerically_identifiable']


def test_nonmonotonic_time_is_rejected():
    with pytest.raises(ValueError,match='time'):
        polarization_voltage([0.,2.,1.],[-1.,-1.,-1.],.04,20.)
