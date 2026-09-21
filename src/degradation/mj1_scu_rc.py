"""Single-RC diagnostic trial, charge-positive current; not SBI parameters."""
import numpy as np
from scipy.optimize import least_squares


def polarization_voltage(time_s, current_a, r1_ohm, tau_s):
    """ZOH current propagation with initially zero polarization (trial assumption)."""
    t,i=np.asarray(time_s,float),np.asarray(current_a,float)
    if (t.ndim!=1 or i.shape!=t.shape or not len(t) or
            not np.isfinite(t).all() or not np.isfinite(i).all() or np.any(np.diff(t)<0)):
        raise ValueError('invalid time/current arrays')
    if not np.isfinite([r1_ohm,tau_s]).all() or r1_ohm<0 or tau_s<=0:
        raise ValueError('invalid RC parameters')
    z=np.zeros(len(t))
    for k,dt in enumerate(np.diff(t),start=1):
        decay=np.exp(-dt/tau_s)
        z[k]=decay*z[k-1]+r1_ohm*i[k-1]*(1-decay)
    return z


def fit_pulse_relaxation(time_since_pulse_end_s, voltage_v, *, pulse_current_a,
                         pulse_duration_s, pulse_end_voltage_v):
    """Fit post-pulse rest U+A exp(-t/tau), assuming near-zero initial polarization.

    R0 uses the end-of-pulse current removal after correcting fitted relaxation.
    R1 uses the constant-current pulse response. Rank is numerical, not a release gate.
    """
    fail=lambda reason:dict(numerically_identifiable=False,reason=reason,publication_authorized=False)
    t,v=np.asarray(time_since_pulse_end_s,float),np.asarray(voltage_v,float)
    if (t.ndim!=1 or v.shape!=t.shape or len(t)<8 or not np.isfinite(t).all()
            or not np.isfinite(v).all() or np.any(np.diff(t)<=0) or t[0]<0):
        return fail('invalid_rest_trace')
    if (not np.isfinite([pulse_current_a,pulse_duration_s,pulse_end_voltage_v]).all()
            or pulse_current_a==0 or pulse_duration_s<=0):
        return fail('invalid_pulse')
    if np.ptp(v)==0:
        return fail('flat_rest')
    sign=np.sign(pulse_current_a)
    def residual(p):
        return p[0]+sign*p[1]*np.exp(-t/p[2])-v
    initial=[v[-1],max(abs(v[0]-v[-1]),np.finfo(float).eps),max(np.median(t),1.)]
    fit=least_squares(residual,initial,bounds=([-np.inf,0,np.finfo(float).eps],[np.inf,np.inf,np.inf]),
                      jac='3-point',max_nfev=2000,xtol=1e-10,ftol=1e-10,gtol=1e-10)
    u,amp,tau=fit.x; signed_amp=sign*amp
    r0=(u+signed_amp-pulse_end_voltage_v)/(-pulse_current_a)
    r1=signed_amp/(pulse_current_a*(-np.expm1(-pulse_duration_s/tau)))
    singular=np.linalg.svd(fit.jac,compute_uv=False)
    rank=int(np.sum(singular>singular[0]*1e-7))
    return dict(numerically_identifiable=bool(fit.success and rank==3 and r0>0 and r1>0),
        reason='' if fit.success and rank==3 and r0>0 and r1>0 else 'rank_sign_or_convergence',
        r0_ohm=float(r0),r1_ohm=float(r1),tau_s=float(tau),rest_ocv_v=float(u),
        relaxation_amplitude_v=float(signed_amp),rmse_v=float(np.sqrt(np.mean(residual(fit.x)**2))),
        jacobian_rank=rank,point_count=len(t),publication_authorized=False)
