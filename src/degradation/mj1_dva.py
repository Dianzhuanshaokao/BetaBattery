"""Independent fixed-OCP voltage/DVA diagnostics; never reads or writes SBI.

Effective electrode capacities and alignment are diagnostic coordinates, not
SBI eps_s/theta. Numerical convergence is NOT permission to publish a label.
"""
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

DOMAIN_N = (.002, .873)
DOMAIN_P = (.193, .955)


@lru_cache(maxsize=1)
def mj1_ocps():
    import pybamm
    from configs.cell_specs.lg_mj1_spec import anode_ocp_mj1, cathode_ocp_mj1
    functions = []
    for function, domain in [(anode_ocp_mj1, DOMAIN_N), (cathode_ocp_mj1, DOMAIN_P)]:
        grid = np.linspace(*domain, 10001)
        values = function(pybamm.Vector(grid)).evaluate().ravel()
        functions.append(PchipInterpolator(grid, values, extrapolate=False))
    return tuple(functions)


def voltage_curve(q, q_ne, q_pe, x_full, y_full, negative, positive):
    q = np.asarray(q, dtype=float)
    return positive(y_full+q/q_pe)-negative(x_full-q/q_ne)


def _coordinates(p, span, domains=None):
    (nlo, nhi), (plo, phi) = domains if domains is not None else (DOMAIN_N, DOMAIN_P)
    x_empty = nlo+(nhi-nlo)*p[0]
    x_full = x_empty+(nhi-x_empty)*p[1]
    y_full = plo+(phi-plo)*p[2]
    y_empty = y_full+(phi-y_full)*p[3]
    qn, qp = span/(x_full-x_empty), span/(y_empty-y_full)
    return qn, qp, x_full, y_full


def fit_curve(q_ah, voltage_v, *, ocps=None, min_points=20, resample=True, domains=None):
    """Bounded multi-start fit. Reports all local solutions, without error gates."""
    failed = lambda reason: dict(accepted=False, reason=reason, publication_authorized=False)
    if domains is not None:
        if ocps is None:
            raise ValueError('custom domains require explicit OCP functions')
        d = np.asarray(domains, float)
        if d.shape != (2,2) or not np.isfinite(d).all() or np.any(d[:,0] >= d[:,1]) or np.any(d < 0) or np.any(d > 1):
            raise ValueError('invalid lithiation domains')
    q, v = np.asarray(q_ah, float), np.asarray(voltage_v, float)
    if min_points < 8:
        raise ValueError('four-parameter diagnostic trial requires at least eight measured points')
    if q.ndim != 1 or v.shape != q.shape or len(q) < min_points:
        return failed('insufficient_curve_points')
    if not np.isfinite(q).all() or not np.isfinite(v).all():
        return failed('nonfinite_curve')
    if np.any(np.diff(q) < 0) or q[-1] <= q[0]:
        return failed('capacity_counter_reset_or_empty_span')
    q = q-q[0]
    unique, inverse = np.unique(q, return_inverse=True)
    if len(unique) < min_points:
        return failed('insufficient_unique_capacity_points')
    averaged = np.bincount(inverse, weights=v)/np.bincount(inverse)
    qfit = np.linspace(0, q[-1], min(400, len(unique))) if resample else unique
    vfit = np.interp(qfit, unique, averaged) if resample else averaged
    negative, positive = ocps if ocps is not None else mj1_ocps()
    def residual(p):
        return voltage_curve(qfit, *_coordinates(p, q[-1], domains), negative, positive)-vfit
    solutions = []
    for a, b, c in product((.008, .08), (.75, .97), (.008, .15)):
        initial = np.array([a, b, c, .93])
        result = least_squares(residual, initial, jac='3-point', bounds=(np.full(4,1e-6), np.full(4,1-1e-6)),
                               max_nfev=1500, xtol=1e-10, ftol=1e-10, gtol=1e-10)
        if not result.success or not np.isfinite(result.x).all():
            continue
        qn, qp, xn, yp = _coordinates(result.x, q[-1], domains)
        error = voltage_curve(q, qn, qp, xn, yp, negative, positive)-v
        singular = np.linalg.svd(result.jac, compute_uv=False)
        rank = int(np.sum(singular > singular[0]*1e-7)) if singular[0] else 0
        solutions.append(dict(q_ne_ah=float(qn), q_pe_ah=float(qp),
            lithium_inventory_ah=float(qn*xn+qp*yp), x_full=float(xn), y_full=float(yp),
            x_empty=float(xn-q[-1]/qn), y_empty=float(yp+q[-1]/qp),
            rmse_v=float(np.sqrt(np.mean(error**2))), max_abs_error_v=float(np.max(np.abs(error))),
            jacobian_rank=rank, jacobian_condition=float(singular[0]/singular[-1]) if singular[-1] > 0 else None,
            bound_distance=float(min(result.x.min(),1-result.x.max()))))
    if not solutions:
        return failed('optimizer_did_not_converge')
    solutions.sort(key=lambda x:x['rmse_v'])
    best = solutions[0]
    return dict(accepted=best['jacobian_rank']==4,
        reason='' if best['jacobian_rank']==4 else 'locally_unidentifiable',
        publication_authorized=False, **best, solutions=solutions,
        point_count=len(q), fit_point_count=len(qfit), capacity_span_ah=float(q[-1]))


def relative_labels(reference, fit):
    """Signed diagnostic changes. Failure never becomes a fabricated zero."""
    if not reference.get('accepted') or not fit.get('accepted'):
        return dict(accepted=False, values=None, reason='invalid_reference_or_fit', publication_authorized=False)
    keys = ['lithium_inventory_ah','q_ne_ah','q_pe_ah']
    base = np.array([reference[k] for k in keys],float)
    current = np.array([fit[k] for k in keys],float)
    if not np.isfinite(base).all() or (base<=0).any() or not np.isfinite(current).all():
        return dict(accepted=False, values=None, reason='invalid_capacities', publication_authorized=False)
    values = 100*(1-current/base)
    # Sensitivity windows are reported, not silently made release thresholds.
    spreads = {}
    for delta in (.0001,.001,.005):
        refs = [s for s in reference.get('solutions',[reference]) if s['rmse_v'] <= reference['rmse_v']+delta]
        fits = [s for s in fit.get('solutions',[fit]) if s['rmse_v'] <= fit['rmse_v']+delta]
        ensemble = np.array([100*(1-np.array([b[k] for k in keys])/np.array([a[k] for k in keys]))
                             for a in refs for b in fits])
        spreads[str(delta)] = np.ptp(ensemble,axis=0).tolist()
    return dict(accepted=True, values=values.tolist(), negative_loss=bool((values < -1e-6).any()),
                spread_pp_by_rmse_window_v=spreads, publication_authorized=False)
