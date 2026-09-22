"""Source-curve comparison only: no rescaling, fit, extrapolation or replacement."""
import io
import numpy as np


def parse_curve(raw):
    points=np.loadtxt(io.BytesIO(raw),ndmin=2)
    if points.shape[1]!=2 or len(points)<2 or not np.isfinite(points).all():
        raise ValueError('expected finite two-column source curve')
    return points


def compare_ocp_points(points, local_ocp, domain):
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=2 or not np.isfinite(points).all():
        raise ValueError('invalid source curve')
    x,y=points.T
    selected=(x>=domain[0])&(x<=domain[1])
    result=dict(source_points=len(x),compared_points=int(selected.sum()),
        excluded_points=int((~selected).sum()),source_x_range=[float(x.min()),float(x.max())],
        source_voltage_range_v=[float(y.min()),float(y.max())],local_domain=list(domain),
        coordinate_mapping='identity_assumption_no_refit',rmse_v=None,
        mean_local_minus_source_v=None,max_abs_error_v=None)
    if selected.any():
        error=np.asarray(local_ocp(x[selected]),float)-y[selected]
        if error.shape!=y[selected].shape or not np.isfinite(error).all():
            raise ValueError('local OCP returned invalid values')
        result.update(rmse_v=float(np.sqrt(np.mean(error**2))),
            mean_local_minus_source_v=float(error.mean()),max_abs_error_v=float(np.max(np.abs(error))))
    return result
