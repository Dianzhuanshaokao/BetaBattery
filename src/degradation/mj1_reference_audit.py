"""Read-only re-scoring and inward probes of existing fixed-OCP solutions."""
import numpy as np

from degradation.mj1_dva import voltage_curve


def score_solution(q_ah, voltage_v, solution, ocps):
    q,v=np.asarray(q_ah,float),np.asarray(voltage_v,float)
    if (q.ndim!=1 or v.shape!=q.shape or len(q)<2 or not np.isfinite(q).all()
            or not np.isfinite(v).all() or np.any(np.diff(q)<0) or q[-1]<=q[0]):
        raise ValueError('invalid capacity/voltage curve')
    q=q-q[0]
    unique,inverse=np.unique(q,return_inverse=True)
    averaged=np.bincount(inverse,weights=v)/np.bincount(inverse)
    qfit=np.linspace(0,q[-1],min(400,len(unique)))
    vfit=np.interp(qfit,unique,averaged)
    params=[solution[k] for k in ['q_ne_ah','q_pe_ah','x_full','y_full']]
    raw=voltage_curve(q,*params,*ocps)-v
    fit=voltage_curve(qfit,*params,*ocps)-vfit
    if not np.isfinite(raw).all() or not np.isfinite(fit).all():
        raise ValueError('solution exceeds fixed OCP domain')
    return dict(raw_rmse_v=float(np.sqrt(np.mean(raw**2))),
        fit_axis_rmse_v=float(np.sqrt(np.mean(fit**2))),
        endpoint_residual_v=float(raw[-1]),start_residual_v=float(raw[0]),
        fit_points=len(qfit),raw_points=len(q))


def inward_negative_probe(q_ah, voltage_v, solution, ocps, delta_x):
    """Keep x_full and both PE endpoints fixed; increase x_empty within old domain."""
    new_x=solution['x_empty']+delta_x
    if not np.isfinite(delta_x) or delta_x<=0 or new_x>=solution['x_full']:
        raise ValueError('invalid inward negative probe')
    modified=dict(solution,x_empty=new_x,
                  q_ne_ah=(q_ah[-1]-q_ah[0])/(solution['x_full']-new_x))
    return dict(delta_x=delta_x,x_empty=new_x,q_ne_ah=float(modified['q_ne_ah']),
                scores=score_solution(q_ah,voltage_v,modified,ocps))
