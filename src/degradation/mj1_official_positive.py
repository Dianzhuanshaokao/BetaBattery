"""Opt-in diagnostic positive OCP; never replaces SBI/P2D shared functions."""
import hashlib
from zipfile import ZipFile

import numpy as np
from scipy.interpolate import PchipInterpolator

from data_ingestion.mj1_ocp_source_audit import parse_curve

SOURCE_SHA256='f76d875f2ff4afa6aa67b868f5764bd143683125961bf48d7989dc5d7c9a23ab'
MEMBER='Fig2/Fig2b_Data1.txt'


def source_interpolator(points, *, duplicate_policy):
    points=np.asarray(points,float)
    if (points.ndim!=2 or points.shape[1]!=2 or len(points)<2 or
            not np.isfinite(points).all() or np.any(np.diff(points[:,0])<0)):
        raise ValueError('expected finite source points in increasing coordinate order')
    x,inverse,count=np.unique(points[:,0],return_inverse=True,return_counts=True)
    if len(x)<2:raise ValueError('insufficient unique source coordinates')
    if duplicate_policy=='mean':y=np.bincount(inverse,weights=points[:,1])/count
    elif duplicate_policy=='last':y=points[np.cumsum(count)-1,1]
    else:raise ValueError('unknown duplicate policy')
    lo=np.full(len(x),np.inf);hi=np.full(len(x),-np.inf)
    np.minimum.at(lo,inverse,points[:,1]);np.maximum.at(hi,inverse,points[:,1])
    meta=dict(domain=[float(x[0]),float(x[-1])],duplicate_policy=duplicate_policy,
        source_points=len(points),unique_points=len(x),duplicate_groups=int((count>1).sum()),
        max_duplicate_voltage_spread_v=float((hi-lo).max()),interpolation='PCHIP_no_extrapolation')
    return PchipInterpolator(x,y,extrapolate=False),meta


def load_official_positive(archive, *, duplicate_policy='mean'):
    sha=hashlib.sha256(archive.read_bytes()).hexdigest()
    if sha!=SOURCE_SHA256:raise ValueError('unverified official OCP archive')
    with ZipFile(archive) as z:raw=z.read(MEMBER)
    positive,meta=source_interpolator(parse_curve(raw),duplicate_policy=duplicate_policy)
    meta.update(archive_sha256=sha,member=MEMBER,member_sha256=hashlib.sha256(raw).hexdigest(),
                direction='positive_delithiation',scope='diagnostic_trial_only',publication_authorized=False)
    return positive,meta
