"""Likelihood-optimal joint eigenvalue restriction."""
import numpy as np


def restreigen(eigenvalues,niini,restr):
    """Minimize sum_j n_j sum_l(log(e_lj)+d_lj/e_lj), max(e)/min(e)<=restr.

    eigenvalues has shape (dimensions,groups), matching FSDA's orientation.
    niini contains nonnegative group sizes/weights. Uses all clipping
    breakpoints and their analytic stationary points, not an elementwise ratio
    adjustment. Empty groups do not contribute and get a mean active value.
    All-zero active eigenvalues return zeros (a degenerate, not SPD, result).
    """
    d=np.asarray(eigenvalues,dtype=float);sizes=np.asarray(niini,dtype=float).reshape(-1)
    if d.ndim!=2 or not d.size or sizes.shape!=(d.shape[1],):raise ValueError("Expected eigenvalues (p,k) and niini (k,)")
    if not np.isfinite(d).all() or np.any(d<0) or not np.isfinite(sizes).all() or np.any(sizes<0) or sizes.sum()<=0:
        raise ValueError("Eigenvalues and group sizes must be finite/nonnegative with positive total size")
    restr=float(restr)
    if np.isnan(restr) or restr<1:raise ValueError("restr must be >=1")
    active=sizes>0;values=d[:,active];w=np.broadcast_to(sizes[active],values.shape)
    if values.max()==0:return np.zeros_like(d)
    if np.isinf(restr) or (values.min()>0 and values.max()/values.min()<=restr):
        answer=d.copy();answer[:,~active]=values.mean();return answer
    # Each interval has fixed sets below m and above restr*m.
    boundaries=np.unique(np.r_[0.,values.ravel()/restr,values.ravel()])
    candidates=list(boundaries[boundaries>0])
    ends=np.r_[boundaries,values.max()*2]
    for lo,hi in zip(ends[:-1],ends[1:]):
        midpoint=(lo+hi)/2;low=values<midpoint;high=values>restr*midpoint
        denominator=np.sum(w*(low|high))
        if denominator:
            stationary=np.sum(w*(np.where(low,values,0)+np.where(high,values/restr,0)))/denominator
            if stationary>0 and lo<=stationary<=hi:candidates.append(stationary)
    best=None
    for m in candidates:
        clipped=np.clip(values,m,restr*m)
        objective=float(np.sum(w*(np.log(clipped)+values/clipped)))
        if best is None or objective<best[0]:best=(objective,m)
    if best is None:raise ValueError("Could not determine a positive eigenvalue restriction")
    answer=np.clip(d,best[1],restr*best[1]);answer[:,~active]=np.clip(values.mean(),best[1],restr*best[1])
    return answer
