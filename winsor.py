"""Winsorize to retained observed values using FSDA percentile rules."""
import numpy as np


def winsor(X,p,dim=None):
    """Replace tails with nearest retained observed values, not percentiles.

    p=[lower,upper] is in percent, e.g. [5,95]. dim is a ZERO-BASED axis;
    default is the first nonsingleton axis. Percentiles use type-5
    interpolation. NaNs remain NaN and are omitted in percentile calculation.
    Arrays may have any number of dimensions. If the interval
    contains no observed value, raise ValueError rather than swap the tails.
    """
    X=np.asarray(X,dtype=float);p=np.asarray(p,dtype=float)
    if not X.size or X.ndim==0:raise ValueError('X must be a nonempty array')
    if p.shape!=(2,) or not np.isfinite(p).all() or not 0<=p[0]<=p[1]<=100:raise ValueError('p must contain ordered percentiles in [0,100]')
    if np.isinf(X).any():raise ValueError('Infinite values are not supported')
    if dim is None:dim=next((j for j,n in enumerate(X.shape) if n>1),0)
    if not isinstance(dim,(int,np.integer)) or not -X.ndim<=dim<X.ndim:raise ValueError('Invalid zero-based axis')
    def core(x):
        valid=x[~np.isnan(x)]
        if not len(valid):return x.copy()
        ordered=np.sort(valid);r=np.arange(1,len(valid)+1)-.5
        low,high=np.interp(p/100*len(valid),r,ordered)
        retained=ordered[(ordered>=low)&(ordered<=high)]
        if not len(retained):raise ValueError('Percentile interval contains no observed value')
        return np.clip(x,retained[0],retained[-1])
    return np.apply_along_axis(core,dim,X)
