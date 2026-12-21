"""Gervini-Yohai adaptive univariate outlier filter."""
import numpy as np
from scipy.stats import chi2
from ._univariate import vector
from ._common import probability,integer


def GYfilt(x,*,alpha=.95,centering=True,iterating=True,niter=10):
    """Return a boolean keep mask (True=inlier), following FSDA's GY filter.

    Squared median/MAD-standardized residuals are compared with chi-square(1).
    Iteration removes flagged values without recomputing the initial scale.
    The estimated tail count uses positive rounding.
    Nonfinite input is rejected. Constant data are retained; a zero MAD with
    nonconstant observations is degenerate and raises ValueError.
    """
    x=vector(x);alpha=probability(alpha,"alpha");niter=integer(niter,"niter")
    scale=1.4826*np.median(np.abs(x-np.median(x)))
    if scale==0:
        if np.all(x==x[0]):return np.ones(len(x),dtype=bool)
        raise ValueError("GYfilt cannot standardize nonconstant data with zero MAD")
    mu=np.median(x) if centering else 0.
    values=((x-mu)/scale)**2
    active=np.arange(len(x))
    for _ in range(niter if iterating else 1):
        order=np.argsort(values[active],kind="stable");v=values[active][order];n=len(v)
        below=np.flatnonzero(v<chi2.ppf(alpha,1))
        if below.size==0:break
        start=below[-1]
        discrepancy=chi2.cdf(v[start:],1)-np.arange(start,n)/n
        number=int(np.floor(max(0.,float(discrepancy.max()))*n+.5))
        if number==0:break
        active=active[order[:n-number]]
        if active.size==0:break
    keep=np.zeros(len(x),dtype=bool);keep[active]=True
    return keep
