"""Squared Mahalanobis distances with an explicitly supplied center/scatter."""
import numpy as np
from ._common import matrix,mahalanobis_squared


def mahalFS(Y,MU,SIGMA):
    """Return an n-vector of SQUARED distances; SIGMA must be positive definite."""
    Y=matrix(Y,"Y");p=Y.shape[1]
    mu=np.asarray(MU,dtype=float).reshape(-1);cov=np.asarray(SIGMA,dtype=float)
    if cov.ndim==0 and p==1:cov=cov.reshape(1,1)
    if mu.shape!=(p,) or cov.shape!=(p,p) or not np.isfinite(mu).all() or not np.isfinite(cov).all():
        raise ValueError("MU and SIGMA dimensions must match Y and be finite")
    if not np.allclose(cov,cov.T,rtol=1e-10,atol=1e-14):raise ValueError("SIGMA must be symmetric")
    return mahalanobis_squared(Y,mu,cov)
