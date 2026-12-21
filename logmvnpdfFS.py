"""Stable multivariate normal log density."""
import numpy as np
from .mahalFS import mahalFS


def logmvnpdfFS(X,Mu,Sigma):
    """Return one log density per observation (rows of X).

    The result contains one log density for each row of ``X``.
    """
    d2=mahalFS(X,Mu,Sigma)
    cov=np.atleast_2d(np.asarray(Sigma,dtype=float))
    return -.5*(cov.shape[0]*np.log(2*np.pi)+np.linalg.slogdet(cov)[1]+d2)
