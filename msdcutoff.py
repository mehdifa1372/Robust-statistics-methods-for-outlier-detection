"""Compute a reference cutoff for squared Mahalanobis distances."""
import numpy as np
from scipy.stats import chi2, beta


def msdcutoff(conflev=.975, v=None, nu=None):
    """Return the normal or Student-t squared Mahalanobis distance cutoff.

    For the normal model, the cutoff is a chi-square quantile with ``v``
    degrees of freedom. For the heavy-tailed model, it uses the scaled-beta
    cutoff specified by FSDA.
    """
    conflev = float(conflev)
    if v is None or isinstance(v, bool) or int(v) != v or v < 1:
        raise ValueError("v must be a positive integer")
    if not 0 < conflev < 1:
        raise ValueError("conflev must lie strictly between 0 and 1")
    if nu is None or nu == 0:
        return float(chi2.ppf(conflev, int(v)))
    nu = float(nu)
    if not np.isfinite(nu) or nu <= 0:
        raise ValueError("nu must be a finite positive value")
    quantile = beta.ppf(conflev, int(v) / 2, nu / 2)
    return float((1 / (1 - quantile) - 1) * (nu - 2))
