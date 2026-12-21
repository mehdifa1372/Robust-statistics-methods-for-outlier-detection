"""Evaluate the CDF of a censored normal random variable."""
import numpy as np
from ._tobit import cdf


def tobitcdf(x, mu=0, sigma=1, left=0, right=np.inf):
    """Return the CDF after censoring normal values at ``left`` and ``right``."""
    return cdf(x, mu, sigma, left, right)
