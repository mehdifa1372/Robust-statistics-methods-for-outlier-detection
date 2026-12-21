"""Evaluate quantiles of a censored normal distribution."""
import numpy as np
from ._tobit import ppf


def tobitinv(p, mu=0, sigma=1, left=0, right=np.inf):
    """Return censored normal quantiles for probabilities in ``[0, 1]``."""
    return ppf(p, mu, sigma, left, right)
