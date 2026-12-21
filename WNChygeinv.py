"""Evaluate Wallenius noncentral hypergeometric quantiles."""
from ._nchypergeom import distribution


def WNChygeinv(p, M, K, n, odds, accuracy=None):
    """Return the smallest integer quantile whose cumulative probability reaches ``p``."""
    return distribution(M, K, n, odds, "wallenius").ppf(p)
