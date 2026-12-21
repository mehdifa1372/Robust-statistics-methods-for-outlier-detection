"""Evaluate Fisher noncentral hypergeometric quantiles."""
from ._nchypergeom import distribution


def FNChygeinv(p, M, K, n, odds, accuracy=None):
    """Return the smallest integer quantile reaching probability p."""
    return distribution(M, K, n, odds, "fisher").ppf(p)
