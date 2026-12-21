"""Evaluate the Wallenius noncentral hypergeometric CDF."""
from ._nchypergeom import distribution


def WNChygecdf(x, M, K, n, odds, accuracy=None):
    """Return the Wallenius noncentral hypergeometric CDF."""
    return distribution(M, K, n, odds, "wallenius").cdf(x)
