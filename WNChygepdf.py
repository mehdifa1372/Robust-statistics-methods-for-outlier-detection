"""Evaluate the Wallenius noncentral hypergeometric probability mass."""
from ._nchypergeom import distribution


def WNChygepdf(x, M, K, n, odds, accuracy=None):
    """Return the Wallenius noncentral hypergeometric probability mass."""
    return distribution(M, K, n, odds, "wallenius").pmf(x)
