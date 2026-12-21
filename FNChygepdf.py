"""Evaluate the Fisher noncentral hypergeometric probability mass."""
from ._nchypergeom import distribution


def FNChygepdf(x, M, K, n, odds, accuracy=None):
    """Return the Fisher noncentral hypergeometric probability mass."""
    return distribution(M, K, n, odds, "fisher").pmf(x)
