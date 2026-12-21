"""Evaluate the Fisher noncentral hypergeometric CDF."""
from ._nchypergeom import distribution


def FNChygecdf(x, M, K, n, odds, accuracy=None):
    """Return the Fisher noncentral hypergeometric CDF."""
    return distribution(M, K, n, odds, "fisher").cdf(x)
