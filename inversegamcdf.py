"""Evaluate the inverse-gamma cumulative distribution function."""
from ._inverse_gamma import evaluate


def inversegamcdf(x, a, b, nocheck=False):
    """Return the inverse-gamma CDF with shape ``a`` and scale ``b``."""
    return evaluate(x, a, b, "cdf")
