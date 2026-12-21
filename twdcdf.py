"""Evaluate the Tweedie cumulative distribution function."""

from ._tweedie import cdf


def twdcdf(x, alpha, theta, delta):
    """Return Tweedie cumulative probabilities at ``x``.

    The CDF includes the atom at zero for negative ``alpha`` and is a step
    function at ``delta`` for the degenerate cases ``alpha=0`` and ``alpha=1``.
    """
    return cdf(x, alpha, theta, delta)
