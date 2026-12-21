"""Evaluate the Tweedie probability density or point mass."""

from ._tweedie import pdf


def twdpdf(x, alpha, theta, delta):
    """Return the Tweedie density at ``x``.

    For negative ``alpha``, the value at zero is the probability mass at zero.
    The degenerate point-mass cases ``alpha=0`` and ``alpha=1`` have no
    ordinary density and raise ``ValueError``.
    """
    return pdf(x, alpha, theta, delta)
