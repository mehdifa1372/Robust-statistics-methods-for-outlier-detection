"""Evaluate the inverse-gamma probability density."""
from ._inverse_gamma import evaluate


def inversegampdf(x, a, b, nocheck=False):
    """Return the inverse-gamma density with shape ``a`` and scale ``b``."""
    return evaluate(x, a, b, "pdf")
