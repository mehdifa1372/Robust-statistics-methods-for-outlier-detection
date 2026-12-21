"""Evaluate the hyperbolic tangent loss function."""
from ._hyp import evaluate


def HYPrho(u, cktuning):
    """Return hyperbolic tangent loss values."""
    return evaluate(u, cktuning, "rho")
