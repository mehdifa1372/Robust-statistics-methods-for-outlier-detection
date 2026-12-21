"""Evaluate the hyperbolic tangent score function."""
from ._hyp import evaluate


def HYPpsi(u, cktuning):
    """Return the hyperbolic tangent score."""
    return evaluate(u, cktuning, "psi")
