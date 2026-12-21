"""Evaluate the derivative of the hyperbolic tangent score."""
from ._hyp import evaluate


def HYPpsider(u, cktuning):
    """Return the derivative of the hyperbolic tangent score."""
    return evaluate(u, cktuning, "psider")
