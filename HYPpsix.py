"""Evaluate the hyperbolic tangent score multiplied by its argument."""
from ._hyp import evaluate


def HYPpsix(u, cktuning):
    """Return score times residual."""
    return evaluate(u, cktuning, "psix")
