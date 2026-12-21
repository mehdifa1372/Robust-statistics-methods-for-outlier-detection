"""Evaluate hyperbolic tangent iteratively reweighted least squares weights."""
from ._hyp import evaluate


def HYPwei(u, cktuning):
    """Return the hyperbolic tangent weight function."""
    return evaluate(u, cktuning, "wei")
