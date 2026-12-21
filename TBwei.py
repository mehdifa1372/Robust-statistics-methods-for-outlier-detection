"""Tukey bisquare wei."""
from ._loss_families import evaluate

def TBwei(u, c):
    """Iteratively reweighted least squares weight.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected.
    """
    return evaluate(u, c, 'TB', 'wei')
