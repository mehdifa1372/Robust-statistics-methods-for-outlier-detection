"""Tukey bisquare psider."""
from ._loss_families import evaluate

def TBpsider(u, c):
    """Derivative of the score.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected.
    """
    return evaluate(u, c, 'TB', 'psider')
