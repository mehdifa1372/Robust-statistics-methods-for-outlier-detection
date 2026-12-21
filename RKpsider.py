"""Rocke radial psider."""
from ._loss_families import evaluate

def RKpsider(u, c, M):
    """Derivative of the score.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected. u must be nonnegative, c>0 and M>=0.
    """
    return evaluate(u, c, 'RK', 'psider', M)
