"""Rocke radial psix."""
from ._loss_families import evaluate

def RKpsix(u, c, M):
    """Score multiplied by its argument.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected. u must be nonnegative, c>0 and M>=0.
    """
    return evaluate(u, c, 'RK', 'psix', M)
