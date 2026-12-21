"""Rocke radial wei."""
from ._loss_families import evaluate

def RKwei(u, c, M):
    """Iteratively reweighted least squares weight.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected. u must be nonnegative, c>0 and M>=0.
    """
    return evaluate(u, c, 'RK', 'wei', M)
