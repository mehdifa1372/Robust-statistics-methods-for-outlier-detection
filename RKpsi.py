"""Rocke radial psi."""
from ._loss_families import evaluate

def RKpsi(u, c, M):
    """Score (first derivative of loss).

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected. u must be nonnegative, c>0 and M>=0.
    """
    return evaluate(u, c, 'RK', 'psi', M)
