"""Rocke radial rho."""
from ._loss_families import evaluate

def RKrho(u, c, M):
    """Loss value.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected. u must be nonnegative, c>0 and M>=0.
    """
    return evaluate(u, c, 'RK', 'rho', M)
