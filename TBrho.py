"""Tukey bisquare rho."""
from ._loss_families import evaluate

def TBrho(u, c):
    """Loss value.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected.
    """
    return evaluate(u, c, 'TB', 'rho')
