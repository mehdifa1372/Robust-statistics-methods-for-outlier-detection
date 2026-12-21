"""Huber rho."""
from ._loss_families import evaluate

def HUrho(u, c):
    """Loss value.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected.
    """
    return evaluate(u, c, 'HU', 'rho')
