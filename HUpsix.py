"""Huber psix."""
from ._loss_families import evaluate

def HUpsix(u, c):
    """Score multiplied by its argument.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected.
    """
    return evaluate(u, c, 'HU', 'psix')
