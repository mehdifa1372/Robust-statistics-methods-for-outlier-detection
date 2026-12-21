"""Hampel wei."""
from ._loss_families import evaluate

def HAwei(u, ctuning):
    """Iteratively reweighted least squares weight.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected. ctuning is a positive multiplier of [2,4,8], or [multiplier,a,b,c] with 0<a<=b<c.
    """
    return evaluate(u, ctuning, 'HA', 'wei')
