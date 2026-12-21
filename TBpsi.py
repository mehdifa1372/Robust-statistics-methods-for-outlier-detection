"""Tukey bisquare psi."""
from ._loss_families import evaluate

def TBpsi(u, c):
    """Score (first derivative of loss).

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected.
    """
    return evaluate(u, c, 'TB', 'psi')
