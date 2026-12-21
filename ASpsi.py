"""Andrews sine psi."""
from ._loss_families import evaluate

def ASpsi(u, c):
    """Score (first derivative of loss).

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected.
    """
    return evaluate(u, c, 'AS', 'psi')
