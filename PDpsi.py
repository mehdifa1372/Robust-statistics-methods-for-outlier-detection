"""power divergence psi."""
from ._loss_families import evaluate

def PDpsi(u, alpha):
    """Score (first derivative of loss).

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected.
    """
    return evaluate(u, alpha, 'PD', 'psi')
