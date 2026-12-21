"""power divergence rho."""
from ._loss_families import evaluate

def PDrho(u, alpha):
    """Loss value.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected.
    """
    return evaluate(u, alpha, 'PD', 'rho')
