"""Andrews sine rho."""
from ._loss_families import evaluate

def ASrho(u, c):
    """Loss value.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected.
    """
    return evaluate(u, c, 'AS', 'rho')
