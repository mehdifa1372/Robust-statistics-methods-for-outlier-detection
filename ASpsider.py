"""Andrews sine psider."""
from ._loss_families import evaluate

def ASpsider(u, c):
    """Derivative of the score.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected.
    """
    return evaluate(u, c, 'AS', 'psider')
