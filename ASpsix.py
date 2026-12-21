"""Andrews sine psix."""
from ._loss_families import evaluate

def ASpsix(u, c):
    """Score multiplied by its argument.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected. Preserves upstream (u/c)*sin(u/c), which is u*ASpsi(u,c)/c.
    """
    return evaluate(u, c, 'AS', 'psix')
