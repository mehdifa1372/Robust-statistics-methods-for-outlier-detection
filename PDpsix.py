"""power divergence psix."""
from ._loss_families import evaluate

def PDpsix(u, alpha):
    """Score multiplied by its argument.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected.
    """
    return evaluate(u, alpha, 'PD', 'psix')
