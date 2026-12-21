"""power divergence psider."""
from ._loss_families import evaluate

def PDpsider(u, alpha):
    """Derivative of the score.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected.
    """
    return evaluate(u, alpha, 'PD', 'psider')
