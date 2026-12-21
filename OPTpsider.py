"""optimal bounded polynomial psider."""
from ._loss_families import evaluate

def OPTpsider(u, c):
    """Derivative of the score.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected. Preserves FSDA rounded polynomial coefficients, including small discontinuities at joins.
    """
    return evaluate(u, c, 'OPT', 'psider')
