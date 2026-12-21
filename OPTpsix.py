"""optimal bounded polynomial psix."""
from ._loss_families import evaluate

def OPTpsix(u, c):
    """Score multiplied by its argument.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected. Preserves FSDA rounded polynomial coefficients, including small discontinuities at joins.
    """
    return evaluate(u, c, 'OPT', 'psix')
