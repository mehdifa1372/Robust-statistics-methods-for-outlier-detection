"""optimal bounded polynomial wei."""
from ._loss_families import evaluate

def OPTwei(u, c):
    """Iteratively reweighted least squares weight.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected. Preserves FSDA rounded polynomial coefficients, including small discontinuities at joins.
    """
    return evaluate(u, c, 'OPT', 'wei')
