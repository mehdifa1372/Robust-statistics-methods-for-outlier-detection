"""optimal bounded polynomial psi."""
from ._loss_families import evaluate

def OPTpsi(u, c):
    """Score (first derivative of loss).

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected. Preserves FSDA rounded polynomial coefficients, including small discontinuities at joins.
    """
    return evaluate(u, c, 'OPT', 'psi')
