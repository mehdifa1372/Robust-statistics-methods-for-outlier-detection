"""Andrews sine wei."""
from ._loss_families import evaluate

def ASwei(u, c):
    """Iteratively reweighted least squares weight.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected. FSDA normalization is sin(u/c)/(u/c), with the removable singularity set to 1 at zero.
    """
    return evaluate(u, c, 'AS', 'wei')
