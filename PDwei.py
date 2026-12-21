"""power divergence wei."""
from ._loss_families import evaluate

def PDwei(u, alpha):
    """Iteratively reweighted least squares weight.

    Accepts scalars or arrays; preserves input shape. NaN inputs are rejected. FSDA normalization omits alpha: exp(-alpha*u**2/2); weight(0)=1.
    """
    return evaluate(u, alpha, 'PD', 'wei')
