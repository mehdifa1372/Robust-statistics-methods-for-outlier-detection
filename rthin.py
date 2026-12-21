"""Apply independent random thinning to observations."""
import numpy as np


def rthin(X, P=None, *, random_state=None):
    """Retain each row of ``X`` independently with its assigned probability.

    ``P`` may be a scalar, one probability per row, or a vectorized callable
    that accepts the rows of ``X``. Returns the retained data and zero-based
    indices into the original input. When omitted, the retention probability
    is ``1 / len(X)``.
    """
    values = np.asarray(X)
    if values.ndim == 0:
        raise ValueError("X must contain one or more observations")
    n = values.shape[0]
    if n == 0:
        raise ValueError("X must contain one or more observations")
    if P is None:
        probabilities = np.full(n, 1 / n)
    elif callable(P):
        probabilities = np.asarray(P(values), dtype=float).reshape(-1)
    else:
        probabilities = np.asarray(P, dtype=float).reshape(-1)
        if probabilities.size == 1:
            probabilities = np.full(n, probabilities.item())
    if probabilities.size != n or not np.isfinite(probabilities).all():
        raise ValueError("P must provide one finite probability per observation")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Retention probabilities must lie in [0, 1]")
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    retain = np.flatnonzero(rng.random(n) < probabilities)
    return values[retain], retain
