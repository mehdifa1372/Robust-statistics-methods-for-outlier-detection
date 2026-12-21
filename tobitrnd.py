"""Generate random values from a censored normal distribution."""
import numpy as np


def tobitrnd(mu=0, sigma=1, left=0, right=np.inf, mm=None, nn=None, oo=None, *, size=None, random_state=None):
    """Draw normal values and clamp them to the supplied censoring limits.

    Pass ``size`` or the ``mm, nn, oo`` dimensions to request an output shape.
    A seed or NumPy generator may be supplied.
    """
    mu, sigma, left, right = np.broadcast_arrays(
        np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float),
        np.asarray(left, dtype=float), np.asarray(right, dtype=float))
    if (not np.all(np.isfinite(mu)) or not np.all(np.isfinite(sigma))
            or np.any(sigma <= 0) or np.any(left >= right)):
        raise ValueError("mu and sigma must be finite, sigma positive, and left < right")
    dims = [x for x in (mm, nn, oo) if x is not None]
    if dims:
        if size is not None:
            raise ValueError("Use size or mm/nn/oo, not both")
        if any(isinstance(d, (bool, np.bool_)) or int(d) != d or d < 0 for d in dims):
            raise ValueError("output dimensions must be nonnegative integers")
        size = tuple(int(d) for d in dims)
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    sample = rng.normal(mu, sigma, size=size)
    return np.clip(sample, left, right)
