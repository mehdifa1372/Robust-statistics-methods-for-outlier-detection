"""Generate Wallenius noncentral hypergeometric random variates."""
import numpy as np
from ._nchypergeom import distribution


def WNChygernd(M, K, n, odds, mm=None, nn=None, oo=None, *, size=None, random_state=None):
    """Draw random variates, optionally with an explicit output shape."""
    dims = [d for d in (mm, nn, oo) if d is not None]
    if dims:
        if size is not None:
            raise ValueError("Use size or mm/nn/oo, not both")
        if any(isinstance(d, (bool, np.bool_)) or int(d) != d or d < 0 for d in dims):
            raise ValueError("output dimensions must be nonnegative integers")
        size = tuple(int(d) for d in dims)
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    return distribution(M, K, n, odds, "wallenius").rvs(size=size, random_state=rng)
