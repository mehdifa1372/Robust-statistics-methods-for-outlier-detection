"""Return a binomial coefficient or all combinations of a vector."""
import numpy as np
from .bc import bc
from .combsFS import combsFS


def nchoosekFS(v, k):
    """Return ``bc(v, k)`` for scalar ``v`` or combinations of vector ``v``.

    The vector case preserves the order and values of ``v``. Each row in the
    returned matrix contains one combination.
    """
    if isinstance(k, (bool, np.bool_)) or not np.isscalar(k) or not np.isfinite(k) or int(k) != k or k < 0:
        raise ValueError("k must be a nonnegative integer")
    k = int(k)
    values = np.asarray(v)
    if values.ndim == 0:
        if values.item() < 0 or int(values.item()) != values.item():
            raise ValueError("scalar v must be a nonnegative integer")
        if k > int(values.item()):
            raise ValueError("k must not exceed v")
        return bc(values.item(), k)
    if values.ndim != 1:
        raise ValueError("v must be a scalar or one-dimensional vector")
    return combsFS(values, k)
