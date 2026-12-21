"""Return binomial coefficients for integer inputs."""
from math import comb
import numpy as np


def bc(n, k):
    """Return the number of ways to choose ``k`` items from ``n``.

    ``n`` and ``k`` may be scalars or broadcastable arrays of nonnegative
    integers. The result uses Python integers, so large coefficients remain
    exact.
    """
    n_arr, k_arr = np.broadcast_arrays(np.asarray(n), np.asarray(k))
    if (np.iscomplexobj(n_arr) or np.iscomplexobj(k_arr)
            or np.any(~np.isfinite(n_arr)) or np.any(~np.isfinite(k_arr))
            or np.any(n_arr != np.floor(n_arr)) or np.any(k_arr != np.floor(k_arr))
            or np.any(n_arr < 0) or np.any(k_arr < 0)):
        raise ValueError("n and k must be nonnegative integers")
    values = [comb(int(nn), int(kk)) if kk <= nn else 0
              for nn, kk in zip(n_arr.flat, k_arr.flat)]
    if n_arr.ndim == 0:
        return values[0]
    result = np.empty(n_arr.shape, dtype=object)
    result.flat[:] = values
    return result
