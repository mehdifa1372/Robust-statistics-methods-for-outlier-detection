"""Generate combinations from a sequence of values."""
from itertools import combinations
import numpy as np


def combsFS(values, k):
    """Return each ``k``-element combination of ``values`` as a matrix.

    Rows follow lexicographic order. A zero-column matrix is returned for
    ``k=0``; ``k`` greater than the number of values returns no rows.
    """
    values = np.asarray(values)
    if values.ndim != 1:
        raise ValueError("values must be a one-dimensional vector")
    if isinstance(k, (bool, np.bool_)) or not np.isscalar(k) or not np.isfinite(k) or int(k) != k or k < 0:
        raise ValueError("k must be a nonnegative integer")
    k = int(k)
    if k > values.size:
        return np.empty((0, k), dtype=values.dtype)
    return np.asarray(list(combinations(values.tolist(), k)), dtype=values.dtype).reshape(-1, k)
