"""Select a weighted order statistic for nonnegative weights."""
import numpy as np


def quickselectFSw(D, W, p=0.5, *, return_partition=False):
    """Return the weighted p-quantile value, weight, and zero-based input index."""
    values, weights = np.asarray(D, dtype=float), np.asarray(W, dtype=float)
    p = float(p)
    if values.ndim != 1 or weights.shape != values.shape or values.size == 0:
        raise ValueError("D and W must be nonempty vectors of equal length")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("D must be finite and W must contain finite positive weights")
    if not np.isfinite(p) or not 0 < p < 1:
        raise ValueError("p must be in (0, 1)")
    order = np.argsort(values, kind="stable")
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    target = p * cumulative[-1]
    index = int(np.searchsorted(cumulative, target, side="left"))
    index = min(index, values.size - 1)
    selected = int(order[index])
    result = (values[selected], weights[selected], selected)
    if return_partition:
        partition = np.column_stack((values[order], sorted_weights))
        return (*result, partition)
    return result
