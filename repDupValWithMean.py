"""Replace responses at repeated predictor values with group means."""
import numpy as np


def repDupValWithMean(x, y, *, w=None, consec=False):
    """Replace each response by the weighted mean for its matching ``x`` value.

    By default all equal values are grouped, regardless of their positions.
    Set ``consec=True`` to group only adjacent equal values.
    """
    x = np.asarray(x)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size == 0:
        raise ValueError("x and y must be nonempty vectors of equal length")
    if not np.all(np.isfinite(y)):
        raise ValueError("y must contain finite values")
    weights = np.ones(y.size) if w is None else np.asarray(w, dtype=float)
    if weights.ndim != 1 or weights.size != y.size or not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("w must contain one finite nonnegative weight per observation")
    if not np.any(weights > 0):
        raise ValueError("At least one weight must be positive")
    result = np.empty_like(y)
    if consec:
        starts = np.r_[0, np.flatnonzero(x[1:] != x[:-1]) + 1]
        ends = np.r_[starts[1:], x.size]
        groups = (np.arange(start, end) for start, end in zip(starts, ends))
    else:
        _, inverse = np.unique(x, return_inverse=True)
        groups = (np.flatnonzero(inverse == i) for i in range(inverse.max() + 1))
    for indices in groups:
        total_weight = weights[indices].sum()
        if total_weight <= 0:
            raise ValueError("Each group must have positive total weight")
        result[indices] = np.average(y[indices], weights=weights[indices])
    return result
