"""Compute an alpha-trimmed mean along a selected axis."""
import numpy as np


def trimmeanFS(y, alpha, axis=0):
    """Remove ``floor((n-1)*alpha)`` values at each tail and average the rest."""
    values = np.asarray(y, dtype=float)
    alpha = float(alpha)
    if values.ndim == 0 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("y must be a nonempty finite array")
    if not np.isfinite(alpha) or not 0 <= alpha < 0.5:
        raise ValueError("alpha must be in [0, 0.5)")
    if isinstance(axis, (bool, np.bool_)) or not np.isscalar(axis) or int(axis) != axis:
        raise ValueError("axis must be an integer")
    axis = int(axis)
    if not -values.ndim <= axis < values.ndim:
        raise ValueError("axis is outside the dimensions of y")
    axis %= values.ndim
    ordered = np.sort(values, axis=axis)
    trim = int(np.floor((ordered.shape[axis] - 1) * alpha))
    kept = [slice(None)] * values.ndim
    kept[axis] = slice(trim, ordered.shape[axis] - trim if trim else None)
    return np.mean(ordered[tuple(kept)], axis=axis)
