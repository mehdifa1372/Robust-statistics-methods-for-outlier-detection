"""Build a frequency table with counts and percentages."""
import numpy as np


def tabulateFS(x):
    """Return rows of ``(value, count, percent)`` for the values in ``x``."""
    values = np.asarray(x)
    if values.ndim > 1:
        raise ValueError("x must be a vector")
    if values.size == 0:
        return np.empty((0, 3), dtype=float)
    unique, counts = np.unique(values, return_counts=True)
    percents = 100.0 * counts / values.size
    if np.issubdtype(unique.dtype, np.number):
        return np.column_stack((unique, counts, percents))
    result = np.empty((unique.size, 3), dtype=object)
    result[:, 0], result[:, 1], result[:, 2] = unique, counts, percents
    return result
