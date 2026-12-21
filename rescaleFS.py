"""Rescale a numeric array to a specified interval."""
import numpy as np


def rescaleFS(x, a=0, b=1):
    """Linearly map the values in ``x`` to the interval ``[a, b]``.

    If all values in ``x`` are equal, the input values are returned unchanged.
    The mapping uses the minimum and maximum over the entire array.
    """
    values = np.asarray(x)
    if values.size == 0 or not np.issubdtype(values.dtype, np.number):
        raise ValueError("x must be a nonempty numeric array")
    if np.iscomplexobj(values):
        raise ValueError("x must be real-valued")
    lower, upper = np.asarray(a), np.asarray(b)
    if lower.ndim != 0 or upper.ndim != 0:
        raise ValueError("a and b must be scalars")
    lower, upper = float(lower), float(upper)
    minimum, maximum = np.min(values), np.max(values)
    if maximum > minimum:
        return (upper - lower) * (values - minimum) / (maximum - minimum) + lower
    return values.copy()
