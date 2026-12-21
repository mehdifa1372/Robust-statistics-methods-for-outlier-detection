"""Integrate tabulated values up to one or more requested limits."""
import numpy as np


def ctsub(x, y, z, Trapezoid=False):
    """Approximate integrals of a piecewise-linear curve from ``x[0]`` to ``z``.

    Inside the data range this uses the trapezoidal rule with linear
    interpolation. Outside the range, the endpoint value is held constant;
    when ``Trapezoid`` is true, it is averaged with the overall mean of ``y``.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    z = np.asarray(z, dtype=float)
    if x.size < 2 or y.shape != x.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("x and y must be finite vectors of equal length with at least two entries")
    if not np.all(np.diff(x) >= 0):
        raise ValueError("x must be sorted in nondecreasing order")
    if not np.isfinite(z).all():
        raise ValueError("z must contain finite values")
    if x[-1] == x[0] and np.any((z > x[0]) & (z < x[-1])):
        raise ValueError("x must span a nonzero interval")
    prefix = np.r_[0.0, np.cumsum(np.diff(x) * (y[:-1] + y[1:]) / 2)]
    mean_y = float(np.mean(y))
    out = np.empty(z.size, dtype=float)
    for i, limit in enumerate(z.reshape(-1)):
        if limit <= x[0]:
            slope_value = (y[0] + mean_y) / 2 if Trapezoid else y[0]
            out[i] = (limit - x[0]) * slope_value
        elif limit >= x[-1]:
            slope_value = (y[-1] + mean_y) / 2 if Trapezoid else y[-1]
            out[i] = prefix[-1] + (limit - x[-1]) * slope_value
        else:
            j = int(np.searchsorted(x, limit, side="right"))
            left, right = j - 1, j
            width = x[right] - x[left]
            if width == 0:
                out[i] = prefix[left]
            else:
                delta = limit - x[left]
                out[i] = prefix[left] + delta * (y[left] + y[left] + delta * (y[right] - y[left]) / width) / 2
    return out
