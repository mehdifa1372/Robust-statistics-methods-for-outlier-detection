"""Estimate integrated covariance with Fourier-Malliavin coefficients."""
import numpy as np

from ._common import integer
from ._fourier_vol import coefficients, series_input


def FM_int_cov(x1, x2, t1, t2, T, *, N=None):
    """Compute integrated covariance between two observed processes.

    The two processes can have different observation grids, provided both
    contain enough increments for the selected cutting frequency.
    """
    first, times1, horizon = series_input(x1, t1, T, "x1")
    second, times2, _ = series_input(x2, t2, T, "x2")
    r1, r2 = np.diff(first), np.diff(second)
    limit = min(r1.size, r2.size)
    frequency = int(np.floor((limit - 1) / 2)) if N is None else integer(N, "N", minimum=0)
    if frequency >= limit:
        raise ValueError("N must be strictly smaller than both increment counts")
    c1 = coefficients(r1, times1, horizon, frequency)
    c2 = coefficients(r2, times2, horizon, frequency)
    weights = 1 - np.abs(np.arange(-frequency, frequency + 1)) / (frequency + 1)
    return float(horizon**2 / (frequency + 1)
                 * np.real(np.dot(weights * c2, c1[::-1])))
