"""Estimate integrated variance with the Fourier-Malliavin estimator."""
import numpy as np

from ._fourier_vol import coefficients, frequency_count, series_input


def FM_int_vol(x, t, T, *, N=None):
    """Compute Fourier-Malliavin integrated variance from a univariate path.

    Parameters ``x``, ``t``, and ``T`` are the process observations, their
    times, and the estimation horizon. ``N`` is the nonnegative cutting
    frequency and defaults to half the number of increments.
    """
    values, times, horizon = series_input(x, t, T)
    increments = np.diff(values)
    frequency = frequency_count(N, increments.size)
    fourier = coefficients(increments, times, horizon, frequency)
    return float(horizon**2 / (2 * frequency + 1)
                 * np.real(np.dot(fourier, fourier[::-1])))
