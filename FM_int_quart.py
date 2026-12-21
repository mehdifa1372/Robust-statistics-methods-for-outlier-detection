"""Estimate integrated quarticity with Fourier-Malliavin coefficients."""
import numpy as np

from ._fourier_vol import bandwidths, local_variance_coefficients, series_input


def FM_int_quart(x, t, T, *, N=None, M=None):
    """Compute the integrated quarticity estimator for a univariate path."""
    values, times, horizon = series_input(x, t, T)
    increments = np.diff(values)
    frequency, smoothing = bandwidths(increments.size, N, M, exponent=0.5)
    _, local = local_variance_coefficients(increments, times, horizon, frequency, smoothing)
    return float(horizon * np.real(np.dot(local, local[::-1])))
