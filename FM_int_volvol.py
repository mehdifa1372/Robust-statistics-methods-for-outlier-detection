"""Estimate integrated volatility of volatility with Fourier coefficients."""
import numpy as np

from ._fourier_vol import bandwidths, local_variance_coefficients, series_input


def FM_int_volvol(x, t, T, *, N=None, M=None):
    """Compute integrated volatility of volatility for a univariate path."""
    values, times, horizon = series_input(x, t, T)
    increments = np.diff(values)
    frequency, smoothing = bandwidths(increments.size, N, M, exponent=0.4)
    _, local = local_variance_coefficients(increments, times, horizon, frequency, smoothing)
    local_frequencies = np.arange(-smoothing, smoothing + 1)
    derivative = ((2 * np.pi / horizon) * 1j * local_frequencies
                  * (1 - np.abs(local_frequencies) / (smoothing + 1)) * local)
    plain_derivative = (2 * np.pi / horizon) * 1j * local_frequencies * local
    return float(horizon**2 / (smoothing + 1)
                 * np.real(np.dot(derivative, plain_derivative[::-1])))
