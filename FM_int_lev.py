"""Estimate integrated leverage with Fourier-Malliavin coefficients."""
import numpy as np

from ._fourier_vol import bandwidths, local_variance_coefficients, series_input


def FM_int_lev(x, t, T, *, N=None, M=None):
    """Compute the integrated leverage estimator for a univariate path."""
    values, times, horizon = series_input(x, t, T)
    increments = np.diff(values)
    frequency, smoothing = bandwidths(increments.size, N, M, exponent=0.5)
    cr, local = local_variance_coefficients(increments, times, horizon, frequency, smoothing)
    local_frequencies = np.arange(-smoothing, smoothing + 1)
    derivative = (2 * np.pi / horizon) * 1j * local_frequencies
    derivative *= (1 - np.abs(local_frequencies) / (smoothing + 1)) * local
    center = frequency + smoothing
    leverage_coeff = cr[center - smoothing:center + smoothing + 1]
    return float(horizon**2 / (smoothing + 1)
                 * np.real(np.dot(derivative, leverage_coeff[::-1])))
