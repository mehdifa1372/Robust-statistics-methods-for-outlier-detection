"""Estimate spot covariance with Fourier-Malliavin coefficients."""
import numpy as np

from ._fourier_vol import (bandwidths, evaluate_spectrum,
                           local_covariance_coefficients, series_input,
                           spot_times)


def FM_spot_cov(x1, x2, t1, t2, T, *, N=None, M=None, tau=None):
    """Compute Fourier-Malliavin spot covariance and its evaluation times."""
    first, times1, horizon = series_input(x1, t1, T, "x1")
    second, times2, _ = series_input(x2, t2, T, "x2")
    increments1, increments2 = np.diff(first), np.diff(second)
    limiting_count = min(increments1.size, increments2.size)
    frequency, smoothing = bandwidths(limiting_count, N, M, exponent=0.5)
    evaluation_times = spot_times(horizon, smoothing, tau)
    local = local_covariance_coefficients(
        increments1, times1, increments2, times2, horizon, frequency, smoothing
    )
    frequencies = np.arange(-smoothing, smoothing + 1)
    local *= 1 - np.abs(frequencies) / (smoothing + 1)
    spot = evaluate_spectrum(local, frequencies, evaluation_times, horizon)
    return spot, evaluation_times
