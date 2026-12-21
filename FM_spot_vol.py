"""Estimate spot variance with the Fourier-Malliavin method."""
import numpy as np

from ._fourier_vol import (bandwidths, evaluate_spectrum,
                           local_variance_coefficients, series_input,
                           spot_times)


def FM_spot_vol(x, t, T, *, N=None, M=None, tau=None):
    """Compute Fourier-Malliavin spot variance and its evaluation times.

    If ``tau`` contains more than ``2*M+1`` values, the estimator returns its
    natural equally spaced grid of ``2*M+1`` points, as in FSDA.
    """
    values, times, horizon = series_input(x, t, T)
    increments = np.diff(values)
    frequency, smoothing = bandwidths(increments.size, N, M, exponent=0.5)
    evaluation_times = spot_times(horizon, smoothing, tau)
    _, local = local_variance_coefficients(increments, times, horizon, frequency, smoothing)
    frequencies = np.arange(-smoothing, smoothing + 1)
    local *= 1 - np.abs(frequencies) / (smoothing + 1)
    spot = evaluate_spectrum(local, frequencies, evaluation_times, horizon)
    return spot, evaluation_times
