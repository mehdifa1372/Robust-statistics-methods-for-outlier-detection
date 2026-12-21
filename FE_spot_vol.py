"""Estimate spot variance with the Fourier estimator."""
import numpy as np

from ._common import integer
from ._fourier_vol import coefficients, evaluate_spectrum, series_input


def FE_spot_vol(x, t, *, N=None, M=None):
    """Estimate spot variance at an equally spaced grid on ``[0, T]``.

    ``N`` controls the cutting frequency and defaults to
    ``floor((n - 1) / 2)``. ``M`` controls the number of local Fourier
    frequencies on each side and defaults to ``floor(sqrt(n)*log(n))``.
    Returns ``(spot_variance, tau)``.
    """
    values, times, horizon = series_input(x, t, None)
    if horizon <= 0:
        raise ValueError("t must span a positive time interval")
    increments = np.diff(values)
    n = values.size
    frequency = int(np.floor((n - 1) / 2)) if N is None else integer(N, "N", minimum=0)
    smoothing = (int(np.floor(np.sqrt(n) * np.log(n))) if M is None
                 else integer(M, "M"))
    if smoothing == 0:
        raise ValueError("M must be positive")
    all_coefficients = coefficients(increments, times, horizon, frequency + smoothing)
    center = frequency + smoothing
    base_indices = np.arange(-frequency, frequency + 1) + center
    local = np.empty(2 * smoothing + 1, dtype=complex)
    frequencies = np.arange(-smoothing, smoothing + 1)
    for index, k in enumerate(frequencies):
        shifted_indices = (k - np.arange(-frequency, frequency + 1)) + center
        local[index] = horizon / (2 * frequency + 1) * np.sum(
            all_coefficients[base_indices] * all_coefficients[shifted_indices]
        )
    local *= 1 - np.abs(frequencies) / smoothing
    tau = np.linspace(0, horizon, 2 * smoothing + 1)
    spot = evaluate_spectrum(local, frequencies, tau, horizon)
    return spot, tau
