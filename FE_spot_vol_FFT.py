"""Estimate spot variance with an FFT implementation of the Fourier method."""
import numpy as np

from ._common import integer
from ._fourier_vol import series_input


def FE_spot_vol_FFT(x, t, *, N=None, M=None):
    """Estimate spot variance using the FFT-based Fourier estimator.

    The FFT form requires equally spaced observation times. It returns the
    spot variance and the equally spaced grid on ``[0, T]``.
    """
    values, times, horizon = series_input(x, t, None)
    increments = np.diff(values)
    n = values.size
    frequency = int(np.floor((n - 1) / 2)) if N is None else integer(N, "N", minimum=0)
    smoothing = (int(np.floor(np.sqrt(n) * np.log(n))) if M is None
                 else integer(M, "M"))
    if smoothing == 0:
        raise ValueError("M must be positive")
    if frequency + smoothing >= increments.size:
        raise ValueError("N + M must be smaller than the number of increments")
    if not np.allclose(np.diff(times), horizon / (n - 1), rtol=1e-9, atol=1e-12):
        raise ValueError("FE_spot_vol_FFT requires equally spaced times")

    transformed = np.fft.fft(increments)
    max_frequency = frequency + smoothing
    positive_tail = transformed[max_frequency:0:-1]
    fourier = np.r_[np.conjugate(positive_tail), transformed[:max_frequency + 1]] / horizon
    fourier_frequencies = np.arange(-max_frequency, max_frequency + 1)
    fourier *= np.exp(-2j * np.pi * fourier_frequencies * times[0] / horizon)
    base = fourier[smoothing:smoothing + 2 * frequency + 1]
    local = np.empty(2 * smoothing + 1, dtype=complex)
    for index, shift in enumerate(range(-smoothing, smoothing + 1)):
        shifted = fourier[smoothing + shift:smoothing + shift + 2 * frequency + 1]
        local[index] = np.dot(shifted, np.conjugate(base)) * horizon / (2 * frequency + 1)
    frequencies = np.arange(-smoothing, smoothing + 1)
    local *= 1 - np.abs(frequencies) / smoothing
    tau = np.linspace(0, horizon, 2 * smoothing + 1)
    spot = np.zeros(tau.size, dtype=complex)
    for coefficient, k in zip(local, frequencies):
        spot += coefficient * np.exp(2j * np.pi * k * tau / horizon)
    return np.real(spot), tau
