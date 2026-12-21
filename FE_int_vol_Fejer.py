"""Estimate integrated variance with the Fejér Fourier kernel."""
import numpy as np

from ._common import integer


def FE_int_vol_Fejer(x, t, *, N=None):
    """Compute the Fejér-kernel Fourier estimate of integrated variance.

    This applies triangular weights ``1 - abs(k)/N`` to the Fourier
    coefficients of the observed increments for frequencies ``-N`` through
    ``N``.

    Parameters
    ----------
    x, t : array_like, shape (n,)
        Observations and corresponding nondecreasing observation times.
    N : int, optional
        Positive cutting frequency. Defaults to ``floor((n - 1) / 2)``.

    Returns
    -------
    float
        Fejér-kernel estimate of integrated variance.
    """
    observations = np.asarray(x, dtype=float).reshape(-1)
    times = np.asarray(t, dtype=float).reshape(-1)
    if observations.size != times.size or observations.size < 3:
        raise ValueError("x and t must have the same length of at least three")
    if not np.isfinite(observations).all() or not np.isfinite(times).all():
        raise ValueError("x and t must contain only finite values")
    if np.any(np.diff(times) < 0):
        raise ValueError("t must be nondecreasing")
    horizon = float(times[-1] - times[0])
    if horizon <= 0:
        raise ValueError("t must span a positive time interval")
    if N is None:
        frequency = int(np.floor((observations.size - 1) / 2))
    else:
        frequency = integer(N, "N")

    increments = np.diff(observations)
    phase = 2 * np.pi * times[:-1] / horizon
    estimate = 0.0
    for k in range(-frequency, frequency + 1):
        coefficient = np.sum(np.exp(-1j * k * phase) * increments)
        estimate += (1 - abs(k) / frequency) * float(np.abs(coefficient) ** 2)
    return float(estimate / (frequency + 1))
