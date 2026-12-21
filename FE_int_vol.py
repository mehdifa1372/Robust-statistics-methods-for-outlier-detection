"""Estimate integrated variance with the Fourier estimator."""
import numpy as np

from ._common import integer


def FE_int_vol(x, t, *, N=None):
    """Compute the Fourier estimator of integrated variance for a diffusion.

    For increments ``r_i = x[i+1] - x[i]``, this evaluates the zero and
    positive Fourier coefficients up to the cutting frequency ``N`` and
    returns their normalized sum of squared magnitudes.

    Parameters
    ----------
    x, t : array_like, shape (n,)
        Observations and corresponding nondecreasing observation times.
    N : int, optional
        Cutting frequency. Defaults to ``floor((n - 1) / 2)``.

    Returns
    -------
    float
        Estimated integrated variance over the observed time interval.
    """
    observations = np.asarray(x, dtype=float).reshape(-1)
    times = np.asarray(t, dtype=float).reshape(-1)
    if observations.size != times.size or observations.size < 2:
        raise ValueError("x and t must have the same length of at least two")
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
        frequency = integer(N, "N", minimum=0)

    increments = np.diff(observations)
    total = float(increments.sum())
    estimate = total * total
    phase = 2j * np.pi * times[:-1] / horizon
    for k in range(1, frequency + 1):
        coefficient = np.sum(np.exp(phase * k) * increments)
        estimate += 2 * float(np.abs(coefficient) ** 2)
    return float(estimate / (2 * frequency + 1))
