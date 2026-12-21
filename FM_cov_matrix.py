"""Estimate integrated covariance for several processes with a Fejer kernel."""
import numpy as np


def FM_cov_matrix(N, T, data):
    """Estimate the integrated variance-covariance matrix of sampled paths.

    ``data`` contains alternating value and time arrays: ``[x1, t1, x2, t2, ...]``.
    Each process may have its own observation grid, and all grids must end at
    the common horizon ``T``. ``N`` is the Fourier cutoff frequency.
    """
    if isinstance(N, (bool, np.bool_)) or not np.isscalar(N) or int(N) != N or N < 0:
        raise ValueError("N must be a nonnegative integer")
    N = int(N)
    T = float(T)
    if not np.isfinite(T) or T <= 0:
        raise ValueError("T must be positive and finite")
    if not isinstance(data, (list, tuple)) or len(data) == 0 or len(data) % 2:
        raise ValueError("data must contain alternating value and time arrays")
    processes = []
    for j in range(0, len(data), 2):
        values = np.asarray(data[j], dtype=float).reshape(-1)
        times = np.asarray(data[j + 1], dtype=float).reshape(-1)
        if values.size != times.size or values.size < 2:
            raise ValueError("Each values/time pair must have equal lengths of at least two")
        if not np.isfinite(values).all() or not np.isfinite(times).all():
            raise ValueError("Process values and times must be finite")
        if np.any(np.diff(times) <= 0):
            raise ValueError("Observation times must be strictly increasing")
        if abs(times[-1] - T) > 1e-6:
            raise ValueError("All process time grids must end at T")
        processes.append((np.diff(values), times[:-1]))

    frequencies = np.arange(-N, N + 1)
    scale = np.sqrt(1 - np.abs(frequencies) / (N + 1))
    angular = 2 * np.pi / T
    coefficients = np.empty((len(processes), frequencies.size), dtype=complex)
    for i, (increments, times) in enumerate(processes):
        phase = np.exp(-1j * angular * frequencies[:, None] * times[None, :])
        coefficients[i] = (phase @ increments) * scale
    covariance = coefficients @ coefficients.conj().T / (N + 1)
    return np.real_if_close(covariance, tol=1000).real
