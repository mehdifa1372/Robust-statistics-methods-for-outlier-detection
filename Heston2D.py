"""Simulate two correlated Heston stochastic-volatility processes."""
from typing import NamedTuple

import numpy as np
from ._common import integer


class Heston2DResult(NamedTuple):
    """Observation, variance, and time paths from :func:`Heston2D`."""

    x: np.ndarray
    V: np.ndarray
    t: np.ndarray


def Heston2D(T, n, parameters, Rho, x0, V0, *, random_state=None):
    """Generate a bivariate Heston model with four correlated Brownian motions.

    ``parameters`` has shape ``(4, 2)``; its rows are drift, long-run
    variance, mean-reversion speed, and variance volatility. ``Rho`` contains
    correlations in the order ``[12, 13, 14, 23, 24, 34]`` for the Brownian
    vector ``[V1, V2, x1, x2]``. Both marginal processes must satisfy the
    Feller condition.

    Parameters
    ----------
    T : float
        Positive time horizon.
    n : int
        Number of time steps.
    parameters : array_like, shape (4, 2)
        Heston parameters for each process.
    Rho : array_like, shape (6,)
        Pairwise correlations defining the four-dimensional Brownian motion.
    x0, V0 : array_like, shape (2,)
        Initial process values and strictly positive variances.
    random_state : int or numpy.random.Generator, optional
        Seed or random number generator.

    Returns
    -------
    Heston2DResult
        ``x`` and ``V`` are ``(n+1, 2)`` paths; ``t`` contains the time grid.
    """
    T = float(T)
    n = integer(n, "n")
    parameters = np.asarray(parameters, dtype=float)
    correlations = np.asarray(Rho, dtype=float).reshape(-1)
    initial_x = np.asarray(x0, dtype=float).reshape(-1)
    initial_v = np.asarray(V0, dtype=float).reshape(-1)
    if not np.isfinite(T) or T <= 0:
        raise ValueError("T must be finite and positive")
    if parameters.shape != (4, 2) or not np.isfinite(parameters).all():
        raise ValueError("parameters must be a finite 4-by-2 matrix")
    if correlations.shape != (6,) or not np.isfinite(correlations).all() or np.any(np.abs(correlations) > 1):
        raise ValueError("Rho must contain six finite correlations in [-1, 1]")
    if initial_x.shape != (2,) or not np.isfinite(initial_x).all():
        raise ValueError("x0 must contain two finite initial values")
    if initial_v.shape != (2,) or not np.isfinite(initial_v).all() or np.any(initial_v <= 0):
        raise ValueError("V0 must contain two finite positive initial variances")
    if np.any(2 * parameters[1] * parameters[2] - parameters[3]**2 < 0):
        raise ValueError("both processes must satisfy the Feller condition")

    r12, r13, r14, r23, r24, r34 = correlations
    covariance = np.array([
        [1.0, r12, r13, r14],
        [r12, 1.0, r23, r24],
        [r13, r23, 1.0, r34],
        [r14, r24, r34, 1.0],
    ])
    if np.linalg.eigvalsh(covariance).min() < -1e-10:
        raise ValueError("Rho values must define a positive semidefinite correlation matrix")

    dt = T / n
    times = np.linspace(0, T, n + 1)
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    increments = np.sqrt(dt) * rng.multivariate_normal(np.zeros(4), covariance, size=n + 1)
    observations = np.empty((n + 1, 2), dtype=complex)
    variances = np.empty((n + 1, 2), dtype=complex)
    observations[0], variances[0] = initial_x, initial_v
    for i in range(n):
        for j in range(2):
            mu, alpha, theta, gamma = parameters[:, j]
            variance = variances[i, j]
            root_variance = np.sqrt(complex(variance))
            variances[i + 1, j] = variance + theta * (alpha - variance) * dt + gamma * root_variance * increments[i, j]
            observations[i + 1, j] = observations[i, j] + (mu - 0.5 * variance) * dt + root_variance * increments[i, j + 2]
    return Heston2DResult(np.real_if_close(observations), np.real_if_close(variances), times)
