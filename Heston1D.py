"""Simulate a univariate Heston stochastic-volatility process."""
from typing import NamedTuple

import numpy as np
from ._common import integer


class Heston1DResult(NamedTuple):
    """Observation, variance, and time paths from :func:`Heston1D`."""

    x: np.ndarray
    V: np.ndarray
    t: np.ndarray


def Heston1D(T, n, parameters, rho, x0, V0, *, random_state=None):
    """Generate Heston process observations with Euler-Maruyama updates.

    ``parameters`` is ``[mu, alpha, theta, gamma]`` and ``rho`` is the
    correlation between the observation and variance Brownian motions. The
    Feller condition ``2*alpha*theta >= gamma**2`` is required, as in FSDA.

    Parameters
    ----------
    T : float
        Positive time horizon.
    n : int
        Number of time steps.
    parameters : array_like, shape (4,)
        Drift, long-run variance, mean-reversion speed, and volatility of
        variance, in that order.
    rho : float
        Brownian correlation in [-1, 1].
    x0, V0 : float
        Initial observation and strictly positive variance.
    random_state : int or numpy.random.Generator, optional
        Seed or random number generator.

    Returns
    -------
    Heston1DResult
        Paths of length ``n + 1``. Fractional powers after a negative Euler
        variance update follow complex arithmetic, matching the direct
        Euler equations.
    """
    T = float(T)
    n = integer(n, "n")
    parameters = np.asarray(parameters, dtype=float).reshape(-1)
    rho = float(rho)
    x0, V0 = float(x0), float(V0)
    if not np.isfinite(T) or T <= 0:
        raise ValueError("T must be finite and positive")
    if parameters.shape != (4,) or not np.isfinite(parameters).all():
        raise ValueError("parameters must contain four finite values")
    if not np.isfinite(rho) or abs(rho) > 1:
        raise ValueError("rho must lie in [-1, 1]")
    if 2 * parameters[1] * parameters[2] - parameters[3]**2 < 0:
        raise ValueError("parameters do not satisfy the Feller condition")
    if not np.isfinite(x0) or not np.isfinite(V0) or V0 <= 0:
        raise ValueError("x0 must be finite and V0 must be finite and positive")

    mu, alpha, theta, gamma = parameters
    dt = T / n
    times = np.linspace(0, T, n + 1)
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    covariance = np.array([[1.0, rho], [rho, 1.0]])
    increments = np.sqrt(dt) * rng.multivariate_normal(np.zeros(2), covariance, size=n + 1)
    observations = np.empty(n + 1, dtype=complex)
    variances = np.empty(n + 1, dtype=complex)
    observations[0], variances[0] = x0, V0
    for i in range(n):
        variance = variances[i]
        root_variance = np.sqrt(complex(variance))
        variances[i + 1] = variance + theta * (alpha - variance) * dt + gamma * root_variance * increments[i, 0]
        observations[i + 1] = observations[i] + (mu - 0.5 * variance) * dt + root_variance * increments[i, 1]
    return Heston1DResult(np.real_if_close(observations), np.real_if_close(variances), times)
