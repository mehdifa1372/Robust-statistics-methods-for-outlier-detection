"""Simulate prices and instantaneous variance under the CEV model."""
from typing import NamedTuple

import numpy as np


class CEVResult(NamedTuple):
    """Price and instantaneous variance paths from :func:`CEVmodel`."""

    S: np.ndarray
    A: np.ndarray


def CEVmodel(t, x, *, random_state=None):
    """Simulate the Constant Elasticity of Variance price process.

    The path uses the Euler update ``S[i+1] = S[i] + 0.3*S[i]**1.5*
    sqrt(dt)*Z[i]`` and instantaneous variance ``A[i] = 0.3**2*S[i]``.
    These parameter values match the FSDA implementation. The supplied time
    points must be finite and nondecreasing.

    Parameters
    ----------
    t : array_like, shape (n,)
        Time grid.
    x : float
        Initial price.
    random_state : int or numpy.random.Generator, optional
        Seed or random number generator.

    Returns
    -------
    CEVResult
        Named tuple containing the price path ``S`` and variance path ``A``.
        Complex values can arise if the direct Euler update crosses below
        zero, as the model uses a fractional power of the price.
    """
    time = np.asarray(t, dtype=float)
    if time.ndim != 1 or time.size == 0 or not np.isfinite(time).all():
        raise ValueError("t must be a nonempty finite one-dimensional time grid")
    increments = np.diff(time)
    if np.any(increments < 0):
        raise ValueError("t must be nondecreasing")
    initial = np.asarray(x)
    if initial.ndim != 0 or not np.isrealobj(initial) or not np.isfinite(initial):
        raise ValueError("x must be a finite real scalar")

    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    sigma, delta = 0.3, 1.5
    prices = np.empty(time.size, dtype=complex)
    prices[0] = float(initial)
    shocks = rng.standard_normal(max(time.size - 1, 0))
    for i, (dt, shock) in enumerate(zip(increments, shocks)):
        prices[i + 1] = (prices[i] + sigma * prices[i]**delta
                         * np.sqrt(dt) * shock)
    variance = sigma**2 * prices**(2 * (delta - 1))
    return CEVResult(np.real_if_close(prices), np.real_if_close(variance))
