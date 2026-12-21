"""Evaluate the density and cumulative distribution of a Vervaat perpetuity."""
import math

import numpy as np

from ._common import integer


def vervaatxdf(betav=1, nx=1, pascalM=None, *, random_state=None):
    """Estimate the Vervaat perpetuity density and CDF on random grid points.

    The evaluation points are sampled uniformly from ``(0, 5 * betav)``.
    The returned arrays are ``(density, cdf, points)``. ``pascalM`` may be a
    precomputed Pascal matrix of order at least 100.

    Parameters
    ----------
    betav : int, default=1
        Positive shape parameter.
    nx : int, default=1
        Number of evaluation points.
    pascalM : array-like, optional
        Precomputed binomial coefficient table.
    random_state : int or Generator, optional
        Controls evaluation point sampling.
    """
    betav = integer(betav, "betav")
    nx = integer(nx, "nx")
    order = 100
    if pascalM is None:
        pascal = np.zeros((order + 1, order + 1), dtype=float)
        for i in range(order + 1):
            pascal[i, :i + 1] = [math.comb(i, j) for j in range(i + 1)]
    else:
        pascal = np.asarray(pascalM, dtype=float)
        if pascal.ndim != 2 or pascal.shape[0] < order or pascal.shape[1] < order:
            raise ValueError("pascalM must be a 2-D binomial table of order at least 100")
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    x = 5.0 * betav * rng.random(nx)
    density = np.zeros(nx)
    cdf = np.zeros(nx)
    h = np.empty(order)
    L = np.empty(order + 1)
    gamma = 0.5772156649015329
    factorials = np.asarray([math.factorial(i) for i in range(order + 1)], dtype=float)
    for k, value in enumerate(x):
        if value <= 0:
            density[k], cdf[k] = np.inf, 0.0
            continue
        s = order / value
        h[0] = betav * np.expm1(-s) / s
        for j in range(1, order):
            h[j] = (betav / s) * (-1) ** j * np.exp(-s) - (j / s) * h[j - 1]
        L[0] = np.exp(betav * (-gamma - np.log(s)))
        for i in range(1, order + 1):
            js = np.arange(i)
            coeff = pascal[i - 1 - js, js]
            L[i] = np.sum(coeff * h[i - 1 - js] * L[js])
        density[k] = ((-1) ** order / factorials[order]) * s ** (order + 1) * L[order]
        powers = np.arange(order + 1)
        cdf[k] = np.sum((-s) ** powers / factorials * L)
    return density, cdf, x
