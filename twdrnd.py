"""Generate random variates from the Tweedie distribution."""

import numpy as np
from ._tweedie import parameters


def twdrnd(alpha, theta, delta, n=1, *, random_state=None):
    """Draw ``n`` values from a Tweedie law using the Hougaard parameters.

    Negative ``alpha`` uses a compound Poisson-gamma construction; positive
    ``alpha`` uses rejection sampling of positive stable variates. ``alpha=0``
    returns the point mass at ``delta``. The output is a one-dimensional
    NumPy array, including when ``n`` is one.
    """
    alpha, theta, delta = parameters(alpha, theta, delta)
    if isinstance(n, (bool, np.bool_)) or not np.isscalar(n) or not np.isfinite(n) or int(n) != n or n < 0:
        raise ValueError("n must be a nonnegative integer")
    n = int(n)
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)

    if alpha == 0:
        return np.full(n, delta, dtype=float)

    samples = np.zeros(n, dtype=float)
    if alpha < 0:
        rate = -(delta * theta**alpha) / alpha
        if not np.isfinite(rate):
            raise ValueError("the implied Poisson rate is not finite")
        for i in range(n):
            count = int(rng.poisson(rate))
            if count:
                samples[i] = rng.gamma(shape=-count * alpha, scale=1 / theta)
        return samples

    expected_terms = delta * theta**alpha / alpha
    if not np.isfinite(expected_terms):
        raise ValueError("the implied positive-stable summand count is not finite")
    terms = max(1, int(np.floor(expected_terms + 0.5)))
    scale = (delta / (terms * alpha)) ** (1 / alpha)
    for i in range(n):
        total = 0.0
        for _ in range(terms):
            while True:
                exponential = -np.log(max(float(rng.random()), np.finfo(float).tiny))
                u = float(rng.random())
                angle = np.pi * u
                if alpha == 1:
                    stable = 1.0
                else:
                    stable = (np.sin((1 - alpha) * angle) /
                              (exponential * np.sin(alpha * angle))) ** ((1 - alpha) / alpha)
                    stable *= (np.sin(alpha * angle) / np.sin(angle)) ** (1 / alpha)
                jump = scale * stable
                if float(rng.random()) <= np.exp(-theta * jump):
                    total += jump
                    break
        samples[i] = total
    return samples
