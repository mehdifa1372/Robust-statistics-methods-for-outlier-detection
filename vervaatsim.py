"""Draw an exact random variate from a Vervaat perpetuity distribution."""
import numpy as np

from ._common import integer


def vervaatsim(betav=1, steps=1, d=-1, *, random_state=None):
    """Simulate one Vervaat perpetuity with the recursive rejection algorithm.

    Parameters
    ----------
    betav : int, default=1
        Positive integer shape parameter; ``betav=1`` gives the Dickman
        distribution.
    steps : int, default=1
        Initial number of chain steps. The exact algorithm doubles this
        internally when another recursion level is needed.
    d : float, default=-1
        Initial dominating-chain value. ``-1`` requests a random initial
        value; a nonnegative value supplies one explicitly.
    random_state : int or numpy.random.Generator, optional
        Random number source.
    """
    betav = integer(betav, "betav")
    steps = integer(steps, "steps")
    d = float(d)
    if not np.isfinite(d) or (d < 0 and d != -1):
        raise ValueError("d must be -1 or a finite nonnegative value")
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    return float(_simulate(betav, steps, d, rng))


def _simulate(betav, steps, initial_d, rng):
    x0 = (1 + (2 / 3) ** (1 / betav)) / (1 - (2 / 3) ** (1 / betav))
    if initial_d == -1:
        initial_d = x0 - 1 + rng.geometric(0.5) - 1

    chain = np.empty(steps + 1)
    chain[-1] = initial_d
    uniforms = rng.random(steps)
    for t in range(steps - 1, -1, -1):
        up = uniforms[t] > 2 / 3
        down_beyond = uniforms[t] <= 2 / 3 and chain[t + 1] >= x0
        chain[t] = chain[t + 1] + up - down_beyond

    lower = (2 / 3) * (chain[1:] > chain[:-1])
    upper = 2 / 3 + (1 / 3) * (chain[1:] > chain[:-1])
    u1 = lower + (upper - lower) * rng.random(steps)
    u2 = rng.random(steps)
    m, maximum = 0.0, float(chain[0])
    power = 1 / betav
    for first, second in zip(u1, u2):
        m = (1 + m) * second**power
        a = first**power
        if a < (1 + m) / (1 + maximum):
            maximum = m
        else:
            maximum = a * (1 + maximum)

    if m == maximum:
        return m

    y = _simulate(betav, 2 * steps, float(chain[0]), rng)
    m = 0.0
    for first, second in zip(u1, u2):
        accept = first < ((1 + m) / (1 + y)) ** betav
        m = (1 + m) * second**power
        y = m if accept else first**power * (1 + y)
    return y
