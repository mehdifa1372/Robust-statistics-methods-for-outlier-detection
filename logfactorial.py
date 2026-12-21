"""Compute the logarithm of the factorial using stable numerical methods."""
import math
import numpy as np
from scipy.special import gammaln


def logfactorial(n, method=None):
    """Return ``log(Gamma(n + 1))`` for nonnegative real ``n``.

    Methods 1 through 4 mirror the available FSDA choices. Methods 2 and 3
    use the stable log-gamma function; method 4 uses a truncated Stirling
    expansion for values at least 6.
    """
    values = np.asarray(n, dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("n must contain finite nonnegative values")
    if method is None:
        method = 1 if values.ndim == 0 and values == int(values) and values <= 50 else (
            2 if np.all(values <= 170) else 3)
    if isinstance(method, bool) or int(method) != method or int(method) not in (1, 2, 3, 4):
        raise ValueError("method must be one of 1, 2, 3, or 4")
    method = int(method)
    if method == 1:
        if np.any(values != np.floor(values)):
            raise ValueError("method 1 requires integer n")
        out = np.frompyfunc(lambda x: math.log(math.factorial(int(x))), 1, 1)(values).astype(float)
    elif method in (2, 3):
        out = gammaln(values + 1)
    else:
        out = np.asarray(gammaln(values + 1), dtype=float)
        large = values >= 6
        x = np.where(large, values, 6.0)
        inv = 1 / x
        approximation = (x + .5) * np.log(x) - x + .9189385332046727 + inv * (
            1 / 12 + inv**2 * (-1 / 360 + inv**2 * (1 / 1260 - inv**2 / 1680)))
        out = np.where(large, approximation, out)
    return out.item() if out.ndim == 0 else out
