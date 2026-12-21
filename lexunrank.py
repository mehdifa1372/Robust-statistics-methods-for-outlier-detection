"""Return the combination at a zero-based lexicographic rank."""
from math import comb
import numpy as np


def lexunrank(n, k, N, pascalM=None):
    """Unrank a combination of ``k`` indices selected from ``range(n)``.

    ``N`` is a zero-based rank in lexicographic order. ``pascalM`` is accepted
    for API compatibility; Python's exact integer binomial coefficients are
    used directly.
    """
    for value, name in ((n, "n"), (k, "k"), (N, "N")):
        if isinstance(value, (bool, np.bool_)) or not np.isscalar(value) or not np.isfinite(value) or int(value) != value:
            raise ValueError(f"{name} must be an integer")
    n, k, N = int(n), int(k), int(N)
    if n < 0 or k < 0 or k > n:
        raise ValueError("Require 0 <= k <= n")
    total = comb(n, k)
    if N < 0 or N >= total:
        raise ValueError(f"N must be in [0, {total - 1}]")
    result = []
    start = 0
    for remaining in range(k, 0, -1):
        for candidate in range(start, n - remaining + 1):
            block = comb(n - candidate - 1, remaining - 1)
            if N < block:
                result.append(candidate)
                start = candidate + 1
                break
            N -= block
    return np.asarray(result, dtype=int)
