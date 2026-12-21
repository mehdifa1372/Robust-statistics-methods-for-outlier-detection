"""Generate distinct subsets of observation indices."""
from itertools import combinations
from math import comb
import numpy as np
from ._common import integer, subset_indices


def subsets(nsamp, n, p, ncomb=None, msg=None, method=None, *, random_state=None):
    """Return sampled or exhaustive ``p``-subsets of ``range(n)``.

    ``nsamp=0`` enumerates all combinations. If more subsets are requested
    than exist, all are returned. The result uses zero-based indices. A seed
    or NumPy generator can be supplied as ``random_state``.
    """
    n = integer(n, "n", 0)
    p = integer(p, "p", 0)
    nsamp = integer(nsamp, "nsamp", 0)
    if p > n:
        raise ValueError("p must not exceed n")
    total = comb(n, p)
    if ncomb is not None and int(ncomb) != total:
        raise ValueError("ncomb does not equal the number of p-subsets")
    if method is not None:
        method_arr = np.asarray(method)
        if method_arr.ndim == 0:
            if method_arr.item() not in (0, 1, 2):
                raise ValueError("Scalar method must be 0, 1, or 2")
        elif method_arr.ndim != 1 or method_arr.size != n or np.any(~np.isfinite(method_arr)) or np.any(method_arr < 0):
            raise ValueError("Vector method must contain n finite nonnegative weights")
    count = total if nsamp == 0 else min(nsamp, total)
    if method is not None and np.asarray(method).ndim == 1 and count > 0:
        if total > 100_000:
            raise ValueError("Weighted sampling is limited to 100,000 possible subsets")
        item_weights = np.asarray(method, dtype=float)
        all_rows = np.asarray(list(combinations(range(n), p)), dtype=int).reshape(total, p)
        if nsamp == 0:
            rows = all_rows
        else:
            weights = np.prod(item_weights[all_rows], axis=1)
            if np.count_nonzero(weights) < count or not np.any(weights > 0):
                raise ValueError("Not enough positive-weight subsets to sample")
            rng = (random_state if isinstance(random_state, np.random.Generator)
                   else np.random.default_rng(random_state))
            selected = rng.choice(total, size=count, replace=False, p=weights / weights.sum())
            rows = all_rows[selected]
    else:
        chosen = subset_indices(n, p, nsamp, random_state)
        rows = list(chosen)
    if count == 0:
        result = np.empty((0, p), dtype=int)
    elif p == 0:
        result = np.empty((count, 0), dtype=int)
    else:
        result = np.asarray(rows, dtype=int).reshape(-1, p)
    return result, count
