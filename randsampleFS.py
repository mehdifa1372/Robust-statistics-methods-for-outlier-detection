"""Draw a random sample with or without replacement."""
import numpy as np


def randsampleFS(n, k, method=0, *, replace=False, random_state=None):
    """Sample ``k`` values from ``range(n)`` or from a supplied vector.

    ``method`` may be 0, 1, or 2 for uniform sampling, or a nonnegative weight
    vector for weighted sampling without replacement. The result uses
    zero-based population indices when ``n`` is a scalar.
    """
    population = np.arange(int(n)) if np.isscalar(n) else np.asarray(n)
    if population.ndim != 1:
        raise ValueError("n must be a nonnegative integer or a one-dimensional population")
    if np.isscalar(n) and (isinstance(n, (bool, np.bool_)) or int(n) != n or n < 0):
        raise ValueError("n must be a nonnegative integer")
    if isinstance(k, (bool, np.bool_)) or not np.isscalar(k) or not np.isfinite(k) or int(k) != k or k < 0:
        raise ValueError("k must be a nonnegative integer")
    k = int(k)
    size = len(population)
    if k > size and not replace:
        raise ValueError("k cannot exceed the population size without replacement")
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    weights = np.asarray(method)
    if weights.ndim > 0:
        weights = np.asarray(method, dtype=float).reshape(-1)
        if weights.size != size or not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("method weights must be finite, nonnegative, and match the population")
        if replace:
            if weights.sum() <= 0:
                raise ValueError("At least one sampling weight must be positive")
            indices = rng.choice(size, size=k, replace=True, p=weights / weights.sum())
        else:
            positive = weights > 0
            if positive.sum() < k:
                raise ValueError("At least k weights must be positive")
            keys = np.full(size, -np.inf)
            keys[positive] = np.log(np.maximum(rng.random(positive.sum()), np.finfo(float).tiny)) / weights[positive]
            indices = np.argpartition(keys, -k)[-k:] if k else np.empty(0, dtype=int)
            indices = indices[np.argsort(keys[indices])[::-1]]
    else:
        method = int(method)
        if method not in (0, 1, 2):
            raise ValueError("method must be 0, 1, 2, or a weight vector")
        if method == 2 and not replace and k:
            step = max(size // k, 1)
            start = int(rng.integers(size))
            indices = (start + step * np.arange(k)) % size
        else:
            indices = rng.choice(size, size=k, replace=replace)
    return population[indices]
