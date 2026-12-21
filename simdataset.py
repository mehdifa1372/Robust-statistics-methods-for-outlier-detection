"""Generate labeled observations from a Gaussian mixture model."""

import numpy as np
from ._common import integer


def simdataset(n, Pi, Mu, S, *, random_state=None):
    """Return ``(X, labels)`` from Gaussian components with specified parameters.

    ``Pi`` contains component probabilities, ``Mu`` has one mean per row,
    and ``S`` is either a covariance matrix for one component or an array of
    shape ``(k, p, p)``. Component counts follow a multinomial draw with one
    observation assigned to each component first, matching the original
    routine's nonempty-component sampling rule. Labels are zero based.

    Outlier and noise-variable generation options are not included in this
    numerical mixture generator.
    """
    n = integer(n, "n")
    means = np.asarray(Mu, dtype=float)
    if means.ndim != 2 or not means.size or not np.isfinite(means).all():
        raise ValueError("Mu must be a finite k-by-p matrix")
    k, p = means.shape
    probabilities = np.asarray(Pi, dtype=float).reshape(-1)
    if probabilities.size != k or not np.isfinite(probabilities).all() or np.any(probabilities <= 0):
        raise ValueError("Pi must contain one positive finite probability per component")
    if not np.isclose(probabilities.sum(), 1.0, rtol=1e-10, atol=1e-12):
        raise ValueError("Pi must sum to one")
    if n < k:
        raise ValueError("n must be at least the number of components")

    covariances = np.asarray(S, dtype=float)
    if covariances.shape == (p, p) and k == 1:
        covariances = covariances[None, :, :]
    if covariances.shape != (k, p, p) or not np.isfinite(covariances).all():
        raise ValueError("S must have shape (k, p, p)")
    for covariance in covariances:
        if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12):
            raise ValueError("each covariance matrix in S must be symmetric")
        if np.linalg.eigvalsh(covariance).min() <= 0:
            raise ValueError("each covariance matrix in S must be positive definite")

    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    counts = 1 + rng.multinomial(n - k, probabilities)
    X = np.empty((n, p), dtype=float)
    labels = np.empty(n, dtype=int)
    first = 0
    for group, count in enumerate(counts):
        last = first + int(count)
        X[first:last] = rng.multivariate_normal(means[group], covariances[group], size=int(count))
        labels[first:last] = group
        first = last
    return X, labels
