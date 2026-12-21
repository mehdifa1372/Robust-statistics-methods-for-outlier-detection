"""Compute pairwise Gaussian-mixture classification overlap probabilities."""

import numpy as np
from scipy.stats import norm

from .ComputePars import ComputePars
from .ncx2mixtcdf import ncx2mixtcdf


def overlap(k, v, Pi, Mu, S, tol=1e-6, lim=100000):
    """Return ``(OmegaMap, BarOmega, MaxOmega, StdOmega, rcMax)``.

    ``OmegaMap[i, j]`` is the probability that an observation from component
    ``i`` is assigned to component ``j`` under maximum posterior
    classification. Covariances use shape ``(v, v, k)``. ``rcMax`` is the
    zero-based pair of components with the greatest total overlap.
    """
    if isinstance(k, (bool, np.bool_)) or int(k) != k or k < 2:
        raise ValueError("k must be an integer >=2")
    if isinstance(v, (bool, np.bool_)) or int(v) != v or v < 1:
        raise ValueError("v must be a positive integer")
    k, v = int(k), int(v)
    tol = float(tol)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    lim = int(lim)
    if lim < 1:
        raise ValueError("lim must be positive")

    li, di, const1 = ComputePars(v, k, Pi, Mu, S)
    means = np.asarray(Mu, dtype=float)
    proportions = np.asarray(Pi, dtype=float).reshape(-1)
    covariances = np.asarray(S, dtype=float)
    if means.shape != (k, v) or proportions.shape != (k,) or covariances.shape != (v, v, k):
        raise ValueError("Mu, Pi and S do not match k and v")

    omega = np.eye(k, dtype=float)
    pairs = []
    df = np.ones(v, dtype=float)
    for i in range(k - 1):
        for j in range(i + 1, k):
            eig_ij = li[i, j]
            eig_ji = li[j, i]
            if np.all(np.abs(eig_ij - eig_ji) <= np.finfo(float).eps):
                delta = di[i, j]
                delta_sq = float(delta @ delta)
                threshold = float(const1[i, j] - delta_sq)
                sigma = 2.0 * np.sqrt(delta_sq)
                omega[i, j] = float(norm.cdf(threshold / sigma)) if sigma > 0 else float(threshold > 0)

                delta = di[j, i]
                delta_sq = float(delta @ delta)
                threshold = float(const1[j, i] - delta_sq)
                sigma = 2.0 * np.sqrt(delta_sq)
                omega[j, i] = float(norm.cdf(threshold / sigma)) if sigma > 0 else float(threshold > 0)
            else:
                for source, target in ((i, j), (j, i)):
                    eigenvalues = li[source, target]
                    offsets = di[source, target]
                    selected = np.abs(eigenvalues - 1.0) > tol
                    equal = not np.all(selected)
                    if not np.any(selected):
                        delta_sq = float(offsets @ offsets)
                        sigma = 2.0 * np.sqrt(delta_sq)
                        threshold = float(const1[source, target] - delta_sq)
                        value = float(norm.cdf(threshold / sigma)) if sigma > 0 else float(threshold > 0)
                    else:
                        values = eigenvalues[selected]
                        delta = offsets[selected]
                        coefficients = values - 1.0
                        scaled = values * delta
                        constant = float(const1[source, target])
                        noncentrality = (scaled / coefficients) ** 2
                        threshold = float(np.sum(scaled * delta / coefficients) + constant)
                        sigma = 0.0
                        if equal:
                            equal_delta = offsets[~selected]
                            equal_sq = float(equal_delta @ equal_delta)
                            threshold -= equal_sq
                            sigma = 2.0 * np.sqrt(equal_sq)
                        value = ncx2mixtcdf(threshold, df[:values.size], coefficients,
                                           noncentrality, sigma=sigma, lim=lim, tol=tol)
                    omega[source, target] = value

            pair_overlap = float(omega[i, j] + omega[j, i])
            pairs.append(pair_overlap)

    pair_values = np.asarray(pairs, dtype=float)
    max_pair = int(np.argmax(pair_values))
    coordinates = [(i, j) for i in range(k - 1) for j in range(i + 1, k)]
    bar_omega = float(pair_values.mean())
    max_omega = float(pair_values[max_pair])
    std_omega = float(pair_values.std(ddof=1)) if pair_values.size > 1 else 0.0
    return omega, bar_omega, max_omega, std_omega, np.asarray(coordinates[max_pair], dtype=int)
