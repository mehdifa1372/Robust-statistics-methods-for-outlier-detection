"""Restrict covariance eigenvalues using interval-wise likelihood minimization."""
import numpy as np


def restreigeneasy(eigenvalues, niini, restr, tol=1e-8):
    """Apply a common maximum-to-minimum eigenvalue ratio constraint.

    Parameters
    ----------
    eigenvalues : array-like, shape (p, k)
        Nonnegative eigenvalues for ``k`` groups.
    niini : array-like, shape (k,)
        Group sizes or nonnegative weights.
    restr : float
        Maximum allowed ratio between any two restricted eigenvalues;
        must be at least one.
    tol : float, default=1e-8
        Values at or below this scale are treated as a perfect-fit case when
        every active eigenvalue is small.

    Returns
    -------
    ndarray
        Restricted eigenvalues with shape ``(p, k)``.
    """
    values = np.asarray(eigenvalues, dtype=float)
    sizes = np.asarray(niini, dtype=float).reshape(-1)
    ratio = float(restr)
    tol = float(tol)
    if values.ndim != 2 or values.size == 0 or sizes.shape != (values.shape[1],):
        raise ValueError("Expected eigenvalues with shape (p, k) and niini with shape (k,)")
    if (not np.isfinite(values).all() or np.any(values < 0)
            or not np.isfinite(sizes).all() or np.any(sizes < 0) or sizes.sum() <= 0):
        raise ValueError("Eigenvalues and group sizes must be finite and nonnegative, with positive total size")
    if not np.isfinite(ratio) or ratio < 1:
        raise ValueError("restr must be finite and at least one")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and nonnegative")

    active = sizes > 0
    d = values.T.copy()  # (groups, dimensions), matching the interval formulas
    active_values = d[active]
    if active_values.max() <= tol:
        return values.copy()
    smallest = active_values.min()
    largest = active_values.max()
    if smallest > 0 and largest / smallest <= ratio:
        result = values.copy()
        if np.any(~active):
            result[:, ~active] = float(active_values.mean())
        return result

    breakpoints = np.unique(np.r_[0.0, active_values.ravel() / ratio, active_values.ravel()])
    # Each midpoint identifies which eigenvalues lie below m and above restr*m.
    edges = np.r_[breakpoints, max(2.0 * largest, np.nextafter(largest, np.inf))]
    total = sizes.sum()
    candidates = []
    for left, right in zip(edges[:-1], edges[1:]):
        midpoint = left + (right - left) / 2
        low = active_values < midpoint
        high = active_values > ratio * midpoint
        outside = low | high
        denominator = float(np.sum(sizes[active, None] * outside))
        if denominator <= 0:
            continue
        numerator = float(np.sum(sizes[active, None] *
                                 (np.where(low, active_values, 0.0)
                                  + np.where(high, active_values / ratio, 0.0))))
        candidate = numerator / denominator
        if candidate > 0:
            candidates.append(candidate)
    if not candidates:
        raise ArithmeticError("Could not locate the minimizing eigenvalue bound")

    best_value, best_m = np.inf, None
    for m in candidates:
        clipped = np.clip(active_values, m, ratio * m)
        objective = float(np.sum((sizes[active, None] / total)
                                 * (np.log(clipped) + active_values / clipped)))
        if objective < best_value:
            best_value, best_m = objective, m
    result = np.clip(values.T, best_m, ratio * best_m).T
    return result
