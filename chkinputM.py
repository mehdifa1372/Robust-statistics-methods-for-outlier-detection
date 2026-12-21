"""Check and clean a data matrix for multivariate analysis."""

import warnings

import numpy as np

from ._input_checks import _matrix


def chkinputM(X, *, nocheck=False):
    """Return ``(X, n, p)`` after removing incomplete rows and constants.

    ``nocheck=True`` skips cleaning and rank checks, returning the input
    dimensions directly.
    """
    X = _matrix(X)
    if nocheck:
        return X, *X.shape
    X = X[np.isfinite(X).all(axis=1)]
    if X.shape[0] == 0:
        raise ValueError("no complete observations remain")
    constant = np.ptp(X, axis=0) == 0
    if np.any(constant):
        warnings.warn("Removed constant columns from X", RuntimeWarning, stacklevel=2)
        X = X[:, ~constant]
    n, p = X.shape
    if n < p:
        raise ValueError(f"Need at least as many observations as variables: n={n}, p={p}")
    if np.linalg.matrix_rank(X) < p:
        raise ValueError("X is rank deficient")
    return X, n, p
