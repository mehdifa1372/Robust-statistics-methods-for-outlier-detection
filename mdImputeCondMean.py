"""Impute missing entries using conditional means under a multivariate normal model."""
import numpy as np


def mdImputeCondMean(Y, mu, Sigma):
    """Replace missing values by ``E[Y_missing | Y_observed]``.

    The conditional expectation is computed row by row from the supplied
    multivariate normal mean and covariance matrix. Complete rows are copied.
    """
    data = np.asarray(Y, dtype=float)
    center = np.asarray(mu, dtype=float).reshape(-1)
    covariance = np.asarray(Sigma, dtype=float)
    if data.ndim != 2:
        raise ValueError("Y must be a two-dimensional matrix")
    n, p = data.shape
    if center.shape != (p,) or covariance.shape != (p, p):
        raise ValueError("mu and Sigma must match the number of columns in Y")
    if np.isinf(data).any() or not np.isfinite(center).all() or not np.isfinite(covariance).all():
        raise ValueError("Y may contain NaN but no infinities; mu and Sigma must be finite")
    result = data.copy()
    for i in range(n):
        observed = np.flatnonzero(~np.isnan(data[i]))
        missing = np.flatnonzero(np.isnan(data[i]))
        if missing.size == 0:
            continue
        if observed.size == 0:
            result[i, missing] = center[missing]
            continue
        soo = covariance[np.ix_(observed, observed)]
        smo = covariance[np.ix_(missing, observed)]
        try:
            adjustment = np.linalg.solve(soo, data[i, observed] - center[observed])
        except np.linalg.LinAlgError as exc:
            raise ValueError("Observed-variable covariance submatrix must be nonsingular") from exc
        result[i, missing] = center[missing] + smo @ adjustment
    return result
