"""Compute Mahalanobis distances from the observed entries of each row."""
import numpy as np


def mdPartialMD(Y, mu, Sigma):
    """Return squared distances and observed-variable counts for incomplete rows."""
    values = np.asarray(Y, dtype=float)
    center = np.asarray(mu, dtype=float).reshape(-1)
    covariance = np.asarray(Sigma, dtype=float)
    if values.ndim != 2 or values.shape[1] != center.size or covariance.shape != (center.size, center.size):
        raise ValueError("Y, mu, and Sigma have incompatible dimensions")
    if np.isinf(values).any() or not np.all(np.isfinite(center)) or not np.all(np.isfinite(covariance)):
        raise ValueError("Y may contain NaNs but not infinities; mu and Sigma must be finite")
    distances = np.full(values.shape[0], np.nan)
    observed_counts = np.sum(~np.isnan(values), axis=1)
    for i, row in enumerate(values):
        observed = ~np.isnan(row)
        if not np.any(observed):
            continue
        residual = row[observed] - center[observed]
        subcov = covariance[np.ix_(observed, observed)]
        try:
            solved = np.linalg.solve(subcov, residual)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"Observed covariance is singular for row {i}") from exc
        distances[i] = residual @ solved
    return distances, observed_counts
