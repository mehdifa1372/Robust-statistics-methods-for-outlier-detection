"""Impute missing values with conditional multivariate-normal draws."""
import numpy as np


def mdImputeStochastic(Y, mu, Sigma, *, random_state=None):
    """Draw missing entries from their conditional normal distributions.

    Each row is imputed independently under the supplied multivariate normal
    model. Observed entries and complete rows are preserved. Pass an integer
    seed or ``numpy.random.Generator`` as ``random_state`` for reproducibility.
    """
    data = np.asarray(Y, dtype=float)
    center = np.asarray(mu, dtype=float).reshape(-1)
    covariance = np.asarray(Sigma, dtype=float)
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError("Y must be a nonempty two-dimensional matrix")
    n, p = data.shape
    if center.shape != (p,) or covariance.shape != (p, p):
        raise ValueError("mu and Sigma must match the number of columns in Y")
    if np.isinf(data).any() or not np.isfinite(center).all() or not np.isfinite(covariance).all():
        raise ValueError("Y may contain NaN but no infinities; mu and Sigma must be finite")
    if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12):
        raise ValueError("Sigma must be symmetric")
    covariance = (covariance + covariance.T) / 2
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    result = data.copy()
    for i, row in enumerate(data):
        observed = np.flatnonzero(~np.isnan(row))
        missing = np.flatnonzero(np.isnan(row))
        if not missing.size:
            continue
        if observed.size:
            soo = covariance[np.ix_(observed, observed)]
            smo = covariance[np.ix_(missing, observed)]
            som = covariance[np.ix_(observed, missing)]
            try:
                conditional_mean = center[missing] + smo @ np.linalg.solve(
                    soo, row[observed] - center[observed])
                conditional_cov = covariance[np.ix_(missing, missing)] - smo @ np.linalg.solve(soo, som)
            except np.linalg.LinAlgError as exc:
                raise ValueError("Observed-variable covariance submatrix must be nonsingular") from exc
        else:
            conditional_mean = center[missing]
            conditional_cov = covariance[np.ix_(missing, missing)]
        conditional_cov = (conditional_cov + conditional_cov.T) / 2
        try:
            values, vectors = np.linalg.eigh(conditional_cov)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Conditional covariance eigendecomposition did not converge") from exc
        tolerance = np.finfo(float).eps * max(1, missing.size) * max(1.0, np.max(np.abs(values))) * 100
        if values.min(initial=0.0) < -tolerance:
            raise ValueError("Conditional covariance must be positive semidefinite")
        factor = vectors * np.sqrt(np.maximum(values, 0.0))
        result[i, missing] = conditional_mean + factor @ rng.standard_normal(missing.size)
    return result
