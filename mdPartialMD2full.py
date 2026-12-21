"""Rescale partial Mahalanobis distances to the full dimension."""
import numpy as np
from scipy.stats import beta, chi2


def mdPartialMD2full(d2, p, pobs, *, method="pri", Y=None, Sigma=None):
    """Adjust incomplete-data distances using one of six reference mappings.

    Methods are pri (add missing dimensions), expScale, zMap, detMap, chiMap,
    and betaMap. detMap requires the original data and full covariance.
    """
    distances = np.asarray(d2, dtype=float).reshape(-1)
    observed = np.asarray(pobs, dtype=float).reshape(-1)
    if distances.shape != observed.shape:
        raise ValueError("d2 and pobs must have equal lengths")
    if isinstance(p, (bool, np.bool_)) or not np.isscalar(p) or int(p) != p or p < 1:
        raise ValueError("p must be a positive integer")
    p = int(p)
    if np.any(~np.isfinite(observed)) or np.any(observed < 0) or np.any(observed > p):
        raise ValueError("pobs must contain values between zero and p")
    method = str(method)
    valid = {"pri", "expScale", "zMap", "detMap", "chiMap", "betaMap"}
    if method not in valid:
        raise ValueError(f"method must be one of {sorted(valid)}")
    adjusted = np.full(distances.shape, np.nan)
    valid_rows = (observed > 0) & np.isfinite(distances)
    if method == "pri":
        adjusted[valid_rows] = distances[valid_rows] + p - observed[valid_rows]
    elif method == "expScale":
        adjusted[valid_rows] = distances[valid_rows] * p / observed[valid_rows]
    elif method == "zMap":
        z = (distances[valid_rows] - observed[valid_rows]) / np.sqrt(2 * observed[valid_rows])
        adjusted[valid_rows] = p + np.sqrt(2 * p) * z
    elif method == "chiMap":
        probs = chi2.cdf(distances[valid_rows], observed[valid_rows])
        probs = np.clip(probs, np.finfo(float).eps, 1 - np.finfo(float).eps)
        adjusted[valid_rows] = chi2.ppf(probs, p)
    elif method == "betaMap":
        n = distances.size
        if n <= p + 1:
            raise ValueError("betaMap requires len(d2) > p + 1")
        c1 = (n - 1)**2 / n
        a2, b2 = p / 2, (n - p - 1) / 2
        for i in np.flatnonzero(valid_rows & (n > observed + 1)):
            a1, b1 = observed[i] / 2, (n - observed[i] - 1) / 2
            u = np.clip(distances[i] / c1, 0, 1 - np.finfo(float).eps)
            prob = beta.cdf(u, a1, b1)
            prob = np.clip(prob, np.finfo(float).eps, 1 - np.finfo(float).eps)
            adjusted[i] = c1 * beta.ppf(prob, a2, b2)
    else:
        if Y is None or Sigma is None:
            raise ValueError("detMap requires Y and Sigma")
        data = np.asarray(Y, dtype=float)
        covariance = np.asarray(Sigma, dtype=float)
        if data.shape != (distances.size, p) or covariance.shape != (p, p):
            raise ValueError("Y and Sigma have incompatible dimensions")
        sign, logdet_full = np.linalg.slogdet(covariance)
        if sign <= 0:
            raise ValueError("Sigma must be positive definite")
        for i in np.flatnonzero(valid_rows):
            observed_cols = ~np.isnan(data[i])
            count = int(observed_cols.sum())
            subcov = covariance[np.ix_(observed_cols, observed_cols)]
            sign, logdet_sub = np.linalg.slogdet(subcov)
            if sign <= 0:
                raise ValueError(f"Observed covariance is not positive definite for row {i}")
            factor = np.exp(logdet_full / p - logdet_sub / count)
            adjusted[i] = distances[i] * p / count * factor
    return adjusted
