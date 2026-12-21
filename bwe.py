"""Estimate Gaussian kernel bandwidths for one or more data columns."""
import numpy as np


def bwe(X, bwopt="scott"):
    """Estimate a Gaussian kernel bandwidth for each data column.

    ``bwopt`` may be ``"scott"``, ``"normal"``, or ``"robust"``. The
    normal and robust reference rules are defined only for one-dimensional
    data. A vector is treated as one variable; matrix rows are observations.
    """
    values = np.asarray(X, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if (values.ndim != 2 or values.shape[0] < 2 or values.shape[1] == 0
            or not np.isfinite(values).all()):
        raise ValueError("X must be a finite nonempty vector or matrix")
    if bwopt not in ("scott", "normal", "robust"):
        raise ValueError("bwopt must be 'scott', 'normal', or 'robust'")
    n, d = values.shape
    if bwopt != "scott" and d != 1:
        raise ValueError("normal and robust bandwidth rules require one column")

    if bwopt == "normal":
        result = 1.06 * np.std(values[:, 0], ddof=1) * n ** (-1 / 5)
    elif bwopt == "robust":
        q25, q75 = np.percentile(values[:, 0], [25, 75])
        result = 0.786 * (q75 - q25) * n ** (-1 / 5)
    else:
        median = np.median(values, axis=0)
        sigma = np.median(np.abs(values - median), axis=0) / 0.6745
        span = np.ptp(values, axis=0)
        sigma = np.where(sigma <= 0, span, sigma)
        result = sigma * (4 / ((d + 2) * n)) ** (1 / (d + 4))
        if d == 1:
            result *= 1.06
        result = np.where(result > 0, result, 1.0)
    return float(result) if np.ndim(result) == 0 or np.size(result) == 1 else result
