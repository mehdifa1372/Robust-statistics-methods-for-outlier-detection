"""Test equality of covariance matrices across independent groups."""
import numpy as np
from scipy.stats import chi2, f

from ._common import Result


def boxtest(Y, group, *, Fapprox=False, dispresults=False):
    """Compute Box's test for equality of group covariance matrices.

    Rows containing nonfinite values in ``Y`` and rows with missing group
    labels are omitted. Returns the uncorrected likelihood-ratio statistic,
    corrected chi-square statistic and p-value, and pooled covariance. Set
    ``Fapprox=True`` to include the F approximation.
    """
    data = np.asarray(Y, dtype=float)
    labels = np.asarray(group)
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError("Y must be a nonempty two-dimensional numeric matrix")
    if labels.ndim != 1 or labels.size != data.shape[0]:
        raise ValueError("group must be a vector with one label per row of Y")
    if not isinstance(Fapprox, (bool, np.bool_)) or not isinstance(dispresults, (bool, np.bool_)):
        raise ValueError("Fapprox and dispresults must be boolean")

    valid = np.all(np.isfinite(data), axis=1)
    for i, label in enumerate(labels):
        if _is_missing(label):
            valid[i] = False
    data, labels = data[valid], labels[valid]
    if data.shape[0] == 0:
        raise ValueError("No complete observations remain")
    try:
        _, group_id = np.unique(labels, return_inverse=True)
    except TypeError as exc:
        raise ValueError("Group labels must be mutually comparable") from exc
    group_count = int(group_id.max()) + 1
    p = data.shape[1]
    if group_count < 2:
        raise ValueError("At least two groups are required")

    sizes = np.bincount(group_id, minlength=group_count)
    if np.any(sizes <= p + 1):
        raise ValueError("Each group must contain at least p + 2 complete rows")
    within = np.zeros((p, p), dtype=float)
    logdet_sum = 0.0
    for i, size in enumerate(sizes):
        sample = data[group_id == i]
        centered = sample - sample.mean(axis=0)
        scatter = centered.T @ centered
        covariance = scatter / (int(size) - 1)
        sign, logdet = np.linalg.slogdet(covariance)
        if sign <= 0 or not np.isfinite(logdet):
            raise ValueError(f"Group {i} covariance matrix is singular")
        within += scatter
        logdet_sum += (int(size) - 1) * logdet

    n = data.shape[0]
    pooled = within / (n - group_count)
    sign, logdet_pooled = np.linalg.slogdet(pooled)
    if sign <= 0 or not np.isfinite(logdet_pooled):
        raise ValueError("The pooled covariance matrix is singular")
    likelihood_ratio = (n - group_count) * logdet_pooled - logdet_sum
    correction = ((2 * p**2 + 3 * p - 1) /
                  (6 * (p + 1) * (group_count - 1)) *
                  (np.sum(1 / (sizes - 1)) - 1 / (n - group_count)))
    corrected = likelihood_ratio * (1 - correction)
    degrees = 0.5 * p * (p + 1) * (group_count - 1)
    result = Result(LR=float(likelihood_ratio), LRchi2approx=float(corrected),
                    LRchi2approx_pval=float(chi2.sf(corrected, degrees)),
                    Spl=pooled)

    if Fapprox:
        c2 = ((p - 1) * (p + 2) / (6 * (group_count - 1)) *
              (np.sum(1 / (sizes - 1)**2) - 1 / (n - group_count)**2))
        a1 = degrees
        denominator = abs(c2 - correction**2)
        if denominator == 0:
            raise ValueError("The F approximation is undefined for these group sizes")
        a2 = (a1 + 2) / denominator
        b1 = (1 - correction - a1 / a2) / a1
        b2 = (1 - correction + 2 / a2) / a2
        with np.errstate(divide="ignore", invalid="ignore"):
            if c2 > correction**2:
                f_statistic = b1 * likelihood_ratio
            else:
                f_statistic = np.divide(a2 * b2 * likelihood_ratio,
                                        a1 * (1 - b2 * likelihood_ratio))
        result.LRFapprox = float(f_statistic)
        result.LRFapprox_pval = float(f.sf(f_statistic, a1, a2))

    if dispresults:
        print(f"Box's test LR: {result.LR:.6g}")
        print(f"Corrected chi-square: {result.LRchi2approx:.6g}")
        print(f"Chi-square p-value: {result.LRchi2approx_pval:.6g}")
        if Fapprox:
            print(f"F approximation: {result.LRFapprox:.6g}")
            print(f"F p-value: {result.LRFapprox_pval:.6g}")
    return result


def _is_missing(value):
    if value is None:
        return True
    try:
        return bool(np.isnan(value))
    except (TypeError, ValueError):
        return False
