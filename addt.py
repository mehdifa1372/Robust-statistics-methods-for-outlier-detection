"""Test the contribution of one additional regressor to a linear model."""
import numpy as np
from scipy.stats import t as student_t
from ._common import Result


def addt(y, X, w, *, intercept=True, la=None, units=None):
    """Return the added coefficient, residual variance, t statistic, and p-value.

    Rows containing nonfinite values are omitted. ``units`` contains optional
    zero-based row indices to exclude. If ``la`` is supplied, a Box-Cox
    transformation is applied to the response before testing the added term.
    """
    response = np.asarray(y, dtype=float).reshape(-1)
    design = np.asarray(X, dtype=float)
    added = np.asarray(w, dtype=float).reshape(-1)
    if design.ndim == 1:
        design = design[:, None]
    if design.ndim != 2 or design.shape[0] != response.size or added.size != response.size:
        raise ValueError("y, X, and w must have the same number of observations")
    valid = np.isfinite(response) & np.isfinite(added) & np.isfinite(design).all(axis=1)
    if units is not None:
        excluded_raw = np.asarray(units, dtype=float).reshape(-1)
        if not np.isfinite(excluded_raw).all() or np.any(excluded_raw != np.floor(excluded_raw)):
            raise ValueError("units must contain integer row indices")
        excluded = excluded_raw.astype(int)
        if np.any(excluded < 0) or np.any(excluded >= response.size):
            raise ValueError("units must contain valid zero-based observation indices")
        valid[excluded] = False
    response, design, added = response[valid], design[valid], added[valid]
    if intercept:
        design = np.column_stack((np.ones(response.size), design))
    if response.size == 0:
        raise ValueError("No complete observations remain")
    if la is not None:
        lam = float(la)
        if not np.isfinite(lam) or np.any(response <= 0):
            raise ValueError("Box-Cox transformation requires finite la and positive y")
        geometric_mean = float(np.exp(np.mean(np.log(response))))
        response = geometric_mean * np.log(response) if lam == 0 else (
            (response**lam - 1) / (lam * geometric_mean**(lam - 1)))
    rank = int(np.linalg.matrix_rank(design))
    degrees = response.size - rank - 1
    if degrees <= 0:
        raise ValueError("The model must leave positive residual degrees of freedom")
    if design.shape[1]:
        left, singular, _ = np.linalg.svd(design, full_matrices=False)
        tolerance = singular[0] * max(design.shape) * np.finfo(float).eps if singular.size else 0
        q = left[:, :int(np.sum(singular > tolerance))]
    else:
        q = np.empty((response.size, 0))
    residual_y = response - q @ (q.T @ response)
    residual_w = added - q @ (q.T @ added)
    w_ss = float(residual_w @ residual_w)
    if w_ss < 1e-12:
        return Result(b=np.nan, S2add=np.nan, Tadd=np.nan, pval=np.nan)
    cross = float(residual_y @ residual_w)
    coefficient = cross / w_ss
    residual_ss = max(float(residual_y @ residual_y) - cross**2 / w_ss, 0.0)
    variance = residual_ss / degrees
    if variance <= np.finfo(float).eps:
        statistic = np.nan
        pvalue = np.nan
    else:
        statistic = cross / np.sqrt(w_ss * variance)
        pvalue = float(2 * student_t.sf(abs(statistic), degrees))
    return Result(b=coefficient, S2add=variance, Tadd=float(statistic), pval=pvalue)
