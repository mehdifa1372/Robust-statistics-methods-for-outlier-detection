"""Smooth ordered data with weighted local linear regressions."""
from typing import NamedTuple

import numpy as np


class RLSmoResult(NamedTuple):
    """Smoothed values and the span used by :func:`rlsmo`."""

    smo: np.ndarray
    span: float


def rlsmo(x, y, w=None, span=0):
    """Compute the running-lines smoother with optional global CV selection.

    For each observation, a local weighted linear regression is fitted over
    a symmetric window. A zero span selects among ``[.3, .4, .5, .6, .7, 1]``
    using leave-one-out weighted residual error, then applies FSDA's 1%
    cross-validation penalty to prefer the broadest eligible window.

    Parameters
    ----------
    x, y : array_like, shape (n,)
        Predictor values in nondecreasing order and corresponding responses.
    w : array_like, shape (n,), optional
        Nonnegative observation weights. Defaults to equal weights.
    span : float, default=0
        Local window fraction in ``(0, 1]``. Zero requests cross-validation.

    Returns
    -------
    RLSmoResult
        ``smo`` is the smoothed response and ``span`` is the selected or
        supplied window fraction.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    if x.size != y.size or x.size < 3:
        raise ValueError("x and y must have the same length of at least three")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("x and y must contain only finite values")
    if np.any(np.diff(x) < 0):
        raise ValueError("x must be sorted in nondecreasing order")
    if w is None:
        weights = np.ones(x.size)
    else:
        weights = np.asarray(w, dtype=float).reshape(-1)
        if weights.shape != x.shape or not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("w must contain one finite nonnegative weight per observation")
        if weights.sum() <= 0:
            raise ValueError("w must have positive total weight")
    span = float(span)
    if not np.isfinite(span) or span < 0 or span > 1:
        raise ValueError("span must lie in [0, 1]")

    mean_y = float(np.average(y, weights=weights))
    if span == 0:
        candidates = np.array([.3, .4, .5, .6, .7, 1.0])
        errors = np.array([_smooth(x, y, weights, candidate, cross=True, mean_y=mean_y)[1]
                           for candidate in candidates])
        best = int(np.argmin(errors))
        threshold = 1.01 * errors[best]
        eligible = np.flatnonzero(errors <= threshold)
        selected = float(candidates[eligible[-1]])
    else:
        selected = span
    smoothed, _ = _smooth(x, y, weights, selected, cross=False, mean_y=mean_y)
    return RLSmoResult(smoothed + mean_y, selected)


def _smooth(x, y, weights, span, *, cross, mean_y):
    n = y.size
    if span < 1:
        half_window = max(int(np.floor(n * span / 2)), 1)
    else:
        half_window = n
    fitted_deviation = np.empty(n, dtype=float)
    for i in range(n):
        if span >= 1:
            indices = np.arange(n)
        else:
            indices = np.arange(max(0, i - half_window), min(n, i + half_window + 1))
        if cross:
            indices = indices[indices != i]
        local_w = weights[indices]
        local_x = x[indices]
        local_y = y[indices]
        total_w = float(local_w.sum())
        if total_w <= 0:
            prediction = mean_y
        else:
            sx = float(local_w @ local_x)
            sy = float(local_w @ local_y)
            sxx = float(local_w @ (local_x * local_x))
            sxy = float(local_w @ (local_x * local_y))
            denominator = total_w * sxx - sx * sx
            scale = max(abs(total_w * sxx), sx * sx, 1.0)
            if abs(denominator) <= np.finfo(float).eps * scale:
                prediction = sy / total_w
            else:
                slope = (total_w * sxy - sx * sy) / denominator
                intercept = (sy - slope * sx) / total_w
                prediction = intercept + slope * x[i]
        fitted_deviation[i] = prediction - mean_y

    # FSDA uses the adjacent observation at the two ends when a three-point
    # window is cross-validated.
    if cross and half_window == 1:
        fitted_deviation[0] = y[1] - mean_y
        fitted_deviation[-1] = y[-2] - mean_y
    rss = float(np.sum(weights * ((y - mean_y) - fitted_deviation) ** 2) / weights.sum())
    return fitted_deviation, rss
