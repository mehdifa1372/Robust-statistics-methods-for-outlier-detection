"""Standardize data with mean or median and selectable scale estimates."""
import numpy as np
from scipy.stats import norm
from .Qn import Qn
from .Sn import Sn


def zscoreFS(X, loc="median", scale="mad", dim=0):
    """Return standardized data, location, and scale along ``dim``.

    Defaults use the median and normal-consistent median absolute deviation.
    Supported scales are ``mad``, ``Sn``, ``Qn``, and sample standard
    deviation (``std``). Location may be ``median`` or ``mean``. The location
    and scale outputs retain a singleton dimension along ``dim``.
    """
    values = np.asarray(X, dtype=float)
    if values.ndim == 0 or values.ndim > 3 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("X must be a nonempty finite array with at most three dimensions")
    if isinstance(dim, (bool, np.bool_)) or not np.isscalar(dim) or int(dim) != dim:
        raise ValueError("dim must be an integer axis")
    dim = int(dim)
    if dim < 0:
        dim += values.ndim
    if not 0 <= dim < values.ndim:
        raise ValueError("dim is outside the dimensions of X")
    if values.shape[dim] < 2:
        raise ValueError("At least two observations are required along dim")
    loc = str(loc).lower()
    scale = str(scale).lower()
    if loc not in {"median", "mean"}:
        raise ValueError("loc must be 'median' or 'mean'")
    center = np.median(values, axis=dim, keepdims=True) if loc == "median" else np.mean(values, axis=dim, keepdims=True)
    if scale == "mad":
        median = np.median(values, axis=dim, keepdims=True)
        spread = np.median(np.abs(values - median), axis=dim, keepdims=True) / norm.ppf(0.75)
    elif scale in {"sn", "qn"}:
        estimator = Sn if scale == "sn" else Qn
        spread = np.expand_dims(estimator(values, axis=dim), axis=dim)
    elif scale == "std":
        spread = np.std(values, axis=dim, ddof=1, keepdims=True)
    else:
        raise ValueError("scale must be 'mad', 'Sn', 'Qn', or 'std'")
    if np.any(spread <= 0) or not np.all(np.isfinite(spread)):
        raise ValueError("Scale estimate must be finite and positive")
    return (values - center) / spread, np.squeeze(center, axis=dim), np.squeeze(spread, axis=dim)
