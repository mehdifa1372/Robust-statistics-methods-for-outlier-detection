"""Evaluate an empirical cumulative distribution at observed values."""
import numpy as np


def exactcdf(x, empdist=None):
    """Return the empirical CDF values of ``x`` against ``empdist``.

    Each result is the fraction of reference observations less than or equal
    to the corresponding value. If ``empdist`` is omitted, ``x`` is used as
    the reference sample as well.
    """
    values = np.asarray(x, dtype=float)
    reference = values if empdist is None else np.asarray(empdist, dtype=float)
    if (values.ndim > 2 or reference.ndim > 2 or
            (values.ndim == 2 and min(values.shape) > 1) or
            (reference.ndim == 2 and min(reference.shape) > 1)):
        raise ValueError("x and empdist must be vectors")
    shape = values.shape
    values = values.reshape(-1)
    reference = reference.reshape(-1)
    if reference.size == 0 or not np.isfinite(reference).all() or not np.isfinite(values).all():
        raise ValueError("x and empdist must contain finite values, and empdist must not be empty")
    ordered = np.sort(reference)
    return (np.searchsorted(ordered, values, side="right") / reference.size).reshape(shape)
