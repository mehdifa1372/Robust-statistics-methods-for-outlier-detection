"""Evaluate the von Mises-Fisher log density for unit-vector observations."""

import numpy as np

from .vMFlogC import vMFlogC


def logvMFpdfFS(Y, mu, kappa):
    """Return the log density for each row of unit-vector data.

    ``mu`` must be a unit direction, and ``kappa`` is a finite nonnegative
    concentration. Input rows are assumed to already have unit length.
    """
    values = np.asarray(Y, dtype=float)
    direction = np.asarray(mu, dtype=float).reshape(-1)
    if values.ndim != 2 or values.shape[1] < 2 or direction.size != values.shape[1]:
        raise ValueError("Y must be an n-by-p matrix and mu must have length p >= 2")
    if not np.isfinite(values).all() or not np.isfinite(direction).all():
        raise ValueError("Y and mu must contain only finite values")
    if not np.isclose(np.linalg.norm(direction), 1.0, rtol=1e-7, atol=1e-9):
        raise ValueError("mu must be a unit vector")
    concentration = np.asarray(kappa, dtype=float)
    if concentration.ndim != 0 or not np.isfinite(concentration) or concentration < 0:
        raise ValueError("kappa must be a finite nonnegative scalar")
    return vMFlogC(float(concentration), values.shape[1]) + float(concentration) * (values @ direction)
