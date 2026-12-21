"""Compute centroid distances for correspondence-analysis row profiles."""
import numpy as np


def mahalCorAna(Y, MU):
    """Return squared diagonal-weighted distances from row profiles to ``MU``.

    For row ``i``, the value is ``sum_j (Y[i, j] - MU[j])**2 / MU[j]``.
    ``MU`` is typically the vector of column masses from a contingency table
    and must contain strictly positive entries.
    """
    profiles = np.asarray(Y, dtype=float)
    center = np.asarray(MU, dtype=float).reshape(-1)
    if profiles.ndim != 2 or profiles.shape[0] == 0 or profiles.shape[1] == 0:
        raise ValueError("Y must be a nonempty two-dimensional matrix")
    if center.shape != (profiles.shape[1],):
        raise ValueError("MU must contain one centroid value for each column of Y")
    if not np.isfinite(profiles).all() or not np.isfinite(center).all():
        raise ValueError("Y and MU must contain only finite values")
    if np.any(center <= 0):
        raise ValueError("MU entries must be strictly positive")
    difference = profiles - center
    return np.sum(difference * difference / center, axis=1)
